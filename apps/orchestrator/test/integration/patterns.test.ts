import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import type { AgentInput, ApiInput, WorkflowInput } from '../../src/definitions/schema.ts';
import { systemText, type Turn, type WireRequest } from '../support/model.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';
import { json, webServer } from '../support/web.ts';

let t: TestPlatform;
let web: Awaited<ReturnType<typeof webServer>>;
let handle: Parameters<typeof webServer>[0] = (_request, response) => json(response, {});

before(async () => {
  t = await testPlatform();
  await t.platform.store.secrets.set('API_KEY', 'very-secret-value-1');
  web = await webServer((request, response) => handle(request, response));
});
after(async () => {
  await web.close();
  await t.close();
});

const agent = (name: string, more: Partial<AgentInput> = {}) => ({ kind: 'agent' as const, spec: { name, instructions: `You are ${name}.`, ...more } });
const flow = (name: string, pattern: unknown, more: Partial<WorkflowInput> = {}) => ({ kind: 'workflow' as const, spec: { name, pattern, ...more } });
const who = (request: WireRequest) => /You are ([a-z-]+)\./.exec(systemText(request))?.[1] ?? '?';
const said = (request: WireRequest) => request.messages.map((message) => message.content ?? '').join('\n');
const use = (...tools: Array<[string, unknown]>): Turn => ({ tools });
const toolNames = (request: WireRequest) => (request.tools ?? []).map((tool) => tool.function.name);
const after_ = (request: WireRequest) => {
  const last = request.messages.findLastIndex((message) => message.role === 'user');
  return request.messages.slice(last + 1).filter((message) => message.role === 'tool').length;
};

describe('planner and builder', () => {
  it('goes back to the planner after two failed checks, and ends when they pass', async () => {
    await t.save(
      agent('planner', { model: 'strong', tools: ['code.*', 'sandbox.run'] }),
      agent('builder', { model: 'cheap', tools: ['code.*', 'sandbox.run'] }),
      flow('relay', { type: 'relay', planner: 'planner', builder: 'builder', checks: ['grep -q right /workspace/answer.txt'] }),
    );
    const log: string[] = [];
    t.say((request) => {
      const name = who(request);
      if (name === 'planner') {
        log.push('plan');
        return /did not pass 2 times in a row/.test(said(request)) ? 'New plan: write the word right' : 'Plan: write the answer';
      }
      if (!after_(request)) {
        const good = /New plan/.test(said(request));
        log.push(good ? 'build right' : 'build wrong');
        return use(['code_write', { path: 'answer.txt', content: good ? 'right' : 'wrong' }]);
      }
      return 'Written';
    });
    const run = await t.work(await t.start('relay', 'Answer it'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    assert.deepEqual(log, ['plan', 'build wrong', 'build wrong', 'plan', 'build right']);
    const [first] = t.model.requests;
    assert.equal(first!.model, 'strong');
    // The planner looks but doesn't touch.
    assert.ok(toolNames(first!).includes('code_read'));
    assert.ok(!toolNames(first!).includes('code_write') && !toolNames(first!).includes('sandbox_run'));
    assert.ok(toolNames(t.model.requests[1]!).includes('hand_back'));
  });

  it('lets the builder hand back, and the planner judge when there are no commands', async () => {
    await t.save(flow('relay-open', { type: 'relay', planner: 'planner', builder: 'builder', maxHandoffs: 2 }));
    let builds = 0;
    t.say((request) => {
      if (who(request) === 'planner') {
        if (/Look at the result yourself/.test(said(request))) return '{"approved": true, "feedback": "good"}';
        return /not as expected/.test(said(request)) ? 'Then use B' : 'Use A';
      }
      return ++builds === 1 ? use(['hand_back', { reason: 'A is not as expected', state: 'nothing done' }]) : 'Used B';
    });
    const run = await t.work(await t.start('relay-open'));
    assert.equal(run.output?.text, 'Used B', JSON.stringify(run.error));
    t.say((request) => (who(request) === 'planner' ? 'Again' : use(['hand_back', { reason: 'no', state: 'no' }])));
    const stuck = await t.work(await t.start('relay-open'));
    assert.equal(stuck.error?.code, 'not_solved');
  });
});

describe('a team with a board', () => {
  it('runs workers side by side, sends work back until the checker is happy, and shares news', async () => {
    await t.save(
      agent('lead'),
      agent('front', { description: 'Does the page' }),
      agent('back', { description: 'Does the server' }),
      agent('checker'),
      flow('team', { type: 'team', coordinator: 'lead', workers: ['front', 'back'], checker: 'checker', maxCorrections: 1 }),
    );
    let fronts = 0;
    t.say((request) => {
      const text = said(request);
      switch (who(request)) {
        case 'lead':
          return after_(request) ? `Lead saw: ${request.messages.filter((message) => message.role === 'tool').map((message) => message.content).join(' | ')}` : use(['team_assign', { worker: 'front', task: 'Make the page', owns: 'web/', done: 'it shows' }], ['team_assign', { worker: 'back', task: 'Make the server', done: 'it runs' }]);
        case 'back':
          return after_(request) ? 'server v1' : use(['board_post', { to: 'front', text: 'The port is 4000' }]);
        case 'front':
          return `page v${++fronts}${/port is 4000/.test(text) ? ' on 4000' : ''}`;
        default:
          return JSON.stringify({ approved: !/page v1/.test(text), feedback: 'the button is missing' });
      }
    });
    const run = await t.work(await t.start('team', 'Build it'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    assert.match(run.output!.text, /page v2/);
    assert.match(run.output!.text, /server v1/);
    const posts = (await t.platform.store.runs.events(run.id)).filter((event) => event.type === 'board.post').map((event) => `${String(event.data.from)}>${String(event.data.to)}`);
    assert.ok(posts.includes('checker>front'));
    assert.ok(posts.includes('back>front'));
    assert.ok(t.model.requests.some((request) => who(request) === 'front' && /New on the team's board:[\s\S]*port is 4000/.test(said(request))));
    assert.ok(t.model.requests.some((request) => who(request) === 'front' && /Only you change: web\//.test(said(request))));
  });
});

describe('code in a sandbox', () => {
  it('writes, finds, edits, runs, shows the difference and takes it back', async () => {
    await t.save(agent('coder', { tools: ['code.*', 'sandbox.*'] }), flow('code', { type: 'single', agent: 'coder' }));
    const steps: Array<[string, unknown]> = [
      ['sandbox_run', { command: 'git init -q && echo "a = 1" > x.py && git add -A && git -c user.name=a -c user.email=a@a commit -qm x' }],
      ['code_write', { path: 'src/main.py', content: 'def f():\n    return 1\n' }],
      ['code_search', { pattern: 'return [0-9]' }],
      ['code_edit', { path: 'src/main.py', find: 'return 1', replace: 'return 2' }],
      ['code_read', { path: '/workspace/src/main.py' }],
      ['code_diff', {}],
      ['code_undo', {}],
      ['code_read', { path: 'src/main.py' }],
      ['code_list', {}],
      ['sandbox_run', { command: 'cat src/main.py; echo oops >&2; exit 3' }],
      ['code_write', { path: '../../etc/x', content: '' }],
      ['code_edit', { path: 'nothing.py', find: 'a', replace: 'b' }],
    ];
    t.say((request) => {
      const step = steps[after_(request)];
      return step ? use(step) : 'done';
    });
    const run = await t.work(await t.start('code'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    const results = t.model.requests.at(-1)!.messages.filter((message) => message.role === 'tool').map((message) => message.content!);
    assert.match(results[2]!, /src\/main\.py:2:\s+return 1/);
    assert.match(results[3]!, /2\t {4}return 2/);
    assert.match(results[4]!, /^1\tdef f/);
    assert.match(results[5]!, /\+ {4}return 2/);
    assert.match(results[6]!, /Took back/);
    assert.match(results[7]!, /return 1/);
    assert.match(results[8]!, /src\/main\.py/);
    assert.match(results[9]!, /Exit code 3[\s\S]*return 1[\s\S]*oops/);
    assert.match(results[10]!, /below \/workspace only/);
    assert.match(results[11]!, /no file/);
    assert.equal((await t.platform.store.sandboxes.list()).length, 0);
  });
});

describe('shared APIs in a run', () => {
  const api = (name: string, more: Partial<ApiInput> = {}) => ({
    kind: 'api' as const,
    spec: { name, baseUrl: `${web.url}/${name}`, headers: { 'x-key': '{{secrets.API_KEY}}' }, operations: { find: { description: 'Find a place', path: '/find', costUsd: 0.01 }, note: { description: 'Note it', method: 'POST', path: '/note' }, drop: { description: 'Drop it', method: 'DELETE', path: '/drop/{id}' } }, ...more },
  });

  it('calls operations, counts their cost, and keeps the key from the model', async () => {
    await t.save(api('maps'), agent('traveller', { tools: ['api:maps/find', 'api:maps/note'] }), flow('travel', { type: 'single', agent: 'traveller' }));
    handle = (request, response) => json(response, { echo: request.headers['x-key'], q: request.query.q });
    t.say((request) => [use(['api__maps__find', { q: 'Rome' }]), use(['api__maps__note', { text: 'x' }]), 'ok'][after_(request)]!);
    const run = await t.work(await t.start('travel'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    assert.equal(web.seen[0]!.headers['x-key'], 'very-secret-value-1');
    assert.equal(run.costUsd, 0.01);
    const answers = t.model.requests.at(-1)!.messages.filter((message) => message.role === 'tool').map((message) => message.content!);
    assert.match(answers[0]!, /<outside[\s\S]*\[redacted\][\s\S]*Rome/);
    assert.ok(!JSON.stringify(t.model.requests).includes('very-secret-value-1'));
    // Having read an answer from outside, it could still use the action it was given by name.
    assert.equal(web.seen.length, 2);
  });

  it('holds a broad grant to reading after outside text', async () => {
    await t.save(api('maps'), agent('broad', { tools: ['api:maps/*'] }), flow('broad', { type: 'single', agent: 'broad' }));
    web.seen.length = 0;
    t.say((request) => [use(['api__maps__find', { q: 'a' }]), use(['api__maps__note', { text: 'x' }], ['api__maps__drop', { id: '1' }]), 'ok'][after_(request) > 1 ? 2 : after_(request)]!);
    await t.work(await t.start('broad'));
    assert.deepEqual(web.seen.map((request) => request.method), ['GET']);
  });

  it('picks the best API for an ability and moves on when it fails', async () => {
    await t.save(
      api('dear', { costUsd: 0.05, operations: { geo: { description: 'g', path: '/geo' } } }),
      api('cheap', { costUsd: 0.001, breaker: { failures: 1, restMs: 60_000 }, operations: { look: { description: 'l', path: '/look' } } }),
      { kind: 'ability' as const, spec: { name: 'geocoding', description: 'Find where an address is', parameters: { type: 'object', properties: { address: { type: 'string' } }, required: ['address'] }, providers: [{ tool: 'api:dear/geo', args: { q: '{{args.address}}' } }, { tool: 'api:cheap/look', args: { text: '{{args.address}}' } }] } },
      agent('locator', { tools: ['ability:geocoding'] }),
      flow('locate', { type: 'single', agent: 'locator' }),
    );
    web.seen.length = 0;
    handle = (request, response) => json(response, { from: request.path }, request.path.startsWith('/cheap') ? 500 : 200);
    t.say((request) => (after_(request) ? 'ok' : use(['ability__geocoding', { address: 'Main St' }])));
    const run = await t.work(await t.start('locate'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    assert.deepEqual([...new Set(web.seen.map((request) => request.path))], ['/cheap/look', '/dear/geo']);
    assert.deepEqual(web.seen.at(-1)!.query, { q: 'Main St' });
    // The broken one rests now, so the next run doesn't even try it.
    web.seen.length = 0;
    await t.work(await t.start('locate'));
    assert.deepEqual(web.seen.map((request) => request.path), ['/dear/geo']);
  });

  it('gives an agent a way to look things up in a big API', async () => {
    const operations = Object.fromEntries(Array.from({ length: 40 }, (_, index) => [`op${index}`, { description: index === 33 ? 'Cancel a booking' : `Thing ${index}`, path: `/op${index}`, method: index === 33 ? ('POST' as const) : ('GET' as const) }]));
    await t.save(api('big', { operations }), agent('clerk', { tools: ['api:big/*'] }), flow('clerk', { type: 'single', agent: 'clerk' }));
    web.seen.length = 0;
    handle = (_request, response) => json(response, { ok: true });
    t.say((request) => [use(['api__big__find', { what: 'cancel booking' }]), use(['api__big__use', { operation: 'op33', args: { id: 5 } }]), 'ok'][after_(request)]!);
    const run = await t.work(await t.start('clerk'));
    assert.equal(run.status, 'succeeded', JSON.stringify(run.error));
    assert.deepEqual(toolNames(t.model.requests[0]!), ['api__big__find', 'api__big__use']);
    assert.match(t.model.requests[1]!.messages.at(-1)!.content!, /^op33 \(POST/);
    assert.equal(web.seen[0]!.path, '/big/op33');
  });
});

describe('memory and the web', () => {
  it('keeps notes for the next run, with the mark of outside text', async () => {
    await t.save(agent('keeper', { memory: 'shop', tools: ['web.fetch'] }), flow('keep', { type: 'single', agent: 'keeper' }));
    handle = (_request, response) => response.writeHead(200, { 'content-type': 'text/html' }).end('<title>Shop</title><main><p>Opens at nine.</p></main>');
    t.say((request) => [use(['web_fetch', { url: `${web.url}/shop` }]), use(['memory_save', { text: 'The shop opens at nine' }]), 'saved'][after_(request)]!);
    await t.work(await t.start('keep'));
    t.say((request) => (after_(request) ? 'found' : use(['memory_search', { query: 'when does the shop open' }])));
    const run = await t.work(await t.start('keep'));
    assert.equal(run.output?.text, 'found');
    assert.match(t.model.requests.at(-1)!.messages.at(-1)!.content!, /<outside[\s\S]*The shop opens at nine/);
  });

  it('refuses pages on private addresses', async () => {
    t.say((request) => (after_(request) ? 'ok' : use(['web_fetch', { url: 'http://169.254.169.254/latest/meta-data' }])));
    await t.work(await t.start('keep'));
    assert.match(t.model.requests.at(-1)!.messages.at(-1)!.content!, /private address/);
  });

  it('lets research stand only on pages it has opened', async () => {
    const look = (question: string) => t.start('dig', question);
    await t.save(flow('dig', { type: 'graph', nodes: { look: { type: 'tool', tool: 'web.research', args: { question: '{{input}}' } } }, edges: [{ from: 'start', to: 'look' }, { from: 'look', to: 'end' }] }));
    const page = `${web.url}/shop`;
    const turns = ['It opens at noon, I believe.', use(['web_fetch', { url: page }]), `It opens at nine (${page}, https://made-up.example/hours).`, `It opens at nine (${page}).`];
    t.say((_request, count) => turns[count - 1] ?? 'too many');
    const run = await t.work(await look('When does it open?'));
    assert.equal(run.output?.text, `It opens at nine (${page}).`, JSON.stringify(run.error));
    const heard = t.model.requests.map((request) => request.messages.at(-1)!.content!);
    assert.match(heard[1]!, /have not opened a single page/);
    assert.equal((t.model.requests[1] as unknown as { tool_choice?: string }).tool_choice, 'required');
    assert.match(heard[3]!, /never opened them:\nhttps:\/\/made-up\.example\/hours\n/);

    // A model that won't look is not believed.
    t.say(() => 'It opens at noon, I believe.');
    const stubborn = await t.work(await look('When does it open, again?'));
    assert.match(stubborn.output!.text, /Careful: no page was opened/);
    assert.equal(stubborn.modelCalls, 3);
  });
});
