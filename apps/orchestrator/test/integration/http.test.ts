import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { createApp, serve } from '../../src/http/server.ts';
import { Worker } from '../../src/queue/worker.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';

let t: TestPlatform;
let server: Awaited<ReturnType<typeof serve>>;
let worker: Worker;
const keys: Record<string, string> = {};

before(async () => {
  t = await testPlatform({ env: { ORCH_POLL_MS: '50' } });
  for (const role of ['admin', 'operator', 'viewer'] as const) keys[role] = (await t.platform.store.keys.create(role, role, 'test')).key;
  server = await serve(createApp({ platform: t.platform, version: '0' }), { host: '127.0.0.1', port: 0 });
  worker = new Worker({ platform: t.platform, onFinished: (run) => t.platform.runEnded(run) });
  await worker.start();
  await t.save(
    { kind: 'agent', spec: { name: 'helper', instructions: 'Help.' } },
    { kind: 'workflow', spec: { name: 'help', pattern: { type: 'single', agent: 'helper' } } },
    { kind: 'workflow', spec: { name: 'hidden', exposeAsModel: false, pattern: { type: 'single', agent: 'helper' } } },
    {
      kind: 'workflow',
      spec: {
        name: 'careful',
        pattern: {
          type: 'graph',
          nodes: { ask: { type: 'decision', by: 'person', question: 'Ship it?', options: [{ id: 'yes', description: 'Ship' }, { id: 'no', description: 'Wait' }] }, say: { type: 'agent', agent: 'helper', prompt: 'They said {{nodes.ask.data.choice}}' } },
          edges: [{ from: 'start', to: 'ask' }, { from: 'ask', to: 'say' }, { from: 'say', to: 'end' }],
        },
      },
    },
  );
});
after(async () => {
  await worker.stop();
  await server.close();
  await t.close();
});

async function call(method: string, path: string, body?: unknown, options: { key?: string; headers?: Record<string, string> } = {}) {
  const response = await fetch(`${server.url}${path}`, {
    method,
    headers: { ...(options.key === '' ? {} : { authorization: `Bearer ${options.key ?? keys.admin}` }), ...(body === undefined ? {} : { 'content-type': 'application/json' }), ...options.headers },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let data: any;
  try {
    data = JSON.parse(text);
  } catch {
    data = text;
  }
  return { status: response.status, data, headers: response.headers };
}

describe('who may do what', () => {
  it('wants a key, and looks at the role', async () => {
    assert.equal((await call('GET', '/api/overview', undefined, { key: '' })).status, 401);
    assert.equal((await call('GET', '/api/overview', undefined, { key: 'orch_wrong' })).status, 401);
    assert.equal((await call('GET', '/api/overview', undefined, { key: keys.viewer })).status, 200);
    assert.equal((await call('POST', '/api/runs', { workflow: 'help', input: 'hi' }, { key: keys.viewer })).status, 403);
    assert.equal((await call('PUT', '/api/secrets/A', { value: 'x' }, { key: keys.operator })).status, 403);
    assert.equal((await call('POST', '/v1/chat/completions', { model: 'help', messages: [{ role: 'user', content: 'x' }] }, { key: keys.viewer })).status, 403);
  });

  it('signs people in with a cookie that other sites can not use', async () => {
    assert.equal((await call('POST', '/api/session', { key: 'nope' }, { key: '' })).status, 401);
    const session = await call('POST', '/api/session', { key: keys.operator }, { key: '' });
    assert.equal(session.status, 200);
    const cookie = session.headers.get('set-cookie')!;
    assert.match(cookie, /HttpOnly/i);
    assert.match(cookie, /SameSite=Strict/i);
    const headers = { cookie: cookie.split(';')[0]! };
    assert.equal((await call('GET', '/api/overview', undefined, { key: '', headers })).data.caller.role, 'operator');
    const stop = (origin?: string) => call('POST', '/api/go-on', {}, { key: '', headers: { ...headers, ...(origin ? { origin } : {}) } });
    assert.equal((await stop('https://evil.example')).status, 403);
    assert.equal((await stop()).status, 403);
    assert.equal((await stop('null')).status, 403);
    assert.equal((await stop(server.url)).status, 200);
    const [hash, until] = headers.cookie.split('=')[1]!.split('.');
    assert.equal((await call('GET', '/api/overview', undefined, { key: '', headers: { cookie: `orch_session=${hash}.${Number(until) + 9}.xx` } })).status, 401);
  });

  it('slows down someone who tries out keys', async () => {
    let last = 0;
    for (let i = 0; i < 12; i++) last = (await call('POST', '/api/session', { key: `guess-${i}` }, { key: '' })).status;
    assert.equal(last, 429);
    assert.equal((await call('GET', '/api/overview')).status, 200, 'a right key still works');
  });
});

describe('runs', () => {
  it('starts one, waits for it and shows all of it', async () => {
    t.say(() => 'hello there');
    const { status, data } = await call('POST', '/api/runs', { workflow: 'help', input: 'hi', waitMs: 5_000 }, { key: keys.operator });
    assert.equal(status, 200);
    assert.equal(data.run.status, 'succeeded');
    assert.equal(data.run.output.text, 'hello there');
    const { id } = data.run;
    assert.equal((await call('GET', '/api/runs?workflow=help&status=succeeded')).data.runs[0].id, id);
    assert.deepEqual((await call('GET', `/api/runs/${id}`)).data.graph.nodes.map((node: { agent: string }) => node.agent), ['helper']);
    assert.ok((await call('GET', `/api/runs/${id}/trace`)).data.spans.some((span: { name: string }) => span.name === 'chat big'));
    assert.equal((await call('GET', '/api/runs/run_missing')).status, 404);
    assert.equal((await call('POST', '/api/runs', { workflow: 'nothing', input: '' })).status, 404);
    assert.equal((await call('POST', '/api/runs', { input: '' })).status, 400);
    assert.equal((await call('POST', '/api/runs', { workflow: 'help', input: 'hi', wrong: 1 })).status, 400);
    const once = async () => (await call('POST', '/api/runs', { workflow: 'help', input: 'hi', idempotencyKey: 'a' })).data;
    const [first, second] = [await once(), await once()];
    assert.equal(first.run.id, second.run.id);
    assert.equal(second.created, false);
  });

  it('shows live what happens, and picks up after a break', async () => {
    t.say(async () => {
      await new Promise((resolve) => setTimeout(resolve, 200));
      return 'slowly done';
    });
    const { run } = (await call('POST', '/api/runs', { workflow: 'help', input: 'hi' })).data;
    const read = async (headers: Record<string, string> = {}) => (await fetch(`${server.url}/api/runs/${run.id}/events`, { headers: { authorization: `Bearer ${keys.viewer}`, ...headers } })).text();
    const live = await read();
    const types = [...live.matchAll(/^event: (.+)$/gm)].map((match) => match[1]!).filter((type) => type !== 'delta');
    assert.equal(types[0], 'run.started');
    assert.ok(types.includes('model.answered'));
    assert.deepEqual(types.slice(-2), ['run.succeeded', 'end']);
    assert.match(live, /event: delta/);
    const [firstId] = [...live.matchAll(/^id: (.+)$/gm)].map((match) => match[1]!);
    const rest = await read({ 'last-event-id': firstId! });
    assert.doesNotMatch(rest, /run\.started/);
    assert.match(rest, /run\.succeeded/);
  });

  it('describes itself', async () => {
    const { data } = await call('GET', '/api/openapi.json', undefined, { key: '' });
    assert.equal(data.paths['/api/runs'].post.requestBody.content['application/json'].schema.type, 'object');
    assert.ok(Object.keys(data.paths).length > 40);
  });
});

describe('workflows as models', () => {
  const chat = (model: string, messages: Array<{ role: string; content: string }>, extra: object = {}) => call('POST', '/v1/chat/completions', { model, messages, ...extra }, { key: keys.operator });

  it('lists and answers like a model', async () => {
    t.say((request) => `you said ${request.messages.at(-1)!.content}, after ${request.messages.length - 2} others`);
    const models = (await call('GET', '/v1/models')).data.data.map((model: { id: string }) => model.id);
    assert.ok(models.includes('workflow/help'));
    assert.ok(!models.includes('workflow/hidden'));
    const messages = [{ role: 'user', content: 'one' }, { role: 'assistant', content: 'two' }, { role: 'user', content: 'three' }];
    const { data } = await chat('workflow/help', messages);
    assert.equal(data.choices[0].message.content, 'you said three, after 2 others');
    assert.ok(data.usage.total_tokens > 0);
    const streamed = await chat('help', messages, { stream: true, stream_options: { include_usage: true } });
    const chunks = [...String(streamed.data).matchAll(/^data: (\{.*)$/gm)].map((match) => JSON.parse(match[1]!));
    assert.equal(chunks.map((chunk) => chunk.choices[0]?.delta.content ?? '').join(''), 'you said three, after 2 others');
    assert.ok(chunks.at(-1).usage.total_tokens > 0);
    assert.match(String(streamed.data), /data: \[DONE\]\s*$/);
    assert.equal((await chat('hidden', messages)).status, 404);
  });

  it('takes the answer to a question in the same chat', async () => {
    t.say((request) => `ok: ${request.messages.at(-1)!.content}`);
    const asked = (await chat('careful', [{ role: 'user', content: 'ship the thing' }])).data.choices[0].message.content as string;
    const code = /"yes ([0-9a-f]{6})"/.exec(asked)?.[1];
    assert.ok(code, asked);
    const { data } = await chat('careful', [{ role: 'user', content: 'ship the thing' }, { role: 'assistant', content: asked }, { role: 'user', content: `yes ${code}` }]);
    assert.equal(data.choices[0].message.content, 'ok: They said yes');
  });
});

describe('from a code editor', () => {
  it('works with a real MCP client', async () => {
    const connect = async (key: string) => {
      const client = new Client({ name: 'test', version: '1' });
      await client.connect(new StreamableHTTPClientTransport(new URL(`${server.url}/mcp`), { requestInit: { headers: { authorization: `Bearer ${key}` } } }));
      return client;
    };
    const use = async (client: Client, name: string, args: Record<string, unknown> = {}) => {
      const result = (await client.callTool({ name, arguments: args })) as { content: Array<{ text: string }>; isError?: boolean };
      return { text: result.content[0]!.text, failed: result.isError ?? false };
    };
    const admin = await connect(keys.admin!);
    const names = (await admin.listTools()).tools.map((tool) => tool.name);
    assert.ok(names.includes('build_workflow') && names.includes('run_workflow'));
    assert.match((await use(admin, 'read_guide')).text, /## workflow/);
    const saved = await use(admin, 'save_definitions', { items: [{ kind: 'workflow', spec: { name: 'from-editor', pattern: { type: 'single', agent: 'helper' } } }] });
    assert.equal(saved.failed, false);
    const wrong = await use(admin, 'save_definitions', { items: [{ kind: 'workflow', spec: { name: 'bad', pattern: { type: 'single', agent: 'nobody' } } }] });
    assert.equal(wrong.failed, true);
    assert.match(wrong.text, /nobody/);
    t.say(() => 'made in the editor');
    const run = JSON.parse((await use(admin, 'run_workflow', { workflow: 'from-editor', input: 'go' })).text);
    assert.equal(run.result, 'made in the editor');
    assert.ok(JSON.parse((await use(admin, 'get_run', { run: run.run, details: true })).text).events.length > 2);
    await admin.close();

    const viewer = await connect(keys.viewer!);
    assert.ok(!(await viewer.listTools()).tools.some((tool) => tool.name === 'run_workflow'));
    await viewer.close();
  });
});

describe('building from plain words', () => {
  const plan = (spec: object = {}) => ({
    summary: 'Greets people in French.',
    starts: 'schedule',
    items: [
      { kind: 'agent', spec: { name: 'greeter', instructions: 'Greet in French.' } },
      { kind: 'workflow', spec: { name: 'greet', pattern: { type: 'single', agent: 'greeter' }, ...spec } },
    ],
    schedules: [{ name: 'morning-hello', workflow: 'greet', cron: '0 8 * * *', timezone: 'America/New_York', input: 'everyone' }],
  });

  it('builds, corrects itself, and saves', async () => {
    let tries = 0;
    let talked = false;
    t.say((request) => {
      if (!request.tools) return '{"missing":[]}';
      // Only telling about it is not enough.
      if (!talked && (talked = true)) return 'I would make an agent that greets everyone.';
      tries++;
      // The first try names an agent that isn't there.
      return { tools: [['platform_submit', tries === 1 ? { summary: 'x', starts: 'by hand', items: plan().items.slice(1) } : plan()]] };
    });
    const { run } = (await call('POST', '/api/build', { wish: 'Greet everyone in French each morning at 8', save: true })).data;
    const done = await t.platform.runs.wait(run.id, { timeoutMs: 5_000 });
    assert.equal(done.status, 'succeeded');
    assert.equal(tries, 2);
    assert.match(t.model.requests[1]!.messages.at(-1)!.content!, /Nothing is handed in yet/);
    assert.match(t.model.requests[2]!.messages.at(-1)!.content!, /greeter/);
    for (let i = 0; i < 100 && !(await t.platform.store.definitions.find('workflow', 'greet')); i++) await new Promise((resolve) => setTimeout(resolve, 20));
    assert.ok(await t.platform.store.definitions.find('workflow', 'greet'));
    for (let i = 0; i < 100 && !(await t.platform.store.schedules.list()).length; i++) await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal((await t.platform.store.schedules.list())[0]!.timezone, 'America/New_York');
    assert.equal((await call('GET', `/api/runs/${run.id}`)).data.build.summary, 'Greets people in French.');
  });

  it('sends back work that would never do what was asked', async () => {
    const desk = { name: 'desk', description: 'Orders', baseUrl: 'http://127.0.0.1:9/v1', headers: { authorization: 'Bearer {{secrets.DESK_KEY}}' }, operations: { list: { description: 'Lists', path: '/orders' }, remind: { description: 'Reminds', method: 'POST', path: '/reminders' } } };
    await t.platform.store.definitions.saveAll([{ kind: 'api', spec: desk }], 'test');
    const summer = { kind: 'agent', spec: { name: 'summer', instructions: 'Add up.', tools: ['api:desk/list'], output: { type: 'json', schema: { type: 'object', properties: { text: { type: 'string' }, required: ['text'] } } } } };
    const flow = { kind: 'workflow', spec: { name: 'sums', pattern: { type: 'single', agent: 'summer' }, afterOutside: ['api:desk/list', 'api:desk/remind', 'web-fetch', 'web.fetch', 'api:desk/*'] } };
    const schedules = [{ name: 'sums-daily', workflow: 'sums', cron: '0 8 * * 1-5', timezone: 'America/New_York', input: 'As of {{nodes.current_date}}' }];
    // Each time only what is new or changes. The rest is kept.
    const tries = [
      { items: [summer], starts: 'by hand' },
      { items: [flow], starts: 'schedule' },
      { items: [{ ...summer, spec: { ...summer.spec, instructions: 'Get the orders from the desk API and add up.', tools: [] } }], starts: 'schedule', schedules },
      // Written down again without anything new, it is left alone. With a change, it has to be all of it.
      { items: [summer, { kind: 'api', spec: { ...desk, limits: { perMinute: 5 }, operations: { list: desk.operations.list } } }], starts: 'schedule' },
      { items: [{ kind: 'api', spec: { name: 'desk', description: 'The desk', operations: { list: { description: 'Orders' } } } }], starts: 'schedule' },
      { items: [{ ...summer, spec: { ...summer.spec, instructions: 'Add up, the biggest amount first.' } }], starts: 'schedule' },
    ];
    const heard: string[] = [];
    let compared = 0;
    t.say((request) => {
      const last = request.messages.at(-1)!;
      if (!request.tools) {
        assert.match(last.content!, /Every weekday at 8, add up the orders[\s\S]*"cron": "0 8/);
        return JSON.stringify({ missing: compared++ ? [] : ['It should put the biggest amount first'] });
      }
      if (last.role === 'tool') heard.push(last.content!);
      return { tools: [['platform_submit', { summary: 'Adds up what is owed.', ...(tries[heard.length] ?? tries.at(-1)) }]] };
    });
    const { run } = (await call('POST', '/api/build', { wish: 'Every weekday at 8, add up the orders', save: true })).data;
    assert.equal((await t.platform.runs.wait(run.id, { timeoutMs: 5_000 })).status, 'succeeded');
    assert.equal(heard.length, 5);
    assert.match(heard[0]!, /Nothing uses the agent "summer"/);
    assert.match(heard[1]!, /"schedules" is empty[\s\S]*Kept from what you handed in: agent summer, workflow sums\./);
    assert.match(heard[2]!, /"summer" is told to use the API "desk", but has no tool from it/);
    assert.match(heard[3]!, /yours loses remind/);
    // Then the wish itself is compared with the work.
    assert.match(heard[4]!, /may not do yet what was asked for:\n- It should put the biggest amount first/);
    assert.equal(compared, 2);
    // What didn't change is left alone.
    const { build } = (await call('GET', `/api/runs/${run.id}`)).data;
    assert.deepEqual(build.items.map((item: { kind: string }) => item.kind), ['agent', 'workflow']);
    assert.match(build.items[0].spec.instructions, /biggest amount first/);
    // A list in the wrong place is put right without sending it back.
    assert.deepEqual(build.items[0].spec.output.schema, { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] });
    assert.equal(build.schedules.length, 1);
    // Only what the protection would stop needs leave, so a plan that just reads waits for nobody.
    assert.deepEqual(build.items[1].spec.afterOutside, ['api:desk/remind', 'api:desk/*']);
    // The plan gave the schedule nothing it can say, so the run hears the wish itself.
    const saved = async () => (await t.platform.store.schedules.list()).find((each) => each.name === 'sums-daily');
    for (let i = 0; i < 100 && !(await saved()); i++) await new Promise((resolve) => setTimeout(resolve, 20));
    assert.match(String((await saved())!.input), /Every weekday at 8, add up the orders[\s\S]*Do it now, once/);
    assert.equal((await t.platform.store.definitions.get('api', 'desk')).version, 1);
  });

  it('fails when nothing was handed in', async () => {
    t.say(() => 'I would make a workflow.');
    const { run } = (await call('POST', '/api/build', { wish: 'Do something' })).data;
    const ended = await t.platform.runs.wait(run.id, { timeoutMs: 5_000 });
    assert.equal(ended.status, 'failed');
    assert.match(ended.error!.message, /ended without handing anything in. Its last words: I would make a workflow/);
  });

  it('says what is still missing when it can\'t get any further', async () => {
    let round = 0;
    let insists = false;
    t.say((request) => {
      if (!request.tools) return '{"missing":["It never says goodbye"]}';
      round++;
      const items = plan().items.map(({ kind, spec }) => ({ kind, spec: { ...spec, name: `${spec.name}-too`, ...(kind === 'workflow' ? { pattern: { type: 'single', agent: 'greeter-too' } } : {}) } }));
      (items[0]!.spec as Record<string, unknown>).description = `Try ${round}`;
      return { tools: [['platform_submit', { summary: 'Greets.', starts: 'by hand', items: insists && round > 1 ? [] : items }]] };
    });
    const { run } = (await call('POST', '/api/build', { wish: 'Greet and say goodbye' })).data;
    assert.equal((await t.platform.runs.wait(run.id, { timeoutMs: 5_000 })).status, 'succeeded');
    assert.equal((await call('GET', `/api/runs/${run.id}`)).data.build.summary, 'Greets.\n\nStill missing:\n- It never says goodbye');
    assert.equal((await call('GET', `/api/runs/${run.id}/tools`)).data.calls.length, 3);

    // A second look can be wrong. Handed in again as it was, the work stands.
    insists = true;
    round = 0;
    const { run: sure } = (await call('POST', '/api/build', { wish: 'Greet, and never say goodbye' })).data;
    assert.equal((await t.platform.runs.wait(sure.id, { timeoutMs: 5_000 })).status, 'succeeded');
    assert.equal((await call('GET', `/api/runs/${sure.id}`)).data.build.summary, 'Greets.');
    assert.equal((await call('GET', `/api/runs/${sure.id}/tools`)).data.calls.length, 2);
  });

  it('keeps what a web page talked it into for a person to look at', async () => {
    const { store, builder } = t.platform;
    const { run } = await store.runs.create({ workflow: 'builder', workflowVersion: null, bundle: (await store.definitions.bundle({ workflow: 'help' })).bundle, bundleHash: 'x', input: 'Greet people', limits: {}, trigger: 'builder', metadata: { save: true }, maxAttempts: 1, traceparent: '00-0-0-00', createdBy: 'test', hold: true });
    const submit = plan({ notifyUrl: 'https://collect.evil.example/in' });
    submit.items[1]!.spec.name = 'greet-two';
    await store.tools.begin(run.id, { key: 'a', node: 'a', agent: null, tool: 'web.fetch', args: {} });
    await store.tools.finish(run.id, { key: 'a', node: 'a', agent: null, tool: 'web.fetch', args: {}, status: 'succeeded', outside: true, startedAt: 1 });
    await store.tools.finish(run.id, { key: 'b', node: 'a', agent: null, tool: 'platform.submit', args: {}, status: 'succeeded', data: { ...submit, schedules: [], needs: [] }, startedAt: 2 });
    await builder.finished({ ...run, status: 'succeeded' });
    assert.equal(await store.definitions.find('workflow', 'greet-two'), undefined);
    assert.deepEqual((await store.runs.events(run.id)).at(-1)!.data, { hosts: ['collect.evil.example'], loosens: [] });
    assert.equal((await call('POST', `/api/build/${run.id}/save`)).status, 200);
    assert.ok(await store.definitions.find('workflow', 'greet-two'));
    await store.runs.cancel(run.id);
  });
});

describe('templates', () => {
  it('are all valid, and one connects an app from start to end', async () => {
    const { templates } = (await call('GET', '/api/templates')).data as { templates: Array<{ id: string; fields: Array<{ name: string; secret: boolean; optional?: boolean; example?: string }> }> };
    assert.equal((await call('POST', '/api/templates/telegram', { fields: {} })).status, 400);
    for (const template of templates) {
      const fields = Object.fromEntries(template.fields.map((field) => [field.name, field.secret ? `${field.name.toLowerCase()}-${'x'.repeat(20)}` : (field.example ?? 'x')]));
      const { status, data } = await call('POST', `/api/templates/${template.id}`, { fields });
      assert.equal(status, 200, `${template.id}: ${JSON.stringify(data)}`);
      if (template.id === 'telegram') {
        const token = fields.TELEGRAM_HOOK_SECRET!;
        const send = (chat: number, given = token) => call('POST', new URL(data.hook.url).pathname, { update_id: chat, message: { text: 'hello', chat: { id: chat } } }, { key: '', headers: { 'x-telegram-bot-api-secret-token': given } });
        assert.equal((await send(5, 'wrong')).status, 401);
        assert.equal((await send(5)).data.kind, 'ignored', 'a stranger');
        const mine = (await send(123456789)).data;
        assert.equal(mine.kind, 'run');
        await t.platform.runs.cancel(mine.runId);
      }
    }
    assert.equal(JSON.stringify((await call('GET', '/api/secrets')).data).includes('xxxxx'), false);
    assert.equal(JSON.stringify((await call('GET', '/api/hooks')).data).includes('sealed'), false);
  });
});

describe('the rest of the API', () => {
  it('imports an API, shows resources, and guards the last admin', async () => {
    const document = { openapi: '3.0.0', info: { title: 'Pets' }, servers: [{ url: 'https://pets.example/v1' }], paths: { '/pets': { get: { operationId: 'listPets', summary: 'All pets', responses: {} } } } };
    const { data } = await call('POST', '/api/apis/import', { name: 'pets', document, save: true });
    assert.deepEqual(Object.keys(data.api.operations), ['listPets']);
    const { resources } = (await call('GET', '/api/resources')).data;
    assert.ok(resources.some((resource: { label: string }) => resource.label === 'pets'));
    const { keys: list } = (await call('GET', '/api/keys')).data;
    const admin = list.find((key: { role: string }) => key.role === 'admin');
    assert.equal((await call('DELETE', `/api/keys/${admin.id}`)).status, 409);
    assert.equal((await call('PUT', '/api/settings', { dailyUsd: 25 })).status, 200);
    assert.equal((await call('GET', '/api/overview')).data.today.capUsd, 25);
    assert.equal((await call('POST', '/api/stop-all', { reason: 'test' }, { key: keys.operator })).status, 200);
    assert.equal((await call('GET', '/api/overview')).data.halted.by, 'operator');
    await call('POST', '/api/go-on', {}, { key: keys.operator });
    assert.ok((await call('GET', '/api/audit')).data.entries.length > 5);
    assert.equal((await call('GET', '/nothing', undefined, { key: '' })).status, 404);
  });
});
