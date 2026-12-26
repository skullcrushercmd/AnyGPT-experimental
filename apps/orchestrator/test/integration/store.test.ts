import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { Store } from '../../src/store/index.ts';
import type { NewRun, RunEvent } from '../../src/store/runs.ts';
import { withLock } from '../../src/store/records.ts';
import { testKv } from '../support/kv.ts';

let kv: Awaited<ReturnType<typeof testKv>>;
let store: Store;

before(async () => {
  kv = await testKv();
  store = new Store(kv, { secret: 'x'.repeat(40), builtinTools: () => ['web.search', 'web.fetch', 'sandbox.exec'] });
});
after(() => kv.wipe());

async function newRun(overrides: Partial<NewRun> = {}): Promise<NewRun> {
  return {
    workflow: 'flow',
    workflowVersion: 1,
    bundleHash: 'h',
    bundle: { workflow: {} as never, agents: {}, workflows: {}, apis: {}, abilities: {}, mcpServers: {}, skills: {} },
    input: 'hi',
    limits: {},
    trigger: 'api',
    maxAttempts: 3,
    traceparent: '00-0-0-01',
    createdBy: 'test',
    ...overrides,
  };
}

describe('definitions', () => {
  it('keeps versions, skips saves that change nothing and spots edits made elsewhere', async () => {
    const first = await store.definitions.save('agent', { name: 'writer', instructions: 'Write' }, 'me');
    assert.equal(first.version, 1);
    assert.equal((await store.definitions.save('agent', { name: 'writer', instructions: 'Write' }, 'me')).version, 1);
    assert.equal((await store.definitions.save('agent', { name: 'writer', instructions: 'Write well' }, 'me', 1)).version, 2);
    await assert.rejects(store.definitions.save('agent', { name: 'writer', instructions: 'Other' }, 'me', 1), /changed by someone else/);
    assert.deepEqual((await store.definitions.versions('agent', 'writer')).map((row) => row.version), [2, 1]);
  });

  it('refuses unknown names and removing something in use', async () => {
    await assert.rejects(store.definitions.save('agent', { name: 'bad', instructions: 'x', tools: ['web.nope'] }, 'me'), /no tool "web.nope"/);
    await store.definitions.save('agent', { name: 'any-web', instructions: 'x', tools: ['web.*'] }, 'me');
    await store.definitions.save('workflow', { name: 'solo', pattern: { type: 'single', agent: 'writer' } }, 'me');
    await assert.rejects(store.definitions.remove('agent', 'writer'), /still used by workflow solo/);
  });

  it('saves a set that refers to itself, and continues numbering after a removal', async () => {
    const saved = await store.definitions.saveAll(
      [
        { kind: 'workflow', spec: { name: 'duo', pattern: { type: 'pipeline', steps: ['one', 'two'] } } },
        { kind: 'agent', spec: { name: 'one', instructions: 'x', team: ['two'], skills: ['care'] } },
        { kind: 'agent', spec: { name: 'two', instructions: 'x' } },
        { kind: 'skill', spec: { name: 'care', description: 'x', guidance: ['Be careful'] } },
      ],
      'me',
    );
    assert.equal(saved.length, 4);
    const { bundle, hash } = await store.definitions.bundle({ workflow: 'duo' });
    assert.deepEqual(Object.keys(bundle.agents).sort(), ['one', 'two']);
    assert.deepEqual(Object.keys(bundle.skills), ['care']);
    assert.equal((await store.definitions.bundle({ workflow: 'duo' })).hash, hash);
    await store.definitions.remove('workflow', 'duo');
    assert.equal((await store.definitions.save('workflow', { name: 'duo', pattern: { type: 'single', agent: 'one' } }, 'me')).version, 2);
  });
});

describe('runs', () => {
  it('goes through the queue once, with priority first', async () => {
    const low = await store.runs.create(await newRun({ workflow: 'order', priority: 0 }));
    const high = await store.runs.create(await newRun({ workflow: 'order', priority: 2 }));
    assert.equal((await store.runs.claim('w1', 5_000))?.id, high.run.id);
    assert.equal((await store.runs.claim('w2', 5_000))?.id, low.run.id);
    assert.equal(await store.runs.claim('w3', 5_000), undefined);
    await store.runs.settle(high.run.id, 'w1', { status: 'succeeded', output: { text: 'done' }, activeMs: 12 });
    await store.runs.settle(low.run.id, 'w2', { status: 'failed', error: { code: 'x', message: 'no' }, activeMs: 5 });
    const done = await store.runs.get(high.run.id);
    assert.equal(done.status, 'succeeded');
    assert.deepEqual(done.output, { text: 'done' });
    assert.equal(done.activeMs, 12);
    assert.deepEqual((await store.runs.list({ workflow: 'order', limit: 10 })).map((run) => run.status).sort(), ['failed', 'succeeded']);
    assert.equal((await store.runs.list({ workflow: 'order', status: ['failed'], limit: 10 })).length, 1);
  });

  it('gives a run to only one of many workers', async () => {
    const ids = new Set<string>();
    for (let i = 0; i < 40; i++) ids.add((await store.runs.create(await newRun({ workflow: 'many' }))).run.id);
    const claimed = (await Promise.all(Array.from({ length: 60 }, (_, i) => store.runs.claim(`w${i}`, 5_000)))).filter(Boolean).map((run) => run!.id);
    assert.equal(claimed.length, 40);
    assert.deepEqual(new Set(claimed), ids);
    for (const [index, id] of claimed.entries()) {
      const owner = (await kv.cmd<string>('HGET', kv.key('run', id), 'owner'))!;
      await store.runs.settle(id, owner, { status: index % 2 ? 'succeeded' : 'cancelled', activeMs: 0 });
    }
  });

  it('keeps to the limit of a workflow and lets others pass', async () => {
    await store.runs.create(await newRun({ workflow: 'narrow', maxConcurrent: 1 }));
    await store.runs.create(await newRun({ workflow: 'narrow', maxConcurrent: 1 }));
    const other = await store.runs.create(await newRun({ workflow: 'wide' }));
    const first = await store.runs.claim('w', 5_000);
    assert.equal(first?.workflow, 'narrow');
    assert.equal((await store.runs.claim('w', 5_000))?.id, other.run.id);
    assert.equal(await store.runs.claim('w', 5_000), undefined);
    await store.runs.settle(first!.id, 'w', { status: 'succeeded', activeMs: 0 });
    const second = await store.runs.claim('w', 5_000);
    assert.equal(second?.workflow, 'narrow');
    await store.runs.settle(second!.id, 'w', { status: 'succeeded', activeMs: 0 });
    await store.runs.settle(other.run.id, 'w', { status: 'succeeded', activeMs: 0 });
  });

  it('hands a run over when its worker goes quiet, and shuts the old worker out', async () => {
    const { run } = await store.runs.create(await newRun({ workflow: 'crash' }));
    assert.equal((await store.runs.claim('dead', 60))?.attempt, 1);
    assert.equal(await store.runs.claim('alive', 5_000), undefined);
    await sleep(90);
    const taken = await store.runs.claim('alive', 5_000);
    assert.equal(taken?.id, run.id);
    assert.equal(taken?.attempt, 2);
    assert.deepEqual(await store.runs.heartbeat(run.id, 'dead', 5_000, 0), { owned: false, cancel: false });
    assert.equal(await store.runs.settle(run.id, 'dead', { status: 'succeeded', activeMs: 0 }), undefined);
    assert.deepEqual(await store.runs.heartbeat(run.id, 'alive', 5_000, 10), { owned: true, cancel: false });
    await store.runs.cancel(run.id);
    assert.deepEqual(await store.runs.heartbeat(run.id, 'alive', 5_000, 10), { owned: true, cancel: true });
    assert.equal((await store.runs.settle(run.id, 'alive', { status: 'cancelled', activeMs: 0 }))?.status, 'cancelled');
    await assert.rejects(store.runs.cancel(run.id), /already finished/);
  });

  it('starts once for the same idempotency key', async () => {
    const one = await store.runs.create(await newRun({ workflow: 'idem', idempotencyKey: 'k1' }));
    const two = await store.runs.create(await newRun({ workflow: 'idem', idempotencyKey: 'k1' }));
    assert.equal(two.run.id, one.run.id);
    assert.equal(two.created, false);
    assert.equal((await store.runs.cancel(one.run.id)).status, 'cancelled');
  });

  it('waits, resumes, retries later and holds until released', async () => {
    const { run } = await store.runs.create(await newRun({ workflow: 'pause', hold: true }));
    assert.equal(await store.runs.claim('w', 5_000), undefined);
    await store.runs.release(run.id);
    await store.runs.claim('w', 5_000);
    await store.runs.settle(run.id, 'w', { status: 'waiting', activeMs: 0 });
    await assert.rejects(store.runs.requeue(run.id, ['failed'], 'retry'), /The run is waiting/);
    assert.equal((await store.runs.requeue(run.id, ['waiting'], 'answers')).resume, 'answers');
    assert.equal((await store.runs.claim('w', 5_000))?.resume, 'answers');
    await store.runs.settle(run.id, 'w', { status: 'queued', error: { code: 'x', message: 'try again' }, delayMs: 80, activeMs: 0 });
    assert.equal(await store.runs.claim('w', 5_000), undefined);
    await sleep(100);
    assert.equal((await store.runs.claim('w', 5_000))?.resume, 'retry');
    await store.runs.settle(run.id, 'w', { status: 'succeeded', activeMs: 0 });
  });

  it('adds up usage without losing small amounts', async () => {
    const { run } = await store.runs.create(await newRun({ workflow: 'usage', hold: true }));
    await Promise.all(Array.from({ length: 50 }, () => store.runs.addUsage(run.id, { modelCalls: 1, inputTokens: 7, costUsd: 0.00000015 })));
    const total = await store.runs.get(run.id);
    assert.equal(total.modelCalls, 50);
    assert.equal(total.inputTokens, 350);
    assert.ok(Math.abs(total.costUsd - 0.0000075) < 1e-12);
  });

  it('saves events in order and streams them live', async () => {
    const { run } = await store.runs.create(await newRun({ workflow: 'events', hold: true }));
    const live: RunEvent[] = [];
    const stop = await store.runs.follow(run.id, (event) => live.push(event));
    for (let i = 0; i < 5; i++) await store.runs.addEvent(run.id, 'step', { i, text: 'a b\nc "d"' });
    await store.runs.publishDelta(run.id, 'n', { text: 'x' });
    await sleep(50);
    await stop();
    const saved = await store.runs.events(run.id);
    assert.deepEqual(saved.map((event) => event.data.i), [0, 1, 2, 3, 4]);
    assert.deepEqual(live.slice(0, 5), saved);
    assert.equal(live[5]?.type, 'delta');
    assert.equal((await store.runs.events(run.id, saved[2]!.id)).length, 2);
  });

  it('clears the index of runs that expired', async () => {
    const { run } = await store.runs.create(await newRun({ workflow: 'old', hold: true }));
    await kv.cmd('DEL', kv.key('run', run.id));
    assert.equal(await store.runs.sweep(Date.now() + 1_000), 1);
    assert.deepEqual(await kv.cmd('ZRANGE', kv.key('runs:w:old'), 0, -1), []);
  });
});

describe('tool journal', () => {
  it('starts each call once', async () => {
    const call = { key: 'a:1', node: 'a', agent: null, tool: 't', args: {} };
    assert.equal(await store.tools.begin('r', call), undefined);
    assert.equal((await store.tools.begin('r', call))?.status, 'started');
    await store.tools.finish('r', { ...call, status: 'succeeded', result: 'ok', startedAt: 1 });
    assert.equal((await store.tools.begin('r', call))?.result, 'ok');
  });
});

describe('questions', () => {
  it('takes one answer', async () => {
    const question = await store.questions.open({
      runId: 'r1', workflow: 'w', interruptId: 'i1', kind: 'tool', node: 'n', agent: null, title: 'Delete it?', details: null,
      options: [{ id: 'allow', description: 'Do it' }, { id: 'deny', description: 'Skip it' }], tool: 't', args: {}, expiresAt: Date.now() - 1,
    });
    assert.deepEqual(await store.questions.overdue(), [question.id]);
    await assert.rejects(store.questions.answer(question.id, { choice: 'maybe', by: 'me' }), /Answer with one of/);
    const answers = await Promise.allSettled([1, 2, 3].map(() => store.questions.answer(question.id, { choice: 'allow', by: 'me' })));
    assert.equal(answers.filter((item) => item.status === 'fulfilled').length, 1);
    assert.deepEqual(await store.questions.pending(), []);
    assert.deepEqual(await store.questions.overdue(), []);
  });
});

describe('secrets, keys and memory', () => {
  it('encrypts secrets', async () => {
    await store.secrets.set('GITHUB_TOKEN', 'value-ü');
    assert.deepEqual(await store.secrets.all(), { GITHUB_TOKEN: 'value-ü' });
    const raw = await kv.cmd<string>('HGET', kv.key('secrets'), 'GITHUB_TOKEN');
    assert.ok(!raw.includes('value'));
    const other = new Store(kv, { secret: 'y'.repeat(40), builtinTools: () => [] });
    await assert.rejects(other.secrets.all(), /ORCH_SECRET/);
  });

  it('keeps the last admin key', async () => {
    const { key, record } = await store.keys.create('main', 'admin', 'system');
    assert.equal((await store.keys.verify(key))?.id, record.id);
    assert.equal(await store.keys.verify(`${key}x`), undefined);
    await assert.rejects(store.keys.revoke(record.id), /last admin key/);
  });

  it('finds the note that fits, and counts repeats', async () => {
    await store.memory.save({ namespace: 'n', text: 'The production database runs on port 6380' });
    await store.memory.save({ namespace: 'n', text: 'Invoices are sent on the first of the month' });
    assert.equal((await store.memory.save({ namespace: 'n', text: 'the production database runs on  port 6380' })).seen, 2);
    const found = await store.memory.search('n', 'which port does the database use');
    assert.match(found[0]!.text, /6380/);
    assert.deepEqual(await store.memory.search('n', 'zebra giraffe'), []);
  });
});

describe('timers and locks', () => {
  it('gives each due item to one taker', async () => {
    await store.scheduleTimers.set('a', Date.now() - 5);
    await store.scheduleTimers.set('later', Date.now() + 60_000);
    const takes = await Promise.all([store.scheduleTimers.take(1_000), store.scheduleTimers.take(1_000)]);
    assert.deepEqual(takes.flat(), ['a']);
  });
  it('lets one in at a time', async () => {
    const results = await Promise.all([1, 2, 3].map(() => withLock(kv, 'l', 1_000, () => sleep(30).then(() => 'in'))));
    assert.equal(results.filter(Boolean).length, 1);
  });
});
