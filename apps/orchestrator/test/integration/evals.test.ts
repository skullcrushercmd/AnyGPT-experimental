import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import type { Tool } from '../../src/engine/tool.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';

let t: TestPlatform;
let sent = 0;
const post: Tool = {
  name: 'shop.refund',
  description: 'Pay money back',
  parameters: { type: 'object', properties: { order: { type: 'string' } }, required: ['order'] },
  run: async () => {
    sent++;
    return { text: 'paid' };
  },
};

before(async () => {
  t = await testPlatform({ extraTools: [post] });
});
after(() => t.close());

/** Works on runs and grades them until nothing is left to do. */
async function settle(work: () => Promise<unknown>): Promise<void> {
  for (let round = 0; round < 40; round++) {
    await work();
    const next = await t.platform.store.runs.claim('w1', 5_000);
    if (next) await t.executor().execute(next);
    await t.platform.evals.tick();
    const open = (await t.platform.store.evalRuns.list()).some((run) => run.status === 'running');
    if (!next && !open && round > 2) return;
  }
}

describe('test sets', () => {
  it('grades answers, and only practises what would change something', async () => {
    await t.save({ kind: 'agent', spec: { name: 'clerk', instructions: 'Help customers.', tools: ['shop.refund'] } });
    await t.platform.evals.save(
      {
        name: 'refunds',
        agent: 'clerk',
        cases: [
          { id: 'pays', input: 'Refund order 7', checks: [{ type: 'contains', value: 'refunded' }, { type: 'expression', value: 'calls[0].tool == "shop.refund" && calls[0].args.order == "7"' }, { type: 'judge', value: 'Says that the money is on its way', minScore: 7 }] },
          { id: 'polite', input: 'Hello', checks: [{ type: 'not_contains', value: 'refund' }] },
        ],
      },
      'test',
    );
    t.say((request) => {
      if (request.model === 'judge') return JSON.stringify({ reason: 'Clear', score: 9 });
      if (request.messages.at(-1)?.role === 'tool') return 'Order 7 is refunded';
      return request.messages.some((message) => String(message.content).includes('order 7')) ? { tools: [['shop_refund', { order: '7' }]] } : 'Your refund is coming';
    });
    const started = await t.platform.evals.start('refunds', { by: 'test' });
    await settle(async () => undefined);
    const done = (await t.platform.store.evalRuns.find(started.id))!;
    assert.equal(done.status, 'finished');
    assert.deepEqual(done.results.map(({ caseId, passed, score }) => ({ caseId, passed, score })), [
      { caseId: 'pays', passed: true, score: 9 },
      { caseId: 'polite', passed: false, score: null },
    ]);
    assert.equal(done.passed, false);
    assert.equal(done.passRate, 0.5);
    assert.equal(sent, 0, 'a test never really pays');
  });

  it('refuses tests that can not work', async () => {
    const wrong = (checks: unknown) => t.platform.evals.save({ name: 'x', agent: 'clerk', cases: [{ id: 'a', input: 1, checks }] }, 'test');
    await assert.rejects(wrong([{ type: 'matches', value: '(' }]), /Case "a"/);
    await assert.rejects(wrong([{ type: 'expression', value: 'text ==' }]), /Case "a"/);
    await assert.rejects(t.platform.evals.save({ name: 'x', cases: [{ id: 'a', input: 1, checks: [{ type: 'equals', value: '1' }] }] }, 'test'), /one workflow or one agent/);
  });
});

describe('the cheapest model that passes', () => {
  it('tests from cheap to dear, takes the first that passes, and replaces it when it disappoints', async () => {
    await t.save(
      { kind: 'agent', spec: { name: 'sorter', instructions: 'Sort it.', model: 'auto', candidates: ['tiny', 'middle', 'large'], output: { type: 'json', schema: { type: 'object', properties: { kind: { type: 'string', enum: ['bill', 'spam'] } }, required: ['kind'] } } } },
      { kind: 'workflow', spec: { name: 'sort', pattern: { type: 'single', agent: 'sorter' } } },
    );
    const good: Record<string, boolean> = { tiny: false, middle: true, large: true };
    t.say((request) => (good[request.model] ? '{"kind":"bill"}' : 'it looks like a bill to me'));
    assert.deepEqual((await t.platform.models.choose('sorter', ['tiny', 'middle', 'large']))[0], 'large', 'untested, so the safest guess');

    await t.platform.evals.save({ name: 'sorting', agent: 'sorter', cases: [{ id: 'bill', input: 'Pay 20 by Friday', checks: [{ type: 'expression', value: 'data.kind == "bill"' }] }] }, 'test');
    await settle(() => t.platform.models.tick());
    const choice = (await t.platform.store.modelChoices.find('sorter'))!;
    assert.equal(choice.state, 'ready');
    assert.equal(choice.results.tiny?.passed, false);
    assert.equal(choice.results.middle?.passed, true);
    assert.equal(choice.results.large, undefined, 'no money spent on testing the dear one');
    t.model.requests.length = 0;
    const run = await t.work(await t.start('sort', 'Pay 30'));
    assert.equal(run.status, 'succeeded');
    assert.equal(t.model.requests[0]!.model, 'middle');

    // In real work it starts to fail. Each run is still saved by the dearer model.
    good.middle = false;
    for (let i = 0; i < 3; i++) assert.equal((await t.work(await t.start('sort', `Pay ${i}`))).status, 'succeeded');
    const after = (await t.platform.store.modelChoices.find('sorter'))!;
    assert.deepEqual(after.dropped, ['middle']);
    assert.equal(after.state, 'testing');
    await settle(() => t.platform.models.tick());
    assert.deepEqual((await t.platform.models.choose('sorter', ['tiny', 'middle', 'large']))[0], 'large');
  });
});
