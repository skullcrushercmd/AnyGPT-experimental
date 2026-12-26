import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { Gateway, tooLong, type ChatRequest } from '../../src/gateway/chat.ts';
import { Pricing } from '../../src/gateway/pricing.ts';
import { OPEN_POLICY, Pool } from '../../src/pool/pool.ts';
import { testKv } from '../support/kv.ts';
import { modelServer, type Turn, type WireRequest } from '../support/model.ts';

let kv: Awaited<ReturnType<typeof testKv>>;
let server: Awaited<ReturnType<typeof modelServer>>;
let gateway: Gateway;
let script: (request: WireRequest, count: number) => Turn = () => 'hello';

before(async () => {
  kv = await testKv();
  server = await modelServer((request, count) => script(request, count));
  const pricing = new Pricing(new URL('../../../api/pricing.json', import.meta.url).pathname);
  gateway = new Gateway({ baseUrl: server.baseUrl, apiKey: 'k', pool: new Pool(kv), pricing, timeoutMs: 1_000, retries: 2, policy: async () => OPEN_POLICY });
});
after(async () => {
  await server.close();
  await kv.wipe();
});

const ask = (extra: Partial<ChatRequest> = {}): ChatRequest => ({ models: ['gpt-4'], messages: [{ role: 'user', content: 'Hi' }], owner: 'r', priority: 1, ...extra });

describe('calling models', () => {
  it('streams text and counts the cost from the price list', async () => {
    script = () => ({ text: 'Hello there, this is a longer answer', usage: [1_000_000, 100_000] });
    let live = '';
    const reply = await gateway.chat(ask({ onText: (text) => (live += text) }));
    assert.equal(reply.text, 'Hello there, this is a longer answer');
    assert.equal(live, reply.text);
    assert.equal(reply.costUsd, 36);
    assert.ok(reply.requestId?.startsWith('req-'));
  });

  it('keeps what a model thinks out of its answer', async () => {
    const say = async (text: string) => {
      script = () => text;
      let live = '';
      const reply = await gateway.chat(ask({ onText: (piece) => (live += piece) }));
      assert.equal(live, reply.text);
      return [reply.text, reply.thinking];
    };
    assert.deepEqual(await say('<think>Is it blue? Yes, it is.</think>\n\nIt is blue.'), ['It is blue.', 'Is it blue? Yes, it is.']);
    assert.deepEqual(await say('\n<thinking>one</thinking><think>two</think>{"a":1}'), ['{"a":1}', 'onetwo']);
    // Not thinking, only an answer that has to do with it.
    assert.deepEqual(await say('Put it into <think> and </think>.'), ['Put it into <think> and </think>.', '']);
    assert.deepEqual(await say('<thin'), ['<thin', '']);
    script = () => '<think>Hmm, let me see';
    await assert.rejects(gateway.chat(ask({ models: ['thinker'] })), /thought about it, but gave no answer/);
  });

  it('says so when a conversation does not fit, and does not send it again', async () => {
    for (const error of ['This model\'s maximum context length is 8192 tokens', 'the request exceeds the available context size, try increasing it', 'prompt is too long: 210000 tokens > 200000 maximum']) {
      const from = server.requests.length;
      script = () => ({ status: 500, error });
      await assert.rejects(gateway.chat(ask({ models: [`small-${from}`] })), (thrown) => tooLong(thrown));
      assert.equal(server.requests.length - from, 1);
    }
  });

  it('puts tool calls together from their pieces', async () => {
    script = () => ({ tools: [['web_search', { query: 'a "quoted" thing' }], ['web_fetch', { url: 'https://a.test/x' }]] });
    const reply = await gateway.chat(ask());
    assert.deepEqual(reply.toolCalls.map((call) => [call.name, JSON.parse(call.arguments)]), [
      ['web_search', { query: 'a "quoted" thing' }],
      ['web_fetch', { url: 'https://a.test/x' }],
    ]);
  });

  it('tries again after a hiccup, then turns to the backup model', async () => {
    const from = server.requests.length;
    script = (request) => (request.model === 'flaky' ? { status: 503, error: 'overloaded' } : 'from the backup');
    const reply = await gateway.chat(ask({ models: ['flaky', 'steady'] }));
    assert.equal(reply.model, 'steady');
    assert.deepEqual(server.requests.slice(from).map((request) => request.model), ['flaky', 'flaky', 'steady']);
    assert.equal(reply.tried.length, 2);
  });

  it('skips a model that keeps failing until it has rested', async () => {
    await gateway.chat(ask({ models: ['flaky', 'steady'] }));
    const from = server.requests.length;
    const reply = await gateway.chat(ask({ models: ['flaky', 'steady'] }));
    assert.deepEqual(server.requests.slice(from).map((request) => request.model), ['steady']);
    assert.match(reply.tried[0]!.error, /resting/);
  });

  it('does not repeat a request the model says is wrong, but leaves out a setting it does not know', async () => {
    const from = server.requests.length;
    script = (request) => (request.temperature === undefined ? 'fine' : { status: 400, error: 'Unsupported parameter: temperature' });
    assert.equal((await gateway.chat(ask({ models: ['picky'], temperature: 0.5 }))).text, 'fine');
    assert.equal((await gateway.chat(ask({ models: ['picky'], temperature: 0.5 }))).text, 'fine');
    assert.equal(server.requests.length - from, 3);
    script = () => ({ status: 400, error: 'The conversation is too long' });
    const before = server.requests.length;
    await assert.rejects(gateway.chat(ask({ models: ['strict'] })), /too long/);
    assert.equal(server.requests.length - before, 1);
  });

  it('notices an answer that broke off, one that never comes and one that is empty', async () => {
    script = (_request, count) => (count % 2 ? { cutOff: 'half an ans' } : 'whole');
    if (server.requests.length % 2) script(server.requests[0]!, 0);
    const reply = await gateway.chat(ask({ models: ['m1'] }));
    assert.equal(reply.text, 'whole');
    script = () => ({ text: 'late', delayMs: 1_500 });
    await assert.rejects(gateway.chat(ask({ models: ['slow'] })), /did not finish within 1 seconds/);
    script = () => ({ text: '' });
    await assert.rejects(gateway.chat(ask({ models: ['mute'] })), /answered with nothing/);
  });

  it('stops at once when asked to, and stops trying when the key is wrong', async () => {
    script = () => ({ text: 'late', delayMs: 900 });
    const stop = new AbortController();
    setTimeout(() => stop.abort(new Error('cancelled')), 50);
    await assert.rejects(gateway.chat(ask({ models: ['any'], signal: stop.signal })), /cancelled/);
    script = () => ({ status: 401, error: 'bad key' });
    const from = server.requests.length;
    await assert.rejects(gateway.chat(ask({ models: ['a1', 'b1'] })), /bad key/);
    assert.equal(server.requests.length - from, 1);
  });

  it('lists models and makes embeddings', async () => {
    assert.deepEqual(await gateway.models(), ['model-a', 'model-b']);
    assert.deepEqual(await gateway.embed('e', ['abc', 'a']), [[3, 1, 0], [1, 1, 0]]);
  });
});
