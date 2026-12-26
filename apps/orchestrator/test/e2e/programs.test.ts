import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { mkdtemp, readdir, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, it } from 'node:test';
import { connectKv } from '../../src/kv/client.ts';
import { scan } from '../../src/store/runs.ts';
import { TEST_DRAGONFLY_URL } from '../support/kv.ts';
import { modelServer, type Turn, type WireRequest } from '../support/model.ts';
import { command, startGateway, startPlatform, until } from '../support/stack.ts';
import { json, webServer } from '../support/web.ts';

/**
 * Everything as separate programs that talk over the network. With ANYGPT_API_BIN every model call goes
 * through the real AnyGPT gateway. Without it, straight to the pretend provider.
 */
const BINARY = process.env.ANYGPT_API_BIN;
const prefix = `e2e-${randomBytes(5).toString('hex')}:`;
const others: string[] = [];

let provider: Awaited<ReturnType<typeof modelServer>>;
let gateway: { baseUrl: string; key: string; end: () => Promise<void>; log?: () => string };
let script: (request: WireRequest) => Turn | Promise<Turn> = () => 'Hello.';
let env: Record<string, string> = {};

before(async () => {
  provider = await modelServer((request) => script(request));
  if (BINARY) gateway = await startGateway(BINARY, [{ id: 'openai-mock', url: `${provider.baseUrl}/chat/completions`, models: ['gpt-4o-mini', 'gpt-5.4'] }]);
  else gateway = { baseUrl: provider.baseUrl, key: 'any', end: async () => undefined };
  env = { ANYGPT_BASE_URL: gateway.baseUrl, ANYGPT_API_KEY: gateway.key, ORCH_KEY_PREFIX: prefix, ORCH_NET_ALLOW: '127.0.0.1', ORCH_LEASE_MS: '2000' };
});
after(async () => {
  await gateway?.end();
  await provider?.close();
  const kv = await connectKv({ url: TEST_DRAGONFLY_URL, prefix, onError: () => undefined });
  for (const each of [prefix, ...others]) {
    const keys = await scan(kv, `${each}*`);
    for (let i = 0; i < keys.length; i += 200) await kv.cmd('DEL', ...keys.slice(i, i + 200));
  }
  await kv.close();
});

const save = (platform: Awaited<ReturnType<typeof startPlatform>>, items: Array<{ kind: string; spec: { name: string } & Record<string, unknown> }>) => platform.call('POST', '/api/definitions', { items });
const run = async (platform: Awaited<ReturnType<typeof startPlatform>>, body: object) => (await platform.call('POST', '/api/runs', { waitMs: 30_000, ...body })).run;
const task = (request: WireRequest) => request.messages.map((message) => message.content ?? '').join('\n');

describe('the platform as a program', () => {
  it('says what is there and what is missing', async () => {
    const { code, text } = await command('check', [], env);
    assert.match(text, /ok +Dragonfly: /);
    if (BINARY) assert.match(text, /ok +AnyGPT: 2 models/);
    else assert.match(text, /wrong +AnyGPT: it has 2 models, but not gpt-4o-mini/);
    assert.match(text, /ok +Prices: \d{3} models/);
    assert.equal(code, BINARY ? 0 : 1);
  });

  // AnyGPT speaks to the first one's maker in the older way, and to the second one's in the newer way.
  for (const model of ['gpt-4o-mini', 'gpt-5.4']) {
    it(`runs an agent with tools on ${model} through the gateway, and counts what it cost`, async () => {
      const platform = await startPlatform({ env });
      const output = { type: 'json', schema: { type: 'object', properties: { color: { type: 'string' } }, required: ['color'], additionalProperties: false } };
      try {
        await save(platform, [
          { kind: 'agent', spec: { name: 'keeper', instructions: 'Keep notes.', tools: ['memory.save', 'memory.search'], model, output } },
          { kind: 'agent', spec: { name: 'former', instructions: 'Fill in the form.', model, output } },
        ]);
        script = (request) => {
          const results = request.messages.filter((message) => message.role === 'tool').length;
          if (results === 0) return { tools: [['memory_save', { text: 'The door is green' }], ['memory_search', { query: 'door' }]], usage: [1_000, 100] };
          return { text: '{"color":"green"}', usage: [2_000, 50] };
        };
        const before = provider.requests.length;
        const ended = await run(platform, { agent: 'keeper', input: 'Remember that the door is green' });
        assert.equal(ended.status, 'succeeded', `${JSON.stringify(ended.error)}\n${gateway.log?.().slice(-6_000)}`);
        assert.deepEqual(ended.output.data, { color: 'green' });
        assert.equal(ended.inputTokens, 3_000);
        assert.equal(ended.outputTokens, 150);
        const price = await import('../../../api/pricing.json', { with: { type: 'json' } }).then((file) => (file.default.models as unknown as Record<string, { input: number; output: number }>)[model]!);
        assert.ok(Math.abs(ended.costUsd - (3_000 * price.input + 150 * price.output) / 1e6) < 1e-9, `${ended.costUsd}`);
        const sent = provider.requests.slice(before);
        assert.equal(sent.length, 2);
        assert.equal(sent[1]!.messages.filter((message) => message.role === 'tool' && message.tool_call_id).length, 2);
        assert.ok(sent[0]!.tools!.some((tool) => tool.function.name === 'memory_save' && (tool.function.parameters.required as string[]).includes('text')));

        script = () => '{"color":"red"}';
        assert.deepEqual((await run(platform, { agent: 'former', input: 'Red' })).output.data, { color: 'red' });
        assert.deepEqual(provider.requests.at(-1)!.response_format?.json_schema.schema.required, ['color']);
      } finally {
        await platform.end();
      }
      assert.equal(platform.child.exitCode, 0, platform.log().slice(-1_000));
    });
  }

  it('is a model for other apps, streamed or not', async () => {
    const platform = await startPlatform({ env });
    try {
      script = (request) => `You said: ${request.messages.at(-1)!.content}`;
      await save(platform, [
        { kind: 'agent', spec: { name: 'echo', instructions: 'Repeat.' } },
        { kind: 'workflow', spec: { name: 'echo', exposeAsModel: true, pattern: { type: 'pipeline', steps: [{ agent: 'echo', prompt: '{{input}}' }] } } },
      ]);
      const ask = async (baseUrl: string, key: string, stream: boolean) => {
        const response = await fetch(`${baseUrl}/chat/completions`, { method: 'POST', headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' }, body: JSON.stringify({ model: 'workflow/echo', stream, messages: [{ role: 'user', content: 'good morning' }] }) });
        const text = await response.text();
        assert.equal(response.status, 200, text);
        return text;
      };
      const both = async (baseUrl: string, key: string) => {
        assert.equal((JSON.parse(await ask(baseUrl, key, false)) as { choices: Array<{ message: { content: string } }> }).choices[0]!.message.content, 'You said: good morning');
        const text = await ask(baseUrl, key, true);
        const pieces = [...text.matchAll(/^data: (\{.*\})$/gm)].map(([, data]) => (JSON.parse(data!) as { choices?: Array<{ delta?: { content?: string } }> }).choices?.[0]?.delta?.content ?? '');
        assert.equal(pieces.join(''), 'You said: good morning', text);
        assert.match(text, /data: \[DONE\]\s*$/);
      };
      await both(`${platform.url}/v1`, platform.key);
      if (BINARY) {
        // Put into AnyGPT as a provider, a workflow can be picked wherever AnyGPT's models can.
        const front = await startGateway(BINARY, [{ id: 'openai-orchestrator', url: `${platform.url}/v1/chat/completions`, apiKey: platform.key, models: ['workflow/echo'] }]);
        try {
          await both(front.baseUrl, front.key).catch((error: Error) => Promise.reject(new Error(`${error.message}\n${front.log().slice(-4_000)}`)));
        } finally {
          await front.end();
        }
      }
    } finally {
      await platform.end();
    }
  });

  it('takes the example from the README', async () => {
    const [, example] = /```yaml\n([\s\S]*?)```/.exec(await readFile(new URL('../../README.md', import.meta.url), 'utf8'))!;
    const file = join(await mkdtemp(join(tmpdir(), 'orch-apply-')), 'example.yaml');
    await writeFile(file, example!);
    const { code, text } = await command('apply', [file], env);
    assert.equal(code, 0, text);
    assert.match(text, /workflow brief is at version 1/);
  });

  it('goes on after a crash without doing anything twice', async () => {
    const steps: string[] = [];
    let hold: (() => void) | undefined;
    let held = false;
    script = async (request) => {
      const step = /Step (\w+)/.exec(task(request))![1]!;
      const results = request.messages.filter((message) => message.role === 'tool').length;
      steps.push(`${step}${results}`);
      if (step === 'one' && results === 0) return { tools: [[request.tools![0]!.function.name, { item: 'lamp' }]] };
      if (step === 'two' && !held) {
        held = true;
        await new Promise<void>((resolve) => (hold = resolve));
      }
      return `Done ${step}`;
    };
    let orders = 0;
    const shop = await webServer((_request, response) => json(response, { order: ++orders }));
    const first = await startPlatform({ env });
    let second: typeof first | undefined;
    try {
      await save(first, [
        { kind: 'api', spec: { name: 'shop', baseUrl: shop.url, operations: { order: { description: 'Order', method: 'POST', path: '/orders' } } } },
        { kind: 'agent', spec: { name: 'buyer', instructions: 'Buy.', tools: ['api:shop/order'], rules: [{ tool: '*', action: 'allow' }] } },
        { kind: 'workflow', spec: { name: 'buy', pattern: { type: 'pipeline', steps: [{ agent: 'buyer', prompt: 'Step one' }, { agent: 'buyer', prompt: 'Step two' }, { agent: 'buyer', prompt: 'Step three' }] } } },
      ]);
      const { run: started } = await first.call('POST', '/api/runs', { workflow: 'buy', input: '' });
      await until('step two', () => held);
      await first.end('SIGKILL');
      second = await startPlatform({ env });
      hold?.();
      const ended = await until('the end', async () => {
        const { run: now } = await second!.call('GET', `/api/runs/${started.id}`);
        return ['succeeded', 'failed'].includes(now.status) && now;
      });
      assert.equal(ended.status, 'succeeded', JSON.stringify(ended.error));
      assert.equal(orders, 1, 'the order went out once');
      assert.deepEqual(steps, ['one0', 'one1', 'two0', 'two0', 'three0'], 'only the step that was cut off asked again');
    } finally {
      hold?.();
      await first.end('SIGKILL');
      await second?.end();
      await shop.close();
    }
  });

  it('shares an API between two programs without going over its limits, under load', async () => {
    let now = 0;
    let most = 0;
    let calls = 0;
    const api = await webServer(async (_request, response) => {
      most = Math.max(most, ++now);
      calls++;
      await new Promise((resolve) => setTimeout(resolve, 15));
      now--;
      json(response, { n: calls });
    });
    script = (request) => (request.messages.some((message) => message.role === 'tool') ? 'Done' : { tools: [[request.tools![0]!.function.name, { n: 1 }]] });
    const env2 = { ...env, ORCH_WORKER_CONCURRENCY: '16' };
    const [one, two] = await Promise.all([startPlatform({ env: { ...env2, ORCH_WORKER_ID: 'one' } }), startPlatform({ env: { ...env2, ORCH_WORKER_ID: 'two' } })]);
    try {
      await save(one, [
        { kind: 'api', spec: { name: 'store', baseUrl: api.url, operations: { add: { description: 'Add', method: 'POST', path: '/add' } }, limits: { concurrent: 5 } } },
        { kind: 'agent', spec: { name: 'adder', instructions: 'Add.', tools: ['api:store/add'], rules: [{ tool: '*', action: 'allow' }] } },
        { kind: 'workflow', spec: { name: 'add', pattern: { type: 'pipeline', steps: [{ agent: 'adder', prompt: '{{input}}' }] } } },
      ]);
      const total = 200;
      const begun = performance.now();
      for (let i = 0; i < total; i += 25) await Promise.all(Array.from({ length: 25 }, (_, j) => (j % 2 ? one : two).call('POST', '/api/runs', { workflow: 'add', input: `${i + j}` })));
      const counts = await until('all runs', async () => {
        const { runs } = await one.call('GET', '/api/runs?workflow=add&limit=200');
        const ended = runs.filter((each: { status: string }) => each.status === 'succeeded' || each.status === 'failed');
        return ended.length === total && ended;
      }, 50_000);
      const seconds = (performance.now() - begun) / 1_000;
      assert.equal(counts.filter((each: { status: string }) => each.status === 'succeeded').length, total, JSON.stringify(counts.find((each: { status: string }) => each.status === 'failed')));
      assert.equal(calls, total);
      assert.ok(most <= 5, `${most} calls at once`);
      const lines = [one, two].map((each) => each.log().split('\n').filter((line) => /"level":"(warn|error)"/.test(line)));
      console.log(`${total} runs with ${total * 2} model calls and ${total} API calls in ${seconds.toFixed(1)} s, at most ${most} API calls at once`);
      assert.deepEqual(lines, [[], []]);
    } finally {
      await Promise.all([one.end(), two.end()]);
      await api.close();
    }
  });

  it('sends traces and metrics to an OpenTelemetry collector', { skip: process.env.E2E_NO_OTEL === '1' }, async () => {
    const spans: Array<{ name: string; traceId: string; attributes: Array<{ key: string }> }> = [];
    const metrics = new Set<string>();
    const collector = await webServer((request, response) => {
      const body = JSON.parse(request.body);
      for (const resource of body.resourceSpans ?? []) for (const scope of resource.scopeSpans) spans.push(...scope.spans);
      for (const resource of body.resourceMetrics ?? []) for (const scope of resource.scopeMetrics) for (const metric of scope.metrics) metrics.add(metric.name);
      json(response, {});
    });
    script = () => 'Fine.';
    const platform = await startPlatform({ env: { ...env, OTEL_EXPORTER_OTLP_ENDPOINT: collector.url, OTEL_EXPORTER_OTLP_PROTOCOL: 'http/json', OTEL_METRIC_EXPORT_INTERVAL: '1000', OTEL_METRIC_EXPORT_TIMEOUT: '900', OTEL_BSP_SCHEDULE_DELAY: '200' } });
    try {
      await save(platform, [{ kind: 'agent', spec: { name: 'plain', instructions: 'Talk.' } }]);
      const parent = `00-${randomBytes(16).toString('hex')}-${randomBytes(8).toString('hex')}-01`;
      const response = await fetch(`${platform.url}/api/runs`, { method: 'POST', headers: { authorization: `Bearer ${platform.key}`, 'content-type': 'application/json', traceparent: parent }, body: JSON.stringify({ agent: 'plain', input: 'Hi', waitMs: 20_000 }) });
      assert.equal(((await response.json()) as any).run.status, 'succeeded');
      const trace = parent.split('-')[1];
      await until('the spans', () => spans.some((span) => span.traceId === trace && /^chat /.test(span.name)) && spans.some((span) => /^invoke_agent /.test(span.name)));
      await until('the metrics', () => metrics.has('orch.queue.depth') && [...metrics].some((name) => name.startsWith('gen_ai.client.')));
      const chat = spans.find((span) => span.traceId === trace && /^chat /.test(span.name))!;
      const keys = chat.attributes.map((attribute) => attribute.key);
      assert.ok(keys.includes('gen_ai.request.model') && keys.includes('gen_ai.usage.input_tokens'), keys.join(' '));
      assert.ok(!JSON.stringify(spans).includes('Fine.'), 'answers stay out of traces unless asked for');
    } finally {
      await platform.end();
      await collector.close();
    }
  });

  it('brings a backup back into an empty store', async () => {
    const folder = await mkdtemp(join(tmpdir(), 'orch-backup-'));
    const made = await command('backup', [], { ...env, ORCH_BACKUP_DIR: folder });
    assert.equal(made.code, 0, made.text);
    const [file] = await readdir(folder);
    const fresh = `e2e-${randomBytes(5).toString('hex')}:`;
    others.push(fresh);
    const back = await command('restore', [join(folder, file!)], { ...env, ORCH_KEY_PREFIX: fresh });
    assert.match(back.text, /Brought back \d+ entries/);
    const platform = await startPlatform({ env: { ...env, ORCH_KEY_PREFIX: fresh } });
    try {
      const workflows = await platform.call('GET', '/api/definitions/workflow');
      assert.ok(workflows.items.some((each: { name: string }) => each.name === 'buy'));
      const { runs } = await platform.call('GET', '/api/runs?limit=200');
      assert.ok(runs.length > 100);
      script = () => 'Still here';
      assert.equal((await run(platform, { agent: 'plain-again', input: '' }).catch(() => undefined)), undefined);
      assert.equal((await run(platform, { workflow: 'echo', input: 'x' })).output.text, 'Still here');
    } finally {
      await platform.end();
    }
    const again = await command('restore', [join(folder, file!)], { ...env, ORCH_KEY_PREFIX: fresh });
    assert.equal(again.code, 1, 'a store that holds something is left alone');
  });
});
