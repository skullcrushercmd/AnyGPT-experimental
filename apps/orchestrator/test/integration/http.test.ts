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
    assert.equal((await stop(server.url)).status, 200);
    const [hash, until] = headers.cookie.split('=')[1]!.split('.');
    assert.equal((await call('GET', '/api/overview', undefined, { key: '', headers: { cookie: `orch_session=${hash}.${Number(until) + 9}.xx` } })).status, 401);
  });

  it('slows down someone who tries out keys', async () => {
    let last = 0;
    for (let i = 0; i < 12; i++) last = (await call('POST', '/api/session', { key: `guess-${i}` }, { key: '' })).status;
    assert.equal(last, 429);
    // A right key given with a request is stopped too, until the pause is over. Wait it out by asking as someone else would.
    await new Promise((resolve) => setTimeout(resolve, 10));
  });
});
