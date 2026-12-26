import { spawn, type ChildProcess } from 'node:child_process';
import { pbkdf2Sync } from 'node:crypto';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { createServer, type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TEST_DRAGONFLY_URL } from './kv.ts';

/** Real programs, started the way they are in use: the AnyGPT gateway and the platform itself. */

const APP = fileURLToPath(new URL('../..', import.meta.url));
const GATEWAY = fileURLToPath(new URL('../../../api', import.meta.url));
export const PRICING = join(GATEWAY, 'pricing.json');
const TEST_KEY = 'orchestrator-test-key';

export async function freePort(): Promise<number> {
  const server = createServer();
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  await new Promise<void>((resolve) => server.close(() => resolve()));
  return port;
}

export interface Program {
  child: ChildProcess;
  /** What it wrote so far. */
  log: () => string;
  /** Ends it like a service manager does, or at once, as in a crash. */
  end: (signal?: 'SIGTERM' | 'SIGKILL') => Promise<void>;
}

export function program(command: string, args: string[], options: { cwd: string; env: Record<string, string> }): Program {
  const child = spawn(command, args, { cwd: options.cwd, env: { PATH: process.env.PATH!, HOME: process.env.HOME!, ...options.env }, stdio: ['ignore', 'pipe', 'pipe'] });
  let text = '';
  for (const stream of [child.stdout, child.stderr]) stream.on('data', (data) => (text = `${text}${String(data)}`.slice(-200_000)));
  const gone = new Promise<void>((resolve) => child.once('exit', () => resolve()));
  return {
    child,
    log: () => text,
    end: async (signal = 'SIGTERM') => {
      if (child.exitCode === null && child.signalCode === null) child.kill(signal);
      await gone;
    },
  };
}

export async function until<T>(what: string, look: () => Promise<T | undefined | false> | T | undefined | false, timeoutMs = 30_000): Promise<T> {
  const end = Date.now() + timeoutMs;
  let trouble: unknown;
  for (;;) {
    try {
      const found = await look();
      if (found) return found;
    } catch (error) {
      trouble = error;
    }
    if (Date.now() > end) throw new Error(`Waited too long for ${what}${trouble ? `: ${String(trouble)}` : ''}`);
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

/** The AnyGPT gateway with the given upstreams. `models` says which model comes from which. */
export async function startGateway(binary: string, upstreams: Array<{ id: string; url: string; apiKey?: string; models: string[] }>, more: Record<string, string> = {}) {
  const folder = await mkdtemp(join(tmpdir(), 'orch-gateway-'));
  const port = await freePort();
  const file = async (name: string, content: unknown) => {
    await writeFile(join(folder, name), JSON.stringify(content));
    return join(folder, name);
  };
  const user = { userId: 'orchestrator', tokenUsage: 0, requestCount: 0, role: 'user', tier: 'enterprise' };
  const fresh = { response_times: [], errors: 0, consecutive_errors: 0, avg_response_time: null, avg_provider_latency: null, avg_token_speed: null };
  const running = program(binary, [], {
    cwd: GATEWAY,
    env: {
      NODE_ENV: 'test',
      PORT: String(port),
      PORT_RETRY_COUNT: '0',
      CLUSTER_WORKERS: '0',
      DATA_SOURCE_PREFERENCE: 'filesystem',
      DATA_CACHE_TTL_MS: '600000',
      ALLOW_MOCK_PROVIDERS: '1',
      SKIP_ADMIN_KEY_SYNC: '1',
      REDIS_URL: '',
      REDIS_STARTUP_WAIT: '0',
      ANYGPT_RUNTIME_DIR: folder,
      API_PROVIDERS_FILE: await file('providers.json', upstreams.map(({ id, url, apiKey, models }) => ({ id, apiKey: apiKey ?? 'mock-api-key-for-testing', provider_url: url, streamingCompatible: true, models: Object.fromEntries(models.map((model) => [model, { id: model, token_generation_speed: 50, ...fresh }])), avg_response_time: null, avg_provider_latency: null, errors: 0, provider_score: null, disabled: false }))),
      API_KEYS_FILE: await file('keys.json', { [TEST_KEY]: user, [pbkdf2Sync(TEST_KEY, 'anygpt-api', 20_000, 32, 'sha256').toString('hex')]: user }),
      API_MODELS_FILE: await file('models.json', { object: 'list', data: upstreams.flatMap(({ id, models }) => models.map((model) => ({ id: model, object: 'model', created: 1_700_000_000, owned_by: id, providers: 1, throughput: 50, capabilities: ['text', 'tool_calling'] }))) }),
      API_TIERS_FILE: join(GATEWAY, 'tiers.json'),
      ...more,
    },
  });
  const baseUrl = `http://127.0.0.1:${port}/v1`;
  await until('the gateway', async () => {
    if (running.child.exitCode !== null) throw new Error(running.log().slice(-3_000));
    return (await fetch(`${baseUrl}/models`)).ok;
  });
  return { ...running, baseUrl, key: TEST_KEY };
}

/** The platform as its own program. `prefix` decides which data it works on. */
export async function startPlatform(options: { env: Record<string, string>; command?: string; args?: string[]; ready?: boolean; port?: number }) {
  const port = options.port ?? (await freePort());
  const folder = await mkdtemp(join(tmpdir(), 'orch-run-'));
  await mkdir(folder, { recursive: true });
  const env = {
    ORCH_SECRET: 'a-test-secret-that-is-long-enough-0123456789',
    ORCH_ADMIN_KEY: 'orch_test_admin_key_0123456789',
    DRAGONFLY_URL: TEST_DRAGONFLY_URL,
    ANYGPT_PRICING_FILE: PRICING,
    ORCH_POLL_MS: '100',
    ORCH_PORT: String(port),
    ...options.env,
  };
  const running = program(process.execPath, [`${APP}src/main.ts`, options.command ?? 'start', ...(options.args ?? [])], { cwd: folder, env });
  const url = `http://127.0.0.1:${port}`;
  const call = async <T = any>(method: string, path: string, body?: unknown): Promise<T> => {
    const response = await fetch(`${url}${path}`, { method, headers: { authorization: `Bearer ${env.ORCH_ADMIN_KEY}`, ...(body === undefined ? {} : { 'content-type': 'application/json' }) }, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
    const data = await response.json().catch(() => undefined);
    if (!response.ok) throw new Error(`${method} ${path}: ${response.status} ${JSON.stringify(data)}`);
    return data as T;
  };
  if (options.ready ?? true) {
    await until('the platform', () => {
      if (running.child.exitCode !== null) throw new Error(`It stopped: ${running.log().slice(-3_000)}`);
      return running.log().includes('"Ready"');
    });
  }
  return { ...running, url, call, key: env.ORCH_ADMIN_KEY };
}

/** Runs one command of the platform and gives back what it wrote. */
export async function command(name: string, args: string[], env: Record<string, string>): Promise<{ code: number | null; text: string }> {
  const running = await startPlatform({ env, command: name, args, ready: false });
  await new Promise<void>((resolve) => (running.child.exitCode === null ? running.child.once('close', () => resolve()) : resolve()));
  return { code: running.child.exitCode, text: running.log() };
}
