import { setTimeout as sleep } from 'node:timers/promises';
import type { Api, Operation } from '../definitions/schema.ts';
import { render } from '../definitions/template.ts';
import { AppError, errorMessage, invalid } from '../errors.ts';
import { newId, sha256 } from '../ids.ts';
import { script, type Kv } from '../kv/client.ts';
import type { NetGuard } from '../net/guard.ts';
import { http, type HttpReply } from '../net/http.ts';
import { stable } from '../store/definitions.ts';
import { ResourceRefused, restFromHeaders, type Lease, type Policy, type Pool } from './pool.ts';

export interface CallContext {
  owner: string;
  priority: 0 | 1 | 2;
  signal?: AbortSignal;
  maxWaitMs?: number;
}

export interface CallResult {
  status: number;
  ok: boolean;
  /** Parsed JSON when the answer is JSON. */
  data?: unknown;
  text: string;
  truncated: boolean;
  /** `cache`: an earlier answer. `shared`: someone else asked the same just now. */
  from: 'call' | 'cache' | 'shared';
  waitedMs: number;
}

export const isRepeatable = (operation: Operation) => operation.repeatable ?? !['POST', 'PATCH'].includes(operation.method);
export const isRead = (operation: Operation) => ['GET', 'HEAD'].includes(operation.method);
export const isDestructive = (operation: Operation) => operation.destructive ?? operation.method === 'DELETE';
/** Says when a list goes on. Whoever adds up one page of three gets a wrong sum and doesn't notice. */
export function goesOn(data: unknown): string | undefined {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return undefined;
  const root = data as Record<string, unknown>;
  for (const part of [root, root.meta, root.pagination, root.paging, root.pageInfo, root.page_info]) {
    if (!part || typeof part !== 'object') continue;
    const has = part as Record<string, unknown>;
    const page = has.page ?? has.current_page ?? has.currentPage;
    const pages = has.pages ?? has.total_pages ?? has.totalPages ?? has.last_page ?? has.lastPage;
    if (typeof page === 'number' && typeof pages === 'number') {
      if (page < pages) return `This is page ${page} of ${pages}. Read the others too before you count, add up or compare.`;
      continue;
    }
    const token = has.next_cursor ?? has.nextCursor ?? has.nextPageToken ?? has.next_page_token;
    if ([has.has_more, has.hasMore, has.has_next_page, has.hasNextPage].includes(true) || (typeof token === 'string' && token)) return 'The list goes on after this. Read the rest too before you count, add up or compare.';
  }
  return undefined;
}
export const policyOf = (api: Pick<Api, 'limits' | 'share' | 'breaker'>): Policy => ({ limits: api.limits, share: api.share, breaker: api.breaker });
export const resourceOf = (api: Pick<Api, 'name'>) => `api:${api.name}`;

const ATTEMPTS = 3;
/** Longest wait for a turn. After that the caller hears that the API is busy and can do something else. */
const MAX_WAIT_MS = 180_000;
const RETRY_WAIT_MS = 20_000;
const FLIGHT_MS = 5_000;
const DROP_FLIGHT = script(`if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0`);

/** Calls plugged-in APIs. Every call takes a turn in the pool first. */
export class ApiCaller {
  private readonly kv: Kv;
  private readonly pool: Pool;
  private readonly guard: NetGuard;
  private readonly secrets: () => Promise<Record<string, string>>;

  constructor(options: { kv: Kv; pool: Pool; guard: NetGuard; secrets: () => Promise<Record<string, string>> }) {
    this.kv = options.kv;
    this.pool = options.pool;
    this.guard = options.guard;
    this.secrets = options.secrets;
  }

  async call(api: Api, operationId: string, args: Record<string, unknown>, context: CallContext): Promise<CallResult> {
    const operation = api.operations[operationId];
    if (!operation) throw invalid(`The API "${api.name}" has no operation "${operationId}"`);
    const reads = operation.method === 'GET' || operation.method === 'HEAD';
    const keepFor = operation.cacheSeconds ?? (reads ? api.cacheSeconds : 0);
    if (!reads && !keepFor) return this.send(api, operation, args, context);
    return this.shared(`${api.name}/${operationId}/${sha256(stable([api.baseUrl, operation.path, args]))}`, keepFor, context.signal, () => this.send(api, operation, args, context));
  }

  /**
   * One call for everyone who asks the same at the same time, and its answer kept for a while if the API allows that.
   * Only callers who were already waiting get a shared answer, so a read after a write is always fresh.
   */
  private async shared(id: string, keepFor: number, signal: AbortSignal | undefined, send: () => Promise<CallResult>): Promise<CallResult> {
    const flight = this.kv.key('flight', id);
    const kept = this.kv.key('answer', id);
    const token = newId('f');
    const read = async (key: string, from: 'cache' | 'shared') => {
      const saved = await this.kv.cmd<string | null>('GET', key);
      return saved ? { ...(JSON.parse(saved) as CallResult), from, waitedMs: 0 } : undefined;
    };
    for (let round = 0; ; round++) {
      const found = keepFor ? await read(kept, 'cache') : undefined;
      if (found) return found;
      if (await this.kv.cmd('SET', flight, token, 'NX', 'PX', FLIGHT_MS)) break;
      const leader = await this.kv.cmd<string | null>('GET', flight);
      for (let wait = 10; leader; wait = Math.min(wait * 2, 200)) {
        signal?.throwIfAborted();
        const answer = await read(`${flight}:${leader}`, 'shared');
        if (answer) return answer;
        if ((await this.kv.cmd<string | null>('GET', flight)) !== leader) {
          // It ended. Its answer, if there is one, was written before that.
          const last = await read(`${flight}:${leader}`, 'shared');
          if (last) return last;
          break;
        }
        await sleep(wait, undefined, { signal });
      }
    }
    const alive = setInterval(() => void this.kv.cmd('PEXPIRE', flight, FLIGHT_MS).catch(() => undefined), FLIGHT_MS / 3);
    try {
      const result = await send();
      if (result.ok) {
        const text = JSON.stringify(result);
        await this.kv.cmd('SET', `${flight}:${token}`, text, 'PX', 2_000);
        if (keepFor) await this.kv.cmd('SET', kept, text, 'EX', keepFor);
      }
      return result;
    } finally {
      clearInterval(alive);
      await this.kv.run(DROP_FLIGHT, [flight], [token]).catch(() => undefined);
    }
  }

  private async send(api: Api, operation: Operation, args: Record<string, unknown>, context: CallContext): Promise<CallResult> {
    const request = buildRequest(api, operation, args, await this.secrets());
    const costUsd = operation.costUsd ?? api.costUsd;
    let waitedMs = 0;
    /** How the last try ended, for when there is no point in another one. */
    let last: (() => CallResult) | undefined;
    for (let attempt = 1; ; attempt++) {
      let lease: Lease;
      try {
        lease = await this.pool.acquire({
          resource: resourceOf(api),
          policy: policyOf(api),
          owner: context.owner,
          priority: context.priority,
          leaseMs: api.timeoutMs + 10_000,
          costUsd,
          signal: context.signal,
          maxWaitMs: last ? RETRY_WAIT_MS : (context.maxWaitMs ?? MAX_WAIT_MS),
        });
      } catch (error) {
        if (last && error instanceof ResourceRefused) return last();
        throw error;
      }
      waitedMs += lease.waitedMs;
      const started = Date.now();
      let reply: HttpReply;
      try {
        reply = await http(this.guard, { ...request, timeoutMs: api.timeoutMs, maxBytes: api.maxResponseBytes, signal: context.signal });
      } catch (error) {
        const stopped = context.signal?.aborted;
        await lease.release({ result: stopped || (error instanceof AppError && error.status < 500) ? 'neutral' : 'failed', latencyMs: Date.now() - started, error: errorMessage(error) });
        if (stopped || !(error instanceof AppError) || error.status < 500 || !isRepeatable(operation) || attempt >= ATTEMPTS) throw error;
        last = () => {
          throw error;
        };
        await sleep(200 * 2 ** attempt, undefined, { signal: context.signal });
        continue;
      }
      const limited = reply.status === 429;
      const broken = reply.status >= 500;
      const latencyMs = Date.now() - started;
      await lease.release({
        result: broken ? 'failed' : limited ? 'neutral' : 'ok',
        latencyMs,
        restUntil: restFromHeaders(reply.status, reply.headers) ?? (limited ? Date.now() + 1_000 * 2 ** (attempt - 1) : undefined),
        error: broken ? `HTTP ${reply.status}` : undefined,
      });
      const result: CallResult = { ...readReply(reply), waitedMs, from: 'call' };
      // A 429 was not carried out, so it is always safe to send again.
      if (!(limited || (broken && isRepeatable(operation))) || attempt >= ATTEMPTS) return result;
      last = () => result;
      if (broken) await sleep(200 * 2 ** attempt, undefined, { signal: context.signal });
    }
  }

  /** Asks the health address of an API that rests, and ends the rest when it answers again. */
  async checkHealth(api: Api): Promise<boolean> {
    if (!api.health || !api.baseUrl) return true;
    const secrets = await this.secrets();
    try {
      const reply = await http(this.guard, { url: join(api.baseUrl, api.health.path), headers: fill(api.headers, secrets), timeoutMs: Math.min(api.timeoutMs, 15_000), maxBytes: 10_000 });
      if (reply.status >= 400) return false;
    } catch {
      return false;
    }
    await this.pool.wakeUp(resourceOf(api));
    return true;
  }
}

const join = (base: string, path: string) => `${base.replace(/\/+$/, '')}${path}`;

const fill = (values: Record<string, string>, secrets: Record<string, string>) =>
  Object.fromEntries(
    Object.entries(values).map(([name, value]) => {
      for (const [, secret] of value.matchAll(/\{\{\s*secrets\.([A-Z0-9_]+)\s*\}\}/g)) {
        if (!(secret! in secrets)) throw new AppError('missing_secret', `The secret ${secret} is not saved yet`, 400);
      }
      return [name, render(value, { secrets })];
    }),
  );

export function buildRequest(api: Api, operation: Operation, args: Record<string, unknown>, secrets: Record<string, string>) {
  const query = new URLSearchParams(fill(api.query, secrets));
  const headers: Record<string, string> = {};
  const body: Record<string, unknown> = {};
  // Some APIs, such as Telegram's, want the key in the address itself.
  const pattern = fill({ path: operation.path }, secrets).path!;
  const inPath = new Set([...pattern.matchAll(/\{([^}]+)\}/g)].map((match) => match[1]!));
  const byDefault = ['GET', 'HEAD', 'DELETE'].includes(operation.method) ? 'query' : 'body';

  for (const [name, value] of Object.entries(args)) {
    if (value === undefined || value === null || inPath.has(name)) continue;
    const place = operation.in[name] ?? byDefault;
    if (place === 'query') {
      for (const item of Array.isArray(value) ? value : [value]) query.append(name, typeof item === 'object' ? JSON.stringify(item) : String(item));
    } else if (place === 'header') {
      if (/[\r\n]/.test(String(value))) throw invalid(`"${name}" can't hold a line break`);
      headers[name] = String(value);
    } else body[name] = value;
  }
  const path = pattern.replace(/\{([^}]+)\}/g, (_match, name: string) => {
    const value = args[name];
    if (value === undefined || value === null || value === '') throw invalid(`"${name}" is missing`);
    const text = String(value);
    // Encoding leaves dots alone, and "a/../b" would lead somewhere else on the same site.
    if (text === '.' || text === '..') throw invalid(`"${name}" can't be "${text}"`);
    return encodeURIComponent(text);
  });
  const url = new URL(join(api.baseUrl!, path));
  for (const [name, value] of query) url.searchParams.append(name, value);

  // The API's own headers come last, so an argument can never replace the key.
  const all: Record<string, string> = { accept: 'application/json, text/*;q=0.8, */*;q=0.5', ...lower(headers), ...lower(fill(api.headers, secrets)) };
  const only = Object.keys(body);
  let payload: string | undefined;
  if (only.length || ['POST', 'PUT', 'PATCH'].includes(operation.method)) {
    const content = only.length === 1 && only[0] === 'body' ? body.body : body;
    if (operation.bodyType === 'form') {
      payload = new URLSearchParams(Object.entries(content as Record<string, unknown>).map(([name, value]): [string, string] => [name, typeof value === 'object' ? JSON.stringify(value) : String(value)])).toString();
      all['content-type'] ??= 'application/x-www-form-urlencoded';
    } else {
      payload = JSON.stringify(content);
      all['content-type'] ??= 'application/json';
    }
  }
  return { url: url.href, method: operation.method, headers: all, body: payload };
}

const lower = (headers: Record<string, string>) => Object.fromEntries(Object.entries(headers).map(([name, value]) => [name.toLowerCase(), value]));

function readReply(reply: HttpReply): Omit<CallResult, 'from' | 'waitedMs'> {
  const type = reply.headers['content-type'] ?? '';
  const binary = /^(image|audio|video|font)\/|octet-stream|zip|pdf/i.test(type);
  const text = binary ? `[${type.split(';')[0]}, ${reply.body.length} bytes]` : reply.body.toString('utf8');
  let data: unknown;
  if (/json/i.test(type) || /^\s*[[{]/.test(text)) {
    try {
      data = JSON.parse(text);
    } catch {
      // Not JSON after all, or cut off. The text is still there.
    }
  }
  return { status: reply.status, ok: reply.status < 400, text, truncated: reply.truncated, ...(data === undefined ? {} : { data }) };
}
