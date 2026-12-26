import type { Limits } from '../definitions/schema.ts';
import { AppError, conflict, notFound } from '../errors.ts';
import { newId } from '../ids.ts';
import { pairs, parse, script, type Arg, type Kv } from '../kv/client.ts';
import type { Bundle } from './definitions.ts';

export type RunStatus = 'queued' | 'running' | 'waiting' | 'succeeded' | 'failed' | 'cancelled';
export const RUN_STATUSES: RunStatus[] = ['queued', 'running', 'waiting', 'succeeded', 'failed', 'cancelled'];
export const isFinished = (status: RunStatus) => status === 'succeeded' || status === 'failed' || status === 'cancelled';

export type Trigger = 'api' | 'web' | 'chat' | 'editor' | 'schedule' | 'webhook' | 'monitor' | 'eval' | 'fork' | 'care' | 'builder';

/** How a worker enters the graph when it picks the run up again. */
export type Resume = 'answers' | 'retry';

export interface Usage {
  modelCalls: number;
  toolCalls: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface RunError {
  code: string;
  message: string;
  node?: string;
}

/** Set when the run is created, never changed. */
export interface RunSpec {
  id: string;
  workflow: string;
  workflowVersion: number | null;
  bundleHash: string;
  input: unknown;
  history: ChatTurn[];
  limits: Limits;
  trigger: Trigger;
  triggerRef: string | null;
  parentRunId: string | null;
  metadata: Record<string, unknown>;
  priority: 0 | 1 | 2;
  maxAttempts: number;
  traceparent: string;
  createdBy: string;
  createdAt: number;
}

export interface Run extends RunSpec, Usage {
  status: RunStatus;
  attempt: number;
  cancelRequested: boolean;
  resume: Resume | null;
  output: { text: string; data?: unknown } | null;
  error: RunError | null;
  activeMs: number;
  startedAt: number | null;
  finishedAt: number | null;
  updatedAt: number;
}

export interface NewRun extends Partial<Pick<RunSpec, 'history' | 'triggerRef' | 'parentRunId' | 'metadata' | 'priority'>> {
  workflow: string;
  workflowVersion: number | null;
  bundleHash: string;
  bundle: Bundle;
  input: unknown;
  limits: Limits;
  trigger: Trigger;
  maxAttempts: number;
  maxConcurrent?: number;
  traceparent: string;
  createdBy: string;
  idempotencyKey?: string;
  /** Keep it out of the queue until `release` is called. */
  hold?: boolean;
}

export interface RunEvent {
  id: string;
  at: number;
  type: string;
  node: string | null;
  data: Record<string, unknown>;
}

const NANO = 1e9;
const IDEMPOTENCY_TTL_S = 7 * 86_400;

// Moving a run between states keeps three things in step: the status, the index per status, and the queue.
const MOVE = `
local function move(run, id, prefix, status)
  local old = redis.call('HGET', run, 'status')
  local created = redis.call('HGET', run, 'createdAt')
  if old then redis.call('ZREM', prefix .. 'runs:s:' .. old, id) end
  redis.call('ZADD', prefix .. 'runs:s:' .. status, created, id)
  redis.call('HSET', run, 'status', status)
end
`;

const CREATE = script(
  `${MOVE}
if ARGV[5] ~= '' then
  local existing = redis.call('GET', ARGV[5])
  if existing then return {0, existing} end
  redis.call('SET', ARGV[5], ARGV[1], 'EX', ${IDEMPOTENCY_TTL_S})
end
local prefix, id, created = ARGV[2], ARGV[1], ARGV[3]
redis.call('HSET', KEYS[1], 'spec', ARGV[4], 'createdAt', created, 'updatedAt', created, 'workflow', ARGV[6], 'maxConcurrent', ARGV[7], 'priority', ARGV[8], 'attempt', 0)
move(KEYS[1], id, prefix, 'queued')
redis.call('ZADD', prefix .. 'runs', created, id)
redis.call('ZADD', prefix .. 'runs:w:' .. ARGV[6], created, id)
if ARGV[9] ~= '' then redis.call('ZADD', prefix .. 'runs:t:' .. ARGV[9], created, id) end
if ARGV[10] ~= '1' then
  redis.call('ZADD', prefix .. 'queue:' .. ARGV[8], created, id)
  redis.call('PUBLISH', prefix .. 'queue', id)
end
return {1, id}
`,
  { dynamic: true },
);

/** Takes a run whose worker died, or else the next one that is due and within its workflow's limit. */
const CLAIM = script(
  `${MOVE}
local prefix, now, owner, lease = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local function take(id, workflow)
  local run = prefix .. 'run:' .. id
  redis.call('SADD', prefix .. 'active:' .. workflow, id)
  redis.call('ZADD', prefix .. 'leases', lease, id)
  move(run, id, prefix, 'running')
  redis.call('HSETNX', run, 'startedAt', now)
  redis.call('HINCRBY', run, 'attempt', 1)
  redis.call('HSET', run, 'owner', owner, 'updatedAt', now)
  return id
end
for _, id in ipairs(redis.call('ZRANGEBYSCORE', prefix .. 'leases', '-inf', now, 'LIMIT', 0, 20)) do
  local workflow = redis.call('HGET', prefix .. 'run:' .. id, 'workflow')
  if workflow then return take(id, workflow) end
  redis.call('ZREM', prefix .. 'leases', id)
end
for priority = 2, 0, -1 do
  local queue = prefix .. 'queue:' .. priority
  for _, id in ipairs(redis.call('ZRANGEBYSCORE', queue, '-inf', now, 'LIMIT', 0, 100)) do
    local fields = redis.call('HMGET', prefix .. 'run:' .. id, 'workflow', 'maxConcurrent')
    if not fields[1] then
      redis.call('ZREM', queue, id)
    else
      local limit = tonumber(fields[2] or '0') or 0
      if limit == 0 or redis.call('SCARD', prefix .. 'active:' .. fields[1]) < limit then
        redis.call('ZREM', queue, id)
        return take(id, fields[1])
      end
    end
  end
end
return false
`,
  { dynamic: true },
);

const HEARTBEAT = script(`
if redis.call('HGET', KEYS[1], 'owner') ~= ARGV[2] then return -1 end
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[1])
redis.call('HINCRBY', KEYS[1], 'activeMs', ARGV[4])
return tonumber(redis.call('HGET', KEYS[1], 'cancel') or '0')
`);

const SETTLE = script(
  `${MOVE}
local run, prefix, id, owner, status, now = KEYS[1], ARGV[1], ARGV[2], ARGV[3], ARGV[4], ARGV[5]
if redis.call('HGET', run, 'owner') ~= owner then return 0 end
redis.call('HDEL', run, 'owner', 'resume', 'error')
redis.call('ZREM', prefix .. 'leases', id)
redis.call('SREM', prefix .. 'active:' .. redis.call('HGET', run, 'workflow'), id)
redis.call('HINCRBY', run, 'activeMs', ARGV[6])
if ARGV[7] ~= '' then redis.call('HSET', run, 'output', ARGV[7]) end
if ARGV[8] ~= '' then redis.call('HSET', run, 'error', ARGV[8]) end
if status == 'queued' then
  redis.call('HSET', run, 'resume', 'retry')
  if ARGV[10] == '1' then redis.call('HSET', run, 'attempt', 0) end
  redis.call('ZADD', prefix .. 'queue:' .. redis.call('HGET', run, 'priority'), ARGV[9], id)
elseif status == 'waiting' then
  redis.call('HSET', run, 'attempt', 0)
else
  redis.call('HSET', run, 'finishedAt', now)
end
redis.call('HSET', run, 'updatedAt', now)
move(run, id, prefix, status)
redis.call('PUBLISH', prefix .. 'queue', '')
return 1
`,
  { dynamic: true },
);

const REQUEUE = script(
  `${MOVE}
local run, prefix, id, resume, now = KEYS[1], ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local status = redis.call('HGET', run, 'status')
local allowed = false
for i = 5, #ARGV do if ARGV[i] == status then allowed = true end end
if not allowed then return status end
redis.call('HDEL', run, 'error', 'cancel', 'finishedAt')
redis.call('HSET', run, 'resume', resume, 'attempt', 0, 'updatedAt', now)
move(run, id, prefix, 'queued')
redis.call('ZADD', prefix .. 'queue:' .. redis.call('HGET', run, 'priority'), now, id)
redis.call('PUBLISH', prefix .. 'queue', id)
return 'queued'
`,
  { dynamic: true },
);

const CANCEL = script(
  `${MOVE}
local run, prefix, id, now = KEYS[1], ARGV[1], ARGV[2], ARGV[3]
local status = redis.call('HGET', run, 'status')
if status == 'running' then
  redis.call('HSET', run, 'cancel', 1, 'updatedAt', now)
  redis.call('PUBLISH', prefix .. 'cancel', id)
  return 'running'
end
if status == 'queued' or status == 'waiting' then
  redis.call('ZREM', prefix .. 'queue:' .. redis.call('HGET', run, 'priority'), id)
  redis.call('HSET', run, 'finishedAt', now, 'updatedAt', now, 'error', ARGV[4])
  move(run, id, prefix, 'cancelled')
  return 'cancelled'
end
if status then return 'finished' end
return 'missing'
`,
  { dynamic: true },
);

const EVENT = script(`
local id = redis.call('XADD', KEYS[1], 'MAXLEN', '~', 20000, '*', 'e', ARGV[1])
redis.call('PUBLISH', ARGV[2], id .. ' ' .. ARGV[1])
return id
`);

export class RunStore {
  private readonly kv: Kv;

  constructor(kv: Kv) {
    this.kv = kv;
  }

  private runKey = (id: string) => this.kv.key('run', id);

  async create(run: NewRun): Promise<{ run: Run; created: boolean }> {
    await this.kv.cmd('SET', this.kv.key('bundle', run.bundleHash), JSON.stringify(run.bundle), 'NX');
    const id = newId('run');
    const spec: RunSpec = {
      id,
      workflow: run.workflow,
      workflowVersion: run.workflowVersion,
      bundleHash: run.bundleHash,
      input: run.input ?? null,
      history: run.history ?? [],
      limits: run.limits,
      trigger: run.trigger,
      triggerRef: run.triggerRef ?? null,
      parentRunId: run.parentRunId ?? null,
      metadata: run.metadata ?? {},
      priority: run.priority ?? 1,
      maxAttempts: run.maxAttempts,
      traceparent: run.traceparent,
      createdBy: run.createdBy,
      createdAt: Date.now(),
    };
    const [created, stored] = await this.kv.run<[number, string]>(
      CREATE,
      [this.runKey(id)],
      [
        id,
        this.kv.prefix,
        spec.createdAt,
        JSON.stringify(spec),
        run.idempotencyKey ? this.kv.key('idem', run.idempotencyKey) : '',
        run.workflow,
        run.maxConcurrent ?? 0,
        spec.priority,
        run.triggerRef ? `${run.trigger}:${run.triggerRef}` : '',
        run.hold ? '1' : '0',
      ],
    );
    return { run: await this.get(stored), created: created === 1 };
  }

  /** Puts a held run in the queue. */
  async release(id: string): Promise<void> {
    const run = await this.get(id);
    await this.kv.cmd('ZADD', this.kv.key('queue', String(run.priority)), Date.now(), id);
    await this.kv.publish('queue', id);
  }

  async find(id: string): Promise<Run | undefined> {
    const fields = pairs(await this.kv.cmd('HGETALL', this.runKey(id)));
    return fields.spec ? toRun(fields) : undefined;
  }

  async get(id: string): Promise<Run> {
    const run = await this.find(id);
    if (!run) throw notFound('The run');
    return run;
  }

  async bundle(hash: string): Promise<Bundle> {
    const text = await this.kv.cmd<string | null>('GET', this.kv.key('bundle', hash));
    if (!text) throw new AppError('internal_error', 'The definitions this run started with are missing', 500);
    return JSON.parse(text) as Bundle;
  }

  /** Newest first. `before` is the last id of the page before. */
  async list(filter: { status?: RunStatus[]; workflow?: string; trigger?: string; before?: string; limit: number }): Promise<Run[]> {
    const before = filter.before ? await this.find(filter.before) : undefined;
    const max = before ? `(${before.createdAt}` : '+inf';
    const wanted = (run: Run) =>
      (!filter.status?.length || filter.status.includes(run.status)) &&
      (!filter.workflow || run.workflow === filter.workflow) &&
      (!filter.trigger || run.trigger === filter.trigger || `${run.trigger}:${run.triggerRef}` === filter.trigger);
    // Read the narrowest index that covers the filter, then check the rest row by row.
    const indexes = filter.trigger?.includes(':')
      ? [`runs:t:${filter.trigger}`]
      : filter.status?.length
        ? filter.status.map((status) => `runs:s:${status}`)
        : [filter.workflow ? `runs:w:${filter.workflow}` : 'runs'];
    const found: Run[] = [];
    for (const index of indexes) {
      let cursor = max;
      let kept = 0;
      for (let page = 0; page < 20 && kept < filter.limit; page++) {
        const rows = await this.kv.cmd<string[]>('ZREVRANGEBYSCORE', this.kv.key(index), cursor, '-inf', 'WITHSCORES', 'LIMIT', 0, Math.max(filter.limit, 50));
        if (!rows.length) break;
        const ids = rows.filter((_, position) => position % 2 === 0);
        cursor = `(${rows.at(-1)}`;
        for (const run of await Promise.all(ids.map((id) => this.find(id)))) {
          if (run && wanted(run)) {
            found.push(run);
            kept++;
          }
        }
      }
    }
    return found.sort((a, b) => b.createdAt - a.createdAt || (a.id < b.id ? 1 : -1)).slice(0, filter.limit);
  }

  async claim(owner: string, leaseMs: number): Promise<Run | undefined> {
    const now = Date.now();
    const id = await this.kv.run<string | null>(CLAIM, [this.kv.key('leases')], [this.kv.prefix, now, owner, now + leaseMs]);
    return id ? this.get(id) : undefined;
  }

  async heartbeat(id: string, owner: string, leaseMs: number, activeMs: number): Promise<{ owned: boolean; cancel: boolean }> {
    const reply = await this.kv.run<number>(HEARTBEAT, [this.runKey(id), this.kv.key('leases')], [id, owner, Date.now() + leaseMs, Math.round(activeMs)]);
    return { owned: reply !== -1, cancel: reply === 1 };
  }

  /** Adds usage and returns the run's totals. */
  async addUsage(id: string, usage: Partial<Usage>): Promise<Usage> {
    const key = this.runKey(id);
    const [modelCalls, toolCalls, inputTokens, outputTokens, costNano] = await Promise.all([
      this.kv.cmd<number>('HINCRBY', key, 'modelCalls', usage.modelCalls ?? 0),
      this.kv.cmd<number>('HINCRBY', key, 'toolCalls', usage.toolCalls ?? 0),
      this.kv.cmd<number>('HINCRBY', key, 'inputTokens', usage.inputTokens ?? 0),
      this.kv.cmd<number>('HINCRBY', key, 'outputTokens', usage.outputTokens ?? 0),
      this.kv.cmd<number>('HINCRBY', key, 'costNano', Math.round((usage.costUsd ?? 0) * NANO)),
    ]);
    return { modelCalls, toolCalls, inputTokens, outputTokens, costUsd: costNano / NANO };
  }

  /** Ends this worker's turn on the run. `undefined` means another worker has it now. */
  async settle(
    id: string,
    owner: string,
    result: { status: RunStatus; activeMs: number; output?: Run['output']; error?: RunError; delayMs?: number; /** Doesn't count as a failed try. */ paused?: boolean },
  ): Promise<Run | undefined> {
    const now = Date.now();
    const done = await this.kv.run<number>(
      SETTLE,
      [this.runKey(id)],
      [
        this.kv.prefix,
        id,
        owner,
        result.status,
        now,
        Math.round(result.activeMs),
        result.output ? JSON.stringify(result.output) : '',
        result.error ? JSON.stringify(result.error) : '',
        now + (result.delayMs ?? 0),
        result.paused ? 1 : 0,
      ],
    );
    return done ? this.get(id) : undefined;
  }

  /** Runs that wait for a better time become due now, for example after the daily cap was raised. */
  async hurry(reason: string): Promise<number> {
    let moved = 0;
    for (const priority of ['0', '1', '2']) {
      const queue = this.kv.key('queue', priority);
      for (const id of await this.kv.cmd<string[]>('ZRANGEBYSCORE', queue, Date.now(), '+inf', 'LIMIT', 0, 10_000)) {
        if ((await this.find(id))?.error?.code !== reason) continue;
        await this.kv.cmd('ZADD', queue, 'XX', Date.now(), id);
        moved++;
      }
    }
    if (moved) await this.kv.publish('queue', '');
    return moved;
  }

  /** New limits for a run that hit the old ones. */
  async setLimits(id: string, limits: Limits): Promise<void> {
    await this.kv.cmd('HSET', this.runKey(id), 'limits', JSON.stringify(limits));
  }

  /** Puts a waiting or finished run back in the queue. */
  async requeue(id: string, from: RunStatus[], resume: Resume): Promise<Run> {
    const reply = await this.kv.run<string | null>(REQUEUE, [this.runKey(id)], [this.kv.prefix, id, resume, Date.now(), ...from]);
    if (reply === null) throw notFound('The run');
    if (reply !== 'queued') throw conflict(`The run is ${reply}`);
    await this.kv.cmd('PERSIST', this.runKey(id));
    return this.get(id);
  }

  /** Cancels at once when nobody works on it, otherwise asks the worker to stop. */
  async cancel(id: string): Promise<Run> {
    const error: RunError = { code: 'cancelled', message: 'The run was cancelled' };
    const reply = await this.kv.run<string>(CANCEL, [this.runKey(id)], [this.kv.prefix, id, Date.now(), JSON.stringify(error)]);
    if (reply === 'missing') throw notFound('The run');
    if (reply === 'finished') throw conflict('The run has already finished');
    return this.get(id);
  }

  /** Saves an event and tells everyone who follows the run. */
  async addEvent(runId: string, type: string, data: Record<string, unknown> = {}, node: string | null = null): Promise<RunEvent> {
    const event = { at: Date.now(), type, node, data };
    const id = await this.kv.run<string>(EVENT, [this.kv.key('events', runId)], [JSON.stringify(event), this.kv.key('ev', runId)]);
    return { id, ...event };
  }

  async events(runId: string, after = '0', limit = 1_000): Promise<RunEvent[]> {
    const rows = await this.kv.cmd<Array<[string, string[]]>>('XRANGE', this.kv.key('events', runId), after === '0' ? '-' : `(${after}`, '+', 'COUNT', limit);
    return rows.map(([id, fields]) => ({ id, ...(JSON.parse(fields[1]!) as Omit<RunEvent, 'id'>) }));
  }

  /** Follows a run live. Text that is still being written arrives as `delta` and is not saved. */
  async follow(runId: string, onEvent: (event: RunEvent) => void): Promise<() => Promise<void>> {
    return this.kv.subscribe(`ev:${runId}`, (message) => {
      const split = message.indexOf(' ');
      onEvent({ id: message.slice(0, split), ...(JSON.parse(message.slice(split + 1)) as Omit<RunEvent, 'id'>) });
    });
  }

  async publishDelta(runId: string, node: string | null, data: Record<string, unknown>): Promise<void> {
    await this.kv.publish(`ev:${runId}`, `- ${JSON.stringify({ at: Date.now(), type: 'delta', node, data })}`);
  }

  async counts(): Promise<Record<RunStatus, number>> {
    const sizes = await Promise.all(RUN_STATUSES.map((status) => this.kv.cmd<number>('ZCARD', this.kv.key('runs:s', status))));
    return Object.fromEntries(RUN_STATUSES.map((status, index) => [status, sizes[index]!])) as Record<RunStatus, number>;
  }

  /** Runs that are due and not yet taken, and how long the oldest has waited. */
  async queueState(): Promise<{ depth: number; oldestMs: number }> {
    const now = Date.now();
    const queues = ['0', '1', '2'].map((priority) => this.kv.key('queue', priority));
    const depth = await Promise.all(queues.map((queue) => this.kv.cmd<number>('ZCOUNT', queue, '-inf', now)));
    const oldest = await Promise.all(queues.map((queue) => this.kv.cmd<string[]>('ZRANGE', queue, 0, 0, 'WITHSCORES')));
    const ages = oldest.filter((row) => row.length).map((row) => now - Number(row[1]));
    return { depth: depth.reduce((sum, value) => sum + value, 0), oldestMs: Math.max(0, ...ages) };
  }

  /** Everything saved about a run disappears this long from now. */
  async expire(id: string, extraKeys: string[], seconds: number): Promise<void> {
    const keys = [...['run', 'events', 'tools', 'memo', 'board', 'undo', 'spans'].map((kind) => this.kv.key(kind, id)), ...extraKeys];
    await Promise.all(keys.map((key) => this.kv.cmd('EXPIRE', key, seconds)));
  }

  async keep(id: string, extraKeys: string[]): Promise<void> {
    const keys = [...['run', 'events', 'tools', 'memo', 'board', 'undo', 'spans'].map((kind) => this.kv.key(kind, id)), ...extraKeys];
    await Promise.all(keys.map((key) => this.kv.cmd('PERSIST', key)));
  }

  /** Clears index entries whose run has expired. Returns how many were cleared. */
  async sweep(olderThan: number, batch = 500): Promise<number> {
    const ids = await this.kv.cmd<string[]>('ZRANGEBYSCORE', this.kv.key('runs'), '-inf', olderThan, 'LIMIT', 0, batch);
    const gone: string[] = [];
    await Promise.all(ids.map(async (id) => ((await this.kv.cmd<number>('EXISTS', this.runKey(id))) ? undefined : gone.push(id))));
    if (!gone.length) return 0;
    const fixed = ['runs', ...RUN_STATUSES.map((status) => `runs:s:${status}`)].map((name) => this.kv.key(name));
    const other = await scan(this.kv, this.kv.key('runs:w:*'));
    const triggers = await scan(this.kv, this.kv.key('runs:t:*'));
    await Promise.all([...fixed, ...other, ...triggers].map((key) => this.kv.cmd('ZREM', key, ...gone)));
    return gone.length;
  }
}

/** Every key that fits a pattern, without blocking the server. */
export async function scan(kv: Kv, pattern: string): Promise<string[]> {
  const keys: string[] = [];
  let cursor = '0';
  do {
    const [next, found] = await kv.cmd<[string, string[]]>('SCAN', cursor, 'MATCH', pattern, 'COUNT', 500);
    keys.push(...found);
    cursor = String(next);
  } while (cursor !== '0');
  return keys;
}

function toRun(fields: Record<string, string>): Run {
  const number = (name: string) => Number(fields[name] ?? 0);
  return {
    ...(JSON.parse(fields.spec!) as RunSpec),
    ...(fields.limits ? { limits: JSON.parse(fields.limits) as Limits } : {}),
    status: fields.status as RunStatus,
    attempt: number('attempt'),
    cancelRequested: fields.cancel === '1',
    resume: (fields.resume as Resume | undefined) ?? null,
    output: parse<NonNullable<Run['output']>>(fields.output) ?? null,
    error: parse<RunError>(fields.error) ?? null,
    activeMs: number('activeMs'),
    startedAt: fields.startedAt ? number('startedAt') : null,
    finishedAt: fields.finishedAt ? number('finishedAt') : null,
    updatedAt: number('updatedAt'),
    modelCalls: number('modelCalls'),
    toolCalls: number('toolCalls'),
    inputTokens: number('inputTokens'),
    outputTokens: number('outputTokens'),
    costUsd: number('costNano') / NANO,
  };
}

export type { Arg };
