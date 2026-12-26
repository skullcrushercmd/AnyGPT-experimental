import { setTimeout as sleep } from 'node:timers/promises';
import type { z } from 'zod';
import type { BreakerSchema, ResourceLimits, ShareSchema } from '../definitions/schema.ts';
import { AppError } from '../errors.ts';
import { newId } from '../ids.ts';
import { pairs, script, type Kv } from '../kv/client.ts';

/** What one shared resource can take. */
export interface Policy {
  limits: ResourceLimits;
  share: z.output<typeof ShareSchema>;
  breaker: z.output<typeof BreakerSchema>;
}

export const OPEN_POLICY: Policy = { limits: {}, share: {}, breaker: { failures: 5, restMs: 30_000 } };

export interface Ask {
  resource: string;
  policy: Policy;
  /** Turns are shared out between these. Usually a run. */
  owner: string;
  /** 0 background, 1 normal, 2 urgent. */
  priority: 0 | 1 | 2;
  /** The slot frees itself after this long, in case the worker dies. */
  leaseMs: number;
  /** Known price of the call. */
  costUsd?: number;
  /** Expected tokens, for models. */
  tokens?: number;
  signal?: AbortSignal;
  /** Give up waiting after this long. */
  maxWaitMs?: number;
}

export interface Outcome {
  /** `neutral` says nothing about the resource's health, such as a call the caller got wrong. */
  result: 'ok' | 'failed' | 'neutral';
  latencyMs: number;
  /** Extra cost that was only known afterwards. */
  costUsd?: number;
  /** Tokens really used. */
  tokens?: number;
  /** The resource said to stay away until then. */
  restUntil?: number;
  error?: string;
}

export interface Lease {
  waitedMs: number;
  release(outcome: Outcome): Promise<void>;
}

export interface ResourceState {
  resource: string;
  inUse: number;
  waiting: number;
  lastMinute: number;
  today: { calls: number; failed: number; costUsd: number };
  month: { calls: number; costUsd: number };
  latencyMs: number | null;
  health: 'good' | 'shaky' | 'resting';
  restingUntil: number | null;
  lastError: string | null;
  lastCallAt: number | null;
}

/** The resource can't be used at all right now: a budget or a daily limit is spent, or it rests too long. */
export class ResourceRefused extends AppError {
  readonly reason: string;
  constructor(resource: string, reason: string, message: string) {
    super('resource_exhausted', `${resource}: ${message}`, 429);
    this.name = 'ResourceRefused';
    this.reason = reason;
  }
}

const NANO = 1e9;
/** A waiting caller that hasn't been heard of for this long has died. */
const STALE_MS = 15_000;
const BUCKET_MS = 5_000;

/*
 * One script decides who may call. It sees every worker's calls, so limits hold for all of them together.
 *
 * Turns are fair between owners: each waiting call gets a number that grows with how much its owner
 * has already asked for, and the lowest number goes first. A higher priority makes numbers grow slower,
 * so urgent work goes ahead without shutting the rest out.
 */
const ACQUIRE = script(
  `
local b = KEYS[1]
local now, ticket, owner = tonumber(ARGV[1]), ARGV[2], ARGV[3]
local weight, lease = tonumber(ARGV[4]), tonumber(ARGV[5])
local perSecond, perMinute, perDay, perMonth = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8]), tonumber(ARGV[9])
local concurrent, tokensPerMinute = tonumber(ARGV[10]), tonumber(ARGV[11])
local dayNano, monthNano = tonumber(ARGV[12]), tonumber(ARGV[13])
local ownerBusy, ownerCalls = tonumber(ARGV[14]), tonumber(ARGV[15])
local breaker, cost, tokens = tonumber(ARGV[16]), tonumber(ARGV[17]), tonumber(ARGV[18])
local day, month = b .. ':d:' .. ARGV[19], b .. ':m:' .. ARGV[20]
local h, log, busy, wait, seen, last, used = b .. ':h', b .. ':log', b .. ':busy', b .. ':wait', b .. ':seen', b .. ':last', b .. ':tokens'

local function leave()
  redis.call('ZREM', wait, ticket)
  redis.call('ZREM', seen, ticket)
end
local function number(key, field) return tonumber(redis.call('HGET', key, field) or '0') end

redis.call('ZREMRANGEBYSCORE', busy, '-inf', now)
redis.call('ZREMRANGEBYSCORE', log, '-inf', now - 60000)
for _, old in ipairs(redis.call('ZRANGEBYSCORE', seen, '-inf', now - ${STALE_MS})) do
  redis.call('ZREM', wait, old)
  redis.call('ZREM', seen, old)
end

if perDay > 0 and number(day, 'calls') >= perDay then leave() return {'refuse', 'day'} end
if perMonth > 0 and number(month, 'calls') >= perMonth then leave() return {'refuse', 'month'} end
if dayNano > 0 and number(day, 'nano') + cost > dayNano then leave() return {'refuse', 'day-budget'} end
if monthNano > 0 and number(month, 'nano') + cost > monthNano then leave() return {'refuse', 'month-budget'} end
local mine = b .. ':owner:' .. owner
if ownerCalls > 0 and tonumber(redis.call('GET', mine) or '0') >= ownerCalls then leave() return {'refuse', 'share'} end

local clock = number(h, 'clock')
local tag = tonumber(redis.call('ZSCORE', wait, ticket) or '')
if not tag then
  tag = math.max(clock, number(last, owner)) + 1 / weight
  redis.call('ZADD', wait, tag, ticket)
  redis.call('HSET', last, owner, tag)
end
redis.call('ZADD', seen, now, ticket)

local rest = number(h, 'rest')
if rest > now then return {'wait', rest - now, 'rest'} end

local inUse = redis.call('ZCARD', busy)
local slots, hint = 1000000, 0
if concurrent > 0 then slots = math.min(slots, concurrent - inUse) end
if breaker > 0 and number(h, 'fails') >= breaker then slots = math.min(slots, 1 - inUse) end
if perMinute > 0 then
  local free = perMinute - redis.call('ZCARD', log)
  slots = math.min(slots, free)
  if free <= 0 then
    local first = redis.call('ZRANGE', log, -perMinute, -perMinute, 'WITHSCORES')
    if first[2] then hint = math.max(hint, tonumber(first[2]) + 60000 - now) end
  end
end
if perSecond > 0 then
  local free = perSecond - redis.call('ZCOUNT', log, '(' .. (now - 1000), '+inf')
  slots = math.min(slots, free)
  if free <= 0 then
    local first = redis.call('ZRANGE', log, -perSecond, -perSecond, 'WITHSCORES')
    if first[2] then hint = math.max(hint, tonumber(first[2]) + 1000 - now) end
  end
end
if tokensPerMinute > 0 then
  local bucket, sum = math.floor(now / ${BUCKET_MS}), 0
  local all = redis.call('HGETALL', used)
  for i = 1, #all, 2 do
    if tonumber(all[i]) <= bucket - ${60_000 / BUCKET_MS} then redis.call('HDEL', used, all[i]) else sum = sum + tonumber(all[i + 1]) end
  end
  if sum > 0 and sum + tokens > tokensPerMinute then
    slots = 0
    hint = math.max(hint, ${BUCKET_MS})
  end
end
if slots <= 0 then return {'wait', hint, 'full'} end

local busyBy = {}
if ownerBusy > 0 then
  for _, other in ipairs(redis.call('ZRANGE', busy, 0, -1)) do
    local who = string.match(other, '^(.*)|')
    busyBy[who] = (busyBy[who] or 0) + 1
  end
end
local ahead = 0
for _, other in ipairs(redis.call('ZRANGE', wait, 0, 499)) do
  local who = string.match(other, '^(.*)|')
  local capped = ownerBusy > 0 and (busyBy[who] or 0) >= ownerBusy
  if other == ticket then
    if capped then return {'wait', 0, 'share'} end
    leave()
    redis.call('ZADD', busy, now + lease, ticket)
    redis.call('ZADD', log, now, ticket)
    redis.call('HINCRBY', day, 'calls', 1)
    redis.call('HINCRBY', day, 'nano', cost)
    redis.call('HINCRBY', month, 'calls', 1)
    redis.call('HINCRBY', month, 'nano', cost)
    redis.call('EXPIRE', day, 172800)
    redis.call('EXPIRE', month, 3456000)
    if ownerCalls > 0 then
      redis.call('INCR', mine)
      redis.call('EXPIRE', mine, 1209600)
    end
    if tokensPerMinute > 0 and tokens > 0 then
      redis.call('HINCRBY', used, math.floor(now / ${BUCKET_MS}), tokens)
      redis.call('EXPIRE', used, 120)
    end
    redis.call('HSET', h, 'at', now)
    if redis.call('ZCARD', wait) == 0 then
      redis.call('DEL', last)
      redis.call('HSET', h, 'clock', 0)
    else
      redis.call('HSET', h, 'clock', math.max(clock, tag))
    end
    return {'ok', 0, ''}
  end
  if not capped then
    ahead = ahead + 1
    if ownerBusy > 0 then busyBy[who] = (busyBy[who] or 0) + 1 end
    if ahead >= slots then return {'wait', 0, 'turn'} end
  end
end
return {'wait', 0, 'turn'}
`,
  { dynamic: true },
);

const RELEASE = script(
  `
local b = KEYS[1]
local now, ticket, result = tonumber(ARGV[1]), ARGV[2], ARGV[3]
local latency, nano, tokens, restUntil = tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6]), tonumber(ARGV[7])
local breaker, restMs, message = tonumber(ARGV[8]), tonumber(ARGV[9]), ARGV[10]
local h, day, month = b .. ':h', b .. ':d:' .. ARGV[11], b .. ':m:' .. ARGV[12]
if ticket ~= '' then redis.call('ZREM', b .. ':busy', ticket) end
if nano ~= 0 then
  redis.call('HINCRBY', day, 'nano', nano)
  redis.call('HINCRBY', month, 'nano', nano)
end
if tokens ~= 0 then
  redis.call('HINCRBY', b .. ':tokens', math.floor(now / ${BUCKET_MS}), tokens)
  redis.call('EXPIRE', b .. ':tokens', 120)
end
local rest = tonumber(redis.call('HGET', h, 'rest') or '0')
if result == 'ok' then
  redis.call('HSET', h, 'fails', 0, 'trips', 0)
  local old = tonumber(redis.call('HGET', h, 'latency') or '')
  local mean = latency
  if old then mean = math.floor(old * 0.8 + latency * 0.2) end
  redis.call('HSET', h, 'latency', mean)
elseif result == 'failed' then
  redis.call('HINCRBY', day, 'failed', 1)
  redis.call('HSET', h, 'error', message, 'errorAt', now)
  local fails = redis.call('HINCRBY', h, 'fails', 1)
  if breaker > 0 and fails >= breaker and rest <= now then
    local trips = redis.call('HINCRBY', h, 'trips', 1)
    rest = now + restMs * 2 ^ math.min(trips - 1, 6)
  end
end
rest = math.max(rest, restUntil)
if rest > now then redis.call('HSET', h, 'rest', string.format('%.0f', rest)) end
redis.call('PUBLISH', ARGV[13], '')
return 1
`,
  { dynamic: true },
);

const REASONS: Record<string, string> = {
  day: 'today\'s call limit is reached',
  month: 'this month\'s call limit is reached',
  'day-budget': 'today\'s budget is spent',
  'month-budget': 'this month\'s budget is spent',
  share: 'this run has used its share',
};

/** Hands out turns on everything that is shared: APIs, MCP servers and the model gateway. */
export class Pool {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }

  private base = (resource: string) => this.kv.key('pool', resource);

  /** Waits for a turn. Throws `ResourceRefused` when waiting would not help. */
  async acquire(ask: Ask): Promise<Lease> {
    const { limits, share, breaker } = ask.policy;
    const ticket = `${ask.owner}|${newId('t').slice(2)}`;
    const started = Date.now();
    const base = this.base(ask.resource);
    const costNano = Math.round((ask.costUsd ?? 0) * NANO);
    const attempt = () => {
      const now = Date.now();
      return this.kv.run<[string, number | string, string?]>(
        ACQUIRE,
        [base],
        [
          now,
          ticket,
          ask.owner,
          [1, 3, 9][ask.priority]!,
          ask.leaseMs,
          limits.perSecond ?? 0,
          limits.perMinute ?? 0,
          limits.perDay ?? 0,
          limits.perMonth ?? 0,
          limits.concurrent ?? 0,
          limits.tokensPerMinute ?? 0,
          Math.round((limits.dailyUsd ?? 0) * NANO),
          Math.round((limits.monthlyUsd ?? 0) * NANO),
          share.concurrentPerRun ?? 0,
          share.callsPerRun ?? 0,
          breaker.failures,
          costNano,
          Math.round(ask.tokens ?? 0),
          ...periods(now),
        ],
      );
    };
    const leave = () =>
      Promise.all([this.kv.cmd('ZREM', `${base}:wait`, ticket), this.kv.cmd('ZREM', `${base}:seen`, ticket)]).then(() => this.kv.publish(`pool:${ask.resource}`, ''));

    let wake: (() => void) | undefined;
    let stop: (() => Promise<void>) | undefined;
    try {
      for (;;) {
        ask.signal?.throwIfAborted();
        const [state, value, why] = await attempt();
        if (state === 'ok') break;
        if (state === 'refuse') throw new ResourceRefused(ask.resource, String(value), REASONS[String(value)] ?? 'it can\'t be used now');
        const hint = Number(value);
        const left = ask.maxWaitMs === undefined ? Number.POSITIVE_INFINITY : ask.maxWaitMs - (Date.now() - started);
        if (left <= 0 || hint > left) {
          throw new ResourceRefused(ask.resource, why ?? 'full', why === 'rest' ? `it is resting for another ${Math.ceil(hint / 1000)} seconds` : 'it is busy');
        }
        if (!stop) {
          stop = await this.kv.subscribe(`pool:${ask.resource}`, () => wake?.());
          continue; // A slot may have come free while subscribing.
        }
        const woken = new Promise<void>((resolve) => (wake = resolve));
        const pause = new AbortController();
        const timer = sleep(Math.min(left, hint > 0 ? Math.min(hint, 5_000) + Math.random() * 20 : 1_000), undefined, {
          signal: ask.signal ? AbortSignal.any([ask.signal, pause.signal]) : pause.signal,
        }).catch(() => undefined);
        await (hint > 0 ? timer : Promise.race([woken, timer]));
        pause.abort();
      }
    } catch (error) {
      await leave().catch(() => undefined);
      throw error;
    } finally {
      await stop?.();
    }

    let released = false;
    return {
      waitedMs: Date.now() - started,
      release: async (outcome) => {
        if (released) return;
        released = true;
        await this.settle(ask.resource, ask.policy, ticket, {
          ...outcome,
          tokens: ask.policy.limits.tokensPerMinute ? (outcome.tokens ?? 0) - Math.round(ask.tokens ?? 0) : 0,
          costUsd: outcome.costUsd ?? 0,
        });
      },
    };
  }

  /** Counts a result for a resource that has no turns of its own, such as one model behind the gateway. */
  report(resource: string, policy: Policy, outcome: Outcome): Promise<void> {
    return this.settle(resource, policy, '', outcome);
  }

  private async settle(resource: string, policy: Policy, ticket: string, outcome: Outcome): Promise<void> {
    const now = Date.now();
    await this.kv.run(
      RELEASE,
      [this.base(resource)],
      [
        now,
        ticket,
        outcome.result,
        Math.round(outcome.latencyMs),
        Math.round((outcome.costUsd ?? 0) * NANO),
        Math.round(outcome.tokens ?? 0),
        Math.round(outcome.restUntil ?? 0),
        policy.breaker.failures,
        policy.breaker.restMs,
        (outcome.error ?? '').slice(0, 500),
        ...periods(now),
        `${this.kv.prefix}pool:${resource}`,
      ],
    );
  }

  /** How long it still rests, in milliseconds. */
  async resting(resource: string): Promise<number> {
    const until = Number((await this.kv.cmd<string | null>('HGET', `${this.base(resource)}:h`, 'rest')) ?? 0);
    return Math.max(0, until - Date.now());
  }

  /** Ends a rest early, for example after a health check. */
  async wakeUp(resource: string): Promise<void> {
    await this.kv.cmd('HDEL', `${this.base(resource)}:h`, 'rest', 'fails', 'trips');
    await this.kv.publish(`pool:${resource}`, '');
  }

  async state(resource: string, policy: Policy = OPEN_POLICY): Promise<ResourceState> {
    const base = this.base(resource);
    const now = Date.now();
    const [dayKey, monthKey] = periods(now);
    const [head, day, month, inUse, waiting, lastMinute] = await Promise.all([
      this.kv.cmd('HGETALL', `${base}:h`).then(pairs),
      this.kv.cmd('HGETALL', `${base}:d:${dayKey}`).then(pairs),
      this.kv.cmd('HGETALL', `${base}:m:${monthKey}`).then(pairs),
      this.kv.cmd<number>('ZCOUNT', `${base}:busy`, now, '+inf'),
      this.kv.cmd<number>('ZCOUNT', `${base}:seen`, now - STALE_MS, '+inf'),
      this.kv.cmd<number>('ZCOUNT', `${base}:log`, now - 60_000, '+inf'),
    ]);
    const rest = Number(head.rest ?? 0);
    const fails = Number(head.fails ?? 0);
    return {
      resource,
      inUse,
      waiting,
      lastMinute,
      today: { calls: Number(day.calls ?? 0), failed: Number(day.failed ?? 0), costUsd: Number(day.nano ?? 0) / NANO },
      month: { calls: Number(month.calls ?? 0), costUsd: Number(month.nano ?? 0) / NANO },
      latencyMs: head.latency ? Number(head.latency) : null,
      health: rest > now ? 'resting' : fails >= Math.min(2, policy.breaker.failures) ? 'shaky' : 'good',
      restingUntil: rest > now ? rest : null,
      lastError: head.error || null,
      lastCallAt: head.at ? Number(head.at) : null,
    };
  }

  /** How many more calls could start right now, for sizing a fan-out and for choosing between providers. */
  async room(resource: string, policy: Policy): Promise<number> {
    const state = await this.state(resource, policy);
    if (state.health === 'resting') return 0;
    const { limits } = policy;
    const left = [
      limits.concurrent && limits.concurrent - state.inUse,
      limits.perMinute && limits.perMinute - state.lastMinute,
      limits.perDay && limits.perDay - state.today.calls,
      limits.perMonth && limits.perMonth - state.month.calls,
      limits.dailyUsd && (state.today.costUsd < limits.dailyUsd ? Number.POSITIVE_INFINITY : 0),
      limits.monthlyUsd && (state.month.costUsd < limits.monthlyUsd ? Number.POSITIVE_INFINITY : 0),
    ].filter((value): value is number => typeof value === 'number');
    return Math.max(0, Math.min(Number.POSITIVE_INFINITY, ...left) - state.waiting);
  }
}

function periods(now: number): [string, string] {
  const iso = new Date(now).toISOString();
  return [iso.slice(0, 10), iso.slice(0, 7)];
}

/**
 * Reads what an API says about its own limits. Handles Retry-After, the x-ratelimit headers
 * in their common spellings, and the newer RateLimit header.
 */
export function restFromHeaders(status: number, headers: Record<string, string>, now = Date.now()): number | undefined {
  const after = headers['retry-after-ms'] ? Number(headers['retry-after-ms']) / 1000 : headers['retry-after'];
  if (after !== undefined && (status === 429 || status === 503)) {
    const seconds = Number(after);
    const until = Number.isFinite(seconds) ? now + seconds * 1000 : Date.parse(String(after));
    if (Number.isFinite(until)) return clamp(until, now);
  }
  const first = (...names: string[]) => names.map((name) => headers[name]).find((value) => value !== undefined && value !== '');
  const remaining = first('x-ratelimit-remaining', 'ratelimit-remaining', 'x-ratelimit-remaining-requests', 'x-rate-limit-remaining');
  const reset = first('x-ratelimit-reset', 'ratelimit-reset', 'x-ratelimit-reset-requests', 'x-rate-limit-reset', 'x-ratelimit-reset-after');
  if (remaining !== undefined && Number(remaining) <= 0 && reset) {
    const until = resetTime(reset, now);
    if (until) return clamp(until, now);
  }
  const modern = /(?:^|;\s*)r=0\b.*?(?:;\s*)t=(\d+)/.exec(headers.ratelimit ?? '');
  if (modern) return clamp(now + Number(modern[1]) * 1000, now);
  return undefined;
}

/** A reset can be a time in seconds or milliseconds, a number of seconds, or text like `1m30s`. */
function resetTime(value: string, now: number): number | undefined {
  const number = Number(value);
  if (Number.isFinite(number)) {
    if (number > 1e12) return number;
    if (number > 1e9) return number * 1000;
    return now + number * 1000;
  }
  const units: Record<string, number> = { ms: 1, s: 1_000, m: 60_000, h: 3_600_000, d: 86_400_000 };
  let total = 0;
  for (const [, amount, unit] of value.matchAll(/([\d.]+)(ms|s|m|h|d)/g)) total += Number(amount) * units[unit!]!;
  if (total) return now + total;
  const date = Date.parse(value);
  return Number.isFinite(date) ? date : undefined;
}

/** An API that asks for more than a day is probably confused about the time. */
const clamp = (until: number, now: number) => Math.min(Math.max(until, now), now + 86_400_000);
