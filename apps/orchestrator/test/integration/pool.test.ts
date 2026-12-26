import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { Pool, ResourceRefused, restFromHeaders, type Ask, type Policy } from '../../src/pool/pool.ts';
import { testKv } from '../support/kv.ts';

let kv: Awaited<ReturnType<typeof testKv>>;
let pools: Pool[];

before(async () => {
  kv = await testKv();
  // Two pools stand in for two workers. They share nothing but the database.
  pools = [new Pool(kv), new Pool(kv)];
});
after(() => kv.wipe());

const policy = (limits: Policy['limits'], rest: Partial<Policy> = {}): Policy => ({ limits, share: {}, breaker: { failures: 3, restMs: 200 }, ...rest });
const ask = (resource: string, use: Policy, owner = 'run_a', extra: Partial<Ask> = {}): Ask => ({ resource, policy: use, owner, priority: 1, leaseMs: 10_000, ...extra });
const ok = { result: 'ok' as const, latencyMs: 5 };

describe('shared limits', () => {
  it('never lets more calls run at once than allowed, over several workers', async () => {
    const use = policy({ concurrent: 3 });
    let now = 0;
    let most = 0;
    await Promise.all(
      Array.from({ length: 30 }, async (_, index) => {
        const lease = await pools[index % 2]!.acquire(ask('api:busy', use, `run_${index % 5}`));
        most = Math.max(most, ++now);
        await sleep(5);
        now--;
        await lease.release(ok);
      }),
    );
    assert.equal(most, 3);
    const state = await pools[0]!.state('api:busy');
    assert.equal(state.today.calls, 30);
    assert.equal(state.inUse, 0);
    assert.equal(state.waiting, 0);
  });

  it('never starts more calls in a second than allowed', async () => {
    const use = policy({ perSecond: 10 });
    await Promise.all(Array.from({ length: 25 }, async (_, index) => (await pools[index % 2]!.acquire(ask('api:rate', use))).release(ok)));
    // The database notes when each one was let through. A clock here would also measure how busy this machine is.
    const log = (await kv.cmd<unknown[]>('ZRANGE', `${kv.key('pool', 'api:rate')}:log`, 0, -1, 'WITHSCORES')).flat();
    const times = log.filter((_, index) => index % 2).map(Number);
    assert.equal(times.length, 25);
    for (let i = 10; i < times.length; i++) assert.ok(times[i]! - times[i - 10]! >= 1_000, `call ${i} came ${times[i]! - times[i - 10]!} ms after the tenth before it`);
  });

  it('gives runs equal turns, so a big run can not block a small one', async () => {
    const use = policy({ concurrent: 1 });
    const hold = await pools[0]!.acquire(ask('api:fair', use, 'first'));
    const order: string[] = [];
    const call = async (owner: string, priority: 0 | 1 | 2 = 1) => {
      const lease = await pools[0]!.acquire(ask('api:fair', use, owner, { priority }));
      order.push(owner);
      await lease.release(ok);
    };
    const big = Array.from({ length: 10 }, () => call('big'));
    await sleep(50);
    const small = [call('small'), call('small')];
    const urgent = call('urgent', 2);
    await sleep(50);
    await hold.release(ok);
    await Promise.all([...big, ...small, urgent]);
    assert.ok(order.indexOf('urgent') <= 1, order.join(' '));
    assert.ok(order.lastIndexOf('small') <= 5, order.join(' '));
  });

  it('holds one run to its share while others go on', async () => {
    const use = policy({ concurrent: 5 }, { share: { concurrentPerRun: 2, callsPerRun: 3 } });
    const first = await pools[0]!.acquire(ask('api:share', use, 'greedy'));
    const second = await pools[0]!.acquire(ask('api:share', use, 'greedy'));
    await assert.rejects(pools[0]!.acquire(ask('api:share', use, 'greedy', { maxWaitMs: 100 })), ResourceRefused);
    const other = await pools[1]!.acquire(ask('api:share', use, 'modest', { maxWaitMs: 100 }));
    await first.release(ok);
    const third = await pools[0]!.acquire(ask('api:share', use, 'greedy'));
    await Promise.all([second.release(ok), third.release(ok), other.release(ok)]);
    await assert.rejects(pools[0]!.acquire(ask('api:share', use, 'greedy')), /used its share/);
  });

  it('stops at a budget and at a daily limit', async () => {
    const money = policy({ dailyUsd: 0.01 });
    const lease = await pools[0]!.acquire(ask('api:money', money, 'r', { costUsd: 0.004 }));
    await lease.release({ ...ok, costUsd: 0.004 });
    await assert.rejects(pools[1]!.acquire(ask('api:money', money, 'r', { costUsd: 0.004 })), /budget is spent/);
    const count = policy({ perDay: 2 });
    for (let i = 0; i < 2; i++) await (await pools[0]!.acquire(ask('api:count', count))).release(ok);
    await assert.rejects(pools[1]!.acquire(ask('api:count', count)), /call limit is reached/);
    assert.equal(await pools[0]!.room('api:count', count), 0);
  });

  it('rests a failing resource, tries it with one call, and trusts it again', async () => {
    const use = policy({});
    for (let i = 0; i < 3; i++) await (await pools[0]!.acquire(ask('api:broken', use))).release({ result: 'failed', latencyMs: 1, error: 'HTTP 500' });
    const state = await pools[0]!.state('api:broken', use);
    assert.equal(state.health, 'resting');
    assert.equal(state.lastError, 'HTTP 500');
    await assert.rejects(pools[1]!.acquire(ask('api:broken', use, 'r', { maxWaitMs: 20 })), /resting/);
    const probe = await pools[1]!.acquire(ask('api:broken', use));
    assert.ok(probe.waitedMs >= 100);
    await assert.rejects(pools[0]!.acquire(ask('api:broken', use, 'r', { maxWaitMs: 30 })), ResourceRefused);
    await probe.release(ok);
    const again = await Promise.all([1, 2, 3].map(() => pools[0]!.acquire(ask('api:broken', use))));
    await Promise.all(again.map((lease) => lease.release(ok)));
    assert.equal((await pools[0]!.state('api:broken', use)).health, 'good');
  });

  it('frees the slot of a worker that died, and the place of one that stopped waiting', async () => {
    const use = policy({ concurrent: 1 });
    await pools[0]!.acquire(ask('api:dead', use, 'r', { leaseMs: 150 }));
    const next = await pools[1]!.acquire(ask('api:dead', use));
    assert.ok(next.waitedMs >= 100);
    const stop = new AbortController();
    const given = pools[0]!.acquire(ask('api:dead', use, 'gone', { signal: stop.signal }));
    setTimeout(() => stop.abort(new Error('stopped')), 30);
    await assert.rejects(given, /stopped/);
    assert.equal((await pools[0]!.state('api:dead')).waiting, 0);
    await next.release(ok);
  });

  it('counts tokens per minute for models', async () => {
    const use = policy({ tokensPerMinute: 1_000 });
    const lease = await pools[0]!.acquire(ask('models', use, 'r', { tokens: 200 }));
    await lease.release({ ...ok, tokens: 900 });
    await assert.rejects(pools[1]!.acquire(ask('models', use, 'r', { tokens: 200, maxWaitMs: 50 })), /busy/);
    await (await pools[1]!.acquire(ask('models', use, 'r', { tokens: 50 }))).release({ ...ok, tokens: 50 });
  });
});

describe('what APIs say about their limits', () => {
  const now = 1_800_000_000_000;
  it('understands the usual headers', () => {
    assert.equal(restFromHeaders(429, { 'retry-after': '7' }, now), now + 7_000);
    assert.equal(restFromHeaders(200, { 'retry-after': '7' }, now), undefined);
    assert.equal(restFromHeaders(200, { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': String(now / 1000 + 30) }, now), now + 30_000);
    assert.equal(restFromHeaders(200, { 'x-ratelimit-remaining': '3', 'x-ratelimit-reset': '30' }, now), undefined);
    assert.equal(restFromHeaders(200, { 'x-ratelimit-remaining-requests': '0', 'x-ratelimit-reset-requests': '1m30s' }, now), now + 90_000);
    assert.equal(restFromHeaders(200, { ratelimit: '"default";r=0;t=12' }, now), now + 12_000);
    assert.equal(restFromHeaders(429, { 'retry-after': '99999999' }, now), now + 86_400_000);
  });
});
