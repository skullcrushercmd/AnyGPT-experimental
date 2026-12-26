import assert from 'node:assert/strict';
import { createHmac, generateKeyPairSync, sign } from 'node:crypto';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, it } from 'node:test';
import { listBackups, restoreBackup, writeBackup } from '../../src/app/backup.ts';
import { Clock } from '../../src/app/clock.ts';
import { verifyHook, type HookRequest } from '../../src/app/hooks.ts';
import { Worker } from '../../src/queue/worker.ts';
import { testKv } from '../support/kv.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';
import { json, webServer } from '../support/web.ts';

let t: TestPlatform;
let site: Awaited<ReturnType<typeof webServer>>;
let answer: { status: number; body: unknown } = { status: 200, body: { ok: true } };

const agent = (name: string, extra: object = {}) => ({ kind: 'agent', spec: { name, instructions: `You are ${name}.`, ...extra } }) as const;
const flow = (name: string, extra: object = {}) => ({ kind: 'workflow', spec: { name, pattern: { type: 'single', agent: 'helper' }, ...extra } }) as const;
const monitor = (name: string, extra: object) => ({ kind: 'monitor', spec: { name, every: 60, cooldownMs: 0, respond: { workflow: 'respond' }, ...extra } }) as never;

before(async () => {
  t = await testPlatform({ env: { ORCH_WORKER_ID: 'w1', ORCH_LEASE_MS: '5000', ORCH_POLL_MS: '50' } });
  site = await webServer((_request, response) => json(response, answer.body, answer.status));
  await t.save(agent('helper'), flow('respond'));
});
after(async () => {
  await site.close();
  await t.close();
});

const start = (workflow: string, input: unknown = 'hello', extra: object = {}) => t.platform.runs.start({ workflow, input, trigger: 'api', by: 'test', ...extra }).then(({ run }) => run);

describe('one cap for everything', () => {
  it('pauses runs at the cap and goes on once it is raised', async () => {
    const { control, runs } = t.platform.store;
    await control.change({ dailyUsd: 1 });
    await t.platform.spend.add(1.5, { model: 'big' });
    t.platform.spend.forget();
    t.say(() => 'done');
    const paused = await t.work(await start('respond'));
    assert.equal(paused.status, 'queued');
    assert.equal(paused.error?.code, 'paused');
    assert.match(paused.error!.message, /daily cap of \$1/);
    assert.equal(paused.attempt, 0, 'waiting for tomorrow is not a failed try');
    assert.equal(t.model.requests.length, 0);

    await control.change({ dailyUsd: null });
    t.platform.spend.forget();
    assert.equal(await runs.hurry('paused'), 1);
    assert.equal((await t.work(paused)).status, 'succeeded');
    const [day] = await control.spending(1);
    assert.equal(day!.total, 1.5);
    assert.equal(day!.by['model:big'], 1.5);
  });
});

describe('stop everything', () => {
  it('lets go of runs, starts nothing, and goes on where it was', async () => {
    const worker = new Worker({ platform: t.platform });
    let calls = 0;
    let slow = true;
    t.say(async () => {
      calls++;
      if (slow) await new Promise((resolve) => setTimeout(resolve, 3_000));
      return 'done';
    });
    await worker.start();
    try {
      const run = await start('respond');
      while (!calls) await new Promise((resolve) => setTimeout(resolve, 20));
      await t.platform.store.control.stopAll('test', 'checking');
      const until = Date.now() + 2_000;
      while ((await t.platform.store.runs.get(run.id)).status !== 'queued' && Date.now() < until) await new Promise((resolve) => setTimeout(resolve, 20));
      assert.equal((await t.platform.store.runs.get(run.id)).status, 'queued');
      const other = await start('respond');
      await new Promise((resolve) => setTimeout(resolve, 300));
      assert.equal((await t.platform.store.runs.get(other.id)).status, 'queued');

      slow = false;
      await t.platform.store.control.goOn();
      const [first, second] = await Promise.all([run, other].map(({ id }) => t.platform.runs.wait(id, { timeoutMs: 5_000 })));
      assert.equal(first!.status, 'succeeded');
      assert.equal(second!.status, 'succeeded');
    } finally {
      await worker.stop();
    }
  });
});

describe('runs in the hands of people', () => {
  it('tries a failed run again from where it stopped', async () => {
    await t.save(flow('two-steps', { pattern: { type: 'pipeline', steps: ['helper', 'helper'] } }));
    let fail = true;
    let first = 0;
    t.say((request) => {
      if (request.messages.some((message) => String(message.content).includes('one'))) {
        if (fail) return { status: 400, error: 'broken' };
        return 'two';
      }
      first++;
      return 'one';
    });
    const failed = await t.work(await start('two-steps'));
    assert.equal(failed.status, 'failed');
    fail = false;
    const again = await t.work(await t.platform.runs.retry(failed.id));
    assert.equal(again.status, 'succeeded');
    assert.equal(again.output?.text, 'two');
    assert.equal(first, 1, 'the first step was not paid for twice');
  });

  it('branches from a saved step', async () => {
    let second = 0;
    t.say((request) => (request.messages.some((message) => String(message.content).includes('first result')) ? `end ${++second}` : 'first result'));
    const run = await t.work(await start('two-steps', 'go'));
    assert.equal(run.output?.text, 'end 1');
    const steps = await t.platform.runs.steps(run.id);
    assert.ok(steps.length >= 2);
    const fork = await t.work(await t.platform.runs.fork(run.id, { checkpoint: steps[0]!.checkpoint, by: 'test' }));
    assert.equal(fork.status, 'succeeded');
    assert.equal(fork.output?.text, 'end 2');
    assert.equal(fork.parentRunId, run.id);
  });

  it('lets the model decide when nobody answers in time', async () => {
    await t.save(
      flow('ask-first', {
        pattern: {
          type: 'graph',
          nodes: {
            ask: { type: 'decision', by: 'person', timeoutMs: 1_000, question: 'Which way?', options: [{ id: 'left', description: 'Go left' }, { id: 'right', description: 'Go right' }] },
          },
          edges: [{ from: 'start', to: 'ask' }, { from: 'ask', to: 'end' }],
        },
      }),
    );
    t.say(() => JSON.stringify({ choice: 'right', reason: 'It is shorter' }));
    const waiting = await t.work(await start('ask-first'));
    assert.equal(waiting.status, 'waiting');
    await new Promise((resolve) => setTimeout(resolve, 1_050));
    await new Clock(t.platform).once('questions');
    const done = await t.work(waiting);
    assert.equal(done.status, 'succeeded');
    assert.match(done.output!.text, /right/);
  });
});

describe('monitors', () => {
  const check = async (name: string) => t.platform.monitors.check((await t.platform.store.definitions.get('monitor', name)).spec);

  it('responds once when something breaks, and once when it is back', async () => {
    await t.save(monitor('shop', { source: { type: 'http', url: site.url }, on: 'failure', failures: 2, onRecovery: true }));
    answer = { status: 200, body: { ok: true } };
    assert.equal((await check('shop')).runs.length, 0);
    answer = { status: 503, body: 'down' };
    assert.equal((await check('shop')).runs.length, 0, 'once can be a hiccup');
    const { runs } = await check('shop');
    assert.equal(runs.length, 1);
    assert.equal((await check('shop')).runs.length, 0, 'it is still the same outage');
    answer = { status: 200, body: { ok: true } };
    const back = await check('shop');
    assert.deepEqual(back.events.map((event) => event.reason), ['recovery']);

    t.say(() => 'restarted it');
    const run = await t.work(await t.platform.store.runs.get(runs[0]!));
    assert.equal(run.status, 'succeeded');
    assert.equal(run.metadata.outside, true);
    assert.equal((run.input as { reason: string }).reason, 'failure');
  });

  it('hands over only what is new, and nothing on the first look', async () => {
    await t.save(monitor('tickets', { source: { type: 'http', url: site.url }, on: 'new', select: 'tickets', when: 'item.urgent == true' }));
    answer = { status: 200, body: { tickets: [{ id: 1, urgent: true }] } };
    assert.equal((await check('tickets')).runs.length, 0);
    answer = { status: 200, body: { tickets: [{ id: 3, urgent: false }, { id: 2, urgent: true }, { id: 1, urgent: true }] } };
    const { runs } = await check('tickets');
    assert.equal(runs.length, 1);
    assert.deepEqual(((await t.platform.store.runs.get(runs[0]!)).input as { item: unknown }).item, { id: 2, urgent: true });
    assert.equal((await check('tickets')).runs.length, 0);
    t.say(() => 'ok');
    await t.work(await t.platform.store.runs.get(runs[0]!));
  });

  it('watches through a plugged-in API and on a timer', async () => {
    await t.save(
      { kind: 'api', spec: { name: 'stock', baseUrl: site.url, operations: { level: { description: 'How many are left', path: '/level' }, empty: { description: 'Empty it', path: '/empty', method: 'POST' } } } } as never,
      monitor('low', { source: { type: 'tool', tool: 'api:stock/level' }, on: 'condition', when: 'value.left < 5', every: 5 }),
    );
    answer = { status: 200, body: { left: 9 } };
    await t.platform.monitors.sync();
    await t.platform.store.monitorTimers.set('low', Date.now() - 1);
    await t.platform.monitors.tick();
    assert.equal((await t.platform.store.monitorStates.find('low'))?.checks, 1);
    answer = { status: 200, body: { left: 2 } };
    assert.equal((await check('low')).runs.length, 1);
    assert.equal((await check('low')).runs.length, 0, 'the condition still holds, so it is not news');
    await t.save(monitor('wrong', { source: { type: 'tool', tool: 'api:stock/empty' }, on: 'change' }));
    const { reading } = await check('wrong');
    assert.equal(reading.ok, false);
    assert.match(reading.message!, /changes something/);
    assert.equal(site.seen.filter((entry) => entry.path === '/empty').length, 0);
  });
});

describe('webhooks', () => {
  const request = (body: unknown, headers: Record<string, string> = {}): HookRequest => ({ body: typeof body === 'string' ? body : JSON.stringify(body), headers: { 'content-type': 'application/json', ...headers }, query: {} });

  it('takes a GitHub event once, with a right signature only', async () => {
    const hook = await t.platform.hooks.create({ name: 'repo', workflow: 'respond', verify: 'github', secret: 'shh-shh', input: 'Event {{event}}: {{body.action}}', by: 'test' });
    const body = JSON.stringify({ action: 'opened' });
    const signed = (secret: string) => request(body, { 'x-hub-signature-256': `sha256=${createHmac('sha256', secret).update(body).digest('hex')}`, 'x-github-event': 'issues', 'x-github-delivery': 'd-1' });
    await assert.rejects(t.platform.hooks.receive(hook.id, signed('wrong')), /signature/);
    const first = await t.platform.hooks.receive(hook.id, signed('shh-shh'));
    assert.equal(first.kind, 'run');
    const again = await t.platform.hooks.receive(hook.id, signed('shh-shh'));
    assert.deepEqual(again, { ...first, created: false });
    const run = await t.platform.store.runs.get((first as { runId: string }).runId);
    assert.equal(run.input, 'Event issues: opened');
    assert.equal(run.metadata.outside, true);
    t.say(() => 'ok');
    await t.work(run);
  });

  it('knows how Slack, Discord and Telegram sign', async () => {
    const now = Math.floor(Date.now() / 1_000);
    const slack = (at: number) => request('{"a":1}', { 'x-slack-request-timestamp': String(at), 'x-slack-signature': `v0=${createHmac('sha256', 's').update(`v0:${at}:{"a":1}`).digest('hex')}` });
    assert.equal(verifyHook('slack', 's', slack(now)), true);
    assert.equal(verifyHook('slack', 's', slack(now - 3_600)), false, 'an old request sent again');
    assert.equal(verifyHook('slack', 'x', slack(now)), false);

    const { publicKey, privateKey } = generateKeyPairSync('ed25519');
    const raw = publicKey.export({ type: 'spki', format: 'der' }).subarray(-32).toString('hex');
    const discord = (body: string, signedBody = body) => request(body, { 'x-signature-timestamp': String(now), 'x-signature-ed25519': sign(null, Buffer.from(`${now}${signedBody}`), privateKey).toString('hex') });
    assert.equal(verifyHook('discord', raw, discord('{"type":1}')), true);
    assert.equal(verifyHook('discord', raw, discord('{"type":2}', '{"type":1}')), false);

    assert.equal(verifyHook('token', 'secret', request('{}', { 'x-telegram-bot-api-secret-token': 'secret' })), true);
    assert.equal(verifyHook('token', 'secret', request('{}')), false);
    const hook = await t.platform.hooks.create({ name: 'chat', workflow: 'respond', verify: 'discord', secret: raw, by: 'test' });
    assert.deepEqual(await t.platform.hooks.receive(hook.id, discord('{"type":1}')), { kind: 'reply', body: { type: 1 } });
  });
});

describe('schedules and notifications', () => {
  it('starts a workflow at its time, once', async () => {
    const { store, schedules } = t.platform;
    const schedule = await schedules.save({ name: 'morning', workflow: 'respond', cron: '0 7 * * *', timezone: 'America/New_York', input: 'Good morning', enabled: true, skipIfRunning: true, createdBy: 'test' });
    const next = await store.scheduleTimers.at(schedule.id);
    assert.ok(next && next > Date.now());
    await assert.rejects(schedules.save({ ...schedule, cron: 'every day' }), /not a schedule/);
    await store.scheduleTimers.set(schedule.id, Date.now() - 5);
    await Promise.all([schedules.tick(), schedules.tick()]);
    const runs = await store.runs.list({ trigger: `schedule:${schedule.id}`, limit: 10 });
    assert.equal(runs.length, 1);
    assert.equal(await store.scheduleTimers.at(schedule.id), next);
    t.say(() => 'ok');
    await t.work(runs[0]!);
  });

  it('tells an app that a run is done, and tries again when it is not there', async () => {
    const inbox: Array<{ headers: Record<string, unknown>; body: string }> = [];
    let up = false;
    const app = await webServer((entry, response) => {
      inbox.push(entry);
      response.statusCode = up ? 204 : 502;
      response.end();
    });
    try {
      await t.save(flow('tell', { notifyUrl: `${app.url}/in` }));
      t.say(() => 'all good');
      const run = await t.work(await start('tell'), undefined);
      await t.platform.notifier.runChanged(run);
      await t.platform.notifier.tick();
      assert.equal(inbox.length, 1);
      up = true;
      for (const id of (await t.platform.store.notificationTimers.all()).keys()) await t.platform.store.notificationTimers.set(id, 0);
      await t.platform.notifier.tick();
      assert.equal(inbox.length, 2);
      const { headers, body } = inbox[1]!;
      const signature = createHmac('sha256', t.platform.store.secrets.sign('notifications')).update(`${headers['x-orchestrator-timestamp']}.${body}`).digest('hex');
      assert.equal(headers['x-orchestrator-signature'], `sha256=${signature}`);
      const message = JSON.parse(body) as { event: string; text: string };
      assert.equal(message.event, 'run.succeeded');
      assert.match(message.text, /"tell" is done\nall good/);
      assert.equal((await t.platform.store.notificationTimers.all()).size, 0);
    } finally {
      await app.close();
    }
  });
});

describe('backups', () => {
  it('writes everything down and brings it back', async () => {
    const folder = await mkdtemp(join(tmpdir(), 'orch-backup-'));
    const other = await testKv();
    try {
      await t.platform.store.secrets.set('KEEP_ME', 'a very secret thing');
      const backup = await writeBackup(t.platform.kv, folder, 2);
      assert.ok(backup.keys > 20);
      const path = join(folder, backup.file);
      assert.equal(await restoreBackup(other, path), backup.keys);
      const names = async (kv: typeof other) => (await kv.cmd<string[]>('HKEYS', kv.key('secrets'))).sort();
      assert.deepEqual(await names(other), await names(t.platform.kv as typeof other));
      assert.equal(await other.cmd('GET', other.key('settings')), await t.platform.kv.cmd('GET', t.platform.kv.key('settings')));
      await assert.rejects(restoreBackup(other, path), /already holds/);
      assert.equal(await restoreBackup(other, path, { replace: true }), backup.keys);
      await writeBackup(t.platform.kv, folder, 2);
      await writeBackup(t.platform.kv, folder, 2);
      const kept = await listBackups(folder);
      assert.equal(kept.length, 2);
      assert.ok(!kept.some(({ file }) => file === backup.file));
    } finally {
      await rm(folder, { recursive: true, force: true });
      await other.wipe();
    }
  });
});
