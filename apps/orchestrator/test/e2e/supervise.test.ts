import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { cp, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { CareStore, type Change } from '../../src/care/records.ts';
import { connectKv, type Kv } from '../../src/kv/client.ts';
import { scan } from '../../src/store/runs.ts';
import { TEST_DRAGONFLY_URL } from '../support/kv.ts';
import { modelServer } from '../support/model.ts';
import { startPlatform, until } from '../support/stack.ts';

/** The program that switches versions, with real commits and real processes. */

const APP = fileURLToPath(new URL('../..', import.meta.url));
const prefix = `e2e-${randomBytes(5).toString('hex')}:`;
let folder = '';
let base = '';
let kv: Kv;
let store: CareStore;
let model: Awaited<ReturnType<typeof modelServer>>;
let platform: Awaited<ReturnType<typeof startPlatform>>;

const git = (...args: string[]) => execFileSync('git', ['-c', 'user.name=test', '-c', 'user.email=test@localhost', ...args], { cwd: folder, encoding: 'utf8' }).trim();

/** A commit on top of the version in use, and the record of it as the loop would leave it. */
async function change(id: string, file: string, edit: (text: string) => string, state: Change['state'] = 'suggested'): Promise<Change> {
  git('checkout', '-q', '--detach', base);
  const path = join(folder, 'apps/orchestrator', file);
  await writeFile(path, edit(await readFile(path, 'utf8')));
  git('commit', '-qam', id);
  const made: Change = { id, faultId: 'f_test', title: id, summary: id, base, commit: git('rev-parse', 'HEAD'), branch: `care/${id}`, files: [{ path: file, status: 'M', added: 1, removed: 1 }], proof: [], state, createdAt: Date.now(), changedAt: Date.now() };
  git('checkout', '-q', '--detach', base);
  await store.changes.put(id, made);
  return made;
}
const guide = async () => (await platform.call('GET', '/api/guide')).guide as string;
const stateOf = async (id: string) => (await store.changes.find(id))!.state;

before(async () => {
  folder = await mkdtemp(join(tmpdir(), 'orch-repo-'));
  for (const part of ['src', 'package.json', 'tsconfig.json']) await cp(join(APP, part), join(folder, 'apps/orchestrator', part), { recursive: true });
  git('init', '-q');
  git('add', '-A');
  git('commit', '-qm', 'as installed');
  base = git('rev-parse', 'HEAD');
  kv = await connectKv({ url: TEST_DRAGONFLY_URL, prefix, onError: () => undefined });
  store = new CareStore(kv);
  model = await modelServer(() => 'Fine.');
  platform = await startPlatform({
    command: 'supervise',
    env: { ANYGPT_BASE_URL: model.baseUrl, ANYGPT_API_KEY: 'any', ORCH_KEY_PREFIX: prefix, ORCH_CARE: 'suggest', ORCH_CARE_REPO: folder, ORCH_CARE_TRIAL_RUNS: '3', ORCH_LOG_LEVEL: 'info', ORCH_LEASE_MS: '3000', ORCH_WORKER_CONCURRENCY: '2' },
  });
  await platform.call('POST', '/api/definitions', { items: [{ kind: 'agent', spec: { name: 'plain', instructions: 'Talk.' } }] });
});
after(async () => {
  await platform?.end();
  await model?.close();
  const keys = await scan(kv, `${prefix}*`);
  for (let i = 0; i < keys.length; i += 200) await kv.cmd('DEL', ...keys.slice(i, i + 200));
  await kv.close();
});

/** Keeps runs coming until something is true, and gives back how they ended. */
async function underLoad(what: string, look: () => Promise<boolean>): Promise<string[]> {
  const ids: string[] = [];
  await until(what, async () => {
    // While one version hands over to the next, the page may be away for a moment.
    const { run } = await platform.call('POST', '/api/runs', { agent: 'plain', input: 'Hi' });
    ids.push(run.id);
    return look();
  });
  return until('the runs to end', async () => {
    const runs = await Promise.all(ids.map(async (id) => (await platform.call('GET', `/api/runs/${id}`)).run.status as string));
    return runs.every((status) => ['succeeded', 'failed'].includes(status)) && runs;
  });
}

describe('switching to a better version', () => {
  it('tries a change on some runs, then takes it up', async () => {
    await change('c_good', 'src/app/guide.ts', (text) => text.replace(/export const GUIDE = `/, 'export const GUIDE = `A better guide.\n\n'));
    assert.doesNotMatch(await guide(), /A better guide/);
    await platform.call('POST', '/api/care/changes/c_good/take');
    const ended = await underLoad('the change to be taken up', async () => (await stateOf('c_good')) === 'active');
    assert.deepEqual([...new Set(ended)], ['succeeded']);
    const counts = await store.counts('c_good');
    assert.ok(counts.trialGood >= 3 && counts.trialBad === 0 && counts.mainGood > counts.trialGood, JSON.stringify(counts));
    base = (await store.current())!.commit;
    await until('the new version', async () => /A better guide/.test(await guide()));
  });

  it('takes a change back that crashes, and nothing else notices', async () => {
    await change('c_crash', 'src/queue/worker.ts', (text) => `throw new Error('broken on purpose');\n${text}`);
    await platform.call('POST', '/api/care/changes/c_crash/take');
    const ended = await underLoad('the change to be taken back', async () => (await stateOf('c_crash')) === 'taken-back');
    assert.deepEqual([...new Set(ended)], ['succeeded']);
    assert.match((await store.changes.find('c_crash'))!.note!, /crashed/);
    assert.match(await guide(), /A better guide/);
  });

  it('goes back by itself when the version in use keeps falling over', async () => {
    const broken = await change('c_late', 'src/http/server.ts', (text) => `throw new Error('broken on purpose');\n${text}`, 'active');
    await store.setCurrent({ commit: broken.commit, changeId: broken.id, since: Date.now() });
    await until('the way back', async () => (await stateOf('c_late')) === 'taken-back');
    await until('the platform to answer again', async () => (await guide()).length > 0);
    assert.equal((await platform.call('POST', '/api/runs', { agent: 'plain', input: 'Hi', waitMs: 10_000 })).run.status, 'succeeded');
  });
});
