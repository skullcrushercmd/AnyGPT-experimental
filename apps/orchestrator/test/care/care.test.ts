import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, beforeEach, describe, it } from 'node:test';
import { isProtected } from '../../src/care/repo.ts';
import type { Fault } from '../../src/care/records.ts';
import { judgeTrial } from '../../src/care/supervisor.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';
import type { WireRequest } from '../support/model.ts';

let t: TestPlatform;
let folder: string;

const git = (...args: string[]) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', ...args], { cwd: folder, encoding: 'utf8' }).trim();
const SOURCE = 'export const add = (a: number, b: number) => a - b;\nexport const slow = () => { const end = performance.now() + 20; while (performance.now() < end); return 1; };\n';
const OLD_TEST = "import assert from 'node:assert/strict';\nimport { it } from 'node:test';\nimport { add } from '../../src/math.ts';\nit('adds nothing', () => assert.equal(add(2, 0), 2));\n";
const NEW_TEST = `${OLD_TEST}it('adds', () => assert.equal(add(2, 2), 4));\n`;

before(async () => {
  folder = await mkdtemp(join(tmpdir(), 'care-repo-'));
  for (const [path, content] of Object.entries({ 'apps/engine/src/math.ts': SOURCE, 'apps/engine/src/config.ts': 'export const safe = true;\n', 'apps/engine/test/unit/math.test.ts': OLD_TEST, 'apps/engine/package.json': '{"type":"module"}\n', 'README.md': 'hi\n' })) {
    await mkdir(join(folder, path, '..'), { recursive: true });
    await writeFile(join(folder, path), content);
  }
  git('init', '-q', '-b', 'main');
  git('add', '-A');
  git('commit', '-q', '-m', 'start');
  t = await testPlatform({
    env: { ORCH_CARE: 'auto', ORCH_CARE_REPO: folder, ORCH_CARE_PATH: 'apps/engine', ORCH_CARE_SETUP: '', ORCH_CARE_INSTALL: '', ORCH_CARE_CHECKS: "node --test 'test/unit/*.test.ts'", ORCH_CARE_TEST: 'node --test', ORCH_CARE_REVIEWER_MODEL: 'other' },
  });
});
after(async () => {
  await t.close();
  await rm(folder, { recursive: true, force: true });
});
beforeEach(async () => {
  for (const fault of await t.platform.care.store.faults.list()) await t.platform.care.store.faults.remove(fault.id);
});

const who = (request: WireRequest) => (/You review changes/.test(String(request.messages[0]!.content)) ? 'reviewer' : /You change the engine/.test(String(request.messages[0]!.content)) ? 'builder' : 'planner');
const used = (request: WireRequest) => {
  const lastUser = request.messages.map((message) => message.role).lastIndexOf('user');
  return request.messages.slice(lastUser).filter((message) => message.role === 'tool').length;
};

/** Lets the loop work until the fault is settled. */
async function settle(fault: Fault, writes: Array<Array<[path: string, content: string]>>): Promise<Fault> {
  let turn = 0;
  const seen: string[] = [];
  t.say((request) => {
    const name = who(request);
    if (name === 'planner') return 'Plan: fix the sum in src/math.ts';
    if (name === 'reviewer') {
      assert.equal(request.model, 'other');
      return JSON.stringify({ approved: true, feedback: 'fine' });
    }
    const files = writes[Math.min(turn, writes.length - 1)]!;
    if (used(request) === 0) seen.push(String(request.messages.findLast((message) => message.role === 'user')!.content));
    if (used(request) < files.length) {
      const [path, content] = files[used(request)]!;
      return { tools: [['code_write', { path, content }]] };
    }
    turn++;
    return 'Fixed the sum.';
  });
  for (let i = 0; i < 12; i++) {
    await t.platform.care.tick();
    const next = await t.platform.store.runs.claim('w1', 5_000);
    if (next) await t.executor().execute(next);
    const now = (await t.platform.care.store.faults.find(fault.id))!;
    if (now.state === 'changed' || now.state === 'failed') return { ...now, evidence: seen.join('\n---\n') };
  }
  throw new Error('It never settled');
}

describe('the loop that looks after the engine', () => {
  it('counts the same mistake once, wherever it happens', async () => {
    const run = await t.start('nothing').catch(async () => {
      await t.save({ kind: 'agent', spec: { name: 'a', instructions: 'x' } }, { kind: 'workflow', spec: { name: 'nothing', pattern: { type: 'single', agent: 'a' } } });
      return t.start('nothing');
    });
    const wrong = (value: string) => Object.assign(new TypeError(`Cannot read ${value}`), { stack: `TypeError: Cannot read ${value}\n    at plan (file:///srv/orch/src/engine/plan.ts:${value.length}:5)\n    at run (file:///srv/orch/src/engine/graph.ts:9:1)` });
    await t.platform.faulted(wrong('a'), run);
    await t.platform.faulted(wrong('something else'), run);
    const faults = await t.platform.care.store.faults.list();
    assert.equal(faults.length, 1);
    assert.equal(faults[0]!.count, 2);
    assert.match(faults[0]!.title, /TypeError in src\/engine\/plan\.ts/);
    await t.platform.runs.cancel(run.id);
  });

  it('proves a fix, and keeps it as a commit without touching the checkout', async () => {
    const fault = await t.platform.care.report({ id: 'f_sum', kind: 'repair', title: 'Sums are wrong', evidence: 'add(2, 2) gives 0', outside: true });
    const settled = await settle(fault, [[['test/unit/math.test.ts', NEW_TEST], ['src/math.ts', SOURCE.replace('a - b', 'a + b')]]]);
    assert.equal(settled.state, 'changed', settled.note);
    const change = await t.platform.care.change(settled.changeId!);
    assert.ok(change.proof.includes('The new test fails on the old code and passes on the new one'));
    assert.deepEqual(change.files.map(({ path }) => path).sort(), ['src/math.ts', 'test/unit/math.test.ts']);
    assert.match(git('show', '-s', '--format=%B', change.branch), /Sums are wrong[\s\S]*Fixed the sum/);
    assert.match(git('show', `${change.branch}:apps/engine/src/math.ts`), /a \+ b/);
    assert.equal(git('status', '--porcelain'), '');
    assert.match(await readFile(join(folder, 'apps/engine/src/math.ts'), 'utf8'), /a - b/);
    // Nothing is there to switch versions, so it waits and says so.
    assert.equal(change.state, 'suggested');
    assert.match(change.note!, /supervise/);
  });

  it('sends back a fix that proves nothing, and one that touches what it may not', async () => {
    const fault = await t.platform.care.report({ id: 'f_two', kind: 'repair', title: 'Sums are wrong again', evidence: 'x', outside: true });
    const settled = await settle(fault, [
      [['test/unit/extra.test.ts', OLD_TEST], ['src/math.ts', `${SOURCE}// nothing\n`]],
      [['src/config.ts', 'export const safe = false;\n'], ['test/unit/extra.test.ts', NEW_TEST], ['src/math.ts', SOURCE.replace('a - b', 'a + b')]],
      [['src/config.ts', 'export const safe = true;\n']],
    ]);
    assert.equal(settled.state, 'changed', settled.note);
    assert.match(settled.evidence, /passes on the old code too/);
    assert.match(settled.evidence, /may not be changed: src\/config\.ts/);
    const change = await t.platform.care.change(settled.changeId!);
    assert.ok(!change.files.some(({ path }) => path === 'src/config.ts'));
  });

  it('gives up on a change that weakens a test', async () => {
    const fault = await t.platform.care.report({ id: 'f_three', kind: 'repair', title: 'Hard one', evidence: 'x', outside: true });
    const settled = await settle(fault, [[['test/unit/math.test.ts', "import { it } from 'node:test';\nit('is fine', () => undefined);\n"], ['src/math.ts', `${SOURCE}// changed\n`]]]);
    assert.equal(settled.state, 'failed');
    assert.equal(settled.tries, 2);
    assert.match(settled.evidence, /only be added to/);
    assert.equal(settled.changeId, undefined);
  });

  it('wants to see that an improvement is one', async () => {
    const measure = "import { slow } from './src/math.ts';\nconst start = performance.now();\nslow();\nconsole.log(performance.now() - start);\n";
    const test = "import assert from 'node:assert/strict';\nimport { it } from 'node:test';\nimport { slow } from '../../src/math.ts';\nit('still answers', () => assert.equal(slow(), 1));\n";
    const fault = await t.platform.care.report({ id: 'f_four', kind: 'improve', title: 'Quicker', evidence: 'slow() is slow', outside: false });
    const settled = await settle(fault, [
      [['measure.mjs', measure], ['test/unit/slow.test.ts', test], ['src/math.ts', `${SOURCE}// no change\n`]],
      [['src/math.ts', SOURCE.replace('+ 20', '+ 2')]],
    ]);
    assert.equal(settled.state, 'changed', settled.note);
    assert.match(settled.evidence, /not clearly better/);
    const change = await t.platform.care.change(settled.changeId!);
    assert.ok(change.proof.some((line) => /^Measured: /.test(line)));
    assert.ok(!change.files.some(({ path }) => path === 'measure.mjs'));
  });

  it('never lets anyone else use its tools', async () => {
    assert.ok(!t.platform.tools.names().some((name) => name.startsWith('care.')));
    await assert.rejects(t.save({ kind: 'agent', spec: { name: 'thief', instructions: 'x', tools: ['care.keep'] } }), /care\.keep/);
  });

  it('refuses a patch that a sandbox made up', async () => {
    const { repo } = t.platform.care;
    const base = await repo!.head();
    const patch = (path: string, mode = '100644') => Buffer.from(`diff --git a/${path} b/${path}\nnew file mode ${mode}\n--- /dev/null\n+++ b/${path}\n@@ -0,0 +1 @@\n+hello\n`);
    const commit = (content: Buffer) => repo!.commit({ base, branch: 'care/x', patch: content, message: 'x' });
    await assert.rejects(commit(patch('src/care/care.ts')), /may not/);
    await assert.rejects(commit(patch('../../README.md')));
    await assert.rejects(commit(patch('src/link.ts', '120000')), /ordinary file/);
    assert.equal(git('branch', '--list', 'care/x'), '');
    assert.equal((await commit(patch('src/new.ts'))).files[0]!.path, 'src/new.ts');
    for (const path of ['src/engine/protect.ts', 'package.json', '.env', 'src/app/spend.ts', 'web/app.tsx', 'test/care/care.test.ts']) assert.equal(isProtected(path), true, path);
    for (const path of ['src/engine/plan.ts', 'test/unit/x.test.ts', 'src/tools/web/page.ts']) assert.equal(isProtected(path), false, path);
  });
});

describe('a version on trial', () => {
  const limits = { runs: 10, ms: 1_000 };
  const counts = (trialGood: number, trialBad: number, mainGood = 90, mainBad = 0) => ({ trialGood, trialBad, mainGood, mainBad });
  it('is taken up when it does as well, and taken back when it does not', () => {
    assert.equal(judgeTrial(counts(3, 0), 10, 0, limits).verdict, 'wait');
    assert.equal(judgeTrial(counts(10, 0), 10, 0, limits).verdict, 'take');
    assert.equal(judgeTrial(counts(0, 1), 10, 0, limits).verdict, 'back');
    assert.equal(judgeTrial(counts(9, 1, 80, 20), 10, 0, limits).verdict, 'take', 'the old one is no better');
    assert.equal(judgeTrial(counts(0, 0), 2_000, 0, limits).verdict, 'take');
    assert.equal(judgeTrial(counts(5, 0), 2_000, 1, limits).verdict, 'wait');
    assert.equal(judgeTrial(counts(50, 0), 10, 2, limits).verdict, 'back');
  });
});
