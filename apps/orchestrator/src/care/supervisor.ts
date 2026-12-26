import { spawn, type ChildProcess } from 'node:child_process';
import type { Log } from '../platform.ts';
import type { CareStore, TrialCounts } from './records.ts';
import type { CareRepo } from './repo.ts';

export interface TrialLimits {
  /** Runs it has to finish before it is taken up. */
  runs: number;
  /** After this long fewer will do. */
  ms: number;
}

/** Decides what becomes of a version on trial. */
export function judgeTrial(counts: TrialCounts, elapsedMs: number, crashes: number, limits: TrialLimits): { verdict: 'wait' | 'take' | 'back'; reason: string } {
  if (crashes >= 2) return { verdict: 'back', reason: 'It crashed' };
  const trial = counts.trialGood + counts.trialBad;
  const main = counts.mainGood + counts.mainBad;
  const rate = (bad: number, all: number) => (all ? bad / all : 0);
  if (counts.trialBad > 0 && rate(counts.trialBad, trial) > rate(counts.mainBad, main)) return { verdict: 'back', reason: `${counts.trialBad} of its ${trial} runs hit an error in the engine, against ${counts.mainBad} of ${main} on the version in use` };
  if (trial >= limits.runs) return { verdict: 'take', reason: `It did ${trial} runs at least as well as the version in use` };
  if (elapsedMs >= limits.ms && crashes === 0) return { verdict: 'take', reason: trial ? `It did ${trial} runs well` : 'It ran without trouble, though there was little to do' };
  return { verdict: 'wait', reason: '' };
}

export interface SupervisorOptions {
  store: CareStore;
  repo: CareRepo | undefined;
  /** Folder of the installed app, used until a change is taken up. */
  installed: string;
  /** Its node_modules, first the app's own and then the workspace's. */
  packages: string[];
  limits: TrialLimits;
  /** How long a version that was just taken up is watched more closely. */
  watchMs: number;
  tickMs?: number;
  log: Log;
}

interface Child {
  process: ChildProcess;
  commit: string | undefined;
  startedAt: number;
}

/**
 * Starts the platform and switches between its versions. This program is small on purpose, and the loop
 * that changes the engine can't change it: whatever that loop does, this one can always go back.
 */
export class Supervisor {
  private readonly options: SupervisorOptions;
  private main: Child | undefined;
  private trial: (Child & { changeId: string; crashes: number }) | undefined;
  /** Times at which the main program stopped by itself. */
  private falls: number[] = [];
  private timer: NodeJS.Timeout | undefined;
  private busy = false;
  private stopping = false;

  constructor(options: SupervisorOptions) {
    this.options = options;
  }

  async start(): Promise<void> {
    await this.options.store.beat();
    await this.tick();
    this.timer = setInterval(() => void this.tick(), this.options.tickMs ?? 3_000);
  }

  private async tick(): Promise<void> {
    if (this.busy || this.stopping) return;
    this.busy = true;
    try {
      await this.options.store.beat();
      await this.keepMain();
      await this.keepTrial();
    } catch (error) {
      // Dragonfly may be away for a moment. What runs keeps running.
      this.options.log('warn', 'The switch-over program had a problem', { error: error instanceof Error ? error.message : String(error) });
      if (!this.main && !this.stopping) this.main = await this.launch(undefined, {}).catch(() => undefined);
    } finally {
      this.busy = false;
    }
  }

  private async keepMain(): Promise<void> {
    const { store, watchMs, log } = this.options;
    let current = await store.current();
    if (this.main && this.main.process.exitCode !== null) {
      this.falls = [...this.falls.filter((at) => Date.now() - at < 300_000), Date.now()];
      this.main = undefined;
      if (current && this.falls.length >= 3) {
        await this.goBack(current.changeId, 'It stopped three times within five minutes');
        current = await store.current();
        this.falls = [];
      }
    }
    if (current && Date.now() - current.since < watchMs) {
      // New kinds of trouble soon after a switch are the change's fault until shown otherwise.
      const since = current.since;
      const fresh = (await store.faults.list()).filter((fault) => fault.kind === 'repair' && fault.firstAt > since && fault.id !== 'f_queue');
      if (fresh.reduce((sum, fault) => sum + fault.count, 0) >= 3) {
        await this.goBack(current.changeId, `New errors came up after the switch: ${fresh.map((fault) => fault.title).join(', ')}`);
        current = await store.current();
      }
    }
    if (this.main && this.main.commit === current?.commit) return;
    if (this.main) await stop(this.main.process);
    // Wait a little longer after each fall, so that a broken set-up doesn't spin.
    const pause = Math.min(30_000, 500 * 2 ** this.falls.length);
    if (this.falls.length && Date.now() - this.falls.at(-1)! < pause) {
      this.main = undefined;
      return;
    }
    try {
      this.main = await this.launch(current?.commit, {});
    } catch (error) {
      if (!current) throw error;
      await this.goBack(current.changeId, `It could not be started: ${error instanceof Error ? error.message : String(error)}`);
      this.main = await this.launch(undefined, {});
    }
    log('info', 'Started', { version: current?.commit.slice(0, 10) ?? 'as installed' });
  }

  private async keepTrial(): Promise<void> {
    const { store, limits, log } = this.options;
    const wanted = await store.trial();
    if (this.trial && this.trial.changeId !== wanted?.changeId) {
      await stop(this.trial.process);
      this.trial = undefined;
    }
    if (!wanted) return;
    if (this.trial && this.trial.process.exitCode !== null) this.trial = { ...(await this.launchTrial(wanted)), crashes: this.trial.crashes + 1 };
    if (!this.trial) {
      try {
        this.trial = await this.launchTrial(wanted);
      } catch (error) {
        return this.endTrial(wanted.changeId, 'taken-back', `It could not be started: ${error instanceof Error ? error.message : String(error)}`);
      }
      log('info', 'Trying a change on some of the runs', { change: wanted.changeId });
    }
    const { verdict, reason } = judgeTrial(await store.counts(wanted.changeId), Date.now() - wanted.since, this.trial.crashes, limits);
    if (verdict === 'wait') return;
    if (verdict === 'take') await store.setCurrent({ commit: wanted.commit, changeId: wanted.changeId, since: Date.now() });
    await this.endTrial(wanted.changeId, verdict === 'take' ? 'active' : 'taken-back', reason);
  }

  private async endTrial(changeId: string, state: 'active' | 'taken-back', note: string): Promise<void> {
    const { store, log } = this.options;
    if (this.trial) await stop(this.trial.process);
    this.trial = undefined;
    await store.setTrial(undefined);
    const change = await store.changes.find(changeId);
    if (change) await store.changes.put(changeId, { ...change, state, note, changedAt: Date.now() });
    log('info', state === 'active' ? 'Took up a change' : 'Took back a change', { change: changeId, reason: note });
  }

  private async goBack(changeId: string, note: string): Promise<void> {
    const { store, log } = this.options;
    const changes = await store.changes.list();
    const change = changes.find((each) => each.id === changeId);
    const before = change && changes.find((each) => each.commit === change.base && each.state === 'active');
    await store.setCurrent(before ? { commit: before.commit, changeId: before.id, since: Date.now() } : undefined);
    if (change) await store.changes.put(changeId, { ...change, state: 'taken-back', note, changedAt: Date.now() });
    log('warn', 'Took back a change', { change: changeId, reason: note });
  }

  private async launch(commit: string | undefined, env: Record<string, string>): Promise<Child> {
    const { repo, installed, packages } = this.options;
    const folder = commit && repo ? await repo.version(commit, packages) : installed;
    const child = spawn(process.execPath, [`${folder}/src/main.ts`, 'start'], { cwd: process.cwd(), env: { ...process.env, ORCH_WEB_DIR: process.env.ORCH_WEB_DIR ?? `${installed}/dist/web`, ...env }, stdio: ['ignore', 'inherit', 'inherit'] });
    child.on('error', () => undefined);
    child.once('exit', () => void setTimeout(() => void this.tick(), 100));
    return { process: child, commit, startedAt: Date.now() };
  }

  private async launchTrial(wanted: { changeId: string; commit: string }) {
    const child = await this.launch(wanted.commit, { ORCH_ROLE: 'worker', ORCH_TRIAL: wanted.changeId, ORCH_WORKER_ID: `trial-${wanted.changeId}` });
    return { ...child, changeId: wanted.changeId, crashes: 0 };
  }

  async stop(): Promise<void> {
    this.stopping = true;
    clearInterval(this.timer);
    await Promise.all([this.main, this.trial].map((child) => child && stop(child.process)));
  }
}

async function stop(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) return;
  const gone = new Promise<void>((resolve) => child.once('exit', () => resolve()));
  child.kill('SIGTERM');
  const timer = setTimeout(() => child.kill('SIGKILL'), 35_000);
  await gone;
  clearTimeout(timer);
}
