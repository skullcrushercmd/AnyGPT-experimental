import { errorMessage } from '../errors.ts';
import type { Platform } from '../platform.ts';
import { withLock } from '../store/records.ts';
import { isFinished } from '../store/runs.ts';
import { resourceOf } from '../pool/api.ts';
import { listBackups, writeBackup } from './backup.ts';

interface Job {
  name: string;
  everyMs: number;
  /** Rests while everything is stopped. */
  rests: boolean;
  /** Only one process does it at a time. Jobs without this share the work out themselves. */
  alone?: boolean;
  work: () => Promise<unknown>;
}

/** Everything that happens at set times. Any number of processes can run one. */
export class Clock {
  private readonly platform: Platform;
  private readonly jobs: Job[];
  private readonly timers = new Set<NodeJS.Timeout>();
  private readonly busy = new Set<Promise<void>>();
  private stopping = false;

  constructor(platform: Platform, extra: Job[] = []) {
    this.platform = platform;
    const { monitors, schedules, notifier, evals, models } = platform;
    this.jobs = [
      { name: 'monitors', everyMs: 1_000, rests: true, work: () => monitors.tick() },
      { name: 'monitor-list', everyMs: 5_000, rests: true, alone: true, work: () => monitors.sync() },
      { name: 'schedules', everyMs: 1_000, rests: true, work: () => schedules.tick() },
      { name: 'notifications', everyMs: 1_000, rests: false, work: () => notifier.tick() },
      { name: 'questions', everyMs: 2_000, rests: true, alone: true, work: () => this.settleLate() },
      { name: 'tests', everyMs: 1_000, rests: true, work: () => evals.tick() },
      { name: 'model-choice', everyMs: 3_000, rests: true, work: () => models.tick() },
      { name: 'api-health', everyMs: 5_000, rests: true, alone: true, work: () => this.checkApis() },
      { name: 'sandboxes', everyMs: 300_000, rests: false, alone: true, work: () => this.reapSandboxes() },
      { name: 'old-runs', everyMs: 3_600_000, rests: false, alone: true, work: () => platform.store.runs.sweep(Date.now() - platform.settings.ORCH_RETENTION_DAYS * 86_400_000) },
      { name: 'backup', everyMs: 600_000, rests: false, alone: true, work: () => this.backUp() },
      { name: 'engine-care', everyMs: 10_000, rests: true, alone: true, work: () => platform.care.tick() },
      ...extra,
    ];
  }

  start(): void {
    for (const job of this.jobs) this.plan(job, Math.random() * Math.min(job.everyMs, 5_000));
  }

  private plan(job: Job, delayMs: number): void {
    const timer = setTimeout(() => {
      this.timers.delete(timer);
      const turn: Promise<void> = this.turn(job).finally(() => {
        this.busy.delete(turn);
        if (!this.stopping) this.plan(job, job.everyMs);
      });
      this.busy.add(turn);
    }, delayMs);
    this.timers.add(timer);
  }

  private async turn(job: Job): Promise<void> {
    const { store, kv, log } = this.platform;
    try {
      if (job.rests && (await store.control.halted())) return;
      if (job.alone) await withLock(kv, `clock:${job.name}`, 600_000, job.work);
      else await job.work();
    } catch (error) {
      log('warn', 'A regular job failed', { job: job.name, error: errorMessage(error) });
    }
  }

  /** Runs one job right now. */
  async once(name: string): Promise<void> {
    await this.jobs.find((job) => job.name === name)?.work();
  }

  /** Nobody answered in time, so the model decides. */
  private async settleLate(): Promise<void> {
    const { store, runs, log } = this.platform;
    for (const id of await store.questions.overdue()) {
      await runs.answer(id, { choice: 'decide', by: 'the clock' }).catch(async (error: unknown) => {
        log('warn', 'A late question could not be settled', { question: id, error: errorMessage(error) });
        await store.kv.cmd('ZREM', store.kv.key('questions:due'), id);
      });
    }
  }

  /** An API that rests is woken as soon as its health address says it is fine again. */
  private async checkApis(): Promise<void> {
    const { store, pool, apis, kv } = this.platform;
    for (const { spec } of await store.definitions.list('api')) {
      if (!spec.health || !(await pool.resting(resourceOf(spec)))) continue;
      if (!(await kv.cmd('SET', kv.key('lock', `health:${spec.name}`), 1, 'NX', 'EX', spec.health.everySeconds))) continue;
      await apis.checkHealth(spec);
    }
  }

  private async reapSandboxes(): Promise<void> {
    const { sandboxes, store, settings, log } = this.platform;
    const removed = await sandboxes.reap(settings.ORCH_SANDBOX_TTL_MS, async (runId) => {
      const run = await store.runs.find(runId);
      return Boolean(run && !isFinished(run.status));
    });
    if (removed.length) log('info', 'Removed sandboxes nobody used any more', { count: removed.length });
  }

  private async backUp(): Promise<void> {
    const { settings, kv, log } = this.platform;
    if (!settings.ORCH_BACKUP_DIR) return;
    const [newest] = await listBackups(settings.ORCH_BACKUP_DIR);
    if (newest && Date.now() - newest.at < 23.5 * 3_600_000) return;
    const { file, bytes, keys } = await writeBackup(kv, settings.ORCH_BACKUP_DIR, settings.ORCH_BACKUP_KEEP);
    log('info', 'Backup written', { file, bytes, keys });
  }

  async stop(graceMs = 5_000): Promise<void> {
    this.stopping = true;
    for (const timer of this.timers) clearTimeout(timer);
    this.timers.clear();
    await Promise.race([Promise.allSettled([...this.busy]), new Promise((resolve) => setTimeout(resolve, graceMs).unref())]);
  }
}
