import { errorMessage } from '../errors.ts';
import { Executor, type ExecutorOptions } from '../engine/executor.ts';
import type { Platform } from '../platform.ts';

export interface WorkerOptions extends Pick<ExecutorOptions, 'onFinished' | 'onFault'> {
  platform: Platform;
  /** Only take runs while this says yes, for example when a new version is being tried on a share of them. */
  mayClaim?: () => Promise<boolean>;
}

/** Takes runs from the queue and works on several at once. */
export class Worker {
  readonly executor: Executor;
  private readonly platform: Platform;
  private readonly mayClaim: () => Promise<boolean>;
  private readonly jobs = new Set<Promise<void>>();
  private readonly unsubscribe: Array<() => Promise<void>> = [];
  private loop: Promise<void> | undefined;
  private stopping = false;
  private wake: () => void = () => undefined;

  constructor(options: WorkerOptions) {
    const { platform } = options;
    this.platform = platform;
    this.mayClaim = options.mayClaim ?? (async () => true);
    this.executor = new Executor({
      services: platform,
      worker: platform.settings.ORCH_WORKER_ID,
      leaseMs: platform.settings.ORCH_LEASE_MS,
      retentionDays: platform.settings.ORCH_RETENTION_DAYS,
      onFinished: options.onFinished,
      onFault: options.onFault,
      log: platform.log,
    });
  }

  async start(): Promise<void> {
    const { kv, store } = this.platform;
    this.unsubscribe.push(
      await kv.subscribe('queue', () => this.wake()),
      await kv.subscribe('cancel', (id) => this.executor.cancel(id)),
      await store.control.onChange((what) => {
        if (what === 'halt') this.executor.stop('Everything was stopped');
        if (what === 'settings') this.platform.spend.forget();
        this.wake();
      }),
    );
    this.loop = this.run();
  }

  private async run(): Promise<void> {
    const { settings, store, log } = this.platform;
    let failures = 0;
    while (!this.stopping) {
      let took = false;
      try {
        if (this.jobs.size < settings.ORCH_WORKER_CONCURRENCY && !(await store.control.halted()) && (await this.mayClaim())) {
          const run = await store.runs.claim(settings.ORCH_WORKER_ID, settings.ORCH_LEASE_MS);
          if (run) {
            took = true;
            const job: Promise<void> = this.executor
              .execute(run)
              .catch((error: unknown) => log('error', 'A run could not be settled', { run: run.id, error: errorMessage(error) }))
              .finally(() => {
                this.jobs.delete(job);
                this.wake();
              });
            this.jobs.add(job);
          }
        }
        failures = 0;
      } catch (error) {
        failures++;
        log('warn', 'The queue could not be read', { error: errorMessage(error) });
      }
      if (took || this.stopping) continue;
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, failures ? Math.min(500 * 2 ** failures, 15_000) : settings.ORCH_POLL_MS);
        this.wake = () => {
          clearTimeout(timer);
          resolve();
        };
      });
    }
  }

  /** Lets go of every run. Each goes on from the same point on another worker, or here after a restart. */
  async stop(graceMs = 20_000): Promise<void> {
    this.stopping = true;
    this.wake();
    this.executor.stop();
    await Promise.race([Promise.allSettled([this.loop, ...this.jobs]), new Promise((resolve) => setTimeout(resolve, graceMs).unref())]);
    await Promise.all(this.unsubscribe.map((stop) => stop().catch(() => undefined)));
  }
}
