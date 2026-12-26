import { AppError, CancelledError, errorCode, errorMessage, LeaseLostError, LimitError } from '../errors.ts';
import { ModelError } from '../gateway/chat.ts';
import { ResourceRefused } from '../pool/pool.ts';
import { redactText } from '../redact.ts';
import { isFinished, type Run, type RunError, type RunStatus } from '../store/runs.ts';
import { DragonflySaver } from './checkpointer.ts';
import { PauseRun, RunContext, type Services } from './context.ts';
import { runGraph } from './graph.ts';

export interface ExecutorOptions {
  services: Services;
  worker: string;
  leaseMs: number;
  retentionDays: number;
  onFinished?: (run: Run) => Promise<void>;
  /** An error that looks like the engine's own fault, for the loop that repairs it. */
  onFault?: (error: unknown, run: Run) => Promise<void>;
  log: (level: 'info' | 'warn' | 'error', message: string, data?: Record<string, unknown>) => void;
}

/** Why a worker lets go of a run that isn't finished. */
export class StopWork extends Error {
  constructor(message = 'The worker is stopping') {
    super(message);
    this.name = 'StopWork';
  }
}

interface Ending {
  status: RunStatus;
  output?: Run['output'];
  error?: RunError;
  delayMs?: number;
  paused?: boolean;
  event: string;
}

/** Works on one claimed run until it ends, waits, or has to stop. */
export class Executor {
  private readonly options: ExecutorOptions;
  private readonly saver: DragonflySaver;
  private readonly active = new Map<string, AbortController>();

  constructor(options: ExecutorOptions) {
    this.options = options;
    this.saver = new DragonflySaver(options.services.store.kv);
  }

  get running(): number {
    return this.active.size;
  }

  /** Someone cancelled this run. */
  cancel(runId: string): void {
    this.active.get(runId)?.abort(new CancelledError());
  }

  /** Lets go of everything. The runs go on from the same point on the next worker. */
  stop(reason?: string): void {
    for (const abort of this.active.values()) abort.abort(new StopWork(reason));
  }

  async execute(run: Run): Promise<void> {
    const { services, worker, leaseMs, log } = this.options;
    const { store, telemetry } = services;
    const abort = new AbortController();
    this.active.set(run.id, abort);
    const started = Date.now();
    let counted = started;
    const sinceLast = () => {
      const now = Date.now();
      const passed = now - counted;
      counted = now;
      return passed;
    };
    const limitMs = run.limits.timeoutMs ?? services.config.defaultLimits.timeoutMs;
    const clock = setTimeout(() => abort.abort(new LimitError(`The run worked longer than its limit of ${Math.round(limitMs / 1000)} seconds`)), Math.max(1, Math.min(limitMs - run.activeMs, 2 ** 31 - 1)));
    let beating = false;
    const heart = setInterval(async () => {
      if (beating) return;
      beating = true;
      try {
        const { owned, cancel } = await store.runs.heartbeat(run.id, worker, leaseMs, sinceLast());
        if (!owned) abort.abort(new LeaseLostError(run.id));
        else if (cancel) abort.abort(new CancelledError());
      } catch (error) {
        log('warn', 'A heartbeat failed', { run: run.id, error: errorMessage(error) });
        if (Date.now() - counted > leaseMs) abort.abort(new LeaseLostError(run.id));
      } finally {
        beating = false;
      }
    }, leaseMs / 3);

    let ending: Ending;
    try {
      if (run.cancelRequested) throw new CancelledError();
      await store.questions.answeredSince(run.id); // From here on, new answers count as new.
      const bundle = await store.runs.bundle(run.bundleHash);
      const ctx = new RunContext({ run, bundle, services, signal: abort.signal, secrets: await store.secrets.all() });
      await ctx.emit(run.attempt > 1 || run.resume ? 'run.resumed' : 'run.started', { attempt: run.attempt });
      const root = telemetry.root(run.id, run.traceparent);
      const attributes = { 'gen_ai.operation.name': 'invoke_workflow', 'gen_ai.workflow.name': run.workflow, 'orch.run.id': run.id, 'orch.trigger': run.trigger, 'orch.attempt': run.attempt };
      const result = await telemetry.span(root, `invoke_workflow ${run.workflow}`, { attributes }, (span) =>
        runGraph(ctx, {
          workflow: bundle.workflow,
          thread: run.id,
          input: run.input,
          outside: ctx.outside,
          frame: { path: '', node: '', workflow: bundle.workflow, span, depth: 0 },
          saver: this.saver,
        }),
      );
      ending = result.output
        ? { status: 'succeeded', output: { text: result.output.text, ...(result.output.data === undefined ? {} : { data: result.output.data }) }, event: 'run.succeeded' }
        : { status: 'waiting', event: 'run.waiting' };
    } catch (raw) {
      ending = await this.failed(abort.signal.aborted ? abort.signal.reason : raw, run);
    } finally {
      clearInterval(heart);
      clearTimeout(clock);
      this.active.delete(run.id);
    }
    // Branches that were still going must not go on without the run.
    abort.abort(new StopWork('The run has ended'));
    if (ending.event === 'lost') return;
    await this.settle(run, ending, sinceLast(), Date.now() - started);
  }

  private async failed(error: unknown, run: Run): Promise<Ending> {
    const { log, worker, onFault } = this.options;
    if (error instanceof LeaseLostError) {
      log('warn', 'Another worker has this run now', { run: run.id, worker });
      return { status: 'queued', event: 'lost' };
    }
    if (error instanceof CancelledError) return { status: 'cancelled', error: { code: 'cancelled', message: 'The run was cancelled' }, event: 'run.cancelled' };
    if (error instanceof StopWork) return { status: 'queued', paused: true, event: 'run.paused' };
    if (error instanceof PauseRun) return { status: 'queued', paused: true, delayMs: Math.max(0, error.until - Date.now()), error: { code: 'paused', message: error.message }, event: 'run.paused' };
    const secrets = Object.values(await this.options.services.store.secrets.all().catch(() => ({})));
    const node = (error as { node?: string } | null)?.node;
    const shown: RunError = { code: errorCode(error), message: redactText(errorMessage(error), secrets).slice(0, 4_000), ...(node ? { node } : {}) };
    const passing = (error instanceof ModelError && error.retry) || (error instanceof ResourceRefused && error.reason === 'rest') || isConnection(error);
    if (passing && run.attempt < run.maxAttempts) {
      const delayMs = Math.min(5_000 * 2 ** (run.attempt - 1), 300_000);
      return { status: 'queued', delayMs, error: shown, event: 'run.retrying' };
    }
    if (!(error instanceof AppError) && !passing) {
      log('error', 'A run failed through an error in the engine', { run: run.id, node, error: errorMessage(error), stack: error instanceof Error ? error.stack : undefined });
      await onFault?.(error, run).catch(() => undefined);
    }
    return { status: 'failed', error: shown, event: 'run.failed' };
  }

  private async settle(run: Run, ending: Ending, activeMs: number, tookMs: number): Promise<void> {
    const { services, worker, retentionDays, onFinished, log } = this.options;
    const { store, telemetry, sandboxes } = services;
    // The event goes first, so whoever follows the run sees it before the status changes under them.
    await store.runs.addEvent(run.id, ending.event, {
      ...(ending.error ? { error: ending.error } : {}),
      ...(ending.output ? { text: ending.output.text.slice(0, 20_000) } : {}),
      ...(ending.delayMs ? { again: Date.now() + ending.delayMs } : {}),
    });
    const { event: _event, ...result } = ending;
    const settled = await store.runs.settle(run.id, worker, { ...result, activeMs });
    if (!settled) return;
    telemetry.workflowTime.record(tookMs / 1000, { 'gen_ai.workflow.name': run.workflow });
    if (settled.status === 'waiting') {
      await sandboxes.pause(run.id).catch((error: unknown) => log('warn', 'A sandbox could not be paused', { run: run.id, error: errorMessage(error) }));
      // An answer that came in while the last branch was still working would otherwise wait forever.
      if (await store.questions.answeredSince(run.id)) await store.runs.requeue(run.id, ['waiting'], 'answers').catch(() => undefined);
    }
    if (isFinished(settled.status)) {
      telemetry.runs.add(1, { 'gen_ai.workflow.name': run.workflow, status: settled.status });
      await sandboxes.close(run.id).catch((error: unknown) => log('warn', 'A sandbox could not be removed', { run: run.id, error: errorMessage(error) }));
      await store.questions.close(run.id);
      await store.runs.expire(run.id, await this.keys(run.id), retentionDays * 86_400);
    }
    if (settled.status !== 'queued') await onFinished?.(settled).catch((error: unknown) => log('warn', 'A notification could not be prepared', { run: run.id, error: errorMessage(error) }));
  }

  /** Everything besides the run itself that belongs to it. */
  private async keys(runId: string): Promise<string[]> {
    const { store } = this.options.services;
    const inner = await store.kv.cmd<string[]>('SMEMBERS', store.kv.key('threads', runId));
    const threads = await Promise.all([runId, ...inner].map((thread) => this.saver.allKeys(thread)));
    return [store.kv.key('threads', runId), ...threads.flat(), ...(await store.questions.keys(runId))];
  }
}

const isConnection = (error: unknown) => error instanceof Error && ['ECONNREFUSED', 'ECONNRESET', 'ETIMEDOUT', 'EPIPE'].includes((error as NodeJS.ErrnoException).code ?? '');
