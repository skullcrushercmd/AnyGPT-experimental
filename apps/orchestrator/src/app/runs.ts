import type { Limits } from '../definitions/schema.ts';
import { AppError, conflict, invalid, notFound } from '../errors.ts';
import type { DragonflySaver } from '../engine/checkpointer.ts';
import type { GraphState } from '../engine/plan.ts';
import type { Store } from '../store/index.ts';
import type { Bundle } from '../store/definitions.ts';
import type { Question } from '../store/records.ts';
import { isFinished, type ChatTurn, type Run, type Trigger } from '../store/runs.ts';
import { newTraceparent } from '../telemetry/telemetry.ts';

export interface StartInput {
  workflow?: string;
  /** Run one agent on its own. */
  agent?: string;
  input: unknown;
  history?: ChatTurn[];
  /** Can only make the workflow's own limits tighter, unless an admin asks. */
  limits?: Limits;
  widen?: boolean;
  trigger: Trigger;
  triggerRef?: string;
  parentRunId?: string;
  metadata?: Record<string, unknown>;
  /** The input comes from a webhook, a monitor or an app. */
  outside?: boolean;
  priority?: 0 | 1 | 2;
  idempotencyKey?: string;
  traceparent?: string;
  by: string;
  /** Use exactly these definitions instead of the saved ones. */
  bundle?: { bundle: Bundle; hash: string; version: number | null };
}

/** Starting runs, and everything a person or an app can do with one. */
export class Runs {
  private readonly store: Store;
  private readonly saver: DragonflySaver;
  private readonly maxAttempts: number;

  constructor(options: { store: Store; saver: DragonflySaver; maxAttempts: number }) {
    this.store = options.store;
    this.saver = options.saver;
    this.maxAttempts = options.maxAttempts;
  }

  async start(input: StartInput): Promise<{ run: Run; created: boolean }> {
    if (Boolean(input.workflow) === Boolean(input.agent) && !input.bundle) throw invalid('Name a workflow or an agent');
    const { bundle, hash, version } = input.bundle ?? (await this.store.definitions.bundle(input.workflow ? { workflow: input.workflow } : { agent: input.agent! }));
    if ((JSON.stringify(input.input)?.length ?? 0) > 1_000_000) throw invalid('The input is too big. Keep it under a million characters');
    const { workflow } = bundle;
    return this.store.runs.create({
      workflow: workflow.name,
      workflowVersion: version,
      bundle,
      bundleHash: hash,
      input: input.input,
      history: input.history,
      limits: input.widen ? { ...workflow.limits, ...input.limits } : tighter(workflow.limits, input.limits ?? {}),
      trigger: input.trigger,
      triggerRef: input.triggerRef,
      parentRunId: input.parentRunId,
      metadata: { ...input.metadata, ...(input.outside ? { outside: true } : {}) },
      priority: input.priority ?? 1,
      maxAttempts: this.maxAttempts,
      maxConcurrent: workflow.maxConcurrentRuns,
      traceparent: input.traceparent ?? newTraceparent(),
      createdBy: input.by,
      idempotencyKey: input.idempotencyKey,
    });
  }

  async answer(id: string, answer: { choice: string; note?: string; args?: unknown; by: string }): Promise<Question> {
    const question = await this.store.questions.answer(id, answer);
    await this.store.runs.addEvent(question.runId, 'question.answered', { question: id, title: question.title, choice: answer.choice, note: answer.note, by: answer.by }, question.node);
    await this.wake(question.runId);
    return question;
  }

  /** When the run still works on another branch, the worker picks the answer up itself. */
  private async wake(runId: string): Promise<void> {
    await this.store.runs.requeue(runId, ['waiting'], 'answers').catch((error: unknown) => {
      if (!(error instanceof AppError)) throw error;
    });
  }

  async cancel(id: string): Promise<Run> {
    const run = await this.store.runs.cancel(id);
    if (run.status === 'cancelled') await this.store.questions.close(id);
    return run;
  }

  /** Goes on with a run that failed or was cancelled, from the step where it stopped. */
  async retry(id: string, limits?: Limits): Promise<Run> {
    const run = await this.store.runs.get(id);
    if (!isFinished(run.status) || run.status === 'succeeded') throw conflict(run.status === 'succeeded' ? 'The run succeeded. Branch from a step to do part of it again' : `The run is ${run.status}`);
    if (limits) await this.store.runs.setLimits(id, { ...run.limits, ...limits });
    const again = await this.store.runs.requeue(id, ['failed', 'cancelled'], 'retry');
    await Promise.all((await this.keys(id)).map((key) => this.store.kv.cmd('PERSIST', key)));
    return again;
  }

  private async keys(id: string): Promise<string[]> {
    const { kv } = this.store;
    const inner = await kv.cmd<string[]>('SMEMBERS', kv.key('threads', id));
    const threads = await Promise.all([id, ...inner].map((thread) => this.saver.allKeys(thread)));
    return [...['run', 'events', 'tools', 'memo', 'board', 'undo', 'spans', 'threads'].map((kind) => kv.key(kind, id)), ...threads.flat(), ...(await this.store.questions.keys(id))];
  }

  /** The saved points a new run can branch from, oldest first. */
  async steps(id: string): Promise<Array<{ checkpoint: string; at: string; next: string[]; done: string[] }>> {
    await this.store.runs.get(id);
    const steps = [];
    for await (const tuple of this.saver.list({ configurable: { thread_id: id, checkpoint_ns: '' } })) {
      const state = tuple.checkpoint.channel_values as unknown as Partial<GraphState>;
      const visits = state.visits ?? {};
      steps.push({ checkpoint: tuple.checkpoint.id, at: tuple.checkpoint.ts, done: Object.keys(visits).filter((step) => visits[step]! > 0), finished: state.finished ?? [] });
    }
    steps.reverse();
    // LangGraph saves after each planning round and after each round of work. Only the second kind is a clean place to branch.
    return steps
      .filter((step) => step.finished.length)
      .map(({ checkpoint, at, done, finished }) => ({ checkpoint, at, done, next: finished }));
  }

  /** Starts a new run that takes over everything up to a saved point and does the rest anew. */
  async fork(id: string, input: { checkpoint: string; by: string; latest?: boolean }): Promise<Run> {
    const source = await this.store.runs.get(id);
    const steps = await this.steps(id);
    if (!steps.some((step) => step.checkpoint === input.checkpoint)) throw notFound('That step');
    const bundle = input.latest
      ? await this.store.definitions.bundle(source.workflowVersion === null ? { agent: source.workflow } : { workflow: source.workflow })
      : { bundle: await this.store.runs.bundle(source.bundleHash), hash: source.bundleHash, version: source.workflowVersion };
    const { run } = await this.store.runs.create({
      workflow: source.workflow,
      workflowVersion: bundle.version,
      bundle: bundle.bundle,
      bundleHash: bundle.hash,
      input: source.input,
      history: source.history,
      limits: source.limits,
      trigger: 'fork',
      triggerRef: id,
      parentRunId: id,
      metadata: source.metadata,
      priority: source.priority,
      maxAttempts: this.maxAttempts,
      traceparent: newTraceparent(),
      createdBy: input.by,
      hold: true,
    });
    await this.saver.copy({ thread: id, checkpointId: input.checkpoint }, run.id);
    await this.store.runs.release(run.id);
    return run;
  }

  /** Waits until a run ends or needs an answer. */
  async wait(id: string, options: { signal?: AbortSignal; timeoutMs?: number } = {}): Promise<Run> {
    const settled = (run: Run) => isFinished(run.status) || run.status === 'waiting';
    let wake: () => void = () => undefined;
    const stop = await this.store.runs.follow(id, (event) => {
      if (/^run\.(succeeded|failed|cancelled|waiting)$/.test(event.type)) wake();
    });
    const until = Date.now() + (options.timeoutMs ?? 24 * 3_600_000);
    try {
      for (;;) {
        const run = await this.store.runs.get(id);
        if (settled(run) || Date.now() >= until) return run;
        options.signal?.throwIfAborted();
        // The event comes a moment before the status, so look again soon after it.
        await new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, Math.min(2_000, until - Date.now()));
          wake = () => setTimeout(resolve, 30);
          options.signal?.addEventListener('abort', () => resolve(), { once: true });
          timer.unref?.();
        });
      }
    } finally {
      await stop();
    }
  }
}

function tighter(base: Limits, wanted: Limits): Limits {
  const result: Limits = { ...base };
  for (const [name, value] of Object.entries(wanted) as Array<[keyof Limits, number | undefined]>) {
    if (value !== undefined) result[name] = Math.min(value, base[name] ?? Number.POSITIVE_INFINITY);
  }
  return result;
}
