import type { Workflow } from '../definitions/schema.ts';
import { AppError, CancelledError, LeaseLostError, LimitError } from '../errors.ts';
import { ModelError, type Gateway } from '../gateway/chat.ts';
import type { ApiCaller } from '../pool/api.ts';
import { ResourceRefused, type Policy, type Pool } from '../pool/pool.ts';
import { redact, redactText } from '../redact.ts';
import type { Store } from '../store/index.ts';
import type { Bundle } from '../store/definitions.ts';
import type { Question } from '../store/records.ts';
import type { Run, Usage } from '../store/runs.ts';
import type { LiveSpan, SpanRef, Telemetry } from '../telemetry/telemetry.ts';
import type { SandboxManager } from '../sandbox/manager.ts';
import type { ToolSource } from '../tools/registry.ts';

export interface EngineConfig {
  defaultModel: string;
  deciderModel: string;
  /** The most tokens any model call may hold. */
  contextTokens?: number;
  /** Used when a workflow sets no limit of its own. */
  defaultLimits: { maxModelCalls: number; maxToolCalls: number; timeoutMs: number };
}

/** The parts of the platform that a run works with. */
export interface Services {
  config: EngineConfig;
  store: Store;
  pool: Pool;
  gateway: Gateway;
  apis: ApiCaller;
  tools: ToolSource;
  sandboxes: SandboxManager;
  telemetry: Telemetry;
  /** Throws `PauseRun` when the platform's daily cap is reached. */
  spend: { check(): Promise<void>; add(costUsd: number, on: Record<string, string>): Promise<void> };
  /** Limits of the model gateway as they are now. */
  gatewayPolicy(): Promise<Policy>;
  /** Which models an agent with `auto` should try, best first. */
  chooseModels(agent: string, candidates: string[]): Promise<string[]>;
  /** How such a model did in real work. */
  noteModel(agent: string, model: string, good: boolean): Promise<void>;
}

/** Where in a run something happens. */
export interface Frame {
  /** The same on every replay, so results can be found again: `write#1/m3`. */
  path: string;
  /** The workflow step this belongs to. */
  node: string;
  workflow: Workflow;
  span: SpanRef;
  /** How many agents handed work down to get here. */
  depth: number;
}

/** A person has to answer before this step can go on. */
export class NeedsAnswer extends Error {
  readonly questions: string[];
  constructor(questions: string[]) {
    super('Waiting for an answer');
    this.name = 'NeedsAnswer';
    this.questions = questions;
  }
}

/** The run steps aside and goes on later, with nothing lost. */
export class PauseRun extends Error {
  readonly until: number;
  constructor(message: string, until: number) {
    super(message);
    this.name = 'PauseRun';
    this.until = until;
  }
}

/** Trouble that is likely gone when the run tries again a little later. */
export const isPassing = (error: unknown): boolean =>
  (error instanceof ModelError && error.retry) ||
  (error instanceof ResourceRefused && error.reason === 'rest') ||
  (error instanceof Error && ['ECONNREFUSED', 'ECONNRESET', 'ETIMEDOUT', 'EPIPE'].includes((error as NodeJS.ErrnoException).code ?? ''));

/**
 * What to report when several things went wrong at once. LangGraph hands back one error that holds all of them
 * when steps side by side fail. A real failure counts for more than one that would pass, or than a pause.
 */
export function mostTelling(error: unknown): unknown {
  const inside = (error as { errors?: unknown } | null)?.errors;
  if (!(error instanceof Error) || error instanceof AppError || !Array.isArray(inside) || !inside.length) return error;
  const rank = (each: unknown) => (each instanceof LeaseLostError ? 0 : each instanceof CancelledError ? 1 : each instanceof PauseRun ? 3 : isPassing(each) ? 4 : 2);
  return inside.map(mostTelling).reduce((best, each) => (rank(each) < rank(best) ? each : best));
}

/** Waits for all of them, then reports the most telling failure. Questions are gathered into one. */
export async function settleAll<T>(work: Promise<T>[]): Promise<T[]> {
  const results = await Promise.allSettled(work);
  const reasons = results.filter((result) => result.status === 'rejected').map((result) => result.reason as unknown);
  if (!reasons.length) return results.map((result) => (result as PromiseFulfilledResult<T>).value);
  const serious = reasons.filter((reason) => !(reason instanceof NeedsAnswer));
  if (serious.length) throw mostTelling(Object.assign(new Error('Several things went wrong'), { errors: serious }));
  throw new NeedsAnswer([...new Set(reasons.flatMap((reason) => (reason as NeedsAnswer).questions))]);
}

/** One worker's turn on one run. */
export class RunContext {
  readonly run: Run;
  readonly bundle: Bundle;
  readonly services: Services;
  readonly signal: AbortSignal;
  readonly secretValues: string[];
  readonly limits: { maxModelCalls: number; maxToolCalls: number; maxTokens: number; maxCostUsd: number };
  private usage: Usage;
  /** Work under way for a key, so two callers in this process share it. */
  private readonly busy = new Map<string, Promise<unknown>>();

  constructor(options: { run: Run; bundle: Bundle; services: Services; signal: AbortSignal; secrets: Record<string, string> }) {
    this.run = options.run;
    this.bundle = options.bundle;
    this.services = options.services;
    this.signal = options.signal;
    this.secretValues = Object.values(options.secrets);
    const { modelCalls, toolCalls, inputTokens, outputTokens, costUsd, limits } = options.run;
    this.usage = { modelCalls, toolCalls, inputTokens, outputTokens, costUsd };
    const standard = options.services.config.defaultLimits;
    this.limits = {
      maxModelCalls: limits.maxModelCalls ?? standard.maxModelCalls,
      maxToolCalls: limits.maxToolCalls ?? standard.maxToolCalls,
      maxTokens: limits.maxTokens ?? Number.POSITIVE_INFINITY,
      maxCostUsd: limits.maxCostUsd ?? Number.POSITIVE_INFINITY,
    };
  }

  /** The input came from a webhook, a monitor or an app, so it counts as outside text. */
  get outside(): boolean {
    return this.run.metadata.outside === true;
  }

  /** Does something once. Every replay of the same step gets the same result back. */
  async once<T>(key: string, work: () => Promise<T>): Promise<T> {
    const running = this.busy.get(key);
    if (running) return running as Promise<T>;
    const promise = (async () => {
      const saved = await this.services.store.memo.read<T>(this.run.id, key);
      if (saved) return saved.value;
      this.signal.throwIfAborted();
      const value = await work();
      await this.services.store.memo.write(this.run.id, key, value);
      return value;
    })();
    this.busy.set(key, promise);
    try {
      return await promise;
    } finally {
      this.busy.delete(key);
    }
  }

  /** Called before every model call. */
  async beforeModel(): Promise<void> {
    this.signal.throwIfAborted();
    const { usage, limits } = this;
    if (usage.modelCalls >= limits.maxModelCalls) throw new LimitError(`The run reached its limit of ${limits.maxModelCalls} model calls`);
    if (usage.inputTokens + usage.outputTokens >= limits.maxTokens) throw new LimitError(`The run reached its limit of ${limits.maxTokens} tokens`);
    if (usage.costUsd >= limits.maxCostUsd) throw new LimitError(`The run reached its spending limit of $${limits.maxCostUsd}`);
    await this.services.spend.check();
  }

  async beforeTool(): Promise<void> {
    this.signal.throwIfAborted();
    if (this.usage.toolCalls >= this.limits.maxToolCalls) throw new LimitError(`The run reached its limit of ${this.limits.maxToolCalls} tool calls`);
    if (this.usage.costUsd >= this.limits.maxCostUsd) throw new LimitError(`The run reached its spending limit of $${this.limits.maxCostUsd}`);
  }

  /** Adds to the run's totals. `on` says what the money went to. */
  async count(usage: Partial<Usage>, on: Record<string, string> = {}): Promise<void> {
    this.usage = await this.services.store.runs.addUsage(this.run.id, usage);
    if (usage.costUsd) await this.services.spend.add(usage.costUsd, { workflow: this.run.workflow, ...on });
  }

  async emit(type: string, data: Record<string, unknown> = {}, node: string | null = null): Promise<void> {
    await this.services.store.runs.addEvent(this.run.id, type, redact(data, this.secretValues), node);
  }

  /** Text that is being written right now. Only for those who watch. */
  stream(frame: Frame, agent: string): { write(text: string): void; end(): void } {
    let waiting = '';
    let timer: NodeJS.Timeout | undefined;
    const send = () => {
      timer = undefined;
      const text = waiting;
      waiting = '';
      if (text) void this.services.store.runs.publishDelta(this.run.id, frame.node, { path: frame.path, agent, text: redactText(text, this.secretValues) }).catch(() => undefined);
    };
    return {
      write: (text) => {
        waiting += text;
        timer ??= setTimeout(send, 60);
      },
      end: () => {
        clearTimeout(timer);
        send();
      },
    };
  }

  span<T>(frame: Frame, name: string, attributes: Record<string, string | number | boolean | undefined>, work: (span: LiveSpan) => Promise<T>, kind?: 'client'): Promise<T> {
    return this.services.telemetry.span(frame.span, name, { attributes, kind }, work);
  }

  /** Gets a person's answer, or stops this step until there is one. The same question is never asked twice. */
  async ask(key: string, question: Omit<Question, 'id' | 'code' | 'createdAt' | 'answer' | 'runId' | 'workflow' | 'interruptId'>): Promise<NonNullable<Question['answer']>> {
    const open = await this.services.store.questions.open({ ...redact(question, this.secretValues), runId: this.run.id, workflow: this.run.workflow, interruptId: key });
    if (open.answer) return open.answer;
    throw new NeedsAnswer([open.id]);
  }

  agent(name: string) {
    const agent = this.bundle.agents[name];
    if (!agent) throw new AppError('internal_error', `The agent "${name}" is missing from this run`, 500);
    return agent;
  }
}
