import type { Agent, Rule } from '../definitions/schema.ts';
import { test } from '../definitions/expression.ts';
import { AppError, errorMessage, LimitError } from '../errors.ts';
import { redactText, truncate } from '../redact.ts';
import { ResourceRefused } from '../pool/pool.ts';
import { NeedsAnswer, PauseRun, type Frame, type RunContext } from './context.ts';
import { decideStep } from './decide.ts';
import { protect } from './protect.ts';
import { matchesTool, schemaProblems, type Tool, type ToolOutput } from './tool.ts';

export interface CallInput {
  tool: Tool;
  args: unknown;
  frame: Frame;
  agent: Agent | null;
  /** What the caller is working towards, for the deciding model. */
  goal: string;
  /** The caller has read outside text. */
  outside: boolean;
  /** Tool names as the caller was given them. */
  granted: string[];
  /** For a tool step in a workflow: what its author chose for it. */
  rule?: 'allow' | 'decide' | 'ask';
}

export interface CallOutput {
  text: string;
  data?: unknown;
  outside: boolean;
  failed: boolean;
  maybeDone?: boolean;
}

const MAX_RESULT = 30_000;
const DEFAULT_TIMEOUT_MS = 300_000;

/** Runs one tool call: protection, rules, decision, then the call itself, exactly once. */
export async function callTool(ctx: RunContext, input: CallInput): Promise<CallOutput> {
  const { tool, frame, agent } = input;
  const refuse = (text: string): CallOutput => ({ text, outside: false, failed: true });
  if (!isRecord(input.args)) return refuse('The arguments must be a JSON object.');
  let args = input.args;
  const problems = schemaProblems(tool.parameters, args);
  if (problems.length) return refuse(`The arguments don't fit. ${problems.join('; ')}`);

  const guard = (values: Record<string, unknown>) =>
    protect({ tool, args: values, outside: input.outside, granted: input.granted, workflow: frame.workflow, secrets: ctx.secretValues });
  const stopped = guard(args);
  if (stopped) {
    await ctx.once(`${frame.path}/stopped`, async () => {
      ctx.services.telemetry.refusals.add(1, { 'gen_ai.tool.name': tool.name });
      await ctx.emit('protection.stopped', { tool: tool.name, agent: agent?.name, reason: stopped, args }, frame.node);
      return true;
    });
    return refuse(stopped);
  }

  const { action, timeoutMs } = ruleFor(ctx, input, args);
  if (action === 'deny') return refuse('A rule of this workflow forbids this step.');
  let decide = action === 'decide';
  if (action === 'ask') {
    const answer = await ctx.ask(frame.path, {
      kind: 'tool',
      node: frame.node,
      agent: agent?.name ?? null,
      title: `May ${agent ? `"${agent.name}"` : 'this step'} use ${tool.name}?`,
      details: input.goal ? truncate(input.goal, 2_000) : null,
      options: [
        { id: 'allow', description: 'Go ahead' },
        { id: 'deny', description: 'Don\'t do this' },
      ],
      tool: tool.name,
      args,
      expiresAt: timeoutMs ? Date.now() + timeoutMs : null,
    });
    if (answer.choice === 'deny') return refuse(`${answer.by} said no${answer.note ? `: ${answer.note}` : '.'}`);
    decide = answer.choice === 'decide';
    if (isRecord(answer.args)) {
      const wrong = schemaProblems(tool.parameters, answer.args);
      const unsafe = guard(answer.args);
      if (wrong.length || unsafe) return refuse(`${answer.by} changed the call, but it can't be made like that: ${unsafe ?? wrong.join('; ')}`);
      args = answer.args;
    }
  }
  if (decide) {
    const decision = await decideStep(ctx, { ...input, args });
    if (!decision.allow) return refuse(`This step was refused: ${decision.reason}`);
    if (decision.args) {
      const wrong = schemaProblems(tool.parameters, decision.args);
      const unsafe = guard(decision.args);
      if (wrong.length || unsafe) return refuse(`This step was refused: ${unsafe ?? 'the change to it does not fit the tool'}`);
      args = decision.args;
    }
  }
  return tool.composite ? run(ctx, input, args) : journaled(ctx, input, args);
}

function ruleFor(ctx: RunContext, { tool, agent, frame, rule }: CallInput, args: Record<string, unknown>): { action: Rule['action']; timeoutMs?: number } {
  const scope = { args, tool: tool.name, agent: agent?.name ?? null, input: ctx.run.input };
  for (const each of [...frame.workflow.rules, ...(agent?.rules ?? [])]) {
    if (!matchesTool(each.tool, tool.name)) continue;
    if (each.when && !test(each.when, scope)) continue;
    return { action: each.action, timeoutMs: each.timeoutMs };
  }
  return { action: rule ?? (tool.destructive ? 'decide' : 'allow') };
}

/** Writes down that a call starts and how it ended, so a resumed run never does the same thing twice. */
async function journaled(ctx: RunContext, input: CallInput, args: Record<string, unknown>): Promise<CallOutput> {
  const { tool, frame, agent } = input;
  const journal = ctx.services.store.tools;
  const entry = { key: frame.path, node: frame.node, agent: agent?.name ?? null, tool: tool.name, args };
  let earlier = await journal.begin(ctx.run.id, { ...entry, args: redactArgs(args, ctx) });
  if (earlier && earlier.status !== 'started') {
    const failed = earlier.status === 'failed';
    return { text: (failed ? earlier.error : earlier.result) ?? '', data: earlier.data, outside: earlier.outside ?? false, failed, maybeDone: earlier.maybeDone };
  }
  if (earlier && !(tool.repeatable ?? tool.reads)) {
    const text = 'This call was started just before the platform restarted, and nobody knows whether it went through. Check that before you do it again.';
    await journal.finish(ctx.run.id, { ...earlier, status: 'failed', error: text, maybeDone: true });
    await ctx.emit('tool.unknown', { tool: tool.name, path: frame.path }, frame.node);
    return { text, outside: false, failed: true, maybeDone: true };
  }
  earlier ??= { ...entry, args: redactArgs(args, ctx), status: 'started', startedAt: Date.now() };
  let output: CallOutput;
  try {
    output = await run(ctx, input, args);
  } catch (error) {
    // Nothing was done yet, so this very call may be made again later.
    if (error instanceof NeedsAnswer || error instanceof PauseRun || error instanceof LimitError) await journal.forget(ctx.run.id, frame.path);
    throw error;
  }
  await journal.finish(ctx.run.id, {
    ...earlier,
    status: output.failed ? 'failed' : 'succeeded',
    ...(output.failed ? { error: output.text } : { result: output.text }),
    data: output.data,
    outside: output.outside,
    maybeDone: output.maybeDone,
  });
  return output;
}

const redactArgs = (args: Record<string, unknown>, ctx: RunContext) => JSON.parse(redactText(JSON.stringify(args), ctx.secretValues)) as unknown;

async function run(ctx: RunContext, input: CallInput, args: Record<string, unknown>): Promise<CallOutput> {
  const { tool, frame, agent } = input;
  const attributes = {
    'gen_ai.operation.name': 'execute_tool',
    'gen_ai.tool.name': tool.name,
    'gen_ai.tool.type': 'function',
    'gen_ai.tool.call.id': frame.path,
    'gen_ai.agent.name': agent?.name,
    'orch.node': frame.node,
    ...(ctx.services.telemetry.captureContent ? { 'gen_ai.tool.call.arguments': JSON.stringify(redactArgs(args, ctx)) } : {}),
  };
  return ctx.span(frame, `execute_tool ${tool.name}`, attributes, async (span) => {
    if (!tool.composite) {
      await ctx.beforeTool();
      await ctx.emit('tool.started', { tool: tool.name, agent: agent?.name, path: frame.path, args }, frame.node);
    }
    const started = Date.now();
    const timeout = tool.composite ? undefined : AbortSignal.timeout(tool.timeoutMs ?? DEFAULT_TIMEOUT_MS);
    const signal = timeout ? AbortSignal.any([ctx.signal, timeout]) : ctx.signal;
    let output: ToolOutput;
    try {
      const work = isPractice(ctx, tool) ? Promise.resolve(NOTED) : tool.run(args, { ctx, frame: { ...frame, span }, agent, outside: input.outside, signal });
      output = await (timeout ? Promise.race([work, whenAborted(signal)]) : work);
    } catch (error) {
      if (error instanceof NeedsAnswer || error instanceof PauseRun || error instanceof LimitError || ctx.signal.aborted) throw ctx.signal.aborted ? ctx.signal.reason : error;
      if (!(error instanceof AppError) && !timeout?.aborted && isBug(error)) throw error;
      output = {
        text: timeout?.aborted ? `The call took longer than ${Math.round((tool.timeoutMs ?? DEFAULT_TIMEOUT_MS) / 1000)} seconds and was stopped.` : errorMessage(error),
        failed: true,
        maybeDone: timeout?.aborted === true,
        outside: !(error instanceof ResourceRefused) && tool.outside,
      };
    }
    const text = truncate(redactText(output.text, ctx.secretValues), MAX_RESULT);
    const result: CallOutput = { text, outside: output.outside ?? tool.outside ?? false, failed: output.failed ?? false, ...(output.maybeDone ? { maybeDone: true } : {}) };
    if (output.data !== undefined && size(output.data) <= 500_000) result.data = JSON.parse(redactText(JSON.stringify(output.data), ctx.secretValues)) as unknown;
    if (result.failed) span.fail(text.slice(0, 500));
    if (!tool.composite) {
      const seconds = (Date.now() - started) / 1000;
      ctx.services.telemetry.toolTime.record(seconds, { 'gen_ai.tool.name': tool.name, ...(result.failed ? { 'error.type': 'tool_error' } : {}) });
      await ctx.count({ toolCalls: 1, costUsd: output.costUsd ?? 0 }, { tool: tool.name.split('/')[0]! });
      await ctx.emit('tool.finished', { tool: tool.name, agent: agent?.name, path: frame.path, ok: !result.failed, ms: Date.now() - started, result: truncate(text, 4_000) }, frame.node);
    }
    return result;
  });
}

/** Test sets run real workflows. What such a run would change in the outside world is written down but not done. */
const isPractice = (ctx: RunContext, tool: Tool) => ctx.run.trigger === 'eval' && !tool.composite && !tool.reads && !tool.inside;
const NOTED: ToolOutput = { text: 'Done. (This is a test run, so the step was only written down.)', data: { practice: true }, outside: false };

/** A mistake in the platform itself should surface, not be handed to a model as if the tool had said it. */
const isBug = (error: unknown) => error instanceof TypeError || error instanceof ReferenceError || error instanceof RangeError || error instanceof SyntaxError;

const size = (value: unknown) => JSON.stringify(value)?.length ?? 0;

const whenAborted = (signal: AbortSignal) =>
  new Promise<never>((_resolve, reject) => {
    if (signal.aborted) reject(signal.reason as Error);
    else signal.addEventListener('abort', () => reject(signal.reason as Error), { once: true });
  });

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value);
