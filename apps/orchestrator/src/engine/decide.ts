import { AgentSchema, type Decider } from '../definitions/schema.ts';
import { AppError, LimitError } from '../errors.ts';
import { truncate } from '../redact.ts';
import { runAgent } from './agent.ts';
import { NeedsAnswer, PauseRun, type Frame, type RunContext } from './context.ts';
import { wrapOutside } from './protect.ts';
import type { CallInput } from './toolcall.ts';

const SETTLES = `You settle steps for an automatic system, so that nobody has to be asked. Judge only what is in front of you.
Weigh what the step achieves against what could go wrong and whether that can be undone.
When you can't tell whether something is safe, choose the careful way.`;

interface StepDecision {
  allow: boolean;
  reason: string;
  args?: Record<string, unknown>;
}

const STEP_SCHEMA = {
  type: 'object',
  properties: {
    decision: { type: 'string', enum: ['allow', 'refuse', 'change'], description: 'allow: do it as it is. change: do it with other arguments. refuse: don\'t do it' },
    reason: { type: 'string', description: 'One or two sentences' },
    args: { type: 'object', description: 'With change: the complete new arguments', additionalProperties: true },
  },
  required: ['decision', 'reason'],
};

const deciderAgent = (decider: Decider, model: string) =>
  AgentSchema.parse({
    name: 'decider',
    instructions: decider.guidance ? `${SETTLES}\n\nThe owner adds:\n${decider.guidance}` : SETTLES,
    model: decider.model ?? model,
    tools: decider.research ? ['web.search', 'web.fetch'] : [],
    skills: [],
    maxSteps: decider.research ? 8 : 2,
  });

/** Lets a model settle a risky step. If the model can't be asked or gives no clear answer, the step is refused. */
export async function decideStep(ctx: RunContext, input: CallInput & { args: Record<string, unknown> }): Promise<StepDecision> {
  const { frame, tool, args, agent } = input;
  return ctx.once(`${frame.path}/decision`, async () => {
    let decision: StepDecision;
    try {
      const shown = truncate(JSON.stringify(args, null, 2), 8_000);
      const result = await runAgent(ctx, {
        agent: deciderAgent(frame.workflow.decider, ctx.services.config.deciderModel),
        frame: { ...frame, path: `${frame.path}/decide` },
        prompt: [
          `An agent${agent ? ` ("${agent.name}")` : ''} wants to take this step.`,
          `Step: ${tool.name}\nWhat it does: ${truncate(tool.description, 1_000)}`,
          `With these arguments:\n${input.outside ? wrapOutside(shown, 'the agent, after reading outside text') : shown}`,
          `What the agent is working on:\n${input.outside ? wrapOutside(truncate(input.goal, 6_000), 'the task') : truncate(input.goal, 6_000)}`,
          'Should it happen?',
        ].join('\n\n'),
        outside: input.outside,
        output: { type: 'json', schema: STEP_SCHEMA },
      });
      const answer = result.data as { decision: 'allow' | 'refuse' | 'change'; reason: string; args?: Record<string, unknown> };
      decision =
        answer.decision === 'change'
          ? answer.args
            ? { allow: true, reason: answer.reason, args: answer.args }
            : { allow: false, reason: answer.reason }
          : { allow: answer.decision === 'allow', reason: answer.reason };
    } catch (error) {
      if (!settled(error) || ctx.signal.aborted) throw error;
      decision = { allow: false, reason: 'The deciding model gave no clear answer.' };
    }
    await ctx.emit('decision', { tool: tool.name, agent: agent?.name, path: frame.path, args, ...decision }, frame.node);
    return decision;
  });
}

const settled = (error: unknown) => error instanceof AppError && !(error instanceof LimitError || error instanceof NeedsAnswer || error instanceof PauseRun);

export interface ChoiceInput {
  frame: Frame;
  question: string;
  context: string;
  outside: boolean;
  options: Array<{ id: string; description: string }>;
  model?: string;
  research?: boolean;
  fallback?: string;
}

/** Lets a model pick one of several ways to go. */
export async function decideChoice(ctx: RunContext, input: ChoiceInput): Promise<{ choice: string; reason: string }> {
  const decider = { ...input.frame.workflow.decider, ...(input.model ? { model: input.model } : {}), ...(input.research === undefined ? {} : { research: input.research }) };
  try {
    const result = await runAgent(ctx, {
      agent: deciderAgent(decider, ctx.services.config.deciderModel),
      frame: { ...input.frame, path: `${input.frame.path}/decide` },
      prompt: [
        input.question,
        `Options:\n${input.options.map((option) => `- ${option.id}: ${option.description}`).join('\n')}`,
        `What to go by:\n${input.outside ? wrapOutside(input.context, 'the request') : input.context}`,
      ].join('\n\n'),
      outside: input.outside,
      output: {
        type: 'json',
        schema: {
          type: 'object',
          properties: { choice: { type: 'string', enum: input.options.map((option) => option.id) }, reason: { type: 'string' } },
          required: ['choice', 'reason'],
        },
      },
    });
    return result.data as { choice: string; reason: string };
  } catch (error) {
    if (!settled(error) || ctx.signal.aborted || !input.fallback) throw error;
    return { choice: input.fallback, reason: 'The model gave no usable answer, so the fallback was taken.' };
  }
}
