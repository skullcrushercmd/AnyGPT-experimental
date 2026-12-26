import type { WorkflowNode } from '../definitions/schema.ts';
import { AppError } from '../errors.ts';
import { runAgent, type AgentResult, type Conversation } from './agent.ts';
import { review, REVIEW, runChecks } from './checks.ts';
import type { Frame, RunContext } from './context.ts';
import type { Tool } from './tool.ts';

type Relay = Extract<WorkflowNode, { type: 'relay' }>;

const PLANS = `You plan and judge. Someone else, the builder, does the work, and sees only what you write.
Read what you need first. You can look at everything but change nothing.
Write a plan the builder can follow without guessing: the goal, the steps in order, which files or systems to touch and which to leave alone, and how to tell that it works.
End with what should make the builder come back to you instead of pushing on.`;

const BUILDS = `You carry out a plan that a more experienced colleague wrote. Follow it, check your own work as you go, and say at the end what you did and what you checked.
Call hand_back when something behaves differently from what the plan expects, or when a choice comes up that the plan leaves open. Don't guess around it.`;

const handBack: Tool = {
  name: 'hand_back',
  description: 'Stop and give the work back to the planner, because something is not as the plan expects or a choice is open.',
  parameters: {
    type: 'object',
    properties: {
      reason: { type: 'string', description: 'What came up' },
      state: { type: 'string', description: 'What is done, what is not, and what you found out' },
    },
    required: ['reason', 'state'],
    additionalProperties: false,
  },
  reads: true,
  ends: true,
  run: async () => ({ text: 'Handed back.' }),
};

/**
 * Two models, one piece of work. A strong one reads and plans, a cheaper one builds. The planner takes
 * over again when the checks fail several times in a row, when the builder meets something unexpected,
 * or when a choice is open.
 */
export async function runRelay(ctx: RunContext, frame: Frame, node: Relay, task: string, outside: boolean): Promise<AgentResult> {
  const planner = ctx.agent(node.planner);
  const builder = ctx.agent(node.builder);
  let plan = await runAgent(ctx, { agent: planner, frame: { ...frame, path: `${frame.path}/plan` }, prompt: task, outside, onlyReads: true, guidance: PLANS });
  await note(ctx, frame, 'plan', 'plan', { by: planner.name, plan: plan.text });

  let building: Conversation | undefined;
  let prompt = `The task:\n${task}\n\nThe plan:\n${plan.text}`;
  let marked = outside || plan.outside;
  let turn = 0;

  for (let handoff = 1; handoff <= node.maxHandoffs; handoff++) {
    let back = '';
    for (let failures = 0; failures < node.failuresBeforeReplan; ) {
      const at = { ...frame, path: `${frame.path}/build${++turn}` };
      const built = await runAgent(ctx, { agent: builder, frame: at, prompt, outside: marked, conversation: building, guidance: BUILDS, extraTools: [handBack] });
      building = built.conversation;
      marked ||= built.outside;
      if (built.ended) {
        back = `The builder came back.\nReason: ${String(built.ended.args.reason)}\nState: ${String(built.ended.args.state)}`;
        break;
      }
      if (built.outOfSteps) {
        back = `The builder ran out of steps.\nIts last words:\n${built.text}`;
        break;
      }
      const verdict = await judge(ctx, at, node, { task, plan, built, marked });
      marked ||= verdict.outside;
      if (verdict.passed) return { ...built, outside: marked };
      failures++;
      prompt = `Your work is not done yet. ${verdict.report}\n\nFind the cause, fix it, and check again.`;
      back = `The builder's work did not pass ${failures === 1 ? 'once' : `${failures} times in a row`}.\n${verdict.report}\n\nIts last report:\n${built.text}`;
    }
    if (handoff === node.maxHandoffs) break;
    await note(ctx, frame, `back${handoff}`, 'back', { by: builder.name, reason: back });
    plan = await runAgent(ctx, {
      agent: planner,
      frame: { ...frame, path: `${frame.path}/replan${handoff}` },
      prompt: `${back}\n\nLook at how things stand now, find out what went wrong, and write the corrected plan from here on.`,
      outside: marked,
      conversation: plan.conversation,
      onlyReads: true,
    });
    marked ||= plan.outside;
    await note(ctx, frame, `replan${handoff}`, 'plan', { by: planner.name, plan: plan.text });
    prompt = `The planner looked at it and changed the plan. Go on from where things stand.\n\n${plan.text}`;
  }
  throw new AppError('not_solved', `"${builder.name}" could not finish the work in ${node.maxHandoffs} rounds with "${planner.name}"`, 422);
}

async function judge(
  ctx: RunContext,
  frame: Frame,
  node: Relay,
  input: { task: string; plan: AgentResult; built: AgentResult; marked: boolean },
): Promise<{ passed: boolean; report: string; outside: boolean }> {
  if (node.checks.length) {
    const checks = await runChecks(ctx, frame, node.checks, node.builder);
    if (!checks.passed) return { ...checks, outside: false };
  }
  if (node.checker) return review(ctx, frame, { checker: node.checker, task: input.task, report: input.built.text, outside: input.marked });
  // Commands that pass are proof enough. Without them the planner looks at the result itself.
  if (node.checks.length) return { passed: true, report: '', outside: false };
  const looked = await runAgent(ctx, {
    agent: ctx.agent(node.planner),
    frame: { ...frame, path: `${frame.path}/look` },
    prompt: `The builder says the work is done:\n${input.built.text}\n\nLook at the result yourself and judge it against your plan. Answer with only the JSON: {"approved": true or false, "feedback": "..."}`,
    outside: input.marked,
    conversation: input.plan.conversation,
    onlyReads: true,
    output: REVIEW,
  });
  const { approved, feedback } = looked.data as { approved: boolean; feedback: string };
  return { passed: approved, report: feedback, outside: looked.outside };
}

const note = (ctx: RunContext, frame: Frame, turn: string, kind: string, data: Record<string, unknown>) =>
  ctx.once(`${frame.path}/note/${turn}`, async () => {
    await ctx.emit(`relay.${kind}`, data, frame.node);
    return true;
  });
