import type { Agent, OutputSchema } from '../definitions/schema.ts';
import type { z } from 'zod';
import { AppError } from '../errors.ts';
import { estimateTokens, tooLong, type ChatReply, type Message } from '../gateway/chat.ts';
import { redactText, truncate } from '../redact.ts';
import type { ChatTurn } from '../store/runs.ts';
import { settleAll, type Frame, type RunContext } from './context.ts';
import { isForm, OUTSIDE_NOTE, wrapOutside } from './protect.ts';
import { pickSkills, skillText } from './skills.ts';
import { functionName, parseJsonAnswer, schemaProblems, toSpec, type Tool } from './tool.ts';
import { callTool } from './toolcall.ts';

export type Output = z.output<typeof OutputSchema>;

/** What an agent has seen and said, so it can go on later. */
export interface Conversation {
  messages: Message[];
  outside: boolean;
}

export interface AgentTask {
  agent: Agent;
  frame: Frame;
  prompt: string;
  /** The prompt holds outside text. */
  outside: boolean;
  /** Goes on from an earlier piece of work. */
  conversation?: Conversation;
  /** Overrides the agent's own output format. */
  output?: Output;
  history?: ChatTurn[];
  /** Agents it can hand work to, on top of its own team. */
  team?: string[];
  extraTools?: Tool[];
  /** Take away every tool that changes something. */
  onlyReads?: boolean;
  /** Added to its instructions. */
  guidance?: string;
  /** Looks at a finished text before it counts. What it says goes back to the agent, at most twice. */
  check?: (text: string) => Promise<Objection | undefined>;
  /** News that arrives while it works, such as posts on a team's board. */
  inbox?: (step: number) => Promise<{ text: string; outside: boolean } | undefined>;
}

export interface Objection {
  text: string;
  /** Its next step has to be a tool call. */
  mustAct?: boolean;
}

export interface AgentResult {
  text: string;
  data?: unknown;
  outside: boolean;
  conversation: Conversation;
  /** Set when it called a tool that ends its turn. */
  ended?: { tool: string; args: Record<string, unknown> };
  /** It used up its steps before it was done. */
  outOfSteps: boolean;
  /** The first model could not do it alone and had to be corrected. */
  repaired?: boolean;
}

const MAX_DEPTH = 6;
/** Times it may correct an answer that isn't in the right format. */
const MAX_REPAIRS = 2;
/** Times a finished text may be sent back. */
const MAX_OBJECTIONS = 2;
/** The same failure this many times in a row gets a word about it, and later an end. */
const SAME_AGAIN = 3;
const STUCK = 8;

/**
 * Runs an agent until it answers.
 *
 * Every model answer and every tool result is kept under a name that is the same each time. After a
 * pause or a crash the agent simply runs again from the start: what already happened is read back in
 * an instant, and it goes on with the first thing that is new.
 */
export async function runAgent(ctx: RunContext, task: AgentTask): Promise<AgentResult> {
  const { agent, frame } = task;
  if (frame.depth > MAX_DEPTH) throw new AppError('too_deep', `Agents handed work down more than ${MAX_DEPTH} levels`, 422);
  const attributes = { 'gen_ai.operation.name': 'invoke_agent', 'gen_ai.agent.name': agent.name, 'orch.node': frame.node, 'orch.path': frame.path };
  const started = Date.now();
  return ctx.span(frame, `invoke_agent ${agent.name}`, attributes, async (span) => {
    const learns = agent.model === 'auto' && ctx.run.trigger !== 'eval';
    const note = (model: string, good: boolean) => ctx.once(`${frame.path}/noted`, () => ctx.services.noteModel(agent.name, model, good));
    let result: AgentResult;
    try {
      result = await loop(ctx, { ...task, frame: { ...frame, span } });
    } catch (error) {
      if (learns && error instanceof AppError && error.code === 'bad_output') await note((await modelsOnce(ctx, frame, agent))[0]!, false);
      throw error;
    }
    if (learns) await note((await modelsOnce(ctx, frame, agent))[0]!, !result.outOfSteps && !result.repaired);
    ctx.services.telemetry.agentTime.record((Date.now() - started) / 1000, { 'gen_ai.agent.name': agent.name });
    return result;
  });
}

async function loop(ctx: RunContext, task: AgentTask): Promise<AgentResult> {
  const { agent, frame } = task;
  const output = task.output ?? agent.output;
  const tools = await toolsFor(ctx, task);
  const byName = new Map(tools.map((tool) => [functionName(tool.name), tool]));
  const specs = tools.map(toSpec);
  const models = await modelsOnce(ctx, frame, agent);

  let messages: Message[];
  let outside = task.outside || (task.conversation?.outside ?? false);
  if (task.conversation) messages = [...task.conversation.messages];
  else {
    const system = await ctx.once(`${frame.path}/system`, async () => systemText(ctx, task, output));
    messages = [{ role: 'system', content: system }, ...(task.history ?? []).map((turn): Message => ({ role: turn.role, content: turn.content }))];
  }
  // Some models refuse an empty message, and others make something up about it.
  messages.push({ role: 'user', content: task.prompt.trim() ? task.prompt : 'Do your work now, as your instructions say.' });

  let repairs = 0;
  let objections = 0;
  let mustAct = false;
  let better = 0;
  let trouble = '';
  let again = 0;
  // What the tools take up isn't there for the conversation, and the answer needs a place too.
  const most = ctx.services.config.contextTokens;
  let room = most ? Math.max(1_500, Math.min(agent.contextTokens, most - estimateTokens(specs) - Math.min(agent.maxOutputTokens ?? 4_000, most / 4))) : agent.contextTokens;
  for (let step = 1; ; step++) {
    const news = await task.inbox?.(step);
    if (news) {
      messages.push({ role: 'user', content: news.text });
      outside ||= news.outside;
    }
    messages = await fit(ctx, frame, agent, room, messages, models, `${step}`);
    const last = step >= agent.maxSteps || again >= STUCK;
    if (last && specs.length) messages.push({ role: 'user', content: 'You have no steps left. Answer now with what you have, and say plainly what is not done.' });
    let reply: Awaited<ReturnType<typeof ask>> | undefined;
    for (let tries = 1; !reply; tries++) {
      try {
        reply = await ask(ctx, task, { messages, models: models.slice(better), specs, last, step, output, mustAct });
      } catch (error) {
        if (!tooLong(error) || tries > 3) throw error;
        // The model holds less than it was thought to. From now on this agent works with less.
        room = Math.max(1_500, Math.floor(Math.min(room, estimateTokens(messages)) * 0.6));
        messages = await fit(ctx, frame, agent, room, messages, models, `${step}.${tries}`);
      }
    }
    messages.push({ role: 'assistant', content: reply.text, ...(reply.toolCalls.length ? { toolCalls: reply.toolCalls } : {}) });

    if (reply.toolCalls.length && !last) {
      mustAct = false;
      const seen = outside;
      const results = await settleAll(
        reply.toolCalls.map(async (call, index) => {
          const tool = byName.get(call.name);
          if (!tool) return { text: `There is no tool "${call.name}". You have: ${[...byName.keys()].join(', ')}`, outside: false, failed: true };
          const args = call.arguments.trim() ? parseJsonAnswer(call.arguments)?.value : {};
          if (args === undefined) return { text: 'The arguments are not valid JSON.', outside: false, failed: true };
          const grants = [...agent.tools, ...(task.extraTools ?? []).map((extra) => extra.name)];
          return callTool(ctx, { tool, args, frame: { ...frame, path: `${frame.path}/t${step}.${index}` }, agent, goal: goalOf(messages), outside: seen, granted: grants });
        }),
      );
      results.forEach((result, index) => {
        const call = reply.toolCalls[index]!;
        outside ||= result.outside;
        messages.push({ role: 'tool', toolCallId: call.id, content: result.outside ? wrapOutside(result.text, call.name) : result.text || '(no output)' });
      });
      // Some models do the same thing over and over, and every time costs money.
      const now = results.every((result) => result.failed) ? results.map((result) => result.text).join('\n') : '';
      again = now && now === trouble ? again + 1 : now ? 1 : 0;
      trouble = now;
      if (again >= SAME_AGAIN) {
        better = Math.min(better + 1, models.length - 1);
        messages.push({ role: 'user', content: `That was the same failure ${again} times in a row. Doing it once more won't help. Read what is wrong, then do something else about it, or go on without it.` });
      }
      const ending = reply.toolCalls.find((call, index) => byName.get(call.name)?.ends && !results[index]!.failed);
      if (ending) {
        const args = (parseJsonAnswer(ending.arguments)?.value ?? {}) as Record<string, unknown>;
        return { text: reply.text, outside, conversation: { messages, outside }, ended: { tool: byName.get(ending.name)!.name, args }, outOfSteps: false };
      }
      continue;
    }

    const due = tools.find((tool) => tool.due);
    if (due && !last && objections < MAX_OBJECTIONS) {
      objections++;
      mustAct = true;
      messages.push({ role: 'user', content: `Nothing is handed in yet, and nobody reads this answer. Hand your work in with ${functionName(due.name)}.` });
      continue;
    }
    if (task.check && output.type === 'text' && !last && objections < MAX_OBJECTIONS) {
      // What was read counts at the time of this step, so the verdict is kept like everything else.
      const { objection } = await ctx.once(`${frame.path}/check${step}`, async () => ({ objection: (await task.check!(reply.text)) ?? null }));
      if (objection) {
        objections++;
        mustAct = objection.mustAct ?? false;
        messages.push({ role: 'user', content: objection.text });
        continue;
      }
    }
    if (due) throw new AppError('not_done', `"${agent.name}" ended without handing anything in. Its last words: ${truncate(reply.text || '(none)', 1_000)}`, 422);
    if (output.type === 'text') return { text: reply.text, outside, conversation: { messages, outside }, outOfSteps: last && reply.toolCalls.length > 0 };
    const parsed = parseJsonAnswer(reply.text);
    const problems = parsed ? schemaProblems(output.schema, parsed.value) : ['the answer is not valid JSON'];
    if (!problems.length) {
      const clean = isForm(output.schema);
      return { text: JSON.stringify(parsed!.value), data: parsed!.value, outside: outside && !clean, conversation: { messages, outside }, outOfSteps: false, repaired: repairs > 0 };
    }
    if (repairs++ >= MAX_REPAIRS) {
      // Forget the last answer, so that trying the run again really asks again.
      await ctx.services.store.memo.forget(ctx.run.id, `${frame.path}/m${step}`);
      throw new AppError('bad_output', `"${agent.name}" did not answer in the format it was asked for: ${problems.join('; ')}`, 422);
    }
    // A cheap model that can't do it hands over to the next one up.
    better = Math.min(better + 1, models.length - 1);
    messages.push({ role: 'user', content: `That answer doesn't fit the format: ${problems.join('; ')}. Answer again with only the JSON.` });
  }
}

async function ask(
  ctx: RunContext,
  task: AgentTask,
  request: { messages: Message[]; models: string[]; specs: ReturnType<typeof toSpec>[]; last: boolean; step: number; output: Output; mustAct?: boolean },
): Promise<Pick<ChatReply, 'text' | 'toolCalls' | 'model'>> {
  const { agent, frame } = task;
  return ctx.once(`${frame.path}/m${request.step}`, async () => {
    await ctx.beforeModel();
    const { telemetry, gateway } = ctx.services;
    const wanted = request.models[0]!;
    const attributes = {
      'gen_ai.operation.name': 'chat',
      'gen_ai.provider.name': 'anygpt',
      'gen_ai.request.model': wanted,
      'gen_ai.agent.name': agent.name,
      'gen_ai.output.type': request.output.type,
    };
    return ctx.span(
      frame,
      `chat ${wanted}`,
      attributes,
      async (span) => {
        const live = ctx.stream(frame, agent.name);
        let reply: ChatReply;
        try {
          reply = await gateway.chat({
            models: request.models,
            messages: request.messages,
            tools: request.last ? undefined : request.specs,
            toolChoice: request.mustAct ? 'required' : 'auto',
            temperature: agent.temperature,
            maxOutputTokens: agent.maxOutputTokens,
            schema: request.output.type === 'json' && (request.last || !request.specs.length) ? request.output.schema : undefined,
            owner: ctx.run.id,
            priority: ctx.run.priority,
            signal: ctx.signal,
            onText: live.write,
          });
        } finally {
          live.end();
        }
        const { usage } = reply;
        span.set({
          'gen_ai.response.model': reply.model,
          'gen_ai.response.finish_reasons': [reply.finishReason],
          'gen_ai.usage.input_tokens': usage.inputTokens,
          'gen_ai.usage.output_tokens': usage.outputTokens,
          'orch.first_text_ms': reply.firstMs,
          'orch.waited_ms': reply.waitedMs,
          ...(reply.costUsd === null ? {} : { 'orch.cost_usd': reply.costUsd }),
          ...(reply.requestId ? { 'orch.gateway.request_id': reply.requestId } : {}),
          ...(reply.tried.length ? { 'orch.models.tried': reply.tried.map((entry) => `${entry.model}: ${entry.error}`) } : {}),
          ...(telemetry.captureContent ? { 'gen_ai.output.messages': redactText(JSON.stringify([{ role: 'assistant', content: reply.text, tool_calls: reply.toolCalls }]), ctx.secretValues) } : {}),
        });
        const labels = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'anygpt', 'gen_ai.request.model': wanted, 'gen_ai.response.model': reply.model };
        telemetry.tokens.record(usage.inputTokens, { ...labels, 'gen_ai.token.type': 'input' });
        telemetry.tokens.record(usage.outputTokens, { ...labels, 'gen_ai.token.type': 'output' });
        telemetry.modelTime.record(reply.latencyMs / 1000, labels);
        telemetry.poolWait.record(reply.waitedMs / 1000, { resource: 'models' });
        if (reply.costUsd) telemetry.cost.add(reply.costUsd, { 'gen_ai.response.model': reply.model });
        await ctx.count({ modelCalls: 1, inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, costUsd: reply.costUsd ?? 0 }, { model: reply.model });
        await ctx.emit(
          'model.answered',
          {
            agent: agent.name,
            path: frame.path,
            step: request.step,
            model: reply.model,
            text: truncate(reply.text, 8_000),
            tools: reply.toolCalls.map((call) => call.name),
            inputTokens: usage.inputTokens,
            outputTokens: usage.outputTokens,
            costUsd: reply.costUsd,
            ms: reply.latencyMs,
            ...(reply.tried.length ? { tried: reply.tried } : {}),
          },
          frame.node,
        );
        return { text: reply.text, toolCalls: reply.toolCalls, model: reply.model };
      },
      'client',
    );
  });
}

const modelsOnce = (ctx: RunContext, frame: Frame, agent: Agent) => ctx.once(`${frame.path}/models`, () => modelsFor(ctx, agent));

async function modelsFor(ctx: RunContext, agent: Agent): Promise<string[]> {
  const first = agent.model === 'auto' ? await ctx.services.chooseModels(agent.name, agent.candidates) : [agent.model ?? ctx.services.config.defaultModel];
  return [...new Set([...first, ...agent.fallbackModels])];
}

async function toolsFor(ctx: RunContext, task: AgentTask): Promise<Tool[]> {
  const { agent } = task;
  const own = await ctx.services.tools.resolve(ctx, agent.tools);
  const team = [...new Set([...agent.team, ...(task.team ?? [])])].filter((name) => name !== agent.name).map((name) => handover(ctx.agent(name)));
  const notes = agent.memory ? await ctx.services.tools.resolve(ctx, ['memory.save', 'memory.search']) : [];
  const all = [...own, ...team, ...notes].filter((tool) => !task.onlyReads || tool.reads);
  return [...new Map([...all, ...(task.extraTools ?? [])].map((tool) => [tool.name, tool])).values()];
}

/** Handing work to another agent looks like any other tool. */
function handover(member: Agent): Tool {
  return {
    name: `agent:${member.name}`,
    description: `Hand a piece of work to "${member.name}". ${member.description} It starts with nothing but what you write here, so include all it needs to know.`.trim(),
    parameters: {
      type: 'object',
      properties: { task: { type: 'string', description: 'What to do, with every fact it needs, and what to give back' } },
      required: ['task'],
      additionalProperties: false,
    },
    composite: true,
    reads: false,
    run: async (args, { ctx, frame, outside }) => {
      const task = String(args.task);
      const result = await runAgent(ctx, {
        agent: member,
        frame: { ...frame, path: `${frame.path}/${member.name}`, depth: frame.depth + 1 },
        prompt: outside ? wrapOutside(task, 'the agent that hands you this, after reading outside text') : task,
        outside,
      });
      return { text: result.text, data: result.data, outside: result.outside };
    },
  };
}

function systemText(ctx: RunContext, task: AgentTask, output: Output): string {
  const { agent } = task;
  const skills = pickSkills(Object.values(ctx.bundle.skills), agent.skills, `${task.prompt}\n${agent.description}`);
  return [
    agent.instructions,
    task.guidance,
    skills.length ? skillText(skills) : undefined,
    `Today is ${new Date().toISOString().slice(0, 10)}. You work on your own: nobody reads along or answers questions, so settle small things yourself and finish the work.`,
    OUTSIDE_NOTE,
    agent.team.length || task.team?.length
      ? 'You can hand work to others. They know only what you write to them, and what you hand out in one step runs at the same time. So when one of them needs what another finds out, wait for that first and pass it on.'
      : undefined,
    agent.memory ? 'You have notes from earlier work. Search them when they could help, and save what will still be useful next time.' : undefined,
    output.type === 'json' ? `Give your final answer as JSON only, in this format:\n${JSON.stringify(output.schema)}` : undefined,
  ]
    .filter(Boolean)
    .join('\n\n');
}

/** The first thing it was asked, for anyone who has to judge a step without the whole conversation. */
const goalOf = (messages: Message[]) => messages.filter((message) => message.role === 'user').slice(0, 1).map((message) => message.content).join('');

/** Keeps a long conversation within the agent's limit by summing up its older part. */
async function fit(ctx: RunContext, frame: Frame, agent: Agent, room: number, messages: Message[], models: string[], step: string): Promise<Message[]> {
  if (estimateTokens(messages) <= room) return messages;
  const [system, ...rest] = messages as [Message, ...Message[]];
  const task = rest[0]!;
  // Keep the newest part whole. It must not start with a tool result, whose call would be missing.
  let from = rest.length;
  let size = 0;
  while (from > 1) {
    size += estimateTokens(rest[from - 1]);
    if (size > room * 0.4 && from < rest.length) break;
    from--;
  }
  while (from < rest.length && rest[from]!.role === 'tool') from++;
  const older = rest.slice(1, from);
  const recent = rest.slice(from).map((message) => ({ ...message, content: truncate(message.content, Math.floor(room * 1.2)) }) as Message);
  if (!older.length) return [system, { ...task, content: truncate(task.content, Math.floor(room * 1.2)) } as Message, ...recent];

  const summary = await ctx.once(`${frame.path}/sum${step}`, async () => {
    await ctx.beforeModel();
    const text = older
      .map((message) => `${message.role}: ${truncate(message.content, 4_000)}${message.role === 'assistant' && message.toolCalls ? `\ncalls: ${message.toolCalls.map((call) => `${call.name}(${truncate(call.arguments, 500)})`).join('; ')}` : ''}`)
      .join('\n\n');
    const reply = await ctx.services.gateway.chat({
      models,
      messages: [
        {
          role: 'system',
          content: `Sum up the work so far for the agent that has to go on with it. Keep every fact, name, number, path and decision it will need, what was tried and failed, and what is still open. Leave out everything else. ${OUTSIDE_NOTE}`,
        },
        { role: 'user', content: truncate(text, Math.floor(room * 3)) },
      ],
      owner: ctx.run.id,
      priority: ctx.run.priority,
      signal: ctx.signal,
    });
    await ctx.count({ modelCalls: 1, inputTokens: reply.usage.inputTokens, outputTokens: reply.usage.outputTokens, costUsd: reply.costUsd ?? 0 }, { model: reply.model });
    await ctx.emit('context.summarised', { agent: agent.name, path: frame.path, messages: older.length }, frame.node);
    return reply.text;
  });
  return [system, task, { role: 'user', content: `What happened so far, in short:\n${summary}` }, ...recent];
}
