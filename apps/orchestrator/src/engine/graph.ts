import { AsyncLocalStorage } from 'node:async_hooks';
import { Annotation, Command, END, interrupt, START, StateGraph, type BaseCheckpointSaver } from '@langchain/langgraph';
import { toGraph } from '../definitions/patterns.ts';
import { render, templatePaths, toText } from '../definitions/template.ts';
import type { Graph, Workflow } from '../definitions/schema.ts';
import { AppError, LimitError } from '../errors.ts';
import { mostTelling, NeedsAnswer, type Frame, type RunContext } from './context.ts';
import { runNode, withRules } from './nodes.ts';
import { Planner, scopeOf, type GraphState, type StepOutput } from './plan.ts';

const merge = <T>(old: Record<string, T>, more: Record<string, T>) => ({ ...old, ...more });

/** What LangGraph saves after every round of steps. */
const State = Annotation.Root({
  input: Annotation<unknown>(),
  outputs: Annotation<Record<string, StepOutput>>({ reducer: merge, default: () => ({}) }),
  vars: Annotation<Record<string, unknown>>({ reducer: merge, default: () => ({}) }),
  marks: Annotation<Record<string, boolean>>({ reducer: merge, default: () => ({}) }),
  visits: Annotation<Record<string, number>>({
    reducer: (old, more) => Object.entries(more).reduce((sum, [id, count]) => ({ ...sum, [id]: (sum[id] ?? 0) + count }), old),
    default: () => ({}),
  }),
  /** `null` empties it. */
  finished: Annotation<string[], string[] | null>({ reducer: (old, more) => (more === null ? [] : [...old, ...more]), default: () => [] }),
  waiting: Annotation<string[]>({ reducer: (_old, now) => now, default: () => [] }),
  last: Annotation<string | null>({ reducer: (_old, now) => now, default: () => null }),
  over: Annotation<boolean>({ reducer: (_old, now) => now, default: () => false }),
});

/** LangGraph counts rounds and stops at a limit. The engine's own limits are the ones that matter. */
const ROUNDS = 5_000;
const MAX_VISITS = 1_000;
/** No step can have this name, because theirs start with a letter. */
const PLAN = '_plan';

export interface GraphResult {
  /** Missing when the run waits for an answer. */
  output?: StepOutput;
}

/**
 * Runs a workflow on LangGraph, or goes on with it from where it was saved.
 *
 * Every step of the workflow is a LangGraph node. After each round a planning node looks at what has
 * finished and sends out the next steps. LangGraph saves the state after every round, keeps the
 * results of steps that finished while others failed, and holds steps that wait for an answer.
 */
export async function runGraph(
  ctx: RunContext,
  options: { workflow: Workflow; thread: string; input: unknown; outside: boolean; frame: Frame; saver: BaseCheckpointSaver },
): Promise<GraphResult> {
  const { workflow, thread, frame, saver, outside } = options;
  const graph = toGraph(workflow.pattern);
  const planner = new Planner(graph);
  // Steps run outside LangGraph's own async context. Otherwise a workflow that runs inside a step
  // would pick up the outer one's settings.
  const free = AsyncLocalStorage.snapshot();

  const builder = new StateGraph(State).addNode(
    PLAN,
    (state: typeof State.State) => {
      const { run, waiting, last } = planner.plan(state as GraphState);
      for (const id of run) {
        if ((state.visits[id] ?? 0) >= MAX_VISITS) throw new LimitError(`The step "${id}" ran ${MAX_VISITS} times. The workflow probably loops forever`);
      }
      return new Command({ goto: run.length ? run : END, update: { finished: null, waiting, last, over: !run.length } });
    },
    { ends: [...Object.keys(graph.nodes), END] },
  );
  for (const [id, node] of Object.entries(graph.nodes)) {
    builder.addNode(id, async (state: typeof State.State) => {
      const visit = (state.visits[id] ?? 0) + 1;
      const path = `${frame.path}${id}#${visit}`;
      for (;;) {
        const result = await free(() =>
          attempt(ctx, id, path, async () =>
            ctx.services.telemetry.span(frame.span, `step ${id}`, { attributes: { 'orch.node': id, 'orch.node.type': node.type, 'orch.visit': visit } }, (span) =>
              runNode(ctx, {
                id,
                node,
                state: state as GraphState,
                frame: { path, node: id, workflow, span, depth: frame.depth },
                outsideInput: outside,
                inner: (name, input, marked, at) => runInner(ctx, { name, input, outside: marked, frame: at, saver }),
              }),
            ),
          ),
        );
        if ('update' in result) return { ...result.update, visits: { [id]: 1 }, finished: [id] };
        // Stops here until somebody has answered. When LangGraph hands back an answer that was already used, the step just looks again.
        interrupt({ questions: result.questions });
      }
    });
    (builder as unknown as { addEdge(from: string, to: string): void }).addEdge(id, PLAN);
  }
  (builder as unknown as { addEdge(from: string, to: string): void }).addEdge(START, PLAN);

  const app = builder.compile({ checkpointer: saver });
  const config = { configurable: { thread_id: thread }, recursionLimit: ROUNDS, signal: ctx.signal };
  const state = await app.getState(config);
  const open = state.tasks.flatMap((task) => task.interrupts).filter((item) => item.id !== undefined);
  if ((state.values as Partial<GraphState>).over) return { output: finalOutput(graph, state.values as GraphState, ctx, outside) };
  try {
    if (!state.createdAt) await app.invoke({ input: options.input }, config);
    else if (open.length) await app.invoke(new Command({ resume: Object.fromEntries(open.map((item) => [item.id!, true])) }), config);
    else if (state.next.length) await app.invoke(null, config);
  } catch (error) {
    throw mostTelling(error);
  }

  const after = await app.getState(config);
  // LangGraph's own list of next steps leaves out a step that was answered once and asks again.
  if (!(after.values as GraphState).over) return {};
  return { output: finalOutput(graph, after.values as GraphState, ctx, outside) };
}

type Attempt = { update: Awaited<ReturnType<typeof runNode>> } | { questions: string[] };

async function attempt(ctx: RunContext, id: string, path: string, work: () => ReturnType<typeof runNode>): Promise<Attempt> {
  await ctx.emit('step.started', { path }, id);
  try {
    const update = await work();
    const output = update.outputs?.[id];
    await ctx.emit('step.finished', { path, text: output?.text.slice(0, 8_000), outside: output?.outside }, id);
    return { update };
  } catch (error) {
    if (error instanceof NeedsAnswer) {
      await ctx.emit('step.waiting', { path, questions: error.questions }, id);
      return { questions: error.questions };
    }
    if (error instanceof Error && !(error as { node?: string }).node) (error as { node?: string }).node = id;
    throw error;
  }
}

/** Runs a workflow within a step of another one. It keeps its own saved steps, under its own name. */
export async function runInner(
  ctx: RunContext,
  { name, input, outside, frame, saver }: { name: string; input: unknown; outside: boolean; frame: Frame; saver: BaseCheckpointSaver },
): Promise<StepOutput> {
  const workflow = ctx.bundle.workflows[name];
  if (!workflow) throw new AppError('internal_error', `The workflow "${name}" is missing from this run`, 500);
  if (frame.depth > 8) throw new AppError('too_deep', 'Workflows are nested too deeply', 422);
  const thread = `${ctx.run.id}/${frame.path}`;
  await ctx.services.store.kv.cmd('SADD', ctx.services.store.kv.key('threads', ctx.run.id), thread);
  return ctx.span(frame, `invoke_workflow ${name}`, { 'gen_ai.operation.name': 'invoke_workflow', 'gen_ai.workflow.name': name }, async (span) => {
    const result = await runGraph(ctx, {
      workflow: withRules(frame.workflow, workflow),
      thread,
      input,
      outside,
      frame: { ...frame, path: `${frame.path}/`, span, depth: frame.depth + 1 },
      saver,
    });
    if (result.output) return result.output;
    const pending = await ctx.services.store.questions.openFor(ctx.run.id);
    throw new NeedsAnswer(pending.map((question) => question.id));
  });
}

function finalOutput(graph: Graph, state: GraphState, ctx: RunContext, outside: boolean): StepOutput {
  if (graph.output) {
    const text = render(graph.output, scopeOf(state, { id: ctx.run.id }));
    const marked = templatePaths(graph.output).some(([root, name]) => (root === 'input' ? outside : root === 'nodes' ? state.outputs[name!]?.outside : root === 'vars' ? state.marks[name!] : false));
    const only = /^\{\{\s*nodes\.([a-z0-9_]+)\.(text|data)\s*\}\}$/.exec(graph.output.trim());
    const data = only ? state.outputs[only[1]!]?.data : undefined;
    return { text, ...(data === undefined ? {} : { data }), outside: marked };
  }
  const last = state.last ? state.outputs[state.last] : undefined;
  return last ?? { text: toText(state.input), outside };
}
