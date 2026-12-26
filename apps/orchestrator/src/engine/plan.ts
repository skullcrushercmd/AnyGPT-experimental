import { test } from '../definitions/expression.ts';
import { END, START } from '../definitions/patterns.ts';
import type { Graph } from '../definitions/schema.ts';
import { adjacency, joins } from '../definitions/validate.ts';

export interface StepOutput {
  text: string;
  data?: unknown;
  /** Holds text from outside. */
  outside: boolean;
}

export interface GraphState {
  input: unknown;
  outputs: Record<string, StepOutput>;
  vars: Record<string, unknown>;
  /** Variables whose value came from outside. */
  marks: Record<string, boolean>;
  visits: Record<string, number>;
  /** Steps that finished since the last look. */
  finished: string[];
  /** Joins that some branch has reached. */
  waiting: string[];
  /** The step whose result counts as the run's, if the workflow names no output. */
  last: string | null;
  /** Nothing is left to do. */
  over: boolean;
}

export const scopeOf = (state: GraphState, run: Record<string, unknown> = {}) => ({
  input: state.input,
  nodes: state.outputs,
  vars: state.vars,
  visits: state.visits,
  run,
});

/**
 * Decides which steps come next. It looks at all branches together, which is what makes joins exact:
 * a join runs as soon as nothing that is still going on could lead to it, and not a moment earlier,
 * also when a branch was never taken.
 */
export class Planner {
  private readonly graph: Graph;
  private readonly next: Map<string, Set<string>>;
  private readonly joins: Set<string>;

  constructor(graph: Graph) {
    this.graph = graph;
    this.next = adjacency(graph);
    this.joins = joins(graph);
  }

  /** Can work at `from` still lead to `to`? */
  private leads(from: string, to: string): boolean {
    const seen = new Set<string>([to]);
    const queue = [...(this.next.get(from) ?? [])];
    while (queue.length) {
      const current = queue.pop()!;
      if (current === to) return true;
      if (seen.has(current)) continue;
      seen.add(current);
      queue.push(...(this.next.get(current) ?? []));
    }
    return false;
  }

  private follow(from: string, scope: unknown): string[] {
    const edges = this.graph.edges.filter((edge) => edge.from === from);
    const taken = edges.filter((edge) => !edge.when || (edge.when !== 'else' && test(edge.when, scope)));
    const matched = taken.some((edge) => edge.when);
    return [...taken, ...(matched ? [] : edges.filter((edge) => edge.when === 'else'))].map((edge) => edge.to);
  }

  plan(state: GraphState): { run: string[]; waiting: string[]; last: string | null } {
    const scope = scopeOf(state);
    const run = new Set<string>();
    const waiting = new Set(state.waiting);
    let last = state.last;
    for (const from of state.finished.length || Object.keys(state.visits).length ? state.finished : [START]) {
      for (const to of this.follow(from, scope)) {
        if (to === END) last = from;
        else if (this.joins.has(to)) waiting.add(to);
        else if (this.graph.nodes[to]!.join === 'any' && (state.visits[to] ?? 0) > 0 && !this.leads(to, from)) continue;
        else run.add(to);
      }
    }
    const pending = [...waiting].filter((id) => !run.has(id));
    const ready = pending.filter(
      (id) =>
        ![...run].some((active) => active !== id && this.leads(active, id)) &&
        // Two joins in one loop can each lead to the other. Then neither has to wait.
        !pending.some((other) => other !== id && this.leads(other, id) && !this.leads(id, other)),
    );
    for (const id of ready) {
      run.add(id);
      waiting.delete(id);
    }
    return { run: [...run], waiting: [...waiting].filter((id) => !run.has(id)), last };
  }
}
