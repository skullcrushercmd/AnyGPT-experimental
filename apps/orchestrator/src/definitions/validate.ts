import { parseExpression, pathsOf } from './expression.ts';
import { agentsOf, END, RESERVED_IDS, START, toGraph } from './patterns.ts';
import type { Agent, Graph, Workflow } from './schema.ts';
import { templatePaths } from './template.ts';

export interface Problem {
  /** Where it is, such as `nodes.review` or `edges[2]`. */
  at: string;
  message: string;
}

export interface Known {
  agents: Map<string, Pick<Agent, 'team'>>;
  workflows: Map<string, Workflow>;
  hasTool(name: string): boolean;
}

const SCOPE = new Set(['input', 'nodes', 'vars', 'visits', 'run']);

function reachable(from: string, next: Map<string, Set<string>>): Set<string> {
  const seen = new Set<string>();
  const queue = [from];
  while (queue.length) {
    const current = queue.pop()!;
    for (const target of next.get(current) ?? []) {
      if (!seen.has(target)) {
        seen.add(target);
        queue.push(target);
      }
    }
  }
  return seen;
}

export function adjacency(graph: Graph): Map<string, Set<string>> {
  const next = new Map<string, Set<string>>();
  for (const { from, to } of graph.edges) {
    if (!next.has(from)) next.set(from, new Set());
    next.get(from)!.add(to);
  }
  return next;
}

/** Steps where separate branches meet, so they must wait for all of them. Loops back don't count. */
export function joins(graph: Graph): Set<string> {
  const next = adjacency(graph);
  const result = new Set<string>();
  for (const [id, node] of Object.entries(graph.nodes)) {
    if (node.join === 'any') continue;
    const after = reachable(id, next);
    const sources = new Set(graph.edges.filter((edge) => edge.to === id && !after.has(edge.from) && edge.from !== id).map((edge) => edge.from));
    if (sources.size > 1) result.add(id);
  }
  return result;
}

export function validateGraph(graph: Graph, known?: Known): Problem[] {
  const problems: Problem[] = [];
  const ids = new Set(Object.keys(graph.nodes));
  const add = (at: string, message: string) => problems.push({ at, message });

  if (ids.size === 0) add('nodes', 'Add at least one step');
  if (ids.size > 200) add('nodes', 'A workflow can have at most 200 steps');
  for (const id of ids) {
    if (id === START || id === END || RESERVED_IDS.includes(id)) add(`nodes.${id}`, `"${id}" is a reserved name`);
  }

  const checkPaths = (at: string, paths: string[][], extra: string[] = []) => {
    for (const path of paths) {
      const [root, child] = path;
      if (!SCOPE.has(root!) && !extra.includes(root!)) add(at, `Nothing is called "${path.join('.')}". Use input, nodes, vars or visits`);
      else if ((root === 'nodes' || root === 'visits') && child && !ids.has(child)) add(at, `There is no step "${child}"`);
    }
  };

  graph.edges.forEach((edge, index) => {
    const at = `edges[${index}]`;
    if (edge.from !== START && !ids.has(edge.from)) add(at, `There is no step "${edge.from}"`);
    if (edge.to !== END && !ids.has(edge.to)) add(at, `There is no step "${edge.to}"`);
    if (edge.from === END) add(at, 'Nothing can follow the end');
    if (edge.to === START) add(at, 'Nothing can lead back to the start');
    if (edge.when && edge.when !== 'else') checkPaths(at, pathsOf(parseExpression(edge.when)));
    if (edge.when === 'else' && !graph.edges.some((other) => other.from === edge.from && other.when && other.when !== 'else')) {
      add(at, '"else" needs another edge from the same step with a condition');
    }
  });

  const next = adjacency(graph);
  const fromStart = reachable(START, next);
  if (!next.has(START)) add('edges', 'Connect the start to a step');
  for (const id of ids) {
    if (!fromStart.has(id)) add(`nodes.${id}`, 'Nothing leads to this step');
    else if (!reachable(id, next).has(END)) add(`nodes.${id}`, 'This step never reaches the end');
  }

  for (const [id, node] of Object.entries(graph.nodes)) {
    const at = `nodes.${id}`;
    const texts: Array<[string, string[]]> = [];
    if (node.type === 'agent' || node.type === 'relay' || node.type === 'team') texts.push([node.prompt, []]);
    if (node.type === 'decision') texts.push([node.question, []], [node.context, []]);
    if (node.type === 'map') {
      texts.push([node.prompt, ['item', 'index']]);
      checkPaths(at, [node.items.replace(/\[(\d+)\]/g, '.$1').split('.')]);
    }
    if (node.type === 'workflow' && typeof node.input === 'string') texts.push([node.input, []]);
    for (const [text, extra] of texts) checkPaths(at, templatePaths(text), extra);

    if (node.type === 'decision') {
      const options = new Set(node.options.map((option) => option.id));
      if (options.size !== node.options.length) add(at, 'Two options have the same id');
      if (node.fallback && !options.has(node.fallback)) add(at, `The fallback "${node.fallback}" is not one of the options`);
    }
    if (!known) continue;
    for (const name of agentsOf(node)) if (!known.agents.has(name)) add(at, notThere('agent', name, known.agents.keys()));
    if (node.type === 'tool' && !known.hasTool(node.tool)) add(at, `There is no tool "${node.tool}"`);
    if (node.type === 'workflow' && !known.workflows.has(node.workflow)) add(at, notThere('workflow', node.workflow, known.workflows.keys()));
  }
  if (graph.output) checkPaths('output', templatePaths(graph.output));
  return problems;
}

/** Checks a workflow with everything it refers to, including workflows inside workflows. */
export function validateWorkflow(workflow: Workflow, known: Known): Problem[] {
  const problems = validateGraph(toGraph(workflow.pattern), known);
  const visit = (current: Workflow, trail: string[]) => {
    for (const [id, node] of Object.entries(toGraph(current.pattern).nodes)) {
      if (node.type !== 'workflow') continue;
      if (trail.includes(node.workflow)) {
        problems.push({ at: `nodes.${id}`, message: `Workflows call each other in a circle: ${[...trail, node.workflow].join(' > ')}` });
        return;
      }
      const inner = known.workflows.get(node.workflow);
      if (inner) visit(inner, [...trail, node.workflow]);
    }
  };
  visit(workflow, [workflow.name]);
  return problems;
}

/** Teams may not loop: a hands to b, b hands back to a. */
export function teamCycle(name: string, teamOf: (agent: string) => string[]): string[] | undefined {
  const visit = (current: string, trail: string[]): string[] | undefined => {
    for (const member of teamOf(current)) {
      if (trail.includes(member)) return [...trail, member];
      const found = visit(member, [...trail, member]);
      if (found) return found;
    }
    return undefined;
  };
  return visit(name, [name]);
}

/** Says that a name isn't there, and which one may have been meant. */
export function notThere(what: string, name: string, names: Iterable<string>): string {
  const all = [...names];
  const words = new Set(name.split('-'));
  const near = all.filter((other) => other.split('-').some((word) => word.length > 2 && words.has(word)));
  const shown = (near.length ? near : all).slice(0, 5).map((other) => `"${other}"`).join(', ');
  return `There is no ${what} "${name}"${shown && (near.length ? `. Did you mean ${shown}?` : `, only ${shown}`)}`;
}
