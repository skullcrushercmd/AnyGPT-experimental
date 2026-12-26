import type { Graph, Pattern, WorkflowEdge, WorkflowNode } from './schema.ts';

export const START = 'start';
export const END = 'end';

const agentNode = (agent: string, prompt: string, extra: Partial<Extract<WorkflowNode, { type: 'agent' }>> = {}): WorkflowNode => ({
  type: 'agent',
  agent,
  prompt,
  join: 'all',
  ...extra,
});

/** Step ids come from agent names, with a number added when an agent appears twice. */
function idMaker() {
  const used = new Set<string>([START, END, ...RESERVED_IDS]);
  return (name: string) => {
    const base = name.replace(/-/g, '_').slice(0, 34);
    let id = base;
    for (let n = 2; used.has(id); n++) id = `${base}_${n}`;
    used.add(id);
    return id;
  };
}

/** Names the engine's own state uses, so no step may take them. */
export const RESERVED_IDS = ['input', 'outputs', 'vars', 'marks', 'visits', 'finished', 'waiting', 'last', 'nodes', 'item'];

const REVIEW_OUTPUT = {
  type: 'json' as const,
  schema: {
    type: 'object',
    properties: {
      approved: { type: 'boolean', description: 'True when the work needs no more changes' },
      feedback: { type: 'string', description: 'What to change, or why it is good' },
    },
    required: ['approved', 'feedback'],
    additionalProperties: false,
  },
};

/** Turns a ready-made pattern into the graph the engine runs. */
export function toGraph(pattern: Pattern): Graph {
  if (pattern.type === 'graph') return pattern;
  const id = idMaker();
  const nodes: Record<string, WorkflowNode> = {};
  const edges: WorkflowEdge[] = [];

  switch (pattern.type) {
    case 'single': {
      const only = id(pattern.agent);
      nodes[only] = agentNode(pattern.agent, '{{input}}');
      edges.push({ from: START, to: only }, { from: only, to: END });
      return { type: 'graph', nodes, edges };
    }
    case 'relay':
    case 'team': {
      const only = pattern.type === 'relay' ? 'relay' : 'team';
      nodes[only] = { ...pattern, prompt: '{{input}}', join: 'all' };
      edges.push({ from: START, to: only }, { from: only, to: END });
      return { type: 'graph', nodes, edges };
    }
    case 'supervisor': {
      const lead = id(pattern.supervisor);
      nodes[lead] = agentNode(pattern.supervisor, '{{input}}', { team: pattern.team });
      edges.push({ from: START, to: lead }, { from: lead, to: END });
      return { type: 'graph', nodes, edges };
    }
    case 'pipeline': {
      let previous: string = START;
      for (const step of pattern.steps) {
        const current = id(step.agent);
        const prompt =
          previous === START ? '{{input}}' : `The task:\n{{input}}\n\nThe previous step (${previous}) produced:\n{{nodes.${previous}.text}}`;
        nodes[current] = agentNode(step.agent, step.prompt ?? prompt);
        edges.push({ from: previous, to: current });
        previous = current;
      }
      edges.push({ from: previous, to: END });
      return { type: 'graph', nodes, edges };
    }
    case 'parallel': {
      const branches = pattern.branches.map((branch) => {
        const branchId = id(branch.agent);
        nodes[branchId] = agentNode(branch.agent, branch.prompt ?? '{{input}}');
        edges.push({ from: START, to: branchId });
        return branchId;
      });
      const merge = id(pattern.merge.agent);
      const results = branches.map((branch) => `From ${branch}:\n{{nodes.${branch}.text}}`).join('\n\n');
      nodes[merge] = agentNode(
        pattern.merge.agent,
        pattern.merge.prompt ?? `The task:\n{{input}}\n\nCombine these results into one answer.\n\n${results}`,
      );
      for (const branch of branches) edges.push({ from: branch, to: merge });
      edges.push({ from: merge, to: END });
      return { type: 'graph', nodes, edges };
    }
    case 'router': {
      const route = id('route');
      nodes[route] = {
        type: 'decision',
        question: 'Which of these should handle the request?',
        context: '{{input}}',
        options: pattern.routes.map(({ id: choice, description }) => ({ id: choice, description })),
        by: 'model',
        model: pattern.model,
        fallback: pattern.fallback,
        join: 'all',
      };
      edges.push({ from: START, to: route });
      for (const choice of pattern.routes) {
        const target = id(choice.agent);
        nodes[target] = agentNode(choice.agent, '{{input}}', { label: choice.id });
        edges.push({ from: route, to: target, when: `nodes.${route}.data.choice == "${choice.id}"` }, { from: target, to: END });
      }
      return { type: 'graph', nodes, edges };
    }
    case 'review': {
      const writer = id(pattern.writer);
      const reviewer = id(pattern.reviewer);
      nodes[writer] = agentNode(
        pattern.writer,
        `{{input}}{{#if nodes.${reviewer}}}\n\nYour last version:\n{{nodes.${writer}.text}}\n\nThe reviewer asked for these changes:\n{{nodes.${reviewer}.data.feedback}}\n\nReply with the full corrected version.{{/if}}`,
      );
      nodes[reviewer] = agentNode(
        pattern.reviewer,
        `The task:\n{{input}}\n\nReview this work:\n{{nodes.${writer}.text}}`,
        { output: REVIEW_OUTPUT },
      );
      const finished = `nodes.${reviewer}.data.approved == true || visits.${reviewer} >= ${pattern.maxRounds}`;
      edges.push(
        { from: START, to: writer },
        { from: writer, to: reviewer },
        { from: reviewer, to: END, when: finished },
        { from: reviewer, to: writer, when: 'else' },
      );
      return { type: 'graph', nodes, edges, output: `{{nodes.${writer}.text}}` };
    }
  }
}

/** Every agent a step works with directly. */
export function agentsOf(node: WorkflowNode): string[] {
  switch (node.type) {
    case 'agent':
      return [node.agent, ...(node.team ?? [])];
    case 'map':
      return [node.agent];
    case 'relay':
      return [node.planner, node.builder, ...(node.checker ? [node.checker] : [])];
    case 'team':
      return [node.coordinator, ...node.workers, ...(node.checker ? [node.checker] : [])];
    default:
      return [];
  }
}
