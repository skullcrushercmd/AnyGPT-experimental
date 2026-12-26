import { script, type Kv } from '../kv/client.ts';
import { AppError, conflict, invalid, notFound } from '../errors.ts';
import { sha256 } from '../ids.ts';
import { DEFINITIONS, type Agent, type DefinitionKind, type DefinitionOf, type HttpTool, type McpServer, type Monitor, type Skill, type Workflow } from '../definitions/schema.ts';
import { toGraph } from '../definitions/patterns.ts';
import { teamCycle, validateWorkflow, type Known, type Problem } from '../definitions/validate.ts';

export interface Stored<K extends DefinitionKind> {
  name: string;
  version: number;
  updatedAt: Date;
  spec: DefinitionOf<K>;
}

/** Everything one run needs, frozen at the moment it starts. */
export interface Bundle {
  workflow: Workflow;
  agents: Record<string, Agent>;
  workflows: Record<string, Workflow>;
  httpTools: Record<string, HttpTool>;
  mcpServers: Record<string, McpServer>;
  skills: Record<string, Skill>;
}

/** A definition that is about to be saved. */
export interface Draft {
  kind: DefinitionKind;
  spec: unknown;
}

interface Head {
  name: string;
  version: number;
  updatedAt: number;
  spec: unknown;
}

const SAVE = script(`
local head = redis.call('HGET', KEYS[1], ARGV[1])
local last = tonumber(redis.call('HGET', KEYS[3], ARGV[1]) or '0')
local current = 0
if head then current = cjson.decode(head).version end
if ARGV[2] ~= '' and tonumber(ARGV[2]) ~= current then return {'conflict', current} end
local version = last + 1
redis.call('HSET', KEYS[3], ARGV[1], version)
redis.call('HSET', KEYS[1], ARGV[1], '{"name":"' .. ARGV[1] .. '","version":' .. version .. ',"updatedAt":' .. ARGV[5] .. ',"spec":' .. ARGV[3] .. '}')
redis.call('HSET', KEYS[2], version, '{"version":' .. version .. ',"createdBy":' .. ARGV[4] .. ',"createdAt":' .. ARGV[5] .. ',"spec":' .. ARGV[3] .. '}')
return {'saved', version}
`);

export class DefinitionStore {
  private readonly kv: Kv;
  private readonly builtinTools: () => string[];

  constructor(kv: Kv, builtinTools: () => string[]) {
    this.kv = kv;
    this.builtinTools = builtinTools;
  }

  private read<K extends DefinitionKind>(kind: K, text: string): Stored<K> {
    const head = JSON.parse(text) as Head;
    return { name: head.name, version: head.version, updatedAt: new Date(head.updatedAt), spec: DEFINITIONS[kind].parse(head.spec) as DefinitionOf<K> };
  }

  async list<K extends DefinitionKind>(kind: K): Promise<Stored<K>[]> {
    const rows = await this.kv.cmd<string[]>('HVALS', this.kv.key('def', kind));
    return rows.map((row) => this.read(kind, row)).sort((a, b) => (a.name < b.name ? -1 : 1));
  }

  async find<K extends DefinitionKind>(kind: K, name: string): Promise<Stored<K> | undefined> {
    const row = await this.kv.cmd<string | null>('HGET', this.kv.key('def', kind), name);
    return row ? this.read(kind, row) : undefined;
  }

  async get<K extends DefinitionKind>(kind: K, name: string): Promise<Stored<K>> {
    const found = await this.find(kind, name);
    if (!found) throw notFound(`The ${kind} "${name}"`);
    return found;
  }

  async versions(kind: DefinitionKind, name: string) {
    const rows = await this.kv.cmd<string[]>('HVALS', this.kv.key('defv', kind, name));
    if (!rows.length) throw notFound(`The ${kind} "${name}"`);
    return rows
      .map((row) => JSON.parse(row) as { version: number; spec: unknown; createdBy: string; createdAt: number })
      .sort((x, y) => y.version - x.version)
      .slice(0, 200)
      .map((row) => ({ ...row, createdAt: new Date(row.createdAt) }));
  }

  /** Checks a definition against everything already saved. */
  async check(kind: DefinitionKind, spec: unknown, drafts: Draft[] = []): Promise<Problem[]> {
    const parsed = DEFINITIONS[kind].safeParse(spec);
    if (!parsed.success) return parsed.error.issues.map((issue) => ({ at: issue.path.join('.') || kind, message: issue.message }));
    if (kind === 'workflow') return validateWorkflow(parsed.data as Workflow, await this.known([...drafts, { kind, spec: parsed.data }]));
    if (kind === 'agent') {
      const agent = parsed.data as Agent;
      const known = await this.known(drafts);
      const problems: Problem[] = [];
      agent.tools.forEach((tool, index) => {
        if (!known.hasTool(tool)) problems.push({ at: `tools.${index}`, message: `There is no tool "${tool}"` });
      });
      agent.team.forEach((member, index) => {
        if (member !== agent.name && !known.agents.has(member)) problems.push({ at: `team.${index}`, message: `There is no agent "${member}"` });
      });
      if (Array.isArray(agent.skills)) {
        agent.skills.forEach((skill, index) => {
          if (!known.skills.has(skill)) problems.push({ at: `skills.${index}`, message: `There is no skill "${skill}"` });
        });
      }
      const cycle = teamCycle(agent.name, (name) => (name === agent.name ? agent.team : (known.agents.get(name)?.team ?? [])));
      if (cycle) problems.push({ at: 'team', message: `Teams hand work in a circle: ${cycle.join(' > ')}` });
      return problems;
    }
    if (kind === 'monitor') {
      const monitor = parsed.data as Monitor;
      const known = await this.known(drafts);
      const problems: Problem[] = [];
      const { workflow, agent } = monitor.respond;
      if (workflow && !known.workflows.has(workflow)) problems.push({ at: 'respond.workflow', message: `There is no workflow "${workflow}"` });
      if (agent && !known.agents.has(agent)) problems.push({ at: 'respond.agent', message: `There is no agent "${agent}"` });
      if (monitor.source.type === 'tool' && !known.hasTool(monitor.source.tool)) {
        problems.push({ at: 'source.tool', message: `There is no tool "${monitor.source.tool}"` });
      }
      return problems;
    }
    return [];
  }

  private async known(drafts: Draft[]): Promise<Known & { skills: Set<string> }> {
    const [agents, workflows, http, mcp, skills] = await Promise.all([
      this.list('agent'),
      this.list('workflow'),
      this.list('http-tool'),
      this.list('mcp-server'),
      this.list('skill'),
    ]);
    const builtin = this.builtinTools();
    const draftNames = (kind: DefinitionKind) => drafts.filter((draft) => draft.kind === kind).map((draft) => (draft.spec as { name: string }).name);
    const httpNames = new Set([...http.map((tool) => tool.name), ...draftNames('http-tool')]);
    const mcpNames = new Set([...mcp.map((server) => server.name), ...draftNames('mcp-server')]);
    const agentMap = new Map(agents.map((item) => [item.name, item.spec]));
    const workflowMap = new Map(workflows.map((item) => [item.name, item.spec]));
    for (const draft of drafts) {
      if (draft.kind === 'agent') agentMap.set((draft.spec as Agent).name, draft.spec as Agent);
      if (draft.kind === 'workflow') workflowMap.set((draft.spec as Workflow).name, draft.spec as Workflow);
    }
    return {
      agents: agentMap,
      workflows: workflowMap,
      skills: new Set([...skills.map((skill) => skill.name), ...draftNames('skill')]),
      hasTool(name) {
        if (name.startsWith('http:')) return httpNames.has(name.slice(5));
        if (name.startsWith('mcp:')) return /^mcp:[^/]+\/.+$/.test(name) && mcpNames.has(name.slice(4).split('/')[0]!);
        return builtin.includes(name) || (name.endsWith('.*') && builtin.some((tool) => tool.startsWith(name.slice(0, -1))));
      },
    };
  }

  /** Saves a new version. Saving the same content again keeps the current one. */
  async save<K extends DefinitionKind>(kind: K, spec: unknown, actor: string, expectedVersion?: number): Promise<Stored<K>> {
    const problems = await this.check(kind, spec);
    if (problems.length) throw problemError(kind, spec, problems);
    return this.write(kind, spec, actor, expectedVersion);
  }

  /** Checks several definitions as one set, so they can refer to each other, then saves them all. */
  async saveAll(items: Draft[], actor: string): Promise<Array<{ kind: DefinitionKind; name: string; version: number }>> {
    const drafts = items.map(({ kind, spec }) => {
      const parsed = DEFINITIONS[kind].safeParse(spec);
      if (!parsed.success) {
        throw problemError(kind, spec, parsed.error.issues.map((issue) => ({ at: issue.path.join('.') || kind, message: issue.message })));
      }
      return { kind, spec: parsed.data };
    });
    for (const draft of drafts) {
      const problems = await this.check(draft.kind, draft.spec, drafts);
      if (problems.length) throw problemError(draft.kind, draft.spec, problems);
    }
    const saved = [];
    for (const draft of drafts) {
      const stored = await this.write(draft.kind, draft.spec, actor);
      saved.push({ kind: draft.kind, name: stored.name, version: stored.version });
    }
    return saved;
  }

  private async write<K extends DefinitionKind>(kind: K, spec: unknown, actor: string, expectedVersion?: number): Promise<Stored<K>> {
    const parsed = DEFINITIONS[kind].parse(spec) as DefinitionOf<K>;
    const current = await this.find(kind, parsed.name);
    if (current && stable(current.spec) === stable(parsed) && (expectedVersion === undefined || expectedVersion === current.version)) return current;
    const now = Date.now();
    const [outcome, version] = await this.kv.run<[string, number]>(
      SAVE,
      [this.kv.key('def', kind), this.kv.key('defv', kind, parsed.name), this.kv.key('defn', kind)],
      [parsed.name, expectedVersion ?? '', JSON.stringify(parsed), JSON.stringify(actor), now],
    );
    if (outcome === 'conflict') throw conflict(`"${parsed.name}" was changed by someone else. It is now at version ${version}`);
    await this.kv.publish('definitions', `${kind} ${parsed.name}`);
    return { name: parsed.name, version: Number(version), updatedAt: new Date(now), spec: parsed };
  }

  async remove(kind: DefinitionKind, name: string): Promise<void> {
    const users = await this.usedBy(kind, name);
    if (users.length) throw conflict(`"${name}" is still used by ${users.join(', ')}`);
    const removed = await this.kv.cmd<number>('HDEL', this.kv.key('def', kind), name);
    if (!removed) throw notFound(`The ${kind} "${name}"`);
    await this.kv.publish('definitions', `${kind} ${name}`);
  }

  private async usedBy(kind: DefinitionKind, name: string): Promise<string[]> {
    const users: string[] = [];
    if (kind === 'monitor') return users;
    if (kind === 'skill') {
      for (const agent of await this.list('agent')) {
        if (Array.isArray(agent.spec.skills) && agent.spec.skills.includes(name)) users.push(`agent ${agent.name}`);
      }
      return users;
    }
    for (const monitor of await this.list('monitor')) {
      const { source, respond } = monitor.spec;
      const tool = source.type === 'tool' ? source.tool : '';
      if (respond.workflow === name && kind === 'workflow') users.push(`monitor ${monitor.name}`);
      if (respond.agent === name && kind === 'agent') users.push(`monitor ${monitor.name}`);
      if ((kind === 'http-tool' && tool === `http:${name}`) || (kind === 'mcp-server' && tool.startsWith(`mcp:${name}/`))) users.push(`monitor ${monitor.name}`);
    }
    if (kind !== 'workflow') {
      const prefix = kind === 'http-tool' ? `http:${name}` : `mcp:${name}/`;
      for (const agent of await this.list('agent')) {
        const uses = kind === 'agent' ? agent.spec.team.includes(name) : agent.spec.tools.some((tool) => tool === prefix || (kind === 'mcp-server' && tool.startsWith(prefix)));
        if (uses) users.push(`agent ${agent.name}`);
      }
    }
    for (const workflow of await this.list('workflow')) {
      if (kind === 'workflow' && workflow.name === name) continue;
      const nodes = Object.values(toGraph(workflow.spec.pattern).nodes);
      const uses = nodes.some((node) => {
        if (kind === 'agent') return ((node.type === 'agent' || node.type === 'map') && node.agent === name) || (node.type === 'agent' && node.team?.includes(name));
        if (kind === 'workflow') return node.type === 'workflow' && node.workflow === name;
        if (node.type !== 'tool') return false;
        return kind === 'http-tool' ? node.tool === `http:${name}` : node.tool.startsWith(`mcp:${name}/`);
      });
      if (uses) users.push(`workflow ${workflow.name}`);
    }
    return users;
  }

  /** Freezes a workflow (or one agent on its own) with everything it can reach. */
  async bundle(target: { workflow: string } | { agent: string }): Promise<{ hash: string; bundle: Bundle; version: number | null }> {
    const [agents, workflows, http, mcp, skills] = await Promise.all([
      this.list('agent'),
      this.list('workflow'),
      this.list('http-tool'),
      this.list('mcp-server'),
      this.list('skill'),
    ]);
    const byName = <T extends { name: string }>(items: T[]) => new Map(items.map((item) => [item.name, item]));
    const all = { agents: byName(agents), workflows: byName(workflows), http: byName(http), mcp: byName(mcp) };

    let root: Workflow;
    let version: number | null = null;
    if ('workflow' in target) {
      const found = all.workflows.get(target.workflow);
      if (!found) throw notFound(`The workflow "${target.workflow}"`);
      root = found.spec;
      version = found.version;
    } else {
      if (!all.agents.has(target.agent)) throw notFound(`The agent "${target.agent}"`);
      root = DEFINITIONS.workflow.parse({ name: target.agent, pattern: { type: 'single', agent: target.agent }, exposeAsModel: false });
    }

    const bundle: Bundle = { workflow: root, agents: {}, workflows: {}, httpTools: {}, mcpServers: {}, skills: {} };
    const addTool = (tool: string) => {
      if (tool.startsWith('http:')) {
        const found = all.http.get(tool.slice(5));
        if (!found) throw invalid(`There is no tool "${tool}"`);
        bundle.httpTools[found.name] = found.spec;
      } else if (tool.startsWith('mcp:')) {
        const found = all.mcp.get(tool.slice(4).split('/')[0]!);
        if (!found) throw invalid(`There is no tool "${tool}"`);
        bundle.mcpServers[found.name] = found.spec;
      }
    };
    const addAgent = (name: string) => {
      if (bundle.agents[name]) return;
      const found = all.agents.get(name);
      if (!found) throw invalid(`There is no agent "${name}"`);
      bundle.agents[name] = found.spec;
      found.spec.tools.forEach(addTool);
      found.spec.team.forEach(addAgent);
    };
    const addWorkflow = (workflow: Workflow) => {
      for (const node of Object.values(toGraph(workflow.pattern).nodes)) {
        if (node.type === 'agent' || node.type === 'map') addAgent(node.agent);
        if (node.type === 'agent') node.team?.forEach(addAgent);
        if (node.type === 'tool') addTool(node.tool);
        if (node.type === 'workflow' && !bundle.workflows[node.workflow]) {
          const found = all.workflows.get(node.workflow);
          if (!found) throw invalid(`There is no workflow "${node.workflow}"`);
          bundle.workflows[node.workflow] = found.spec;
          addWorkflow(found.spec);
        }
      }
    };
    addWorkflow(root);
    const wanted = Object.values(bundle.agents);
    for (const skill of skills) {
      if (wanted.some((agent) => agent.skills === 'auto' || agent.skills.includes(skill.name))) bundle.skills[skill.name] = skill.spec;
    }
    return { hash: sha256(stable(bundle)), bundle, version };
  }
}

function problemError(kind: string, spec: unknown, problems: Problem[]): AppError {
  const name = (spec as { name?: string } | null)?.name ?? '?';
  return invalid(`The ${kind} "${name}" is not valid: ${problems.map((problem) => `${problem.at}: ${problem.message}`).join('; ')}`, problems);
}

/** JSON with sorted keys, so equal content always gives equal text. */
export function stable(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stable).join(',')}]`;
  if (value && typeof value === 'object' && !(value instanceof Date)) {
    const entries = Object.entries(value).filter(([, item]) => item !== undefined).sort(([a], [b]) => (a < b ? -1 : 1));
    return `{${entries.map(([key, item]) => `${JSON.stringify(key)}:${stable(item)}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}
