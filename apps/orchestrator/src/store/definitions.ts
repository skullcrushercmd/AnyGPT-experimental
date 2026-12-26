import { script, type Kv } from '../kv/client.ts';
import { AppError, conflict, invalid, notFound } from '../errors.ts';
import { sha256 } from '../ids.ts';
import { DEFINITIONS, type Agent, type DefinitionKind, type DefinitionOf, type Ability, type Api, type McpServer, type Monitor, type Skill, type Workflow } from '../definitions/schema.ts';
import { agentsOf, toGraph } from '../definitions/patterns.ts';
import { notThere, teamCycle, validateWorkflow, type Known, type Problem } from '../definitions/validate.ts';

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
  apis: Record<string, Api>;
  abilities: Record<string, Ability>;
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
        if (member !== agent.name && !known.agents.has(member)) problems.push({ at: `team.${index}`, message: notThere('agent', member, known.agents.keys()) });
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
    if (kind === 'ability') {
      const known = await this.known(drafts);
      const problems: Problem[] = [];
      (parsed.data as Ability).providers.forEach(({ tool }, index) => {
        if (tool.startsWith('ability:') || tool.endsWith('*')) problems.push({ at: `providers.${index}`, message: 'Name one tool that is not an ability itself' });
        else if (!known.hasTool(tool)) problems.push({ at: `providers.${index}`, message: `There is no tool "${tool}"` });
      });
      return problems;
    }
    if (kind === 'monitor') {
      const monitor = parsed.data as Monitor;
      const known = await this.known(drafts);
      const problems: Problem[] = [];
      const { workflow, agent } = monitor.respond;
      if (workflow && !known.workflows.has(workflow)) problems.push({ at: 'respond.workflow', message: notThere('workflow', workflow, known.workflows.keys()) });
      if (agent && !known.agents.has(agent)) problems.push({ at: 'respond.agent', message: notThere('agent', agent, known.agents.keys()) });
      if (monitor.source.type === 'tool' && !known.hasTool(monitor.source.tool)) {
        problems.push({ at: 'source.tool', message: `There is no tool "${monitor.source.tool}"` });
      }
      return problems;
    }
    return [];
  }

  private async known(drafts: Draft[]): Promise<Known & { skills: Set<string> }> {
    const [agents, workflows, apis, abilities, mcp, skills] = await Promise.all([
      this.list('agent'),
      this.list('workflow'),
      this.list('api'),
      this.list('ability'),
      this.list('mcp-server'),
      this.list('skill'),
    ]);
    const builtin = this.builtinTools();
    const merged = <K extends DefinitionKind>(kind: K, saved: Stored<K>[]) =>
      new Map<string, DefinitionOf<K>>([
        ...saved.map((item) => [item.name, item.spec] as const),
        ...drafts.filter((draft) => draft.kind === kind).map((draft) => [(draft.spec as { name: string }).name, draft.spec as DefinitionOf<K>] as const),
      ]);
    const apiMap = merged('api', apis);
    const abilityMap = merged('ability', abilities);
    const mcpMap = merged('mcp-server', mcp);
    const workflowMap = merged('workflow', workflows);
    return {
      agents: merged('agent', agents),
      workflows: workflowMap,
      skills: new Set(merged('skill', skills).keys()),
      hasTool(name) {
        const { source, owner, item } = parseToolName(name);
        if (source === 'api') return item === '*' ? apiMap.has(owner) : Boolean(item && apiMap.get(owner)?.operations[item]);
        if (source === 'ability') return abilityMap.has(owner);
        if (source === 'workflow') return workflowMap.has(owner);
        if (source === 'mcp') return Boolean(item) && mcpMap.has(owner);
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

  /** What would break if this went away. */
  private async usedBy(kind: DefinitionKind, name: string): Promise<string[]> {
    if (kind === 'monitor') return [];
    const isIt = (tool: string) => {
      const parsed = parseToolName(tool);
      return parsed.owner === name && parsed.source === (kind === 'mcp-server' ? 'mcp' : kind);
    };
    const users: string[] = [];
    for (const { spec } of await this.list('monitor')) {
      const responds = (kind === 'workflow' && spec.respond.workflow === name) || (kind === 'agent' && spec.respond.agent === name);
      if (responds || (spec.source.type === 'tool' && isIt(spec.source.tool))) users.push(`monitor ${spec.name}`);
    }
    for (const { spec } of await this.list('ability')) if (spec.providers.some((provider) => isIt(provider.tool))) users.push(`ability ${spec.name}`);
    for (const { spec } of await this.list('agent')) {
      if (spec.name === name && kind === 'agent') continue;
      const uses =
        spec.tools.some(isIt) || (kind === 'agent' && spec.team.includes(name)) || (kind === 'skill' && Array.isArray(spec.skills) && spec.skills.includes(name));
      if (uses) users.push(`agent ${spec.name}`);
    }
    for (const { spec } of await this.list('workflow')) {
      if (spec.name === name && kind === 'workflow') continue;
      const uses = Object.values(toGraph(spec.pattern).nodes).some(
        (node) =>
          (kind === 'agent' && agentsOf(node).includes(name)) ||
          (kind === 'workflow' && node.type === 'workflow' && node.workflow === name) ||
          (node.type === 'tool' && isIt(node.tool)),
      );
      if (uses) users.push(`workflow ${spec.name}`);
    }
    return users;
  }

  /** Freezes a workflow (or one agent on its own) with everything it can reach. */
  async bundle(target: { workflow: string } | { agent: string }, tools: string[] = []): Promise<{ hash: string; bundle: Bundle; version: number | null }> {
    const [agents, workflows, apis, abilities, mcp, skills] = await Promise.all([
      this.list('agent'),
      this.list('workflow'),
      this.list('api'),
      this.list('ability'),
      this.list('mcp-server'),
      this.list('skill'),
    ]);
    const byName = <T extends { name: string }>(items: T[]) => new Map(items.map((item) => [item.name, item]));
    const all = { agents: byName(agents), workflows: byName(workflows), apis: byName(apis), abilities: byName(abilities), mcp: byName(mcp) };
    const need = <T>(found: T | undefined, what: string): T => {
      if (!found) throw invalid(`There is no ${what}`);
      return found;
    };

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

    const bundle: Bundle = { workflow: root, agents: {}, workflows: {}, apis: {}, abilities: {}, mcpServers: {}, skills: {} };
    const addTool = (tool: string) => {
      const { source, owner } = parseToolName(tool);
      if (source === 'api') bundle.apis[owner] = need(all.apis.get(owner), `API "${owner}"`).spec;
      else if (source === 'mcp') bundle.mcpServers[owner] = need(all.mcp.get(owner), `MCP server "${owner}"`).spec;
      else if (source === 'workflow') addInner(owner);
      else if (source === 'ability' && !bundle.abilities[owner]) {
        bundle.abilities[owner] = need(all.abilities.get(owner), `ability "${owner}"`).spec;
        bundle.abilities[owner].providers.forEach((provider) => addTool(provider.tool));
      }
    };
    const addAgent = (name: string) => {
      if (bundle.agents[name]) return;
      bundle.agents[name] = need(all.agents.get(name), `agent "${name}"`).spec;
      bundle.agents[name].tools.forEach(addTool);
      bundle.agents[name].team.forEach(addAgent);
    };
    const addInner = (name: string) => {
      if (bundle.workflows[name]) return;
      bundle.workflows[name] = need(all.workflows.get(name), `workflow "${name}"`).spec;
      addWorkflow(bundle.workflows[name]);
    };
    const addWorkflow = (workflow: Workflow) => {
      for (const node of Object.values(toGraph(workflow.pattern).nodes)) {
        agentsOf(node).forEach(addAgent);
        if (node.type === 'tool') addTool(node.tool);
        if (node.type === 'workflow') addInner(node.workflow);
      }
    };
    addWorkflow(root);
    tools.forEach(addTool);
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

/** Splits `api:weather/forecast` into its parts. Built-in tools have no colon. */
export function parseToolName(name: string): { source: 'builtin' | 'api' | 'ability' | 'mcp' | 'workflow'; owner: string; item: string } {
  const match = /^(api|ability|mcp|workflow):([^/]+)(?:\/(.+))?$/.exec(name);
  if (!match) return { source: 'builtin', owner: '', item: name };
  return { source: match[1] as 'api', owner: match[2]!, item: match[3] ?? '' };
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
