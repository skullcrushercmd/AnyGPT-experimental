import type { Database, Queryable } from '../db/pool.ts';
import { AppError, conflict, invalid, notFound } from '../errors.ts';
import { sha256 } from '../ids.ts';
import { DEFINITIONS, type Agent, type DefinitionKind, type DefinitionOf, type HttpTool, type McpServer, type Workflow } from '../definitions/schema.ts';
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
}

interface Row {
  kind: DefinitionKind;
  name: string;
  version: number;
  updated_at: Date;
  spec: unknown;
}

const HEADS = `select h.kind, h.name, h.version, h.updated_at, d.spec from definition_heads h
  join definitions d using (kind, name, version) where h.deleted_at is null`;

export class DefinitionStore {
  private readonly db: Database;
  private readonly builtinTools: () => string[];

  constructor(db: Database, builtinTools: () => string[]) {
    this.db = db;
    this.builtinTools = builtinTools;
  }

  private read<K extends DefinitionKind>(kind: K, row: Row): Stored<K> {
    return { name: row.name, version: row.version, updatedAt: row.updated_at, spec: DEFINITIONS[kind].parse(row.spec) as DefinitionOf<K> };
  }

  async list<K extends DefinitionKind>(kind: K, db: Queryable = this.db): Promise<Stored<K>[]> {
    const { rows } = await db.query<Row>(`${HEADS} and h.kind = $1 order by h.name`, [kind]);
    return rows.map((row) => this.read(kind, row));
  }

  async get<K extends DefinitionKind>(kind: K, name: string): Promise<Stored<K>> {
    const { rows } = await this.db.query<Row>(`${HEADS} and h.kind = $1 and h.name = $2`, [kind, name]);
    if (!rows[0]) throw notFound(`The ${kind} "${name}"`);
    return this.read(kind, rows[0]);
  }

  async versions(kind: DefinitionKind, name: string) {
    const { rows } = await this.db.query<{ version: number; spec: unknown; created_by: string; created_at: Date }>(
      'select version, spec, created_by, created_at from definitions where kind = $1 and name = $2 order by version desc limit 200',
      [kind, name],
    );
    if (!rows.length) throw notFound(`The ${kind} "${name}"`);
    return rows.map((row) => ({ version: row.version, spec: row.spec, createdBy: row.created_by, createdAt: row.created_at }));
  }

  /** Checks a definition against everything already saved. */
  async check(kind: DefinitionKind, spec: unknown, db: Queryable = this.db): Promise<Problem[]> {
    const parsed = DEFINITIONS[kind].safeParse(spec);
    if (!parsed.success) return parsed.error.issues.map((issue) => ({ at: issue.path.join('.') || kind, message: issue.message }));
    if (kind === 'workflow') return validateWorkflow(parsed.data as Workflow, await this.known(db, parsed.data as Workflow));
    if (kind === 'agent') {
      const agent = parsed.data as Agent;
      const known = await this.known(db);
      const problems: Problem[] = [];
      agent.tools.forEach((tool, index) => {
        if (!known.hasTool(tool)) problems.push({ at: `tools.${index}`, message: `There is no tool "${tool}"` });
      });
      agent.team.forEach((member, index) => {
        if (member !== agent.name && !known.agents.has(member)) problems.push({ at: `team.${index}`, message: `There is no agent "${member}"` });
      });
      const cycle = teamCycle(agent.name, (name) => (name === agent.name ? agent.team : (known.agents.get(name)?.team ?? [])));
      if (cycle) problems.push({ at: 'team', message: `Teams hand work in a circle: ${cycle.join(' > ')}` });
      return problems;
    }
    return [];
  }

  private async known(db: Queryable, draft?: Workflow): Promise<Known> {
    const [agents, workflows, http, mcp] = [
      await this.list('agent', db),
      await this.list('workflow', db),
      await this.list('http-tool', db),
      await this.list('mcp-server', db),
    ];
    const builtin = new Set(this.builtinTools());
    const httpNames = new Set(http.map((tool) => tool.name));
    const mcpNames = new Set(mcp.map((server) => server.name));
    const workflowMap = new Map(workflows.map((item) => [item.name, item.spec]));
    if (draft) workflowMap.set(draft.name, draft);
    return {
      agents: new Map(agents.map((item) => [item.name, item.spec])),
      workflows: workflowMap,
      hasTool(name) {
        if (name.startsWith('http:')) return httpNames.has(name.slice(5));
        if (name.startsWith('mcp:')) return /^mcp:[^/]+\/.+$/.test(name) && mcpNames.has(name.slice(4).split('/')[0]!);
        return builtin.has(name) || [...builtin].some((tool) => name.endsWith('.*') && tool.startsWith(name.slice(0, -1)));
      },
    };
  }

  /** Saves a new version. Saving the same content again keeps the current one. */
  async save<K extends DefinitionKind>(kind: K, spec: unknown, actor: string, expectedVersion?: number): Promise<Stored<K>> {
    return this.db.tx((client) => this.saveIn(client, kind, spec, actor, expectedVersion));
  }

  /** Saves several definitions together, in an order where each finds what it refers to. */
  async saveAll(items: Array<{ kind: DefinitionKind; spec: unknown }>, actor: string): Promise<Array<{ kind: DefinitionKind; name: string; version: number }>> {
    const rank: Record<DefinitionKind, number> = { 'http-tool': 0, 'mcp-server': 1, agent: 2, workflow: 3 };
    return this.db.tx(async (client) => {
      let waiting = [...items].sort((a, b) => rank[a.kind] - rank[b.kind]);
      const saved: Array<{ kind: DefinitionKind; name: string; version: number }> = [];
      while (waiting.length) {
        const later: typeof waiting = [];
        let failure: unknown;
        for (const item of waiting) {
          const problems = await this.check(item.kind, item.spec, client);
          if (problems.length) {
            failure = this.problemError(item.kind, item.spec, problems);
            later.push(item);
            continue;
          }
          const stored = await this.saveIn(client, item.kind, item.spec, actor);
          saved.push({ kind: item.kind, name: stored.name, version: stored.version });
        }
        if (later.length === waiting.length) throw failure;
        waiting = later;
      }
      return saved;
    });
  }

  private problemError(kind: string, spec: unknown, problems: Problem[]): AppError {
    const name = (spec as { name?: string } | null)?.name ?? '?';
    return invalid(`The ${kind} "${name}" is not valid: ${problems.map((problem) => `${problem.at}: ${problem.message}`).join('; ')}`, problems);
  }

  private async saveIn<K extends DefinitionKind>(client: Queryable, kind: K, spec: unknown, actor: string, expectedVersion?: number): Promise<Stored<K>> {
    const problems = await this.check(kind, spec, client);
    if (problems.length) throw this.problemError(kind, spec, problems);
    const parsed = DEFINITIONS[kind].parse(spec) as DefinitionOf<K>;
    await client.query('select pg_advisory_xact_lock(hashtext($1))', [`${kind}/${parsed.name}`]);
    const { rows } = await client.query<Row & { deleted_at: Date | null; last: number }>(
      `select h.version, h.updated_at, h.deleted_at, d.spec,
        (select max(version) from definitions x where x.kind = h.kind and x.name = h.name) as last
       from definition_heads h join definitions d using (kind, name, version) where h.kind = $1 and h.name = $2`,
      [kind, parsed.name],
    );
    const head = rows[0];
    if (expectedVersion !== undefined && head && !head.deleted_at && head.version !== expectedVersion) {
      throw conflict(`"${parsed.name}" was changed by someone else. It is now at version ${head.version}`);
    }
    if (head && !head.deleted_at && stable(head.spec) === stable(parsed)) {
      return { name: parsed.name, version: head.version, updatedAt: head.updated_at, spec: parsed };
    }
    const version = (head?.last ?? 0) + 1;
    await client.query('insert into definitions (kind, name, version, spec, created_by) values ($1, $2, $3, $4, $5)', [
      kind,
      parsed.name,
      version,
      JSON.stringify(parsed),
      actor,
    ]);
    const saved = await client.query<{ updated_at: Date }>(
      `insert into definition_heads (kind, name, version) values ($1, $2, $3)
       on conflict (kind, name) do update set version = excluded.version, deleted_at = null, updated_at = now() returning updated_at`,
      [kind, parsed.name, version],
    );
    return { name: parsed.name, version, updatedAt: saved.rows[0]!.updated_at, spec: parsed };
  }

  async remove(kind: DefinitionKind, name: string): Promise<void> {
    const users = await this.usedBy(kind, name);
    if (users.length) throw conflict(`"${name}" is still used by ${users.join(', ')}`);
    const { rowCount } = await this.db.query(
      'update definition_heads set deleted_at = now(), updated_at = now() where kind = $1 and name = $2 and deleted_at is null',
      [kind, name],
    );
    if (!rowCount) throw notFound(`The ${kind} "${name}"`);
  }

  private async usedBy(kind: DefinitionKind, name: string): Promise<string[]> {
    const users: string[] = [];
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
    const [agents, workflows, http, mcp] = await Promise.all([this.list('agent'), this.list('workflow'), this.list('http-tool'), this.list('mcp-server')]);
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

    const bundle: Bundle = { workflow: root, agents: {}, workflows: {}, httpTools: {}, mcpServers: {} };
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
    return { hash: sha256(stable(bundle)), bundle, version };
  }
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
