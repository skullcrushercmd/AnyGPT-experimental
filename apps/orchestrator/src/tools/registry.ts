import type { Ability, Api, Workflow } from '../definitions/schema.ts';
import { renderValue } from '../definitions/template.ts';
import type { Frame, RunContext } from '../engine/context.ts';
import type { StepOutput } from '../engine/plan.ts';
import type { Tool, ToolOutput } from '../engine/tool.ts';
import { callTool } from '../engine/toolcall.ts';
import { AppError, invalid } from '../errors.ts';
import { goesOn, isDestructive, isRead, isRepeatable, policyOf, resourceOf, type ApiCaller } from '../pool/api.ts';
import type { Pool } from '../pool/pool.ts';
import { parseToolName } from '../store/definitions.ts';
import { tokenize } from '../store/memory.ts';
import type { McpHub } from './mcp.ts';

export interface ToolSource {
  /** Turns names such as `web.*` or `api:weather/forecast` into tools. */
  resolve(ctx: RunContext, names: string[]): Promise<Tool[]>;
}

export interface RegistryOptions {
  builtins: Tool[];
  apis: ApiCaller;
  pool: Pool;
  mcp: McpHub;
  runWorkflow(ctx: RunContext, input: { name: string; input: unknown; outside: boolean; frame: Frame }): Promise<StepOutput>;
}

/** With more operations than this, an agent gets a way to look them up instead of all of them at once. */
const MANY = 30;

export class Registry implements ToolSource {
  private readonly options: RegistryOptions;
  private readonly builtins: Map<string, Tool>;

  constructor(options: RegistryOptions) {
    this.options = options;
    this.builtins = new Map(options.builtins.map((tool) => [tool.name, tool]));
  }

  names(): string[] {
    return [...this.builtins.values()].filter((tool) => !tool.hidden).map((tool) => tool.name);
  }

  describe(): Array<{ name: string; description: string; reads: boolean; destructive: boolean }> {
    return [...this.builtins.values()].filter((tool) => !tool.hidden).map(({ name, description, reads = false, destructive = false }) => ({ name, description, reads, destructive }));
  }

  async resolve(ctx: RunContext, names: string[]): Promise<Tool[]> {
    const found = await Promise.all(names.map((name) => this.one(ctx, name)));
    return [...new Map(found.flat().map((tool) => [tool.name, tool])).values()];
  }

  private async one(ctx: RunContext, name: string): Promise<Tool[]> {
    const { source, owner, item } = parseToolName(name);
    switch (source) {
      case 'builtin': {
        if (name.endsWith('.*')) return [...this.builtins.values()].filter((tool) => !tool.hidden && tool.name.startsWith(name.slice(0, -1)));
        const tool = this.builtins.get(name);
        if (!tool) throw invalid(`There is no tool "${name}"`);
        return [tool];
      }
      case 'api': {
        const api = need(ctx.bundle.apis[owner], name);
        const operations = Object.keys(api.operations);
        if (item !== '*') return [this.operation(api, item)];
        return operations.length > MANY ? this.catalogue(api, name) : operations.map((id) => this.operation(api, id));
      }
      case 'ability':
        return [this.ability(need(ctx.bundle.abilities[owner], name))];
      case 'mcp':
        return this.options.mcp.tools(need(ctx.bundle.mcpServers[owner], name), item, ctx.signal);
      case 'workflow':
        return [this.workflow(need(ctx.bundle.workflows[owner], name))];
    }
  }

  private operation(api: Api, id: string): Tool {
    const operation = api.operations[id];
    if (!operation) throw invalid(`The API "${api.name}" has no operation "${id}"`);
    const { apis } = this.options;
    return {
      name: `api:${api.name}/${id}`,
      description: operation.description,
      parameters: operation.parameters,
      destructive: isDestructive(operation),
      reads: isRead(operation),
      repeatable: isRepeatable(operation),
      outside: !api.trusted,
      usesKey: /\{\{\s*secrets\./.test(JSON.stringify([api.headers, api.query, operation.path])),
      timeoutMs: api.timeoutMs * 3 + 600_000,
      run: async (args, { ctx, signal }): Promise<ToolOutput> => {
        try {
          const result = await apis.call(api, id, args, { owner: ctx.run.id, priority: ctx.run.priority, signal });
          ctx.services.telemetry.poolWait.record(result.waitedMs / 1000, { resource: resourceOf(api) });
          const costUsd = result.from === 'call' ? (operation.costUsd ?? api.costUsd) : 0;
          if (costUsd) ctx.services.telemetry.cost.add(costUsd, { api: api.name });
          const more = result.ok && isRead(operation) && goesOn(result.data);
          return {
            // First, because a long answer is cut at its end.
            text: `${result.ok ? '' : `HTTP ${result.status}\n`}${more ? `[${more}]\n` : ''}${result.text || '(empty answer)'}${result.truncated ? '\n[The answer was cut]' : ''}`,
            data: result.data ?? result.text,
            failed: !result.ok,
            maybeDone: result.status >= 500,
            costUsd,
          };
        } catch (error) {
          if (error instanceof AppError && !signal.aborted) return { text: error.message, failed: true, outside: false, maybeDone: error.code === 'timeout' || (error.code === 'unreachable' && !/ECONNREFUSED|ENOTFOUND|EAI_AGAIN/.test(error.message)) };
          throw error;
        }
      },
    };
  }

  /** Two tools that stand for a big API: one to find an operation, one to use it. */
  private catalogue(api: Api, granted: string): Tool[] {
    const all = Object.entries(api.operations);
    return [
      {
        name: `api:${api.name}/find`,
        description: `Find an operation of "${api.name}", which has ${all.length}. ${api.description}`,
        parameters: { type: 'object', properties: { what: { type: 'string', description: 'What you want to do' } }, required: ['what'], additionalProperties: false },
        reads: true,
        run: async (args) => {
          const words = new Set(tokenize(String(args.what)));
          const hits = all
            .map(([id, operation]) => ({ id, operation, score: tokenize(`${id} ${operation.path} ${operation.description}`).filter((word) => words.has(word)).length }))
            .filter(({ score }) => score > 0)
            .sort((a, b) => b.score - a.score)
            .slice(0, 8);
          return { text: hits.map(({ id, operation }) => `${id} (${operation.method} ${operation.path}): ${operation.description}\nArguments: ${JSON.stringify(operation.parameters)}`).join('\n\n') || `Nothing fits. All operations: ${all.map(([id]) => id).join(', ')}` };
        },
      },
      {
        name: `api:${api.name}/use`,
        description: `Use an operation of "${api.name}" that you found.`,
        parameters: { type: 'object', properties: { operation: { type: 'string' }, args: { type: 'object', additionalProperties: true } }, required: ['operation'], additionalProperties: false },
        composite: true,
        run: async (args, call) => {
          const id = String(args.operation);
          if (!api.operations[id]) return { text: `There is no operation "${id}". Look for one first.`, failed: true, outside: false };
          // The real tool goes through every rule and protection itself.
          return callTool(call.ctx, { tool: this.operation(api, id), args: args.args ?? {}, frame: { ...call.frame, path: `${call.frame.path}/use` }, agent: call.agent, goal: '', outside: call.outside, granted: [granted] });
        },
      },
    ];
  }

  /** One thing that several tools can do. Takes the best one that is free, and the next one when it fails. */
  private ability(ability: Ability): Tool {
    return {
      name: `ability:${ability.name}`,
      description: ability.description,
      parameters: ability.parameters,
      composite: true,
      reads: false,
      run: async (args, call) => {
        const { ctx } = call;
        const order = await ctx.once(`${call.frame.path}/order`, () => this.rank(ctx, ability));
        const failures: string[] = [];
        for (const index of order) {
          const provider = ability.providers[index]!;
          const [tool] = await this.one(ctx, provider.tool);
          if (!tool) continue;
          const own = provider.args ? (renderValue(provider.args, { args }) as Record<string, unknown>) : args;
          const result = await callTool(ctx, { tool, args: own, frame: { ...call.frame, path: `${call.frame.path}/${index}` }, agent: call.agent, goal: '', outside: call.outside, granted: [provider.tool] });
          if (!result.failed) return { text: result.text, data: result.data, outside: result.outside };
          failures.push(`${provider.tool}: ${result.text.slice(0, 500)}`);
          if (result.maybeDone && !tool.reads && !tool.repeatable) {
            return { text: `${provider.tool} may or may not have done it, so no other one was tried. ${result.text}`, failed: true, outside: result.outside };
          }
        }
        return { text: `None of them could do it.\n${failures.join('\n')}`, failed: true };
      },
    };
  }

  private async rank(ctx: RunContext, ability: Ability): Promise<number[]> {
    const scored = await Promise.all(
      ability.providers.map(async (provider, index) => {
        const { source, owner, item } = parseToolName(provider.tool);
        const api = source === 'api' ? ctx.bundle.apis[owner] : undefined;
        const server = source === 'mcp' ? ctx.bundle.mcpServers[owner] : undefined;
        if (!api && !server) return { index, state: 0, prefer: provider.prefer, cost: 0, latency: 0 };
        const resource = api ? resourceOf(api) : `mcp:${owner}`;
        const policy = api ? policyOf(api) : { limits: server!.limits, share: server!.share, breaker: server!.breaker };
        const [state, room] = await Promise.all([this.options.pool.state(resource, policy), this.options.pool.room(resource, policy)]);
        return {
          index,
          state: state.health === 'resting' ? 3 : room <= 0 ? 2 : state.health === 'shaky' ? 1 : 0,
          prefer: provider.prefer,
          cost: api?.operations[item]?.costUsd ?? api?.costUsd ?? 0,
          latency: state.latencyMs ?? 0,
        };
      }),
    );
    return scored.sort((a, b) => a.state - b.state || b.prefer - a.prefer || a.cost - b.cost || a.latency - b.latency || a.index - b.index).map(({ index }) => index);
  }

  private workflow(workflow: Workflow): Tool {
    return {
      name: `workflow:${workflow.name}`,
      description: `Run the workflow "${workflow.name}" and wait for its result. ${workflow.description}`.trim(),
      parameters: { type: 'object', properties: { input: { description: 'What it should work on: text, or an object if it expects one', type: ['string', 'object'], additionalProperties: true } }, required: ['input'], additionalProperties: false },
      composite: true,
      run: async (args, call) => this.options.runWorkflow(call.ctx, { name: workflow.name, input: args.input, outside: call.outside, frame: call.frame }),
    };
  }
}

function need<T>(value: T | undefined, name: string): T {
  if (!value) throw invalid(`There is no tool "${name}"`);
  return value;
}
