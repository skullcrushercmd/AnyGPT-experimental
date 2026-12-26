import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';
import type { McpServer } from '../definitions/schema.ts';
import { render } from '../definitions/template.ts';
import { AppError, errorMessage } from '../errors.ts';
import { contentHash } from '../store/records.ts';
import type { NetGuard } from '../net/guard.ts';
import { guardedFetch } from '../net/http.ts';
import type { Policy, Pool } from '../pool/pool.ts';
import type { Tool } from '../engine/tool.ts';

interface Connection {
  client: Client;
  usedAt: number;
}
type Listed = Awaited<ReturnType<Client['listTools']>>['tools'];

const IDLE_MS = 5 * 60_000;
const LIST_MS = 60_000;

/** Connections to MCP servers, shared by every run on this worker. */
export class McpHub {
  private readonly pool: Pool;
  private readonly guard: NetGuard;
  private readonly secrets: () => Promise<Record<string, string>>;
  private readonly allowLocal: boolean;
  private readonly open = new Map<string, Promise<Connection>>();
  private readonly lists = new Map<string, { at: number; tools: Listed }>();
  private readonly sweeper: NodeJS.Timeout;

  constructor(options: { pool: Pool; guard: NetGuard; secrets: () => Promise<Record<string, string>>; allowLocal: boolean }) {
    this.pool = options.pool;
    this.guard = options.guard;
    this.secrets = options.secrets;
    this.allowLocal = options.allowLocal;
    this.sweeper = setInterval(() => void this.sweep(Date.now() - IDLE_MS), 60_000).unref();
  }

  private async connect(server: McpServer): Promise<Connection> {
    const id = `${server.name}:${contentHash(server.transport)}`;
    let connection = this.open.get(id);
    if (!connection) {
      connection = this.start(server);
      this.open.set(id, connection);
      connection.then(
        ({ client }) => {
          client.onclose = () => this.open.delete(id);
        },
        () => this.open.delete(id),
      );
    }
    const ready = await connection;
    ready.usedAt = Date.now();
    return ready;
  }

  private async start(server: McpServer): Promise<Connection> {
    const secrets = await this.secrets();
    const fill = (values: Record<string, string>) => Object.fromEntries(Object.entries(values).map(([name, value]) => [name, render(value, { secrets })]));
    const client = new Client({ name: 'anygpt-orchestrator', version: '1.0.0' });
    const { transport } = server;
    if (transport.type === 'stdio') {
      if (!this.allowLocal) throw new AppError('not_allowed', `"${server.name}" runs a command on this machine. Set ORCH_ALLOW_STDIO_MCP=true to allow that`, 403);
      await client.connect(new StdioClientTransport({ command: transport.command, args: transport.args, env: { PATH: process.env.PATH ?? '', HOME: process.env.HOME ?? '', ...fill(transport.env) }, stderr: 'ignore' }), { timeout: 30_000 });
    } else {
      await client.connect(new StreamableHTTPClientTransport(new URL(transport.url), { requestInit: { headers: fill(transport.headers) }, fetch: guardedFetch(this.guard) }), { timeout: 30_000 });
    }
    return { client, usedAt: Date.now() };
  }

  /** The server's tools. The list is kept for a minute. */
  async list(server: McpServer, signal?: AbortSignal): Promise<Listed> {
    const id = `${server.name}:${contentHash(server.transport)}`;
    const known = this.lists.get(id);
    if (known && Date.now() - known.at < LIST_MS) return known.tools;
    try {
      const { client } = await this.connect(server);
      const tools: Listed = [];
      let cursor: string | undefined;
      for (let page = 0; page < 50; page++) {
        const reply = await client.listTools(cursor ? { cursor } : undefined, { signal, timeout: server.timeoutMs });
        tools.push(...reply.tools);
        cursor = reply.nextCursor;
        if (!cursor) break;
      }
      this.lists.set(id, { at: Date.now(), tools });
      return tools;
    } catch (error) {
      if (known) return known.tools;
      throw new AppError('mcp_unreachable', `The MCP server "${server.name}" can't be reached: ${errorMessage(error)}`, 502);
    }
  }

  async tools(server: McpServer, wanted: string, signal?: AbortSignal): Promise<Tool[]> {
    const usesKey = /\{\{\s*secrets\./.test(JSON.stringify(server.transport));
    const policy: Policy = { limits: server.limits, share: server.share, breaker: server.breaker };
    const listed = await this.list(server, signal);
    return listed
      .filter((tool) => wanted === '*' || tool.name === wanted)
      .map((tool): Tool => {
        const hints = tool.annotations ?? {};
        return {
          name: `mcp:${server.name}/${tool.name}`,
          description: tool.description ?? tool.title ?? tool.name,
          parameters: tool.inputSchema as Record<string, unknown>,
          destructive: hints.destructiveHint === true && hints.readOnlyHint !== true,
          reads: hints.readOnlyHint === true,
          repeatable: hints.readOnlyHint === true || hints.idempotentHint === true,
          outside: !server.trusted,
          usesKey,
          timeoutMs: server.timeoutMs + 60_000,
          run: async (args, { ctx, signal: stop }) => {
            const lease = await this.pool.acquire({ resource: `mcp:${server.name}`, policy, owner: ctx.run.id, priority: ctx.run.priority, leaseMs: server.timeoutMs + 10_000, signal: stop });
            const started = Date.now();
            try {
              const { client } = await this.connect(server);
              const reply = await client.callTool({ name: tool.name, arguments: args }, { signal: stop, timeout: server.timeoutMs });
              await lease.release({ result: 'ok', latencyMs: Date.now() - started });
              const text = (reply.content ?? [])
                .map((part) => (part.type === 'text' ? part.text : part.type === 'resource' && 'text' in part.resource ? String(part.resource.text) : `[${part.type}]`))
                .join('\n');
              return { text: text || JSON.stringify(reply.structuredContent ?? null), data: reply.structuredContent, failed: reply.isError === true };
            } catch (error) {
              await lease.release({ result: stop.aborted ? 'neutral' : 'failed', latencyMs: Date.now() - started, error: errorMessage(error) });
              if (stop.aborted) throw error;
              throw new AppError('mcp_error', `${server.name}: ${errorMessage(error)}`, 502);
            }
          },
        };
      });
  }

  private async sweep(before: number): Promise<void> {
    for (const [id, connection] of this.open) {
      const ready = await connection.catch(() => undefined);
      if (ready && ready.usedAt < before) {
        this.open.delete(id);
        await ready.client.close().catch(() => undefined);
      }
    }
  }

  async close(): Promise<void> {
    clearInterval(this.sweeper);
    await this.sweep(Number.POSITIVE_INFINITY);
  }
}
