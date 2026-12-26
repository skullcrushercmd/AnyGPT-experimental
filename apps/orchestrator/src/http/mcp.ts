import { Hono } from 'hono';
import { z } from 'zod';
import { GUIDE } from '../app/guide.ts';
import { DEFINITIONS, type DefinitionKind } from '../definitions/schema.ts';
import { AppError, errorMessage, invalid } from '../errors.ts';
import type { Platform } from '../platform.ts';
import { truncate } from '../redact.ts';
import { isFinished, type Run } from '../store/runs.ts';
import type { Role } from '../store/records.ts';
import type { Caller, Env } from './router.ts';

const KINDS = Object.keys(DEFINITIONS) as [DefinitionKind, ...DefinitionKind[]];
const VERSIONS = ['2025-11-25', '2025-06-18', '2025-03-26'];
/** Most editors give up on a tool after a minute. */
const PATIENCE_MS = 50_000;
const RANK: Record<Role, number> = { viewer: 0, operator: 1, admin: 2 };

interface EditorTool<T = unknown> {
  name: string;
  title: string;
  description: string;
  role: Role;
  reads: boolean;
  input: z.ZodType<T>;
  run: (input: T, caller: Caller) => Promise<unknown>;
}
const define = <T>(tool: EditorTool<T>): EditorTool => tool as unknown as EditorTool;

/** Lets a code editor or any other MCP client build, run and follow workflows. */
export function editorApi(platform: Platform, options: { version: string }): Hono<Env> {
  const { store, runs, builder } = platform;

  const show = async (run: Run) => ({
    run: run.id,
    workflow: run.workflow,
    status: run.status,
    ...(run.output ? { result: run.output.data ?? truncate(run.output.text, 60_000) } : {}),
    ...(run.error ? { error: run.error } : {}),
    ...(run.status === 'waiting' ? { questions: (await store.questions.openFor(run.id)).map(({ id, title, details, options: choices }) => ({ id, title, details, choices })) } : {}),
    ...(isFinished(run.status) || run.status === 'waiting' ? {} : { next: 'It is still working. Call get_run to wait for it.' }),
    costUsd: run.costUsd,
  });

  const tools = [
    define({
      name: 'read_guide',
      title: 'How definitions look',
      description: 'How agents, workflows, APIs and monitors are written down. Read it before save_definitions.',
      role: 'viewer',
      reads: true,
      input: z.object({}).strict(),
      run: async () => GUIDE,
    }),
    define({
      name: 'list_definitions',
      title: 'What is there',
      description: 'Lists agents, workflows, APIs, abilities, MCP servers, skills or monitors. With a name it gives the whole definition.',
      role: 'viewer',
      reads: true,
      input: z.object({ kind: z.enum(KINDS).default('workflow'), name: z.string().optional() }).strict(),
      run: async ({ kind, name }) =>
        name ? (await store.definitions.get(kind, name)).spec : (await store.definitions.list(kind)).map((each) => ({ name: each.name, version: each.version, description: (each.spec as { description?: string }).description ?? '' })),
    }),
    define({
      name: 'save_definitions',
      title: 'Save definitions',
      description: 'Checks and saves agents, workflows, APIs, monitors and so on. They may refer to each other.',
      role: 'admin',
      reads: false,
      input: z.object({ items: z.array(z.object({ kind: z.enum(KINDS), spec: z.record(z.string(), z.unknown()) }).strict()).min(1).max(100) }).strict(),
      run: async ({ items }, caller) => {
        const saved = await store.definitions.saveAll(items, caller.name);
        await store.audit.add(caller.name, 'save', saved.map(({ kind, name }) => `${kind} ${name}`).join(', ').slice(0, 500));
        return saved;
      },
    }),
    define({
      name: 'build_workflow',
      title: 'Build from plain words',
      description: 'Describe what you want in plain words, and an agent builds the workflow with everything it needs. It is saved when it is done, unless save is false.',
      role: 'admin',
      reads: false,
      input: z.object({ wish: z.string().min(1).max(20_000), save: z.boolean().default(true) }).strict(),
      run: async ({ wish, save }, caller) => {
        const started = await builder.start(wish, { save, by: caller.name });
        const run = await runs.wait(started.id, { timeoutMs: PATIENCE_MS });
        const found = await builder.plan(run.id);
        return { ...(await show(run)), ...(found ? { summary: found.plan.summary, items: found.plan.items, schedules: found.plan.schedules, needs: found.plan.needs } : {}) };
      },
    }),
    define({
      name: 'run_workflow',
      title: 'Run a workflow',
      description: 'Starts a workflow, or one agent, and waits a while for the result. If it takes longer, follow it with get_run.',
      role: 'operator',
      reads: false,
      input: z.object({ workflow: z.string().optional(), agent: z.string().optional(), input: z.unknown() }).strict(),
      run: async ({ workflow, agent, input }, caller) => {
        const { run } = await runs.start({ workflow, agent, input: input ?? '', trigger: 'editor', priority: 2, by: caller.name });
        return show(await runs.wait(run.id, { timeoutMs: PATIENCE_MS }));
      },
    }),
    define({
      name: 'get_run',
      title: 'Look at a run',
      description: 'The state and result of a run. Waits up to 50 seconds for it to end. With details it also gives what happened and every tool call.',
      role: 'viewer',
      reads: true,
      input: z.object({ run: z.string(), details: z.boolean().default(false) }).strict(),
      run: async ({ run: id, details }) => {
        const run = await runs.wait(id, { timeoutMs: PATIENCE_MS });
        if (!details) return show(run);
        const [events, calls] = await Promise.all([store.runs.events(id), store.tools.list(id)]);
        return {
          ...(await show(run)),
          events: events.slice(-200).map(({ at, type, node, data }) => ({ at: new Date(at).toISOString(), type, node, data: truncate(JSON.stringify(data), 1_000) })),
          calls: calls.slice(-100).map(({ tool, status, args, result, error }) => ({ tool, status, args: truncate(JSON.stringify(args), 1_000), result: truncate(error ?? result ?? '', 1_000) })),
        };
      },
    }),
    define({
      name: 'list_runs',
      title: 'Recent runs',
      description: 'The newest runs, all or of one workflow.',
      role: 'viewer',
      reads: true,
      input: z.object({ workflow: z.string().optional(), limit: z.number().int().min(1).max(100).default(20) }).strict(),
      run: async ({ workflow, limit }) => (await store.runs.list({ workflow, limit })).map(({ id, workflow: name, status, trigger, error, costUsd, createdAt }) => ({ run: id, workflow: name, status, trigger, error: error?.message, costUsd, startedAt: new Date(createdAt).toISOString() })),
    }),
    define({
      name: 'answer_question',
      title: 'Answer a question',
      description: 'Answers a question a run is waiting for. The choice "decide" lets the model settle it.',
      role: 'operator',
      reads: false,
      input: z.object({ question: z.string(), choice: z.string(), note: z.string().optional() }).strict(),
      run: async ({ question, choice, note }, caller) => {
        const answered = await runs.answer(question, { choice, note, by: caller.name });
        return show(await runs.wait(answered.runId, { timeoutMs: PATIENCE_MS }));
      },
    }),
    define({
      name: 'cancel_run',
      title: 'Cancel a run',
      description: 'Stops a run for good.',
      role: 'operator',
      reads: false,
      input: z.object({ run: z.string() }).strict(),
      run: async ({ run }) => show(await runs.cancel(run)),
    }),
  ];

  const handle = async (message: Message, caller: Caller): Promise<object | undefined> => {
    // Notifications and answers want no reply.
    if (message.id === undefined || message.id === null || !message.method) return undefined;
    const reply = (result: unknown) => ({ jsonrpc: '2.0', id: message.id, result });
    const refuse = (code: number, text: string) => ({ jsonrpc: '2.0', id: message.id, error: { code, message: text } });
    switch (message.method) {
      case 'initialize': {
        const asked = String(message.params?.protocolVersion ?? '');
        return reply({
          protocolVersion: VERSIONS.includes(asked) ? asked : VERSIONS[0],
          capabilities: { tools: {} },
          serverInfo: { name: 'anygpt-orchestrator', title: 'AnyGPT Orchestrator', version: options.version },
          instructions: 'Build and run agent workflows. Use build_workflow to get one from plain words, or read_guide and save_definitions to write it yourself. Then use run_workflow.',
        });
      }
      case 'ping':
        return reply({});
      case 'tools/list':
        return reply({
          tools: tools
            .filter((tool) => RANK[caller.role] >= RANK[tool.role])
            .map((tool) => ({ name: tool.name, title: tool.title, description: tool.description, inputSchema: inputSchema(tool.input), annotations: { readOnlyHint: tool.reads, destructiveHint: tool.name === 'cancel_run', openWorldHint: false } })),
        });
      case 'tools/call': {
        const tool = tools.find((each) => each.name === message.params?.name);
        if (!tool || RANK[caller.role] < RANK[tool.role]) return refuse(-32602, `There is no tool "${String(message.params?.name)}" for you`);
        try {
          const parsed = tool.input.safeParse(message.params?.arguments ?? {});
          if (!parsed.success) throw invalid(parsed.error.issues.map((issue) => `${issue.path.join('.') || 'input'}: ${issue.message}`).join('; '));
          const result = await tool.run(parsed.data, caller);
          return reply({ content: [{ type: 'text', text: typeof result === 'string' ? result : JSON.stringify(result, null, 2) }] });
        } catch (error) {
          if (!(error instanceof AppError)) platform.log('error', 'An editor tool failed', { tool: tool.name, error: errorMessage(error) });
          return reply({ content: [{ type: 'text', text: error instanceof AppError ? error.message : 'Something went wrong inside the platform.' }], isError: true });
        }
      }
      default:
        return refuse(-32601, `"${message.method}" is not supported`);
    }
  };

  const app = new Hono<Env>();
  app.post('/mcp', async (c) => {
    let body: unknown;
    try {
      body = await c.req.json();
    } catch {
      return c.json({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'This is not JSON' } }, 400);
    }
    const caller = c.get('caller');
    if (Array.isArray(body)) {
      const replies = (await Promise.all((body as Message[]).slice(0, 50).map((message) => handle(message, caller)))).filter(Boolean);
      return replies.length ? c.json(replies) : c.body(null, 202);
    }
    const answer = await handle(body as Message, caller);
    return answer ? c.json(answer) : c.body(null, 202);
  });
  // There is nothing to send on its own, and no session to end.
  app.get('/mcp', (c) => c.body(null, 405, { allow: 'POST' }));
  app.delete('/mcp', (c) => c.body(null, 405, { allow: 'POST' }));
  return app;
}

interface Message {
  jsonrpc: '2.0';
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

function inputSchema(schema: z.ZodType): object {
  const { $schema: _dialect, ...rest } = z.toJSONSchema(schema, { io: 'input', unrepresentable: 'any' }) as Record<string, unknown>;
  return rest;
}
