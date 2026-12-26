import { streamSSE } from 'hono/streaming';
import { z } from 'zod';
import { checkPlan } from '../app/builder.ts';
import { EvalSetSchema } from '../app/evals.ts';
import { GUIDE } from '../app/guide.ts';
import { nextTimes } from '../app/schedules.ts';
import { listBackups, writeBackup } from '../app/backup.ts';
import { DEFINITIONS, GATEWAY_API, LimitsSchema, NameSchema, type DefinitionKind } from '../definitions/schema.ts';
import { toGraph } from '../definitions/patterns.ts';
import { invalid, notFound } from '../errors.ts';
import { http } from '../net/http.ts';
import type { Platform } from '../platform.ts';
import { policyOf, resourceOf } from '../pool/api.ts';
import { fromOpenApi } from '../pool/openapi.ts';
import { redact } from '../redact.ts';
import { isFinished, RUN_STATUSES, type Run, type RunEvent, type RunStatus } from '../store/runs.ts';
import { fillTemplate, TEMPLATES } from '../templates.ts';
import { Api } from './router.ts';

const KINDS = Object.keys(DEFINITIONS) as DefinitionKind[];
const kindOf = (value: string): DefinitionKind => {
  if (!KINDS.includes(value as DefinitionKind)) throw notFound(`The kind "${value}"`);
  return value as DefinitionKind;
};

const RunBody = z
  .object({
    workflow: NameSchema.optional(),
    agent: NameSchema.optional(),
    input: z.unknown(),
    limits: LimitsSchema.optional(),
    priority: z.union([z.literal(0), z.literal(1), z.literal(2)]).optional(),
    metadata: z.record(z.string(), z.unknown()).optional(),
    /** Say so when the input holds text that others wrote. */
    outside: z.boolean().optional(),
    idempotencyKey: z.string().min(1).max(200).optional(),
    /** Wait up to this long for the result. */
    waitMs: z.number().int().min(0).max(600_000).optional(),
  })
  .strict();

const short = (run: Run) => ({
  id: run.id,
  workflow: run.workflow,
  status: run.status,
  trigger: run.trigger,
  triggerRef: run.triggerRef,
  input: typeof run.input === 'string' ? run.input.slice(0, 200) : JSON.stringify(run.input)?.slice(0, 200),
  error: run.error,
  costUsd: run.costUsd,
  modelCalls: run.modelCalls,
  toolCalls: run.toolCalls,
  activeMs: run.activeMs,
  createdAt: run.createdAt,
  startedAt: run.startedAt,
  finishedAt: run.finishedAt,
});

/** The platform's own HTTP API. The web page uses nothing else. */
export function platformApi(platform: Platform, options: { version: string }): Api {
  const api = new Api();
  const { store, runs, pool, settings } = platform;
  const audit = (caller: { name: string }, action: string, target: string, details?: Record<string, unknown>) => store.audit.add(caller.name, action, target, details);

  // ---------------------------------------------------------------- overview

  api.route({
    method: 'get',
    path: '/api/overview',
    role: 'viewer',
    summary: 'How everything is doing',
    handle: async ({ caller }) => {
      const [counts, queue, halt, spent, cap, waiting] = await Promise.all([store.runs.counts(), store.runs.queueState(), store.control.halted(), store.control.spentToday(), platform.spend.cap(), store.questions.pending()]);
      return { version: options.version, caller, runs: counts, queue, halted: halt ?? null, today: { spentUsd: spent, capUsd: cap ?? null }, questions: waiting.length, sandbox: platform.sandboxes.available, care: settings.ORCH_CARE, pricing: platform.pricing.size > 0 };
    },
  });
  api.route({ method: 'get', path: '/api/spending', role: 'viewer', summary: 'What was spent per day, and on what', query: { days: 'How many days, up to 90' }, handle: ({ query }) => store.control.spending(Math.min(90, Math.max(1, Number(query('days') ?? 14)))) });
  api.route({
    method: 'post',
    path: '/api/stop-all',
    role: 'operator',
    summary: 'Stop everything. Runs keep their place and go on after go-on',
    body: z.object({ reason: z.string().max(500).default('') }).strict(),
    handle: async ({ body, caller }) => {
      await audit(caller, 'stop everything', 'platform', body);
      return store.control.stopAll(caller.name, body.reason);
    },
  });
  api.route({
    method: 'post',
    path: '/api/go-on',
    role: 'operator',
    summary: 'Go on after stopping everything',
    handle: async ({ caller }) => {
      await audit(caller, 'go on', 'platform');
      await store.control.goOn();
    },
  });
  api.route({ method: 'get', path: '/api/settings', role: 'viewer', summary: 'Settings that can change while it runs', handle: async () => ({ dailyUsd: (await platform.spend.cap()) ?? null }) });
  api.route({
    method: 'put',
    path: '/api/settings',
    role: 'admin',
    summary: 'Change the daily cap. null takes it away',
    body: z.object({ dailyUsd: z.number().positive().max(1_000_000).nullable() }).strict(),
    handle: async ({ body, caller }) => {
      await audit(caller, 'change settings', 'platform', body);
      const settingsNow = await store.control.change(body);
      platform.spend.forget();
      await store.runs.hurry('paused');
      return settingsNow;
    },
  });
  api.route({ method: 'get', path: '/api/guide', role: 'viewer', summary: 'How definitions look', handle: async () => ({ guide: GUIDE }) });

  // -------------------------------------------------------------------- runs

  api.route({
    method: 'post',
    path: '/api/runs',
    role: 'operator',
    summary: 'Start a workflow, or one agent on its own',
    body: RunBody,
    handle: async ({ body, caller, c }) => {
      const { waitMs, ...input } = body;
      const { run, created } = await runs.start({ ...input, input: input.input ?? '', trigger: 'api', widen: caller.role === 'admin', traceparent: traceparent(c.req.header('traceparent')), by: caller.name });
      return { run: waitMs ? await runs.wait(run.id, { timeoutMs: waitMs, signal: c.req.raw.signal }) : run, created };
    },
  });
  api.route({
    method: 'get',
    path: '/api/runs',
    role: 'viewer',
    summary: 'Runs, newest first',
    query: { status: 'One or more, with commas between them', workflow: 'Only this workflow', trigger: 'For example api, monitor or webhook', before: 'Only runs older than the one with this id', limit: 'Up to 200' },
    handle: async ({ query }) => {
      const status = query('status')?.split(',') as RunStatus[] | undefined;
      if (status?.some((each) => !RUN_STATUSES.includes(each))) throw invalid(`status can be ${RUN_STATUSES.join(', ')}`);
      const list = await store.runs.list({ status, workflow: query('workflow'), trigger: query('trigger'), before: query('before'), limit: Math.min(200, Number(query('limit') ?? 50) || 50) });
      return { runs: list.map(short) };
    },
  });
  api.route({
    method: 'get',
    path: '/api/runs/:id',
    role: 'viewer',
    summary: 'One run with its questions and its steps',
    handle: async ({ param }) => {
      const run = await store.runs.get(param('id'));
      const [bundle, questions, build] = await Promise.all([store.runs.bundle(run.bundleHash), store.questions.forRun(run.id), run.trigger === 'builder' ? platform.builder.plan(run.id) : undefined]);
      const { nodes, edges } = toGraph(bundle.workflow.pattern);
      return { run, questions, graph: { nodes: Object.entries(nodes).map(([id, node]) => ({ id, type: node.type, label: node.label ?? id, agent: 'agent' in node ? node.agent : undefined, tool: 'tool' in node ? node.tool : undefined })), edges }, ...(build ? { build: build.plan } : {}) };
    },
  });
  api.route({ method: 'get', path: '/api/runs/:id/tools', role: 'viewer', summary: 'Every tool call of a run', handle: async ({ param }) => ({ calls: await store.tools.list((await store.runs.get(param('id'))).id) }) });
  api.route({ method: 'get', path: '/api/runs/:id/trace', role: 'viewer', summary: 'The timeline of a run', handle: async ({ param }) => ({ spans: await platform.telemetry.spans((await store.runs.get(param('id'))).id) }) });
  api.route({ method: 'get', path: '/api/runs/:id/steps', role: 'viewer', summary: 'Saved points to branch from', handle: async ({ param }) => ({ steps: await runs.steps(param('id')) }) });
  api.route({
    method: 'get',
    path: '/api/runs/:id/events',
    role: 'viewer',
    summary: 'What happens in a run, live, as server-sent events. With format=json: what happened so far',
    query: { after: 'Only events after this one', format: 'json for a plain list' },
    handle: async ({ param, query, c }) => {
      const run = await store.runs.get(param('id'));
      const after = c.req.header('last-event-id') ?? query('after') ?? '0';
      if (!/^\d+(-\d+)?$/.test(after)) throw invalid('"after" has to be the id of an event');
      if (query('format') === 'json') return { events: await store.runs.events(run.id, after) };
      return streamSSE(c, async (stream) => {
        const waiting: RunEvent[] = [];
        let wake: () => void = () => undefined;
        const stop = await store.runs.follow(run.id, (event) => {
          waiting.push(event);
          wake();
        });
        stream.onAbort(() => wake());
        const over = (event: RunEvent) => /^run\.(succeeded|failed|cancelled)$/.test(event.type);
        const send = (event: RunEvent) => stream.writeSSE({ event: event.type, data: JSON.stringify(event), ...(event.id === '-' ? {} : { id: event.id }) });
        try {
          // First what was missed, then live. An event can turn up in both.
          let last = after;
          let done = false;
          for (;;) {
            const batch = await store.runs.events(run.id, last);
            for (const event of batch) {
              await send(event);
              last = event.id;
              done ||= over(event);
            }
            if (batch.length < 1_000) break;
          }
          const newer = (id: string) => {
            const [a, b] = id.split('-').map(Number);
            const [x, y] = last.split('-').map(Number);
            return a! > x! || (a === x && (b ?? 0) > (y ?? 0));
          };
          if (!done && isFinished((await store.runs.get(run.id)).status) && !waiting.length) done = true;
          while (!done && !stream.aborted) {
            while (waiting.length) {
              const event = waiting.shift()!;
              if (event.id !== '-' && !newer(event.id)) continue;
              await send(event);
              if (event.id !== '-') last = event.id;
              if (over(event)) done = true;
            }
            if (done) break;
            const woken = await new Promise<boolean>((resolve) => {
              const timer = setTimeout(() => resolve(false), 15_000);
              wake = () => {
                clearTimeout(timer);
                resolve(true);
              };
              if (waiting.length || stream.aborted) wake();
            });
            if (!woken) await stream.writeSSE({ event: 'ping', data: '' });
          }
          if (!stream.aborted) await stream.writeSSE({ event: 'end', data: '' });
        } finally {
          await stop();
        }
      });
    },
  });
  api.route({
    method: 'post',
    path: '/api/runs/:id/cancel',
    role: 'operator',
    summary: 'Cancel a run',
    handle: async ({ param, caller }) => {
      await audit(caller, 'cancel', param('id'));
      return { run: await runs.cancel(param('id')) };
    },
  });
  api.route({
    method: 'post',
    path: '/api/runs/:id/retry',
    role: 'operator',
    summary: 'Go on with a failed or cancelled run from where it stopped, with higher limits if wanted',
    body: z.object({ limits: LimitsSchema.optional() }).strict(),
    handle: async ({ param, body, caller }) => {
      await audit(caller, 'retry', param('id'), body);
      return { run: await runs.retry(param('id'), body.limits) };
    },
  });
  api.route({
    method: 'post',
    path: '/api/runs/:id/fork',
    role: 'operator',
    summary: 'Start a new run from a saved point of this one',
    body: z.object({ checkpoint: z.string().min(1).max(200), latest: z.boolean().optional() }).strict(),
    handle: async ({ param, body, caller }) => {
      await audit(caller, 'branch', param('id'), body);
      return { run: await runs.fork(param('id'), { ...body, by: caller.name }) };
    },
  });
  api.route({
    method: 'post',
    path: '/api/runs/:id/example',
    role: 'operator',
    summary: 'Keep a good run as an example in a test set',
    body: z.object({ set: NameSchema }).strict(),
    handle: async ({ param, body, caller }) => ({ set: await platform.evals.fromRun(param('id'), body.set, caller.name) }),
  });

  // --------------------------------------------------------------- questions

  api.route({ method: 'get', path: '/api/questions', role: 'viewer', summary: 'Questions that wait for a person', handle: async () => ({ questions: await store.questions.pending() }) });
  api.route({
    method: 'post',
    path: '/api/questions/:id/answer',
    role: 'operator',
    summary: 'Answer a question. "decide" hands it to the model',
    body: z.object({ choice: z.string().min(1).max(100), note: z.string().max(5_000).optional(), args: z.record(z.string(), z.unknown()).optional() }).strict(),
    handle: async ({ param, body, caller }) => {
      await audit(caller, 'answer', param('id'), { choice: body.choice });
      return { question: await runs.answer(param('id'), { ...body, by: caller.name }) };
    },
  });

  // ------------------------------------------------------------- definitions

  api.route({
    method: 'get',
    path: '/api/definitions/:kind',
    role: 'viewer',
    summary: `Definitions of one kind: ${KINDS.join(', ')}`,
    handle: async ({ param }) => ({ items: await store.definitions.list(kindOf(param('kind'))) }),
  });
  api.route({ method: 'get', path: '/api/definitions/:kind/:name', role: 'viewer', summary: 'One definition', handle: async ({ param }) => store.definitions.get(kindOf(param('kind')), param('name')) });
  api.route({ method: 'get', path: '/api/definitions/:kind/:name/versions', role: 'viewer', summary: 'Its earlier versions', handle: async ({ param }) => ({ versions: await store.definitions.versions(kindOf(param('kind')), param('name')) }) });
  api.route({
    method: 'post',
    path: '/api/definitions',
    role: 'admin',
    summary: 'Save several definitions at once. They may refer to each other',
    body: z.object({ items: z.array(z.object({ kind: z.enum(KINDS as [DefinitionKind, ...DefinitionKind[]]), spec: z.unknown() }).strict()).min(1).max(200) }).strict(),
    handle: async ({ body, caller }) => {
      const saved = await store.definitions.saveAll(body.items, caller.name);
      await audit(caller, 'save', saved.map(({ kind, name }) => `${kind} ${name}`).join(', ').slice(0, 500));
      return { saved };
    },
  });
  api.route({
    method: 'post',
    path: '/api/definitions/:kind/check',
    role: 'viewer',
    summary: 'Check a definition without saving it',
    body: z.object({ spec: z.unknown() }).strict(),
    handle: async ({ param, body }) => ({ problems: await store.definitions.check(kindOf(param('kind')), body.spec) }),
  });
  api.route({
    method: 'put',
    path: '/api/definitions/:kind/:name',
    role: 'admin',
    summary: 'Save one definition',
    body: z.object({ spec: z.unknown(), expectedVersion: z.number().int().optional() }).strict(),
    handle: async ({ param, body, caller }) => {
      if ((body.spec as { name?: string } | null)?.name !== param('name')) throw invalid('The name in the definition is another one');
      await audit(caller, 'save', `${param('kind')} ${param('name')}`);
      return store.definitions.save(kindOf(param('kind')), body.spec, caller.name, body.expectedVersion);
    },
  });
  api.route({
    method: 'delete',
    path: '/api/definitions/:kind/:name',
    role: 'admin',
    summary: 'Remove a definition that nothing uses',
    handle: async ({ param, caller }) => {
      await audit(caller, 'remove', `${param('kind')} ${param('name')}`);
      await store.definitions.remove(kindOf(param('kind')), param('name'));
    },
  });

  // ---------------------------------------------------- building in words

  api.route({
    method: 'post',
    path: '/api/build',
    role: 'admin',
    summary: 'Build a workflow from a description in plain words. Follow the run to see it done',
    body: z.object({ wish: z.string().min(1).max(20_000), save: z.boolean().default(false), model: z.string().max(200).optional() }).strict(),
    handle: async ({ body, caller }) => ({ run: await platform.builder.start(body.wish, { save: body.save, model: body.model, by: caller.name }) }),
  });
  api.route({ method: 'post', path: '/api/build/:id/save', role: 'admin', summary: 'Save what a build run handed in', handle: async ({ param, caller }) => platform.builder.save(param('id'), caller.name) });
  api.route({ method: 'get', path: '/api/templates', role: 'viewer', summary: 'Ready-made workflows and connections', handle: async () => ({ templates: TEMPLATES }) });
  api.route({
    method: 'post',
    path: '/api/templates/:id',
    role: 'admin',
    summary: 'Add a template: its definitions, its keys and its webhook',
    body: z.object({ fields: z.record(z.string(), z.string().max(20_000)).default({}), timezone: z.string().max(100).default('UTC') }).strict(),
    handle: async ({ param, body, caller, c }) => {
      const template = TEMPLATES.find((each) => each.id === param('id'));
      if (!template) throw notFound('The template');
      const names = new Set((await store.secrets.names()).map(({ name }) => name));
      const given = Object.fromEntries(Object.entries(body.fields).map(([name, value]) => [name, value.trim()]).filter(([, value]) => value));
      const missing = template.fields.filter((field) => !field.optional && !given[field.name] && !(field.secret && names.has(field.name)));
      if (missing.length) throw invalid(`Still needed: ${missing.map((field) => field.label).join(', ')}`);
      const { items, schedules = [] } = fillTemplate(template, given);
      await checkPlan(platform, { summary: template.name, items, schedules: schedules.map((schedule) => ({ ...schedule, timezone: body.timezone })) });
      for (const field of template.fields) if (field.secret && given[field.name]) await store.secrets.set(field.name, given[field.name]!);
      const saved = await store.definitions.saveAll(items, caller.name);
      for (const schedule of schedules) {
        const old = (await store.schedules.list()).find((each) => each.name === schedule.name);
        await platform.schedules.save({ ...schedule, id: old?.id, timezone: body.timezone, enabled: true, skipIfRunning: true, createdBy: caller.name });
      }
      const secrets = await store.secrets.all();
      const { hook: wanted } = template;
      const hook = wanted && (await platform.hooks.create({ name: template.id, workflow: wanted.workflow, verify: wanted.verify, input: wanted.input, answers: wanted.answers, secret: secrets[wanted.secret]!, ...(wanted.only ? { only: { path: wanted.only.path, value: given[wanted.only.field]! } } : {}), by: caller.name }));
      await audit(caller, 'add template', template.id);
      return { saved, ...(hook ? { hook: { id: hook.id, url: `${settings.ORCH_PUBLIC_URL?.replace(/\/$/, '') ?? new URL(c.req.url).origin}/hooks/${hook.id}`, next: template.hook!.next } } : {}) };
    },
  });

  // -------------------------------------------------------------- resources

  api.route({
    method: 'get',
    path: '/api/resources',
    role: 'viewer',
    summary: 'Every shared API and MCP server: how full, how healthy, how much spent',
    handle: async () => {
      const [apis, servers] = await Promise.all([store.definitions.list('api'), store.definitions.list('mcp-server')]);
      const gateway = await platform.gatewayPolicy();
      const all = [
        { name: 'models', label: 'Models through AnyGPT', policy: gateway },
        ...apis.filter(({ name }) => name !== GATEWAY_API).map(({ spec }) => ({ name: resourceOf(spec), label: spec.name, policy: policyOf(spec) })),
        ...servers.map(({ spec }) => ({ name: `mcp:${spec.name}`, label: spec.name, policy: policyOf(spec) })),
      ];
      return { resources: await Promise.all(all.map(async ({ name, label, policy }) => ({ ...(await pool.state(name, policy)), name, label, limits: policy.limits }))) };
    },
  });
  api.route({
    method: 'post',
    path: '/api/resources/:name/wake',
    role: 'operator',
    summary: 'End the rest of an API early',
    handle: async ({ param }) => pool.wakeUp(param('name')),
  });
  api.route({
    method: 'post',
    path: '/api/apis/import',
    role: 'admin',
    summary: 'Plug in an API from its OpenAPI file. Without save it only shows what would be added',
    body: z.object({ name: NameSchema, url: z.string().url().optional(), document: z.unknown().optional(), baseUrl: z.string().url().optional(), only: z.array(z.string()).max(100).optional(), headers: z.record(z.string(), z.string()).optional(), save: z.boolean().default(false) }).strict(),
    handle: async ({ body, caller }) => {
      let document = body.document;
      if (body.url) {
        const reply = await http(platform.guard, { url: body.url, method: 'GET', timeoutMs: 30_000, maxBytes: 20_000_000 });
        if (reply.status >= 400) throw invalid(`The address answered with HTTP ${reply.status}`);
        document = reply.body.toString('utf8');
      }
      if (typeof document === 'string') {
        const { parse } = await import('yaml');
        document = parse(document, { maxAliasCount: 10_000 }) as unknown;
      }
      const { api: spec, notes } = fromOpenApi(document, { name: body.name, baseUrl: body.baseUrl, only: body.only, sourceUrl: body.url });
      const wanted = { ...spec, headers: { ...spec.headers, ...body.headers } };
      if (body.save) await store.definitions.save('api', wanted, caller.name);
      return { api: wanted, notes, saved: body.save };
    },
  });
  api.route({
    method: 'post',
    path: '/api/apis/:name/try',
    role: 'operator',
    summary: 'Call one operation of a plugged-in API that only reads',
    body: z.object({ operation: z.string(), args: z.record(z.string(), z.unknown()).default({}) }).strict(),
    handle: async ({ param, body }) => {
      const { spec } = await store.definitions.get('api', param('name'));
      const operation = spec.operations[body.operation];
      if (!operation) throw notFound('The operation');
      if (operation.method !== 'GET' && operation.method !== 'HEAD') throw invalid('Only operations that read can be tried here');
      const result = await platform.apis.call(spec, body.operation, body.args, { owner: 'try', priority: 2, maxWaitMs: 15_000 });
      return redact(result as unknown as Record<string, unknown>, Object.values(await store.secrets.all()));
    },
  });
  api.route({ method: 'get', path: '/api/tools', role: 'viewer', summary: 'The built-in tools', handle: async () => ({ tools: platform.tools.describe() }) });
  api.route({ method: 'get', path: '/api/models', role: 'viewer', summary: 'The models AnyGPT offers, and what agents with "auto" use', handle: async () => ({ models: await platform.gateway.models(), standard: platform.config.defaultModel, decider: platform.config.deciderModel, choices: await store.modelChoices.list() }) });

  // ------------------------------------------------------------- from outside

  api.route({
    method: 'get',
    path: '/api/monitors',
    role: 'viewer',
    summary: 'Monitors and what they last saw',
    handle: async () => {
      const [list, timers] = await Promise.all([store.definitions.list('monitor'), store.monitorTimers.all()]);
      return { monitors: await Promise.all(list.map(async ({ name, spec, version }) => ({ name, version, spec, next: timers.get(name) ?? null, state: await store.monitorStates.find(name) }))) };
    },
  });
  api.route({
    method: 'post',
    path: '/api/monitors/:name/check',
    role: 'operator',
    summary: 'Look now. With dryRun nothing is started or remembered',
    body: z.object({ dryRun: z.boolean().default(true) }).strict(),
    handle: async ({ param, body }) => platform.monitors.check((await store.definitions.get('monitor', param('name'))).spec, body),
  });
  api.route({ method: 'get', path: '/api/hooks', role: 'viewer', summary: 'Webhooks', handle: async () => ({ hooks: (await store.hooks.list()).map(({ sealedSecret: _sealed, ...hook }) => hook) }) });
  api.route({
    method: 'post',
    path: '/api/hooks',
    role: 'admin',
    summary: 'Let another app start a workflow',
    body: z.object({ name: z.string().min(1).max(100), workflow: NameSchema, verify: z.enum(['github', 'slack', 'discord', 'token']), secret: z.string().min(8).max(500), input: z.string().max(20_000).optional() }).strict(),
    handle: async ({ body, caller }) => {
      const { sealedSecret: _sealed, ...hook } = await platform.hooks.create({ ...body, by: caller.name });
      await audit(caller, 'add webhook', hook.id);
      return { hook, path: `/hooks/${hook.id}` };
    },
  });
  api.route({
    method: 'delete',
    path: '/api/hooks/:id',
    role: 'admin',
    summary: 'Remove a webhook',
    handle: async ({ param, caller }) => {
      if (!(await store.hooks.remove(param('id')))) throw notFound('The webhook');
      await audit(caller, 'remove webhook', param('id'));
    },
  });
  const ScheduleBody = z.object({ name: z.string().min(1).max(100), workflow: NameSchema, cron: z.string().min(5).max(100), timezone: z.string().max(100).default('UTC'), input: z.unknown().default(''), enabled: z.boolean().default(true), skipIfRunning: z.boolean().default(true) }).strict();
  api.route({
    method: 'get',
    path: '/api/schedules',
    role: 'viewer',
    summary: 'Schedules',
    handle: async () => {
      const [list, timers] = await Promise.all([store.schedules.list(), store.scheduleTimers.all()]);
      return { schedules: list.map((schedule) => ({ ...schedule, next: timers.get(schedule.id) ?? null })) };
    },
  });
  api.route({ method: 'post', path: '/api/schedules', role: 'admin', summary: 'Start a workflow at set times', body: ScheduleBody, handle: async ({ body, caller }) => ({ schedule: await platform.schedules.save({ ...body, createdBy: caller.name }), next: nextTimes(body.cron, body.timezone, 3) }) });
  api.route({
    method: 'put',
    path: '/api/schedules/:id',
    role: 'admin',
    summary: 'Change a schedule',
    body: ScheduleBody,
    handle: async ({ param, body, caller }) => {
      if (!(await store.schedules.find(param('id')))) throw notFound('The schedule');
      return { schedule: await platform.schedules.save({ ...body, id: param('id'), createdBy: caller.name }) };
    },
  });
  api.route({
    method: 'delete',
    path: '/api/schedules/:id',
    role: 'admin',
    summary: 'Remove a schedule',
    handle: async ({ param }) => {
      if (!(await platform.schedules.remove(param('id')))) throw notFound('The schedule');
    },
  });

  // ------------------------------------------------------------------- tests

  api.route({ method: 'get', path: '/api/evals', role: 'viewer', summary: 'Test sets and their last results', handle: async () => ({ sets: await store.evalSets.list(), runs: (await store.evalRuns.list()).sort((a, b) => b.createdAt - a.createdAt).slice(0, 100) }) });
  api.route({ method: 'post', path: '/api/evals', role: 'admin', summary: 'Save a test set', body: EvalSetSchema, handle: async ({ body, caller }) => ({ set: await platform.evals.save(body, caller.name) }) });
  api.route({
    method: 'delete',
    path: '/api/evals/:name',
    role: 'admin',
    summary: 'Remove a test set',
    handle: async ({ param }) => {
      if (!(await store.evalSets.remove(param('name')))) throw notFound('The test set');
    },
  });
  api.route({ method: 'post', path: '/api/evals/:name/run', role: 'operator', summary: 'Run a test set', body: z.object({ model: z.string().max(200).optional() }).strict(), handle: async ({ param, body, caller }) => ({ run: await platform.evals.start(param('name'), { ...body, by: caller.name }) }) });

  // ------------------------------------------------------------------ memory

  api.route({ method: 'get', path: '/api/memory', role: 'viewer', summary: 'Names under which notes are kept', handle: async () => ({ namespaces: await store.memory.namespaces() }) });
  api.route({ method: 'get', path: '/api/memory/:namespace', role: 'viewer', summary: 'Notes, or those that fit a search', query: { q: 'What to look for' }, handle: async ({ param, query }) => ({ notes: query('q') ? await store.memory.search(param('namespace'), query('q')!, 30) : await store.memory.list(param('namespace')) }) });
  api.route({
    method: 'delete',
    path: '/api/memory/:namespace/:id',
    role: 'operator',
    summary: 'Forget a note',
    handle: async ({ param }) => {
      if (!(await store.memory.remove(param('namespace'), param('id')))) throw notFound('The note');
    },
  });

  // --------------------------------------------- how the engine changes itself

  api.route({
    method: 'get',
    path: '/api/care',
    role: 'viewer',
    summary: 'What the engine found wrong with itself, and what it changed',
    handle: async () => {
      const { care } = platform;
      const [faults, changes, spent, current, trial, switcher] = await Promise.all([care.store.faults.list(), care.store.changes.list(), care.spentToday(), care.store.current(), care.store.trial(), care.store.switcherRuns()]);
      return {
        mode: settings.ORCH_CARE,
        today: { spentUsd: spent, budgetUsd: settings.ORCH_CARE_DAILY_USD },
        faults: faults.sort((a, b) => b.lastAt - a.lastAt),
        changes: changes.sort((a, b) => b.createdAt - a.createdAt),
        current: current ?? null,
        trial: trial ? { ...trial, counts: await care.store.counts(trial.changeId) } : null,
        canSwitch: switcher,
        sandbox: platform.sandboxes.available,
      };
    },
  });
  api.route({ method: 'post', path: '/api/care/wishes', role: 'admin', summary: 'Ask the engine to change something about itself', body: z.object({ text: z.string().min(1).max(20_000) }).strict(), handle: async ({ body }) => ({ fault: await platform.care.wish(body.text) }) });
  api.route({ method: 'post', path: '/api/care/faults/:id/ignore', role: 'admin', summary: 'Leave something as it is', handle: async ({ param }) => ({ fault: await platform.care.ignore(param('id')) }) });
  api.route({ method: 'get', path: '/api/care/changes/:id/patch', role: 'viewer', summary: 'The change itself', handle: async ({ param }) => ({ patch: await platform.care.patch(param('id')) }) });
  for (const [action, summary] of [['take', 'Try a change on some of the runs, and take it up if it does well'], ['undo', 'Go back to the version before this change'], ['drop', 'Throw a suggested change away']] as const) {
    api.route({
      method: 'post',
      path: `/api/care/changes/:id/${action}`,
      role: 'admin',
      summary,
      handle: async ({ param, caller }) => {
        await audit(caller, `${action} engine change`, param('id'));
        return { change: action === 'undo' ? await platform.care.undo(param('id'), `Taken back by ${caller.name}`) : await platform.care[action](param('id')) };
      },
    });
  }

  // ---------------------------------------------------------- administration

  api.route({ method: 'get', path: '/api/secrets', role: 'admin', summary: 'Names of saved keys. Their values never leave the platform', handle: async () => ({ secrets: await store.secrets.names() }) });
  api.route({
    method: 'put',
    path: '/api/secrets/:name',
    role: 'admin',
    summary: 'Save a key',
    body: z.object({ value: z.string().min(1).max(20_000) }).strict(),
    handle: async ({ param, body, caller }) => {
      if (!/^[A-Z][A-Z0-9_]{0,63}$/.test(param('name'))) throw invalid('Use capital letters, digits and underscores');
      await store.secrets.set(param('name'), body.value);
      await audit(caller, 'save key', param('name'));
    },
  });
  api.route({
    method: 'delete',
    path: '/api/secrets/:name',
    role: 'admin',
    summary: 'Remove a key',
    handle: async ({ param, caller }) => {
      await store.secrets.remove(param('name'));
      await audit(caller, 'remove key', param('name'));
    },
  });
  api.route({ method: 'get', path: '/api/keys', role: 'admin', summary: 'Who can use the platform', handle: async () => ({ keys: await store.keys.list() }) });
  api.route({
    method: 'post',
    path: '/api/keys',
    role: 'admin',
    summary: 'Give someone access. The key is shown only this once',
    body: z.object({ name: z.string().min(1).max(100), role: z.enum(['viewer', 'operator', 'admin']) }).strict(),
    handle: async ({ body, caller }) => {
      const { key, record } = await store.keys.create(body.name, body.role, caller.name);
      await audit(caller, 'give access', record.id, { name: body.name, role: body.role });
      return { key, record };
    },
  });
  api.route({
    method: 'delete',
    path: '/api/keys/:id',
    role: 'admin',
    summary: 'Take access away',
    handle: async ({ param, caller }) => {
      await store.keys.revoke(param('id'));
      await audit(caller, 'take access away', param('id'));
    },
  });
  api.route({ method: 'get', path: '/api/audit', role: 'admin', summary: 'Who did what', query: { before: 'Older than this entry' }, handle: async ({ query }) => ({ entries: await store.audit.list(200, query('before')) }) });
  api.route({ method: 'get', path: '/api/backups', role: 'admin', summary: 'Backups', handle: async () => ({ folder: settings.ORCH_BACKUP_DIR ?? null, keep: settings.ORCH_BACKUP_KEEP, backups: settings.ORCH_BACKUP_DIR ? await listBackups(settings.ORCH_BACKUP_DIR) : [] }) });
  api.route({
    method: 'post',
    path: '/api/backups',
    role: 'admin',
    summary: 'Write a backup now',
    handle: async ({ caller }) => {
      if (!settings.ORCH_BACKUP_DIR) throw invalid('Set ORCH_BACKUP_DIR first');
      await audit(caller, 'back up', 'platform');
      return writeBackup(platform.kv, settings.ORCH_BACKUP_DIR, settings.ORCH_BACKUP_KEEP);
    },
  });
  api.route({ method: 'post', path: '/api/sandbox/test', role: 'admin', summary: 'Try out a sandbox', handle: async () => platform.sandboxes.test() });
  return api;
}

/** Joins the caller's own trace, if there is one. */
const traceparent = (header: string | undefined) => (header && /^00-[0-9a-f]{32}-[0-9a-f]{16}-0[01]$/.test(header) ? header : undefined);
