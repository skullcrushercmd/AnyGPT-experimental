import { z } from 'zod';
import { parseExpression } from './expression.ts';
import { parseTemplate } from './template.ts';

const checked = (check: (value: string) => unknown) => (value: string, ctx: z.core.$RefinementCtx<string>) => {
  try {
    check(value);
  } catch (error) {
    ctx.addIssue({ code: 'custom', message: error instanceof Error ? error.message : String(error) });
  }
};

export const NameSchema = z
  .string()
  .regex(/^[a-z][a-z0-9-]{0,62}$/, 'Use lower-case letters, digits and dashes, starting with a letter (63 characters at most)');
export const NodeIdSchema = z
  .string()
  .regex(/^[a-z][a-z0-9_]{0,39}$/, 'Use lower-case letters, digits and underscores, starting with a letter (40 characters at most)');
export const ExpressionSchema = z.string().min(1).max(2_000).superRefine(checked(parseExpression));
export const TemplateSchema = z.string().max(100_000).superRefine(checked(parseTemplate));
const JsonSchemaSchema = z.record(z.string(), z.unknown());

const JSON_TYPES = ['string', 'number', 'integer', 'boolean', 'object', 'array', 'null'];
/** What is wrong with the build of a JSON schema. Models refuse such a one with nothing but an error, long after it was saved. */
export function malformed(schema: unknown, at = ''): string[] {
  if (typeof schema === 'boolean') return [];
  const here = at || 'the schema';
  if (!schema || typeof schema !== 'object' || Array.isArray(schema)) {
    return [/(^|\.)properties\.required$/.test(at) ? `${here}: "required" belongs next to "properties", not into it` : `${here} has to be a schema, such as {"type":"string"}`];
  }
  const parts = schema as Record<string, unknown>;
  const inside = (name: string) => (at ? `${at}.${name}` : name);
  const problems: string[] = [];
  const types = [parts.type ?? []].flat();
  if (types.some((type) => !JSON_TYPES.includes(type as string))) problems.push(`${inside('type')} can be ${JSON_TYPES.join(', ')}`);
  if (parts.required !== undefined && !(Array.isArray(parts.required) && parts.required.every((name) => typeof name === 'string'))) problems.push(`${inside('required')} has to be a list of names`);
  if (parts.enum !== undefined && !Array.isArray(parts.enum)) problems.push(`${inside('enum')} has to be a list`);
  for (const name of ['properties', '$defs', 'definitions', 'patternProperties']) {
    const group = parts[name];
    if (group === undefined) continue;
    if (!group || typeof group !== 'object' || Array.isArray(group)) problems.push(`${inside(name)} has to be an object with a schema for each name`);
    else for (const [key, value] of Object.entries(group)) problems.push(...malformed(value, `${inside(name)}.${key}`));
  }
  for (const name of ['items', 'additionalProperties', 'not']) if (parts[name] !== undefined) problems.push(...[parts[name]].flat().flatMap((value) => malformed(value, inside(name))));
  for (const name of ['anyOf', 'oneOf', 'allOf', 'prefixItems']) {
    const list = parts[name];
    if (list === undefined) continue;
    if (!Array.isArray(list)) problems.push(`${inside(name)} has to be a list of schemas`);
    else list.forEach((value, index) => problems.push(...malformed(value, `${inside(name)}.${index}`)));
  }
  return problems;
}

export const LimitsSchema = z
  .object({
    /** Model calls in the whole run. */
    maxModelCalls: z.number().int().min(1).max(10_000).optional(),
    maxToolCalls: z.number().int().min(1).max(10_000).optional(),
    maxTokens: z.number().int().min(1).optional(),
    maxCostUsd: z.number().positive().optional(),
    /** Time spent working. Waiting for an approval doesn't count. */
    timeoutMs: z.number().int().min(1_000).max(7 * 24 * 3_600_000).optional(),
  })
  .strict();
export type Limits = z.output<typeof LimitsSchema>;

/**
 * What happens before a tool runs. Without a matching rule, ordinary tools just run
 * and destructive ones go to the deciding model.
 */
export const RuleSchema = z
  .object({
    /** Tool name, with * as a wildcard: `sandbox.*`, `mcp:github/*`. */
    tool: z.string().min(1).max(200),
    /** `allow`, `deny`, `decide` (a model decides) or `ask` (a person decides). */
    action: z.enum(['allow', 'deny', 'decide', 'ask']),
    /** Optional condition on the call, for example `args.command contains "rm "`. */
    when: ExpressionSchema.optional(),
    /** With `ask`: after this long without an answer, the model decides. */
    timeoutMs: z.number().int().min(1_000).optional(),
  })
  .strict();
export type Rule = z.output<typeof RuleSchema>;

/** The model that settles risky steps and decision steps. */
export const DeciderSchema = z
  .object({
    model: z.string().max(200).optional(),
    /** Extra guidance, such as "never touch production on a Friday". */
    guidance: z.string().max(10_000).optional(),
    /** Let it search the web before it decides. */
    research: z.boolean().default(false),
  })
  .strict();
export type Decider = z.output<typeof DeciderSchema>;

export const SandboxProfileSchema = z
  .object({
    image: z.string().min(1).max(200).optional(),
    type: z.enum(['container', 'virtual-machine']).default('container'),
    cpus: z.number().int().min(1).max(64).default(1),
    memoryMb: z.number().int().min(128).max(262_144).default(1_024),
    diskGb: z.number().int().min(1).max(1_024).default(5),
    maxProcesses: z.number().int().min(16).max(32_768).default(512),
    /** `none`: no network. `internet`: public addresses only, private ranges blocked. */
    network: z.enum(['none', 'internet']).default('none'),
    /** Commands to run once, right after the sandbox starts. */
    setup: z.array(z.string().min(1).max(10_000)).max(20).default([]),
    /** `run`: agents in a run share one. `agent`: each agent gets its own. */
    scope: z.enum(['run', 'agent']).default('run'),
    commandTimeoutMs: z.number().int().min(1_000).max(3_600_000).default(120_000),
  })
  .strict();
export type SandboxProfile = z.output<typeof SandboxProfileSchema>;

export const OutputSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('text') }).strict(),
  z
    .object({
      type: z.literal('json'),
      schema: JsonSchemaSchema.superRefine((schema, ctx) => {
        for (const message of malformed(schema).slice(0, 5)) ctx.addIssue({ code: 'custom', message });
      }),
    })
    .strict(),
]);

export const AgentSchema = z
  .object({
    name: NameSchema,
    description: z.string().max(2_000).default(''),
    instructions: z.string().min(1).max(100_000),
    /** Empty means the platform's default model. `auto` takes the cheapest of `candidates` that passes the test sets. */
    model: z.string().max(200).optional(),
    candidates: z.array(z.string().min(1).max(200)).max(20).default([]),
    fallbackModels: z.array(z.string().min(1).max(200)).max(5).default([]),
    temperature: z.number().min(0).max(2).optional(),
    maxOutputTokens: z.number().int().min(1).optional(),
    /** Built-in (`web.search`), `api:weather/forecast`, `ability:geocoding`, `mcp:github/*` or `workflow:report`. */
    tools: z.array(z.string().min(1).max(200)).max(100).default([]),
    /** Agents this one can hand work to. */
    team: z.array(NameSchema).max(20).default([]),
    rules: z.array(RuleSchema).max(50).default([]),
    /** Skills by name, or `auto` to pick the ones that match the task. */
    skills: z.union([z.literal('auto'), z.array(NameSchema).max(20)]).default('auto'),
    sandbox: SandboxProfileSchema.optional(),
    /** Notes saved here are visible to every agent with the same namespace. */
    memory: z.string().regex(/^[\w./:-]{1,100}$/).optional(),
    output: OutputSchema.default({ type: 'text' }),
    /** Model calls this agent may make for one piece of work. */
    maxSteps: z.number().int().min(1).max(200).default(25),
    /** Older messages are summarised once the conversation passes this many tokens. */
    contextTokens: z.number().int().min(2_000).default(96_000),
  })
  .strict();
export type Agent = z.output<typeof AgentSchema>;
export type AgentInput = z.input<typeof AgentSchema>;

const base = {
  label: z.string().max(120).optional(),
  /** `all` waits for every branch that leads here. `any` runs on the first. */
  join: z.enum(['all', 'any']).default('all'),
};

/** A planner that only reads, and a cheaper builder that does the work and hands back when it gets stuck. */
const relay = {
  planner: NameSchema,
  builder: NameSchema,
  /** Reads the result with fresh eyes. It can use another model. */
  checker: NameSchema.optional(),
  /** Commands that must succeed in the sandbox before the work counts as done. */
  checks: z.array(z.string().min(1).max(2_000)).max(20).default([]),
  /** Failed checks in a row before the planner takes over again. */
  failuresBeforeReplan: z.number().int().min(1).max(10).default(2),
  /** Times the planner may send the builder out. */
  maxHandoffs: z.number().int().min(1).max(20).default(4),
};

/** A coordinator that only assigns and judges, workers with a brief each, one shared board, and a checker. */
const team = {
  coordinator: NameSchema,
  workers: z.array(NameSchema).min(1).max(20),
  checker: NameSchema.optional(),
  checks: z.array(z.string().min(1).max(2_000)).max(20).default([]),
  /** Times a worker may correct one piece of work. */
  maxCorrections: z.number().int().min(0).max(10).default(2),
};

export const NodeSchema = z.discriminatedUnion('type', [
  z
    .object({
      type: z.literal('agent'),
      agent: NameSchema,
      prompt: TemplateSchema.default('{{input}}'),
      team: z.array(NameSchema).max(20).optional(),
      output: OutputSchema.optional(),
      ...base,
    })
    .strict(),
  z
    .object({
      type: z.literal('tool'),
      tool: z.string().min(1).max(200),
      args: z.record(z.string(), z.unknown()).default({}),
      rule: z.enum(['allow', 'decide', 'ask']).optional(),
      sandbox: SandboxProfileSchema.optional(),
      ...base,
    })
    .strict(),
  z
    .object({
      type: z.literal('decision'),
      question: TemplateSchema,
      /** What to know before deciding. */
      context: TemplateSchema.default('{{input}}'),
      options: z
        .array(z.object({ id: NodeIdSchema, description: z.string().min(1).max(1_000) }).strict())
        .min(2)
        .max(30),
      by: z.enum(['model', 'person']).default('model'),
      model: z.string().max(200).optional(),
      research: z.boolean().optional(),
      /** With `person`: after this long without an answer, the model decides. */
      timeoutMs: z.number().int().min(1_000).optional(),
      /** Used when the model gives no usable answer. */
      fallback: NodeIdSchema.optional(),
      ...base,
    })
    .strict(),
  z
    .object({
      type: z.literal('map'),
      /** A path to a list, for example `nodes.plan.data.tasks`. */
      items: z.string().regex(/^[A-Za-z_][\w]*(\.[\w-]+|\[\d+\])*$/),
      agent: NameSchema,
      prompt: TemplateSchema.default('{{item}}'),
      maxItems: z.number().int().min(1).max(500).default(50),
      ...base,
    })
    .strict(),
  z
    .object({
      type: z.literal('workflow'),
      workflow: NameSchema,
      input: z.union([TemplateSchema, z.record(z.string(), z.unknown())]).default('{{input}}'),
      ...base,
    })
    .strict(),
  z.object({ type: z.literal('set'), values: z.record(NodeIdSchema, z.unknown()), ...base }).strict(),
  z.object({ type: z.literal('relay'), ...relay, prompt: TemplateSchema.default('{{input}}'), ...base }).strict(),
  z.object({ type: z.literal('team'), ...team, prompt: TemplateSchema.default('{{input}}'), ...base }).strict(),
]);
export type WorkflowNode = z.output<typeof NodeSchema>;

export const EdgeSchema = z
  .object({
    from: NodeIdSchema,
    to: NodeIdSchema,
    /** Follow this edge only when the condition holds. `else` follows it when no other condition did. */
    when: z.union([z.literal('else'), ExpressionSchema]).optional(),
  })
  .strict();
export type WorkflowEdge = z.output<typeof EdgeSchema>;

export const GraphSchema = z
  .object({
    type: z.literal('graph'),
    nodes: z.record(NodeIdSchema, NodeSchema),
    edges: z.array(EdgeSchema).min(1).max(1_000),
    /** What the run returns. Default: the last step's result. */
    output: TemplateSchema.optional(),
  })
  .strict();
export type Graph = z.output<typeof GraphSchema>;

const Step = z.union([
  NameSchema.transform((agent) => ({ agent, prompt: undefined as string | undefined })),
  z.object({ agent: NameSchema, prompt: TemplateSchema.optional() }).strict(),
]);

export const PatternSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('single'), agent: NameSchema }).strict(),
  z.object({ type: z.literal('supervisor'), supervisor: NameSchema, team: z.array(NameSchema).min(1).max(20) }).strict(),
  z.object({ type: z.literal('pipeline'), steps: z.array(Step).min(1).max(30) }).strict(),
  z.object({ type: z.literal('parallel'), branches: z.array(Step).min(2).max(20), merge: Step }).strict(),
  z
    .object({
      type: z.literal('router'),
      model: z.string().max(200).optional(),
      routes: z
        .array(z.object({ id: NodeIdSchema, description: z.string().min(1).max(1_000), agent: NameSchema }).strict())
        .min(2)
        .max(20),
      fallback: NodeIdSchema.optional(),
    })
    .strict(),
  z
    .object({
      type: z.literal('review'),
      writer: NameSchema,
      reviewer: NameSchema,
      maxRounds: z.number().int().min(1).max(20).default(3),
    })
    .strict(),
  z.object({ type: z.literal('relay'), ...relay }).strict(),
  z.object({ type: z.literal('team'), ...team }).strict(),
  GraphSchema,
]);
export type Pattern = z.output<typeof PatternSchema>;

export const WorkflowSchema = z
  .object({
    name: NameSchema,
    description: z.string().max(2_000).default(''),
    pattern: PatternSchema,
    limits: LimitsSchema.default({}),
    /** Runs of this workflow that may work at the same time. */
    maxConcurrentRuns: z.number().int().min(1).max(1_000).optional(),
    sandbox: SandboxProfileSchema.optional(),
    /** Checked before each agent's own rules. */
    rules: z.array(RuleSchema).max(50).default([]),
    decider: DeciderSchema.default({ research: false }),
    /** Destructive or broadly granted steps that agents may still take after reading outside text. Same names as in `rules`. */
    afterOutside: z.array(z.string().min(1).max(200)).max(50).default([]),
    /** Called when a run finishes or waits for an answer. Can hold {{secrets.NAME}}. */
    notifyUrl: z.string().url().max(2_000).optional(),
    notifyOn: z.array(z.enum(['succeeded', 'failed', 'cancelled', 'waiting'])).default(['succeeded', 'failed', 'waiting']),
    /** Show this workflow in /v1/models. */
    exposeAsModel: z.boolean().default(true),
  })
  .strict();
export type Workflow = z.output<typeof WorkflowSchema>;
export type WorkflowInput = z.input<typeof WorkflowSchema>;

const HeadersSchema = z.record(z.string().regex(/^[A-Za-z0-9-]+$/), z.string().max(4_000)).default({});

/** How much a shared resource can take. Every worker counts against the same numbers. */
export const ResourceLimitsSchema = z
  .object({
    perSecond: z.number().int().min(1).max(100_000).optional(),
    perMinute: z.number().int().min(1).max(1_000_000).optional(),
    /** Counted per calendar day and month, in UTC. */
    perDay: z.number().int().min(1).optional(),
    perMonth: z.number().int().min(1).optional(),
    /** Calls at the same time. */
    concurrent: z.number().int().min(1).max(100_000).optional(),
    /** For models. */
    tokensPerMinute: z.number().int().min(1).optional(),
    dailyUsd: z.number().positive().optional(),
    monthlyUsd: z.number().positive().optional(),
  })
  .strict();
export type ResourceLimits = z.output<typeof ResourceLimitsSchema>;

/** The most one run may take of a shared resource. */
export const ShareSchema = z
  .object({
    concurrentPerRun: z.number().int().min(1).optional(),
    callsPerRun: z.number().int().min(1).optional(),
  })
  .strict();

export const BreakerSchema = z
  .object({
    /** Failures in a row before the resource gets a rest. */
    failures: z.number().int().min(1).max(1_000).default(5),
    /** The first rest. It doubles each time, up to 64 times. */
    restMs: z.number().int().min(100).max(3_600_000).default(30_000),
  })
  .strict();

export const OperationSchema = z
  .object({
    description: z.string().min(1).max(4_000),
    method: z.enum(['GET', 'HEAD', 'POST', 'PUT', 'PATCH', 'DELETE']).default('GET'),
    /** Added to the base address. `{name}` takes the argument with that name. */
    path: z.string().max(2_000).regex(/^\//, 'Start with /'),
    parameters: JsonSchemaSchema.default({ type: 'object', properties: {} }),
    /** Where an argument goes. Default: the path if it is named there, else the query for GET, HEAD and DELETE, else the body. */
    in: z.record(z.string(), z.enum(['path', 'query', 'header', 'body'])).default({}),
    bodyType: z.enum(['json', 'form']).default('json'),
    /** Destructive calls go to the deciding model first. Default: DELETE. */
    destructive: z.boolean().optional(),
    /** Safe to send twice. Default: every method but POST and PATCH. */
    repeatable: z.boolean().optional(),
    costUsd: z.number().min(0).optional(),
    /** Keep an answer this long and give it to everyone who asks the same. */
    cacheSeconds: z.number().int().min(0).max(30 * 86_400).optional(),
  })
  .strict();
export type Operation = z.output<typeof OperationSchema>;

/** The model gateway counts as an API too. Save one with this name to set its limits. */
export const GATEWAY_API = 'anygpt';

/** An API that is plugged in once and shared by everything the engine runs. */
export const ApiSchema = z
  .object({
    name: NameSchema,
    description: z.string().max(2_000).default(''),
    baseUrl: z.string().url().max(2_000).optional(),
    /** Values can hold {{secrets.NAME}}. No model ever sees them. */
    headers: HeadersSchema,
    query: z.record(z.string(), z.string().max(4_000)).default({}),
    operations: z.record(z.string().regex(/^[A-Za-z][\w-]{0,63}$/), OperationSchema).default({}),
    limits: ResourceLimitsSchema.default({}),
    share: ShareSchema.default({}),
    breaker: BreakerSchema.default({ failures: 5, restMs: 30_000 }),
    /** Its answers hold only your own data, so they don't count as outside text. */
    trusted: z.boolean().default(false),
    costUsd: z.number().min(0).default(0),
    cacheSeconds: z.number().int().min(0).max(30 * 86_400).default(0),
    /** An address that shows whether it is up. Checked on a timer while the API rests. */
    health: z.object({ path: z.string().regex(/^\//), everySeconds: z.number().int().min(5).max(86_400).default(60) }).strict().optional(),
    timeoutMs: z.number().int().min(100).max(600_000).default(30_000),
    maxResponseBytes: z.number().int().min(1).max(5_000_000).default(200_000),
  })
  .strict()
  .superRefine((api, ctx) => {
    if (!api.baseUrl && api.name !== GATEWAY_API) ctx.addIssue({ code: 'custom', path: ['baseUrl'], message: 'Give the address of the API' });
  });
export type Api = z.output<typeof ApiSchema>;
export type ApiInput = z.input<typeof ApiSchema>;

/** Something several tools can do. The engine picks the best one that is free, and moves on when it fails. */
export const AbilitySchema = z
  .object({
    name: NameSchema,
    description: z.string().min(1).max(2_000),
    parameters: JsonSchemaSchema.default({ type: 'object', properties: {} }),
    providers: z
      .array(
        z
          .object({
            tool: z.string().min(1).max(200),
            /** Turns the ability's arguments into the tool's own, for example `{"q": "{{args.address}}"}`. */
            args: z.record(z.string(), z.unknown()).optional(),
            /** Higher goes first when two are equally good. */
            prefer: z.number().min(0).max(100).default(0),
          })
          .strict(),
      )
      .min(1)
      .max(20),
  })
  .strict();
export type Ability = z.output<typeof AbilitySchema>;

export const McpServerSchema = z
  .object({
    name: NameSchema,
    description: z.string().max(2_000).default(''),
    transport: z.discriminatedUnion('type', [
      z
        .object({ type: z.literal('http'), url: z.string().url(), headers: z.record(z.string(), z.string()).default({}) })
        .strict(),
      z
        .object({
          type: z.literal('stdio'),
          command: z.string().min(1),
          args: z.array(z.string()).default([]),
          env: z.record(z.string(), z.string()).default({}),
        })
        .strict(),
    ]),
    limits: ResourceLimitsSchema.default({}),
    share: ShareSchema.default({}),
    breaker: BreakerSchema.default({ failures: 5, restMs: 30_000 }),
    /** Its answers hold only your own data, so they don't count as outside text. */
    trusted: z.boolean().default(false),
    timeoutMs: z.number().int().min(1_000).max(600_000).default(60_000),
  })
  .strict();
export type McpServer = z.output<typeof McpServerSchema>;

/** Guidance an agent gets when the task matches. */
export const SkillSchema = z
  .object({
    name: NameSchema,
    description: z.string().min(1).max(2_000),
    guidance: z.array(z.string().min(1).max(4_000)).min(1).max(50),
    /** Words or phrases that show the skill fits the task. */
    match: z.array(z.string().min(2).max(200)).max(100).default([]),
    /** What must hold before the work counts as done. */
    checks: z.array(z.string().min(1).max(2_000)).max(30).default([]),
    /** Load it for every agent that uses `auto`. */
    always: z.boolean().default(false),
  })
  .strict();
export type Skill = z.output<typeof SkillSchema>;

export const MonitorSchema = z
  .object({
    name: NameSchema,
    description: z.string().max(2_000).default(''),
    enabled: z.boolean().default(true),
    source: z.discriminatedUnion('type', [
      z
        .object({
          type: z.literal('http'),
          url: z.string().url().max(2_000),
          method: z.enum(['GET', 'HEAD', 'POST']).default('GET'),
          headers: z.record(z.string().regex(/^[A-Za-z0-9-]+$/), z.string().max(4_000)).default({}),
          body: z.string().max(100_000).optional(),
          timeoutMs: z.number().int().min(100).max(120_000).default(15_000),
          /** Statuses that count as healthy. Default: 200 to 399. */
          expectStatus: z.array(z.number().int().min(100).max(599)).max(20).default([]),
          /** The page must hold this text to count as healthy. */
          expectText: z.string().max(1_000).optional(),
        })
        .strict(),
      z.object({ type: z.literal('feed'), url: z.string().url().max(2_000), timeoutMs: z.number().int().min(100).max(120_000).default(15_000) }).strict(),
      z.object({ type: z.literal('tool'), tool: z.string().min(1).max(200), args: z.record(z.string(), z.unknown()).default({}) }).strict(),
    ]),
    /** Seconds between checks, or a cron line. */
    every: z.union([z.number().int().min(5).max(31 * 86_400), z.string().min(9).max(100)]),
    timezone: z.string().max(100).default('UTC'),
    /** Path to the part to watch, for example `data.items`. Default: everything. */
    select: z
      .string()
      .regex(/^[A-Za-z_][\w]*(\.[\w-]+|\[\d+\])*$/)
      .optional(),
    /** `new`: items not seen before. `change`: the value differs. `condition`: `when` becomes true. `failure`: checks fail in a row. */
    on: z.enum(['new', 'change', 'condition', 'failure']),
    /** For `new`: the field that tells items apart. Default: id, guid, url or the whole item. */
    itemKey: z.string().max(200).optional(),
    /** Reads `value`, `previous`, `ok`, `status`, `latencyMs`, and `item` for `new`. */
    when: ExpressionSchema.optional(),
    /** For `failure`: how many bad checks in a row. */
    failures: z.number().int().min(1).max(100).default(3),
    /** For `failure`: also respond once it works again. */
    onRecovery: z.boolean().default(false),
    /** Shortest time between two responses. */
    cooldownMs: z.number().int().min(0).default(300_000),
    maxPerCheck: z.number().int().min(1).max(50).default(5),
    respond: z.object({ workflow: NameSchema.optional(), agent: NameSchema.optional(), input: TemplateSchema.default('{{event | json}}') }).strict(),
  })
  .strict()
  .superRefine((monitor, ctx) => {
    if (Boolean(monitor.respond.workflow) === Boolean(monitor.respond.agent)) {
      ctx.addIssue({ code: 'custom', path: ['respond'], message: 'Name one workflow or one agent to respond with' });
    }
    if (monitor.on === 'condition' && !monitor.when) ctx.addIssue({ code: 'custom', path: ['when'], message: 'Say which condition to wait for' });
  });
export type Monitor = z.output<typeof MonitorSchema>;

export const DEFINITIONS = {
  agent: AgentSchema,
  workflow: WorkflowSchema,
  api: ApiSchema,
  ability: AbilitySchema,
  'mcp-server': McpServerSchema,
  skill: SkillSchema,
  monitor: MonitorSchema,
} as const;
export type DefinitionKind = keyof typeof DEFINITIONS;
export type DefinitionOf<K extends DefinitionKind> = z.output<(typeof DEFINITIONS)[K]>;
