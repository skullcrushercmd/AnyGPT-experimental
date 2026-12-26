import { z } from 'zod';
import { AgentSchema, DEFINITIONS, WorkflowSchema, type Agent, type Api, type DefinitionKind } from '../definitions/schema.ts';
import { notThere } from '../definitions/validate.ts';
import { runAgent } from '../engine/agent.ts';
import type { Frame, RunContext } from '../engine/context.ts';
import type { Tool } from '../engine/tool.ts';
import { AppError, conflict, errorMessage, invalid } from '../errors.ts';
import { sha256 } from '../ids.ts';
import type { Platform } from '../platform.ts';
import { isDestructive, isRead } from '../pool/api.ts';
import { truncate } from '../redact.ts';
import { stable, type Bundle, type Draft } from '../store/definitions.ts';
import type { Run } from '../store/runs.ts';
import { GUIDE } from './guide.ts';
import { nextTimes } from './schedules.ts';

const KINDS = Object.keys(DEFINITIONS) as DefinitionKind[];

const ScheduleDraft = z.object({ name: z.string().min(1).max(100), workflow: z.string(), cron: z.string(), timezone: z.string().default('UTC'), input: z.unknown().default('') }).strict();
/** What sets the thing off that was asked for. */
const STARTS = ['schedule', 'monitor', 'webhook', 'by hand'] as const;
const PlanSchema = z.object({
  summary: z.string().min(1),
  starts: z.enum(STARTS).optional(),
  items: z.array(z.object({ kind: z.enum(KINDS as [DefinitionKind, ...DefinitionKind[]]), spec: z.record(z.string(), z.unknown()) }).strict()).max(60).default([]),
  schedules: z.array(ScheduleDraft).max(20).default([]),
  needs: z.array(z.object({ secret: z.string().regex(/^[A-Z][A-Z0-9_]*$/), why: z.string() })).max(20).default([]),
});
export type Plan = z.output<typeof PlanSchema>;

const PARAMETERS = {
  type: 'object',
  properties: {
    summary: { type: 'string', description: 'What it does, in a few plain sentences for the person who asked' },
    starts: { type: 'string', enum: [...STARTS], description: 'What sets it off. "schedule" when the wish names times or days, "monitor" when it says to watch something, "webhook" when another app tells us, else "by hand"' },
    items: { type: 'array', description: 'New or changed definitions. Leave out what is there already and stays as it is, and what you handed in before and doesn\'t change', items: { type: 'object', properties: { kind: { type: 'string', enum: KINDS }, spec: { type: 'object', additionalProperties: true } }, required: ['kind', 'spec'] } },
    schedules: { type: 'array', items: { type: 'object', properties: { name: { type: 'string' }, workflow: { type: 'string' }, cron: { type: 'string' }, timezone: { type: 'string' }, input: {} }, required: ['name', 'workflow', 'cron'] } },
    drop: { type: 'array', description: 'What you handed in before and don\'t want any more, such as "agent writer" or "schedule daily"', items: { type: 'string' } },
    needs: { type: 'array', description: 'Keys that a person still has to save', items: { type: 'object', properties: { secret: { type: 'string' }, why: { type: 'string' } }, required: ['secret', 'why'] } },
  },
  required: ['summary', 'starts', 'items'],
  additionalProperties: false,
};

/** Tools that let an agent look around in the platform and hand in definitions. */
export function platformTools(platform: () => Platform): Tool[] {
  return [
    {
      name: 'platform.find',
      description: 'See what the platform has: agents, workflows, APIs, abilities, MCP servers, skills, monitors, built-in tools and the names of saved keys. Give kind and name for one whole definition.',
      parameters: { type: 'object', properties: { kind: { type: 'string', enum: KINDS }, name: { type: 'string' } }, additionalProperties: false },
      reads: true,
      run: async (args) => {
        const kind = args.kind as DefinitionKind | undefined;
        if (kind && args.name) return { text: JSON.stringify((await platform().store.definitions.get(kind, String(args.name))).spec) };
        return { text: await overview(platform(), kind) };
      },
    },
    {
      name: 'platform.submit',
      description: 'Hand in the finished definitions. They are checked first. If something is wrong you hear what, and hand in only what has to change: the rest is kept.',
      parameters: PARAMETERS,
      ends: true,
      due: true,
      inside: true,
      repeatable: true,
      timeoutMs: 1_800_000,
      run: async (args, { ctx, frame, agent }) => {
        const earlier = (await ctx.services.store.tools.list(ctx.run.id)).filter((call) => call.tool === 'platform.submit' && call.status === 'failed');
        const { all, repeats } = await withoutRepeats(platform(), gather([...earlier.map((call) => call.args), args]));
        try {
          const plan = await complete(platform(), await checkPlan(platform(), all));
          if (ctx.run.trigger !== 'builder') return { text: plan.summary, data: plan };
          const doubts = earlier.filter((call) => call.error?.includes(DIFFERS));
          const work = (parts: unknown[]) => stable((({ items, schedules }) => ({ items, schedules }))(gather(parts)));
          // Handed in again just as it was, it stands: whoever built it knows better than a second look.
          const insists = doubts.length > 0 && earlier.at(-1) === doubts.at(-1) && work(earlier.map((call) => call.args)) === work([...earlier.map((call) => call.args), args]);
          const missing = insists ? [] : await compare(ctx, frame, agent, plan);
          if (!missing.length) return { text: plan.summary, data: plan };
          const list = missing.map((line) => `- ${line}`).join('\n');
          // After two rounds the work counts as it is, and says what it may lack.
          if (doubts.length < 2) throw invalid(`Not saved yet. ${DIFFERS}:\n${list}\nIf all of that is there already, hand in the same again, with "items": [].`);
          const summary = `${plan.summary}\n\nStill missing:\n${list}`;
          return { text: summary, data: { ...plan, summary } };
        } catch (error) {
          if (!(error instanceof AppError) || error.code !== 'invalid_request') throw error;
          throw invalid(`${error.message}\n\nKept from what you handed in: ${[...all.items.map(keyOf), ...all.schedules.map(({ name }) => `schedule ${name}`)].join(', ') || 'nothing'}.${repeats.length ? ` Left alone, because it is there already: ${repeats.join(', ')}.` : ''} Now hand in what is new or has to change, and name in "drop" what should go.`);
        }
      },
    },
  ];
}

async function overview(platform: Platform, only?: DefinitionKind): Promise<string> {
  const { definitions, secrets } = platform.store;
  const parts = await Promise.all(
    KINDS.filter((kind) => !only || kind === only).map(async (kind) => {
      const list = await definitions.list(kind);
      return `${kind}: ${list.length ? '' : 'none'}\n${list
        .map(({ name, spec }) => {
          const extra = kind === 'api' ? ` Operations: ${Object.keys((spec as { operations: object }).operations).slice(0, 60).join(', ')}` : '';
          return `- ${name}: ${truncate((spec as { description?: string }).description ?? '', 200)}${extra}`;
        })
        .join('\n')}`;
    }),
  );
  if (!only) {
    parts.push(`Built-in tools:\n${platform.tools.describe().map((tool) => `- ${tool.name}: ${truncate(tool.description, 160)}`).join('\n')}`);
    parts.push(`Saved keys: ${(await secrets.names()).map(({ name }) => name).join(', ') || 'none'}`);
  }
  return parts.join('\n\n');
}

type Part = { kind: string; spec?: Record<string, unknown> };
interface Gathered {
  items: Part[];
  schedules: Array<{ name: string }>;
  [name: string]: unknown;
}
const keyOf = (item: Part) => `${item.kind} ${String(item.spec?.name)}`;

/** Puts together what was handed in bit by bit. The newest of each name counts. */
export function gather(parts: unknown[]): Gathered {
  const items = new Map<string, Part>();
  const schedules = new Map<string, { name: string }>();
  const needs = new Map<string, unknown>();
  let last: Record<string, unknown> = {};
  for (const part of parts as Array<Record<string, unknown>>) {
    last = part;
    for (const name of Array.isArray(part.drop) ? part.drop : []) for (const map of [items, schedules]) for (const key of map.keys()) if (key === name || key.split(' ')[1] === name) map.delete(key);
    for (const item of (part.items ?? []) as Part[]) items.set(keyOf(item), item);
    for (const schedule of (part.schedules ?? []) as Array<{ name: string }>) schedules.set(`schedule ${schedule.name}`, schedule);
    for (const need of (part.needs ?? []) as Array<{ secret: string }>) needs.set(need.secret, need);
  }
  const { drop: _drop, ...rest } = last;
  return { ...rest, items: [...items.values()], schedules: [...schedules.values()], needs: [...needs.values()] };
}

/** Models like to write down an API again that they only use, and rarely all of it. When nothing about it is new, the saved one stays as it is. */
async function withoutRepeats(platform: Platform, all: Gathered): Promise<{ all: Gathered; repeats: string[] }> {
  const repeats: string[] = [];
  const items: Part[] = [];
  for (const item of all.items) {
    const old = item.kind === 'api' ? ((await platform.store.definitions.find('api', String(item.spec?.name)))?.spec as Record<string, unknown> | undefined) : undefined;
    const same = (key: string, value: unknown) => stable(value) === stable(old![key]) || (value !== null && typeof value === 'object' && !Object.keys(value).length);
    const known = ([name, now]: [string, unknown]) => {
      const was = (old!.operations as Record<string, Record<string, unknown>>)[name];
      const { path, method } = (now ?? {}) as { path?: unknown; method?: unknown };
      return was && (path === undefined || path === was.path) && (method === undefined || method === was.method);
    };
    const repeated = old && Object.entries(item.spec!).every(([key, value]) => key === 'name' || key === 'description' || (key === 'operations' ? Object.entries((value ?? {}) as object).every(known) : same(key, value)));
    if (repeated) repeats.push(keyOf(item));
    else items.push(item);
  }
  return { all: { ...all, items }, repeats };
}

const everything = async (platform: Platform): Promise<Plan['items']> =>
  (await Promise.all(KINDS.map(async (kind) => (await platform.store.definitions.list(kind)).map(({ spec }) => ({ kind, spec: spec as unknown as Record<string, unknown> }))))).flat();

/** Reading is allowed after outside text anyway. Asking a person about it would only hold up the work. */
function needsLeave(platform: Platform, items: Plan['items'], name: string): boolean {
  const [, api, id] = /^api:([^/*]+)\/([^*]+)$/.exec(name) ?? [];
  if (api) {
    const found = items.find(({ kind, spec }) => kind === 'api' && spec.name === api);
    const operation = found && (DEFINITIONS.api.parse(found.spec) as Api).operations[id!];
    return !operation || isDestructive(operation) || !isRead(operation);
  }
  if (/[:*]/.test(name)) return true;
  const tool = platform.tools.describe().find((each) => each.name === name);
  return Boolean(tool && (tool.destructive || !tool.reads));
}

/** Definitions can be right one by one and still not do what was asked. Says what is missing, and drops what changes nothing. */
async function complete(platform: Platform, plan: Plan): Promise<Plan> {
  const { definitions } = platform.store;
  const problems: string[] = [];
  const items: Plan['items'] = [];
  const saved = await everything(platform);
  for (const given of plan.items) {
    const { kind } = given;
    const spec = kind === 'workflow' && Array.isArray(given.spec.afterOutside) ? { ...given.spec, afterOutside: given.spec.afterOutside.filter((name) => needsLeave(platform, [...plan.items, ...saved], String(name))) } : given.spec;
    const item = { kind, spec };
    const old = await definitions.find(kind, String(spec.name));
    if (old && stable(old.spec) === stable(DEFINITIONS[kind].parse(spec))) continue;
    if (old && kind === 'api') {
      const lost = Object.keys((old.spec as Api).operations).filter((name) => !Object.hasOwn((spec.operations ?? {}) as object, name));
      if (lost.length) problems.push(`api "${old.name}" is there already, and yours loses ${lost.join(', ')}. Leave it out of "items" if nothing about it has to change. Otherwise hand in all of it`);
    }
    items.push(item);
  }
  for (const { kind, spec } of items) {
    if (kind !== 'agent') continue;
    const name = JSON.stringify(String(spec.name));
    const users = [...items.filter((other) => other.spec !== spec), ...saved.filter((other) => other.kind !== 'agent' || other.spec.name !== spec.name)];
    for (const api of new Set([...saved, ...items].filter((other) => other.kind === 'api').map((other) => String(other.spec.name)))) {
      const speaks = new RegExp(`\\b${api}["']? api\\b|\\bapi:? ["']?${api}\\b`, 'i').test(String(spec.instructions));
      if (speaks && !JSON.stringify([spec.tools, items.filter((other) => other.kind === 'workflow').map((other) => ({ ...other.spec, afterOutside: [] }))]).includes(`"api:${api}/`)) problems.push(`The agent ${name} is told to use the API "${api}", but has no tool from it. Add what it needs to its "tools", such as "api:${api}/*"`);
    }
    if (!users.some((other) => JSON.stringify(other.spec).includes(name))) problems.push(`Nothing uses the agent ${name}, so it would never start. Add a workflow, such as {"kind":"workflow","spec":{"name":${JSON.stringify(`${String(spec.name)}-run`.slice(0, 63))},"pattern":{"type":"single","agent":${name}}}}`);
  }
  if (plan.starts === 'schedule' && !plan.schedules.length) problems.push('You say that a schedule starts it, but "schedules" is empty. Add {"name":...,"workflow":...,"cron":...,"timezone":...}');
  if (plan.starts === 'monitor' && !items.some(({ kind }) => kind === 'monitor')) problems.push('You say that a monitor starts it, but there is none in "items"');
  if (!items.length && !plan.schedules.length) problems.push('There is nothing new in this');
  if (problems.length) throw invalid(`Not saved yet, something is missing:\n${problems.join('\n')}`);
  return { ...plan, items };
}

const DIFFERS = 'This may not do yet what was asked for';
const CHECKER = AgentSchema.parse({
  name: 'checker',
  description: 'Compares what was built with what was asked for',
  instructions: `Someone asked for something in plain words, and it was built as definitions for this platform. Does it do what was asked for?

The form of the definitions has been checked and is right. A schedule holds when it runs (cron, timezone) and which workflow, and nothing else. So never ask for other fields: look only at what it does.

Go through the request part by part:
- What sets it off? Times and days need a schedule that says the same. Watching something needs a monitor.
- Where does it get what it works with? An agent can only use what is in its "tools", or what an earlier step hands it.
- What does it have to do, pick out, add up or put in order? The instructions have to say so.
- What has to come out, and in which form?

Name only what was asked for and is missing or wrong, each in one sentence that says what to change. Leave out what could merely be nicer. If nothing is missing, give an empty list.`,
  output: { type: 'json', schema: { type: 'object', properties: { missing: { type: 'array', items: { type: 'string' } } }, required: ['missing'], additionalProperties: false } },
  skills: [],
  maxSteps: 1,
});

/** Has the wish and the work compared with fresh eyes. */
async function compare(ctx: RunContext, frame: Frame, builder: Agent | null, plan: Plan): Promise<string[]> {
  try {
    const result = await runAgent(ctx, {
      agent: { ...CHECKER, ...(builder?.model ? { model: builder.model } : {}) },
      frame: { ...frame, path: `${frame.path}/compare`, depth: frame.depth + 1 },
      prompt: `What was asked for:\n${String(ctx.run.input)}\n\nWhat was built:\n${JSON.stringify({ starts: plan.starts, items: plan.items, schedules: plan.schedules }, null, 1)}`,
      outside: false,
    });
    return (result.data as { missing: string[] }).missing.slice(0, 8);
  } catch (error) {
    // Whether it fits stays open then. That's no reason to hold it back.
    if (error instanceof AppError && error.code === 'bad_output') return [];
    throw error;
  }
}

/**
 * Models often write a form's "required" into its "properties". A list can't be a property, so what
 * was meant is certain, and it is put where it belongs instead of being sent back again and again.
 */
export function mended(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(mended);
  if (!value || typeof value !== 'object') return value;
  const all = Object.fromEntries(Object.entries(value).map(([key, part]) => [key, mended(part)]));
  const { properties } = all;
  if (!properties || typeof properties !== 'object' || !Array.isArray((properties as { required?: unknown }).required)) return all;
  const { required, ...rest } = properties as Record<string, unknown>;
  const names = [...(Array.isArray(all.required) ? all.required : []), ...(required as unknown[])];
  return { ...all, properties: rest, required: [...new Set(names)].filter((name) => typeof name === 'string' && Object.hasOwn(rest, name)) };
}

export async function checkPlan(platform: Platform, input: unknown): Promise<Plan> {
  const parsed = PlanSchema.safeParse(mended(input));
  if (!parsed.success) throw invalid(parsed.error.issues.slice(0, 10).map((issue) => `${issue.path.join('.')}: ${issue.message}`).join('; '));
  const plan = parsed.data;
  const { definitions, secrets } = platform.store;
  const problems: string[] = [];
  for (const [index, { kind, spec }] of plan.items.entries()) {
    const others = plan.items.filter((_, other) => other !== index);
    for (const problem of await definitions.check(kind, spec, others as Draft[])) problems.push(`${kind} "${String(spec.name ?? '?')}" ${problem.at}: ${problem.message}`);
  }
  const workflows = new Set([...(await definitions.list('workflow')).map(({ name }) => name), ...plan.items.filter(({ kind }) => kind === 'workflow').map(({ spec }) => String(spec.name))]);
  for (const schedule of plan.schedules) {
    if (!workflows.has(schedule.workflow)) problems.push(`schedule "${schedule.name}": ${notThere('workflow', schedule.workflow, workflows)}. Put it into "items", together with its agents, or put "schedule ${schedule.name}" into "drop"`);
    try {
      nextTimes(schedule.cron, schedule.timezone);
    } catch (error) {
      problems.push(`schedule "${schedule.name}": ${errorMessage(error)}`);
    }
  }
  if (problems.length) throw invalid(`Not saved yet, something is wrong:\n${problems.slice(0, 30).join('\n')}`);
  // Name every key that is used but not there, also those the model forgot to mention.
  const saved = new Set((await secrets.names()).map(({ name }) => name));
  const used = new Set([...JSON.stringify(plan.items).matchAll(/\{\{\s*secrets\.([A-Z0-9_]+)\s*\}\}/g)].map((match) => match[1]!));
  const needs = [...used].filter((name) => !saved.has(name)).map((secret) => plan.needs.find((need) => need.secret === secret) ?? { secret, why: 'Used by one of the APIs' });
  return { ...plan, needs };
}

const BUILDER = AgentSchema.parse({
  name: 'builder',
  instructions: `You turn a wish in plain words into something that runs on this platform.

First look at what is there with platform.find. When the wish needs an API you don't know well, look up its documentation, so that addresses, parameters and limits are right.
Then hand in the finished definitions with platform.submit, and say in "starts" what sets them off. Don't describe them in text, and don't ask anything: settle open points in the way that fits the wish best, and name them in the summary.
Give an agent every tool its work needs: when a list only has ids, also the one that turns them into names. Keep it as small as the wish allows, and leave work that one agent can do to one agent. When the wish changes something that exists, hand in the whole changed definition under the same name.

${GUIDE}`,
  tools: ['platform.find', 'platform.submit', 'web.search', 'web.fetch'],
  skills: [],
  maxSteps: 30,
  contextTokens: 150_000,
});

const FLOW = WorkflowSchema.parse({ name: 'builder', description: 'Builds workflows from plain words', pattern: { type: 'single', agent: 'builder' }, exposeAsModel: false, limits: { maxModelCalls: 60, maxToolCalls: 100, timeoutMs: 3_600_000 } });

/** Makes workflows from a description in plain words. The work is an ordinary run, so it can be followed like any other. */
export class Builder {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  async start(wish: string, options: { by: string; save: boolean; model?: string }): Promise<Run> {
    if (!wish.trim()) throw invalid('Say what it should do');
    const bundle: Bundle = { workflow: FLOW, agents: { builder: { ...BUILDER, ...(options.model ? { model: options.model } : {}) } }, workflows: {}, apis: {}, abilities: {}, mcpServers: {}, skills: {} };
    const { run } = await this.platform.runs.start({ bundle: { bundle, hash: sha256(stable(bundle)), version: null }, input: wish, trigger: 'builder', metadata: { save: options.save }, priority: 2, by: options.by });
    return run;
  }

  /** What the builder handed in. */
  async plan(runId: string): Promise<{ plan: Plan; outside: boolean } | undefined> {
    const calls = await this.platform.store.tools.list(runId);
    const done = calls.filter((call) => call.tool === 'platform.submit' && call.status === 'succeeded').at(-1);
    return done && { plan: done.data as Plan, outside: calls.some((call) => call.outside) };
  }

  /** Called when a builder's run has ended. */
  async finished(run: Run): Promise<void> {
    if (run.trigger !== 'builder' || run.status !== 'succeeded' || !run.metadata.save) return;
    const found = await this.plan(run.id);
    if (!found) return;
    // A page the builder read could have talked it into sending things somewhere else, or into
    // loosening the protection. So such changes are saved only by a person.
    if (found.outside) {
      const known = new Set(hosts({ items: await everything(this.platform) }));
      const strange = hosts(found.plan).filter((host) => !known.has(host) && !String(run.input).toLowerCase().includes(host));
      const loose = found.plan.items.filter(({ spec }) => Array.isArray(spec.afterOutside) && spec.afterOutside.length).map(({ spec }) => String(spec.name));
      if (strange.length || loose.length) {
        await this.platform.store.runs.addEvent(run.id, 'builder.waits', { hosts: strange, loosens: loose });
        return;
      }
    }
    await this.save(run.id, run.createdBy);
  }

  async save(runId: string, by: string): Promise<{ saved: Array<{ kind: string; name: string; version: number }>; schedules: string[]; needs: Plan['needs'] }> {
    const run = await this.platform.store.runs.get(runId);
    if (run.trigger !== 'builder') throw invalid('This run built nothing');
    const found = await this.plan(runId);
    if (!found) throw conflict('Nothing was handed in');
    const plan = await checkPlan(this.platform, found.plan);
    const saved = await this.platform.store.definitions.saveAll(plan.items as Draft[], by);
    const existing = await this.platform.store.schedules.list();
    for (const schedule of plan.schedules) {
      const old = existing.find((each) => each.name === schedule.name);
      // With nothing else to go by, the agents get the wish in the words of whoever had it. A schedule
      // has nothing to fill a {{...}} with, so that counts as nothing.
      const blank = schedule.input === '' || stable(schedule.input) === '{}' || /\{\{/.test(stable(schedule.input) ?? '');
      await this.platform.schedules.save({ ...schedule, ...(blank ? { input: `This was asked for:\n${String(run.input)}\n\nIt is time. Do it now, once.` } : {}), id: old?.id, enabled: true, skipIfRunning: true, createdBy: by });
    }
    const result = { saved, schedules: plan.schedules.map(({ name }) => name), needs: plan.needs };
    await this.platform.store.runs.addEvent(runId, 'builder.saved', result);
    await this.platform.store.audit.add(by, 'build', runId, { saved: saved.map(({ kind, name }) => `${kind} ${name}`) });
    return result;
  }
}

/** Every address a plan would talk to. */
export function hosts(plan: Pick<Plan, 'items'>): string[] {
  const found = new Set<string>();
  for (const [, address] of JSON.stringify(plan.items).matchAll(/"(?:baseUrl|url|notifyUrl)":\s*"([^"]+)"/g)) {
    try {
      found.add(new URL(address!).hostname.toLowerCase());
    } catch {
      throw new AppError('invalid_request', `"${address}" is not an address`);
    }
  }
  return [...found];
}
