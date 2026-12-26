import { Cron } from 'croner';
import type { Monitor } from '../definitions/schema.ts';
import { lookup, splitPath, test } from '../definitions/expression.ts';
import { render } from '../definitions/template.ts';
import { AppError, errorMessage } from '../errors.ts';
import { http } from '../net/http.ts';
import type { Platform } from '../platform.ts';
import { redactText, truncate } from '../redact.ts';
import { contentHash, type MonitorState } from '../store/records.ts';
import { asData } from './hooks.ts';
import { decodeEntities, readPage } from '../tools/web/page.ts';
import { RunContext } from '../engine/context.ts';
import type { Tool } from '../engine/tool.ts';

const REMEMBER = 2_000;
const RECENT = 50;

/** What one look at the source found. */
export interface Reading {
  ok: boolean;
  status: number | null;
  latencyMs: number;
  value: unknown;
  message?: string;
}

export interface MonitorEvent {
  reason: 'new' | 'change' | 'condition' | 'failure' | 'recovery';
  item?: unknown;
}

const empty = (): MonitorState => ({ seen: [], primed: false, failures: 0, down: false, conditionHeld: false, checks: 0, responses: 0, recent: [] });

/**
 * Decides what a reading means. Has no side effects, so every case can be tested:
 * the same item never counts twice, and the first look only learns what is normal.
 */
export function judge(monitor: Monitor, before: MonitorState, reading: Reading, now = Date.now()): { state: MonitorState; events: MonitorEvent[] } {
  const state: MonitorState = {
    ...before,
    checks: before.checks + 1,
    lastCheckAt: now,
    lastOk: reading.ok,
    lastMessage: reading.message,
    latencyMs: reading.latencyMs,
    failures: reading.ok ? 0 : before.failures + 1,
    recent: [...before.recent, { at: now, ok: reading.ok, latencyMs: reading.latencyMs, ...(reading.message ? { message: reading.message } : {}) }].slice(-RECENT),
  };
  const scope = { value: reading.value, previous: before.value ?? null, ok: reading.ok, status: reading.status, latencyMs: reading.latencyMs, failures: state.failures };
  const passes = (extra: object = {}) => !monitor.when || test(monitor.when, { ...scope, ...extra });
  let events: MonitorEvent[] = [];

  if (monitor.on === 'failure') {
    if (!reading.ok && !before.down && state.failures >= monitor.failures) {
      state.down = true;
      events = [{ reason: 'failure' }];
    } else if (reading.ok && before.down) {
      state.down = false;
      if (monitor.onRecovery) events = [{ reason: 'recovery' }];
    }
    if (reading.ok) state.value = reading.value;
    return { state, events: passes() ? events : [] };
  }
  // A failed look says nothing about what it was meant to see.
  if (!reading.ok) return { state, events: [] };

  if (monitor.on === 'condition') {
    const holds = passes();
    if (holds && !before.conditionHeld) events = [{ reason: 'condition' }];
    state.conditionHeld = holds;
  } else if (monitor.on === 'change') {
    const hash = contentHash(reading.value ?? null);
    if (before.primed && hash !== before.hash && passes()) events = [{ reason: 'change' }];
    state.hash = hash;
  } else {
    const items = Array.isArray(reading.value) ? reading.value : reading.value === null || reading.value === undefined ? [] : [reading.value];
    const seen = new Set(before.seen);
    const fresh: unknown[] = [];
    for (const item of items) {
      const key = contentHash(keyOf(item, monitor.itemKey));
      if (seen.has(key)) continue;
      seen.add(key);
      state.seen = [...state.seen, key];
      if (before.primed && passes({ item })) fresh.push(item);
    }
    state.seen = state.seen.slice(-REMEMBER);
    events = fresh.map((item) => ({ reason: 'new', item }));
  }
  state.value = trimmed(reading.value);
  state.primed = true;
  return { state, events };
}

function keyOf(item: unknown, field?: string): unknown {
  if (!item || typeof item !== 'object') return item;
  if (field) return lookup(item, splitPath(field)) ?? item;
  const record = item as Record<string, unknown>;
  return record.id ?? record.guid ?? record.key ?? record.url ?? record.link ?? item;
}

/** The last value is kept to compare with. A huge one is kept by its beginning only. */
const trimmed = (value: unknown) => ((JSON.stringify(value)?.length ?? 0) > 200_000 ? truncate(JSON.stringify(value), 20_000) : value);

export const nextCheck = (monitor: Monitor, from = Date.now()): number =>
  typeof monitor.every === 'number' ? from + monitor.every * 1_000 : (new Cron(monitor.every, { timezone: monitor.timezone, paused: true }).nextRun(new Date(from))?.getTime() ?? from + 86_400_000);

export class Monitors {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  /** Gives every monitor its next time, and forgets those that are gone or switched off. */
  async sync(): Promise<void> {
    const { definitions, monitorTimers } = this.platform.store;
    const [saved, timers] = await Promise.all([definitions.list('monitor'), monitorTimers.all()]);
    const wanted = new Set(saved.filter(({ spec }) => spec.enabled).map(({ name }) => name));
    await Promise.all([...timers.keys()].filter((name) => !wanted.has(name)).map((name) => monitorTimers.clear(name)));
    await Promise.all([...wanted].filter((name) => !timers.has(name)).map((name) => monitorTimers.set(name, Date.now())));
  }

  /** Checks everything that is due. */
  async tick(): Promise<number> {
    const { store, log } = this.platform;
    const due = await store.monitorTimers.take(120_000);
    await Promise.all(
      due.map(async (name) => {
        const found = await store.definitions.find('monitor', name);
        if (!found?.spec.enabled) return store.monitorTimers.clear(name);
        try {
          await this.check(found.spec);
        } catch (error) {
          log('warn', 'A monitor could not be checked', { monitor: name, error: errorMessage(error) });
        }
        await store.monitorTimers.set(name, nextCheck(found.spec));
      }),
    );
    return due.length;
  }

  /** One look, and a response when there is something to respond to. */
  async check(monitor: Monitor, options: { dryRun?: boolean } = {}): Promise<{ reading: Reading; events: MonitorEvent[]; runs: string[] }> {
    const { store, telemetry, log } = this.platform;
    const reading = await this.look(monitor);
    const before = (await store.monitorStates.find(monitor.name)) ?? empty();
    const { state, events } = judge(monitor, before, reading);
    if (options.dryRun) return { reading, events, runs: [] };
    telemetry.checks.add(1, { monitor: monitor.name, ok: reading.ok });

    const runs: string[] = [];
    const resting = before.lastResponseAt !== undefined && Date.now() - before.lastResponseAt < monitor.cooldownMs;
    // Good news is never held back, or a service would look broken for longer than it was.
    const due = events.filter((event) => !resting || event.reason === 'recovery' || event.reason === 'new').slice(0, monitor.maxPerCheck);
    if (events.length > due.length) log('info', 'A monitor held back some events', { monitor: monitor.name, held: events.length - due.length });
    for (const event of due) {
      const details = {
        monitor: monitor.name,
        reason: event.reason,
        at: new Date().toISOString(),
        ...(event.item === undefined ? { value: state.value ?? reading.value ?? null, previous: before.value ?? null } : { item: event.item }),
        ok: reading.ok,
        status: reading.status,
        latencyMs: reading.latencyMs,
        failures: state.failures,
        ...(reading.message ? { message: reading.message } : {}),
      };
      const { run } = await this.platform.runs.start({
        workflow: monitor.respond.workflow,
        agent: monitor.respond.agent,
        input: asData(render(monitor.respond.input, { event: details })),
        trigger: 'monitor',
        triggerRef: monitor.name,
        outside: true,
        priority: 2,
        by: `monitor ${monitor.name}`,
      });
      runs.push(run.id);
    }
    if (runs.length) {
      state.lastResponseAt = Date.now();
      state.lastRunId = runs.at(-1);
      state.responses += runs.length;
    }
    await store.monitorStates.put(monitor.name, state);
    return { reading, events, runs };
  }

  private async look(monitor: Monitor): Promise<Reading> {
    const started = Date.now();
    const secrets = await this.platform.store.secrets.all();
    const known = Object.values(secrets);
    try {
      const reading = await this.read(monitor, secrets);
      const value = monitor.select && reading.ok ? lookup(reading.value, splitPath(monitor.select)) : reading.value;
      if (monitor.select && reading.ok && value === undefined) return { ...reading, ok: false, value: null, latencyMs: Date.now() - started, message: `There is no "${monitor.select}" in the answer` };
      return { ...reading, value: JSON.parse(redactText(JSON.stringify(value ?? null), known)) as unknown, latencyMs: Date.now() - started };
    } catch (error) {
      return { ok: false, status: null, value: null, latencyMs: Date.now() - started, message: redactText(errorMessage(error), known).slice(0, 500) };
    }
  }

  private async read(monitor: Monitor, secrets: Record<string, string>): Promise<Omit<Reading, 'latencyMs'>> {
    const { source } = monitor;
    if (source.type === 'tool') return this.useTool(monitor, source.tool, source.args);
    const headers = source.type === 'http' ? Object.fromEntries(Object.entries(source.headers).map(([name, value]) => [name, render(value, { secrets })])) : {};
    const reply = await http(this.platform.guard, {
      url: source.url,
      method: source.type === 'http' ? source.method : 'GET',
      headers,
      body: source.type === 'http' ? source.body : undefined,
      timeoutMs: source.timeoutMs,
      maxBytes: 3_000_000,
    });
    const text = reply.body.toString('utf8');
    if (source.type === 'feed') {
      if (reply.status >= 400) return { ok: false, status: reply.status, value: null, message: `HTTP ${reply.status}` };
      return { ok: true, status: reply.status, value: readFeed(text) };
    }
    const wanted = source.expectStatus.length ? source.expectStatus.includes(reply.status) : reply.status >= 200 && reply.status < 400;
    const holds = !source.expectText || text.includes(source.expectText);
    const message = !wanted ? `HTTP ${reply.status}` : !holds ? `The page doesn't hold "${source.expectText}"` : undefined;
    let value: unknown;
    if (/json/i.test(reply.headers['content-type'] ?? '')) {
      try {
        value = JSON.parse(text);
      } catch {
        value = text;
      }
    } else value = /html/i.test(reply.headers['content-type'] ?? '') ? readPage(text, reply.url).text : text;
    return { ok: wanted && holds, status: reply.status, value, message };
  }

  /** Uses any tool as a source. Outside a run it can only be one that reads. */
  private async useTool(monitor: Monitor, name: string, args: Record<string, unknown>): Promise<Omit<Reading, 'latencyMs'>> {
    const { store } = this.platform;
    const { bundle } = await store.definitions.bundle(monitor.respond.workflow ? { workflow: monitor.respond.workflow } : { agent: monitor.respond.agent! }, [name]);
    const ctx = new RunContext({
      run: { id: `monitor-${monitor.name}`, limits: {}, priority: 0, metadata: {}, modelCalls: 0, toolCalls: 0, inputTokens: 0, outputTokens: 0, costUsd: 0, workflow: monitor.name } as never,
      bundle,
      services: this.platform,
      signal: AbortSignal.timeout(110_000),
      secrets: await store.secrets.all(),
    });
    const [tool] = (await this.platform.tools.resolve(ctx, [name])) as [Tool | undefined];
    if (!tool) throw new AppError('invalid_request', `There is no tool "${name}"`);
    if (!tool.reads) throw new AppError('invalid_request', `"${name}" changes something, so it can't be used to watch`);
    const root = this.platform.telemetry.root(ctx.run.id, '00-0-0-00');
    const output = await tool.run(args, { ctx, frame: { path: 'check', node: 'check', workflow: bundle.workflow, span: root, depth: 0 }, agent: null, outside: false, signal: ctx.signal });
    return { ok: !output.failed, status: null, value: output.data ?? output.text, ...(output.failed ? { message: output.text.slice(0, 500) } : {}) };
  }
}

/** Reads RSS and Atom. */
export function readFeed(xml: string): Array<{ id: string; title: string; link: string; at: string; summary: string }> {
  const text = (part: string, ...tags: string[]) => {
    for (const tag of tags) {
      const found = new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)</${tag}>`, 'i').exec(part)?.[1];
      if (found !== undefined) return decodeEntities(found.replace(/^\s*<!\[CDATA\[([\s\S]*?)\]\]>\s*$/, '$1')).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
    }
    return '';
  };
  const parts = [...xml.matchAll(/<(item|entry)(?:\s[^>]*)?>([\s\S]*?)<\/\1>/gi)].map((match) => match[2]!);
  if (!parts.length && !/<(rss|feed|rdf:RDF)[\s>]/i.test(xml)) throw new AppError('invalid_feed', 'This is not an RSS or Atom feed');
  return parts.map((part) => {
    const link = text(part, 'link') || decodeEntities(/<link[^>]*href="([^"]+)"/i.exec(part)?.[1] ?? '');
    return { id: text(part, 'guid', 'id') || link || text(part, 'title'), title: text(part, 'title'), link, at: text(part, 'pubDate', 'published', 'updated', 'dc:date'), summary: text(part, 'description', 'summary', 'content').slice(0, 2_000) };
  });
}
