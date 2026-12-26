import { createCipheriv, createDecipheriv, createHash, createHmac, randomBytes, scryptSync } from 'node:crypto';
import { AppError, conflict, invalid, notFound } from '../errors.ts';
import { newApiKey, newId, sha256 } from '../ids.ts';
import { pairs, parse, script, type Kv } from '../kv/client.ts';
import type { RunStatus } from './runs.ts';

// ---------------------------------------------------------------- tool calls

export interface ToolRecord {
  key: string;
  node: string;
  agent: string | null;
  tool: string;
  args: unknown;
  status: 'started' | 'succeeded' | 'failed';
  result?: string;
  data?: unknown;
  /** The result holds text from outside. */
  outside?: boolean;
  maybeDone?: boolean;
  error?: string;
  startedAt: number;
  finishedAt?: number;
}

const BEGIN = script(`
local found = redis.call('HGET', KEYS[1], ARGV[1])
if found then return found end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
return false
`);

/** One entry per tool call, so a resumed run never does the same thing twice. */
export class ToolJournal {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }

  /** Returns the earlier record when this call was already started. */
  async begin(runId: string, record: Omit<ToolRecord, 'status' | 'startedAt'>): Promise<ToolRecord | undefined> {
    const fresh: ToolRecord = { ...record, status: 'started', startedAt: Date.now() };
    const found = await this.kv.run<string | null>(BEGIN, [this.kv.key('tools', runId)], [record.key, JSON.stringify(fresh)]);
    return parse<ToolRecord>(found);
  }

  async finish(runId: string, record: ToolRecord): Promise<void> {
    await this.kv.cmd('HSET', this.kv.key('tools', runId), record.key, JSON.stringify({ ...record, finishedAt: Date.now() }));
  }

  async forget(runId: string, key: string): Promise<void> {
    await this.kv.cmd('HDEL', this.kv.key('tools', runId), key);
  }

  async list(runId: string): Promise<ToolRecord[]> {
    const rows = await this.kv.cmd<string[]>('HVALS', this.kv.key('tools', runId));
    return rows.map((row) => JSON.parse(row) as ToolRecord).sort((a, b) => a.startedAt - b.startedAt);
  }
}

/** Results that must stay the same when a step is run again after a pause or a crash, such as what a model answered. */
export class Memo {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }
  async read<T>(runId: string, key: string): Promise<{ value: T } | undefined> {
    return parse<{ value: T }>(await this.kv.cmd<string | null>('HGET', this.kv.key('memo', runId), key));
  }
  async write(runId: string, key: string, value: unknown): Promise<void> {
    await this.kv.cmd('HSET', this.kv.key('memo', runId), key, JSON.stringify({ value: value ?? null }));
  }
  async forget(runId: string, key: string): Promise<void> {
    await this.kv.cmd('HDEL', this.kv.key('memo', runId), key);
  }
}

// ----------------------------------------------------------------- questions

/** Something only a person may settle, because a rule or a step says so. */
export interface Question {
  id: string;
  /** Short code for answering from a chat: `yes 7k2m9q`. */
  code: string;
  runId: string;
  workflow: string;
  interruptId: string;
  kind: 'tool' | 'step';
  node: string;
  agent: string | null;
  title: string;
  details: string | null;
  options: Array<{ id: string; description: string }>;
  tool: string | null;
  args: unknown;
  createdAt: number;
  /** After this the model decides. */
  expiresAt: number | null;
  answer: Answer | null;
}

export interface Answer {
  /** For a tool: `allow` or `deny`. For a step: the option's id. `decide` hands it to the model. */
  choice: string;
  note?: string;
  args?: unknown;
  by: string;
  at: number;
}

const ANSWER = script(`
local text = redis.call('GET', KEYS[1])
if not text then return 'missing' end
local question = cjson.decode(text)
if type(question.answer) == 'table' then return 'answered' end
redis.call('SET', KEYS[1], ARGV[2], 'KEEPTTL')
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('ZREM', KEYS[3], ARGV[1])
return 'saved'
`);

export class QuestionStore {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }

  async open(input: Omit<Question, 'id' | 'code' | 'createdAt' | 'answer'>): Promise<Question> {
    const id = `q_${sha256(`${input.runId}/${input.interruptId}`).slice(0, 24)}`;
    const existing = await this.find(id);
    if (existing) return existing;
    const question: Question = { ...input, id, code: id.slice(2, 8), createdAt: Date.now(), answer: null };
    await this.kv.cmd('SET', this.kv.key('question', id), JSON.stringify(question));
    await this.kv.cmd('ZADD', this.kv.key('questions'), question.createdAt, id);
    await this.kv.cmd('SADD', this.kv.key('run-questions', input.runId), id);
    if (question.expiresAt) await this.kv.cmd('ZADD', this.kv.key('questions:due'), question.expiresAt, id);
    return question;
  }

  async find(id: string): Promise<Question | undefined> {
    return parse<Question>(await this.kv.cmd<string | null>('GET', this.kv.key('question', id)));
  }

  async byCode(code: string): Promise<Question | undefined> {
    return (await this.pending()).find((question) => question.code === code.toLowerCase());
  }

  async pending(): Promise<Question[]> {
    const ids = await this.kv.cmd<string[]>('ZRANGE', this.kv.key('questions'), 0, 499);
    const found = await Promise.all(ids.map((id) => this.find(id)));
    return found.filter((question): question is Question => Boolean(question && !question.answer));
  }

  /** Is there an answer that the run hasn't picked up yet? */
  async answeredSince(runId: string): Promise<boolean> {
    return (await this.kv.cmd<number>('DEL', this.kv.key('run-answered', runId))) > 0;
  }

  async openFor(runId: string): Promise<Question[]> {
    return (await this.forRun(runId)).filter((question) => !question.answer);
  }

  async forRun(runId: string): Promise<Question[]> {
    const ids = await this.kv.cmd<string[]>('SMEMBERS', this.kv.key('run-questions', runId));
    const found = await Promise.all(ids.map((id) => this.find(id)));
    return found.filter((question): question is Question => Boolean(question)).sort((a, b) => a.createdAt - b.createdAt);
  }

  async answer(id: string, answer: Omit<Answer, 'at'>): Promise<Question> {
    const question = await this.find(id);
    if (!question) throw notFound('The question');
    const allowed = [...question.options.map((option) => option.id), 'decide'];
    if (!allowed.includes(answer.choice)) throw invalid(`Answer with one of: ${allowed.join(', ')}`);
    const answered: Question = { ...question, answer: { ...answer, at: Date.now() } };
    const reply = await this.kv.run<string>(
      ANSWER,
      [this.kv.key('question', id), this.kv.key('questions'), this.kv.key('questions:due')],
      [id, JSON.stringify(answered)],
    );
    if (reply === 'missing') throw notFound('The question');
    if (reply === 'answered') throw conflict('Someone already answered this');
    await this.kv.cmd('SET', this.kv.key('run-answered', question.runId), 1, 'EX', 7 * 86_400);
    return answered;
  }

  async overdue(): Promise<string[]> {
    return this.kv.cmd<string[]>('ZRANGEBYSCORE', this.kv.key('questions:due'), '-inf', Date.now(), 'LIMIT', 0, 50);
  }

  /** Drops open questions of a run that ended without them. */
  async close(runId: string): Promise<void> {
    const ids = await this.kv.cmd<string[]>('SMEMBERS', this.kv.key('run-questions', runId));
    if (ids.length) await Promise.all([this.kv.cmd('ZREM', this.kv.key('questions'), ...ids), this.kv.cmd('ZREM', this.kv.key('questions:due'), ...ids)]);
  }

  async keys(runId: string): Promise<string[]> {
    const ids = await this.kv.cmd<string[]>('SMEMBERS', this.kv.key('run-questions', runId));
    return [this.kv.key('run-questions', runId), ...ids.map((id) => this.kv.key('question', id))];
  }
}

// ------------------------------------------------------------------- secrets

/** Tool secrets, encrypted with AES-256-GCM under a key made from ORCH_SECRET. */
export class SecretStore {
  private readonly kv: Kv;
  private readonly key: Buffer;
  constructor(kv: Kv, master: string) {
    this.kv = kv;
    this.key = scryptSync(master, 'anygpt-orchestrator/secrets', 32);
  }

  seal(value: string): string {
    const iv = randomBytes(12);
    const cipher = createCipheriv('aes-256-gcm', this.key, iv);
    const body = Buffer.concat([cipher.update(value, 'utf8'), cipher.final()]);
    return ['v1', iv.toString('base64url'), cipher.getAuthTag().toString('base64url'), body.toString('base64url')].join('.');
  }

  unseal(sealed: string): string {
    const [version, iv, tag, body] = sealed.split('.');
    if (version !== 'v1' || !iv || !tag || body === undefined) throw new AppError('internal_error', 'A saved secret is damaged', 500);
    const decipher = createDecipheriv('aes-256-gcm', this.key, Buffer.from(iv, 'base64url'), { authTagLength: 16 });
    decipher.setAuthTag(Buffer.from(tag, 'base64url'));
    try {
      return Buffer.concat([decipher.update(Buffer.from(body, 'base64url')), decipher.final()]).toString('utf8');
    } catch {
      throw new AppError('internal_error', 'A saved secret could not be read. Was ORCH_SECRET changed?', 500);
    }
  }

  async set(name: string, value: string): Promise<void> {
    if (!/^[A-Z][A-Z0-9_]{0,63}$/.test(name)) throw invalid('Name a secret with capital letters, digits and underscores, such as GITHUB_TOKEN');
    if (!value) throw invalid('The secret is empty');
    await this.kv.cmd('HSET', this.kv.key('secrets'), name, JSON.stringify({ sealed: this.seal(value), updatedAt: Date.now() }));
  }

  async names(): Promise<Array<{ name: string; updatedAt: number }>> {
    const rows = pairs(await this.kv.cmd('HGETALL', this.kv.key('secrets')));
    return Object.entries(rows)
      .map(([name, row]) => ({ name, updatedAt: (JSON.parse(row) as { updatedAt: number }).updatedAt }))
      .sort((a, b) => (a.name < b.name ? -1 : 1));
  }

  async remove(name: string): Promise<void> {
    if (!(await this.kv.cmd<number>('HDEL', this.kv.key('secrets'), name))) throw notFound(`The secret ${name}`);
  }

  /** Every secret in the clear, for filling in tool headers and for masking output. Never leaves the worker. */
  async all(): Promise<Record<string, string>> {
    const rows = pairs(await this.kv.cmd('HGETALL', this.kv.key('secrets')));
    return Object.fromEntries(Object.entries(rows).map(([name, row]) => [name, this.unseal((JSON.parse(row) as { sealed: string }).sealed)]));
  }

  sign(value: string): string {
    return createHmac('sha256', this.key).update(value).digest('base64url');
  }
}

// ------------------------------------------------------------ keys and audit

export type Role = 'viewer' | 'operator' | 'admin';
export interface ApiKey {
  id: string;
  name: string;
  role: Role;
  createdBy: string;
  createdAt: number;
  lastUsedAt?: number;
}

export class KeyStore {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }

  async create(name: string, role: Role, createdBy: string, value = newApiKey()): Promise<{ key: string; record: ApiKey }> {
    const hash = sha256(value);
    const existing = await this.kv.cmd<string | null>('HGET', this.kv.key('keys'), hash);
    if (existing) return { key: value, record: JSON.parse(existing) as ApiKey };
    const record: ApiKey = { id: newId('key'), name, role, createdBy, createdAt: Date.now() };
    await this.kv.cmd('HSET', this.kv.key('keys'), hash, JSON.stringify(record));
    return { key: value, record };
  }

  async verify(value: string): Promise<ApiKey | undefined> {
    return this.byHash(sha256(value));
  }

  async byHash(hash: string): Promise<ApiKey | undefined> {
    const record = parse<ApiKey>(await this.kv.cmd<string | null>('HGET', this.kv.key('keys'), hash));
    if (record) void this.kv.cmd('HSET', this.kv.key('keys:used'), record.id, Date.now()).catch(() => undefined);
    return record;
  }

  async list(): Promise<ApiKey[]> {
    const [rows, used] = await Promise.all([
      this.kv.cmd<string[]>('HVALS', this.kv.key('keys')),
      this.kv.cmd('HGETALL', this.kv.key('keys:used')).then(pairs),
    ]);
    return rows
      .map((row) => JSON.parse(row) as ApiKey)
      .map((record) => ({ ...record, ...(used[record.id] ? { lastUsedAt: Number(used[record.id]) } : {}) }))
      .sort((a, b) => a.createdAt - b.createdAt);
  }

  async revoke(id: string): Promise<void> {
    const rows = pairs(await this.kv.cmd('HGETALL', this.kv.key('keys')));
    const hit = Object.entries(rows).find(([, row]) => (JSON.parse(row) as ApiKey).id === id);
    if (!hit) throw notFound('The key');
    const admins = Object.values(rows).filter((row) => (JSON.parse(row) as ApiKey).role === 'admin');
    if (admins.length === 1 && (JSON.parse(hit[1]) as ApiKey).role === 'admin') throw conflict('This is the last admin key. Create another one first');
    await this.kv.cmd('HDEL', this.kv.key('keys'), hit[0]);
  }
}

export class AuditLog {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }
  async add(actor: string, action: string, target: string, details: Record<string, unknown> = {}): Promise<void> {
    await this.kv.cmd('XADD', this.kv.key('audit'), 'MAXLEN', '~', 50_000, '*', 'e', JSON.stringify({ at: Date.now(), actor, action, target, details }));
  }
  async list(limit = 200, before?: string) {
    const rows = await this.kv.cmd<Array<[string, string[]]>>('XREVRANGE', this.kv.key('audit'), before ? `(${before}` : '+', '-', 'COUNT', limit);
    return rows.map(([id, fields]) => ({ id, ...(JSON.parse(fields[1]!) as { at: number; actor: string; action: string; target: string; details: unknown }) }));
  }
}

// -------------------------------------------------------------------- timers

const TAKE_DUE = script(`
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, ARGV[2])
for _, id in ipairs(ids) do redis.call('ZADD', KEYS[1], ARGV[3], id) end
return ids
`);

/** Things that are due at a time. Whoever takes one holds it for a while, so no two workers do the same. */
export class Timers {
  private readonly kv: Kv;
  private readonly name: string;
  constructor(kv: Kv, name: string) {
    this.kv = kv;
    this.name = name;
  }
  private get key() {
    return this.kv.key('timers', this.name);
  }
  set = (id: string, at: number) => this.kv.cmd('ZADD', this.key, at, id);
  clear = (id: string) => this.kv.cmd('ZREM', this.key, id);
  async at(id: string): Promise<number | null> {
    const score = await this.kv.cmd<string | null>('ZSCORE', this.key, id);
    return score === null ? null : Number(score);
  }
  all = async () => {
    const rows = await this.kv.cmd<string[]>('ZRANGE', this.key, 0, -1, 'WITHSCORES');
    const result = new Map<string, number>();
    for (let i = 0; i < rows.length; i += 2) result.set(rows[i]!, Number(rows[i + 1]));
    return result;
  };
  take(holdMs: number, limit = 20): Promise<string[]> {
    const now = Date.now();
    return this.kv.run<string[]>(TAKE_DUE, [this.key], [now, limit, now + holdMs]);
  }
}

// ------------------------------------------------- small JSON record tables

/** A table of JSON records in one hash. */
export class Table<T> {
  protected readonly kv: Kv;
  protected readonly name: string;
  constructor(kv: Kv, name: string) {
    this.kv = kv;
    this.name = name;
  }
  async put(id: string, record: T): Promise<T> {
    await this.kv.cmd('HSET', this.kv.key(this.name), id, JSON.stringify(record));
    return record;
  }
  async find(id: string): Promise<T | undefined> {
    return parse<T>(await this.kv.cmd<string | null>('HGET', this.kv.key(this.name), id));
  }
  async list(): Promise<T[]> {
    return (await this.kv.cmd<string[]>('HVALS', this.kv.key(this.name))).map((row) => JSON.parse(row) as T);
  }
  async remove(id: string): Promise<boolean> {
    return (await this.kv.cmd<number>('HDEL', this.kv.key(this.name), id)) > 0;
  }
}

export interface Schedule {
  id: string;
  name: string;
  workflow: string;
  cron: string;
  timezone: string;
  input: unknown;
  enabled: boolean;
  skipIfRunning: boolean;
  lastRunId?: string;
  lastError?: string;
  createdBy: string;
  createdAt: number;
}

export interface Hook {
  id: string;
  name: string;
  workflow: string;
  /** How the sender proves who it is. */
  verify: 'github' | 'slack' | 'discord' | 'token';
  sealedSecret: string;
  /** A template that turns the request into the run's input. Text that is JSON becomes data. */
  input: string;
  /** Take only events where this part of the body has this value. */
  only?: { path: string; value: string };
  /** People can answer a run's questions through this app, with `yes 7k2m9q`. */
  answers?: boolean;
  enabled: boolean;
  createdBy: string;
  createdAt: number;
}

export interface SandboxRecord {
  id: string;
  runId: string;
  scope: string;
  driver: string;
  state: 'running' | 'paused';
  createdAt: number;
  lastUsedAt: number;
}

export interface Notification {
  id: string;
  runId: string;
  url: string;
  payload: unknown;
  attempt: number;
  createdAt: number;
}

export interface MonitorState {
  /** The last value seen, for `change` and `previous`. */
  value?: unknown;
  hash?: string;
  /** Hashes of items already handled, newest last. */
  seen: string[];
  primed: boolean;
  failures: number;
  down: boolean;
  conditionHeld: boolean;
  lastCheckAt?: number;
  lastOk?: boolean;
  lastMessage?: string;
  latencyMs?: number;
  lastResponseAt?: number;
  lastRunId?: string;
  checks: number;
  responses: number;
  recent: Array<{ at: number; ok: boolean; latencyMs: number; message?: string }>;
}

export interface EvalCase {
  id: string;
  input: unknown;
  checks: EvalCheck[];
}
export type EvalCheck =
  | { type: 'contains' | 'not_contains' | 'equals' | 'matches'; value: string }
  /** Reads `text`, `data`, `input` and `calls`, the tools it used. */
  | { type: 'expression'; value: string }
  /** A model scores the answer from 0 to 10 against this description. */
  | { type: 'judge'; value: string; minScore: number };

/** Examples with checks, for one workflow or one agent. */
export interface EvalSet {
  name: string;
  workflow?: string;
  agent?: string;
  cases: EvalCase[];
  /** Share of cases that must pass. */
  passRate: number;
  updatedBy: string;
  updatedAt: number;
}
export interface EvalResult {
  caseId: string;
  runId: string;
  status: RunStatus | null;
  passed: boolean | null;
  score: number | null;
  costUsd: number;
  ms: number;
  checks: Array<{ type: string; passed: boolean; detail: string }>;
}
export interface EvalRun {
  id: string;
  set: string;
  /** The model that was tried, when it is not the usual one. */
  model: string | null;
  bundleHash: string;
  status: 'running' | 'finished';
  results: EvalResult[];
  passed: boolean | null;
  passRate: number | null;
  costUsd: number;
  createdBy: string;
  createdAt: number;
  finishedAt: number | null;
}

/** Which model an agent with `auto` uses, and why. */
export interface ModelChoice {
  agent: string;
  /** Changes when the agent, its candidates or its tests change. */
  fingerprint: string;
  state: 'testing' | 'ready';
  /** Every candidate, cheapest first. */
  order: string[];
  results: Record<string, { evalRunIds: string[]; passed: boolean | null; passRate: number | null; costUsd: number }>;
  /** How it does in real work since the test. */
  live: Record<string, { good: number; bad: number }>;
  /** Passed the test, but did badly in real work. */
  dropped: string[];
  at: number;
}

/** A lock that only its owner can release, and that frees itself. */
export async function withLock<T>(kv: Kv, name: string, ttlMs: number, work: () => Promise<T>): Promise<T | undefined> {
  const token = randomBytes(12).toString('hex');
  const key = kv.key('lock', name);
  if (!(await kv.cmd('SET', key, token, 'NX', 'PX', ttlMs))) return undefined;
  try {
    return await work();
  } finally {
    await kv.run(UNLOCK, [key], [token]).catch(() => undefined);
  }
}
const UNLOCK = script(`if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0`);

export const contentHash = (value: unknown) => createHash('sha256').update(JSON.stringify(value) ?? 'null').digest('base64url').slice(0, 22);
