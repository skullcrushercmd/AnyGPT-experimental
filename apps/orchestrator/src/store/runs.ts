import type { Database, Queryable } from '../db/pool.ts';
import { AppError, conflict, notFound } from '../errors.ts';
import { newId } from '../ids.ts';
import type { Limits } from '../definitions/schema.ts';
import type { Bundle } from './definitions.ts';

export type RunStatus = 'queued' | 'running' | 'waiting' | 'succeeded' | 'failed' | 'cancelled';
export type Trigger = 'api' | 'web' | 'chat' | 'schedule' | 'webhook' | 'eval' | 'fork';

/** How a worker should enter the graph when it picks the run up. */
export type Resume = { type: 'decisions' } | { type: 'retry' };

export interface Usage {
  modelCalls: number;
  toolCalls: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface Run extends Usage {
  id: string;
  workflow: string;
  workflowVersion: number | null;
  bundleHash: string;
  status: RunStatus;
  input: unknown;
  history: ChatTurn[];
  output: { text: string; data?: unknown } | null;
  error: { code: string; message: string; node?: string } | null;
  limits: Limits;
  trigger: Trigger;
  triggerRef: string | null;
  parentRunId: string | null;
  metadata: Record<string, unknown>;
  attempt: number;
  maxAttempts: number;
  cancelRequested: boolean;
  resume: Resume | null;
  traceparent: string;
  activeMs: number;
  lastSeq: number;
  createdBy: string;
  createdAt: Date;
  startedAt: Date | null;
  finishedAt: Date | null;
}

export interface NewRun {
  workflow: string;
  workflowVersion: number | null;
  bundleHash: string;
  bundle: Bundle;
  input: unknown;
  history?: ChatTurn[];
  limits: Limits;
  trigger: Trigger;
  triggerRef?: string;
  parentRunId?: string;
  metadata?: Record<string, unknown>;
  priority?: number;
  maxAttempts: number;
  maxConcurrent?: number;
  traceparent: string;
  createdBy: string;
  idempotencyKey?: string;
  /** Keep the run out of the queue until its saved state is in place. */
  hold?: boolean;
}

export interface RunEvent {
  runId: string;
  seq: number;
  at: Date;
  type: string;
  node: string | null;
  data: Record<string, unknown>;
}

const COLUMNS = `id, workflow, workflow_version as "workflowVersion", bundle_hash as "bundleHash", status, input, coalesce(history, '[]') as history,
  output, error, limits, trigger, trigger_ref as "triggerRef", parent_run_id as "parentRunId", metadata, attempt,
  max_attempts as "maxAttempts", cancel_requested as "cancelRequested", resume, traceparent, model_calls as "modelCalls",
  tool_calls as "toolCalls", input_tokens as "inputTokens", output_tokens as "outputTokens", cost_usd as "costUsd",
  active_ms as "activeMs", last_seq as "lastSeq", created_by as "createdBy", created_at as "createdAt",
  started_at as "startedAt", finished_at as "finishedAt"`;

const json = (value: unknown) => (value === undefined ? null : JSON.stringify(value));

export class RunStore {
  private readonly db: Database;

  constructor(db: Database) {
    this.db = db;
  }

  async create(run: NewRun, client: Queryable = this.db): Promise<{ run: Run; created: boolean }> {
    await client.query('insert into bundles (hash, bundle) values ($1, $2) on conflict (hash) do nothing', [run.bundleHash, JSON.stringify(run.bundle)]);
    const { rows } = await client.query<Run>(
      `insert into runs (id, workflow, workflow_version, bundle_hash, status, input, history, limits, trigger, trigger_ref, parent_run_id,
         metadata, priority, max_attempts, max_concurrent, traceparent, created_by, idempotency_key, run_after)
       values ($1, $2, $3, $4, 'queued', $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17,
         case when $18 then 'infinity'::timestamptz else now() end)
       on conflict (idempotency_key) do nothing returning ${COLUMNS}`,
      [
        newId('run'),
        run.workflow,
        run.workflowVersion,
        run.bundleHash,
        json(run.input),
        json(run.history ?? []),
        json(run.limits),
        run.trigger,
        run.triggerRef ?? null,
        run.parentRunId ?? null,
        json(run.metadata ?? {}),
        run.priority ?? 0,
        run.maxAttempts,
        run.maxConcurrent ?? null,
        run.traceparent,
        run.createdBy,
        run.idempotencyKey ?? null,
        run.hold ?? false,
      ],
    );
    if (rows[0]) {
      if (!run.hold) await client.query(`select pg_notify('orch_queue', '')`);
      return { run: rows[0], created: true };
    }
    const existing = await client.query<Run>(`select ${COLUMNS} from runs where idempotency_key = $1`, [run.idempotencyKey]);
    if (!existing.rows[0]) throw conflict('The run could not be created. Try again');
    return { run: existing.rows[0], created: false };
  }

  async release(id: string): Promise<void> {
    await this.db.query(`update runs set run_after = now() where id = $1 and status = 'queued'`, [id]);
    await this.db.query(`select pg_notify('orch_queue', '')`);
  }

  async get(id: string): Promise<Run> {
    const { rows } = await this.db.query<Run>(`select ${COLUMNS} from runs where id = $1`, [id]);
    if (!rows[0]) throw notFound('The run');
    return rows[0];
  }

  async bundle(hash: string): Promise<Bundle> {
    const { rows } = await this.db.query<{ bundle: Bundle }>('select bundle from bundles where hash = $1', [hash]);
    if (!rows[0]) throw new AppError('internal_error', 'The definitions this run started with are missing', 500);
    return rows[0].bundle;
  }

  async list(filter: { status?: RunStatus[]; workflow?: string; trigger?: string; triggerRef?: string; before?: string; limit: number }): Promise<Run[]> {
    const { rows } = await this.db.query<Run>(
      `select ${COLUMNS} from runs
       where ($1::text[] is null or status = any($1)) and ($2::text is null or workflow = $2)
         and ($3::text is null or trigger = $3) and ($4::text is null or trigger_ref = $4)
         and ($5::text is null or (created_at, id) < (select created_at, id from runs where id = $5))
       order by created_at desc, id desc limit $6`,
      [filter.status?.length ? filter.status : null, filter.workflow ?? null, filter.trigger ?? null, filter.triggerRef ?? null, filter.before ?? null, filter.limit],
    );
    return rows;
  }

  /**
   * Takes the next run that is due: new ones first by priority, and runs whose worker died.
   * Claims are taken one at a time, so the per-workflow limit is never passed.
   */
  async claim(worker: string, leaseMs: number): Promise<Run | undefined> {
    return this.db.tx(async (client) => {
      await client.query('select pg_advisory_xact_lock(727274002)');
      const { rows } = await client.query<Run>(
        `update runs set status = 'running', lease_owner = $1, lease_expires_at = now() + $2 * interval '1 millisecond',
           attempt = attempt + 1, started_at = coalesce(started_at, now()), updated_at = now()
         where id = (
           select r.id from runs r
           where ((r.status = 'queued' and r.run_after <= now()) or (r.status = 'running' and r.lease_expires_at < now()))
             and (r.max_concurrent is null or r.status = 'running' or (
               select count(*) from runs o where o.workflow = r.workflow and o.status = 'running') < r.max_concurrent)
           order by (r.status = 'running') desc, r.priority desc, r.run_after, r.id
           for update skip locked limit 1)
         returning ${COLUMNS}`,
        [worker, leaseMs],
      );
      return rows[0];
    });
  }

  /** Extends the lease. `false` means another worker has the run now. */
  async heartbeat(id: string, worker: string, leaseMs: number, activeMs: number): Promise<{ owned: boolean; cancel: boolean }> {
    const { rows } = await this.db.query<{ cancel: boolean }>(
      `update runs set lease_expires_at = now() + $3 * interval '1 millisecond', active_ms = active_ms + $4, updated_at = now()
       where id = $1 and lease_owner = $2 and status = 'running' returning cancel_requested as cancel`,
      [id, worker, leaseMs, activeMs],
    );
    return { owned: rows.length > 0, cancel: rows[0]?.cancel ?? false };
  }

  /** Adds usage and returns the run's totals. */
  async addUsage(id: string, usage: Partial<Usage>): Promise<Usage> {
    const { rows } = await this.db.query<Usage>(
      `update runs set model_calls = model_calls + $2, tool_calls = tool_calls + $3, input_tokens = input_tokens + $4,
         output_tokens = output_tokens + $5, cost_usd = cost_usd + $6, updated_at = now() where id = $1
       returning model_calls as "modelCalls", tool_calls as "toolCalls", input_tokens as "inputTokens", output_tokens as "outputTokens", cost_usd as "costUsd"`,
      [id, usage.modelCalls ?? 0, usage.toolCalls ?? 0, usage.inputTokens ?? 0, usage.outputTokens ?? 0, usage.costUsd ?? 0],
    );
    if (!rows[0]) throw notFound('The run');
    return rows[0];
  }

  /** Ends this worker's turn on the run. Does nothing when the lease was lost. */
  async settle(
    id: string,
    worker: string,
    result:
      | { status: 'succeeded'; output: Run['output']; activeMs: number }
      | { status: 'failed' | 'cancelled'; error: NonNullable<Run['error']>; activeMs: number }
      | { status: 'waiting'; activeMs: number }
      | { status: 'queued'; error: NonNullable<Run['error']>; delayMs: number; activeMs: number },
    client: Queryable = this.db,
  ): Promise<Run | undefined> {
    const finished = result.status !== 'waiting' && result.status !== 'queued';
    const { rows } = await client.query<Run>(
      `update runs set status = $3, output = coalesce($4, output), error = $5, active_ms = active_ms + $6, lease_owner = null, lease_expires_at = null,
         resume = case when $3 = 'queued' then '{"type":"retry"}'::jsonb else null end,
         run_after = case when $3 = 'queued' then now() + $7 * interval '1 millisecond' else run_after end,
         attempt = case when $3 = 'waiting' then 0 else attempt end,
         finished_at = case when $8 then now() else null end, updated_at = now()
       where id = $1 and lease_owner = $2 and status = 'running' returning ${COLUMNS}`,
      [
        id,
        worker,
        result.status,
        'output' in result ? json(result.output) : null,
        'error' in result ? json(result.error) : null,
        result.activeMs,
        'delayMs' in result ? result.delayMs : 0,
        finished,
      ],
    );
    return rows[0];
  }

  /** Puts a waiting or finished run back in the queue. */
  async requeue(id: string, from: RunStatus[], resume: Resume, client: Queryable = this.db): Promise<Run | undefined> {
    const { rows } = await client.query<Run>(
      `update runs set status = 'queued', resume = $3, run_after = now(), attempt = 0, cancel_requested = false, error = null,
         finished_at = null, updated_at = now()
       where id = $1 and status = any($2) returning ${COLUMNS}`,
      [id, from, json(resume)],
    );
    if (rows[0]) await client.query(`select pg_notify('orch_queue', '')`);
    return rows[0];
  }

  /** Cancels at once when nobody is working on it, otherwise asks the worker to stop. */
  async cancel(id: string): Promise<Run> {
    const { rows } = await this.db.query<Run>(
      `update runs set cancel_requested = true, updated_at = now(),
         status = case when status = 'running' then status else 'cancelled' end,
         finished_at = case when status = 'running' then null else now() end,
         error = case when status = 'running' then error else '{"code":"cancelled","message":"The run was cancelled"}'::jsonb end
       where id = $1 and status in ('queued', 'waiting', 'running') returning ${COLUMNS}`,
      [id],
    );
    if (!rows[0]) {
      const run = await this.get(id);
      throw conflict(`The run has already ${run.status === 'cancelled' ? 'been cancelled' : 'finished'}`);
    }
    await this.db.query(`select pg_notify('orch_cancel', $1)`, [id]);
    return rows[0];
  }

  /** Saves an event with the run's next number and tells everyone who follows the run. */
  async addEvent(runId: string, type: string, data: Record<string, unknown> = {}, node: string | null = null, client: Queryable = this.db): Promise<RunEvent> {
    const { rows } = await client.query<RunEvent>(
      `with next as (update runs set last_seq = last_seq + 1 where id = $1 returning last_seq)
       insert into run_events (run_id, seq, type, node, data) select $1, last_seq, $2, $3, $4 from next
       returning run_id as "runId", seq, at, type, node, data`,
      [runId, type, node, JSON.stringify(data)],
    );
    if (!rows[0]) throw notFound('The run');
    await client.query(`select pg_notify('orch_events', $1)`, [`${runId} ${rows[0].seq}`]);
    return rows[0];
  }

  async events(runId: string, after = 0, limit = 1_000): Promise<RunEvent[]> {
    const { rows } = await this.db.query<RunEvent>(
      `select run_id as "runId", seq, at, type, node, data from run_events where run_id = $1 and seq > $2 order by seq limit $3`,
      [runId, after, limit],
    );
    return rows;
  }

  async stats(): Promise<Record<string, unknown>> {
    const [status, day, spend, slow] = await Promise.all([
      this.db.query<{ status: string; count: number }>('select status, count(*)::int as count from runs group by status'),
      this.db.query(
        `select date_trunc('day', created_at) as day, count(*)::int as runs, count(*) filter (where status = 'failed')::int as failed,
           sum(cost_usd) as "costUsd", sum(input_tokens + output_tokens)::float8 as tokens
         from runs where created_at > now() - interval '14 days' group by 1 order by 1`,
      ),
      this.db.query(
        `select workflow, count(*)::int as runs, sum(cost_usd) as "costUsd", sum(input_tokens + output_tokens)::float8 as tokens,
           percentile_cont(0.5) within group (order by active_ms)::float8 as "medianMs"
         from runs where created_at > now() - interval '14 days' group by workflow order by 3 desc, 2 desc limit 20`,
      ),
      this.db.query<{ age: number | null }>(
        `select extract(epoch from now() - min(run_after))::float8 as age from runs where status = 'queued' and run_after <= now()`,
      ),
    ]);
    return {
      byStatus: Object.fromEntries(status.rows.map((row) => [row.status, row.count])),
      days: day.rows,
      workflows: spend.rows,
      oldestQueuedSeconds: slow.rows[0]?.age ?? 0,
    };
  }
}
