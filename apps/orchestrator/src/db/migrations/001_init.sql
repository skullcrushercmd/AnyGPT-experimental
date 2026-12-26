-- Definitions are append-only: every save adds a version, and the head points at the current one.
create table definitions (
  kind text not null,
  name text not null,
  version integer not null,
  spec jsonb not null,
  created_by text not null,
  created_at timestamptz not null default now(),
  primary key (kind, name, version)
);
create table definition_heads (
  kind text not null,
  name text not null,
  version integer not null,
  deleted_at timestamptz,
  updated_at timestamptz not null default now(),
  primary key (kind, name)
);

-- Everything a run needs, frozen when it starts. Shared between runs of the same version.
create table bundles (
  hash text primary key,
  bundle jsonb not null,
  created_at timestamptz not null default now()
);

create table runs (
  id text primary key,
  workflow text not null,
  workflow_version integer,
  bundle_hash text not null references bundles (hash),
  status text not null check (status in ('queued', 'running', 'waiting', 'succeeded', 'failed', 'cancelled')),
  input jsonb,
  history jsonb,
  output jsonb,
  error jsonb,
  limits jsonb not null default '{}',
  max_concurrent integer,
  trigger text not null,
  trigger_ref text,
  parent_run_id text references runs (id) on delete set null,
  metadata jsonb not null default '{}',
  priority integer not null default 0,
  run_after timestamptz not null default now(),
  attempt integer not null default 0,
  max_attempts integer not null default 3,
  lease_owner text,
  lease_expires_at timestamptz,
  cancel_requested boolean not null default false,
  resume jsonb,
  traceparent text not null,
  model_calls integer not null default 0,
  tool_calls integer not null default 0,
  input_tokens bigint not null default 0,
  output_tokens bigint not null default 0,
  cost_usd double precision not null default 0,
  active_ms bigint not null default 0,
  last_seq bigint not null default 0,
  idempotency_key text unique,
  created_by text not null,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz,
  updated_at timestamptz not null default now()
);
create index runs_queue on runs (priority desc, run_after) where status = 'queued';
create index runs_leases on runs (lease_expires_at) where status = 'running';
create index runs_recent on runs (created_at desc, id desc);
create index runs_by_workflow on runs (workflow, created_at desc);
create index runs_by_trigger on runs (trigger, trigger_ref);

create table run_events (
  run_id text not null references runs (id) on delete cascade,
  seq bigint not null,
  at timestamptz not null default now(),
  type text not null,
  node text,
  data jsonb not null default '{}',
  primary key (run_id, seq)
);

-- One row per tool call. A key is never executed twice.
create table tool_calls (
  run_id text not null references runs (id) on delete cascade,
  key text not null,
  node text not null,
  agent text,
  tool text not null,
  args jsonb not null,
  status text not null check (status in ('started', 'succeeded', 'failed')),
  result text,
  error text,
  started_at timestamptz not null default now(),
  finished_at timestamptz,
  primary key (run_id, key)
);

create table approvals (
  id text primary key,
  code text not null,
  run_id text not null references runs (id) on delete cascade,
  interrupt_id text not null,
  kind text not null check (kind in ('tool', 'step')),
  node text not null,
  agent text,
  title text not null,
  details text,
  tool text,
  args jsonb,
  status text not null default 'pending' check (status in ('pending', 'approved', 'rejected', 'cancelled')),
  note text,
  edited_args jsonb,
  decided_by text,
  created_at timestamptz not null default now(),
  decided_at timestamptz,
  unique (run_id, interrupt_id)
);
create index approvals_pending on approvals (created_at) where status = 'pending';

create table sandboxes (
  id text primary key,
  run_id text not null references runs (id) on delete cascade,
  scope text not null,
  driver text not null,
  profile jsonb not null,
  state text not null check (state in ('creating', 'running', 'paused', 'destroyed')),
  created_at timestamptz not null default now(),
  last_used_at timestamptz not null default now(),
  destroyed_at timestamptz
);
create unique index sandboxes_live on sandboxes (run_id, scope) where state <> 'destroyed';

create table memories (
  id text primary key,
  namespace text not null,
  content text not null,
  tags text[] not null default '{}',
  embedding real[],
  embedding_model text,
  run_id text,
  agent text,
  created_at timestamptz not null default now(),
  search tsvector generated always as (to_tsvector('english', content)) stored
);
create index memories_namespace on memories (namespace, created_at desc);
create index memories_search on memories using gin (search);

create table secrets (
  name text primary key,
  ciphertext text not null,
  updated_by text not null,
  updated_at timestamptz not null default now()
);

create table api_keys (
  id text primary key,
  name text not null,
  hash text not null unique,
  role text not null check (role in ('viewer', 'operator', 'admin')),
  created_by text not null,
  created_at timestamptz not null default now(),
  last_used_at timestamptz,
  revoked_at timestamptz
);

create table audit_log (
  id bigint generated always as identity primary key,
  at timestamptz not null default now(),
  actor text not null,
  action text not null,
  target text not null,
  details jsonb not null default '{}'
);

create table schedules (
  id text primary key,
  name text not null,
  workflow text not null,
  cron text not null,
  timezone text not null default 'UTC',
  input jsonb,
  enabled boolean not null default true,
  skip_if_running boolean not null default true,
  next_run_at timestamptz,
  last_run_id text,
  last_error text,
  created_by text not null,
  created_at timestamptz not null default now()
);
create index schedules_due on schedules (next_run_at) where enabled;

create table hooks (
  id text primary key,
  name text not null,
  workflow text not null,
  secret_ciphertext text not null,
  enabled boolean not null default true,
  created_by text not null,
  created_at timestamptz not null default now()
);

-- Calls to notifyUrl, retried until they are delivered or given up.
create table notifications (
  id text primary key,
  run_id text not null references runs (id) on delete cascade,
  url text not null,
  payload jsonb not null,
  attempt integer not null default 0,
  next_attempt_at timestamptz not null default now(),
  delivered_at timestamptz,
  failed_at timestamptz,
  last_error text
);
create index notifications_due on notifications (next_attempt_at) where delivered_at is null and failed_at is null;

create table spans (
  trace_id text not null,
  span_id text not null,
  parent_span_id text,
  run_id text,
  name text not null,
  kind integer not null,
  start_ns bigint not null,
  end_ns bigint not null,
  status integer not null,
  status_message text,
  attributes jsonb not null default '{}',
  events jsonb not null default '[]',
  primary key (trace_id, span_id)
);
create index spans_run on spans (run_id, start_ns);
create index spans_age on spans (start_ns);

create table eval_sets (
  name text primary key,
  workflow text not null,
  cases jsonb not null,
  updated_by text not null,
  updated_at timestamptz not null default now()
);
create table eval_runs (
  id text primary key,
  eval_set text not null references eval_sets (name) on delete cascade,
  workflow text not null,
  workflow_version integer,
  status text not null check (status in ('running', 'finished')),
  total integer not null,
  passed integer not null default 0,
  score double precision,
  cost_usd double precision not null default 0,
  created_by text not null,
  created_at timestamptz not null default now(),
  finished_at timestamptz
);
create table eval_results (
  eval_run_id text not null references eval_runs (id) on delete cascade,
  case_id text not null,
  run_id text not null references runs (id) on delete cascade,
  passed boolean,
  score double precision,
  checks jsonb,
  primary key (eval_run_id, case_id)
);
create index eval_results_run on eval_results (run_id);
