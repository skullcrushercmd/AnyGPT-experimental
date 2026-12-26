import { readFileSync } from 'node:fs';
import { hostname } from 'node:os';
import { z } from 'zod';

const bool = (fallback: boolean) =>
  z
    .string()
    .optional()
    .transform((value) => (value === undefined || value === '' ? fallback : /^(1|true|yes|on)$/i.test(value)));
const int = (fallback: number, min = 0) =>
  z
    .string()
    .optional()
    .transform((value) => (value === undefined || value === '' ? fallback : Number(value)))
    .pipe(z.number().int().min(min));
const list = z
  .string()
  .optional()
  .transform((value) => (value ?? '').split(',').map((part) => part.trim()).filter(Boolean));

const commands = (fallback: string[]) =>
  z
    .string()
    .optional()
    .transform((value) => (value === undefined ? fallback : value.split(';;').map((part) => part.trim()).filter(Boolean)));

const EnvSchema = z.object({
  NODE_ENV: z.string().default('development'),
  ORCH_ROLE: z.enum(['all', 'api', 'worker']).default('all'),
  ORCH_HOST: z.string().default('127.0.0.1'),
  ORCH_PORT: int(3400, 0),
  /** Address people use to open the web page. Used in links and for the origin check. */
  ORCH_PUBLIC_URL: z.string().url().optional(),
  ORCH_LOG_LEVEL: z.string().default('info'),
  /** 32+ random characters. Encrypts tool secrets and signs web sessions. */
  ORCH_SECRET: z.string().min(32, 'ORCH_SECRET must have at least 32 characters'),
  /** Creates (or keeps) an admin key with this value at start-up. */
  ORCH_ADMIN_KEY: z.string().min(24).optional(),

  DRAGONFLY_URL: z.string().min(1).default('redis://127.0.0.1:6380'),
  /** Put in front of every key, so AnyGPT and the platform can share one Dragonfly. */
  ORCH_KEY_PREFIX: z.string().regex(/^[\w:.-]{1,40}$/).default('orch:'),
  /** Finished runs, with their traces, disappear after this many days. */
  ORCH_RETENTION_DAYS: int(14, 1),

  ANYGPT_BASE_URL: z.string().url().default('http://127.0.0.1:3000/v1'),
  ANYGPT_API_KEY: z.string().min(1, 'ANYGPT_API_KEY is required'),
  /** AnyGPT's pricing.json. Without it, cost limits count tokens only. */
  ANYGPT_PRICING_FILE: z.string().optional(),
  ORCH_DEFAULT_MODEL: z.string().default('gpt-4o-mini'),
  /** Models that agents with `auto` may choose from, when they name none themselves. */
  ORCH_MODEL_CANDIDATES: list,
  ORCH_EMBEDDING_MODEL: z.string().optional(),
  /** The most tokens one model call may hold. For models with a small window. Default: what each agent says. */
  ORCH_CONTEXT_TOKENS: z
    .string()
    .optional()
    .transform((value) => (value ? Number(value) : undefined))
    .pipe(z.number().int().min(4_000).optional()),
  /** Models that think first can take minutes for one answer. */
  ORCH_MODEL_TIMEOUT_MS: int(600_000, 1_000),
  ORCH_MODEL_RETRIES: int(2, 0),
  /** Everything together may cost this much a day (UTC). Can also be set on the web page. Empty: no cap. */
  ORCH_DAILY_USD: z
    .string()
    .optional()
    .transform((value) => (value ? Number(value) : undefined))
    .pipe(z.number().positive().optional()),

  /** A copy of everything is written here once a day. Empty: no backups. */
  ORCH_BACKUP_DIR: z.string().optional(),
  ORCH_BACKUP_KEEP: int(14, 1),

  /** Settles risky steps and decision steps. Default: the default model. */
  ORCH_DECIDER_MODEL: z.string().optional(),
  /** Model calls at the same time, over all workers. Save an API named "anygpt" for finer limits. */
  ORCH_MODEL_CONCURRENCY: int(64, 1),

  /** A SearXNG server with JSON output on. Without it, search uses DuckDuckGo. */
  SEARXNG_URL: z.string().url().optional(),

  ORCH_WORKER_CONCURRENCY: int(4, 1),
  ORCH_WORKER_ID: z.string().default(`${hostname()}-${process.pid}`),
  ORCH_LEASE_MS: int(30_000, 1_000),
  ORCH_POLL_MS: int(1_000, 50),
  ORCH_MAX_ATTEMPTS: int(3, 1),

  /** `incus`, `process` (no isolation, development only) or `none`. */
  ORCH_SANDBOX: z.enum(['incus', 'process', 'none']).default('none'),
  ORCH_SANDBOX_TTL_MS: int(24 * 60 * 60 * 1000, 1_000),
  INCUS_SOCKET: z.string().optional(),
  INCUS_URL: z.string().url().optional(),
  INCUS_CLIENT_CERT_FILE: z.string().optional(),
  INCUS_CLIENT_KEY_FILE: z.string().optional(),
  INCUS_SERVER_CERT_FILE: z.string().optional(),
  INCUS_PROJECT: z.string().default('anygpt-agents'),
  INCUS_STORAGE_POOL: z.string().default('default'),
  INCUS_NETWORK: z.string().regex(/^[a-z][a-z0-9-]{1,14}$/).default('orchbr0'),
  INCUS_IMAGE: z.string().default('images:debian/13'),
  INCUS_MAX_INSTANCES: int(20, 1),

  /** Hosts or CIDR ranges agents may reach even though they are private. */
  ORCH_NET_ALLOW: list,
  /** Local MCP servers run commands on this machine, so they are off unless allowed. */
  ORCH_ALLOW_STDIO_MCP: bool(false),

  /** Puts prompts and answers into traces. Off by default because they can be private. */
  ORCH_CAPTURE_CONTENT: bool(false),
  OTEL_EXPORTER_OTLP_ENDPOINT: z.string().optional(),

  /** The loop that repairs and improves the engine: `off`, `suggest` or `auto` (takes up proven changes). Default: `auto` once ORCH_CARE_REPO is set. */
  ORCH_CARE: z.enum(['off', 'suggest', 'auto']).optional(),
  /** A git checkout of this code. The loop works on copies of it. */
  ORCH_CARE_REPO: z.string().optional(),
  /** Where this app lives in that checkout. */
  ORCH_CARE_PATH: z.string().default('apps/orchestrator'),
  /** Commands for a fresh sandbox, for the packages, and those that must pass. Put ;; between them. */
  ORCH_CARE_SETUP: commands(['command -v node >/dev/null || (apt-get update -qq && apt-get install -y -qq curl ca-certificates git && curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && apt-get install -y -qq nodejs)', 'command -v git >/dev/null || apt-get install -y -qq git']),
  ORCH_CARE_INSTALL: commands(['npm install --no-audit --no-fund --ignore-scripts --no-package-lock']),
  ORCH_CARE_CHECKS: commands(['npx tsc --project tsconfig.json', "node --test --test-timeout=60000 'test/unit/*.test.ts'"]),
  ORCH_CARE_TEST: z.string().default('node --test --test-timeout=60000'),
  /** A change is taken up after this many good runs, or after this many minutes. */
  ORCH_CARE_TRIAL_RUNS: int(20, 1),
  ORCH_CARE_TRIAL_MINUTES: int(60, 0),
  /** Set by the switch-over program for a version on trial. */
  ORCH_TRIAL: z.string().optional(),
  ORCH_WEB_DIR: z.string().optional(),
  ORCH_CARE_DAILY_USD: z
    .string()
    .optional()
    .transform((value) => (value ? Number(value) : 5))
    .pipe(z.number().positive()),
  ORCH_CARE_PLANNER_MODEL: z.string().optional(),
  ORCH_CARE_BUILDER_MODEL: z.string().optional(),
  ORCH_CARE_REVIEWER_MODEL: z.string().optional(),
  OTEL_SERVICE_NAME: z.string().default('anygpt-orchestrator'),
});

export type Config = Omit<z.output<typeof EnvSchema>, 'ORCH_CARE'> & { production: boolean; ORCH_CARE: 'off' | 'suggest' | 'auto' };

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  // A line like "SEARXNG_URL=" means that it isn't set. For the lists of commands it means: none.
  const parsed = EnvSchema.safeParse(Object.fromEntries(Object.entries(env).filter(([name, value]) => value !== '' || /^ORCH_CARE_(SETUP|INSTALL|CHECKS)$/.test(name))));
  if (!parsed.success) {
    const lines = parsed.error.issues.map((issue) => `  ${issue.path.join('.')}: ${issue.message}`);
    throw new Error(`The configuration is not valid:\n${lines.join('\n')}`);
  }
  const config: Config = { ...parsed.data, ORCH_CARE: parsed.data.ORCH_CARE ?? (parsed.data.ORCH_CARE_REPO ? 'auto' : 'off'), production: parsed.data.NODE_ENV === 'production' };
  if (config.production && config.ORCH_SANDBOX === 'process') {
    throw new Error('ORCH_SANDBOX=process runs agent commands directly on this machine and is refused in production. Use incus.');
  }
  if (config.ORCH_CARE !== 'off' && !config.ORCH_CARE_REPO) throw new Error('ORCH_CARE needs ORCH_CARE_REPO, a git checkout of this code');
  return config;
}

export const readOptional = (file: string | undefined) => (file ? readFileSync(file, 'utf8') : undefined);
