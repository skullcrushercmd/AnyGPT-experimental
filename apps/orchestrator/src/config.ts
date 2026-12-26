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

  DATABASE_URL: z.string().min(1, 'DATABASE_URL is required'),
  ORCH_DB_POOL: int(10, 2),

  ANYGPT_BASE_URL: z.string().url().default('http://127.0.0.1:3000/v1'),
  ANYGPT_API_KEY: z.string().min(1, 'ANYGPT_API_KEY is required'),
  /** AnyGPT's pricing.json. Without it, cost limits count tokens only. */
  ANYGPT_PRICING_FILE: z.string().optional(),
  ORCH_DEFAULT_MODEL: z.string().default('gpt-4o-mini'),
  ORCH_EMBEDDING_MODEL: z.string().optional(),
  ORCH_MODEL_TIMEOUT_MS: int(180_000, 1_000),
  ORCH_MODEL_RETRIES: int(2, 0),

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
  INCUS_NETWORK: z.string().default('incusbr0'),
  INCUS_IMAGE: z.string().default('images:debian/13'),
  INCUS_MAX_INSTANCES: int(20, 1),

  /** Hosts or CIDR ranges agents may reach even though they are private. */
  ORCH_NET_ALLOW: list,
  /** Local MCP servers run commands on this machine, so they are off unless allowed. */
  ORCH_ALLOW_STDIO_MCP: bool(false),

  /** Puts prompts and answers into traces. Off by default because they can be private. */
  ORCH_CAPTURE_CONTENT: bool(false),
  ORCH_TRACE_RETENTION_DAYS: int(14, 1),
  OTEL_EXPORTER_OTLP_ENDPOINT: z.string().optional(),
  OTEL_SERVICE_NAME: z.string().default('anygpt-orchestrator'),
});

export type Config = z.output<typeof EnvSchema> & { production: boolean };

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const parsed = EnvSchema.safeParse(env);
  if (!parsed.success) {
    const lines = parsed.error.issues.map((issue) => `  ${issue.path.join('.')}: ${issue.message}`);
    throw new Error(`The configuration is not valid:\n${lines.join('\n')}`);
  }
  const config = { ...parsed.data, production: parsed.data.NODE_ENV === 'production' };
  if (config.production && config.ORCH_SANDBOX === 'process') {
    throw new Error('ORCH_SANDBOX=process runs agent commands directly on this machine and is refused in production. Use incus.');
  }
  return config;
}

export const readOptional = (file: string | undefined) => (file ? readFileSync(file, 'utf8') : undefined);
