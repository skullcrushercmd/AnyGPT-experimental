import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Builder, platformTools } from './app/builder.ts';
import { Evals } from './app/evals.ts';
import { Hooks } from './app/hooks.ts';
import { ModelChooser } from './app/models.ts';
import { Monitors } from './app/monitors.ts';
import { Notifier } from './app/notify.ts';
import { Runs } from './app/runs.ts';
import { Schedules } from './app/schedules.ts';
import { SpendGuard } from './app/spend.ts';
import { Care } from './care/care.ts';
import type { Config } from './config.ts';
import { GATEWAY_API } from './definitions/schema.ts';
import { DragonflySaver } from './engine/checkpointer.ts';
import type { EngineConfig, Services } from './engine/context.ts';
import { runInner } from './engine/graph.ts';
import { Gateway } from './gateway/chat.ts';
import { Pricing } from './gateway/pricing.ts';
import { connectKv, type Kv } from './kv/client.ts';
import { NetGuard } from './net/guard.ts';
import { ApiCaller, policyOf } from './pool/api.ts';
import { Pool, type Policy } from './pool/pool.ts';
import { sha256 } from './ids.ts';
import { IncusDriver } from './sandbox/incus.ts';
import { ProcessDriver } from './sandbox/process.ts';
import { Sandboxes, type SandboxDriver } from './sandbox/manager.ts';
import { Store } from './store/index.ts';
import type { Run } from './store/runs.ts';
import { Telemetry } from './telemetry/telemetry.ts';
import { codeTools } from './tools/code/tools.ts';
import { McpHub } from './tools/mcp.ts';
import { memoryTools } from './tools/memory.ts';
import { Registry } from './tools/registry.ts';
import { WebSearch } from './tools/web/search.ts';
import { webTools } from './tools/web/tools.ts';
import type { Tool } from './engine/tool.ts';

function sandboxDriver(config: Config): SandboxDriver | undefined {
  if (config.ORCH_SANDBOX === 'process') return new ProcessDriver(join(tmpdir(), 'anygpt-orchestrator-sandboxes', sha256(`${config.DRAGONFLY_URL} ${config.ORCH_KEY_PREFIX}`).slice(0, 12)));
  if (config.ORCH_SANDBOX !== 'incus') return undefined;
  return new IncusDriver({
    socket: config.INCUS_SOCKET ?? (config.INCUS_URL ? undefined : '/var/lib/incus/unix.socket'),
    url: config.INCUS_URL,
    certFile: config.INCUS_CLIENT_CERT_FILE,
    keyFile: config.INCUS_CLIENT_KEY_FILE,
    serverCertFile: config.INCUS_SERVER_CERT_FILE,
    project: config.INCUS_PROJECT,
    pool: config.INCUS_STORAGE_POOL,
    network: config.INCUS_NETWORK,
    image: config.INCUS_IMAGE,
    owner: config.ORCH_KEY_PREFIX,
  });
}

export type Log = (level: 'debug' | 'info' | 'warn' | 'error', message: string, data?: Record<string, unknown>) => void;

export interface PlatformOptions {
  config: Config;
  log: Log;
  kv?: Kv;
  /** Stand-ins for tests. */
  driver?: SandboxDriver;
  extraTools?: Tool[];
}

/** Everything the platform is made of, put together once per process. */
export class Platform implements Services {
  readonly settings: Config;
  readonly config: EngineConfig;
  readonly log: Log;
  readonly kv: Kv;
  readonly store: Store;
  readonly pool: Pool;
  readonly guard: NetGuard;
  readonly pricing: Pricing;
  readonly gateway: Gateway;
  readonly apis: ApiCaller;
  readonly mcp: McpHub;
  readonly search: WebSearch;
  readonly tools: Registry;
  readonly sandboxes: Sandboxes;
  readonly telemetry: Telemetry;
  readonly saver: DragonflySaver;
  readonly runs: Runs;
  readonly spend: SpendGuard;
  readonly evals: Evals;
  readonly models: ModelChooser;
  readonly monitors: Monitors;
  readonly schedules: Schedules;
  readonly hooks: Hooks;
  readonly notifier: Notifier;
  readonly builder: Builder;
  readonly care: Care;
  private policy: { at: number; value: Policy } | undefined;
  private secrets: { at: number; value: Promise<Record<string, string>> } | undefined;

  static async start(options: PlatformOptions): Promise<Platform> {
    const { config, log } = options;
    const kv = options.kv ?? (await connectKv({ url: config.DRAGONFLY_URL, prefix: config.ORCH_KEY_PREFIX, onError: (error) => log('warn', 'Dragonfly had a problem', { error: error.message }) }));
    return new Platform({ ...options, kv });
  }

  private constructor(options: PlatformOptions & { kv: Kv }) {
    const { config, log, kv } = options;
    this.settings = config;
    this.log = log;
    this.kv = kv;
    this.config = {
      defaultModel: config.ORCH_DEFAULT_MODEL,
      deciderModel: config.ORCH_DECIDER_MODEL ?? config.ORCH_DEFAULT_MODEL,
      contextTokens: config.ORCH_CONTEXT_TOKENS,
      defaultLimits: { maxModelCalls: 500, maxToolCalls: 2_000, timeoutMs: 24 * 3_600_000 },
    };
    this.store = new Store(kv, {
      secret: config.ORCH_SECRET,
      builtinTools: () => this.tools.names(),
      ...(config.ORCH_EMBEDDING_MODEL ? { embeddings: { model: config.ORCH_EMBEDDING_MODEL, embed: (texts) => this.gateway.embed(config.ORCH_EMBEDDING_MODEL!, texts) } } : {}),
    });
    this.spend = new SpendGuard(this.store.control, config.ORCH_DAILY_USD);
    this.telemetry = new Telemetry(kv, { captureContent: config.ORCH_CAPTURE_CONTENT });
    this.pool = new Pool(kv);
    this.guard = new NetGuard(config.ORCH_NET_ALLOW);
    this.pricing = new Pricing(config.ANYGPT_PRICING_FILE);
    this.gateway = new Gateway({
      baseUrl: config.ANYGPT_BASE_URL,
      apiKey: config.ANYGPT_API_KEY,
      pool: this.pool,
      pricing: this.pricing,
      timeoutMs: config.ORCH_MODEL_TIMEOUT_MS,
      retries: config.ORCH_MODEL_RETRIES,
      policy: () => this.gatewayPolicy(),
    });
    const secrets = () => this.readSecrets();
    this.apis = new ApiCaller({ kv, pool: this.pool, guard: this.guard, secrets });
    this.mcp = new McpHub({ pool: this.pool, guard: this.guard, secrets, allowLocal: config.ORCH_ALLOW_STDIO_MCP });
    this.search = new WebSearch({ kv, pool: this.pool, guard: this.guard, searxngUrl: config.SEARXNG_URL });
    this.saver = new DragonflySaver(kv);
    this.runs = new Runs({ store: this.store, saver: this.saver, maxAttempts: config.ORCH_MAX_ATTEMPTS });
    this.evals = new Evals(this);
    this.models = new ModelChooser(this);
    this.monitors = new Monitors(this);
    this.schedules = new Schedules(this);
    this.hooks = new Hooks(this);
    this.notifier = new Notifier(this);
    this.builder = new Builder(this);
    this.care = new Care(this);
    this.sandboxes = new Sandboxes({ store: this.store, driver: options.driver ?? sandboxDriver(config), maxInstances: config.INCUS_MAX_INSTANCES });
    this.tools = new Registry({
      builtins: [...webTools({ search: this.search, guard: this.guard }), ...codeTools({ guard: this.guard }), ...memoryTools(), ...platformTools(() => this), ...this.care.tools(), ...(options.extraTools ?? [])],
      apis: this.apis,
      pool: this.pool,
      mcp: this.mcp,
      runWorkflow: (ctx, input) => runInner(ctx, { ...input, saver: this.saver }),
    });
  }

  /** Read for almost every call, so it is kept for a moment. */
  private readSecrets(): Promise<Record<string, string>> {
    if (!this.secrets || Date.now() - this.secrets.at > 5_000) this.secrets = { at: Date.now(), value: this.store.secrets.all() };
    return this.secrets.value;
  }

  async gatewayPolicy(): Promise<Policy> {
    if (!this.policy || Date.now() - this.policy.at > 5_000) {
      const own = await this.store.definitions.find('api', GATEWAY_API);
      const base: Policy = own ? policyOf(own.spec) : { limits: {}, share: {}, breaker: { failures: 5, restMs: 15_000 } };
      this.policy = { at: Date.now(), value: { ...base, limits: { concurrent: this.settings.ORCH_MODEL_CONCURRENCY, ...base.limits } } };
    }
    return this.policy.value;
  }

  chooseModels = (agent: string, candidates: string[]) => this.models.choose(agent, candidates);
  noteModel = (agent: string, model: string, good: boolean) => this.models.note(agent, model, good);

  faulted = (error: unknown, run: Run) => this.care.faulted(error, run);

  /** Everything that follows when a run ends or waits. */
  async runEnded(run: Run): Promise<void> {
    await this.care.noteEnd(run);
    await this.builder.finished(run);
    await this.notifier.runChanged(run);
  }

  async close(): Promise<void> {
    await this.mcp.close();
    await this.kv.close();
  }
}
