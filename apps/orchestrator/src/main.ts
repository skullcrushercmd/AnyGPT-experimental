import { readFile, writeFile } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { listBackups, restoreBackup, writeBackup } from './app/backup.ts';
import { Clock } from './app/clock.ts';
import { CareStore } from './care/records.ts';
import { CareRepo } from './care/repo.ts';
import { Supervisor } from './care/supervisor.ts';
import { loadConfig, type Config } from './config.ts';
import { DEFINITIONS, type DefinitionKind } from './definitions/schema.ts';
import { errorMessage } from './errors.ts';
import { createApp, serve } from './http/server.ts';
import { connectKv } from './kv/client.ts';
import { createLog } from './log.ts';
import { Platform } from './platform.ts';
import { Worker } from './queue/worker.ts';
import type { Draft } from './store/definitions.ts';
import { startTelemetry } from './telemetry/start.ts';

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const VERSION = (JSON.parse(readFileSync(here('../package.json'), 'utf8')) as { version: string }).version;

const HELP = `AnyGPT Orchestrator ${VERSION}

  start               run it (ORCH_ROLE decides whether it serves the page, works on runs, or both)
  supervise           run it, and let it switch to better versions of itself (see ORCH_CARE)
  check               see whether everything it needs is there
  key <name> <role>   make a key for someone (viewer, operator or admin)
  apply <files...>    save definitions from JSON or YAML files
  export [file]       write every definition to a file, or show it
  backup              write a backup now
  restore <file>      bring a backup back (--replace: also when there is something already)
  backups             list the backups
`;

async function main(): Promise<void> {
  const [command = 'start', ...args] = process.argv.slice(2);
  if (['help', '--help', '-h'].includes(command)) return void process.stdout.write(HELP);
  if (['version', '--version', '-v'].includes(command)) return void process.stdout.write(`${VERSION}\n`);
  if (existsSync('.env')) process.loadEnvFile('.env');
  const config = loadConfig();
  switch (command) {
    case 'start':
      return start(config);
    case 'check':
      return check(config);
    case 'supervise':
      return supervise(config);
    case 'restore': {
      const [file] = args.filter((arg) => !arg.startsWith('--'));
      if (!file) throw new Error('Name the backup file');
      const kv = await connectKv({ url: config.DRAGONFLY_URL, prefix: config.ORCH_KEY_PREFIX, onError: () => undefined });
      const count = await restoreBackup(kv, file, { replace: args.includes('--replace') });
      await kv.close();
      return say(`Brought back ${count} entries.`);
    }
    default:
      return withPlatform(config, (platform) => tool(platform, command, args));
  }
}

async function tool(platform: Platform, command: string, args: string[]): Promise<void> {
  const { store, settings } = platform;
  switch (command) {
    case 'key': {
      const [name, role = 'operator'] = args;
      if (!name || !['viewer', 'operator', 'admin'].includes(role)) throw new Error('Use: key <name> <viewer|operator|admin>');
      const { key } = await store.keys.create(name, role as 'viewer', 'command line');
      return say(`${key}\nThis is the only time it is shown.`);
    }
    case 'apply': {
      if (!args.length) throw new Error('Name one or more files');
      const { parse } = await import('yaml');
      const items: Draft[] = [];
      for (const file of args) {
        const content = parse(await readFile(file, 'utf8')) as Draft | Draft[] | { items: Draft[] };
        items.push(...(Array.isArray(content) ? content : 'items' in content ? content.items : [content]));
      }
      for (const { kind, name, version } of await store.definitions.saveAll(items, 'command line')) say(`${kind} ${name} is at version ${version}`);
      return;
    }
    case 'export': {
      const items = (await Promise.all((Object.keys(DEFINITIONS) as DefinitionKind[]).map(async (kind) => (await store.definitions.list(kind)).map(({ spec }) => ({ kind, spec }))))).flat();
      const { stringify } = await import('yaml');
      const text = stringify({ items });
      if (!args[0]) return void process.stdout.write(text);
      await writeFile(args[0], text);
      return say(`Wrote ${items.length} definitions to ${args[0]}.`);
    }
    case 'backup': {
      if (!settings.ORCH_BACKUP_DIR) throw new Error('Set ORCH_BACKUP_DIR first');
      const { file, keys } = await writeBackup(platform.kv, settings.ORCH_BACKUP_DIR, settings.ORCH_BACKUP_KEEP);
      return say(`Wrote ${keys} entries to ${file}.`);
    }
    case 'backups': {
      if (!settings.ORCH_BACKUP_DIR) throw new Error('Set ORCH_BACKUP_DIR first');
      for (const { file, bytes } of await listBackups(settings.ORCH_BACKUP_DIR)) say(`${file}  ${Math.ceil(bytes / 1_024)} KB`);
      return;
    }
    default:
      throw new Error(`There is no command "${command}"\n\n${HELP}`);
  }
}

async function check(config: Config): Promise<void> {
  let bad = 0;
  const look = async (what: string, work: () => Promise<string>) => {
    try {
      say(`ok      ${what}: ${await work()}`);
    } catch (error) {
      bad++;
      say(`wrong   ${what}: ${errorMessage(error)}`);
    }
  };
  await withPlatform(config, async (platform) => {
    await look('Dragonfly', async () => {
      const info = await platform.kv.cmd<string>('INFO', 'server');
      return /(?:dragonfly_version|redis_version):(\S+)/.exec(info)?.[1] ?? 'answers';
    });
    await look('AnyGPT', async () => {
      const models = await platform.gateway.models();
      const missing = [platform.config.defaultModel, platform.config.deciderModel].filter((model) => !models.includes(model));
      if (missing.length) throw new Error(`it has ${models.length} models, but not ${missing.join(' and ')}`);
      return `${models.length} models`;
    });
    await look('Sandbox', async () => {
      if (!platform.sandboxes.available) return 'off, so agents can\'t run commands or change code';
      const result = await platform.sandboxes.test();
      if (!result.ok) throw new Error(result.message);
      return `${result.message} (${result.ms} ms)`;
    });
    await look('Prices', async () => (platform.pricing.size ? `${platform.pricing.size} models` : 'none, so spending can\'t be counted. Set ANYGPT_PRICING_FILE'));
    await look('Backups', async () => (config.ORCH_BACKUP_DIR ? `daily, in ${config.ORCH_BACKUP_DIR}` : 'off. Set ORCH_BACKUP_DIR'));
  });
  if (bad) process.exitCode = 1;
}

async function withPlatform(config: Config, work: (platform: Platform) => Promise<void>): Promise<void> {
  const platform = await Platform.start({ config, log: createLog('error', (line) => process.stderr.write(line)) });
  try {
    await work(platform);
  } finally {
    await platform.close();
  }
}

async function start(config: Config): Promise<void> {
  const stopTelemetry = await startTelemetry({ endpoint: config.OTEL_EXPORTER_OTLP_ENDPOINT, serviceName: config.OTEL_SERVICE_NAME, version: VERSION });
  const log = createLog(config.ORCH_LOG_LEVEL);
  const platform = await Platform.start({ config, log });
  const { store } = platform;

  if (config.ORCH_ADMIN_KEY) await store.keys.create('first admin', 'admin', 'start', config.ORCH_ADMIN_KEY);
  else if (!(await store.keys.list()).length) {
    const { key } = await store.keys.create('first admin', 'admin', 'start');
    // Not through the log, which would take it out and may be sent elsewhere.
    process.stderr.write(`\nYour first key, shown only this once:\n\n  ${key}\n\n`);
  }
  platform.telemetry.gauge('orch.queue.depth', 'Runs that wait for a worker', async () => [{ value: (await store.runs.queueState()).depth }]);
  platform.telemetry.gauge('orch.queue.oldest', 'How long the oldest has waited, in seconds', async () => [{ value: (await store.runs.queueState()).oldestMs / 1_000 }]);
  platform.telemetry.gauge('orch.runs.current', 'Runs by status', async () => Object.entries(await store.runs.counts()).map(([status, value]) => ({ value, attributes: { status } })));
  platform.telemetry.gauge('orch.spent.today', 'Dollars spent today', async () => [{ value: await store.control.spentToday() }]);

  const parts: Array<() => Promise<void>> = [];
  if (config.ORCH_ROLE !== 'api') {
    const worker = new Worker({ platform, onFinished: (run) => platform.runEnded(run), onFault: (error, run) => platform.faulted(error, run), mayClaim: () => platform.care.mayClaim() });
    await worker.start();
    parts.push(() => worker.stop());
    // A version on trial only works on runs. Everything else stays with the one in use.
    if (!config.ORCH_TRIAL) {
      const clock = new Clock(platform);
      clock.start();
      parts.push(() => clock.stop());
    }
  }
  if (config.ORCH_ROLE !== 'worker') {
    const webFolder = [config.ORCH_WEB_DIR, here('./web'), here('../dist/web')].find((folder) => folder && existsSync(`${folder}/index.html`));
    const server = await serve(createApp({ platform, version: VERSION, webFolder }), { host: config.ORCH_HOST, port: config.ORCH_PORT });
    parts.unshift(() => server.close());
    log('info', 'Ready', { url: config.ORCH_PUBLIC_URL ?? server.url, role: config.ORCH_ROLE, page: Boolean(webFolder) });
  } else log('info', 'Ready', { role: config.ORCH_ROLE });

  let stopping = false;
  const stop = async (signal: string) => {
    if (stopping) return;
    stopping = true;
    log('info', 'Stopping', { signal });
    setTimeout(() => process.exit(1), 30_000).unref();
    await Promise.all(parts.map((part) => part().catch((error: unknown) => log('warn', 'A part did not stop cleanly', { error: errorMessage(error) }))));
    await platform.close();
    await stopTelemetry();
    process.exit(0);
  };
  for (const signal of ['SIGINT', 'SIGTERM'] as const) process.on(signal, () => void stop(signal));
  process.on('unhandledRejection', (error) => log('error', 'Something was not handled', { error: errorMessage(error), stack: error instanceof Error ? error.stack : undefined }));
}

async function supervise(config: Config): Promise<void> {
  const log = createLog(config.ORCH_LOG_LEVEL);
  const kv = await connectKv({ url: config.DRAGONFLY_URL, prefix: config.ORCH_KEY_PREFIX, onError: (error) => log('warn', 'Dragonfly had a problem', { error: error.message }) });
  const installed = here('..').replace(/\/$/, '');
  const supervisor = new Supervisor({
    store: new CareStore(kv),
    repo: config.ORCH_CARE_REPO ? new CareRepo(config.ORCH_CARE_REPO, config.ORCH_CARE_PATH) : undefined,
    installed,
    packages: [`${installed}/node_modules`, `${installed}/../../node_modules`],
    limits: { runs: config.ORCH_CARE_TRIAL_RUNS, ms: config.ORCH_CARE_TRIAL_MINUTES * 60_000 },
    watchMs: 3_600_000,
    log,
  });
  await supervisor.start();
  let stopping = false;
  for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.on(signal, () => {
      if (stopping) return;
      stopping = true;
      void supervisor.stop().then(() => kv.close()).finally(() => process.exit(0));
    });
  }
}

const say = (text: string) => void process.stdout.write(`${text}\n`);

main().catch((error: unknown) => {
  process.stderr.write(`${errorMessage(error)}\n`);
  process.exit(1);
});
