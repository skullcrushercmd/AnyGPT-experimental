import { loadConfig } from '../../src/config.ts';
import { Executor } from '../../src/engine/executor.ts';
import type { Tool } from '../../src/engine/tool.ts';
import { Platform } from '../../src/platform.ts';
import type { Draft } from '../../src/store/definitions.ts';
import type { NewRun, Run } from '../../src/store/runs.ts';
import { newTraceparent } from '../../src/telemetry/telemetry.ts';
import { testKv } from './kv.ts';
import { modelServer, type Turn, type WireRequest } from './model.ts';

export type Script = (request: WireRequest, count: number) => Turn | Promise<Turn>;

/** A whole platform with a pretend model behind it. */
export async function testPlatform(options: { extraTools?: Tool[]; env?: Record<string, string> } = {}) {
  let script: Script = () => 'ok';
  const model = await modelServer((request, count) => script(request, count));
  const kv = await testKv();
  const config = loadConfig({
    NODE_ENV: 'test',
    ORCH_SECRET: 'test-secret-that-is-long-enough-123',
    ANYGPT_API_KEY: 'k',
    ANYGPT_BASE_URL: model.baseUrl,
    ORCH_DEFAULT_MODEL: 'big',
    ORCH_DECIDER_MODEL: 'judge',
    ORCH_MODEL_RETRIES: '0',
    ORCH_SANDBOX: 'process',
    ORCH_NET_ALLOW: '127.0.0.1',
    ...options.env,
  });
  const logs: Array<{ level: string; message: string; data?: Record<string, unknown> }> = [];
  const platform = await Platform.start({ config, kv, extraTools: options.extraTools, log: (level, message, data) => logs.push({ level, message, data }) });
  const executor = (worker = 'w1') => new Executor({ services: platform, worker, leaseMs: 5_000, retentionDays: 1, log: platform.log });

  return {
    platform,
    model,
    logs,
    executor,
    say: (next: Script) => {
      script = next;
      model.requests.length = 0;
    },
    save: (...drafts: Draft[]) => platform.store.definitions.saveAll(drafts, 'test'),
    async start(workflow: string, input: unknown = 'the task', extra: Partial<NewRun> = {}): Promise<Run> {
      const { bundle, hash, version } = await platform.store.definitions.bundle({ workflow });
      const { run } = await platform.store.runs.create({
        workflow,
        workflowVersion: version,
        bundle,
        bundleHash: hash,
        input,
        limits: bundle.workflow.limits,
        trigger: 'api',
        maxAttempts: 2,
        traceparent: newTraceparent(),
        createdBy: 'test',
        ...extra,
      });
      return run;
    },
    /** Works on everything that is due, then gives back the run. */
    async work(run: Run, by = executor()): Promise<Run> {
      for (;;) {
        const next = await platform.store.runs.claim('w1', 5_000);
        if (!next) return platform.store.runs.get(run.id);
        await by.execute(next);
      }
    },
    async close() {
      await platform.mcp.close();
      await model.close();
      await kv.wipe();
    },
  };
}

export type TestPlatform = Awaited<ReturnType<typeof testPlatform>>;
