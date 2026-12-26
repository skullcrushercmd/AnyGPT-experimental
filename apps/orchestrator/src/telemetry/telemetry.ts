import { randomBytes } from 'node:crypto';
import { isSpanContextValid, metrics, ROOT_CONTEXT, SpanKind, SpanStatusCode, trace, type Attributes, type Context, type Span } from '@opentelemetry/api';
import { AppError, errorCode, errorMessage } from '../errors.ts';
import { redactText } from '../redact.ts';
import type { Kv } from '../kv/client.ts';

/** A step in a run's trace, as the web page shows it. */
export interface SpanRecord {
  id: string;
  parent: string | null;
  name: string;
  kind: 'internal' | 'client' | 'server';
  startedAt: number;
  endedAt: number;
  attributes: Attributes;
  error: string | null;
}

/** A place in a trace that other spans can hang under. */
export interface SpanRef {
  id: string;
  traceId: string;
  context: Context;
  runId: string;
}

export interface LiveSpan extends SpanRef {
  set(attributes: Attributes): void;
  /** Marks the span as failed without throwing. */
  fail(message: string): void;
}

const NAME = 'anygpt-orchestrator';
const DURATION = { unit: 's', advice: { explicitBucketBoundaries: [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92] } };
/** Runs and agents can work for hours. */
const LONG = { unit: 's', advice: { explicitBucketBoundaries: [0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1_800, 3_600, 7_200, 21_600] } };

export const newTraceparent = () => `00-${randomBytes(16).toString('hex')}-${randomBytes(8).toString('hex')}-01`;

/**
 * Traces and metrics. OpenTelemetry sends them wherever the environment says, and the same spans
 * are kept with the run, so the trace page works without anything else installed.
 */
export class Telemetry {
  private readonly kv: Kv;
  private readonly tracer = trace.getTracer(NAME);
  private readonly meter = metrics.getMeter(NAME);
  readonly captureContent: boolean;

  readonly tokens = this.meter.createHistogram('gen_ai.client.token.usage', {
    unit: '{token}',
    description: 'Tokens per model call',
    advice: { explicitBucketBoundaries: [1, 4, 16, 64, 256, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576] },
  });
  readonly modelTime = this.meter.createHistogram('gen_ai.client.operation.duration', { ...DURATION, description: 'Time per model call' });
  readonly agentTime = this.meter.createHistogram('gen_ai.invoke_agent.duration', { ...LONG, description: 'Time per agent' });
  readonly workflowTime = this.meter.createHistogram('gen_ai.invoke_workflow.duration', { ...LONG, description: 'Time per run' });
  readonly toolTime = this.meter.createHistogram('gen_ai.execute_tool.duration', { ...DURATION, description: 'Time per tool call' });
  readonly cost = this.meter.createCounter('orch.cost', { unit: 'USD', description: 'Spent on models and APIs' });
  readonly runs = this.meter.createCounter('orch.runs', { unit: '{run}', description: 'Runs that ended, by result' });
  readonly checks = this.meter.createCounter('orch.monitor.checks', { unit: '{check}', description: 'Looks that monitors took, by result' });
  readonly hooks = this.meter.createCounter('orch.webhooks', { unit: '{request}', description: 'Requests from other apps, by result' });
  readonly refusals = this.meter.createCounter('orch.protection.refusals', { unit: '{call}', description: 'Steps that the protection stopped' });
  readonly poolWait = this.meter.createHistogram('orch.pool.wait', { ...DURATION, description: 'Time spent waiting for a turn on a shared resource' });

  constructor(kv: Kv, options: { captureContent: boolean }) {
    this.kv = kv;
    this.captureContent = options.captureContent;
  }

  /** Numbers that are read when the collector asks. */
  gauge(name: string, description: string, read: () => Promise<Array<{ value: number; attributes?: Attributes }>>): void {
    this.meter.createObservableGauge(name, { description }).addCallback(async (result) => {
      for (const { value, attributes } of await read().catch(() => [])) result.observe(value, attributes);
    });
  }

  root(runId: string, traceparent: string): SpanRef {
    const [, traceId = '', spanId = ''] = traceparent.split('-');
    return { id: spanId, traceId, runId, context: trace.setSpanContext(ROOT_CONTEXT, { traceId, spanId, traceFlags: 1, isRemote: true }) };
  }

  async span<T>(
    parent: SpanRef,
    name: string,
    options: { kind?: 'internal' | 'client' | 'server'; attributes?: Attributes },
    work: (span: LiveSpan) => Promise<T>,
  ): Promise<T> {
    const kind = options.kind ?? 'internal';
    const startedAt = Date.now();
    const attributes: Attributes = { ...options.attributes };
    const span: Span = this.tracer.startSpan(name, { kind: { internal: SpanKind.INTERNAL, client: SpanKind.CLIENT, server: SpanKind.SERVER }[kind], attributes }, parent.context);
    // Without a collector OpenTelemetry hands out the parent's id again. The trace page needs one of its own.
    const real = span.isRecording();
    const id = real ? span.spanContext().spanId : randomBytes(8).toString('hex');
    let error: string | null = null;
    const live: LiveSpan = {
      id,
      traceId: parent.traceId,
      runId: parent.runId,
      context: real ? trace.setSpan(parent.context, span) : trace.setSpanContext(parent.context, { traceId: parent.traceId, spanId: id, traceFlags: 0 }),
      set: (more) => {
        Object.assign(attributes, more);
        span.setAttributes(more);
      },
      fail: (message) => {
        error = redactText(message).slice(0, 1_000);
        span.setStatus({ code: SpanStatusCode.ERROR, message: error });
      },
    };
    try {
      return await work(live);
    } catch (thrown) {
      live.fail(errorMessage(thrown));
      live.set({ 'error.type': errorCode(thrown) });
      if (!(thrown instanceof AppError) && thrown instanceof Error) span.recordException(thrown);
      throw thrown;
    } finally {
      span.end();
      const record: SpanRecord = { id, parent: parent.id, name, kind, startedAt, endedAt: Date.now(), attributes, error };
      await this.kv.cmd('RPUSH', this.kv.key('spans', parent.runId), JSON.stringify(record)).catch(() => undefined);
    }
  }

  async spans(runId: string): Promise<SpanRecord[]> {
    const rows = await this.kv.cmd<string[]>('LRANGE', this.kv.key('spans', runId), 0, 9_999);
    return rows.map((row) => JSON.parse(row) as SpanRecord).sort((a, b) => a.startedAt - b.startedAt || b.endedAt - a.endedAt);
  }
}
