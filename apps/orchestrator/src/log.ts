import { trace } from '@opentelemetry/api';
import { redact } from './redact.ts';
import type { Log } from './platform.ts';

const LEVELS = { debug: 10, info: 20, warn: 30, error: 40 } as const;

/** One JSON object per line on standard output, with anything that looks like a key taken out. */
export function createLog(level: string, write: (line: string) => void = (line) => process.stdout.write(line)): Log {
  const least = LEVELS[level as keyof typeof LEVELS] ?? LEVELS.info;
  return (at, message, data = {}) => {
    if (LEVELS[at] < least) return;
    const span = trace.getActiveSpan()?.spanContext();
    write(`${JSON.stringify({ time: new Date().toISOString(), level: at, message, ...redact(data), ...(span ? { trace_id: span.traceId, span_id: span.spanId } : {}) })}\n`);
  };
}
