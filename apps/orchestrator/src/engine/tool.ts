import { createHash } from 'node:crypto';
import { z } from 'zod';
import type { Agent } from '../definitions/schema.ts';
import type { ToolSpec } from '../gateway/chat.ts';
import type { Frame, RunContext } from './context.ts';

export interface ToolOutput {
  text: string;
  /** The same result as data, for workflow steps. */
  data?: unknown;
  /** Holds text from outside. Default: what the tool says about itself. */
  outside?: boolean;
  /** The call did not do what was asked. The agent sees the text and can try something else. */
  failed?: boolean;
  /** It failed, but may have been carried out all the same. */
  maybeDone?: boolean;
  costUsd?: number;
}

export interface ToolCallContext {
  ctx: RunContext;
  /** Names this very call, the same on every replay. */
  frame: Frame;
  agent: Agent | null;
  /** True when what led to this call holds outside text. */
  outside: boolean;
  signal: AbortSignal;
}

export interface Tool {
  /** As written in an agent's list: `web.search`, `api:weather/forecast`, `mcp:github/search`. */
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  /** Hard to undo. Goes to the deciding model first, and is off after outside text. */
  destructive?: boolean;
  /** Only looks, never changes anything. */
  reads?: boolean;
  /** Safe to do twice, so it can simply run again after a crash. */
  repeatable?: boolean;
  /** Changes nothing beyond this run's own sandbox or board. */
  inside?: boolean;
  /** Its results hold text from outside. */
  outside?: boolean;
  /** Works with one of the user's saved keys. */
  usesKey?: boolean;
  /** Made of other steps that keep their own records, such as handing work to an agent. */
  composite?: boolean;
  /** Part of the platform itself. Nobody can put it on an agent's list. */
  hidden?: boolean;
  /** Calling it ends the agent's turn. */
  ends?: boolean;
  /** The work isn't done until this was called. */
  due?: boolean;
  timeoutMs?: number;
  run(args: Record<string, unknown>, call: ToolCallContext): Promise<ToolOutput>;
}

/** Model APIs only take letters, digits, _ and -, at most 64. */
export function functionName(name: string): string {
  const plain = name.replace(/[:/]/g, '__').replace(/[^A-Za-z0-9_-]/g, '_');
  if (plain.length <= 64) return plain;
  return `${plain.slice(0, 55)}_${createHash('sha256').update(name).digest('hex').slice(0, 8)}`;
}

export const toSpec = (tool: Tool): ToolSpec => ({ name: functionName(tool.name), description: tool.description.slice(0, 4_000), parameters: tool.parameters });

const compiled = new WeakMap<object, z.ZodType | null>();

/** Checks a value against a JSON schema. Returns what is wrong, in words a model can act on. */
export function schemaProblems(schema: Record<string, unknown>, value: unknown): string[] {
  let check = compiled.get(schema);
  if (check === undefined) {
    try {
      check = z.fromJSONSchema(schema as never) as z.ZodType;
    } catch {
      check = null; // A schema with something unusual in it. The tool itself will complain if the value is wrong.
    }
    compiled.set(schema, check);
  }
  if (!check) return [];
  const result = check.safeParse(value);
  return result.success ? [] : result.error.issues.slice(0, 10).map((issue) => `${issue.path.join('.') || 'value'}: ${issue.message}`);
}

/** `sandbox.*`, `mcp:github/*` and exact names. */
export function matchesTool(pattern: string, name: string): boolean {
  if (!pattern.includes('*')) return pattern === name;
  const source = pattern.split('*').map((part) => part.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*');
  return new RegExp(`^${source}$`).test(name);
}

/** Finds the JSON in an answer, also when the model wrapped it in a code block or a sentence. */
export function parseJsonAnswer(text: string): { value: unknown } | undefined {
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(text)?.[1];
  const first = text.search(/[{[]/);
  const last = Math.max(text.lastIndexOf('}'), text.lastIndexOf(']'));
  for (const candidate of [text, fenced, first >= 0 && last > first ? text.slice(first, last + 1) : undefined]) {
    if (!candidate) continue;
    try {
      return { value: JSON.parse(candidate) };
    } catch {
      // Try the next way of reading it.
    }
  }
  return undefined;
}
