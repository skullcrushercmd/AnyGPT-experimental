import { useCallback, useEffect, useRef, useState } from 'hono/jsx/dom';

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

let signedOut: () => void = () => undefined;
export const onSignedOut = (listener: () => void) => void (signedOut = listener);

export async function api<T = unknown>(method: 'GET' | 'POST' | 'PUT' | 'DELETE', path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { method, headers: body === undefined ? {} : { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new ApiError('The platform can\'t be reached', 0);
  }
  const data = (await response.json().catch(() => undefined)) as { error?: { message?: string } } | undefined;
  if (response.status === 401 && path !== '/api/session') signedOut();
  if (!response.ok) throw new ApiError(data?.error?.message ?? `HTTP ${response.status}`, response.status);
  return data as T;
}
export const get = <T>(path: string) => api<T>('GET', path);
export const post = <T = unknown>(path: string, body: unknown = {}) => api<T>('POST', path, body);

/** Reads something and keeps it fresh while the page is in view. */
export function useData<T>(path: string | null, everyMs = 0): { data: T | undefined; error: string | undefined; reload: () => Promise<void> } {
  const [state, setState] = useState<{ path: string | null; data?: T; error?: string }>({ path });
  const wanted = useRef(path);
  wanted.current = path;
  const reload = useCallback(async () => {
    if (!path) return;
    try {
      const data = await get<T>(path);
      if (wanted.current === path) setState({ path, data });
    } catch (error) {
      if (wanted.current === path) setState((old) => ({ path, data: old.path === path ? old.data : undefined, error: (error as Error).message }));
    }
  }, [path]);
  useEffect(() => {
    void reload();
    if (!everyMs) return;
    const timer = setInterval(() => document.visibilityState === 'visible' && void reload(), everyMs);
    return () => clearInterval(timer);
  }, [reload, everyMs]);
  return { data: state.path === path ? state.data : undefined, error: state.path === path ? state.error : undefined, reload };
}

// ------------------------------------------------------------------ messages

type Toast = { text: string; bad: boolean } | undefined;
let show: (toast: Toast) => void = () => undefined;
export const onToast = (listener: (toast: Toast) => void) => void (show = listener);
export const say = (text: string) => show({ text, bad: false });
export const complain = (error: unknown) => show({ text: error instanceof Error ? error.message : String(error), bad: true });

/** Does something once at a time, and says so when it fails. */
export function useAction(): [boolean, (work: () => Promise<unknown>, done?: string) => Promise<void>] {
  const [busy, setBusy] = useState(false);
  const act = useCallback(async (work: () => Promise<unknown>, done?: string) => {
    setBusy(true);
    try {
      await work();
      if (done) say(done);
    } catch (error) {
      complain(error);
    } finally {
      setBusy(false);
    }
  }, []);
  return [busy, act];
}

// --------------------------------------------------------------------- types

export type Status = 'queued' | 'running' | 'waiting' | 'succeeded' | 'failed' | 'cancelled';
export interface RunRow {
  id: string;
  workflow: string;
  status: Status;
  trigger: string;
  input?: string;
  error: { code: string; message: string; node?: string } | null;
  costUsd: number;
  modelCalls: number;
  toolCalls: number;
  activeMs: number;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}
export interface Run extends Omit<RunRow, 'input'> {
  input: unknown;
  output: { text: string; data?: unknown } | null;
  inputTokens: number;
  outputTokens: number;
  parentRunId: string | null;
  createdBy: string;
  metadata: Record<string, unknown>;
}
export interface Question {
  id: string;
  runId: string;
  workflow: string;
  title: string;
  details: string | null;
  options: Array<{ id: string; description: string }>;
  tool: string | null;
  args: unknown;
  createdAt: number;
  expiresAt: number | null;
  answer: { choice: string; by: string; note?: string } | null;
}
export interface RunEvent {
  id: string;
  at: number;
  type: string;
  node: string | null;
  data: Record<string, any>;
}
export interface Overview {
  version: string;
  caller: { name: string; role: 'viewer' | 'operator' | 'admin' };
  runs: Record<Status, number>;
  queue: { depth: number; oldestMs: number };
  halted: { by: string; at: number; reason: string } | null;
  today: { spentUsd: number; capUsd: number | null };
  questions: number;
  sandbox: boolean;
  care: 'off' | 'suggest' | 'auto';
  pricing: boolean;
}
export interface Stored<T = Record<string, any>> {
  name: string;
  version: number;
  updatedAt: string;
  spec: T;
}
export const KINDS = { workflow: 'Workflows', agent: 'Agents', skill: 'Skills', api: 'APIs', ability: 'Abilities', 'mcp-server': 'MCP servers', monitor: 'Monitors' } as const;
export type Kind = keyof typeof KINDS;
