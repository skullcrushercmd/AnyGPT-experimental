import { setTimeout as sleep } from 'node:timers/promises';
import { AppError, errorMessage } from '../errors.ts';
import { restFromHeaders, ResourceRefused, type Policy, type Pool } from '../pool/pool.ts';
import type { Pricing } from './pricing.ts';
import { Thinking } from './thinking.ts';

export interface ToolCall {
  id: string;
  name: string;
  /** JSON text, exactly as the model wrote it. */
  arguments: string;
}

export type Message =
  | { role: 'system' | 'user'; content: string }
  | { role: 'assistant'; content: string; toolCalls?: ToolCall[] }
  | { role: 'tool'; content: string; toolCallId: string };

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface ChatRequest {
  /** Tried in order. */
  models: string[];
  messages: Message[];
  tools?: ToolSpec[];
  /** Must the model call a tool? */
  toolChoice?: 'auto' | 'required' | 'none';
  temperature?: number;
  maxOutputTokens?: number;
  /** Ask for JSON that fits this schema. */
  schema?: Record<string, unknown>;
  owner: string;
  priority: 0 | 1 | 2;
  signal?: AbortSignal;
  onText?: (text: string) => void;
}

export interface ChatReply {
  text: string;
  /** What it thought first, when AnyGPT passes that on. */
  thinking: string;
  toolCalls: ToolCall[];
  model: string;
  finishReason: string;
  usage: { inputTokens: number; outputTokens: number; estimated: boolean };
  /** `null` when AnyGPT's price list doesn't have the model. */
  costUsd: number | null;
  latencyMs: number;
  /** Time to the first piece of text or tool call. */
  firstMs: number;
  waitedMs: number;
  requestId: string | null;
  /** What went wrong before this answer came. */
  tried: Array<{ model: string; error: string }>;
}

/** The conversation doesn't fit into the model. Sending it again won't help, a shorter one will. */
export const tooLong = (error: unknown): boolean => error instanceof ModelError && TOO_LONG.test(error.message);
const TOO_LONG = /context (?:length|size|window)|maximum context|too many (?:input )?tokens|(?:prompt|input|request) is too long|exceeds? .{0,40}(?:context|tokens? limit|token count)/i;

/** The gateway or the model failed. `retry` says whether the same request may work later. */
export class ModelError extends AppError {
  readonly retry: boolean;
  constructor(message: string, options: { status?: number; retry: boolean }) {
    super('model_error', message, options.status ?? 502);
    this.name = 'ModelError';
    this.retry = options.retry;
  }
}

export const MODELS = 'models';
const MODEL_BREAKER: Policy = { limits: {}, share: {}, breaker: { failures: 4, restMs: 20_000 } };

/** A rough count, good enough to plan with. The gateway reports the real one afterwards. */
export const estimateTokens = (value: unknown): number => Math.ceil((typeof value === 'string' ? value : (JSON.stringify(value) ?? '')).length / 3.6);

interface Options {
  baseUrl: string;
  apiKey: string;
  pool: Pool;
  pricing: Pricing;
  timeoutMs: number;
  retries: number;
  /** Limits of the whole gateway. Read for every call, so a change counts at once. */
  policy: () => Promise<Policy>;
}

/** Talks to AnyGPT's OpenAI-style API. */
export class Gateway {
  private readonly options: Options;
  /** Models that refused a request setting, so it isn't sent again. */
  private readonly without = new Map<string, Set<string>>();

  constructor(options: Options) {
    this.options = options;
  }

  async chat(request: ChatRequest): Promise<ChatReply> {
    const tried: ChatReply['tried'] = [];
    const models = [...new Set(request.models)];
    let last: unknown;
    for (const [position, model] of models.entries()) {
      const more = position < models.length - 1;
      if (more && (await this.options.pool.resting(`model:${model}`)) > 0) {
        tried.push({ model, error: 'resting after failures' });
        continue;
      }
      for (let attempt = 0; attempt <= this.options.retries; attempt++) {
        try {
          return { ...(await this.once(model, request)), tried };
        } catch (error) {
          if (request.signal?.aborted) throw request.signal.reason;
          if (error instanceof ResourceRefused) throw error;
          last = error;
          tried.push({ model, error: errorMessage(error).slice(0, 300) });
          if (!(error instanceof ModelError)) throw error;
          if (error.status === 401 || error.status === 403) throw error;
          if (!error.retry) break;
          // With another model to turn to, one more try here is enough.
          if (attempt < (more ? Math.min(1, this.options.retries) : this.options.retries)) await sleep(300 * 2 ** attempt * (0.75 + Math.random() / 2), undefined, { signal: request.signal });
          else break;
        }
      }
    }
    throw last;
  }

  private async once(model: string, request: ChatRequest): Promise<Omit<ChatReply, 'tried'>> {
    const expected = estimateTokens(request.messages) + estimateTokens(request.tools ?? []) + (request.maxOutputTokens ?? 500);
    const policy = await this.options.policy();
    const lease = await this.options.pool.acquire({
      resource: MODELS,
      policy,
      owner: request.owner,
      priority: request.priority,
      leaseMs: this.options.timeoutMs + 10_000,
      tokens: expected,
      signal: request.signal,
    });
    const started = Date.now();
    const timeout = AbortSignal.timeout(this.options.timeoutMs);
    const signal = request.signal ? AbortSignal.any([request.signal, timeout]) : timeout;
    let restUntil: number | undefined;
    try {
      const response = await this.post(model, request, signal);
      restUntil = restFromHeaders(response.status, Object.fromEntries(response.headers));
      if (!response.ok) throw await failure(response, model);
      const reply = await readAnswer(response, request, started);
      const usage = reply.usage ?? { inputTokens: estimateTokens(request.messages) + estimateTokens(request.tools ?? []), outputTokens: estimateTokens(reply.thinking) + estimateTokens(reply.text) + estimateTokens(reply.toolCalls), estimated: true };
      const costUsd = this.options.pricing.cost(model, usage.inputTokens, usage.outputTokens) ?? null;
      const latencyMs = Date.now() - started;
      if (!reply.text && !reply.toolCalls.length && reply.finishReason !== 'length') throw new ModelError(reply.thinking ? `${model} thought about it, but gave no answer` : `${model} answered with nothing`, { retry: true });
      await lease.release({ result: 'ok', latencyMs, costUsd: costUsd ?? 0, tokens: usage.inputTokens + usage.outputTokens, restUntil });
      await this.options.pool.report(`model:${model}`, MODEL_BREAKER, { result: 'ok', latencyMs });
      return { ...reply, model, usage, costUsd, latencyMs, waitedMs: lease.waitedMs, requestId: response.headers.get('x-request-id') };
    } catch (raw) {
      const stopped = request.signal?.aborted === true;
      const error =
        raw instanceof ModelError
          ? raw
          : timeout.aborted
            ? new ModelError(`${model} did not finish within ${Math.round(this.options.timeoutMs / 1000)} seconds`, { status: 504, retry: true })
            : new ModelError(`AnyGPT could not be reached: ${causeOf(raw)}`, { retry: true });
      const latencyMs = Date.now() - started;
      // One bad model says nothing about the gateway, so the gateway only counts what it can be blamed for.
      const gatewayDown = !stopped && !(raw instanceof ModelError) && !timeout.aborted;
      await lease.release({ result: gatewayDown ? 'failed' : 'neutral', latencyMs, restUntil, error: error.message });
      if (!stopped && error.retry) await this.options.pool.report(`model:${model}`, MODEL_BREAKER, { result: 'failed', latencyMs, error: error.message });
      throw stopped ? request.signal!.reason : error;
    }
  }

  private async post(model: string, request: ChatRequest, signal: AbortSignal): Promise<Response> {
    const refused = this.without.get(model) ?? new Set<string>();
    for (;;) {
      const body = toBody(model, request, refused);
      const response = await fetch(`${this.options.baseUrl.replace(/\/+$/, '')}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', accept: 'text/event-stream, application/json', authorization: `Bearer ${this.options.apiKey}` },
        body: JSON.stringify(body),
        signal,
      });
      if (response.status !== 400 && response.status !== 422) return response;
      // Some models don't know a setting. Leave it out and remember that.
      const text = await response.text();
      const setting = SETTINGS.find((name) => name in body && !refused.has(name) && new RegExp(name.replace('_', '[_ ]'), 'i').test(text));
      if (!setting) return new Response(text, { status: response.status, headers: response.headers });
      refused.add(setting);
      this.without.set(model, refused);
    }
  }

  async embed(model: string, texts: string[], owner = 'memory'): Promise<number[][]> {
    const lease = await this.options.pool.acquire({ resource: MODELS, policy: await this.options.policy(), owner, priority: 1, leaseMs: 70_000, tokens: estimateTokens(texts) });
    const started = Date.now();
    try {
      const response = await fetch(`${this.options.baseUrl.replace(/\/+$/, '')}/embeddings`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${this.options.apiKey}` },
        body: JSON.stringify({ model, input: texts }),
        signal: AbortSignal.timeout(60_000),
      });
      if (!response.ok) throw await failure(response, model);
      const body = (await response.json()) as { data: Array<{ index: number; embedding: number[] }> };
      await lease.release({ result: 'ok', latencyMs: Date.now() - started });
      return body.data.sort((a, b) => a.index - b.index).map((row) => row.embedding);
    } catch (error) {
      await lease.release({ result: error instanceof ModelError ? 'neutral' : 'failed', latencyMs: Date.now() - started, error: errorMessage(error) });
      throw error;
    }
  }

  async models(): Promise<string[]> {
    const response = await fetch(`${this.options.baseUrl.replace(/\/+$/, '')}/models`, {
      headers: { authorization: `Bearer ${this.options.apiKey}` },
      signal: AbortSignal.timeout(15_000),
    });
    if (!response.ok) throw await failure(response, 'The model list');
    const body = (await response.json()) as { data?: Array<{ id: string }> };
    return (body.data ?? []).map((model) => model.id).sort();
  }
}

const SETTINGS = ['response_format', 'tool_choice', 'temperature', 'stream_options', 'parallel_tool_calls', 'max_tokens'] as const;

function toBody(model: string, request: ChatRequest, refused: Set<string>): Record<string, unknown> {
  const body: Record<string, unknown> = { model, messages: request.messages.map(toWire), stream: true, stream_options: { include_usage: true } };
  if (request.tools?.length) {
    body.tools = request.tools.map((tool) => ({ type: 'function', function: tool }));
    if (request.toolChoice && request.toolChoice !== 'auto') body.tool_choice = request.toolChoice;
  }
  if (request.temperature !== undefined) body.temperature = request.temperature;
  if (request.maxOutputTokens !== undefined) body.max_tokens = request.maxOutputTokens;
  if (request.schema) body.response_format = { type: 'json_schema', json_schema: { name: 'answer', schema: request.schema } };
  if (refused.has('max_tokens') && request.maxOutputTokens !== undefined) body.max_completion_tokens = request.maxOutputTokens;
  for (const name of refused) delete body[name];
  return body;
}

function toWire(message: Message): Record<string, unknown> {
  if (message.role === 'tool') return { role: 'tool', tool_call_id: message.toolCallId, content: message.content };
  if (message.role === 'assistant' && message.toolCalls?.length) {
    return {
      role: 'assistant',
      content: message.content || null,
      tool_calls: message.toolCalls.map((call) => ({ id: call.id, type: 'function', function: { name: call.name, arguments: call.arguments || '{}' } })),
    };
  }
  return { role: message.role, content: message.content };
}

interface Chunk {
  error?: { message?: string; code?: unknown } | string;
  choices?: Array<{
    delta?: { content?: string | null; reasoning?: string | null; reasoning_content?: string | null; tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }> };
    message?: { content?: string | null; reasoning?: string | null; reasoning_content?: string | null; tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }> };
    finish_reason?: string | null;
  }>;
  usage?: { prompt_tokens?: number; completion_tokens?: number } | null;
}

type Answer = Pick<ChatReply, 'text' | 'thinking' | 'toolCalls' | 'finishReason' | 'firstMs'> & { usage?: ChatReply['usage'] };

async function readAnswer(response: Response, request: ChatRequest, started: number): Promise<Answer> {
  const calls: Array<{ id: string; name: string; arguments: string }> = [];
  const thinking = new Thinking();
  let text = '';
  let finishReason = '';
  let firstMs = 0;
  let usage: ChatReply['usage'] | undefined;

  const say = (piece: string) => {
    if (!piece) return;
    text += piece;
    request.onText?.(piece);
  };
  const take = (chunk: Chunk) => {
    if (chunk.error) throw new ModelError(typeof chunk.error === 'string' ? chunk.error : (chunk.error.message ?? 'The model stopped with an error'), { retry: true });
    if (chunk.usage && typeof chunk.usage.prompt_tokens === 'number') {
      usage = { inputTokens: chunk.usage.prompt_tokens, outputTokens: chunk.usage.completion_tokens ?? 0, estimated: false };
    }
    const choice = chunk.choices?.[0];
    if (!choice) return;
    const part = choice.delta ?? choice.message;
    if (part && !firstMs && (part.content || part.tool_calls?.length)) firstMs = Date.now() - started;
    if (part?.content) say(thinking.take(part.content));
    else if (part) thinking.text += part.reasoning ?? part.reasoning_content ?? '';
    part?.tool_calls?.forEach((call, position) => {
      // Most providers number the pieces. For the rest, a new id starts a new call.
      const index = 'index' in call && typeof call.index === 'number' ? call.index : call.id && calls.some((known) => known.id === call.id) ? calls.findIndex((known) => known.id === call.id) : call.id ? calls.length : Math.max(0, calls.length - 1 + position);
      const known = (calls[index] ??= { id: '', name: '', arguments: '' });
      if (call.id) known.id = call.id;
      if (call.function?.name) known.name = known.name && call.function.name !== known.name ? known.name + call.function.name : call.function.name;
      if (call.function?.arguments) known.arguments += call.function.arguments;
    });
    if (choice.finish_reason) finishReason = choice.finish_reason;
  };

  if (/json/i.test(response.headers.get('content-type') ?? '')) {
    take((await response.json()) as Chunk);
  } else {
    let ended = false;
    for await (const data of events(response)) {
      if (data === '[DONE]') {
        ended = true;
        break;
      }
      let chunk: Chunk;
      try {
        chunk = JSON.parse(data) as Chunk;
      } catch {
        continue;
      }
      take(chunk);
    }
    if (!ended && !finishReason) throw new ModelError('The answer broke off before it was finished', { retry: true });
  }
  say(thinking.end());
  const toolCalls = calls.filter((call) => call?.name).map((call, index) => ({ ...call, id: call.id || `call_${index}` }));
  return { text, thinking: thinking.text.trim(), toolCalls, finishReason: finishReason || 'stop', firstMs: firstMs || Date.now() - started, usage };
}

/** The data of each server-sent event. */
async function* events(response: Response): AsyncGenerator<string> {
  if (!response.body) return;
  const decoder = new TextDecoder();
  let rest = '';
  for await (const piece of response.body as unknown as AsyncIterable<Uint8Array>) {
    rest += decoder.decode(piece, { stream: true });
    const parts = rest.split(/\r?\n\r?\n/);
    rest = parts.pop()!;
    for (const part of parts) {
      const data = part
        .split(/\r?\n/)
        .filter((line) => line.startsWith('data:'))
        .map((line) => line.slice(5).trimStart())
        .join('\n');
      if (data) yield data;
    }
  }
  const last = /^data:\s*(.+)$/m.exec(rest);
  if (last) yield last[1]!;
}

async function failure(response: Response, model: string): Promise<ModelError> {
  const text = await response.text().catch(() => '');
  let message = text.slice(0, 500);
  try {
    const parsed = JSON.parse(text) as { error?: { message?: string } | string; message?: string };
    message = (typeof parsed.error === 'string' ? parsed.error : parsed.error?.message) ?? parsed.message ?? message;
  } catch {
    // Not JSON. The text itself will do.
  }
  const retry = (response.status === 408 || response.status === 409 || response.status === 429 || response.status >= 500) && !TOO_LONG.test(message);
  return new ModelError(`${model}: ${message || `HTTP ${response.status}`}`, { status: response.status, retry });
}

function causeOf(error: unknown): string {
  const cause = error instanceof Error && error.cause instanceof Error ? error.cause : error;
  return (cause as NodeJS.ErrnoException).code ?? errorMessage(cause);
}
