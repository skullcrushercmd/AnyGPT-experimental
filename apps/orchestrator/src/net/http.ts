import { request as httpRequest, type IncomingMessage } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { Readable as ReadableWeb, type Readable } from 'node:stream';
import { createBrotliDecompress, createGunzip, createInflate } from 'node:zlib';
import { AppError } from '../errors.ts';
import type { NetGuard } from './guard.ts';

export interface HttpRequest {
  url: string;
  method?: string;
  headers?: Record<string, string>;
  body?: string | Buffer;
  timeoutMs?: number;
  /** Reading stops here, and `truncated` says so. */
  maxBytes?: number;
  signal?: AbortSignal;
  maxRedirects?: number;
}

export interface HttpReply {
  status: number;
  headers: Record<string, string>;
  /** The address that answered, after redirects. */
  url: string;
  body: Buffer;
  truncated: boolean;
}

const AGENT = 'Mozilla/5.0 (compatible; AnyGPT-Orchestrator/1.0)';

/** One HTTP call that can't reach private addresses, never runs forever and never reads too much. */
export async function http(guard: NetGuard, input: HttpRequest): Promise<HttpReply> {
  const timeoutMs = input.timeoutMs ?? 30_000;
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = input.signal ? AbortSignal.any([input.signal, timeout]) : timeout;
  let url = new URL(input.url);
  let method = (input.method ?? 'GET').toUpperCase();
  let body = input.body;
  let headers = Object.fromEntries(Object.entries(input.headers ?? {}).map(([name, value]) => [name.toLowerCase(), value]));
  try {
    for (let hop = 0; ; hop++) {
      guard.checkUrl(url);
      const reply = await once(guard, url, method, headers, body, input.maxBytes ?? 2_000_000, signal);
      const location = reply.headers.location;
      if (![301, 302, 303, 307, 308].includes(reply.status) || !location) return reply;
      if (hop >= (input.maxRedirects ?? 5)) throw new AppError('too_many_redirects', `${input.url} redirects too often`, 502);
      const next = new URL(location, url);
      if (next.origin !== url.origin) {
        // Keys and cookies are meant for the first site only.
        headers = Object.fromEntries(Object.entries(headers).filter(([name]) => ['accept', 'accept-language', 'user-agent', 'content-type'].includes(name)));
      }
      if (reply.status === 303 || ((reply.status === 301 || reply.status === 302) && method === 'POST')) {
        method = method === 'HEAD' ? 'HEAD' : 'GET';
        body = undefined;
        delete headers['content-type'];
      }
      url = next;
    }
  } catch (error) {
    if (timeout.aborted && !input.signal?.aborted) throw new AppError('timeout', `${url.host} did not answer within ${Math.round(timeoutMs / 1000)} seconds`, 504);
    if (input.signal?.aborted) throw input.signal.reason;
    if (error instanceof AppError) throw error;
    const cause = error as NodeJS.ErrnoException;
    throw new AppError('unreachable', `${url.host} could not be reached (${cause.code ?? cause.message})`, 502);
  }
}

function once(
  guard: NetGuard,
  url: URL,
  method: string,
  headers: Record<string, string>,
  body: string | Buffer | undefined,
  maxBytes: number,
  signal: AbortSignal,
): Promise<HttpReply> {
  return new Promise((resolve, reject) => {
    const payload = typeof body === 'string' ? Buffer.from(body) : body;
    const request = (url.protocol === 'https:' ? httpsRequest : httpRequest)(
      url,
      {
        method,
        signal,
        lookup: guard.lookup,
        headers: {
          'user-agent': AGENT,
          accept: '*/*',
          'accept-encoding': 'gzip, deflate, br',
          ...headers,
          ...(payload ? { 'content-length': String(payload.length) } : {}),
        },
      },
      (response) => {
        const chunks: Buffer[] = [];
        let size = 0;
        const done = (truncated: boolean) =>
          resolve({ status: response.statusCode ?? 0, headers: flat(response), url: url.href, body: Buffer.concat(chunks), truncated });
        const stream = method === 'HEAD' ? response : decoded(response);
        stream.on('data', (chunk: Buffer) => {
          if (size >= maxBytes) return;
          const kept = chunk.subarray(0, maxBytes - size);
          chunks.push(kept);
          size += kept.length;
          if (kept.length < chunk.length) {
            done(true);
            response.destroy();
          }
        });
        stream.on('end', () => done(false));
        stream.on('error', reject);
        if (stream !== response) response.on('error', reject);
      },
    );
    request.on('error', reject);
    request.end(payload);
  });
}

function decoded(response: IncomingMessage): Readable {
  const encoding = response.headers['content-encoding']?.toLowerCase();
  if (encoding === 'gzip' || encoding === 'x-gzip') return response.pipe(createGunzip());
  if (encoding === 'br') return response.pipe(createBrotliDecompress());
  if (encoding === 'deflate') return response.pipe(createInflate());
  return response;
}

const flat = (response: IncomingMessage) =>
  Object.fromEntries(Object.entries(response.headers).map(([name, value]) => [name, Array.isArray(value) ? value.join(', ') : (value ?? '')]));

/** The same protection for libraries that bring their own calls and expect `fetch`. Answers can stream. */
export function guardedFetch(guard: NetGuard): (input: string | URL, init?: RequestInit) => Promise<Response> {
  return async (input, init = {}) => {
    const url = new URL(input);
    guard.checkUrl(url);
    const headers = Object.fromEntries(new Headers(init.headers));
    const body = init.body === undefined || init.body === null ? undefined : typeof init.body === 'string' ? Buffer.from(init.body) : Buffer.from(await new Response(init.body).arrayBuffer());
    return new Promise<Response>((resolve, reject) => {
      const request = (url.protocol === 'https:' ? httpsRequest : httpRequest)(
        url,
        { method: init.method ?? 'GET', headers: { 'user-agent': AGENT, ...headers, ...(body ? { 'content-length': String(body.length) } : {}) }, lookup: guard.lookup, signal: init.signal ?? undefined },
        (response) => {
          const status = response.statusCode ?? 502;
          const empty = status === 204 || status === 205 || status === 304 || init.method === 'HEAD';
          resolve(new Response(empty ? null : (ReadableWeb.toWeb(response) as unknown as ReadableStream), { status, statusText: response.statusMessage, headers: flat(response) }));
          if (empty) response.resume();
        },
      );
      request.on('error', reject);
      request.end(body);
    });
  };
}
