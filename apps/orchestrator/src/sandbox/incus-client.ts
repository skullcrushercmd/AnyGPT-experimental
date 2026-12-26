import { readFileSync } from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import { AppError } from '../errors.ts';

export interface IncusConnection {
  /** Unix socket on the same machine, or the address of a server with client certificates. */
  socket?: string;
  url?: string;
  certFile?: string;
  keyFile?: string;
  serverCertFile?: string;
  project: string;
}

interface Envelope {
  type: 'sync' | 'async' | 'error';
  metadata: unknown;
  operation?: string;
  error?: string;
  error_code?: number;
}

export class IncusError extends AppError {
  constructor(message: string, status: number) {
    super('sandbox_error', `Incus: ${message}`, status === 404 ? 404 : 502);
    this.name = 'IncusError';
  }
}

export interface RawReply {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
}

/** The parts of the Incus REST API that sandboxes need. */
export class IncusClient {
  private readonly connection: IncusConnection;
  private readonly agent: http.Agent | https.Agent;
  private readonly options: https.RequestOptions;

  constructor(connection: IncusConnection) {
    this.connection = connection;
    if (connection.socket) {
      this.agent = new http.Agent({ keepAlive: true });
      this.options = { socketPath: connection.socket, host: 'incus' };
    } else {
      if (!connection.url || !connection.certFile || !connection.keyFile) throw new Error('Incus needs INCUS_SOCKET, or INCUS_URL with INCUS_CLIENT_CERT_FILE and INCUS_CLIENT_KEY_FILE');
      const url = new URL(connection.url);
      this.agent = new https.Agent({ keepAlive: true });
      this.options = {
        host: url.hostname,
        port: url.port || 8443,
        cert: readFileSync(connection.certFile),
        key: readFileSync(connection.keyFile),
        // An Incus server signs its own certificate. Trusting exactly that one is stricter than trusting its name.
        ...(connection.serverCertFile ? { ca: readFileSync(connection.serverCertFile), checkServerIdentity: () => undefined } : {}),
      };
    }
  }

  raw(method: string, path: string, options: { body?: Buffer | string; headers?: Record<string, string>; timeoutMs?: number; signal?: AbortSignal; maxBytes?: number } = {}): Promise<RawReply> {
    const { timeoutMs = 60_000, maxBytes = 50_000_000 } = options;
    const target = `${path}${path.includes('?') ? '&' : '?'}project=${encodeURIComponent(this.connection.project)}`;
    return new Promise((resolve, reject) => {
      const body = options.body === undefined ? undefined : Buffer.from(options.body);
      const request = (this.connection.socket ? http : https).request(
        { ...this.options, agent: this.agent, method, path: target, headers: { ...(body ? { 'content-length': String(body.length) } : {}), ...options.headers }, signal: options.signal },
        (response) => {
          const chunks: Buffer[] = [];
          let size = 0;
          response.on('data', (chunk: Buffer) => {
            size += chunk.length;
            if (size <= maxBytes) return void chunks.push(chunk);
            reject(new IncusError(`The answer is bigger than ${maxBytes} bytes`, 413));
            request.destroy();
          });
          response.on('end', () => resolve({ status: response.statusCode ?? 0, headers: response.headers, body: Buffer.concat(chunks) }));
          response.on('error', reject);
        },
      );
      request.setTimeout(timeoutMs, () => {
        reject(new IncusError(`No answer to ${method} ${path} within ${Math.round(timeoutMs / 1_000)} seconds`, 504));
        request.destroy();
      });
      request.on('error', reject);
      request.end(body);
    });
  }

  private async envelope(method: string, path: string, body?: unknown, options: { timeoutMs?: number; signal?: AbortSignal } = {}): Promise<Envelope> {
    const reply = await this.raw(method, path, { ...options, ...(body === undefined ? {} : { body: JSON.stringify(body), headers: { 'content-type': 'application/json' } }) });
    let parsed: Envelope;
    try {
      parsed = JSON.parse(reply.body.toString('utf8')) as Envelope;
    } catch {
      throw new IncusError(`HTTP ${reply.status} without a readable answer`, reply.status);
    }
    if (parsed.type === 'error' || reply.status >= 400) throw new IncusError(parsed.error || `HTTP ${reply.status}`, parsed.error_code || reply.status);
    return parsed;
  }

  async get<T>(path: string): Promise<T> {
    return (await this.envelope('GET', path)).metadata as T;
  }

  /** Sends a request and, when Incus works on it in the background, waits until that is done. */
  async call<T = unknown>(method: string, path: string, body?: unknown, options: { timeoutMs?: number; signal?: AbortSignal } = {}): Promise<T> {
    const started = Date.now();
    const limit = options.timeoutMs ?? 300_000;
    const answer = await this.envelope(method, path, body, { signal: options.signal });
    if (answer.type !== 'async' || !answer.operation) return answer.metadata as T;
    const operation = answer.operation.replace(/\?.*$/, '');
    for (;;) {
      const left = limit - (Date.now() - started);
      if (left <= 0) throw new IncusError(`${method} ${path} took longer than ${Math.round(limit / 1_000)} seconds`, 504);
      const seconds = Math.max(1, Math.min(30, Math.ceil(left / 1_000)));
      const state = (await this.envelope('GET', `${operation}/wait?timeout=${seconds}`, undefined, { timeoutMs: (seconds + 20) * 1_000, signal: options.signal })).metadata as { status_code: number; err?: string; metadata?: unknown };
      if (state.status_code === 200) return state.metadata as T;
      if (state.status_code >= 400) throw new IncusError(state.err || 'The operation failed', state.status_code);
    }
  }

  close(): void {
    this.agent.destroy();
  }
}
