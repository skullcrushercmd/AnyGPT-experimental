import { createHmac } from 'node:crypto';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { getRequestListener } from '@hono/node-server';
import { Hono, type Context } from 'hono';
import { bodyLimit } from 'hono/body-limit';
import { deleteCookie, getCookie, setCookie } from 'hono/cookie';
import { AppError, errorMessage, invalid } from '../errors.ts';
import { safeEqual, sha256 } from '../ids.ts';
import type { Platform } from '../platform.ts';
import { platformApi } from './api.ts';
import { editorApi } from './mcp.ts';
import { errorResponse, type Env } from './router.ts';
import { modelApi } from './v1.ts';

const COOKIE = 'orch_session';
const SESSION_S = 30 * 86_400;
const TYPES: Record<string, string> = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.woff2': 'font/woff2', '.map': 'application/json' };

export interface HttpOptions {
  platform: Platform;
  version: string;
  /** Folder with the web page. Without it there is only the API. */
  webFolder?: string;
}

export function createApp(options: HttpOptions): Hono<Env> {
  const { platform, version } = options;
  const { store, settings, log } = platform;
  const app = new Hono<Env>();
  const failures = new Map<string, { count: number; until: number }>();
  const publicOrigin = settings.ORCH_PUBLIC_URL ? new URL(settings.ORCH_PUBLIC_URL).origin : undefined;

  const signature = (value: string) => createHmac('sha256', store.secrets.sign('session')).update(value).digest('base64url');
  const makeSession = (keyHash: string) => {
    const value = `${keyHash}.${Math.floor(Date.now() / 1_000) + SESSION_S}`;
    return `${value}.${signature(value)}`;
  };
  const readSession = (cookie: string | undefined): string | undefined => {
    const [hash, until, mark] = cookie?.split('.') ?? [];
    if (!hash || !until || !mark || !safeEqual(mark, signature(`${hash}.${until}`)) || Number(until) < Date.now() / 1_000) return undefined;
    return hash;
  };
  /** Slows down anyone who tries out keys. A right key always works, since behind a proxy everyone has the same address. */
  const checkKey = async (address: string, key: string) => {
    const now = Date.now();
    const found = await store.keys.verify(key);
    if (found) return found;
    const entry = failures.get(address);
    const count = entry && entry.until > now ? entry.count + 1 : 1;
    if (failures.size > 10_000) failures.clear();
    failures.set(address, { count, until: count > 10 ? entry!.until : now + 300_000 });
    if (count > 10) throw new AppError('too_many_tries', 'Too many wrong keys. Try again in a few minutes', 429);
    return undefined;
  };
  const addressOf = (c: { env: unknown }) => (c.env as { incoming?: { socket?: { remoteAddress?: string } } } | undefined)?.incoming?.socket?.remoteAddress ?? 'local';

  const onError = (error: unknown, c: Context) => errorResponse(c, error, (cause) => log('error', 'A request failed', { path: c.req.path, error: errorMessage(cause), stack: cause instanceof Error ? cause.stack : undefined }));
  app.onError(onError);
  app.use('*', async (c, next) => {
    await next();
    c.header('x-content-type-options', 'nosniff');
    c.header('referrer-policy', 'same-origin');
    c.header('x-frame-options', 'DENY');
    if (c.res.headers.get('content-type')?.startsWith('text/html')) {
      c.header('content-security-policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'");
    }
  });
  app.use('*', bodyLimit({ maxSize: 25_000_000, onError: () => { throw new AppError('too_large', 'That is too big', 413); } }));

  app.get('/healthz', (c) => c.json({ ok: true }));
  app.get('/readyz', async (c) => {
    try {
      await platform.kv.cmd('PING');
      return c.json({ ok: true });
    } catch {
      return c.json({ ok: false, error: 'Dragonfly does not answer' }, 503);
    }
  });

  // Other apps prove who they are with a signature, not with a key of ours.
  app.post('/hooks/:id', async (c) => {
    const body = await c.req.text();
    if (body.length > 2_000_000) throw new AppError('too_large', 'That is too big', 413);
    const answer = await platform.hooks.receive(c.req.param('id'), { headers: c.req.header(), query: c.req.query(), body });
    return c.json(answer.kind === 'reply' ? (answer.body as object) : answer);
  });

  app.post('/api/session', async (c) => {
    const { key } = (await c.req.json().catch(() => ({}))) as { key?: unknown };
    if (typeof key !== 'string' || !key) throw invalid('Give your key');
    const found = await checkKey(addressOf(c), key.trim());
    if (!found) throw new AppError('unauthorized', 'This key is not known', 401);
    const secure = c.req.url.startsWith('https:') || c.req.header('x-forwarded-proto') === 'https' || Boolean(publicOrigin?.startsWith('https:'));
    setCookie(c, COOKIE, makeSession(sha256(key.trim())), { httpOnly: true, sameSite: 'Strict', secure, path: '/', maxAge: SESSION_S });
    return c.json({ caller: { id: found.id, name: found.name, role: found.role } });
  });
  app.delete('/api/session', (c) => {
    deleteCookie(c, COOKIE, { path: '/' });
    return c.json({ ok: true });
  });

  const api = platformApi(platform, { version });
  app.get('/api/openapi.json', (c) => c.json(api.openapi(settings.ORCH_PUBLIC_URL)));

  const guarded = new Hono<Env>();
  guarded.onError(onError);
  guarded.notFound((c) => c.json({ error: { code: 'not_found', message: 'There is nothing here' } }, 404));
  guarded.use('*', async (c, next) => {
    const header = c.req.header('authorization');
    const bearer = header && /^Bearer\s+(.+)$/i.exec(header)?.[1]?.trim();
    if (bearer) {
      const found = await checkKey(addressOf(c), bearer);
      if (!found) throw new AppError('unauthorized', 'This key is not known', 401);
      c.set('caller', { id: found.id, name: found.name, role: found.role });
      return next();
    }
    const hash = readSession(getCookie(c, COOKIE));
    const found = hash && (await store.keys.byHash(hash));
    if (!found) throw new AppError('unauthorized', 'Sign in first, or send a key as "Authorization: Bearer ..."', 401);
    // A cookie is sent by the browser on its own, so another site must not be able to use it.
    if (!['GET', 'HEAD'].includes(c.req.method)) {
      const origin = c.req.header('origin');
      if (!origin || (origin !== publicOrigin && (!URL.canParse(origin) || new URL(origin).host !== c.req.header('host')))) throw new AppError('wrong_origin', 'This request came from another site', 403);
    }
    c.set('caller', { id: found.id, name: found.name, role: found.role });
    return next();
  });
  guarded.route('/', api.app);
  guarded.route('/', modelApi(platform));
  guarded.route('/', editorApi(platform, { version }));
  for (const path of ['/api/*', '/v1/*', '/mcp']) app.all(path, (c) => guarded.fetch(c.req.raw, c.env));

  if (options.webFolder) {
    const folder = options.webFolder;
    app.get('*', async (c) => {
      try {
        const path = normalize(decodeURIComponent(c.req.path));
        const file = extname(path) ? path : '/index.html';
        if (file.includes('..') || file.includes('\0')) return c.notFound();
        const content = await readFile(join(folder, file));
        const named = /\/assets\//.test(file);
        return c.body(new Uint8Array(content), 200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': named ? 'public, max-age=31536000, immutable' : 'no-cache' });
      } catch {
        return c.notFound();
      }
    });
  }
  app.notFound((c) => c.json({ error: { code: 'not_found', message: 'There is nothing here' } }, 404));
  return app;
}

export async function serve(app: Hono<Env>, options: { host: string; port: number }): Promise<{ url: string; port: number; close(): Promise<void> }> {
  const server = createServer(getRequestListener(app.fetch as never));
  server.requestTimeout = 0; // Runs can take long, and their callers may wait for them.
  server.headersTimeout = 30_000;
  server.keepAliveTimeout = 65_000;
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(options.port, options.host, resolve);
  });
  const { port } = server.address() as { port: number };
  return {
    port,
    url: `http://${options.host.includes(':') ? `[${options.host}]` : options.host}:${port}`,
    close: () =>
      new Promise((resolve) => {
        server.close(() => resolve());
        server.closeIdleConnections();
        setTimeout(() => server.closeAllConnections(), 3_000).unref();
      }),
  };
}
