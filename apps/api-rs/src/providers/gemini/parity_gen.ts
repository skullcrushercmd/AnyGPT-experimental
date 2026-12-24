// Generates parity_fixture.json: runs the TypeScript providers (apps/api/providers/
// {gemini,openrouter,imagen}.ts) against a local mock upstream and records what they return
// and every request they send, so the Rust port can be checked against the same scenarios.
// Usage, from an empty scratch dir (the TS error logger writes ./logs there):
//   python3 <dir>/parity_scenarios.py scenarios.json
//   bun <dir>/parity_gen.ts scenarios.json <dir>/parity_fixture.json
// ANYGPT_API_DIR overrides the location of apps/api (default: next to apps/api-rs).
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const API = process.env.ANYGPT_API_DIR ?? fileURLToPath(new URL('../../../../api', import.meta.url));
const { GeminiAI } = await import(`${API}/providers/gemini.ts`);
const { OpenRouterAI } = await import(`${API}/providers/openrouter.ts`);
const { ImagenAI } = await import(`${API}/providers/imagen.ts`);

const [scenarioPath, outPath] = process.argv.slice(2);
const { scenarios } = JSON.parse(readFileSync(scenarioPath, 'utf8'));

let routes: any[] = [];
let used: number[] = [];
let captured: any[] = [];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const server = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(req) {
    const url = new URL(req.url);
    const text = await req.text();
    let body: any = null;
    if (text) { try { body = JSON.parse(text); } catch { body = text; } }
    captured.push({
      method: req.method,
      path: url.pathname,
      apiKey: url.searchParams.get('key') ?? req.headers.get('x-goog-api-key'),
      authorization: req.headers.get('authorization'),
      referer: req.headers.get('http-referer'),
      title: req.headers.get('x-title'),
      contentType: req.headers.get('content-type'),
      body,
    });
    const idx = routes.findIndex((r, i) => r.method === req.method && r.path === url.pathname && (r.times === undefined || used[i] < r.times));
    if (idx < 0) return new Response(JSON.stringify({ error: { message: 'unmatched mock route' } }), { status: 418 });
    used[idx]++;
    const r = routes[idx];
    if (r.sse) {
      const enc = new TextEncoder();
      const stream = new ReadableStream({
        async start(controller) {
          for (const ev of r.sse) { controller.enqueue(enc.encode(ev)); await sleep(5); }
          controller.close();
        },
      });
      return new Response(stream, { status: r.status, headers: { 'content-type': 'text/event-stream' } });
    }
    if (r.json !== undefined) return new Response(JSON.stringify(r.json), { status: r.status, headers: { 'content-type': 'application/json' } });
    return new Response(r.text ?? '', { status: r.status, headers: { 'content-type': 'text/plain' } });
  },
});
const base = `http://127.0.0.1:${server.port}`;
const realFetch = globalThis.fetch;
globalThis.fetch = ((input: any, init?: any) => {
  const u = typeof input === 'string' ? input : input.url;
  return realFetch(u.replace('https://generativelanguage.googleapis.com', base), init);
}) as any;

const norm = (s: string) => String(s).replace(/\(latency \d+ms\)/g, '(latency Nms)');
const plainError = (e: any) => {
  const out: any = { message: norm(e?.message) };
  for (const [k, v] of Object.entries(e ?? {})) if (k !== 'message' && k !== 'stack' && k !== 'response' && k !== 'config' && k !== 'request') out[k] = v;
  return JSON.parse(JSON.stringify(out));
};
const clean = (v: any) => { const { latency, anystream, ...rest } = v ?? {}; return JSON.parse(JSON.stringify(rest)); };

const out: any[] = [];
for (const sc of scenarios) {
  routes = sc.routes; used = routes.map(() => 0); captured = [];
  let provider: any;
  if (sc.provider === 'gemini') provider = new GeminiAI(sc.apiKey);
  else if (sc.provider === 'openrouter') provider = new OpenRouterAI(sc.apiKey, `${base}/api/v1/chat/completions`, sc.ctor ?? {});
  else provider = sc.ctor?.modelId ? new ImagenAI(sc.apiKey, sc.ctor.modelId) : new ImagenAI(sc.apiKey);
  const message = JSON.parse(JSON.stringify(sc.message));
  let result: any;
  if (sc.op === 'send') {
    try { result = { ok: true, value: clean(await provider.sendMessage(message)) }; }
    catch (e: any) { result = { ok: false, error: plainError(e) }; }
  } else if (sc.op === 'stream') {
    const chunks: any[] = [];
    try { for await (const c of provider.sendMessageStream(message)) chunks.push(clean(c)); result = { chunks }; }
    catch (e: any) { result = { chunks, error: plainError(e) }; }
  } else {
    const pt = await provider.createPassthroughStream(message);
    let body = '';
    for await (const c of pt.upstream) body += Buffer.from(c).toString('utf8');
    result = { mode: pt.mode, body };
  }
  out.push({ ...sc, expected: { result, requests: captured } });
  console.error(`${sc.name}: ${JSON.stringify(result).slice(0, 160)}`);
}
writeFileSync(outPath, JSON.stringify({ generatedBy: 'gen.ts against apps/api/providers (TypeScript)', scenarios: out }, null, 1));
server.stop(true);
process.exit(0);
