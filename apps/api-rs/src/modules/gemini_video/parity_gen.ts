// Generates parity_fixture.json: runs apps/api/modules/{geminiVideo,openaiAudio}.ts against a
// local bun mock upstream for every scenario in parity_scenarios.json and records what the
// functions return / write to the response and every request they send upstream.
// openaiProviderSelection and userData are replaced with stubs (the provider key points at
// the mock; billing calls are recorded).
// Usage, from an empty scratch dir:
//   bun <dir>/parity_gen.ts <dir>/parity_scenarios.json <dir>/parity_fixture.json
// ANYGPT_API_DIR overrides the location of apps/api (default: next to apps/api-rs).
import { mock } from 'bun:test';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const API = process.env.ANYGPT_API_DIR ?? fileURLToPath(new URL('../../../../api', import.meta.url));

let base = '';
let billed: any[] = [];
mock.module(`${API}/modules/openaiProviderSelection.js`, () => ({
  enforceModelCapabilities: async () => true,
  pickOpenAIProviderKey: async () => ({ apiKey: 'sk-test-key', baseUrl: base }),
}));
mock.module(`${API}/modules/userData.js`, () => ({
  updateUserTokenUsage: async (tokens: number, key: string) => { billed.push([tokens, key]); },
}));
const video = await import(`${API}/modules/geminiVideo.ts`);
const audio = await import(`${API}/modules/openaiAudio.ts`);

const [scenarioPath, outPath] = process.argv.slice(2);
const { scenarios } = JSON.parse(readFileSync(scenarioPath, 'utf8'));

let routes: any[] = [];
let used: number[] = [];
let captured: any[] = [];
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const subst = (v: any): any => typeof v === 'string' ? v.split('{{BASE}}').join(base)
  : Array.isArray(v) ? v.map(subst)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, subst(x)])) : v;
const unsubst = (v: any): any => typeof v === 'string' ? v.split(base).join('{{BASE}}')
  : Array.isArray(v) ? v.map(unsubst)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, unsubst(x)])) : v;
const b64 = (u: Uint8Array) => Buffer.from(u).toString('base64');
const dispParam = (d: string, key: string) => {
  const m = d.match(new RegExp(`(?:^|[ ;])${key}="([^"]*)"`));
  return m ? m[1] : null;
};
function parseMultipart(body: Buffer, boundary: string): any[] {
  const delim = `--${boundary}`;
  const parts: any[] = [];
  let pos = body.indexOf(delim);
  if (pos < 0) return parts;
  pos += delim.length;
  while (!body.subarray(pos, pos + 2).equals(Buffer.from('--'))) {
    const start = pos + 2;
    const headEnd = body.indexOf('\r\n\r\n', start);
    if (headEnd < 0) break;
    const head = body.subarray(start, headEnd).toString('utf8');
    const dataStart = headEnd + 4;
    const next = body.indexOf(`\r\n${delim}`, dataStart);
    if (next < 0) break;
    const data = body.subarray(dataStart, next);
    let name: any = null, filename: any = null, contentType: any = null;
    for (const line of head.split('\r\n')) {
      const i = line.indexOf(':');
      const k = (i < 0 ? line : line.slice(0, i)).toLowerCase();
      const v = i < 0 ? '' : line.slice(i + 1).trim();
      if (k === 'content-disposition') { name = dispParam(v, 'name'); filename = dispParam(v, 'filename'); }
      else if (k === 'content-type') contentType = v;
    }
    if (filename !== null) parts.push({ name, filename, contentType, base64: b64(data) });
    else parts.push({ name, value: data.toString('utf8') });
    pos = next + 2 + delim.length;
  }
  return parts;
}

const server = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(req) {
    const url = new URL(req.url);
    const rawCt = req.headers.get('content-type');
    let contentType: any = rawCt;
    let body: any = null;
    if (rawCt && rawCt.toLowerCase().startsWith('multipart/form-data')) {
      contentType = 'multipart/form-data';
      // Parsed by hand (bun's formData() rewrites part types from the file extension).
      const boundary = (rawCt.split('boundary=')[1] ?? '').replace(/^"|"$/g, '');
      const parts = parseMultipart(Buffer.from(await req.arrayBuffer()), boundary);
      body = { multipart: parts };
    } else {
      const text = await req.text();
      if (text) { try { body = JSON.parse(text); } catch { body = text; } }
    }
    captured.push({
      method: req.method, path: url.pathname, query: url.search.replace(/^\?/, ''),
      apiKey: req.headers.get('x-goog-api-key'), authorization: req.headers.get('authorization'),
      contentType, body,
    });
    const idx = routes.findIndex((r, i) => r.method === req.method && r.path === url.pathname && (r.times === undefined || used[i] < r.times));
    if (idx < 0) return new Response(JSON.stringify({ error: { message: 'unmatched mock route' } }), { status: 418 });
    used[idx]++;
    const r = subst(routes[idx]);
    const headers: Record<string, string> = { ...(r.headers ?? {}) };
    const hasCt = Object.keys(headers).some((k) => k.toLowerCase() === 'content-type');
    if (r.chunks) {
      const enc = new TextEncoder();
      const stream = new ReadableStream({
        async start(controller) {
          for (const c of r.chunks) { await sleep(r.chunkDelayMs ?? 5); controller.enqueue(enc.encode(c)); }
          controller.close();
        },
      });
      return new Response(stream, { status: r.status, headers });
    }
    if (r.json !== undefined) {
      if (!hasCt) headers['content-type'] = 'application/json';
      return new Response(JSON.stringify(r.json), { status: r.status, headers });
    }
    // Bun's server adds `application/octet-stream` to untyped binary bodies (the axum mock mirrors it).
    if (r.base64 !== undefined) return new Response(new Uint8Array(Buffer.from(r.base64, 'base64')), { status: r.status, headers });
    if (!hasCt) headers['content-type'] = 'text/plain;charset=utf-8';
    return new Response(r.text ?? '', { status: r.status, headers });
  },
});
base = `http://127.0.0.1:${server.port}`;

class FakeRes {
  statusCode = 200; headers: Record<string, string> = {}; chunks: Buffer[] = []; completed = false;
  status(c: number) { this.statusCode = c; return this; }
  setHeader(k: string, v: any) { this.headers[k.toLowerCase()] = String(v); return this; }
  json(o: any) { this.headers['content-type'] = 'application/json'; this.chunks.push(Buffer.from(JSON.stringify(o))); this.completed = true; }
  write(v: any) { this.chunks.push(Buffer.from(v)); return true; }
  end(v?: any) { if (v !== undefined) this.chunks.push(Buffer.from(v)); this.completed = true; }
}

const errOut = (e: any) => ({ message: unsubst(e?.message), statusCode: e?.statusCode ?? null, providerId: e?.providerId ?? null });
const normId = (v: any) => JSON.parse(JSON.stringify(v ?? null).replace(/gvid_[0-9a-f]{32}/g, 'gvid_X'));

const out: any[] = [];
for (const sc of scenarios) {
  routes = sc.routes; used = routes.map(() => 0); captured = []; billed = [];
  const a = subst(sc.args);
  const rec: any = { name: sc.name };
  try {
    if (sc.kind === 'generate') {
      const r = await video.requestGeminiVideoGeneration({ ...a, upstreamTimeoutMs: 5000 });
      rec.result = normId(unsubst({ responseJson: r.responseJson, requestId: r.requestId, provider: r.provider }));
    } else if (sc.kind === 'poll') {
      const op = await video.getGeminiVideoOperation(a.provider, 5000);
      rec.result = unsubst({
        operation: op,
        payload: video.buildGeminiVideoStatusPayload(a.requestId, a.provider, op),
        cacheUpdate: video.buildGeminiVideoCacheUpdate(a.provider, op),
        uri: video.extractGeminiGeneratedVideoUri(op),
      });
    } else if (sc.kind === 'download') {
      const r = await video.downloadGeminiVideoContent({ provider: a.provider, upstreamTimeoutMs: 5000 });
      // The route's Gemini branch of GET /v1/videos/:id/content.
      const body = new Uint8Array(await r.upstreamRes.arrayBuffer());
      rec.result = unsubst({
        contentUri: r.contentUri, mimeType: r.mimeType, hasOperation: r.operation !== null,
        contentType: r.upstreamRes.headers.get('content-type') || r.mimeType || 'video/mp4',
        cacheControl: r.upstreamRes.headers.get('cache-control'),
        bodyBase64: b64(body),
      });
    } else if (sc.kind === 'tts' || sc.kind === 'stt') {
      const res = new FakeRes();
      if (sc.kind === 'tts') {
        await audio.forwardTtsToOpenAI({ modelId: a.modelId, input: a.input, voice: a.voice ?? undefined, responseFormat: a.responseFormat ?? undefined, speed: a.speed ?? undefined, stream: a.stream, userApiKey: 'user-key', response: res as any, upstreamTimeoutMs: 5000 });
      } else {
        await audio.forwardSttToOpenAI({ modelId: a.modelId, audio: a.audio, language: a.language ?? undefined, prompt: a.prompt ?? undefined, temperature: a.temperature ?? undefined, responseFormat: a.responseFormat ?? undefined, userApiKey: 'user-key', response: res as any, upstreamTimeoutMs: 5000 });
      }
      const body = Buffer.concat(res.chunks);
      let parsed: any = null;
      try { parsed = JSON.parse(body.toString('utf8')); if (parsed && typeof parsed === 'object' && 'timestamp' in parsed) parsed.timestamp = 'T'; } catch { parsed = null; }
      rec.result = { status: res.statusCode, contentType: res.headers['content-type'] ?? null, json: parsed, bodyBase64: parsed === null ? b64(body) : null, billed };
    }
  } catch (e: any) {
    rec.error = errOut(e);
  }
  rec.captured = unsubst(captured);
  out.push(rec);
}
server.stop(true);
writeFileSync(outPath, JSON.stringify({ results: out }, null, 1) + '\n');
console.log(`wrote ${out.length} results`);
