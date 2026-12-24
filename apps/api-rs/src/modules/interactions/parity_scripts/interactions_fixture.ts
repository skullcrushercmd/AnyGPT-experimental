// Regenerate: cd apps/api && NODE_ENV=test bun <this file> 2>/dev/null | sed -n '/^{/,$p' > parity_fixture.json (next to the module's tests.rs)
process.env.INTERACTIONS_SIGNING_SECRET = 'test-secret-123';
// The TS module's scrypt call exceeds Node/Bun's default maxmem (32 MiB) and always
// throws; raise the limit so the fixture captures the intended token format.
import crypto from 'crypto';
const origScrypt = crypto.scryptSync;
(crypto as any).scryptSync = (p: any, s: any, k: number, o: any) => origScrypt(p, s, k, { ...o, maxmem: 64 * 1024 * 1024 });
const m = await import('../../../../../api/modules/interactions.ts');
const req: any = { model: 'gemini-2.5-pro', input: 'research ü things', tools: [{ google_search: {} }], response_format: { type: 'object', properties: { a: { type: 'string' } } }, agent: 'deep-research', reasoning: { effort: 'high' } };
const token = m.createInteractionToken(req, 'sk-user-key', 'openai-chat', 10 * 365 * 86400, 'test-secret-123', 'deep-research-gemini-2.5-pro');
const minimal = m.createInteractionToken({ model: 'm', input: 'i' } as any, 'k2', 'gemini', 3600, 'test-secret-123');
const expired = m.createInteractionToken({ model: 'm', input: 'i' } as any, 'k2', 'gemini', -10, 'test-secret-123');
const errs: any = {};
for (const [name, fn] of Object.entries({
  wrongKey: () => m.verifyInteractionToken(minimal, 'other', 'test-secret-123'),
  badFormat: () => m.verifyInteractionToken('abc', 'k2', 'test-secret-123'),
  badSig: () => m.verifyInteractionToken(minimal.split('.')[0] + '.AAAA', 'k2', 'test-secret-123'),
  expired: () => m.verifyInteractionToken(expired, 'k2', 'test-secret-123'),
})) { try { fn(); errs[name] = null; } catch (e: any) { errs[name] = e.message; } }
const normalize = [['deep-research-gemini-2.5-pro', undefined], ['Deep-Research-x', 'custom'], ['deep-research-y', ''], ['gemini', 'a'], ['gemini', undefined]].map(([a, b]) => ({ model: a, agent: b ?? null, v: m.normalizeDeepResearchModel(a as string, b as any) }));
const formats = [null, 'x', [], { type: 'json_schema', json_schema: { schema: { type: 'object' } } }, { type: 'json_schema', json_schema: {} }, { type: 'json_object' }, { type: 'object', properties: { a: 1 } }, { type: 5, properties: {} }, { properties: {} }, { type: { x: 1 }, properties: { b: 1 } }].map((f) => ({ f, v: m.extractOpenAIResponseFormat(f) ?? null }));
console.log(JSON.stringify({ token, minimal, payload: Buffer.from(token.split('.')[0], 'base64url').toString('utf8'), errs, normalize, formats }, null, 1));
