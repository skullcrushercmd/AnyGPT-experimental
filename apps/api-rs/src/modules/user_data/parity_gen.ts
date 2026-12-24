// Generates parity.json (next to this file): TS results that the Rust tests in
// user_data/, plan_access/, key_usage/, middleware_factory/ and openai_route_support/
// compare against. Run from apps/api:
//   cd apps/api && NODE_ENV=test bun ../api-rs/src/modules/user_data/parity_gen.ts
// The clock is frozen at NOW.
import { setSystemTime } from "bun:test";
const NOW = "2026-03-15T12:34:56.789Z";
setSystemTime(new Date(NOW));

const API = process.cwd();
const ud = await import(`${API}/modules/userData.ts`);
const pa = await import(`${API}/modules/planAccess.ts`);
const ku = await import(`${API}/modules/keyUsage.ts`);
const mf = await import(`${API}/modules/middlewareFactory.ts`);
const ors = await import(`${API}/modules/openaiRouteSupport.ts`);

const out: any[] = [];
const run = (fn: string, args: any[], f: () => any) => {
  try {
    const r = f();
    out.push({ fn, args, result: r === undefined ? null : r });
  } catch (e: any) {
    out.push({ fn, args, error: e?.message ?? String(e) });
  }
};

for (const v of [5, 5.9, 0, -1, "7", "abc", null, true, 1e21, "0x10", [3]]) {
  run("normalizeRateLimitValue", [v], () => ud.normalizeRateLimitValue(v));
}
for (const t of [
  { rps: 10.5, rpm: null, rpd: "100", max_tokens: 5, x: 1 },
  { rpm: -3, display_name: "A" },
]) run("normalizeTierRateLimits", [t], () => ud.normalizeTierRateLimits(t as any));

const users = [
  { userId: "u1", role: "user", tier: "free", tokenUsage: 1500.7, requestCount: 12, estimatedCost: 0.1234567, paidTokenUsage: 100, extra: "x" },
  { userId: "u2", role: "admin", tier: "pro", tokenUsage: "abc", requestCount: -4, estimatedCost: "0.5" },
];
for (const u of users) {
  run("settleUserBillingPeriod", [u, "2026-01-02T03:04:05.000Z"], () => ud.settleUserBillingPeriod({ ...u } as any, "2026-01-02T03:04:05.000Z"));
  run("resetUserUsageAccounting", [u, "2026-01-02T23:59:59.000Z"], () => ud.resetUserUsageAccounting({ ...u } as any, "2026-01-02T23:59:59.000Z"));
}
run("buildFreshUsageAccounting", ["2026-02-01T00:00:00.000Z"], () => ud.buildFreshUsageAccounting("2026-02-01T00:00:00.000Z"));

const img = "data:image/png;base64," + "QUJD".repeat(4);
const aud = "data:audio/wav;base64,UklGRg==";
const bodies: any[] = [
  null,
  "str",
  [],
  { messages: "x", model: "m" },
  { messages: [], model: "" },
  { messages: [{ role: "user", content: "hi" }], model: "x".repeat(201) },
  { messages: [{ content: "hi" }], model: "m" },
  { messages: [{ role: "r".repeat(33), content: "hi" }], model: "m" },
  { messages: [{ role: "user", content: 5 }], model: "m" },
  { messages: [{ role: "user", content: "hi" }], model: "gpt-4o", max_tokens: "12.7px" },
  { messages: [{ role: "user", content: "hi" }], model: "gpt-4o", max_tokens: 0 },
  { messages: [{ role: "user", content: "hi" }], model: "gpt-4o", max_tokens: true },
  { messages: [{ role: "user", content: "hi" }], model: "gpt-4o", max_tokens: null },
  { messages: [{ role: "assistant", content: "only" }], model: "m" },
  { messages: [{ role: "system", content: "s" }, { role: "user", content: "a" }, { role: "assistant", content: "b" }], model: "m" },
  { messages: [{ role: "user", content: "a" }, { role: "assistant", content: null, tool_calls: [{ id: "t1" }] }, { role: "tool", content: "r", tool_call_id: "  t1 ", name: " fn " }, { role: "user", content: "c" }], model: "m" },
  { messages: [{ role: "user", content: `look ${img} and ${aud} end` }], model: "m" },
  { messages: [{ role: "user", content: `${img}` }], model: "m" },
  { messages: [{ role: "user", content: "data:text/plain;base64,QUJD only" }], model: "m" },
  { messages: [{ role: "user", content: [{ type: "TEXT", text: `x ${img}` }, { type: "input_text", text: `y ${aud}` }, "raw", { type: "image_url", image_url: { url: "https://e.x/i.png" } }] }], model: "m" },
  { messages: [{ role: "user", content: [{ text: "no type" }] }], model: "m" },
  { messages: [{ role: "user", content: [{ type: "text" }] }], model: "m" },
  { messages: [{ role: "user", content: [{ type: "image_url", image_url: {} }] }], model: "m" },
  { messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "https://e.x/" + "a".repeat(5000) } }] }], model: "m" },
  { messages: [{ role: "user", content: [{ type: "input_audio", input_audio: { data: "AAA" } }] }], model: "m" },
  { messages: [{ role: "system", content: "s1" }, { role: "user", content: "u1" }, { role: "developer", content: "d1" }, { role: "user", content: "u2" }], model: "gpt-5-mini" },
  { messages: [{ role: "system", content: "s1" }, { role: "user", content: "u1" }, { role: "user", content: "u2" }], model: "gpt-5-mini", tools: [{ type: "function" }] },
  { messages: [{ role: "system", content: "s1" }, { role: "user", content: "u1" }, { role: "user", content: "u2" }], model: "gpt-5-mini", tool_choice: null },
  { messages: [{ role: "user", content: "u1" }, { role: "user", content: "u2" }], model: "claude-3" },
  { messages: Array.from({ length: 205 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `m${i}` })).concat([{ role: "system", content: "sys" }, { role: "user", content: "last" }]), model: "m" },
  { messages: [{ role: "user", content: [{ type: "text", text: "a" }], extra: 1 }], model: "m" },
];
for (const b of bodies) run("extractMessageFromRequestBody", [b], () => ud.extractMessageFromRequestBody(b));

const tiers: any[] = [
  undefined,
  {},
  { allowed_models: ["gpt-4*", " claude-*", "", "gpt-4*"], display_name: "  Pro ", description: "", features: ["a", "a", " b ", 3], rps: 10, rpm: "60", rpd: 0, soft_rpd: null, billing_period_request_target: 9000.5, max_tokens: -1, support: { channel: " email ", contact: "", url: "https://x" }, public_metadata: { " k ": 1, "": 2, o: { a: 1 }, n: null, s: "v" } },
  { blocked_models: ["*free*", "models/x"] },
  { allowed_models: ["*"], blocked_models: ["openai/gpt-4o"] },
  "notatier",
];
const modelIds = ["gpt-4o", "GPT-4O-mini", "openai/gpt-4o", "models/claude-3-opus", "llama:free", "x", "a/b/", "", "gpt-4\nx"];
for (const t of tiers) {
  run("getPublicModelAccessMode", [t ?? null], () => pa.getPublicModelAccessMode(t));
  for (const m of modelIds) run("isModelAllowedForTier", [m, t ?? null], () => pa.isModelAllowedForTier(m, t));
  run("buildModelAccessError", ["gpt-4o", t ?? null], () => pa.buildModelAccessError("gpt-4o", t));
  run("filterModelsForTier", [{ object: "list", data: [{ id: "gpt-4o" }, { id: "llama:free" }, { name: "noid" }, { id: "models/x" }] }, t ?? null], () =>
    pa.filterModelsForTier({ object: "list", data: [{ id: "gpt-4o" }, { id: "llama:free" }, { name: "noid" }, { id: "models/x" }] } as any, t));
  for (const vc of [null, 12.9, -3]) run("buildPublicPlanPayload", ["pro", t ?? null, vc], () => pa.buildPublicPlanPayload("pro", t, { visibleModelCount: vc }));
}
run("assertModelAllowedForTier", ["llama:free", tiers[3]], () => { try { pa.assertModelAllowedForTier("llama:free", tiers[3]); return "ok"; } catch (e: any) { return { ...e, message: e.message }; } });

const snapUsers = [
  { userId: "u1", role: "user", tier: "t", tokenUsage: 1500, requestCount: 40, paidTokenUsage: 500, paidRequestCount: 10, estimatedCost: 1.2345678, paidEstimatedCost: 0.2, dailyRequestDate: "2026-03-15", dailyRequestCount: 12, billingPeriodStartedAt: "2026-03-01T00:00:00.000Z", lastBillingSettlementAt: "2026-02-28T00:00:00.000Z" },
  { userId: "u2", role: "admin", tier: "t", tokenUsage: "x", requestCount: 3, paidTokenUsage: 9999, dailyRequestDate: "2026-03-14", dailyRequestCount: 50, billingPeriodStartedAt: "garbage" },
  { tier: "t" },
];
const snapTiers = [
  { max_tokens: 1000, soft_rpd: 10, rpd: 20, billing_period_request_target: 100 },
  { max_tokens: null, soft_rpd: 12, rpd: 100 },
  { max_tokens: 0, soft_rpd: 5 },
  undefined,
];
for (const u of snapUsers) for (const t of snapTiers) {
  run("deriveKeyUsageSnapshot", [u, t ?? null], () => ku.deriveKeyUsageSnapshot(u as any, t));
}
run("buildKeyDetailsPayload", ["sk-test-1234567890", snapUsers[0], snapTiers[0], "redis"], () => ku.buildKeyDetailsPayload("sk-test-1234567890", snapUsers[0] as any, snapTiers[0], "redis"));
run("buildKeyDetailsPayload", ["abc", snapUsers[2], snapTiers[1], "cache"], () => ku.buildKeyDetailsPayload("abc", snapUsers[2] as any, snapTiers[1], "cache"));

for (const v of [null, "", "  ", "Bearer abc", "bearer   xyz  ", "Bearer", "Bearer ", "Token abc", " BEARER\tq ", "Bearerabc", "Bearer \u00a0k"]) run("extractBearerToken", [v], () => mf.extractBearerToken(v));
for (const v of [null, "", "  k  ", "k".repeat(512), "k".repeat(513), "😀".repeat(256), "😀".repeat(257)]) run("normalizeApiKey", [v], () => mf.normalizeApiKey(v));
for (const h of [
  { "x-forwarded-for": " 1.1.1.1 , 2.2.2.2" },
  { "x-forwarded-for": ",9.9.9.9" },
  { "x-forwarded-for": "  ", "x-real-ip": " 3.3.3.3 " },
  { "cf-connecting-ip": "4.4.4.4" },
  {},
]) run("extractClientIp", [h], () => mf.extractClientIp({ headers: h, ip: "127.0.0.1" }));
process.env.PARITY_X_RPS = "7.9"; process.env.PARITY_X_RPM = "-1"; process.env.PARITY_X_RPD = "";
run("readTierRateLimitsFromEnv", ["PARITY_X", { rps: 1, rpm: 2, rpd: 3 }], () => mf.readTierRateLimitsFromEnv("PARITY_X", { rps: 1, rpm: 2, rpd: 3 }));

for (const t of ["", "free_tier quota exceeded, limit: 0", "FREE_TIER LIMIT:   0 x", "free_tier limit: 10", "limit: 0"]) run("isGeminiFreeTierZeroQuota", [t], () => ors.isGeminiFreeTierZeroQuota(t));
for (const s of [null, 0, -1, 3, 2.5]) run("formatRateLimitMessage", [s], () => ors.formatRateLimitMessage(s));
for (const t of [null, "free", "FREE", "pro", ""]) run("getServiceTierForUserTier", [t], () => ors.getServiceTierForUserTier(t ?? undefined));

await Bun.write(new URL("./parity.json", import.meta.url), JSON.stringify({ now: NOW, cases: out }, null, 1) + "\n");
process.exit(0);
