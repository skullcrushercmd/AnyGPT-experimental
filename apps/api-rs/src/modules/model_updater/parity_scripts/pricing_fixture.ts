// Regenerate: cd apps/api && NODE_ENV=test bun <this file> 2>/dev/null | sed -n '/^{/,$p' > pricing_fixture.json (next to the module's tests.rs)
const m = await import('../../../../../api/modules/modelUpdater.ts');
const fs = await import('fs');
const api = new URL('../../../../../api', import.meta.url).pathname;
const pricing = JSON.parse(fs.readFileSync(`${api}/pricing.json`, 'utf8')).models;
const router = JSON.parse(fs.readFileSync(`${api}/dev/routermodels.json`, 'utf8')).data.map((r: any) => r.slug);
const models = JSON.parse(fs.readFileSync(`${api}/models.json`, 'utf8')).data.map((r: any) => r.id);
const base = new Set<string>([...Object.keys(pricing), ...router, ...models]);
const extra = ['openai/gpt-4o-2024-08-06', 'gpt-5.1-chat-latest', 'gpt-5.2-codex-max', 'openai/gpt-5-mini-2025-08-07', 'gpt-5-pro', 'gpt-5.1', 'omni-moderation-latest',
  'gpt-4o-mini-transcribe-2025-03-20', 'GPT-4o-Transcribe', 'gpt-4o-mini-tts-2025-03-20', 'gpt-audio-mini-2025-10-06', 'GPT-AUDIO', 'qwen/qwen3-235b-a22b-thinking-2507',
  'deepseek/deepseek-r1:free', 'openrouter/free', 'openrouter/unknown-model', 'meta-llama/llama-3.3-70b-instruct:exacto', 'totally-unknown', 'sora-2', 'sora-2-pro', 'veo-3.0-generate-001',
  'veo-3.1-fast-generate-preview', 'google/gemini-2.5-flash-thinking-exp', 'a/', '/x', 'tts-1-hd', 'whisper-1', 'dall-e-3', 'gpt-image-1', 'text-embedding-3-large', 'imagen-4.0-generate-001'];
for (const e of extra) base.add(e);
const ids = [...base];
const variants: string[] = [];
for (const id of ids.slice(0, 400)) { variants.push(`${id}:free`); variants.push(`x-vendor/${id.split('/').pop()}`); variants.push(`${id}-2025-01-01`); }
const all = [...ids, ...variants];
const counts = [0, 2, 7, 15, 25];
const results: Record<string, any[]> = {};
for (const id of all) results[id] = counts.map((c) => m.calculateDynamicPricing(id, c));
console.log(JSON.stringify({ counts, results }));
