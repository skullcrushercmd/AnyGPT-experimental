// Regenerate (per provider set a|b|c written by provider_sets.py to /tmp/psel): cd apps/api && API_PROVIDERS_FILE=/tmp/psel/providers_a.json API_MODELS_FILE=/tmp/psel/models.json DATA_SOURCE_PREFERENCE=filesystem NODE_ENV=test bun <this file> 2>/dev/null | grep '^{' > fixture_a.json
const m = await import('../../../../../api/modules/openaiProviderSelection.ts');
const fs = await import('fs');
const providers = JSON.parse(fs.readFileSync(process.env.API_PROVIDERS_FILE!, 'utf8'));
const sortBy = (xs: any[]) => [...xs].sort((a, b) => JSON.stringify(a) < JSON.stringify(b) ? -1 : 1);
const collect = async (fn: () => Promise<any>) => { const s = new Set<string>(); for (let i = 0; i < 300; i++) s.add(JSON.stringify(await fn())); return [...s].sort(); };
const modelIds = ['gpt-image-1', 'openai/gpt-image-1', 'gpt-4o', 'tts-1', 'text-embedding-3-small', 'text-embedding-004', 'nonexistent', 'veo-3.0-generate-preview', 'grok-imagine-video', 'sora', 'sora-2-pro', 'imagen-4.0', 'gemini-2.5-flash-preview-tts', 'grok-2-image'];
const capsSets: any[] = [[], ['tool_calling'], ['image_input'], ['image_output'], ['image_input', 'image_output']];
const out: any = { providers, cases: [] };
for (const id of modelIds) {
  const c: any = { id, variants: m.normalizeModelIdVariants(id), openai: {}, openaiList: {}, image: {} };
  for (const caps of capsSets) {
    const k = caps.join(',');
    c.openai[k] = await collect(() => m.pickOpenAIProviderKey(id, caps));
    c.openaiList[k] = sortBy(await m.listOpenAIProviderKeys(id, caps));
    c.image[k] = sortBy(await m.listImageGenProviders(id, caps));
  }
  c.gemini = sortBy(await m.listGeminiProviderKeys(id));
  c.embedding = await collect(() => m.pickEmbeddingProviderKey(id));
  const av = await m.inspectVideoGenProviderAvailability(id);
  c.video = { providers: sortBy(av.providers), totalMatches: av.totalMatches, kindCounts: av.kindCounts };
  c.caps = await m.getModelCapabilities(id);
  out.cases.push(c);
}
out.anyVideo = sortBy(await m.listAnyVideoProviders());
out.xai = await m.pickAnyXaiProviderKey();
out.urls = ['https://api.openai.com/v1', 'http://localhost:8080/x/', 'not a url', 'foo://bar/baz', 'https://a.b/', 'https://user:pw@h.com:443/p?q=1#f', ' https://x.y/z '].map((u) => ({ u, origin: m.extractOrigin(u), base: m.extractApiBase(u, 'https://generativelanguage.googleapis.com/v1beta'), badFallback: m.extractApiBase(u, 'nope') }));
console.log(JSON.stringify(out));
