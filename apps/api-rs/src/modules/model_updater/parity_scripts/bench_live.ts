const m = await import('../../../../../api/modules/modelUpdater.ts');
const providers = Array.from({ length: 300 }, (_, p) => ({ id: `openai-${p}`, lastError: '429 Too Many Requests', lastErrorAt: Date.now(),
  models: Object.fromEntries(Array.from({ length: 200 }, (_, mm) => [`model-${(p * 7 + mm) % 2000}`, { reason: mm % 13 === 0 ? 'image generation unavailable in country' : '' }])) }));
const models = { object: 'list', data: Array.from({ length: 2000 }, (_, i) => ({ id: `model-${i}` })) };
m.applyLiveProviderCountsToModelsData(models as any, providers as any, Date.now());
const t = performance.now();
for (let i = 0; i < 5; i++) m.applyLiveProviderCountsToModelsData(models as any, providers as any, Date.now());
console.log('TS applyLiveProviderCounts per call ms', (performance.now() - t) / 5);
