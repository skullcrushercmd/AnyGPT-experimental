// Regenerate: cd apps/api && NODE_ENV=test bun <this file> 2>/dev/null | sed -n '/^{/,$p' > live_counts_fixture.json (next to the module's tests.rs)
const m = await import('../../../../../api/modules/modelUpdater.ts');
const fs = await import('fs');
const dir = new URL('../refresh_fixture/input', import.meta.url).pathname;
const providers = JSON.parse(fs.readFileSync(`${dir}/providers.json`, 'utf8'));
const models = JSON.parse(fs.readFileSync(`${dir}/models.json`, 'utf8'));
const out: any = {};
for (const now of [1700000000000, 4102444800000 + 1000, 4102444800000 + 61000, 4102444800000 + 700000]) out[String(now)] = m.applyLiveProviderCountsToModelsData(models, providers, now);
console.log(JSON.stringify(out));
