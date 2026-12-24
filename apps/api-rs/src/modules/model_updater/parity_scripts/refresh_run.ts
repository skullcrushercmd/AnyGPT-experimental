// Run on a scenario written by refresh_scenario.py <dir>: cd apps/api && API_PROVIDERS_FILE=<dir>/providers.json API_MODELS_FILE=<dir>/models.json API_KEYS_FILE=<dir>/keys.json ANYGPT_LOG_DIR=<dir>/logs DISABLE_MODEL_PROBE_NOTIFY=true ADMIN_KEY_SYNC_ENABLED=0 DATA_SOURCE_PREFERENCE=filesystem NODE_ENV=test bun <this file>; then copy models.json and logs/model-{capabilities,pricing}.json to refresh_fixture/expected/
const m = await import('../../../../../api/modules/modelUpdater.ts');
await m.refreshProviderCountsInModelsFile({ notifyProbes: false });
const { dataManager } = await import('../../../../../api/modules/dataManager.ts');
await (dataManager as any).flushPendingWrites?.();
