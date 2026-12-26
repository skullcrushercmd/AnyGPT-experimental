import type { Agent } from '../definitions/schema.ts';
import type { Platform } from '../platform.ts';
import { stable } from '../store/definitions.ts';
import { sha256 } from '../ids.ts';
import { withLock, type EvalSet, type ModelChoice } from '../store/records.ts';

/** Bad results in real work before a model has to go. */
const BAD_RESULTS = 3;
const BAD_SHARE = 0.2;

/**
 * Picks the model for agents with `auto`: the cheapest candidate that passes the agent's own tests.
 * Candidates are tried from cheap to dear, and the first that passes wins, so testing costs little.
 */
export class ModelChooser {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  private candidates(own: string[]): string[] {
    const { settings, config, pricing } = this.platform;
    const list = own.length ? own : settings.ORCH_MODEL_CANDIDATES.length ? settings.ORCH_MODEL_CANDIDATES : [config.defaultModel];
    // An agent reads far more than it writes.
    const price = (model: string) => pricing.cost(model, 5, 1) ?? Number.POSITIVE_INFINITY;
    return [...new Set(list)].map((model, index) => ({ model, index, price: price(model) })).sort((a, b) => (a.price === b.price ? a.index - b.index : a.price - b.price)).map(({ model }) => model);
  }

  /** The chosen model first, then the dearer ones for when it can't do it. */
  async choose(agent: string, own: string[]): Promise<string[]> {
    const order = this.candidates(own);
    const choice = await this.platform.store.modelChoices.find(agent);
    if (choice?.state !== 'ready') return untested(order, choice);
    const known = order.filter((model) => !choice.dropped.includes(model));
    const winner = known.findIndex((model) => choice.results[model]?.passed);
    // Nothing passed: the dearest is the best guess, and the others are there in case it is down.
    if (winner < 0) return [...order].reverse();
    return [...known.slice(winner), ...order.filter((model) => !known.slice(winner).includes(model)).reverse()];
  }

  async note(agent: string, model: string, good: boolean): Promise<void> {
    const { store, log } = this.platform;
    await withLock(store.kv, `models:${agent}`, 10_000, async () => {
      const choice = await store.modelChoices.find(agent);
      if (!choice) return;
      const live = choice.live[model] ?? { good: 0, bad: 0 };
      live[good ? 'good' : 'bad']++;
      choice.live[model] = live;
      if (!choice.dropped.includes(model) && live.bad >= BAD_RESULTS && live.bad / (live.good + live.bad) > BAD_SHARE) {
        choice.dropped.push(model);
        // The next one up has to prove itself before it takes over.
        choice.state = 'testing';
        log('info', 'A model did badly in real work and was replaced', { agent, model });
      }
      await store.modelChoices.put(agent, choice);
    });
  }

  /** Tests what changed. */
  async tick(): Promise<void> {
    const { store } = this.platform;
    const [agents, sets] = await Promise.all([store.definitions.list('agent'), store.evalSets.list()]);
    for (const { spec } of agents) {
      if (spec.model !== 'auto') continue;
      const tests = sets.filter((set) => set.agent === spec.name);
      if (tests.length) await withLock(store.kv, `models:${spec.name}`, 60_000, () => this.advance(spec, tests));
    }
  }

  private async advance(agent: Agent, sets: EvalSet[]): Promise<void> {
    const { store, evals, log } = this.platform;
    const order = this.candidates(agent.candidates);
    const fingerprint = sha256(stable({ agent, order, sets: sets.map(({ name, cases, passRate }) => ({ name, cases, passRate })) }));
    let choice = await store.modelChoices.find(agent.name);
    if (choice?.fingerprint !== fingerprint) choice = { agent: agent.name, fingerprint, state: 'testing', order, results: {}, live: {}, dropped: [], at: Date.now() };
    else if (choice.state === 'ready') return;

    for (const model of order) {
      if (choice.dropped.includes(model)) continue;
      const result = (choice.results[model] ??= { evalRunIds: [], passed: null, passRate: null, costUsd: 0 });
      if (result.passed === false) continue;
      if (result.passed) {
        choice.state = 'ready';
        break;
      }
      if (!result.evalRunIds.length) {
        for (const set of sets) result.evalRunIds.push((await evals.start(set.name, { by: 'model choice', model })).id);
        break;
      }
      const runs = await Promise.all(result.evalRunIds.map((id) => store.evalRuns.find(id)));
      if (runs.some((run) => run?.status === 'running')) break;
      result.passed = runs.every((run) => run?.passed);
      result.passRate = Math.min(...runs.map((run) => run?.passRate ?? 0));
      result.costUsd = runs.reduce((sum, run) => sum + (run?.costUsd ?? 0), 0);
      log('info', 'A model was tested', { agent: agent.name, model, passed: result.passed, passRate: result.passRate });
      if (result.passed) {
        choice.state = 'ready';
        break;
      }
    }
    if (order.every((model) => choice.dropped.includes(model) || choice.results[model]?.passed === false)) choice.state = 'ready';
    if (choice.state === 'ready') choice.at = Date.now();
    await store.modelChoices.put(agent.name, choice);
  }
}

/** Until the tests are done, the dearest that hasn't failed is the safest guess. */
function untested(order: string[], choice: ModelChoice | undefined): string[] {
  const fine = order.filter((model) => choice?.results[model]?.passed !== false && !choice?.dropped.includes(model));
  return [...new Set([...[...fine].reverse(), ...[...order].reverse()])];
}
