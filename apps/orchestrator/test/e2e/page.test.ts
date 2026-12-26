import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium, type Browser, type Page } from 'playwright';
import { createApp, serve } from '../../src/http/server.ts';
import { Worker } from '../../src/queue/worker.ts';
import { testPlatform, type TestPlatform } from '../support/platform.ts';
import { PRICING } from '../support/stack.ts';

const PICTURES = process.env.PICTURES ?? '/tmp/orchestrator-pictures';
const PHONE = { width: 390, height: 844 };
const DESK = { width: 1280, height: 860 };

let t: TestPlatform;
let server: Awaited<ReturnType<typeof serve>>;
let worker: Worker;
let browser: Browser;
let page: Page;
let key = '';
const errors: string[] = [];

const settled = async (id: string) => t.platform.runs.wait(id, { timeoutMs: 10_000 });
const run = async (workflow: string, input: unknown) => settled((await t.platform.runs.start({ workflow, input, trigger: 'api', by: 'skull' })).run.id);

before(async () => {
  await mkdir(PICTURES, { recursive: true });
  t = await testPlatform({ env: { ORCH_POLL_MS: '50', ANYGPT_PRICING_FILE: PRICING, ORCH_CARE: 'suggest', ORCH_CARE_REPO: fileURLToPath(new URL('../../../..', import.meta.url)) } });
  key = (await t.platform.store.keys.create('skull', 'admin', 'test')).key;
  await t.save(
    { kind: 'agent', spec: { name: 'scout', description: 'Looks things up', instructions: 'Look it up.' } },
    { kind: 'agent', spec: { name: 'writer', description: 'Writes it down', instructions: 'Write.' } },
    { kind: 'agent', spec: { name: 'critic', description: 'Checks every claim', instructions: 'Check.', output: { type: 'json', schema: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] } } } },
    {
      kind: 'workflow',
      spec: {
        name: 'market-watch',
        description: 'Finds out what changed in the market and writes it up',
        pattern: {
          type: 'graph',
          nodes: {
            news: { type: 'agent', agent: 'scout', prompt: 'News about {{input}}' },
            prices: { type: 'agent', agent: 'scout', prompt: 'Prices of {{input}}' },
            write: { type: 'agent', agent: 'writer', prompt: '{{nodes.news.text}} {{nodes.prices.text}}' },
            check: { type: 'agent', agent: 'critic', prompt: '{{nodes.write.text}}' },
          },
          edges: [{ from: 'start', to: 'news' }, { from: 'start', to: 'prices' }, { from: 'news', to: 'write' }, { from: 'prices', to: 'write' }, { from: 'write', to: 'check' }, { from: 'check', to: 'write', when: 'nodes.check.data.ok == false && visits.write < 3' }, { from: 'check', to: 'end', when: 'else' }],
          output: '{{nodes.write.text}}',
        },
      },
    },
    { kind: 'workflow', spec: { name: 'ship-it', description: 'Asks before it ships', pattern: { type: 'graph', nodes: { ask: { type: 'decision', by: 'person', question: 'Ship version 2.4 tonight?', context: 'All 212 tests pass. The last release went out nine days ago.', options: [{ id: 'ship', description: 'Release it now' }, { id: 'wait', description: 'Hold it back' }] }, say: { type: 'agent', agent: 'writer', prompt: '{{nodes.ask.data.choice}}' } }, edges: [{ from: 'start', to: 'ask' }, { from: 'ask', to: 'say' }, { from: 'say', to: 'end' }] } } },
    { kind: 'api', spec: { name: 'weather', description: 'Forecasts', baseUrl: 'https://weather.example', operations: { today: { description: 'Today', path: '/today' } }, limits: { perMinute: 60, concurrent: 4, dailyUsd: 2 } } },
    { kind: 'monitor', spec: { name: 'shop', description: 'Is the shop up?', source: { type: 'http', url: 'https://shop.example' }, every: 60, on: 'failure', respond: { workflow: 'market-watch' } } },
  );
  let checks = 0;
  t.say(async (request) => {
    const system = String(request.messages[0]!.content);
    await new Promise((resolve) => setTimeout(resolve, 40));
    if (system.startsWith('Check')) return JSON.stringify({ ok: ++checks % 2 === 0 });
    if (system.startsWith('Write')) return '**Copper rose 3% this week.**\n\nTwo things moved it:\n\n- A mine in Chile stopped work on Tuesday\n- Stocks in Shanghai fell to a [five-month low](https://example.com/stocks)\n\nThe price is now 9,840 dollars a tonne.';
    if (/unlucky/.test(JSON.stringify(request.messages))) return { status: 400, error: 'The model refused this request' };
    return 'Found three reports.';
  });
  await t.platform.store.control.change({ dailyUsd: 10 });
  await t.platform.spend.add(3.42, { workflow: 'market-watch', model: 'big' });
  await t.platform.store.monitorStates.put('shop', { seen: [], primed: true, failures: 0, down: false, conditionHeld: false, checks: 30, responses: 1, lastCheckAt: Date.now(), lastOk: true, latencyMs: 182, recent: Array.from({ length: 30 }, (_, i) => ({ at: 0, ok: i !== 12 && i !== 13, latencyMs: 180 })) });
  await t.platform.care.report({ id: 'f_demo', kind: 'repair', title: 'TypeError in src/engine/plan.ts', evidence: 'TypeError: Cannot read properties of undefined', outside: true });
  server = await serve(createApp({ platform: t.platform, version: '0.1.0', webFolder: fileURLToPath(new URL('../../dist/web', import.meta.url)) }), { host: '127.0.0.1', port: 0 });
  worker = new Worker({ platform: t.platform, onFinished: (ended) => t.platform.runEnded(ended) });
  await worker.start();
  await run('market-watch', 'copper');
  await run('market-watch', 'unlucky metals');
  await run('ship-it', 'version 2.4');
  browser = await chromium.launch();
  page = await browser.newPage({ viewport: PHONE, deviceScaleFactor: 1.5 });
  page.setDefaultTimeout(8_000);
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => message.type() === 'error' && !/401|Failed to load resource/.test(message.text()) && errors.push(message.text()));
});
after(async () => {
  await browser?.close();
  await worker?.stop();
  await server?.close();
  await t?.close();
});

const picture = (name: string, options: { full?: boolean } = {}) => page.screenshot({ path: `${PICTURES}/${name}.jpg`, type: 'jpeg', quality: 60, fullPage: options.full ?? true });
/** A phone screen that has to be pushed sideways is broken. */
const fits = async () => {
  assert.ok(await page.evaluate<boolean>('document.documentElement.scrollWidth <= innerWidth + 1'), `the page is wider than the screen at ${page.url()}`);
  assert.equal(await page.locator('h1').count(), 1, `something of the page before is still there at ${page.url()}`);
};

describe('the web page', () => {
  it('signs in, and says when the key is wrong', async () => {
    await page.goto(server.url);
    await page.getByLabel('Your key').fill('orch_wrong');
    await page.getByRole('button', { name: 'Sign in' }).click();
    await page.getByRole('alert').getByText('not known').waitFor();
    await picture('01-sign-in');
    await page.getByLabel('Your key').fill(key);
    await page.getByRole('button', { name: 'Sign in' }).click();
    await page.getByRole('heading', { name: '1 question for you' }).waitFor();
    await page.getByText('Copper rose').count();
    await fits();
    await picture('02-home');
  });

  it('answers a question', async () => {
    await page.getByLabel('Note').fill('Looks good');
    await page.getByRole('button', { name: 'Ship', exact: true }).click();
    await page.getByRole('heading', { name: 'All quiet' }).waitFor();
    const [last] = await t.platform.store.runs.list({ workflow: 'ship-it', limit: 1 });
    assert.equal((await settled(last!.id)).status, 'succeeded');
  });

  it('starts a run and follows it live', async () => {
    await page.getByLabel('What to use').selectOption('market-watch');
    await page.getByLabel('What should happen?').fill('copper');
    await page.getByRole('button', { name: 'Run it' }).click();
    await page.getByRole('heading', { name: 'market-watch' }).waitFor();
    await page.locator('h1 + .state', { hasText: 'Done' }).waitFor();
    await page.getByText('Copper rose 3% this week.').first().waitFor();
    assert.equal(await page.locator('.graph .good').count(), 4);
    await fits();
    await picture('03-run');
    await page.getByRole('tab', { name: 'Time' }).click();
    await page.locator('.waterfall .track').first().waitFor();
    await picture('04-run-time');
    await page.getByRole('tab', { name: 'Tool calls' }).click();
    await page.getByText('No tools were used').waitFor();
    await page.getByRole('button', { name: 'Branch from a step' }).click();
    await page.getByText('After news and prices').or(page.getByText('After prices and news')).first().click();
    await page.getByText('Branched from').waitFor();
    await page.locator('h1 + .state', { hasText: 'Done' }).waitFor();
  });

  it('shows what is there, and edits it with checks', async () => {
    await page.getByRole('link', { name: 'Build' }).click();
    await page.getByText('Asks before it ships').waitFor();
    await fits();
    await page.getByRole('link', { name: /market-watch/ }).click();
    const editor = page.getByLabel('Definition');
    await editor.waitFor();
    await picture('05-workflow');
    await editor.fill((await editor.inputValue()).replace('"scout"', '"nobody"'));
    await page.getByText('nobody').last().waitFor();
    await page.locator('.notice.bad').first().waitFor();
    assert.equal(await page.getByRole('button', { name: 'Save' }).isDisabled(), true);
    await editor.fill((await editor.inputValue()).replace('"nobody"', '"scout"').replace('Finds out what changed', 'Finds out quickly what changed'));
    await page.getByRole('button', { name: 'Save' }).click();
    await page.getByRole('button', { name: 'Version 2' }).waitFor();
  });

  it('shows apps, APIs, monitors and the engine', async () => {
    await page.getByRole('link', { name: 'Connect' }).click();
    await page.getByRole('heading', { name: 'Slack assistant' }).waitFor();
    await fits();
    await picture('06-connect', { full: false });
    await page.locator('.panel', { hasText: 'Watch a site and respond' }).getByRole('button', { name: 'Add' }).click();
    await page.getByLabel(/Address to watch/).fill('https://example.com');
    await picture('07-add', { full: false });
    await page.getByRole('button', { name: 'Close' }).click();
    for (const [tab, seen] of [['APIs', 'Models through AnyGPT'], ['Monitors', 'shop.example'], ['Schedules', 'Nothing runs at set times'], ['Webhooks', 'No app can start'], ['Keys', 'No keys yet']] as const) {
      await page.locator('.tabs').getByRole('link', { name: tab }).click();
      await page.getByText(seen).first().waitFor();
      await fits();
      if (tab === 'APIs' || tab === 'Monitors') await picture(`08-${tab.toLowerCase()}`);
    }
    await page.getByRole('link', { name: 'Engine' }).click();
    await page.getByText('TypeError in src/engine/plan.ts').waitFor();
    await fits();
    await picture('09-engine');
    await page.getByRole('link', { name: 'Settings' }).click();
    await page.getByRole('heading', { name: 'Who can use it' }).waitFor();
    await fits();
    await picture('10-settings');
    await page.goto(`${server.url}/build/tests`);
    await page.getByText('No test sets yet').waitFor();
  });

  it('stops everything and goes on, on a big screen', async () => {
    await page.setViewportSize(DESK);
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Stop everything' }).click();
    await page.getByRole('heading', { name: 'Everything is stopped' }).waitFor();
    await picture('11-home-wide');
    await page.getByRole('button', { name: 'Go on' }).click();
    await page.getByRole('heading', { name: 'All quiet' }).waitFor();
    await page.emulateMedia({ colorScheme: 'dark' });
    await page.getByRole('link', { name: 'Runs', exact: true }).click();
    await page.getByText('The model refused').first().click();
    await page.locator('.notice.bad').first().waitFor();
    await picture('12-failed-wide-dark');
  });

  it('did all that without a single error in the browser', () => assert.deepEqual(errors, []));
});
