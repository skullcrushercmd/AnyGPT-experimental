import { appendFileSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import { Pricing } from '../../src/gateway/pricing.ts';
import { PRICING, startGateway, startPlatform, until } from '../support/stack.ts';
import { OVERDUE, startDesk } from './desk.ts';

/**
 * Real work with a real model, through the real gateway: `node test/real/run.ts tools research teamwork words monitor`.
 * Prints everything the model did and said, so that a person can judge it, next to the checks that can be made by a program.
 *
 * REAL_MODEL, REAL_PROVIDER_ID, REAL_PROVIDER_URL and REAL_PROVIDER_KEY say which model and where.
 */
const { ANYGPT_API_BIN, REAL_MODEL = 'local', REAL_PROVIDER_ID = 'openai-local', REAL_PROVIDER_URL = 'http://127.0.0.1:11434/v1/chat/completions', REAL_PROVIDER_KEY, REAL_CAP_USD, SEARXNG_URL } = process.env;
const HOSTED = Boolean(REAL_PROVIDER_KEY);
const PATIENCE = 40 * 60_000;

type Platform = Awaited<ReturnType<typeof startPlatform>>;
type Item = { kind: string; spec: { name: string } & Record<string, unknown> };
interface Finished {
  run: any;
  /** Who worked on it. */
  who: Set<string>;
  calls: any[];
  text: string;
}

const lines: string[] = [];
const say = (words = '') => {
  // No answer should ever hold the key. If one does, nobody gets to see it.
  const text = REAL_PROVIDER_KEY ? words.replaceAll(REAL_PROVIDER_KEY, '[the key]') : words;
  console.log(text);
  lines.push(text);
};
const cut = (value: unknown, max: number) => {
  const text = typeof value === 'string' ? value : (JSON.stringify(value) ?? '');
  return text.length > max ? `${text.slice(0, max)} [... ${text.length - max} more]` : text;
};
const results: Array<{ job: string; what: string; ok: boolean }> = [];
let job = '';
const check = (what: string, ok: unknown) => {
  results.push({ job, what, ok: Boolean(ok) });
  say(`${ok ? 'RIGHT' : 'WRONG'}: ${what}`);
};
/** Finds an amount however it is written: 2449.75, 2,449.75 or 2 449.75. */
const names = (text: string, amount: number) => {
  const [whole, rest] = amount.toFixed(2).split('.') as [string, string];
  const pattern = whole.replace(/\B(?=(\d{3})+$)/g, '[,. ]?');
  return new RegExp(`(?<!\\d)${pattern}${rest === '00' ? '(?:[.,]00)?' : `[.,]${rest.replace(/0$/, '0?')}`}(?!\\d)`).test(text);
};

if (HOSTED) {
  // Without a price nothing would be counted, and the cap would never stop anything.
  const price = new Pricing(PRICING).find(REAL_MODEL);
  if (!price || !(price.input > 0) || !(price.output > 0)) throw new Error(`${REAL_MODEL} has no price in AnyGPT's list, so spending could not be capped. Pick a model that has one`);
  if (!(Number(REAL_CAP_USD) > 0)) throw new Error('REAL_CAP_USD has to say where spending stops');
  say(`${REAL_MODEL} costs $${price.input} and $${price.output} per million tokens read and written. Spending stops at $${REAL_CAP_USD}.`);
}
const desk = await startDesk();
const gateway = !ANYGPT_API_BIN ? { baseUrl: REAL_PROVIDER_URL.replace('/chat/completions', ''), key: 'any', log: () => '', end: async () => undefined } : await startGateway(ANYGPT_API_BIN, [{ id: REAL_PROVIDER_ID, url: REAL_PROVIDER_URL, models: [REAL_MODEL], ...(REAL_PROVIDER_KEY ? { apiKey: REAL_PROVIDER_KEY } : {}) }], { UPSTREAM_TIMEOUT_MS: String(HOSTED ? 300_000 : 1_500_000) });
const platform: Platform = await startPlatform({
  env: {
    ANYGPT_BASE_URL: gateway.baseUrl,
    ANYGPT_API_KEY: gateway.key,
    ORCH_KEY_PREFIX: `real-${randomBytes(4).toString('hex')}:`,
    ORCH_NET_ALLOW: '127.0.0.1',
    ORCH_DEFAULT_MODEL: REAL_MODEL,
    ...(SEARXNG_URL ? { SEARXNG_URL } : {}),
    // A small model on a few processor cores: one call at a time, with patience, and no more than fits.
    ...(HOSTED ? { ORCH_DAILY_USD: REAL_CAP_USD! } : { ORCH_MODEL_CONCURRENCY: '1', ORCH_MODEL_TIMEOUT_MS: '1500000', ORCH_MODEL_RETRIES: '1', ORCH_CONTEXT_TOKENS: '30000' }),
  },
});

let capped = false;
/** Shows a run while it works, so that a long one can be watched. */
async function follow(id: string): Promise<Finished> {
  const who = new Set<string>();
  let last = '0';
  say();
  const show = ({ type, data }: { type: string; data: any }) => {
    if (type === 'model.answered') who.add(data.agent);
    if (type === 'model.answered') say(`  [${data.agent}, step ${data.step}, ${Math.round(data.ms / 1000)} s, ${data.inputTokens} read, ${data.outputTokens} written]${data.tools.length ? ` calls ${data.tools.join(', ')}` : ''}${data.text ? `\n    ${cut(data.text, 1_500).replaceAll('\n', '\n    ')}` : ''}${data.tried ? `\n    TRIED ${JSON.stringify(data.tried)}` : ''}`);
    else if (type === 'tool.finished') say(`  ${data.tool} ${data.ok ? 'worked' : 'FAILED'}: ${cut(data.result, 400).replaceAll('\n', ' ')}`);
    else if (!/^(run|step)\.|^tool\.started|^delta/.test(type)) say(`  ${type} ${cut(data, 600)}`);
  };
  const run = await until(`run ${id}`, async () => {
    const { run } = await platform.call('GET', `/api/runs/${id}`);
    const { events } = await platform.call('GET', `/api/runs/${id}/events?format=json&after=${last}`);
    for (const event of events) {
      last = event.id;
      show(event);
    }
    capped ||= /daily cap/.test(run.error?.message ?? '');
    if (capped || ['succeeded', 'failed', 'cancelled', 'waiting'].includes(run.status)) return run;
    await new Promise((resolve) => setTimeout(resolve, 1_000));
    return undefined;
  }, PATIENCE);
  const { calls } = await platform.call('GET', `/api/runs/${id}/tools`);
  say(`--- ${run.workflow}: ${run.status} after ${Math.round((run.finishedAt ?? Date.now()) - run.createdAt) / 1000} s, ${run.modelCalls} model calls, ${run.toolCalls} tool calls, ${run.inputTokens} tokens read, ${run.outputTokens} written, $${run.costUsd}`);
  if (run.error) say(`ERROR ${JSON.stringify(run.error)}`);
  for (const call of calls) say(`  call ${call.tool} ${cut(call.args, 700)} -> ${call.status}`);
  const text: string = run.output?.text ?? '';
  say(`\nANSWER:\n${text}\n`);
  return { run, calls, text, who };
}
const start = async (body: object) => follow((await platform.call('POST', '/api/runs', body)).run.id);
const save = (...items: Item[]) => platform.call('POST', '/api/definitions', { items });

const JOBS: Record<string, () => Promise<void>> = {
  /** Reads several pages of an API, adds up, and acts once. */
  async tools() {
    await save({ kind: 'agent', spec: { name: 'bookkeeper', instructions: 'You look after unpaid orders. Work with real numbers from the desk API only, and read every page of a list before you add anything up.', tools: ['api:desk/list-customers', 'api:desk/list-orders', 'api:desk/send-reminder'] } });
    const { run, text } = await start({ agent: 'bookkeeper', input: 'Which customer owes us the most in open orders that are already past their due day? Send that customer one friendly reminder that names the total and the order numbers. Then tell me who it is, how much it is and which orders.' });
    const [most] = OVERDUE;
    check('it finished', run.status === 'succeeded');
    check(`it names ${most!.name}`, text.includes(most!.name));
    check(`the total is right: ${most!.total}`, names(text, most!.total));
    check('it names the three orders', most!.orders.every((id) => text.includes(String(id))));
    check('it sent exactly one reminder, to the right customer', desk.reminders.length === 1 && desk.reminders[0]!.customer === 'c2');
    const sent = desk.reminders.map(({ text: words }) => words).join('\n');
    say(`\nTHE REMINDER:\n${sent}\n`);
    check('the reminder has the right total and orders', names(sent, most!.total) && most!.orders.every((id) => sent.includes(String(id))));
  },

  /** Looks something up that changes, and says where it stands. */
  async research() {
    const schedule = (await (await fetch('https://raw.githubusercontent.com/nodejs/Release/main/schedule.json')).json()) as Record<string, { lts?: string; end: string }>;
    const today = new Date().toISOString().slice(0, 10);
    const [name, truth] = Object.entries(schedule).filter(([, line]) => line.lts && line.lts <= today).sort(([, a], [, b]) => b.lts!.localeCompare(a.lts!))[0]!;
    say(`The truth, from the schedule of the makers: ${name}, LTS since ${truth.lts}, ends ${truth.end}`);
    await save({ kind: 'workflow', spec: { name: 'look-up', pattern: { type: 'graph', nodes: { look: { type: 'tool', tool: 'web.research', args: { question: '{{input}}' } } }, edges: [{ from: 'start', to: 'look' }, { from: 'look', to: 'end' }] } } });
    const seen = (calls: any[]) => new Set(calls.filter(({ tool, status }) => tool === 'web.fetch' && status === 'succeeded').flatMap(({ args, data }) => [args.url, data?.url]).filter(Boolean).map((url: string) => url.replace(/\/$/, '')));
    const sources = (text: string) => [...text.matchAll(/https?:\/\/[^\s)\]>"'`*]+/g)].map(([url]) => url.replace(/[.,;:]+$/, '').replace(/\/$/, ''));
    const month = (iso: string) => new Date(iso).toLocaleString('en-US', { month: 'long', timeZone: 'UTC' });
    const dated = (text: string, iso: string) => text.includes(iso.slice(0, 7)) || new RegExp(`${month(iso).slice(0, 3)}[a-z]*\\.?\\s*(\\d{1,2}(st|nd|rd|th)?)?,?\\s*${iso.slice(0, 4)}`, 'i').test(text);
    const first = await start({ workflow: 'look-up', input: 'Which Node.js release line is the newest one that is in LTS today? Since when is it LTS, and when does its support end?' });
    check('it finished', first.run.status === 'succeeded');
    check(`it names ${name}`, new RegExp(`(?:node(?:\\.?js)?|version|v|line|release)\\W{0,4}${name.slice(1)}\\b`, 'i').test(first.text));
    check(`it knows since when: ${truth.lts}`, dated(first.text, truth.lts!));
    check(`it knows until when: ${truth.end}`, dated(first.text, truth.end));
    check('it opened pages, not only the search results', seen(first.calls).size > 0);
    check('it names sources, and it has read each of them', sources(first.text).length > 0 && sources(first.text).every((url) => seen(first.calls).has(url)));
    if (HOSTED || process.env.REAL_LONG) {
      const second = await start({ workflow: 'look-up', input: 'We want to run DragonflyDB inside our own app, on our own servers. Does its licence allow that for a business, what does it forbid, and does it ever turn into an open-source licence?' });
      check('it finished the second one', second.run.status === 'succeeded');
      check('it knows the licence of today: source-available since version 2.1', /source.available|DSAL/i.test(second.text) && /2\.1/.test(second.text));
      check('it knows the limit: free up to 100 vCPUs', /\b100\b/.test(second.text));
      check('it names sources, and it has read each of them', sources(second.text).length > 0 && sources(second.text).every((url) => seen(second.calls).has(url)));
    }
  },

  /** One agent leads, one finds the cause, one writes for customers. */
  async teamwork() {
    await save(
      { kind: 'agent', spec: { name: 'lead', description: 'Leads', instructions: 'You lead during an incident. Let the investigator find the cause, then let the writer write the note for customers. Give each all the facts they need. At the end give back: the cause in one or two sentences with the evidence, what to do to fix it, and the note for customers.' } },
      { kind: 'agent', spec: { name: 'investigator', description: 'Finds out why something is broken, from logs and today\'s deploys', instructions: 'Find the cause of a fault. Compare what changed today with what the logs say. Name the evidence, and say what is only a guess.', tools: ['api:desk/list-services', 'api:desk/read-log', 'api:desk/list-deploys'] } },
      { kind: 'agent', spec: { name: 'writer', description: 'Writes short notes for customers', instructions: 'Write a note for customers: at most four sentences, plain words, no names of internal services or versions, no promises about times you were not given.' } },
      { kind: 'workflow', spec: { name: 'incident', pattern: { type: 'supervisor', supervisor: 'lead', team: ['investigator', 'writer'] } } },
    );
    const { run, who, text } = await start({ workflow: 'incident', input: 'Since about 14:03 customers can\'t pay at checkout. Find out why, and give me a note for our customers.' });
    check('it finished', run.status === 'succeeded');
    check('both helpers were used', who.has('investigator') && who.has('writer'));
    check('it found the cause: the payments update that dropped the old version', /payments?/i.test(text) && /version/i.test(text) && /deploy|updat|upgrad/i.test(text));
    check('it doesn\'t tell customers that it is fixed, because it isn\'t', !/(?:have|has|been|now|was) (?:already |now |been )?(?:rolled back|fixed|resolved|restored)|working (?:normally )?again now|work normally again/i.test(text.replace(/to be (?:fixed|resolved)/gi, '')));
  },

  /** A wish in plain words becomes a workflow, which then runs. */
  async words() {
    const { run } = await platform.call('POST', '/api/build', { save: true, wish: 'Every weekday at 8 in the morning New York time, go through the open orders in our desk API that are past their due day, add up what each customer owes, and write a short summary for our team with the biggest amount first.' });
    const built = await follow(run.id);
    if (built.run.status === 'succeeded') {
      const end = await until('the plan to be saved', async () => {
        const { events } = await platform.call('GET', `/api/runs/${run.id}/events?format=json`);
        return events.find(({ type }: { type: string }) => type === 'builder.saved' || type === 'builder.waits');
      }, 30_000);
      if (end.type === 'builder.waits') {
        say(`IT ASKED FOR A YES, AND GOT IT: ${JSON.stringify(end.data)}`);
        await platform.call('POST', `/api/build/${run.id}/save`);
      }
    }
    const { schedules } = await platform.call('GET', '/api/schedules');
    const plan = (await platform.call('GET', `/api/runs/${run.id}`)).build;
    say(`BUILT: ${JSON.stringify(plan, null, 1)}\nSCHEDULES: ${JSON.stringify(schedules)}`);
    check('it finished', built.run.status === 'succeeded');
    check('it is saved', plan && schedules.length === 1);
    check('the time is right: 8:00 on weekdays in New York', schedules[0]?.timezone === 'America/New_York' && /^0 0?8 \* \* (1-5|mon-fri)$/i.test(schedules[0]?.cron ?? ''));
    if (!schedules[0]) return;
    const { run: ended, text } = await start({ workflow: schedules[0].workflow, input: schedules[0].input });
    check('what it built runs', ended.status === 'succeeded');
    for (const { name, total } of OVERDUE) check(`${name} owes ${total}`, text.includes(name) && names(text, total));
    const places = OVERDUE.map(({ name }) => text.lastIndexOf(name));
    check('the biggest amount comes first', places.every((at, index) => at >= 0 && (index === 0 || text.indexOf(OVERDUE[index]!.name) > text.indexOf(OVERDUE[index - 1]!.name))));
  },

  /** The shop stops answering. Nobody is asked. */
  async monitor() {
    await save(
      { kind: 'agent', spec: { name: 'keeper', instructions: 'You look after our services at night. When one stops answering, find out why from its log. Restart it only if the log shows that a restart helps, and only that one service. Check afterwards that it runs again. Then report in two or three sentences: what was wrong, what you did, how it is now.', tools: ['api:desk/list-services', 'api:desk/read-log', 'api:desk/restart-service'] } },
      { kind: 'workflow', spec: { name: 'fix-shop', pattern: { type: 'single', agent: 'keeper' } } },
      { kind: 'monitor', spec: { name: 'shop-up', source: { type: 'http', url: `${desk.url}/shop`, expectText: 'Welcome' }, every: 5, on: 'failure', failures: 2, respond: { workflow: 'fix-shop', input: 'The shop does not answer: {{event | json}}' } } },
    );
    await until('a good look at the shop', async () => (await platform.call('GET', '/api/monitors')).monitors[0].state?.lastOk);
    desk.breakShop();
    const { runs } = await until('the response', async () => {
      const found = await platform.call('GET', '/api/runs?trigger=monitor');
      return found.runs.length > 0 && found;
    }, 90_000);
    const { run, text } = await follow(runs[0].id);
    check('it finished', run.status === 'succeeded');
    check('the shop is up again', desk.shopIsUp());
    check('it restarted the shop once, and nothing else', desk.restarts.join() === 'shop');
    check('its report says what was wrong', /stuck|worker|deadlock|hung|waiting/i.test(text));
    await until('the monitor to see that it is up', async () => (await platform.call('GET', '/api/monitors')).monitors[0].state?.lastOk);
    check('it answered one failure with one run', (await platform.call('GET', '/api/runs?trigger=monitor')).runs.length === 1);
  },
};

let broken = false;
try {
  await platform.call('PUT', '/api/secrets/DESK_KEY', { value: desk.key });
  await save({ kind: 'api', spec: desk.api });
  for (const name of process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(JOBS)) {
    if (capped) {
      say(`\nThe cap of $${REAL_CAP_USD} is reached, so ${name} was not started.`);
      continue;
    }
    job = name;
    say(`\n=================== ${name} with ${REAL_MODEL} ===================`);
    try {
      await JOBS[name]!();
    } catch (error) {
      broken = true;
      say(`BROKEN: ${error instanceof Error ? error.stack : String(error)}`);
    }
  }
  const spent = await platform.call('GET', '/api/spending?days=1');
  say(`\nSPENT: ${cut(spent, 600)}`);
} finally {
  await platform.end();
  await gateway.end();
  await desk.close();
}
const trouble = platform.log().split('\n').filter((line) => /"level":"(warn|error)"/.test(line));
if (trouble.length) say(`\nTHE PLATFORM'S OWN WARNINGS:\n${trouble.slice(-20).map((line) => cut(line, 500)).join('\n')}`);
if (broken) say(`\nTHE GATEWAY'S LAST WORDS:\n${gateway.log().slice(-4_000)}`);
say(`\nRESULT: ${results.filter(({ ok }) => ok).length} of ${results.length} right`);
for (const { job: name, what, ok } of results) say(`- ${ok ? 'right' : 'WRONG'}, ${name}: ${what}`);
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `\`\`\`\`text\n${lines.join('\n').slice(-900_000)}\n\`\`\`\`\n`);
// A wrong answer is the model's business and is there to read. Something broken is ours.
process.exitCode = broken ? 1 : 0;
