// Tries out a freshly started deploy/compose.yaml: a run through a pretend AnyGPT, a crash of the database, the monitoring.
import { execFileSync } from 'node:child_process';
import { createServer } from 'node:http';

const KEY = 'orch_test_admin_key_0123456789';
const compose = (...args) => execFileSync('docker', ['compose', '-f', 'deploy/compose.yaml', '--profile', 'watch', ...args], { encoding: 'utf8' });
const call = async (method, path, body) => {
  const response = await fetch(`http://127.0.0.1:3400${path}`, { method, headers: { authorization: `Bearer ${KEY}`, 'content-type': 'application/json' }, body: body && JSON.stringify(body) });
  if (!response.ok) throw new Error(`${method} ${path}: ${response.status} ${await response.text()}`);
  return response.json();
};
const until = async (what, look, seconds = 60) => {
  for (let i = 0; ; i++) {
    const found = await Promise.resolve().then(look).catch((error) => (i >= seconds ? Promise.reject(error) : undefined));
    if (found) return console.log(`ok  ${what}`), found;
    if (i >= seconds) throw new Error(`Waited too long: ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
};

const model = createServer((request, response) => {
  if (request.url.endsWith('/models')) return response.end(JSON.stringify({ data: [{ id: 'gpt-4o-mini' }] }));
  request.resume().on('end', () => {
    response.writeHead(200, { 'content-type': 'text/event-stream' });
    for (const data of [{ choices: [{ index: 0, delta: { content: 'It works.' } }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }, { choices: [], usage: { prompt_tokens: 1000, completion_tokens: 100 } }]) response.write(`data: ${JSON.stringify(data)}\n\n`);
    response.end('data: [DONE]\n\n');
  });
}).listen(3000, '0.0.0.0');

await until('the page is served', async () => (await (await fetch('http://127.0.0.1:3400/')).text()).includes('<title>'));
await call('POST', '/api/definitions', { items: [{ kind: 'agent', spec: { name: 'plain', instructions: 'Talk.' } }] });
const { run } = await call('POST', '/api/runs', { agent: 'plain', input: 'Hi', waitMs: 30_000 });
if (run.status !== 'succeeded' || run.output.text !== 'It works.' || !(run.costUsd > 0)) throw new Error(JSON.stringify(run));
console.log('ok  a run, with what it cost');

const search = await until('search answers', async () => {
  const text = compose('exec', '-T', 'orchestrator', 'node', '-e', "fetch('http://searxng:8080/search?q=dragonfly&format=json').then(async (r) => console.log(r.status, (await r.text()).slice(0, 40)))");
  return text.startsWith('200 {') && text;
});
console.log(`    ${search.trim()}`);

await call('POST', '/api/definitions', { items: [{ kind: 'workflow', spec: { name: 'look', pattern: { type: 'graph', nodes: { look: { type: 'tool', tool: 'web.search', args: { query: 'dragonfly insect' } } }, edges: [{ from: 'start', to: 'look' }, { from: 'look', to: 'end' }] } } }] });
const { run: looked } = await call('POST', '/api/runs', { workflow: 'look', input: '', waitMs: 60_000 });
const found = looked.output?.text ?? looked.error?.message ?? '';
if (/private address/.test(found)) throw new Error(found);
// Search engines may turn a machine at GitHub away, so what they find is only shown.
console.log(`ok  the search tool reaches the search server (${looked.status}): ${found.slice(0, 200).replace(/\s+/g, ' ')}`);

await new Promise((resolve) => setTimeout(resolve, 2_000));
compose('kill', '-s', 'KILL', 'dragonfly');
compose('up', '-d', '--wait', 'dragonfly');
await until('nothing is lost when the database is killed', async () => (await call('GET', `/api/runs/${run.id}`)).run.output.text === 'It works.');
const after = await until('work goes on afterwards', async () => (await call('POST', '/api/runs', { agent: 'plain', input: 'Again', waitMs: 20_000 })).run.status === 'succeeded');

if (after) {
  const ask = (address) => compose('exec', '-T', 'orchestrator', 'node', '-e', `fetch(${JSON.stringify(address)}).then(async (r) => console.log(await r.text()))`);
  const names = await until('metrics arrive in Prometheus', () => {
    const { data } = JSON.parse(ask('http://prometheus:9090/api/v1/label/__name__/values'));
    return data.includes('orch_runs_total') && data.filter((name) => /^(orch|gen_ai)_/.test(name));
  }, 90);
  console.log(`    ${names.join(' ')}`);
  await until('traces arrive in Tempo', () => JSON.parse(ask('http://tempo:3200/api/search?tags=service.name%3Danygpt-orchestrator&limit=5')).traces?.length > 0, 90);
  const { readFileSync } = await import('node:fs');
  const used = new Set([...readFileSync('deploy/observe/grafana/dashboards/orchestrator.json', 'utf8').matchAll(/\b((?:orch|gen_ai)_[a-zA-Z_]+?(?:_total|_bucket|_sum|_count|_today|_depth|_oldest))\b/g)].map(([, name]) => name));
  const later = new Set(['orch_protection_refusals_total', 'orch_monitor_checks_total', 'orch_webhooks_total', 'gen_ai_execute_tool_duration_seconds_count', 'orch_pool_wait_seconds_bucket']);
  const missing = [...used].filter((name) => !names.includes(name) && !later.has(name));
  if (missing.length) throw new Error(`The dashboard asks for metrics that don't exist: ${missing.join(', ')}`);
  console.log('ok  the dashboard asks for metrics that exist');
  await until('Grafana has the dashboard', async () => (await (await fetch('http://127.0.0.1:3001/api/dashboards/uid/orchestrator')).json()).dashboard?.title === 'Orchestrator');
}
model.close();
