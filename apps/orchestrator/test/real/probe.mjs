// How fast a model is here, whether it calls tools, and what its answers look like on the wire.
const [model] = process.argv.slice(2);
const base = 'http://127.0.0.1:11434/v1';

const tools = [
  { type: 'function', function: { name: 'web_search', description: 'Searches the web. Gives titles, addresses and short extracts.', parameters: { type: 'object', properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 10 } }, required: ['query'], additionalProperties: false } } },
  { type: 'function', function: { name: 'web_fetch', description: 'Reads one web page.', parameters: { type: 'object', properties: { url: { type: 'string' } }, required: ['url'], additionalProperties: false } } },
  { type: 'function', function: { name: 'memory_save', description: 'Saves a note.', parameters: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'], additionalProperties: false } } },
];
const filler = Array.from({ length: 120 }, (_, i) => `Line ${i}: the warehouse in Reno counted ${i * 7} crates of type ${String.fromCharCode(65 + (i % 26))} on day ${i}.`).join('\n');

async function ask(name, body) {
  const started = Date.now();
  let first = 0;
  let text = '';
  let thinking = '';
  let usage;
  let finish;
  const calls = [];
  const keys = new Set();
  const response = await fetch(`${base}/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model, stream: true, stream_options: { include_usage: true }, max_tokens: 700, ...body }), signal: AbortSignal.timeout(180_000) });
  if (!response.ok) return console.log(`\n## ${name}: ${response.status} ${await response.text()}`);
  let rest = '';
  const decoder = new TextDecoder();
  for await (const piece of response.body) {
    rest += decoder.decode(piece, { stream: true });
    const lines = rest.split('\n');
    rest = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data: {')) continue;
      const chunk = JSON.parse(line.slice(6));
      if (chunk.usage) usage = chunk.usage;
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;
      first ||= Date.now() - started;
      for (const key of Object.keys(delta)) keys.add(key);
      text += delta.content ?? '';
      thinking += delta.reasoning ?? delta.reasoning_content ?? '';
      if (delta.tool_calls) calls.push(...delta.tool_calls);
      if (chunk.choices[0].finish_reason) finish = chunk.choices[0].finish_reason;
    }
  }
  const ms = Date.now() - started;
  const writing = (usage?.completion_tokens ?? 0) / ((ms - first) / 1000);
  console.log(`\n## ${name}: ${(ms / 1000).toFixed(1)} s, first after ${(first / 1000).toFixed(1)} s, ${JSON.stringify(usage)}, writes ${writing.toFixed(1)}/s, reads ${((usage?.prompt_tokens ?? 0) / (first / 1000)).toFixed(0)}/s, ended with ${finish}, parts ${[...keys]}`);
  if (thinking) console.log(`thinking (${thinking.length} characters): ${thinking.slice(0, 300).replaceAll('\n', ' ')}`);
  if (calls.length) console.log(`calls: ${JSON.stringify(calls)}`);
  console.log(`text: ${text.slice(0, 1200)}`);
}

const one = (...args) => ask(...args).catch((error) => console.log(`\n## ${args[0]}: ${error.message}`));
await one('warm-up', { messages: [{ role: 'user', content: 'Say hello in five words.' }] });
await one('a long page', { messages: [{ role: 'user', content: `${filler}\n\nHow many crates were counted on day 57, and of which type? Answer in one sentence.` }] });
await one('two tools at once', { messages: [{ role: 'system', content: 'You are a research assistant. Use your tools.' }, { role: 'user', content: 'Search for the newest Node.js LTS version and, separately, for the newest Bun version. Save nothing yet.' }], tools });
await one('after the tools', { messages: [{ role: 'system', content: 'You are a research assistant. Use your tools. Open a page before you rely on it.' }, { role: 'user', content: 'What is the newest Node.js LTS version, and until when is it supported? Name your source.' }, { role: 'assistant', content: null, tool_calls: [{ id: 'a1', type: 'function', function: { name: 'web_search', arguments: '{"query":"Node.js LTS release schedule"}' } }] }, { role: 'tool', tool_call_id: 'a1', content: '1. Node.js Releases\n   https://nodejs.org/en/about/previous-releases\n   Release schedule of all versions\n2. Which Node to use? - DevBlog\n   https://devblog.example/node\n   Node 22 is the newest LTS' }], tools });
await one('a form', { messages: [{ role: 'user', content: 'The server web-1 has been answering with error 502 since 09:14, and customers complain.' }], response_format: { type: 'json_schema', json_schema: { name: 'answer', schema: { type: 'object', properties: { urgent: { type: 'boolean' }, server: { type: 'string' }, summary: { type: 'string' } }, required: ['urgent', 'server', 'summary'], additionalProperties: false } } } });
