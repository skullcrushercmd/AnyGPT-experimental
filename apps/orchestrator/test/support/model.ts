import type { ServerResponse } from 'node:http';
import { json, webServer, type Seen } from './web.ts';

export interface WireMessage {
  role: string;
  content: string | null;
  tool_call_id?: string;
  tool_calls?: Array<{ id: string; function: { name: string; arguments: string } }>;
}
export interface WireRequest {
  model: string;
  messages: WireMessage[];
  tools?: Array<{ function: { name: string; description: string; parameters: Record<string, unknown> } }>;
  response_format?: { json_schema: { schema: Record<string, unknown> } };
  temperature?: number;
  stream?: boolean;
}

/** What the pretend model answers: text, JSON, tool calls or an error. */
export type Turn =
  | string
  | { text?: string; tools?: Array<[name: string, args: unknown]>; usage?: [number, number]; delayMs?: number }
  | { status: number; error: string; headers?: Record<string, string> }
  | { cutOff: string };

/** A pretend AnyGPT. `script` decides each answer from the request. */
export async function modelServer(script: (request: WireRequest, count: number) => Turn | Promise<Turn>) {
  const requests: WireRequest[] = [];
  const server = await webServer(async (request: Seen, response: ServerResponse) => {
    if (request.path === '/v1/models') return json(response, { data: [{ id: 'model-b' }, { id: 'model-a' }] });
    if (request.path === '/v1/embeddings') {
      const { input } = JSON.parse(request.body) as { input: string[] };
      return json(response, { data: input.map((text, index) => ({ index, embedding: [text.length, 1, 0] })) });
    }
    const newer = request.path.endsWith('/responses');
    const body = newer ? fromResponses(JSON.parse(request.body)) : (JSON.parse(request.body) as WireRequest);
    requests.push(body);
    const turn = await script(body, requests.length);
    if (typeof turn === 'object' && 'status' in turn) return json(response, { error: { message: turn.error } }, turn.status, turn.headers);
    if (newer && !('cutOff' in Object(turn))) return answerResponses(response, body, turn as Exclude<Turn, { status: number } | { cutOff: string }>, requests.length);
    const head = { id: `chatcmpl-${requests.length}`, created: Math.floor(Date.now() / 1_000), model: body.model };
    if (!body.stream && !('cutOff' in Object(turn))) return json(response, { ...head, object: 'chat.completion', ...whole(turn as Exclude<Turn, { status: number } | { cutOff: string }>, requests.length) });
    response.writeHead(200, { 'content-type': 'text/event-stream', 'x-request-id': `req-${requests.length}` });
    const send = (data: object) => response.write(`data: ${JSON.stringify({ ...head, object: 'chat.completion.chunk', ...data })}\n\n`);
    if (typeof turn === 'object' && 'cutOff' in turn) {
      send({ choices: [{ index: 0, delta: { content: turn.cutOff } }] });
      return response.end();
    }
    const answer = typeof turn === 'string' ? { text: turn } : turn;
    if (answer.delayMs) await new Promise((resolve) => setTimeout(resolve, answer.delayMs));
    for (const piece of answer.text?.match(/[\s\S]{1,12}/g) ?? []) send({ choices: [{ index: 0, delta: { content: piece } }] });
    answer.tools?.forEach(([name, args], index) => {
      const text = typeof args === 'string' ? args : JSON.stringify(args);
      send({ choices: [{ index: 0, delta: { tool_calls: [{ index, id: `call_${requests.length}_${index}`, type: 'function', function: { name, arguments: '' } }] } }] });
      for (const piece of text.match(/[\s\S]{1,9}/g) ?? []) send({ choices: [{ index: 0, delta: { tool_calls: [{ index, function: { arguments: piece } }] } }] });
    });
    send({ choices: [{ index: 0, delta: {}, finish_reason: answer.tools?.length ? 'tool_calls' : 'stop' }] });
    const [input, output] = answer.usage ?? [100, 20];
    send({ choices: [], usage: { prompt_tokens: input, completion_tokens: output } });
    response.end('data: [DONE]\n\n');
  });
  return { ...server, baseUrl: `${server.url}/v1`, requests };
}

export const lastText = (request: WireRequest) => request.messages.at(-1)?.content ?? '';
export const systemText = (request: WireRequest) => request.messages.filter((message) => message.role === 'system').map((message) => message.content).join('\n');

/** The same answer in one piece, for whoever doesn't ask for a stream. */
function whole(turn: Exclude<Turn, { status: number } | { cutOff: string }>, count: number) {
  const answer = typeof turn === 'string' ? { text: turn } : turn;
  const calls = answer.tools?.map(([name, args], index) => ({ id: `call_${count}_${index}`, type: 'function', function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(args) } }));
  const [input, output] = answer.usage ?? [100, 20];
  return {
    choices: [{ index: 0, message: { role: 'assistant', content: answer.text ?? null, ...(calls ? { tool_calls: calls } : {}) }, finish_reason: calls ? 'tool_calls' : 'stop' }],
    usage: { prompt_tokens: input, completion_tokens: output, total_tokens: input + output },
  };
}

// AnyGPT asks OpenAI for its newer models through the Responses API, so a pretend OpenAI has to speak that too.

type Item = { type?: string; role?: string; content?: string | Array<{ text?: string }>; call_id?: string; name?: string; arguments?: string; output?: string };

function fromResponses(body: { model: string; input: string | Item[]; instructions?: string; stream?: boolean; tools?: Array<{ name: string; description: string; parameters: Record<string, unknown> }>; text?: { format?: { type: string; schema?: Record<string, unknown> } } }): WireRequest {
  const textOf = (content: Item['content']) => (typeof content === 'string' ? content : (content ?? []).map((part) => part.text ?? '').join('\n'));
  const messages: WireMessage[] = body.instructions ? [{ role: 'system', content: body.instructions }] : [];
  for (const item of typeof body.input === 'string' ? [{ role: 'user', content: body.input } as Item] : body.input) {
    if (item.type === 'function_call') messages.push({ role: 'assistant', content: null, tool_calls: [{ id: item.call_id!, function: { name: item.name!, arguments: item.arguments! } }] });
    else if (item.type === 'function_call_output') messages.push({ role: 'tool', content: typeof item.output === 'string' ? item.output : JSON.stringify(item.output), tool_call_id: item.call_id! });
    else messages.push({ role: item.role!, content: textOf(item.content) });
  }
  return {
    model: body.model,
    messages,
    stream: body.stream,
    ...(body.tools?.length ? { tools: body.tools.map(({ name, description, parameters }) => ({ function: { name, description, parameters } })) } : {}),
    ...(body.text?.format?.schema ? { response_format: { json_schema: { schema: body.text.format.schema } } } : {}),
  };
}

function answerResponses(response: ServerResponse, request: WireRequest, turn: Exclude<Turn, { status: number } | { cutOff: string }>, count: number) {
  const { choices, usage } = whole(turn, count);
  const { content, tool_calls: calls } = choices[0]!.message as { content: string | null; tool_calls?: Array<{ id: string; function: { name: string; arguments: string } }> };
  const output = [
    ...(content ? [{ id: `msg_${count}`, type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: content, annotations: [] }] }] : []),
    ...(calls ?? []).map((call) => ({ id: `fc_${call.id}`, type: 'function_call', status: 'completed', call_id: call.id, name: call.function.name, arguments: call.function.arguments })),
  ];
  const base = { id: `resp_${count}`, object: 'response', created_at: Math.floor(Date.now() / 1_000), model: request.model };
  const done = { ...base, status: 'completed', output, usage: { input_tokens: usage.prompt_tokens, output_tokens: usage.completion_tokens, total_tokens: usage.total_tokens } };
  if (!request.stream) return json(response, done);
  response.writeHead(200, { 'content-type': 'text/event-stream' });
  let number = 0;
  const send = (type: string, data: object) => response.write(`event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: number++, ...data })}\n\n`);
  send('response.created', { response: { ...base, status: 'in_progress', output: [] } });
  output.forEach((item, index) => {
    const at = { output_index: index, item_id: item.id };
    if ('content' in item) {
      send('response.output_item.added', { output_index: index, item: { ...item, status: 'in_progress', content: [] } });
      for (const piece of content!.match(/[\s\S]{1,12}/g) ?? []) send('response.output_text.delta', { ...at, content_index: 0, delta: piece });
      send('response.output_text.done', { ...at, content_index: 0, text: content });
    } else {
      send('response.output_item.added', { output_index: index, item: { ...item, status: 'in_progress', arguments: '' } });
      for (const piece of item.arguments.match(/[\s\S]{1,9}/g) ?? []) send('response.function_call_arguments.delta', { ...at, delta: piece });
      send('response.function_call_arguments.done', { ...at, arguments: item.arguments });
    }
    send('response.output_item.done', { output_index: index, item });
  });
  send('response.completed', { response: done });
  response.end();
}
