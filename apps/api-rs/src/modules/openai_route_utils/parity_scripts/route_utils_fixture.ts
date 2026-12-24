// Regenerate: cd apps/api && NODE_ENV=test bun <this file> 2>/dev/null | sed -n '/^{/,$p' > parity_fixture.json (next to the module's tests.rs)
import * as m from '../../../../../api/modules/openaiRouteUtils.ts';
const ids = ['sora','sora-2','Sora-2P','openai/sora-2-pro','x.sora-2l-pro','sora-3','models/sora-turbo','veo-3.0','grok-imagine-video','imagine-video-x',
 'gpt-image-1','chatgpt-image-latest','dall-e-3','imagen-4.0','nano-banana-pro','gemini-2.5-flash-image','text-embedding-3-small','gpt-4o-transcribe',
 'whisper-1','tts-1','gpt-4o-mini-tts','grok-2-image','grok-imagine','image-gen-x','imagegen','gpt-4o','', '  ', 'gpt-4o-audio-preview','a/b/sora',
 'openrouter/google/gemini-2.5-flash-image-preview','Embedding-001','claude-3'];
const out: any = { ids: [], reasoning: [], compose: [], format: [], infer: [], filter: [], modalities: [] };
for (const id of ids) out.ids.push({ id, sora: m.resolveSoraVideoModelId(id), image: m.isImageModelId(id), nano: m.isNanoBananaModel(id), gptImage: m.isGptImageModelId(id), soraVideo: m.isSoraVideoModelId(id), nonChat: m.isNonChatModel(id) });
for (const r of [undefined, '', '  ', 'thinking', '<think>x</think>', '< THINK>y', '<thinker>z', '\ufeff a \ufeff']) out.reasoning.push({ r: r ?? null, v: m.formatReasoningBlock(r) });
const formats = ['plain', '{"result":"r"}', ' {"content":"c"} ', '{"text":{"text":"t"}}', '{"message":{"content":"mc"}}', '{"other":"x"}', '{"a":1,"b":2}', '{"text":{"text":null,"content":"cc"}}', '{"text":{"text":5,"content":"cc"}}', '{bad', '{"result":5}', '[1]', '{"x":{"text":"t"}}'];
for (const f of formats) out.format.push({ f, v: m.formatAssistantContent(f) });
const headerSets: any[] = [undefined, {}, {'user-agent': 'GitHub-Copilot/1.0'}, {'User-Agent': 'curl'}, {'x-client':'forge'}, {'X-AnyGPT-Internal-Client': '  '}];
for (const h of headerSets) for (const [resp, reas] of [['hello','think'],['', 'r'],['resp', undefined],['', ''],['{"result":"x"}','<think>a</think>']] as any) out.compose.push({ h: h ?? null, resp, reas: reas ?? null, v: m.composeAssistantContent(resp, reas, h) });
const tools = [{type:'function', function:{name:'get_weather', parameters:{}}}, {name:' search '}, {type:'code_interpreter'}, {type:'web_search', function:{name:'websearch'}}, null, 5];
const texts = [
  '{"name":"get_weather","arguments":{"city":"Paris"}}',
  'Sure: ```json\n{"tool_calls":[{"function":{"name":"get_weather","arguments":"{\\"a\\":1}"}},{"name":"nope"}]}\n```',
  'prefix {"tool":"search","args":null} suffix {"name":"get_weather"}',
  '{"name":"unknown"}', 'no json', '{"function":{"name":"websearch","arguments":[1,2]}}',
  '{"name":"get_weather","parameters":{"x":"}"}} and {"name":"search","arguments":"q"}',
  '{"a":{"b":{"name":"get_weather"}}}', '{"name":"get_weather","arguments":null,"parameters":null,"args":null}',
  '{"name": "get_weather", "arguments": {"s": "a \\" { b"}}', '{"tool_calls":[]}', '{"name":"search"}'
];
const choices: any[] = [undefined, 'auto', {type:'function', function:{name:'search'}}, {name:'get_weather'}, {function:{name:''}, name: 'search'}, {name: 5}];
for (const t of texts) for (const c of choices) {
  const r = m.inferToolCallsFromJsonText(t, tools as any, c);
  out.infer.push({ t, c: c ?? null, v: r === undefined ? null : r.map((x: any) => ({ type: x.type, function: x.function, idPrefix: x.id.startsWith('call_') })) });
}
out.infer.push({ t: '{"name":"get_weather"}', c: null, tools: [], v: m.inferToolCallsFromJsonText('{"name":"get_weather"}', [], undefined) ?? null });
out.filter = [m.filterValidChatMessages([{role:'user',content:'a'}, null, {role:5}, {content:'x'}, {role:'assistant'}]), m.filterValidChatMessages('x')];
out.modalities = [m.ensureNanoBananaModalities(undefined), m.ensureNanoBananaModalities(['TEXT', ' Image ', 'audio', 'audio', '', null, 3])];
console.log(JSON.stringify(out, null, 1));
