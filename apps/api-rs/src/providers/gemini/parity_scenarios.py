# Scenario definitions for parity_gen.ts / parity_tests.rs. Usage: python3 parity_scenarios.py <out.json>
import sys
import json
G = "/v1beta"
def models(*items):
    return {"method":"GET","path":G+"/models","status":200,"json":{"models":[
        dict({"name":"models/"+i[0],"supportedGenerationMethods":i[1]}, **(i[2] if len(i)>2 else {})) for i in items]}}
def gen(model, status, body=None, text=None, stream=False):
    r={"method":"POST","path":f"{G}/models/{model}:{'streamGenerateContent' if stream else 'generateContent'}","status":status}
    if body is not None: r["json"]=body
    if text is not None: r["text"]=text
    return r
def sse(model, events, status=200):
    return {"method":"POST","path":f"{G}/models/{model}:streamGenerateContent","status":status,
            "sse":["data: "+json.dumps(e)+"\r\n\r\n" for e in events]}
GC=["generateContent","countTokens","streamGenerateContent"]
def cand(parts, finish="STOP", **kw):
    c={"content":{"role":"model","parts":parts}}
    if finish: c["finishReason"]=finish
    c.update(kw); return c
usage={"promptTokenCount":12,"candidatesTokenCount":7,"totalTokenCount":19}
S=[]
def g(name, op, message, routes, **kw):
    S.append(dict(name=name, provider="gemini", op=op, apiKey="gk-"+name, message=message, routes=routes, **kw))

g("g_text_basic","send",
  {"model":{"id":"google/g-text-basic"},"content":"","temperature":0.5,"max_tokens":100,
   "messages":[{"role":"system","content":"Be terse."},{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":[{"type":"text","text":"again"}]}],
   "system":"top system","instructions":"  follow  "},
  [models(("g-text-basic",GC,{"inputTokenLimit":1000000,"outputTokenLimit":65536})),
   gen("g-text-basic",200,{"candidates":[cand([{"text":"plan","thought":True},{"text":"Hel"},{"text":"lo"}])],"usageMetadata":usage})])
g("g_clamp","send",{"model":{"id":"g-clamp"},"content":"hi","max_output_tokens":5000,"top_p":0.5},
  [models(("g-clamp",GC,{"outputTokenLimit":1024})), gen("g-clamp",200,{"candidates":[cand([{"text":"ok"}])],"usageMetadata":usage})])
g("g_tools","send",{"model":{"id":"g-tools"},"content":"weather?",
   "tools":[{"type":"function","function":{"name":"get_weather","description":" Get weather ","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},{"name":"flat_tool"},{"type":"function","function":{"name":"  "}}],
   "tool_choice":"required"},
  [models(("g-tools",GC)), gen("g-tools",200,{"candidates":[cand([{"functionCall":{"name":"get_weather","args":{"city":"Paris","days":2.0,"nested":{"a":[1,2]}},"id":"call-1"}},{"functionCall":{"name":"flat_tool"}}])],"usageMetadata":usage})])
g("g_tool_choice_named","send",{"model":{"id":"g-tool-named"},"content":"x","tools":[{"name":"a"}],"tool_choice":{"type":"function","function":{"name":"a"}}},
  [models(("g-tool-named",GC)), gen("g-tool-named",200,{"candidates":[cand([{"text":"t"}])]})])
g("g_image_out","send",{"model":{"id":"g-image-out"},"content":"draw a cat","modalities":["text","image"]},
  [models(("g-image-out",GC)), gen("g-image-out",200,{"candidates":[cand([{"text":"Here you go"},{"inlineData":{"mimeType":"image/png","data":"iVBORw0KGgo="}}])],"usageMetadata":usage})])
g("g_audio_out","send",{"model":{"id":"g-tts"},"messages":[{"role":"user","content":"say hi"}],"content":"","modalities":["audio"],"audio":{"voice":"Kore","format":"wav"}},
  [models(("g-tts",GC)), gen("g-tts",200,{"candidates":[cand([{"inlineData":{"mimeType":"audio/L16;codec=pcm;rate=24000","data":"AAAA"}}])]})])
g("g_input_media","send",{"model":{"id":"g-input-media"},"content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"mp3"}},{"type":"image_url","image_url":{"url":"gs://bucket/file.png"}}]},
  [models(("g-input-media",GC)), gen("g-input-media",200,{"candidates":[cand([{"text":"a picture"}])]})])
g("g_blocked_prompt","send",{"model":{"id":"g-blocked"},"content":"bad"},
  [models(("g-blocked",GC)), gen("g-blocked",200,{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"},"usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}})])
g("g_blocked_candidate","send",{"model":{"id":"g-blocked-c"},"content":"bad"},
  [models(("g-blocked-c",GC)), gen("g-blocked-c",200,{"candidates":[{"finishReason":"IMAGE_SAFETY","finishMessage":""}]})])
g("g_max_tokens_empty","send",{"model":{"id":"g-maxtok"},"content":"long"},
  [models(("g-maxtok",GC)), gen("g-maxtok",200,{"candidates":[{"content":{"role":"model"},"finishReason":"MAX_TOKENS"}],"usageMetadata":usage})])
g("g_finish_message","send",{"model":{"id":"g-finish-msg"},"content":"x"},
  [models(("g-finish-msg",GC)), gen("g-finish-msg",200,{"candidates":[{"finishReason":"MALFORMED_FUNCTION_CALL","finishMessage":"Malformed function call: foo"}]})])
g("g_empty_stop","send",{"model":{"id":"g-empty"},"content":"x"},
  [models(("g-empty",GC)), gen("g-empty",200,{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]})])
g("g_err_400_input_limit","send",{"model":{"id":"g-err400"},"content":"x"},
  [models(("g-err400",GC)), gen("g-err400",400,{"error":{"code":400,"message":"The input token count exceeds the maximum number of tokens allowed 32768.","status":"INVALID_ARGUMENT"}})])
g("g_err_403_disabled","send",{"model":{"id":"g-err403"},"content":"x"},
  [models(("g-err403",GC)), gen("g-err403",403,{"error":{"code":403,"message":"Generative Language API has not been used in project 123 before or it is disabled. Enable it by visiting https://console.developers.google.com/apis/api/generativelanguage.googleapis.com/overview?project=123 then retry.","status":"PERMISSION_DENIED"}})])
g("g_err_429","send",{"model":{"id":"g-err429"},"content":"x"},
  [models(("g-err429",GC)), gen("g-err429",429,{"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}})])
g("g_err_500","send",{"model":{"id":"g-err500"},"content":"x"},
  [models(("g-err500",GC)), gen("g-err500",500,text="upstream exploded")])
g("g_err_404_model","send",{"model":{"id":"g-gone"},"content":"x"},
  [models(("other",GC)), gen("g-gone",404,{"error":{"code":404,"message":"models/g-gone is not found for API version v1beta, or is not supported for generateContent.","status":"NOT_FOUND"}})])
g("g_err_key_echo","send",{"model":{"id":"g-key-echo"},"content":"x"},
  [models(("g-key-echo",GC)), gen("g-key-echo",400,{"error":{"code":400,"message":"bad request for key {{KEY}}","status":"INVALID_ARGUMENT"}})])
g("g_listmodels_403","send",{"model":{"id":"g-lm403"},"content":"x"},
  [{"method":"GET","path":G+"/models","status":403,"json":{"error":{"code":403,"message":"Method doesn't allow unregistered callers (callers without established identity). Please use API Key or other form of API consumer identity to call this API.","status":"PERMISSION_DENIED"}}}])
g("g_listmodels_400_invalid_key","send",{"model":{"id":"g-lm400"},"content":"x"},
  [{"method":"GET","path":G+"/models","status":400,"json":{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT","details":[{"reason":"API_KEY_INVALID"}]}}}])
g("g_listmodels_500","send",{"model":{"id":"g-lm500"},"content":"x"},
  [{"method":"GET","path":G+"/models","status":500,"text":"oops"}])
g("g_remote_media","send",{"model":{"id":"g-remote"},"content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}]},[])
g("g_unsupported_method","send",{"model":{"id":"g-embed-only"},"content":"x"},
  [models(("g-embed-only",["embedContent"]),("other-a",GC),("other-b",GC))])
g("g_model_not_in_catalog","send",{"model":{"id":"models/g-unlisted"},"content":"x"},
  [models(("something-else",GC)), gen("g-unlisted",200,{"candidates":[cand([{"text":"fine"}])]})])
g("g_bad_json","send",{"model":{"id":"g-badjson"},"content":"x"},
  [models(("g-badjson",GC)), gen("g-badjson",200,text="<html>not json</html>")], rustOnlyMessage=True)
# streaming
g("g_stream_text","stream",{"model":{"id":"g-stream"},"content":"count"},
  [models(("g-stream",GC)), sse("g-stream",[
     {"candidates":[cand([{"text":"thinking...","thought":True}],finish=None)]},
     {"candidates":[cand([{"text":"one "}],finish=None)]},
     {"candidates":[cand([{"text":"two"}],finish=None)]},
     {"candidates":[cand([{"text":" three"}])],"usageMetadata":usage}])])
g("g_stream_tools","stream",{"model":{"id":"g-stream-tools"},"content":"x","tools":[{"name":"f"}],"tool_choice":"auto"},
  [models(("g-stream-tools",GC)), sse("g-stream-tools",[{"candidates":[cand([{"functionCall":{"name":"f","args":{"q":"x"}}}])]}])])
g("g_stream_image","stream",{"model":{"id":"g-stream-img"},"content":"x","modalities":["IMAGE"]},
  [models(("g-stream-img",GC)), sse("g-stream-img",[{"candidates":[cand([{"inlineData":{"mimeType":"image/png","data":"iVBORw0KGgo="}}])]}])])
g("g_stream_blocked","stream",{"model":{"id":"g-stream-blocked"},"content":"x"},
  [models(("g-stream-blocked",GC)), sse("g-stream-blocked",[{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"Blocked for safety."}}])])
g("g_stream_empty","stream",{"model":{"id":"g-stream-empty"},"content":"x"},
  [models(("g-stream-empty",GC)), sse("g-stream-empty",[{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}])])
g("g_stream_fallback","stream",{"model":{"id":"g-stream-fb"},"content":"x"},
  [models(("g-stream-fb",["generateContent"])), gen("g-stream-fb",200,{"candidates":[cand([{"text":"whole"}],finish="MAX_TOKENS")]})])
g("g_stream_fallback_blocked","stream",{"model":{"id":"g-stream-fb2"},"content":"x"},
  [models(("g-stream-fb2",["generateContent"])), gen("g-stream-fb2",200,{"promptFeedback":{"blockReason":"OTHER"}})])
g("g_stream_err_429","stream",{"model":{"id":"g-stream-429"},"content":"x"},
  [models(("g-stream-429",GC)), gen("g-stream-429",429,{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}},stream=True)])
g("g_stream_err_invalid_key","stream",{"model":{"id":"g-stream-badkey"},"content":"x"},
  [models(("g-stream-badkey",GC)), gen("g-stream-badkey",400,{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}},stream=True)])
g("g_stream_err_disabled","stream",{"model":{"id":"g-stream-dis"},"content":"x"},
  [models(("g-stream-dis",GC)), gen("g-stream-dis",403,{"error":{"code":403,"message":"Generative Language API has not been used in project 1 before or it is disabled. Enable it by visiting x then retry.","status":"PERMISSION_DENIED"}},stream=True)])
g("g_stream_err_model","stream",{"model":{"id":"g-stream-gone"},"content":"x"},
  [models(("g-stream-gone",GC)), gen("g-stream-gone",404,{"error":{"code":404,"message":"model_not_found","status":"NOT_FOUND"}},stream=True)])
g("g_stream_remote_media","stream",{"model":{"id":"g-stream-remote"},"content":[{"type":"image_url","image_url":{"url":"http://example.com/a.png"}}]},[], rustDiffers=True)
g("g_stream_listmodels_403","stream",{"model":{"id":"g-stream-lm403"},"content":"x"},
  [{"method":"GET","path":G+"/models","status":403,"json":{"error":{"code":403,"message":"Permission denied: Consumer has been suspended.","status":"PERMISSION_DENIED"}}}])

# OpenRouter
def orq(name, op, message, routes, ctor=None, **kw):
    S.append(dict(name=name, provider="openrouter", op=op, apiKey="sk-or-"+name, message=message, routes=routes,
                  ctor=ctor if ctor is not None else {"referer":"https://anygpt.test","title":"AnyGPT Test"}, **kw))
OR="/api/v1/chat/completions"
def orr(status, body=None, text=None, sse_events=None, raw_sse=None):
    r={"method":"POST","path":OR,"status":status}
    if body is not None: r["json"]=body
    if text is not None: r["text"]=text
    if sse_events is not None: r["sse"]=[(e if isinstance(e,str) else "data: "+json.dumps(e))+"\n\n" for e in sse_events]
    return r
orq("or_basic","send",{"model":{"id":"openai/gpt-4o"},"content":"",
   "messages":[{"role":"system","content":"sys"},{"role":" user ","content":[{"type":"text","text":"a"},{"type":"input_text","text":"b"}]},
               {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},
               {"role":"tool","content":"result","tool_call_id":" call_1 ","name":" f "},
               {"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"http://127.0.0.1:9/x.png"}}]}],
   "tools":[{"type":"function","name":"f","description":"desc","parameters":{"type":"object"},"strict":True},{"type":"function","function":{"name":"g"}}],
   "tool_choice":{"type":"function","name":"f"},"modalities":["text"],"reasoning":{"effort":"low"}},
  [orr(200,{"id":"gen-1","choices":[{"index":0,"message":{"role":"assistant","content":"Hello!","reasoning":"  thought about it ","tool_calls":[{"id":"call_2","type":"function","function":{"name":"g","arguments":"{\"a\":1}"}}]},"finish_reason":"tool_calls"}],
       "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}})])
orq("or_thinking_relax","send",{"model":{"id":"vendor/model-thinking"},"content":"hi","tool_choice":"required","tools":[{"type":"function","function":{"name":"f"}}]},
  [orr(200,{"choices":[{"message":{"content":[{"type":"output_text","output_text":"from parts"}]},"finish_reason":"stop"}]})], ctor={})
orq("or_image_out","send",{"model":{"id":"google/gemini-2.5-flash-image"},"content":"draw","modalities":["image","text"]},
  [orr(200,{"choices":[{"message":{"content":[{"type":"text","text":"here"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBOR"}}]},"finish_reason":"stop"}]})])
orq("or_b64_image_out","send",{"model":{"id":"x/img"},"content":"draw"},
  [orr(200,{"choices":[{"message":{"content":{"image":{"b64_json":"QUJD","mime_type":"webp"}}}}]})])
orq("or_audio_out","send",{"model":{"id":"openai/gpt-4o-audio-preview"},"content":"speak","modalities":["text","audio"],"audio":{"voice":"alloy","format":"wav"}},
  [orr(200,{"choices":[{"message":{"content":None,"audio":{"id":"a1","data":"UklGRg==","transcript":"hi"}},"finish_reason":"stop"}]})])
orq("or_audio_nested","send",{"model":{"id":"x/audio"},"content":"speak"},
  [orr(200,{"choices":[{"message":{"content":"t","audio":{"output_audio":{"b64_json":"QQ==","format":"mp3"}}}}]})])
orq("or_responses_input","send",{"model":{"id":"openai/gpt-4o"},"useResponsesApi":True,"content":[
     "hello",{"type":"input_text","text":"loose"},
     {"role":"system","content":[{"type":"input_text","text":"sys"}]},
     {"role":"user","content":[{"type":"input_text","text":"q"},{"type":"input_image","image_url":"data:image/png;base64,AA"}]},
     {"type":"message","content":[{"type":"output_text","text":"out"},{"type":"tool_calls","tool_calls":[{"call_id":"c1","name":"f","arguments":{"a":1}}]}]},
     {"type":"function_call","call_id":"c2","name":"g","arguments":"{}"},
     {"type":"function_call_output","call_id":"c2","output":"res"},
     {"type":"reasoning","summary":[]},
     {"role":"tool","call_id":"c3","output":None},
     {"type":"input_image","image_url":"data:image/png;base64,BB"}]},
  [orr(200,{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})])
orq("or_content_object","send",{"model":{"id":"x/y"},"content":{"weird":True}},
  [orr(200,{"choices":[{"message":{"content":{"transcript":"spoken"},"reasoning_details":[{"type":"reasoning.text","text":"r1 "},{"text":"r2"}]}}]})])
orq("or_non_json_success","send",{"model":{"id":"x/y"},"content":"hi"},[orr(200,text="plain text body")])
orq("or_err_401","send",{"model":{"id":"x/y"},"content":"hi"},[orr(401,{"error":{"message":"User not found.","code":401}})])
orq("or_err_402","send",{"model":{"id":"x/y"},"content":"hi"},[orr(402,{"error":{"message":"Insufficient credits. Add more using https://openrouter.ai/credits","code":402}})])
orq("or_err_403_key","send",{"model":{"id":"x/y"},"content":"hi"},[orr(403,{"error":{"message":"Key limit exceeded","code":403}})])
orq("or_err_404_tool","send",{"model":{"id":"x/y"},"content":"hi","tools":[{"type":"function","function":{"name":"f"}}]},[orr(404,{"error":{"message":"No endpoints found that support tool use. To learn more about provider routing, visit: https://openrouter.ai/docs/provider-routing","code":404}})])
orq("or_err_provider_returned","send",{"model":{"id":"x/y"},"content":"hi"},
  [orr(429,{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"{\"error\":\"rate limited upstream\"}","provider_name":"Foo"}}})])
orq("or_err_no_allowed","send",{"model":{"id":"x/y"},"content":"hi"},[orr(404,{"error":{"message":"No allowed providers are available for the selected model.","code":404}})])
orq("or_err_500_text","send",{"model":{"id":"x/y"},"content":"hi"},[orr(500,text="Internal meltdown")])
orq("or_err_400_message_only","send",{"model":{"id":"x/y"},"content":"hi"},[orr(400,{"message":"bad input"})])
orq("or_stream","stream",{"model":{"id":"x/stream"},"content":"hi"},
  [orr(200,sse_events=[": OPENROUTER PROCESSING",
     {"id":"g1","choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":"think "}}]},
     {"id":"g1","choices":[{"index":0,"delta":{"content":"Hel"}}]},
     {"id":"g1","choices":[{"index":0,"delta":{"content":"lo"}}]},
     {"id":"g1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}}]},
     {"id":"g1","choices":[{"index":0,"delta":{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]},"finish_reason":"stop"}]},
     "data: not-json",
     "data: [DONE]",
     {"id":"g1","choices":[{"index":0,"delta":{"content":"after done"}}]}])])
orq("or_stream_no_done","stream",{"model":{"id":"x/stream2"},"content":"hi"},
  [orr(200,sse_events=[{"choices":[{"delta":{"text":"t1"}}]},{"choices":[{"message":{"reasoning_content":"mr"},"delta":{}}]}])])
orq("or_stream_err_400","stream",{"model":{"id":"x/stream3"},"content":"hi"},[orr(400,{"error":{"message":"No endpoints found that support tool use.","code":400}})], rustDiffers=True)
orq("or_passthrough","passthrough",{"model":{"id":"x/pt"},"content":"hi"},
  [orr(200,sse_events=[{"choices":[{"delta":{"content":"p"}}]},"data: [DONE]"])])

# Imagen
def im(name, op, message, routes, model=None, **kw):
    S.append(dict(name=name, provider="imagen", op=op, apiKey="ik-"+name, message=message, routes=routes, ctor={"modelId":model}, **kw))
def imodels(base, *items, status=200):
    if status!=200: return {"method":"GET","path":base+"/models","status":status,"text":"nope"}
    return {"method":"GET","path":base+"/models","status":200,"json":{"models":[{"name":"models/"+i[0],"supportedGenerationMethods":i[1]} for i in items]}}
def ipost(base, model, method, status, body=None, text=None):
    r={"method":"POST","path":f"{base}/models/{model}:{method}","status":status}
    if body is not None: r["json"]=body
    if text is not None: r["text"]=text
    return r
V1B="/v1beta"; V1="/v1"
im("im_predict","send",{"model":{"id":"imagen"},"content":"a red   fox\n in snow data:image/png;base64,AAAA"},
   [imodels(V1B,("imagen-4.0-generate-001",["predict"])), imodels(V1),
    ipost(V1B,"imagen-4.0-generate-001","predict",200,{"predictions":[{"bytesBase64Encoded":"iVBORw0KGgo=","mimeType":"image/png"}]})])
im("im_predict_family","send",{"model":{"id":"imagen"},"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
   [imodels(V1B,("imagen-3.0-generate-002",["predict"])), imodels(V1),
    ipost(V1B,"imagen-3.0-generate-002","predict",200,{"predictions":[{"image":{"bytesBase64Encoded":"QUJD"}}]})], model="google/imagen-4.0-ultra")
im("im_generate_content","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B,("gemini-2.5-flash-image",["generateContent","countTokens"]),("gemini-2.5-pro",["generateContent"])), imodels(V1),
    ipost(V1B,"gemini-2.5-flash-image","generateContent",200,{"candidates":[{"content":{"parts":[{"text":"here"},{"inlineData":{"mimeType":"image/jpeg","data":"/9j/4AAQ"}}]}}]})], model="gemini-2.5-flash-image")
im("im_generate_content_text_only","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B,("gemini-2.5-flash-image",["generateContent"])), imodels(V1,("gemini-2.5-flash-image",["generateContent"])),
    ipost(V1B,"gemini-2.5-flash-image","generateContent",200,{"candidates":[{"content":{"parts":[{"text":"I cannot draw"}]}}]})])
im("im_predict_401","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B,("imagen-4.0-generate-001",["predict"])), imodels(V1),
    ipost(V1B,"imagen-4.0-generate-001","predict",401,{"error":{"code":401,"message":"API keys are not supported by this API."}})])
im("im_predict_429_then_gc","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B,("imagen-4.0-generate-001",["predict"]),("gemini-2.0-flash-preview-image-generation",["generateContent"])), imodels(V1,("imagen-4.0-generate-001",["predict"])),
    ipost(V1B,"imagen-4.0-generate-001","predict",429,{"error":{"code":429}}),
    ipost(V1B,"gemini-2.0-flash-preview-image-generation","generateContent",200,{"candidates":[{"content":{"parts":[{"inlineData":{"data":"R0lG"}}]}}]})])
im("im_generate_images","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B), imodels(V1,("imagen-4.0-generate-001",["generateImages"])),
    ipost(V1,"imagen-4.0-generate-001","generateImages",200,{"generatedImages":[{"image":{"imageBytes":"QkJC","mimeType":"image/webp"}}]})])
im("im_generate_images_error","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B), imodels(V1,("imagen-4.0-generate-001",["generateImages"])),
    ipost(V1,"imagen-4.0-generate-001","generateImages",200,{"error":{"message":"policy says no"}})])
im("im_catalog_fail","send",{"model":{"id":"img"},"content":"a cat"},[imodels(V1B,status=500), imodels(V1,status=403)])
im("im_gc_errors","send",{"model":{"id":"img"},"content":"a cat"},
   [imodels(V1B,("x-image",["generateContent"])), imodels(V1,("x-image",["generateContent"]),("imagen-4.0-generate-001",["generateImages"])),
    ipost(V1B,"x-image","generateContent",500,text="E"*300), ipost(V1,"x-image","generateContent",404,text="nf"),
    ipost(V1,"imagen-4.0-generate-001","generateImages",400,text="")])
im("im_no_prompt","send",{"model":{"id":"img"},"content":[{"type":"image_url","image_url":{"url":"data:x"}}]},[])
im("im_stream_chunks","stream",{"model":{"id":"img"},"content":"big"},
   [imodels(V1B,("imagen-4.0-generate-001",["predict"])), imodels(V1),
    ipost(V1B,"imagen-4.0-generate-001","predict",200,{"predictions":[{"bytesBase64Encoded":"A"*20000}]})])
for i,sc in enumerate(S):
    sc["apiKey"]=f"key{i:03d}-{sc['name']}"
    sc["routes"]=json.loads(json.dumps(sc["routes"]).replace("{{KEY}}", sc["apiKey"]))
json.dump({"scenarios":S}, open(sys.argv[1] if len(sys.argv) > 1 else "scenarios.json","w"), indent=1)
print(len(S))
