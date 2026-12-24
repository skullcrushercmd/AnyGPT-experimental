import json, os, sys, shutil
out = sys.argv[1]
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out + "/logs")
FUT = 4102444800000
PAST = 1000
providers = [
  {"id": "openai-a", "apiKey": "k1", "models": {"gpt-4o": {}, "gpt-4o-mini": {}, "dall-e-3": {}, "tts-1": {"capability_skips": {"audio_output": "no voice"}},
     "whisper-1": {}, "new-model-x": {}, "meta-llama/llama-3.3-70b-instruct": {}, "deepseek/deepseek-r1:free": {}, "brand-new-thing": {}}},
  {"id": "openai-b", "apiKey": "k2", "lastError": "429 Too Many Requests", "lastErrorAt": FUT, "models": {"gpt-4o": {"rate_limit_rps": 2}, "gpt-4o-mini": {}}},
  {"id": "gemini-a", "apiKey": "k3", "lastError": "Request timed out after 30000ms", "lastErrorAt": FUT, "models": {"gemini-2.5-flash": {},
     "imagen-4.0": {"availability": {"reason": "Image generation unavailable in provider region", "capability_blocked": ["image_generation"]}},
     "veo-3.0-generate-001": {}, "gemini-2.5-flash-preview-tts": {"skips": {"Text-To-Speech": "blocked"}}}},
  {"id": "gemini-b", "apiKey": "k4", "disabled": True, "models": {"gemini-2.5-flash": {}, "gemini-old": {},
     "imagen-3.0": {"removed": True, "reason": "provider_model_removed", "skips": {"image_output": "blocked"}}}},
  {"id": "xai", "apiKey": "k5", "capability_blocked": [{"reason": "image generation unavailable in country", "capability": "image_output"}, "probe-skip image_output"],
     "models": {"grok-2-image": {}, "grok-4": {"unavailable": True}, "grok-3": {"disabled": True}, "grok-3-mini": {}}},
  {"id": "anthropic", "apiKey": "k6", "lastErrorAt": PAST, "lastError": "Invalid API key", "models": {"claude-3-5-sonnet": {}, "claude-new": {}}},
  {"id": "mock-local", "apiKey": "k7", "lastError": "quota exceeded, retry in 2.5s", "lastErrorAt": FUT, "models": {"some-local": {}, "qwen/qwen3-coder:free": {}}},
  {"id": "openrouter-x", "apiKey": "k8", "lastStatus": 401, "lastErrorAt": FUT, "models": {"openrouter/auto": {}, "anthropic/claude-sonnet-4": {"rate_limit_window_ms": 2500}}},
  {"id": "nomodels"},
]
models = {"object": "list", "data": [
  {"id": "gpt-4o", "object": "model", "created": 1700000000, "owned_by": "openai", "providers": 1, "capabilities": ["text"], "pricing": {"input": 1, "output": 2, "unit": "per_million_tokens"}},
  {"capabilities": ["tool_calling"], "id": "gpt-4o-mini", "object": "model", "created": 1700000001, "owned_by": "unknown", "throughput": 77},
  {"id": "dall-e-3", "object": "model", "created": 1700000002, "owned_by": "openai", "providers": 1, "active_providers": 1, "known_providers": 1, "cooling_down_providers": 0, "temporarily_unavailable_providers": 0},
  {"id": "tts-1", "object": "model", "created": 1700000003, "owned_by": "openai", "providers": 1},
  {"id": "whisper-1", "object": "model", "created": 1700000004, "providers": 0},
  {"id": "gemini-2.5-flash", "object": "model", "created": 1700000005, "owned_by": "google", "providers": 2},
  {"id": "gemini-old", "object": "model", "created": 1700000006, "owned_by": "google", "providers": 1},
  {"id": "imagen-4.0", "object": "model", "created": 1700000007, "owned_by": "google", "providers": 1},
  {"id": "claude-3-5-sonnet", "context_length": 200000, "object": "model", "created": 1700000008, "owned_by": "anthropic", "providers": 1},
  {"id": "ghost-model", "object": "model", "created": 1700000009, "owned_by": "unknown", "providers": 3},
  {"id": "grok-4", "object": "model", "created": 1700000010, "owned_by": "xai", "providers": 1},
  {"id": "some-local", "object": "model", "created": 1700000011, "owned_by": "unknown", "providers": 1, "pricing": {"input": 9, "output": 9, "unit": "per_million_tokens"}},
  {"id": "anthropic/claude-sonnet-4", "object": "model", "created": 1700000012, "owned_by": "anthropic", "providers": 1},
]}
json.dump(providers, open(out + "/providers.json", "w"), indent=2)
json.dump(models, open(out + "/models.json", "w"), indent=2)
json.dump({}, open(out + "/keys.json", "w"))
json.dump({"gpt-4o-mini": ["tool_calling", "text"], "claude-new": ["text"], "bad": "x", "empty": []}, open(out + "/logs/model-capabilities.json", "w"))
json.dump({"updated_at": "2025-01-01T00:00:00Z", "data": {"dall-e-3": {"image_output": "OK (200)", "text": "fail"}, "brand-new-thing": {"text": "ok"}},
           "capability_skips": {"whisper-1": {"audio_input": "x"}, "new-model-x": {}}}, open(out + "/logs/probe-tested.json", "w"))
json.dump({"ghost-model": {"input": 5, "output": 6}, "some-local": {"input": 3}, "imagen-3.0": {"per_image": 0.01}, "not-a-record": [1]}, open(out + "/logs/model-pricing.json", "w"))
