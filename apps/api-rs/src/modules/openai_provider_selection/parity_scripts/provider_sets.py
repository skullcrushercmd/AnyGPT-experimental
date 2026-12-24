import json, sys
common_models = {"gpt-image-1": {}, "gpt-4o": {}, "text-embedding-3-small": {}, "sora-2": {}, "tts-1": {}}
set_a = [
 {"id": "openai-1", "apiKey": "k-openai-1", "models": common_models},
 {"id": "openai-2", "apiKey": "k-openai-2", "lastError": "Incorrect API key provided: sk-xx", "models": common_models},
 {"id": "openai-3", "apiKey": "k-openai-3", "lastStatus": 429, "models": {"gpt-4o": {"capability_skips": {"tool_calling": "no"}}, "tts-1": {}, "gpt-image-1": {"capability_skips": {"image_input": "skip", "image_output": ""}}}},
 {"id": "openai-4", "apiKey": "k-openai-4", "disabled": True, "models": common_models},
 {"id": "openai-openrouter-1", "apiKey": "k-oor", "lastError": "Payment Required (402)", "provider_url": "https://openrouter.ai/api/v1", "models": common_models},
 {"id": "openai-5", "apiKey": "k-openai-5", "provider_url": "not a url", "last_error": "You can find your API key at https://platform.openai.com/account/api-keys.", "models": {"gpt-4o": {}}},
 {"id": "openai-6", "apiKey": "k-openai-6", "provider_url": "https://proxy.example.com:8443/v1/", "lastErrorCode": "ECONNRESET", "models": {"gpt-4o": {"capability_skips": {"image_input": "x"}}, "tts-1": {}}},
 {"id": "xai-1", "apiKey": "k-xai-1", "provider_url": "https://api.x.ai/v1/", "models": {"grok-imagine-video": {}, "grok-2-image": {}}},
 {"id": "xai-2", "apiKey": "k-xai-2", "lastError": "Request timed out after 30000ms", "models": {"grok-imagine-video": {}}},
 {"id": "gemini-1", "apiKey": "k-gem-1", "provider_url": "https://generativelanguage.googleapis.com/v1beta/", "models": {"veo-3.0-generate-preview": {}, "imagen-4.0": {}, "gemini-2.5-flash-preview-tts": {}, "text-embedding-004": {}}},
 {"id": "gemini-2", "apiKey": "k-gem-2", "lastErrorCode": "API_KEY_INVALID", "models": {"veo-3.0-generate-preview": {}, "imagen-4.0": {}, "gemini-2.5-flash-preview-tts": {}, "text-embedding-004": {}}},
 {"id": "gemini-3", "apiKey": "k-gem-3", "lastStatus": 400, "lastError": "API key expired. Please renew the API key.", "models": {"gemini-2.5-flash-preview-tts": {}}},
 {"id": "google-x", "apiKey": "k-google-x", "disabled": True, "provider_url": "https://example.com", "models": {"imagen-4.0": {}}},
 {"id": "imagen-direct", "apiKey": "k-imagen", "models": {"imagen-4.0": {"capability_skips": {"image_output": "blocked"}}}},
 {"id": "openrouter-gemini", "apiKey": "k-or-gem", "lastError": "insufficient credits", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "openrouter-gemini-2", "apiKey": "k-or-gem-2", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "deepseek", "apiKey": "k-ds", "provider": "gemini-compatible", "models": {"gpt-4o": {}, "veo-3.0-generate-preview": {}}},
 {"id": "openai-nokey", "models": {"gpt-4o": {}}},
 {"id": "xai-3", "apiKey": "k-xai-3", "disabled": False, "models": {}},
]
set_b = [
 {"id": "openrouter-gemini", "apiKey": "k-or-gem", "lastError": "insufficient credits", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "openrouter-gemini-2", "apiKey": "k-or-gem-2", "lastStatus": 503, "models": {"veo-3.0-generate-preview": {}}},
 {"id": "openrouter-gemini-3", "apiKey": "k-or-gem-3", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "gemini-bad", "apiKey": "k-gb", "lastError": "Gemini listModels failed", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "other", "apiKey": "k-other", "type": "gemini", "models": {"veo-3.0-generate-preview": {}}},
]
set_c = [
 {"id": "openrouter-gemini", "apiKey": "k-or-gem", "lastError": "insufficient credits", "models": {"veo-3.0-generate-preview": {}}},
 {"id": "openrouter-gemini-2", "apiKey": "k-or-gem-2", "lastStatus": 503, "models": {"veo-3.0-generate-preview": {}}},
 {"id": "openai-only", "apiKey": "k-oo", "lastStatus": 429, "models": {"sora-2": {}}},
]
models = {"object": "list", "data": [
 {"id": "gpt-4o", "capabilities": ["text", "image_input", "tool_calling"]},
 {"id": "gpt-image-1", "capabilities": ["text"]},
 {"id": "sora-2", "capabilities": []},
 {"id": "tts-1"},
 {"id": "openai/gpt-4.1", "capabilities": ["text"]},
 {"id": "gpt-4.1", "capabilities": ["text", "audio_input"]},
]}
for name, data in [("a", set_a), ("b", set_b), ("c", set_c)]:
    json.dump(data, open(f"/tmp/psel/providers_{name}.json", "w"))
json.dump(models, open("/tmp/psel/models.json", "w"))
