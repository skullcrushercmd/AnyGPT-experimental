//! Parity tests against the TS module run under bun over three provider sets
//! (`parity-scripts/provider_sets.py` + `provider_selection_fixture.ts`). Results are
//! shuffled in both implementations, so lists are compared as sorted sets and random
//! single picks as the set of values seen over many draws.

use std::collections::BTreeSet;

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde_json::Value;

use super::*;

fn fixtures() -> Vec<Value> {
    [include_str!("fixture_a.json"), include_str!("fixture_b.json"), include_str!("fixture_c.json")]
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

fn sorted_json<T: serde::Serialize>(items: &[T]) -> Value {
    let mut v: Vec<String> = items.iter().map(|i| serde_json::to_string(i).unwrap()).collect();
    v.sort();
    Value::Array(v.into_iter().map(|s| serde_json::from_str(&s).unwrap()).collect())
}

fn draws<T: serde::Serialize>(mut f: impl FnMut(&mut StdRng) -> T) -> Value {
    let mut set = BTreeSet::new();
    for seed in 0..300u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        set.insert(serde_json::to_string(&f(&mut rng)).unwrap());
    }
    Value::Array(set.into_iter().map(Value::String).collect())
}

fn caps_of(key: &str) -> Vec<String> {
    if key.is_empty() {
        Vec::new()
    } else {
        key.split(',').map(str::to_string).collect()
    }
}

#[test]
fn selection_matches_ts_for_all_provider_sets() {
    let models: Value = serde_json::from_str(include_str!("models_fixture.json")).unwrap();
    let caps_map = build_model_caps_map(&models);
    for fx in fixtures() {
        let providers = &fx["providers"];
        for case in fx["cases"].as_array().unwrap() {
            let id = case["id"].as_str().unwrap();
            assert_eq!(serde_json::to_value(normalize_model_id_variants(id)).unwrap(), case["variants"], "variants {id}");
            for (key, expected) in case["openai"].as_object().unwrap() {
                let caps = caps_of(key);
                let got = draws(|rng| pick_openai_provider_key_from(providers, id, &caps, rng));
                assert_eq!(&got, expected, "pickOpenAI {id} [{key}]");
                let list = list_openai_provider_keys_from(providers, id, &caps, &mut rand::thread_rng());
                assert_eq!(sorted_json(&list), case["openaiList"][key], "listOpenAI {id} [{key}]");
                let images = list_image_gen_providers_from(providers, id, &caps, &mut rand::thread_rng());
                assert_eq!(sorted_json(&images), case["image"][key], "image {id} [{key}]");
            }
            let gem = list_gemini_provider_keys_from(providers, id, &mut rand::thread_rng());
            assert_eq!(sorted_json(&gem), case["gemini"], "gemini {id}");
            let emb = draws(|rng| pick_embedding_provider_key_from(providers, id, rng));
            assert_eq!(emb, case["embedding"], "embedding {id}");
            let av = inspect_video_gen_provider_availability_from(providers, id, &mut rand::thread_rng());
            assert_eq!(sorted_json(&av.providers), case["video"]["providers"], "video {id}");
            assert_eq!(Value::from(av.total_matches), case["video"]["totalMatches"], "video total {id}");
            assert_eq!(
                serde_json::to_string(&av.kind_counts).unwrap(),
                serde_json::to_string(&case["video"]["kindCounts"]).unwrap(),
                "video kinds {id}"
            );
            let caps = normalize_model_id_variants(id).iter().find_map(|v| caps_map.get(v).cloned());
            assert_eq!(serde_json::to_value(caps).unwrap(), case["caps"], "caps {id}");
        }
        assert_eq!(sorted_json(&list_any_video_providers_from(providers, &mut rand::thread_rng())), fx["anyVideo"]);
        assert_eq!(serde_json::to_value(pick_any_xai_provider_key_from(providers)).unwrap(), fx["xai"]);
        for u in fx["urls"].as_array().unwrap() {
            let url = u["u"].as_str().unwrap();
            assert_eq!(extract_origin(url), u["origin"].as_str().unwrap(), "origin {url}");
            assert_eq!(extract_api_base(url, "https://generativelanguage.googleapis.com/v1beta"), u["base"].as_str().unwrap(), "base {url}");
            assert_eq!(extract_api_base(url, "nope"), u["badFallback"].as_str().unwrap(), "badFallback {url}");
        }
    }
}

#[tokio::test]
async fn enforce_capabilities_writes_400() {
    // Uses the real cache path; seed it directly so no data files are needed.
    let models: Value = serde_json::from_str(include_str!("models_fixture.json")).unwrap();
    *MODEL_CAPS_CACHE.lock() = Some(ModelCapsCache { expires_at: i64::MAX, local: 0, map: Arc::new(build_model_caps_map(&models)) });
    let (res, captured) = Response::detached();
    assert!(enforce_model_capabilities("gpt-4o", &["text".into()], &res).await);
    assert!(enforce_model_capabilities("unknown-model", &["audio_output".into()], &res).await);
    assert!(!enforce_model_capabilities("gpt-4o", &["audio_output".into(), "text".into(), "image_output".into()], &res).await);
    assert!(res.completed());
    assert_eq!(res.get_status(), 400);
    drop(captured);
}
