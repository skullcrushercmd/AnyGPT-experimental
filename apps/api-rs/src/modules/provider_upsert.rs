//! Port of `apps/api/modules/providerUpsert.ts`.
//!
//! Fixes: none.

use serde_json::Value;

use crate::providers::interfaces::Provider;

/// `'added' | 'updated'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsertAction {
    Added,
    Updated,
}

impl UpsertAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            UpsertAction::Added => "added",
            UpsertAction::Updated => "updated",
        }
    }
}

/// `upsertProviderById(providers, provider, { onUpdate })`: replaces the entry with the
/// same id (or the result of `on_update(existing, incoming)`) or appends it. The vector
/// is changed in place, like the TS array.
pub fn upsert_provider_by_id(
    providers: &mut Vec<Provider>,
    provider: Provider,
    on_update: Option<&dyn Fn(&Provider, &Provider) -> Provider>,
) -> UpsertAction {
    if let Some(idx) = providers.iter().position(|entry| entry.id == provider.id) {
        let next = match on_update {
            Some(f) => f(&providers[idx], &provider),
            None => provider,
        };
        providers[idx] = next;
        return UpsertAction::Updated;
    }
    providers.push(provider);
    UpsertAction::Added
}

/// Same as [`upsert_provider_by_id`] for providers held as loose JSON values.
pub fn upsert_provider_value_by_id(
    providers: &mut Vec<Value>,
    provider: Value,
    on_update: Option<&dyn Fn(&Value, &Value) -> Value>,
) -> UpsertAction {
    let id = provider.get("id").cloned();
    if let Some(idx) = providers
        .iter()
        .position(|entry| entry.get("id").cloned() == id)
    {
        let next = match on_update {
            Some(f) => f(&providers[idx], &provider),
            None => provider,
        };
        providers[idx] = next;
        return UpsertAction::Updated;
    }
    providers.push(provider);
    UpsertAction::Added
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn p(id: &str, url: &str) -> Provider {
        Provider {
            id: id.into(),
            provider_url: url.into(),
            ..Default::default()
        }
    }

    #[test]
    fn upsert() {
        let mut list = vec![p("a", "u1")];
        assert_eq!(
            upsert_provider_by_id(&mut list, p("b", "u2"), None),
            UpsertAction::Added
        );
        assert_eq!(
            upsert_provider_by_id(&mut list, p("a", "u3"), None),
            UpsertAction::Updated
        );
        assert_eq!(list[0].provider_url, "u3");
        let merge = |existing: &Provider, incoming: &Provider| Provider {
            provider_url: format!("{}+{}", existing.provider_url, incoming.provider_url),
            ..incoming.clone()
        };
        assert_eq!(
            upsert_provider_by_id(&mut list, p("b", "x"), Some(&merge)),
            UpsertAction::Updated
        );
        assert_eq!(list[1].provider_url, "u2+x");
        assert_eq!(list.len(), 2);

        let mut values = vec![json!({"id":"a"})];
        assert_eq!(
            upsert_provider_value_by_id(&mut values, json!({"id":"a","x":1}), None).as_str(),
            "updated"
        );
        assert_eq!(values, vec![json!({"id":"a","x":1})]);
    }
}
