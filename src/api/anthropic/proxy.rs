use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::types::MessagesRequest;

/// A `/v1/messages` body: read into our types for a model that runs here, and
/// kept as the caller sent it for one that runs at Anthropic.
///
/// **What goes to Anthropic is the caller's own JSON, never a copy rebuilt from
/// our types.** The rebuilt copy lost whatever a type did not model: a thinking
/// block's `signature` (so a second turn with tools was refused by every model
/// that always thinks), a text block's `cache_control`; and it added a
/// `temperature` nobody sent, which current models refuse even at its default.
/// Anthropic's rule for thinking blocks is "pass them back unchanged"
/// (platform.claude.com, Claude Opus 5.6 migration guide, 2026-12-22).
pub struct AsSent {
    pub(super) raw: Value,
    pub(super) req: MessagesRequest,
}

impl<'de> Deserialize<'de> for AsSent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Value::deserialize(deserializer)?;
        // The second read is out of sight of axum's own path tracking, so it
        // says itself which field was wrong.
        let req = serde_path_to_error::deserialize(&raw).map_err(serde::de::Error::custom)?;
        Ok(Self { raw, req })
    }
}

/// The body to send upstream: as sent, under the name Anthropic knows the model
/// by (`route_model`), without our own `swarmllm` options — and without an
/// option set to `null`, which says what leaving it out says. Clients that write
/// every option they know (`"system": null`) were served by the releases that
/// rebuilt the body, and Anthropic's reference has `system`, `tools`,
/// `tool_choice`, `thinking` and `stop_sequences` as optional, not nullable
/// (2026-12-22). Top level only: inside `diagnostics` a `null` has a meaning.
pub(super) fn body_for_anthropic(mut raw: Value, upstream_model: &str) -> Value {
    if let Some(body) = raw.as_object_mut() {
        body.insert("model".into(), Value::String(upstream_model.to_string()));
        // `shift_remove` keeps the order of the rest; `remove` would not.
        body.shift_remove("swarmllm");
        body.retain(|_, value| !value.is_null());
    }
    raw
}
