use crate::api::server::JsonBody;
use axum::extract::State;
use axum::Json;
use serde::Deserialize;

use crate::api::server::AppState;
use crate::error::ApiError;

/// The Claude models the pickers offer, through an Anthropic key or a Claude
/// subscription: `(id, name, context in tokens)`. Opus 5.5 stays beside 5.6,
/// which an account under zero data retention cannot use.
/// `convert::resolve_model`'s aliases name models from this list.
pub(crate) const CLAUDE_MODELS: [(&str, &str, u64); 6] = [
    ("claude-opus-5-6", "Claude Opus 5.6", 1_000_000),
    ("claude-sonnet-5-6", "Claude Sonnet 5.6", 1_000_000),
    ("claude-haiku-5-5", "Claude Haiku 5.5", 1_000_000),
    ("claude-fable-5-2", "Claude Fable 5.2", 1_000_000),
    ("claude-opus-5-5", "Claude Opus 5.5", 1_000_000),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5", 1_000_000),
];

/// Timeout for fetching model lists from provider APIs.
const PROVIDER_LIST_TIMEOUT_SECS: u64 = 5;
/// Total timeout for model availability probes (includes inference).
const PROVIDER_PROBE_TIMEOUT_SECS: u64 = 10;
/// Connect timeout for model availability probes.
const PROVIDER_PROBE_CONNECT_SECS: u64 = 5;
/// Total timeout for lightweight model health checks.
const PROVIDER_HEALTH_TIMEOUT_SECS: u64 = 5;
/// Connect timeout for lightweight model health checks.
const PROVIDER_HEALTH_CONNECT_SECS: u64 = 3;

static LIST_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::client_with_timeout(std::time::Duration::from_secs(PROVIDER_LIST_TIMEOUT_SECS))
});

static PROBE_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::build_client(|b| {
        b.timeout(std::time::Duration::from_secs(PROVIDER_PROBE_TIMEOUT_SECS))
            .connect_timeout(std::time::Duration::from_secs(PROVIDER_PROBE_CONNECT_SECS))
    })
});

static HEALTH_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    crate::http::build_client(|b| {
        b.timeout(std::time::Duration::from_secs(PROVIDER_HEALTH_TIMEOUT_SECS))
            .connect_timeout(std::time::Duration::from_secs(PROVIDER_HEALTH_CONNECT_SECS))
    })
});

// ── Cloud Provider Management ──

/// GET /api/admin/providers — List configured provider status (no keys exposed).
pub async fn get_providers(State(state): State<AppState>) -> Json<serde_json::Value> {
    let config = state.shared_state.metrics.providers_config.read().await;

    // R137: use the canonical ProvidersConfig::keyed_entries() iteration
    // instead of re-listing all 12 providers (R72 deferral closure).
    let entries = config.keyed_entries();
    #[allow(unused_mut)]
    let mut providers: Vec<serde_json::Value> = entries
        .iter()
        .map(|(name, entry)| {
            let source = if entry.is_some() && config.env_sourced.contains(*name) {
                "env"
            } else if entry.is_some() {
                "config"
            } else {
                "none"
            };
            serde_json::json!({
                "name": name,
                "configured": entry.is_some(),
                "source": source,
                "auth_type": "api_key",
            })
        })
        .collect();

    // Claude subscription: emit as a unified provider entry so the frontend renders
    // it in the same cloud-providers list as API-key providers (differentiated by
    // auth_type == "subscription").
    #[cfg(feature = "claude-subscription")]
    if let Some(ref sub_config) = config.claude_subscription {
        providers.push(serde_json::json!({
            "name": "claude_subscription",
            "configured": sub_config.enabled,
            "source": if sub_config.enabled { "subscription" } else { "none" },
            "auth_type": "subscription",
            "enabled": sub_config.enabled,
            "binary": sub_config.binary(),
        }));
    }

    let key_source = match config.key_source {
        crate::config::ProviderKeySource::Auto => "auto",
        crate::config::ProviderKeySource::Env => "env",
        crate::config::ProviderKeySource::Dashboard => "dashboard",
    };

    #[allow(unused_mut)]
    let mut result = serde_json::json!({ "providers": providers, "key_source": key_source });

    // Claude subscription status (feature-gated)
    #[cfg(feature = "claude-subscription")]
    {
        if let Some(ref sub_config) = config.claude_subscription {
            result["claude_subscription"] = serde_json::json!({
                "enabled": sub_config.enabled,
                "binary": sub_config.binary(),
            });
        }
    }

    Json(result)
}

#[derive(Debug, Deserialize)]
pub struct ProvidersUpdate {
    #[serde(default)]
    pub anthropic_key: Option<String>,
    #[serde(default)]
    pub openai_key: Option<String>,
    #[serde(default)]
    pub deepseek_key: Option<String>,
    #[serde(default)]
    pub mistral_key: Option<String>,
    #[serde(default)]
    pub groq_key: Option<String>,
    #[serde(default)]
    pub nvidia_nim_key: Option<String>,
    #[serde(default)]
    pub cerebras_key: Option<String>,
    #[serde(default)]
    pub sambanova_key: Option<String>,
    #[serde(default)]
    pub fireworks_key: Option<String>,
    #[serde(default)]
    pub together_key: Option<String>,
    #[serde(default)]
    pub deepinfra_key: Option<String>,
    #[serde(default)]
    pub moonshot_key: Option<String>,
    /// Key source mode: "auto", "env", or "dashboard".
    #[serde(default)]
    pub key_source: Option<String>,
    /// Claude subscription: enable/disable (feature-gated).
    #[serde(default)]
    pub claude_subscription_enabled: Option<bool>,
}

impl ProvidersUpdate {
    /// R137 (R72 deferral closure): canonical iteration over the 12
    /// keyed-provider `Option<String>` fields. Order matches
    /// `ProvidersConfig::keyed_entries`. Adding a new provider only
    /// requires editing this and the corresponding ProvidersConfig.
    fn keyed_entries(&self) -> [(&'static str, &Option<String>); 12] {
        [
            ("anthropic", &self.anthropic_key),
            ("openai", &self.openai_key),
            ("deepseek", &self.deepseek_key),
            ("mistral", &self.mistral_key),
            ("groq", &self.groq_key),
            ("nvidia_nim", &self.nvidia_nim_key),
            ("cerebras", &self.cerebras_key),
            ("sambanova", &self.sambanova_key),
            ("fireworks", &self.fireworks_key),
            ("together", &self.together_key),
            ("deepinfra", &self.deepinfra_key),
            ("moonshot", &self.moonshot_key),
        ]
    }
}

/// PUT /api/admin/providers — Update provider API keys. Empty string = remove key.
pub async fn update_providers(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<ProvidersUpdate>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Reject a request that would change nothing, rather than reporting success.
    //
    // The key fields are named `<provider>_key` (`mistral_key`, not `mistral`),
    // and unknown fields deserialize away silently — so a wrong field name meant
    // every key was `None`, nothing was written, and the response still said
    // `status: "ok"`. A tester reasonably read that as persisted and was then
    // puzzled when a follow-up GET showed `configured: false` (external report
    // 2026-07-26). Naming the expected shape is the difference between a
    // dead end and a one-line fix on the caller's side.
    let nothing_to_do = body.keyed_entries().iter().all(|(_, k)| k.is_none())
        && body.key_source.is_none()
        && cfg!(not(feature = "claude-subscription"));
    #[cfg(feature = "claude-subscription")]
    let nothing_to_do = nothing_to_do && body.claude_subscription_enabled.is_none();
    if nothing_to_do {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "no recognised fields in request — API keys use `<provider>_key` \
             (e.g. `mistral_key`, `openai_key`), optionally with `key_source` \
             set to auto/env/dashboard"
                .into(),
        )));
    }

    // Validate all keys before applying any changes
    let all_keys = body.keyed_entries();
    for (name, key) in &all_keys {
        if let Some(k) = key {
            if let Err(e) = crate::crypto::validate_api_key(k) {
                return Err(ApiError(crate::error::SwarmError::Validation(format!(
                    "Invalid API key for {name}: {e}"
                ))));
            }
        }
    }

    // Build updated config on a clone — only hold the read lock briefly to snapshot,
    // then release before encryption + DB write to avoid blocking inference readers.
    let mut new_config = state
        .shared_state
        .metrics
        .providers_config
        .read()
        .await
        .clone();

    fn update_entry(entry: &mut Option<crate::config::ProviderEntry>, key: Option<String>) {
        if let Some(k) = key {
            if k.is_empty() {
                *entry = None;
            } else {
                *entry = Some(crate::config::ProviderEntry {
                    api_key: k,
                    default_model: entry.as_ref().and_then(|e| e.default_model.clone()),
                });
            }
        }
    }

    update_entry(&mut new_config.anthropic, body.anthropic_key);
    update_entry(&mut new_config.openai, body.openai_key);
    update_entry(&mut new_config.deepseek, body.deepseek_key);
    update_entry(&mut new_config.mistral, body.mistral_key);
    update_entry(&mut new_config.groq, body.groq_key);
    update_entry(&mut new_config.nvidia_nim, body.nvidia_nim_key);
    update_entry(&mut new_config.cerebras, body.cerebras_key);
    update_entry(&mut new_config.sambanova, body.sambanova_key);
    update_entry(&mut new_config.fireworks, body.fireworks_key);
    update_entry(&mut new_config.together, body.together_key);
    update_entry(&mut new_config.deepinfra, body.deepinfra_key);
    update_entry(&mut new_config.moonshot, body.moonshot_key);

    // Update claude subscription toggle (feature-gated)
    #[cfg(feature = "claude-subscription")]
    if let Some(enabled) = body.claude_subscription_enabled {
        let sub = new_config
            .claude_subscription
            .get_or_insert_with(Default::default);
        sub.enabled = enabled;
        tracing::info!(
            enabled,
            "Claude subscription provider toggled via admin API"
        );
        let msg = if enabled {
            "Claude Code subscription provider enabled"
        } else {
            "Claude Code subscription provider disabled"
        };
        state.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "provider",
                "claude_subscription",
                msg.to_string(),
            )
            .with_toast(if enabled { "info" } else { "warning" }, 3000),
        );
    }

    // Update key source mode if provided
    if let Some(ref ks) = body.key_source {
        new_config.key_source = match ks.as_str() {
            "auto" => crate::config::ProviderKeySource::Auto,
            "env" => crate::config::ProviderKeySource::Env,
            "dashboard" => crate::config::ProviderKeySource::Dashboard,
            _ => {
                return Err(ApiError(crate::error::SwarmError::Validation(format!(
                    "invalid key_source '{ks}': must be 'auto', 'env', or 'dashboard'"
                ))));
            }
        };
        // Re-apply env vars with the new mode
        new_config.fill_from_env();
    }

    // Encrypt and persist BEFORE committing to in-memory state.
    // No write lock held during encryption + DB write — avoids blocking inference readers.
    let signing_key_bytes = state.shared_state.identity.signing_key_bytes();
    match crate::crypto::encrypt_config(&new_config, &signing_key_bytes) {
        Ok(encrypted) => {
            if let Err(e) = state
                .shared_state
                .db
                .put_json("providers", "config", &encrypted)
            {
                tracing::error!(error = %e, "Provider keys encrypted but NOT persisted to DB — will revert on restart");
                return Err(ApiError(crate::error::SwarmError::Database(
                    "Failed to persist provider configuration".into(),
                )));
            }
        }
        Err(e) => {
            tracing::error!(error = %e, "Failed to encrypt provider keys for storage — keys NOT saved");
            return Err(ApiError(crate::error::SwarmError::Encryption(
                "Failed to encrypt provider configuration".into(),
            )));
        }
    }

    // Build response before moving new_config into the write guard.
    // R137: derive the per-provider is_some map from keyed_entries() so
    // adding a new provider only requires editing the canonical list
    // in src/config/providers.rs (R72 deferral closure).
    let mut response = serde_json::Map::with_capacity(13);
    response.insert("status".into(), "ok".into());
    for (name, entry) in new_config.keyed_entries() {
        response.insert((*name).into(), entry.is_some().into());
    }
    let response = serde_json::Value::Object(response);

    // Persist succeeded — briefly acquire write lock to commit to in-memory state
    *state.shared_state.metrics.providers_config.write().await = new_config;

    tracing::info!(target: "swarmllm::api::admin_providers", "Cloud provider configuration updated");

    // Invalidate provider models cache so next fetch picks up new keys
    {
        let mut cache = state
            .shared_state
            .metrics
            .provider_models_cache
            .write()
            .await;
        cache.0.clear();
    }

    // Notify WebSocket clients so model list and mode indicator refresh immediately
    state
        .shared_state
        .signal_dashboard(crate::daemon::state::DashboardSignal::ModelsChanged);

    Ok(Json(response))
}

/// GET /api/admin/provider-models — Fetch available models from configured providers.
///
/// Returns cached results instantly if available (< 30s old), and refreshes
/// in the background. On first call (empty cache), blocks until fetch completes.
/// This prevents slow/flaky provider APIs from making the dashboard feel broken.
pub async fn list_provider_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    const CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

    // Check cache — return immediately if fresh
    {
        let cache = state
            .shared_state
            .metrics
            .provider_models_cache
            .read()
            .await;
        let (ref cached_models, ref ts) = *cache;
        if !cached_models.is_empty() {
            if ts.elapsed() < CACHE_TTL {
                return Json(serde_json::json!({ "models": cached_models }));
            }
            // Stale but non-empty: return stale data and refresh in background
            let stale = cached_models.clone();
            let bg_state = state.clone();
            tokio::spawn(async move {
                let models = fetch_provider_models_inner(&bg_state.shared_state).await;
                if !models.is_empty() {
                    let mut cache = bg_state
                        .shared_state
                        .metrics
                        .provider_models_cache
                        .write()
                        .await;
                    *cache = (models, std::time::Instant::now());
                }
            });
            return Json(serde_json::json!({ "models": stale }));
        }
    }

    // Empty cache (first call) — block and fetch
    let models = fetch_provider_models_inner(&state.shared_state).await;
    {
        let mut cache = state
            .shared_state
            .metrics
            .provider_models_cache
            .write()
            .await;
        *cache = (models.clone(), std::time::Instant::now());
    }
    Json(serde_json::json!({ "models": models }))
}

/// Inner function that actually fetches models from all configured providers.
/// Ask every configured provider for its catalogue.
///
/// Takes `SharedState` rather than `AppState` so the periodic refresh in
/// `daemon::background` can call it — the routing map this fills used to be
/// written only by the admin handler, which meant a node whose dashboard was
/// never opened routed only the cloud models resolvable from their id prefix.
pub(crate) async fn fetch_provider_models_inner(
    shared: &std::sync::Arc<crate::daemon::state::SharedState>,
) -> Vec<serde_json::Value> {
    // "Local network only" (#564): every provider is on the internet, so none
    // is asked (`http::OfflineGated` would refuse each lookup). The routing map
    // keeps what it had for when the switch is off, and a cloud request is
    // refused in words before it is sent (`providers::cloud_refused_for`).
    if crate::pool::scope::home_scope(shared) == Some(crate::pool::scope::HomeScope::LocalNetwork) {
        return Vec::new();
    }
    let config = shared.metrics.providers_config.read().await;
    let mut models = Vec::new();

    // Collect (provider_name, base_url, api_key, needs_prefix) for all configured providers
    let mut fetch_tasks: Vec<(&str, String, String, bool)> = Vec::new();

    // Collect configured OpenAI-compatible providers for parallel /models fetch.
    // needs_prefix: if true, model IDs are prefixed with "provider:" for routing.
    let candidates: &[(&str, Option<&crate::config::ProviderEntry>, bool)] = &[
        ("openai", config.openai.as_ref(), false),
        ("deepseek", config.deepseek.as_ref(), false),
        ("mistral", config.mistral.as_ref(), false),
        ("groq", config.groq.as_ref(), false),
        ("nvidia_nim", config.nvidia_nim.as_ref(), false),
        ("cerebras", config.cerebras.as_ref(), true),
        ("sambanova", config.sambanova.as_ref(), true),
        ("fireworks", config.fireworks.as_ref(), false),
        ("together", config.together.as_ref(), true),
        ("deepinfra", config.deepinfra.as_ref(), true),
        ("moonshot", config.moonshot.as_ref(), true),
    ];

    for &(name, ref entry, needs_prefix) in candidates {
        if let Some(e) = entry {
            if let Some(base) = crate::api::providers::provider_base_url(name) {
                fetch_tasks.push((name, base.to_string(), e.api_key.clone(), needs_prefix));
            }
        }
    }

    // Anthropic has no /models endpoint — use static list
    if config.anthropic.is_some() {
        for (id, name, _) in CLAUDE_MODELS {
            models.push(serde_json::json!({
                "id": id, "name": name, "provider": "anthropic"
            }));
        }
    }

    // Moonshot/Kimi static fallback — common models that may not appear in /models
    if config.moonshot.is_some() {
        for (id, name) in [
            ("moonshot:kimi-k3", "Kimi K3"),
            ("moonshot:kimi-k2.7-code", "Kimi K2.7 Code"),
            ("moonshot:kimi-k2.6", "Kimi K2.6"),
            ("moonshot:kimi-k2.5", "Kimi K2.5"),
        ] {
            // Only add if not already present from /models fetch
            if !models
                .iter()
                .any(|m| m.get("id").and_then(|v| v.as_str()) == Some(id))
            {
                models.push(serde_json::json!({
                    "id": id, "name": name, "provider": "moonshot"
                }));
            }
        }
    }

    // Collect custom provider models before dropping config
    for custom in &config.custom {
        if let Some(ref model) = custom.default_model {
            models.push(serde_json::json!({
                "id": format!("{}:{}", custom.name, model),
                "name": model,
                "provider": custom.name,
            }));
        }
    }

    // Claude subscription: add Claude models when enabled (uses CLI, not API key)
    #[cfg(feature = "claude-subscription")]
    if let Some(ref sub_config) = config.claude_subscription {
        if sub_config.enabled {
            let provider_label = "claude_subscription";
            // Context in TOKENS, a number like every provider's: the pickers
            // format it (`U.contextLength`), and a "1M" string read as no
            // context at all there.
            for (id, name, ctx) in CLAUDE_MODELS {
                // Don't duplicate if already present from Anthropic API key
                if !models
                    .iter()
                    .any(|m| m.get("id").and_then(|v| v.as_str()) == Some(id))
                {
                    models.push(serde_json::json!({
                        "id": id,
                        "name": name,
                        "provider": provider_label,
                        "meta": {
                            "context_length": ctx,
                            "source": "subscription",
                        },
                    }));
                }
            }
        }
    }

    drop(config);

    // Fetch models from all OpenAI-compatible providers in parallel
    let client = LIST_CLIENT.clone();

    let fetches =
        fetch_tasks
            .into_iter()
            .map(|(provider_name, base_url, api_key, needs_prefix)| {
                let client = client.clone();
                async move {
                    let url = format!("{}/models", base_url);
                    let resp = client
                        .get(&url)
                        .header("Authorization", format!("Bearer {}", api_key))
                        .send()
                        .await;

                    match resp {
                        Ok(r) if r.status().is_success() => {
                            if let Ok(body) = r.json::<serde_json::Value>().await {
                                // OpenAI /models returns { "data": [ { "id": "...", ... }, ... ] }
                                if let Some(data) = body.get("data").and_then(|d| d.as_array()) {
                                    let mut result = Vec::new();
                                    for m in data {
                                        if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                                            let display = id.rsplit('/').next().unwrap_or(id);
                                            let routed_id = if needs_prefix {
                                                format!("{}:{}", provider_name, id)
                                            } else {
                                                id.to_string()
                                            };
                                            // Pass through extra metadata from the provider.
                                            // Skip standard fields we already handle (id, object, owned_by).
                                            let mut meta = serde_json::Map::new();
                                            if let Some(obj) = m.as_object() {
                                                for (k, v) in obj {
                                                    match k.as_str() {
                                                        "id" | "object" => {}
                                                        _ => {
                                                            meta.insert(k.clone(), v.clone());
                                                        }
                                                    }
                                                }
                                            }
                                            let mut entry = serde_json::json!({
                                                "id": routed_id,
                                                "name": display,
                                                "provider": provider_name,
                                            });
                                            if !meta.is_empty() {
                                                entry["meta"] = serde_json::Value::Object(meta);
                                            }
                                            result.push(entry);
                                        }
                                    }
                                    return (provider_name, Some(result));
                                }
                            }
                            // Reached the provider but could not read a catalog
                            // out of the answer. Unknown, not empty.
                            (provider_name, None)
                        }
                        _ => {
                            tracing::debug!(
                                provider = provider_name,
                                "Failed to fetch /models, no fallback"
                            );
                            (provider_name, None)
                        }
                    }
                }
            });

    let results = futures::future::join_all(fetches).await;

    merge_provider_catalog(
        &shared.metrics.provider_model_map,
        results.iter().map(|(p, m)| (*p, m.as_deref())),
    );

    for (_provider, provider_models) in results {
        models.extend(provider_models.unwrap_or_default());
    }

    models
}

/// GET /api/admin/provider-health — Lightweight health probe for configured providers.
///
/// Sends a tiny chat completion request (max_tokens=1) to one model per provider
/// to measure latency and confirm availability. Returns per-provider status.
///
/// **Cached, because every uncached call spends real money.** Each call probes
/// EVERY configured provider, and those probes are billable requests against the
/// user's own API keys. The dashboard polls this on a 30s timer per open tab and
/// again on every WebSocket reconnect, and the rate limiter's budget is per-IP —
/// so several tabs share one budget and collectively drive far more probing than
/// any of them intends.
///
/// Measured on a live node before this cache existed: ~30 requests/min arriving
/// against a 20/min limit, i.e. ~60 outbound paid probes/min across three
/// configured providers, continuously — **with OpenAI already answering
/// `rate_limited`**, which is the provider telling us the volume is excessive.
/// The 429s that produced 2002 log warnings in one run were the visible symptom;
/// the cost was the real problem.
///
/// One probe round per TTL now serves every tab. The TTL matches the dashboard's
/// own default poll interval, so the badge is exactly as fresh as the UI expects
/// while the outbound volume no longer scales with the number of open tabs.
pub async fn provider_health(State(state): State<AppState>) -> Json<serde_json::Value> {
    const HEALTH_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

    {
        let cache = state
            .shared_state
            .metrics
            .provider_health_cache
            .read()
            .await;
        let (ref cached, ref ts) = *cache;
        if !cached.is_empty() && ts.elapsed() < HEALTH_CACHE_TTL {
            return Json(serde_json::json!({ "providers": cached }));
        }
    }

    let results = probe_provider_health(&state).await;
    {
        let mut cache = state
            .shared_state
            .metrics
            .provider_health_cache
            .write()
            .await;
        *cache = (results.clone(), std::time::Instant::now());
    }
    Json(serde_json::json!({ "providers": results }))
}

/// Probe every configured provider once. The billable part; call it through
/// [`provider_health`] so the cache applies.
async fn probe_provider_health(state: &AppState) -> Vec<serde_json::Value> {
    let config = state.shared_state.metrics.providers_config.read().await;

    // Build (provider_name, base_url, api_key, test_model) tuples
    let mut probes: Vec<(&str, String, String, String)> = Vec::new();

    let candidates: &[(&str, Option<&crate::config::ProviderEntry>, &str)] = &[
        ("openai", config.openai.as_ref(), "gpt-4o-mini"),
        ("anthropic", config.anthropic.as_ref(), "claude-haiku-5-5"),
        ("deepseek", config.deepseek.as_ref(), "deepseek-v4-flash"),
        ("mistral", config.mistral.as_ref(), "mistral-small-latest"),
        ("groq", config.groq.as_ref(), "llama-3.1-8b-instant"),
        (
            "nvidia_nim",
            config.nvidia_nim.as_ref(),
            "meta/llama-3.1-8b-instruct",
        ),
        // Cerebras retired its Llama/Qwen ids; `llama-3.3-70b` no longer
        // resolves and returned a bare 404 on a first request with a valid key.
        // Keep in step with `frontend/js/providers.js`'s PROVIDER_TEST_MODELS —
        // the two disagreed, and both were wrong.
        ("cerebras", config.cerebras.as_ref(), "gpt-oss-120b"),
        (
            "sambanova",
            config.sambanova.as_ref(),
            "Meta-Llama-3.1-8B-Instruct",
        ),
        (
            "fireworks",
            config.fireworks.as_ref(),
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
        ),
        (
            "together",
            config.together.as_ref(),
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        ),
        (
            "deepinfra",
            config.deepinfra.as_ref(),
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        ),
        ("moonshot", config.moonshot.as_ref(), "kimi-k2.5"),
    ];

    for &(name, ref entry, test_model) in candidates {
        if let Some(e) = entry {
            if let Some(base) = crate::api::providers::provider_base_url(name) {
                probes.push((
                    name,
                    base.to_string(),
                    e.api_key.clone(),
                    test_model.to_string(),
                ));
            }
        }
    }

    drop(config);

    // "Local network only" (#564): every provider is on the internet. Each is
    // shown unreachable, with why, and none is asked — a probe is a paid
    // request, and a custom `base_url` written with an address would meet no
    // resolver.
    if crate::pool::scope::home_scope(&state.shared_state)
        == Some(crate::pool::scope::HomeScope::LocalNetwork)
    {
        return probes
            .into_iter()
            .map(|(name, ..)| {
                serde_json::json!({
                    "provider": name,
                    "status": "unreachable",
                    "latency_ms": 0,
                    "detail": "Local network only is on",
                })
            })
            .collect();
    }

    let client = PROBE_CLIENT.clone();

    let probes_futures = probes
        .into_iter()
        .map(|(name, base_url, api_key, test_model)| {
            let client = client.clone();
            async move {
                let url = if name == "anthropic" {
                    format!("{}/messages", base_url)
                } else {
                    format!("{}/chat/completions", base_url)
                };

                let body = if name == "anthropic" {
                    serde_json::json!({
                        "model": test_model,
                        "max_tokens": 1,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                } else {
                    serde_json::json!({
                        "model": test_model,
                        "max_tokens": 1,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": false
                    })
                };

                let start = std::time::Instant::now();
                let result = if name == "anthropic" {
                    client
                        .post(&url)
                        .header("x-api-key", &api_key)
                        .header("anthropic-version", "2023-06-01")
                        .header("content-type", "application/json")
                        .json(&body)
                        .send()
                        .await
                } else {
                    client
                        .post(&url)
                        .header("authorization", format!("Bearer {}", api_key))
                        .header("content-type", "application/json")
                        .json(&body)
                        .send()
                        .await
                };
                let latency_ms = start.elapsed().as_millis() as u64;

                match result {
                    Ok(resp) => {
                        let status_code = resp.status().as_u16();
                        let (status, detail) = if resp.status().is_success() {
                            ("up".to_string(), String::new())
                        } else if status_code == 401 || status_code == 403 {
                            ("auth_error".to_string(), "Invalid API key".to_string())
                        } else if status_code == 429 {
                            ("rate_limited".to_string(), "Rate limited".to_string())
                        } else if status_code == 503 || status_code == 502 {
                            ("overloaded".to_string(), "Service overloaded".to_string())
                        } else {
                            let body_text = resp.text().await.unwrap_or_default();
                            // SEC: Scrub potential API keys from upstream error responses
                            let scrubbed = crate::crypto::scrub_api_keys(&body_text);
                            let short = crate::api::prefix_within_bytes(&scrubbed, 100).to_string();
                            (format!("error_{}", status_code), short)
                        };
                        serde_json::json!({
                            "provider": name,
                            "status": status,
                            "latency_ms": latency_ms,
                            "detail": detail,
                        })
                    }
                    Err(e) => {
                        let status = if e.is_timeout() {
                            "timeout"
                        } else if e.is_connect() {
                            "unreachable"
                        } else {
                            "error"
                        };
                        // Don't leak internal error details — use only the categorized status
                        let detail = match status {
                            "timeout" => "Connection timed out".to_string(),
                            "unreachable" => "Could not connect to provider".to_string(),
                            _ => "Provider health check failed".to_string(),
                        };
                        serde_json::json!({
                            "provider": name,
                            "status": status,
                            "latency_ms": latency_ms,
                            "detail": detail,
                        })
                    }
                }
            }
        });

    futures::future::join_all(probes_futures).await
}

/// POST /api/admin/provider-model-status — Probe availability of specific cloud models.
///
/// Accepts `{ "models": ["model-id-1", "model-id-2", ...] }`.
/// Asks each model's provider `GET /models/{id}` with a 5 s timeout — no
/// tokens generated. Returns per-model status (up / rate_limited / not_found /
/// auth_error / unavailable / timeout / error) and latency.
/// Capped at 20 models per request to prevent abuse.
#[derive(Deserialize)]
pub struct ModelStatusRequest {
    models: Vec<String>,
}

pub async fn provider_model_status(
    State(state): State<AppState>,
    JsonBody(body): JsonBody<ModelStatusRequest>,
) -> Json<serde_json::Value> {
    let config = state.shared_state.metrics.providers_config.read().await;
    let models: Vec<String> = body.models.into_iter().take(20).collect();

    // Resolve provider for each model
    let mut probes: Vec<(String, String, String)> = Vec::new(); // (model_id, base_url, api_key)
    for model_id in &models {
        if let Some(p) = crate::api::providers::resolve_provider(model_id, &config) {
            if !p.is_anthropic {
                probes.push((model_id.clone(), p.base_url.clone(), p.api_key.clone()));
            }
        } else if let Some(entry) = state
            .shared_state
            .metrics
            .provider_model_map
            .get(model_id.as_str())
        {
            let pname = entry.value().clone();
            if let Some(p) = crate::api::providers::resolve_by_name(&pname, &config) {
                if !p.is_anthropic {
                    probes.push((model_id.clone(), p.base_url.clone(), p.api_key.clone()));
                }
            }
        }
    }
    drop(config);

    let client = HEALTH_CLIENT.clone();

    let futures = probes.into_iter().map(|(model_id, base_url, api_key)| {
        let client = client.clone();
        async move {
            // SEC: Validate provider URL to prevent SSRF via custom providers
            if let Err(e) = super::providers::validate_provider_url(&base_url).await {
                return serde_json::json!({
                    "model": model_id,
                    "status": "error",
                    "error": format!("SSRF blocked: {e}"),
                });
            }
            // SEC: Reject path-injection attempts in the user-supplied model_id
            // before interpolating it into the outbound URL. Real model IDs are
            // alphanumeric + a few separators (e.g. `gpt-4`, `claude-sonnet-4-5`,
            // `ft:gpt-3.5-turbo:org:suffix:id`). Anything outside that set is
            // either a typo or an attempt to alter the request path on a custom
            // provider — reject rather than smuggle.
            let id_ok = !model_id.is_empty()
                && model_id.len() <= 256
                && !model_id.contains("..")
                && model_id.chars().all(|c| {
                    c.is_ascii_alphanumeric()
                        || c == '-'
                        || c == '_'
                        || c == '.'
                        || c == ':'
                        || c == '@'
                });
            if !id_ok {
                return serde_json::json!({
                    "model": model_id,
                    "status": "error",
                    "error": "invalid model_id (rejected by character allowlist)",
                });
            }
            // Probe via GET /models/{id} — O(1) cost, no rate-limit hit, works for
            // all model types (DALL-E, Whisper, embeddings too). Measures real network
            // latency to the provider's API.
            let url = format!("{}/models/{}", base_url, model_id);
            let start = std::time::Instant::now();
            let result = client
                .get(&url)
                .header("authorization", format!("Bearer {}", api_key))
                .send()
                .await;
            let latency_ms = start.elapsed().as_millis() as u64;

            match result {
                Ok(resp) => {
                    let code = resp.status().as_u16();
                    let status = if resp.status().is_success() {
                        "up"
                    } else if code == 429 {
                        "rate_limited"
                    } else if code == 404 {
                        "not_found"
                    } else if code == 401 || code == 403 {
                        "auth_error"
                    } else if code == 503 || code == 502 {
                        "unavailable"
                    } else {
                        "error"
                    };
                    serde_json::json!({
                        "model": model_id,
                        "status": status,
                        "latency_ms": latency_ms,
                    })
                }
                Err(e) => {
                    let status = if e.is_timeout() { "timeout" } else { "error" };
                    serde_json::json!({
                        "model": model_id,
                        "status": status,
                        "latency_ms": latency_ms,
                    })
                }
            }
        }
    });

    let results = futures::future::join_all(futures).await;
    Json(serde_json::json!({ "models": results }))
}

// ========================================================================
// Update / Version Endpoints
// ========================================================================

/// GET /api/admin/version — Current and latest version info.
pub async fn version_info(State(state): State<AppState>) -> Json<serde_json::Value> {
    let update_state = state.shared_state.events.update_state.read().await;
    let current_version = env!("CARGO_PKG_VERSION");

    let (latest_version, update_available, changelog) =
        if let Some(ref info) = update_state.update_available {
            (
                Some(info.latest_version.clone()),
                true,
                Some(info.changelog.clone()),
            )
        } else {
            (None, false, None)
        };

    // Report what the node ACTUALLY does, which is `effective_mode()`, not the
    // legacy `auto_update` field this used to read.
    //
    // Those two disagree by design: a legacy `auto_update` of `disabled` is
    // resolved to `Notify`, deliberately, because `disabled` was the shipped
    // default rather than a decision and suppressing the check entirely left
    // nodes on old builds with nothing ever saying so. Since it IS the default,
    // almost every node reported its updates as "disabled" while checking on
    // schedule and populating `last_checked` — observed live on 2026-08-10.
    // Anyone reading this endpoint to answer "will this node tell me about a
    // release?" got exactly the wrong answer, which is the confusion the
    // `effective_mode` migration existed to end.
    //
    // Read through `cfg()` so a mode changed from the Settings panel is
    // reflected without a restart; `state.config` is the boot snapshot.
    let cfg = state.shared_state.cfg();
    let mode = cfg.updates.effective_mode().as_str();

    Json(serde_json::json!({
        "current_version": current_version,
        "latest_version": latest_version,
        "update_available": update_available,
        // Named `mode` to match the `[updates] mode` setting it reports. The
        // previous name was `channel`, which suggested stable-vs-prerelease —
        // that is `include_prereleases`, a different setting entirely.
        "mode": mode,
        "last_checked": update_state.last_checked,
        "last_error": update_state.last_error,
        // Set when a newer version is installed on disk than the one running —
        // i.e. the restart into it did not happen. `null` when they agree.
        "restart_required": update_state.restart_required,
        "changelog": changelog,
        // Where the project lives, so the dashboard header does not hardcode
        // URLs the manifest already owns, and a fork's dashboard points at the
        // fork. `github_stars` is null until an update check has succeeded.
        "repo_url": env!("CARGO_PKG_REPOSITORY"),
        "discord_url": crate::update::DISCORD_INVITE_URL,
        "github_stars": update_state.github_stars,
    }))
}

/// Query for [`check_update`]. A string, not a `bool`, for the reason
/// `DiagnosticsQuery::full` gives: `?download=1` must not be a bare-text 400.
#[derive(serde::Deserialize)]
pub struct CheckUpdateQuery {
    /// The person asked for the update to be downloaded (the dashboard's
    /// Download & Apply), so a `notify` node downloads it too.
    #[serde(default)]
    download: Option<String>,
}

/// POST /api/admin/update/check — Trigger an immediate update check.
/// Loopback-only — auto-downloads the binary as a side effect, so a remote
/// API-key holder shouldn't be able to drive disk writes / binary swaps.
pub async fn check_update(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<AppState>,
    axum::extract::Query(query): axum::extract::Query<CheckUpdateQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !origin.is_this_machine() {
        return Err(ApiError(crate::error::SwarmError::LocalOnly(
            "Checking for updates".into(),
        )));
    }
    // "Local network only" (#564): said as the switch, before GitHub is asked —
    // `http::OfflineGated` would refuse the lookup as "error sending request".
    if crate::pool::scope::home_scope(&state.shared_state)
        == Some(crate::pool::scope::HomeScope::LocalNetwork)
    {
        return Err(ApiError(crate::error::SwarmError::NeedsTheInternet {
            what: "Checking for updates".into(),
        }));
    }
    let config = state.shared_state.config.updates.clone();
    let update_state = state.shared_state.events.update_state.clone();
    let dash_tx = state.shared_state.events.dashboard_tx.clone();

    let checker = crate::update::UpdateChecker::new(
        config,
        crate::update::SWARMLLM_GITHUB_REPO.to_string(),
        update_state.clone(),
        dash_tx,
    );

    match checker.check_for_update().await {
        Ok(Some(info)) => {
            let mut info = info;
            // The SAME gate the background loop uses, via the shared helper —
            // this used to be a second, hand-written rule reading the legacy
            // `auto_update` field, so a user who set `mode = "download"` got
            // downloads from the background loop and a refusal from this
            // endpoint. Whether an update is staged must not depend on which
            // of the two noticed it.
            //
            // Prerelease filtering is deliberately NOT repeated here: it belongs
            // at the check, where `include_prereleases` already applies it. Doing
            // it again at the download decision applied a second, different rule
            // to the same question.
            let asked = if crate::api::admin::query_flag_is_on(query.download.as_deref()) {
                crate::update::DownloadAsked::ByThePerson
            } else {
                crate::update::DownloadAsked::No
            };
            let should_download = crate::update::should_stage_download(
                state.shared_state.cfg().updates.effective_mode(),
                &info,
                asked,
            );
            if should_download {
                if let Ok(tmp_path) = checker.download_update(&info).await {
                    // Only flag downloaded=true when the staging path is the
                    // preferred (same-filesystem) location. The temp_dir fallback
                    // path will EXDEV at apply_update time; flagging it would let
                    // the dashboard show a misleading "ready to apply" banner.
                    info.downloaded = tmp_path == checker.preferred_tmp_path();
                }
            }
            let mut us = update_state.write().await;
            us.update_available = Some(info.clone());
            us.last_checked = Some(chrono::Utc::now().to_rfc3339());
            us.last_error = None;
            // Notify WebSocket
            state.shared_state.signal_dashboard(
                crate::daemon::state::DashboardSignal::UpdateAvailable(Box::new(info.clone())),
            );
            Ok(Json(serde_json::json!({
                "status": "update_available",
                "info": info,
            })))
        }
        Ok(None) => {
            let mut us = update_state.write().await;
            us.last_checked = Some(chrono::Utc::now().to_rfc3339());
            us.last_error = None;
            Ok(Json(serde_json::json!({
                "status": "up_to_date",
                "current_version": env!("CARGO_PKG_VERSION"),
            })))
        }
        Err(e) => {
            let mut us = update_state.write().await;
            us.last_checked = Some(chrono::Utc::now().to_rfc3339());
            us.last_error = Some(e.to_string());
            Err(ApiError(e))
        }
    }
}

/// POST /api/admin/update/apply — Apply a downloaded update (restart required).
/// Loopback-only — replaces the running binary, must not be remote-triggerable.
pub async fn apply_update(
    origin: crate::api::origin::RequestOrigin,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !origin.is_this_machine() {
        return Err(ApiError(crate::error::SwarmError::LocalOnly(
            "Applying an update".into(),
        )));
    }
    let update_state = state.shared_state.events.update_state.read().await;
    let info = match &update_state.update_available {
        Some(info) if info.downloaded => info.clone(),
        Some(_) => {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "Update not yet downloaded — call POST /api/admin/update/check first".into(),
            )));
        }
        None => {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "No update available".into(),
            )));
        }
    };
    drop(update_state);

    let config = state.shared_state.config.updates.clone();
    let (tx, _) = tokio::sync::broadcast::channel(1);
    let checker = crate::update::UpdateChecker::new(
        config,
        crate::update::SWARMLLM_GITHUB_REPO.to_string(),
        state.shared_state.events.update_state.clone(),
        tx,
    );

    crate::current_exe_path().map_err(|e| {
        ApiError(crate::error::SwarmError::ServiceUnavailable(format!(
            "Cannot determine binary path: {e}"
        )))
    })?;
    // The checker's own answers, never re-derived from `current_exe`: inside
    // an AppImage the file replaced and restarted is the image (#538).
    let binary_path = checker.install_file().to_path_buf();
    let tmp_path = checker.preferred_tmp_path();

    if !tmp_path.exists() {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "Downloaded update file not found — re-run update check first".to_string(),
        )));
    }

    // SEC: apply_update re-checks version at apply time so a stored stale
    // UpdateInfo can't be replayed for a downgrade, AND re-hashes the
    // staged file to close the TOCTOU between download and apply (the
    // staging file sits on disk for an unbounded interval between
    // dashboard "check" and "apply" clicks).
    checker.apply_update(&tmp_path, &info).map_err(ApiError)?;

    // Restart into it, rather than leaving the node running the old image while
    // reporting success. Replacing the file changes nothing about a process
    // that has already started: the daemon goes on serving the previous version
    // and reporting the previous version, which is exactly what a tester hit on
    // 2026-07-28 after the button told them "Apply & Restart".
    //
    // Spawned so this request can return first — the caller gets its 200 and
    // the dashboard can say what is happening before the node goes away. The
    // drain inside means the restart waits for in-flight work, so this may sit
    // for minutes on a busy node; that is the point.
    let shared = state.shared_state.clone();
    let version = info.latest_version.clone();
    tokio::spawn(async move {
        // No new work for other computers from here to the restart (#444).
        let drained = crate::update_restart::drain(&shared).await;
        tracing::info!(drained_cleanly = drained.went_idle(), version = %version, "Restarting into applied update");
        // A node asked to stop while this drained stops (`restart_into` says so).
        if let crate::update_restart::NotRestarted::Failed(err) =
            crate::update_restart::restart_into(&shared, &binary_path, &drained).await
        {
            tracing::error!(
                error = %err,
                "Update applied but restarting into it failed — restart this node manually"
            );
        }
    });

    Ok(Json(serde_json::json!({
        "status": "applied",
        "version": info.latest_version,
        "message": "Update applied. Restarting once in-flight work finishes.",
    })))
}

/// Fold a round of provider `/models` answers into the routing map.
///
/// Replaces the entries of every provider that ANSWERED and leaves alone the
/// ones that did not — `None` means the fetch failed, `Some(vec![])` means the
/// provider really has no models.
///
/// This used to be a `.clear()` of the whole map followed by a repopulate. The
/// intent was right — a model dropped from a provider's catalog must stop being
/// routed — but the order was not. A fetch that timed out looked exactly like a
/// provider with no models, so one slow provider erased its own routing entries
/// and a bad minute erased every provider's. Nothing rebuilds this map on a
/// timer (the admin handler is its only writer), so an erased catalog stays
/// erased until someone opens the page again, and in the meantime every cloud
/// model that cannot be resolved from its id prefix answers 404 in about a
/// millisecond — from us, without the provider ever being asked.
///
/// Reported from the field on 2026-09-11: `cloud_models_available` read 0 for
/// days, and models the dashboard was still listing 404'd instantly. The
/// dashboard's own cache already keeps its previous answer when a refresh comes
/// back empty; the routing map, which matters more, did not.
pub(crate) fn merge_provider_catalog<'a>(
    map: &dashmap::DashMap<String, String>,
    results: impl IntoIterator<Item = (&'a str, Option<&'a [serde_json::Value]>)>,
) {
    for (provider, provider_models) in results {
        let Some(provider_models) = provider_models else {
            tracing::debug!(
                provider,
                "provider did not answer /models — keeping its previous catalog entries"
            );
            continue;
        };
        map.retain(|_, owner| owner != provider);
        for m in provider_models {
            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                map.insert(id.to_string(), provider.to_string());
            }
        }
    }
}

#[cfg(test)]
mod provider_catalog_tests {
    use super::merge_provider_catalog;
    use dashmap::DashMap;

    fn model(id: &str) -> serde_json::Value {
        serde_json::json!({ "id": id })
    }

    fn catalog(pairs: &[(&str, &str)]) -> DashMap<String, String> {
        let map = DashMap::new();
        for (id, provider) in pairs {
            map.insert((*id).to_string(), (*provider).to_string());
        }
        map
    }

    /// The reported failure. One provider fails to answer and the rest of the
    /// catalog must survive — under the old global clear, a bad minute left the
    /// map empty and every cloud model 404'd locally until someone reopened the
    /// admin page.
    #[test]
    fn a_provider_that_does_not_answer_keeps_its_previous_models() {
        let map = catalog(&[
            ("mistralai/mistral-large", "nvidia_nim"),
            ("gpt-4o", "openai"),
        ]);
        merge_provider_catalog(
            &map,
            [
                ("nvidia_nim", None),
                ("openai", Some(&[model("gpt-4o")][..])),
            ],
        );
        assert_eq!(
            map.get("mistralai/mistral-large")
                .map(|e| e.value().clone()),
            Some("nvidia_nim".to_string()),
            "a provider that did not answer must not lose its catalog"
        );
        assert_eq!(map.len(), 2);
    }

    /// ...and every provider failing at once must not wipe the map, which is
    /// the state the reporter's node sat in for days.
    #[test]
    fn a_round_where_nothing_answers_changes_nothing() {
        let map = catalog(&[
            ("mistralai/mistral-large", "nvidia_nim"),
            ("gpt-4o", "openai"),
        ]);
        merge_provider_catalog(&map, [("nvidia_nim", None), ("openai", None)]);
        assert_eq!(map.len(), 2, "an all-failed round must be a no-op");
    }

    /// The behaviour the clear existed for is kept: a model a provider no
    /// longer lists stops being routed to it.
    #[test]
    fn a_model_dropped_from_a_catalog_stops_being_routed() {
        let map = catalog(&[("old-model", "openai"), ("gpt-4o", "openai")]);
        merge_provider_catalog(&map, [("openai", Some(&[model("gpt-4o")][..]))]);
        assert!(map.get("old-model").is_none(), "a dropped model must go");
        assert!(map.get("gpt-4o").is_some());
    }

    /// A provider that genuinely lists nothing is not the same as one that did
    /// not answer, and it does clear its own entries.
    #[test]
    fn a_provider_with_no_models_clears_only_its_own() {
        let map = catalog(&[("a", "openai"), ("b", "groq")]);
        merge_provider_catalog(&map, [("openai", Some(&[][..]))]);
        assert!(map.get("a").is_none());
        assert_eq!(
            map.get("b").map(|e| e.value().clone()),
            Some("groq".to_string())
        );
    }
}
