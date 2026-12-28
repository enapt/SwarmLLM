use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;

use crate::api::server::AppState;
use crate::config::{ProviderEntry, ProvidersConfig};
use crate::error::ApiError;

/// Build a passthrough response from a proxied reqwest response.
///
/// Streams SSE for streaming requests, returns JSON body for non-streaming.
pub async fn build_passthrough_response(
    resp: reqwest::Response,
    stream: bool,
) -> Result<axum::response::Response, ApiError> {
    if stream {
        let byte_stream = resp.bytes_stream();
        let body = axum::body::Body::from_stream(byte_stream);
        build_sse_response(body)
    } else {
        // Surface a body-read failure as a 502 ProviderError instead of
        // unwrap_or_default()'ing into an empty 200. The caller (chat
        // completions, anthropic proxy) hands the response straight to the
        // user; an empty 200 looks like the provider returned an empty
        // object, hiding the real failure (transport drop mid-body).
        let body = resp.text().await.map_err(|e| {
            ApiError(crate::error::SwarmError::ProviderError {
                status: 502,
                body: format!("Failed to read provider response body: {e}"),
            })
        })?;
        axum::response::Response::builder()
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .map_err(|e| {
                ApiError(crate::error::SwarmError::Internal(format!(
                    "Failed to build response: {e}"
                )))
            })
    }
}

/// Build an SSE response from a body stream.
/// Shared helper used by claude_sub, claude_session, and passthrough responses.
pub fn build_sse_response(body: axum::body::Body) -> Result<axum::response::Response, ApiError> {
    axum::response::Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(body)
        .map_err(|e| {
            ApiError(crate::error::SwarmError::Internal(format!(
                "Failed to build SSE response: {e}"
            )))
        })
}

/// Extract a friendly error message from a provider error response body.
///
/// Scrubs API keys, attempts to parse JSON and extract a human-readable message
/// field (trying keys in the given priority order), then truncates.
/// Returns the provider error as an `ApiError` with the original HTTP status.
///
/// Pass an empty `key_priority` (`&[]`) for a pass-through caller that doesn't
/// know the provider's JSON error shape — the scrubbed/truncated body is
/// returned as-is. Either way the helper emits a single structured
/// `tracing::warn!` so call sites don't need to log separately.
pub(crate) fn extract_provider_error(
    raw_body: &str,
    status: reqwest::StatusCode,
    provider_label: &str,
    key_priority: &[&[&str]],
) -> ApiError {
    let scrubbed = crate::crypto::scrub_api_keys(raw_body);
    tracing::warn!(status = %status, body = %scrubbed, provider = %provider_label, "Provider returned error");
    let friendly = serde_json::from_str::<serde_json::Value>(&scrubbed)
        .ok()
        .and_then(|v| {
            for keys in key_priority {
                let mut node = Some(&v);
                for &k in *keys {
                    node = node.and_then(|n| n.get(k));
                }
                if let Some(msg) = node.and_then(|n| n.as_str()) {
                    return Some(msg.to_string());
                }
            }
            None
        })
        .unwrap_or(scrubbed);
    let friendly = super::scrub_truncate_error(&friendly);
    ApiError(crate::error::SwarmError::ProviderError {
        status: status.as_u16(),
        body: friendly,
    })
}

/// JSON key priority for OpenAI-compatible provider error responses.
pub(crate) const OPENAI_ERROR_KEYS: &[&[&str]] =
    &[&["detail"], &["error", "message"], &["message"]];
/// JSON key priority for Anthropic provider error responses.
pub(crate) const ANTHROPIC_ERROR_KEYS: &[&[&str]] =
    &[&["error", "message"], &["message"], &["detail"]];

/// Known provider base URLs (OpenAI-compatible).
pub fn provider_base_url(name: &str) -> Option<&'static str> {
    match name {
        "anthropic" => Some("https://api.anthropic.com"),
        "openai" => Some("https://api.openai.com/v1"),
        "deepseek" => Some("https://api.deepseek.com/v1"),
        "mistral" => Some("https://api.mistral.ai/v1"),
        "groq" => Some("https://api.groq.com/openai/v1"),
        "nvidia_nim" => Some("https://integrate.api.nvidia.com/v1"),
        "cerebras" => Some("https://api.cerebras.ai/v1"),
        "sambanova" => Some("https://api.sambanova.ai/v1"),
        "fireworks" => Some("https://api.fireworks.ai/inference/v1"),
        "together" => Some("https://api.together.xyz/v1"),
        "deepinfra" => Some("https://api.deepinfra.com/v1/openai"),
        "moonshot" => Some("https://api.moonshot.ai/v1"),
        _ => None,
    }
}

/// Resolved provider info for routing.
pub struct ProviderInfo {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub is_anthropic: bool,
    /// True for subprocess-based providers (e.g. claude-subscription).
    pub is_subprocess: bool,
}

/// Resolve a model name to a cloud provider.
///
/// Supports two routing modes:
/// 1. Model prefix: `claude-*` → Anthropic, `gpt-*` → OpenAI, `deepseek-*` → DeepSeek, etc.
/// 2. Explicit syntax: `provider:model` (e.g. `openai:gpt-4o`)
///
/// Private: a request asks [`cloud_route`] or [`claude_provider`], which also
/// know the providers' own lists and what the model is called there.
fn resolve_provider(model: &str, config: &ProvidersConfig) -> Option<ProviderInfo> {
    let result = resolve_provider_inner(model, config);
    tracing::debug!(
        model_id = model,
        resolved_provider = ?result.as_ref().map(|p| &p.name),
        "DIAG: provider resolution"
    );
    result
}

fn resolve_provider_inner(model: &str, config: &ProvidersConfig) -> Option<ProviderInfo> {
    // Explicit provider:model syntax
    if let Some((provider_name, _model_name)) = model.split_once(':') {
        return resolve_by_name(provider_name, config);
    }

    // Model prefix routing
    let lower = model.to_lowercase();

    // Claude subscription: route through local CLI subprocess (higher priority than API key)
    #[cfg(feature = "claude-subscription")]
    if lower.starts_with("claude-") || lower.starts_with("claude3") {
        if let Some(ref sub_config) = config.claude_subscription {
            if sub_config.enabled {
                return Some(ProviderInfo {
                    name: "claude_subscription".into(),
                    base_url: String::new(),
                    api_key: String::new(),
                    is_anthropic: true,
                    is_subprocess: true,
                });
            }
        }
    }

    if lower.starts_with("claude-") || lower.starts_with("claude3") {
        return resolve_by_name("anthropic", config);
    }
    if lower.starts_with("gpt-")
        || lower.starts_with("o1-")
        || lower.starts_with("o3-")
        || lower.starts_with("o4-")
        || lower == "o1"
        || lower == "o3"
        || lower == "o4"
        || lower == "o3-mini"
        || lower == "o4-mini"
    {
        return resolve_by_name("openai", config);
    }
    if lower.starts_with("deepseek") {
        return resolve_by_name("deepseek", config);
    }
    if lower.starts_with("mistral")
        || lower.starts_with("magistral")
        || lower.starts_with("ministral")
        || lower.starts_with("codestral")
        || lower.starts_with("pixtral")
    {
        return resolve_by_name("mistral", config);
    }
    // NVIDIA NIM models use org/model format (meta/, nvidia/, google/, microsoft/, etc.)
    if lower.starts_with("nvidia/") || lower.starts_with("nim/") {
        return resolve_by_name("nvidia_nim", config);
    }
    // Nemotron models are NVIDIA-specific
    if lower.contains("nemotron") && config.nvidia_nim.is_some() {
        return resolve_by_name("nvidia_nim", config);
    }
    // NIM uses org/model format (e.g. meta/llama-3.1-8b-instruct). If NIM is configured
    // and the model has an org/ prefix that didn't match another provider, route to NIM.
    if config.nvidia_nim.is_some() && lower.contains('/') && !lower.starts_with("accounts/")
    // fireworks uses accounts/ prefix
    {
        return resolve_by_name("nvidia_nim", config);
    }
    if lower.starts_with("llama-") && config.groq.is_some() {
        // Groq is popular for fast Llama inference
        return resolve_by_name("groq", config);
    }
    if lower.starts_with("gemma") && config.groq.is_some() {
        return resolve_by_name("groq", config);
    }
    if lower.starts_with("moonshot-") || lower.starts_with("kimi") || lower.starts_with("k2") {
        return resolve_by_name("moonshot", config);
    }
    // Fireworks uses accounts/ prefix
    if lower.starts_with("accounts/fireworks") {
        return resolve_by_name("fireworks", config);
    }

    // Custom providers only match via explicit `provider:model` syntax (handled above)

    None
}

/// Helper: build ProviderInfo from a config entry and known provider name.
/// Returns `None` if the provider name has no known base URL.
fn make_provider(name: &str, entry: &ProviderEntry, is_anthropic: bool) -> Option<ProviderInfo> {
    Some(ProviderInfo {
        name: name.into(),
        base_url: provider_base_url(name)?.into(),
        api_key: entry.api_key.clone(),
        is_anthropic,
        is_subprocess: false,
    })
}

fn resolve_by_name(name: &str, config: &ProvidersConfig) -> Option<ProviderInfo> {
    match name {
        "anthropic" => config
            .anthropic
            .as_ref()
            .and_then(|e| make_provider("anthropic", e, true)),
        "openai" => config
            .openai
            .as_ref()
            .and_then(|e| make_provider("openai", e, false)),
        "deepseek" => config
            .deepseek
            .as_ref()
            .and_then(|e| make_provider("deepseek", e, false)),
        "mistral" => config
            .mistral
            .as_ref()
            .and_then(|e| make_provider("mistral", e, false)),
        "groq" => config
            .groq
            .as_ref()
            .and_then(|e| make_provider("groq", e, false)),
        "nvidia_nim" | "nvidia" | "nim" => config
            .nvidia_nim
            .as_ref()
            .and_then(|e| make_provider("nvidia_nim", e, false)),
        "cerebras" => config
            .cerebras
            .as_ref()
            .and_then(|e| make_provider("cerebras", e, false)),
        "sambanova" => config
            .sambanova
            .as_ref()
            .and_then(|e| make_provider("sambanova", e, false)),
        "fireworks" => config
            .fireworks
            .as_ref()
            .and_then(|e| make_provider("fireworks", e, false)),
        "together" => config
            .together
            .as_ref()
            .and_then(|e| make_provider("together", e, false)),
        "deepinfra" => config
            .deepinfra
            .as_ref()
            .and_then(|e| make_provider("deepinfra", e, false)),
        "moonshot" | "kimi" => config
            .moonshot
            .as_ref()
            .and_then(|e| make_provider("moonshot", e, false)),
        _ => {
            // Check custom providers
            config
                .custom
                .iter()
                .find(|c| c.name == name)
                .map(|c| ProviderInfo {
                    name: c.name.clone(),
                    base_url: c.base_url.clone(),
                    api_key: c.api_key.clone(),
                    is_anthropic: false,
                    is_subprocess: false,
                })
        }
    }
}

/// How long a proxied provider request may go SILENT before we give up.
///
/// This was a *total* request timeout of 300s, while its reasoning was about
/// time to the first token ("reasoning models can take 60-120s before the first
/// token"). Those are different quantities, and the total is the one that
/// breaks: a streamed answer that keeps arriving normally was cut off at five
/// minutes, which a long agentic turn with extended thinking reaches easily.
///
/// An inactivity timeout is the right shape — an upstream that has stopped
/// responding is caught just as fast, while an upstream still sending tokens is
/// left alone however long the answer runs.
const PROVIDER_PROXY_READ_TIMEOUT_SECS: u64 = 300;
/// TCP connect timeout for proxied provider requests.
const PROVIDER_PROXY_CONNECT_SECS: u64 = 30;

/// DNS resolver that filters out private/internal IP addresses *at request
/// time*. Closes the TOCTOU gap in `validate_provider_url`: that helper
/// only runs once at config-update or pre-request, but the actual TCP
/// connection happens later and re-resolves the hostname. A malicious
/// authoritative DNS server can return a public IP for the validation
/// query and a private IP (e.g. cloud metadata `169.254.169.254`) for
/// the request query. Injecting this resolver into the shared client
/// makes the filter run on the same lookup that drives the connection,
/// so the request and the check can't disagree.
struct PrivateIpBlockingResolver;

impl reqwest::dns::Resolve for PrivateIpBlockingResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            // The same lookup reqwest's default makes (`crate::http::look_up`),
            // port 0 for the consumer to fill in.
            let addrs = crate::http::look_up(host)
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

            let safe: Vec<std::net::SocketAddr> = addrs
                .into_iter()
                .filter(|sa| !is_private_ip(sa.ip()))
                .collect();

            if safe.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "all resolved addresses are private/internal",
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }

            let iter: Box<dyn Iterator<Item = std::net::SocketAddr> + Send> =
                Box::new(safe.into_iter());
            Ok(iter as reqwest::dns::Addrs)
        })
    }
}

/// Lazily-initialized shared reqwest client for provider proxying.
static PROVIDER_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    // The filter behind offline mode's gate (#564): with "Local network only"
    // on, a provider's name is refused before it is looked up.
    crate::http::build_client_resolving_with(PrivateIpBlockingResolver, |b| {
        b.read_timeout(std::time::Duration::from_secs(
            PROVIDER_PROXY_READ_TIMEOUT_SECS,
        ))
        .connect_timeout(std::time::Duration::from_secs(PROVIDER_PROXY_CONNECT_SECS))
    })
});

pub(crate) fn get_provider_client() -> &'static reqwest::Client {
    &PROVIDER_CLIENT
}

/// Why a request for `model` may not go to a cloud provider, or `None` when
/// it may. A cloud provider is chosen by NAME (`resolve_provider`'s prefix
/// rules: `mistral…`, `llama-…`, `gemma…`, `deepseek…`), so a model of the
/// swarm can match one, and with that provider's key saved the swarm missing a
/// part of the model sent its prompt to the provider (#251). Refused:
/// - a model the owner keeps on this computer → `KeptOnThisComputer`;
/// - in private mode, a model of the swarm (one with a manifest here) →
///   `PrivateModeUnavailable`, naming the parts no pool device holds. A name
///   with no manifest is a cloud model, and the owner's own configuration;
/// - with "Local network only" on (#564), a model of the swarm →
///   `LocalNetworkOnlyUnavailable`, and EVERY other name →
///   `NeedsTheInternet`: a cloud provider is on the internet.
///
/// Asked under the name as asked and as resolved (`auto`, a display name).
/// The kept check also asks the name after a `provider:` prefix (the name the
/// provider is sent): the owner said this model's requests stay here. Private
/// mode does not: `deepseek:<name>` is a cloud request by its caller's own
/// choice, and private mode governs the swarm — the same prompt could be sent
/// under the provider's own model name. Where the cloud
/// is the last resort (`/v1/chat/completions`, `/v1/messages`) the caller
/// answers with the refusal; where it is tried FIRST (the Responses API) the
/// caller skips the cloud and lets the local path answer. Guard:
/// `every_cloud_path_asks_whether_the_model_is_kept_here`.
///
/// `asked` is the request's own instruction (#251 (2b)): a request whose
/// caller asked to keep it here never goes to a cloud provider, under any
/// name — a cloud-only model and an explicit `provider:` prefix included,
/// since "on this computer" is what the caller asked for.
pub async fn cloud_refused_for(
    state: &AppState,
    model: &str,
    asked: crate::types::KeepAsked,
) -> Option<crate::error::SwarmError> {
    let shared = &state.shared_state;
    if !asked.is_kept()
        && crate::pool::scope::home_scope(shared).is_none()
        && !shared.keeps_any_model_here()
    {
        return None;
    }
    let resolved = crate::api::openai::resolve_model_for_inference(state, model, asked).await;
    // `openai:<id>` names a provider explicitly, and the provider is sent the
    // name after the colon — so that name is asked too.
    cloud_refusal(shared, model, &resolved, asked)
}

/// [`cloud_refused_for`]'s answer for a name already resolved.
fn cloud_refusal(
    shared: &crate::daemon::state::SharedState,
    model: &str,
    resolved: &str,
    asked: crate::types::KeepAsked,
) -> Option<crate::error::SwarmError> {
    let home = crate::pool::scope::home_scope(shared);
    let unprefixed = model.split_once(':').map_or(model, |(_, m)| m);
    if let Some(kept) = [model, resolved, unprefixed]
        .iter()
        .find(|m| shared.kept_on_this_computer(&crate::types::ModelId(m.to_string())))
    {
        return Some(crate::error::SwarmError::KeptOnThisComputer {
            model_id: kept.to_string(),
            missing_shards: shared.parts_missing_here(&crate::types::ModelId(kept.to_string())),
        });
    }
    if asked.is_kept() {
        // A name no manifest knows is not a model of this computer at all — a
        // typo, or a cloud provider's model. Refused either way (a cloud model
        // cannot stay here), as the unknown model it is here: "download the
        // rest" would be advice about a model there is none of.
        let known = [model, resolved, unprefixed].iter().any(|m| {
            shared
                .model_registry
                .get_manifest(&crate::types::ModelId(m.to_string()))
                .is_some()
        });
        if !known {
            return Some(crate::error::SwarmError::ModelNotAvailable(
                crate::types::ModelId(resolved.to_string()),
            ));
        }
        return Some(crate::pool::scope::KeptBy::Request.refusal(
            resolved.to_string(),
            shared.parts_missing_here(&crate::types::ModelId(resolved.to_string())),
        ));
    }
    let home = home?;
    let manifest = [model, resolved].iter().find_map(|m| {
        shared
            .model_registry
            .get_manifest(&crate::types::ModelId(m.to_string()))
    });
    match (home, manifest) {
        (_, Some(manifest)) => Some(home.refusal(
            manifest.name.clone(),
            crate::pool::scope::parts_outside_scope(shared, &manifest, asked),
        )),
        // A name no manifest knows is a cloud model. Private mode governs the
        // swarm and lets the owner's own cloud choice through; "Local network
        // only" does not, since every provider is on the internet (#564).
        (crate::pool::scope::HomeScope::LocalNetwork, None) => {
            Some(crate::error::SwarmError::NeedsTheInternet {
                what: format!("{model} (a cloud provider's model)"),
            })
        }
        (crate::pool::scope::HomeScope::Private, None) => None,
    }
}

/// Where a model name goes among the providers that speak OpenAI's API, and
/// what the model is called there: the ONE answer `/v1/chat/completions`,
/// `/v1/responses`, `/v1/messages` and the provider health check route by.
/// Each had its own until 2026-12-22 (#665), so `/v1/messages` could not reach
/// a model known only from its provider's list and `/v1/responses` sent the
/// provider our `openai:` prefix.
pub(crate) struct CloudRoute {
    pub provider: ProviderInfo,
    /// The provider's own name for the model. Only a prefix that CHOSE the
    /// provider comes off: `llama3:8b` or `x/y:free` out of a provider's list
    /// is a name with a colon of its own.
    pub model: String,
}

/// [`CloudRoute`] for `model`, or `None` where no provider that speaks
/// OpenAI's API is configured for it (Claude's go to Anthropic).
pub(crate) async fn cloud_route(state: &AppState, model: &str) -> Option<CloudRoute> {
    let of_the_swarm = is_a_model_of_the_swarm(state, model).await;
    let metrics = &state.shared_state.metrics;
    let config = metrics.providers_config.read().await;
    cloud_route_in(model, of_the_swarm, &config, &metrics.provider_model_map)
}

/// Whether a computer here or in the swarm has a model of this name, whole or
/// not. `provider:model` names a provider's, whatever the model is called.
async fn is_a_model_of_the_swarm(state: &AppState, model: &str) -> bool {
    let id = crate::api::openai::resolve_model_for_inference(
        state,
        model,
        crate::types::KeepAsked::Unasked,
    )
    .await;
    state
        .shared_state
        .model_registry
        .get_manifest(&crate::types::ModelId(id))
        .is_some()
}

fn cloud_route_in(
    model: &str,
    of_the_swarm: bool,
    config: &ProvidersConfig,
    listed: &dashmap::DashMap<String, String>,
) -> Option<CloudRoute> {
    // A provider GUESSED from the name (`gemma…` is Groq's, `mistral…` is
    // Mistral's) is for a name nobody here knows. For a model of the swarm the
    // guess sent its prompt to a company the owner had not asked, which did
    // not know our name for the model either (#675); there only the caller's
    // own prefix or the provider's own list says it is that provider's.
    let by_name = (!of_the_swarm || model.contains(':'))
        .then(|| resolve_provider(model, config))
        .flatten()
        .filter(|p| !p.is_anthropic)
        .map(|p| (p, crate::api::strip_provider_prefix(model)));
    let (provider, name) = by_name.or_else(|| {
        // A provider's own model list (`list_provider_models`) names it.
        let provider = listed.get(model).map(|e| e.value().clone())?;
        let provider = resolve_by_name(&provider, config).filter(|p| !p.is_anthropic)?;
        Some((provider, model))
    })?;
    Some(CloudRoute {
        model: name.to_string(),
        provider,
    })
}

/// Who answers a Claude model asked for by `model`: Anthropic's API or the
/// owner's subscription. `None` for any other model, and with neither set up.
pub(crate) fn claude_provider(model: &str, config: &ProvidersConfig) -> Option<ProviderInfo> {
    resolve_provider(model, config).filter(|p| p.is_anthropic)
}

/// Whether `model` would be answered by a cloud provider: one is configured
/// for the name, or it is a Claude model, and no computer here or in the swarm
/// has such a model. A setting of OURS is for the models we run; a provider's
/// model is left to its provider's own (#664, #665).
pub(crate) async fn names_a_cloud_model(state: &AppState, model: &str) -> bool {
    !is_a_model_of_the_swarm(state, model).await
        && (crate::api::anthropic::names_a_claude_model(model)
            || cloud_route(state, model).await.is_some())
}

impl CloudRoute {
    /// `body` with the model named as the provider names it.
    fn named(&self, mut body: serde_json::Value) -> serde_json::Value {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("model".into(), self.model.clone().into());
        }
        body
    }

    /// OpenAI itself, not one of the providers speaking its API.
    fn is_openai(&self) -> bool {
        self.provider.name == "openai"
            || self.provider.base_url.starts_with("https://api.openai.com")
    }

    /// Does this provider's `refusal` say it has no `/responses` address
    /// ([`has_no_responses_api`])? Never OpenAI's, whose API it is: a 404 there
    /// is about an object the request named — a container, a conversation, a
    /// prompt — and read as "no such address" it sent the request to
    /// `/chat/completions` and kept every later one from `/responses` for an
    /// hour (pre-release review, 2026-12-22).
    fn has_no_responses_api(&self, refusal: &crate::error::SwarmError) -> bool {
        !self.is_openai() && has_no_responses_api(refusal)
    }

    /// A chat-completions `body` as this provider reads it: the model by its
    /// own name, and the reply budget under the field it takes. OpenAI's
    /// reasoning models refuse `max_tokens` ("Use 'max_completion_tokens'
    /// instead") and all its chat models take the newer field; the other
    /// providers read `max_tokens`. Decided by provider, never by a table of
    /// models: LiteLLM's went stale with each new one (its issue 33171).
    pub(crate) fn chat_body(&self, body: serde_json::Value) -> serde_json::Value {
        let mut body = self.named(body);
        if let Some(obj) = body.as_object_mut().filter(|_| self.is_openai()) {
            if let Some(budget) = obj.remove("max_tokens") {
                obj.insert("max_completion_tokens".into(), budget);
            }
        }
        body
    }
}

/// Proxy an OpenAI-compatible chat completion request to a cloud provider.
/// Called from openai.rs as a fallback when no local model matches.
pub async fn try_proxy_openai(
    state: &AppState,
    body: serde_json::Value,
    stream: bool,
) -> Result<Option<axum::response::Response>, ApiError> {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let Some(route) = cloud_route(state, model).await else {
        return Ok(None);
    };
    tracing::info!(
        provider = %route.provider.name,
        model = %model,
        "Proxying OpenAI-compatible request to cloud provider"
    );
    let ProviderInfo {
        base_url, api_key, ..
    } = &route.provider;
    let response =
        proxy_openai_compatible(base_url, api_key, &route.chat_body(body), stream).await?;
    Ok(Some(response))
}

/// Return `body` with any `provider:` prefix removed from its `model` field.
///
/// **Applied at Anthropic's send boundaries, not by callers** (the providers
/// that speak OpenAI's API: [`CloudRoute`]). `provider:model` selects the
/// provider locally; the provider has never heard of the prefix and rejects
/// it. Doing this in the handlers instead meant each new proxy path had to
/// remember — and the Anthropic surface did not, so `/v1/messages` shipped the
/// prefix upstream for a release after the OpenAI path was fixed. Stripping
/// here makes a forgetful caller harmless.
///
/// Clones only when a prefix is actually present, so the common path is a cheap
/// reference-preserving passthrough.
pub(crate) fn strip_prefix_in_body(
    body: &serde_json::Value,
) -> std::borrow::Cow<'_, serde_json::Value> {
    let Some(model) = body.get("model").and_then(|m| m.as_str()) else {
        return std::borrow::Cow::Borrowed(body);
    };
    let bare = crate::api::strip_provider_prefix(model);
    if bare == model {
        return std::borrow::Cow::Borrowed(body);
    }
    let mut owned = body.clone();
    if let Some(obj) = owned.as_object_mut() {
        obj.insert("model".into(), serde_json::Value::String(bare.to_string()));
    }
    std::borrow::Cow::Owned(owned)
}

/// Validate that a provider base_url uses an allowed scheme and does not target
/// private/internal IP ranges (SSRF prevention for custom providers).
pub(crate) async fn validate_provider_url(base_url: &str) -> Result<(), crate::error::SwarmError> {
    if !base_url.starts_with("https://") && !base_url.starts_with("http://") {
        return Err(crate::error::SwarmError::Validation(
            "Provider base_url must use http or https scheme".into(),
        ));
    }
    // Extract host portion: strip scheme, then take up to the next '/' or ':'
    let after_scheme = if let Some(rest) = base_url.strip_prefix("https://") {
        rest
    } else if let Some(rest) = base_url.strip_prefix("http://") {
        rest
    } else {
        return Ok(());
    };
    let host = after_scheme
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    // Strip IPv6 brackets if present
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        if is_private_ip(ip) {
            return Err(crate::error::SwarmError::Validation(
                "Provider base_url must not point to private/internal IP ranges".into(),
            ));
        }
    }
    // Resolve DNS hostnames and check resolved IP against private ranges
    // to prevent DNS-based SSRF (e.g., attacker-controlled DNS resolving to 169.254.169.254).
    // DNS resolution is blocking — run in spawn_blocking to avoid stalling the Tokio executor.
    if host.parse::<std::net::IpAddr>().is_err() && !host.is_empty() {
        let host_owned = host.to_string();
        let resolved = tokio::task::spawn_blocking(move || {
            std::net::ToSocketAddrs::to_socket_addrs(&(&*host_owned, 80u16))
                .ok()
                .and_then(|addrs| addrs.into_iter().find(|a| is_private_ip(a.ip())))
        })
        .await
        .unwrap_or(None);
        if let Some(addr) = resolved {
            return Err(crate::error::SwarmError::Validation(format!(
                "Provider base_url hostname '{}' resolves to private IP {}",
                host,
                addr.ip()
            )));
        }
    }

    // Block known cloud metadata endpoints to mitigate DNS rebinding attacks
    let blocked_hosts = [
        // GCP
        "metadata.google.internal",
        "metadata.gcp.internal",
        "instance-data",
        // Cloud metadata IP (AWS, Azure, Oracle, etc.)
        "169.254.169.254",
        // Azure IMDS
        "metadata.azure.com",
        // AWS IMDSv1/v2
        "instance-data.ec2.internal",
        // DigitalOcean
        "metadata.digitalocean.com",
        // Alibaba Cloud
        "100.100.100.200",
    ];
    let host_lower = host.to_lowercase();
    for blocked in &blocked_hosts {
        if host_lower.contains(blocked) {
            return Err(crate::error::SwarmError::Validation(
                "Provider base_url points to blocked internal hostname".into(),
            ));
        }
    }
    Ok(())
}

/// Check if an IP address is in a private or link-local range.
fn is_private_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_private() || v4.is_link_local() || v4.is_loopback(),
        std::net::IpAddr::V6(v6) => {
            // Check IPv4-mapped IPv6 addresses (::ffff:x.x.x.x) — these can bypass
            // naive V6-only checks to reach private V4 addresses.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.is_private() || v4.is_loopback() || v4.is_link_local();
            }
            // fe80::/10 link-local, fc00::/7 unique local, ::1 loopback
            let segments = v6.segments();
            v6.is_loopback() || (segments[0] & 0xffc0) == 0xfe80 || (segments[0] & 0xfe00) == 0xfc00
        }
    }
}

/// Try to proxy an OpenAI Responses request (`POST /v1/responses`) to a
/// cloud provider. Mirrors `try_proxy_openai` but targets the `/responses`
/// path on the upstream provider.
///
/// Returns:
/// - `Ok(Some(response))` when an OpenAI-compatible provider matched and
///   the request was proxied (provider's response, including non-2xx).
/// - `Err(_)` when the upstream request errored.
/// - `Ok(None)` when the caller should go on to the chat path: the model is the
///   swarm's, no provider that speaks OpenAI's API matches it, or the one that
///   does has no `/responses` ([`has_no_responses_api`]) and is asked there by
///   chat completions. Claude's models do not come here: the caller asks the
///   Anthropic bridge first.
pub async fn try_proxy_openai_responses(
    state: &AppState,
    body: serde_json::Value,
    stream: bool,
    asked: crate::types::KeepAsked,
) -> Result<Option<axum::response::Response>, ApiError> {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    // Tried BEFORE local inference, so a kept model skips the cloud rather
    // than being refused here: the local path gives the answer. So does any
    // model of the swarm, as on the other two surfaces (#675): with a Groq key
    // saved, a question for the Gemma on this computer went to Groq.
    if cloud_refused_for(state, model, asked).await.is_some()
        || is_a_model_of_the_swarm(state, model).await
    {
        return Ok(None);
    }

    let Some(route) = cloud_route(state, model).await else {
        return Ok(None);
    };

    tracing::info!(
        provider = %route.provider.name,
        model = %model,
        "Proxying /v1/responses request to cloud provider"
    );

    let ProviderInfo {
        base_url, api_key, ..
    } = &route.provider;
    let known_without = NO_RESPONSES_API
        .get(base_url)
        .is_some_and(|since| since.elapsed() < NO_RESPONSES_API_HOLDS);
    if known_without {
        return Ok(None);
    }
    match proxy_openai_responses(base_url, api_key, &route.named(body), stream).await {
        Err(ApiError(e)) if route.has_no_responses_api(&e) => {
            tracing::info!(
                provider = %route.provider.name,
                "The provider has no /responses: asking it by /chat/completions"
            );
            NO_RESPONSES_API.insert(base_url.clone(), std::time::Instant::now());
            Ok(None)
        }
        answered => answered.map(Some),
    }
}

/// The providers that said they have no `/responses`, by base URL, so a request
/// to one is not sent twice. Forgotten after [`NO_RESPONSES_API_HOLDS`]: they
/// have been adding it.
static NO_RESPONSES_API: std::sync::LazyLock<dashmap::DashMap<String, std::time::Instant>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);
const NO_RESPONSES_API_HOLDS: std::time::Duration = std::time::Duration::from_secs(3600);

/// Whether a provider's refusal of `/responses` says it has no such address,
/// so the request can be put to it by `/chat/completions` instead (#676).
/// NVIDIA answers `404 page not found` and Cerebras an empty 404 (asked
/// 2026-12-22). A 404 about a model, an earlier reply or another object named by
/// its id comes from a provider that has it, and is the caller's to read. Asked
/// through [`CloudRoute::has_no_responses_api`]. Decided by the answer, as
/// mozilla-ai/otari does, never by a table of providers: most of them added
/// the address within a year.
fn has_no_responses_api(refusal: &crate::error::SwarmError) -> bool {
    let crate::error::SwarmError::ProviderError { status, body } = refusal else {
        return false;
    };
    let about_something_it_has = || {
        let body = body.to_lowercase();
        ["model", "previous response", "resp_", "with id"]
            .iter()
            .any(|word| body.contains(word))
    };
    matches!(status, 405 | 501) || (*status == 404 && !about_something_it_has())
}

/// Low-level POST against an OpenAI-compatible provider endpoint. Handles
/// URL validation, Bearer auth, content-type, three-branch reqwest error
/// classification, non-2xx body extraction, and SSE/JSON passthrough.
/// `endpoint` is the trailing path segment appended to `base_url` (e.g.
/// `"/chat/completions"`, `"/responses"`).
async fn post_openai_compat(
    base_url: &str,
    endpoint: &str,
    api_key: &str,
    body: &serde_json::Value,
    stream: bool,
) -> Result<axum::response::Response, ApiError> {
    // SEC: Validate base_url to prevent SSRF via custom provider configuration.
    validate_provider_url(base_url).await.map_err(ApiError)?;

    let client = get_provider_client();
    let url = format!("{}{}", base_url, endpoint);

    let resp = client
        .post(&url)
        .header("Authorization", format!("Bearer {}", api_key))
        .header("Content-Type", "application/json")
        .json(body)
        .send()
        .await
        .map_err(|e| {
            tracing::warn!(error = %crate::http::why_it_failed(&e), url = %url, "Provider proxy request failed");
            let msg = if e.is_timeout() {
                "Provider request timed out. The model may be slow to respond — try again or use a different model.".to_string()
            } else if e.is_connect() {
                "Could not connect to provider API. Check your internet connection.".to_string()
            } else {
                format!("Provider request failed: {e}")
            };
            ApiError(crate::error::SwarmError::ProviderError {
                status: 504,
                body: msg,
            })
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let raw_body = resp.text().await.unwrap_or_default();
        return Err(extract_provider_error(
            &raw_body,
            status,
            "Provider",
            OPENAI_ERROR_KEYS,
        ));
    }

    let response = build_passthrough_response(resp, stream).await?;
    Ok(response.into_response())
}

/// Low-level proxy: POST `body` verbatim to `{base_url}/responses`.
/// `body` should already include the original caller's `extras` so unknown
/// fields (`reasoning.effort`, `service_tier`, `text.verbosity`, `include`,
/// `previous_response_id`, ...) round-trip without translation.
pub async fn proxy_openai_responses(
    base_url: &str,
    api_key: &str,
    body: &serde_json::Value,
    stream: bool,
) -> Result<axum::response::Response, ApiError> {
    post_openai_compat(base_url, "/responses", api_key, body, stream).await
}

/// Generic OpenAI-compatible proxy: rewrite base URL + auth header, forward as-is.
pub async fn proxy_openai_compatible(
    base_url: &str,
    api_key: &str,
    body: &serde_json::Value,
    stream: bool,
) -> Result<axum::response::Response, ApiError> {
    post_openai_compat(base_url, "/chat/completions", api_key, body, stream).await
}

/// Proxy a request to the Anthropic Messages API.
///
/// `beta_header` is the caller's `anthropic-beta` value (forwarded verbatim when
/// present) — unlocks features like advanced-tool-use, context-1m, token-
/// efficient-tools, code-execution on the upstream API.
/// `version_header` overrides the default `anthropic-version` when the caller
/// supplied one; otherwise we pin `2023-06-01` (the release the rest of our
/// type surface was built against).
pub async fn proxy_to_anthropic(
    api_key: &str,
    body: &serde_json::Value,
    stream: bool,
    beta_header: Option<&str>,
    version_header: Option<&str>,
) -> Result<axum::response::Response, ApiError> {
    // Boundary defence — see `strip_prefix_in_body`.
    let body = &*strip_prefix_in_body(body);
    let client = get_provider_client();
    let url = "https://api.anthropic.com/v1/messages";

    let mut req = client
        .post(url)
        .header("x-api-key", api_key)
        .header("anthropic-version", version_header.unwrap_or("2023-06-01"))
        .header("Content-Type", "application/json");
    if let Some(beta) = beta_header {
        req = req.header("anthropic-beta", beta);
    }
    let resp = req.json(body).send().await.map_err(|e| {
        tracing::warn!(error = %crate::http::why_it_failed(&e), "Anthropic proxy request failed");
        ApiError(crate::error::SwarmError::Network(format!(
            "Anthropic proxy failed: {e}"
        )))
    })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(extract_provider_error(
            &body,
            status,
            "Anthropic",
            ANTHROPIC_ERROR_KEYS,
        ));
    }

    {
        let response = build_passthrough_response(resp, stream).await?;
        Ok(response.into_response())
    }
}

/// GET /v1/providers — List configured providers (public, no keys exposed).
pub async fn list_providers(State(state): State<AppState>) -> Json<serde_json::Value> {
    let config = state.shared_state.metrics.providers_config.read().await;

    let mut providers = vec![
        serde_json::json!({
            "name": "anthropic",
            "configured": config.anthropic.is_some(),
        }),
        serde_json::json!({
            "name": "openai",
            "configured": config.openai.is_some(),
        }),
        serde_json::json!({
            "name": "deepseek",
            "configured": config.deepseek.is_some(),
        }),
        serde_json::json!({
            "name": "mistral",
            "configured": config.mistral.is_some(),
        }),
        serde_json::json!({
            "name": "groq",
            "configured": config.groq.is_some(),
        }),
        serde_json::json!({
            "name": "nvidia_nim",
            "configured": config.nvidia_nim.is_some(),
        }),
        serde_json::json!({
            "name": "cerebras",
            "configured": config.cerebras.is_some(),
        }),
        serde_json::json!({
            "name": "sambanova",
            "configured": config.sambanova.is_some(),
        }),
        serde_json::json!({
            "name": "fireworks",
            "configured": config.fireworks.is_some(),
        }),
        serde_json::json!({
            "name": "together",
            "configured": config.together.is_some(),
        }),
        serde_json::json!({
            "name": "deepinfra",
            "configured": config.deepinfra.is_some(),
        }),
        serde_json::json!({
            "name": "moonshot",
            "configured": config.moonshot.is_some(),
        }),
    ];

    for custom in &config.custom {
        providers.push(serde_json::json!({
            "name": custom.name,
            "configured": true,
            "custom": true,
        }));
    }

    Json(serde_json::json!({ "providers": providers }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CustomProvider, ProviderEntry, ProvidersConfig};
    use crate::types::KeepAsked;

    fn a_swarm_model(id: &str, name: &str) -> crate::types::ModelManifest {
        crate::types::ModelManifest {
            id: crate::types::ModelId(id.into()),
            name: name.into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 28,
            num_params_billions: 7.0,
            quantization: crate::types::Quantization::Q4KM,
            total_size_bytes: 4_000_000_000,
            shard_count: 1,
            shards: vec![crate::types::ShardInfo {
                index: 0,
                layer_range: (0, 28),
                size_bytes: 4_000_000_000,
                hash: [0u8; 32],
                tensors: vec![],
            }],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: crate::types::NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        }
    }

    /// **A model of the swarm is not sent to a provider its name only
    /// resembles** (#675): with a Groq key saved, `/v1/responses` sent a
    /// question for the Gemma on this computer to Groq, and the other two
    /// surfaces did while a part of it was out of reach.
    #[tokio::test]
    async fn a_model_of_the_swarm_never_goes_to_a_provider_guessed_from_its_name() {
        let app = crate::api::route_test_support::test_app();
        let metrics = &app.state.shared_state.metrics;
        metrics.providers_config.write().await.groq = Some(ProviderEntry {
            api_key: "k".into(),
            default_model: None,
        });
        let id = "gemma-2-2b-it-q4-k-m";
        let to = |route: Option<CloudRoute>| route.map(|r| (r.provider.name, r.model));
        let groq = |model: &str| Some(("groq".to_string(), model.to_string()));

        // THE CONTROL: a name nobody here knows is still guessed.
        assert_eq!(to(cloud_route(&app.state, id).await), groq(id));
        assert!(names_a_cloud_model(&app.state, id).await);

        app.state
            .shared_state
            .model_registry
            .register_manifest(a_swarm_model(id, "Gemma 2 2B It"));
        assert_eq!(to(cloud_route(&app.state, id).await), None);
        assert!(!names_a_cloud_model(&app.state, id).await);
        let ask = |model: &str| serde_json::json!({ "model": model, "input": "hi" });
        let answered = try_proxy_openai_responses(&app.state, ask(id), false, KeepAsked::Unasked);
        assert!(matches!(answered.await, Ok(None)), "answered here instead");

        // The owner's own word still decides: a prefix, or the provider's list.
        assert_eq!(
            to(cloud_route(&app.state, &format!("groq:{id}")).await),
            groq(id)
        );
        metrics
            .provider_model_map
            .insert(id.to_string(), "groq".to_string());
        assert_eq!(to(cloud_route(&app.state, id).await), groq(id));
        // Even listed, the Responses surface asks the swarm first.
        let answered = try_proxy_openai_responses(&app.state, ask(id), false, KeepAsked::Unasked);
        assert!(matches!(answered.await, Ok(None)));
    }

    /// **A model of the swarm never reaches a cloud provider while private
    /// mode is on, nor a model kept on this computer at all** (#251). A cloud
    /// provider is picked by NAME, so `deepseek-…`, `mistral…` and `gemma…`
    /// models of the swarm matched one: with that provider's key saved, a
    /// private-mode request the pool could not complete went to the provider.
    /// A cloud model (no manifest here) is the owner's own configuration and
    /// still goes.
    #[test]
    fn private_mode_and_a_kept_model_refuse_the_cloud_for_a_model_of_the_swarm() {
        use crate::error::SwarmError;
        use std::sync::atomic::Ordering::Relaxed;
        let temp = tempfile::tempdir().unwrap();
        let (shared, _, _) = crate::daemon::state::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(temp.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let swarm_model = crate::types::ModelId("deepseek-swarm-7b".into());
        shared
            .model_registry
            .register_manifest(a_swarm_model("deepseek-swarm-7b", "DeepSeek Swarm 7B"));

        // THE CONTROL: private mode off, nothing kept → the cloud may answer.
        let id = "deepseek-swarm-7b";
        assert!(cloud_refusal(&shared, id, id, KeepAsked::Unasked).is_none());

        shared.credits.private_mode.store(true, Relaxed);
        match cloud_refusal(&shared, id, id, KeepAsked::Unasked) {
            Some(SwarmError::PrivateModeUnavailable {
                model_id,
                missing_shards,
            }) => {
                assert_eq!(model_id, "DeepSeek Swarm 7B");
                assert_eq!(missing_shards, vec![0], "no pool device holds part 0");
            }
            other => panic!("a model of the swarm must stay in the pool: {other:?}"),
        }
        assert!(
            cloud_refusal(
                &shared,
                "deepseek-chat",
                "deepseek-chat",
                KeepAsked::Unasked
            )
            .is_none(),
            "a cloud model is the owner's own configuration"
        );
        let prefixed = "deepseek:deepseek-swarm-7b";
        assert!(
            cloud_refusal(&shared, prefixed, prefixed, KeepAsked::Unasked).is_none(),
            "an explicit provider prefix is a cloud request, which private mode does not govern"
        );

        // "Local network only" (#564): named first when both are on — it is
        // the narrower switch — and, alone, it refuses every cloud name too:
        // the providers are on the internet.
        shared.credits.offline_mode.store(true, Relaxed);
        assert!(matches!(
            cloud_refusal(&shared, id, id, KeepAsked::Unasked),
            Some(SwarmError::LocalNetworkOnlyUnavailable { .. })
        ));
        shared.credits.private_mode.store(false, Relaxed);
        match cloud_refusal(&shared, id, id, KeepAsked::Unasked) {
            Some(SwarmError::LocalNetworkOnlyUnavailable {
                model_id,
                missing_shards,
            }) => {
                assert_eq!(model_id, "DeepSeek Swarm 7B");
                assert_eq!(missing_shards, vec![0]);
            }
            other => panic!("a model of the swarm must stay on this network: {other:?}"),
        }
        for name in ["deepseek-chat", prefixed] {
            assert!(
                matches!(
                    cloud_refusal(&shared, name, name, KeepAsked::Unasked),
                    Some(SwarmError::NeedsTheInternet { .. })
                ),
                "{name}: a cloud provider is on the internet"
            );
        }
        shared.credits.offline_mode.store(false, Relaxed);

        // Kept on this computer: refused with private mode off too, and under
        // the provider's prefix — the owner said its requests stay here.
        shared.credits.private_mode.store(false, Relaxed);
        shared.keep_on_this_computer(&swarm_model, true).unwrap();
        for name in [id, prefixed] {
            assert!(
                matches!(
                    cloud_refusal(&shared, name, name, KeepAsked::Unasked),
                    Some(SwarmError::KeptOnThisComputer { .. })
                ),
                "{name}"
            );
        }

        // Asked by the request itself: no cloud for it under any name. A
        // cloud-only model (no manifest here) is refused as the unknown model
        // it is on this computer, never with advice to download its rest; the
        // owner's setting is named first when both apply, since dropping the
        // instruction would not help.
        let asked = KeepAsked::OnThisComputer;
        assert!(matches!(
            cloud_refusal(&shared, "deepseek-chat", "deepseek-chat", asked),
            Some(SwarmError::ModelNotAvailable(_))
        ));
        assert!(matches!(
            cloud_refusal(&shared, id, id, asked),
            Some(SwarmError::KeptOnThisComputer { .. })
        ));
        shared.keep_on_this_computer(&swarm_model, false).unwrap();
        for name in [id, prefixed] {
            assert!(
                matches!(
                    cloud_refusal(&shared, name, name, asked),
                    Some(SwarmError::RequestKeptOnThisComputer { .. })
                ),
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn private_ip_blocking_resolver_filters_loopback() {
        use reqwest::dns::Resolve;
        let resolver = PrivateIpBlockingResolver;
        // `localhost` resolves to 127.0.0.1 (and possibly ::1) — both private.
        let name: reqwest::dns::Name = "localhost".parse().unwrap();
        let result = resolver.resolve(name).await;
        assert!(
            result.is_err(),
            "resolver should reject hostnames whose every resolved IP is private/loopback"
        );
    }

    #[tokio::test]
    async fn private_ip_blocking_resolver_passes_public_dns() {
        // example.com is a stable public hostname. Its resolution always
        // returns at least one public IP (93.184.215.14 / 2606:2800:21f:cb07:6820:80da:af6b:8b2c
        // at time of writing). If DNS is unreachable in CI we tolerate the
        // failure mode (returns Err) but the resolver itself must not be
        // the thing rejecting public IPs.
        use reqwest::dns::Resolve;
        let resolver = PrivateIpBlockingResolver;
        let name: reqwest::dns::Name = "example.com".parse().unwrap();
        let result = resolver.resolve(name).await;
        if let Ok(addrs) = result {
            let v: Vec<_> = addrs.collect();
            assert!(
                !v.is_empty(),
                "public DNS should yield at least one address"
            );
            for sa in &v {
                assert!(
                    !is_private_ip(sa.ip()),
                    "resolver leaked private IP {} for example.com",
                    sa.ip()
                );
            }
        }
        // If the lookup itself fails (offline CI), we don't fail the test —
        // that's a network condition, not a resolver bug.
    }

    #[test]
    fn resolve_claude_to_anthropic() {
        let config = ProvidersConfig {
            anthropic: Some(ProviderEntry {
                api_key: "sk-ant-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("claude-opus-4-8", &config).unwrap();
        assert_eq!(p.name, "anthropic");
        assert!(p.is_anthropic);
    }

    #[test]
    fn resolve_gpt_to_openai() {
        let config = ProvidersConfig {
            openai: Some(ProviderEntry {
                api_key: "sk-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("gpt-4o", &config).unwrap();
        assert_eq!(p.name, "openai");
        assert!(!p.is_anthropic);
    }

    #[test]
    fn resolve_deepseek_prefix() {
        let config = ProvidersConfig {
            deepseek: Some(ProviderEntry {
                api_key: "sk-ds".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("deepseek-chat", &config).unwrap();
        assert_eq!(p.name, "deepseek");
        assert_eq!(p.base_url, "https://api.deepseek.com/v1");
    }

    #[test]
    fn resolve_explicit_provider_syntax() {
        let config = ProvidersConfig {
            groq: Some(ProviderEntry {
                api_key: "gsk-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("groq:llama-3.1-70b", &config).unwrap();
        assert_eq!(p.name, "groq");
        assert_eq!(p.base_url, "https://api.groq.com/openai/v1");
    }

    #[test]
    fn resolve_custom_provider() {
        let config = ProvidersConfig {
            custom: vec![CustomProvider {
                name: "mycloud".into(),
                base_url: "https://api.mycloud.example/v1".into(),
                api_key: "tok-test".into(),
                default_model: None,
            }],
            ..Default::default()
        };
        let p = resolve_provider("mycloud:meta-llama/Llama-3-70b", &config).unwrap();
        assert_eq!(p.name, "mycloud");
        assert_eq!(p.base_url, "https://api.mycloud.example/v1");
    }

    #[test]
    fn resolve_nvidia_nim_prefix() {
        let config = ProvidersConfig {
            nvidia_nim: Some(ProviderEntry {
                api_key: "nvapi-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("nvidia/llama-3.1-nemotron-70b-instruct", &config).unwrap();
        assert_eq!(p.name, "nvidia_nim");
        assert_eq!(p.base_url, "https://integrate.api.nvidia.com/v1");
    }

    #[test]
    fn resolve_nvidia_nim_explicit() {
        let config = ProvidersConfig {
            nvidia_nim: Some(ProviderEntry {
                api_key: "nvapi-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("nim:meta/llama-3.1-8b-instruct", &config).unwrap();
        assert_eq!(p.name, "nvidia_nim");
    }

    #[test]
    fn resolve_cerebras_explicit() {
        let config = ProvidersConfig {
            cerebras: Some(ProviderEntry {
                api_key: "csk-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("cerebras:llama3.1-8b", &config).unwrap();
        assert_eq!(p.name, "cerebras");
        assert_eq!(p.base_url, "https://api.cerebras.ai/v1");
    }

    #[test]
    fn resolve_together_explicit() {
        let config = ProvidersConfig {
            together: Some(ProviderEntry {
                api_key: "tok-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("together:meta-llama/Llama-3-70b", &config).unwrap();
        assert_eq!(p.name, "together");
        assert_eq!(p.base_url, "https://api.together.xyz/v1");
    }

    #[test]
    fn resolve_nemotron_to_nvidia() {
        let config = ProvidersConfig {
            nvidia_nim: Some(ProviderEntry {
                api_key: "nvapi-test".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        let p = resolve_provider("nemotron-4-340b-instruct", &config).unwrap();
        assert_eq!(p.name, "nvidia_nim");
    }

    #[test]
    fn resolve_unconfigured_returns_none() {
        let config = ProvidersConfig::default();
        assert!(resolve_provider("gpt-4o", &config).is_none());
        assert!(resolve_provider("claude-opus-4-8", &config).is_none());
    }

    #[test]
    fn provider_base_urls() {
        assert_eq!(
            provider_base_url("openai"),
            Some("https://api.openai.com/v1")
        );
        assert_eq!(
            provider_base_url("deepseek"),
            Some("https://api.deepseek.com/v1")
        );
        assert_eq!(
            provider_base_url("mistral"),
            Some("https://api.mistral.ai/v1")
        );
        assert_eq!(
            provider_base_url("groq"),
            Some("https://api.groq.com/openai/v1")
        );
        assert_eq!(
            provider_base_url("nvidia_nim"),
            Some("https://integrate.api.nvidia.com/v1")
        );
        assert_eq!(
            provider_base_url("cerebras"),
            Some("https://api.cerebras.ai/v1")
        );
        assert_eq!(
            provider_base_url("sambanova"),
            Some("https://api.sambanova.ai/v1")
        );
        assert_eq!(
            provider_base_url("fireworks"),
            Some("https://api.fireworks.ai/inference/v1")
        );
        assert_eq!(
            provider_base_url("together"),
            Some("https://api.together.xyz/v1")
        );
        assert_eq!(
            provider_base_url("deepinfra"),
            Some("https://api.deepinfra.com/v1/openai")
        );
        assert_eq!(
            provider_base_url("moonshot"),
            Some("https://api.moonshot.ai/v1")
        );
        assert_eq!(provider_base_url("unknown"), None);
    }

    #[test]
    fn resolve_kimi_k2_to_moonshot() {
        let config = ProvidersConfig {
            moonshot: Some(ProviderEntry {
                api_key: "sk-kimi".into(),
                default_model: None,
            }),
            ..Default::default()
        };
        // kimi prefix (current flagship)
        let p = resolve_provider("kimi-k3", &config).unwrap();
        assert_eq!(p.name, "moonshot");
        assert_eq!(p.base_url, "https://api.moonshot.ai/v1");

        // k2 prefix (bare shorthand)
        let p2 = resolve_provider("k2-base", &config).unwrap();
        assert_eq!(p2.name, "moonshot");

        // moonshot- prefix (legacy IDs still route)
        let p3 = resolve_provider("moonshot-v1-8k", &config).unwrap();
        assert_eq!(p3.name, "moonshot");
    }

    /// The prefix must be removed by the SEND BOUNDARY, so a handler that
    /// forgets cannot leak it. Asserted on the shared helper every boundary
    /// calls, rather than per-path — chasing this per-path is how the
    /// Anthropic surface shipped the prefix upstream for a release after the
    /// OpenAI path was fixed.
    #[test]
    fn send_boundary_strips_provider_prefix_from_body() {
        let cases = [
            ("deepseek:deepseek-v4-flash", "deepseek-v4-flash"),
            ("anthropic:claude-opus-4-8", "claude-opus-4-8"),
            ("openai:gpt-5", "gpt-5"),
        ];
        for (sent, want) in cases {
            let body = serde_json::json!({ "model": sent, "messages": [] });
            let out = strip_prefix_in_body(&body);
            assert_eq!(out["model"], want, "input {sent:?}");
        }
    }

    /// **Every surface asks one route which provider a model goes to, and what
    /// it is called there** (#665): a prefix that chose the provider comes
    /// off, a colon in a listed model's own name stays, and Claude's models
    /// are never on it.
    #[test]
    fn a_cloud_model_is_routed_and_named_as_its_provider_knows_it() {
        let key = || ProviderEntry {
            api_key: "k".into(),
            default_model: None,
        };
        let config = ProvidersConfig {
            openai: Some(key()),
            cerebras: Some(key()),
            anthropic: Some(key()),
            custom: vec![CustomProvider {
                name: "home".into(),
                base_url: "https://api.openai.com/v1".into(),
                api_key: "k".into(),
                default_model: None,
            }],
            ..Default::default()
        };
        let listed = dashmap::DashMap::new();
        for (model, provider) in [
            ("llama3.1-8b", "cerebras"),
            ("qwen3:8b", "cerebras"),
            ("claude-opus-5-6", "anthropic"),
            ("gone", "groq"),
        ] {
            listed.insert(model.to_string(), provider.to_string());
        }
        let route = |model: &str| {
            cloud_route_in(model, false, &config, &listed).map(|r| (r.provider.name, r.model))
        };
        let to = |provider: &str, model: &str| Some((provider.to_string(), model.to_string()));
        assert_eq!(route("gpt-5"), to("openai", "gpt-5"));
        assert_eq!(route("openai:gpt-5"), to("openai", "gpt-5"));
        assert_eq!(route("llama3.1-8b"), to("cerebras", "llama3.1-8b"));
        assert_eq!(route("qwen3:8b"), to("cerebras", "qwen3:8b"));
        for nowhere in [
            "claude-opus-5-6",
            "anthropic:claude-opus-5-6",
            "gone",
            "tinyllama",
        ] {
            assert_eq!(route(nowhere), None, "{nowhere}");
        }

        // OpenAI has `/responses` whatever its 404 says, named or set up by
        // address; the same answer from another sends the request to the older API.
        let gone = crate::error::SwarmError::ProviderError {
            status: 404,
            body: "Not Found".into(),
        };
        let lacks_it = |model: &str| {
            cloud_route_in(model, false, &config, &listed)
                .unwrap()
                .has_no_responses_api(&gone)
        };
        assert!(!lacks_it("openai:gpt-5"));
        assert!(!lacks_it("home:m"));
        assert!(lacks_it("cerebras:m"), "control");

        // The budget under the field the provider takes, whoever set it up.
        let sent = serde_json::json!({ "model": "x:m", "max_tokens": 7, "messages": [] });
        let body = |model: &str| {
            cloud_route_in(model, false, &config, &listed)
                .unwrap()
                .chat_body(sent.clone())
        };
        for openai in ["openai:m", "home:m"] {
            let body = body(openai);
            assert_eq!(body["model"], "m");
            assert_eq!(body["max_completion_tokens"], 7, "{openai}");
            assert!(body.get("max_tokens").is_none(), "{openai}");
        }
        assert_eq!(body("cerebras:m")["max_tokens"], 7);
        assert!(body("cerebras:m").get("max_completion_tokens").is_none());
        // A budget nobody named is not made up.
        let unset = cloud_route_in("gpt-5", false, &config, &listed)
            .unwrap()
            .chat_body(serde_json::json!({ "model": "gpt-5" }));
        assert_eq!(unset, serde_json::json!({ "model": "gpt-5" }));
    }

    /// Which refusals of `/responses` mean "no such address" (#676), in the
    /// words providers answered with on 2026-12-22.
    #[test]
    fn a_provider_without_the_responses_api_is_told_from_one_that_refuses() {
        let refusal = |status: u16, body: &str| {
            has_no_responses_api(&crate::error::SwarmError::ProviderError {
                status,
                body: body.into(),
            })
        };
        for body in [
            "404 page not found",
            "",
            "Not Found",
            "no Route matched with those values",
        ] {
            assert!(refusal(404, body), "{body:?}");
        }
        assert!(refusal(405, "Method Not Allowed"));
        assert!(refusal(501, "The model server does not implement this"));
        for body in [
            "The model `m` does not exist or you do not have access to it.",
            "Previous response with id 'resp_1' not found.",
            "Item with id 'rs_1' not found. Items are not persisted when `store` is false.",
            "Container with id 'cntr_1' not found.",
        ] {
            assert!(!refusal(404, body), "{body:?}");
        }
        assert!(!refusal(401, "Wrong API Key"));
        assert!(!refusal(400, "Not Found"));
        assert!(!has_no_responses_api(
            &crate::error::SwarmError::NoModelLoaded
        ));
    }

    /// A bare name is passed through untouched and without cloning.
    #[test]
    fn send_boundary_leaves_bare_model_names_alone() {
        let body = serde_json::json!({ "model": "gpt-5", "messages": [] });
        let out = strip_prefix_in_body(&body);
        assert!(
            matches!(out, std::borrow::Cow::Borrowed(_)),
            "should not clone"
        );
        assert_eq!(out["model"], "gpt-5");
    }

    /// A body with no model field must not panic or invent one.
    #[test]
    fn send_boundary_tolerates_a_missing_model_field() {
        let body = serde_json::json!({ "messages": [] });
        let out = strip_prefix_in_body(&body);
        assert!(out.get("model").is_none());
    }
}
