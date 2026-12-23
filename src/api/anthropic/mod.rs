use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::IntoResponse;
use axum::Json;

use crate::api::providers;
use crate::api::server::AppState;
use crate::error::ApiError;

mod convert;
mod handlers;
mod proxy;
mod sse;
mod types;

// Re-export public wire-format types so they remain part of the crate's
// external surface (mirrors the pre-split `pub enum` visibility).
pub use types::{AnthropicUsage, MessagesResponse, ResponseContentBlock};

use crate::inference::chat_template;
#[cfg(test)]
use convert::to_internal_messages;
use convert::{is_connectivity_probe, resolve_model, to_sampling_params};
#[cfg(test)]
use sse::{serialize_anthropic_event, AnthropicSseEvent};
use types::{AnthropicContent, ContentBlock, MessagesRequest};

/// Hard cap on `max_tokens`. Matches the local sampling-params clamp ceiling
/// (`build_sampling_params` clamps to DEFAULT_MAX_TOKENS=32768). Anything
/// larger is a clean 400 for a model run here instead of a silent clamp; a
/// cloud model's own limit is its provider's to state (`budget_held_here`).
const MAX_TOKENS_HARD_CAP: u32 = 32768;

/// Largest error body this layer will buffer before giving up and passing the
/// response through untouched. Error envelopes are a few hundred bytes; the cap
/// only exists so a pathological body cannot be held in memory.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// The one route whose failures wear Anthropic's envelope. Kept next to the
/// layer so the guard and the router cannot disagree about which path that is.
const ANTHROPIC_MESSAGES_PATH: &str = "/v1/messages";

/// Rewrite a failure on `/v1/messages` into the envelope Anthropic clients
/// actually parse.
///
/// Our canonical envelope is OpenAI-shaped — `{"error": {...}}` with an
/// OpenAI-flavoured `type` — because that is the older surface and
/// [`crate::error::classify_error`] is its single source of truth. Anthropic's
/// is different in two ways that matter to a client:
///
/// ```text
/// {"type": "error", "error": {"type": "not_found_error", "message": "..."}}
/// ```
///
/// The top-level `"type": "error"` is the discriminator SDKs branch on, and the
/// inner `type` must come from Anthropic's own set — `invalid_request_error`,
/// `authentication_error`, `permission_error`, `not_found_error`,
/// `request_too_large`, `rate_limit_error`, `overloaded_error`, `api_error`.
///
/// [`sse::anthropic_error_type`] already did this translation, but **only on the
/// streaming path** (gotcha #302). Measured against the live node 2026-08-18: a
/// prompt-privacy refusal came back as `{"error": {"type":
/// "prompt_privacy_error", ...}}` with no top-level `type` — a made-up type in
/// the wrong envelope, which is the exact failure that gotcha warns about, on
/// the sibling path. This is the codebase's recurring "one invariant, N paths"
/// shape, so the translation now lives where the response leaves the route
/// rather than in any handler.
///
/// **A layer rather than a handler-side error type, deliberately.** Most
/// failures on this route never reach the handler: `JsonBody`'s rejection for a
/// missing `max_tokens` comes from the extractor, and an unauthenticated or
/// rate-limited request is refused before either. A wrapper error type could not
/// reach any of them.
///
/// **It is therefore layered OUTSIDE auth and rate limiting**, not on the route.
/// Layered on the route it sat inside both, so the single most likely failure a
/// new user meets — a wrong API key — still came back in the OpenAI envelope.
/// Anthropic reports authentication failures in its ordinary error shape, so
/// that is the shape they must arrive in. Note this differs from MCP, whose
/// authorization spec puts auth failures at the transport level (HTTP status
/// plus `WWW-Authenticate`) and says nothing about the body — which is why
/// `/mcp` is deliberately not given the same treatment.
///
/// Because it now sees every request, it checks the path FIRST and returns
/// anything else untouched before reading a byte.
///
/// Success responses are returned untouched and are never buffered — the
/// streaming path is a 200 carrying an open SSE stream, and reading it here
/// would defeat streaming entirely.
pub async fn anthropic_error_envelope(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let is_anthropic_surface = req.uri().path() == ANTHROPIC_MESSAGES_PATH;
    let response = next.run(req).await;
    if !is_anthropic_surface
        || !(response.status().is_client_error() || response.status().is_server_error())
    {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, MAX_ERROR_BODY_BYTES).await else {
        // The body is gone either way at this point; an empty one with the
        // original status still tells the client the request failed.
        return (parts, axum::body::Body::empty()).into_response();
    };
    let Some(rewritten) = to_anthropic_error_body(&bytes) else {
        return (parts, axum::body::Body::from(bytes)).into_response();
    };
    // The body changed length, so the old value would truncate it.
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    (parts, axum::body::Body::from(rewritten)).into_response()
}

/// Convert one canonical error body into Anthropic's, or `None` to leave it be.
///
/// Returning `None` for anything that is not our envelope is what keeps this
/// safe to apply to a whole route: a failure that never went through
/// `classify_error` passes through unchanged rather than being reshaped into a
/// claim about its own type.
fn to_anthropic_error_body(bytes: &[u8]) -> Option<Vec<u8>> {
    let parsed: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let err = parsed.get("error")?.as_object()?;
    let message = err.get("message")?.as_str()?;
    let mapped = sse::anthropic_error_type(err.get("type").and_then(|t| t.as_str()).unwrap_or(""));

    let mut inner = serde_json::Map::new();
    inner.insert("type".into(), serde_json::Value::String(mapped.to_string()));
    inner.insert(
        "message".into(),
        serde_json::Value::String(message.to_string()),
    );
    // The hint and its translation key are ours, not Anthropic's, and SDKs
    // ignore fields they do not know. Dropping them would cost the caller the
    // one part of the message that says what to do next.
    for extra in ["hint", "hint_key"] {
        if let Some(v) = err.get(extra) {
            inner.insert(extra.into(), v.clone());
        }
    }
    serde_json::to_vec(&serde_json::json!({ "type": "error", "error": inner })).ok()
}

// ---- Handler ----

/// The documented `/v1/messages` options this door settles: applied, or
/// refused naming the field — never accepted and dropped (field report
/// 2026-12-12, #593, #595). `tool_choice` against the tools offered (a call
/// forced with no tools, a name not offered, an unknown type);
/// `disable_parallel_tool_use` a boolean; `thinking.type` one of Anthropic's
/// three, its `budget_tokens` a whole number below `max_tokens` (Anthropic's
/// own rule; its 1,024 floor is not held, a local model has no reason for
/// it); `service_tier` one of Anthropic's two.
fn validate_anthropic_options(req: &MessagesRequest) -> Result<(), crate::error::SwarmError> {
    use crate::error::SwarmError::Validation;
    convert::tool_choice_settled(req).map_err(Validation)?;
    crate::api::tool_parse::calls_allowed(None, req.tool_choice.as_ref(), None)
        .map_err(Validation)?;
    if let Some(thinking) = req.thinking.as_ref().filter(|t| !t.is_null()) {
        match thinking.get("type").and_then(|t| t.as_str()) {
            Some("disabled") | Some("adaptive") => {}
            Some("enabled") => {
                let budget = thinking.get("budget_tokens").and_then(|b| b.as_u64());
                match budget {
                    Some(b) if b >= 1 && b < u64::from(req.max_tokens) => {}
                    Some(b) => {
                        return Err(Validation(format!(
                            "thinking.budget_tokens must be at least 1 and below max_tokens \
                             ({}), got {b}",
                            req.max_tokens
                        )))
                    }
                    None => {
                        return Err(Validation(
                            "thinking.budget_tokens must be a whole number when thinking is \
                             enabled"
                                .into(),
                        ))
                    }
                }
            }
            other => {
                return Err(Validation(format!(
                    "thinking.type must be \"enabled\", \"disabled\" or \"adaptive\", got {}",
                    other.map_or_else(|| "nothing".to_string(), |t| format!("{t:?}"))
                )))
            }
        }
    }
    match req.extras.get("service_tier") {
        None | Some(serde_json::Value::Null) => {}
        Some(v) if matches!(v.as_str(), Some("auto") | Some("standard_only")) => {}
        Some(v) => {
            return Err(Validation(format!(
                "service_tier must be \"auto\" or \"standard_only\", got {v}"
            )))
        }
    }
    Ok(())
}

/// The limits a request run on this computer or the swarm is held to.
fn options_held_here(req: &MessagesRequest) -> Result<(), crate::error::SwarmError> {
    super::validate_common_params(
        req.model.len(),
        req.messages.len(),
        req.temperature.unwrap_or(1.0).into(),
        // Anthropic's range: OpenAI's 0 to 2 let 1.5 sample hotter here than
        // Anthropic's API would (field report 2026-12-18).
        1.0,
    )
    .map_err(|e| e.0)?;
    if req.max_tokens == 0 {
        return Err(crate::error::SwarmError::Validation(
            "max_tokens must be at least 1".into(),
        ));
    }
    // Anthropic has no presence/frequency penalties or top_logprobs, so only
    // top_p applies.
    super::validate_optional_sampling(req.top_p.map(|t| t as f64), None, None, None)
        .map_err(|e| e.0)?;
    if let Some(ref stops) = req.stop_sequences {
        super::validate_stop_sequences(stops).map_err(|e| e.0)?;
    }
    if let Some(ref tools) = req.tools {
        super::validate_tools(
            tools,
            // Every tool a model here can be offered has a name: a missing one
            // is refused as an empty one.
            |t| Some(t.get("name").and_then(|v| v.as_str()).unwrap_or_default()),
            |t| t.get("description").and_then(|v| v.as_str()),
            |t| t.get("input_schema"),
        )
        .map_err(|e| e.0)?;
    }
    validate_anthropic_options(req)
}

/// The largest reply a model run on this computer or the swarm writes: the cap
/// the sampling clamp uses (`build_sampling_params`), as a clean 400 instead of
/// a silent clamp. No cloud provider's model is held to it (#665).
fn budget_held_here(req: &MessagesRequest) -> Result<(), crate::error::SwarmError> {
    if req.max_tokens > MAX_TOKENS_HARD_CAP {
        return Err(crate::error::SwarmError::Validation(format!(
            "max_tokens must be 1..={MAX_TOKENS_HARD_CAP} for a model that is not a cloud \
             provider's"
        )));
    }
    Ok(())
}

/// POST /v1/messages — Anthropic Messages API endpoint.
pub async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    crate::api::server::JsonBody(proxy::AsSent { raw, req }): crate::api::server::JsonBody<
        proxy::AsSent,
    >,
) -> Result<axum::response::Response, ApiError> {
    // Capture Anthropic beta/version headers for forwarding on the proxy path.
    // `anthropic-beta` is the big one: Claude Code + SDK users enable features
    // like advanced-tool-use-*, context-1m-*, token-efficient-tools-*,
    // code-execution-* through this header. Silently dropping it means those
    // features degrade to vanilla 2023-06-01 behaviour without any error.
    let proxy_beta = headers
        .get("anthropic-beta")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let proxy_version = headers
        .get("anthropic-version")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    // Name length and message count, whoever answers.
    super::validate_common_params(req.model.len(), req.messages.len(), 1.0, 1.0)?;
    // The caller's instruction to keep this request on this computer (#251
    // (2b)) — the header (Claude Code sends it through
    // `ANTHROPIC_CUSTOM_HEADERS`) or the body's `swarmllm` object, the
    // strictest of the two. Read before anything can route.
    let keep = crate::api::keep_here::asked(&headers, req.swarmllm.as_ref())?;
    // Who asked (#337): the owner unless a pool member forwarded it.
    let requested_by = crate::api::requested_by(&headers);

    // What this computer's own limits refuse. For a Claude model they are only
    // asked where a path that would run it HERE begins (with `converted`): its
    // limits are Anthropic's to state, and ours refused Claude Code's 64,000
    // and 128,000 reply budgets (2026-12-22). The reply budget alone is held
    // that way for every model: which provider's it is, is not known yet.
    let upstream_model = route_model(&req.model).0;
    let for_claude = names_a_claude_model(&req.model);
    let held = match options_held_here(&req) {
        Err(e) if !for_claude => return Err(ApiError(e)),
        held => held.and_then(|()| budget_held_here(&req)),
    };

    // SEC: Cap individual message content size and total prompt size
    super::validate_content_size(req.messages.iter().map(|msg| {
        match &msg.content {
            AnthropicContent::Text(s) => s.len(),
            AnthropicContent::Blocks(blocks) => blocks
                .iter()
                .map(|b| match b {
                    ContentBlock::Text { text } => text.len(),
                    ContentBlock::Image { source } => source.to_string().len(),
                    ContentBlock::ToolUse {
                        input, name, id, ..
                    } => name.len() + id.len() + input.to_string().len(),
                    ContentBlock::ToolResult { content, .. } => {
                        content.as_ref().map(|c| c.to_string().len()).unwrap_or(0)
                    }
                    ContentBlock::Thinking { thinking } => thinking.len(),
                    ContentBlock::RedactedThinking { data } => data.len(),
                    // Bounded by the body limit; refused where a model here
                    // would read it.
                    ContentBlock::Unknown => 0,
                    // Server-tool variants contribute their serialized size —
                    // approximates the echo-back weight of a multi-turn
                    // Claude Code conversation with server-tool results.
                    ContentBlock::ServerToolUse { input, name, id } => {
                        name.len() + id.len() + input.to_string().len()
                    }
                    ContentBlock::WebSearchToolResult { content, .. }
                    | ContentBlock::CodeExecutionToolResult { content, .. }
                    | ContentBlock::BashToolResult { content, .. }
                    | ContentBlock::TextEditorToolResult { content, .. } => {
                        content.to_string().len()
                    }
                    ContentBlock::Document {
                        source,
                        context,
                        citations,
                        ..
                    } => {
                        source.to_string().len()
                            + context.as_ref().map_or(0, String::len)
                            + citations.as_ref().map(|c| c.to_string().len()).unwrap_or(0)
                    }
                    ContentBlock::SearchResult {
                        source,
                        content,
                        citations,
                        ..
                    } => {
                        source.as_ref().map(|s| s.to_string().len()).unwrap_or(0)
                            + content.as_ref().map_or(0, |c| c.to_string().len())
                            + citations.as_ref().map(|c| c.to_string().len()).unwrap_or(0)
                    }
                })
                .sum(),
        }
    }))?;

    let request_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    let model = resolve_model(&req.model).to_string();

    // Track requests made by this node
    super::increment_requests_made(&state.shared_state);

    tracing::info!(
        request_id = %request_id,
        model = %model,
        messages = req.messages.len(),
        stream = req.stream,
        max_tokens = req.max_tokens,
        "DIAG: anthropic messages request"
    );

    // Fast-path: connectivity probes (Claude Code sends max_tokens=1 pings)
    if is_connectivity_probe(&req) {
        tracing::debug!(request_id = %request_id, "DIAG: anthropic connectivity probe — fast path");
        let response = MessagesResponse::text(
            request_id,
            model,
            "ok".into(),
            "end_turn",
            crate::inference::router::PromptCounts::new(1, None),
            1,
        );
        return Ok(Json(response).into_response());
    }

    // Held, not refused here: what a model on this computer cannot read (a
    // document as a PDF, an image it cannot decode) or do (a server tool, an
    // MCP server) is refused where a path that would run it HERE begins — the
    // cloud branches below read the raw request, and a cloud model reads it.
    let converted = held.and_then(|()| convert::for_local_inference(&req));
    let sampling_params = to_sampling_params(&req);
    // The caller's `thinking`, as the template's `enable_thinking` (#391):
    // settled once, here, and handed to every path below.
    let mut template_vars = chat_template::vars::from_anthropic(req.thinking.as_ref());
    if convert::tool_definitions_for_template(&req).must_call {
        chat_template::vars::ask_for_a_call(&mut template_vars);
    }

    // Resolve model alias (display name → registry ID, "auto" → `resolve_auto`).
    let model = crate::api::openai::resolve_model_for_inference(&state, &model, keep).await;

    // Check if network has all shards for this model
    let network_available = crate::api::openai::all_shards_available(&state, &model);

    // Fast path: if we have a complete local split model for the REQUESTED model, generate directly.
    // Match by model ID — not just "any loaded model" (compare sends different model IDs).
    let requested_mid = crate::types::ModelId(model.clone());
    // One predicate for both API surfaces — see `SharedState::local_fast_path_for`.
    // `None`: this surface has no `swarm_route` field to carry an override, the
    // same reason `submit_stream_to_router` takes one as a parameter rather than
    // deriving it.
    // No adapter on this surface; a picture stands the fast path aside (#115 (2a)).
    let has_local_split_model = state.shared_state.local_fast_path_for(
        &requested_mid,
        None,
        keep,
        crate::inference::pipeline::FastPathNeeds::of(
            converted.as_deref().unwrap_or_default(),
            None,
        ),
    );

    tracing::debug!(
        request_id = %request_id,
        has_local_split_model,
        network_available,
        "DIAG: anthropic inference path resolution"
    );

    if has_local_split_model {
        let internal_messages = converted?;
        if req.stream {
            return handlers::anthropic_split_stream(
                &state,
                internal_messages,
                sampling_params,
                request_id,
                model,
                convert::tool_definitions_for_template(&req),
                template_vars,
                keep,
                requested_by,
            )
            .await;
        } else {
            return handlers::anthropic_split_non_stream(
                &state,
                &internal_messages,
                sampling_params,
                request_id,
                model,
                convert::tool_definitions_for_template(&req),
                template_vars,
                keep,
                requested_by,
            )
            .await;
        }
    }

    // Check if the requested model is actually available (locally or on network)
    let model_locally_available = {
        let info = state.shared_state.loaded_model_info.read().await;
        info.as_ref()
            .map(|i| crate::api::openai::model_matches_loaded(&state, &i.name, &model))
            .unwrap_or(false)
    };

    if model_locally_available || network_available {
        let internal_messages = converted?;
        // Distributed inference available
        if let Some(router_tx) = &state.router_tx {
            if req.stream {
                return handlers::anthropic_stream(
                    &state,
                    router_tx.clone(),
                    internal_messages,
                    sampling_params,
                    request_id,
                    model,
                    convert::tool_definitions_for_template(&req),
                    template_vars,
                    keep,
                    requested_by,
                )
                .await;
            } else {
                return handlers::anthropic_non_stream(
                    router_tx.clone(),
                    internal_messages,
                    sampling_params,
                    request_id,
                    model,
                    convert::tool_definitions_for_template(&req),
                    template_vars,
                    keep,
                    requested_by,
                )
                .await;
            }
        }

        // Direct executor fallback (single-node, no router)
        if model_locally_available {
            let (tmpl, bos, eos) = super::resolve_chat_template(&state, &model).await;
            let tool_defs = convert::tool_definitions_for_template(&req);
            let prompt = chat_template::build_prompt(
                &internal_messages,
                tmpl.as_deref(),
                &bos,
                &eos,
                Some(model.as_str()),
                tool_defs.definitions.as_deref(),
                template_vars.as_ref(),
            );

            let opened = crate::inference::PromptOpened::of(&prompt);
            let mut executor = state.executor.lock().await;
            let (content, result) = executor
                .generate(&prompt, &sampling_params, opened)
                .map_err(ApiError)?;

            let stop_reason = crate::api::anthropic::convert::map_finish_reason_with_match(
                result.finish_reason.as_str(),
                result.matched_stop_sequence.as_deref(),
            );
            let response = MessagesResponse::text_with_stop(
                request_id,
                model,
                content,
                stop_reason,
                result.matched_stop_sequence,
                crate::inference::router::PromptCounts::new(result.prompt_tokens, None),
                result.completion_tokens,
            );
            return Ok(Json(response).into_response());
        }
    }

    // No local model — try proxying to cloud providers.
    //
    // `provider:model` selects the provider HERE; the provider itself has never
    // heard of the prefix, so it must not travel upstream — DeepSeek rejects
    // `deepseek:deepseek-v4-flash` outright. v0.3.27 stripped it on the
    // OpenAI-compatible proxy but not here, so every cloud path below still
    // forwarded it (live-confirmed 2026-07-26).
    //
    // Routing reads the STRIPPED name: `anthropic:claude-opus-4-8` does not
    // start with "claude", so the prefixed form skipped both the subscription
    // and Anthropic-cloud branches and fell through to the OpenAI translation
    // path — an Anthropic request reshaped into OpenAI form. The explicit
    // prefix still wins over the name heuristic, so `openai:claude-x` is not
    // hijacked by the Anthropic branch below.
    //
    // Never for a model the owner keeps on this computer: nothing here could
    // run it, and its prompt may not leave (#251).
    if let Some(refusal) = providers::cloud_refused_for(&state, &model, keep).await {
        return Err(ApiError(refusal));
    }

    // Claude subscription: proxy through local CLI subprocess (higher priority than API key).
    // SEC: pass `is_forwarded` so peer-forwarded requests don't burn the
    // local operator's personal Claude subscription quota (gotcha #115).
    #[cfg(feature = "claude-subscription")]
    let is_forwarded = headers.get("x-swarm-forwarded").is_some();
    // An explicit non-Anthropic prefix must not be captured by the subscription
    // path: `openai:claude-x` names OpenAI, whatever the model is called. The
    // empty name matches no provider, so the lookup declines.
    #[cfg(feature = "claude-subscription")]
    let subscription_candidate = if route_model(&req.model).1 {
        upstream_model
    } else {
        ""
    };
    #[cfg(feature = "claude-subscription")]
    if let Some(sub_config) = crate::api::claude_sub::try_get_claude_subscription(
        &state,
        subscription_candidate,
        is_forwarded,
    )
    .await
    {
        tracing::info!(model = %upstream_model, "DIAG: anthropic proxying via claude subscription subprocess");
        let body = proxy::body_for_anthropic(raw, upstream_model);
        return crate::api::claude_sub::proxy_via_subprocess_anthropic(&sub_config, &body).await;
    }

    // Claude models → Anthropic cloud API (full pass-through, preserves tools/thinking)
    if for_claude {
        let config = state.shared_state.metrics.providers_config.read().await;
        if let Some(ref entry) = config.anthropic {
            let api_key = entry.api_key.clone();
            drop(config);

            tracing::debug!(model = %upstream_model, "DIAG: anthropic proxying to cloud API");
            let body = proxy::body_for_anthropic(raw, upstream_model);
            return providers::proxy_to_anthropic(
                &api_key,
                &body,
                req.stream,
                proxy_beta.as_deref(),
                proxy_version.as_deref(),
            )
            .await;
        }
    }

    // Non-Claude models → translate Anthropic format to OpenAI and proxy through cloud providers
    if let Some(route) = providers::cloud_route(&state, &req.model).await {
        tracing::info!(
            model = %route.model,
            provider = %route.provider.name,
            "DIAG: anthropic→openai translation proxy to cloud provider"
        );
        return handlers::anthropic_to_openai_proxy(&req, &route).await;
    }

    // Nothing local and no cloud provider matched.
    //
    // Distinguish "you asked for a model that does not exist" from "this node
    // has nothing loaded", because they need opposite things from the user. A
    // typo'd or unavailable id is `ModelNotAvailable` → **404**, carrying the
    // list of ids that ARE available; only a node with no models at all is
    // `NoModelLoaded` → 503, whose hint tells the user to go and download one.
    //
    // The same rule already lived in the OpenAI handler ("the user likely
    // mistyped"), reached through `model_not_found_error` — the single builder
    // for this 404. This path never called it, so `/v1/messages` answered a
    // misspelled model with 503 and "No model is loaded yet. Go to the
    // dashboard and select a model", advice that is wrong when eight models are
    // loaded and only the name was off. That surface is what Claude Code talks
    // to, where a model id is typed by hand. `no_route_error` is the one
    // answer for both surfaces; it does not wait for a peer's catch-up, which
    // this surface has no cold-start loop to do.
    let model_id = crate::types::ModelId(req.model.clone());
    Err(ApiError(state.shared_state.no_route_error(&model_id)))
}

/// Split a requested model name into the name to send upstream and whether an
/// Anthropic-shaped route is still permitted.
///
/// Two separate things go wrong if the `provider:` prefix is treated as part of
/// the model name, and both were live on `/v1/messages` until 2026-07-26:
///
/// - It travels upstream, where the provider has never heard of it and rejects
///   the request (`deepseek:deepseek-v4-flash`).
/// - It defeats the `starts_with("claude")` routing test, so
///   `anthropic:claude-opus-4-8` skipped the Anthropic branches and fell
///   through to the OpenAI translation path.
///
/// An explicit prefix outranks the name heuristic, so `openai:claude-x` names
/// OpenAI and is not captured by the Anthropic branch.
///
/// The upstream name comes from [`resolve_model`], so bare family aliases are
/// expanded here too. The cloud paths previously read `req.model` directly and
/// so never saw that expansion, despite `resolve_model`'s own documentation
/// citing this routing test as the reason it exists — meaning Claude Code
/// 2.1's default bare `sonnet` was neither routed to Anthropic nor sent as a
/// name any provider recognises.
/// Whether a requested name is a Claude model at Anthropic: by its id, a family
/// alias (`opus`), or either behind `anthropic:`.
pub(crate) fn names_a_claude_model(model: &str) -> bool {
    let (name, anthropic_allowed) = route_model(model);
    anthropic_allowed && name.to_lowercase().starts_with("claude")
}

fn route_model(model: &str) -> (&str, bool) {
    let anthropic_allowed = match model.split_once(':') {
        Some((provider, _)) => provider.eq_ignore_ascii_case("anthropic"),
        None => true,
    };
    (resolve_model(model), anthropic_allowed)
}

#[cfg(test)]
mod tests {
    use super::types::{AnthropicMessage, SystemBlock, SystemContent};
    use super::*;

    /// **What only Anthropic's own API carries out is refused on the local
    /// path, by name** (field report 2026-12-18): each was a 200 that did
    /// nothing, and a server tool was handed to the model as the caller's.
    /// Claude Code's own tools pass, and so do the Anthropic-defined tools the
    /// CALLER runs.
    #[test]
    fn what_only_anthropics_api_does_is_refused_on_the_local_path() {
        let request = |extra: serde_json::Value| -> MessagesRequest {
            let mut body = serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]
            });
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            serde_json::from_value(body).unwrap()
        };
        for (extra, says) in [
            (
                serde_json::json!({"mcp_servers": [{"type": "url", "url": "https://x", "name": "x"}]}),
                "mcp_servers",
            ),
            (serde_json::json!({"container": "c"}), "container"),
            (
                serde_json::json!({"context_management": {"edits": []}}),
                "context_management",
            ),
            (
                serde_json::json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
                "web_search_20250305",
            ),
        ] {
            let err = convert::for_local_inference(&request(extra.clone()))
                .expect_err(&extra.to_string());
            assert!(err.to_string().contains(says), "{extra}: {err}");
        }
        assert!(
            convert::for_local_inference(&request(serde_json::json!({"tools": [
                {"name": "WebSearch", "input_schema": {"type": "object"}},
                {"type": "bash_20250124", "name": "bash"}
            ]})))
            .is_ok()
        );
    }

    /// **`/v1/messages` holds Anthropic's temperature range, 0 to 1** (field
    /// report 2026-12-18): 1.5 was taken, under OpenAI's 0 to 2.
    #[test]
    fn the_messages_door_holds_anthropics_temperature_range() {
        assert!(crate::api::validate_common_params(1, 1, 1.0, 1.0).is_ok());
        let err = crate::api::validate_common_params(1, 1, 1.5, 1.0).expect_err("1.5");
        assert!(err.0.to_string().contains("between 0 and 1"), "{}", err.0);
        assert!(crate::api::validate_common_params(1, 1, 1.5, 2.0).is_ok());
    }

    /// Each documented option is applied or refused naming its field (field
    /// report 2026-12-12, #593/#595): every value below came back 200.
    #[test]
    fn the_door_refuses_what_it_cannot_hold_naming_the_field() {
        let base = |extra: serde_json::Value| -> MessagesRequest {
            let mut body = serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]
            });
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            serde_json::from_value(body).unwrap()
        };
        for (extra, field) in [
            (
                serde_json::json!({"service_tier": "banana"}),
                "service_tier",
            ),
            (
                serde_json::json!({"thinking": {"type": "banana", "budget_tokens": 10}}),
                "thinking.type",
            ),
            (
                serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 100}}),
                "budget_tokens",
            ),
            (
                serde_json::json!({"thinking": {"type": "enabled"}}),
                "budget_tokens",
            ),
            (
                serde_json::json!({"tool_choice": {"type": "any"}}),
                "tool_choice",
            ),
            (
                serde_json::json!({"tools": [{"name": "a", "input_schema": {}}],
                                "tool_choice": {"type": "tool", "name": "b"}}),
                "tool_choice",
            ),
            (
                serde_json::json!({"tools": [{"name": "a", "input_schema": {}}],
                                "tool_choice": {"type": "auto", "disable_parallel_tool_use": "yes"}}),
                "disable_parallel_tool_use",
            ),
        ] {
            let err =
                validate_anthropic_options(&base(extra.clone())).expect_err(&extra.to_string());
            assert!(err.to_string().contains(field), "{extra}: {err}");
        }
        for extra in [
            serde_json::json!({}),
            serde_json::json!({"service_tier": "auto"}),
            serde_json::json!({"thinking": {"type": "disabled"}}),
            serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 3}}),
            serde_json::json!({"tools": [{"name": "a", "input_schema": {}}],
                               "tool_choice": {"type": "tool", "name": "a", "disable_parallel_tool_use": true}}),
        ] {
            assert!(
                validate_anthropic_options(&base(extra.clone())).is_ok(),
                "{extra}"
            );
        }
    }

    /// `{"type": "tool"}` describes only that tool, and
    /// `disable_parallel_tool_use` reads one call (#595).
    #[test]
    fn a_named_tool_is_the_only_one_described() {
        let req: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "get_weather", "input_schema": {}}, {"name": "calculator", "input_schema": {}}],
            "tool_choice": {"type": "tool", "name": "calculator", "disable_parallel_tool_use": true}
        }))
        .unwrap();
        let offered = convert::tool_definitions_for_template(&req);
        let defs = offered.definitions.expect("one tool described");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0]["function"]["name"], "calculator");
        assert_eq!(offered.most_calls, Some(1));
    }
    use crate::types::Role;

    #[test]
    fn deserialize_text_content() {
        let json = r#"{"role":"user","content":"Hello"}"#;
        let msg: AnthropicMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.role, "user");
        match msg.content {
            AnthropicContent::Text(t) => assert_eq!(t, "Hello"),
            _ => panic!("Expected text content"),
        }
    }

    #[test]
    fn deserialize_block_content() {
        let json = r#"{"role":"user","content":[{"type":"text","text":"Hello world"}]}"#;
        let msg: AnthropicMessage = serde_json::from_str(json).unwrap();
        match msg.content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 1);
                match &blocks[0] {
                    ContentBlock::Text { text } => assert_eq!(text, "Hello world"),
                    _ => panic!("Expected text block"),
                }
            }
            _ => panic!("Expected blocks content"),
        }
    }

    #[test]
    fn system_prompt_to_internal() {
        let req = MessagesRequest {
            model: "local-model".into(),
            max_tokens: 100,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("Hi".into()),
            }],
            system: Some(SystemContent::Text("You are helpful.".into())),
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        let msgs = to_internal_messages(&req).unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(matches!(msgs[0].role, Role::System));
        assert_eq!(msgs[0].content, "You are helpful.");
        assert!(matches!(msgs[1].role, Role::User));
        assert_eq!(msgs[1].content, "Hi");
    }

    /// **A document or search result is READ, never skipped** (field report
    /// 2026-12-18): a text document reached the model as nothing, its
    /// `input_tokens` the same with fifty copies of it. Text sources and
    /// search results — in a message or a tool's result — become text under
    /// their title; a PDF is refused by name, not dropped.
    #[test]
    fn documents_and_search_results_reach_the_model_and_a_pdf_is_refused() {
        let request = |content: serde_json::Value| -> MessagesRequest {
            serde_json::from_value(serde_json::json!({
                "model": "local-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": content}],
            }))
            .expect("a valid request")
        };
        let text_of = |content: serde_json::Value| {
            to_internal_messages(&request(content))
                .expect("readable")
                .into_iter()
                .map(|m| m.content)
                .collect::<Vec<_>>()
                .join("|")
        };
        let doc = text_of(serde_json::json!([
            {"type": "document", "title": "Memo", "context": "From the vault",
             "source": {"type": "text", "media_type": "text/plain", "data": "The code is 42."}},
            {"type": "text", "text": "What is the code?"},
        ]));
        assert!(doc.contains("[Document: Memo]"), "{doc}");
        assert!(doc.contains("From the vault"), "{doc}");
        assert!(doc.contains("The code is 42."), "{doc}");
        assert!(doc.contains("What is the code?"), "{doc}");

        let custom = text_of(serde_json::json!([
            {"type": "document",
             "source": {"type": "content", "content": [{"type": "text", "text": "Part one."},
                                                        {"type": "text", "text": "Part two."}]}},
        ]));
        assert!(custom.contains("Part one.\n\nPart two."), "{custom}");

        let search = text_of(serde_json::json!([
            {"type": "search_result", "source": "https://example.com/a", "title": "A",
             "content": [{"type": "text", "text": "Paris is the capital."}]},
        ]));
        assert!(
            search.contains("[Search result: A (https://example.com/a)]"),
            "{search}"
        );
        assert!(search.contains("Paris is the capital."), "{search}");

        // A tool's search results are read the same way.
        let msgs = to_internal_messages(&request(serde_json::json!([
            {"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "search_result", "source": "https://example.com/b", "title": "B",
                 "content": [{"type": "text", "text": "Rome is older."}]}]},
        ])))
        .expect("readable");
        let tool = msgs
            .iter()
            .find(|m| matches!(m.role, Role::Tool))
            .expect("a tool turn");
        assert!(tool.content.contains("Rome is older."), "{}", tool.content);

        let pdf = to_internal_messages(&request(serde_json::json!([
            {"type": "document",
             "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}},
        ])))
        .expect_err("a PDF is refused, not dropped");
        assert!(matches!(pdf, crate::error::SwarmError::Validation(_)));
        assert!(pdf.to_string().contains("`base64` source"), "{pdf}");
    }

    #[test]
    fn system_blocks_to_internal() {
        let req = MessagesRequest {
            model: "local-model".into(),
            max_tokens: 100,
            messages: vec![],
            system: Some(SystemContent::Blocks(vec![
                SystemBlock {
                    text: Some("Line 1".into()),
                },
                SystemBlock {
                    text: Some("Line 2".into()),
                },
            ])),
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        let msgs = to_internal_messages(&req).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "Line 1\nLine 2");
    }

    #[test]
    fn no_system_prompt() {
        let req = MessagesRequest {
            model: "test".into(),
            max_tokens: 100,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("Hello".into()),
            }],
            system: None,
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        let msgs = to_internal_messages(&req).unwrap();
        assert_eq!(msgs.len(), 1);
        assert!(matches!(msgs[0].role, Role::User));
    }

    #[test]
    fn finish_reason_mapping() {
        use convert::{map_finish_reason, map_finish_reason_with_match};
        assert_eq!(map_finish_reason("stop"), "end_turn");
        assert_eq!(map_finish_reason("length"), "max_tokens");
        assert_eq!(map_finish_reason("unknown"), "end_turn");
        // R109: matched stop sequence overrides the default `end_turn`.
        assert_eq!(
            map_finish_reason_with_match("stop", Some("\n\nHuman:")),
            "stop_sequence"
        );
        assert_eq!(map_finish_reason_with_match("stop", None), "end_turn");
        assert_eq!(
            map_finish_reason_with_match("length", Some("xxx")),
            "max_tokens"
        );
    }

    #[test]
    fn connectivity_probe_detection() {
        let probe = MessagesRequest {
            model: "claude-opus-4-8".into(),
            max_tokens: 1,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("Hi".into()),
            }],
            system: None,
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        assert!(is_connectivity_probe(&probe));

        let normal = MessagesRequest {
            model: "claude-opus-4-8".into(),
            max_tokens: 1024,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("Hi".into()),
            }],
            system: None,
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        assert!(!is_connectivity_probe(&normal));
    }

    #[test]
    fn sampling_params_conversion() {
        let req = MessagesRequest {
            model: "test".into(),
            max_tokens: 500,
            messages: vec![],
            system: None,
            stream: false,
            temperature: Some(0.5),
            top_p: Some(0.95),
            top_k: Some(50),
            stop_sequences: Some(vec!["STOP".into()]),
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        let params = to_sampling_params(&req);
        assert!((params.temperature - 0.5).abs() < f32::EPSILON);
        assert!((params.top_p - 0.95).abs() < f32::EPSILON);
        assert_eq!(params.top_k, 50);
        assert_eq!(params.max_tokens, 500);
        assert_eq!(params.stop, vec!["STOP".to_string()]);
        assert_eq!(params.scratchpad_budget, None, "no thinking, no budget");
    }

    /// `thinking.budget_tokens` of an enabled block reaches the reply's
    /// sampling as its scratchpad budget (#587); a disabled or adaptive block
    /// asks for none.
    #[test]
    fn a_thinking_budget_reaches_the_sampling() {
        let with = |thinking: serde_json::Value| {
            let req: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 2048, "messages": [], "thinking": thinking,
            }))
            .unwrap();
            to_sampling_params(&req).scratchpad_budget
        };
        assert_eq!(
            with(serde_json::json!({"type": "enabled", "budget_tokens": 512})),
            Some(512)
        );
        assert_eq!(with(serde_json::json!({"type": "disabled"})), None);
        assert_eq!(with(serde_json::json!({"type": "adaptive"})), None);
        assert!(!to_sampling_params(
            &serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 2048, "messages": [],
            }))
            .unwrap()
        )
        .holds_the_draw());
    }

    /// A `tool_choice` that asks for a call holds the draw to it (#710), as the
    /// chat door does.
    #[test]
    fn a_required_call_is_what_the_reply_is_held_to() {
        let held = |choice: serde_json::Value| {
            let req: MessagesRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "max_tokens": 64, "messages": [], "tool_choice": choice,
                "tools": [
                    {"name": "get_weather", "input_schema": {"type": "object"}},
                    {"name": "calculator", "input_schema": {"type": "object"}}
                ],
            }))
            .unwrap();
            to_sampling_params(&req)
                .reply_grammar
                .map(|grammar| grammar.schema.to_string())
        };
        let named = held(serde_json::json!({"type": "tool", "name": "calculator"})).unwrap();
        assert!(named.contains("calculator") && !named.contains("get_weather"));
        assert!(held(serde_json::json!({"type": "any"})).is_some());
        assert_eq!(held(serde_json::json!({"type": "auto"})), None);
    }

    #[test]
    fn model_resolution() {
        assert_eq!(resolve_model("claude-opus-4-8"), "claude-opus-4-8");
        assert_eq!(
            resolve_model("anthropic:claude-opus-4-8"),
            "claude-opus-4-8"
        );
        assert_eq!(resolve_model("local:my-model"), "my-model");
    }

    #[test]
    fn sse_event_serialization() {
        let (event_type, data) = serialize_anthropic_event(&AnthropicSseEvent::MessageStart {
            id: "msg_test".into(),
            model: "claude-3".into(),
        });
        assert_eq!(event_type, "message_start");
        let v: serde_json::Value = serde_json::from_str(&data).unwrap();
        assert_eq!(v["type"], "message_start");
        assert_eq!(v["message"]["id"], "msg_test");

        let (event_type, data) = serialize_anthropic_event(&AnthropicSseEvent::ContentBlockDelta {
            index: 0,
            text: "hello".into(),
        });
        assert_eq!(event_type, "content_block_delta");
        let v: serde_json::Value = serde_json::from_str(&data).unwrap();
        assert_eq!(v["delta"]["text"], "hello");

        let (event_type, _) = serialize_anthropic_event(&AnthropicSseEvent::MessageStop);
        assert_eq!(event_type, "message_stop");
    }

    #[test]
    fn sse_message_delta_with_stop_sequence_serializes_correctly() {
        // R142.10: the split-stream handler now propagates
        // matched_stop_sequence into the MessageDelta. Pin the JSON
        // wire format so a regression here would silently violate the
        // Anthropic spec contract clients (incl. Claude Code) use to
        // detect which user-provided stop sequence fired.
        let (event_type, data) = serialize_anthropic_event(&AnthropicSseEvent::MessageDelta {
            stop_reason: "stop_sequence".into(),
            stop_sequence: Some("\n\nHuman:".into()),
            output_tokens: 42,
            prompt: None,
            route: None,
        });
        assert_eq!(event_type, "message_delta");
        let v: serde_json::Value = serde_json::from_str(&data).unwrap();
        assert_eq!(v["delta"]["stop_reason"], "stop_sequence");
        assert_eq!(v["delta"]["stop_sequence"], "\n\nHuman:");
        assert_eq!(v["usage"]["output_tokens"], 42);
    }

    #[test]
    fn sse_message_delta_without_stop_sequence_is_null() {
        let (_, data) = serialize_anthropic_event(&AnthropicSseEvent::MessageDelta {
            stop_reason: "end_turn".into(),
            stop_sequence: None,
            output_tokens: 10,
            prompt: None,
            route: None,
        });
        let v: serde_json::Value = serde_json::from_str(&data).unwrap();
        assert_eq!(v["delta"]["stop_reason"], "end_turn");
        assert!(v["delta"]["stop_sequence"].is_null());
    }

    #[test]
    fn deserialize_full_request() {
        let json = r#"{
            "model": "claude-opus-4-8",
            "max_tokens": 1024,
            "system": "You are helpful.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"}
            ]
        }"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "claude-opus-4-8");
        assert_eq!(req.max_tokens, 1024);
        assert_eq!(req.messages.len(), 3);
        assert!(matches!(req.system, Some(SystemContent::Text(_))));
    }

    #[test]
    fn deserialize_tool_use_content() {
        let json = r#"{"role":"assistant","content":[
            {"type":"text","text":"I'll read the file."},
            {"type":"tool_use","id":"toolu_123","name":"Read","input":{"file_path":"/tmp/test.rs"}}
        ]}"#;
        let msg: AnthropicMessage = serde_json::from_str(json).unwrap();
        match msg.content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 2);
                match &blocks[1] {
                    ContentBlock::ToolUse { id, name, input } => {
                        assert_eq!(id, "toolu_123");
                        assert_eq!(name, "Read");
                        assert_eq!(input["file_path"], "/tmp/test.rs");
                    }
                    _ => panic!("Expected ToolUse block"),
                }
            }
            _ => panic!("Expected blocks content"),
        }
    }

    #[test]
    fn deserialize_tool_result_content() {
        let json = r#"{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"toolu_123","content":"file contents here"}
        ]}"#;
        let msg: AnthropicMessage = serde_json::from_str(json).unwrap();
        match msg.content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 1);
                match &blocks[0] {
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } => {
                        assert_eq!(tool_use_id, "toolu_123");
                        assert_eq!(
                            content.as_ref().unwrap().as_str().unwrap(),
                            "file contents here"
                        );
                    }
                    _ => panic!("Expected ToolResult block"),
                }
            }
            _ => panic!("Expected blocks content"),
        }
    }

    #[test]
    fn deserialize_thinking_content() {
        let json = r#"{"role":"assistant","content":[
            {"type":"thinking","thinking":"Let me analyze this..."},
            {"type":"text","text":"Here's my answer."}
        ]}"#;
        let msg: AnthropicMessage = serde_json::from_str(json).unwrap();
        match msg.content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 2);
                match &blocks[0] {
                    ContentBlock::Thinking { thinking } => {
                        assert_eq!(thinking, "Let me analyze this...");
                    }
                    _ => panic!("Expected Thinking block"),
                }
            }
            _ => panic!("Expected blocks content"),
        }
    }

    #[test]
    fn deserialize_request_with_tools() {
        let json = r#"{
            "model": "claude-opus-4-8",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Read /tmp/test.rs"}],
            "tools": [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "enabled", "budget_tokens": 5000}
        }"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert!(req.tools.is_some());
        assert_eq!(req.tools.as_ref().unwrap().len(), 1);
        assert!(req.tool_choice.is_some());
        assert!(req.thinking.is_some());
        assert_eq!(req.thinking.as_ref().unwrap()["type"], "enabled");
    }

    /// A call and its answer reach the template as structure (#283) — they
    /// were `[Tool call: Read({…})]` text and an unmarked line in the user's
    /// turn, which no model was trained to read.
    #[test]
    fn tool_use_and_its_result_become_tool_turns() {
        let req = MessagesRequest {
            model: "test".into(),
            max_tokens: 100,
            messages: vec![
                AnthropicMessage {
                    role: "assistant".into(),
                    content: AnthropicContent::Blocks(vec![
                        ContentBlock::Text {
                            text: "I'll read it.".into(),
                        },
                        ContentBlock::ToolUse {
                            id: "t1".into(),
                            name: "Read".into(),
                            input: serde_json::json!({"path": "/tmp/x"}),
                        },
                    ]),
                },
                AnthropicMessage {
                    role: "user".into(),
                    content: AnthropicContent::Blocks(vec![
                        ContentBlock::ToolResult {
                            tool_use_id: "t1".into(),
                            content: Some(serde_json::json!([{"type": "text", "text": "hello"}])),
                        },
                        ContentBlock::Text {
                            text: "Now summarise it.".into(),
                        },
                    ]),
                },
                AnthropicMessage {
                    role: "user".into(),
                    content: AnthropicContent::Blocks(vec![ContentBlock::ToolResult {
                        tool_use_id: "t2".into(),
                        content: Some(serde_json::json!("done")),
                    }]),
                },
            ],
            system: None,
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            swarmllm: None,
            extras: std::collections::HashMap::new(),
        };
        let msgs = to_internal_messages(&req).unwrap();
        let shape: Vec<(String, &str)> = msgs
            .iter()
            .map(|m| (format!("{:?}", m.role), m.content.as_str()))
            .collect();
        assert_eq!(
            shape,
            [
                ("Assistant".to_string(), "I'll read it."),
                ("Tool".to_string(), "hello"),
                ("User".to_string(), "Now summarise it."),
                ("Tool".to_string(), "done"),
            ]
        );
        let call = &msgs[0].tool.tool_calls[0];
        assert_eq!(
            (call.id.as_str(), call.function.name.as_str()),
            ("t1", "Read")
        );
        assert_eq!(
            call.function.arguments,
            serde_json::json!({"path": "/tmp/x"})
        );
        assert_eq!(msgs[1].tool.tool_call_id.as_deref(), Some("t1"));
        assert_eq!(msgs[3].tool.tool_call_id.as_deref(), Some("t2"));
    }

    /// A tool that answers with a picture (a screenshot) hands the model the
    /// picture, at its place in the tool turn — it reached the model as its
    /// caption alone until #310.
    #[test]
    fn a_tool_result_s_picture_reaches_the_tool_turn() {
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let req: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "The screen:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}},
                    {"type": "text", "text": "That is all."},
                ]},
                {"type": "text", "text": "What does it show?"},
            ]}],
        }))
        .unwrap();
        let msgs = to_internal_messages(&req).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].content, "The screen:<__media__>That is all.");
        assert_eq!(msgs[0].images.len(), 1);
        assert_eq!((msgs[0].images[0].width, msgs[0].images[0].height), (1, 1));
        assert_eq!(msgs[1].content, "What does it show?");
        assert!(msgs[1].images.is_empty());
    }

    /// **A Claude model is sent the conversation exactly as the caller sent it**
    /// (2026-12-22): only the model's name changes and our own options leave.
    /// Rebuilt from our types it lost a thinking block's `signature`, without
    /// which Anthropic refuses the turn, and gained a `temperature` that current
    /// models refuse.
    #[test]
    fn a_claude_request_is_forwarded_as_it_was_sent() {
        let sent = serde_json::json!({
            "model": "anthropic:opus",
            "max_tokens": 128_000,
            "swarmllm": {},
            "output_config": {"effort": "medium"},
            "extra_future_field": {"nested": true},
            "system": null,
            "diagnostics": {"previous_message_id": null},
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "", "signature": "c2ln"},
                    {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
                    {"type": "tool_use", "id": "t1", "name": "ls", "input": {"z": 1, "a": 2},
                     "caller": {"type": "direct"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}
            ]
        });
        let proxy::AsSent { raw, req } = serde_json::from_str(&sent.to_string()).unwrap();
        let body = proxy::body_for_anthropic(raw, route_model(&req.model).0);

        let mut expected = sent;
        expected["model"] = "claude-opus-5-6".into();
        // An option set to `null` is one left out: the reference has `system`
        // as optional, not nullable, and earlier releases dropped it.
        for ours in ["swarmllm", "system"] {
            expected.as_object_mut().unwrap().shift_remove(ours);
        }
        // As text: the order of the keys is part of "unchanged".
        assert_eq!(body.to_string(), expected.to_string());

        // The same conversation is refused, not half-read, by a model here.
        assert!(budget_held_here(&req).is_err(), "128,000 is over our cap");
        let err = to_internal_messages(&req).expect_err("a block nobody here reads");
        assert!(err.to_string().contains("choose a Claude model"), "{err}");
        // A malformed body is told which field is wrong.
        let err = serde_json::from_str::<proxy::AsSent>(
            r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"a"},{"role":7,"content":"b"}]}"#,
        )
        .err()
        .expect("a role is a string");
        assert!(err.to_string().contains("messages[1].role"), "{err}");
        // A known block with a field missing is still a parse error.
        assert!(
            serde_json::from_value::<MessagesRequest>(serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": [{"type": "text"}]}]
            }))
            .is_err()
        );
    }

    /// `provider:model` picks the provider locally and must not travel
    /// upstream, and the prefix must not defeat Anthropic routing.
    #[test]
    fn route_model_strips_prefix_and_keeps_anthropic_routable() {
        // Bare names are unchanged and stay eligible for the Claude branch.
        assert_eq!(route_model("claude-opus-4-8"), ("claude-opus-4-8", true));
        assert_eq!(
            route_model("deepseek-v4-flash"),
            ("deepseek-v4-flash", true)
        );

        // An `anthropic:` prefix is stripped and still routes to Anthropic —
        // previously it failed `starts_with("claude")` and fell through to the
        // OpenAI translation path.
        assert_eq!(
            route_model("anthropic:claude-opus-4-8"),
            ("claude-opus-4-8", true)
        );

        // A non-Anthropic prefix is stripped and blocks the Anthropic branch,
        // so an explicit provider choice outranks the model-name heuristic.
        assert_eq!(
            route_model("deepseek:deepseek-v4-flash"),
            ("deepseek-v4-flash", false)
        );
        assert_eq!(route_model("openai:claude-x"), ("claude-x", false));

        // Bare family aliases expand — Claude Code 2.1 sends `sonnet` by
        // default, and the cloud paths used to forward it verbatim.
        assert_eq!(route_model("sonnet"), ("claude-sonnet-5-6", true));
        assert_eq!(route_model("anthropic:opus"), ("claude-opus-5-6", true));
        for alias in ["opus", "sonnet", "haiku", "fable"] {
            assert!(
                crate::api::admin_providers::CLAUDE_MODELS
                    .iter()
                    .any(|(id, _, _)| *id == resolve_model(alias)),
                "`{alias}` names a model the pickers do not offer"
            );
        }
    }
}

#[cfg(test)]
mod anthropic_error_envelope_tests {
    use super::to_anthropic_error_body;

    fn convert(body: &str) -> Option<serde_json::Value> {
        to_anthropic_error_body(body.as_bytes()).map(|b| serde_json::from_slice(&b).unwrap())
    }

    /// The two things an Anthropic client needs and our canonical envelope does
    /// not carry: the top-level `"type": "error"` discriminator, and an inner
    /// type drawn from Anthropic's own set.
    ///
    /// Measured on the live node 2026-08-18 — a prompt-privacy refusal reached
    /// the caller as `{"error": {"type": "prompt_privacy_error", ...}}`, which
    /// is a type Anthropic does not define, in an envelope it does not use.
    /// `anthropic_error_type` already existed; only the streaming path called it
    /// (gotcha #302).
    #[test]
    fn a_refusal_reaches_an_anthropic_client_in_anthropics_own_shape() {
        let out = convert(
            r#"{"error":{"code":"prompt_privacy_error","message":"Prompt privacy is on",
                "param":null,"type":"prompt_privacy_error"}}"#,
        )
        .expect("our envelope must convert");

        assert_eq!(out["type"], "error", "the discriminator SDKs branch on");
        assert_eq!(
            out["error"]["type"], "api_error",
            "a type Anthropic does not define must become its generic server-side one, \
             never be invented"
        );
        assert_eq!(out["error"]["message"], "Prompt privacy is on");
    }

    /// A type both APIs share keeps its name — the translation must not flatten
    /// every failure into `api_error` and lose what actually went wrong.
    #[test]
    fn a_shared_type_survives_translation() {
        let out = convert(
            r#"{"error":{"code":"not_found_error","message":"Model not available",
                "type":"not_found_error"}}"#,
        )
        .unwrap();
        assert_eq!(out["error"]["type"], "not_found_error");

        let out = convert(
            r#"{"error":{"code":"invalid_request_error","message":"bad","type":"invalid_request_error"}}"#,
        )
        .unwrap();
        assert_eq!(out["error"]["type"], "invalid_request_error");
    }

    /// The hint is the one part of the message that says what to do next, and it
    /// is translated. Anthropic clients ignore fields they do not know, so there
    /// is no reason to drop it.
    #[test]
    fn the_actionable_hint_and_its_translation_key_are_kept() {
        let out = convert(
            r#"{"error":{"code":"not_found_error","message":"Model not available",
                "type":"not_found_error","hint":"Open the Models tab",
                "hint_key":"model_not_available"}}"#,
        )
        .unwrap();
        assert_eq!(out["error"]["hint"], "Open the Models tab");
        assert_eq!(out["error"]["hint_key"], "model_not_available");
    }

    /// Anything that is not our envelope is left alone. The layer covers a whole
    /// route, so a body that never went through `classify_error` must pass
    /// through rather than be reshaped into a claim about its own type.
    #[test]
    fn a_body_that_is_not_ours_is_left_untouched() {
        assert!(convert("not json at all").is_none());
        assert!(convert(r#"{"detail":"something else"}"#).is_none());
        assert!(
            convert(r#"{"error":{"code":"x"}}"#).is_none(),
            "no message means we cannot build a valid Anthropic error"
        );
        assert!(
            convert(r#"{"error":"a bare string"}"#).is_none(),
            "the error field must be an object"
        );
    }
}
