use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;

use crate::api::server::AppState;
use crate::error::ApiError;
use crate::inference::chat_template;

mod peer_forward;
mod resolver;
pub mod responses;
mod schema_check;
mod streaming;
mod types;

pub(crate) use resolver::model_to_start_with;
pub use resolver::{
    all_shards_available, get_split_model_meta, model_matches_loaded,
    resolve_loaded_model_registry_id, resolve_model_for_inference, resolve_model_name,
    SplitModelMeta,
};
pub use streaming::{run_split_generate, spawn_split_stream, submit_stream_to_router};
pub(crate) use streaming::{what_broke_it_off, TraceGuard};
pub use types::*;

use peer_forward::forward_to_peer;
use resolver::find_peer_with_model;
use streaming::{
    dispatch_inference, split_non_stream_response, split_stream_response, stream_response,
};

use super::DEFAULT_TOP_K;

/// Maximum cold-start wait time before returning 503 (seconds).
const COLD_START_WAIT_SECS: u32 = 10;
/// How long the cold-start wait may go on past [`COLD_START_WAIT_SECS`] while
/// this node has just joined (`SharedState::just_joined_at`, #662): a restart's
/// manifests landed 3.5-13.6 s after it and once not within 15 s (2026-12-21).
/// Joining ends 30 s after the node's connections open; this caps the wait if
/// they keep reopening.
const COLD_START_WAIT_WHILE_JOINING_SECS: u32 = 30;

/// Maximum number of concurrent requests in the cold-start polling loop.
/// Prevents unbounded task pile-up when many requests arrive for unavailable models.
const MAX_COLD_START_SLOTS: usize = 5;
/// What a cold-start poll found — returned out of the poll's scope, so the
/// poll's permit is given back before the request is dispatched or forwarded.
enum ColdStartFound {
    /// Every part is now reachable from here: dispatch.
    Here,
    /// A peer that holds the model: forward to it.
    Peer(resolver::PeerTarget),
    /// The wait ran out.
    Nothing,
}

static COLD_START_SEMAPHORE: std::sync::LazyLock<tokio::sync::Semaphore> =
    std::sync::LazyLock::new(|| tokio::sync::Semaphore::new(MAX_COLD_START_SLOTS));

// ---- Handlers ----

/// The documented chat fields every route holds the same way, so they are
/// settled here, before any route is chosen — a cloud provider refuses each of
/// these too. What only a model on this machine cannot do is refused in
/// [`reject_unsupported_local_options`].
///
/// - `tool_choice` against the tools offered, and `parallel_tool_calls` a
///   boolean offered only with tools (#595; OpenAI refuses both the same way);
/// - `functions` / `function_call`, the deprecated spelling, refused naming
///   the one this server reads — a function named in them was never called;
/// - `top_logprobs` only with `logprobs: true` (#596, OpenAI's rule);
/// - `stream_options.include_usage` a boolean;
/// - `modalities` each `"text"` or `"audio"`;
/// - `prediction` OpenAI's shape, `{"type": "content", "content"}`. It is a
///   hint for speed — OpenAI's reply is the same text with it or without — so
///   a route that does not use it answers the same reply, and it is taken.
fn validate_known_fields(req: &ChatCompletionRequest) -> Result<(), crate::error::SwarmError> {
    use crate::error::SwarmError::Validation;
    let set = |name: &str| req.extras.get(name).filter(|v| !v.is_null());
    req.tool_choice_settled().map_err(Validation)?;
    crate::api::tool_parse::calls_allowed(
        set("parallel_tool_calls"),
        req.tool_choice.as_ref(),
        set("max_tool_calls"),
    )
    .map_err(Validation)?;
    if set("parallel_tool_calls").is_some() && req.tools.as_ref().is_none_or(|t| t.is_empty()) {
        return Err(Validation(
            "parallel_tool_calls is only allowed when tools are offered".into(),
        ));
    }
    for legacy in ["functions", "function_call"] {
        if set(legacy).is_some() {
            return Err(Validation(format!(
                "{legacy} is the deprecated spelling this server does not read — send the \
                 functions as `tools` and the choice as `tool_choice`"
            )));
        }
    }
    if req.top_logprobs.is_some() && !req.logprobs {
        return Err(Validation("top_logprobs requires logprobs: true".into()));
    }
    if let Some(options) = set("stream_options") {
        let Some(options) = options.as_object() else {
            return Err(Validation("stream_options must be an object".into()));
        };
        if options
            .get("include_usage")
            .is_some_and(|v| !v.is_null() && !v.is_boolean())
        {
            return Err(Validation(
                "stream_options.include_usage must be true or false".into(),
            ));
        }
    }
    if let Some(prediction) = set("prediction") {
        let content = prediction.get("content");
        let readable = prediction.get("type").and_then(|t| t.as_str()) == Some("content")
            && content.is_some_and(|c| {
                c.is_string()
                    || c.as_array().is_some_and(|parts| {
                        parts
                            .iter()
                            .all(|p| p.get("text").is_some_and(|t| t.is_string()))
                    })
            });
        if !readable {
            return Err(Validation(format!(
                "prediction must be {{\"type\": \"content\", \"content\": <text or text \
                 parts>}}, got {prediction}"
            )));
        }
    }
    if let Some(modalities) = set("modalities") {
        let known = modalities.as_array().is_some_and(|m| {
            m.iter()
                .all(|v| matches!(v.as_str(), Some("text") | Some("audio")))
        });
        if !known {
            return Err(Validation(format!(
                "modalities must be a list of \"text\" and \"audio\", got {modalities}"
            )));
        }
    }
    Ok(())
}

/// POST /v1/chat/completions
/// Validate and sanitize a chat completion request.
/// Checks session_id, model, messages, temperature, content sizes, tools, stop sequences.
/// Binds session_id to caller's API key to prevent cross-user KV-cache hijacking.
fn validate_chat_request(
    req: &mut ChatCompletionRequest,
    headers: &axum::http::HeaderMap,
) -> Result<(), ApiError> {
    // Validate session_id length to prevent memory abuse
    if let Some(ref sid) = req.session_id {
        if sid.len() > 256 {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "session_id too long (max 256 bytes)".into(),
            )));
        }
    }

    // The caller's instruction to keep this request here (#251 (2b)): the
    // header folded into the body's field, the strictest of the two, so every
    // path below reads ONE answer (`ChatCompletionRequest::keep_asked`). The
    // Responses API calls this handler with its own headers, so its header
    // arrives here too.
    if crate::api::keep_here::asked(headers, req.swarmllm.as_ref()).map_err(ApiError)?
        == crate::types::KeepAsked::OnThisComputer
    {
        req.swarmllm = Some(crate::api::keep_here::SwarmllmOptions {
            keep_on_this_computer: Some(true),
        });
    }

    // Who asked (#337): a request reaching this handler holds this node's key
    // (the auth middleware), and is the owner's unless a pool member forwarded
    // it. Only this line sets it; every path below reads the one answer.
    req.requested_by = crate::api::requested_by(headers);

    // Bind session_id to the caller's API key so different users cannot
    // hijack each other's KV-cache sessions by guessing session IDs.
    if let Some(ref mut sid) = req.session_id {
        let api_key = super::extract_bearer_token(headers);
        let key_hash = &blake3::hash(api_key.as_bytes()).to_hex()[..16];
        *sid = format!("{}:{}", key_hash, sid);
    }

    super::validate_common_params(
        req.model.len(),
        req.messages.len(),
        req.temperature.unwrap_or(1.0).into(),
        2.0,
    )?;
    super::validate_optional_sampling(
        req.top_p.map(f64::from),
        req.top_logprobs,
        Some(req.presence_penalty as f64),
        Some(req.frequency_penalty as f64),
    )?;

    // R107: reject max_tokens=0 and out-of-range values explicitly. The
    // local sampling clamp at api/mod.rs::build_sampling_params would
    // silently coerce 0→1 and >32768→32768, but OpenAI's spec requires
    // max_tokens>0 and clients deserve explicit error feedback rather
    // than getting a one-token response. The Anthropic /v1/messages
    // handler enforces the same range — keep the two paths in sync.
    //
    // An ABSENT max_tokens is NOT a value to range-check — it means the caller
    // named no budget, and the serving node picks one against the model's real
    // context window. Only a value the caller actually sent is validated here.
    // The upper end is a limit of the models WE run, so it is held where one
    // of them is chosen (`reject_unsupported_local_options`): a cloud model's
    // own limit is its provider's to state (#665).
    if req.max_tokens == Some(0) {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "max_tokens must be at least 1".into(),
        )));
    }

    // Say so when an option cannot be honoured, rather than accepting it and
    // quietly doing something else.
    //
    // `n` and `logit_bias` arrive in `extras` — nothing reads either, so a
    // client asking for three completions received one, and a client
    // suppressing a token got it anyway with no indication. Silence is the
    // worst of the three options here: the caller believes the setting took
    // effect and cannot tell that it did not. An explicit refusal costs them
    // one clear error instead of a wrong result they have to debug.
    //
    // `n: 1` is accepted because it is the default and SDKs send it verbatim;
    // any other value is refused — more than one completion, and also 0, a
    // negative, a fraction or a string, which read as "not set" and were
    // answered with one completion (field report 2026-12-18). Likewise an empty
    // `logit_bias` object is a no-op and passes.
    match req.extras.get("n") {
        None | Some(serde_json::Value::Null) => {}
        Some(n) if n.as_u64() == Some(1) => {}
        Some(n) => {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "n must be 1 — this server returns a single completion per request \
                 (asked for {n})"
            ))));
        }
    }
    if req
        .extras
        .get("logit_bias")
        .and_then(|v| v.as_object())
        .is_some_and(|m| !m.is_empty())
    {
        return Err(ApiError(crate::error::SwarmError::Validation(
            "logit_bias is not supported by this server — remove it rather than \
             relying on it being applied"
                .to_string(),
        )));
    }

    // The sampling knobs vLLM-style clients send beside OpenAI's own, and
    // OpenAI's `seed`: applied, or a 400 naming the field — never accepted
    // and dropped (field report 2026-12-11).
    req.settled_sampling = types::SettledSampling::from_extras(&req.extras).map_err(ApiError)?;

    // The documented fields this door settles, held or refused naming the
    // field (field report 2026-12-12, #593, #595, #596) — each of these came
    // back 200 and did nothing.
    validate_known_fields(req).map_err(ApiError)?;

    // SEC: Cap individual message content size and total prompt size
    super::validate_content_size(req.messages.iter().map(|msg| {
        match &msg.content {
            MessageContent::Text(s) => s.len(),
            MessageContent::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text { text } => text.len(),
                    ContentPart::ImageUrl { image_url } => image_url.url.len(),
                })
                .sum(),
        }
    }))?;

    if let Some(ref tools) = req.tools {
        // Any other type was read as a function anyway (field report
        // 2026-12-18: `type: "banana"` was a 200).
        if let Some((i, other)) = tools
            .iter()
            .enumerate()
            .find(|(_, t)| t.tool_type != "function")
        {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "tools[{i}].type must be \"function\", got {:?}",
                other.tool_type
            ))));
        }
        super::validate_tools(
            tools,
            |t| Some(t.function.name.as_str()),
            |t| t.function.description.as_deref(),
            |t| t.function.parameters.as_ref(),
        )?;
    }

    // The id must be a plain file name — it names `<data_dir>/adapters/<id>.adapter.json`.
    // Whether it is REGISTERED, and fits the model, the router answers
    // (`lora_local_assignment`), since both need the node's state.
    if let Some(ref adapter) = req.lora_adapter {
        if !crate::model::lora::is_safe_adapter_id(adapter) {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "lora_adapter must be the id of a registered adapter (a plain name, no paths)"
                    .into(),
            )));
        }
    }

    // Parsed HERE rather than at the scheduler so a mistyped scenario comes
    // back as a 400 naming the field, before any model is loaded — the whole
    // value of this knob is that a harness can tell "the route I asked for" from
    // "the route I mistyped".
    if let Some(ref sr) = req.swarm_route {
        sr.parse().map_err(ApiError)?;
    }

    match &req.stop {
        Some(StopSequence::Multiple(v)) => {
            super::validate_stop_sequences(v)?;
        }
        Some(StopSequence::Single(s)) => {
            super::validate_stop_sequences(std::slice::from_ref(s))?;
        }
        None => {}
    }

    // SEC: cap response_format.json_schema sizes. The schema is serialized to a
    // string and injected into the system prompt; without a cap, an attacker
    // can submit a 10 MB schema that bypasses validate_content_size (which
    // only inspects messages, not response_format).
    if let Some(crate::api::openai::types::ResponseFormat::JsonSchema { ref json_schema }) =
        req.response_format
    {
        const MAX_SCHEMA_NAME_BYTES: usize = 256;
        // The one bound on a schema from outside: a peer's hand-off reads it too.
        const MAX_SCHEMA_BYTES: usize = crate::inference::reply_grammar::MOST_SCHEMA_BYTES;
        if json_schema.name.len() > MAX_SCHEMA_NAME_BYTES {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "response_format.json_schema.name exceeds {MAX_SCHEMA_NAME_BYTES} bytes"
            ))));
        }
        let schema_str = json_schema.schema.to_string();
        if schema_str.len() > MAX_SCHEMA_BYTES {
            return Err(ApiError(crate::error::SwarmError::Validation(format!(
                "response_format.json_schema.schema exceeds {MAX_SCHEMA_BYTES} bytes"
            ))));
        }
    }

    // The JSON the reply is held to (#336), settled once, here, after the size
    // caps: the only writer of `reply_grammar`, so every path below — fast,
    // routed, streamed or not — reads one answer through `to_sampling_params`.
    req.reply_grammar = match &req.response_format {
        None | Some(crate::api::openai::types::ResponseFormat::Text) => None,
        Some(crate::api::openai::types::ResponseFormat::JsonObject) => {
            Some(crate::inference::reply_grammar::settle_json_object())
        }
        Some(crate::api::openai::types::ResponseFormat::JsonSchema { json_schema }) => Some(
            crate::inference::reply_grammar::settle_json_schema(
                &json_schema.schema,
                json_schema.strict,
            )
            .map_err(ApiError)?,
        ),
    }
    // A call the request requires is held the same way (#710). A caller's own
    // format comes first: it is what it asked the reply's text to be.
    .or_else(|| req.offered_tools().held_call());

    // The template's variables (#391), settled once, here: the only writer of
    // `template_vars`, so every path below renders with one answer — a
    // caller's `enable_thinking`, or vLLM's reading of `reasoning_effort`.
    req.template_vars = crate::inference::chat_template::vars::from_openai(
        req.extras.get("chat_template_kwargs"),
        req.extras.get("reasoning_effort"),
    )
    .map_err(ApiError)?;
    if req.offered_tools().must_call {
        crate::inference::chat_template::vars::ask_for_a_call(&mut req.template_vars);
    }

    Ok(())
}

/// Try proxying a chat completion request to a configured cloud provider.
///
/// `is_forwarded` is consulted only by the `claude-subscription` feature
/// path; when that feature is disabled the parameter is unused.
#[cfg_attr(not(feature = "claude-subscription"), allow(unused_variables))]
async fn try_cloud_proxy(
    state: &AppState,
    req: &ChatCompletionRequest,
    is_forwarded: bool,
) -> Result<Option<axum::response::Response>, ApiError> {
    // Reached only once nothing local or in the request's scope could take
    // it, so a kept model's answer is the refusal (#251).
    if let Some(refusal) =
        crate::api::providers::cloud_refused_for(state, &req.model, req.keep_asked()).await
    {
        return Err(ApiError(refusal));
    }
    // Claude subscription: proxy through local CLI subprocess (higher priority than API key)
    #[cfg(feature = "claude-subscription")]
    if let Some(sub_config) =
        crate::api::claude_sub::try_get_claude_subscription(state, &req.model, is_forwarded).await
    {
        tracing::info!(model = %req.model, "DIAG: openai proxying via claude subscription subprocess");
        let body = serde_json::to_value(req).map_err(|e| {
            ApiError(crate::error::SwarmError::Internal(format!(
                "serialize request for proxy: {e}"
            )))
        })?;
        return crate::api::claude_sub::proxy_via_subprocess_openai(&sub_config, &body)
            .await
            .map(Some);
    }

    let body = serde_json::to_value(req).map_err(|e| {
        ApiError(crate::error::SwarmError::Internal(format!(
            "serialize request for proxy: {e}"
        )))
    })?;
    crate::api::providers::try_proxy_openai(state, body, req.stream).await
}

/// Options a request may legitimately ask for that a model running on THIS
/// machine cannot deliver.
///
/// Called only after every cloud-provider and peer-forwarding path has declined,
/// so a cloud-routed model is never affected by what is listed here.
///
/// `logprobs`: per-token probabilities never come back from local inference —
/// every local path pins `token_logprobs: vec![]` (see
/// `InferenceOutput::from_gen_result`), whatever a worker's draw computed on
/// the way. Answering 200 with the field absent is indistinguishable from "the model had nothing to report",
/// and a caller that asked for it will reach into a value that is not there.
/// The same reasoning is why `n > 1` is refused rather than quietly answered
/// once.
///
/// `modalities` with `"audio"` (or an `audio` object): no model here speaks,
/// so a caller that asked for audio got text (#593). `service_tier` and
/// `reasoning_effort` are checked against OpenAI's values HERE rather than at
/// the door, because a cloud provider has its own (Groq's `on_demand`); every
/// tier is the same tier on this machine, and the effort reaches the template.
pub(super) fn reject_unsupported_local_options(
    req: &ChatCompletionRequest,
) -> Option<crate::error::SwarmError> {
    use crate::error::SwarmError::Validation;
    if req
        .max_tokens
        .is_some_and(|n| n > super::DEFAULT_MAX_TOKENS)
    {
        return Some(Validation(format!(
            "max_tokens must be 1..={} for a model that is not a cloud provider's",
            super::DEFAULT_MAX_TOKENS
        )));
    }
    if req.logprobs {
        return Some(Validation(
            "logprobs are not available from a model running on this machine — \
             only cloud providers return them. Remove `logprobs` from the \
             request, or choose a cloud model."
                .to_string(),
        ));
    }
    let set = |name: &str| req.extras.get(name).filter(|v| !v.is_null());
    let asks_audio = set("modalities")
        .and_then(|m| m.as_array())
        .is_some_and(|m| m.iter().any(|v| v.as_str() == Some("audio")));
    if asks_audio || set("audio").is_some() {
        return Some(Validation(
            "audio output is not available from a model running on this machine — \
             ask for `modalities: [\"text\"]`, or choose a cloud model that speaks."
                .to_string(),
        ));
    }
    // Searching the web is a cloud model's tool; a model here answered from
    // what it knew, as if it had searched (field report 2026-12-18).
    if set("web_search_options").is_some() {
        return Some(Validation(
            "web_search_options: a model running on this machine cannot search the \
             web — remove the field, or choose a cloud model that searches."
                .to_string(),
        ));
    }
    const TIERS: &[&str] = &["auto", "default", "flex", "scale", "priority"];
    if let Some(tier) = set("service_tier") {
        if !tier.as_str().is_some_and(|t| TIERS.contains(&t)) {
            return Some(Validation(format!(
                "service_tier must be one of {}, got {tier}",
                TIERS.join(", ")
            )));
        }
    }
    const EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh"];
    if let Some(effort) = set("reasoning_effort") {
        if !effort.as_str().is_some_and(|e| EFFORTS.contains(&e)) {
            return Some(Validation(format!(
                "reasoning_effort must be one of {}, got {effort}",
                EFFORTS.join(", ")
            )));
        }
    }
    None
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    crate::api::server::JsonBody(mut req): crate::api::server::JsonBody<ChatCompletionRequest>,
) -> Result<axum::response::Response, ApiError> {
    validate_chat_request(&mut req, &headers)?;
    // A strict schema's reply is checked on its way out, whatever route
    // writes it (#594): only a worker here running the model whole holds it.
    match schema_check::StrictSchema::of(&req) {
        Some(schema) => schema.applied_to(routed(state, headers, req).await?).await,
        None => routed(state, headers, req).await,
    }
}

/// [`chat_completions`] past the door: the request settled, routed to the
/// computers that answer it.
async fn routed(
    state: AppState,
    headers: axum::http::HeaderMap,
    mut req: ChatCompletionRequest,
) -> Result<axum::response::Response, ApiError> {
    // Convert API messages to internal format (decode base64 images if present)
    let internal_messages = req.to_internal_messages().map_err(ApiError)?;

    let request_id = format!("swarm-{}", uuid::Uuid::new_v4().simple());
    let created = chrono::Utc::now().timestamp();

    // Cancellation: callers (e.g. /v1/responses background runner) set a
    // pre-registered cancel token via the `x-swarmllm-cancel-token` header.
    // The pipeline executor checks `request.is_cancelled()` per token in the
    // decode loop, so flipping the AtomicBool from the cancel API stops the
    // generation on the next iteration.
    let cancel_token: Option<std::sync::Arc<std::sync::atomic::AtomicBool>> = headers
        .get("x-swarmllm-cancel-token")
        .and_then(|v| v.to_str().ok())
        .and_then(|tok| {
            state
                .shared_state
                .cancel_signals
                .get(tok)
                .map(|r| r.value().clone())
        });

    // Track requests made by this node
    super::increment_requests_made(&state.shared_state);

    // Emit activity event for inference request
    {
        let mname = state
            .shared_state
            .model_registry
            .get_manifest(&crate::types::ModelId(req.model.clone()))
            .map(|m| m.name.clone());
        let display = mname.as_deref().unwrap_or(&req.model);
        let max_tok = req.max_tokens;
        let msg_count = req.messages.len();
        // PRIVACY: do NOT include prompt content. The activity event bus
        // broadcasts every emit to all authenticated dashboard subscribers
        // and replays activity_history to new connections — leaking even
        // the first ~60 characters of a prompt across tenants on a
        // multi-user node would be a privacy regression. Operational
        // visibility (model + msg count + max_tokens) is sufficient.
        // An absent max_tokens has no number to report yet — the serving node
        // picks one from the model's context window. Saying "max 0 tokens", or
        // attaching a 0 that the dashboard renders as a count, would be a
        // surface stating something untrue.
        let mut ev = crate::daemon::state::ActivityEvent::new(
            "inference",
            "inference_request",
            match max_tok {
                Some(n) => format!(
                    "Inference request on {} — {} message{}, max {} tokens",
                    display,
                    msg_count,
                    if msg_count != 1 { "s" } else { "" },
                    n,
                ),
                None => format!(
                    "Inference request on {} — {} message{}, reply length left to the model",
                    display,
                    msg_count,
                    if msg_count != 1 { "s" } else { "" },
                ),
            },
        )
        .with_model(req.model.clone());
        if let Some(n) = max_tok {
            ev = ev.with_detail_num(n as i64);
        }
        state.shared_state.emit_activity(ev);
    }

    // Resolve "auto" alias and display-name → registry-ID mapping.
    {
        let resolved = resolve_model_for_inference(&state, &req.model, req.keep_asked()).await;
        if resolved != req.model {
            tracing::info!(original = %req.model, resolved_model = %resolved, "Resolved model alias");
            req.model = resolved;
        }
    }

    let image_count: usize = internal_messages.iter().map(|m| m.images.len()).sum();
    tracing::info!(
        request_id = %request_id,
        model = %req.model,
        messages = internal_messages.len(),
        images = image_count,
        stream = req.stream,
        "Chat completion request"
    );

    // Get model name — try loaded_model_info cache first, then manifest registry.
    let model_name = resolve_model_name(&state, &req.model).await;

    // No local full-model executor — use distributed inference or forward.
    // Nodes are NOT required to have all shards. Any node can initiate inference
    // as long as the network collectively covers all layers.
    //
    // The `x-swarm-forwarded` header prevents infinite forwarding loops between
    // nodes. The legitimate setter is `forward_to_peer`, which adds it when a
    // peer node forwards an inference request (auth carried via the verbatim
    // Bearer — see gotcha #30). Any Bearer-authenticated caller can set this
    // header on their own request, but the only effect is forcing this node
    // to skip peer-forwarding and attempt the request locally; that's a
    // routing-only side channel that provides no privilege gain (they already
    // have full inference rights via Bearer) and only hurts the caller (they
    // get a 503 if local shards aren't available). Not worth additional
    // middleware enforcement.
    let is_forwarded = headers.get("x-swarm-forwarded").is_some();

    if model_name.is_none() {
        // Priority 1: Check if all layers are covered across the network for
        // distributed inference. The local node may have zero, some, or all shards —
        // it doesn't matter as long as the network covers every layer.
        if all_shards_available(&state, &req.model) {
            tracing::info!(
                request_id = %request_id,
                model = %req.model,
                stream = req.stream,
                "All layers covered across network — using distributed inference"
            );

            if let Some(router_tx) = &state.router_tx {
                return dispatch_inference(
                    &state,
                    router_tx.clone(),
                    &req,
                    internal_messages.clone(),
                    request_id,
                    created,
                    cancel_token.clone(),
                )
                .await;
            } else {
                return Err(ApiError(crate::error::SwarmError::NoModelLoaded));
            }
        }

        // Priority 2: Forward to a peer that hosts shards for this model.
        // That peer can handle inference locally or build its own pipeline.
        if !is_forwarded {
            if let Some(peer) =
                find_peer_with_model(&state.shared_state, &req.model, req.keep_asked())
                    .map_err(ApiError)?
            {
                tracing::info!(
                    request_id = %request_id,
                    peer_url = %peer.url,
                    cold_loads = peer.load.cold_loads(),
                    "Forwarding request to peer"
                );
                let auth = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok());
                return forward_to_peer(&peer, &req, req.stream, auth).await;
            }
        }

        // Cloud provider fast-path: if the model matches a configured cloud provider,
        // route immediately without cold-start waiting. Cloud models are never local.
        if let Some(response) = try_cloud_proxy(&state, &req, is_forwarded).await? {
            return Ok(response);
        }

        // Fast-reject: if the model has no manifest but other models ARE registered,
        // and no connected peer advertises it, the user likely mistyped. Return
        // ModelNotAvailable immediately instead of wasting 10 seconds on
        // cold-start polling. Otherwise fall through to the cold-start wait (the
        // node may still be starting up, or learning the swarm's manifests).
        {
            let model_id = crate::types::ModelId(req.model.clone());
            if let Some(err) = state.shared_state.reject_if_unknown_model(&model_id) {
                return Err(ApiError(err));
            }
        }

        // Cold-start wait: shard announcements may still be propagating.
        // Poll for up to 10 seconds (30 while this node has just joined)
        // before giving up. The semaphore bounds how many requests POLL at
        // once, and only that: its permit is given back when the poll ends,
        // before the request is dispatched or forwarded. Held across the
        // dispatch, a request not streamed kept it for its whole reply, and a
        // sixth request in a restart's first seconds was answered "not found"
        // at once (pre-release review, 2026-12-21).
        let found = {
            let _cold_permit = match resolver::cold_start_slot(
                &state.shared_state,
                &crate::types::ModelId(req.model.clone()),
                &COLD_START_SEMAPHORE,
            ) {
                Ok(permit) => permit,
                Err(answer) => {
                    tracing::warn!(
                        request_id = %request_id,
                        model = %req.model,
                        "Cold-start wait slots full — answering as the wait would"
                    );
                    return Err(ApiError(answer));
                }
            };
            let max_polls = COLD_START_WAIT_SECS * 2; // 500ms intervals
            let most_polls = COLD_START_WAIT_WHILE_JOINING_SECS * 2;
            let mut attempt = 0;
            loop {
                attempt += 1;
                // Past the usual wait, a node that has just joined waits on
                // while it is joining: the manifest naming the model is on its
                // way.
                if attempt > max_polls
                    && (attempt > most_polls
                        || !state.shared_state.just_joined_at(std::time::Instant::now()))
                {
                    break ColdStartFound::Nothing;
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                // Re-check distributed inference availability
                if all_shards_available(&state, &req.model) {
                    tracing::info!(
                        request_id = %request_id,
                        model = %req.model,
                        wait_ms = attempt * 500,
                        "Model became available after cold-start wait"
                    );
                    break ColdStartFound::Here;
                }
                // Re-check peer forwarding
                if !is_forwarded {
                    if let Some(peer) =
                        find_peer_with_model(&state.shared_state, &req.model, req.keep_asked())
                            .map_err(ApiError)?
                    {
                        tracing::info!(
                            request_id = %request_id,
                            peer_url = %peer.url,
                            cold_loads = peer.load.cold_loads(),
                            wait_ms = attempt * 500,
                            "Found peer after cold-start wait"
                        );
                        break ColdStartFound::Peer(peer);
                    }
                }
            }
        };
        match found {
            ColdStartFound::Here => {
                if let Some(router_tx) = &state.router_tx {
                    return dispatch_inference(
                        &state,
                        router_tx.clone(),
                        &req,
                        internal_messages.clone(),
                        request_id,
                        created,
                        cancel_token.clone(),
                    )
                    .await;
                }
            }
            ColdStartFound::Peer(peer) => {
                let auth = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok());
                return forward_to_peer(&peer, &req, req.stream, auth).await;
            }
            ColdStartFound::Nothing => {}
        }

        // Cloud provider fallback: proxy to configured cloud provider if model matches
        if let Some(response) = try_cloud_proxy(&state, &req, is_forwarded).await? {
            return Ok(response);
        }

        return Err(ApiError(
            state
                .shared_state
                .no_route_error(&crate::types::ModelId(req.model.clone())),
        ));
    }

    // Past every cloud-provider and peer-forwarding path, so this request is
    // being answered by a model on this machine.
    if let Some(err) = reject_unsupported_local_options(&req) {
        return Err(ApiError(err));
    }

    let params = req.to_sampling_params();

    // Fast path: if we have a complete local split model (all layers), generate directly.
    // This avoids the distributed pipeline overhead (per-token segment coordination,
    // activation serialization, mutex per token). ~5-10x faster for local inference.
    // Uses the pre-computed is_complete flag — no model mutex needed.
    // Look up by the REQUESTED model ID, not just the first entry.
    // NOTE: prompt is built inside split_*_response using the model's own chat template,
    // avoiding template mismatch (e.g. `<|assistant|>` prefix leak) and the unnecessary
    // loaded_model_info.read().await before the split path.
    let requested_mid = crate::types::ModelId(req.model.clone());
    // One predicate for both API surfaces — see `SharedState::local_fast_path_for`.
    // The override rides in because this branch decides whether the request ever
    // reaches the router, which is the only reader of it.
    // A LoRA request or one with a picture never takes this fast path: it runs
    // the whole-model `Generate`, which has neither, so the reply would be the
    // base model's (FUTURE_WORK #110) or about a picture it was never shown
    // (#115 (2a)). The router plans it as one local segment instead.
    let has_local_split_model = state.shared_state.local_fast_path_for(
        &requested_mid,
        req.route_plan_override().as_ref(),
        req.keep_asked(),
        crate::inference::pipeline::FastPathNeeds::of(
            &internal_messages,
            req.lora_adapter.as_deref(),
        ),
    );

    if has_local_split_model {
        // Echo the model the client actually requested (`req.model`), NOT the
        // manifest's display name — they can diverge (e.g. id
        // `qwen2.5-0.5b-instruct-fp16` vs name `qwen2.5-0.5b-instruct`), and an
        // OpenAI-compatible client/router that re-routes on the response `model`
        // field must see back what it sent. (Anthropic already echoes verbatim.)
        if req.stream {
            return Ok(split_stream_response(
                state,
                request_id,
                created,
                req.model.clone(),
                internal_messages.clone(),
                params,
                requested_mid.clone(),
                req.offered_tools(),
                req.template_vars.clone(),
                req.extras
                    .get("stream_options")
                    .and_then(|v| v.get("include_usage"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                req.keep_asked(),
                req.requested_by,
                req.route_plan_override(),
            )
            .await
            .into_response());
        } else {
            return split_non_stream_response(
                state,
                request_id,
                created,
                req.model.clone(),
                internal_messages.clone(),
                params,
                requested_mid.clone(),
                req.offered_tools(),
                req.template_vars.clone(),
                req.keep_asked(),
                req.requested_by,
                req.route_plan_override(),
            )
            .await;
        }
    }

    // Distributed inference: network covers all layers across multiple nodes.
    let peers_have_shards = all_shards_available(&state, &req.model)
        || state.shared_state.config.inference.shard_range.is_some();
    if peers_have_shards {
        if let Some(router_tx) = &state.router_tx {
            return dispatch_inference(
                &state,
                router_tx.clone(),
                &req,
                internal_messages.clone(),
                request_id,
                created,
                cancel_token.clone(),
            )
            .await;
        }
    }

    // Nothing here or in the swarm covers this model. The router is where that
    // is REFUSED — `InsufficientCapacity`, a 503 with a hint — and it owns the
    // in-process executor as well as the distributed pipeline, streaming or
    // not, so both forms of the request go through it and get the same answer.
    //
    // Until 2026-09-01 the streaming form skipped the router for the legacy
    // in-process `stream_response`, which has no model loaded on any node that
    // reaches this point and which reported its failure as the model choosing
    // to stop: a 200, an empty assistant delta, `finish_reason: "stop"`,
    // `[DONE]`. The identical non-streaming request answered 503 "Not enough
    // peers have the shards needed for this model" (gotcha #433). Whether a
    // client heard the reason depended on whether it asked to stream.
    // A client going away stops the work on both forms: the stream's SSE loop
    // sets the cancel flag, and `api::submit_to_router` does for the other.
    if let Some(router_tx) = &state.router_tx {
        return dispatch_inference(
            &state,
            router_tx.clone(),
            &req,
            internal_messages.clone(),
            request_id,
            created,
            cancel_token.clone(),
        )
        .await;
    }

    // No router at all — a test harness or a build without one. The in-process
    // executor's own stream is all that is left, and it now reports a failure
    // as one rather than as a stop. It applies no LoRA adapter, so a request
    // naming one is refused below rather than answered by the base model (#110).
    if req.stream && req.lora_adapter.is_none() {
        // Uses loaded_model_info first; falls back to GGUF header on disk for
        // distributed-only nodes that have no local model but do have the probe.
        let prompt = {
            let (tmpl, bos, eos) = super::resolve_chat_template(&state, &req.model).await;
            let tool_defs = req.tool_definitions();
            chat_template::build_prompt(
                &internal_messages,
                tmpl.as_deref(),
                &bos,
                &eos,
                Some(req.model.as_str()),
                tool_defs.as_deref(),
                req.template_vars.as_ref(),
            )
        };
        // Echo `req.model` (the requested id), not the manifest display name —
        // consistent with the split fast path and `router_inference` above.
        Ok(stream_response(
            state,
            request_id,
            created,
            req.model.clone(),
            prompt,
            params,
        )
        .await
        .into_response())
    } else {
        Err(crate::error::ApiError(
            crate::error::SwarmError::ServiceUnavailable(
                "Inference router not available".to_string(),
            ),
        ))
    }
}

/// How a model is served from this node's point of view: `local` when every
/// shard is here, `hybrid` when some are, `network` when none are.
///
/// Derived from shard possession. It previously came from `loaded_model_info`,
/// the most-recently-loaded singleton, which made the flag effectively inverted:
/// a tester saw four completely-held models reported `network` while the only
/// partially-held one (2/8) was reported `local`, because it was the last one
/// touched. Clients pick models by this field to avoid network round trips, so
/// wrong is worse than absent. `hybrid` is reported honestly rather than being
/// rounded to `local` — holding some shards is not the same as being able to
/// answer alone.
fn owned_by_for(state: &AppState, model_id: &str) -> String {
    crate::api::model_source_for(&state.shared_state, model_id).to_string()
}

/// The context a model's manifest says it declares — what a node with no header
/// for it knows (#189). `None` from a manifest an older node published.
fn context_from_manifest(shared: &crate::daemon::SharedState, model_id: &str) -> Option<usize> {
    shared
        .model_registry
        .get_manifest(&crate::types::ModelId(model_id.to_string()))
        .and_then(|m| m.context_length)
        .map(|c| c as usize)
}

/// Could another computer take part in a request for `model_id`: is one that
/// holds any part of it connected and inside the request's scope
/// (`pool::scope::request_scope` — a model kept on this computer, or private
/// mode, narrows it)? Without one, a prompt this node's memory refuses has
/// nowhere to go: the re-plan after that refusal splits the model across
/// holders only.
fn another_holder_could_take_part(shared: &crate::daemon::SharedState, model_id: &str) -> bool {
    let id = crate::types::ModelId(model_id.to_string());
    let Some(manifest) = shared.model_registry.get_manifest(&id) else {
        return false;
    };
    // `/v1/models` describes the model to every caller, so it asks the scope
    // of a request that carries no instruction of its own (#251 (2b)).
    let scope = crate::pool::scope::request_scope(shared, &id, crate::types::KeepAsked::Unasked);
    let local = shared.identity.node_id();
    manifest.shards.iter().any(|s| {
        let shard = crate::types::ShardId {
            model_id: id.clone(),
            index: s.index,
        };
        shared.model_registry.shard_holders(&shard).iter().any(|h| {
            h != local
                && shared.connected_node_ids.contains(h)
                && scope.as_ref().is_none_or(|allowed| allowed.contains(h))
        })
    })
}

/// The longest conversation some route this node can reach serves for
/// `model_id`, where `own` is what this node serves (field report 2026-12-11:
/// `/v1/models` said 8192, this node's own cap, while the peer that answered
/// served 32768 — and a peer capped BELOW this node's figure would refuse what
/// it promised). For each part, the most any computer holding it serves — this
/// node `own`, a connected peer in scope what it advertises
/// (`SharedState::peer_served_context`; one that says nothing, an older build,
/// counts as `own`) — and the least of those over the parts, since a reply
/// passes through every part. `None` where no part has a reachable holder.
fn context_reachable_holders_serve(
    shared: &crate::daemon::SharedState,
    model_id: &str,
    own: usize,
) -> Option<usize> {
    use crate::inference::scheduler::served_context::{parts_in_reach, Holder};
    let id = crate::types::ModelId(model_id.to_string());
    // Described to every caller alike, so asked as a request that carries no
    // instruction of its own, as `another_holder_could_take_part` asks — and
    // over the reach a request is planned with (`served_context`, #590).
    let parts = parts_in_reach(shared, &id, crate::types::KeepAsked::Unasked)?;
    served_along_the_best_route(
        parts.into_iter().map(|part| {
            part.holders
                .into_iter()
                .map(|h| match h {
                    Holder::Here => Some(own),
                    Holder::Peer(served) => served,
                })
                .collect::<Vec<_>>()
        }),
        own,
    )
}

/// [`context_reachable_holders_serve`]'s rule over what each part's reachable
/// holders serve (`None`: a holder that has not said, counted as `own`): the
/// least, over the parts that have a holder, of the most any of them serves.
fn served_along_the_best_route(
    parts: impl Iterator<Item = Vec<Option<usize>>>,
    own: usize,
) -> Option<usize> {
    parts
        .filter_map(|holders| {
            holders
                .into_iter()
                .map(|served| served.unwrap_or(own))
                .max()
        })
        .min()
}

/// The context a model has HERE: the declared figure (already capped by the
/// owner's override), lowered to what this node's memory holds — but only
/// while no other computer could take part, since a prompt longer than this
/// node holds is then refused rather than split (FUTURE_WORK #252 (1)). Never
/// raised: a processor's budget can hold far more positions than the model was
/// trained for.
fn context_served_here(
    declared: Option<usize>,
    fits_here: Option<usize>,
    another_holder_could_take_part: bool,
) -> Option<usize> {
    let declared = declared?;
    Some(match fits_here {
        Some(fits) if !another_holder_could_take_part => declared.min(fits),
        _ => declared,
    })
}

/// The context `model_id`'s header in `model_dir` declares, as far as this engine
/// runs the model (`split::attends_everything_up_to`), cached once read.
/// Unknown is not remembered: a header may still arrive — fetched for a render
/// (#580) or downloaded — and the manifest's figure only stands in for it until
/// then. It was remembered, so a model first listed before its header landed
/// kept the stand-in until a restart (the sibling rule:
/// `engine_drafter::vocabulary_matches`).
fn declared_context(model_dir: &std::path::Path, model_id: &str) -> Option<usize> {
    use std::sync::OnceLock;
    static DECLARED: OnceLock<dashmap::DashMap<String, usize>> = OnceLock::new();
    let cache = DECLARED.get_or_init(dashmap::DashMap::new);
    if let Some(hit) = cache.get(model_id).map(|hit| *hit) {
        return Some(hit);
    }
    let read = (|| {
        let header = model_dir.join(crate::model::shard::HEADER_FILENAME);
        let file = std::fs::File::open(header).ok()?;
        let mut reader = std::io::BufReader::new(file);
        let ct = candle_core::quantized::gguf_file::Content::read(&mut reader).ok()?;
        let arch = crate::inference::split::gguf_arch_str(&ct);
        ct.metadata
            .get(&format!("{arch}.context_length"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| crate::inference::split::attends_everything_up_to(&ct, v as usize))
    })();
    if let Some(context) = read {
        cache.insert(model_id.to_string(), context);
    }
    read
}

/// Longest conversation this node will serve for `model_id`, or `None` when its
/// declared context cannot be read.
///
/// The DECLARED value lives only in the model's GGUF header, so this reads it —
/// cached, because `/v1/models` is polled by clients on a timer and a header
/// read per model per poll would be pure waste. A model whose header is not on
/// disk (a network-only model this node has never fetched) falls back to the
/// context its manifest carries; `None` only when neither says, because a
/// guessed context is worse than an absent one.
///
/// **Only the declared value is cached, and the cap is applied per call.** The
/// override is user-settable while the node runs, so caching the effective
/// figure would pin whatever it was at first poll. And the override must be read
/// from the live config here rather than from
/// `split::MAX_SEQ_LEN_OVERRIDE`: that process-global belongs to the WORKER and
/// is set when a worker spawns, so in the daemon it is always 0. Reading it
/// reported 4096 on a node explicitly configured for 32768 — measured, and
/// exactly the user who had already hit this problem once.
///
/// **While the model is loaded here and nobody else could take part, the
/// figure is what this node's memory holds** ([`context_served_here`]): a
/// tester's 12 GB card held about 5,100 positions of Qwen3-14B while this
/// said 8,192, and a client learned the difference only from refused requests
/// (field report #035). With no worker loaded, the declared figure stands.
pub(crate) fn max_model_len_for(state: &AppState, model_id: &str) -> Option<usize> {
    let declared = declared_context(&state.model_dir(model_id), model_id);
    // No header here — a model only peers hold, the swarm's main use: the
    // context its holders declare in the manifest they gossip (FUTURE_WORK
    // #189; OpenClaw assumed 128k on `null` and its agent turns were refused).
    // Read on every call, never cached: it can arrive after the first poll.
    let declared = declared.or_else(|| context_from_manifest(&state.shared_state, model_id));
    let override_cap = state
        .shared_state
        .cfg()
        .inference
        .max_seq_len_override
        .map(|v| v as usize);
    // What a route this node can reach serves, never this node's own cap
    // alone — a model is usually served by its holders (field report
    // 2026-12-11), and never past what the model declares.
    let declared = declared.map(|d| {
        let own = crate::inference::split::effective_context_length_with(d, override_cap);
        context_reachable_holders_serve(&state.shared_state, model_id, own)
            .map_or(own, |served| served.min(d))
    });
    // The cheap question first: a peer walk only for a model loaded here.
    let fits_here = state
        .shared_state
        .model_process_pool
        .context_fits(&crate::types::ModelId(model_id.to_string()));
    let shared_elsewhere =
        fits_here.is_some() && another_holder_could_take_part(&state.shared_state, model_id);
    context_served_here(declared, fits_here, shared_elsewhere)
}

/// GET /v1/models
///
/// Lists models usable for inference. A model is usable when all its layers
/// are covered by at least one node in the network — no single node needs
/// the full shard set. Models still propagating across the network (some
/// layers uncovered) are excluded here but visible in the admin dashboard.
pub async fn list_models(State(state): State<AppState>) -> Json<ModelListResponse> {
    let mut data = vec![];
    let mut seen = std::collections::HashSet::new();

    // Use cached model info (lock-free, no executor contention)
    if let Some(info) = state.shared_state.loaded_model_info.read().await.as_ref() {
        seen.insert(info.name.clone());
        let slug = crate::types::slugify_model_name(&info.name);
        seen.insert(slug.clone());

        // Find the registry manifest for this model so we can use its canonical ID
        // and mark it as seen (prevents duplicates in section 2).
        let manifest = state
            .shared_state
            .model_registry
            .resolve_manifest_by_name(&info.name);

        let model_id = if let Some(ref m) = manifest {
            seen.insert(m.id.0.clone());
            m.id.0.clone()
        } else {
            slug
        };

        // Try to use the manifest's publish date; fall back to the registry's
        // local-load timestamp if available; only fall back to 0 if neither.
        // Returning Utc::now() per call (the prior behaviour) made `created`
        // change every /v1/models response, breaking client-side caches that
        // key on (id, created).
        let created = state
            .shared_state
            .model_registry
            .get_manifest(&crate::types::ModelId(model_id.clone()))
            .map(|m| m.publish_date.timestamp())
            .unwrap_or(0);
        // `owned_by` must describe shard possession, not which model happened
        // to be loaded last. See `api::count_shard_availability`.
        let owned_by = owned_by_for(&state, &model_id);
        let effective_context = max_model_len_for(&state, &model_id);
        let pictures = state
            .shared_state
            .picture_support(&crate::types::ModelId(model_id.clone()));
        data.push(ModelInfo::new(
            model_id,
            created,
            owned_by,
            effective_context,
            pictures,
        ));
    }

    // Include models from the registry if all layers are covered network-wide
    for manifest in state.shared_state.model_registry.models() {
        let id = manifest.id.0.clone();
        if seen.contains(&id) {
            continue;
        }
        // Every request for a family this build refuses is a 400, however many
        // peers hold its parts (#117) — and so is every request for a model
        // whose header here says it is an embedding model (field report
        // 2026-10-15), which a client would otherwise offer as a chat model.
        if crate::inference::split::ModelArch::manifest_architecture_is_refused(
            &manifest.architecture,
        ) || state.shared_state.refused_model(&manifest.id).is_some()
        {
            continue;
        }
        // Offered only while a computer this node is connected to holds each
        // part — the same models the 404's list names and `auto` picks from.
        if state
            .shared_state
            .model_registry
            .model_is_servable(&crate::types::ModelId(id.clone()))
        {
            seen.insert(id.clone());
            let owned_by = owned_by_for(&state, &id);
            let effective_context = max_model_len_for(&state, &id);
            data.push(ModelInfo::new(
                id,
                manifest.publish_date.timestamp(),
                owned_by,
                effective_context,
                state.shared_state.picture_support(&manifest.id),
            ));
        }
    }

    Json(ModelListResponse {
        object: "list",
        data,
    })
}

/// POST /v1/embeddings — OpenAI-compatible embeddings endpoint.
///
/// Not available locally. Use a cloud provider or a dedicated embedding model.
///
/// **`state.local_embedders` is NOT the thing to wire in here**, however much
/// the name suggests it. `LocalEmbedder` holds only `token_embd.weight` — it
/// maps a token id to its row of the embedding table, which is the first step
/// of a forward pass and exists so a privacy-mode node can embed before handing
/// activations to a peer. An embeddings API is expected to return a *pooled
/// representation of the whole input* from a model trained for retrieval, and
/// per-token lookup rows are not that. Returning them would produce
/// correctly-shaped vectors that quietly rank nothing usefully — worse than an
/// honest 503, because nothing about the response would look wrong.
///
/// (The older note here blamed subprocess isolation. That is not the binding
/// reason: `local_embedders` runs in-process. The reason is that this node has
/// no embedding model, only a language model's input table.)
pub async fn embeddings(
    State(_state): State<AppState>,
    crate::api::server::JsonBody(_req): crate::api::server::JsonBody<EmbeddingRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // 501, not 503: inference runs in worker subprocesses in every supported
    // configuration, so this is not "not right now" — waiting cannot make it
    // work, and a 503 has retry-on-5xx clients re-sending forever while
    // monitoring reads a missing feature as this node being unwell.
    Err(ApiError(crate::error::SwarmError::NotImplemented(
        "this build does not serve embeddings — inference runs in worker \
         subprocesses. Point embeddings at a cloud provider configured in \
         Settings, or use a dedicated embedding service."
            .into(),
    )))
}

/// GET /v1/status — SwarmLLM extension endpoint
/// Pull THIS node's peer id out of one of its own listen addresses.
///
/// Every entry in `listen_multiaddrs` is terminated with `/p2p/<local peer id>`
/// (see `.claude/rules/arch-state-and-config.md`), so the id is the last such segment —
/// **not the first**. A relay-circuit address carries two:
///
/// ```text
/// /ip4/1.2.3.4/tcp/8810/p2p/<RELAY>/p2p-circuit/p2p/<US>
/// ```
///
/// Reading the first would report the relay's identity as our own, and hand an
/// anchor operator a bootstrap address pointing at somebody else's node. Both
/// forms appear on a real node at the same time, so this is not a rare case.
///
/// `None` rather than a guess when the address carries no peer id at all.
fn local_peer_id_from_multiaddr(addr: &str) -> Option<String> {
    let tail = addr.rsplit("/p2p/").next()?;
    // `rsplit` yields the whole string when the separator is absent, and a
    // trailing separator yields "". Neither is a peer id.
    (!tail.is_empty() && !tail.contains('/')).then(|| tail.to_string())
}

pub async fn status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let info = state.shared_state.loaded_model_info.read().await;
    let local_model = info.is_some();
    let model_name = info.as_ref().map(|i| i.name.clone()).unwrap_or_default();
    drop(info);

    // Count network-available models from peers, as their parts lists
    // recorded (#91 (2j); a capability carries none). The peers are collected
    // first: no guard of the peer registry is held while the model registry
    // is read.
    let peers: Vec<crate::types::NodeId> = state
        .shared_state
        .peer_registry
        .iter()
        .map(|entry| entry.key().clone())
        .collect();
    let mut network_models: Vec<String> = peers
        .iter()
        .flat_map(|peer| state.shared_state.model_registry.models_held_by(peer))
        .map(|model| model.0)
        .collect();
    network_models.sort();
    network_models.dedup();

    // `model_loaded` only ever meant "this node has *a* model loaded" — it is
    // derived from a singleton and says nothing about the model you asked for,
    // or about one still downloading. Reported 2026-07-29 by a user who saw
    // `model_loaded: true` while shards were still arriving, trusted it, and
    // got "No node available for layer 3". The field is kept for compatibility;
    // `models_downloading` is the honest signal for readiness.
    let mut models_downloading = Vec::new();
    for entry in state.shared_state.models.acquisition_progress.iter() {
        let st = entry.value();
        if matches!(
            st.state,
            crate::model::acquisition::AcquisitionState::Downloading
                | crate::model::acquisition::AcquisitionState::AwaitingManifest
        ) {
            models_downloading.push(serde_json::json!({
                "model": st.model_id.0,
                "downloaded_shards": st.downloaded_shards,
                "total_shards": st.total_shards,
                "state": match st.state {
                    crate::model::acquisition::AcquisitionState::AwaitingManifest => "awaiting_manifest",
                    _ => "downloading",
                },
            }));
        }
    }
    models_downloading.sort_by(|a, b| a["model"].as_str().cmp(&b["model"].as_str()));

    // `docs/NETWORKING.md` tells anyone setting up an anchor to read their peer
    // id with `swarmllm status | grep -i "peer id"`, and this payload did not
    // contain one, so that step silently produced nothing — on the one path
    // where getting it wrong means no other node can bootstrap.
    //
    // Taken from `listen_multiaddrs`, whose entries are each terminated with
    // `/p2p/<local peer id>` (see `.claude/rules/arch-state-and-config.md`), rather than
    // derived separately: two sources for one identity is how they come to
    // disagree. Absent rather than wrong when the swarm has not finished
    // binding and the list is still empty.
    let peer_id = state
        .shared_state
        .listen_multiaddrs
        .load()
        .iter()
        .find_map(|a| local_peer_id_from_multiaddr(a));

    Json(serde_json::json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "model_loaded": local_model,
        "model_name": model_name,
        "network_models": network_models,
        // Non-empty means shards are still arriving: models listed here are NOT
        // ready to serve, regardless of `model_loaded`.
        "models_downloading": models_downloading,
        "peers": state.shared_state.peer_registry.len(),
        "node_id": state.shared_state.identity.node_id().to_string(),
        "peer_id": peer_id,
        // What this machine is computing RIGHT NOW: every resident worker,
        // with the requests it has in flight. A worker still busy for a client
        // that has gone used to be visible only in `ps` (gotcha #445).
        "workers": state.shared_state.model_process_pool.worker_summaries(),
        // What it is putting on the wire. THIS is the payload `swarmllm status`
        // reads — a third stats surface beside `/api/admin/stats` and the
        // WebSocket tick, and the one a user is told to run when they are
        // asking whether SwarmLLM is what is saturating their connection.
        // Added here after the figure reached the other two and the CLI printed
        // nothing, because `describe_traffic` was tested against a hand-made
        // object and the wiring never was.
        "network_traffic": crate::api::metrics::network_traffic_json(&state.shared_state),
        // Whether other computers run this node's requests — `swarmllm status`
        // prints why when they do not (`cli::status::describe_swarm_use`).
        "swarm_use": state.shared_state.swarm_use_json(),
        // Can other computers connect here directly (`SharedState::reachability_json`).
        "reachability": state.shared_state.reachability_json(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The header is folded into the request (#251 (2b)), so every path below
    /// reads one answer; a value that cannot be read is a 400, never ignored;
    /// a misspelt body key is refused; and the field is never serialized, so
    /// the cloud passthrough cannot forward it.
    #[test]
    fn the_keep_instruction_reaches_the_request_and_never_a_provider() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let header = |v: &str| {
            let mut h = axum::http::HeaderMap::new();
            h.insert(crate::api::keep_here::HEADER, v.parse().unwrap());
            h
        };
        let mut req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.keep_asked(), crate::types::KeepAsked::Unasked);
        assert!(validate_chat_request(&mut req, &header("true")).is_ok());
        assert_eq!(req.keep_asked(), crate::types::KeepAsked::OnThisComputer);
        assert!(serde_json::to_value(&req)
            .unwrap()
            .get("swarmllm")
            .is_none());

        let mut req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert!(matches!(
            validate_chat_request(&mut req, &header("maybe")),
            Err(ApiError(crate::error::SwarmError::Validation(_)))
        ));

        let typo = r#"{"model":"m","messages":[],"swarmllm":{"keep_on_this_computr":true}}"#;
        assert!(serde_json::from_str::<ChatCompletionRequest>(typo).is_err());
    }

    /// A caller's `chat_template_kwargs` and `reasoning_effort` become the
    /// template's variables at the door (#391) — the only writer, so every
    /// path renders one answer — and stay in `extras` exactly as sent, so a
    /// cloud provider is still handed them. A malformed one is a 400.
    #[test]
    fn template_variables_are_settled_at_the_door_and_still_forwarded() {
        let parse = |extra: &str| -> ChatCompletionRequest {
            serde_json::from_str(&format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            ))
            .unwrap()
        };
        let none = axum::http::HeaderMap::new();
        let thinking = |req: &ChatCompletionRequest| {
            req.template_vars
                .as_ref()
                .and_then(|v| v.0.get("enable_thinking").cloned())
        };

        let mut req = parse(r#","chat_template_kwargs":{"enable_thinking":false}"#);
        assert!(validate_chat_request(&mut req, &none).is_ok());
        assert_eq!(thinking(&req), Some(serde_json::json!(false)));
        let forwarded = serde_json::to_value(&req).unwrap();
        assert_eq!(
            forwarded["chat_template_kwargs"],
            serde_json::json!({"enable_thinking": false})
        );
        assert!(forwarded.get("template_vars").is_none());

        let mut req = parse(r#","reasoning_effort":"none""#);
        assert!(validate_chat_request(&mut req, &none).is_ok());
        assert_eq!(thinking(&req), Some(serde_json::json!(false)));
        assert_eq!(
            serde_json::to_value(&req).unwrap()["reasoning_effort"],
            "none"
        );

        let mut req = parse("");
        assert!(validate_chat_request(&mut req, &none).is_ok());
        assert!(req.template_vars.is_none());

        let mut req = parse(r#","chat_template_kwargs":"enable_thinking=false""#);
        assert!(matches!(
            validate_chat_request(&mut req, &none),
            Err(ApiError(crate::error::SwarmError::Validation(_)))
        ));
    }

    /// The field report of 2026-12-11, at the door: `top_k`, `min_p`,
    /// `repetition_penalty` and `seed` reach the sampling parameters the reply
    /// is drawn with (they were accepted and dropped), stay in `extras` for a
    /// cloud provider, and a value no sampler can apply is a 400 naming it.
    #[test]
    fn the_sampling_knobs_reach_the_draw_or_are_refused_by_name() {
        let parse = |extra: &str| -> ChatCompletionRequest {
            serde_json::from_str(&format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
            ))
            .unwrap()
        };
        let none = axum::http::HeaderMap::new();
        let settled = |extra: &str| {
            let mut req = parse(extra);
            validate_chat_request(&mut req, &none)
                .map(|()| req.to_sampling_params())
                .map_err(|ApiError(e)| e)
        };

        let p = settled(r#","top_k":1,"min_p":0.05,"repetition_penalty":1.3,"seed":42"#).unwrap();
        assert_eq!(p.top_k, 1);
        assert_eq!(p.min_p, 0.05);
        assert_eq!(p.repetition_penalty, 1.3);
        assert_eq!(p.seed, Some(42));
        assert!(p.carries_extras());

        // Left out (or null): the defaults, nothing carried.
        let p = settled("").unwrap();
        assert_eq!(p.top_k, DEFAULT_TOP_K);
        assert!(!p.carries_extras());
        let p = settled(r#","seed":null,"min_p":null"#).unwrap();
        assert!(!p.carries_extras());
        // vLLM's "no top-k": -1 and 0.
        assert_eq!(settled(r#","top_k":-1"#).unwrap().top_k, 0);
        assert_eq!(settled(r#","top_k":0"#).unwrap().top_k, 0);
        // A negative seed is its 64 bits.
        assert_eq!(settled(r#","seed":-1"#).unwrap().seed, Some(u64::MAX));

        for bad in [
            r#","top_k":-2"#,
            r#","top_k":1.5"#,
            r#","min_p":2"#,
            r#","min_p":-0.1"#,
            r#","repetition_penalty":0"#,
            // Above 0 as written, exactly 0 as the f32 the sampler divides by.
            r#","repetition_penalty":1e-46"#,
            r#","repetition_penalty":-1"#,
            r#","repetition_penalty":11"#,
            r#","seed":"abc""#,
        ] {
            let field = bad.split('"').nth(1).unwrap();
            match settled(bad) {
                Err(crate::error::SwarmError::Validation(m)) => {
                    assert!(m.contains(field), "{bad}: {m}")
                }
                other => panic!("{bad} must be a 400 naming {field}, got {other:?}"),
            }
        }

        // Still forwarded to a cloud provider exactly as sent.
        let mut req = parse(r#","top_k":20,"seed":7"#);
        assert!(validate_chat_request(&mut req, &none).is_ok());
        let forwarded = serde_json::to_value(&req).unwrap();
        assert_eq!(forwarded["top_k"], 20);
        assert_eq!(forwarded["seed"], 7);
        assert!(forwarded.get("settled_sampling").is_none());
        // Nor with a choice the caller did not make (2026-12-22): current
        // Claude models refuse our 0.7 and 0.9.
        assert!(forwarded.get("temperature").is_none());
        assert!(forwarded.get("top_p").is_none());
        let here = req.to_sampling_params();
        assert_eq!((here.temperature, here.top_p), (0.7, 0.9));
        // Nor any other field the caller left out: only what was sent (#665).
        let keys = |req: &ChatCompletionRequest| {
            let sent = serde_json::to_value(req).unwrap();
            let mut keys: Vec<String> = sent.as_object().unwrap().keys().cloned().collect();
            keys.sort();
            keys
        };
        assert_eq!(keys(&parse("")), ["messages", "model", "stream"]);
        let chosen = r#","logprobs":true,"presence_penalty":0.5,"stop":"x","max_tokens":9"#;
        assert_eq!(
            keys(&parse(chosen)),
            [
                "logprobs",
                "max_tokens",
                "messages",
                "model",
                "presence_penalty",
                "stop",
                "stream"
            ]
        );
    }

    /// Our own ceiling on a reply is for the models we run: a cloud model's is
    /// its provider's to state, so the door lets a larger budget through and
    /// every local path refuses it (#665). Zero is no budget for anyone.
    #[test]
    fn a_reply_budget_over_ours_is_refused_only_by_a_model_run_here() {
        let none = axum::http::HeaderMap::new();
        let over = crate::api::DEFAULT_MAX_TOKENS + 1;
        for field in ["max_tokens", "max_completion_tokens"] {
            let mut req = chat_json(serde_json::json!({ field: over }));
            assert!(validate_chat_request(&mut req, &none).is_ok());
            let err = reject_unsupported_local_options(&req).expect("refused here");
            assert!(err.to_string().contains("max_tokens"), "{err}");
            let mut req = chat_json(serde_json::json!({ field: 0 }));
            assert!(validate_chat_request(&mut req, &none).is_err());
        }
        let req = chat_json(serde_json::json!({ "max_tokens": over - 1 }));
        assert!(reject_unsupported_local_options(&req).is_none());
    }

    /// A LoRA adapter id is a plain name — it names a file under the adapter
    /// directory — so a path is refused before anything is routed.
    #[test]
    fn a_lora_adapter_id_must_be_a_plain_name() {
        let body = |id: &str| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"lora_adapter":"{id}"}}"#
            )
        };
        for bad in ["../../etc/passwd", "a/b", ".hidden", ""] {
            let mut req: ChatCompletionRequest = serde_json::from_str(&body(bad)).unwrap();
            assert!(
                validate_chat_request(&mut req, &axum::http::HeaderMap::new()).is_err(),
                "{bad:?} must be refused"
            );
        }
        let mut req: ChatCompletionRequest = serde_json::from_str(&body("coder-v1")).unwrap();
        assert!(validate_chat_request(&mut req, &axum::http::HeaderMap::new()).is_ok());
    }

    /// A model only peers hold has no header here, and reported
    /// `max_model_len: null` — OpenClaw then assumed 128k and its agent turns
    /// were refused (#189). The context its manifest carries answers instead;
    /// a manifest an older node published says nothing, and neither do we.
    #[test]
    fn a_model_held_only_by_peers_reports_the_context_its_manifest_declares() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let manifest = |id: &str, ctx: Option<u32>| crate::types::ModelManifest {
            id: crate::types::ModelId(id.into()),
            name: id.into(),
            architecture: crate::types::ModelArchitecture::Llama,
            num_layers: 22,
            num_params_billions: 1.1,
            quantization: crate::types::Quantization::Q4KM,
            total_size_bytes: 1024,
            shard_count: 1,
            shards: vec![],
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: crate::types::NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: ctx,
            header: None,
        };
        state
            .model_registry
            .register_manifest(manifest("told", Some(2048)));
        state
            .model_registry
            .register_manifest(manifest("older", None));
        assert_eq!(super::context_from_manifest(&state, "told"), Some(2048));
        assert_eq!(super::context_from_manifest(&state, "older"), None);
        assert_eq!(super::context_from_manifest(&state, "unheard-of"), None);
    }

    /// A header not here yet is not remembered as missing: once it arrives,
    /// its declared context is read (a model listed off its manifest, then
    /// fetched) — for Qwen4 the part of it a worker serves, or a client sizes
    /// its conversation by a figure that is then refused.
    #[test]
    fn a_header_that_arrives_later_is_read_then() {
        use candle_core::quantized::gguf_file::{self, Value};
        let cases = [
            ("llama", "llama.context_length", 4096),
            ("qwen4exp", "qwen4exp.context_length", 2048),
        ];
        for (arch, key, served) in cases {
            let dir = tempfile::tempdir().unwrap();
            let id = format!("{arch}-declared-context-arrives-later");
            assert_eq!(super::declared_context(dir.path(), &id), None);
            let md = [
                ("general.architecture", Value::String(arch.into())),
                (key, Value::U32(4096)),
                ("qwen4exp.attention.indexer.top_k", Value::U32(2048)),
            ];
            let refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
            let header = dir.path().join(crate::model::shard::HEADER_FILENAME);
            let mut file = std::fs::File::create(header).unwrap();
            gguf_file::write(&mut file, &refs, &[]).unwrap();
            drop(file);
            assert_eq!(super::declared_context(dir.path(), &id), Some(served));
        }
    }

    /// Field report #035: a 12 GB card held about 5,100 positions of
    /// Qwen3-14B while `/v1/models` said 8,192, and a client learned it only
    /// from refusals. While nobody else could take part, the context reported
    /// is what this node holds; a peer that could take the rest of a longer
    /// prompt leaves the declared figure; nothing raises it past the
    /// declared one (#252 (1)).
    #[test]
    fn a_model_only_this_node_can_serve_reports_the_context_its_memory_holds() {
        assert_eq!(
            context_served_here(Some(8192), Some(5088), false),
            Some(5088)
        );
        assert_eq!(
            context_served_here(Some(8192), Some(5088), true),
            Some(8192)
        );
        assert_eq!(
            context_served_here(Some(8192), Some(200_000), false),
            Some(8192)
        );
        assert_eq!(context_served_here(Some(8192), None, false), Some(8192));
        assert_eq!(context_served_here(None, Some(5088), false), None);
    }

    /// "Could anyone else take part" counts a CONNECTED holder of any part
    /// INSIDE the request's scope: a holder we are not connected to, or one
    /// outside a model kept on this computer, cannot take a longer prompt.
    #[test]
    fn only_a_connected_holder_in_scope_could_take_part() {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        let mid = crate::types::ModelId("q14b".into());
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: mid.clone(),
                name: "q14b".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 4,
                num_params_billions: 14.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 2,
                shard_count: 2,
                shards: (0..2u32)
                    .map(|i| swarmllm_types::ShardInfo {
                        index: i,
                        layer_range: (i * 2, i * 2 + 2),
                        size_bytes: 1,
                        hash: [0u8; 32],
                        tensors: Vec::new(),
                    })
                    .collect(),
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: crate::types::NodeId([0u8; 32]),
                publish_date: chrono::Utc::now(),
                license: "MIT".into(),
                mmproj: None,
                context_length: Some(8192),
                header: None,
            });
        let shard = |i| crate::types::ShardId {
            model_id: mid.clone(),
            index: i,
        };
        let me = state.identity.node_id().clone();
        for i in 0..2 {
            state
                .model_registry
                .record_shard_holder(shard(i), me.clone());
        }
        // Held only here: nobody else.
        assert!(!another_holder_could_take_part(&state, "q14b"));
        // A peer holds one part but is not connected.
        let peer = crate::types::NodeId([9u8; 32]);
        state
            .model_registry
            .record_shard_holder(shard(1), peer.clone());
        assert!(!another_holder_could_take_part(&state, "q14b"));
        // Connected: it could take the rest of a longer prompt.
        state.connected_node_ids.insert(peer.clone());
        assert!(another_holder_could_take_part(&state, "q14b"));
        // The owner keeps the model on this computer: the peer is out of scope.
        state.keep_on_this_computer(&mid, true).unwrap();
        assert!(!another_holder_could_take_part(&state, "q14b"));
        // A model this node has no manifest for has no holders to ask.
        assert!(!another_holder_could_take_part(&state, "unheard-of"));
    }

    /// Field report 2026-12-11: `/v1/models` said 8192 (this node's cap) while
    /// the peer that served the model took 32768. Each part is served as far as
    /// its best reachable holder goes; the route as far as its weakest part.
    #[test]
    fn a_models_context_is_what_its_reachable_holders_serve() {
        let own = 8192;
        // One part, held by a peer serving 32768: the route serves 32768.
        assert_eq!(
            served_along_the_best_route([vec![Some(32768)]].into_iter(), own),
            Some(32768)
        );
        // Two parts: 32768 on one, 16384 on the other — 16384.
        assert_eq!(
            served_along_the_best_route([vec![Some(32768)], vec![Some(16384)]].into_iter(), own),
            Some(16384)
        );
        // A second holder of that part serving more lifts the route.
        assert_eq!(
            served_along_the_best_route(
                [vec![Some(32768)], vec![Some(16384), Some(32768)]].into_iter(),
                own
            ),
            Some(32768)
        );
        // A peer capped below this node's figure is what the route serves.
        assert_eq!(
            served_along_the_best_route([vec![Some(4096)]].into_iter(), own),
            Some(4096)
        );
        // A holder that has not said counts as this node's own figure, and a
        // part nobody reachable holds says nothing.
        assert_eq!(
            served_along_the_best_route([vec![None], vec![]].into_iter(), own),
            Some(own)
        );
        assert_eq!(served_along_the_best_route(std::iter::empty(), own), None);
    }

    /// OpenClaw's self-hosted discovery reads `context_length`; vLLM-style
    /// clients read `max_model_len`. Both must carry the one effective figure,
    /// and an unknown context must omit both rather than guess.
    #[test]
    fn a_model_entry_advertises_its_context_under_both_names_or_neither() {
        use crate::daemon::state::pictures::PictureSupport;
        let entry = |owned_by: &str, context, pictures| {
            serde_json::to_value(ModelInfo::new(
                "m".into(),
                0,
                owned_by.into(),
                context,
                pictures,
            ))
            .unwrap()
        };
        let known = entry("local", Some(8192), PictureSupport::Now);
        assert_eq!(known["max_model_len"], 8192);
        assert_eq!(known["context_length"], 8192);

        let unknown = entry("network", None, PictureSupport::NoReader);
        assert!(unknown.get("max_model_len").is_none());
        assert!(unknown.get("context_length").is_none());

        // OpenRouter's and llama.cpp's field, true of what works now (#709).
        assert_eq!(
            known["architecture"]["input_modalities"],
            serde_json::json!(["text", "image"])
        );
        assert_eq!(
            unknown["architecture"]["input_modalities"],
            serde_json::json!(["text"])
        );
    }

    /// **The case that matters.** A relay-circuit address carries two peer ids
    /// — the relay's, then ours — and both forms are present on a real node at
    /// the same moment. Reading the first would publish the relay's identity as
    /// this node's, so an anchor operator following `docs/NETWORKING.md` would
    /// hand out a bootstrap address pointing at somebody else.
    ///
    /// The real addresses below were taken from a live node on 2026-08-09; the
    /// two shapes resolved to the same id, which is what makes the answer
    /// trustworthy rather than merely plausible.
    #[test]
    fn peer_id_comes_from_the_last_p2p_segment_not_the_first() {
        let us = "12D3KooWC8XYvY1DKRZcCNhvKDzEf69kjuGS19shCawgQrq12JMy";
        let relay = "12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G";

        // Direct: one peer id, ours.
        assert_eq!(
            local_peer_id_from_multiaddr(&format!("/ip4/10.255.255.254/tcp/8810/p2p/{us}")),
            Some(us.to_string())
        );
        // Through a relay: two peer ids, and ours is the second.
        let circuit =
            format!("/dns4/swarmllm.duckdns.org/tcp/8810/p2p/{relay}/p2p-circuit/p2p/{us}");
        assert_eq!(
            local_peer_id_from_multiaddr(&circuit),
            Some(us.to_string()),
            "a relayed address must report OUR id, never the relay's"
        );
        assert_ne!(
            local_peer_id_from_multiaddr(&circuit),
            Some(relay.to_string())
        );
    }

    /// Absent rather than wrong: a listen address with no peer id must not
    /// produce a fragment of the address itself.
    #[test]
    fn an_address_without_a_peer_id_yields_none() {
        assert_eq!(
            local_peer_id_from_multiaddr("/ip4/192.168.1.53/tcp/8810"),
            None
        );
        assert_eq!(local_peer_id_from_multiaddr(""), None);
        // Trailing separator, nothing after it.
        assert_eq!(
            local_peer_id_from_multiaddr("/ip4/192.168.1.53/tcp/8810/p2p/"),
            None
        );
        // A circuit that has not had our id appended yet.
        assert_eq!(
            local_peer_id_from_multiaddr("/ip4/1.2.3.4/tcp/8810/p2p/12D3KooWRelay/p2p-circuit"),
            None,
            "the segment after the last /p2p/ still contains a slash"
        );
    }

    #[test]
    fn tool_call_request_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
                }
            }],
            "tool_choice": "auto"
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.tools.is_some());
        let tools = req.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "get_weather");
        assert_eq!(req.tool_choice, Some(serde_json::json!("auto")));
    }

    #[test]
    fn tool_role_message_deserializes() {
        let json = r#"{
            "role": "tool",
            "content": "{\"temperature\": 72}",
            "tool_call_id": "call_abc123"
        }"#;
        let msg: ApiChatMessage = serde_json::from_str(json).unwrap();
        assert!(matches!(msg.role, crate::types::Role::Tool));
        assert_eq!(msg.tool_call_id, Some("call_abc123".into()));
    }

    #[test]
    fn assistant_tool_calls_message_deserializes() {
        let json = r#"{
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"location\":\"NYC\"}"}
            }]
        }"#;
        let msg: ApiChatMessage = serde_json::from_str(json).unwrap();
        let tc = msg.tool_calls.unwrap();
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].id, "call_abc123");
        assert_eq!(tc[0].function.name, "get_weather");
    }

    /// The earlier call and its answer reach the PROMPT (#283).
    /// `to_chat_message` dropped `tool_calls` and `tool_call_id`, and Gemma 4's
    /// template renders an answer only beside the call it answers — so the
    /// model was never shown what its tool returned.
    #[test]
    fn an_earlier_call_and_its_answer_reach_the_prompt() {
        let json = r#"{
            "model": "gemma-4-12b-it",
            "messages": [
                {"role": "user", "content": "Weather in NYC?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "call_abc123",
                    "type": "function", "function": {"name": "get_weather",
                    "arguments": "{\"location\":\"NYC\"}"}}]},
                {"role": "tool", "tool_call_id": "call_abc123", "content": "72 and sunny"}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let messages = req.to_internal_messages().unwrap();
        let prompt = crate::inference::chat_template::build_prompt(
            &messages,
            Some(include_str!(
                "../../inference/chat_template/fixtures/gemma4_gguf_shipped.jinja"
            )),
            "<bos>",
            "<eos>",
            None,
            None,
            None,
        );
        assert!(
            prompt.contains(
                "<|tool_call>call:get_weather{location:<|\"|>NYC<|\"|>}<tool_call|>\
                 <|tool_response>response:get_weather{value:<|\"|>72 and sunny<|\"|>}<tool_response|>"
            ),
            "{prompt}"
        );
    }

    #[test]
    fn logprobs_request_fields() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 5
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.logprobs);
        assert_eq!(req.top_logprobs, Some(5));
        let params = req.to_sampling_params();
        assert!(params.logprobs);
        assert_eq!(params.top_logprobs, 5);
    }

    /// **`n` is 1 or refused, and a tool is a function or refused** (field
    /// report 2026-12-18): `n: 0`, `-1`, `1.5`, `"3"` and `true` read as "not
    /// set" and were answered once; `tools[0].type: "banana"` was read as a
    /// function.
    #[test]
    fn the_door_takes_only_n_of_one_and_only_function_tools() {
        let door = |extra: serde_json::Value| {
            validate_chat_request(&mut chat_json(extra), &axum::http::HeaderMap::new())
        };
        for n in [
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("3"),
            serde_json::json!(true),
            serde_json::json!(3),
        ] {
            let err = door(serde_json::json!({ "n": n.clone() })).expect_err(&n.to_string());
            assert!(err.0.to_string().contains("n must be 1"), "{n}: {}", err.0);
        }
        assert!(door(serde_json::json!({"n": 1})).is_ok());
        let err = door(serde_json::json!({"tools": [
            {"type": "banana", "function": {"name": "f"}}
        ]}))
        .expect_err("a banana tool");
        assert!(err.0.to_string().contains("tools[0].type"), "{}", err.0);
    }

    /// **`developer` is the system role** (field report 2026-12-18), read on
    /// chat completions as `/v1/responses` reads it, and written `system`.
    #[test]
    fn a_developer_message_is_a_system_message() {
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "developer", "content": "Be brief."},
                         {"role": "user", "content": "hi"}]
        }))
        .expect("developer is a role");
        assert!(matches!(req.messages[0].role, crate::types::Role::System));
        assert_eq!(
            serde_json::to_value(&req.messages[0].role).unwrap(),
            "system"
        );
    }

    fn chat_json(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        serde_json::from_value(body).unwrap()
    }

    /// Every documented field the field report (2026-12-12, #593/#595/#596)
    /// saw answered 200 and dropped is refused at the door, naming it.
    #[test]
    fn the_door_refuses_known_fields_it_cannot_hold_naming_them() {
        let weather = serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
            {"type": "function", "function": {"name": "calculator", "parameters": {}}}
        ]);
        for (extra, field) in [
            (serde_json::json!({"top_logprobs": 3}), "top_logprobs"),
            (
                serde_json::json!({"top_logprobs": 3, "logprobs": false}),
                "top_logprobs",
            ),
            (
                serde_json::json!({"tool_choice": "required"}),
                "tool_choice",
            ),
            (
                serde_json::json!({"tool_choice": "sometimes", "tools": weather.clone()}),
                "tool_choice",
            ),
            (
                serde_json::json!({"tools": weather.clone(),
                "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}}}),
                "tool_choice",
            ),
            (
                serde_json::json!({"parallel_tool_calls": false}),
                "parallel_tool_calls",
            ),
            (
                serde_json::json!({"parallel_tool_calls": "no", "tools": weather.clone()}),
                "parallel_tool_calls",
            ),
            (
                serde_json::json!({"functions": [{"name": "f"}], "function_call": {"name": "f"}}),
                "functions",
            ),
            (
                serde_json::json!({"function_call": "auto"}),
                "function_call",
            ),
            (
                serde_json::json!({"stream": true, "stream_options": {"include_usage": "yes"}}),
                "include_usage",
            ),
            (serde_json::json!({"modalities": ["banana"]}), "modalities"),
            (serde_json::json!({"prediction": "draft"}), "prediction"),
            (
                serde_json::json!({"prediction": {"type": "content"}}),
                "prediction",
            ),
        ] {
            let err =
                validate_known_fields(&chat_json(extra.clone())).expect_err(&extra.to_string());
            assert!(err.to_string().contains(field), "{extra}: {err}");
        }
        for extra in [
            serde_json::json!({}),
            serde_json::json!({"tools": weather.clone(), "parallel_tool_calls": false,
                "tool_choice": {"type": "function", "function": {"name": "calculator"}}}),
            serde_json::json!({"logprobs": true, "top_logprobs": 3}),
            serde_json::json!({"stream": true, "stream_options": {"include_usage": true}}),
            serde_json::json!({"modalities": ["text", "audio"]}),
            serde_json::json!({"tool_choice": "none"}),
            serde_json::json!({"prediction": {"type": "content", "content": "draft"}}),
            serde_json::json!({"prediction": {"type": "content",
                                              "content": [{"type": "text", "text": "draft"}]}}),
        ] {
            assert!(
                validate_known_fields(&chat_json(extra.clone())).is_ok(),
                "{extra}"
            );
        }
    }

    /// What no model on this machine can do, or a value only OpenAI's tiers
    /// know, is refused where the request is answered here — never on the
    /// cloud route, which has its own values (#593).
    #[test]
    fn audio_and_unknown_tiers_and_efforts_are_refused_on_this_machine() {
        for (extra, field) in [
            (serde_json::json!({"modalities": ["audio"]}), "audio"),
            (
                serde_json::json!({"modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}}),
                "audio",
            ),
            (
                serde_json::json!({"service_tier": "banana"}),
                "service_tier",
            ),
            (
                serde_json::json!({"reasoning_effort": "banana"}),
                "reasoning_effort",
            ),
            (
                serde_json::json!({"web_search_options": {}}),
                "web_search_options",
            ),
        ] {
            let err = reject_unsupported_local_options(&chat_json(extra.clone()))
                .unwrap_or_else(|| panic!("{extra} must be refused"));
            assert!(err.to_string().contains(field), "{extra}: {err}");
        }
        for extra in [
            serde_json::json!({"modalities": ["text"]}),
            serde_json::json!({"service_tier": "auto"}),
            serde_json::json!({"reasoning_effort": "low"}),
            serde_json::json!({"reasoning_effort": "none"}),
        ] {
            assert!(
                reject_unsupported_local_options(&chat_json(extra.clone())).is_none(),
                "{extra}"
            );
        }
    }

    /// A named function describes only that tool to the model — the prompt
    /// is where a local model learns its tools (#595: the reply called the
    /// other tool, and the prompt was the same size as with "auto").
    #[test]
    fn a_named_function_is_the_only_tool_the_prompt_describes() {
        let req = chat_json(serde_json::json!({
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
                {"type": "function", "function": {"name": "calculator", "parameters": {}}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "calculator"}},
            "parallel_tool_calls": false
        }));
        let offered = req.offered_tools();
        let defs = offered.definitions.expect("one tool");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0]["function"]["name"], "calculator");
        assert_eq!(offered.most_calls, Some(1));
    }

    /// A call the request requires is what the draw is held to (#710): written
    /// at the door, under a caller's own format, and never where the choice
    /// leaves the call to the model.
    #[test]
    fn a_required_call_is_what_the_reply_is_held_to() {
        let held = |extra: serde_json::Value| {
            let mut body = serde_json::json!({"tools": [
                {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
                {"type": "function", "function": {"name": "calculator", "parameters": {}}}
            ]});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let mut req = chat_json(body);
            assert!(validate_chat_request(&mut req, &axum::http::HeaderMap::new()).is_ok());
            req.to_sampling_params()
                .reply_grammar
                .map(|grammar| grammar.schema.to_string())
        };
        let named = held(serde_json::json!({
            "tool_choice": {"type": "function", "function": {"name": "calculator"}}
        }))
        .expect("a named tool is held");
        assert!(named.contains("calculator") && !named.contains("get_weather"));
        let any = held(serde_json::json!({"tool_choice": "required"})).expect("so is any of them");
        assert!(any.contains("calculator") && any.contains("get_weather"));
        assert_eq!(held(serde_json::json!({"tool_choice": "auto"})), None);
        assert_eq!(held(serde_json::json!({})), None);
        let own = held(serde_json::json!({
            "tool_choice": "required", "response_format": {"type": "json_object"}
        }))
        .expect("the caller's own format");
        assert!(!own.contains("calculator"), "{own}");
    }

    /// Asking a local model for logprobs used to answer 200 with the field
    /// simply absent — the same shape as a request that never asked. Every
    /// local path pins `token_logprobs: vec![]`, so it was never going to
    /// arrive, and a caller reading `choices[0].logprobs.content` finds
    /// nothing there with no indication why.
    #[test]
    fn asking_a_local_model_for_logprobs_is_refused_not_ignored() {
        let mut req = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![],
            temperature: None,
            top_p: None,
            max_tokens: Some(16),
            stream: false,
            stop: None,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tools: None,
            tool_choice: None,
            logprobs: false,
            top_logprobs: None,
            response_format: None,
            reply_grammar: None,
            template_vars: None,
            settled_sampling: Default::default(),
            session_id: None,
            lora_adapter: None,
            swarm_route: None,
            swarmllm: None,
            requested_by: crate::types::RequestedBy::Owner,
            cache_control: None,
            extras: Default::default(),
        };

        assert!(
            reject_unsupported_local_options(&req).is_none(),
            "a request that did not ask for logprobs must pass"
        );

        req.logprobs = false;
        assert!(reject_unsupported_local_options(&req).is_none());

        req.logprobs = true;
        let err = reject_unsupported_local_options(&req).expect("must be refused");
        assert!(
            matches!(err, crate::error::SwarmError::Validation(_)),
            "must be a 400 the caller can act on, got {err:?}"
        );
        assert!(
            err.to_string().contains("logprobs"),
            "the message must name the option: {err}"
        );
    }

    #[test]
    fn logprobs_response_serializes() {
        let choice = ChatChoice {
            index: 0,
            message: ChatMessageResponse {
                role: "assistant".into(),
                content: Some("hello".into()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: "stop".into(),
            logprobs: Some(ChoiceLogProbs {
                content: vec![TokenLogProb {
                    token: "hello".into(),
                    logprob: -0.5,
                    bytes: None,
                    top_logprobs: vec![
                        TopLogProb {
                            token: "hello".into(),
                            logprob: -0.5,
                            bytes: None,
                        },
                        TopLogProb {
                            token: "hi".into(),
                            logprob: -1.2,
                            bytes: None,
                        },
                    ],
                }],
            }),
        };
        let json = serde_json::to_string(&choice).unwrap();
        assert!(json.contains("\"logprobs\""));
        assert!(json.contains("\"top_logprobs\""));
        assert!(json.contains("-0.5"));
    }

    #[test]
    fn tool_calls_response_serializes() {
        let choice = ChatChoice {
            index: 0,
            message: ChatMessageResponse {
                role: "assistant".into(),
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_123".into(),
                    tool_type: "function".into(),
                    function: FunctionCall {
                        name: "get_weather".into(),
                        arguments: r#"{"location":"NYC"}"#.into(),
                    },
                }]),
            },
            finish_reason: "tool_calls".into(),
            logprobs: None,
        };
        let json = serde_json::to_string(&choice).unwrap();
        assert!(json.contains("\"tool_calls\""));
        assert!(json.contains("\"call_123\""));
        assert!(json.contains("\"tool_calls\"")); // finish_reason
                                                  // content should be absent when None
        assert!(!json.contains("\"content\""));
    }

    #[test]
    fn request_without_tools_works() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.tools.is_none());
        assert!(!req.logprobs);
        assert!(req.top_logprobs.is_none());
    }

    /// Tools reach the prompt builder as definitions, in the shape a chat
    /// template expects — `{"type": "function", "function": {...}}` — rather
    /// than pre-flattened into a system message.
    #[test]
    fn tool_definitions_keep_the_shape_a_template_expects() {
        let mut req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"m","messages":[]}"#).unwrap();
        req.tools = Some(vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "get_weather".into(),
                description: Some("Get weather info".into()),
                parameters: Some(serde_json::json!({"type": "object"})),
            },
        }]);
        let defs = req.tool_definitions().expect("tools should be offered");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0]["type"], "function");
        assert_eq!(defs[0]["function"]["name"], "get_weather");
        assert_eq!(defs[0]["function"]["description"], "Get weather info");
        assert!(defs[0]["function"]["parameters"].is_object());
    }

    /// `tool_choice: "none"` has to mean the model is never told the tools
    /// exist — describing them is the only thing that makes a local model
    /// aware of them, so it is also the only place the choice can be enforced.
    #[test]
    fn tool_choice_none_offers_no_tools_at_all() {
        let mut req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"m","messages":[],"tool_choice":"none"}"#).unwrap();
        req.tools = Some(vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "get_weather".into(),
                description: None,
                parameters: None,
            },
        }]);
        assert!(req.tool_definitions().is_none());
    }

    #[test]
    fn stream_delta_tool_calls_serializes() {
        let delta = Delta {
            role: Some("assistant".into()),
            content: None,
            reasoning_content: None,
            tool_calls: Some(vec![StreamToolCall {
                index: 0,
                id: Some("call_1".into()),
                tool_type: Some("function".into()),
                function: Some(StreamFunctionCall {
                    name: Some("get_weather".into()),
                    arguments: Some("{".into()),
                }),
            }]),
        };
        let json = serde_json::to_string(&delta).unwrap();
        assert!(json.contains("\"tool_calls\""));
        assert!(json.contains("\"call_1\""));
    }

    #[test]
    fn response_format_json_object_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(
            req.response_format,
            Some(ResponseFormat::JsonObject)
        ));
    }

    #[test]
    fn response_format_json_schema_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                    "strict": true
                }
            }
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        match req.response_format {
            Some(ResponseFormat::JsonSchema { ref json_schema }) => {
                assert_eq!(json_schema.name, "person");
                assert!(json_schema.strict);
            }
            _ => panic!("expected JsonSchema"),
        }
    }

    #[test]
    fn response_format_text_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "text"}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(req.response_format, Some(ResponseFormat::Text)));
    }

    #[test]
    fn response_format_absent_is_none() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.response_format.is_none());
    }

    #[test]
    fn cache_control_request_deserializes() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_control": {"type": "ephemeral", "prefix_messages": 2}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let cc = req.cache_control.unwrap();
        assert_eq!(cc.r#type.as_deref(), Some("ephemeral"));
        assert_eq!(cc.prefix_messages, Some(2));
    }

    #[test]
    fn cache_control_persistent_type() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_control": {"type": "persistent"}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let cc = req.cache_control.unwrap();
        assert_eq!(cc.r#type.as_deref(), Some("persistent"));
        assert!(cc.prefix_messages.is_none());
    }

    #[test]
    fn cache_control_absent_is_none() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.cache_control.is_none());
    }

    #[test]
    fn per_message_cache_control_deserializes() {
        let json = r#"{
            "role": "system",
            "content": "You are helpful",
            "cache_control": {"type": "ephemeral"}
        }"#;
        let msg: ApiChatMessage = serde_json::from_str(json).unwrap();
        let cc = msg.cache_control.unwrap();
        assert_eq!(cc.r#type.as_deref(), Some("ephemeral"));
    }

    /// What was not read again is told where OpenAI tells it, never more than
    /// the prompt whatever another computer said, and never as 0 when unknown.
    #[test]
    fn usage_says_how_much_of_the_prompt_was_cached() {
        use crate::inference::router::PromptCounts;
        let told = |cached| {
            serde_json::to_value(Usage::from_counts(PromptCounts::new(100, cached), 50)).unwrap()
        };
        let some = told(Some(64));
        assert_eq!(some["prompt_tokens"], 100);
        assert_eq!(some["total_tokens"], 150);
        assert_eq!(some["prompt_tokens_details"]["cached_tokens"], 64);
        let too_many = told(Some(4_000));
        assert_eq!(too_many["prompt_tokens_details"]["cached_tokens"], 100);
        assert!(told(None).get("prompt_tokens_details").is_none());
    }

    #[test]
    fn json_schema_injects_system_prompt() {
        let json = r#"{
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "result",
                    "schema": {"type": "object"}
                }
            }
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let msgs = req.to_internal_messages().unwrap();
        // Should have 2 messages: injected system + original user
        assert_eq!(msgs.len(), 2);
        assert!(matches!(msgs[0].role, crate::types::Role::System));
        assert!(msgs[0].content.contains("valid JSON"));
        assert!(msgs[0].content.contains("result"));
    }

    #[test]
    fn max_completion_tokens_alias_parses() {
        let json = r#"{
            "model": "o3-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 5000
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.max_tokens, Some(5000));
    }

    #[test]
    fn unknown_openai_fields_preserved_for_proxy() {
        // Reasoning-model / Responses-era fields SwarmLLM doesn't parse:
        // reasoning_effort, service_tier, seed, store, metadata,
        // parallel_tool_calls, stream_options, prediction.
        // They should survive the deserialize → serialize round-trip so
        // the cloud-proxy path doesn't silently drop them.
        let json = r#"{
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "service_tier": "priority",
            "seed": 42,
            "metadata": {"run": "eval-batch-1"},
            "parallel_tool_calls": false,
            "stream_options": {"include_usage": true}
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let round_tripped = serde_json::to_value(&req).unwrap();
        assert_eq!(round_tripped["reasoning_effort"], "high");
        assert_eq!(round_tripped["service_tier"], "priority");
        assert_eq!(round_tripped["seed"], 42);
        assert_eq!(round_tripped["metadata"]["run"], "eval-batch-1");
        assert_eq!(round_tripped["parallel_tool_calls"], false);
        assert_eq!(round_tripped["stream_options"]["include_usage"], true);
    }
}
