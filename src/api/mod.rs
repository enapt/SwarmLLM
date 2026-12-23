/// Scrub API keys from an error body and truncate to 512 chars (char-boundary safe).
pub(crate) fn scrub_truncate_error(body: &str) -> String {
    let scrubbed = crate::crypto::scrub_api_keys(body);
    if scrubbed.len() > 512 {
        format!("{}…[truncated]", prefix_within_bytes(&scrubbed, 512))
    } else {
        scrubbed
    }
}

/// The longest prefix of `s` that is at most `max_bytes` long and ends on a
/// character boundary — the one way to shorten text for display here.
///
/// `&s[..n]` panics when `n` falls inside a multi-byte character, and the text
/// these callers shorten is someone else's: a GGUF's metadata (a chat template
/// written in Chinese), an upstream provider's error body. Two handlers did
/// exactly that and failed their panel for every such model or provider.
pub(crate) fn prefix_within_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = max_bytes;
    while !s.is_char_boundary(idx) {
        idx -= 1;
    }
    &s[..idx]
}

/// Strip the `Bearer` scheme from an `Authorization` header value.
///
/// **The scheme is case-INSENSITIVE** (RFC 7235 §2.1: "the scheme is
/// matched case-insensitively"), and several HTTP clients emit it lowercase.
/// A plain `strip_prefix("Bearer ")` rejected `bearer <key>` with a bare 401,
/// which is indistinguishable from a wrong key — so the user's next move is to
/// go hunting for a credential problem that does not exist. Reported by a
/// tester 2026-07-29; the header *name* was already case-insensitive (axum
/// normalizes it), which made the failure look arbitrary.
///
/// This is the single place the scheme is parsed. Do not re-derive it with
/// `strip_prefix` at a call site: six sites had their own copy, and one of
/// them accepting a form the others reject is worse than all of them being
/// strict.
pub(crate) fn strip_bearer_scheme(value: &str) -> Option<&str> {
    const SCHEME: &str = "bearer";
    let (scheme, rest) = value.split_at_checked(SCHEME.len())?;
    if !scheme.eq_ignore_ascii_case(SCHEME) {
        return None;
    }
    // RFC 7235 requires whitespace between the scheme and the token, so a
    // header like `Bearerxyz` must NOT be accepted as the token `xyz`.
    Some(rest.strip_prefix(' ')?.trim_start_matches(' '))
}

/// Extract a Bearer token from `Authorization: Bearer <tok>` or `x-api-key` header.
/// Returns an empty string if neither header is present.
pub(crate) fn extract_bearer_token(headers: &axum::http::HeaderMap) -> &str {
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(strip_bearer_scheme)
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .unwrap_or("")
}

/// Who an inference request reaching this node's API is answered for (#337):
/// the owner, unless a pool member forwarded it (`x-swarm-forwarded`, set by
/// `openai::peer_forward`). The auth middleware has already required this
/// node's key (or, from this machine, its internal token), so a caller that
/// sets the header itself is only refused the owner's copies — the safe
/// direction. Read by both chat surfaces (the Responses API through the
/// OpenAI one); `/mcp` is never forwarded and is the owner's.
pub(crate) fn requested_by(headers: &axum::http::HeaderMap) -> crate::types::RequestedBy {
    if headers.contains_key("x-swarm-forwarded") {
        crate::types::RequestedBy::NotTheOwner
    } else {
        crate::types::RequestedBy::Owner
    }
}

/// Strip `provider:` prefix from a model name, returning the bare model name.
pub(crate) fn strip_provider_prefix(model: &str) -> &str {
    model.split_once(':').map_or(model, |(_, name)| name)
}

// Shared validation limits for API request parameters.
// Used by both openai.rs and anthropic.rs handlers.
pub(crate) const MAX_TOOLS: usize = 128;
pub(crate) const MAX_TOOL_NAME_LEN: usize = 256;
// Claude Code's built-in tools carry long safety/protocol text — its Bash tool
// alone is ~6 KB — so a 4 KB cap rejected a stock `claude` session on its very
// first request (external report 2026-07-24), blocking the "Claude Code backend"
// use case entirely. Anthropic's own API bounds tool descriptions by the context
// window, not a small per-tool cap; 32 KB comfortably fits real agent toolsets
// (with headroom) while still bounding abuse, and stays under the 64 KB schema cap.
pub(crate) const MAX_TOOL_DESCRIPTION_LEN: usize = 32768;
pub(crate) const MAX_STOP_SEQUENCES: usize = 16;
pub(crate) const MAX_TOOL_SCHEMA_BYTES: usize = 65536;
pub(crate) const DEFAULT_TOP_K: u32 = 40;

/// The largest `repetition_penalty` a request may name. vLLM only requires it
/// above zero; past 10 every repeated token is effectively barred, which is
/// what a caller asking that much means anyway.
pub(crate) const REPETITION_PENALTY_MAX: f32 = 10.0;

/// The smallest a PEER's `repetition_penalty` is clamped to — zero would turn
/// every repeated score into 0 or infinity. The door refuses anything ≤ 0.
pub(crate) const REPETITION_PENALTY_FLOOR: f32 = 0.01;
pub(crate) const DEFAULT_MAX_TOKENS: u32 = 32768;
/// A reply nobody sized may use no more than one a caller sized could.
const _: () = assert!(crate::types::DEFAULT_REPLY_BUDGET <= DEFAULT_MAX_TOKENS);
pub(crate) const SSE_KEEPALIVE_INTERVAL_SECS: u64 = 15;

/// A generation streaming to a client must stop if the consumer stops reading
/// for this long. `tx.closed()` catches a client that CLOSES the connection;
/// this catches one that holds the connection open but stops reading (crash,
/// client-side timeout-and-retry, closed laptop): the SSE buffer fills, the
/// next `send` blocks on backpressure, and a stall past this bound means the
/// consumer is gone. Returning then drops the token receiver, which cancels the
/// worker — bounding runaway compute on a shared/public node to this window
/// instead of the whole token budget (external report 2026-07-24, Finding 2).
///
/// Generous enough never to truncate a live client: `send` unblocks the instant
/// the client accepts a single token, so even a ~0.1 tok/s consumer clears the
/// buffer far inside this window; only a fully-stopped reader trips it.
pub(crate) const SSE_CONSUMER_STALL_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(60);

/// Send an event to the SSE bridge channel, treating BOTH a dropped receiver
/// (client closed the connection) AND a prolonged backpressure stall (client
/// stopped reading but held the connection open) as "consumer gone". Returns
/// `false` when the caller should stop generating. See
/// [`SSE_CONSUMER_STALL_TIMEOUT`].
pub(crate) async fn sse_send_live<T>(tx: &tokio::sync::mpsc::Sender<T>, ev: T) -> bool {
    matches!(
        tokio::time::timeout(SSE_CONSUMER_STALL_TIMEOUT, tx.send(ev)).await,
        Ok(Ok(()))
    )
}

/// How often [`sse_send_live_blocking`] re-offers a token while the consumer's
/// buffer is full. Only ever reached while full, so the cost is bounded by how
/// long the consumer is behind; a token at 50 tok/s is 20 ms apart, so 1 ms of
/// polling adds no measurable latency.
const SSE_BACKPRESSURE_POLL: std::time::Duration = std::time::Duration::from_millis(1);

/// Blocking sibling of [`sse_send_live`], for the synchronous generation
/// callbacks that have no way to `.await`.
///
/// **A full channel is backpressure, not a departed client.** `try_send`
/// reports `Full` and `Closed` as the same `Err`, and three generation loops
/// read `try_send(..).is_ok()` as "keep generating" — so a consumer that fell
/// one buffer behind ended the reply. With a 64-slot channel that is a cutoff
/// at 65 tokens, reported as `finish_reason: "stop"` because the generator has
/// no way to say it was told to stop: field-reported on v0.3.172 at exactly 65
/// completion tokens, on two models, on two devices, with and without tools,
/// purely by setting `"stream": true`.
///
/// Same two "consumer gone" conditions as the async version, and the same
/// [`SSE_CONSUMER_STALL_TIMEOUT`]: a dropped receiver, or a reader that has
/// stopped for longer than a live client ever would.
///
/// It sleeps the calling thread, which is deliberate and costs nothing extra
/// here: every caller is a generation loop that already occupies its thread
/// end-to-end without yielding, so waiting for the consumer takes strictly less
/// from the runtime than computing the next token would. Moving those loops to
/// `spawn_blocking` so this could be a plain `blocking_send` is
/// `docs/FUTURE_WORK.md`.
pub(crate) fn sse_send_live_blocking<T>(tx: &tokio::sync::mpsc::Sender<T>, ev: T) -> bool {
    use tokio::sync::mpsc::error::TrySendError;
    let mut ev = ev;
    let deadline = std::time::Instant::now() + SSE_CONSUMER_STALL_TIMEOUT;
    loop {
        match tx.try_send(ev) {
            Ok(()) => return true,
            Err(TrySendError::Closed(_)) => return false,
            Err(TrySendError::Full(returned)) => {
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                ev = returned;
                std::thread::sleep(SSE_BACKPRESSURE_POLL);
            }
        }
    }
}

/// Build SamplingParams with standard clamping applied across all API handlers.
/// All fields are pre-clamped to safe ranges:
/// - temperature: [0.0, 2.0]
/// - top_p: (EPSILON, 1.0]
/// - max_tokens: `None` (caller named no budget) becomes `DEFAULT_REPLY_BUDGET`
///   (32,768) with `max_tokens_explicit: false`, which lets the serving node
///   lower it to whatever the model's real context window leaves free — so a
///   reply nobody sized may use what the conversation leaves. `Some(n)` is clamped
///   to [1, DEFAULT_MAX_TOKENS] and marked explicit, so a budget the caller
///   chose is honoured or refused, never silently shortened.
/// - frequency/presence penalties: [-2.0, 2.0]
/// - top_logprobs: [0, 20]
///
/// Single source of truth — if bounds change, they change here, not at each caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sampling_params(
    temperature: f32,
    top_p: f32,
    top_k: u32,
    max_tokens: Option<u32>,
    stop: Vec<String>,
    frequency_penalty: f32,
    presence_penalty: f32,
    logprobs: bool,
    top_logprobs: u32,
) -> crate::types::SamplingParams {
    crate::types::SamplingParams {
        temperature: temperature.clamp(0.0, 2.0),
        top_p: top_p.clamp(f32::EPSILON, 1.0),
        top_k,
        max_tokens: max_tokens
            .map(|n| n.clamp(1, DEFAULT_MAX_TOKENS))
            .unwrap_or(crate::types::DEFAULT_REPLY_BUDGET),
        max_tokens_explicit: max_tokens.is_some(),
        stop,
        frequency_penalty: frequency_penalty.clamp(-2.0, 2.0),
        presence_penalty: presence_penalty.clamp(-2.0, 2.0),
        logprobs,
        top_logprobs: top_logprobs.min(20),
        // Set by the one surface that takes a reply format, after its door
        // has settled it (`ChatCompletionRequest::to_sampling_params`, #336).
        reply_grammar: None,
        // Set by the one surface that takes a thinking budget, Anthropic's
        // (`anthropic::convert::to_sampling_params`, #587).
        scratchpad_budget: None,
        // Likewise the extras: only the OpenAI door takes them
        // (`SettledSampling`); every other surface draws without them.
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: None,
    }
}

/// Clamp sampling parameters that arrived from a PEER to the ranges
/// [`build_sampling_params`] enforces for our own callers, and replace
/// anything non-finite with a neutral value.
///
/// Every wire-arrived `SamplingParams` goes through here (gotcha #96): the
/// `RemoteGenerateRequest` a peer hands us, and the sampling trailer (`0x0A`)
/// on a `LayerForward`. A peer is not a caller we validated — `max_tokens =
/// u32::MAX` pins a worker for hours, and a NaN temperature poisons every
/// probability after it.
pub(crate) fn clamp_peer_sampling(s: &mut crate::types::SamplingParams) {
    let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    s.temperature = finite_or(s.temperature, 1.0).clamp(0.0, 2.0);
    s.top_p = finite_or(s.top_p, 1.0).clamp(f32::EPSILON, 1.0);
    s.frequency_penalty = finite_or(s.frequency_penalty, 0.0).clamp(-2.0, 2.0);
    s.presence_penalty = finite_or(s.presence_penalty, 0.0).clamp(-2.0, 2.0);
    s.max_tokens = s.max_tokens.clamp(1, DEFAULT_MAX_TOKENS);
    s.top_logprobs = s.top_logprobs.min(20);
    // The extras (`0x16`, a peer's JSON): the door's ranges, a neutral value
    // for anything non-finite. A seed needs nothing — every value is one.
    s.min_p = finite_or(s.min_p, 0.0).clamp(0.0, 1.0);
    s.repetition_penalty = finite_or(s.repetition_penalty, 1.0)
        .clamp(REPETITION_PENALTY_FLOOR, REPETITION_PENALTY_MAX);
    if s.stop.len() > MAX_STOP_SEQUENCES {
        s.stop.truncate(MAX_STOP_SEQUENCES);
    }
}

/// What a reply says about itself in its body, beside the content: the
/// `swarmllm` object (#251 (3)).
///
/// The reply-side twin of the request's `swarmllm` field
/// (`keep_here::SwarmllmOptions`). It carries the route — which computers
/// served the request — on every reply that has one: the body of a chat
/// completion, the finish chunk of a streamed one, an Anthropic reply and its
/// streamed `message_delta`, the Responses API's response object. A streamed
/// reply cannot carry the `x-swarm-*` headers (they flush before a route
/// exists), so this is how it says where it ran; a reply that is not streamed
/// carries both, built from the one [`RouteSummary`] reading.
///
/// An extra top-level field, the shape OpenRouter's `provider` and this
/// server's own `session_id` already put on a chunk: the OpenAI and Anthropic
/// SDKs keep fields they do not know (pydantic `extra="allow"`; the Node SDKs
/// pass the parsed JSON through). Never a chunk of its own — a chunk with
/// `choices: []` that a client did not ask for breaks every reader that takes
/// `choices[0]` (Azure's first chunk did).
///
/// [`RouteSummary`]: crate::inference::trace::RouteSummary
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SwarmllmReply {
    pub route: crate::inference::trace::RouteSummary,
}

impl SwarmllmReply {
    /// The object for a reply served on `route`; `None` where there is no
    /// swarm route (a cloud provider's reply, a refusal before dispatch) — an
    /// absent field is honest where a guessed `local` would not be.
    pub fn for_route(route: Option<crate::inference::trace::RouteSummary>) -> Option<Self> {
        route.map(|route| Self { route })
    }

    /// [`Self::for_route`] from a finished request's trace.
    pub fn for_trace(trace: Option<&crate::inference::trace::TraceSnapshot>) -> Option<Self> {
        Self::for_route(trace.map(|t| t.route_summary()))
    }
}

/// Attach routing + timing headers to a response that is not streamed.
///
/// The single place a response path adds them, so the OpenAI, Anthropic and
/// Responses surfaces (the last through the chat handler's response) stay
/// identical by construction rather than by authors remembering. A `None`
/// trace leaves the response untouched — cloud-proxied and
/// pre-dispatch-rejected requests have no swarm route, and an absent header is
/// honest where `x-swarm-route: local` would not be.
///
/// No SSE response comes through here: its headers flush before a route
/// exists, so a streamed reply names its route in its body
/// ([`SwarmllmReply`]), and so does an MCP result (`_meta`), which answers
/// JSON-RPC rather than with headers of its own.
pub(crate) fn attach_route_headers(
    mut response: axum::response::Response,
    trace: Option<&crate::inference::trace::TraceSnapshot>,
) -> axum::response::Response {
    let Some(snap) = trace else {
        return response;
    };
    let headers = response.headers_mut();
    for (name, value) in crate::inference::trace::response_headers(snap, false) {
        // Values are node-id hex, ISO region codes, integers and Server-Timing
        // tokens, so a parse failure means we built something malformed — skip
        // rather than fail the user's request over a diagnostic header.
        match axum::http::HeaderValue::from_str(&value) {
            Ok(v) => {
                headers.insert(name, v);
            }
            Err(e) => tracing::debug!(name, value, error = %e, "skipping malformed route header"),
        }
    }
    response
}

/// Cancels the request if dropped before `disarm`: the future holding it was
/// dropped, so nobody is waiting for the result any more.
///
/// A client that simply closes its connection cancels nothing on its own. A
/// client that sent a long prompt and went away used to leave the request
/// running, holding the executor for the whole generation and blocking every
/// later request to that model — reported 2026-07-29, where the next trivial
/// request stayed blocked and only killing the process recovered it.
///
/// Axum drops a handler's future when its client disconnects (hyper ends the
/// connection on an EOF mid-request unless half-close is on, and it is not
/// here), so for a non-streaming request this drop guard IS the disconnect
/// signal ([`submit_to_router`]). A streaming HANDLER holds none: it returns as
/// soon as its SSE body is built and the generation continues afterwards. The
/// TASK writing that body holds one from its first line until the reply has
/// ended, so no way out of it can leave the request running for nobody: two of
/// the OpenAI stream's three did — a reader that stopped reading, one gone
/// before the stream began — and the router took such a reply for a finished
/// one (#724).
pub(crate) struct CancelOnDisconnect {
    flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    request_id: uuid::Uuid,
}

impl CancelOnDisconnect {
    pub(crate) fn armed(
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        request_id: uuid::Uuid,
    ) -> Self {
        Self {
            flag: Some(flag),
            request_id,
        }
    }

    /// The request finished — do not cancel on drop.
    pub(crate) fn disarm(mut self) {
        self.flag = None;
    }
}

impl Drop for CancelOnDisconnect {
    fn drop(&mut self) {
        if let Some(flag) = self.flag.take() {
            flag.store(true, std::sync::atomic::Ordering::Release);
            tracing::info!(
                request_id = %self.request_id,
                "DIAG: client disconnected before completion — cancelling request"
            );
        }
    }
}

/// Submit a non-streaming inference request to the router and await the result.
///
/// **A caller that stops waiting cancels the request**, here and not in the
/// callers. The work runs in the router's task, so dropping this future alone
/// stops nothing; the request's cancel flag (`inference::cancel`) is what the
/// pipeline, the workers and the guess-check stream watch. Until 2026-10-10 the
/// guard lived in two of the callers, and the OpenAI handler's path for a model
/// split across computers (`dispatch_inference`) was not one of them: a split
/// reply ran on after its client had gone, and in FUTURE_WORK #220's rig
/// (2026-10-10) it was still on the card when the next request's prompt pass
/// began there. Every non-streaming surface comes through here — OpenAI chat (and
/// the Responses API through it), Anthropic, MCP — so none can skip it; an MCP
/// call that hits its own timeout cancels the same way, since nobody will read
/// that result either. A request arriving with a flag of its own (the
/// `x-swarmllm-cancel-token` header, a background response) keeps it: the
/// guard sets that same flag. vLLM ties cancellation to the request's lifetime
/// at one point for the same reason (`entrypoints::utils::with_cancellation`).
pub(crate) async fn submit_to_router(
    router_tx: &tokio::sync::mpsc::Sender<crate::inference::router::RouterCommand>,
    inference_req: crate::types::InferenceRequest,
) -> Result<crate::inference::router::InferenceOutput, crate::error::ApiError> {
    submit(router_tx, inference_req, None).await
}

/// [`submit_to_router`] for a request this node already tried outside the
/// router — the local fast path, refused by its memory before any token: the
/// router continues `trace` (`RouterCommand::Replan`), so the reply names the
/// attempt here beside the route that served it and the request is counted
/// once. Same cancellation as every other non-streaming request.
pub(crate) async fn submit_replan_to_router(
    router_tx: &tokio::sync::mpsc::Sender<crate::inference::router::RouterCommand>,
    inference_req: crate::types::InferenceRequest,
    trace: std::sync::Arc<crate::inference::trace::RequestTrace>,
) -> Result<crate::inference::router::InferenceOutput, crate::error::ApiError> {
    submit(router_tx, inference_req, Some(trace)).await
}

async fn submit(
    router_tx: &tokio::sync::mpsc::Sender<crate::inference::router::RouterCommand>,
    mut inference_req: crate::types::InferenceRequest,
    continues: Option<std::sync::Arc<crate::inference::trace::RequestTrace>>,
) -> Result<crate::inference::router::InferenceOutput, crate::error::ApiError> {
    let flag = inference_req
        .cancel
        .get_or_insert_with(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)))
        .clone();
    let disconnect_guard = CancelOnDisconnect::armed(flag, inference_req.id);
    let (result_tx, result_rx) = tokio::sync::oneshot::channel();
    let command = match continues {
        None => crate::inference::router::RouterCommand::Submit {
            request: inference_req,
            result_tx,
        },
        Some(trace) => crate::inference::router::RouterCommand::Replan {
            request: inference_req,
            result_tx,
            token_tx: None,
            trace,
        },
    };
    let sent = router_tx.send(command).await;
    let result = match sent {
        Err(_) => Err(crate::error::ApiError(
            crate::error::SwarmError::ServiceUnavailable("Router unavailable".into()),
        )),
        Ok(()) => result_rx
            .await
            .map_err(|_| {
                crate::error::ApiError(crate::error::SwarmError::ServiceUnavailable(
                    "Router dropped the request".into(),
                ))
            })
            .and_then(|r| r.map_err(crate::error::ApiError)),
    };
    disconnect_guard.disarm();
    result
}

/// Resolve chat template, BOS token, and EOS token for a model.
///
/// Fallback chain:
/// 1. `loaded_model_info` (in-memory, fastest — available when model is loaded locally)
/// 2. GGUF header file on disk (for distributed-only nodes that have the probe)
/// 3. HuggingFace metadata probe (downloads header if available)
/// 4. Empty defaults (template=None, bos="", eos="")
pub(crate) async fn resolve_chat_template(
    state: &crate::api::server::AppState,
    model_name: &str,
) -> (Option<String>, String, String) {
    // 1. In-memory loaded model info — ONLY when it is this model's.
    //
    // `loaded_model_info` is the most-recently-loaded singleton, not the model
    // being asked for. Returning it unconditionally meant that on a node with
    // any model resident, every OTHER model's prompt was built with the
    // resident one's template, BOS and EOS — a model asked a question in
    // another model's format, answered without error and with the requested
    // name echoed back. The split path resolves its own template correctly, so
    // the same model looked fine served locally and wrong when routed through
    // the distributed path, which is how it stayed hidden.
    //
    // `local_executor_serves` had this identical bug fixed on the dispatch
    // side; this is the prompt-building side of the same rule.
    let mid = crate::types::ModelId(model_name.to_string());
    if state.shared_state.loaded_model_info_is_for(&mid).await {
        let info = state.shared_state.loaded_model_info.read().await;
        if let Some(i) = info.as_ref() {
            return (
                i.chat_template.clone(),
                i.bos_token.clone(),
                i.eos_token.clone(),
            );
        }
    }

    // 2. GGUF header on disk
    let header_path = state
        .shared_state
        .model_dir(model_name)
        .join(crate::model::shard::HEADER_FILENAME);
    if header_path.exists() {
        if let Some((t, b, e)) = crate::inference::pipeline::template_from_header(&header_path) {
            return (t, b, e);
        }
    }

    // 3. HuggingFace metadata probe. The source is CLONED out: holding the
    // map's `Ref` across these minutes-long calls blocks every writer to its
    // shard, the message dispatcher included (see clippy.toml).
    // `fetch_model_header` fetches only from the upload this node's parts are.
    if let Ok((hp, _)) = state.shared_state.fetch_model_header(&mid).await {
        if let Some((t, b, e)) = crate::inference::pipeline::template_from_header(&hp) {
            return (t, b, e);
        }
    }

    // 4. Empty defaults
    (None, String::new(), String::new())
}

pub mod admin;
pub mod admin_hf;
pub mod admin_models;
pub mod admin_providers;
pub mod anthropic;
#[cfg(feature = "claude-subscription")]
pub mod claude_session;
#[cfg(feature = "claude-subscription")]
pub mod claude_sub;
pub mod dashboard_trust;
pub mod identity;
pub mod keep_here;
pub mod mcp;
pub mod metrics;
pub mod middleware;
pub mod openai;
pub mod origin;
pub mod pool;
pub mod process_memory;
pub mod providers;
#[cfg(test)]
pub(crate) mod route_test_support;
pub mod server;
pub mod sse;
pub mod tailscale;

/// Derive the internal request UUID from a public API request id.
///
/// **Deterministic on purpose.** API request ids look like `swarm-<hex>`, which
/// is not a UUID, so `Uuid::parse_str` fails on every real request. Two call
/// sites each doing `parse_str(...).unwrap_or_else(|_| Uuid::new_v4())` will
/// therefore mint two DIFFERENT random ids for the same request and silently
/// fail to find each other — which is exactly how the streaming progress
/// lookup came to return nothing while the admin API showed the request fine
/// (found by running it, 2026-07-28).
///
/// Hashing the id means any number of call sites agree without threading a
/// value between them. A genuine UUID is still parsed as itself so ids that
/// already round-trip keep doing so.
pub fn request_uuid(request_id: &str) -> uuid::Uuid {
    if let Ok(u) = uuid::Uuid::parse_str(request_id) {
        return u;
    }
    let digest = blake3::hash(request_id.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest.as_bytes()[..16]);
    uuid::Uuid::from_bytes(bytes)
}

#[cfg(test)]
mod submit_to_router_tests {
    use super::{submit_to_router, CancelOnDisconnect};
    use crate::inference::router::RouterCommand;
    use crate::types::{InferenceRequest, ModelId, SamplingParams};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn request(cancel: Option<Arc<AtomicBool>>) -> InferenceRequest {
        let mut req = InferenceRequest::local(
            ModelId("m".into()),
            vec![],
            SamplingParams::default(),
            false,
            None,
            None,
            None,
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        );
        req.cancel = cancel;
        req
    }

    /// Starts `submit_to_router` on its own task and returns it with the
    /// request the router received.
    async fn submitted(
        req: InferenceRequest,
    ) -> (
        tokio::task::JoinHandle<()>,
        InferenceRequest,
        crate::inference::router::InferenceResultTx,
    ) {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let task = tokio::spawn(async move {
            let _ = submit_to_router(&tx, req).await;
        });
        match rx.recv().await {
            Some(RouterCommand::Submit { request, result_tx }) => (task, request, result_tx),
            _ => panic!("submit_to_router must hand the router a Submit"),
        }
    }

    /// The defect of 2026-10-10: the OpenAI handler's path for a model split
    /// across computers awaited this helper with no guard of its own, so a
    /// client that hung up left the reply running. The request arrives with NO
    /// flag, as that path's did.
    #[tokio::test]
    async fn a_caller_that_stops_waiting_cancels_the_request() {
        let (task, routed, _result_tx) = submitted(request(None)).await;
        let flag = routed
            .cancel
            .clone()
            .expect("every request through the router carries a cancel flag");
        assert!(
            !flag.load(Ordering::Acquire),
            "cancelled before anyone left"
        );
        task.abort();
        let _ = task.await;
        assert!(
            flag.load(Ordering::Acquire),
            "a request nobody waits for must be cancelled, or it runs to its end"
        );
    }

    /// A caller's own flag (the cancel-token header, a background response) is
    /// the one that is set, so `/cancel` and a disconnect stay one signal.
    #[tokio::test]
    async fn the_callers_own_flag_is_the_one_cancelled() {
        let own = Arc::new(AtomicBool::new(false));
        let (task, routed, _result_tx) = submitted(request(Some(own.clone()))).await;
        assert!(Arc::ptr_eq(routed.cancel.as_ref().unwrap(), &own));
        task.abort();
        let _ = task.await;
        assert!(own.load(Ordering::Acquire));
    }

    /// A request that got its answer — a failure is an answer too — is not
    /// marked cancelled afterwards.
    #[tokio::test]
    async fn a_request_that_was_answered_is_not_cancelled() {
        let (task, routed, result_tx) = submitted(request(None)).await;
        let flag = routed.cancel.clone().unwrap();
        let _ = result_tx.send(Err(crate::error::SwarmError::ServiceUnavailable(
            "refused".into(),
        )));
        task.await.unwrap();
        assert!(!flag.load(Ordering::Acquire));
    }

    #[test]
    fn disarm_prevents_cancellation() {
        let flag = Arc::new(AtomicBool::new(false));
        CancelOnDisconnect {
            flag: Some(flag.clone()),
            request_id: uuid::Uuid::nil(),
        }
        .disarm();
        assert!(!flag.load(Ordering::Acquire));
    }
}

#[cfg(test)]
mod request_uuid_tests {
    use super::request_uuid;

    #[test]
    fn the_same_api_id_always_yields_the_same_uuid() {
        let a = request_uuid("swarm-b553d8a867eb4fe580b5da821327c029");
        let b = request_uuid("swarm-b553d8a867eb4fe580b5da821327c029");
        assert_eq!(
            a, b,
            "derivation must not be random — call sites must agree"
        );
    }

    #[test]
    fn different_api_ids_yield_different_uuids() {
        assert_ne!(request_uuid("swarm-aaa"), request_uuid("swarm-bbb"));
    }

    #[test]
    fn a_real_uuid_is_preserved() {
        let u = uuid::Uuid::new_v4();
        assert_eq!(request_uuid(&u.to_string()), u);
    }
}
pub mod tool_parse;
pub mod websocket;

/// Increment the requests_made counter (best-effort, non-blocking).
pub(crate) fn increment_requests_made(state: &crate::daemon::state::SharedState) {
    if let Ok(mut stats) = state.metrics.node_stats.try_write() {
        stats.requests_made += 1;
    }
}

/// Validate common request parameters shared between OpenAI and Anthropic handlers.
/// Checks model name length, message count, temperature/top_p/top_logprobs ranges.
pub(crate) fn validate_common_params(
    model_len: usize,
    message_count: usize,
    temperature: f64,
    // The surface's own top: OpenAI's 2, Anthropic's 1.
    most_temperature: f64,
) -> Result<(), crate::error::ApiError> {
    if model_len > 256 {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation("model name too long (max 256 chars)".into()),
        ));
    }
    if message_count == 0 {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation("messages array must not be empty".into()),
        ));
    }
    if message_count > 4096 {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation("Too many messages (max 4096)".into()),
        ));
    }
    if !(0.0..=most_temperature).contains(&temperature) {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation(format!(
                "temperature must be between 0 and {most_temperature}, got {temperature}"
            )),
        ));
    }
    Ok(())
}

/// Validate optional sampling parameters that need not be present (top_p,
/// top_logprobs, presence_penalty, frequency_penalty, seed). Reject silly
/// values rather than silently clamping inside `build_sampling_params` —
/// matches the OpenAI spec contract for clients (a 400 makes the client fix
/// its bug; a clamp hides it).
pub(crate) fn validate_optional_sampling(
    top_p: Option<f64>,
    top_logprobs: Option<u32>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
) -> Result<(), crate::error::ApiError> {
    if let Some(tp) = top_p {
        if !(0.0..=1.0).contains(&tp) {
            return Err(crate::error::ApiError(
                crate::error::SwarmError::Validation(format!(
                    "top_p must be between 0 and 1, got {tp}"
                )),
            ));
        }
    }
    if let Some(tl) = top_logprobs {
        if tl > 20 {
            return Err(crate::error::ApiError(
                crate::error::SwarmError::Validation(format!(
                    "top_logprobs must be <= 20, got {tl}"
                )),
            ));
        }
    }
    if let Some(p) = presence_penalty {
        if !(-2.0..=2.0).contains(&p) {
            return Err(crate::error::ApiError(
                crate::error::SwarmError::Validation(format!(
                    "presence_penalty must be between -2 and 2, got {p}"
                )),
            ));
        }
    }
    if let Some(f) = frequency_penalty {
        if !(-2.0..=2.0).contains(&f) {
            return Err(crate::error::ApiError(
                crate::error::SwarmError::Validation(format!(
                    "frequency_penalty must be between -2 and 2, got {f}"
                )),
            ));
        }
    }
    Ok(())
}

/// Validate stop sequences (shared between OpenAI and Anthropic handlers).
pub(crate) fn validate_stop_sequences(stops: &[String]) -> Result<(), crate::error::ApiError> {
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation(format!(
                "Too many stop sequences (max {MAX_STOP_SEQUENCES})"
            )),
        ));
    }
    if stops.iter().any(|s| s.is_empty() || s.len() > 256) {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation("Stop sequences must be 1–256 chars each".into()),
        ));
    }
    Ok(())
}

/// Validate total prompt content size against per-message and total limits.
pub(crate) fn validate_content_size(
    content_sizes: impl Iterator<Item = usize>,
) -> Result<(), crate::error::ApiError> {
    const MAX_MESSAGE_CONTENT_BYTES: usize = 2 * 1024 * 1024;
    const MAX_TOTAL_PROMPT_BYTES: usize = 4 * 1024 * 1024;
    let mut total: usize = 0;
    for size in content_sizes {
        if size > MAX_MESSAGE_CONTENT_BYTES {
            return Err(crate::error::ApiError(
                crate::error::SwarmError::Validation(
                    "Message content too large (max 2MB per message)".into(),
                ),
            ));
        }
        total = total.saturating_add(size);
    }
    if total > MAX_TOTAL_PROMPT_BYTES {
        return Err(crate::error::ApiError(
            crate::error::SwarmError::Validation(format!(
                "Total prompt content too large ({total} bytes, max {MAX_TOTAL_PROMPT_BYTES}). Reduce your messages."
            )),
        ));
    }
    Ok(())
}

/// Validate a tools array, on every surface: its size, and what each
/// definition means — a name to call the tool by, no two tools alike, and
/// parameters that are an object schema ([`parameters_problem`]). Each was a
/// 200 until 2026-12-18 (field report): an empty name, two tools of one name,
/// `parameters: "hello"`, `{"type": "nonsense"}` and `required: "city"` — a
/// tool that can never be called, or called ambiguously, described to the
/// model anyway. OpenAI and Anthropic refuse each by name. A name with a dot or
/// a space is still taken: a model here calls it as written, so refusing it
/// would refuse a tool that works.
/// `name_fn`, `desc_fn` and `schema_fn` extract fields from each tool.
pub(crate) fn validate_tools<T>(
    tools: &[T],
    name_fn: impl Fn(&T) -> Option<&str>,
    desc_fn: impl Fn(&T) -> Option<&str>,
    schema_fn: impl Fn(&T) -> Option<&serde_json::Value>,
) -> Result<(), crate::error::ApiError> {
    let refuse = |message: String| {
        Err(crate::error::ApiError(
            crate::error::SwarmError::Validation(message),
        ))
    };
    if tools.len() > MAX_TOOLS {
        return refuse(format!("Too many tools (max {MAX_TOOLS})"));
    }
    let mut named = std::collections::HashSet::new();
    for (i, tool) in tools.iter().enumerate() {
        if let Some(name) = name_fn(tool) {
            if name.trim().is_empty() {
                return refuse(format!(
                    "tools[{i}] has no name — a tool is called by its name"
                ));
            }
            if !named.insert(name) {
                return refuse(format!(
                    "tools[{i}] is named {name:?}, as an earlier tool is — a call names one \
                     tool, so each needs a name of its own"
                ));
            }
            if name.len() > MAX_TOOL_NAME_LEN {
                return Err(crate::error::ApiError(
                    crate::error::SwarmError::Validation(format!(
                        "Tool name too long: {} chars (max {MAX_TOOL_NAME_LEN})",
                        name.len()
                    )),
                ));
            }
        }
        if let Some(desc) = desc_fn(tool) {
            if desc.len() > MAX_TOOL_DESCRIPTION_LEN {
                return Err(crate::error::ApiError(
                    crate::error::SwarmError::Validation(format!(
                        "Tool description too long: {} chars (max {MAX_TOOL_DESCRIPTION_LEN})",
                        desc.len()
                    )),
                ));
            }
        }
        if let Some(schema) = schema_fn(tool) {
            if schema.to_string().len() > MAX_TOOL_SCHEMA_BYTES {
                return refuse("Tool parameters/schema too large (max 64KB)".into());
            }
            if let Some(why) = parameters_problem(schema) {
                return refuse(format!("tools[{i}] parameters {why}"));
            }
        }
    }
    Ok(())
}

/// What makes a tool's parameters unusable, if anything. A call's arguments
/// are one JSON object, so the schema must describe an object: a JSON object
/// itself, its top-level `type` (where given) `"object"`, its `properties` an
/// object and its `required` a list of property names. `null` is no
/// parameters. Anything past that shape (`anyOf`, `$defs`, formats) is the
/// model's and the caller's business, as it is OpenAI's.
fn parameters_problem(schema: &serde_json::Value) -> Option<String> {
    use serde_json::Value;
    if schema.is_null() {
        return None;
    }
    let Some(object) = schema.as_object() else {
        return Some(format!("must be a JSON Schema object, got {schema}"));
    };
    match object.get("type") {
        None => {}
        Some(Value::String(kind)) if kind == "object" => {}
        Some(other) => {
            return Some(format!(
                "must describe an object (a call's arguments are one), so its type must be \
                 \"object\", got {other}"
            ))
        }
    }
    // A null field is an absent one, as llama.cpp reads it (`json-schema.cpp`
    // takes `required` only when it is a list): schema generators that write
    // every field (Go structs without `omitempty`) send `"required": null`,
    // and .351 took them.
    if object
        .get("properties")
        .is_some_and(|p| !p.is_object() && !p.is_null())
    {
        return Some("properties must be an object of property schemas".into());
    }
    match object.get("required").filter(|r| !r.is_null()) {
        Some(required)
            if !required
                .as_array()
                .is_some_and(|r| r.iter().all(Value::is_string)) =>
        {
            Some(format!(
                "required must be a list of property names, got {required}"
            ))
        }
        _ => None,
    }
}

/// How many of a model's shards this node holds, and how many are reachable
/// network-wide right now.
///
/// The single answer to "can this node serve the model itself". `/v1/models`
/// used to label a model `local` when it matched `loaded_model_info` — the
/// most-recently-loaded singleton — which had nothing to do with shard
/// possession. A tester found the flag effectively inverted: four models held
/// completely (4/4, 3/3, 2/2) were reported `network`, while the only partially
/// held model (2/8) was reported `local`, because it happened to be the last one
/// touched. A client choosing models by `owned_by` to avoid network round trips
/// picked exactly wrong. `/api/admin/shard-storage` was already correct because
/// it counted shards; this is that computation, shared.
///
/// The global count uses `any_holder_reachable`, matching the scheduler's
/// liveness oracle, so a departed peer's stale announce cannot make a model look
/// servable when it is not.
/// How this node can serve `model_id`: `"local"`, `"hybrid"` or `"network"`.
///
/// The single classifier behind `/v1/models`' `owned_by` and the MCP model
/// list, because they were answering differently. MCP built its "local" entry
/// by slugifying `loaded_model_info.name` — a GGUF-internal name like
/// `tinyllama_tinyllama-1.1b-chat-v1.0`, whose slug
/// (`tinyllamatinyllama-1.1b-chat-v1.0`, underscore stripped) **is not a model
/// id at all**. An MCP client was handed that id, and every call using it was
/// rejected with "Model not available"; the genuinely local model appeared
/// separately in the same list, labelled `network`.
///
/// Deriving the answer from shard holdings instead means there is one rule.
/// `hybrid` is reported honestly rather than rounded to `local` — holding some
/// shards is not the same as being able to answer alone.
///
/// **And holding every shard is not answering either.** `local` is a model a
/// request would be ANSWERED here — the router's own predicate,
/// [`crate::daemon::SharedState::local_fast_path_for`], which the model list's
/// `runs_here` asks too. A processor-only node short of memory holds small
/// models whole and stands its fast path aside for a peer, and they were
/// listed `local` while every reply came from that peer (field report
/// 2026-12-18). A whole model answered elsewhere is `network`: the network
/// answers it.
pub(crate) fn model_source_for(
    shared: &crate::daemon::SharedState,
    model_id: &str,
) -> &'static str {
    let id = crate::types::ModelId(model_id.to_string());
    let Some(m) = shared.model_registry.get_manifest(&id) else {
        // No manifest: it is servable (we listed it) but we cannot count shards.
        return "network";
    };
    let (local, _reachable) = count_shard_availability(&m, shared);
    // `None` / `Unasked` / `NO_REQUEST`: a listing answers for the node, not
    // for a request (as the model list's `runs_here` does).
    source_of(m.shard_count, local, || {
        shared.local_fast_path_for(
            &id,
            None,
            crate::types::KeepAsked::Unasked,
            crate::inference::pipeline::FastPathNeeds::NO_REQUEST,
        )
    })
}

/// [`model_source_for`]'s rule over what it read: `held` of `shard_count`
/// parts here, and whether a request would be answered here — asked only for
/// a model held whole, the only one that could be (it prices the model).
fn source_of(shard_count: u32, held: usize, answered_here: impl FnOnce() -> bool) -> &'static str {
    if shard_count > 0 && held == shard_count as usize {
        if answered_here() {
            "local"
        } else {
            "network"
        }
    } else if held > 0 {
        "hybrid"
    } else {
        "network"
    }
}

#[cfg(test)]
mod model_source_tests {
    use super::source_of;

    /// A model held whole is `local` only where a request would be answered
    /// here: a node short of memory that hands it to a peer lists it
    /// `network` (field report 2026-12-18: three small models listed `local`,
    /// every reply computed by a peer). Holding part of one is `hybrid`
    /// without pricing anything.
    #[test]
    fn a_model_held_whole_is_local_only_where_it_is_answered() {
        assert_eq!(source_of(4, 4, || true), "local");
        assert_eq!(source_of(4, 4, || false), "network");
        assert_eq!(source_of(4, 2, || unreachable!("priced a part")), "hybrid");
        assert_eq!(
            source_of(4, 0, || unreachable!("priced nothing")),
            "network"
        );
        assert_eq!(source_of(0, 0, || unreachable!("no parts")), "network");
    }
}

pub(crate) fn count_shard_availability(
    m: &crate::types::ModelManifest,
    shared: &crate::daemon::SharedState,
) -> (usize, usize) {
    let local_node_id = shared.identity.node_id().clone();
    let mut local_count = 0usize;
    let mut global_count = 0usize;
    for idx in 0..m.shard_count {
        let sid = crate::types::ShardId {
            model_id: m.id.clone(),
            index: idx,
        };
        let holders = shared.model_registry.shard_holders(&sid);
        if holders.contains(&local_node_id) {
            local_count += 1;
        }
        if shared.any_holder_reachable(&holders) {
            global_count += 1;
        }
    }
    (local_count, global_count)
}

/// Build a credit balance summary JSON object.
///
/// `lifetime_refunded` and `net_spent` are reported alongside the raw counters
/// because `lifetime_spent` is GROSS reservations and stays monotonic across
/// refunds. Publishing only earned/spent/balance made a healthy node look
/// broken — reported 2026-07-29 as a ~905k "arithmetic anomaly" that was
/// simply 97% of that node's reservations being refunded after failed
/// requests. See `CreditBalance::lifetime_refunded`.
pub(crate) fn credit_summary_json(credit: &swarmllm_types::CreditBalance) -> serde_json::Value {
    serde_json::json!({
        "balance": credit.balance,
        "lifetime_earned": credit.lifetime_earned,
        "lifetime_spent": credit.lifetime_spent,
        "lifetime_refunded": credit.lifetime_refunded,
        "net_spent": credit.net_spent(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal tool shape for exercising validate_tools' field extractors.
    struct Tool {
        name: &'static str,
        desc: String,
        schema: serde_json::Value,
    }

    fn check(tools: &[Tool]) -> Result<(), crate::error::ApiError> {
        validate_tools(
            tools,
            |t| Some(t.name),
            |t| Some(t.desc.as_str()),
            |t| Some(&t.schema),
        )
    }

    fn object_schema() -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]})
    }

    /// **A tool that can never be called, or called ambiguously, is refused by
    /// name** (field report 2026-12-18): each of these was a 200 on all three
    /// surfaces, the tool described to the model anyway.
    #[test]
    fn a_tool_definition_is_checked_for_meaning_not_only_size() {
        let tool = |name: &'static str, schema: serde_json::Value| Tool {
            name,
            desc: String::new(),
            schema,
        };
        let refused = |tools: &[Tool], says: &str| {
            let err = check(tools).expect_err(says);
            assert!(err.0.to_string().contains(says), "{}", err.0);
        };
        refused(&[tool("", object_schema())], "has no name");
        refused(
            &[tool("a", object_schema()), tool("a", object_schema())],
            "as an earlier tool is",
        );
        refused(
            &[tool("a", serde_json::json!("hello"))],
            "JSON Schema object",
        );
        refused(
            &[tool("a", serde_json::json!({"type": "nonsense"}))],
            "\"object\"",
        );
        refused(
            &[tool(
                "a",
                serde_json::json!({"type": "object", "required": "city"}),
            )],
            "required must be a list",
        );
        refused(
            &[tool(
                "a",
                serde_json::json!({"type": "object", "properties": []}),
            )],
            "properties must be an object",
        );
        // What works is taken: no parameters, an empty schema, a dotted name,
        // and a schema whose generator wrote its unset fields as null.
        assert!(check(&[
            tool("get_weather", object_schema()),
            tool("none", serde_json::Value::Null),
            tool("empty", serde_json::json!({})),
            tool(
                "nulls",
                serde_json::json!({"type": "object", "properties": null, "required": null}),
            ),
            tool("mcp.server.tool", object_schema()),
        ])
        .is_ok());
    }

    #[test]
    fn accepts_claude_code_scale_tool_description() {
        // Claude Code's built-in Bash tool description is ~6 KB (external report
        // 2026-07-24). A stock `claude` session must connect on its first request,
        // so the cap has to clear that comfortably.
        let tool = Tool {
            name: "Bash",
            desc: "x".repeat(6_174),
            schema: object_schema(),
        };
        assert!(check(&[tool]).is_ok());
    }

    #[test]
    fn still_rejects_abusive_tool_description() {
        // The cap is an abuse guard, not gone — a description past 32 KB is refused.
        let tool = Tool {
            name: "Bash",
            desc: "x".repeat(MAX_TOOL_DESCRIPTION_LEN + 1),
            schema: object_schema(),
        };
        assert!(check(&[tool]).is_err());
    }

    #[test]
    fn tool_description_cap_covers_claude_code_toolset_headroom() {
        // Compile-time guard against a future re-tightening below Claude Code's
        // real needs (its Bash tool description is ~6 KB); this build fails if
        // the cap is ever dropped under 2× that.
        const { assert!(MAX_TOOL_DESCRIPTION_LEN >= 6_174 * 2) };
    }

    #[tokio::test]
    async fn sse_send_live_true_when_consumer_reads() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<u8>(4);
        assert!(sse_send_live(&tx, 7u8).await);
        assert_eq!(rx.recv().await, Some(7));
    }

    /// A consumer that falls behind must slow the generator down, not end the
    /// reply. Field-reported on v0.3.172: every streamed response stopped at
    /// exactly 65 completion tokens — 64 buffered plus the one that could not
    /// fit — with `finish_reason: "stop"`, on two models, two devices, with and
    /// without tools, purely from setting `"stream": true`.
    ///
    /// Modelled on the real shape: a synchronous generation loop that keeps
    /// going only while its send says so, against a consumer slower than it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_consumer_that_falls_behind_slows_generation_instead_of_ending_it() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<u32>(4);
        const TOKENS: u32 = 40;

        let consumer = tokio::spawn(async move {
            let mut got = Vec::new();
            while let Some(v) = rx.recv().await {
                got.push(v);
                // Slower than the producer, which is the whole point.
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            got
        });

        let produced = tokio::task::spawn_blocking(move || {
            let mut n = 0;
            for i in 0..TOKENS {
                if !sse_send_live_blocking(&tx, i) {
                    break;
                }
                n += 1;
            }
            n
        })
        .await
        .unwrap();

        assert_eq!(
            produced, TOKENS,
            "generation stopped early on backpressure: produced {produced} of {TOKENS}"
        );
        let got = consumer.await.unwrap();
        assert_eq!(
            got,
            (0..TOKENS).collect::<Vec<_>>(),
            "tokens lost or reordered"
        );
    }

    /// The null control for the test above: `try_send(..).is_ok()` — the shape
    /// every generation callback used — stops at the buffer's capacity against
    /// a consumer that has not started reading. Without this, a passing test
    /// above proves only that 40 tokens fit somewhere.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn try_send_is_ok_ends_the_reply_at_the_buffers_capacity() {
        let (tx, _rx) = tokio::sync::mpsc::channel::<u32>(4);
        let mut produced = 0;
        for i in 0..40u32 {
            if tx.try_send(i).is_err() {
                break;
            }
            produced += 1;
        }
        assert_eq!(
            produced, 4,
            "the defect this fix removes should stop at capacity, not {produced}"
        );
    }

    /// A departed client still stops generation immediately — waiting for room
    /// must not become waiting forever.
    #[test]
    fn sse_send_live_blocking_false_when_consumer_closed() {
        let (tx, rx) = tokio::sync::mpsc::channel::<u8>(4);
        drop(rx);
        let started = std::time::Instant::now();
        assert!(!sse_send_live_blocking(&tx, 7u8));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "a closed channel must be detected at once, not waited out"
        );
    }

    #[tokio::test]
    async fn sse_send_live_false_when_consumer_closed() {
        // A dropped receiver (client closed the connection) → "consumer gone".
        let (tx, rx) = tokio::sync::mpsc::channel::<u8>(4);
        drop(rx);
        assert!(!sse_send_live(&tx, 7u8).await);
    }
}

#[cfg(test)]
mod prefix_within_bytes_tests {
    use super::prefix_within_bytes;

    /// Every cut point across a run of 3- and 4-byte characters lands on a
    /// boundary and never exceeds the limit — the byte slice it replaced
    /// panicked on two of every three limits here.
    #[test]
    fn a_limit_inside_a_character_backs_off_to_the_boundary() {
        let s = "a用户💬é".repeat(20);
        for max in 0..=s.len() + 1 {
            let got = prefix_within_bytes(&s, max);
            assert!(got.len() <= max, "max {max}: got {} bytes", got.len());
            assert!(s.starts_with(got));
            assert!(
                got.len() + 4 > max.min(s.len()),
                "max {max}: backed off further than one character ({} bytes)",
                got.len()
            );
        }
        assert_eq!(prefix_within_bytes("short", 200), "short");
    }
}
