//! Core types exposed by the inference router: commands, queued requests,
//! streaming events, and the output struct returned to API callers.

use tokio::sync::{mpsc, oneshot};

use crate::error::SwarmError;
use crate::inference::executor::GenerationResult;
use crate::types::{InferenceRequest, SwarmMessage};

/// Result channel for returning inference output to API callers.
pub type InferenceResultTx = oneshot::Sender<Result<InferenceOutput, SwarmError>>;

/// Sender for incremental streaming tokens from distributed inference.
///
/// A newtype around the channel rather than a bare `mpsc::Sender` so that
/// **time-to-first-token is stamped at the one place every path funnels
/// through**. Tokens are emitted from seven sites across `local_exec`,
/// `process_pool`, `dsd`, `speculative`, `ngram_only_spec` and
/// `pipeline/mod`; stamping TTFT at each is exactly the "one invariant, N
/// paths" defect in `.claude/rules/architecture.md` — a new emit site would
/// silently report no TTFT. Here a new site inherits it for free.
///
/// The API surface mirrors `mpsc::Sender` (`send`, `try_send`, `is_closed`,
/// `closed`, `Clone`) so call sites read unchanged.
#[derive(Clone)]
pub struct StreamingTokenTx {
    inner: mpsc::Sender<StreamingTokenEvent>,
    /// `None` on paths with no trace (tests, internal fan-out). The wrapper
    /// still forwards; it just records nothing.
    trace: Option<std::sync::Arc<crate::inference::trace::RequestTrace>>,
    /// The same trace, for the receiver — see [`StreamingTokenRx::route`].
    shared: TraceSlot,
    /// Whether the prompt left the reply inside a reasoning block, told by
    /// whatever renders it and read by the receiver's buffer (#392) — see
    /// [`StreamingTokenTx::note_prompt_opened`].
    opened: crate::inference::PromptOpenedSlot,
    /// How the reply was guessed ahead — see
    /// [`StreamingTokenTx::note_how_guessed`].
    guessed: HowGuessedSlot,
}

/// How a reply was guessed ahead (`HowGuessed`), told by the pool when its
/// worker finishes and read by whoever answers a requester with the reply's
/// last frame (`dispatch::remote_generate`). Through the channel, like the
/// trace and the prompt's verdict: the reply's output type has two dozen
/// builders and only this one reader.
#[derive(Clone, Default)]
pub(crate) struct HowGuessedSlot(std::sync::Arc<std::sync::OnceLock<crate::types::HowGuessed>>);

impl HowGuessedSlot {
    /// What the pool was told, `None` if nothing was (an older path, a split).
    pub(crate) fn get(&self) -> Option<crate::types::HowGuessed> {
        self.0.get().cloned()
    }
}

/// The trace a channel's sender was given, readable by its receiver.
///
/// The router makes a streamed request's trace at admission and attaches it to
/// the sender it was handed (`with_trace`); the API code holding the receiver
/// never sees it. Shared through the channel rather than looked up in
/// `active_traces`, which only the distributed path writes and which is
/// cleared the moment the router finishes — possibly before the reader has
/// taken the last token.
type TraceSlot =
    std::sync::Arc<std::sync::OnceLock<std::sync::Arc<crate::inference::trace::RequestTrace>>>;

/// The receiving end of a [`StreamingTokenTx`]: the token stream, and the
/// route of the request it carries.
pub struct StreamingTokenRx {
    inner: mpsc::Receiver<StreamingTokenEvent>,
    shared: TraceSlot,
    opened: crate::inference::PromptOpenedSlot,
    guessed: HowGuessedSlot,
}

impl StreamingTokenRx {
    pub async fn recv(&mut self) -> Option<StreamingTokenEvent> {
        self.inner.recv().await
    }

    pub fn try_recv(&mut self) -> Result<StreamingTokenEvent, mpsc::error::TryRecvError> {
        self.inner.try_recv()
    }

    /// The route this request is being served on — `None` until a trace is
    /// attached, and on paths that have none.
    ///
    /// Read when the reply FINISHES, which is what a streamed reply reports in
    /// its body (#251 (3)): every re-plan has happened by then, so it is the
    /// route a non-streamed reply's headers give for the same request.
    pub fn route(&self) -> Option<crate::inference::trace::RouteSummary> {
        self.shared.get().map(|t| t.snapshot().route_summary())
    }

    /// Where this reply's reader learns whether the prompt left it inside a
    /// reasoning block (#392): handed to `tool_parse::StreamingToolText`,
    /// which reads it when the reply's first character arrives — the prompt
    /// is rendered after the stream exists, before any token is sent.
    pub(crate) fn prompt_opened(&self) -> crate::inference::PromptOpenedSlot {
        self.opened.clone()
    }

    /// Where this reply's writer says how it guessed ahead, read once the
    /// reply is done — taken before the receiver moves into a reading task.
    pub(crate) fn how_guessed(&self) -> HowGuessedSlot {
        self.guessed.clone()
    }
}

impl StreamingTokenTx {
    /// Create the channel. Preferred over building an `mpsc::channel` by hand
    /// so the sender is always the traced wrapper.
    pub fn channel(capacity: usize) -> (Self, StreamingTokenRx) {
        let (inner, rx) = mpsc::channel(capacity);
        let shared = TraceSlot::default();
        let opened = crate::inference::PromptOpenedSlot::default();
        let guessed = HowGuessedSlot::default();
        (
            Self {
                inner,
                trace: None,
                shared: shared.clone(),
                opened: opened.clone(),
                guessed: guessed.clone(),
            },
            StreamingTokenRx {
                inner: rx,
                shared,
                opened,
                guessed,
            },
        )
    }

    /// Tell the reader how the reply was guessed ahead (`HowGuessed`).
    /// Called by `ModelProcessPool::generate` when its worker finishes; the
    /// first word stands.
    pub(crate) fn note_how_guessed(&self, how: crate::types::HowGuessed) {
        let _ = self.guessed.0.set(how);
    }

    /// Tell the reader whether the prompt left the reply inside a reasoning
    /// block (`inference::PromptOpened`, #392). Called where the prompt is
    /// rendered, before the first token: `PipelineExecutor::execute`,
    /// `ModelProcessPool::generate` and the in-process executor's two paths.
    /// The first verdict stands — a continued reply keeps its first attempt's.
    pub(crate) fn note_prompt_opened(&self, verdict: crate::inference::PromptOpened) {
        self.opened.note(verdict);
    }

    /// What [`note_prompt_opened`](Self::note_prompt_opened) was told —
    /// `Nothing` if nothing was. A continued reply is finalised whole with it.
    pub(crate) fn prompt_opened(&self) -> crate::inference::PromptOpened {
        self.opened.get()
    }

    /// Attach the trace whose TTFT this channel should stamp, and whose route
    /// its receiver reports.
    pub fn with_trace(
        mut self,
        trace: std::sync::Arc<crate::inference::trace::RequestTrace>,
    ) -> Self {
        // A channel carries one request, so one trace: a second attach (none
        // today) keeps the first for the receiver.
        let _ = self.shared.set(trace.clone());
        self.trace = Some(trace);
        self
    }

    /// Stamp on the first event that carries actual text. The terminal
    /// `finish_reason` event has an empty `text` and must not count as the
    /// first token — otherwise a zero-token response would report a TTFT.
    #[inline]
    fn stamp(&self, event: &StreamingTokenEvent) {
        if !event.text.is_empty() {
            if let Some(ref t) = self.trace {
                t.mark_first_token();
            }
        }
    }

    /// Record text the reader has now been handed — what a continuation
    /// resumes from (FUTURE_WORK #236). Only after the send succeeded: a token
    /// that never reached the reader must not be resumed past.
    #[inline]
    fn delivered(&self, text: &str) {
        if let Some(ref t) = self.trace {
            t.note_streamed(text);
        }
    }

    pub async fn send(
        &self,
        event: StreamingTokenEvent,
    ) -> Result<(), mpsc::error::SendError<StreamingTokenEvent>> {
        self.stamp(&event);
        let text = event.text.clone();
        let sent = self.inner.send(event).await;
        if sent.is_ok() {
            self.delivered(&text);
        }
        sent
    }

    pub fn try_send(
        &self,
        event: StreamingTokenEvent,
    ) -> Result<(), mpsc::error::TrySendError<StreamingTokenEvent>> {
        self.stamp(&event);
        let text = event.text.clone();
        let sent = self.inner.try_send(event);
        if sent.is_ok() {
            self.delivered(&text);
        }
        sent
    }

    /// Hand a token to the consumer from a synchronous generation loop,
    /// waiting for room instead of reading a full buffer as a departed client.
    ///
    /// Returns `false` only when generation should genuinely stop — the
    /// receiver is gone, or it has stopped reading for longer than a live
    /// client ever would. **This is what a generation callback must use**;
    /// `try_send(..).is_ok()` ends the reply the moment the consumer falls one
    /// buffer behind, which on this channel's 64 slots is a cutoff at 65
    /// tokens. See `api::sse_send_live_blocking`.
    pub fn send_live_blocking(&self, event: StreamingTokenEvent) -> bool {
        // Stamp before the offer, as `try_send` does: TTFT is when the token
        // was ready, not when a busy consumer got round to taking it.
        self.stamp(&event);
        let text = event.text.clone();
        let sent = crate::api::sse_send_live_blocking(&self.inner, event);
        if sent {
            self.delivered(&text);
        }
        sent
    }

    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    /// Resolves when the RECEIVER is dropped — consumer-liveness watch.
    pub async fn closed(&self) {
        self.inner.closed().await
    }
}

/// A queued inference request with its result channel and priority ordering.
pub(super) struct QueuedRequest {
    pub(super) request: InferenceRequest,
    pub(super) result_tx: InferenceResultTx,
    /// If set, tokens are sent incrementally for SSE streaming.
    pub(super) token_tx: Option<StreamingTokenTx>,
    /// Routing + performance record. Created at enqueue so queue wait is
    /// measured from admission rather than from dispatch.
    pub(super) trace: std::sync::Arc<crate::inference::trace::RequestTrace>,
}

impl Eq for QueuedRequest {}
impl PartialEq for QueuedRequest {
    fn eq(&self, other: &Self) -> bool {
        self.request.priority == other.request.priority
            && self.request.created_at == other.request.created_at
    }
}

impl PartialOrd for QueuedRequest {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedRequest {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Higher priority first, then earlier created_at (FIFO within same tier)
        self.request
            .priority
            .cmp(&other.request.priority)
            .then_with(|| other.request.created_at.cmp(&self.request.created_at))
    }
}

/// How long a reply's prompt was and how much of it was not read again: what
/// every surface writes its usage from, so none can report one without the
/// other (#720).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PromptCounts {
    pub tokens: u32,
    /// The tokens at its front whose attention state was already in memory.
    /// `None` where the path does not know, which is never told as 0.
    pub cached: Option<u32>,
}

impl PromptCounts {
    /// `cached` may be another computer's word: never more than the prompt.
    pub fn new(tokens: u32, cached: Option<u32>) -> Self {
        Self {
            tokens,
            cached: cached.map(|c| c.min(tokens)),
        }
    }
}

/// Output from a completed inference request.
#[derive(Debug, Clone)]
pub struct InferenceOutput {
    pub request_id: uuid::Uuid,
    pub content: String,
    /// A reasoning model's closed scratchpad, which `finalize_reply_text` took
    /// off the front of `content` — from that call's `FinishedReply`, the
    /// FIRST one for this text (a second finds none). `None` when there was
    /// none, and on paths whose text never held one (a cloud provider's).
    /// OpenAI's non-streamed reply shows it as `message.reasoning_content`, as
    /// its stream sends `delta.reasoning_content`; Anthropic withholds it, as
    /// its stream does (#141).
    pub reasoning: Option<String>,
    pub prompt_tokens: u32,
    /// How many of them were not read again ([`PromptCounts::cached`]).
    pub cached_prompt_tokens: Option<u32>,
    pub completion_tokens: u32,
    pub finish_reason: String,
    /// The session ID for multi-turn KV-cache reuse. Echoed back from the
    /// request or auto-generated if the router created one.
    pub session_id: Option<String>,
    /// Per-token log probabilities (populated when logprobs=true in request).
    pub token_logprobs: Vec<TokenLogProbEntry>,
    /// The user-provided stop sequence that triggered termination, if any.
    /// Populated only when `finish_reason == "stop"` AND a sequence from
    /// `SamplingParams.stop` matched the accumulated text. Anthropic's
    /// `/v1/messages` response contract requires this in the
    /// `stop_sequence` field; OpenAI doesn't expose it but it's harmless
    /// extra metadata for compatible clients.
    pub matched_stop_sequence: Option<String>,
    /// Route and timing, attached at the router's completion arm so the API
    /// layer can render response headers.
    ///
    /// `None` on paths that never reached the router — the cloud proxy, and the
    /// rejections that fail before dispatch. Those have no swarm route to
    /// report, so the headers are omitted rather than guessed at.
    pub trace: Option<crate::inference::trace::TraceSnapshot>,
}

impl InferenceOutput {
    pub(crate) fn prompt_counts(&self) -> PromptCounts {
        PromptCounts::new(self.prompt_tokens, self.cached_prompt_tokens)
    }

    /// Build an `InferenceOutput` from a local executor's `GenerationResult`.
    /// Used by the six local-execution sites (single-node + the streaming and
    /// non-streaming variants of local-exec and the distributed-exec early-
    /// return path) that all pin `token_logprobs: vec![]`. When per-token
    /// logprob plumbing reaches these paths, swap the `vec![]` here for the
    /// real value.
    pub(crate) fn from_gen_result(
        request_id: uuid::Uuid,
        session_id: Option<String>,
        content: String,
        finish_reason: String,
        gen_result: &GenerationResult,
    ) -> Self {
        Self {
            request_id,
            content,
            reasoning: gen_result.reasoning.clone(),
            prompt_tokens: gen_result.prompt_tokens,
            cached_prompt_tokens: None,
            completion_tokens: gen_result.completion_tokens,
            finish_reason,
            session_id,
            token_logprobs: vec![],
            matched_stop_sequence: gen_result.matched_stop_sequence.clone(),
            trace: None,
        }
    }
}

/// A single token's log probability info for the logprobs response field.
/// Canonical definition lives in `swarmllm-types` so it can also be carried
/// in `LayerResult` over the distributed-pipeline wire.
pub use swarmllm_types::TokenLogProbEntry;

/// A single token event sent during streaming distributed inference.
#[derive(Debug, Clone)]
pub struct StreamingTokenEvent {
    pub text: String,
    pub finish_reason: Option<String>,
    /// Set on the final event (`finish_reason: Some("stop")`) when a
    /// user-provided stop sequence matched. The Anthropic SSE handler
    /// reads this to populate `message_delta.delta.stop_sequence`.
    /// Empty/intermediate token events leave this as `None`.
    pub matched_stop_sequence: Option<String>,
}

/// Command sent to the InferenceRouter from the API layer or network.
pub enum RouterCommand {
    /// Submit a new inference request with a channel for the result.
    Submit {
        request: InferenceRequest,
        result_tx: InferenceResultTx,
    },
    /// Submit a streaming inference request. Tokens are sent incrementally
    /// on `token_tx`. The final `InferenceOutput` is still sent on `result_tx`
    /// for stats/credit accounting.
    StreamSubmit {
        request: InferenceRequest,
        result_tx: InferenceResultTx,
        token_tx: StreamingTokenTx,
    },
    /// Plan a request this node already tried OUTSIDE the router: the local
    /// fast path, refused by this node's memory before any token
    /// (`api::openai::streaming::replan_after_local_refusal`). The router
    /// continues `trace` rather than starting a record of its own, so the
    /// reply names the attempt here and the route that served it (#302), and
    /// the request is counted once. Streamed when `token_tx` is set.
    Replan {
        request: InferenceRequest,
        result_tx: InferenceResultTx,
        token_tx: Option<StreamingTokenTx>,
        trace: std::sync::Arc<crate::inference::trace::RequestTrace>,
    },
    /// A network message relevant to inference (LayerForward, LayerResult, etc.)
    NetworkMessage(Box<SwarmMessage>),
    /// Update multi-turn KV-cache token count after inference completes.
    UpdateCacheTokens {
        session_id: String,
        total_tokens: u32,
        prompt: String,
    },
}

/// Hand a finished request's result to whoever is waiting for it, and — when
/// nobody is — say truthfully which of the two reasons applies.
///
/// A `oneshot` send fails whenever the receiver has been dropped, and that
/// covers two situations a log reader needs to tell apart:
///
/// - **The client went away.** For every non-streaming caller
///   (`api::submit_to_router`, and so ordinary chat, the Anthropic surface,
///   MCP, the Responses background task and the fan-out tools) the future
///   holding `result_rx` IS the client's connection, so a drop there really is
///   a disconnect and worth a warning.
/// - **Nobody needed it.** A streaming caller that has already delivered every
///   token and its `finish_reason` reads `result_rx` only to answer
///   `stream_options.include_usage`. With usage off — the default, and what
///   most OpenAI-compatible clients send — the SSE bridge simply returns, and
///   the receiver is gone by design. Every side effect the result carries
///   (`finalize_request`, `release_request_state`, the active-count decrement
///   and the queue wake) has already run at all three call sites, so nothing
///   is lost.
///
/// The old message asserted the first cause for both, and a successful stream
/// was therefore indistinguishable in the log from a client dropping the
/// connection mid-answer. Measured on the live node, 2 of 28 router-path
/// streams tripped it — it is a race between the SSE bridge returning and this
/// send, so it is intermittent, which is worse than constant: a reader cannot
/// even learn to discount it.
///
/// `InferenceRequest::cancel` is the discriminator and costs nothing — it is
/// already on the request at every send site, and the SSE loop sets it ONLY on
/// a genuine disconnect (`sse_tx.closed()`). So a cancelled request keeps the
/// warning; an uncancelled one is the ordinary case and logs at debug.
/// Hand a finished request's result to its caller, with its route attached.
///
/// **The trace is a REQUIRED parameter** — the rule `architecture.md` calls
/// "make the wrong call unrepresentable". The route the API reports in its
/// `x-swarm-route` headers is read off `InferenceOutput::trace`, and only
/// `dispatch_single` set it: the batched distributed path and the local
/// executor path each delivered a result with `trace: None`, so their replies
/// carried no route at all and a locally answered chat reply showed no label
/// (FUTURE_WORK #102). Every delivery goes through here, so here is where the
/// snapshot is taken.
pub(super) fn deliver_result(
    request: &InferenceRequest,
    result_tx: InferenceResultTx,
    mut output: Result<InferenceOutput, SwarmError>,
    trace: &crate::inference::trace::RequestTrace,
    path: &'static str,
) {
    if let Ok(ref mut result) = output {
        result.trace = Some(trace.snapshot());
    }
    let undelivered = match result_tx.send(output) {
        Ok(()) => return,
        Err(undelivered) => undelivered,
    };
    if request.is_cancelled() {
        // What was lost depends on what was being delivered. An ANSWER that
        // nobody collects is work thrown away and worth a warning; an error is
        // usually the cancellation itself, and saying "the answer was computed"
        // about it told a tester reading the log that a segment had finished
        // when it had just been told to stop (field report, 2026-09-25).
        match undelivered {
            Ok(_) => tracing::warn!(
                request_id = %request.id,
                path,
                "DIAG: result_tx receiver dropped after the client disconnected — \
                 the answer was computed and had nowhere to go"
            ),
            Err(e) => tracing::info!(
                request_id = %request.id,
                path,
                error = %e,
                "DIAG: result_tx receiver dropped after the client disconnected — \
                 the request ended without an answer, so nothing was lost"
            ),
        }
    } else {
        tracing::debug!(
            request_id = %request.id,
            path,
            "DIAG: result_tx receiver dropped without a cancellation — the caller \
             had everything it asked for (a stream that did not request usage \
             stats does not read this channel)"
        );
    }
}

#[cfg(test)]
mod deliver_result_tests {
    use super::*;
    use crate::types::ModelId;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    /// Records the LEVEL of every event emitted, which is the whole assertion:
    /// the message is chosen from the cancel flag, and a reader distinguishes
    /// the two cases by severity.
    #[derive(Clone)]
    struct Levels(Arc<Mutex<Vec<tracing::Level>>>);

    impl tracing::subscriber::Subscriber for Levels {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::Id {
            tracing::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::Id, _: &tracing::Id) {}
        fn event(&self, e: &tracing::Event<'_>) {
            self.0.lock().unwrap().push(*e.metadata().level());
        }
        fn enter(&self, _: &tracing::Id) {}
        fn exit(&self, _: &tracing::Id) {}
    }

    fn request(cancelled: bool) -> InferenceRequest {
        let mut r = InferenceRequest::local(
            ModelId("m".into()),
            Vec::new(),
            Default::default(),
            false,
            None,
            None,
            None,
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        );
        if cancelled {
            r.cancel = Some(Arc::new(AtomicBool::new(true)));
        }
        r
    }

    /// **Every delivered result carries its route** (#102). Only
    /// `dispatch_single` attached the trace; a reply from the batched
    /// distributed path or the local executor reached the API with
    /// `trace: None`, so it had no `x-swarm-route` header and the chat showed
    /// no route for it. The trace is now a required parameter of the one
    /// function all three call.
    #[test]
    fn a_delivered_result_carries_the_route_it_took() {
        let req = request(false);
        let trace = crate::inference::trace::RequestTrace::new(req.id, "m".to_string(), "chat");
        trace.mark_assembled(
            crate::inference::trace::Route::Local,
            crate::inference::trace::local_segment(&crate::types::NodeId([1u8; 32]), (0, 22)),
            0,
        );
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        let output = InferenceOutput {
            request_id: req.id,
            content: "hi".into(),
            reasoning: None,
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
            finish_reason: "stop".into(),
            session_id: None,
            token_logprobs: Vec::new(),
            matched_stop_sequence: None,
            trace: None,
        };
        deliver_result(&req, tx, Ok(output), &trace, "test");
        let got = rx.try_recv().expect("delivered").expect("ok");
        let snap = got.trace.expect("the route travels with the result");
        assert_eq!(snap.route.as_str(), "local");
        assert_eq!(snap.segments.len(), 1);
    }

    fn levels_when(cancelled: bool, take_the_result: bool) -> Vec<tracing::Level> {
        levels_delivering(cancelled, take_the_result, false)
    }

    fn levels_delivering(
        cancelled: bool,
        take_the_result: bool,
        answered: bool,
    ) -> Vec<tracing::Level> {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sub = Levels(seen.clone());
        let req = request(cancelled);
        let (tx, rx) = oneshot::channel();
        // The receiver is held for the whole send when the caller is still
        // waiting, and gone before it when nobody is — which is the only
        // difference the helper can see.
        let held = if take_the_result {
            Some(rx)
        } else {
            drop(rx);
            None
        };
        crate::test_log::capture(sub, || {
            let trace = crate::inference::trace::RequestTrace::new(req.id, "m".to_string(), "chat");
            let output = if answered {
                Ok(InferenceOutput {
                    request_id: req.id,
                    content: "hi".into(),
                    reasoning: None,
                    prompt_tokens: 1,
                    cached_prompt_tokens: None,
                    completion_tokens: 1,
                    finish_reason: "stop".into(),
                    session_id: None,
                    token_logprobs: Vec::new(),
                    matched_stop_sequence: None,
                    trace: None,
                })
            } else {
                Err(SwarmError::NoModelLoaded)
            };
            deliver_result(&req, tx, output, &trace, "test");
        });
        drop(held);
        let out = seen.lock().unwrap().clone();
        out
    }

    /// A stream that delivered every token and simply did not ask for usage
    /// stats drops the receiver by design. Warning about it says the client
    /// disconnected, which it did not — and a reader watching a healthy node
    /// sees a failure on every ordinary request.
    #[test]
    fn a_result_nobody_asked_for_is_not_reported_as_a_disconnect() {
        let levels = levels_when(false, false);
        assert_eq!(levels, vec![tracing::Level::DEBUG], "{levels:?}");
    }

    /// The control: the case the warning was written for still warns. Without
    /// the cancel flag being consulted, this and the test above are the same
    /// line at the same level, which is exactly the defect.
    #[test]
    fn a_result_that_had_nowhere_to_go_because_the_client_left_still_warns() {
        let levels = levels_delivering(true, false, true);
        assert_eq!(levels, vec![tracing::Level::WARN], "{levels:?}");
    }

    /// An ERROR that nobody collects after the client left is the ordinary end
    /// of a cancelled request, not a computed answer thrown away — the warning
    /// said "the answer was computed" of a segment that had just been told to
    /// stop (field report, 2026-09-25).
    #[test]
    fn a_cancelled_request_that_ended_in_error_does_not_claim_an_answer_was_lost() {
        let levels = levels_delivering(true, false, false);
        assert_eq!(levels, vec![tracing::Level::INFO], "{levels:?}");
    }

    /// The common path stays silent — nothing is logged when the result is
    /// delivered, whatever the cancel flag says.
    #[test]
    fn a_delivered_result_logs_nothing() {
        assert!(levels_when(false, true).is_empty());
        assert!(levels_when(true, true).is_empty());
    }
}

#[cfg(test)]
mod streaming_route_tests {
    use super::*;
    use crate::inference::trace::{local_segment, RequestTrace, Route};

    /// The receiver of a streamed request reports the route of the trace the
    /// ROUTER attached to the sender (#251 (3)) — the API code holding the
    /// receiver never sees that trace, and a streamed reply has no headers to
    /// carry the route in. Read live: a re-plan after the attach is what the
    /// receiver reports, as a non-streamed reply's headers would.
    #[test]
    fn a_stream_reader_sees_the_route_its_sender_was_given() {
        let (tx, rx) = StreamingTokenTx::channel(4);
        assert_eq!(rx.route(), None, "no trace attached, no route to report");

        let trace = std::sync::Arc::new(RequestTrace::new(uuid::Uuid::nil(), "m", "chat"));
        let me = crate::types::NodeId([7u8; 32]);
        trace.mark_assembled(Route::Distributed, local_segment(&me, (0, 22)), 0);
        let _tx = tx.with_trace(trace.clone());
        let first = rx.route().expect("the sender was given a trace");
        assert_eq!(first.route, "distributed");
        assert_eq!(first.segments, 1);

        trace.mark_assembled(Route::Local, local_segment(&me, (0, 22)), 0);
        assert_eq!(rx.route().map(|r| r.route), Some("local".to_string()));
    }
}
