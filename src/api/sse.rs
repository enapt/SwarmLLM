//! Provider-neutral streaming primitives shared by SSE endpoints.
//!
//! OpenAI and Anthropic formats are different enough that the final SSE
//! serialization lives in each provider module, but the intermediate event
//! type used between the inference loop and the SSE encoder is the same
//! shape for OpenAI-style streams and is kept here for reuse.

use tokio::sync::mpsc;

// ---- Raw SSE framing for non-axum-Sse streams ----
//
// Some handlers (Claude subscription, Claude Code sessions) produce a pre-
// formatted byte stream wrapped in `axum::body::Body::from_stream` rather
// than routing through `axum::response::Sse`. These helpers keep the `data:`
// and `event:` framing uniform across those handlers.

/// Format a value as an SSE `data:` frame (for byte streams).
/// Accepts any `serde::Serialize` — typed response structs or raw JSON values.
/// On serialization failure (e.g. NaN in a logprob) emits a structured error
/// event rather than an empty `data:` line — empty data is a valid SSE
/// no-op event and would silently hang clients waiting for a specific
/// payload (e.g. `[DONE]` or `message_stop`).
pub fn data_frame<S: serde::Serialize>(value: &S) -> bytes::Bytes {
    match serde_json::to_string(value) {
        Ok(json) => bytes::Bytes::from(format!("data: {json}\n\n")),
        Err(e) => {
            tracing::error!(error = %e, "SSE data_frame: serialization failed");
            bytes::Bytes::from_static(b"data: {\"error\":\"serialization_failed\"}\n\n")
        }
    }
}

/// Format a named SSE event frame (`event: ...\ndata: ...`) for byte streams.
pub fn event_frame<S: serde::Serialize>(event_type: &str, value: &S) -> bytes::Bytes {
    match serde_json::to_string(value) {
        Ok(json) => bytes::Bytes::from(format!("event: {event_type}\ndata: {json}\n\n")),
        Err(e) => {
            tracing::error!(error = %e, event_type, "SSE event_frame: serialization failed");
            bytes::Bytes::from(format!(
                "event: {event_type}\ndata: {{\"error\":\"serialization_failed\"}}\n\n"
            ))
        }
    }
}

/// Terminal `data: [DONE]` frame used by OpenAI-compatible streams.
pub fn done_frame() -> bytes::Bytes {
    bytes::Bytes::from_static(b"data: [DONE]\n\n")
}

/// Intermediate stream event emitted by the inference loop and consumed by
/// the OpenAI-format SSE encoder.
pub enum StreamEvent {
    Delta {
        content: Option<String>,
        role: Option<String>,
    },
    /// The reply finished: the chunk carrying `finish_reason`.
    ///
    /// Its own variant, with the route a REQUIRED field, because the finish
    /// chunk is where a streamed reply says which computers served it
    /// (`swarmllm.route`, #251 (3)) — it has no headers to say it in. As a
    /// field of `Delta` it would be one more thing for each of the producers
    /// to remember; here a new finish cannot be written without saying what
    /// its route was (`None` only where there is no swarm route).
    Finish {
        reason: String,
        route: Option<crate::inference::trace::RouteSummary>,
    },
    /// A failure, in the same terms the non-streaming sibling would report it.
    ///
    /// `error_type` is a required field rather than an encoder-side default
    /// precisely so a new call site has to say what kind of failure this is.
    /// The encoder used to stamp every one of them `server_error`, which told
    /// the caller that this server had broken when in fact their prompt was too
    /// long. Fill it from `crate::error::classify_error`, never by hand.
    ///
    /// `hint` / `hint_key` are the ACTIONABLE half, and they were absent here
    /// while the non-streaming envelope (`error.rs`'s `IntoResponse`) and the
    /// Anthropic surface both carried them — so the same failure told a
    /// streaming caller strictly less than a non-streaming one about what to
    /// do next. Prefer [`StreamEvent::from_error`], which fills all four from
    /// the single sources and cannot forget one.
    Error {
        message: String,
        error_type: &'static str,
        hint: Option<&'static str>,
        hint_key: Option<&'static str>,
        /// The status its non-streamed sibling answers with: a refusal that
        /// comes before the stream's first word is answered with it, as an
        /// HTTP failure (`hold_the_head`, #597).
        status: axum::http::StatusCode,
    },
    /// A complete set of tool calls recovered from a local model's output.
    ///
    /// Additive variant rather than a field on `Delta`, which has a dozen
    /// construction sites that have nothing to do with tools.
    ///
    /// Emitted as ONE event carrying whole calls rather than the fragment
    /// sequence a cloud provider streams. A local model's tool call can only be
    /// recognised once its text is complete — mid-stream we cannot tell a tool
    /// call from prose that happens to start with a brace — so fragments would
    /// mean emitting text we might have to retract. Clients that concatenate
    /// streamed `tool_calls` deltas handle a single complete delta correctly,
    /// since the index/id/name/arguments fields are all present at once.
    ToolCalls {
        calls: Vec<crate::api::openai::StreamToolCall>,
    },
    /// A reasoning model's scratchpad, as it is written — encoded as
    /// `delta.reasoning_content`, the field llama.cpp's server and DeepSeek's
    /// API stream it in (vLLM renamed its own to `reasoning`; Open WebUI reads
    /// both). Additive variant for the reason `ToolCalls` is one. Produced only
    /// by `tool_parse::StreamingToolText` in `ReasoningOut::Separate` mode.
    Reasoning {
        text: String,
    },
    /// OpenAI 2024+ spec: when the request includes
    /// `stream_options: {"include_usage": true}`, an extra terminal chunk
    /// is emitted right before `[DONE]` with `choices: []` and the usage
    /// object populated. This event carries the token counts to the
    /// encoder; emit it ONLY when the request opted in.
    Usage {
        prompt: crate::inference::router::PromptCounts,
        completion_tokens: u32,
    },
    Done,
}

impl StreamEvent {
    /// Turn a `SwarmError` into a streamed failure frame — the ONE way to build
    /// one from a typed error.
    ///
    /// It reads the two single sources together: `classify_error` for the kind,
    /// `error_hint_with_key` for the advice. Three call sites each rebuilt the
    /// first by hand and none of them carried the second, so a streaming caller
    /// got the message and never the hint, while the non-streaming sibling for
    /// the identical failure got both. A constructor rather than a doc note
    /// because "remember to add the hint too" is exactly the obligation this
    /// codebase has repeatedly shown does not survive a new call site.
    pub fn from_error(err: &crate::error::SwarmError) -> Self {
        let (hint_key, hint) = match crate::error::error_hint_with_key(err) {
            Some((key, text)) => (Some(key), Some(text)),
            None => (None, None),
        };
        let (status, _message, error_type) = crate::error::classify_error(err);
        StreamEvent::Error {
            message: err.to_string(),
            error_type,
            hint,
            hint_key,
            status,
        }
    }
}

/// Send the initial `role: "assistant"` delta that opens the streaming response.
/// Returns `false` if the client has already disconnected.
pub async fn send_role_preamble(tx: &mpsc::Sender<StreamEvent>) -> bool {
    tx.send(StreamEvent::Delta {
        content: None,
        role: Some("assistant".into()),
    })
    .await
    .is_ok()
}

/// The header by which a client that SHOWS the status lines asks for them more
/// often than a keep-alive needs: whole seconds, 1 to the keep-alive interval.
pub const STATUS_EVERY_HEADER: &str = "x-swarmllm-status-every";

/// How often a stream says what its request is doing, and so how long its head
/// waits for a first word ([`hold_the_head`]): the keep-alive interval, or what
/// [`STATUS_EVERY_HEADER`] asked for.
///
/// The chat page asks for 2 s. On the keep-alive's own clock it showed
/// "Thinking…" for the first 15 s of every wait, which is the whole of most
/// loads, and then renewed a countdown every 15 s (2026-12-28). A caller who
/// asks is one that reads a failure off an open stream too: a refusal later
/// than this is an `error` frame, as one past 15 s is for everybody.
///
/// Prior art: llama.cpp's server sends its prompt progress to a request that
/// asks (`return_progress`), on a clock of its own beside `--sse-ping-interval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusEvery(std::time::Duration);

impl Default for StatusEvery {
    fn default() -> Self {
        Self(HEAD_WAITS_AT_MOST)
    }
}

impl StatusEvery {
    /// What a request's header asks for; one this node cannot read is a 400.
    pub(crate) fn asked(headers: &axum::http::HeaderMap) -> Result<Self, crate::error::SwarmError> {
        let Some(value) = headers.get(STATUS_EVERY_HEADER) else {
            return Ok(Self::default());
        };
        let most = crate::api::SSE_KEEPALIVE_INTERVAL_SECS;
        value
            .to_str()
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .filter(|secs| (1..=most).contains(secs))
            .map(|secs| Self(std::time::Duration::from_secs(secs)))
            .ok_or_else(|| {
                crate::error::SwarmError::Validation(format!(
                    "the X-SwarmLLM-Status-Every header must be a whole number of seconds from 1 to {most}"
                ))
            })
    }

    pub(crate) fn interval(self) -> std::time::Duration {
        self.0
    }
}

/// How long a stream's response head waits for its first word (#597): the
/// keep-alive interval, so a client is never kept from anything it would have
/// been sent before its first keep-alive, and far inside the 300 s a Node
/// client (undici's `headersTimeout`) allows a head.
pub(crate) const HEAD_WAITS_AT_MOST: std::time::Duration =
    std::time::Duration::from_secs(crate::api::SSE_KEEPALIVE_INTERVAL_SECS);

/// What one event of a stream says about its first word.
pub(crate) enum FirstWord {
    /// Framing every reply opens with, refused or not (the role chunk,
    /// `message_start`): held back with the head.
    Opening,
    /// The request was refused before it wrote anything: this is the answer,
    /// an HTTP failure with its non-streamed sibling's status and body.
    Refused(axum::response::Response),
    /// Anything else: the head goes out, with what was held before it.
    Spoke,
}

/// A stream's head, once its first word is known.
pub(crate) enum Head<E> {
    /// Refused before a word: answer this instead of a stream.
    Refused(axum::response::Response),
    /// Open the stream: the events held so far, in order, then the rest.
    Open {
        held: Vec<E>,
        rest: mpsc::Receiver<E>,
        /// The stream said nothing within the hold: its first status line
        /// goes out with the head ([`first_tick`]).
        waited_out: bool,
    },
}

/// When an opened stream's first status line is due: at once where its head
/// waited out the hold — the line a client was sent one keep-alive interval in
/// before #597, sent at the same moment — else one interval in.
pub(crate) fn first_tick(waited_out: bool, interval: std::time::Duration) -> std::time::Duration {
    if waited_out {
        std::time::Duration::ZERO
    } else {
        interval
    }
}

/// Hold a stream's response head until its first word, at most `at_most`.
///
/// A refusal decided before the first token — a prompt longer than the model
/// serves, a model no computer can run — used to reach a streaming client as
/// HTTP 200 and an `error` event, while the same request unstreamed was a
/// 400/404/503. Agent clients read the status: OpenClaw took the 200-then-error
/// for a server fault and asked again eight times, each with its 40,191-token
/// prompt (FUTURE_WORK #597). Held here, the refusal is answered as its
/// sibling's failure; a request still silent at `at_most` (a queue, a long
/// load, a long prompt read) opens as before, and a later refusal rides the
/// stream. Both encoders call this, so a new streaming path inherits it.
///
/// Prior art: llama.cpp's server waits for a streamed request's first result
/// before it sends the head and answers an error first result as a plain
/// failure ("in streaming mode, the first error must be treated as non-stream
/// response", PR #16486); vLLM and Ollama validate or load before they build
/// the streaming response. llama.cpp holds the head without a bound, through
/// the whole prompt read — the bound is ours, since nothing can keep a client
/// alive before its head.
pub(crate) async fn hold_the_head<E>(
    mut rx: mpsc::Receiver<E>,
    read: impl Fn(&E) -> FirstWord,
    at_most: std::time::Duration,
) -> Head<E> {
    let deadline = tokio::time::Instant::now() + at_most;
    let mut held = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            // Silent past the bound: open as before, its status due now.
            Err(_) => {
                return Head::Open {
                    held,
                    rest: rx,
                    waited_out: true,
                }
            }
            // Ended without a word: what it said goes out as it was.
            Ok(None) => {
                return Head::Open {
                    held,
                    rest: rx,
                    waited_out: false,
                }
            }
            Ok(Some(event)) => match read(&event) {
                FirstWord::Opening => held.push(event),
                FirstWord::Refused(answer) => return Head::Refused(answer),
                FirstWord::Spoke => {
                    held.push(event);
                    return Head::Open {
                        held,
                        rest: rx,
                        waited_out: false,
                    };
                }
            },
        }
    }
}

impl StreamEvent {
    /// The chat surface's reading for [`hold_the_head`]: the role chunk (and
    /// an empty delta) opens every reply; an error before anything else is the
    /// answer.
    pub(crate) fn first_word(&self) -> FirstWord {
        match self {
            StreamEvent::Delta { content, .. } if content.as_deref().unwrap_or("").is_empty() => {
                FirstWord::Opening
            }
            StreamEvent::Error {
                message,
                error_type,
                hint,
                hint_key,
                status,
            } => FirstWord::Refused(crate::error::failure_response(
                *status,
                crate::error::error_object(message, error_type, hint_key.zip(*hint)),
            )),
            _ => FirstWord::Spoke,
        }
    }
}

/// One-line human-readable progress note for an SSE comment frame.
///
/// Deliberately plain text, not JSON: it is a comment, so nothing parses it —
/// its only reader is a person watching a stream that would otherwise look
/// dead. Says "still reading" rather than naming an internal phase, and omits
/// the ETA entirely rather than inventing one before the rate is known.
pub fn format_progress_comment(s: &crate::inference::trace::ProgressSnapshot) -> String {
    let what = match s.phase {
        "loading_model" => "loading model".to_string(),
        "prefill" => match s.percent {
            Some(pct) => format!("reading prompt {pct}% ({}/{} tokens)", s.done, s.total),
            None => "reading prompt".to_string(),
        },
        other => other.to_string(),
    };
    match s.eta_ms {
        Some(ms) if ms >= 1000 => format!("{what}, about {}s left", ms / 1000),
        _ => what,
    }
}

/// Marks the machine-readable half of a progress keep-alive.
///
/// SSE comments are the only thing that can ride a `/v1/chat/completions`
/// stream with no risk to the clients already on it: every conforming reader
/// drops a line beginning with `:`, so an OpenAI SDK sees exactly what it saw
/// before. A `data:` frame carrying a non-chat-completion object would not be —
/// some clients deserialise every frame strictly — and an `event:` name is
/// invisible to anything not using `EventSource`. So the status goes out as a
/// comment, with this prefix so a reader that DOES want it can pick it out from
/// the prose.
///
/// The prefix is part of the wire contract with the dashboard. It is not a
/// private handshake: anything may read it, and nothing has to.
pub const STATUS_COMMENT_PREFIX: &str = "swarmllm-status ";

/// The machine-readable progress line.
///
/// `to_string` never emits a raw newline — the SSE encoder ASSERTS on one, and
/// a panic inside the ticker would take the whole response down.
pub fn format_status_comment(status: &crate::inference::trace::LiveStatus) -> Option<String> {
    serde_json::to_string(status)
        .ok()
        .map(|json| format!("{STATUS_COMMENT_PREFIX}{json}"))
}

/// The comment lines one keep-alive tick carries.
///
/// Two of them, for different readers:
///
/// 1. **Prose**, for a person watching the stream in a terminal. Always
///    present — an empty comment is still a valid keep-alive, which is what a
///    request with nothing to report emits.
/// 2. **Structured**, for a client that can show what is happening. Emitted
///    whenever there is a trace at all, which crucially includes the phases
///    BEFORE any worker has reported: queued, planning, contacting other
///    computers. That window is exactly the one a fixed "Thinking…" used to
///    cover, and the daemon has always known what was in it.
///
/// Separated from the ticker so the lines can be asserted without driving a
/// stream, and folded back into ONE event by the ticker so there is still only
/// one keep-alive on the wire.
fn keep_alive_lines(trace: Option<&crate::inference::trace::RequestTrace>) -> Vec<String> {
    let prose = trace
        .and_then(|t| t.progress())
        .map(|s| format_progress_comment(&s))
        .unwrap_or_default();

    let mut lines = vec![prose];
    if let Some(line) = trace
        .map(|t| t.live_status())
        .and_then(|s| format_status_comment(&s))
    {
        lines.push(line);
    }
    lines
}

// ---- Keep-alive / progress ticker ----

/// When a stream last carried a `data:` event — the clock the idle keep-alive
/// reads. The encoder calls [`DataActivity::note`] on every data event it
/// emits; the ticker asks [`DataActivity::idle_for`].
///
/// Starts "idle since the stream opened", which is the case this exists for:
/// a long prompt pass before the first token.
#[derive(Clone)]
pub(crate) struct DataActivity {
    since: std::time::Instant,
    last_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl DataActivity {
    pub(crate) fn new() -> Self {
        Self {
            since: std::time::Instant::now(),
            last_ms: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// A `data:` event just went out.
    pub(crate) fn note(&self) {
        let now = self.since.elapsed().as_millis() as u64;
        self.last_ms
            .store(now, std::sync::atomic::Ordering::Relaxed);
    }

    fn idle_for(&self) -> std::time::Duration {
        let last = self.last_ms.load(std::sync::atomic::Ordering::Relaxed);
        self.since
            .elapsed()
            .saturating_sub(std::time::Duration::from_millis(last))
    }
}

/// A `data:` event a surface sends when its stream has carried no data for a
/// while, so a client that counts EVENTS rather than bytes does not give up
/// during a long prompt pass.
///
/// **Why comments are not enough.** The OpenAI Python SDK's SSE decoder drops a
/// `:` line before it becomes a chunk (`_streaming.py`, `SSEDecoder.decode`), so
/// a client timing the gap between chunks — nanobot 0.3.5 wraps each
/// `__anext__()` in a 90 s `asyncio.wait_for` — saw ten minutes of silence on a
/// CPU node reading a 9K-token agent prompt, and hung up (field report,
/// 2026-09-26). The progress comments were arriving every 15 s the whole time.
/// llama.cpp's `--sse-ping-interval` and OpenRouter's `: OPENROUTER PROCESSING`
/// are comments too, with the same blind spot.
///
/// So the event must be one the surface's own clients already parse: OpenAI's
/// opening chunk (`role: assistant`, `content: ""`), which every OpenAI stream
/// begins with, and Anthropic's own `ping`. Sent only after a stretch with no
/// data, so a stream that is producing tokens is byte-for-byte unchanged.
pub(crate) struct IdleKeepAlive {
    pub(crate) activity: DataActivity,
    pub(crate) event: Box<dyn Fn() -> axum::response::sse::Event + Send + Sync>,
}

/// Interleaved keep-alive comments carrying the request's progress, for merging
/// with a token stream.
///
/// **Why this is shared rather than written per surface.** Both SSE encoders
/// had a byte-identical copy of this, and both carried the same defect: the
/// ticker slept the whole interval and only *then* checked whether the response
/// had finished. `merge` ends when both halves end, so every streamed response
/// stayed open until that in-flight sleep expired — measured 2026-08-25 on this
/// machine, an 8-token reply delivered in 0.5 s held its connection to 15.0 s,
/// and the same request answered non-streaming in 0.56 s. Clients that stop at
/// `[DONE]` never saw it; anything reading to end-of-stream waited, and the
/// server held a task and a connection per stream for the remainder of the
/// interval either way.
///
/// The comment above the old copy said *"the ticker MUST terminate"* and was
/// right about the hazard it had in mind (an unbounded ticker holds the response
/// open for ever). Terminating late is the same bug with a bound on it.
///
/// So the wait is cancellable: whichever of the interval and the finish signal
/// comes first ends it. A dropped sender ends it too — the token stream is gone,
/// so there is nothing left to keep alive.
pub(crate) fn progress_ticker(
    progress: Option<(std::sync::Arc<crate::daemon::SharedState>, uuid::Uuid)>,
    finished: tokio::sync::watch::Receiver<bool>,
    // A `Duration` rather than a count of seconds so a test can drive this at
    // millisecond scale and assert exactly, instead of either waiting out a
    // real interval or pulling in tokio's `test-util` clock.
    interval: std::time::Duration,
    // When the FIRST tick is due: `interval`, or at once where the stream's
    // head waited out its hold (`first_tick`, #597).
    first_after: std::time::Duration,
    // REQUIRED, not defaulted: a surface decides whether it has a data event
    // its clients can safely be sent, and says `None` if it has not.
    idle: Option<IdleKeepAlive>,
) -> impl futures::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>
       + Send
       + 'static {
    futures::stream::unfold(
        (progress, finished, idle, first_after),
        move |(p, mut finished, idle, wait)| async move {
            tokio::select! {
                _ = tokio::time::sleep(wait) => {}
                changed = finished.changed() => {
                    // Err means the sender is gone with the token stream.
                    if changed.is_err() {
                        return None;
                    }
                }
            }
            // Checked after the wait and before anything is built, with no
            // await in between: a data keep-alive must never follow the
            // terminal frame.
            if *finished.borrow() {
                return None;
            }
            let trace = p
                .as_ref()
                .and_then(|(state, rid)| state.active_traces.get(rid).map(|t| t.clone()));

            // Half an interval, not a whole one: the ticker's clock and the
            // stream's are not aligned, so data sent a millisecond after the
            // stream opened would otherwise postpone the first keep-alive to
            // the SECOND tick. Tokens arriving faster than this never trigger it.
            let base = match &idle {
                Some(k) if k.activity.idle_for() >= interval / 2 => {
                    k.activity.note();
                    (k.event)()
                }
                _ => axum::response::sse::Event::default(),
            };
            let event = keep_alive_lines(trace.as_deref())
                .into_iter()
                .fold(base, |e, line| e.comment(line));

            Some((Ok(event), (p, finished, idle, interval)))
        },
    )
}

#[cfg(test)]
mod error_frame_tests {
    use super::*;
    use crate::error::SwarmError;

    /// **A streamed failure carries the same advice as its non-streaming
    /// sibling.** The message alone says what went wrong; the hint says what to
    /// do about it, and the streaming surface used to drop it — so the same
    /// failure told a streaming caller strictly less. Asserted against
    /// `error_hint_with_key`, which is the one source both surfaces read.
    #[test]
    fn a_streamed_failure_carries_the_same_hint_as_the_non_streaming_one() {
        let err = SwarmError::ModelNotAvailable(crate::types::ModelId("llama-3.2-3b".to_string()));
        let expected =
            crate::error::error_hint_with_key(&err).expect("this variant has a hint to carry");

        match StreamEvent::from_error(&err) {
            StreamEvent::Error {
                message,
                error_type,
                hint,
                hint_key,
                ..
            } => {
                assert!(
                    message.contains("llama-3.2-3b"),
                    "the message must name the failure: {message}"
                );
                assert_eq!(error_type, crate::error::classify_error(&err).2);
                assert_eq!(
                    hint_key,
                    Some(expected.0),
                    "the streamed frame must carry the same hint KEY the \
                     dashboard translates"
                );
                assert_eq!(
                    hint,
                    Some(expected.1),
                    "the streamed frame must carry the same English hint the \
                     non-streaming envelope sends"
                );
            }
            _ => panic!("from_error must build an Error frame"),
        }
    }

    /// A variant with no advice sends no advice — not an empty string, and not
    /// a guess. The encoder omits the fields entirely in that case.
    #[test]
    fn a_failure_with_no_advice_carries_none() {
        let err = SwarmError::Internal("something we did wrong".into());
        if crate::error::error_hint_with_key(&err).is_none() {
            match StreamEvent::from_error(&err) {
                StreamEvent::Error { hint, hint_key, .. } => {
                    assert_eq!(hint, None);
                    assert_eq!(hint_key, None);
                }
                _ => panic!("from_error must build an Error frame"),
            }
        }
    }
}

#[cfg(test)]
mod head_tests {
    use super::*;
    use crate::error::SwarmError;
    use std::time::Duration;

    fn role() -> StreamEvent {
        StreamEvent::Delta {
            content: None,
            role: Some("assistant".into()),
        }
    }

    fn text(t: &str) -> StreamEvent {
        StreamEvent::Delta {
            content: Some(t.into()),
            role: None,
        }
    }

    fn too_long() -> SwarmError {
        SwarmError::Validation("This conversation is too long for m".into())
    }

    async fn body_json(answer: axum::response::Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// **A refusal before the stream's first word is answered as its
    /// unstreamed sibling is** (#597): the status and body `ApiError` gives
    /// the same failure, not a 200 with an `error` event an agent client
    /// reads as a server fault and asks again.
    #[tokio::test]
    async fn a_refusal_before_the_first_word_is_answered_as_a_failure() {
        let (tx, rx) = mpsc::channel(8);
        tx.send(role()).await.unwrap();
        tx.send(StreamEvent::from_error(&too_long())).await.unwrap();
        let Head::Refused(answer) =
            hold_the_head(rx, StreamEvent::first_word, Duration::from_secs(5)).await
        else {
            panic!("a refusal before any word must not open the stream");
        };
        let sibling =
            axum::response::IntoResponse::into_response(crate::error::ApiError(too_long()));
        assert_eq!(answer.status(), axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(answer.status(), sibling.status());
        assert_eq!(body_json(answer).await, body_json(sibling).await);
    }

    /// A stream that wrote something opens with everything held, in order;
    /// a failure after it stays in the stream, where it can only be said now.
    #[tokio::test]
    async fn a_stream_that_spoke_opens_with_what_it_held() {
        let (tx, rx) = mpsc::channel(8);
        tx.send(role()).await.unwrap();
        tx.send(text("Par")).await.unwrap();
        tx.send(StreamEvent::from_error(&too_long())).await.unwrap();
        let Head::Open {
            held,
            mut rest,
            waited_out,
        } = hold_the_head(rx, StreamEvent::first_word, Duration::from_secs(5)).await
        else {
            panic!("a stream that wrote must open");
        };
        assert!(!waited_out);
        assert!(
            matches!(&held[..], [StreamEvent::Delta { role: Some(_), .. }, StreamEvent::Delta { content: Some(t), .. }] if t == "Par")
        );
        assert!(matches!(rest.recv().await, Some(StreamEvent::Error { .. })));
    }

    /// A request silent past the bound — a queue, a long load or prompt read —
    /// opens as before, its first status line due at once; one that ended
    /// without a word sends what it said.
    #[tokio::test]
    async fn a_silent_stream_opens_at_the_bound_with_its_status_due() {
        let (tx, rx) = mpsc::channel(8);
        tx.send(role()).await.unwrap();
        let Head::Open {
            held, waited_out, ..
        } = hold_the_head(rx, StreamEvent::first_word, Duration::from_millis(50)).await
        else {
            panic!("silence is not a refusal");
        };
        assert!(waited_out);
        assert_eq!(held.len(), 1);
        assert_eq!(
            first_tick(waited_out, Duration::from_secs(15)),
            Duration::ZERO
        );
        assert_eq!(
            first_tick(false, Duration::from_secs(15)),
            Duration::from_secs(15)
        );
        drop(tx);

        let (tx, rx) = mpsc::channel(8);
        tx.send(role()).await.unwrap();
        drop(tx);
        let Head::Open {
            held, waited_out, ..
        } = hold_the_head(rx, StreamEvent::first_word, Duration::from_secs(5)).await
        else {
            panic!("an ended stream opens");
        };
        assert!(!waited_out);
        assert_eq!(held.len(), 1);
    }
}

#[cfg(test)]
mod ticker_tests {
    use super::*;
    use futures::StreamExt;
    use std::time::Duration;

    /// The defect this exists for: a response whose tokens are done must not be
    /// Both halves of a tick, and what each is for.
    #[test]
    fn a_keep_alive_carries_prose_for_a_person_and_json_for_a_client() {
        use crate::inference::trace::RequestTrace;
        let trace = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        trace.mark_dequeued();
        trace.set_progress("prefill", 256, 1024);

        let lines = super::keep_alive_lines(Some(&trace));
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].contains("reading prompt 25%"),
            "the prose half is for someone watching a terminal, got: {}",
            lines[0]
        );
        let status = lines[1]
            .strip_prefix(super::STATUS_COMMENT_PREFIX)
            .expect("the structured half carries the marker a client looks for");
        let parsed: serde_json::Value = serde_json::from_str(status).expect("valid JSON");
        assert_eq!(parsed["phase"], "reading_prompt");
        assert_eq!(parsed["percent"], 25);
    }

    /// The window the whole thing exists for: a request that has been admitted
    /// and has no worker report yet still says what it is doing. Before this,
    /// the only thing on the wire for that window was an empty comment.
    #[test]
    fn a_request_with_nothing_to_report_yet_still_says_what_it_is_doing() {
        use crate::inference::trace::RequestTrace;
        let trace = RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");

        let lines = super::keep_alive_lines(Some(&trace));
        assert_eq!(lines[0], "", "there is no prose to write yet");
        assert!(
            lines[1].contains("\"phase\":\"queued\""),
            "the structured half covers the phases prose never had, got: {}",
            lines[1]
        );
    }

    /// No trace at all — a surface that did not pass one — must still keep the
    /// connection alive, and must not invent a status for a request it cannot
    /// see.
    #[test]
    fn no_trace_means_a_bare_keep_alive_and_no_invented_status() {
        let lines = super::keep_alive_lines(None);
        assert_eq!(lines, vec![String::new()]);
    }

    /// The wiring, not the helper. A correct `keep_alive_lines` the ticker does
    /// not call is the shape of gotcha #601 — a fix written, tested and never
    /// reached — so this drives the real ticker over a real trace held in a
    /// real `active_traces` and reads what came out on the wire.
    #[tokio::test]
    async fn the_ticker_really_puts_the_status_on_the_wire() {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::inference::trace::RequestTrace;
        use crate::storage::db::Database;

        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(ModelExecutor::new()));
        let (state, _a, _b) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            executor,
            None,
        );

        let rid = uuid::Uuid::new_v4();
        let trace = std::sync::Arc::new(RequestTrace::new(rid, "m", "chat"));
        trace.mark_dequeued();
        state.active_traces.insert(rid, trace);

        let (_tx, rx) = tokio::sync::watch::channel(false);
        let ticker = progress_ticker(
            Some((state, rid)),
            rx,
            Duration::from_millis(5),
            Duration::from_millis(5),
            None,
        );
        futures::pin_mut!(ticker);
        let event = tokio::time::timeout(Duration::from_secs(5), ticker.next())
            .await
            .expect("a live request must get keep-alives")
            .expect("stream must yield")
            .expect("infallible");

        // `Event` keeps its wire bytes in a `BytesMut` that it prints in full.
        let on_the_wire = format!("{event:?}");
        assert!(
            on_the_wire.contains("swarmllm-status"),
            "the ticker must EMIT the status line, not merely be able to: {on_the_wire}"
        );
        assert!(
            on_the_wire.contains("planning"),
            "and it must carry the phase the trace is actually in: {on_the_wire}"
        );
    }

    /// held open for the rest of the keep-alive interval.
    ///
    /// Measured on the live node before the fix — an 8-token reply delivered in
    /// 0.5 s held its connection to 15.0 s, the configured interval, while the
    /// same request answered non-streaming in 0.56 s.
    ///
    /// The hour-long interval is what makes this decisive rather than flaky: a
    /// ticker that waits it out cannot possibly answer inside the timeout, and
    /// one that reacts to the signal answers immediately.
    #[tokio::test]
    async fn a_finished_response_ends_the_ticker_without_waiting_out_the_interval() {
        let (tx, rx) = tokio::sync::watch::channel(false);
        let ticker = progress_ticker(
            None,
            rx,
            Duration::from_secs(3600),
            Duration::from_secs(3600),
            None,
        );
        futures::pin_mut!(ticker);

        tx.send(true).expect("receiver is alive");
        let ended = tokio::time::timeout(Duration::from_millis(500), ticker.next())
            .await
            .expect("the ticker waited out its interval instead of reacting to the finish signal");
        assert!(
            ended.is_none(),
            "the ticker must END once the response is finished, not emit again"
        );
    }

    /// The hazard the original comment was written about, still covered: an
    /// unfinished response keeps getting keep-alives, so a slow request does not
    /// look dead to the client or to an intermediary.
    #[tokio::test]
    async fn an_unfinished_response_still_gets_keep_alives() {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        let ticker = progress_ticker(
            None,
            rx,
            Duration::from_millis(20),
            Duration::from_millis(20),
            None,
        );
        futures::pin_mut!(ticker);
        for i in 0..3 {
            let item = tokio::time::timeout(Duration::from_secs(5), ticker.next())
                .await
                .unwrap_or_else(|_| panic!("keep-alive {i} never arrived"));
            assert!(
                item.is_some(),
                "a live response must keep receiving keep-alives"
            );
        }
    }

    /// What a client may ask for, and what is refused rather than ignored.
    #[test]
    fn a_client_may_ask_for_its_status_more_often_than_a_keep_alive() {
        let asked = |value: Option<&str>| {
            let mut headers = axum::http::HeaderMap::new();
            if let Some(v) = value {
                headers.insert(STATUS_EVERY_HEADER, v.parse().unwrap());
            }
            StatusEvery::asked(&headers).map(|every| every.interval().as_secs())
        };
        assert_eq!(asked(None).unwrap(), 15);
        assert_eq!(asked(Some("2")).unwrap(), 2);
        assert_eq!(asked(Some(" 15 ")).unwrap(), 15);
        for unreadable in ["0", "16", "1.5", "-1", "", "often"] {
            assert!(
                matches!(
                    asked(Some(unreadable)),
                    Err(crate::error::SwarmError::Validation(_))
                ),
                "{unreadable:?}"
            );
        }
    }

    fn idle_keep_alive(activity: &DataActivity) -> IdleKeepAlive {
        IdleKeepAlive {
            activity: activity.clone(),
            event: Box::new(|| axum::response::sse::Event::default().data("IDLE-KEEPALIVE")),
        }
    }

    /// A client that times the gap between CHUNKS — nanobot, over the OpenAI
    /// Python SDK, whose decoder drops `:` lines — must be sent a `data:` event
    /// while a long prompt pass produces nothing, or it hangs up at 90 s
    /// (field report, 2026-09-26). The comments still ride along with it.
    #[tokio::test]
    async fn a_silent_stream_is_sent_data_a_chunk_counting_client_can_see() {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        let activity = DataActivity::new();
        let ticker = progress_ticker(
            None,
            rx,
            Duration::from_millis(20),
            Duration::from_millis(20),
            Some(idle_keep_alive(&activity)),
        );
        futures::pin_mut!(ticker);
        for i in 0..2 {
            let event = tokio::time::timeout(Duration::from_secs(5), ticker.next())
                .await
                .unwrap_or_else(|_| panic!("keep-alive {i} never arrived"))
                .expect("stream must yield")
                .expect("infallible");
            let on_the_wire = format!("{event:?}");
            assert!(
                on_the_wire.contains("data: IDLE-KEEPALIVE"),
                "tick {i}: a stream with no data must carry a data event: {on_the_wire}"
            );
        }
    }

    /// And a stream that IS producing data is left exactly as it was: the
    /// keep-alive exists for silence, not as a second source of chunks.
    #[tokio::test]
    async fn a_stream_carrying_data_is_sent_no_data_keep_alive() {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        let activity = DataActivity::new();
        let producer = {
            let activity = activity.clone();
            tokio::spawn(async move {
                loop {
                    activity.note();
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
        };
        // The keep-alive reads the wall clock (`DataActivity`), so a runner
        // that stalls this thread for half an interval makes a flowing stream
        // look idle: at 200 ms one 100 ms stall failed macOS CI (2026-12-09).
        // A second's interval leaves half a second of slack.
        let ticker = progress_ticker(
            None,
            rx,
            Duration::from_millis(1000),
            Duration::from_millis(1000),
            Some(idle_keep_alive(&activity)),
        );
        futures::pin_mut!(ticker);
        for i in 0..2 {
            let event = tokio::time::timeout(Duration::from_secs(5), ticker.next())
                .await
                .unwrap_or_else(|_| panic!("keep-alive {i} never arrived"))
                .expect("stream must yield")
                .expect("infallible");
            let on_the_wire = format!("{event:?}");
            assert!(
                !on_the_wire.contains("IDLE-KEEPALIVE"),
                "tick {i}: tokens were flowing, so no data keep-alive: {on_the_wire}"
            );
        }
        producer.abort();
    }

    /// A token stream that goes away without a terminal frame — a client
    /// disconnecting mid-reply — must not leave the ticker running. Dropping the
    /// sender is that signal.
    #[tokio::test]
    async fn a_dropped_stream_ends_the_ticker() {
        let (tx, rx) = tokio::sync::watch::channel(false);
        let ticker = progress_ticker(
            None,
            rx,
            Duration::from_secs(3600),
            Duration::from_secs(3600),
            None,
        );
        futures::pin_mut!(ticker);
        drop(tx);
        let ended = tokio::time::timeout(Duration::from_millis(500), ticker.next())
            .await
            .expect("a ticker whose stream is gone must not keep waiting");
        assert!(ended.is_none());
    }
}
