//! SSE streaming for `POST /v1/responses` (local inference path).
//!
//! Strategy: translate to a streaming Chat Completions request, call the
//! existing handler, parse its SSE body, and re-emit each chat chunk as
//! the appropriate Responses events with a monotonic `sequence_number`.
//!
//! Events emitted in the text path:
//! 1. `response.created` — minimal response metadata.
//! 2. `response.in_progress` — model is running.
//! 3. `response.output_item.added` — assistant message item, empty content.
//! 4. `response.content_part.added` — `output_text` part, empty text.
//! 5. `response.output_text.delta` — one per content delta.
//! 6. `response.output_text.done` — full accumulated text.
//! 7. `response.content_part.done` — finalized part.
//! 8. `response.output_item.done` — finalized message item.
//! 9. `response.completed` — full response object.
//!
//! Tool-call path (assistant returns tool_calls instead of text):
//! - `response.output_item.added` per tool call (`function_call` item).
//! - `response.function_call_arguments.delta` per accumulated args fragment.
//! - `response.function_call_arguments.done` per call with full args.
//! - `response.output_item.done` per call.
//! - `response.completed`.
//!
//! Cloud-proxy requests never hit this module — they stream verbatim via
//! the provider's own SSE. This path is local-inference only.

use std::collections::HashMap;
use std::convert::Infallible;

use axum::body::to_bytes;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use bytes::{Buf, BytesMut};
use futures::{Stream, StreamExt};

use super::background::BufferedEvent;
use super::store;
use super::translate;
use super::types::*;
use crate::api::server::AppState;
use crate::error::ApiError;
use crate::storage::db::Database;

/// Keep-alive interval for SSE responses on `/v1/responses`. Shared with
/// `background.rs` so the resume-stream and completed-replay paths use
/// the same heartbeat cadence as the live local-inference stream.
pub(super) const SSE_KEEPALIVE_INTERVAL_SECS: u64 = 15;

use super::MAX_UPSTREAM_BODY_BYTES;

/// Entry point for streaming `/v1/responses` on the local-inference path.
///
/// The chat-completions handler IS awaited before this stream opens (#597):
/// it answers once the reply's first word is known or its head's hold ends
/// (`api::sse::HEAD_WAITS_AT_MOST`), so a refusal before any token is answered
/// as the HTTP failure the unstreamed request gets. (It was not awaited
/// before — `response.created` went out within a few ms — and an over-long
/// prompt reached an agent client as a 200 carrying `response.failed`.)
///
/// A failure after that point surfaces as `response.failed` in the open
/// stream, since by then the SSE response has already been sent.
pub async fn run_streaming(
    state: AppState,
    headers: axum::http::HeaderMap,
    req: ResponsesRequest,
    prior: Option<store::ResponsesRecord>,
) -> Result<Response, ApiError> {
    // Translate is sync and validation-only — keep it before the SSE opens
    // so a malformed request still returns a normal 4xx instead of an SSE
    // 200 with response.failed inside.
    let mut chat_req = translate::request_to_chat(&req, prior.as_ref())?;
    chat_req.stream = true;
    // Ask the internal chat call to emit its terminal usage chunk. Without this
    // the streamed response object reported {0,0,0} while the equivalent
    // non-streaming call reported real counts (external report 2026-07-25) —
    // the numbers were always available, we simply never requested them.
    chat_req.extras.insert(
        "stream_options".to_string(),
        serde_json::json!({ "include_usage": true }),
    );

    let response_id = crate::api::openai::responses::new_response_id();
    let item_id = crate::api::openai::responses::new_message_id();
    let created_at = chrono::Utc::now().timestamp();

    let initial_response = build_initial_response(&req, &response_id, created_at);

    // M7: streaming responses are persisted at stream-end when store=true
    // (OpenAI default). Pass both into the generator so it can write after
    // the final_response is built but before the terminal event yields.
    let store_db = req.store.unwrap_or(true).then(|| state.db.clone());

    // The chat_future is awaited *inside* the SSE generator so the early
    // lifecycle events flush before any inference setup blocks.
    let state_for_chat = state.clone();
    let headers_for_chat = headers.clone();
    let truncation = super::truncation::Truncation::of(&req);
    // The chat answer is awaited BEFORE this stream opens, for at most
    // `api::sse::HEAD_WAITS_AT_MOST` (#597, [`opening`]): the chat door holds
    // its own head until the reply's first word for as long, so a refusal
    // before any token — a prompt longer than the model serves — comes back
    // here as its HTTP failure, and is answered as one rather than as a 200
    // carrying `response.failed`, which an agent client reads as a server
    // fault and asks again. A request still silent at the bound opens as
    // before, the same call awaited inside the stream, and a later failure
    // rides the stream.
    let chat = super::truncation::chat_in_the_window(
        state_for_chat,
        headers_for_chat,
        chat_req,
        truncation,
    );
    let chat_future = match opening(chat, crate::api::sse::HEAD_WAITS_AT_MOST).await {
        Opening::Answered(answer) => {
            let answer = answer?;
            if !answer.status().is_success() {
                return Ok(answer);
            }
            futures::future::Either::Left(futures::future::ready(Ok::<_, ApiError>(answer)))
        }
        Opening::StillWaiting(chat) => futures::future::Either::Right(chat),
    };

    let buffered_stream = build_response_event_stream(
        chat_future,
        req,
        initial_response,
        response_id,
        item_id,
        created_at,
        store_db,
    );

    // Live SSE: wrap the BufferedEvent stream as axum Events.
    let sse_stream = buffered_stream.map(|ev| Ok::<_, Infallible>(ev.to_event()));

    Ok(Sse::new(sse_stream)
        .keep_alive(
            KeepAlive::new().interval(std::time::Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS)),
        )
        .into_response())
}

/// V8 (responses_api_v2): public entry point the background-streaming
/// driver uses to obtain the raw `BufferedEvent` stream (no SSE wrap).
/// Invokes the same generator that `run_streaming` uses, so the
/// streaming behavior stays bit-for-bit identical between direct-SSE
/// and background-buffered callers.
pub fn run_streaming_buffered<F>(
    chat_future: F,
    req: ResponsesRequest,
    response_id: String,
    item_id: String,
    created_at: i64,
    store_db: Option<Database>,
) -> impl Stream<Item = BufferedEvent>
where
    F: std::future::Future<Output = Result<Response, ApiError>> + Send + 'static,
{
    let initial_response = build_initial_response(&req, &response_id, created_at);
    build_response_event_stream(
        chat_future,
        req,
        initial_response,
        response_id,
        item_id,
        created_at,
        store_db,
    )
}

// ============================================================================
// Stream transformation
// ============================================================================

/// Extract complete SSE `data:` payloads from the accumulator. Consumes
/// bytes up to and including each `\n\n` boundary. Lines that aren't
/// `data:` (e.g. `event:`, `:keepalive`) are ignored.
pub(super) fn drain_sse_data_payloads(buf: &mut BytesMut) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(pos) = find_subslice(buf, b"\n\n") {
        let block = buf[..pos].to_vec();
        out.extend(parse_sse_block_data_lines(&block));
        buf.advance(pos + 2);
    }
    out
}

/// Parse a single SSE event block (the bytes BEFORE the `\n\n` separator)
/// and return the `data:` payload lines. `event:` / `id:` / `:comment`
/// lines are dropped. Used by both `drain_sse_data_payloads` (collects
/// all events at once) and `anthropic_bridge.rs` (advances one event at
/// a time so each can be parsed individually).
pub(super) fn parse_sse_block_data_lines(block: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for line in block.split(|&b| b == b'\n') {
        let line = line.strip_prefix(b"data:").unwrap_or(&[]);
        let line = line.strip_prefix(b" ").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        if let Ok(s) = std::str::from_utf8(line) {
            out.push(s.to_string());
        }
    }
    out
}

pub(super) fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Accumulated state for streaming tool calls (chat streams arguments as
/// fragments; we need to track the current fragment per `index`).
#[derive(Default, Clone)]
struct StreamingToolCall {
    id: String,
    name: String,
    arguments_so_far: String,
}

/// What a streamed response opens on: the chat answer, if it came within the bound, or the
/// chat call still running.
enum Opening<F: std::future::Future> {
    Answered(F::Output),
    StillWaiting(std::pin::Pin<Box<F>>),
}

/// The chat answer awaited at most `bound` before the response head is sent (#597): a refusal
/// in that time is answered as its HTTP failure. A chat call still running at the bound is
/// handed back and awaited INSIDE the opened stream, after `response.created`, as before #597.
/// With `truncation: "auto"` that call reads the chat stream up to its first generated text,
/// unbounded, so awaiting it whole before the head held a Responses client's head for a whole
/// prompt read, past a Node client's 300 s `headersTimeout` (the v0.3.344 pre-release review).
async fn opening<F: std::future::Future>(chat: F, bound: std::time::Duration) -> Opening<F> {
    let mut chat = Box::pin(chat);
    match tokio::time::timeout(bound, &mut chat).await {
        Ok(answer) => Opening::Answered(answer),
        Err(_) => Opening::StillWaiting(chat),
    }
}

fn build_response_event_stream<F>(
    chat_future: F,
    original: ResponsesRequest,
    initial_response: ResponsesResponse,
    response_id: String,
    item_id: String,
    created_at: i64,
    store_db: Option<Database>,
) -> impl Stream<Item = BufferedEvent>
where
    F: std::future::Future<Output = Result<Response, ApiError>> + Send + 'static,
{
    async_stream::stream! {
        let mut seq: u64 = 0;
        let mut buf = BytesMut::new();

        let mut item_added = false;
        let mut content_part_added = false;
        let mut accumulated_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut stream_error: Option<ResponseError> = None;
        // Keyed by tool_call `index` (chat emits fragments under a stable index).
        let mut tool_calls: HashMap<u64, StreamingToolCall> = HashMap::new();
        let mut tool_call_order: Vec<u64> = Vec::new();
        let mut model_from_chunk: Option<String> = None;
        // Filled from the chat stream's terminal usage chunk (see the
        // `include_usage` opt-in above); stays zero if none ever arrives.
        let mut final_usage = ResponsesUsage::default();
        // What the response carries over from the chat reply: the route
        // (`swarmllm`) its finish chunk names (#251 (3)).
        let mut reply_extras: HashMap<String, serde_json::Value> = HashMap::new();
        // A reasoning model's scratchpad streams as its own item AHEAD of the
        // message (#593: a reply that reasoned for 150 tokens showed nothing,
        // and one that spent its budget reasoning ended with `output: []`),
        // as llama.cpp's server streams it: `response.reasoning_text.delta`
        // under a `reasoning` item, `summary` empty, the text in `content`.
        let reasoning_id = format!("rs_{}", uuid::Uuid::new_v4().simple());
        let mut reasoning_text = String::new();
        let mut reasoning_closed = false;
        // Where the message item sits: after the reasoning item, if any.
        let mut message_index: u64 = 0;

        // ---- response.created (V1: emitted before chat_future is awaited) ----
        yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.created".into(),
            data:
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": initial_response,
            }),
        };
        seq += 1;

        // ---- response.in_progress ----
        yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.in_progress".into(),
            data:
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": initial_response,
            }),
        };
        seq += 1;

        // ---- Now await the inference setup. Errors and non-success
        // responses become response.failed events because the SSE response
        // is already in flight.
        let chat_response = match chat_future.await {
            Ok(r) => r,
            Err(e) => {
                let error = ResponseError::new(classify_error_code(&e), e.0.to_string());
                let failed = build_failed_response(
                    &original,
                    &response_id,
                    created_at,
                    error.clone(),
                );
                if let Some(db) = store_db.as_ref() {
                    let record = store::ResponsesRecord::new(
                        original.clone(),
                        failed.clone(),
                        created_at,
                        store::DEFAULT_TTL_SECS,
                    );
                    if let Err(e) = store::store(db, &record) {
                        tracing::warn!(error = %e, id = %response_id, "responses stream store failed (early error)");
                    }
                }
                yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.failed".into(),
            data:
                    serde_json::json!({
                        "type": "response.failed",
                        "sequence_number": seq,
                        "response": failed,
                    }),
        };
                return;
            }
        };

        if !chat_response.status().is_success() {
            let status_code = chat_response.status();
            let bytes = match to_bytes(chat_response.into_body(), MAX_UPSTREAM_BODY_BYTES).await {
                Ok(b) => b,
                Err(e) => {
                    let error = ResponseError::new(
                        "server_error",
                        format!("buffer chat error body: {e}"),
                    );
                    let failed = build_failed_response(
                        &original,
                        &response_id,
                        created_at,
                        error,
                    );
                    yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.failed".into(),
            data:
                        serde_json::json!({
                            "type": "response.failed",
                            "sequence_number": seq,
                            "response": failed,
                        }),
        };
                    return;
                }
            };
            let (message, origin_type) = parse_error_envelope(&bytes);
            // The origin classified this already; only fall back to the status
            // when the body carried no type to read.
            let code = origin_type.unwrap_or_else(|| {
                if status_code.is_client_error() {
                    "invalid_request_error".to_string()
                } else {
                    "upstream_error".to_string()
                }
            });
            let error = ResponseError::new(code, message);
            let failed = build_failed_response(
                &original,
                &response_id,
                created_at,
                error,
            );
            if let Some(db) = store_db.as_ref() {
                let record = store::ResponsesRecord::new(
                    original.clone(),
                    failed.clone(),
                    created_at,
                    store::DEFAULT_TTL_SECS,
                );
                if let Err(e) = store::store(db, &record) {
                    tracing::warn!(error = %e, id = %response_id, "responses stream store failed (chat error)");
                }
            }
            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.failed".into(),
            data:
                serde_json::json!({
                    "type": "response.failed",
                    "sequence_number": seq,
                    "response": failed,
                }),
        };
            return;
        }

        let chat_body = chat_response.into_body();
        let chat_stream = chat_body.into_data_stream();
        let mut chat_stream = Box::pin(chat_stream);
        'outer: while let Some(chunk_result) = chat_stream.next().await {
            let chunk_bytes = match chunk_result {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(error = %e, "responses stream: chat body error");
                    finish_reason = Some("error".into());
                    break 'outer;
                }
            };
            buf.extend_from_slice(&chunk_bytes);

            for data in drain_sse_data_payloads(&mut buf) {
                if data == "[DONE]" {
                    break 'outer;
                }
                let chunk: serde_json::Value = match serde_json::from_str(&data) {
                    Ok(v) => v,
                    Err(e) => {
                        // PRIVACY: do NOT log `data` itself. It's an SSE payload
                        // from the upstream provider that on the success path
                        // contains generated assistant content; warn logs flow
                        // into journald/syslog/Loki and would persist other
                        // tenants' partial response text on a multi-user node.
                        tracing::warn!(
                            error = %e,
                            data_len = data.len(),
                            "responses stream: malformed chat chunk"
                        );
                        continue;
                    }
                };

                if model_from_chunk.is_none() {
                    if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
                        model_from_chunk = Some(m.to_string());
                    }
                }
                // Only the finish chunk carries it; every other chunk leaves
                // what is held alone.
                let carried = super::translate::reply_extras_from_chat(&chunk);
                if !carried.is_empty() {
                    reply_extras = carried;
                }

                // The terminal usage chunk carries `choices: []`, so read it
                // before the choices guard below skips the chunk entirely.
                if let Some(u) = chunk.get("usage") {
                    let get = |k: &str| u.get(k).and_then(serde_json::Value::as_u64).unwrap_or(0);
                    let (input, output) = (get("prompt_tokens"), get("completion_tokens"));
                    if input > 0 || output > 0 {
                        final_usage = ResponsesUsage {
                            input_tokens: input as u32,
                            output_tokens: output as u32,
                            total_tokens: get("total_tokens").max(input + output) as u32,
                            input_tokens_details: super::translate::cached_input_from_chat(u),
                            ..Default::default()
                        };
                    }
                }

                // A chat stream that fails partway says so in a frame of its
                // own (`streaming::error_frame`): the response fails with the
                // classified type it carries, never completes on what was
                // written before it (#594's check replaces a finish this way).
                if chunk.get("error").is_some() {
                    let (message, origin_type) = parse_error_envelope(data.as_bytes());
                    stream_error = Some(ResponseError::new(
                        origin_type.unwrap_or_else(|| "server_error".to_string()),
                        message,
                    ));
                    finish_reason = Some("error".into());
                    break 'outer;
                }
                let choice = match chunk.get("choices").and_then(|c| c.get(0)) {
                    Some(c) => c,
                    None => continue,
                };
                let delta = choice.get("delta");

                // Reasoning before the message opens is the reasoning item's.
                if let Some(thought) = delta
                    .and_then(|d| d.get("reasoning_content"))
                    .and_then(|c| c.as_str())
                    .filter(|t| !t.is_empty() && !item_added)
                {
                    if reasoning_text.is_empty() {
                        yield BufferedEvent {
                            sequence_number: seq,
                            event_name: "response.output_item.added".into(),
                            data: serde_json::json!({
                                "type": "response.output_item.added",
                                "sequence_number": seq,
                                "output_index": 0,
                                "item": {
                                    "type": "reasoning",
                                    "id": reasoning_id,
                                    "summary": [],
                                    "content": [],
                                    "status": "in_progress",
                                },
                            }),
                        };
                        seq += 1;
                    }
                    reasoning_text.push_str(thought);
                    yield BufferedEvent {
                        sequence_number: seq,
                        event_name: "response.reasoning_text.delta".into(),
                        data: serde_json::json!({
                            "type": "response.reasoning_text.delta",
                            "sequence_number": seq,
                            "output_index": 0,
                            "content_index": 0,
                            "item_id": reasoning_id,
                            "delta": thought,
                        }),
                    };
                    seq += 1;
                }

                // Open the message item on the first TEXT — not on the role
                // chunk, which arrives before any reasoning, and not on a call:
                // a reply that is only a call has no message. Opened on a call,
                // it was announced at the index the call then took and never
                // closed (field report 2026-12-18, three families).
                if !item_added {
                    let has_text = delta
                        .and_then(|d| d.get("content"))
                        .and_then(|v| v.as_str())
                        .is_some_and(|t| !t.is_empty());
                    if has_text {
                        if !reasoning_text.is_empty() && !reasoning_closed {
                            for event in reasoning_done(&reasoning_id, &reasoning_text, &mut seq) {
                                yield event;
                            }
                            reasoning_closed = true;
                        }
                        message_index = u64::from(!reasoning_text.is_empty());
                        let opening_item = serde_json::json!({
                            "type": "message",
                            "id": item_id,
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        });
                        yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_item.added".into(),
            data:
                            serde_json::json!({
                                "type": "response.output_item.added",
                                "sequence_number": seq,
                                "output_index": message_index,
                                "item": opening_item,
                            }),
        };
                        seq += 1;
                        item_added = true;
                    }
                }

                // Content delta.
                if let Some(text) = delta.and_then(|d| d.get("content")).and_then(|c| c.as_str()) {
                    if !text.is_empty() {
                        if !content_part_added {
                            let part_shell = serde_json::json!({
                                "type": "output_text",
                                "text": "",
                                "annotations": [],
                            });
                            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.content_part.added".into(),
            data:
                                serde_json::json!({
                                    "type": "response.content_part.added",
                                    "sequence_number": seq,
                                    "output_index": message_index,
                                    "content_index": 0,
                                    "item_id": item_id,
                                    "part": part_shell,
                                }),
        };
                            seq += 1;
                            content_part_added = true;
                        }

                        accumulated_text.push_str(text);
                        yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_text.delta".into(),
            data:
                            serde_json::json!({
                                "type": "response.output_text.delta",
                                "sequence_number": seq,
                                "output_index": message_index,
                                "content_index": 0,
                                "item_id": item_id,
                                "delta": text,
                            }),
        };
                        seq += 1;
                    }
                }

                // Tool-call deltas. Chat streams each call by `index`, with
                // partial `arguments` strings that we concatenate. The
                // first fragment for an index carries `id` + `function.name`.
                if let Some(tcs) = delta.and_then(|d| d.get("tool_calls")).and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                        let entry = tool_calls.entry(index).or_insert_with(|| {
                            tool_call_order.push(index);
                            StreamingToolCall::default()
                        });
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            if entry.id.is_empty() {
                                entry.id = id.to_string();
                            }
                        }
                        if let Some(name) = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                        {
                            if entry.name.is_empty() {
                                entry.name = name.to_string();
                            }
                        }
                        if let Some(args) = tc
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(|v| v.as_str())
                        {
                            entry.arguments_so_far.push_str(args);
                        }
                    }
                }

                if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                    finish_reason = Some(fr.to_string());
                }
            }
        }

        // A reply that only reasoned — its budget spent before the answer —
        // still carries what it reasoned.
        if !reasoning_text.is_empty() && !reasoning_closed {
            for event in reasoning_done(&reasoning_id, &reasoning_text, &mut seq) {
                yield event;
            }
        }

        // ---- Finalize text path ----
        if content_part_added {
            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_text.done".into(),
            data:
                serde_json::json!({
                    "type": "response.output_text.done",
                    "sequence_number": seq,
                    "output_index": message_index,
                    "content_index": 0,
                    "item_id": item_id,
                    "text": accumulated_text,
                }),
        };
            seq += 1;
            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.content_part.done".into(),
            data:
                serde_json::json!({
                    "type": "response.content_part.done",
                    "sequence_number": seq,
                    "output_index": message_index,
                    "content_index": 0,
                    "item_id": item_id,
                    "part": {
                        "type": "output_text",
                        "text": accumulated_text,
                        "annotations": [],
                    },
                }),
        };
            seq += 1;
        }

        // Build final list of output items for response.completed.
        let mut output: Vec<OutputItem> = Vec::new();
        if !reasoning_text.is_empty() {
            output.push(OutputItem::Typed(TypedOutputItem::Reasoning(
                super::translate::reasoning_item(reasoning_id.clone(), &reasoning_text),
            )));
        }

        if item_added {
            // Emit output_item.done for the message (may have empty content
            // if the assistant went straight to tool calls).
            let message_item = serde_json::json!({
                "type": "message",
                "id": item_id,
                "role": "assistant",
                "status": "completed",
                "content": if accumulated_text.is_empty() {
                    serde_json::json!([])
                } else {
                    serde_json::json!([{
                        "type": "output_text",
                        "text": accumulated_text,
                        "annotations": [],
                    }])
                },
            });

            // Only emit a message output item when we actually produced text.
            // An empty assistant message alongside function_call items would
            // break the "pure function_call output" shape.
            if !accumulated_text.is_empty() {
                yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_item.done".into(),
            data:
                    serde_json::json!({
                        "type": "response.output_item.done",
                        "sequence_number": seq,
                        "output_index": message_index,
                        "item": message_item.clone(),
                    }),
        };
                seq += 1;

                output.push(OutputItem::Typed(TypedOutputItem::Message(
                    OutputMessageItem {
                        id: item_id.clone(),
                        role: "assistant".into(),
                        status: Some("completed".into()),
                        content: vec![OutputContentPart::Typed(TypedOutputContentPart::Text {
                            text: accumulated_text.clone(),
                            annotations: Vec::new(),
                            logprobs: None,
                            extras: HashMap::new(),
                        })],
                        extras: HashMap::new(),
                    },
                )));
            }
        }

        // ---- Tool-call items ----
        let mut current_output_index: u64 = output.len() as u64;
        for idx in &tool_call_order {
            let tc = match tool_calls.get(idx) {
                Some(v) if !v.id.is_empty() && !v.name.is_empty() => v.clone(),
                _ => continue,
            };
            let fc_item_id = format!("fc_{}", tc.id);
            let opening = serde_json::json!({
                "type": "function_call",
                "id": fc_item_id,
                "call_id": tc.id,
                "name": tc.name,
                "arguments": "",
                "status": "in_progress",
            });
            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_item.added".into(),
            data:
                serde_json::json!({
                    "type": "response.output_item.added",
                    "sequence_number": seq,
                    "output_index": current_output_index,
                    "item": opening,
                }),
        };
            seq += 1;

            // Emit the full accumulated arguments as a single delta. Chat's
            // per-fragment deltas are collapsed here because the Responses
            // event semantics want arguments-as-a-string-stream, which we
            // could forward fragment-by-fragment in a future refinement.
            if !tc.arguments_so_far.is_empty() {
                yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.function_call_arguments.delta".into(),
            data:
                    serde_json::json!({
                        "type": "response.function_call_arguments.delta",
                        "sequence_number": seq,
                        "output_index": current_output_index,
                        "item_id": fc_item_id,
                        "delta": tc.arguments_so_far,
                    }),
        };
                seq += 1;
            }

            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.function_call_arguments.done".into(),
            data:
                serde_json::json!({
                    "type": "response.function_call_arguments.done",
                    "sequence_number": seq,
                    "output_index": current_output_index,
                    "item_id": fc_item_id,
                    "arguments": tc.arguments_so_far,
                }),
        };
            seq += 1;

            let completed = serde_json::json!({
                "type": "function_call",
                "id": fc_item_id,
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments_so_far,
                "status": "completed",
            });
            yield BufferedEvent {
            sequence_number: seq,
            event_name: "response.output_item.done".into(),
            data:
                serde_json::json!({
                    "type": "response.output_item.done",
                    "sequence_number": seq,
                    "output_index": current_output_index,
                    "item": completed,
                }),
        };
            seq += 1;

            output.push(OutputItem::Typed(TypedOutputItem::FunctionCall(
                FunctionCallItem {
                    call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments: tc.arguments_so_far.clone(),
                    id: Some(fc_item_id),
                    status: Some("completed".into()),
                    extras: HashMap::new(),
                },
            )));
            current_output_index += 1;
        }

        // ---- Final response object ----
        let status = match finish_reason.as_deref() {
            Some("length") => ResponseStatus::Incomplete,
            Some("content_filter") | Some("error") => ResponseStatus::Failed,
            _ => ResponseStatus::Completed,
        };

        let incomplete_details = (status == ResponseStatus::Incomplete).then(|| {
            IncompleteDetails {
                reason: "max_output_tokens".into(),
                extras: HashMap::new(),
            }
        });

        let final_model = model_from_chunk.unwrap_or_else(|| original.model.clone());
        let final_response = ResponsesResponse {
            id: response_id.clone(),
            object: "response".into(),
            created_at,
            status,
            model: final_model,
            output,
            output_text: Some(accumulated_text.clone()),
            // Populated from the chat stream's terminal usage chunk, which we
            // opt into via `stream_options.include_usage` above. Falls back to
            // zero only when the upstream genuinely never sent one.
            usage: final_usage.clone(),
            error: stream_error.take(),
            incomplete_details,
            previous_response_id: original.previous_response_id.clone(),
            instructions: original.instructions.clone(),
            tools: original.tools.clone(),
            tool_choice: original.tool_choice.clone(),
            parallel_tool_calls: original.parallel_tool_calls,
            temperature: Some(original.temperature.unwrap_or(super::DEFAULT_TEMPERATURE)),
            top_p: Some(original.top_p.unwrap_or(super::DEFAULT_TOP_P)),
            max_output_tokens: Some(
                original
                    .max_output_tokens
                    .unwrap_or(super::DEFAULT_MAX_OUTPUT_TOKENS),
            ),
            truncation: original.truncation.clone(),
            metadata: original.metadata.clone(),
            user: original.user.clone(),
            reasoning: original.reasoning.clone(),
            text: original.text.clone(),
            modalities: original.modalities.clone(),
            service_tier: original.service_tier.clone(),
            background: original.background,
            extras: reply_extras,
        };

        // Persist the fully-assembled response before emitting the
        // terminal event so a subsequent GET sees the same record the
        // caller just observed close the stream.
        if let Some(db) = store_db.as_ref() {
            let record = store::ResponsesRecord::new(
                original.clone(),
                final_response.clone(),
                created_at,
                store::DEFAULT_TTL_SECS,
            );
            if let Err(e) = store::store(db, &record) {
                tracing::warn!(error = %e, id = %response_id, "responses stream store failed");
            }
        }

        let terminal_event = if status == ResponseStatus::Failed {
            "response.failed"
        } else if status == ResponseStatus::Incomplete {
            "response.incomplete"
        } else {
            "response.completed"
        };
        yield BufferedEvent {
            sequence_number: seq,
            event_name: terminal_event.into(),
            data:
            serde_json::json!({
                "type": terminal_event,
                "sequence_number": seq,
                "response": final_response,
            }),
        };
    }
}

/// Build a `response.failed` final response carrying the given error.
/// Used when chat_completions errors after the SSE stream has already
/// opened, so the caller still receives a structurally-valid Responses
/// object instead of a closed stream.
fn build_failed_response(
    req: &ResponsesRequest,
    response_id: &str,
    created_at: i64,
    error: ResponseError,
) -> ResponsesResponse {
    let mut resp = build_initial_response(req, response_id, created_at);
    resp.status = ResponseStatus::Failed;
    resp.error = Some(error);
    resp
}

/// The `error.code` a Responses failure reports, for BOTH of this API's paths.
///
/// Derives from `crate::error::classify_error` — the one classification the
/// whole daemon shares — and refines a single case for this surface, where
/// "the model provider failed" is more useful than the generic server fault
/// the HTTP envelope reports.
///
/// It is shared because its two paths had drifted apart: the streaming path
/// classified (though it said `not_found` where every other surface says
/// `not_found_error`), while the background path did not classify at all and
/// stamped `internal_error` on everything. A background request naming a model
/// that does not exist, and one whose prompt was simply too long, both came
/// back as this server having had an internal fault — while the *foreground*
/// path answered the identical input `404 not_found_error` and
/// `400 invalid_request_error` (measured 2026-08-12).
pub(super) fn classify_error_code(err: &ApiError) -> String {
    use crate::error::SwarmError;
    match &err.0 {
        // Refinement, not divergence: this surface reports work handed to a
        // model provider, so a provider failure is worth naming as one.
        SwarmError::ProviderError { .. } => "upstream_error".into(),
        other => crate::error::classify_error(other).2.to_string(),
    }
}

/// Pull `(message, type)` out of a non-success chat response body.
///
/// The type is `None` when the body is not our envelope. **Read it rather than
/// re-deriving one**: whatever produced that body already ran the failure
/// through `classify_error`, so its `type` is the classified answer, and the
/// alternative here was a two-way split on whether the status was 4xx — which
/// cannot tell an authentication failure from a malformed request, and would
/// call anything non-4xx an upstream error even when it was ours.
fn parse_error_envelope(bytes: &[u8]) -> (String, Option<String>) {
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) {
        if let Some(err) = v.get("error") {
            if let Some(msg) = err.get("message").and_then(|m| m.as_str()) {
                let ty = err.get("type").and_then(|t| t.as_str()).map(str::to_owned);
                return (msg.to_string(), ty);
            }
        }
    }
    (String::from_utf8_lossy(bytes).to_string(), None)
}

/// Build the minimal response object emitted with the `response.created` /
/// `response.in_progress` events. It carries request metadata only — the
/// output array fills in during streaming, and `response.completed` carries
/// the full populated form. Thin wrapper around the shared
/// `super::build_response_skeleton` so all four "build a response object
/// from a request" sites stay in lockstep.
fn build_initial_response(
    req: &ResponsesRequest,
    response_id: &str,
    created_at: i64,
) -> ResponsesResponse {
    super::build_response_skeleton(req, response_id, created_at, ResponseStatus::InProgress)
}

/// The two events that close a streamed reasoning item (index 0), as
/// llama.cpp's server closes it.
fn reasoning_done(id: &str, text: &str, seq: &mut u64) -> [BufferedEvent; 2] {
    let first = *seq;
    *seq += 2;
    [
        BufferedEvent {
            sequence_number: first,
            event_name: "response.reasoning_text.done".into(),
            data: serde_json::json!({
                "type": "response.reasoning_text.done",
                "sequence_number": first,
                "output_index": 0,
                "content_index": 0,
                "item_id": id,
                "text": text,
            }),
        },
        BufferedEvent {
            sequence_number: first + 1,
            event_name: "response.output_item.done".into(),
            data: serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": first + 1,
                "output_index": 0,
                "item": super::translate::reasoning_item(id.to_string(), text),
            }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_request() -> ResponsesRequest {
        ResponsesRequest {
            model: "test-model".into(),
            input: ResponsesInput::Text("hi".into()),
            instructions: None,
            previous_response_id: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            seed: None,
            user: None,
            metadata: None,
            stream: None,
            store: None,
            background: None,
            parallel_tool_calls: None,
            truncation: None,
            service_tier: None,
            modalities: None,
            include: None,
            tools: None,
            tool_choice: None,
            reasoning: None,
            text: None,
            conversation: None,
            context_management: None,
            swarmllm: None,
            extras: HashMap::new(),
        }
    }

    #[test]
    fn drain_extracts_two_events() {
        let mut buf = BytesMut::from(&b"data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"[..]);
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(
            events,
            vec!["{\"a\":1}".to_string(), "{\"b\":2}".to_string()]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn drain_leaves_partial_event() {
        let mut buf = BytesMut::from(&b"data: {\"a\":1}\n\ndata: {\"b\":"[..]);
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(events, vec!["{\"a\":1}".to_string()]);
        // Partial second event remains in buffer.
        assert!(!buf.is_empty());
    }

    #[test]
    fn drain_handles_done_marker() {
        let mut buf = BytesMut::from(&b"data: [DONE]\n\n"[..]);
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(events, vec!["[DONE]".to_string()]);
    }

    #[test]
    fn drain_ignores_non_data_lines() {
        let mut buf = BytesMut::from(&b": keepalive\nevent: foo\ndata: {\"x\":1}\n\n"[..]);
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(events, vec!["{\"x\":1}".to_string()]);
    }

    #[test]
    fn drain_handles_data_without_space() {
        // Spec allows `data:X` (no space) — some upstreams omit it.
        let mut buf = BytesMut::from(&b"data:{\"a\":1}\n\n"[..]);
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(events, vec!["{\"a\":1}".to_string()]);
    }

    /// A Responses failure is named the same as the identical failure on every
    /// other surface.
    ///
    /// This used to say `not_found` where the HTTP envelope, the chat stream
    /// and the Anthropic surface all say `not_found_error` — one daemon,
    /// one failure, two names, and the test pinned the divergence rather than
    /// catching it. It now derives from `crate::error::classify_error`, so a
    /// new variant is classified once and every surface inherits it.
    #[test]
    fn classify_error_code_agrees_with_every_other_surface() {
        use crate::error::SwarmError;
        use crate::types::{ModelId, ShardId};
        for (err, expected) in [
            (
                SwarmError::Validation("bad".into()),
                "invalid_request_error",
            ),
            (
                SwarmError::ModelNotAvailable(ModelId("x".into())),
                "not_found_error",
            ),
            (
                SwarmError::ShardNotFound(ShardId {
                    model_id: ModelId("x".into()),
                    index: 0,
                }),
                "not_found_error",
            ),
            (SwarmError::Internal("boom".into()), "server_error"),
        ] {
            let canonical = crate::error::classify_error(&err).2;
            let got = classify_error_code(&ApiError(err));
            assert_eq!(got, expected);
            assert_eq!(
                got, canonical,
                "the Responses code must match the canonical classification"
            );
        }
        // The one deliberate refinement: this surface names a provider failure
        // as one, rather than the generic server fault the envelope reports.
        assert_eq!(
            classify_error_code(&ApiError(SwarmError::ProviderError {
                status: 502,
                body: "upstream".into(),
            })),
            "upstream_error"
        );
    }

    #[test]
    fn parse_error_message_pulls_openai_shape() {
        let body = br#"{"error":{"message":"model not found","type":"invalid_request_error"}}"#;
        assert_eq!(parse_error_envelope(body).0, "model not found");
    }

    #[test]
    fn parse_error_message_falls_back_to_raw_body() {
        let body = b"plain text 503";
        assert_eq!(parse_error_envelope(body).0, "plain text 503");
    }

    #[test]
    fn parse_error_message_no_error_key_returns_raw() {
        let body = br#"{"foo":"bar"}"#;
        assert_eq!(parse_error_envelope(body).0, r#"{"foo":"bar"}"#);
    }

    #[test]
    fn build_failed_response_carries_error_and_status() {
        let req = test_request();
        let err = ResponseError::new("invalid_request_error", "bad model");
        let resp = build_failed_response(&req, "resp_test123", 99, err);
        assert_eq!(resp.id, "resp_test123");
        assert_eq!(resp.status, ResponseStatus::Failed);
        assert_eq!(resp.created_at, 99);
        let e = resp.error.expect("error populated");
        assert_eq!(e.code, "invalid_request_error");
        assert_eq!(e.message, "bad model");
    }

    /// **A streamed response's head waits for the chat answer at most the bound**: a chat call
    /// still running then (a long prompt read; `truncation: "auto"` reads up to the first
    /// generated text) is handed back to be awaited inside the open stream, and an answer within
    /// the bound is answered at once — a refusal as its HTTP failure.
    #[tokio::test(start_paused = true)]
    async fn a_streamed_responses_head_waits_for_the_chat_answer_at_most_the_bound() {
        let bound = std::time::Duration::from_secs(15);
        let slow = async {
            tokio::time::sleep(std::time::Duration::from_secs(600)).await;
            7
        };
        let started = tokio::time::Instant::now();
        let Opening::StillWaiting(rest) = opening(slow, bound).await else {
            panic!("a ten-minute first token held the head");
        };
        assert_eq!(started.elapsed(), bound);
        assert_eq!(rest.await, 7, "the same call goes on inside the stream");

        let quick = async { 3 };
        assert!(matches!(opening(quick, bound).await, Opening::Answered(3)));
    }

    /// V1 contract: feeding the generator a chat_future that errors
    /// immediately still yields response.created + response.in_progress
    /// before response.failed. The point of the fix is that those two
    /// events do not depend on the future resolving.
    #[tokio::test]
    async fn early_error_still_emits_lifecycle_then_failed() {
        use crate::error::SwarmError;
        use futures::StreamExt;

        let req = test_request();
        let initial = build_initial_response(&req, "resp_x", 0);
        let chat_future =
            async { Err::<Response, ApiError>(ApiError(SwarmError::Validation("bad".into()))) };
        let stream = build_response_event_stream(
            chat_future,
            req,
            initial,
            "resp_x".into(),
            "msg_x".into(),
            0,
            None,
        );
        let events: Vec<_> = stream.collect().await;
        // Three events expected: created, in_progress, failed.
        assert_eq!(events.len(), 3, "expected 3 events, got {}", events.len());
        // We don't introspect axum::Event payloads here, but we can
        // confirm the stream finalizes (no extra events after failed)
        // and produces exactly the right count.
    }

    /// A chat stream that fails after writing some of its reply fails the
    /// response with the failure's own type — it does not complete on what
    /// came before (#594: a strict schema's check replaces a finish this way).
    #[tokio::test]
    async fn a_chat_stream_that_fails_partway_fails_the_response() {
        use futures::StreamExt;

        let chat_sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"city\\\": \"}}]}\n\n",
            "data: {\"error\":{\"message\":\"the reply does not match\",\"type\":\"server_error\"}}\n\n",
            "data: [DONE]\n\n",
        );
        let chat_future = async move {
            Ok::<Response, ApiError>(
                Response::builder()
                    .header("content-type", "text/event-stream")
                    .body(axum::body::Body::from(chat_sse))
                    .unwrap(),
            )
        };
        let events: Vec<_> = run_streaming_buffered(
            chat_future,
            test_request(),
            "resp_x".into(),
            "msg_x".into(),
            0,
            None,
        )
        .collect()
        .await;
        let last = events.last().expect("a terminal event");
        assert_eq!(last.event_name, "response.failed");
        assert_eq!(last.data["response"]["status"], "failed");
        assert_eq!(last.data["response"]["error"]["code"], "server_error");
        assert!(last.data["response"]["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("does not match")));
    }

    /// **A streamed reply that is only a call announces only the call**
    /// (field report 2026-12-18): a message item was opened at
    /// `output_index` 0 on the call's first delta, never closed, and the call
    /// announced at the same index. Every item added is closed, each at an
    /// index of its own.
    #[tokio::test]
    async fn a_streamed_call_announces_no_message_item() {
        use futures::StreamExt;

        let chat_sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,",
            "\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",",
            "\"arguments\":\"{\\\"city\\\":\\\"Trento\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let chat_future = async move {
            Ok::<Response, ApiError>(
                Response::builder()
                    .header("content-type", "text/event-stream")
                    .body(axum::body::Body::from(chat_sse))
                    .unwrap(),
            )
        };
        let events: Vec<_> = run_streaming_buffered(
            chat_future,
            test_request(),
            "resp_x".into(),
            "msg_x".into(),
            0,
            None,
        )
        .collect()
        .await;
        let named = |name: &str| {
            events
                .iter()
                .filter(|e| e.event_name == name)
                .map(|e| {
                    (
                        e.data["output_index"].clone(),
                        e.data["item"]["type"].clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let added = named("response.output_item.added");
        assert_eq!(
            added,
            vec![(serde_json::json!(0), serde_json::json!("function_call"))],
            "only the call is announced"
        );
        assert_eq!(
            named("response.output_item.done"),
            added,
            "every item is closed"
        );
        let last = events.last().expect("a terminal event");
        assert_eq!(last.event_name, "response.completed");
        assert_eq!(last.data["response"]["output"][0]["type"], "function_call");
    }

    #[test]
    fn drain_progressive_feed() {
        // Simulate bytes arriving in small chunks.
        let mut buf = BytesMut::new();
        buf.extend_from_slice(b"data: {\"");
        assert!(drain_sse_data_payloads(&mut buf).is_empty());
        buf.extend_from_slice(b"a\":1}\n");
        assert!(drain_sse_data_payloads(&mut buf).is_empty());
        buf.extend_from_slice(b"\ndata: [DONE]\n\n");
        let events = drain_sse_data_payloads(&mut buf);
        assert_eq!(events, vec!["{\"a\":1}".to_string(), "[DONE]".to_string()]);
    }
}

#[cfg(test)]
mod error_envelope_tests {
    use super::parse_error_envelope;

    /// The body already carries the classified type. Re-deriving one from the
    /// status is a two-way split that cannot tell an authentication failure
    /// from a malformed request, and would report anything non-4xx as an
    /// upstream error even when the fault was ours.
    #[test]
    fn the_origins_own_classification_is_read_not_re_derived() {
        let body = br#"{"error":{"message":"no key","type":"authentication_error"}}"#;
        let (msg, ty) = parse_error_envelope(body);
        assert_eq!(msg, "no key");
        assert_eq!(ty.as_deref(), Some("authentication_error"));
    }

    /// No envelope, no type — the caller then falls back to the status, which
    /// is all there is to go on.
    #[test]
    fn a_body_with_no_type_reports_none_so_the_caller_can_fall_back() {
        let (msg, ty) = parse_error_envelope(b"plain text 503");
        assert_eq!(msg, "plain text 503");
        assert_eq!(ty, None);

        let (msg, ty) = parse_error_envelope(br#"{"error":{"message":"m"}}"#);
        assert_eq!(msg, "m");
        assert_eq!(ty, None);
    }
}
