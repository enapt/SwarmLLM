use axum::response::IntoResponse;
use axum::Json;
use serde_json::{json, Value};

use crate::api::providers;
use crate::api::server::AppState;
use crate::error::ApiError;
use crate::inference::router::RouterCommand;
use crate::types::{ChatMessage, InferenceRequest, ModelId, SamplingParams};

use super::convert::map_finish_reason;
use super::sse::{
    build_anthropic_sse_response, send_sse_epilogue, send_sse_epilogue_with_stop,
    send_sse_preamble, AnthropicSseEvent, TextBlock,
};
use super::types::{
    AnthropicContent, AnthropicUsage, ContentBlock, MessagesRequest, MessagesResponse,
    ResponseContentBlock,
};
use crate::inference::router::InferenceOutput;

/// Build the final Anthropic `MessagesResponse` from a router-produced
/// `InferenceOutput`. Centralises the `map_finish_reason_with_match` +
/// `MessagesResponse::text_with_stop` sequence shared by both the
/// distributed-router and split-model non-streaming paths — and the route the
/// reply names in its body (`swarmllm.route`, #251 (3)), from the same trace
/// its headers are built from.
fn build_messages_response(
    request_id: String,
    model: String,
    output: InferenceOutput,
    tools: &crate::api::tool_parse::RequestTools,
) -> Result<MessagesResponse, crate::error::SwarmError> {
    let swarmllm = crate::api::SwarmllmReply::for_trace(output.trace.as_ref());
    let mut response = messages_response_body(request_id, model, output, tools)?;
    response.swarmllm = swarmllm;
    Ok(response)
}

fn messages_response_body(
    request_id: String,
    model: String,
    mut output: InferenceOutput,
    tools: &crate::api::tool_parse::RequestTools,
) -> Result<MessagesResponse, crate::error::SwarmError> {
    // A scratchpad the reply ended inside is not the answer: this surface has
    // no field for it, so it is withheld as a closed one is — the streamed
    // half's `ReasoningOut::Withheld` (#587: a reply cut by `max_tokens` was
    // one text block opening `<think>`).
    output.content = crate::api::tool_parse::split_unfinished_reasoning(output.content).0;
    let stop_reason = super::convert::map_finish_reason_with_match(
        &output.finish_reason,
        output.matched_stop_sequence.as_deref(),
    );

    // A local model expresses a tool call as text, so recover it into proper
    // `tool_use` blocks. Gated on the request carrying tools so a model asked
    // to reply in JSON keeps its answer as text. A call that was cut short
    // is neither a call nor text (`tool_parse::cut_call_starts_at`).
    let cut = crate::api::tool_parse::CutShort::of(&output.finish_reason);
    if tools.requested() {
        // A call the request's `tool_choice` refuses fails the reply (#595).
        if let Some(parsed) = crate::api::tool_parse::parse_tool_calls(&output.content, cut, tools)?
        {
            // Text the model produced BEFORE the call is a text block, not
            // something to throw away — the shape Anthropic's own API uses and
            // the shape the OpenAI sibling now returns. It is also what lets
            // the streaming path emit that text as it arrives rather than
            // holding the whole reply back (`tool_parse::content_prefix_len`).
            let leading = crate::api::tool_parse::leading_content(&output.content).map(|text| {
                super::types::ResponseContentBlock::Text {
                    text: text.to_string(),
                }
            });
            let blocks: Vec<super::types::ResponseContentBlock> = leading
                .into_iter()
                .chain(parsed.into_iter().map(|c| {
                    super::types::ResponseContentBlock::ToolUse {
                        id: c.id,
                        name: c.name,
                        // Anthropic wants `input` as an object, not a string.
                        // A tool with no arguments becomes `{}` rather than being
                        // dropped.
                        input: serde_json::from_str(&c.arguments)
                            .unwrap_or_else(|_| serde_json::json!({})),
                    }
                }))
                .collect();
            if blocks
                .iter()
                .any(|b| matches!(b, super::types::ResponseContentBlock::ToolUse { .. }))
            {
                return Ok(MessagesResponse::with_content(
                    request_id,
                    model,
                    blocks,
                    // Per the Anthropic spec a response containing tool_use
                    // reports "tool_use"; clients route on this to dispatch.
                    "tool_use",
                    output.prompt_counts(),
                    output.completion_tokens,
                ));
            }
        }
    }

    let prompt = output.prompt_counts();
    let content =
        crate::api::tool_parse::content_without_a_cut_call(&output.content, cut, tools).to_string();
    Ok(MessagesResponse::text_with_stop(
        request_id,
        model,
        content,
        stop_reason,
        output.matched_stop_sequence,
        prompt,
        output.completion_tokens,
    ))
}

/// Tool `type` strings on the Anthropic side that designate hosted server
/// tools (executed by Anthropic, not by the caller). These have no OpenAI
/// function-calling equivalent.
fn is_anthropic_server_tool(kind: &str) -> bool {
    matches!(
        kind,
        "web_search_20250305"
            | "web_search"
            | "code_execution_20250522"
            | "code_execution"
            | "computer_20241022"
            | "computer_20250124"
            | "computer"
            | "bash_20241022"
            | "bash_20250124"
            | "bash"
            | "text_editor_20241022"
            | "text_editor_20250124"
            | "text_editor"
    ) || kind.starts_with("web_search_")
        || kind.starts_with("code_execution_")
        || kind.starts_with("computer_")
        || kind.starts_with("bash_")
        || kind.starts_with("text_editor_")
        || kind.starts_with("tool_search_")
}

/// Emit recovered tool calls as Anthropic `tool_use` content blocks.
///
/// Returns true if any call was emitted, so the caller can set
/// `stop_reason: "tool_use"`. Shared by both streaming paths — the router one
/// and the local split fast path — because a wire format implemented twice is
/// a wire format that will diverge (this release fixed exactly that class of
/// bug in the stop-string handling).
///
/// Blocks are indexed from 1: the prologue already opened a text block at 0, so
/// starting at 0 would emit two starts and two stops for one index.
///
/// Closes block 0 FIRST, because Anthropic's contract is that content blocks are
/// sequential — block N stops before block N+1 starts. Leaving it open produced
/// start(0) → start(1) → stop(1) → stop(0), which nests them (live 2026-07-26).
/// Callers must therefore pass `TextBlock::AlreadyClosed` to the epilogue when
/// this returns true.
/// Flush what tool inspection withheld: `tool_use` blocks if the text turned
/// out to contain calls, otherwise the text itself into the open text block.
///
/// Owns BOTH outcomes so no caller can flush one and forget the other — the
/// same shape as the OpenAI sibling, and for the same reason.
///
/// `ended` — how the generator ended the reply, off the stream's finish event
/// — is REQUIRED: it decides whether the start of a stop the buffer held back
/// is dropped or released (#542, `StreamingToolText::reply_ended`).
///
/// [`Flushed::Refused`](crate::api::tool_parse::Flushed): the reply called a
/// tool its `tool_choice` does not allow (#595); block 0 is closed and the
/// failure frame has gone out — `error` is terminal, so no epilogue follows.
async fn emit_anthropic_tool_blocks(
    sse_tx: &tokio::sync::mpsc::Sender<AnthropicSseEvent>,
    buffered: &mut crate::api::tool_parse::StreamingToolText,
    ended: crate::inference::ReplyEnded<'_>,
    cut: crate::api::tool_parse::CutShort,
) -> crate::api::tool_parse::Flushed {
    use crate::api::tool_parse::Flushed;
    buffered.reply_ended(ended);
    // A reply that never asked for tools is not searched for one: the buffer
    // still holds text back (a reasoning preamble it is part-way through), so
    // this must run — but parsing prose for a call could only ever produce a
    // false tool block on an ordinary answer.
    if !buffered.detects_tools() {
        if let Some(text) = buffered.pending_all() {
            let _ = crate::api::sse_send_live(
                sse_tx,
                AnthropicSseEvent::ContentBlockDelta { index: 0, text },
            )
            .await;
        }
        return Flushed::Text;
    }
    let parsed = buffered.parsed_calls(cut);
    // Into block 0, which is still open: the prose before a call (a refused
    // one too), or the whole reply when there is none.
    let leftover = if matches!(parsed, Ok(None)) {
        buffered.pending_all_but_a_cut_call(cut)
    } else {
        buffered.pending_content()
    };
    if let Some(text) = leftover {
        let _ = crate::api::sse_send_live(
            sse_tx,
            AnthropicSseEvent::ContentBlockDelta { index: 0, text },
        )
        .await;
    }
    let parsed = match parsed {
        Ok(Some(parsed)) => parsed,
        Ok(None) => return Flushed::Text,
        Err(refused) => {
            let _ =
                crate::api::sse_send_live(sse_tx, AnthropicSseEvent::ContentBlockStop { index: 0 })
                    .await;
            let _ =
                crate::api::sse_send_live(sse_tx, AnthropicSseEvent::from_error(&refused)).await;
            return Flushed::Refused;
        }
    };
    // Sequential, not nested: close the opening text block before the first
    // tool block opens.
    let _ =
        crate::api::sse_send_live(sse_tx, AnthropicSseEvent::ContentBlockStop { index: 0 }).await;
    let mut emitted = false;
    for (i, call) in parsed.into_iter().enumerate() {
        let index = i as u32 + 1;
        let _ = crate::api::sse_send_live(
            sse_tx,
            AnthropicSseEvent::ContentBlockStartToolUse {
                index,
                id: call.id,
                name: call.name,
            },
        )
        .await;
        let _ = crate::api::sse_send_live(
            sse_tx,
            AnthropicSseEvent::ContentBlockInputJsonDelta {
                index,
                partial_json: call.arguments,
            },
        )
        .await;
        let _ =
            crate::api::sse_send_live(sse_tx, AnthropicSseEvent::ContentBlockStop { index }).await;
        emitted = true;
    }
    if emitted {
        Flushed::Calls
    } else {
        Flushed::Text
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn anthropic_non_stream(
    router_tx: tokio::sync::mpsc::Sender<RouterCommand>,
    messages: Vec<ChatMessage>,
    params: SamplingParams,
    request_id: String,
    model: String,
    // The tool DEFINITIONS, not a flag derived from them — the prompt builder
    // needs them to choose between this model's own template and prose.
    // `tools_requested` is derived below so the two cannot disagree.
    tools: crate::api::tool_parse::OfferedTools,
    // The caller's template variables (#391): its `thinking`, settled once
    // in `messages` (`chat_template::vars::from_anthropic`).
    template_vars: Option<crate::types::TemplateVars>,
    keep: crate::types::KeepAsked,
    requested_by: crate::types::RequestedBy,
) -> Result<axum::response::Response, ApiError> {
    let reply_tools = tools.reader();
    let inference_req = InferenceRequest::local(
        ModelId(model.clone()),
        messages,
        params,
        false,
        None,
        None,
        tools.definitions.clone(),
        template_vars,
        keep,
        requested_by,
    );

    // A client that disconnects stops the work: `submit_to_router` cancels a
    // request whose caller stopped waiting.
    let output = crate::api::submit_to_router(&router_tx, inference_req).await?;
    let trace = output.trace.clone();
    let response = build_messages_response(request_id, model, output, &reply_tools)?;
    Ok(crate::api::attach_route_headers(
        Json(response).into_response(),
        trace.as_ref(),
    ))
}

/// Streaming inference via router, returning Anthropic SSE format.
#[allow(clippy::too_many_arguments)]
pub(super) async fn anthropic_stream(
    state: &AppState,
    router_tx: tokio::sync::mpsc::Sender<RouterCommand>,
    messages: Vec<ChatMessage>,
    params: SamplingParams,
    request_id: String,
    model: String,
    // The tool DEFINITIONS, not a flag derived from them — the prompt builder
    // needs them to choose between this model's own template and prose.
    // `tools_requested` is derived below so the two cannot disagree.
    tools: crate::api::tool_parse::OfferedTools,
    // The caller's template variables (#391): its `thinking`, settled once
    // in `messages` (`chat_template::vars::from_anthropic`).
    template_vars: Option<crate::types::TemplateVars>,
    keep: crate::types::KeepAsked,
    requested_by: crate::types::RequestedBy,
) -> Result<axum::response::Response, ApiError> {
    let reply_tools = tools.reader();
    // The request's own cancel flag: `/v1/messages` has no cancel-by-token
    // wire, but the flag is what a long wait inside the pipeline watches, so a
    // client leaving during the prompt pass stops the work instead of being
    // noticed at the next token (gotcha #445).
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    // The caller's stops, for the stream's buffer to hold back their start
    // (#542); the template's are added there.
    let callers_stops = params.stop.clone();
    let (result_rx, mut token_rx, traced_id) = crate::api::openai::submit_stream_to_router(
        &router_tx,
        ModelId(model.clone()),
        messages,
        params,
        None,
        None,
        Some(cancel.clone()),
        tools.definitions,
        template_vars,
        // `swarm_route` is a testing knob on the chat-completions surface and is
        // deliberately not part of Anthropic's `/v1/messages` contract.
        None,
        keep,
        requested_by,
    )
    .await?;
    let progress_handle = Some((state.shared_state.clone(), traced_id));

    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<AnthropicSseEvent>(64);

    let rid = request_id.clone();
    let model = model.clone();

    tokio::spawn(async move {
        // Cancels the request on every way out before the reply has ended.
        let reader = crate::api::CancelOnDisconnect::armed(cancel, traced_id);
        send_sse_preamble(&sse_tx, &rid, &model).await;

        // Stream tokens — count events as a fallback estimate
        let mut got_finish = false;
        let mut client_disconnected = false;
        let mut streamed_token_count = 0u32;
        let mut finish_stop_reason = String::new();
        let mut finish_matched_stop: Option<String> = None;
        // See the split-path sibling: with tools requested, text is withheld
        // until complete because a tool call is only recognisable in full.
        let mut buffered = crate::api::tool_parse::StreamingToolText::new(
            reply_tools,
            crate::api::tool_parse::ReasoningOut::Withheld,
            token_rx.prompt_opened(),
            &callers_stops,
        );
        loop {
            let event = tokio::select! {
                biased;
                // Client dropped the connection — cancel the instant the SSE
                // body's receiver is gone, not only when the next token's send
                // fails (a slow, mostly-CPU generation would otherwise keep a
                // worker busy for tens of seconds after the client left).
                _ = sse_tx.closed() => {
                    tracing::warn!(
                        token_count = streamed_token_count,
                        "Anthropic SSE client disconnected (connection closed) — cancelling pipeline"
                    );
                    client_disconnected = true;
                    break;
                }
                maybe = token_rx.recv() => match maybe {
                    Some(e) => e,
                    None => break,
                },
            };
            if let Some(ref reason) = event.finish_reason {
                got_finish = true;
                if !event.text.is_empty() {
                    streamed_token_count += 1;
                    // Through the buffer whether or not tools were asked
                    // for: it is also the only thing that removes a reasoning
                    // model's `<think>` preamble from a streamed reply
                    // (report #032).
                    if let Some(safe) = buffered.push(&event.text) {
                        let _ = sse_tx
                            .send(AnthropicSseEvent::ContentBlockDelta {
                                index: 0,
                                text: safe,
                            })
                            .await;
                    }
                }
                finish_matched_stop = event.matched_stop_sequence.clone();
                finish_stop_reason = super::convert::map_finish_reason_with_match(
                    reason,
                    finish_matched_stop.as_deref(),
                )
                .into();
                break;
            }
            if !event.text.is_empty() {
                streamed_token_count += 1;
                // With tools in play only what could still BE a call is held
                // back; without them, only a reasoning preamble. Either way
                // every token goes through the buffer — see report #032.
                let Some(safe) = buffered.push(&event.text) else {
                    continue;
                };
                // Closed OR stalled (non-reading) consumer → cancel the pipeline.
                if !crate::api::sse_send_live(
                    &sse_tx,
                    AnthropicSseEvent::ContentBlockDelta {
                        index: 0,
                        text: safe,
                    },
                )
                .await
                {
                    tracing::warn!(
                        token_count = streamed_token_count,
                        "Anthropic SSE consumer gone mid-stream (closed or not reading) — cancelling pipeline"
                    );
                    client_disconnected = true;
                    break;
                }
            }
        }

        // Client disconnected: cancel the request before the channel closes, so
        // the pipeline that meets the closed channel finds it cancelled, and
        // skip the result_rx await so we don't block on a now-useless pipeline
        // holding the handler open.
        if client_disconnected {
            drop(reader);
            drop(token_rx);
            return;
        }
        reader.disarm();

        // Get authoritative token count from the result when available
        let result = result_rx.await;
        // Which computers served it (#251 (3)): the router's final snapshot —
        // what a non-streamed reply's headers give — else the trace the router
        // attached to the token sender.
        let route = match &result {
            Ok(Ok(output)) => output.trace.as_ref().map(|t| t.route_summary()),
            _ => None,
        }
        .or_else(|| token_rx.route());
        if got_finish {
            let (output_tokens, matched_from_result, prompt) =
                stream_usage_from_result(&result, streamed_token_count);
            // How the STREAM ended, for its buffer (#542): only the stream's
            // own event describes the text it carried.
            let ended_at = finish_matched_stop.clone();
            // Stream event takes precedence; result.matched_stop_sequence is
            // the authoritative fallback when the token stream didn't carry
            // it (e.g. distributed pipeline with no stop-string plumbing).
            let matched = finish_matched_stop.or(matched_from_result);
            let mut finish_stop_reason = finish_stop_reason;
            let mut text_block = TextBlock::Open;
            // Unconditional — see the sibling flush above.
            let ended = crate::inference::ReplyEnded::of(ended_at.as_deref());
            let cut = crate::api::tool_parse::CutShort::of(&finish_stop_reason);
            let flushed = if buffered.is_empty() {
                crate::api::tool_parse::Flushed::Text
            } else {
                emit_anthropic_tool_blocks(&sse_tx, &mut buffered, ended, cut).await
            };
            match flushed {
                crate::api::tool_parse::Flushed::Calls => {
                    finish_stop_reason = "tool_use".to_string();
                    text_block = TextBlock::AlreadyClosed;
                }
                crate::api::tool_parse::Flushed::Text => {}
                // Its `error` frame ended the stream: no epilogue (#595).
                crate::api::tool_parse::Flushed::Refused => return,
            }
            send_sse_epilogue_with_stop(
                &sse_tx,
                finish_stop_reason,
                matched,
                output_tokens,
                text_block,
                // The router's final output carries it, and `result_rx` has
                // already been awaited a few lines above — `output_tokens`
                // comes from the same place. The comment that used to sit here
                // said this arm "returns before awaiting it", which stopped
                // being true when the await moved up and was never revisited:
                // a claim about a mechanism, kept as if it were a fact. So
                // every streamed Anthropic reply served by the router — which
                // is every reply on a node whose model is peer-served, and on
                // any processor-only node with peers — reported no prompt
                // usage at all, while its non-streaming sibling reported it
                // correctly. Same defect the split path had until 2026-08-10.
                prompt,
                route,
            )
            .await;
        } else {
            // Fallback: pipeline finished without streaming events
            match result {
                Ok(Ok(output)) => {
                    // Captured before `output.content` is moved below.
                    let prompt = output.prompt_counts();
                    if !output.content.is_empty() {
                        let _ = sse_tx
                            .send(AnthropicSseEvent::ContentBlockDelta {
                                index: 0,
                                text: output.content,
                            })
                            .await;
                    }
                    let stop_reason = super::convert::map_finish_reason_with_match(
                        &output.finish_reason,
                        output.matched_stop_sequence.as_deref(),
                    )
                    .to_string();
                    send_sse_epilogue_with_stop(
                        &sse_tx,
                        stop_reason,
                        output.matched_stop_sequence,
                        output.completion_tokens,
                        TextBlock::Open,
                        Some(prompt),
                        route,
                    )
                    .await;
                }
                // The pipeline failed, or died without sending a result. Say so.
                //
                // This arm used to send `end_turn` with an empty body, so every
                // failure on the Anthropic router path — the one a request takes
                // when the model is served by peers — reached the client as HTTP
                // 200 and a model that had chosen to reply with nothing. Measured
                // 2026-08-12: a `PromptPrivacyUnavailable` refusal, which the
                // non-streaming sibling reports as a 503 with a hint explaining
                // exactly what to change, arrived here as a clean empty turn and
                // the reason never left the daemon.
                Ok(Err(e)) => {
                    let _ =
                        crate::api::sse_send_live(&sse_tx, AnthropicSseEvent::from_error(&e)).await;
                }
                Err(_) => {
                    // As the chat surface says the same (`router_inference_stream`).
                    let died = crate::error::SwarmError::Internal(
                        "The inference pipeline stopped without returning a result. Nothing \
                         was generated."
                            .to_string(),
                    );
                    let _ =
                        crate::api::sse_send_live(&sse_tx, AnthropicSseEvent::from_error(&died))
                            .await;
                }
            }
        }
    });

    Ok(build_anthropic_sse_response(sse_rx, progress_handle).await)
}

/// Direct split-model non-streaming generation for Anthropic Messages API.
///
/// Bypasses the distributed pipeline and generates tokens directly via
/// SplitModel.forward() for maximum local inference speed.
#[allow(clippy::too_many_arguments)]
pub(super) async fn anthropic_split_non_stream(
    state: &AppState,
    messages: &[ChatMessage],
    params: SamplingParams,
    request_id: String,
    model: String,
    // The tool DEFINITIONS, not a flag derived from them: the prompt builder
    // needs them to decide whether this model's own template renders tools or
    // whether it must be told about them in prose. `tools_requested` is derived
    // below rather than passed beside them, so the two cannot disagree.
    tools: crate::api::tool_parse::OfferedTools,
    // The caller's template variables (#391): its `thinking`, settled once
    // in `messages` (`chat_template::vars::from_anthropic`).
    template_vars: Option<crate::types::TemplateVars>,
    keep: crate::types::KeepAsked,
    requested_by: crate::types::RequestedBy,
) -> Result<axum::response::Response, ApiError> {
    let reply_tools = tools.reader();
    let requested_mid = crate::types::ModelId(model.clone());
    let output = crate::api::openai::run_split_generate(
        state,
        &requested_mid,
        messages,
        params.clone(),
        &request_id,
        tools.definitions.as_deref(),
        template_vars.as_ref(),
        keep,
        requested_by,
        // This surface has no `swarm_route` field.
        None,
    )
    .await?;

    let trace = output.trace.clone();
    let response = build_messages_response(request_id, model, output, &reply_tools)?;
    Ok(crate::api::attach_route_headers(
        Json(response).into_response(),
        trace.as_ref(),
    ))
}

/// Direct split-model streaming generation for Anthropic Messages API.
///
/// Same fast path as anthropic_split_non_stream but streams tokens via SSE
/// in Anthropic's streaming format.
#[allow(clippy::too_many_arguments)]
pub(super) async fn anthropic_split_stream(
    state: &AppState,
    messages: Vec<ChatMessage>,
    params: SamplingParams,
    request_id: String,
    model: String,
    // The tool DEFINITIONS, not a flag derived from them: the prompt builder
    // needs them to decide whether this model's own template renders tools or
    // whether it must be told about them in prose. `tools_requested` is derived
    // below rather than passed beside them, so the two cannot disagree.
    tools: crate::api::tool_parse::OfferedTools,
    // The caller's template variables (#391): its `thinking`, settled once
    // in `messages` (`chat_template::vars::from_anthropic`).
    template_vars: Option<crate::types::TemplateVars>,
    keep: crate::types::KeepAsked,
    requested_by: crate::types::RequestedBy,
) -> Result<axum::response::Response, ApiError> {
    let reply_tools = tools.reader();
    let progress_handle = Some((
        state.shared_state.clone(),
        crate::api::request_uuid(&request_id),
    ));
    let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<AnthropicSseEvent>(64);

    // Same reason as the OpenAI split stream: this path bypasses the router, so
    // without its own trace a locally-streamed request is invisible to the
    // metrics and to `/api/admin/diagnostics`. This is the endpoint Claude Code
    // talks to, so it is the one most likely to be carrying real traffic.
    let stream_rid = crate::api::request_uuid(&request_id);
    let stream_trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
        stream_rid,
        model.clone(),
        "messages",
    ));

    let state = state.clone();
    let rid = request_id.clone();
    let model_for_lookup = model.clone();
    let model = model.clone();

    tokio::spawn(async move {
        send_sse_preamble(&sse_tx, &rid, &model).await;

        let requested_mid = crate::types::ModelId(model_for_lookup);
        let _trace_guard = crate::api::openai::TraceGuard::register(
            &state.shared_state,
            stream_rid,
            stream_trace.clone(),
        );
        stream_trace.mark_dequeued();
        // The caller's stops, for the buffer to hold back their start (#542).
        let callers_stops = params.stop.clone();
        let (mut token_rx, failure, usage) = match crate::api::openai::spawn_split_stream(
            &state,
            &requested_mid,
            &messages,
            params,
            &rid,
            Some(stream_trace.clone()),
            tools.definitions.as_deref(),
            template_vars.as_ref(),
            keep,
            requested_by,
            // This surface has no `swarm_route` field.
            None,
        ) {
            Some(pair) => pair,
            None => {
                // Nothing ran, so there is no route to report.
                send_sse_epilogue(&sse_tx, "end_turn".into(), 0, None, None).await;
                return;
            }
        };

        let mut total_output_tokens = 0u32;
        let mut stop_reason = "max_tokens".to_string();
        let mut finished = false;
        let mut text_block = TextBlock::Open;
        let mut matched_stop_sequence: Option<String> = None;
        let mut buffered = crate::api::tool_parse::StreamingToolText::new(
            reply_tools,
            crate::api::tool_parse::ReasoningOut::Withheld,
            token_rx.prompt_opened(),
            &callers_stops,
        );

        loop {
            let event = tokio::select! {
                biased;
                // Local-complete fast path (Anthropic): cancel the instant the
                // client drops. v0.3.16 fixed the router path; this sibling was
                // missed — a zero-token generation would otherwise run to its
                // natural end with nobody listening.
                _ = sse_tx.closed() => {
                    tracing::warn!(
                        token_count = total_output_tokens,
                        "Anthropic split stream client disconnected (connection closed) — cancelling decode"
                    );
                    state
                        .shared_state
                        .publish_left_by_its_reader(&stream_trace, total_output_tokens);
                    return;
                }
                maybe = token_rx.recv() => match maybe {
                    Some(e) => e,
                    None => break,
                },
            };
            if let Some(fr) = &event.finish_reason {
                stop_reason = super::convert::map_finish_reason_with_match(
                    fr,
                    event.matched_stop_sequence.as_deref(),
                )
                .to_string();
                finished = true;
                matched_stop_sequence = event.matched_stop_sequence.clone();
                // Drain to the channel's close before leaving: the producer
                // writes the token counts only after its `generate` returns,
                // which is after it sent this event (see the OpenAI sibling).
                // Bounded so a producer that lingers cannot hold the client's
                // final frames.
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
                    while token_rx.recv().await.is_some() {}
                })
                .await;
                break;
            }
            total_output_tokens += 1;
            // With tools in play only what could still BE a call is withheld;
            // without them, only a reasoning preamble. Either way every token
            // goes through the buffer (see the OpenAI sibling, report #032).
            let Some(safe) = buffered.push(&event.text) else {
                continue;
            };
            // Stop on a closed OR stalled (non-reading) consumer — returning
            // drops the token receiver, cancelling the worker instead of
            // generating into a buffer nobody drains (Finding 2).
            if !crate::api::sse_send_live(
                &sse_tx,
                AnthropicSseEvent::ContentBlockDelta {
                    index: 0,
                    text: safe,
                },
            )
            .await
            {
                tracing::warn!(
                    token_count = total_output_tokens,
                    "Anthropic split stream consumer gone (closed or not reading) — cancelling decode"
                );
                state
                    .shared_state
                    .publish_left_by_its_reader(&stream_trace, total_output_tokens);
                return;
            }
        }

        // Flush what was withheld for tool inspection, in Anthropic's streaming
        // shape: open a tool_use block, stream its arguments as one
        // input_json_delta, close it. A client concatenating input_json_delta
        // fragments handles a single complete fragment correctly.
        // Unconditional — see the sibling flush above.
        let ended = crate::inference::ReplyEnded::of(matched_stop_sequence.as_deref());
        let cut = crate::api::tool_parse::CutShort::of(&stop_reason);
        let flushed = if buffered.is_empty() {
            crate::api::tool_parse::Flushed::Text
        } else {
            emit_anthropic_tool_blocks(&sse_tx, &mut buffered, ended, cut).await
        };
        match flushed {
            crate::api::tool_parse::Flushed::Calls => {
                stop_reason = "tool_use".to_string();
                text_block = TextBlock::AlreadyClosed;
            }
            crate::api::tool_parse::Flushed::Text => {}
            // Its `error` frame ended the stream (#595), as the failure below
            // ends one: recorded as an error, no epilogue.
            crate::api::tool_parse::Flushed::Refused => {
                let (p_tok, c_tok) = usage
                    .lock()
                    .ok()
                    .and_then(|u| *u)
                    .unwrap_or((Default::default(), total_output_tokens));
                stream_trace.mark_finished(
                    crate::inference::trace::Outcome::Error("ToolChoiceRefused".into()),
                    p_tok.tokens,
                    c_tok,
                );
                state.shared_state.publish_request_trace(&stream_trace);
                return;
            }
        }

        // Never finished + a recorded failure: say why instead of a clean-looking
        // empty message (external report 2026-07-25), or a reply that seems to
        // have reached its token budget (`what_broke_it_off`).
        //
        // As an `error` frame, not as assistant text. Writing the reason into
        // the message body made the model appear to have SAID
        // `[inference failed: …]`: a client cannot tell that from a real reply,
        // it lands in the conversation history as an assistant turn, and the
        // `stop_reason: "error"` that accompanied it is not a value the API
        // defines. The stream ends here — `error` is terminal, so no epilogue.
        if let Some(reason) = crate::api::openai::what_broke_it_off(finished, &failure) {
            if let TextBlock::Open = text_block {
                let _ = crate::api::sse_send_live(
                    &sse_tx,
                    AnthropicSseEvent::ContentBlockStop { index: 0 },
                )
                .await;
            }
            let _ = crate::api::sse_send_live(
                &sse_tx,
                AnthropicSseEvent::Error {
                    error_type: reason.error_type,
                    message: reason.message,
                    status: reason.status,
                },
            )
            .await;
            stream_trace.mark_finished(
                crate::inference::trace::Outcome::Error("SplitStreamError".into()),
                0,
                total_output_tokens,
            );
            state.shared_state.publish_request_trace(&stream_trace);
            return;
        }

        // Publish before the terminal frames: a client that has already walked
        // away must not cost us the record of work the node actually did.
        //
        // Reaching here means the stream produced tokens and ended on a real
        // stop reason — the failure case returned above, after its `error`
        // frame. There is no longer an "error" stop_reason to test for.
        //
        // The counts come from the producer's usage slot, populated before the
        // token channel closed (the loop above drains to that close). The
        // trace used to be handed a literal 0 for the prompt while the
        // response below read the slot — two answers for one number.
        let (p_tok, c_tok) = usage
            .lock()
            .ok()
            .and_then(|u| *u)
            .unwrap_or((Default::default(), total_output_tokens));
        stream_trace.mark_finished(crate::inference::trace::Outcome::Ok, p_tok.tokens, c_tok);
        state.shared_state.publish_request_trace(&stream_trace);

        // The split stream publishes (prompt, completion) once generation
        // finishes, which is exactly now. It used to be dropped on the floor,
        // so a streaming client saw input_tokens = 0 for a prompt the
        // non-streaming sibling reported correctly.
        let prompt = usage.lock().ok().and_then(|u| u.map(|(p, _)| p));

        send_sse_epilogue_with_stop(
            &sse_tx,
            stop_reason,
            matched_stop_sequence,
            total_output_tokens,
            text_block,
            prompt,
            Some(stream_trace.snapshot().route_summary()),
        )
        .await;
    });

    Ok(build_anthropic_sse_response(sse_rx, progress_handle).await)
}

/// What the router's final result contributes to a streamed reply's epilogue:
/// the authoritative completion count, the stop sequence it matched, and the
/// prompt count.
///
/// Extracted so the third of those can be tested. It was hardcoded `None`
/// under a comment claiming this arm "returns before awaiting" the result —
/// which had stopped being true when the await moved above it, and nothing
/// re-read the comment against the code. The completion count beside it comes
/// from the same `result`, which is what makes the claim checkable at a
/// glance once the three are read in one place.
fn stream_usage_from_result(
    result: &Result<
        Result<crate::inference::router::InferenceOutput, crate::error::SwarmError>,
        tokio::sync::oneshot::error::RecvError,
    >,
    streamed_token_count: u32,
) -> (
    u32,
    Option<String>,
    Option<crate::inference::router::PromptCounts>,
) {
    match result {
        Ok(Ok(output)) => (
            output.completion_tokens,
            output.matched_stop_sequence.clone(),
            Some(output.prompt_counts()),
        ),
        // No result to read: the streamed count is all we have, and a prompt
        // count we do not know stays unknown rather than becoming a zero.
        _ => (streamed_token_count, None, None),
    }
}

/// Translate an Anthropic Messages API request to OpenAI chat completions
/// format and proxy it to a non-Anthropic cloud provider. Tools, tool_use,
/// tool_result, images, and system messages survive the round-trip; the
/// upstream's `tool_calls` come back as `tool_use` content blocks (and
/// `stop_reason: "tool_use"`) so multi-turn function-calling flows work.
/// `route` names the provider and what it calls the model
/// (`providers::cloud_route`).
pub(super) async fn anthropic_to_openai_proxy(
    req: &MessagesRequest,
    route: &providers::CloudRoute,
) -> Result<axum::response::Response, ApiError> {
    let upstream_model = route.model.as_str();
    let providers::ProviderInfo {
        base_url, api_key, ..
    } = &route.provider;
    if let Some(ref tools) = req.tools {
        for tool in tools {
            let kind = tool.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if is_anthropic_server_tool(kind) {
                return Err(ApiError(crate::error::SwarmError::Validation(format!(
                    "Tool type `{kind}` is an Anthropic-hosted server tool and cannot be \
                     translated to OpenAI function-calling. Route this request to an \
                     Anthropic-compatible provider, or remove the server tool."
                ))));
            }
        }
    }

    let body = route.chat_body(build_openai_request_body(req, upstream_model)?);

    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let client = providers::get_provider_client();

    let resp = client
        .post(&url)
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            ApiError(crate::error::SwarmError::Network(format!(
                "Cloud provider proxy failed: {e}"
            )))
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(crate::api::providers::extract_provider_error(
            &body,
            status,
            "anthropic-proxy",
            crate::api::providers::ANTHROPIC_ERROR_KEYS,
        ));
    }

    if req.stream {
        let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<AnthropicSseEvent>(64);
        // Same as the non-streaming arm below: name the model that served the
        // request, not the caller's routing syntax.
        let model_clone = upstream_model.to_string();

        tokio::spawn(async move {
            stream_openai_to_anthropic(resp, sse_tx, model_clone).await;
        });

        // Cloud proxy: the wait is the upstream provider's, not ours, and there
        // is no local trace to report on. Keep-alive only.
        return Ok(build_anthropic_sse_response(sse_rx, None).await);
    }

    // Non-streaming: read full JSON response.
    let openai_resp: Value = resp.json().await.map_err(|e| {
        ApiError(crate::error::SwarmError::ProviderError {
            status: 502,
            body: format!("Cloud provider returned malformed JSON: {e}"),
        })
    })?;

    // Report the model that actually served the request, not the routing
    // syntax the caller typed. Echoing `deepseek:deepseek-v4-flash` back would
    // name a model no provider has, and disagrees with the OpenAI-compatible
    // endpoint, which reports the bare name for the same request.
    let response = openai_response_to_anthropic(&openai_resp, upstream_model);
    Ok(Json(response).into_response())
}

/// Build the OpenAI Chat Completions request body from an Anthropic
/// Messages request, preserving tool_use / tool_result / image blocks
/// and translating tool definitions + tool_choice.
fn build_openai_request_body(
    req: &MessagesRequest,
    upstream_model: &str,
) -> Result<Value, ApiError> {
    let messages = anthropic_messages_to_openai(req)?;
    let mut body = json!({
        "model": upstream_model,
        "messages": messages,
        "max_tokens": req.max_tokens,
        "stream": req.stream,
    });
    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(tp) = req.top_p {
        body["top_p"] = json!(tp);
    }
    if let Some(ref stops) = req.stop_sequences {
        body["stop"] = json!(stops);
    }
    if let Some(ref tools) = req.tools {
        let openai_tools = anthropic_tools_to_openai(tools)?;
        if !openai_tools.is_empty() {
            body["tools"] = Value::Array(openai_tools);
        }
    }
    if let Some(ref tc) = req.tool_choice {
        if let Some(translated) = anthropic_tool_choice_to_openai(tc) {
            body["tool_choice"] = translated;
        }
    }
    Ok(body)
}

/// Walk the Anthropic messages array and emit OpenAI-shaped messages.
/// `system` is hoisted to a leading `system` role message; assistant
/// `tool_use` blocks become `tool_calls` on the assistant message; user
/// `tool_result` blocks each become their own `role: "tool"` message
/// (OpenAI requires one tool message per tool_call_id).
fn anthropic_messages_to_openai(req: &MessagesRequest) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::new();

    if let Some(ref system) = req.system {
        let text = system.to_plain_text();
        if !text.is_empty() {
            out.push(json!({"role": "system", "content": text}));
        }
    }

    for msg in &req.messages {
        let role = msg.role.as_str();
        match &msg.content {
            AnthropicContent::Text(s) => {
                out.push(json!({"role": role, "content": s}));
            }
            AnthropicContent::Blocks(blocks) => {
                if blocks.iter().any(|b| matches!(b, ContentBlock::Unknown)) {
                    return Err(ApiError(super::convert::block_only_anthropic_reads()));
                }
                out.extend(translate_block_message(role, blocks));
            }
        }
    }

    Ok(out)
}

/// Translate a single Anthropic message (role + content blocks) into one
/// or more OpenAI-shaped messages. A user message containing N
/// `tool_result` blocks expands to N `tool` messages plus optionally a
/// trailing `user` message for any text/image blocks.
fn translate_block_message(role: &str, blocks: &[ContentBlock]) -> Vec<Value> {
    if role == "assistant" {
        let mut text_buf = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        for block in blocks {
            match block {
                ContentBlock::Text { text } => text_buf.push_str(text),
                ContentBlock::ToolUse { id, name, input } => {
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": serde_json::to_string(input)
                                .unwrap_or_else(|_| "{}".into()),
                        }
                    }));
                }
                // Thinking, redacted thinking, server-tool variants, and
                // citation blocks have no OpenAI assistant-side equivalent.
                _ => {}
            }
        }
        let mut msg = serde_json::Map::new();
        msg.insert("role".into(), Value::String("assistant".into()));
        if !tool_calls.is_empty() {
            // OpenAI accepts `content: null` when tool_calls are present.
            // Emit text content alongside tool_calls only if non-empty.
            if text_buf.is_empty() {
                msg.insert("content".into(), Value::Null);
            } else {
                msg.insert("content".into(), Value::String(text_buf));
            }
            msg.insert("tool_calls".into(), Value::Array(tool_calls));
        } else {
            msg.insert("content".into(), Value::String(text_buf));
        }
        return vec![Value::Object(msg)];
    }

    // User role (or fallback for unknown roles): split tool_result blocks
    // out as their own role:"tool" messages.
    let mut out = Vec::new();
    let mut user_parts: Vec<Value> = Vec::new();
    let mut user_has_image = false;

    let flush_user = |out: &mut Vec<Value>, parts: Vec<Value>, has_image: bool| {
        if parts.is_empty() {
            return;
        }
        if !has_image {
            // Collapse text-only parts into a single string content.
            let combined = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            out.push(json!({"role": "user", "content": combined}));
        } else {
            out.push(json!({"role": "user", "content": parts}));
        }
    };

    for block in blocks {
        match block {
            ContentBlock::Text { text } => {
                user_parts.push(json!({"type": "text", "text": text}));
            }
            ContentBlock::Image { source } => {
                if let Some(url) = anthropic_image_source_to_url(source) {
                    user_has_image = true;
                    user_parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
            } => {
                // Flush any pending user content first so message ordering
                // matches Anthropic's intent.
                let parts = std::mem::take(&mut user_parts);
                let has_image = std::mem::replace(&mut user_has_image, false);
                flush_user(&mut out, parts, has_image);

                let content_str = tool_result_to_openai_string(content.as_ref());
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": content_str,
                }));
            }
            ContentBlock::ToolUse { name, input, .. } => {
                // Anthropic spec only allows tool_use on assistant role,
                // but be lenient for echoed conversation histories that
                // misroute the block — render as text so OpenAI sees it.
                user_parts.push(json!({
                    "type": "text",
                    "text": format!("[Tool call: {name}({input})]"),
                }));
            }
            ContentBlock::Thinking { thinking } => {
                user_parts.push(json!({
                    "type": "text",
                    "text": format!("<thinking>{thinking}</thinking>"),
                }));
            }
            // Server-tool result/use blocks and citation blocks: no
            // OpenAI equivalent; drop. The proxy never receives these on
            // the user side under normal Claude Code traffic.
            _ => {}
        }
    }

    flush_user(&mut out, user_parts, user_has_image);
    out
}

/// Map an Anthropic image `source` object to an OpenAI `image_url.url`
/// string. Returns `None` for unsupported source shapes.
fn anthropic_image_source_to_url(source: &Value) -> Option<String> {
    let kind = source.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match kind {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(|v| v.as_str())
                .unwrap_or("image/png");
            let data = source.get("data").and_then(|v| v.as_str()).unwrap_or("");
            Some(format!("data:{media_type};base64,{data}"))
        }
        "url" => source.get("url").and_then(|v| v.as_str()).map(String::from),
        _ => None,
    }
}

/// Anthropic tool_result `content` is either a string or an array of
/// content blocks (text/image). OpenAI tool messages take a string;
/// flatten by extracting text and stubbing images.
fn tool_result_to_openai_string(content: Option<&Value>) -> String {
    match content {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| {
                let kind = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "text" => item.get("text").and_then(|v| v.as_str()).map(String::from),
                    "image" => Some("[image]".into()),
                    _ => None,
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
    }
}

/// Translate Anthropic tool definitions (`{name, description?, input_schema}`)
/// to OpenAI tool definitions (`{type: "function", function: {...}}`).
fn anthropic_tools_to_openai(tools: &[Value]) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.is_empty() {
            return Err(ApiError(crate::error::SwarmError::Validation(
                "Tool definition missing required `name` field".into(),
            )));
        }
        let mut function = serde_json::Map::new();
        function.insert("name".into(), Value::String(name.into()));
        if let Some(d) = tool.get("description").and_then(|v| v.as_str()) {
            function.insert("description".into(), Value::String(d.into()));
        }
        let schema = tool
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        function.insert("parameters".into(), schema);
        out.push(json!({"type": "function", "function": Value::Object(function)}));
    }
    Ok(out)
}

/// Map Anthropic tool_choice (`{type: "auto" | "any" | "none" | "tool", name?}`)
/// to OpenAI tool_choice (string mode or `{type: "function", function: {name}}`).
/// Anthropic's `any` (force a tool, any tool) maps to OpenAI's `required`.
fn anthropic_tool_choice_to_openai(tc: &Value) -> Option<Value> {
    let kind = tc.get("type").and_then(|v| v.as_str())?;
    match kind {
        "auto" => Some(json!("auto")),
        "any" => Some(json!("required")),
        "none" => Some(json!("none")),
        "tool" => {
            let name = tc.get("name").and_then(|v| v.as_str())?;
            Some(json!({"type": "function", "function": {"name": name}}))
        }
        _ => None,
    }
}

/// Translate an OpenAI Chat Completions response (non-streaming) into
/// an Anthropic MessagesResponse. `tool_calls` become `tool_use` content
/// blocks; `finish_reason: "tool_calls"` maps to `stop_reason: "tool_use"`.
fn openai_response_to_anthropic(openai_resp: &Value, model: &str) -> MessagesResponse {
    let choice = openai_resp["choices"]
        .as_array()
        .and_then(|c| c.first())
        .unwrap_or(&Value::Null);
    let message = &choice["message"];
    let finish = choice["finish_reason"].as_str().unwrap_or("stop");

    let mut content_blocks: Vec<ResponseContentBlock> = Vec::new();
    if let Some(text) = message.get("content").and_then(|v| v.as_str()) {
        if !text.is_empty() {
            content_blocks.push(ResponseContentBlock::Text { text: text.into() });
        }
    }
    if let Some(tool_calls) = message.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tool_calls {
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let function = tc.get("function").cloned().unwrap_or(Value::Null);
            let name = function
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args_str = function
                .get("arguments")
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let input: Value = serde_json::from_str(args_str)
                .unwrap_or_else(|_| json!({"_raw_arguments": args_str}));
            content_blocks.push(ResponseContentBlock::ToolUse { id, name, input });
        }
    }
    if content_blocks.is_empty() {
        // Anthropic always returns at least one block; emit empty text.
        content_blocks.push(ResponseContentBlock::Text {
            text: String::new(),
        });
    }

    let stop_reason = match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        "stop" => "end_turn",
        other => map_finish_reason(other),
    };

    let input_tokens = openai_resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
    let output_tokens = openai_resp["usage"]["completion_tokens"]
        .as_u64()
        .unwrap_or(0) as u32;

    MessagesResponse {
        id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
        response_type: "message",
        role: "assistant",
        content: content_blocks,
        model: model.to_string(),
        stop_reason: Some(stop_reason.into()),
        stop_sequence: None,
        usage: AnthropicUsage {
            input_tokens,
            output_tokens,
            ..Default::default()
        },
        // An OpenAI-compatible provider's reply: no swarm route.
        swarmllm: None,
    }
}

/// Stream an OpenAI Chat Completions SSE response, translating each
/// chunk into Anthropic SSE events. Tracks tool_calls by upstream index
/// and opens an Anthropic content block (`tool_use`) per call.
async fn stream_openai_to_anthropic(
    mut resp: reqwest::Response,
    sse_tx: tokio::sync::mpsc::Sender<AnthropicSseEvent>,
    model: String,
) {
    use std::collections::HashMap;

    let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    let _ = sse_tx
        .send(AnthropicSseEvent::MessageStart { id: msg_id, model })
        .await;

    let mut buffer = String::new();
    let mut output_tokens: u32 = 0;
    let mut text_block_open = false;
    // OpenAI tool_call upstream-index → (anthropic content block index)
    let mut tool_blocks: HashMap<u64, u32> = HashMap::new();
    // anthropic content block indices currently open and in need of stop
    let mut open_block_indices: Vec<u32> = Vec::new();
    // Allocator for anthropic content block indices. Index 0 is reserved
    // for the text block; tool blocks start at 1.
    let mut next_block_idx: u32 = 1;
    let mut finish_reason: Option<String> = None;

    'outer: while let Ok(Some(chunk)) = resp.chunk().await {
        buffer.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(line_end) = buffer.find('\n') {
            let line = buffer[..line_end].trim().to_string();
            buffer = buffer[line_end + 1..].to_string();

            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                break 'outer;
            }
            let Ok(event) = serde_json::from_str::<Value>(data) else {
                continue;
            };

            let choice = &event["choices"][0];
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                if !fr.is_empty() {
                    finish_reason = Some(fr.to_string());
                }
            }

            let delta = &choice["delta"];

            // Text content delta.
            if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                if !text.is_empty() {
                    if !text_block_open {
                        if sse_tx
                            .send(AnthropicSseEvent::ContentBlockStart { index: 0 })
                            .await
                            .is_err()
                        {
                            return;
                        }
                        text_block_open = true;
                        open_block_indices.push(0);
                    }
                    output_tokens += 1;
                    if sse_tx
                        .send(AnthropicSseEvent::ContentBlockDelta {
                            index: 0,
                            text: text.to_string(),
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }

            // Tool-call deltas.
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let upstream_idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                    let function = tc.get("function").cloned().unwrap_or(Value::Null);
                    let block_idx = match tool_blocks.entry(upstream_idx) {
                        std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            // First chunk for this tool call: must carry id
                            // + function.name. Open a new Anthropic block.
                            let id = tc
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let name = function
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            e.insert(idx);
                            open_block_indices.push(idx);
                            if sse_tx
                                .send(AnthropicSseEvent::ContentBlockStartToolUse {
                                    index: idx,
                                    id,
                                    name,
                                })
                                .await
                                .is_err()
                            {
                                return;
                            }
                            idx
                        }
                    };
                    if let Some(args) = function.get("arguments").and_then(|v| v.as_str()) {
                        if !args.is_empty()
                            && sse_tx
                                .send(AnthropicSseEvent::ContentBlockInputJsonDelta {
                                    index: block_idx,
                                    partial_json: args.to_string(),
                                })
                                .await
                                .is_err()
                        {
                            return;
                        }
                    }
                }
            }
        }
    }

    // Close every open content block in order.
    for idx in open_block_indices {
        let _ = sse_tx
            .send(AnthropicSseEvent::ContentBlockStop { index: idx })
            .await;
    }

    let stop_reason = match finish_reason.as_deref() {
        Some("tool_calls") => "tool_use",
        Some("length") => "max_tokens",
        Some("stop") | None => "end_turn",
        Some(other) => map_finish_reason(other),
    };
    // An OpenAI-compatible provider's stream: a cloud reply, no swarm route.
    send_sse_epilogue(&sse_tx, stop_reason.into(), output_tokens, None, None).await;
}

#[cfg(test)]
mod tests {
    use super::super::types::{AnthropicMessage, SystemContent};
    use super::*;

    /// **A streamed reply whose worker fails part-way ends in an `error` event**,
    /// not in `max_tokens`, which a client reads as its own budget and continues.
    #[tokio::test]
    async fn a_streamed_reply_cut_off_by_a_failure_ends_in_an_error() {
        let app = crate::api::route_test_support::test_app();
        let model = crate::types::ModelId("m".into());
        app.state.shared_state.split_models.insert(
            (model.clone(), 0, 22),
            crate::inference::split::SplitModelEntry {
                last_used: std::sync::atomic::AtomicU64::new(0),
                estimated_vram_mb: 0,
                is_complete: true,
                eos_tokens: vec![],
                eos_token_str: String::new(),
                bos_token: String::new(),
                cached_chat_template: None,
                vocab: Default::default(),
                layer_start: 0,
                layer_end: 22,
            },
        );
        let pool = &app.state.shared_state.model_process_pool;
        *pool.test_stream_next_generate.lock().unwrap() = Some(vec!["Half of ".into()]);
        *pool.test_refuse_next_generate.lock().unwrap() = Some(
            crate::error::SwarmError::ServiceUnavailable("the worker stopped".into()),
        );
        let hi = serde_json::json!({"role": "user", "content": "hi"});
        let response = anthropic_split_stream(
            &app.state,
            vec![serde_json::from_value(hi).unwrap()],
            SamplingParams::default(),
            "msg-cut-off".into(),
            model.0,
            Default::default(),
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        )
        .await
        .unwrap_or_else(|_| panic!("answered as a stream"));
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let sent = String::from_utf8(body.to_vec()).unwrap();
        assert!(sent.contains("Half of"), "{sent}");
        assert!(sent.contains("event: error"), "{sent}");
        assert!(
            !sent.contains("message_stop"),
            "it ended as finished: {sent}"
        );
    }

    /// A reply cut short by a failure must not be reported to an Anthropic
    /// client as the model choosing to stop.
    ///
    /// `end_turn` is one of only two values Anthropic defines as "the turn
    /// completed naturally", and it is this function's catch-all — so an
    /// internal finish reason that means "interrupted" would land on it by
    /// default. That is gotcha #433's defect on this surface: a failure
    /// reported as a finished answer, with nothing for the caller to branch on.
    ///
    /// `max_tokens` is the translation because Anthropic's vocabulary has no
    /// member for an interrupted turn and an undefined `stop_reason` was
    /// removed from here once already (gotcha #300). It is the only defined
    /// value meaning "incomplete, cut off", which is the fact the client acts
    /// on.
    #[test]
    fn an_interrupted_reply_is_not_reported_as_the_model_choosing_to_stop() {
        use super::super::convert::{map_finish_reason, map_finish_reason_with_match};
        use crate::inference::FINISH_REASON_INTERRUPTED;

        assert_eq!(map_finish_reason(FINISH_REASON_INTERRUPTED), "max_tokens");

        // And through the sibling every response path actually calls, with and
        // without a matched stop string — neither may reach `end_turn`.
        for matched in [None, Some("###")] {
            assert_eq!(
                map_finish_reason_with_match(FINISH_REASON_INTERRUPTED, matched),
                "max_tokens",
                "an interrupted reply reported as a natural end (matched={matched:?})"
            );
        }

        // The control: the catch-all is still the catch-all for anything else,
        // and the two real finish reasons are untouched.
        assert_eq!(map_finish_reason("stop"), "end_turn");
        assert_eq!(map_finish_reason("length"), "max_tokens");
        assert_eq!(map_finish_reason("something-new"), "end_turn");
        assert_eq!(
            map_finish_reason_with_match("stop", Some("###")),
            "stop_sequence"
        );
    }

    /// **A call outside the request's `tool_choice` is refused, never a
    /// `tool_use` block** (#595 R1): the forced tool was `calculator`.
    #[test]
    fn a_call_outside_the_tool_choice_is_refused_not_a_tool_use_block() {
        let tools = crate::api::tool_parse::RequestTools::from_definitions(
            Some(&[serde_json::json!({"type": "function", "function": {"name": "calculator"}})]),
            None,
            true,
        );
        let mut output = output_with(10, 20);
        output.content = r#"{"name": "get_weather", "parameters": {"city": "Trento"}}"#.into();
        let err = build_messages_response("msg".into(), "m".into(), output, &tools)
            .expect_err("a call to get_weather is refused");
        assert!(err.to_string().contains("`get_weather`"), "{err}");
    }

    /// Cut short by `max_tokens` inside a call, the reply is no `tool_use`
    /// block and no text of half a call (field report 2026-12-12).
    #[test]
    fn a_call_the_budget_cut_short_is_no_tool_use_and_no_text() {
        let tools = crate::api::tool_parse::RequestTools::from_definitions(
            Some(&[serde_json::json!({"type": "function", "function": {"name": "f"}})]),
            None,
            true,
        );
        let mut output = output_with(10, 8);
        output.content = "Checking. {\"tool_calls\": [{\"name\"".into();
        output.finish_reason = "length".into();
        let body = serde_json::to_value(
            build_messages_response("msg".into(), "m".into(), output, &tools).unwrap(),
        )
        .unwrap();
        assert_eq!(body["stop_reason"], "max_tokens");
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["content"][0]["text"], "Checking.", "{body}");
        assert_eq!(body["content"].as_array().unwrap().len(), 1, "{body}");
    }

    fn output_with(
        prompt_tokens: u32,
        completion_tokens: u32,
    ) -> crate::inference::router::InferenceOutput {
        crate::inference::router::InferenceOutput {
            request_id: uuid::Uuid::nil(),
            content: "hi".into(),
            reasoning: None,
            prompt_tokens,
            cached_prompt_tokens: Some(40),
            completion_tokens,
            finish_reason: "stop".into(),
            session_id: None,
            token_logprobs: Vec::new(),
            matched_stop_sequence: None,
            trace: None,
        }
    }

    /// Qwen's XML call becomes a `tool_use` block whose input is typed by the
    /// tool's schema (#395): the surface hands the parser the definitions,
    /// not a flag, so an integer argument arrives as a number.
    #[test]
    fn a_qwen_xml_call_is_a_tool_use_block_typed_by_its_schema() {
        let tools = crate::api::tool_parse::RequestTools::from_definitions(
            Some(&[serde_json::json!({"type": "function", "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"}, "days": {"type": "integer"}
                }}
            }})]),
            None,
            false,
        );
        let mut output = output_with(10, 20);
        output.content = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>".into();
        let body = serde_json::to_value(
            build_messages_response("msg".into(), "m".into(), output, &tools).unwrap(),
        )
        .unwrap();
        let block = body["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("a tool_use block");
        assert_eq!(block["name"], "get_weather");
        assert_eq!(
            block["input"],
            serde_json::json!({"city": "Paris", "days": 3})
        );
        assert_eq!(body["stop_reason"], "tool_use");
    }

    /// A streamed reply reports the same prompt count its non-streaming
    /// sibling does.
    ///
    /// This arm hardcoded `None`, so every reply the router served — every
    /// reply on a node whose model is peer-served, and on any processor-only
    /// node with peers — streamed with no prompt usage at all, while the same
    /// request without `stream` reported it correctly. Found because the
    /// Compare tab started streaming and its "In:" figure disappeared
    /// (report #026).
    #[test]
    fn a_streamed_reply_reports_the_prompt_count_the_router_measured() {
        let result = Ok(Ok(output_with(41, 16)));
        let (out, _matched, prompt) = stream_usage_from_result(&result, 99);
        assert_eq!(
            prompt,
            Some(crate::inference::router::PromptCounts::new(41, Some(40))),
            "the router's prompt count must reach the epilogue"
        );
        assert_eq!(
            out, 16,
            "the completion count still comes from the result, not the streamed tally"
        );
    }

    /// And an unknown count stays unknown. The Anthropic encoder omits
    /// `input_tokens` rather than sending a zero precisely so a client summing
    /// usage is never handed a confident wrong figure; substituting 0 here
    /// would defeat that one layer down.
    #[tokio::test]
    async fn a_prompt_count_that_was_never_measured_is_not_reported_as_zero() {
        // The real shape: a sender dropped before it answered.
        let (tx, rx) = tokio::sync::oneshot::channel::<
            Result<crate::inference::router::InferenceOutput, crate::error::SwarmError>,
        >();
        drop(tx);
        let result = rx.await;
        let (out, matched, prompt) = stream_usage_from_result(&result, 7);
        assert_eq!(prompt, None);
        assert_eq!(matched, None);
        assert_eq!(out, 7, "with no result, the streamed tally is all there is");
    }

    fn base_req() -> MessagesRequest {
        MessagesRequest {
            model: "deepseek-chat".into(),
            max_tokens: 100,
            messages: Vec::new(),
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
        }
    }

    #[test]
    fn system_prompt_becomes_leading_system_message() {
        let mut req = base_req();
        req.system = Some(SystemContent::Text("Be terse.".into()));
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Text("hi".into()),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[0]["content"], "Be terse.");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "hi");
    }

    /// A 200 for a question whose content was thrown away is worse than a 400.
    #[test]
    fn a_block_the_provider_cannot_be_sent_is_refused_not_dropped() {
        for role in ["user", "assistant"] {
            let mut req = base_req();
            req.messages = vec![AnthropicMessage {
                role: role.into(),
                content: AnthropicContent::Blocks(vec![ContentBlock::Unknown]),
            }];
            assert!(
                build_openai_request_body(&req, &req.model).is_err(),
                "{role}"
            );
        }
    }

    #[test]
    fn assistant_tool_use_block_becomes_tool_calls() {
        let mut req = base_req();
        req.messages = vec![
            AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("call foo".into()),
            },
            AnthropicMessage {
                role: "assistant".into(),
                content: AnthropicContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "Sure, calling.".into(),
                    },
                    ContentBlock::ToolUse {
                        id: "tu_1".into(),
                        name: "lookup".into(),
                        input: json!({"q": "rust"}),
                    },
                ]),
            },
        ];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], "Sure, calling.");
        let tcs = messages[1]["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["id"], "tu_1");
        assert_eq!(tcs[0]["type"], "function");
        assert_eq!(tcs[0]["function"]["name"], "lookup");
        // arguments must be a JSON-encoded string, not an object.
        let args_str = tcs[0]["function"]["arguments"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(args_str).unwrap();
        assert_eq!(parsed["q"], "rust");
    }

    #[test]
    fn assistant_tool_use_only_has_null_content() {
        let mut req = base_req();
        req.messages = vec![AnthropicMessage {
            role: "assistant".into(),
            content: AnthropicContent::Blocks(vec![ContentBlock::ToolUse {
                id: "tu_1".into(),
                name: "lookup".into(),
                input: json!({}),
            }]),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], Value::Null);
        assert_eq!(messages[0]["tool_calls"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn user_tool_result_block_becomes_role_tool_message() {
        let mut req = base_req();
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Blocks(vec![
                ContentBlock::ToolResult {
                    tool_use_id: "tu_1".into(),
                    content: Some(json!("result-text")),
                },
                ContentBlock::Text {
                    text: "now answer".into(),
                },
            ]),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "tool");
        assert_eq!(messages[0]["tool_call_id"], "tu_1");
        assert_eq!(messages[0]["content"], "result-text");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "now answer");
    }

    #[test]
    fn tool_result_block_array_content_flattens_to_string() {
        let mut req = base_req();
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Blocks(vec![ContentBlock::ToolResult {
                tool_use_id: "tu_2".into(),
                content: Some(json!([
                    {"type": "text", "text": "line1"},
                    {"type": "text", "text": "line2"},
                ])),
            }]),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], "line1\nline2");
    }

    #[test]
    fn user_image_block_becomes_image_url_content_part() {
        let mut req = base_req();
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Blocks(vec![
                ContentBlock::Text {
                    text: "what is this?".into(),
                },
                ContentBlock::Image {
                    source: json!({
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "iVBORw==",
                    }),
                },
            ]),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/jpeg;base64,iVBORw=="
        );
    }

    #[test]
    fn tools_translate_to_openai_function_shape() {
        let mut req = base_req();
        req.tools = Some(vec![json!({
            "name": "lookup",
            "description": "Find a thing",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
        })]);
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Text("hi".into()),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "lookup");
        assert_eq!(tools[0]["function"]["description"], "Find a thing");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn tool_choice_any_maps_to_required() {
        let mut req = base_req();
        req.tool_choice = Some(json!({"type": "any"}));
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Text("hi".into()),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        assert_eq!(body["tool_choice"], "required");
    }

    #[test]
    fn tool_choice_named_tool_maps_to_function_object() {
        let mut req = base_req();
        req.tool_choice = Some(json!({"type": "tool", "name": "lookup"}));
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Text("hi".into()),
        }];
        let body = build_openai_request_body(&req, &req.model)
            .unwrap_or_else(|_| panic!("translation failed"));
        assert_eq!(body["tool_choice"]["type"], "function");
        assert_eq!(body["tool_choice"]["function"]["name"], "lookup");
    }

    #[test]
    fn server_tool_in_tools_is_rejected_via_proxy_check() {
        // The handler-level guard runs in `anthropic_to_openai_proxy` before
        // build_openai_request_body. Verify the detection function is the
        // canonical check.
        assert!(is_anthropic_server_tool("web_search_20250305"));
    }

    #[test]
    fn openai_response_with_tool_calls_becomes_tool_use_blocks() {
        let upstream = json!({
            "choices": [{
                "message": {
                    "content": "Looking that up.",
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": "{\"q\":\"hello\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20}
        });
        let resp = openai_response_to_anthropic(&upstream, "deepseek-chat");
        assert_eq!(resp.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(resp.content.len(), 2);
        match &resp.content[0] {
            ResponseContentBlock::Text { text } => assert_eq!(text, "Looking that up."),
            _ => panic!("expected text block first"),
        }
        match &resp.content[1] {
            ResponseContentBlock::ToolUse { id, name, input } => {
                assert_eq!(id, "call_abc");
                assert_eq!(name, "lookup");
                assert_eq!(input["q"], "hello");
            }
            _ => panic!("expected tool_use block"),
        }
        assert_eq!(resp.usage.input_tokens, 10);
        assert_eq!(resp.usage.output_tokens, 20);
    }

    #[test]
    fn openai_response_text_only_maps_finish_stop_to_end_turn() {
        let upstream = json!({
            "choices": [{
                "message": {"content": "hello"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}
        });
        let resp = openai_response_to_anthropic(&upstream, "deepseek-chat");
        assert_eq!(resp.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(resp.content.len(), 1);
    }

    #[test]
    fn openai_response_finish_length_maps_to_max_tokens() {
        let upstream = json!({
            "choices": [{
                "message": {"content": "partial"},
                "finish_reason": "length"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 100}
        });
        let resp = openai_response_to_anthropic(&upstream, "deepseek-chat");
        assert_eq!(resp.stop_reason.as_deref(), Some("max_tokens"));
    }

    #[test]
    fn empty_response_still_emits_one_block() {
        // Anthropic clients expect content to be non-empty.
        let upstream = json!({
            "choices": [{"message": {}, "finish_reason": "stop"}],
            "usage": {}
        });
        let resp = openai_response_to_anthropic(&upstream, "deepseek-chat");
        assert_eq!(resp.content.len(), 1);
        match &resp.content[0] {
            ResponseContentBlock::Text { text } => assert!(text.is_empty()),
            _ => panic!("expected empty text block"),
        }
    }

    #[test]
    fn detects_anthropic_server_tools() {
        // Exact known types.
        assert!(is_anthropic_server_tool("web_search_20250305"));
        assert!(is_anthropic_server_tool("code_execution_20250522"));
        assert!(is_anthropic_server_tool("bash_20250124"));
        assert!(is_anthropic_server_tool("text_editor_20250124"));
        assert!(is_anthropic_server_tool("computer_20250124"));

        // Future-dated variants via prefix match.
        assert!(is_anthropic_server_tool("web_search_99991231"));
        assert!(is_anthropic_server_tool("tool_search_20260101"));

        // Caller-defined function tools must NOT trip the filter — these
        // are legitimately translatable to OpenAI function-calling.
        assert!(!is_anthropic_server_tool("function"));
        assert!(!is_anthropic_server_tool("custom"));
        assert!(!is_anthropic_server_tool(""));
        assert!(!is_anthropic_server_tool("my_tool"));
    }

    /// The `provider:` prefix selects the provider locally; upstream has never
    /// heard of it. v0.3.27 stripped it on the OpenAI-compatible proxy but not
    /// on this surface, so `/v1/messages` with `deepseek:deepseek-v4-flash`
    /// was rejected by DeepSeek as an unknown model (live-confirmed
    /// 2026-07-26). The body must carry the bare name.
    #[test]
    fn translated_body_carries_the_bare_model_name() {
        let mut req = base_req();
        req.model = "deepseek:deepseek-v4-flash".into();
        req.messages = vec![AnthropicMessage {
            role: "user".into(),
            content: AnthropicContent::Text("hi".into()),
        }];
        let route = |name: &str, model: &str| providers::CloudRoute {
            provider: providers::ProviderInfo {
                name: name.into(),
                base_url: String::new(),
                api_key: String::new(),
                is_anthropic: false,
                is_subprocess: false,
            },
            model: model.into(),
        };
        let sent = |route: providers::CloudRoute| {
            let body = build_openai_request_body(&req, &route.model)
                .unwrap_or_else(|_| panic!("translation failed"));
            route.chat_body(body)
        };
        let body = sent(route("deepseek", "deepseek-v4-flash"));
        assert_eq!(body["model"], "deepseek-v4-flash");
        assert_eq!(body["max_tokens"], 100);
        // And OpenAI's own models are given the budget under the field they
        // take (#665).
        let body = sent(route("openai", "gpt-5"));
        assert_eq!(body["max_completion_tokens"], 100);
        assert!(body.get("max_tokens").is_none());
    }
}

#[cfg(test)]
mod route_in_body_tests {
    use super::*;
    use crate::api::route_test_support::{fake_router, sse_payloads, test_app, two_computer_trace};

    /// **A streamed Anthropic reply names the computers that served it** on
    /// `message_delta`, the event that closes it (#251 (3)) — the stream has
    /// no `x-swarm-*` headers. Driven through the real router-stream handler.
    #[tokio::test]
    async fn a_streamed_anthropic_reply_names_its_route_on_message_delta() {
        let app = test_app();
        let response = anthropic_stream(
            &app.state,
            fake_router("hello"),
            Vec::new(),
            crate::api::build_sampling_params(0.7, 1.0, 0, Some(8), Vec::new(), 0.0, 0.0, false, 0),
            "msg_test".into(),
            "m".into(),
            Default::default(),
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        )
        .await
        .unwrap_or_else(|e| panic!("{}", e.0));
        let events: Vec<serde_json::Value> = sse_payloads(response)
            .await
            .into_iter()
            .filter_map(|p| serde_json::from_str(&p).ok())
            .collect();
        let delta = events
            .iter()
            .find(|e| e["type"] == "message_delta")
            .unwrap_or_else(|| panic!("the reply closes: {events:?}"));
        let route = &delta["swarmllm"]["route"];
        assert_eq!(route["route"], "distributed", "{delta}");
        assert_eq!(route["segments"], 2);
        assert_eq!(route["peers"], 1);
        assert_eq!(
            events
                .iter()
                .filter(|e| e.get("swarmllm").is_some())
                .count(),
            1,
            "only message_delta carries it: {events:?}"
        );
    }

    /// The Anthropic stream of
    /// `a_stream_whose_reader_left_is_cancelled_however_it_left` (#724).
    #[tokio::test(start_paused = true)]
    async fn an_anthropic_stream_whose_reader_left_is_cancelled_however_it_left() {
        for stopped_reading in [false, true] {
            let app = test_app();
            let (router_tx, cancelled) =
                crate::api::route_test_support::router_writing_until_nobody_reads();
            let response = anthropic_stream(
                &app.state,
                router_tx,
                Vec::new(),
                crate::api::build_sampling_params(
                    0.7,
                    1.0,
                    0,
                    Some(8),
                    Vec::new(),
                    0.0,
                    0.0,
                    false,
                    0,
                ),
                "msg_test".into(),
                "m".into(),
                Default::default(),
                None,
                crate::types::KeepAsked::Unasked,
                crate::types::RequestedBy::Owner,
            )
            .await
            .unwrap_or_else(|e| panic!("{}", e.0));
            let unread = stopped_reading.then_some(response);
            assert!(
                cancelled.await.unwrap(),
                "stopped reading: {stopped_reading} — the request ran on for nobody"
            );
            drop(unread);
        }
    }

    /// **A streamed Anthropic request refused before its first token answers
    /// the HTTP failure its unstreamed sibling does** (#597), in the canonical
    /// body `anthropic_error_envelope` rewrites into Anthropic's — not a 200
    /// carrying an `error` event.
    #[tokio::test]
    async fn a_streamed_anthropic_refusal_before_its_first_token_answers_its_status() {
        let app = test_app();
        let response = anthropic_stream(
            &app.state,
            crate::api::route_test_support::fake_refusing_router("", || {
                crate::error::SwarmError::Validation("This conversation is too long".into())
            }),
            Vec::new(),
            crate::api::build_sampling_params(0.7, 1.0, 0, Some(8), Vec::new(), 0.0, 0.0, false, 0),
            "msg_test".into(),
            "m".into(),
            Default::default(),
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        )
        .await
        .unwrap_or_else(|e| panic!("{}", e.0));
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    }

    /// The reply that is not streamed carries the same object in its body, from
    /// the trace its headers are built from; none without a swarm route.
    #[test]
    fn an_unstreamed_anthropic_reply_carries_the_route_in_its_body() {
        let snapshot = two_computer_trace(uuid::Uuid::nil()).snapshot();
        let output = |trace| InferenceOutput {
            request_id: uuid::Uuid::nil(),
            content: "hi".into(),
            reasoning: None,
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
            finish_reason: "stop".into(),
            session_id: None,
            token_logprobs: Vec::new(),
            matched_stop_sequence: None,
            trace,
        };
        let served = serde_json::to_value(
            build_messages_response(
                "msg".into(),
                "m".into(),
                output(Some(snapshot.clone())),
                &crate::api::tool_parse::RequestTools::default(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            served["swarmllm"]["route"],
            serde_json::to_value(snapshot.route_summary()).unwrap()
        );
        let unrouted = serde_json::to_value(
            build_messages_response(
                "msg".into(),
                "m".into(),
                output(None),
                &crate::api::tool_parse::RequestTools::default(),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(unrouted.get("swarmllm").is_none());
    }
}
