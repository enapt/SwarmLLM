//! Local (in-process) batched inference path. Used when the entire model is
//! loaded in the daemon's executor and split mode is disabled.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::chat_template;

use super::distributed_exec::finalize_request;
use super::types::{deliver_result, InferenceOutput, QueuedRequest, StreamingTokenEvent};

/// RAII guard that decrements active_count for any unprocessed batch items on drop.
/// Ensures active_count is always decremented even if batch processing panics mid-loop.
pub(super) struct BatchCleanup {
    pub(super) active_count: Arc<AtomicUsize>,
    pub(super) queue_notify: Arc<tokio::sync::Notify>,
    pub(super) remaining: usize,
}

impl BatchCleanup {
    fn complete_one(&mut self) {
        if self.remaining > 0 {
            self.active_count.fetch_sub(1, Ordering::Relaxed);
            self.remaining -= 1;
            // Wake drain_queue so the next queued request can dispatch.
            self.queue_notify.notify_one();
        }
    }
}

impl Drop for BatchCleanup {
    fn drop(&mut self) {
        if self.remaining > 0 {
            self.active_count
                .fetch_sub(self.remaining, Ordering::Relaxed);
            self.queue_notify.notify_one();
        }
    }
}

/// `request` as the model in the daemon's own executor reads it, and what ends that model's reply.
///
/// Asked for BEFORE that executor's lock, and takes its one lock for the copy alone: a render is
/// waited for (`chat_template::apart`), and who loads a model would wait with it. So who takes the
/// lock afterwards asks `SharedState::local_executor_serves` again.
pub(super) async fn prompt_for_the_loaded_model(
    shared_state: &SharedState,
    request: &crate::types::InferenceRequest,
) -> (String, Vec<String>) {
    let info = shared_state.loaded_model_info.read().await.clone();
    let prompt = match info.as_ref() {
        Some(i) => chat_template::build_prompt(
            &request.messages,
            i.chat_template.as_deref(),
            &i.bos_token,
            &i.eos_token,
            Some(i.name.as_str()),
            request.tools.as_deref(),
            request.template_vars.as_ref(),
        ),
        // No loaded-model metadata, but we still know WHICH model
        // was asked for — enough for the family fallback to pick a
        // format. Going straight to ChatML here would prompt a
        // Llama-3 or Mistral model in a foreign format.
        None => chat_template::build_prompt(
            &request.messages,
            None,
            "",
            "",
            Some(request.model_id.0.as_str()),
            request.tools.as_deref(),
            request.template_vars.as_ref(),
        ),
    };
    let stops =
        chat_template::extract_stop_strings(info.as_ref().and_then(|i| i.chat_template.as_deref()));
    (prompt, stops)
}

/// Execute a batch of requests locally, sharing the model lock.
///
/// Acquires the executor mutex once and processes all requests sequentially.
/// Each request gets its own generation call and independent output.
pub(super) async fn execute_local_batch(
    shared_state: Arc<SharedState>,
    batch: Vec<QueuedRequest>,
    active_count: Arc<AtomicUsize>,
    queue_notify: Arc<tokio::sync::Notify>,
) {
    let batch_size = batch.len();
    let mut cleanup = BatchCleanup {
        active_count: active_count.clone(),
        queue_notify: queue_notify.clone(),
        remaining: batch_size,
    };

    let mut prompts = Vec::with_capacity(batch_size);
    for queued in &batch {
        prompts.push(if queued.request.is_cancelled() {
            None
        } else {
            Some(prompt_for_the_loaded_model(&shared_state, &queued.request).await)
        });
    }
    let mut executor = shared_state.executor.lock().await;
    // Another model may have been loaded while those were waited for.
    for (prompt, queued) in prompts.iter_mut().zip(&batch) {
        if !shared_state.local_executor_serves(&queued.request).await {
            *prompt = None;
        }
    }

    tracing::info!(batch_size, "Executing local inference batch");

    for (queued, prompt) in batch.into_iter().zip(prompts) {
        let request = queued.request;
        let result_tx = queued.result_tx;
        let token_tx = queued.token_tx;
        // The same trace every other path records into. This path used to drop
        // it: its requests reached no dashboard, no request total and no
        // latency figure (`publish_request_trace` is where those are counted),
        // and its replies carried no route header (#102).
        let trace = queued.trace;
        trace.mark_dequeued();

        // Honor external cancel between batch items. Without this, a
        // cancelled request still runs full generation under the executor
        // mutex — blocking every later request in the batch (and any new
        // request, since the mutex is held end-to-end). Same cancel
        // contract as execute_distributed's per-token check. Falls through to the
        // standard finalize path with an empty-content "stop" output.
        let output = if request.is_cancelled() {
            tracing::info!(
                request_id = %request.id,
                "DIAG: local batch item cancelled externally before generation"
            );
            // If the request is streaming, emit a final stop event so the
            // SSE client closes cleanly.
            if let Some(ref tx) = token_tx {
                tx.send_live_blocking(StreamingTokenEvent {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    matched_stop_sequence: None,
                });
            }
            Ok(InferenceOutput {
                request_id: request.id,
                content: String::new(),
                reasoning: None,
                prompt_tokens: 0,
                cached_prompt_tokens: None,
                completion_tokens: 0,
                finish_reason: "stop".to_string(),
                session_id: request.session_id.clone(),
                token_logprobs: vec![],
                matched_stop_sequence: None,
                trace: None,
            })
        } else if let Some((prompt, local_stop_strings)) = prompt.filter(|_| executor.is_loaded()) {
            tracing::info!(
                request_id = %request.id,
                model = %request.model_id,
                "Executing inference locally (batched)"
            );

            // Whether that prompt left the reply inside a reasoning block
            // (#392): this path renders its own prompt, so it says so itself.
            let opened = crate::inference::PromptOpened::of(&prompt);

            // Use streaming generation if the request has a token channel
            if let Some(ref tx) = token_tx {
                let tx = tx.clone();
                tx.note_prompt_opened(opened);
                let session_id = request.session_id.clone();
                let mut accumulated = String::new();
                let stop_strings = local_stop_strings.clone();
                // The template stop the closure matched, if any — carried on
                // the finish event like the executor's own (#542).
                let mut hit_stop: Option<String> = None;
                match crate::inference::executor::without_starving_the_runtime(|| {
                    executor.generate_stream(
                        &prompt,
                        &request.sampling_params,
                        |token: &str| -> bool {
                            let piece_from = accumulated.len();
                            accumulated.push_str(token);
                            // Check for chat template stop strings. The piece
                            // that completes one still sends what it wrote
                            // before the stop (#545).
                            if let Some(reached) = crate::inference::stop_reached(
                                &accumulated,
                                piece_from,
                                &stop_strings,
                            ) {
                                let text = reached.shown_of(&accumulated).to_string();
                                hit_stop = Some(reached.stop.to_string());
                                accumulated.truncate(reached.reply_ends_at());
                                tx.send_live_blocking(StreamingTokenEvent {
                                    text,
                                    finish_reason: None,
                                    matched_stop_sequence: None,
                                });
                                return false; // Signal to stop generation
                            }
                            let event = StreamingTokenEvent {
                                text: token.to_string(),
                                finish_reason: None,
                                matched_stop_sequence: None,
                            };
                            // Waits for room. `try_send(..).is_ok()` here ended the
                            // reply as soon as the consumer fell one 64-slot buffer
                            // behind — a cutoff at 65 tokens reported as a natural
                            // stop.
                            tx.send_live_blocking(event)
                        },
                    )
                }) {
                    Ok(gen_result) => {
                        let finish = if hit_stop.is_some() {
                            "stop".to_string()
                        } else {
                            gen_result.finish_reason.as_str().to_string()
                        };
                        // Send final done event
                        let done_event = StreamingTokenEvent {
                            text: String::new(),
                            finish_reason: Some(finish.clone()),
                            matched_stop_sequence: gen_result
                                .matched_stop_sequence
                                .clone()
                                .or(hit_stop),
                        };
                        // The terminal event must not be dropped on a full
                        // buffer: the OpenAI encoder reads "no finish event
                        // arrived" as "this path never streamed" and re-emits
                        // the WHOLE reply as one delta.
                        if !tx.send_live_blocking(done_event) {
                            tracing::debug!(
                                request_id = %request.id,
                                "DIAG: streaming done_event not delivered — consumer gone"
                            );
                        }
                        Ok(InferenceOutput::from_gen_result(
                            request.id,
                            session_id,
                            accumulated,
                            finish,
                            &gen_result,
                        ))
                    }
                    Err(e) => Err(e),
                }
            } else {
                match crate::inference::executor::without_starving_the_runtime(|| {
                    executor.generate(&prompt, &request.sampling_params, opened)
                }) {
                    Ok((mut content, gen_result)) => {
                        // Second pass with the TEMPLATE-derived stops, which the
                        // executor never sees (it only knows the caller's own
                        // `params.stop`). Same finaliser, so the ordering rule
                        // cannot drift from the other reply paths.
                        let mut finish = gen_result.finish_reason.as_str().to_string();
                        // Its scratchpad was taken by the executor's own
                        // pass; this one finds none, and `from_gen_result`
                        // keeps the executor's.
                        if crate::inference::finalize_reply_text(
                            &mut content,
                            &local_stop_strings,
                            // Already read as the prompt opened it, above.
                            crate::inference::PromptOpened::Nothing,
                            crate::inference::ReplyEnded::Otherwise,
                        )
                        .stop
                        .is_some()
                        {
                            finish = "stop".to_string();
                        }
                        Ok(InferenceOutput::from_gen_result(
                            request.id,
                            request.session_id.clone(),
                            content,
                            finish,
                            &gen_result,
                        ))
                    }
                    Err(e) => Err(e),
                }
            }
        } else {
            Err(SwarmError::NoModelLoaded)
        };

        // Whole model, in this process: one local segment, the same shape the
        // local fast path records.
        let num_layers = shared_state
            .model_registry
            .get_manifest(&request.model_id)
            .map(|m| m.num_layers)
            .unwrap_or(0);
        trace.mark_assembled(
            crate::inference::trace::Route::Local,
            crate::inference::trace::local_segment(
                shared_state.identity.node_id(),
                (0, num_layers),
            ),
            0,
        );
        trace.finish_from(&request, &output);
        shared_state.publish_request_trace(&trace);

        // The in-process executor: nothing of this request reached a peer.
        finalize_request(&shared_state, None, &request, &output, None).await;
        shared_state.release_request_state(&request.id);
        cleanup.complete_one();
        deliver_result(&request, result_tx, output, &trace, "local_batch");
    }

    tracing::debug!(batch_size, "Local batch complete");
}
