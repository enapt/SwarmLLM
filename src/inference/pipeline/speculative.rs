//! Distributed speculative decoding coordinator loop.
//!
//! See `docs/plans/archive/distributed_inference_speedup.md` § Item 2.
//!
//! # Flow
//!
//! 1. Acquire the local draft model (llama-cpp), prefill it with the prompt.
//! 2. Do one normal non-speculative forward to get the first token + prime the
//!    remote KV state. (Without this, the very first spec round has no
//!    `bootstrap` token to carry between "draft generated" and "target verify".)
//! 3. For each round, while under `max_tokens`:
//!    - Draft γ tokens locally (greedy argmax) using the draft model.
//!    - Send a `LayerForward` with `draft_tokens = [last_token, q_1..q_γ]`
//!      (γ+1 tokens) and `spec_logits_requested = true` to the single remote
//!      segment holder. `truncate_kv_to = Some(prev_expected_kv_len)` carries
//!      any fixup from a prior partial-accept round.
//!    - Remote multi-position forward returns γ+1 logit vectors.
//!      `spec_logits[i]` is target's distribution AFTER seeing input position
//!      i — i.e., target's prediction for position (current_pos + i + 1).
//!    - Greedy accept/reject: accept q_i iff argmax(spec_logits[i-1]) == q_i,
//!      stopping at the first mismatch. The bonus token is the argmax of the
//!      distribution at the rejection point (or `spec_logits[γ]` if all accepted).
//!    - Emit [q_1..q_k, bonus] (k+1 tokens). Resync the draft KV to match
//!      what the target's KV will look like after truncation.
//!    - Record expected KV length for next round's `truncate_kv_to`.
//!
//! # Constraints (MVP)
//!
//! - Single-segment pipeline (one remote peer holds the full model). TP and
//!   multi-hop pipelines fall back to non-speculative.
//! - Greedy only (`temperature == 0`). Non-greedy accept-reject needs draft
//!   probabilities; the existing `speculative::accept_reject` wants per-position
//!   draft distributions which we don't pay to transmit in greedy mode.
//! - Non-pre-embedded, non-vision, non-LoRA requests.
//! - Requires draft model loaded (`config.inference.draft_model_path` set and
//!   `SharedState.draft_executor` holds a loaded model).
//!
//! # Correctness notes
//!
//! Greedy speculative decoding produces output IDENTICAL to greedy
//! non-speculative decoding, by construction (we accept draft tokens only
//! when they match target's argmax at that position). So regressions show up
//! as output divergence on fixed prompts with temperature=0.

use std::sync::Arc;

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::router::{InferenceOutput, StreamingTokenTx};
use crate::inference::sampling::argmax;
use crate::types::{LayerForward, LayerResult, NetworkCommand, NetworkFinishReason, TensorFormat};
use tokio::sync::mpsc;

use super::prompt::CachedDecoder;
use super::PipelineExecutor;

/// Fast-path preconditions for the greedy distributed speculative loop.
fn eligible(exec: &PipelineExecutor) -> bool {
    // Path-specific flag — live, so turning it off in Settings takes effect.
    if !exec.shared_state.cfg().inference.speculative_distributed {
        return false;
    }
    // Common speculative-path baseline (draft model, no vision/LoRA, etc.).
    if !super::speculative_common_eligible(exec) {
        return false;
    }
    // This loop still accepts by ARGMAX (`greedy_accept_reject`), so it is
    // exact only at temperature 0. DSD walks with the sampler and has no such
    // limit; this one keeps it.
    if exec.request.sampling_params.temperature != 0.0 {
        return false;
    }
    // Single segment only — multi-segment is DSD's path (Item 12).
    if exec.assignment.segments.len() != 1 {
        return false;
    }
    // The single segment must be remote. Local-only inference is handled by
    // `execute_local`'s own speculative path.
    if exec.assignment.segments[0].node_id == *exec.shared_state.identity.node_id() {
        return false;
    }
    true
}

impl PipelineExecutor {
    /// Try the greedy distributed speculative path. Returns `Ok(None)` if
    /// preconditions aren't met at runtime (caller falls back to normal
    /// `execute_distributed`). Returns `Ok(Some(_))` on success.
    pub(super) async fn try_speculative_distributed(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        if !eligible(self) {
            return Ok(None);
        }

        let request_id = self.request.id;
        let max_tokens = self.request.sampling_params.max_tokens;
        // Live, like every other reader of it: a reload applies the whole file
        // (`SharedState::make_config_live`).
        let gamma = self.shared_state.cfg().inference.guesses_per_check();

        // Peer / segment info (single-segment path).
        let segment = self.assignment.segments[0].clone();
        let target_peer_bytes = self
            .shared_state
            .resolve_peer_id_bytes(&segment.node_id)
            .ok_or_else(|| {
                SwarmError::Network(format!("No peer_id_bytes for node {}", segment.node_id))
            })?;

        // Prompt + cached EOS/decoder extraction.
        let prompt = self.build_prompt().await;

        // Acquire draft model lock for the entire request.
        let mut draft = self.shared_state.draft_executor.lock().await;
        if !draft.is_loaded() {
            tracing::debug!(%request_id, "speculative: draft model not loaded — falling back");
            super::dsd::say_running_without_guesses(
                request_id,
                &self.request.model_id,
                "the configured draft model is not loaded",
            );
            return Ok(None);
        }

        // Phase 1: do one normal forward to get the first token and prime the
        // remote KV. After this the remote KV holds [0..N-1] from prefill
        // plus nothing for the generated token (we sample it, don't feed it
        // back yet). The first_token will ride as the "bootstrap" on round 1.
        let prompt_bytes = prompt.as_bytes().to_vec();
        let prompt_byte_len = prompt_bytes.len();
        let (first_token, prompt_token_count, eos_tokens, decoder) = {
            // Register response channel. Cap-checked + RAII-guarded so an
            // early Err propagation from wait_for_result or the empty-tokens
            // check below doesn't leak the pending entry — see
            // PendingLayerResultGuard / gotcha #45.
            let (rx, mut prefill_guard) = super::register_pending_layer_result(
                &self.shared_state.pending_layer_results,
                crate::daemon::state::WaiterKey::request(request_id),
                Some(segment.node_id.clone()),
                Vec::new(),
                // The prompt pass, which `rebuild_forward` sends at position 0.
                Some(crate::daemon::state::ExpectedStep::one(
                    0,
                    segment.layer_range,
                )),
            )?;

            // Rebuildable for a resend after a repaired link
            // (`local::ResendOnRefusal`). Costs one copy of the prompt TEXT per
            // request — bytes of text, not hidden states.
            let rebuild_forward = || LayerForward {
                request_id,
                sequence_num: 0,
                index_pos: 0,
                activations: prompt_bytes.clone(),
                format: TensorFormat::FP32,
                model_id: segment.shard_id.model_id.clone(),
                layer_range: segment.layer_range,
                vision_embeddings: None,
                chain: Vec::new(),
                sender_peer_bytes: None,
                tp_meta: None,
                // Unchained: the receiver answers its sender, which is us. Naming
                // ourselves would add the 0x07 reply-to trailer to a frame older
                // peers do not expect.
                requester_node_id: None,
                pre_embedded: false,
                generated_ids: Vec::new(),
                adapter_id: None,
                draft_tokens: Vec::new(),
                spec_logits_requested: false,
                spec_walk_at_tail: false,
                rows_may_skip: false,
                coupling_seed: None,
                stream_seq: None,
                truncate_kv_to: None,
                prompt_cache: None,
                chunk_meta: None,
                sampling: None,
                prompt_span: None,
                image_spans: Vec::new(),
                draft_parents: Vec::new(),
                draft_tree_from: None,
                stream_lookahead: None,
                block_rows_wanted: None,
                stream_branch: None,
                flow_walk: None,
                fresh_slice: false,
            };
            let forward = rebuild_forward();
            if self
                .network_tx
                .send(NetworkCommand::SendTensor {
                    target_peer_bytes: target_peer_bytes.clone(),
                    forward,
                })
                .await
                .is_err()
            {
                // Drop guard removes the pending entry on return.
                return Err(SwarmError::Network(
                    "Failed to send prefill LayerForward".into(),
                ));
            }
            let num_layers = segment.layer_range.1 - segment.layer_range.0;
            // Pass the real prompt byte length for adaptive timeout. Passing 0
            // would classify this as a decode pass (DECODE_SECS_PER_LAYER=2)
            // and yield the 30s SEGMENT_TIMEOUT_MIN_SECS floor regardless of
            // model size — too tight for long prompts on slow hardware.
            // forward_through_segments already does this for the standard
            // path; mirror here.
            let budget = super::local::SegmentBudget::for_forward(
                &self.shared_state,
                &segment.node_id,
                &segment.shard_id.model_id,
                crate::daemon::state::WorkKind::Prefill,
                num_layers,
                prompt_byte_len,
                // The prompt itself, not hidden states.
                super::local::ActivationUnits::PromptBytes,
                &[],
            );
            let prefill_result = Self::wait_for_result(
                &self.shared_state,
                rx,
                request_id,
                0,
                &segment.node_id,
                num_layers,
                prompt_byte_len,
                budget,
                self.request.cancel.as_ref(),
                super::local::ResendOnRefusal::SameForward {
                    network_tx: &self.network_tx,
                    target_peer_bytes: &target_peer_bytes,
                    rebuild: &rebuild_forward,
                },
            )
            .await?;
            // Result delivered (the dispatcher already removed the entry when
            // it consumed the oneshot); disarm the guard so it doesn't double-
            // remove on drop.
            prefill_guard.disarm();

            // This path waits on `wait_for_result` directly rather than going
            // through `forward_through_segments`, so it does not inherit that
            // wrapper's check and needs its own — the same recovery its verify
            // sibling `send_verify_batch` already does.
            if let Some(err) = super::peer_error_from_result(&prefill_result) {
                return Err(err);
            }
            if prefill_result.token_ids.is_empty() {
                return Err(SwarmError::Inference(
                    "speculative: prefill returned no tokens".into(),
                ));
            }
            let first_token = prefill_result.token_ids[0];
            // Extract model cache (EOS, decoder, ptc) — must happen after the
            // first forward has populated split_models / executor state.
            let (ptc, eos, decoder) = self.extract_model_cache(&prompt, 0).await;
            let eos_set: std::collections::HashSet<u32> = eos.into_iter().collect();
            (first_token, ptc, eos_set, decoder)
        };

        // Prefill draft model and advance it by the first_token so its KV
        // matches target's (prompt tokens processed + nothing, but we'll
        // feed first_token into draft momentarily via the first spec round's
        // draft-phase bootstrap).
        //
        // Use the existing generate_stream helper wouldn't work — we need
        // precise token-by-token control. Prefill by directly tokenizing and
        // stepping the draft context.
        let most = self.request.sampling_params.max_tokens;
        let draft_prefill =
            tokio::task::block_in_place(|| draft_prefill(&mut draft, &prompt, most));
        let mut draft_state = match draft_prefill {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(%request_id, error = %e, "speculative: draft prefill failed — falling back");
                return Ok(None);
            }
        };

        // Generated tokens (for max_tokens accounting and final output).
        let mut generated: Vec<u32> = vec![first_token];
        let mut current_pos = prompt_token_count;
        let mut last_token = first_token;
        // KV length expected on the remote BEFORE the next forward runs.
        // After prefill + 0 generated forwards, remote KV = prompt_token_count.
        let mut expected_kv_len: u32 = prompt_token_count as u32;
        let mut pending_truncate: Option<u32> = None;

        // Every stop that ends this reply, matched as it is written (#544).
        let stops = self.reply_stops().await.to_vec();
        let mut finish_reason = String::new();

        // Stream the first token if we have a streaming channel.
        super::emit_first_streaming_token(
            &self.partial_reply,
            &token_tx,
            &decoder,
            first_token,
            &eos_tokens,
            &stops,
            &mut finish_reason,
        )
        .await;

        let mut acceptance_proposed: u32 = 0;
        let mut acceptance_accepted: u32 = 0;

        if eos_tokens.contains(&first_token) {
            finish_reason = "stop".to_string();
        }

        // The owner's earlier replies (#337) — the rule of `dsd.rs`'s rounds:
        // looked in by who a round's guesses reach, the reply kept only if its
        // peers stayed the same.
        let earlier = self
            .shared_state
            .models
            .owner_replies
            .for_the_owner(&self.request);
        let seen_at_start = self.exposure_of_a_check().seen;
        let mut peers_changed = false;
        let mut earlier_rounds = 0u32;

        // Speculative round loop.
        while finish_reason.is_empty() && (generated.len() as u32) < max_tokens {
            // Honor external cancel between rounds — same pattern as
            // execute_distributed's per-token check. Each spec round emits γ+1
            // tokens, so worst-case observation latency is one round.
            if self.request.is_cancelled() {
                tracing::info!(
                    request_id = %request_id,
                    "DIAG: speculative inference cancelled externally"
                );
                finish_reason = "stop".to_string();
                break;
            }
            let remaining = max_tokens - generated.len() as u32;
            let this_gamma = gamma.min(remaining).max(1);

            // SWARM-SPEC Layer 1.1+1.2: try n-gram lookup first. On hit
            // we skip the draft-model forward entirely (sub-ms hash
            // lookup vs ~5-20ms draft decode). On miss we fall back to
            // the draft model. Drafts are still verified by the target,
            // so there's no quality risk — only acceptance rate
            // varies. The literature (PROMTEC, prompt-lookup-decoding)
            // reports 2.4-4.2× speedup on input-grounded workloads
            // (code, RAG, summarisation) — exactly SwarmLLM's primary
            // workload (Claude Code subs, MCP tool use).
            let ngram_drafts = if self.shared_state.cfg().inference.ngram_lookup_enabled {
                let exposure = earlier.as_ref().map(|_| self.exposure_of_a_check());
                if let Some(exposure) = &exposure {
                    peers_changed |= exposure.seen != seen_at_start;
                }
                let (d, from) = ngram_lookup_drafts(
                    &self.shared_state.cfg().inference,
                    &draft_state.prompt_tokens,
                    &generated,
                    this_gamma,
                    earlier.as_ref().zip(exposure.as_ref().map(|e| &e.shown)),
                );
                earlier_rounds +=
                    u32::from(from == crate::inference::ngram_lookup::NgramHitSource::EarlierReply);
                // R137: bump lifetime hit/miss counters for visibility via
                // /api/admin/stats → swarm_spec.ngram.
                if d.is_empty() {
                    self.shared_state
                        .metrics
                        .ngram_misses
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.shared_state
                        .metrics
                        .ngram_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                d
            } else {
                Vec::new()
            };

            let (drafts, used_ngram) = if !ngram_drafts.is_empty() {
                // N-gram fast-path hit. Still feed the proposed tokens
                // through the draft model so its KV stays in sync with
                // what the target will commit (if accepted). The draft
                // forward is unavoidable for KV sync but we save the
                // sampling step.
                let sync_outcome = tokio::task::block_in_place(|| {
                    draft_sync_tokens(&mut draft_state, &mut draft, last_token, &ngram_drafts)
                });
                if let Err(e) = sync_outcome {
                    tracing::warn!(%request_id, error = %e, "speculative: draft KV sync after n-gram lookup failed — falling back to draft sample");
                    let draft_outcome = tokio::task::block_in_place(|| {
                        draft_next_gamma(&mut draft_state, &mut draft, last_token, this_gamma, None)
                    });
                    match draft_outcome {
                        Ok(d) => (d, false),
                        Err(e2) => {
                            tracing::warn!(%request_id, error = %e2, "speculative: draft step failed after n-gram fallback — partial");
                            return Ok(Some(
                                self.finish_speculative(
                                    request_id,
                                    generated,
                                    &decoder,
                                    &eos_tokens,
                                    prompt_token_count as u32,
                                    "stop".into(),
                                )
                                .await,
                            ));
                        }
                    }
                } else {
                    (ngram_drafts, true)
                }
            } else {
                // Draft phase — sync, llama-cpp.
                let draft_outcome = tokio::task::block_in_place(|| {
                    draft_next_gamma(&mut draft_state, &mut draft, last_token, this_gamma, None)
                });
                let d = match draft_outcome {
                    Ok(d) => d,
                    Err(e) => {
                        tracing::warn!(%request_id, error = %e, "speculative: draft step failed — falling back");
                        // Return the partial output as a failed-fallback signal.
                        return Ok(Some(
                            self.finish_speculative(
                                request_id,
                                generated,
                                &decoder,
                                &eos_tokens,
                                prompt_token_count as u32,
                                "stop".into(),
                            )
                            .await,
                        ));
                    }
                };
                (d, false)
            };

            tracing::trace!(
                %request_id,
                drafts = drafts.len(),
                from_ngram = used_ngram,
                "speculative round draft source"
            );

            if drafts.is_empty() {
                break;
            }

            // Build the verify batch: [last_token, q_1, ..., q_γ].
            let mut verify_tokens: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
            verify_tokens.push(last_token);
            verify_tokens.extend_from_slice(&drafts);

            // Send verify and await spec_logits.
            let spec_result = send_verify_batch(
                &self.shared_state,
                &self.network_tx,
                request_id,
                current_pos as u32,
                &segment,
                &target_peer_bytes,
                &verify_tokens,
                pending_truncate,
            )
            .await;
            // A check that did not come back is the request's failure, exactly
            // as in the n-gram loop and DSD: `keeping_the_partial` hands back
            // what was produced as the failure it is. Finishing with `stop`
            // here reported a lost peer as a completed answer.
            let spec_logits = match spec_result {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(%request_id, error = %e, "speculative: verify failed");
                    return Err(e);
                }
            };
            // Remote forwarded verify_tokens.len() = γ+1 positions →
            // expected spec_logits.len() == γ+1. greedy_accept_reject indexes
            // `spec_logits[drafts.len()]` (= γ) on ALL-ACCEPTED, so we need
            // strict `< drafts.len() + 1` to avoid OOB on a corrupt response.
            //
            // An unusable reply — too few rows, or rows that are not finite —
            // fails the request, as in the DSD and n-gram loops. It used to end
            // with `stop` on too few rows, and on non-finite ones to go on:
            // `greedy_accept_reject` answers those with bonus 0, which this
            // loop then emitted as token id 0.
            if spec_logits.len() < drafts.len() + 1
                || !crate::inference::sampling::verify_rows_are_finite(drafts.len(), &spec_logits)
            {
                tracing::warn!(
                    %request_id,
                    got = spec_logits.len(),
                    want_min = drafts.len() + 1,
                    "speculative: unusable verify reply"
                );
                return Err(SwarmError::Inference(format!(
                    "spec verify: {} usable logit rows for {} drafts",
                    spec_logits.len(),
                    drafts.len()
                )));
            }

            // After this forward, remote KV was grown by verify_tokens.len().
            let kv_after_forward = expected_kv_len + verify_tokens.len() as u32;

            // Greedy accept-reject — see `greedy_accept_reject` doc.
            //   spec_logits[i] verifies drafts[i]; bonus comes from the
            //   first mismatch or from spec_logits[γ] when all accepted.
            let (accepted, bonus, _all_accepted) = greedy_accept_reject(&drafts, &spec_logits);

            acceptance_proposed += drafts.len() as u32;
            acceptance_accepted += accepted.len() as u32;

            // Emit accepted + bonus.
            // BUG-FIX (R105): truncate emitted at the FIRST EOS, before any
            // downstream consumer (streaming, generated buffer, KV bookkeeping)
            // sees post-EOS tokens. Previously the EOS check happened AFTER
            // both streaming and `generated.extend`, so junk tokens following
            // an EOS in a multi-token speculative round (e.g. [a, EOS, b, c])
            // were streamed to the client and appended to `generated`. And at
            // the room `max_tokens` leaves — one helper for every path.
            let mut emitted = super::round_tokens_for_reply(
                &accepted,
                bonus,
                &eos_tokens,
                (max_tokens as usize).saturating_sub(generated.len()),
            );

            // Streaming per token; `emitted` is cut at a stop it completes and
            // joins `generated` inside (#544).
            super::emit_streaming_batch(
                &self.partial_reply,
                &token_tx,
                &decoder,
                &mut emitted,
                &eos_tokens,
                &stops,
                &mut generated,
                &mut finish_reason,
            )
            .await;

            // Bail before the per-round bookkeeping (KV tracking,
            // `draft_sync_after_round` which holds a `block_in_place`) when the
            // client has disconnected. The inner `break` above only exits the
            // streaming for-loop; without this gate the round still pays for
            // the synchronous draft sync before the outer `while` re-checks
            // `finish_reason.is_empty()`.
            if !finish_reason.is_empty() {
                break;
            }

            // Track KV state.
            // Target KV grew by verify_tokens.len() entries, but we only want
            // the entries corresponding to [last_token, q_1..q_k]. That's
            // (accepted.len() + 1) positions. Bonus is NOT in target KV
            // (we sampled it, never forwarded). So after this round, target
            // KV should be = expected_kv_len + accepted.len() + 1.
            let new_expected_kv = expected_kv_len + accepted.len() as u32 + 1;
            if new_expected_kv < kv_after_forward {
                pending_truncate = Some(new_expected_kv);
            } else {
                pending_truncate = None;
            }
            expected_kv_len = new_expected_kv;

            // Draft-side KV sync — make the draft's KV length match target's.
            tokio::task::block_in_place(|| {
                draft_sync_after_round(&mut draft_state, &mut draft, &drafts, &accepted, bonus)
            })?;

            current_pos += emitted.len();
            last_token = *emitted.last().unwrap();

            // Stop conditions. R105's truncation at the first EOS guarantees
            // that if `emitted` contains an EOS token it must be the last
            // element, so checking `last_token` is sufficient.
            if eos_tokens.contains(&last_token) {
                finish_reason = "stop".to_string();
                break;
            }
        }

        if finish_reason.is_empty() {
            if (generated.len() as u32) >= max_tokens {
                finish_reason = "length".to_string();
            } else {
                finish_reason = "stop".to_string();
            }
        }

        // Send final SSE event.
        // Names the stop the reply ended at, if one did (#544).
        super::emit_finish(&self.partial_reply, &token_tx, &finish_reason).await;

        if let Some(store) = &earlier {
            peers_changed |= self.exposure_of_a_check().seen != seen_at_start;
            if !peers_changed {
                store.keep(&generated, &seen_at_start);
            }
        }

        tracing::info!(
            %request_id,
            proposed = acceptance_proposed,
            accepted = acceptance_accepted,
            earlier = earlier.is_some(),
            earlier_rounds,
            earlier_unkept = peers_changed,
            acceptance_rate = format_args!(
                "{:.2}",
                if acceptance_proposed > 0 {
                    acceptance_accepted as f32 / acceptance_proposed as f32
                } else {
                    0.0
                }
            ),
            "speculative: round stats"
        );

        Ok(Some(
            self.finish_speculative(
                request_id,
                generated,
                &decoder,
                &eos_tokens,
                prompt_token_count as u32,
                finish_reason,
            )
            .await,
        ))
    }

    /// Turn what a speculative coordinator generated into the reply the caller
    /// gets. All three of them — n-gram-only, DSD and draft-model speculative —
    /// end here, which is why this is where the reply is finalised.
    ///
    /// Filtering EOS *ids* is not finalising. A control marker the tokenizer
    /// never declared as EOS is still a control marker, a `<think>` block is
    /// still a scratchpad, and a caller's `stop` still has to be honoured — so
    /// this went through `finalize_reply_text` like every other reply source
    /// from 2026-09-18, against the stops `reply_stops` resolved for this
    /// request. Before that it returned the decode verbatim, on the path a node
    /// holding nothing takes for every request.
    pub(super) async fn finish_speculative(
        &self,
        request_id: uuid::Uuid,
        generated: Vec<u32>,
        decoder: &CachedDecoder,
        eos_tokens: &std::collections::HashSet<u32>,
        prompt_tokens: u32,
        finish_reason: String,
    ) -> InferenceOutput {
        let clean: Vec<u32> = generated
            .into_iter()
            .filter(|t| !eos_tokens.contains(t))
            .collect();
        let completion_tokens = clean.len() as u32;
        let mut content = decoder.decode_tokens(&clean);
        let finished = crate::inference::finalize_reply_text(
            &mut content,
            self.reply_stops().await,
            self.prompt_opened().await,
            crate::inference::ReplyEnded::Otherwise,
        );
        let matched = finished.stop;
        InferenceOutput {
            request_id,
            content,
            reasoning: finished.reasoning,
            prompt_tokens,
            cached_prompt_tokens: self.prompt_resumed_from,
            completion_tokens,
            // A reply a stop sequence ended did not run out of room. Every
            // other path reports this as `stop`, and the Anthropic surface
            // turns the pair into `stop_reason: "stop_sequence"` plus the
            // string that matched.
            finish_reason: if matched.is_some() {
                "stop".to_string()
            } else {
                finish_reason
            },
            session_id: self.request.session_id.clone(),
            token_logprobs: vec![],
            matched_stop_sequence: matched,
            trace: None,
        }
    }
}

// ─── Network helper ────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub(super) async fn send_verify_batch(
    shared_state: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request_id: uuid::Uuid,
    index_pos: u32,
    segment: &crate::types::PipelineSegment,
    target_peer_bytes: &[u8],
    verify_tokens: &[u32],
    truncate_kv_to: Option<u32>,
) -> Result<Vec<Vec<f32>>, SwarmError> {
    // Register oneshot for the result. Cap-checked + RAII-guarded so a
    // wait_for_result Err propagation doesn't leak the pending entry —
    // see PendingLayerResultGuard / gotcha #45.
    let (rx, mut verify_guard) = super::register_pending_layer_result(
        &shared_state.pending_layer_results,
        crate::daemon::state::WaiterKey::request(request_id),
        Some(segment.node_id.clone()),
        Vec::new(),
        Some(crate::daemon::state::ExpectedStep::one(
            index_pos,
            segment.layer_range,
        )),
    )?;

    // Build the LayerForward. As of DSD Phase 4 (Item 12) the worker
    // unifies speculative and standard input paths through the first-segment
    // multi-token decode branch, which reads γ token IDs from `activations`
    // (γ × 8 bytes LE). Pack all verify_tokens, not just the first.
    let activations = super::pack_verify_tokens_to_le_bytes(verify_tokens);
    // Rebuildable for a resend after a repaired link (`local::ResendOnRefusal`).
    let rebuild_forward = || {
        super::build_spec_verify_forward(
            request_id,
            index_pos,
            activations.clone(),
            segment,
            truncate_kv_to,
            // Item 2 accepts by argmax on the logits it gets back.
            None,
            None,
        )
    };
    let forward = rebuild_forward();
    if network_tx
        .send(NetworkCommand::SendTensor {
            target_peer_bytes: target_peer_bytes.to_vec(),
            forward,
        })
        .await
        .is_err()
    {
        // Drop guard removes the pending entry on return.
        return Err(SwarmError::Network("verify send dropped".into()));
    }
    let num_layers = segment.layer_range.1 - segment.layer_range.0;
    let budget = super::local::SegmentBudget::for_forward(
        shared_state,
        &segment.node_id,
        &segment.shard_id.model_id,
        // A verify batch is a handful of tokens, not a prompt pass.
        crate::daemon::state::WorkKind::Decode,
        num_layers,
        verify_tokens.len() * 4,
        super::local::ActivationUnits::PromptBytes,
        &[],
    );
    let result: LayerResult = PipelineExecutor::wait_for_result(
        shared_state,
        rx,
        request_id,
        0,
        &segment.node_id,
        num_layers,
        verify_tokens.len() * 4,
        budget,
        // A verify round is a few tokens' work; the loop that issues it reads
        // the cancel flag between rounds.
        None,
        super::local::ResendOnRefusal::SameForward {
            network_tx,
            target_peer_bytes,
            rebuild: &rebuild_forward,
        },
    )
    .await?;
    // Result delivered (the dispatcher already removed the entry); disarm
    // the guard so we don't double-remove on drop.
    verify_guard.disarm();
    if let Some(NetworkFinishReason::Error(msg)) = &result.finish_reason {
        // The peer's error crossed the wire as text, so its class has to be
        // recovered before it reaches a caller — see the sibling in
        // `pipeline::forward_verify_through_segments`.
        return Err(crate::error::reclassify_flattened_error(msg)
            .unwrap_or_else(|| SwarmError::Inference(msg.clone())));
    }
    if result.spec_logits.is_empty() {
        return Err(SwarmError::Inference(
            "speculative verify returned no spec_logits".into(),
        ));
    }
    Ok(result.spec_logits)
}

/// Greedy accept-reject for distributed speculative decoding.
///
/// `spec_logits[i]` is the target's predicted distribution AFTER seeing
/// input position `i`, so it verifies `drafts[i]`. Walks the draft tokens:
/// accept while the target's argmax matches; on first mismatch, take the
/// target's argmax as the bonus and stop. If all drafts are accepted,
/// take `spec_logits[drafts.len()]` (the target's prediction beyond the
/// last accepted token) as the bonus.
///
/// Returns `(accepted, bonus, all_accepted)`. Shared by Item 2's
/// `try_speculative_distributed` (single-segment) and Item 12's
/// `try_dsd_distributed` (multi-segment) — both paths run bit-identical
/// arithmetic; what differs around the call is round bookkeeping
/// (gamma controller updates, partial-accept fixup) and token emission.
pub(super) fn greedy_accept_reject(
    drafts: &[u32],
    spec_logits: &[Vec<f32>],
) -> (Vec<u32>, u32, bool) {
    // SEC: Reject NaN/Inf from a peer-supplied target segment. NaN comparisons
    // in IEEE 754 are non-deterministic in argmax (`partial_cmp` returns
    // `Equal` for any NaN), letting a malicious peer steer accepted tokens.
    // We treat any non-finite row as an all-rejected decision with bonus = 0,
    // forcing the caller to fall back / finish the request safely.
    let nonfinite = spec_logits
        .iter()
        .take(drafts.len() + 1)
        .any(|row| row.iter().any(|v| !v.is_finite()));
    if nonfinite {
        return (Vec::new(), 0, false);
    }
    let mut accepted: Vec<u32> = Vec::with_capacity(drafts.len());
    let mut bonus: u32 = 0;
    for (i, &q) in drafts.iter().enumerate() {
        let target_pick = argmax(&spec_logits[i]);
        if target_pick == q {
            accepted.push(q);
        } else {
            bonus = target_pick;
            break;
        }
    }
    let all_accepted = accepted.len() == drafts.len();
    if all_accepted {
        bonus = argmax(&spec_logits[drafts.len()]);
    }
    (accepted, bonus, all_accepted)
}

// ─── Draft-model driver (llama-cpp) ────────────────────────────────────────

#[cfg(feature = "llama")]
pub(crate) struct DraftState {
    pub ctx: llama_cpp_2::context::LlamaContext<'static>,
    pub batch: llama_cpp_2::llama_batch::LlamaBatch<'static>,
    pub pos: usize,
    pub n_vocab: usize,
    /// SWARM-SPEC Layer 1: prompt tokens captured at prefill time, used
    /// by the n-gram lookup fast-path to find candidate drafts without
    /// running a draft-model forward pass.
    pub prompt_tokens: Vec<u32>,
}

#[cfg(not(feature = "llama"))]
pub(crate) struct DraftState {
    /// SWARM-SPEC Layer 1: prompt tokens (always present, even without
    /// llama feature, so the n-gram lookup module can compile cleanly).
    /// In non-llama builds this remains empty and the n-gram path
    /// auto-skips.
    pub prompt_tokens: Vec<u32>,
}

// SAFETY: We carefully avoid letting this state escape the mutex-locked
// ModelExecutor. The 'static lifetime is a workaround for storing the context
// inline — in practice its real lifetime is bounded by the locked executor.
#[cfg(feature = "llama")]
unsafe impl Send for DraftState {}

/// Prefill the draft model with `prompt`. Returns a `DraftState` holding the
/// llama-cpp context positioned at `prompt_tokens.len()`, with room for a reply of `most` tokens.
#[cfg(feature = "llama")]
pub(super) fn draft_prefill(
    draft: &mut crate::inference::executor::ModelExecutor,
    prompt: &str,
    most: u32,
) -> Result<DraftState, SwarmError> {
    use crate::inference::executor::{context_one_reply_needs, effective_llama_context};
    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::AddBos;
    use std::num::NonZeroU32;

    /// The guesses a round holds past the reply's last word.
    const GUESSES: u32 = 256;

    let model = draft
        .raw_model()
        .ok_or_else(|| SwarmError::Inference("draft model not loaded".into()))?;
    let backend = draft
        .raw_backend()
        .ok_or_else(|| SwarmError::Inference("draft backend not initialized".into()))?;

    let tokens = model
        .str_to_token(prompt, AddBos::Always)
        .map_err(|e| SwarmError::Inference(format!("draft tokenize: {e}")))?;
    let n_ctx = context_one_reply_needs(
        tokens.len(),
        most.saturating_add(GUESSES),
        effective_llama_context(model.n_ctx_train()),
    );
    let ctx_params = LlamaContextParams::default().with_n_ctx(NonZeroU32::new(n_ctx));
    // SAFETY: We cast the context's lifetime to 'static. The real lifetime is
    // bounded by the backend+model references inside the locked ModelExecutor.
    // As long as the DraftState doesn't outlive the executor's mutex guard,
    // this is sound. `try_speculative_distributed` holds the guard for the
    // entire request, so the invariant holds.
    let ctx = model
        .new_context(backend, ctx_params)
        .map_err(|e| SwarmError::Inference(format!("draft ctx: {e}")))?;
    let ctx: llama_cpp_2::context::LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };
    let mut batch = LlamaBatch::new(n_ctx as usize, 1);
    let mut ctx = ctx;
    crate::inference::executor::read_prompt(&mut ctx, &mut batch, &tokens)?;

    let n_vocab = model.n_vocab() as usize;
    let prompt_tokens: Vec<u32> = tokens.iter().map(|t| t.0 as u32).collect();
    Ok(DraftState {
        ctx,
        batch,
        pos: tokens.len(),
        n_vocab,
        prompt_tokens,
    })
}

#[cfg(not(feature = "llama"))]
pub(super) fn draft_prefill(
    _draft: &mut crate::inference::executor::ModelExecutor,
    _prompt: &str,
    _most: u32,
) -> Result<DraftState, SwarmError> {
    Err(SwarmError::Inference(
        "speculative requires llama feature".into(),
    ))
}

/// How a drafter picks each drafted token: its argmax (a deterministic draft,
/// accepted with probability p(draft)), or a draw from the request's SHARED
/// noise with the caller's own sampling parameters — the same draw the sampling
/// segment makes, so a close drafter reproduces it at any temperature
/// (`inference::coupled_noise`). `first` is the absolute position the first
/// drafted token will occupy; `history` is what the penalties read, as the
/// sampler sees it.
// Built only by DSD, which needs the `llama` feature; Item 2 passes `None`.
#[cfg_attr(not(feature = "llama"), allow(dead_code))]
pub(super) struct DraftPick<'a> {
    pub noise: &'a crate::inference::coupled_noise::CoupledNoise,
    pub first: u64,
    pub params: &'a crate::types::SamplingParams,
    pub history: &'a [u32],
}

/// Advance the draft model by feeding `bootstrap` (the last accepted target
/// token) then sampling γ tokens from the draft — its argmax, or as `pick`
/// says. Returns the γ tokens. Draft KV ends γ+1 positions ahead of where it
/// started.
#[cfg(feature = "llama")]
pub(super) fn draft_next_gamma(
    state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    bootstrap: u32,
    gamma: u32,
    pick: Option<&DraftPick<'_>>,
) -> Result<Vec<u32>, SwarmError> {
    use llama_cpp_2::token::LlamaToken;

    // Feed bootstrap.
    state.batch.clear();
    state
        .batch
        .add(LlamaToken(bootstrap as i32), state.pos as i32, &[0], true)
        .map_err(|e| SwarmError::Inference(format!("draft bootstrap batch: {e}")))?;
    state
        .ctx
        .decode(&mut state.batch)
        .map_err(|e| SwarmError::Inference(format!("draft bootstrap decode: {e}")))?;
    state.pos += 1;

    let mut drafts = Vec::with_capacity(gamma as usize);
    let mut ctx = crate::inference::sampling::SamplingContext::new(state.n_vocab);
    let mut history: Vec<u32> = pick.map(|p| p.history.to_vec()).unwrap_or_default();
    for j in 0..gamma {
        let logits: &[f32] = &state.ctx.get_logits()[..state.n_vocab];
        let t = match pick {
            Some(p) => {
                let mut row = logits.to_vec();
                crate::inference::sampling::sample_token_coupled(
                    &mut row,
                    p.params,
                    &history,
                    &mut ctx,
                    p.noise,
                    p.first + u64::from(j),
                )
            }
            None => argmax(logits),
        };
        history.push(t);
        drafts.push(t);

        state.batch.clear();
        state
            .batch
            .add(LlamaToken(t as i32), state.pos as i32, &[0], true)
            .map_err(|e| SwarmError::Inference(format!("draft step batch: {e}")))?;
        state
            .ctx
            .decode(&mut state.batch)
            .map_err(|e| SwarmError::Inference(format!("draft step decode: {e}")))?;
        state.pos += 1;
    }
    Ok(drafts)
}

#[cfg(not(feature = "llama"))]
pub(super) fn draft_next_gamma(
    _state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    _bootstrap: u32,
    _gamma: u32,
    _pick: Option<&DraftPick<'_>>,
) -> Result<Vec<u32>, SwarmError> {
    Err(SwarmError::Inference(
        "speculative requires llama feature".into(),
    ))
}

/// The reply's last tokens a lookup searches after the prompt — captures "the
/// model is in a repeating-pattern groove" without slowing the lookup on long
/// conversations.
pub(super) const NGRAM_RECENT_REPLY: usize = 500;

/// The lookup's shape from the settings, `None` where it is off
/// (`inference.ngram_lookup_enabled`, or no tokens to guess). Read it from the
/// LIVE config (`SharedState::cfg`).
pub(super) fn ngram_lookup_config(
    cfg: &crate::config::InferenceConfig,
) -> Option<crate::inference::ngram_lookup::NgramLookupConfig> {
    (cfg.ngram_lookup_enabled && cfg.ngram_num_pred_tokens > 0).then_some(
        crate::inference::ngram_lookup::NgramLookupConfig {
            max_ngram_size: cfg.ngram_max_size as usize,
            min_ngram_size: crate::inference::ngram_lookup::DEFAULT_MIN_NGRAM_SIZE,
            num_pred_tokens: cfg.ngram_num_pred_tokens as usize,
        },
    )
}

/// SWARM-SPEC Layer 1 helper: try n-gram lookup for the next γ draft tokens.
/// Returns an empty Vec when no match is found OR when n-gram lookup is
/// disabled. Caps the returned candidate at `this_gamma` so the cascading
/// caller can use the existing verify wire format unchanged.
///
/// `prompt_tokens` is the tokenized prompt (captured at draft prefill time).
/// `generated` is the running list of tokens emitted so far. The cascade
/// searches both for matches of the recent context tail.
///
/// `earlier`: the owner's earlier replies and who this check's guesses would
/// reach (`PipelineExecutor::exposure_of_a_check`), looked in where the
/// conversation has no match (#337); REQUIRED, so no loop can forget it —
/// `None` for anyone else's request (`OwnerReplies::for_the_owner`).
pub(super) fn ngram_lookup_drafts(
    cfg: &crate::config::InferenceConfig,
    prompt_tokens: &[u32],
    generated: &[u32],
    this_gamma: u32,
    earlier: Option<(
        &crate::inference::owner_replies::EarlierReplies,
        &crate::inference::owner_replies::Exposure,
    )>,
) -> (Vec<u32>, crate::inference::ngram_lookup::NgramHitSource) {
    use crate::inference::ngram_lookup::{cascade_find_candidate, NgramHitSource};
    let Some(mut lookup_cfg) = ngram_lookup_config(cfg) else {
        return (Vec::new(), NgramHitSource::None);
    };
    // The caller's count is the bound (`block_draft::most_copies`), but where
    // someone asked for fewer copies than the default.
    if lookup_cfg.num_pred_tokens >= crate::inference::ngram_lookup::DEFAULT_NUM_PRED_TOKENS {
        lookup_cfg.num_pred_tokens = lookup_cfg.num_pred_tokens.max(this_gamma as usize);
    }
    let mut context: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + generated.len());
    context.extend_from_slice(prompt_tokens);
    context.extend_from_slice(generated);
    let prompt_len = prompt_tokens.len();
    let (mut cand, mut source) =
        cascade_find_candidate(&context, prompt_len, NGRAM_RECENT_REPLY, lookup_cfg);
    if cand.is_empty() {
        if let Some(run) = earlier.and_then(|(store, shown)| {
            store.copied_run(&context, shown, lookup_cfg, this_gamma as usize)
        }) {
            cand = run.tokens;
            source = run.source;
        }
    }
    // Cap at this_gamma so the verify wire format stays sized as expected.
    cand.truncate(this_gamma as usize);
    (cand, source)
}

/// SWARM-SPEC Layer 1 helper: feed `[bootstrap, tokens...]` through the
/// draft model to keep its KV cache in sync with the target's expected
/// KV state, but DON'T sample (n-gram already provided the drafts). After
/// this call, `state.pos` advances by `1 + tokens.len()`. Mirrors the KV
/// advancement that `draft_next_gamma` would have done.
#[cfg(feature = "llama")]
pub(super) fn draft_sync_tokens(
    state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    bootstrap: u32,
    tokens: &[u32],
) -> Result<(), SwarmError> {
    use llama_cpp_2::token::LlamaToken;

    state.batch.clear();
    state
        .batch
        .add(LlamaToken(bootstrap as i32), state.pos as i32, &[0], true)
        .map_err(|e| SwarmError::Inference(format!("ngram-sync bootstrap batch: {e}")))?;
    state
        .ctx
        .decode(&mut state.batch)
        .map_err(|e| SwarmError::Inference(format!("ngram-sync bootstrap decode: {e}")))?;
    state.pos += 1;

    for &t in tokens {
        state.batch.clear();
        state
            .batch
            .add(LlamaToken(t as i32), state.pos as i32, &[0], true)
            .map_err(|e| SwarmError::Inference(format!("ngram-sync step batch: {e}")))?;
        state
            .ctx
            .decode(&mut state.batch)
            .map_err(|e| SwarmError::Inference(format!("ngram-sync step decode: {e}")))?;
        state.pos += 1;
    }
    Ok(())
}

#[cfg(not(feature = "llama"))]
pub(super) fn draft_sync_tokens(
    _state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    _bootstrap: u32,
    _tokens: &[u32],
) -> Result<(), SwarmError> {
    Err(SwarmError::Inference(
        "speculative requires llama feature".into(),
    ))
}

/// Sync draft KV after a round. Rewinds the draft's KV cache to match the
/// target's KV length (= pre-round length + accepted.len() + 1 for bonus).
/// After this call, draft_state.pos matches target_pos and the draft is
/// ready to bootstrap the next round from `bonus`.
#[cfg(feature = "llama")]
pub(super) fn draft_sync_after_round(
    state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    drafts: &[u32],
    accepted: &[u32],
    _bonus: u32,
) -> Result<(), SwarmError> {
    // Before this fn: state.pos = pos_at_round_start + 1 (bootstrap) + gamma (drafts).
    // After accept-reject: target keeps pos_at_round_start + 1 (bootstrap in target KV)
    //                      + accepted.len() entries for accepted draft tokens.
    //                      Bonus is NOT in target KV.
    // So draft should rewind to: current pos - (drafts.len() - accepted.len())
    // Then we DON'T feed bonus into draft — it rides as the bootstrap for the
    // NEXT round (which will feed it via draft_next_gamma's bootstrap step).
    let num_rejected = drafts.len().saturating_sub(accepted.len());
    if num_rejected > 0 {
        let target_draft_pos = state.pos - num_rejected;
        let _ = state
            .ctx
            .clear_kv_cache_seq(Some(0), Some(target_draft_pos as u32), None);
        state.pos = target_draft_pos;
    }
    Ok(())
}

#[cfg(not(feature = "llama"))]
pub(super) fn draft_sync_after_round(
    _state: &mut DraftState,
    _draft: &mut crate::inference::executor::ModelExecutor,
    _drafts: &[u32],
    _accepted: &[u32],
    _bonus: u32,
) -> Result<(), SwarmError> {
    Err(SwarmError::Inference(
        "speculative requires llama feature".into(),
    ))
}

#[cfg(test)]
mod sampled_accept_reject_tests {
    use super::greedy_accept_reject;
    use crate::inference::sampling::sampled_accept_reject;
    use crate::types::SamplingParams;

    fn greedy_params() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            ..Default::default()
        }
    }

    fn logits(rows: &[&[f32]]) -> Vec<Vec<f32>> {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    /// **The compatibility guarantee.** This path shipped greedy-only, so at
    /// temperature 0 with no penalties the new sampler must reproduce the old
    /// argmax decision exactly — otherwise switching it changes answers for
    /// every request that was already using it.
    #[test]
    fn at_temperature_zero_it_agrees_with_the_argmax_it_replaces() {
        let rows = logits(&[
            &[0.1, 5.0, 0.2], // argmax 1
            &[7.0, 0.5, 0.3], // argmax 0
            &[0.0, 0.1, 9.0], // argmax 2
            &[3.0, 0.2, 0.1], // argmax 0
        ]);
        for drafts in [
            vec![],
            vec![1u32],
            vec![1, 0],
            vec![1, 0, 2],
            vec![1, 9], // second draft mismatches
            vec![9],    // first draft mismatches
        ] {
            let want = greedy_accept_reject(&drafts, &rows);
            let got = sampled_accept_reject(&drafts, &rows, &greedy_params(), &[], None);
            assert_eq!(got, want, "drafts {drafts:?}");
        }
    }

    /// A peer supplies these logits. NaN comparisons are non-deterministic in
    /// argmax, so a malicious segment could otherwise steer which drafts are
    /// accepted — the guard must survive the change of sampler.
    #[test]
    fn non_finite_logits_from_a_peer_reject_the_whole_round() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let rows = logits(&[&[0.1, bad, 0.2], &[1.0, 2.0, 3.0]]);
            let got = sampled_accept_reject(&[1], &rows, &greedy_params(), &[], None);
            assert_eq!(got, (Vec::new(), 0, false), "value {bad}");
            // Same verdict as the greedy sibling, so the two cannot drift.
            assert_eq!(got, greedy_accept_reject(&[1], &rows));
        }
    }

    /// The behaviour change that comes with sampling properly: repetition
    /// penalties now apply here. They always applied on the local worker, so
    /// before this the same request got a different answer depending on whether
    /// it was served locally or across peers.
    #[test]
    fn repetition_penalties_now_reach_this_path() {
        // Token 1 wins on raw logits, but has been generated already.
        let rows = logits(&[&[4.0, 5.0, 0.0]]);
        let mut penalised = greedy_params();
        penalised.frequency_penalty = 2.0;

        let (_, unpenalised_bonus, _) =
            sampled_accept_reject(&[], &rows, &greedy_params(), &[1, 1, 1], None);
        let (_, penalised_bonus, _) =
            sampled_accept_reject(&[], &rows, &penalised, &[1, 1, 1], None);
        assert_eq!(
            unpenalised_bonus, 1,
            "without a penalty the raw argmax wins"
        );
        assert_ne!(
            penalised_bonus, 1,
            "a frequency penalty against an already-generated token must move the pick"
        );
        // And the greedy helper it replaces cannot express this at all.
        assert_eq!(greedy_accept_reject(&[], &rows).1, 1);
    }
}

#[cfg(test)]
mod finalisation_tests {
    use super::CachedDecoder;
    use super::PipelineExecutor;
    use crate::inference::router::{InferenceOutput, StreamingTokenEvent, StreamingTokenTx};
    use crate::types::{
        ChatMessage, InferenceRequest, ModelId, NetworkCommand, PipelineAssignment, PriorityTier,
        Role, SamplingParams, ShardId,
    };
    use std::collections::HashSet;

    /// A decoder that returns each vocabulary piece verbatim. The GPT-2 arm is
    /// a per-character byte lookup, so an identity table over ASCII is what
    /// makes `decode_tokens` a plain concatenation of the pieces — enough to
    /// put a known string in front of the finaliser.
    fn verbatim_decoder(vocab: &[&str]) -> CachedDecoder {
        let mut byte_decoder = std::collections::HashMap::new();
        for b in 0u8..=127 {
            byte_decoder.insert(b as char, b);
        }
        CachedDecoder {
            vocab: vocab
                .iter()
                .map(|s| (*s).to_string())
                .collect::<Vec<_>>()
                .into(),
            pieces: Some(crate::inference::tokenizer::PieceDecoder {
                byte_decoder,
                ..Default::default()
            }),
        }
    }

    fn executor_with(stops: Vec<String>) -> PipelineExecutor {
        let state = crate::inference::pipeline::tests::make_test_state();
        let request = InferenceRequest {
            id: uuid::Uuid::new_v4(),
            model_id: ModelId("m".into()),
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hello".into(),
                images: vec![],
                tool: Default::default(),
            }],
            sampling_params: SamplingParams {
                stop: stops,
                ..Default::default()
            },
            stream: false,
            requester: state.identity.node_id().clone(),
            priority: PriorityTier::Silver,
            created_at: chrono::Utc::now(),
            session_id: None,
            lora_adapter: None,
            tools: None,
            template_vars: None,
            cancel: None,
            route_override: None,
            continuation: None,
            keep: Default::default(),
            requested_by: Default::default(),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel::<NetworkCommand>(8);
        let assignment = PipelineAssignment {
            request_id: request.id,
            segments: vec![crate::types::PipelineSegment {
                node_id: state.identity.node_id().clone(),
                shard_id: ShardId {
                    model_id: ModelId("m".into()),
                    index: 0,
                },
                layer_range: (0, 1),
                fresh_slice: false,
            }],
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        };
        PipelineExecutor::new(state, tx, request, assignment)
    }

    /// **The three speculative coordinators are reply sources too.**
    /// `finalize_reply_text` says every source of reply text must end by
    /// calling it, and `finish_speculative` — the one finaliser all three
    /// share — did not: it filtered EOS *ids* and returned the rest verbatim.
    /// So a reasoning model answered over the default distributed path with its
    /// scratchpad as the answer, and a control marker the tokenizer had not
    /// declared as EOS reached the user as text. Same failure as gotcha #634
    /// one path further along.
    #[tokio::test]
    async fn a_speculative_reply_is_finalised_like_every_other_reply() {
        let exec = executor_with(vec![]);
        let decoder = verbatim_decoder(&[
            "<think>",
            "thinking",
            "</think>",
            "\n\n",
            "Answer",
            "<|im_end|>",
        ]);
        let out = exec
            .finish_speculative(
                exec.request.id,
                vec![0, 1, 2, 3, 4, 5],
                &decoder,
                &HashSet::new(),
                7,
                "stop".to_string(),
            )
            .await;
        assert_eq!(
            out.content, "Answer",
            "the scratchpad, the control marker and the newlines it stranded \
             must all be gone — got {:?}",
            out.content
        );
    }

    /// A caller's own `stop` sequence is honoured on this path. It reaches the
    /// coordinator in `sampling_params` and nothing on the speculative paths
    /// ever read it, so `stop: ["Two"]` came back with "Two" in the reply.
    #[tokio::test]
    async fn a_callers_stop_sequence_truncates_a_speculative_reply() {
        let exec = executor_with(vec!["Two".to_string()]);
        let decoder = verbatim_decoder(&["One ", "Two ", "Three"]);
        let out = exec
            .finish_speculative(
                exec.request.id,
                vec![0, 1, 2],
                &decoder,
                &HashSet::new(),
                7,
                "length".to_string(),
            )
            .await;
        assert_eq!(out.content, "One ");
        assert_eq!(
            out.matched_stop_sequence.as_deref(),
            Some("Two"),
            "the Anthropic surface reports this as `stop_sequence`"
        );
        assert_eq!(
            out.finish_reason, "stop",
            "a reply ended by a stop sequence did not run out of room"
        );
    }

    /// The stop set a reply is finalised against includes the caller's own.
    /// The standard distributed loop derived only the template's half and
    /// never read `sampling_params.stop` at all, so `stop: ["\n\nHuman:"]`
    /// was ignored on every distributed request — this is the half that made
    /// it one answer for both loops.
    /// A reply as a guessing coordinator writes it: the first token, then each
    /// round until one ends the reply, the finish event, and the finaliser —
    /// streamed or not. Returns what the stream carried, the ids generated,
    /// the finish reason and the finalised reply.
    async fn as_a_coordinator_writes(
        stops: &[&str],
        vocab: &[&str],
        first: u32,
        rounds: &[&[u32]],
        streamed: bool,
    ) -> (Vec<StreamingTokenEvent>, Vec<u32>, String, InferenceOutput) {
        within_a_budget(stops, vocab, first, rounds, streamed, u32::MAX).await
    }

    /// [`as_a_coordinator_writes`] with a token budget, applied after each
    /// round as the n-gram loop applies it.
    async fn within_a_budget(
        stops: &[&str],
        vocab: &[&str],
        first: u32,
        rounds: &[&[u32]],
        streamed: bool,
        max_tokens: u32,
    ) -> (Vec<StreamingTokenEvent>, Vec<u32>, String, InferenceOutput) {
        let exec = executor_with(stops.iter().map(|s| s.to_string()).collect());
        let decoder = verbatim_decoder(vocab);
        let reply_stops = exec.reply_stops().await.to_vec();
        let eos = HashSet::new();
        let (tx, mut rx) = StreamingTokenTx::channel(64);
        let token_tx = streamed.then_some(tx);
        let mut generated = vec![first];
        let mut finish = String::new();
        crate::inference::pipeline::emit_first_streaming_token(
            &exec.partial_reply,
            &token_tx,
            &decoder,
            first,
            &eos,
            &reply_stops,
            &mut finish,
        )
        .await;
        for round in rounds {
            if !finish.is_empty() {
                break;
            }
            crate::inference::pipeline::emit_streaming_batch(
                &exec.partial_reply,
                &token_tx,
                &decoder,
                &mut round.to_vec(),
                &eos,
                &reply_stops,
                &mut generated,
                &mut finish,
            )
            .await;
            crate::inference::pipeline::note_budget_spent(&mut finish, generated.len(), max_tokens);
        }
        if finish.is_empty() {
            finish = "length".to_string();
        }
        crate::inference::pipeline::emit_finish(&exec.partial_reply, &token_tx, &finish).await;
        drop(token_tx);
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        let out = exec
            .finish_speculative(
                exec.request.id,
                generated.clone(),
                &decoder,
                &eos,
                7,
                finish.clone(),
            )
            .await;
        (events, generated, finish, out)
    }

    fn text_of(events: &[StreamingTokenEvent]) -> String {
        events.iter().map(|ev| ev.text.as_str()).collect()
    }

    /// **#544.** A stop completed inside a round ends the reply THERE: the
    /// round's tokens past it are not the reply's, the stream shows only what
    /// precedes the stop — of that token's own text too — and the finish names
    /// the stop. The guessing paths matched a stop only in `finish_speculative`,
    /// so the stream carried the stop and everything after it, and the loop
    /// generated on to the end of the turn.
    #[tokio::test]
    async fn a_stop_completed_inside_a_round_ends_the_reply_there() {
        let vocab = ["One ", "Two Three", " Four", " Five"];
        let (events, generated, finish, out) =
            as_a_coordinator_writes(&["Three"], &vocab, 0, &[&[1, 2], &[3]], true).await;
        assert_eq!(
            generated,
            vec![0, 1],
            "the round is cut after the stop's token"
        );
        assert_eq!(finish, "stop");
        assert_eq!(
            text_of(&events),
            "One Two ",
            "nothing of the stop or past it streams"
        );
        let last = events.last().expect("a finish event");
        assert_eq!(last.finish_reason.as_deref(), Some("stop"));
        assert_eq!(last.matched_stop_sequence.as_deref(), Some("Three"));
        assert_eq!(
            out.content, "One Two ",
            "the unstreamed reply ends where the stream did"
        );
        assert_eq!(out.matched_stop_sequence.as_deref(), Some("Three"));

        let (events, generated, finish, unstreamed) =
            as_a_coordinator_writes(&["Three"], &vocab, 0, &[&[1, 2], &[3]], false).await;
        assert!(events.is_empty());
        assert_eq!(
            generated,
            vec![0, 1],
            "an unstreamed reply stops generating too"
        );
        assert_eq!(finish, "stop");
        assert_eq!(unstreamed.content, out.content);
    }

    /// A stop completed by the budget's LAST token ends the reply `stop`,
    /// streamed and not: the budget never overwrites a reason the round gave.
    /// The n-gram loop set `length` after the round whenever the budget was
    /// spent, so its stream finished `length` beside the matched stop while
    /// the unstreamed reply said `stop` (v0.3.329 pre-release review). A reply
    /// that simply runs out still finishes `length`.
    #[tokio::test]
    async fn a_stop_on_the_budget_s_last_token_still_ends_the_reply_stop() {
        let vocab = ["One ", "Two Three", " Four"];
        for streamed in [true, false] {
            let (events, generated, finish, out) =
                within_a_budget(&["Three"], &vocab, 0, &[&[1]], streamed, 2).await;
            assert_eq!(generated, vec![0, 1], "the budget is spent");
            assert_eq!(finish, "stop", "streamed={streamed}");
            assert_eq!(out.finish_reason, "stop");
            assert_eq!(out.matched_stop_sequence.as_deref(), Some("Three"));
            if streamed {
                let last = events.last().expect("a finish event");
                assert_eq!(last.finish_reason.as_deref(), Some("stop"));
                assert_eq!(last.matched_stop_sequence.as_deref(), Some("Three"));
            }
        }
        let (_, generated, finish, out) =
            within_a_budget(&["Five"], &vocab, 0, &[&[1], &[2]], true, 2).await;
        assert_eq!(generated, vec![0, 1], "no round past the budget");
        assert_eq!(finish, "length");
        assert_eq!(out.finish_reason, "length");
    }

    /// A stop written over two rounds: its first piece went out with the round
    /// before, so the finish names it and the surface drops that piece
    /// (`ReplyEnded::partial_left_behind`, #542) — ending where the
    /// unstreamed reply does. A stop completed by the FIRST token ends the
    /// reply before any round runs.
    #[tokio::test]
    async fn a_stop_written_over_two_rounds_ends_the_stream_where_the_reply_ends() {
        let vocab = ["x = [1, ", "2", ", 3", ", 4]"];
        let (events, generated, finish, out) =
            as_a_coordinator_writes(&["2, 3"], &vocab, 0, &[&[1], &[2, 3], &[3]], true).await;
        assert_eq!(generated, vec![0, 1, 2]);
        assert_eq!(finish, "stop");
        let streamed = text_of(&events);
        assert_eq!(streamed, "x = [1, 2", "the stop's first piece had gone out");
        let stop = events
            .last()
            .and_then(|ev| ev.matched_stop_sequence.as_deref());
        assert_eq!(stop, Some("2, 3"));
        let dropped = crate::inference::ReplyEnded::of(stop).partial_left_behind(&streamed);
        assert_eq!(&streamed[..streamed.len() - dropped], out.content);
        assert_eq!(out.content, "x = [1, ");

        let (events, generated, finish, out) =
            as_a_coordinator_writes(&["x = "], &vocab, 0, &[&[1]], true).await;
        assert_eq!(
            generated,
            vec![0],
            "no round runs after the first token's stop"
        );
        assert_eq!(finish, "stop");
        assert_eq!(text_of(&events), "");
        assert_eq!(out.content, "");
    }

    #[tokio::test]
    async fn the_reply_stop_set_carries_the_callers_own_stops() {
        let exec = executor_with(vec!["\n\nHuman:".to_string()]);
        assert!(
            exec.reply_stops().await.contains(&"\n\nHuman:".to_string()),
            "got {:?}",
            exec.reply_stops().await
        );
    }
}

#[cfg(test)]
mod earlier_replies_tests {
    use super::ngram_lookup_drafts;
    use crate::inference::ngram_lookup::NgramHitSource;
    use crate::inference::owner_replies::{Exposure, OwnerReplies};
    use crate::types::{InferenceRequest, KeepAsked, ModelId, NodeId, RequestedBy, SamplingParams};
    use std::sync::Arc;

    /// #337 in the rounds: where the conversation has no match, a check's
    /// guesses come from the owner's earlier replies — only from one every
    /// peer the check reaches saw, in the form it saw it — and say so.
    #[test]
    fn a_check_with_no_match_here_takes_its_guesses_from_the_owners_earlier_replies() {
        let cfg = crate::config::InferenceConfig {
            ngram_lookup_enabled: true,
            ngram_num_pred_tokens: 8,
            ..Default::default()
        };
        let store = Arc::new(OwnerReplies::default());
        let earlier = store
            .for_the_owner(&InferenceRequest::local(
                ModelId("m".into()),
                Vec::new(),
                SamplingParams::default(),
                true,
                None,
                None,
                None,
                None,
                KeepAsked::Unasked,
                RequestedBy::Owner,
            ))
            .unwrap();
        let (a, b, c) = (NodeId([1; 32]), NodeId([2; 32]), NodeId([3; 32]));
        // A middle peer `a` (hidden states) and a tail `b` (ids).
        let split = Exposure::new([a.clone(), b.clone()], [b.clone()]);
        earlier.keep(&[50, 51, 52, 53, 54, 55, 99], &split);

        // Nothing in the prompt or the reply so far continues [50, 51, 52].
        let (prompt, reply) = ([1, 2, 3, 50], [51, 52]);
        assert_eq!(
            ngram_lookup_drafts(&cfg, &prompt, &reply, 4, Some((&earlier, &split))),
            (vec![53, 54, 55], NgramHitSource::EarlierReply)
        );
        assert_eq!(
            ngram_lookup_drafts(&cfg, &prompt, &reply, 2, Some((&earlier, &split))).0,
            vec![53, 54],
            "capped at the check's guesses"
        );
        assert!(ngram_lookup_drafts(&cfg, &prompt, &reply, 4, None)
            .0
            .is_empty());
        // A check reaching a peer that never saw the reply, or one that would
        // hand the middle peer the guesses' ids (a chained check), guesses
        // nothing from it.
        for shown in [
            Exposure::new([a.clone(), b.clone(), c.clone()], [b.clone()]),
            Exposure::new([a.clone(), b.clone()], [a.clone(), b.clone()]),
        ] {
            assert!(
                ngram_lookup_drafts(&cfg, &prompt, &reply, 4, Some((&earlier, &shown)))
                    .0
                    .is_empty(),
                "{shown:?}"
            );
        }
        // The conversation's own match comes first.
        let (d, from) = ngram_lookup_drafts(
            &cfg,
            &[50, 51, 52, 7, 8],
            &[50, 51, 52],
            4,
            Some((&earlier, &split)),
        );
        assert_eq!(d.first(), Some(&7));
        assert_ne!(from, NgramHitSource::EarlierReply);
    }
}
