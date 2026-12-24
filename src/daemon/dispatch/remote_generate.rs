//! Remote-generate fast path handler.
//!
//! When a peer receives `SwarmMessage::RemoteGenerateRequest`, it owns the
//! entire decode loop for that inference — no per-token round trip back to
//! the coordinator. Tokens are streamed back to the coordinator as
//! `StreamingToken` messages as they are produced by the worker subprocess.
//!
//! Eligibility for this fast path is decided by the coordinator (single-
//! segment pipeline, no TP, no vision, no LoRA, no pipeline sealing). The
//! handler here only has to invoke the worker and shuttle tokens.

/// What a serving node answers when asked to run a model it does not hold.
///
/// One string, named, because the coordinator has to RECOGNISE it: the refusal
/// is the only thing it will ever hear about the request, and it means the
/// holder record that chose this peer is stale. `remote_error_means_missing_shard`
/// matches on it so the claim is retracted, the peer is blacklisted for this
/// request, and the request is retried on another holder — the same handling
/// a mid-pipeline missing-shard error gets. Before it was named, the literal
/// matched nothing on the coordinator and one honest "not me" failed a request
/// four other peers could have served (gotcha #433).
pub(crate) const REMOTE_GENERATE_NOT_HOSTED: &str = "model not hosted on target";

/// What the coordinator is told when this node's worker failed the request.
///
/// Verbatim, as it always was — the coordinator recovers a class from the text
/// (`reclassify_flattened_error`: a memory refusal, a context limit) — with ONE
/// translation: a mixed copy (#156) becomes the peer-facing missing-shards
/// refusal, exactly as `layer_forward` sends it. Raw, it reached the
/// coordinator as a `MixedModelCopy` of ITS OWN: the claim was not retracted
/// (the whole-model path re-picked this node on later plans) and the caller was
/// told "this computer's copy is mixed up" about a computer that was fine
/// (`split_rig.sh mixed`, 2026-10-03). Translated here rather than recognised
/// there, so a coordinator still on an older release reacts correctly too.
///
/// And a second: this node's own swarm-use refusal (`swarm_use` — it shares too
/// little, or runs too far behind, for other computers to run ITS work) says
/// "this computer" and names the fix for its owner. Sent raw, the requester
/// read it as a 500 from this node, blamed it, and showed its own owner advice
/// about another machine (security review, 2026-11-04). It goes as a plain
/// "cannot serve", which bars this node from the request with no penalty.
fn worker_failure_for_the_coordinator(e: &crate::error::SwarmError) -> String {
    if matches!(
        e,
        crate::error::SwarmError::TooFewPartsToUseTheSwarm { .. }
            | crate::error::SwarmError::TooFarBehindToUseTheSwarm { .. }
    ) {
        return crate::error::SwarmError::ServiceUnavailable(
            "this machine cannot reach the other computers this model needs right now".into(),
        )
        .to_string();
    }
    let text = e.to_string();
    let mixed = matches!(e, crate::error::SwarmError::MixedModelCopy(_))
        || matches!(
            crate::error::reclassify_flattened_error(&text),
            Some(crate::error::SwarmError::MixedModelCopy(_))
        );
    if mixed {
        super::layer_forward::sanitize_peer_facing_error(&text)
    } else {
        text
    }
}

use std::sync::Arc;

use tokio::sync::mpsc;

use crate::types::{
    GenerateUsage, ModelId, NetworkCommand, NetworkFinishReason, RemoteGenerateRequest,
    StreamingToken,
};

use super::super::state::SharedState;

/// Handle an inbound `RemoteGenerateRequest`. Returns immediately — the
/// decode loop runs in a spawned task so the dispatch loop doesn't block.
/// How many times a terminal frame is sent.
///
/// The last token of a reply — the one carrying `finish_reason`, whether that
/// is "stop" or a precise refusal — is a single fire-and-forget send like every
/// other token, and losing it is far more costly than losing a content token.
/// The coordinator does not learn that the request ended; it waits out its whole
/// deadline and then reports that the peer went silent. A tester saw exactly
/// that: their node refused a request immediately and twice, with the memory
/// figures in the message, and the caller waited 143 seconds and was told the
/// machine may have gone offline.
///
/// Repeating it is safe because the receiver is idempotent here: the stream
/// reassembler keys content tokens by id and recording the total twice is the
/// same as recording it once, and a copy arriving after the coordinator has
/// finished finds no channel and is dropped.
const TERMINAL_TOKEN_SENDS: usize = 3;

/// Compile-time invariants on the two constants above.
///
/// A single send is what made a precise refusal arrive as a 143-second silence,
/// and repeats with no gap between them share the fate of whatever dropped the
/// first — so both properties have to hold, and neither is worth a runtime test
/// when the compiler can refuse the build instead. The upper bounds keep this
/// cheap: it rides on every completed request, so the added traffic and the
/// longest tail both stay small, and the repeats finish well inside any
/// coordinator deadline.
const _: () = {
    assert!(TERMINAL_TOKEN_SENDS > 1);
    assert!(TERMINAL_TOKEN_SENDS <= 5);
    assert!(TERMINAL_TOKEN_RETRY_MS > 0);
    assert!((TERMINAL_TOKEN_SENDS as u64 - 1) * TERMINAL_TOKEN_RETRY_MS <= 2_000);
};

/// Gap between terminal-frame repeats. Spread out rather than back to back,
/// because three copies down the same path in the same instant share the fate
/// of whatever dropped the first.
const TERMINAL_TOKEN_RETRY_MS: u64 = 250;

/// Send a terminal frame more than once, in the background.
///
/// The first send is on the caller's path so a channel failure is still
/// reported where it happens; the repeats are spawned so a serving node never
/// waits on them.
fn resend_terminal_token(
    network_tx: mpsc::Sender<NetworkCommand>,
    target_peer_bytes: Vec<u8>,
    token: swarmllm_types::StreamingToken,
) {
    tokio::spawn(async move {
        for _ in 1..TERMINAL_TOKEN_SENDS {
            tokio::time::sleep(std::time::Duration::from_millis(TERMINAL_TOKEN_RETRY_MS)).await;
            if network_tx
                .send(NetworkCommand::SendStreamingToken {
                    target_peer_bytes: target_peer_bytes.clone(),
                    token: token.clone(),
                })
                .await
                .is_err()
            {
                return;
            }
        }
    });
}

/// Tell the coordinator this node will not run its request, and why.
///
/// A refusal is the frame most worth repeating: it is the ONLY thing the
/// coordinator will ever hear about this request, and losing it turns an
/// immediate, precise "I cannot serve this" into a silence the caller waits out
/// and then blames on the peer going offline.
async fn send_refusal(
    network_tx: &mpsc::Sender<NetworkCommand>,
    sender_bytes: Vec<u8>,
    request_id: uuid::Uuid,
    reason: String,
) {
    let refusal = StreamingToken {
        request_id,
        token_id: 0,
        finish_reason: Some(NetworkFinishReason::Error(reason)),
        text: String::new(),
        usage: None,
        matched_stop_sequence: None,
        logprob: None,
        reply_ids: None,
    };
    resend_terminal_token(network_tx.clone(), sender_bytes.clone(), refusal.clone());
    if let Err(e) = network_tx
        .send(NetworkCommand::SendStreamingToken {
            target_peer_bytes: sender_bytes,
            token: refusal,
        })
        .await
    {
        tracing::error!(
            %request_id,
            error = %e,
            "DIAG: could not queue the rejection back to the coordinator — it will \
             see a silent timeout instead of a reason"
        );
    }
}

/// Refuse a request the dispatcher's admission caps turned away, without
/// waiting: the dispatch loop must never block on a send.
///
/// Copies only the address and the id, so a refused request's prompt is freed
/// at once rather than held until the refusal is queued.
pub(super) fn refuse_request(
    network_tx: mpsc::Sender<NetworkCommand>,
    req: &RemoteGenerateRequest,
    reason: String,
) {
    let Some(sender_bytes) = req.sender_peer_bytes.clone() else {
        tracing::warn!(
            request_id = %req.request_id,
            "refused RemoteGenerateRequest has no sender to answer"
        );
        return;
    };
    let request_id = req.request_id;
    tokio::spawn(async move {
        send_refusal(&network_tx, sender_bytes, request_id, reason).await;
    });
}

/// The sampling a peer handed this node, as this node will run it — the one
/// reading both receivers ask (a whole model, a delegated split): clamped to
/// the door's ranges (`api::clamp_peer_sampling`, gotcha #96), with what holds
/// the reply's draws rejoined (#587) — the grammar settled again HERE
/// (`reply_grammar::settle_from_a_peer`: our compiler options, our bounds) and
/// the scratchpad budget kept only where it binds, below the clamped
/// `max_tokens`, as the door sets it. Sent only by a peer that saw
/// `features::HELD_DRAW` advertised.
fn sampling_as_handed(req: &mut RemoteGenerateRequest) {
    crate::api::clamp_peer_sampling(&mut req.sampling);
    req.sampling.reply_grammar = req
        .reply_grammar
        .take()
        .and_then(crate::inference::reply_grammar::settle_from_a_peer);
    req.sampling.scratchpad_budget = req
        .scratchpad_budget
        .take()
        .filter(|budget| *budget < req.sampling.max_tokens);
}

pub(super) async fn handle_remote_generate_request(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut req: RemoteGenerateRequest,
) {
    let sender_bytes: Vec<u8> = match req.sender_peer_bytes.as_ref() {
        Some(b) => b.clone(),
        None => {
            tracing::warn!(
                request_id = %req.request_id,
                "RemoteGenerateRequest missing sender_peer_bytes — dropping"
            );
            return;
        }
    };

    let request_id = req.request_id;
    let model_id = req.model_id.clone();
    let layer_range = req.layer_range;
    // Serving-side accounting starts here. This path — not `layer_forward` — is
    // how a single-segment request is served, i.e. the common case, so without
    // it a node doing all its work through the fast path reports contributing
    // nothing at all.
    let serve_start = std::time::Instant::now();

    // SEC: clamp peer-supplied sampling params before they reach the worker.
    // The local API path runs `build_sampling_params` which clamps everything;
    // RemoteGenerateRequest arrives over the wire from peers and bypasses
    // that. Without this clamp a malicious peer can pin a worker for hours
    // with `max_tokens = u32::MAX`, or NaN-poison `temperature/top_p`.
    sampling_as_handed(&mut req);

    tracing::info!(
        %request_id,
        model = %model_id,
        layer_range = ?layer_range,
        prompt_len = req.prompt.len(),
        max_tokens = req.sampling.max_tokens,
        "handling RemoteGenerateRequest — running full decode locally"
    );

    // Verify the model is hosted here. The coordinator is responsible for
    // picking a valid holder, but double-check to avoid spawning a worker
    // for a model we don't have shards for.
    if !can_serve_layer_range(&shared_state, &model_id, layer_range) {
        tracing::warn!(
            %request_id,
            model = %model_id,
            "RemoteGenerateRequest for a layer range this node cannot serve — sending error"
        );
        send_refusal(
            &network_tx,
            sender_bytes,
            request_id,
            REMOTE_GENERATE_NOT_HOSTED.into(),
        )
        .await;
        return;
    }

    // Demand this node may gossip: a peer's request, never the owner's (#389 (a)).
    // The sender is authenticated, so it is also whose tab this goes on.
    let requester = crate::network::transport::node_id_of_peer_bytes(&sender_bytes);
    shared_state.note_request_served_for_a_peer(
        request_id,
        &model_id,
        requester.as_ref(),
        requester.as_ref(),
    );

    // Keep what this reply sends, so the coordinator can ask for a token that
    // never arrived (gotcha #438). Retained for every requester, whether or
    // not it advertises `RESEND_TOKENS` — an older one never asks, and the
    // cost is a few KB per reply for `RETAINED_REPLY_TTL`.
    shared_state
        .retained_replies
        .start(request_id, sender_bytes.clone());

    // The requester asked to be told how far its prompt has been read while
    // no token has come (#430): its first-token wait then lasts as long as
    // the read keeps moving. Reported only to a requester advertising the
    // reports, until the reply ends.
    let progress_reported = (req.wants_prompt_progress
        && requester.as_ref().is_some_and(|r| {
            shared_state.peer_advertises_feature(r, crate::types::features::PROMPT_PROGRESS)
        }))
    .then(|| {
        crate::daemon::state::prompt_progress::ProgressTargets::start(
            &shared_state,
            request_id,
            sender_bytes.clone(),
        )
    })
    .flatten();

    let asked = crate::daemon::state::WorkAsked {
        request_id,
        model_id: model_id.clone(),
        layers: layer_range,
        of_layers: layer_range.1,
        part: crate::daemon::state::PartServed::Whole,
        asked_by: requester.clone(),
    };
    // Channel from the worker (via ModelProcessPool::generate) → the network
    // forwarding task below. Must be bounded to apply back-pressure if the
    // network can't keep up.
    let (token_tx, token_rx) = crate::inference::router::StreamingTokenTx::channel(64);

    // Spawn the generate call. It holds the model worker's socket lock only
    // while it sends the request (`ModelProcessPool::generate`); the worker
    // batches another request for the same model beside it, a step at a time —
    // except behind a reply it diverted to guess alone, which owns its loop to
    // the end (`model_worker::diverts_to_guess`, FUTURE_WORK #624). Same as the
    // local-API Generate path.
    let pool = shared_state.model_process_pool.clone();
    let layer_range_u32 = (layer_range.0, layer_range.1);
    // Mark the model as in-use-for-a-peer for the whole generate. Without this
    // the idle-VRAM unload sees only `active_pipelines` — which covers requests
    // this node ORIGINATED — and will happily kill the worker mid-answer on a
    // node that does nothing but serve (caught by soak, 2026-07-28).
    let serving_guard = crate::daemon::state::ServingGuard::new(&shared_state, model_id.clone());
    // A peer's request: served within the contribution level, and the peer
    // its connection proved — a model only it used a moment ago gives this one
    // its card at once (#553).
    let asked_by = crate::inference::process_pool::Requester::from_peer(requester.clone());
    // Run whole here, it guesses with a small sibling held here (#541).
    let sibling_drafter =
        crate::inference::pipeline::beside_a_whole_model(&shared_state, &model_id, asked_by);
    let gen_fut = tokio::spawn(async move {
        let _serving_guard = serving_guard;
        let _progress_reported = progress_reported;
        // Read off the prompt the coordinator rendered. Only this node's own
        // record of the reply reads it: the coordinator finalises the reply
        // from the raw tokens, with its own verdict (#392).
        let opened = crate::inference::PromptOpened::of(&req.prompt);
        pool.generate(
            &model_id,
            layer_range_u32,
            req.prompt,
            req.sampling,
            request_id,
            asked_by,
            crate::types::RequestedBy::NotTheOwner,
            // A request its caller kept on THEIR computer never reaches this
            // one, so a peer's request carries no such instruction (#251 (2b)).
            crate::types::KeepAsked::Unasked,
            req.session_id,
            Some(token_tx),
            opened,
            // A peer's prompt arrives rendered, its tools inside it: nothing
            // says its next turn comes back here, so the card rests (#522).
            crate::inference::worker_ipc::AfterTheReply::Rest,
            sibling_drafter,
        )
        .await
    });
    stream_reply_to_requester(
        shared_state,
        network_tx,
        request_id,
        sender_bytes,
        token_rx,
        gen_fut,
        asked,
        serve_start,
        // A whole model run here: its requester sends no guesses.
        None,
    )
    .await;
}

/// Stream a reply this node produces FOR A PEER back to it, then its one
/// authoritative terminal frame, and account for the work.
///
/// Shared by the two kinds of hand-off — a whole model run here
/// (`handle_remote_generate_request`) and a split led here
/// (`handle_delegated_split`) — so the requester sees one reply protocol
/// whichever it asked for: content tokens numbered in order, every one
/// retained for a resend, a terminal frame carrying the content-token count
/// and usage, sent more than once. `gen_fut` is the reply's producer; aborting
/// it is how an inbound `CancelInference` stops it. `guess_slot` is the slot
/// `handle_delegated_split` opened for this reply, handed over and never
/// looked up by `request_id` — the requester chose that id (#318).
#[allow(clippy::too_many_arguments)]
async fn stream_reply_to_requester(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    request_id: uuid::Uuid,
    sender_bytes: Vec<u8>,
    mut token_rx: crate::inference::router::StreamingTokenRx,
    gen_fut: tokio::task::JoinHandle<
        Result<crate::inference::router::InferenceOutput, crate::error::SwarmError>,
    >,
    asked: crate::daemon::state::WorkAsked,
    serve_start: std::time::Instant,
    guess_slot: Option<Arc<crate::daemon::state::requester_guesses::GuessSlot>>,
) {
    // What the owner is shown of it, from here to this function's end (#748).
    let _shown = shared_state.peer_work_begins(&asked);
    // Register the abort handle so an inbound `SwarmMessage::CancelInference`
    // can stop this decode before it streams more wasted tokens back to the
    // originator. The map entry is removed below once the decode completes
    // naturally (or after abort fires).
    shared_state
        .inbound_generate_aborts
        .insert(request_id, (gen_fut.abort_handle(), sender_bytes.clone()));
    // The originator owns the conversation here (#512): its cancel, and only
    // its, ends it — while the decode runs and after, when its end-of-request
    // release drops the worker's cache (#238).
    let originator = crate::network::transport::node_id_of_peer_bytes(&sender_bytes);
    if let Some(originator) = &originator {
        shared_state.request_owners.note_forward(
            request_id,
            originator.clone(),
            originator,
            std::time::Instant::now(),
        );
    }

    // Forward each token back to the coordinator as a `StreamingToken`.
    // Skip the "done" event emitted by `ModelProcessPool::generate` at the
    // end — the `gen_fut.await` path below emits ONE authoritative done
    // token with full usage info. Emitting both caused double-done on the
    // coordinator, which stopped at the first (usage-less) one.
    let forward_net_tx = network_tx.clone();
    let forward_sender = sender_bytes.clone();
    // Sequence number for the reply stream. Every token is an independent
    // request_response send — one substream each — so the network gives NO
    // ordering guarantee between them, and the coordinator used to stop at
    // whichever token carrying a finish_reason arrived first, discarding
    // anything still in flight. On a LAN the race is too narrow to see; at
    // 6s RTT it truncated most replies (observed 2026-08-09 against a peer
    // in another country: the same 2-token answer arrived as "", "ch" and
    // "Cherry" on successive attempts).
    //
    // `token_id` has been on the wire since the type was introduced and was
    // hardcoded to 0 at every send site. Filling it in is additive: a
    // coordinator too old to look at it is unaffected, and a new coordinator
    // treats an all-zero stream as unsequenced and behaves exactly as before.
    let stream_seq = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let forward_seq = stream_seq.clone();
    let retain_state = shared_state.clone();
    // How the reply's writer guessed ahead, told when its worker finishes and
    // carried by the last frame (`GenerateUsage::how_guessed`). Taken before
    // the receiver moves into the task below.
    let how_guessed = token_rx.how_guessed();
    // A requester that guesses for a split led here is sent the reply's token
    // ids beside its text (#318): its drafter reads ids, and the loop leading
    // the reply records them in the slot before it emits each token.
    let forward_task = tokio::spawn(async move {
        while let Some(evt) = token_rx.recv().await {
            // Skip events that carry a `finish_reason` — those are the
            // generate loop's end-of-stream marker, not real tokens. The
            // final-done path (gen_result) emits the authoritative done
            // with usage info.
            if evt.finish_reason.is_some() {
                continue;
            }
            if evt.text.is_empty() {
                continue;
            }
            let token = StreamingToken {
                request_id,
                token_id: forward_seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                finish_reason: None,
                text: evt.text,
                usage: None,
                matched_stop_sequence: None,
                logprob: None,
                reply_ids: guess_slot.as_ref().and_then(|slot| slot.take_unsent()),
            };
            retain_state
                .metrics
                .work_for_others
                .wrote(&request_id, token.token_id.saturating_add(1));
            // Remembered BEFORE it is queued, so an ask that races the send
            // still finds it.
            retain_state.retained_replies.push(request_id, &token);
            tracing::debug!(
                %request_id,
                token_id = token.token_id,
                bytes = token.text.len(),
                "DIAG: hand-off reply token queued for the requester"
            );
            if forward_net_tx
                .send(NetworkCommand::SendStreamingToken {
                    target_peer_bytes: forward_sender.clone(),
                    token,
                })
                .await
                .is_err()
            {
                tracing::debug!(%request_id, "network channel closed — stopping forward task");
                break;
            }
        }
    });

    // Wait for the decode to complete, then emit a final "done" token with
    // usage info. If the generate call errored, emit an Error finish token.
    let gen_result = gen_fut.await;
    let _ = forward_task.await;
    // Drop the abort handle now that the decode has exited. A late
    // CancelInference for this request_id becomes a no-op (the entry is gone).
    shared_state.inbound_generate_aborts.remove(&request_id);
    // Noted again as the reply ends: the originator's end-of-request release
    // comes seconds after it, however long the decode ran (#512).
    if let Some(originator) = &originator {
        shared_state.request_owners.note_forward(
            request_id,
            originator.clone(),
            originator,
            std::time::Instant::now(),
        );
    }
    // Count the work regardless of outcome: time and layers were spent either
    // way, and an operator asking "is my node contributing" wants the truth
    // about effort, not only about successes. Bill only for tokens we can
    // evidence, though — a failed decode falls back to the 1-token floor rather
    // than guessing from the requested `max_tokens`, which the peer chose.
    let served_tokens = match gen_result {
        Ok(Ok(ref out)) => out.prompt_tokens.saturating_add(out.completion_tokens),
        _ => 1,
    };
    let moved = {
        use crate::daemon::state::{Moved, Outcome};
        let (prompt_tokens, reply_tokens, outcome) = match gen_result {
            Ok(Ok(ref out)) => (out.prompt_tokens, out.completion_tokens, Outcome::Done),
            Err(ref e) if e.is_cancelled() => (0, 0, Outcome::Stopped),
            _ => (0, 0, Outcome::Failed),
        };
        Moved::Over {
            prompt_tokens,
            reply_tokens,
            outcome,
        }
    };
    shared_state.record_peer_serve(crate::daemon::state::PeerServe {
        kind: crate::daemon::state::ServeKind::WholeRequest,
        job: asked,
        moved,
        elapsed_ms: serve_start.elapsed().as_millis() as u64,
        // The fast path streams tokens rather than returning activations, so
        // there are no activation bytes to attribute.
        activation_bytes: 0,
        tokens: served_tokens,
    });

    // The done token carries how many content tokens were sent, so the
    // coordinator can tell "the stream ended" from "the end overtook tokens
    // still in flight". `forward_task` has been awaited above, so every send
    // has been queued and the counter is final.
    let streamed_count = stream_seq.load(std::sync::atomic::Ordering::Relaxed);
    tracing::debug!(
        %request_id,
        streamed_count,
        "DIAG: remote-generate stream complete — done token carries the content-token count"
    );

    let final_token = match gen_result {
        Ok(Ok(out)) => StreamingToken {
            request_id,
            token_id: streamed_count,
            finish_reason: Some(match out.finish_reason.as_str() {
                "stop" => NetworkFinishReason::Stop,
                "length" => NetworkFinishReason::MaxTokens,
                other => NetworkFinishReason::Error(other.to_string()),
            }),
            text: String::new(),
            usage: Some(GenerateUsage {
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.completion_tokens,
                cached_prompt_tokens: out.cached_prompt_tokens,
                how_guessed: how_guessed.get(),
            }),
            matched_stop_sequence: out.matched_stop_sequence,
            logprob: None,
            reply_ids: None,
        },
        Ok(Err(e)) => {
            tracing::warn!(%request_id, error = %e, "remote-generate worker error");
            StreamingToken {
                request_id,
                token_id: streamed_count,
                finish_reason: Some(NetworkFinishReason::Error(
                    worker_failure_for_the_coordinator(&e),
                )),
                text: String::new(),
                usage: None,
                matched_stop_sequence: None,
                logprob: None,
                reply_ids: None,
            }
        }
        Err(e) => {
            let words = ended_reply_words(
                e.is_cancelled(),
                shared_state.running_peer_work_stops_now(),
                &e,
            );
            tracing::warn!(%request_id, error = %e, told = %words, "remote-generate task join failed");
            StreamingToken {
                request_id,
                token_id: streamed_count,
                finish_reason: Some(NetworkFinishReason::Error(words)),
                text: String::new(),
                usage: None,
                matched_stop_sequence: None,
                logprob: None,
                reply_ids: None,
            }
        }
    };
    // Do NOT discard this result. Everything above is careful to send a reason
    // back for every failure mode, but that is worthless if the reply itself is
    // dropped: the coordinator then sees "peer never acknowledged" and the
    // serving node's log shows a completed request. That asymmetry is what made
    // an external tester's serving-side failures undiagnosable across several
    // rounds — from the outside it was indistinguishable from a routing bug on
    // the requester.
    let was_error = matches!(
        final_token.finish_reason,
        Some(NetworkFinishReason::Error(_))
    );
    shared_state
        .retained_replies
        .finish(request_id, &final_token);
    let terminal_copy = final_token.clone();
    let terminal_target = sender_bytes.clone();
    if let Err(e) = network_tx
        .send(NetworkCommand::SendStreamingToken {
            target_peer_bytes: sender_bytes,
            token: final_token,
        })
        .await
    {
        tracing::error!(
            %request_id,
            error = %e,
            was_error_reply = was_error,
            "DIAG: could not queue the final token back to the coordinator — it will \
             time out with no reason. This node served the request; the reply is what \
             was lost"
        );
        return;
    }
    // Losing THIS frame is the expensive one: the coordinator does not learn the
    // request ended and waits out its whole deadline before reporting the peer
    // silent. Send it more than once.
    resend_terminal_token(network_tx, terminal_target, terminal_copy);
}

/// What the requester is told when the task writing its reply ended without
/// an answer. A reply this node ended because the computer must cool down
/// (`SharedState::stop_running_peer_work`, #440) is said in the cooling
/// words — "Service unavailable", which the coordinator continues elsewhere
/// from what it received (`router::continuation_after`) with nobody charged
/// — and never as a bare cancellation. Read off the hold that ended it: a
/// `CancelInference` from the requester itself while the stop holds gets the
/// same words, which nobody is waiting for any more.
fn ended_reply_words(
    cancelled: bool,
    running_work_stops: bool,
    e: &dyn std::fmt::Display,
) -> String {
    if cancelled && running_work_stops {
        super::heat_stop_refusal()
    } else {
        format!("task join: {e}")
    }
}

/// What a node answers when asked to LEAD a split of a model whose first
/// layers it does not hold.
///
/// Deliberately not [`REMOTE_GENERATE_NOT_HOSTED`]: that one tells the
/// requester its holder record is stale, and the requester retracts the claim
/// and bars this node — wrong for a node that still holds, and serves, the
/// middle or the end of the model. Any refusal of a delegated split reaches
/// the requester before a single token, and it then runs its own plan.
pub(crate) const DELEGATED_SPLIT_NOT_LED: &str =
    "this node cannot lead a split of that model: it does not hold its first layers";

/// A delegated split whose carried route this node will not plan under
/// (`route_override::led_override`, #318 (b)). Like [`DELEGATED_SPLIT_NOT_LED`],
/// it reaches the requester before any token, and the requester runs its own
/// plan.
pub(crate) const DELEGATED_SPLIT_ROUTE_REFUSED: &str =
    "this node cannot lead that split under the route it came with";

/// Sets a request's cancel flag when dropped — on an abort as much as on
/// completion.
///
/// The router runs a delegated request in its own task, so aborting the task
/// that WAITS on it (what `CancelInference` does) stops nothing by itself; the
/// flag is what the router's decode loops check between steps.
struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Handle an inbound `RemoteGenerateRequest` carrying `delegation`: LEAD a
/// split of the model for the peer that asked, and stream the reply back
/// (`docs/FUTURE_WORK.md` #143).
///
/// The requester holds none of the model; its own plan named this node for
/// the first layers. Run there, every token costs the requester's round trip
/// to the head AND the tail's back to it; run here, it costs only this node's
/// round trips to the rest of the plan, which it chooses among ITS peers —
/// and every path this node's router has (chaining, n-gram and drafter
/// speculation, the continuous stream, failover) applies, since to the router
/// this is an ordinary request. Petals keeps the client in the loop so it can
/// replay a failed server's input history; here the replay moves with the
/// loop, to this node, and only the loss of THIS node mid-reply is the
/// requester's to report — as with a whole model handed to one peer.
///
/// Planned under `RoutePlanOverride::lead_here`: the first segment stays here
/// and nothing is handed on, so the requester's trust bar — it chose this node
/// to read the prompt — holds for the whole plan. Served as the swarm's work
/// (`pipeline::worker_requester`), within the contribution level.
pub(super) async fn handle_delegated_split(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    router_tx: mpsc::Sender<crate::inference::router::RouterCommand>,
    mut req: RemoteGenerateRequest,
) {
    let Some(sender_bytes) = req.sender_peer_bytes.clone() else {
        tracing::warn!(
            request_id = %req.request_id,
            "delegated split missing sender_peer_bytes — dropping"
        );
        return;
    };
    let Some(delegation) = req.delegation.take() else {
        return;
    };
    let request_id = req.request_id;
    let model_id = req.model_id.clone();
    let layer_range = req.layer_range;
    let serve_start = std::time::Instant::now();
    // The same clamp as the whole-model path: these parameters came off the
    // wire and bypass the API's own `build_sampling_params`.
    sampling_as_handed(&mut req);

    tracing::info!(
        %request_id,
        model = %model_id,
        messages = delegation.messages.len(),
        max_tokens = req.sampling.max_tokens,
        "handling a delegated split — leading the plan here"
    );

    if !can_lead_a_split(&shared_state, &model_id) {
        tracing::warn!(
            %request_id,
            model = %model_id,
            "delegated split for a model whose first layers this node does not hold — refusing"
        );
        send_refusal(
            &network_tx,
            sender_bytes,
            request_id,
            DELEGATED_SPLIT_NOT_LED.into(),
        )
        .await;
        return;
    }

    // Lead it here, under what the requester asked for, read from this side
    // (#318 (b)). A route it could not have planned is declined, and the
    // requester leads the plan it has.
    let requester = crate::network::transport::node_id_of_peer_bytes(&sender_bytes);
    let route_carried = delegation.route.is_some();
    let route = match requester.as_ref().map(|requester| {
        crate::inference::route_override::led_override(
            delegation.route.as_ref(),
            shared_state.identity.node_id(),
            requester,
        )
    }) {
        Some(Ok(route)) => route,
        refused => {
            let why = match refused {
                Some(Err(why)) => why,
                _ => "its sender is not a node id",
            };
            tracing::warn!(%request_id, why, "delegated split: refusing the route it came with");
            send_refusal(
                &network_tx,
                sender_bytes,
                request_id,
                format!("{DELEGATED_SPLIT_ROUTE_REFUSED}: {why}"),
            )
            .await;
            return;
        }
    };

    let (mut messages, pictures) = (delegation.messages, delegation.pictures);
    if !pictures.is_empty() {
        let width = shared_state
            .gguf_meta_for(&model_id)
            .map(|meta| meta.embedding_length);
        // Unpacking megabytes is no work for a thread other requests wait on.
        let put = tokio::task::spawn_blocking(move || {
            put_the_pictures_back(&mut messages, pictures, width).map(|()| messages)
        })
        .await
        .unwrap_or_else(|e| Err(crate::error::SwarmError::Internal(format!("pictures: {e}"))));
        messages = match put {
            Ok(messages) => messages,
            Err(e) => {
                tracing::warn!(%request_id, error = %e, "delegated split: refusing the pictures it came with");
                send_refusal(&network_tx, sender_bytes, request_id, e.to_string()).await;
                return;
            }
        };
    }

    // Demand this node may gossip: a peer's request, never the owner's (#389 (a)).
    // The sender is authenticated, so it is also whose tab this goes on.
    shared_state.note_request_served_for_a_peer(
        request_id,
        &model_id,
        requester.as_ref(),
        requester.as_ref(),
    );

    shared_state
        .retained_replies
        .start(request_id, sender_bytes.clone());

    let asked = crate::daemon::state::WorkAsked {
        request_id,
        model_id: model_id.clone(),
        layers: layer_range,
        of_layers: layer_range.1,
        part: crate::daemon::state::PartServed::Leads,
        asked_by: requester.clone(),
    };
    let (token_tx, token_rx) = crate::inference::router::StreamingTokenTx::channel(64);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    // A fresh id: this is THIS node's request now, with its own plan, its own
    // forwards and its own retries, and nothing of it may be confused with
    // the requester's id (which still names the reply on the wire).
    let mut request = crate::types::InferenceRequest::local(
        model_id,
        messages,
        req.sampling,
        true,
        req.session_id,
        None,
        delegation.tools,
        // The requester's caller's template variables (#391), rendered here
        // as its own router would have.
        delegation.template_vars,
        // A peer's request: one its caller kept on their computer never
        // reaches this one (#251 (2b)).
        crate::types::KeepAsked::Unasked,
        // A peer's reply: never copied from, or kept with, the owner's (#337).
        crate::types::RequestedBy::NotTheOwner,
    );
    request.cancel = Some(cancel.clone());
    request.route_override = Some(route);
    let led_id = request.id;
    // The requester asked to be told how far its prompt has been read (#430):
    // a split led here reads it in pieces through every machine of the chain,
    // and a piece the chain's LAST segment has answered has been read by every
    // layer — reported from those answers only (`ReadBy::Chain`,
    // `pipeline::prompt_chunks`), under the requester's id, until the reply
    // ends. A pass not read in pieces sends nothing, and the requester waits
    // as it did before.
    let progress_reported = (req.wants_prompt_progress
        && requester.as_ref().is_some_and(|r| {
            shared_state.peer_advertises_feature(r, crate::types::features::PROMPT_PROGRESS)
        }))
    .then(|| {
        crate::daemon::state::prompt_progress::ProgressTargets::start_led(
            &shared_state,
            led_id,
            request_id,
            sender_bytes.clone(),
        )
    })
    .flatten();
    // Open while the reply runs, on every way it ends (the guard drops with
    // this handler, aborted or not). None where the requester's id is already
    // open here, or where this node's owner turned speculation off — checking
    // guesses costs this machine and its peers rows. Either way the reply goes
    // on without guesses, and its first token reaches the requester without
    // ids, which stops its drafting (`GuessingAhead::hear`).
    let guesses_asked = delegation.guesses.is_some();
    let takes_guesses =
        crate::daemon::state::requester_guesses::takes_guesses(&shared_state.cfg().inference);
    let guess_slot = delegation
        .guesses
        .filter(|_| takes_guesses)
        .and_then(|asked| {
            shared_state
                .requester_guesses
                .open(request_id, led_id, sender_bytes.clone(), asked)
        });
    tracing::info!(
        %request_id,
        %led_id,
        guesses_asked,
        guesses_taken = guess_slot.is_some(),
        route_carried,
        "delegated split: submitted to this node's router"
    );
    let gen_fut = tokio::spawn(async move {
        let _cancel_on_drop = CancelOnDrop(cancel);
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        router_tx
            .send(crate::inference::router::RouterCommand::StreamSubmit {
                request,
                result_tx,
                token_tx,
            })
            .await
            .map_err(|_| {
                crate::error::SwarmError::ServiceUnavailable("Router unavailable".into())
            })?;
        result_rx.await.map_err(|_| {
            crate::error::SwarmError::Internal(
                "the router ended a delegated split without answering".into(),
            )
        })?
    });

    stream_reply_to_requester(
        shared_state,
        network_tx,
        request_id,
        sender_bytes,
        token_rx,
        gen_fut,
        asked,
        serve_start,
        guess_slot.as_ref().map(|open| open.slot().clone()),
    )
    .await;
    drop(guess_slot);
    drop(progress_reported);
}

/// A message holds one or two pictures of the smallest reader's rows; thousands of
/// a few bytes each, which inflate to megabytes, are nobody's conversation.
const MOST_PICTURES_TAKEN: usize = 16;

/// The pictures a conversation was handed over with, back in the turns they belong
/// to (#741), each checked as rows another computer sent are — every turn and every
/// stated size before the first is unpacked. Refused, all of it, when one names a
/// turn that is not there or is not this model's: read without it, the model would
/// describe a picture it was never shown.
fn put_the_pictures_back(
    messages: &mut [crate::types::ChatMessage],
    pictures: Vec<crate::types::PictureRows>,
    width: Option<usize>,
) -> Result<(), crate::error::SwarmError> {
    use base64::Engine;
    if pictures.len() > MOST_PICTURES_TAKEN {
        return Err(crate::error::SwarmError::Validation(format!(
            "{} pictures in one conversation, more than the {MOST_PICTURES_TAKEN} read here",
            pictures.len()
        )));
    }
    use crate::inference::pipeline;
    let refused = |why: &str| Err(crate::error::SwarmError::Validation(why.into()));
    if width.is_none() {
        return refused("this computer does not know how wide this model's rows are");
    }
    let mut taken = Vec::with_capacity(pictures.len());
    let mut unpacked = 0usize;
    for picture in pictures {
        let turn = picture.turn as usize;
        if turn >= messages.len() {
            return refused("a picture of no turn that was sent");
        }
        let rows = base64::engine::general_purpose::STANDARD
            .decode(&picture.rows)
            .map_err(|e| crate::error::SwarmError::Validation(format!("a picture's rows: {e}")))?;
        unpacked = unpacked.saturating_add(pipeline::rows_bytes_as_stated(&rows, width)?);
        if unpacked > pipeline::MOST_ROWS_BYTES_HANDED_OVER {
            return refused("more picture than one conversation hands over");
        }
        taken.push((turn, rows));
    }
    for (turn, rows) in taken {
        let rows = pipeline::rows_as_taken_in(&rows, width)?;
        messages[turn].images.push(crate::types::ImageData {
            rgb_bytes: Vec::new(),
            width: 0,
            height: 0,
            rows: Some(Arc::new(rows)),
        });
    }
    Ok(())
}

/// May this node lead a split of `model_id` — does it hold the model's first
/// layers? The head of any plan must embed the prompt, and only a node holding
/// layer 0 can.
fn can_lead_a_split(shared_state: &SharedState, model_id: &ModelId) -> bool {
    let Some(manifest) = shared_state.model_registry.get_manifest(model_id) else {
        return false;
    };
    let Some(first) = manifest.shards.iter().find(|s| s.index == 0) else {
        return false;
    };
    can_serve_layer_range(shared_state, model_id, (0, first.layer_range.1))
}

/// Can this node run `layer_range` of `model_id` on its own?
///
/// **Knowing about a model is not the same as being able to run it.** This
/// previously answered "is there a manifest on disk", which is true for a node
/// holding a SINGLE shard — every holder needs the manifest. A peer's
/// whole-model `RemoteGenerateRequest` was then accepted by a node holding only
/// part of the model, and the worker was asked for a full decode over a shard
/// window that does not start at layer 0. Nothing embeds in that case (the
/// embedding table is only loaded for a first segment), so raw token ids reach
/// the first attention block and it fails with a shape mismatch —
/// `attn_norm: shape mismatch in rms-norm [1, 128] [3072]`, where 128 is the
/// prefill chunk size and 3072 the hidden size. Reported externally 2026-07-27.
///
/// Refusing here is the right answer: the caller already handles the rejection
/// by sending an error back, and will pick another holder.
fn can_serve_layer_range(
    shared_state: &SharedState,
    model_id: &ModelId,
    layer_range: (u32, u32),
) -> bool {
    let Some(manifest) = shared_state.model_registry.get_manifest(model_id) else {
        // No manifest at all — we genuinely do not know this model.
        return false;
    };

    // An empty or inverted range is not something we can satisfy.
    if layer_range.0 >= layer_range.1 {
        return false;
    }

    // The parts the loader will find whole — what `check_and_load_model`
    // loads from (#334 (1)): this copy took a 9%-short file and a part being
    // downloaded again.
    let local_shard_indices = shared_state.parts_servable_here(&manifest);
    if local_shard_indices.is_empty() {
        return false;
    }

    // Whole model present — any range within it is servable.
    if local_shard_indices.len() == manifest.shard_count as usize {
        return layer_range.1 as usize <= manifest.num_layers as usize;
    }

    // Otherwise the requested span must sit entirely inside one contiguous
    // range we actually hold.
    let covered = crate::inference::split::available_layer_ranges_from_manifest(
        &manifest,
        &local_shard_indices,
    );
    range_is_covered(&covered, (layer_range.0 as usize, layer_range.1 as usize))
}

/// Is `want` contained in ONE of the contiguous ranges in `covered`?
///
/// Split out from [`can_serve_layer_range`] so the decision can be tested
/// without standing up a node. Containment must be within a single range —
/// holding layers 0-4 and 8-12 does not mean we can serve 0-12, because the
/// middle is missing and a decode cannot skip it.
fn range_is_covered(covered: &[(usize, usize)], want: (usize, usize)) -> bool {
    if want.0 >= want.1 {
        return false;
    }
    covered
        .iter()
        .any(|&(start, end)| start <= want.0 && want.1 <= end)
}

#[cfg(test)]
mod worker_failure_tests {
    use super::worker_failure_for_the_coordinator;
    use crate::error::SwarmError;

    /// A whole-model hand-off to a node whose copy is mixed (#156): what the
    /// coordinator hears must make it retract the claim and re-route — the
    /// layer path's behaviour — and must not be a `MixedModelCopy` of its own,
    /// whose hint tells the caller THEIR copy is broken.
    #[test]
    fn a_mixed_copy_reaches_the_coordinator_as_missing_shards() {
        let mixed = || {
            SwarmError::MixedModelCopy(
                "token_embd.weight is 36864000 bytes at byte 55468992 in the header, but \
                 36864000 bytes at byte 55469440 in the table its part was cut by"
                    .into(),
            )
        };
        for e in [
            mixed(),
            SwarmError::Inference(format!("Worker: {}", mixed())),
        ] {
            let sent = worker_failure_for_the_coordinator(&e);
            assert!(
                crate::inference::pipeline::remote_error_means_missing_shard(&sent),
                "{sent:?}"
            );
            assert!(
                !matches!(
                    crate::error::reclassify_flattened_error(&sent),
                    Some(SwarmError::MixedModelCopy(_))
                ),
                "{sent:?}"
            );
        }
    }

    /// #440 step 3: a reply ended because this computer must cool down tells
    /// its requester in words it continues elsewhere from — "cannot serve",
    /// classed `ServiceUnavailable`, charged to nobody — and any other ended
    /// task keeps its own words.
    #[test]
    fn a_reply_ended_to_cool_down_is_continued_elsewhere_not_failed() {
        let told = super::ended_reply_words(true, true, &"task 7 was cancelled");
        assert!(told.contains("cooling down"), "{told}");
        assert!(
            crate::inference::router::message_means_peer_cannot_serve(&told),
            "{told}"
        );
        assert!(
            matches!(
                crate::error::reclassify_flattened_error(&told),
                Some(SwarmError::ServiceUnavailable(_))
            ),
            "{told}"
        );
        for (cancelled, cooling) in [(true, false), (false, true), (false, false)] {
            assert_eq!(
                super::ended_reply_words(cancelled, cooling, &"boom"),
                "task join: boom",
                "cancelled {cancelled}, cooling {cooling}"
            );
        }
    }

    /// Every other failure still travels verbatim: the coordinator recovers
    /// its class from the text.
    #[test]
    fn other_failures_travel_verbatim() {
        let memory = SwarmError::LocalMemoryUnavailable("not enough memory for 22 layers".into());
        assert_eq!(
            worker_failure_for_the_coordinator(&memory),
            memory.to_string()
        );
        let ctx = SwarmError::Validation("prompt is 9000 tokens, this node serves 8192".into());
        assert_eq!(worker_failure_for_the_coordinator(&ctx), ctx.to_string());
    }

    /// A head's own swarm-use refusal is about the HEAD: the requester is told
    /// only that it cannot serve, in the words it bars a peer for with no
    /// penalty — never the head's advice to its own owner.
    #[test]
    fn a_heads_own_swarm_use_refusal_reaches_the_requester_as_cannot_serve() {
        for e in [
            SwarmError::TooFewPartsToUseTheSwarm {
                model_id: "m".into(),
                parts_held: 0,
            },
            SwarmError::TooFarBehindToUseTheSwarm {
                model_id: "m".into(),
                running: "0.3.268-alpha".into(),
                newest: "0.3.270-alpha".into(),
            },
        ] {
            let sent = worker_failure_for_the_coordinator(&e);
            assert!(
                crate::inference::router::message_means_peer_cannot_serve(&sent),
                "{sent:?}"
            );
            assert!(!sent.contains("this one"), "{sent:?}");
        }
    }
}

#[cfg(test)]
mod serve_range_tests {
    use super::range_is_covered;

    /// The reported case: this node holds only the tail, a peer asks it to run
    /// the whole model. Accepting fed raw token ids into layer 21 and failed
    /// with `attn_norm: shape mismatch in rms-norm [1, 128] [3072]`.
    #[test]
    fn a_tail_only_node_refuses_a_whole_model_request() {
        let covered = [(21usize, 28usize)];
        assert!(!range_is_covered(&covered, (0, 28)), "must refuse");
        // But it can still serve the tail segment it actually holds.
        assert!(range_is_covered(&covered, (21, 28)));
        assert!(range_is_covered(&covered, (22, 27)), "a sub-span is fine");
    }

    #[test]
    fn a_whole_model_holder_serves_anything_inside_it() {
        let covered = [(0usize, 28usize)];
        assert!(range_is_covered(&covered, (0, 28)));
        assert!(range_is_covered(&covered, (12, 21)));
    }

    /// Containment must be within ONE range. Holding both ends but not the
    /// middle cannot serve a span crossing the gap — a decode cannot skip
    /// layers. This is the prompt-privacy shard layout, so it matters.
    #[test]
    fn a_gap_between_two_held_ranges_is_not_coverage() {
        let covered = [(0usize, 3usize), (21, 28)];
        assert!(
            !range_is_covered(&covered, (0, 28)),
            "must not span the gap"
        );
        assert!(!range_is_covered(&covered, (2, 22)));
        assert!(range_is_covered(&covered, (0, 3)));
        assert!(range_is_covered(&covered, (21, 28)));
    }

    #[test]
    fn holding_nothing_serves_nothing() {
        assert!(!range_is_covered(&[], (0, 28)));
    }

    #[test]
    fn an_empty_or_inverted_span_is_refused() {
        let covered = [(0usize, 28usize)];
        assert!(!range_is_covered(&covered, (5, 5)));
        assert!(!range_is_covered(&covered, (9, 4)));
    }
}

#[cfg(test)]
mod held_draw_tests {
    use super::sampling_as_handed;
    use crate::inference::reply_grammar::{MOST_SCHEMA_BYTES, MOST_WRITTEN_BYTES_FROM_A_PEER};
    use crate::types::{ModelId, RemoteGenerateRequest, ReplyGrammar, SamplingParams};

    fn handed(grammar: Option<ReplyGrammar>, budget: Option<u32>) -> RemoteGenerateRequest {
        let sampling = SamplingParams {
            max_tokens: 700,
            ..Default::default()
        };
        RemoteGenerateRequest {
            request_id: uuid::Uuid::from_u128(587),
            model_id: ModelId("m".into()),
            layer_range: (0, 28),
            prompt: "p".into(),
            sampling,
            session_id: None,
            delegation: None,
            wants_prompt_progress: false,
            reply_grammar: grammar,
            scratchpad_budget: budget,
            sender_peer_bytes: None,
        }
    }

    fn options(grammar: &ReplyGrammar) -> serde_json::Value {
        grammar.schema["x-guidance"].clone()
    }

    /// #587: what a peer hands with a request holds the draw here — the
    /// grammar settled with THIS node's compiler options, never the peer's,
    /// and the budget where it binds.
    #[test]
    fn a_handed_grammar_is_settled_here_and_the_budget_kept_where_it_binds() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "x-guidance": {"whitespace_flexible": true, "lenient": true},
        });
        let mut req = handed(
            Some(ReplyGrammar {
                schema,
                written: "{\"a\": ".into(),
            }),
            Some(48),
        );
        sampling_as_handed(&mut req);
        let held = req.sampling.reply_grammar.as_deref().expect("held");
        assert_eq!(held.schema["required"], serde_json::json!(["a"]));
        assert_eq!(
            options(held)["whitespace_flexible"],
            serde_json::json!(false),
            "our layout, not the peer's: {}",
            held.schema
        );
        assert_eq!(held.written, "{\"a\": ");
        assert_eq!(req.sampling.scratchpad_budget, Some(48));
        assert!(req.reply_grammar.is_none() && req.scratchpad_budget.is_none());

        // A budget at or past the reply's whole length binds nothing.
        let mut req = handed(None, Some(700));
        sampling_as_handed(&mut req);
        assert_eq!(req.sampling.scratchpad_budget, None);
        // Nor past the clamp: `max_tokens` is the door's ceiling first.
        let mut req = handed(None, Some(u32::MAX - 1));
        req.sampling.max_tokens = u32::MAX;
        sampling_as_handed(&mut req);
        assert!(req.sampling.max_tokens < u32::MAX - 1);
        assert_eq!(req.sampling.scratchpad_budget, None);
        // Nothing handed, nothing held.
        let mut req = handed(None, None);
        sampling_as_handed(&mut req);
        assert!(!req.sampling.holds_the_draw());
    }

    /// A schema that is not one, or too large, holds the reply to JSON of any
    /// shape — never less than before, never a refusal a peer can cause; a
    /// continued reply's text past the bound lets the rest go.
    #[test]
    fn a_handed_grammar_past_what_this_node_holds_is_held_to_any_json() {
        let any_json = |req: &RemoteGenerateRequest| {
            let held = req.sampling.reply_grammar.as_deref().expect("held");
            let mut schema = held.schema.clone();
            schema.as_object_mut().unwrap().remove("x-guidance");
            schema == serde_json::json!({})
        };
        let mut req = handed(
            Some(ReplyGrammar {
                schema: serde_json::json!({"type": "nonsense"}),
                written: String::new(),
            }),
            None,
        );
        sampling_as_handed(&mut req);
        assert!(any_json(&req), "{:?}", req.sampling.reply_grammar);

        let wide: serde_json::Map<String, serde_json::Value> = (0..MOST_SCHEMA_BYTES / 16)
            .map(|i| (format!("k{i:08}"), serde_json::json!({"type": "string"})))
            .collect();
        let mut req = handed(
            Some(ReplyGrammar {
                schema: serde_json::json!({"type": "object", "properties": wide}),
                written: String::new(),
            }),
            None,
        );
        sampling_as_handed(&mut req);
        assert!(any_json(&req), "a schema past the bound is not compiled");

        let mut req = handed(
            Some(ReplyGrammar {
                schema: serde_json::json!({"type": "object"}),
                written: "x".repeat(MOST_WRITTEN_BYTES_FROM_A_PEER + 1),
            }),
            None,
        );
        sampling_as_handed(&mut req);
        assert!(req.sampling.reply_grammar.is_none());
    }
}

#[cfg(test)]
mod pictures_handed_over {
    use super::*;

    /// **A conversation's pictures arrive in the turns they were sent in** (#741),
    /// as the rows a model of that width takes; anything else refuses the
    /// hand-off, whose asker then runs the reply itself.
    #[test]
    fn pictures_handed_over_go_back_into_their_turns() {
        use base64::Engine;
        let turn = |text: &str| crate::types::ChatMessage {
            role: crate::types::Role::User,
            content: text.into(),
            images: vec![],
            tool: Default::default(),
        };
        let conversation = || vec![turn("<__media__> What is this?"), turn("And its colour?")];
        let values: Vec<f32> = (0..32).map(|v| v as f32).collect();
        let rows = candle_core::Tensor::from_vec(values, &[4, 8], &candle_core::Device::Cpu);
        let (count, wide, zstd) =
            crate::inference::vision::rows_for_the_wire(&rows.unwrap()).unwrap();
        let payload = crate::inference::vision::wire_payload(count, wide, &zstd);
        let sent = |turn: u32| crate::types::PictureRows {
            turn,
            rows: base64::engine::general_purpose::STANDARD.encode(&payload),
        };
        // As it crosses: `ChatMessage` leaves its pictures behind, this does not.
        let sent = |turn| -> crate::types::PictureRows {
            serde_json::from_slice(&serde_json::to_vec(&sent(turn)).unwrap()).unwrap()
        };

        let mut messages = conversation();
        put_the_pictures_back(&mut messages, vec![sent(0)], Some(8)).unwrap();
        assert_eq!(messages[0].images.len(), 1);
        assert_eq!(messages[0].images[0].rows.as_deref(), Some(&payload));
        assert!(messages[1].images.is_empty());
        assert!(crate::inference::vision::has_images(&messages));

        let refused =
            |pictures, width| put_the_pictures_back(&mut conversation(), pictures, width).is_err();
        assert!(refused(vec![sent(0)], Some(16)), "another model's rows");
        assert!(refused(vec![sent(2)], Some(8)), "a turn that is not there");
        assert!(refused(vec![sent(0); MOST_PICTURES_TAKEN + 1], Some(8)));
        assert!(refused(vec![sent(0)], None), "rows nobody here can check");
    }

    /// **What a hand-off's pictures unpack to is held before one is unpacked**
    /// (security review, 2026-12-24), by their headers alone: a few bytes here are
    /// 8 MB each.
    #[test]
    fn what_pictures_unpack_to_is_held_before_one_is_unpacked() {
        use base64::Engine;
        let conversation = || {
            vec![crate::types::ChatMessage {
                role: crate::types::Role::User,
                content: "<__media__> What is this?".into(),
                images: vec![],
                tool: Default::default(),
            }]
        };
        let refused =
            |pictures, width| put_the_pictures_back(&mut conversation(), pictures, width).is_err();
        let blank = zstd::encode_all(std::io::Cursor::new(vec![0u8; 1024 * 4096 * 2]), 3).unwrap();
        let large = |count: u32| crate::types::PictureRows {
            turn: 0,
            rows: base64::engine::general_purpose::STANDARD
                .encode(crate::inference::vision::wire_payload(count, 4096, &blank)),
        };
        let mut messages = conversation();
        put_the_pictures_back(&mut messages, vec![large(1024)], Some(4096)).unwrap();
        assert!(
            refused(vec![large(1024); 3], Some(4096)),
            "more than a hand-off holds"
        );
        assert!(refused(vec![large(0)], Some(4096)), "a picture of no rows");
        assert!(
            refused(vec![large(4)], Some(4096)),
            "more rows than it says"
        );
    }
}
