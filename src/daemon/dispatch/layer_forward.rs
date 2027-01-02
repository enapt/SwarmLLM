use crate::inference::pipeline::rows_behind;
use std::sync::Arc;

use tokio::sync::mpsc;

use crate::types::NetworkCommand;

use super::super::state::SharedState;
use super::seal_layer_result;

/// `SWARMLLM_FAULT_SLOW_TURNS=<from>:<count>:<ms>`: hold each streamed
/// forward whose turn in its stream is `from`..`from + count` for `ms` before
/// it runs, inside its turn — this node slow on its own for a stretch of every
/// reply, whatever the rows a forward carries: the far's spells on TH↔AU
/// (2026-11-01) that a flow's guard read as a queue on the link (#388).
/// Unset in production. Read once.
fn fault_slow_turn_ms(turn: u32) -> Option<u64> {
    static SPELL: std::sync::OnceLock<Option<(u32, u32, u64)>> = std::sync::OnceLock::new();
    let (from, count, ms) = (*SPELL.get_or_init(|| {
        let set = std::env::var("SWARMLLM_FAULT_SLOW_TURNS").ok()?;
        let mut parts = set.split(':').map(str::trim);
        let spell = (
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
        );
        tracing::warn!(
            spell = %set,
            "FAULT: streamed forwards held in a slow spell (SWARMLLM_FAULT_SLOW_TURNS)"
        );
        Some(spell)
    }))?;
    (turn >= from && turn < from.saturating_add(count)).then_some(ms)
}

pub(super) async fn handle_layer_forward(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    mut forward: crate::types::LayerForward,
) {
    let request_id = forward.request_id;
    // The forward this is — position and layers. Every result it produces
    // names it (`LayerResult::answers_step`), failures included, so the
    // coordinator can tell this answer from a late copy of an earlier one, or
    // from this node's answer for another segment at the same position (#113).
    let index_pos = forward.index_pos;
    let answering = forward.step();
    let sender_peer_bytes = match forward.sender_peer_bytes {
        Some(ref bytes) => bytes.clone(),
        None => {
            tracing::warn!(request_id = %request_id, "LayerForward missing sender_peer_bytes");
            return;
        }
    };
    // What this node holds the forward for as a hop of a chain another node
    // coordinates (#427): told to the network manager just before the forward
    // leaves — handed on, or the tail's answer to a coordinator that did not
    // send it — and reported to that coordinator when it cancels the request.
    // Only for a coordinator that takes the report (`features::HOP_TIMINGS`).
    let held_as_hop = forward
        .requester_node_id
        .map(crate::types::NodeId)
        .filter(|coordinator| {
            coordinator != shared_state.identity.node_id()
                && shared_state
                    .peer_advertises_feature(coordinator, crate::types::features::HOP_TIMINGS)
        })
        .map(|coordinator| crate::types::HeldAsHop {
            request_id,
            coordinator,
            predecessor_peer_bytes: sender_peer_bytes.clone(),
            step: answering,
            decode_step: crate::inference::process_pool::forward_is_one_decode_step(&forward),
            layers: forward.layer_range.1.saturating_sub(forward.layer_range.0),
        });
    // Whoever is WAITING for our answer — see `reply_target`. EVERY reply this
    // handler sends goes through it, failures included. The early failures
    // (no manifest, no shards, a bad range, the worker refusing) used to answer
    // `sender_peer_bytes`, which in a chain is the PREVIOUS HOP: it is not
    // waiting and drops the refusal, and the coordinator sat out its whole
    // segment deadline — 290 s on the 2026-09-25 composite-failover run — for
    // an answer the tail had given in milliseconds. Resolved at each send, as
    // the success path always was, so a connection made meanwhile is used.
    let reply_to = {
        let requester = forward.requester_node_id;
        let sender = sender_peer_bytes.clone();
        let local = shared_state.identity.node_id().clone();
        let state = shared_state.clone();
        move || {
            reply_target(requester, &local, sender.clone(), |n| {
                state.resolve_connected_peer_id_bytes(n)
            })
        }
    };

    // A streamed verify runs in its stream's order: held here until the one
    // numbered before it has ended on this node, whatever order the network
    // delivered them in. The turn is given back by dropping it, so every exit
    // below — the early refusals included — lets the next one go.
    let turn = match forward.stream_seq {
        None => {
            if forward.stream_branch.is_some() {
                send_error_result(
                    &network_tx,
                    &reply_to(),
                    request_id,
                    answering,
                    "a spare restart outside a stream of checks refused",
                )
                .await;
                return;
            }
            None
        }
        Some(seq) => match shared_state
            .forward_streams
            .turn(
                request_id,
                forward.layer_range,
                seq,
                // A streamed forward that cuts the cache back restarts its
                // stream (the turns it supersedes are skipped); a spare runs
                // only for the refusal it names (#381).
                match stream_turn_kind(&forward, seq) {
                    Ok(kind) => kind,
                    Err(reason) => {
                        // Its turn is given up, so the stream steps over it.
                        shared_state.forward_streams.refused_on_arrival(
                            request_id,
                            forward.layer_range,
                            seq,
                            kind_given_up(&forward, seq),
                        );
                        send_error_result(&network_tx, &reply_to(), request_id, answering, reason)
                            .await;
                        return;
                    }
                },
                turn_wait(&forward),
            )
            .await
        {
            Ok(turn) => Some(turn),
            // A turn a restart superseded is the stream's early cancellation
            // working, not a failure: answered like one, so the coordinator's
            // wait ends, but not logged as one — on a node serving the middle
            // of a boomerang it happens dozens of times a reply (38 warnings
            // in one rig arm, 2026-10-09, #152).
            // So is one that stood on a guess this node's own check refused,
            // and a spare restart for a refusal that did not happen.
            Err(skipped) if skipped.is_a_skip() => {
                let reason = skipped.reason(seq);
                tracing::debug!(%request_id, reason, "streamed check skipped");
                send_refusal(&network_tx, &reply_to(), request_id, answering, &reason).await;
                return;
            }
            Err(refused) => {
                send_error_result(
                    &network_tx,
                    &reply_to(),
                    request_id,
                    answering,
                    &refused.reason(seq),
                )
                .await;
                return;
            }
        },
    };
    // Inside its turn, so the forwards behind it wait as behind real work.
    if let Some(ms) = forward
        .stream_seq
        .and_then(|seq| fault_slow_turn_ms(crate::types::inference::stream_seq::turn(seq)))
    {
        tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
    }

    // The token positions this forward carries — what "tokens served" and the
    // serve credit are counted in (`record_peer_serve`). See
    // `tensor_util::forward_positions`.
    let estimated_tokens: u32 = crate::inference::tensor_util::positions_carried(&forward);
    let forward_start = std::time::Instant::now();
    tracing::info!(
        request_id = %request_id,
        seq = forward.sequence_num,
        activation_bytes = forward.activations.len(),
        estimated_tokens,
        model_id = %forward.model_id,
        layer_range = ?forward.layer_range,
        // A streamed check's place in its stream: in a chain, a hop past the
        // first shows the number reached it (#318).
        stream_seq = ?forward.stream_seq,
        "DIAG: processing LayerForward locally"
    );

    let model_id = forward.model_id.clone();

    // Determine our layer range from the manifest and local shards
    let manifest = match shared_state.model_registry.get_manifest(&model_id) {
        Some(m) => m,
        None => {
            send_error_result(
                &network_tx,
                &reply_to(),
                request_id,
                answering,
                "No manifest for model",
            )
            .await;
            return;
        }
    };

    // Figure out which shard indices we hold locally
    let local_node_id = shared_state.identity.node_id().clone();
    let local_shard_indices = shared_state
        .model_registry
        .local_shard_indices_in(&manifest, &local_node_id);

    if local_shard_indices.is_empty() {
        send_error_result(
            &network_tx,
            &reply_to(),
            request_id,
            answering,
            "No local shards for model",
        )
        .await;
        return;
    }

    // Layer range is required in the forward message — no guessing
    let (layer_start, layer_end, total_layers) = {
        let (ls, le) = forward.layer_range;
        let total = manifest.num_layers as usize;
        (ls as usize, le as usize, total)
    };

    if !layer_range_is_valid(layer_start, layer_end, total_layers) {
        send_error_result(
            &network_tx,
            &reply_to(),
            request_id,
            answering,
            &format!(
                "Invalid layer range [{layer_start}..{layer_end}) for model with {total_layers} layers"
            ),
        )
        .await;
        return;
    }

    // A tensor-parallel rank and size go into the worker's model key: a pair
    // no coordinator sends would load the range again under that key and then
    // fail in the split (#397). Refused here, before anything loads.
    if let Some(tp) = forward.tp_meta.as_ref() {
        if !tp_meta_is_valid(tp, layer_start, layer_end) {
            send_error_result(
                &network_tx,
                &reply_to(),
                request_id,
                answering,
                &format!(
                    "Invalid tensor-parallel rank {} of {} (layer {}) for layers [{layer_start}..{layer_end})",
                    tp.tp_rank, tp.tp_size, tp.single_layer
                ),
            )
            .await;
            return;
        }
    }

    let (is_first, is_last) = crate::model::shard::compute_first_last(
        &local_shard_indices,
        manifest.shard_count,
        layer_start,
        layer_end,
        total_layers,
    );

    // Ensure the split model metadata entry exists (lightweight — no GPU loading).
    let split_key = shared_state.ensure_split_model_entry(
        &model_id,
        layer_start,
        layer_end,
        is_first,
        is_last,
        total_layers,
    );

    // Touch the metadata entry
    if let Some(entry) = shared_state.split_models.get(&split_key) {
        entry.value().touch();
    }

    // Capture TP metadata and requester_node_id before moving forward into the process pool
    let tp_meta = forward.tp_meta.clone();
    let requester_node_id = forward.requester_node_id;
    // The rest of the pipeline after us, if the coordinator chained this
    // request. Captured here for the same reason as the two above: `forward` is
    // moved into the worker pool below.
    let chain = std::mem::take(&mut forward.chain);
    // The caller's sampling, to hand down a chain to the segment that samples.
    let sampling = forward.sampling.clone();
    // This node's worker keeps the prompt under keys bound to the computer
    // that sent them (#433 (4)): a peer that saw the keys on the wire presents
    // them bound to ITSELF and names none of that coordinator's entries. A
    // forward that is somebody else's word keeps nothing ([`keeps_prompts_for`]),
    // and a resume it asks for finds nothing: a miss, which the coordinator
    // answers by sending the prompt whole.
    if let Some(hint) = forward.prompt_cache.as_mut() {
        let sender = crate::network::transport::node_id_of_peer_bytes(&sender_peer_bytes);
        match keeps_prompts_for(sender, !chain.is_empty(), requester_node_id) {
            Some(sender) => {
                crate::inference::pipeline::bind_keys_to_sender(&sender, &mut hint.keys)
            }
            None => hint.keys.clear(),
        }
    }
    // A chained prompt pass over a picture whose rows attend both ways
    // (#115 (2b)): every hop's layers read them so, so the spans go on.
    let image_spans_onward = if chain.is_empty() {
        Vec::new()
    } else {
        forward.image_spans.clone()
    };
    // A chained check of a tree of guesses (#134): every hop's layers read the
    // shape, so it goes on — only to a hop that reads it (`onward_refusal`).
    let draft_parents_onward = if chain.is_empty() {
        Vec::new()
    } else {
        forward.draft_parents.clone()
    };
    // A tree that flows (#134 (b)): the shape is the whole tree from where it
    // starts, so the start goes on with it — dropped, the next hop would read
    // this forward's rows as a tree of their own and refuse them.
    let draft_tree_from_onward = draft_tree_from_onward(&chain, &forward);
    // And the walk's row with it (`docs/plans/recurrent_flow.md`): a
    // recurrent segment past this one keeps its checkpoint there.
    // The next round's guesses, asked of the run's tail (`far_guesses`, #745).
    let far_guesses_onward = forward
        .block_rows_wanted
        .as_ref()
        .filter(|_| !chain.is_empty())
        .and_then(crate::types::BlockRowsWanted::for_the_tail);
    let flow_walk_onward = forward
        .flow_walk
        .filter(|_| draft_tree_from_onward.is_some());
    let sequence_num = forward.sequence_num;
    let guessers_rows_asked = forward.block_rows_wanted.clone();
    // A check whose rows ARRIVED narrowed (#652): its coordinator narrows this
    // reply's checks, so this node's answer and onward hop go narrowed too —
    // the choice travels the chain with no wire bit of its own.
    let arrived_narrowed = crate::inference::tensor_util::rows_are_rotated(&forward.activations);
    // A streamed check's number, handed on with it so the next hop runs the
    // stream in its order too (`features::CHAINED_STREAM`, #318).
    let stream_seq = forward.stream_seq;
    // A speculative CHECK travelling a chain (`features::CHAINED_VERIFY`):
    // what the run's TAIL walks with, handed down beside the activations. This
    // hop's own worker reads none of it unless it is the model's last segment
    // (spec output is gated on that), so the forward keeps the fields as they
    // came; only the rewind is also this hop's to apply, and the worker does.
    let verify_onward = (!chain.is_empty() && forward.spec_logits_requested).then(|| {
        (
            forward.draft_tokens.clone(),
            forward.spec_walk_at_tail,
            forward.coupling_seed,
            forward.truncate_kv_to,
            forward.generated_ids.clone(),
        )
    });

    // Mark the model busy for as long as this segment is computing.
    //
    // `record_peer_serve` below records that the work HAPPENED; this records
    // that it is happening NOW, which is a different question and the one
    // `active_inference_load` needs. Serving a segment was the one kind of work
    // nothing counted at all: a node could be running segments back to back for
    // the whole swarm and still advertise a load of zero, so every coordinator
    // kept sending it more.
    //
    // A chained forward this hop cannot hand on is refused BEFORE the worker:
    // run, it writes this hop's rows and then fails anyway, and a stream's
    // checks queued behind it would each be run and lost the same way. The
    // coordinator re-runs a failed chain unchained (`distributed.rs`,
    // `forward_verify_through_segments`, `dsd`).
    if let Some(next) = chain
        .first()
        .filter(|_| chaining_applies(&chain, tp_meta.is_some(), forward.activations.is_empty()))
    {
        if let Some(reason) = onward_refusal(
            &shared_state,
            next,
            verify_onward.is_some(),
            stream_seq.is_some(),
            !draft_parents_onward.is_empty(),
            draft_tree_from_onward.is_some(),
            flow_walk_onward.is_some(),
        ) {
            if reason == ONWARD_UNREACHABLE {
                dial_next_hop(
                    &shared_state,
                    &network_tx,
                    &next.node_id,
                    &sender_peer_bytes,
                );
            }
            send_error_result(&network_tx, &reply_to(), request_id, answering, reason).await;
            return;
        }
    }

    // RAII, so the count survives the several early returns below (worker
    // failure, and the TP branch's encoding failures).
    let _serving_guard = crate::daemon::state::ServingGuard::new(&shared_state, model_id.clone());
    // What the owner is shown of it, from here to this handler's end (#748).
    let asked = crate::daemon::state::WorkAsked {
        request_id,
        model_id: model_id.clone(),
        layers: forward.layer_range,
        of_layers: manifest.num_layers,
        part: crate::daemon::state::PartServed::Layers,
        asked_by: requester_of(requester_node_id, &sender_peer_bytes),
    };
    // From position 0 it reads: a prompt, or a prompt and the reply so far,
    // where this computer takes over for one that failed mid-reply.
    let moved = if sequence_num == 0 || index_pos == 0 || forward.prompt_span.is_some() {
        crate::daemon::state::Moved::Prompt {
            until: index_pos.saturating_add(estimated_tokens),
        }
    } else {
        // A tree of guesses that flows begins where the settled words end; its
        // later rows, dead branches among them, stand past it.
        crate::daemon::state::Moved::Reply {
            at: forward.draft_tree_from.unwrap_or(index_pos),
        }
    };
    let _shown = shared_state.peer_work_begins(&asked);
    // A request's first forward finds the header the parts here are read by,
    // before a worker that needs it loads (#589): a node that holds no part 0
    // and cannot reach HuggingFace asks a computer holding part 0, the header
    // proven against that part's hash. One `exists()` once it is here.
    if sequence_num == 0 {
        shared_state.header_for_a_load(&model_id).await;
        // And the side files a part from another computer did not bring (#672, #673).
        shared_state.side_files_for_a_load(&model_id).await;
    }
    // A request a peer asked of this node, counted once — at its prompt pass's
    // first forward — toward the demand this node gossips (#389 (a)). The
    // requester is the coordinator, never the previous hop (`requester_of`);
    // the tab goes only to a sender that asked for itself (`asked_by_itself`).
    if sequence_num == 0
        && forward
            .prompt_span
            .as_ref()
            .is_none_or(|span| span.starts_at(index_pos))
    {
        shared_state.note_request_served_for_a_peer(
            request_id,
            &model_id,
            requester_of(requester_node_id, &sender_peer_bytes).as_ref(),
            asked_by_itself(requester_node_id, &sender_peer_bytes).as_ref(),
        );
    }

    // Read before the forward is handed to the worker.
    let walked_guesses = walk_to_judge(&forward, turn.is_some(), is_last);

    // Route forward pass to subprocess via process pool — the swarm's work,
    // from the peer that asked for itself where its connection proved it
    // (`asked_by_itself`; a chain's later hop proves no asker, #553).
    let asked_by = crate::inference::process_pool::Requester::from_peer(asked_by_itself(
        requester_node_id,
        &sender_peer_bytes,
    ));
    let result = shared_state
        .model_process_pool
        .forward_for_request(forward, None, asked_by)
        .await;
    if let (Some(turn), Some((guesses, lookahead)), Ok(answer)) = (&turn, walked_guesses, &result) {
        if let Some((kept, token)) = walk_refusal(guesses, lookahead, answer) {
            turn.refused_a_guess(kept, token);
        }
    }
    // The worker is done with it: the stream's next forward may start while
    // this answer is on its way.
    drop(turn);

    let mut result = match result {
        Ok(r) => r,
        // A step that arrived after its request ended here (#694): the request
        // is over at its coordinator too, so the answer is the design working,
        // not a failure to warn about.
        Err(e) if crate::inference::cancel::is_request_abandoned(&e) => {
            send_refusal(
                &network_tx,
                &reply_to(),
                request_id,
                answering,
                &format!("Worker: {e}"),
            )
            .await;
            return;
        }
        Err(e) => {
            shared_state
                .metrics
                .work_for_others
                .step_failed(&request_id);
            send_error_result(
                &network_tx,
                &reply_to(),
                request_id,
                answering,
                &format!("Worker: {e}"),
            )
            .await;
            return;
        }
    };

    let forward_elapsed = forward_start.elapsed();
    // The model process said where the layers came from; the time around it
    // is this daemon's to add (`HowServed::worker_us`).
    if let Some(how) = result.how_served.as_mut() {
        how.worker_us = u32::try_from(forward_elapsed.as_micros()).unwrap_or(u32::MAX);
    }
    // Use structured fields instead of `format!("[{a}..{b})")` — Rust eval
    // is eager and would heap-alloc one String per token even when info-
    // level is filtered out. Per-decode-step hot path on the serving node.
    tracing::info!(
        request_id = %request_id,
        tokens = result.token_ids.len(),
        activations_bytes = result.activations.len(),
        is_last,
        elapsed_ms = forward_elapsed.as_millis() as u64,
        model_id = %model_id,
        layer_start,
        layer_end,
        tp = tp_meta.is_some(),
        "DIAG: LayerForward processed via worker subprocess"
    );
    // Serving-side accounting and credit earn, in one call. Everything else in
    // the observability stack is requester-side, so without this an operator
    // cannot answer "is my node actually contributing, and how well" — nor can
    // we distinguish a well-behaved peer from one whose segments everyone times
    // out on.
    //
    // Recorded here rather than after the reply is sent: the work is already
    // done at this point, and the TP branch below has three early returns for
    // encoding failures. Counting only successful replies would drop effort
    // that was genuinely spent, which is the opposite of what an operator
    // asking "is my node contributing" wants to know.
    shared_state.record_peer_serve(crate::daemon::state::PeerServe {
        kind: crate::daemon::state::ServeKind::Segment,
        job: asked,
        moved,
        elapsed_ms: forward_elapsed.as_millis() as u64,
        activation_bytes: result.activations.len() as u64,
        tokens: estimated_tokens,
    });

    // TP path: send partial as AllReduceRequest to the coordinator (sender) instead of LayerResult
    if let Some(ref tp) = tp_meta {
        let layer_idx = match tp.phase {
            crate::types::TpPhase::AttnOnly => tp.single_layer * 2,
            crate::types::TpPhase::FfnOnly => tp.single_layer * 2 + 1,
            crate::types::TpPhase::Full | crate::types::TpPhase::EmbedOnly => tp.single_layer,
        };

        // Extract raw f32 bytes from tensor format (strip header) for AllReduce.
        // The worker returns activations in tensor_to_bytes format (ndim + shape + dtype + data).
        // AllReduce needs just the raw f32 data to ensure consistent sizes across ranks.
        let (raw_f32, shape) = match crate::inference::split::bytes_to_tensor(&result.activations) {
            Ok(tensor) => {
                let shape: Vec<u32> = tensor.dims().iter().map(|&d| d as u32).collect();
                match crate::inference::split::tensor_to_raw_f32(&tensor) {
                    Ok(raw) => (raw, shape),
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to extract raw f32 from TP partial");
                        return;
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "Failed to deserialize TP partial tensor");
                return;
            }
        };

        let compressed = match zstd::encode_all(std::io::Cursor::new(&raw_f32), 1) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to compress TP partial");
                return;
            }
        };

        let allreduce_req = crate::types::TpAllReduceRequest {
            request_id,
            layer_idx,
            tp_rank: tp.tp_rank as u32,
            tp_size: tp.tp_size as u32,
            partial_data: compressed,
            shape,
            op: crate::types::AllReduceOp::Sum,
            sender_peer_bytes: None,
        };

        // Send to the coordinator (= the node that sent us the LayerForward)
        if let Err(e) = network_tx
            .send(crate::types::NetworkCommand::SendAllReduceRequest {
                target_peer_bytes: sender_peer_bytes,
                request: allreduce_req,
            })
            .await
        {
            tracing::warn!(error = %e, "Failed to send TpAllReduceRequest");
        }

        return;
    }

    // Pipeline sealing: encrypt token IDs for requester if this is the final segment.
    //
    // Deliberately NOT fed the requester id. Until 2026-08-21 no decoder set
    // `requester_node_id` on a received forward, so this seal never ran for a
    // remote segment — the coordinator unseals on its prompt path only. The id
    // now arrives on chained forwards (0x07 reply-to trailer) so the tail can
    // ANSWER the coordinator; letting it also switch the seal on would make a
    // chained reply the one kind the coordinator cannot read. Enabling the seal
    // is its own change: every result path on the coordinator has to unseal
    // first (`docs/FUTURE_WORK.md`).
    if is_last {
        seal_layer_result(&mut result, None);
    }
    result.answers_step = Some(answering);

    // Whether this model's rows may cross rotated is answered from memory
    // (`pipeline_stream::rows_may_rotate`, #672): its header is read in here,
    // before the first of them leaves, onward or back.
    let _ = shared_state.gguf_meta_for(&model_id);

    // Direct peer chaining: hand our output to the next segment instead of
    // returning it to the coordinator.
    //
    // Every hop that comes home costs the coordinator a round trip, so an
    // N-segment pipeline pays N of them per token. Passing the activations
    // sideways makes that one trip out and one trip back however long the chain
    // is — the difference between a many-shard model being usable and not.
    //
    // Falling back to the coordinator is always correct and never an error: if
    // we do not know the next node, this is a tensor-parallel forward, or the
    // range is not ours to hand on, the result simply comes home and the
    // request costs what it used to.
    if chaining_applies(&chain, tp_meta.is_some(), result.activations.is_empty()) {
        if let Some(next) = chain.first() {
            // Asked before the worker too (below the turn); again here, since
            // the next hop's connection or build can change while it ran.
            // Unreachable is the `None` arm below, with its own reasoning.
            if let Some(reason) = onward_refusal(
                &shared_state,
                next,
                verify_onward.is_some(),
                stream_seq.is_some(),
                !draft_parents_onward.is_empty(),
                draft_tree_from_onward.is_some(),
                flow_walk_onward.is_some(),
            )
            .filter(|&r| r != ONWARD_UNREACHABLE)
            {
                send_error_result(&network_tx, &reply_to(), request_id, answering, reason).await;
                return;
            }
            let (draft_tokens, spec_walk_at_tail, coupling_seed, truncate_kv_to, verify_ids) =
                verify_onward.clone().unwrap_or_default();
            let next_has = |bit| shared_state.peer_advertises_feature(&next.node_id, bit);
            match shared_state.resolve_connected_peer_id_bytes(&next.node_id) {
                Some(next_peer_bytes) => {
                    // A check that arrived narrowed goes on narrowed, to a
                    // hop that reads it (#652): this node's own sends of a
                    // check are never marked, so the gate would not. A few
                    // KB, narrowed here. A prompt pass's are made as the hop
                    // reads them off this thread and the network loop's, whose
                    // gate then finds nothing left to do.
                    let activations = if sequence_num > 0 {
                        crate::network::pipeline_stream::rotated_rows_for(
                            &result.activations,
                            crate::network::pipeline_stream::HiddenRows::served(
                                sequence_num,
                                arrived_narrowed,
                                false,
                            ),
                            &model_id,
                            Some(&next.node_id),
                            &shared_state,
                        )
                        .unwrap_or(result.activations)
                    } else {
                        match crate::network::pipeline_stream::rows_as_read_by_off_thread(
                            result.activations,
                            true,
                            &model_id,
                            &next.node_id,
                            &shared_state,
                        )
                        .await
                        {
                            Ok(rows) => rows,
                            Err(e) => {
                                send_error_result(
                                    &network_tx,
                                    &reply_to(),
                                    request_id,
                                    answering,
                                    &e.to_string(),
                                )
                                .await;
                                return;
                            }
                        }
                    };
                    let onward = crate::types::LayerForward {
                        request_id,
                        sequence_num,
                        index_pos,
                        activations,
                        format: crate::types::TensorFormat::FP32,
                        model_id: model_id.clone(),
                        layer_range: next.layer_range,
                        tp_meta: None,
                        vision_embeddings: None,
                        chain: chain[1..].to_vec(),
                        sender_peer_bytes: None,
                        requester_node_id,
                        // Matches what the coordinator sends a mid-chain
                        // segment, and deliberately so. That path sets
                        // `pre_embedded && idx == 0` — false for every segment
                        // after the first, because a receiver infers hidden
                        // states from a layer range that does not start at
                        // zero, which a chained hop never does. Setting it true
                        // here would make a chained forward differ from the
                        // relayed one it replaces, for the same work.
                        pre_embedded: false,
                        // Only the LAST segment samples, and only it needs the
                        // decoded-so-far ids for frequency/presence penalties.
                        // We do not have them: the coordinator sends them with
                        // the final segment's forward, and in a chain that
                        // forward is built here rather than there. The
                        // coordinator must therefore not chain a request that
                        // has penalties set. That is a constraint on whoever
                        // builds the chain, stated here because this is where
                        // it would silently go wrong. A chained CHECK carries
                        // the history its sender put on it (empty unless the
                        // sampler reads it), to a hop that reads the trailer.
                        generated_ids: if next_has(
                            swarmllm_types::node::features::FORWARD_GENERATED_IDS,
                        ) {
                            verify_ids
                        } else {
                            Vec::new()
                        },
                        // LoRA requests do not take this path at all.
                        adapter_id: None,
                        // A chained check's guesses, walk and shared noise go to
                        // the tail with the activations, and every hop rewinds
                        // its own cache by the same position — the fields the
                        // coordinator would have put on each hop's forward
                        // itself. Empty for every chained decode step.
                        spec_logits_requested: verify_onward.is_some(),
                        spec_walk_at_tail: spec_walk_at_tail
                            && next_has(swarmllm_types::node::features::SPEC_WALK_AT_TAIL),
                        // A chained run's rows all run (#510 skips at an
                        // unchained far end only).
                        rows_may_skip: false,
                        coupling_seed: coupling_seed
                            .filter(|_| next_has(swarmllm_types::node::features::COUPLED_SAMPLING)),
                        draft_tokens,
                        // Checked above: only to a hop that runs it in order.
                        stream_seq,
                        truncate_kv_to,
                        // A kept pass is never chained: the next hop would file
                        // the keys under THIS computer, whose own they are not.
                        prompt_cache: None,
                        chunk_meta: None,
                        // Handed down so the TAIL samples as the caller asked —
                        // only to a hop that reads the `0x0A` trailer. The
                        // coordinator only chains through such peers
                        // (`peer_supports_pipeline_chain`), so an older hop is
                        // the case that cannot arise, not one that is ignored.
                        sampling: sampling.clone().filter(|_| {
                            shared_state.peer_advertises_feature(
                                &next.node_id,
                                swarmllm_types::node::features::FORWARD_SAMPLING,
                            )
                        }),
                        prompt_span: None,
                        // Only to a hop that reads the `0x0F` trailer: the
                        // coordinator sends a prompt with spans only through
                        // segments that all advertise it, so this filter
                        // states the rule rather than deciding anything.
                        image_spans: if next_has(swarmllm_types::node::features::IMAGES_AT_MARKERS)
                        {
                            image_spans_onward.clone()
                        } else {
                            Vec::new()
                        },
                        // `onward_refusal` stopped a tree bound for a hop that
                        // cannot read one: dropped, its rows would attend their
                        // siblings and the tail would walk a wrong answer.
                        draft_parents: draft_parents_onward.clone(),
                        draft_tree_from: draft_tree_from_onward,
                        // Never handed on: a look-ahead goes only to a lone far segment (#382).
                        stream_lookahead: None,
                        // The tail alone is asked: guesses are made where the
                        // model ends (`far_guesses`). Rows of a layer are never
                        // asked of a chain (`verify_may_chain`).
                        block_rows_wanted: far_guesses_onward
                            .clone()
                            .filter(|_| next_has(swarmllm_types::node::features::SENDS_BLOCK_ROWS)),
                        stream_branch: None,
                        flow_walk: flow_walk_onward,
                        fresh_slice: false,
                    };
                    tracing::info!(
                        request_id = %request_id,
                        next = %next.node_id,
                        next_layers = ?next.layer_range,
                        remaining = chain.len() - 1,
                        "DIAG: chaining activations to the next segment"
                    );
                    if let Some(held) = held_as_hop.clone() {
                        let _ = network_tx.send(NetworkCommand::NoteHeldAsHop(held)).await;
                    }
                    if let Err(e) = network_tx
                        .send(NetworkCommand::SendTensor {
                            target_peer_bytes: next_peer_bytes,
                            forward: onward,
                        })
                        .await
                    {
                        // The activations are gone with the failed send, so the
                        // coordinator must be told rather than left waiting for
                        // its whole deadline.
                        tracing::warn!(error = %e, request_id = %request_id, "chained send failed");
                        // To the COORDINATOR, not to whoever handed us the
                        // work: mid-chain our predecessor is not waiting for
                        // anything and would simply drop this.
                        send_error_result(
                            &network_tx,
                            &reply_to(),
                            request_id,
                            answering,
                            "chained forward could not be sent",
                        )
                        .await;
                    }
                    return;
                }
                None => {
                    // Not connected to the next hop, so this run cannot
                    // continue. Say so — do NOT fall through and return our
                    // activations.
                    //
                    // They cover only OUR layers, and the coordinator has
                    // already skipped past the rest of the run on the
                    // assumption the chain would carry them. Handing back a
                    // partial tensor of an entirely plausible size would be
                    // fed to whatever comes after the run as though the whole
                    // chain had computed it: a confident wrong answer instead
                    // of an error. An error costs one retry, unchained.
                    tracing::warn!(
                        request_id = %request_id,
                        next = %next.node_id,
                        "next hop unreachable — failing the chained run"
                    );
                    dial_next_hop(
                        &shared_state,
                        &network_tx,
                        &next.node_id,
                        &sender_peer_bytes,
                    );
                    send_error_result(
                        &network_tx,
                        &reply_to(),
                        request_id,
                        answering,
                        ONWARD_UNREACHABLE,
                    )
                    .await;
                    return;
                }
            }
        }
    }

    // Send the result to whoever is WAITING for it, which is not always
    // whoever sent it to us.
    //
    // On an unchained forward those are the same node and this changes nothing.
    // In a chain they are not: our predecessor handed us the activations and is
    // no longer involved, while the coordinator is waiting on the tail. Replying
    // to the sender would send the answer to a node that is not expecting it,
    // and the request would hang until the coordinator's deadline — which is
    // exactly what a chained request would have done.
    //
    // `requester_node_id` is the coordinator: it is already on the forward so
    // the last segment can seal the result for that node's key, which is the
    // same "who asked for this" question. If we cannot resolve it — a peer we
    // have no route to — the sender is the best remaining guess and is right
    // for every unchained forward.
    // `resolve_connected_peer_id_bytes`, not the ungated resolver: a
    // `LayerResult` is a direct send, and the peer-id map is deliberately kept
    // across disconnects, so the ungated one hands back targets the send path
    // can only drop (gotcha #220). Not connected means fall back to the sender,
    // which is correct for every unchained forward and no worse than before.
    let reply = reply_to();
    // A chain's tail answering a coordinator that did not send it the forward:
    // its own time goes in its report (#427), not on this answer.
    if reply.0 != sender_peer_bytes {
        if let Some(held) = held_as_hop {
            let _ = network_tx.send(NetworkCommand::NoteHeldAsHop(held)).await;
        }
    }
    // A prompt pass's rows go back rotated and narrowed to a coordinator that
    // reads them (`pipeline_stream::rotated_rows_for`, FUTURE_WORK #647) — the
    // arithmetic off this task's thread: a long prompt's piece is millions of
    // values. Not a last segment's answer; a check's only where the check
    // arrived narrowed (#652, `HiddenRows::served`).
    let coordinator = crate::network::transport::node_id_of_peer_bytes(&reply.0);
    let rows = crate::network::pipeline_stream::HiddenRows::served(
        sequence_num,
        arrived_narrowed,
        is_last,
    );
    if let Some(bits) = crate::network::pipeline_stream::rotated_rows_width_for(
        &result.activations,
        rows,
        &model_id,
        coordinator.as_ref(),
        &shared_state,
    ) {
        let built = std::mem::take(&mut result.activations);
        let built_len = built.len();
        result.activations = match tokio::task::spawn_blocking(move || {
            crate::inference::tensor_util::rotated_for_the_wire(&built, bits).ok_or(built)
        })
        .await
        {
            Ok(Ok(narrow)) => {
                // A check's every round would fill the log: counted at debug.
                if rows == crate::network::pipeline_stream::HiddenRows::OfAPromptPass {
                    tracing::info!(
                        %request_id,
                        bytes = narrow.len(),
                        built = built_len,
                        "DIAG: a prompt pass's rows go back rotated and narrowed"
                    );
                } else {
                    tracing::debug!(
                        %request_id,
                        bytes = narrow.len(),
                        built = built_len,
                        "DIAG: a check's rows go back rotated and narrowed"
                    );
                }
                narrow
            }
            Ok(Err(built)) => built,
            Err(e) => {
                send_error_result(
                    &network_tx,
                    &reply,
                    request_id,
                    answering,
                    &format!("narrowing the rows of its answer failed: {e}"),
                )
                .await;
                return;
            }
        };
    } else if !is_last {
        // An answer passes no gate on its way out: a Gemma's 8-bit float rows
        // go to an older coordinator as Q8_0 here (#757).
        result.activations = match crate::network::pipeline_stream::answer_in_an_encoding_it_reads(
            std::mem::take(&mut result.activations),
            coordinator.as_ref(),
            &shared_state,
        )
        .await
        {
            Ok(rows) => rows,
            Err(e) => {
                send_error_result(&network_tx, &reply, request_id, answering, &e.to_string()).await;
                return;
            }
        };
    }
    // The rows a guesser reads of the prompt go behind the first word, where
    // the asker takes them so (#814).
    let rows = rows_behind::taken_apart(&mut result, guessers_rows_asked.as_ref());
    send_result_timed(&network_tx, &reply, result).await;
    if let Some(rows) = rows {
        tokio::spawn(async move {
            tokio::time::sleep(rows_behind::AFTER_THE_ANSWER).await;
            send_result_timed(&network_tx, &reply, rows).await;
        });
    }
}

/// Hand a result to the network manager — the ONE place this handler does it,
/// success and failure alike.
///
/// Timed, because a computed result once sat 39 s between the worker finishing
/// and the network manager sending it, with nothing in the log to say where
/// (FUTURE_WORK #113). The two candidates are a full command queue (this `send`
/// waits) and a queue that accepts at once but is drained late (the depth is
/// high); the line below names which. The error replies share it: a congested
/// queue is exactly when the early failures fire, and a diagnostic on one path
/// reads the other as clean (review, 2026-09-25).
async fn send_result_timed(
    network_tx: &mpsc::Sender<NetworkCommand>,
    reply_to: &ReplyTo,
    result: crate::types::LayerResult,
) {
    let request_id = result.request_id;
    let queued_ahead = network_tx
        .max_capacity()
        .saturating_sub(network_tx.capacity());
    let send_started = std::time::Instant::now();
    if let Err(e) = network_tx
        .send(NetworkCommand::SendTensorResult {
            target_peer_bytes: reply_to.0.clone(),
            result,
        })
        .await
    {
        tracing::warn!(error = %e, "Failed to send LayerResult back to peer");
    }
    let send_waited = send_started.elapsed();
    if send_waited >= RESULT_HANDOFF_SLOW || queued_ahead >= RESULT_HANDOFF_BACKLOG {
        tracing::warn!(
            %request_id,
            waited_ms = send_waited.as_millis() as u64,
            queued_ahead,
            "DIAG: a computed segment result waited to reach the network manager"
        );
    }
}

/// A result handoff slower than this is worth a line (#113's 39 s gap).
const RESULT_HANDOFF_SLOW: std::time::Duration = std::time::Duration::from_secs(1);
/// Commands queued ahead of a result that are worth a line — an eighth of the
/// network command channel's 1024.
const RESULT_HANDOFF_BACKLOG: usize = 128;

/// How long a streamed forward waits here for the one numbered before it. A
/// piece of a prompt pass (#171) is hundreds of positions, not a check's few: it
/// waits as long as its coordinator would wait for one forward
/// (`forward_streams::PIECE_TURN_WAIT`), where 60 s refused the next piece of a
/// slow peer's pass and failed it (review of #171, 2026-10-10).
fn turn_wait(forward: &crate::types::LayerForward) -> std::time::Duration {
    if forward.prompt_span.is_some() {
        crate::daemon::state::forward_streams::PIECE_TURN_WAIT
    } else {
        crate::daemon::state::forward_streams::STREAM_TURN_WAIT
    }
}

/// Who should receive this segment's result?
///
/// Extracted so the rule is testable without a network, because getting it
/// wrong is silent: the answer goes to a node that is not waiting for it and
/// the request hangs until the coordinator's deadline.
///
/// Whoever sent us the activations is not always whoever is waiting for the
/// answer. On an unchained forward they are the same node. In a chain the
/// predecessor handed the work along and is done, while the coordinator is
/// waiting on the tail — so the result must go to the requester.
fn reply_target(
    requester_node_id: Option<[u8; 32]>,
    local_node_id: &crate::types::NodeId,
    sender_peer_bytes: Vec<u8>,
    resolve: impl Fn(&crate::types::NodeId) -> Option<Vec<u8>>,
) -> ReplyTo {
    ReplyTo(
        requester_node_id
            .map(crate::types::NodeId)
            .filter(|n| n != local_node_id)
            .and_then(|n| resolve(&n))
            .unwrap_or(sender_peer_bytes),
    )
}

/// Whose request a forward serves — the coordinator, by [`reply_target`]'s
/// rule: a chained forward names it (`requester_node_id`); an unchained one,
/// the ordinary split, names nobody, because its sender IS the coordinator,
/// the authenticated peer the network took it from. Read from the claim alone,
/// every unchained split the owner's own pool device ran here was counted as
/// a peer's demand (#389 (a), pre-release review of v0.3.267). The chained
/// claim is cleartext the seal does not authenticate (`hop_forwards`); a
/// forger naming a pool member only keeps its own requests out of the count.
fn requester_of(
    requester_node_id: Option<[u8; 32]>,
    sender_peer_bytes: &[u8],
) -> Option<crate::types::NodeId> {
    requester_node_id
        .map(crate::types::NodeId)
        .or_else(|| crate::network::transport::node_id_of_peer_bytes(sender_peer_bytes))
}

/// Whose prompts a forward from `sender` may keep and find here: the sender's,
/// proven by the connection, where the pass is the sender's own. `None` where it
/// is `chained` on from here or names another coordinator. A coordinator keeping
/// a prompt sends each segment its pass itself (`pipeline::distributed`), so such
/// a hint is no honest one: a computer that once saw a coordinator's keys could
/// have had THAT computer hand them on, bound to it by the next hop, and read
/// what it keeps there (security review, 2026-12-26).
fn keeps_prompts_for(
    sender: Option<crate::types::NodeId>,
    chained: bool,
    named: Option<[u8; 32]>,
) -> Option<crate::types::NodeId> {
    sender.filter(|sender| !chained && named.is_none_or(|n| n == sender.0))
}

/// The computer a forward that starts a request is judged as by the swarm-use
/// gate (`SharedState::swarm_use_of_peer`): the coordinator, by
/// [`requester_of`]'s rule. A prompt pass between two peers is chained
/// straight from one to the other (`pipeline::distributed`), so its sender
/// here is only the hop before — a computer serving its own range of the
/// split, which may share a single part — and judging it refused the honest
/// coordinator's request and got this node barred (pre-release review of
/// v0.3.271). The name is cleartext the seal does not authenticate, so a
/// modified program can name a computer in good standing; it can as easily
/// claim parts it does not have, which the gate already does not stop
/// (`daemon::state::swarm_use`). This node itself — a boomerang's tail — is in
/// no registry, and its own request is never refused.
pub(super) fn judged_as(
    requester_node_id: Option<[u8; 32]>,
    sender: &crate::types::NodeId,
) -> crate::types::NodeId {
    requester_node_id
        .map(crate::types::NodeId)
        .unwrap_or_else(|| sender.clone())
}

/// The swarm-use verdict on a forward that starts a request: the gate's
/// answer for the computer it is [`judged_as`] — except a chained pass naming
/// a coordinator this node has NOT heard from, which takes the word of the hop
/// that handed it on where that hop advertises
/// `features::JUDGES_THE_COORDINATOR`: it judged the coordinator by the same
/// rule before chaining. Without this, #403's rule refused an honest split:
/// the scheduler plans a holder it reaches only through a relay, and such a
/// later hop is connected to nobody it would recognise as the coordinator, so
/// it has no record of it (a gossiped capability installs only into an entry
/// that exists) — every chain through it was refused (pre-release review of
/// v0.3.272). The sender is the authenticated one, and its bit is its own
/// signed word. A modified sender gains nothing it did not have: it can as
/// easily name a coordinator in good standing (see [`judged_as`]). A
/// coordinator ON RECORD as refused stays refused; an older hop's word is not
/// taken, since it judged an unheard coordinator allowed.
pub(super) fn swarm_use_of_forward(
    state: &SharedState,
    requester_node_id: Option<[u8; 32]>,
    sender: &crate::types::NodeId,
) -> crate::daemon::state::swarm_use::SwarmUse {
    use crate::daemon::state::swarm_use::SwarmUse;
    let coordinator = judged_as(requester_node_id, sender);
    let verdict = state.swarm_use_of_peer(&coordinator);
    if verdict == SwarmUse::NotHeardFrom
        && coordinator != *sender
        && state.peer_advertises_feature(
            sender,
            swarmllm_types::node::features::JUDGES_THE_COORDINATOR,
        )
    {
        return SwarmUse::Allowed;
    }
    verdict
}

/// The computer whose give-and-take tab a forward goes on
/// (`daemon::state::peer_exchange`): the authenticated sender, when the forward
/// names no coordinator or names the sender itself. A chained forward naming
/// someone else counts for nobody here — that name is cleartext the seal does
/// not authenticate, and a forger could otherwise make any computer look like
/// it only takes; the chain's first hop, asked by the coordinator directly,
/// counts it.
fn asked_by_itself(
    requester_node_id: Option<[u8; 32]>,
    sender_peer_bytes: &[u8],
) -> Option<crate::types::NodeId> {
    let sender = crate::network::transport::node_id_of_peer_bytes(sender_peer_bytes)?;
    requester_node_id
        .is_none_or(|claimed| claimed == sender.0)
        .then_some(sender)
}

/// The peer a `LayerResult` goes to — only ever built by [`reply_target`], so a
/// reply cannot be addressed to the raw sender by accident. That is exactly how
/// four of the seven reply paths here came to answer the previous hop of a
/// chain instead of the coordinator.
#[derive(Debug, PartialEq)]
struct ReplyTo(Vec<u8>);

/// Should this segment hand its output onward rather than return it?
///
/// Extracted so the rule is testable without a worker or a network, and so the
/// three disqualifiers are stated in one place rather than as a condition that
/// grows a clause at a time.
///
/// Every "no" here is a fallback to returning the result to the coordinator,
/// which is the pre-chaining behaviour: correct, one round trip more expensive,
/// and never an error.
fn chaining_applies(
    chain: &[crate::types::ChainHop],
    is_tensor_parallel: bool,
    activations_empty: bool,
) -> bool {
    // Nobody after us: we ARE the last segment, so the result goes home.
    if chain.is_empty() {
        return false;
    }
    // A tensor-parallel forward is one slice of a layer that has to be
    // all-reduced with its siblings by the coordinator before it means
    // anything. There is nothing to hand on.
    if is_tensor_parallel {
        return false;
    }
    // Nothing to forward. An empty activation is how a failure or a
    // control-only forward looks, and passing it down the chain would turn one
    // node's problem into a silent wrong answer several hops away.
    if activations_empty {
        return false;
    }
    true
}

/// The refusal of a chained forward whose next hop this node is not connected
/// to — a run of the swarm's own making until its machines have met.
const ONWARD_UNREACHABLE: &str = "chained run could not reach the next segment";

/// Next-hop dials one peer's forwards may ask for in a minute
/// ([`dial_next_hop`]).
const NEXT_HOP_DIALS_PER_PEER: usize = 4;
/// Next-hop dials every peer's forwards together may ask for in a minute.
const NEXT_HOP_DIALS_PER_NODE: usize = 16;

/// Ask the network loop to connect to a next hop this node could not reach,
/// so the next chained run through here can go on: peer exchange alone left
/// the 3-machine rig's middle and last machines unintroduced for minutes, and
/// every chained run between them failed (#318). The network loop looks the
/// peer up in the DHT when nothing here has its address. Best effort — a full
/// command queue drops it, and the run that asked has already been refused.
///
/// The next hop is named by whoever sent the forward, so the dials one sender
/// can make this node ask for are rationed ([`NEXT_HOP_DIALS_PER_PEER`] a
/// minute, [`NEXT_HOP_DIALS_PER_NODE`] from everyone): a fresh node id per
/// forward would otherwise buy a DHT walk each (security review, 10-20). An
/// honest coordinator names each unmet hop once or twice. A metered connection
/// dials nobody for another's request (`SharedState::metered_hold_now`).
fn dial_next_hop(
    state: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    next: &crate::types::NodeId,
    sender_peer_bytes: &[u8],
) {
    if state.metered_hold_now() {
        return;
    }
    let Some(sender) = crate::network::transport::node_id_of_peer_bytes(sender_peer_bytes) else {
        return;
    };
    if !state.next_hop_dial_budget.try_spend_within(
        &sender,
        std::time::Instant::now(),
        NEXT_HOP_DIALS_PER_PEER,
        NEXT_HOP_DIALS_PER_NODE,
    ) {
        tracing::debug!(%sender, next = %next, "next-hop dial not asked: the sender's dials are spent");
        return;
    }
    // A node this one has never met is in neither list, but its network id
    // is its node id's key.
    let Some(peer_id_bytes) = state
        .resolve_peer_id_bytes(next)
        .or_else(|| crate::network::transport::node_id_to_peer_id(next).map(|p| p.to_bytes()))
    else {
        return;
    };
    let hints = state
        .peer_registry
        .get(next)
        .map(|p| p.addresses.clone())
        .unwrap_or_default();
    let _ = network_tx.try_send(NetworkCommand::DialPeer {
        peer_id_bytes,
        hints,
    });
}

/// Why this hop cannot hand a chained forward on to `next`, or `None`. A check
/// handed to a hop without `CHAINED_VERIFY` would reach the tail as a plain
/// decode step and come back as the wrong answer; a streamed one handed to a
/// hop without `CHAINED_STREAM` would lose its number, run out of order and
/// write its rows into the wrong positions; a tree of guesses handed to a hop
/// without `DRAFT_TREES` would have its rows attend their siblings and come
/// back walked wrong; a flowing tree's walk handed to a hop without
/// `RECURRENT_FLOW` would reach recurrent layers that refuse it. The
/// coordinator chains only through hops that can (`plan_chain`,
/// `dsd_stream::stream_shape`, the tree's own check); one that changed build
/// since, or that this node has not met, is told so.
fn onward_refusal(
    state: &SharedState,
    next: &crate::types::ChainHop,
    check: bool,
    streamed: bool,
    tree: bool,
    flow: bool,
    walk: bool,
) -> Option<&'static str> {
    use swarmllm_types::node::features::{
        CHAINED_STREAM, CHAINED_VERIFY, DRAFT_TREES, DRAFT_TREE_FLOW, RECURRENT_FLOW,
    };
    // First: a next hop this node has not met is in no list here, so its
    // features are unknown too — that is "dial it", not "it cannot carry it"
    // (the rig's middle machine, 2026-10-20, refused every check that way and
    // so never dialled).
    if state
        .resolve_connected_peer_id_bytes(&next.node_id)
        .is_none()
    {
        return Some(ONWARD_UNREACHABLE);
    }
    if check && !state.peer_advertises_feature(&next.node_id, CHAINED_VERIFY) {
        return Some("chained check: the next segment cannot carry it");
    }
    if streamed && !state.peer_advertises_feature(&next.node_id, CHAINED_STREAM) {
        return Some("streamed check: the next segment cannot carry it");
    }
    if tree && !state.peer_advertises_feature(&next.node_id, DRAFT_TREES) {
        return Some("tree of guesses: the next segment cannot carry it");
    }
    if flow && !state.peer_advertises_feature(&next.node_id, DRAFT_TREE_FLOW) {
        return Some("tree that flows: the next segment cannot carry it");
    }
    if walk && !state.peer_advertises_feature(&next.node_id, RECURRENT_FLOW) {
        return Some("tree that flows through recurrent layers: the next segment cannot carry it");
    }
    None
}

/// Where a chained forward's tree starts, for the next hop: a tree that flows
/// (#134 (b)) names its start beside its shape, and both go on together or
/// not at all — the start without the shape is no tree, and the shape without
/// the start a different one.
fn draft_tree_from_onward(
    chain: &[crate::types::ChainHop],
    forward: &crate::types::LayerForward,
) -> Option<u32> {
    forward
        .draft_tree_from
        .filter(|_| !chain.is_empty() && !forward.draft_parents.is_empty())
}

/// A streamed check this node walks (`streamed`: it holds a turn of the
/// stream): how many guesses it was sent, and the look-ahead past them (#382),
/// so its answer can say whether it refused one ([`walk_refusal`];
/// `forward_streams`: the turns after a refusal stood on it). `None` where the
/// walk is not this node's, or the check is a tree, never walked as a chain.
fn walk_to_judge(
    forward: &crate::types::LayerForward,
    streamed: bool,
    is_last: bool,
) -> Option<(usize, Option<u32>)> {
    (streamed
        && is_last
        && forward.spec_walk_at_tail
        && forward.draft_parents.is_empty()
        && forward.draft_tree_from.is_none())
    .then_some((forward.draft_tokens.len(), forward.stream_lookahead))
}

/// Did this node's walk of `guesses` drafts refuse one — and if so, how many
/// it kept and the token it drew in the refused one's place? A walked answer
/// is the drafts kept, then the token sampled where the walk stopped
/// (`sampling::walk_verified_positions`): all kept is `guesses + 1` tokens,
/// so any fewer is a refusal — and the coordinator restarts after it, so
/// every streamed check built on that chunk is wasted (`forward_streams`).
///
/// A walk that kept every draft refused the LOOK-AHEAD when its last token is
/// not the look-ahead the sender named (#382): the next chunk was built on
/// that guess, and the coordinator restarts exactly there
/// (`dsd_stream`'s `whole = all && lookahead == Some(next)`). Unnamed (an
/// older sender, or one that sends none), a whole walk refused nothing here.
///
/// Either way the answer is (kept, last token) — the numbers the coordinator
/// reads off the same answer, and a spare restart names (#381).
fn walk_refusal(
    guesses: usize,
    lookahead: Option<u32>,
    answer: &crate::types::LayerResult,
) -> Option<(u32, u32)> {
    if matches!(
        answer.finish_reason,
        Some(crate::types::NetworkFinishReason::Error(_))
    ) || !answer.spec_logits.is_empty()
    {
        return None;
    }
    let n = answer.token_ids.len();
    let last = *answer.token_ids.last()?;
    let refused = n <= guesses || (n == guesses + 1 && lookahead.is_some_and(|l| last != l));
    refused.then_some(((n - 1) as u32, last))
}

/// What streamed forward `seq` is to the turns before it
/// (`forward_streams::TurnKind::of`), or why it is refused. A branch goes only
/// to a tail that walks a lone stream (`dsd_stream`): one chained on, or
/// handed a tree, is refused before it takes a turn.
fn stream_turn_kind(
    forward: &crate::types::LayerForward,
    seq: u32,
) -> Result<crate::daemon::state::forward_streams::TurnKind, &'static str> {
    if forward.stream_branch.is_some()
        && (!forward.chain.is_empty()
            || !forward.spec_walk_at_tail
            || !forward.draft_parents.is_empty()
            || forward.draft_tree_from.is_some())
    {
        return Err("a spare restart goes only to a tail that walks a lone stream of checks");
    }
    crate::daemon::state::forward_streams::TurnKind::of(
        seq,
        forward.index_pos,
        forward.truncate_kv_to,
        forward.stream_branch,
    )
}

/// What streamed forward `seq` is to its stream once this node gives it up:
/// its own kind, or — where its branch is refused — what it is without one,
/// so a forward that cuts the cache back still supersedes the turns before
/// it rather than leaving its stream waiting on them (#381's security
/// review, LOW-2).
fn kind_given_up(
    forward: &crate::types::LayerForward,
    seq: u32,
) -> crate::daemon::state::forward_streams::TurnKind {
    use crate::daemon::state::forward_streams::TurnKind;
    stream_turn_kind(forward, seq).unwrap_or_else(|_| {
        TurnKind::of(seq, forward.index_pos, forward.truncate_kv_to, None)
            .unwrap_or(TurnKind::Follows)
    })
}

/// Send a sanitized error `LayerResult` back to the originating peer when
/// `LayerForward` processing fails locally. The error message is scrubbed
/// before transmission to avoid leaking internal layer topology or paths.
async fn send_error_result(
    network_tx: &mpsc::Sender<NetworkCommand>,
    reply_to: &ReplyTo,
    request_id: uuid::Uuid,
    answering: crate::types::ResultStep,
    error: &str,
) {
    tracing::warn!(request_id = %request_id, error, "LayerForward processing failed");
    send_refusal(network_tx, reply_to, request_id, answering, error).await;
}

/// [`send_error_result`]'s answer without its warning, for a refusal that is
/// the design working rather than something failing here.
async fn send_refusal(
    network_tx: &mpsc::Sender<NetworkCommand>,
    reply_to: &ReplyTo,
    request_id: uuid::Uuid,
    answering: crate::types::ResultStep,
    error: &str,
) {
    let result = crate::types::LayerResult::error(request_id, sanitize_peer_facing_error(error))
        .answering_step(answering);
    send_result_timed(network_tx, reply_to, result).await;
}

/// Who a refused forward is answered to, and which step the answer names —
/// everything [`refuse_forward`] needs from a `LayerForward`, and nothing else.
///
/// The dispatcher spawns a refusal per refused forward, so it must not carry the
/// forward itself: its activations can be 128 MB, and a burst of refusals would
/// otherwise hold every one of them until its answer was queued.
pub(super) struct RefusalAddress {
    request_id: uuid::Uuid,
    answering: crate::types::ResultStep,
    requester_node_id: Option<[u8; 32]>,
    sender_peer_bytes: Option<Vec<u8>>,
    /// What a streamed forward is to its stream's turns — a restart's
    /// refusal still supersedes the turns before it ([`kind_given_up`]: a
    /// forward whose branch is refused takes no turn as a spare, but a cut
    /// still restarts).
    kind: crate::daemon::state::forward_streams::TurnKind,
}

impl RefusalAddress {
    pub(super) fn of(forward: &crate::types::LayerForward) -> Self {
        Self {
            request_id: forward.request_id,
            answering: forward.step(),
            requester_node_id: forward.requester_node_id,
            sender_peer_bytes: forward.sender_peer_bytes.clone(),
            kind: forward
                .stream_seq
                .map(|seq| kind_given_up(forward, seq))
                .unwrap_or(crate::daemon::state::forward_streams::TurnKind::Follows),
        }
    }
}

/// Answer a forward this node will not run, before running any of it.
///
/// For the dispatcher's admission caps. The network layer acknowledged the
/// forward on arrival, so the coordinator is now waiting for a RESULT; a refusal
/// that is not sent costs it the whole segment deadline. Addressed and stamped
/// exactly as `handle_layer_forward`'s own failures are — through
/// [`reply_target`], so in a chain it reaches the coordinator rather than the
/// previous hop.
///
/// A refused STREAMED forward also gives up its place in its stream's order
/// (`ForwardStreams::refused_on_arrival`): it never reaches the handler that
/// would have taken its turn, and every later forward of the stream would
/// otherwise wait 60 s for it. Before anything else, so not even a sender that
/// cannot be answered leaves the hole.
pub(super) async fn refuse_forward(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    to: RefusalAddress,
    reason: String,
) {
    if let Some(seq) = to.answering.stream_seq {
        shared_state.forward_streams.refused_on_arrival(
            to.request_id,
            to.answering.layer_range,
            seq,
            to.kind,
        );
    }
    let Some(sender) = to.sender_peer_bytes else {
        tracing::warn!(request_id = %to.request_id, "refused LayerForward has no sender to answer");
        return;
    };
    let reply_to = reply_target(
        to.requester_node_id,
        shared_state.identity.node_id(),
        sender,
        |n| shared_state.resolve_connected_peer_id_bytes(n),
    );
    send_error_result(&network_tx, &reply_to, to.request_id, to.answering, &reason).await;
}

/// What a peer is told when it asked us for layers whose shards we do not have.
///
/// **Shared with `pipeline::remote_error_means_missing_shard`, which must
/// recognise it.** The sanitiser below deliberately replaces every
/// shard-related error with this one string before it crosses the wire, so the
/// coordinator never sees the wordings the detector was originally written
/// against ("is in a missing region", "Shard not found"). Two functions in two
/// files had to agree on a phrase and one of them was rewriting it — so a peer
/// that told us plainly it did not have the shards kept its stale claim, was
/// re-selected, and refused again.
///
/// Measured on the live swarm 2026-08-26: one peer was segment 1 of ELEVEN
/// consecutive failed pipelines in half an hour, refusing each in ~7 ms, with
/// its trust score still at the untouched default.
pub(crate) const PEER_FACING_MISSING_SHARDS: &str = "Required shards not available";

/// What a peer is allowed to be told about a failure here.
///
/// Two jobs, and only one of them is truncation: replace anything that would
/// describe this node's shard layout, and strip path separators.
///
/// **The length cap is not a security control and must not be sized as one.**
/// A leak lives in the first characters as readily as the last, which is why
/// the two `contains` arms above exist; the cap only stops a runaway string.
/// It was 100 characters, chosen before any error was written to be read by a
/// person. v0.3.111 then added the itemised memory refusal — 361 characters
/// for a typical model, and the whole point of it is the itemisation — so
/// every remote refusal arrived cut mid-word, at `4170 M`, with the breakdown
/// the release notes promised removed (external report, 2026-08-22, reproduced
/// byte-for-byte 3/3). Two changes that never met: the message got longer, and
/// nothing told the thing that shortens it.
///
/// It was 512 — the provider-body cap in `error::classify_error` — until the
/// same two changes met again: a card's out-of-memory carries what the card
/// held (`kv_budget::card_when_it_ran_out`), and on 2026-12-06 (#434, v0.3.332)
/// it gained the request the card turned down, ~690 characters with the error
/// it is added to. The first report after it from Australia's card (12-09)
/// arrived cut at "asked ": the asks the card granted after the pool gave back
/// its idle memory — the figure FUTURE_WORK #367 (d) is waiting on from the
/// field — removed, as the itemised refusal's advice was in August. 1,024
/// holds that report whole with room for a card twice the size; `a_peers_card_report_reaches_the_computer_that_asked_whole`
/// (`model_worker.rs`) fails the build when the report outgrows it, so the
/// next longer message is told about the thing that shortens it. Prior art:
/// gRPC bounds a status message only by its whole trailing-metadata limit
/// (grpc-java's `GrpcUtil.DEFAULT_MAX_HEADER_LIST_SIZE`, 8 KiB, status details
/// counted in it), never a per-message cap sized to a guess at the longest.
pub(crate) fn sanitize_peer_facing_error(error: &str) -> String {
    if error.contains("layer range") || error.contains("layer_start") {
        return "Layer configuration error".to_string();
    }
    if error.contains("No local shards") || error.contains("shard") {
        return PEER_FACING_MISSING_SHARDS.to_string();
    }
    error
        .chars()
        .take(PEER_FACING_ERROR_CHARS)
        .collect::<String>()
        .replace(['/', '\\'], "")
}

/// See [`sanitize_peer_facing_error`]. Long enough for the longest messages a
/// peer is meant to read whole: the itemised memory refusal and a card's
/// out-of-memory with what the card held.
const PEER_FACING_ERROR_CHARS: usize = 1024;

/// Is a peer-supplied layer range safe to act on for a model of `total_layers`?
///
/// `layer_range` arrives over the network and is attacker-controlled: it decides
/// which slice of a model a forward is executed against, so an unchecked value
/// is an out-of-bounds read waiting to happen. An external security audit
/// flagged this path as unverified (2026-07-28); the check was present but
/// inline and untested, which is indistinguishable from absent to anyone
/// reading, and one refactor away from actually being absent.
///
/// Both inbound transports — the request/response decrypt path and the
/// persistent pipeline stream — funnel through `handle_layer_forward`, so this
/// is the single place the range is admitted. Keep it that way: a second entry
/// point that skips this is the "one invariant, N paths" defect this codebase
/// keeps rediscovering.
///
/// Rejects an empty or inverted range as well as one running past the end —
/// `start >= end` covers both, and an empty range would otherwise reach the
/// executor as a no-op segment that still allocates and still answers.
pub(crate) fn layer_range_is_valid(start: usize, end: usize, total: usize) -> bool {
    start < end && end <= total
}

/// The most computers in a tensor-parallel group a forward may name: the
/// all-reduce's own bound (`TpAllReduceRequest` in `dispatch/mod.rs`), above
/// the planner's `MAX_TP_GROUP_SIZE` so a later planner's larger group still
/// passes an older node.
const MOST_TP_RANKS: u8 = 32;

/// Whether a forward's tensor-parallel metadata is one a coordinator could
/// have sent (#397): a group of 2 to [`MOST_TP_RANKS`], this node's rank inside
/// it, and the one layer it names inside the forward's range — the embedding
/// pass names none (`single_layer` 0, `TpPhase::EmbedOnly`). The rank and size
/// key the worker's copy of the range, so every other pair loaded the range
/// again before failing. Prior art: `torch.distributed` refuses a rank outside
/// `0..world_size` when a group forms; there is no group-forming message here,
/// so each forward is checked.
pub(crate) fn tp_meta_is_valid(
    tp: &crate::types::TensorParallelMeta,
    layer_start: usize,
    layer_end: usize,
) -> bool {
    let group = (2..=MOST_TP_RANKS).contains(&tp.tp_size) && tp.tp_rank < tp.tp_size;
    let layer = matches!(tp.phase, crate::types::TpPhase::EmbedOnly)
        || (layer_start..layer_end).contains(&(tp.single_layer as usize));
    group && layer
}

#[cfg(test)]
mod forward_cancellation_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// Aborting a spawned forward must actually stop the work, not merely drop
    /// the caller's interest in it. This is the property the whole change rests
    /// on: `CancelInference` looks up an abort handle and fires it, and if the
    /// task carried on regardless the peer would still be monopolised by work
    /// nobody will read.
    #[tokio::test]
    async fn aborting_a_forward_task_stops_it_running() {
        let finished = Arc::new(AtomicBool::new(false));
        let flag = finished.clone();
        let handle = tokio::spawn(async move {
            // Stand in for a long prefill.
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            flag.store(true, Ordering::Release);
        });

        let abort = handle.abort_handle();
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        abort.abort();
        let _ = handle.await;

        assert!(
            !finished.load(Ordering::Acquire),
            "an abandoned forward must not run to completion"
        );
    }

    /// The registry is keyed by request id, so a cancel for one request must not
    /// stop a different one running concurrently for the same peer.
    #[tokio::test]
    async fn cancelling_one_forward_leaves_another_alone() {
        let survivor_done = Arc::new(AtomicBool::new(false));
        let flag = survivor_done.clone();
        let survivor = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            flag.store(true, Ordering::Release);
        });
        let doomed = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        });

        doomed.abort_handle().abort();
        let _ = doomed.await;
        let _ = survivor.await;

        assert!(
            survivor_done.load(Ordering::Acquire),
            "an unrelated forward must keep running"
        );
    }
}

#[cfg(test)]
mod tp_meta_tests {
    use super::tp_meta_is_valid;
    use crate::types::{TensorParallelMeta, TpPhase};

    fn tp(rank: u8, size: u8, layer: u32, phase: TpPhase) -> TensorParallelMeta {
        TensorParallelMeta {
            tp_rank: rank,
            tp_size: size,
            single_layer: layer,
            phase,
        }
    }

    /// What `pipeline::tensor_parallel` sends: a rank inside a group of 2-4,
    /// one layer of the forward's range, or the embedding pass with layer 0.
    #[test]
    fn what_a_coordinator_sends_is_accepted() {
        assert!(tp_meta_is_valid(&tp(1, 2, 20, TpPhase::AttnOnly), 16, 32));
        assert!(tp_meta_is_valid(&tp(3, 4, 31, TpPhase::FfnOnly), 16, 32));
        assert!(tp_meta_is_valid(&tp(0, 2, 16, TpPhase::Full), 16, 32));
        assert!(tp_meta_is_valid(&tp(1, 2, 0, TpPhase::EmbedOnly), 16, 32));
        assert!(tp_meta_is_valid(&tp(31, 32, 16, TpPhase::Full), 16, 32));
    }

    /// #397: a rank past its group, a group of one or none, or one larger than
    /// the all-reduce takes — each would have loaded the range again.
    #[test]
    fn a_rank_outside_its_group_is_refused() {
        assert!(!tp_meta_is_valid(&tp(2, 2, 20, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(9, 4, 20, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(0, 1, 20, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(0, 0, 20, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(0, 33, 20, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(254, 255, 20, TpPhase::Full), 16, 32));
    }

    /// A layer outside the forward's range is refused, except by the
    /// embedding pass, which names none.
    #[test]
    fn a_layer_outside_the_forwards_range_is_refused() {
        assert!(!tp_meta_is_valid(&tp(0, 2, 32, TpPhase::Full), 16, 32));
        assert!(!tp_meta_is_valid(&tp(0, 2, 15, TpPhase::AttnOnly), 16, 32));
        assert!(!tp_meta_is_valid(
            &tp(0, 2, u32::MAX, TpPhase::FfnOnly),
            16,
            32
        ));
    }
}

#[cfg(test)]
mod layer_range_tests {
    use super::layer_range_is_valid;

    #[test]
    fn a_range_inside_the_model_is_accepted() {
        assert!(layer_range_is_valid(0, 16, 32));
        assert!(layer_range_is_valid(16, 32, 32)); // touching the end exactly
        assert!(layer_range_is_valid(0, 1, 1));
    }

    #[test]
    fn a_range_past_the_end_is_refused() {
        assert!(!layer_range_is_valid(0, 33, 32));
        assert!(!layer_range_is_valid(30, 64, 32));
        // u32::MAX arriving off the wire, widened to usize.
        assert!(!layer_range_is_valid(0, u32::MAX as usize, 32));
        assert!(!layer_range_is_valid(
            u32::MAX as usize,
            u32::MAX as usize,
            32
        ));
    }

    #[test]
    fn an_empty_or_inverted_range_is_refused() {
        assert!(!layer_range_is_valid(16, 16, 32)); // empty
        assert!(!layer_range_is_valid(20, 4, 32)); // inverted
        assert!(!layer_range_is_valid(0, 0, 32));
    }

    /// A manifest claiming no layers must admit nothing rather than divide by
    /// or index into an empty model.
    #[test]
    fn a_model_with_no_layers_admits_nothing() {
        assert!(!layer_range_is_valid(0, 1, 0));
        assert!(!layer_range_is_valid(0, 0, 0));
    }
}

#[cfg(test)]
mod chaining_tests {
    use super::chaining_applies;
    use crate::types::{ChainHop, NodeId};

    fn hop() -> Vec<ChainHop> {
        vec![ChainHop {
            node_id: NodeId([1u8; 32]),
            layer_range: (8, 16),
        }]
    }

    #[test]
    fn a_segment_with_somebody_after_it_hands_its_output_on() {
        assert!(chaining_applies(&hop(), false, false));
    }

    /// Each disqualifier falls back to returning the result to the
    /// coordinator, which always works. None of them is an error.
    #[test]
    fn the_last_segment_returns_its_result() {
        assert!(!chaining_applies(&[], false, false));
    }

    #[test]
    fn a_tensor_parallel_slice_is_never_chained() {
        // One slice of a layer means nothing until the coordinator all-reduces
        // it with its siblings.
        assert!(!chaining_applies(&hop(), true, false));
    }

    #[test]
    fn an_empty_activation_is_not_forwarded() {
        // That is what a failure looks like. Passing it on would turn one
        // node's problem into a silent wrong answer several hops away.
        assert!(!chaining_applies(&hop(), false, true));
    }

    use super::{asked_by_itself, judged_as, reply_target, requester_of};

    /// #389 (a): the demand count asks whose request a forward serves. An
    /// unchained forward — the ordinary split — names no requester, because
    /// its sender is the coordinator; read from the claim alone it named
    /// nobody, and the owner's own pool device's split was counted as a
    /// peer's demand (`is_pool_member` never saw who asked).
    #[test]
    fn an_unchained_forward_was_asked_by_its_sender() {
        let coordinator = libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id();
        let coordinator_id = crate::network::transport::peer_id_to_node_id(&coordinator);
        assert!(
            coordinator_id.is_some(),
            "control: an ed25519 peer has a node id"
        );
        assert_eq!(
            requester_of(None, &coordinator.to_bytes()),
            coordinator_id,
            "unchained: the authenticated sender asked"
        );

        // Chained, the sender is the previous hop, which asked nothing.
        let previous_hop = libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id();
        assert_eq!(
            requester_of(Some([9u8; 32]), &previous_hop.to_bytes()),
            Some(NodeId([9u8; 32])),
            "chained: the coordinator the forward names"
        );

        // Neither a claim nor a sender that is a node: nobody to exempt.
        assert_eq!(requester_of(None, b"not a peer id"), None);
    }

    /// The give-and-take tab goes only to a computer the network authenticated
    /// as asking. A chained forward's coordinator is a cleartext name: counted,
    /// any peer could make any computer look like it only takes.
    #[test]
    fn a_forward_goes_on_the_tab_of_the_computer_that_asked_for_itself() {
        let coordinator = libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id();
        let coordinator_id = crate::network::transport::peer_id_to_node_id(&coordinator).unwrap();
        assert_eq!(
            asked_by_itself(None, &coordinator.to_bytes()),
            Some(coordinator_id.clone()),
            "unchained: the authenticated sender"
        );
        assert_eq!(
            asked_by_itself(Some(coordinator_id.0), &coordinator.to_bytes()),
            Some(coordinator_id),
            "a chain's first hop: the coordinator asked it directly"
        );
        let previous_hop = libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id();
        assert_eq!(
            asked_by_itself(Some([9u8; 32]), &previous_hop.to_bytes()),
            None,
            "further down a chain: the named coordinator is not authenticated"
        );
        assert_eq!(asked_by_itself(None, b"not a peer id"), None);
    }

    /// A chained prompt pass reaches the second peer from the FIRST peer, a
    /// computer serving its own range that may share a single part: the
    /// swarm-use gate judges the coordinator the forward names, never that
    /// hop — judged as the hop, an honest coordinator's split was refused and
    /// the refusing node barred (pre-release review of v0.3.271).
    #[test]
    fn a_chained_prompt_pass_is_judged_as_its_coordinator_not_the_hop_before() {
        let coordinator = crate::types::NodeId([0xC0; 32]);
        let previous_hop = crate::types::NodeId([0x11; 32]);
        assert_eq!(
            judged_as(Some(coordinator.0), &previous_hop),
            coordinator,
            "chained: the coordinator the forward names"
        );
        assert_eq!(
            judged_as(None, &previous_hop),
            previous_hop,
            "unchained: the sender IS the coordinator"
        );
    }

    /// The bug this prevents: in a chain the previous hop hands the work along
    /// and stops caring, while the coordinator waits on the tail. Replying to
    /// the sender sends the answer to a node that is not expecting it, and the
    /// request hangs until the deadline.
    #[test]
    fn the_tail_of_a_chain_answers_the_coordinator_not_its_predecessor() {
        let coordinator = NodeId([9u8; 32]);
        let me = NodeId([3u8; 32]);
        let predecessor_bytes = b"previous-hop".to_vec();

        let to = reply_target(Some(coordinator.0), &me, predecessor_bytes.clone(), |n| {
            (n == &coordinator).then(|| b"coordinator".to_vec())
        });
        assert_eq!(to.0, b"coordinator".to_vec());
    }

    /// An unchained forward is unaffected: sender and requester are the same
    /// node, so this resolves to where the result already went.
    #[test]
    fn an_unchained_forward_still_answers_its_sender() {
        let coordinator = NodeId([9u8; 32]);
        let me = NodeId([3u8; 32]);
        let to = reply_target(Some(coordinator.0), &me, b"sender".to_vec(), |_| {
            Some(b"coordinator".to_vec())
        });
        // Same node either way — the point is that resolving does not break it.
        assert_eq!(to.0, b"coordinator".to_vec());
    }

    /// A coordinator we have no live route to falls back to the sender, which
    /// is right for every unchained forward and no worse than before.
    #[test]
    fn an_unreachable_requester_falls_back_to_the_sender() {
        let me = NodeId([3u8; 32]);
        let to = reply_target(Some([9u8; 32]), &me, b"sender".to_vec(), |_| None);
        assert_eq!(to.0, b"sender".to_vec());

        // And a forward with no requester at all — an older node — is unchanged.
        let to = reply_target(None, &me, b"sender".to_vec(), |_| Some(b"x".to_vec()));
        assert_eq!(to.0, b"sender".to_vec());
    }

    /// A chained hop that FAILS answers the coordinator, exactly as its result
    /// would have. The early failures answered the sender — in a chain the
    /// previous hop, which is not waiting and drops it — so the coordinator sat
    /// out its whole segment deadline (290 s on the 2026-09-25 composite-
    /// failover run) for a refusal the tail had sent within milliseconds.
    #[tokio::test]
    async fn a_chained_hop_that_fails_tells_the_coordinator_not_its_predecessor() {
        let identity = crate::identity::Identity::generate();
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        let coordinator = NodeId([9u8; 32]);
        state
            .peer_id_map
            .insert(coordinator.clone(), b"coordinator".to_vec());
        state.connected_node_ids.insert(coordinator.clone());

        // A model this node knows nothing about: the first early failure.
        let forward = crate::types::LayerForward {
            request_id: uuid::Uuid::from_u128(7),
            sequence_num: 1,
            index_pos: 40,
            activations: vec![0u8; 16],
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("not-held-here".into()),
            layer_range: (21, 28),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: Some(b"previous-hop".to_vec()),
            requester_node_id: Some(coordinator.0),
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
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        super::handle_layer_forward(state, tx, forward).await;

        match rx.recv().await {
            Some(crate::types::NetworkCommand::SendTensorResult {
                target_peer_bytes,
                result,
            }) => {
                assert_eq!(
                    target_peer_bytes,
                    b"coordinator".to_vec(),
                    "the refusal must reach the node that is waiting for it"
                );
                assert!(
                    matches!(
                        result.finish_reason,
                        Some(crate::types::NetworkFinishReason::Error(_))
                    ),
                    "and it must be a refusal"
                );
            }
            _ => panic!("a failed forward must be answered"),
        }
    }

    /// A chained forward whose next hop this node has not met is refused
    /// before the worker runs it, naming why — the 3-machine rig's middle
    /// machine ran every check of a stream and lost each answer (#318).
    #[tokio::test]
    async fn a_chained_forward_that_cannot_go_on_is_refused_before_the_work() {
        let identity = crate::identity::Identity::generate();
        let me = identity.node_id().clone();
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            identity,
            db,
            executor,
            None,
        );
        let model_id = crate::types::ModelId("held-here".into());
        let shards: Vec<_> = [(0u32, 0u32, 8u32), (1, 8, 16), (2, 16, 24)]
            .iter()
            .map(|&(index, a, b)| crate::types::ShardInfo {
                index,
                layer_range: (a, b),
                size_bytes: 1,
                hash: [0u8; 32],
                tensors: vec![],
            })
            .collect();
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: model_id.clone(),
                name: "m".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 24,
                num_params_billions: 1.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 3,
                shard_count: 3,
                shards,
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: me.clone(),
                publish_date: chrono::Utc::now(),
                license: String::new(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        state.model_registry.record_shard_holder(
            crate::types::ShardId {
                model_id: model_id.clone(),
                index: 1,
            },
            me,
        );
        let coordinator = NodeId([9u8; 32]);
        state
            .peer_id_map
            .insert(coordinator.clone(), b"coordinator".to_vec());
        state.connected_node_ids.insert(coordinator.clone());
        // A machine this one has never met: in no list here, features unknown.
        let unmet = crate::identity::Identity::generate().node_id().clone();
        let unmet_peer = crate::network::transport::node_id_to_peer_id(&unmet)
            .unwrap()
            .to_bytes();
        let forward = crate::types::LayerForward {
            request_id: uuid::Uuid::from_u128(8),
            sequence_num: 1,
            index_pos: 40,
            activations: vec![0u8; 16],
            format: crate::types::TensorFormat::FP32,
            model_id,
            layer_range: (8, 16),
            tp_meta: None,
            vision_embeddings: None,
            chain: vec![crate::types::ChainHop {
                node_id: unmet,
                layer_range: (16, 24),
            }],
            // A real key: the dial is rationed per sender, so a sender that is
            // no peer buys none (`dial_next_hop`).
            sender_peer_bytes: Some(
                libp2p::identity::Keypair::generate_ed25519()
                    .public()
                    .to_peer_id()
                    .to_bytes(),
            ),
            requester_node_id: Some(coordinator.0),
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            // A check: its next hop's features are unknown, which must read as
            // "not met", not "cannot carry it".
            spec_logits_requested: true,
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
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        tokio::time::timeout(
            std::time::Duration::from_secs(30),
            super::handle_layer_forward(state.clone(), tx, forward),
        )
        .await
        .expect("answered without waiting on a worker");
        match rx.recv().await {
            Some(crate::types::NetworkCommand::DialPeer { peer_id_bytes, .. }) => {
                assert_eq!(
                    peer_id_bytes, unmet_peer,
                    "the hop it could not reach, by its key"
                );
            }
            other => panic!("the next hop must be dialled, got {other:?}"),
        }
        match rx.recv().await {
            Some(crate::types::NetworkCommand::SendTensorResult {
                target_peer_bytes,
                result,
            }) => {
                assert_eq!(target_peer_bytes, b"coordinator".to_vec());
                assert!(
                    matches!(
                        &result.finish_reason,
                        Some(crate::types::NetworkFinishReason::Error(reason))
                            if reason == super::ONWARD_UNREACHABLE
                    ),
                    "refused for the hop it cannot reach, not for what a worker said: {:?}",
                    result.finish_reason
                );
            }
            _ => panic!("a chained forward that cannot go on must be answered"),
        }
    }

    /// Never address ourselves. A forward claiming we are our own coordinator
    /// would otherwise loop the result back into this node.
    #[test]
    fn a_forward_naming_us_as_the_requester_replies_to_the_sender() {
        let me = NodeId([3u8; 32]);
        let to = reply_target(Some(me.0), &me, b"sender".to_vec(), |_| {
            Some(b"self".to_vec())
        });
        assert_eq!(to.0, b"sender".to_vec());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt is kept, and found again, only for the computer that sent the
    /// pass as its own: never for a hop that hands on another's.
    #[test]
    fn a_pass_handed_on_for_another_computer_keeps_no_prompt() {
        let coordinator = crate::types::NodeId([1u8; 32]);
        let own = Some(coordinator.clone());
        for (sender, chained, named, keeps) in [
            (own.clone(), false, None, true),
            (own.clone(), false, Some([1u8; 32]), true),
            (own.clone(), false, Some([2u8; 32]), false),
            (own.clone(), true, None, false),
            (own.clone(), true, Some([1u8; 32]), false),
            (None, false, None, false),
        ] {
            let whose = keeps_prompts_for(sender.clone(), chained, named);
            assert_eq!(
                whose,
                keeps.then(|| coordinator.clone()),
                "{sender:?} {chained} {named:?}"
            );
        }
    }

    /// The exact string an external tester received on 2026-08-22, and what
    /// produced it: the worker's message carries a `Worker: ` prefix, the cap
    /// was 100, and 100 - 8 is where `4170 M` stops. Reproduced 3/3 on their
    /// side, byte-for-byte.
    #[test]
    fn a_memory_refusal_reaches_the_peer_whole() {
        let refusal = "Worker: Service unavailable: meta-llama-3.1-8b-instruct-q4-k-m needs about \
             5454 MB of memory: 4170 MB of weights, 1024 MB of KV cache for a 8192-token context \
             (typical conversation), 260 MB of embeddings, tables and overhead. This node's budget \
             allows 4000 MB and 1200 MB is already in use. Raise `resources.max_ram_mb`, or free \
             memory by unloading another model.";
        let out = sanitize_peer_facing_error(refusal);
        assert!(
            out.contains("4170 MB of weights"),
            "the breakdown was cut mid-unit again: {out}"
        );
        assert!(
            out.contains("unloading another model"),
            "the refusal must survive to the part that says what to do: {out}"
        );
        assert!(
            !out.ends_with(" M"),
            "cut mid-unit — the shape of the original report: {out}"
        );
    }

    /// The cap is a runaway guard, not a security control — but it still caps.
    #[test]
    fn a_runaway_message_is_still_bounded() {
        let huge = "x".repeat(10_000);
        assert_eq!(
            sanitize_peer_facing_error(&huge).chars().count(),
            PEER_FACING_ERROR_CHARS
        );
    }

    /// The two jobs that ARE about disclosure keep working, and are checked
    /// before the cap so no length can smuggle them through.
    #[test]
    fn shard_layout_is_never_described_to_a_peer() {
        assert_eq!(
            sanitize_peer_facing_error("bad layer range 10..18 for model x"),
            "Layer configuration error"
        );
        assert_eq!(
            sanitize_peer_facing_error("No local shards for meta-llama"),
            "Required shards not available"
        );
        assert!(
            !sanitize_peer_facing_error("failed reading /home/user/.local/share/swarmllm/x.bin")
                .contains('/'),
            "path separators must still be stripped"
        );
    }

    fn test_state() -> Arc<SharedState> {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;

        let temp = tempfile::tempdir().unwrap();
        let db = Database::open(temp.path()).unwrap();
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            Identity::generate(),
            db,
            Arc::new(tokio::sync::Mutex::new(ModelExecutor::new())),
            None,
        );
        state
    }

    /// A registry entry whose capability advertises `features`, its `parts`
    /// parts recorded as its parts list would record them (#91 (2j): a
    /// capability's own list is not read).
    fn entry_saying(
        state: &SharedState,
        node: &crate::types::NodeId,
        features: u64,
        parts: u32,
    ) -> crate::types::PeerInfo {
        let capability = crate::types::NodeCapability {
            issued_at_ms: 0,
            inference_held_because: None,
            coord: None,
            node_id: node.clone(),
            gpu: None,
            cpu: None,
            ram_total_mb: 0,
            ram_available_mb: 0,
            ram_model_budget_mb: None,
            ram_room_stood_mb: None,
            host_asked: None,
            apple_graphics: None,
            disk_available_mb: 0,
            bandwidth_mbps: 0.0,
            hosted_shards: Default::default(),
            max_contribution: crate::types::ContributionLevel::Moderate,
            part_upload_mbps: None,
            home_parts_unlimited: false,
            uptime_seconds: 0,
            version: env!("CARGO_PKG_VERSION").into(),
            region: None,
            est_tokens_per_sec_7b: 0.0,
            os: None,
            observed_latencies: vec![],
            relay_capable: false,
            protocol_version: 0,
            features,
            features_more: Default::default(),
            relay_reservations: vec![],
            anchor_mode: false,
            can_serve_inference: true,
            auto_manage: None,
            updates_itself: None,
            update_trouble: None,
            card_unread: None,
            last_run: None,
            storage: None,
            models_served: None,
            resident_layers: Vec::new(),
            worker_ends: Vec::new(),
            part_moves: Vec::new(),
            planned_runs: Vec::new(),
            rtt_minima: Vec::new(),
            context_ceiling_tokens: None,
            model_load_ms_per_gib: None,
            model_memory_ceiling_mb: None,
            machine_room_beside_card_mb: None,
            card_room_mb: None,
            card_budget_mb: None,
            processor_tokens_per_sec_7b: None,
        };
        for index in 0..parts {
            state.model_registry.record_shard_holder(
                crate::types::ShardId {
                    model_id: crate::types::ModelId("m".into()),
                    index,
                },
                node.clone(),
            );
        }
        crate::types::PeerInfo {
            node_id: node.clone(),
            addresses: vec![],
            capability: Some(capability),
            last_seen: chrono::Utc::now(),
            latency_ms: None,
            trust_score: 0.5,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        }
    }

    /// **A later hop of a chain takes the hop before's word for a coordinator
    /// it has not heard from** (pre-release review of v0.3.272). The scheduler
    /// plans a holder it reaches only through a relay, and such a hop is
    /// connected to nobody it would recognise as the coordinator, so #403's
    /// rule alone refused every chain through it. The word is taken only from
    /// a sender advertising `JUDGES_THE_COORDINATOR` — an older one judged an
    /// unheard coordinator allowed — and never over a refusal on record.
    #[test]
    fn a_chained_pass_naming_an_unheard_coordinator_takes_the_judging_hops_word() {
        use crate::daemon::state::swarm_use::SwarmUse;
        use crate::types::NodeId;
        use swarmllm_types::node::features::{ALL, JUDGES_THE_COORDINATOR};
        let state = test_state();
        let coordinator = NodeId([0xC0; 32]);
        let judging_hop = NodeId([0x11; 32]);
        let older_hop = NodeId([0x12; 32]);
        state.peer_registry.insert(
            judging_hop.clone(),
            entry_saying(&state, &judging_hop, ALL, 0),
        );
        state.peer_registry.insert(
            older_hop.clone(),
            entry_saying(&state, &older_hop, ALL & !JUDGES_THE_COORDINATOR, 0),
        );
        assert_eq!(
            swarm_use_of_forward(&state, Some(coordinator.0), &judging_hop),
            SwarmUse::Allowed,
            "the hop before judged it by #403's rule before chaining"
        );
        assert_eq!(
            swarm_use_of_forward(&state, Some(coordinator.0), &older_hop),
            SwarmUse::NotHeardFrom,
            "an older hop judged an unheard coordinator allowed: no word taken"
        );
        let stranger = NodeId([0x13; 32]);
        assert_eq!(
            swarm_use_of_forward(&state, Some(coordinator.0), &stranger),
            SwarmUse::NotHeardFrom,
            "a sender with nothing on record says nothing"
        );
        // Unchained, the sender IS the coordinator: there is no hop before.
        assert_eq!(
            swarm_use_of_forward(&state, None, &stranger),
            SwarmUse::NotHeardFrom
        );
        assert_eq!(
            swarm_use_of_forward(&state, Some(stranger.0), &stranger),
            SwarmUse::NotHeardFrom,
            "a forward naming its own sender is unchained"
        );
        // A coordinator on record as refused stays refused, whoever chained it.
        state.peer_registry.insert(
            coordinator.clone(),
            entry_saying(&state, &coordinator, ALL, 0),
        );
        assert_eq!(
            swarm_use_of_forward(&state, Some(coordinator.0), &judging_hop),
            SwarmUse::TooFewParts { held: 0 }
        );
        // And one on record as allowed is allowed from any hop.
        state.peer_registry.insert(
            coordinator.clone(),
            entry_saying(&state, &coordinator, 0, 2),
        );
        assert!(swarm_use_of_forward(&state, Some(coordinator.0), &older_hop).is_allowed());
    }

    fn fresh_peer() -> libp2p::PeerId {
        libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id()
    }

    /// A forward names its next hop, so whoever sends forwards chooses what
    /// this node dials — and a hop nobody here knows costs a DHT walk. One
    /// sender buys [`NEXT_HOP_DIALS_PER_PEER`] a minute however many names it
    /// invents; another sender still gets its own (security review, 10-20).
    #[test]
    fn a_sender_buys_only_a_few_next_hop_dials() {
        let state = test_state();
        let (tx, mut rx) = mpsc::channel(64);
        let flooder = fresh_peer().to_bytes();
        for _ in 0..(NEXT_HOP_DIALS_PER_PEER + 3) {
            let next = crate::network::transport::peer_id_to_node_id(&fresh_peer()).unwrap();
            dial_next_hop(&state, &tx, &next, &flooder);
        }
        let mut asked = 0;
        while let Ok(NetworkCommand::DialPeer { .. }) = rx.try_recv() {
            asked += 1;
        }
        assert_eq!(asked, NEXT_HOP_DIALS_PER_PEER);
        let next = crate::network::transport::peer_id_to_node_id(&fresh_peer()).unwrap();
        dial_next_hop(&state, &tx, &next, &fresh_peer().to_bytes());
        assert!(
            matches!(rx.try_recv(), Ok(NetworkCommand::DialPeer { .. })),
            "another sender's dial is its own"
        );
    }

    /// A metered connection dials nobody for another node's request.
    #[test]
    fn a_metered_connection_dials_no_next_hop() {
        use crate::identity::Identity;
        use crate::inference::executor::ModelExecutor;
        use crate::storage::db::Database;
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.auto_manage.on_metered_connection = crate::config::MeteredConnection::Pause;
        let (state, _, _) = SharedState::new(
            config,
            Identity::generate(),
            Database::open(temp.path()).unwrap(),
            Arc::new(tokio::sync::Mutex::new(ModelExecutor::new())),
            None,
        );
        let (tx, mut rx) = mpsc::channel(4);
        let next = crate::network::transport::peer_id_to_node_id(&fresh_peer()).unwrap();
        dial_next_hop(&state, &tx, &next, &fresh_peer().to_bytes());
        assert!(rx.try_recv().is_err());
    }

    /// A forward the dispatcher's caps turned away is ANSWERED, where it used to
    /// be dropped after the network layer had acknowledged it — so the
    /// coordinator waited out its whole segment deadline for a refusal made in
    /// microseconds. The answer goes to whoever is waiting (in a chain the
    /// coordinator, not the previous hop), names the step, and says something
    /// the coordinator re-plans on without retracting this node's shards.
    #[tokio::test]
    async fn a_refused_forward_is_answered_to_the_coordinator_naming_its_step() {
        let state = test_state();
        let coordinator = crate::types::NodeId([3u8; 32]);
        state.connected_node_ids.insert(coordinator.clone());
        state
            .peer_id_map
            .insert(coordinator.clone(), b"coordinator".to_vec());
        let request_id = uuid::Uuid::new_v4();
        let forward = crate::types::LayerForward {
            request_id,
            sequence_num: 0,
            index_pos: 17,
            activations: vec![0u8; 4096],
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (4, 12),
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: Some(b"previous hop".to_vec()),
            tp_meta: None,
            requester_node_id: Some(coordinator.0),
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
        let (tx, mut rx) = mpsc::channel(4);
        refuse_forward(
            state,
            tx,
            RefusalAddress::of(&forward),
            super::super::peer_work_refusal(),
        )
        .await;

        let Ok(NetworkCommand::SendTensorResult {
            target_peer_bytes,
            result,
        }) = rx.try_recv()
        else {
            panic!("a refused forward must be answered, not dropped");
        };
        assert_eq!(target_peer_bytes, b"coordinator".to_vec());
        assert_eq!(result.request_id, request_id);
        assert_eq!(
            result.answers_step,
            Some(crate::types::ResultStep {
                index_pos: 17,
                layer_range: (4, 12),
                stream_seq: None,
            })
        );
        let Some(crate::types::NetworkFinishReason::Error(reason)) = result.finish_reason else {
            panic!("the answer must carry the refusal");
        };
        assert!(
            crate::inference::router::message_means_peer_cannot_serve(&reason),
            "the coordinator must bar this node and re-plan: {reason}"
        );
        assert!(
            matches!(
                crate::error::reclassify_flattened_error(&reason),
                Some(crate::error::SwarmError::ServiceUnavailable(_))
            ),
            "the class must survive the wire: {reason}"
        );
        assert!(
            !crate::inference::pipeline::remote_error_means_missing_shard(&reason),
            "busy is not a missing shard — the holder claims must stay: {reason}"
        );
    }

    /// A walk of 2 guesses answers 3 tokens when it kept both, fewer when it
    /// refused one — read as the guesses kept and the token drawn in the
    /// refused one's place, the numbers a spare restart names (#381). Only a
    /// refusal marks the stream: a whole answer, an error and a logits answer
    /// (walked at the coordinator) say nothing here.
    #[test]
    fn only_a_walk_that_kept_fewer_than_every_guess_refused_one() {
        let walked = |ids: &[u32]| {
            let mut r = crate::types::LayerResult::error(uuid::Uuid::nil(), String::new());
            r.finish_reason = None;
            r.token_ids = ids.to_vec();
            r
        };
        assert!(
            walk_refusal(2, None, &walked(&[7, 8, 9])).is_none(),
            "both kept"
        );
        assert!(
            walk_refusal(2, None, &walked(&[7, 5])) == Some((1, 5)),
            "the second refused"
        );
        assert!(
            walk_refusal(2, None, &walked(&[5])) == Some((0, 5)),
            "the first refused"
        );
        assert!(walk_refusal(2, None, &walked(&[])).is_none(), "no answer");
        let failed = crate::types::LayerResult::error(uuid::Uuid::nil(), "x");
        assert!(
            walk_refusal(2, Some(4), &failed).is_none(),
            "an error refused nothing"
        );
        let mut logits = walked(&[5]);
        logits.spec_logits = vec![vec![0.0]; 3];
        assert!(
            walk_refusal(2, Some(4), &logits).is_none(),
            "not walked here"
        );
    }

    /// #382: both drafts kept, but the far end drew 9 where the next chunk
    /// was built on the look-ahead 4 — the coordinator restarts there, so the
    /// turns after it are stale. Drawn 4, the next chunk stands.
    #[test]
    fn a_whole_walk_that_drew_other_than_the_lookahead_refused_it() {
        let walked = |ids: &[u32]| {
            let mut r = crate::types::LayerResult::error(uuid::Uuid::nil(), String::new());
            r.finish_reason = None;
            r.token_ids = ids.to_vec();
            r
        };
        assert!(
            walk_refusal(2, Some(4), &walked(&[7, 8, 9])) == Some((2, 9)),
            "the look-ahead refused"
        );
        assert!(
            walk_refusal(2, Some(4), &walked(&[7, 8, 4])).is_none(),
            "the look-ahead kept"
        );
        assert!(
            walk_refusal(2, Some(4), &walked(&[7, 5])) == Some((1, 5)),
            "a draft refused, whatever the look-ahead"
        );
        assert!(
            walk_refusal(0, Some(4), &walked(&[4])).is_none(),
            "a lone look-ahead kept"
        );
        assert!(
            walk_refusal(0, Some(4), &walked(&[6])) == Some((0, 6)),
            "a lone look-ahead refused"
        );
    }

    /// #382 end to end at the far end: the look-ahead a forward CARRIES is the
    /// one its walk is judged by — a capture that dropped it would read the
    /// same answer as a whole walk (gotcha #516: plant the non-default).
    #[test]
    fn the_lookahead_a_streamed_check_carries_is_what_its_walk_is_judged_by() {
        let mut forward = crate::types::LayerForward {
            request_id: uuid::Uuid::nil(),
            sequence_num: 0,
            index_pos: 17,
            activations: Vec::new(),
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (16, 80),
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            tp_meta: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: vec![7, 8],
            spec_logits_requested: true,
            spec_walk_at_tail: true,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: Some(3),
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: Some(4),
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        };
        let mut answer = crate::types::LayerResult::error(uuid::Uuid::nil(), String::new());
        answer.finish_reason = None;
        answer.token_ids = vec![7, 8, 9];
        let (guesses, lookahead) = walk_to_judge(&forward, true, true).expect("walked here");
        assert_eq!((guesses, lookahead), (2, Some(4)));
        assert!(
            walk_refusal(guesses, lookahead, &answer).is_some(),
            "drew 9 where the next chunk stood on 4"
        );
        assert_eq!(walk_to_judge(&forward, false, true), None, "no stream");
        assert_eq!(walk_to_judge(&forward, true, false), None, "not the tail");
        forward.draft_parents = vec![0, 1, 2];
        assert_eq!(walk_to_judge(&forward, true, true), None, "a tree");
    }

    /// #381: a spare restart goes only to a tail walking a lone stream —
    /// chained on, not walked here, or a tree, it is refused before it takes
    /// a turn — and a well-formed one is read as the kind it names.
    #[test]
    fn a_spare_restart_is_taken_only_by_a_tail_walking_a_lone_stream() {
        use crate::daemon::state::forward_streams::TurnKind;
        let spare = crate::types::LayerForward {
            request_id: uuid::Uuid::nil(),
            sequence_num: 0,
            index_pos: 17,
            activations: Vec::new(),
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (16, 80),
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            tp_meta: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: vec![7, 8],
            spec_logits_requested: true,
            spec_walk_at_tail: true,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: Some(3),
            truncate_kv_to: Some(17),
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: Some(4),
            block_rows_wanted: None,
            stream_branch: Some(crate::types::StreamBranch::Spare {
                of: 2,
                kept: 1,
                token: 5,
            }),
            flow_walk: None,
            fresh_slice: false,
        };
        assert_eq!(
            stream_turn_kind(&spare, 3),
            Ok(TurnKind::Spare {
                of: 2,
                kept: 1,
                token: 5
            })
        );
        let mut chained = spare.clone();
        chained.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([1u8; 32]),
            layer_range: (48, 80),
        }];
        let mut unwalked = spare.clone();
        unwalked.spec_walk_at_tail = false;
        let mut tree = spare.clone();
        tree.draft_parents = vec![0, 1, 2];
        for refused in [&chained, &unwalked, &tree] {
            assert!(stream_turn_kind(refused, 3).is_err(), "{refused:?}");
            // Refused as a spare, its cut still restarts the stream: the
            // turns before it are not left for the stream to wait on.
            assert_eq!(kind_given_up(refused, 3), TurnKind::Restarts);
        }
        let mut uncut = chained.clone();
        uncut.truncate_kv_to = None;
        assert_eq!(kind_given_up(&uncut, 3), TurnKind::Follows);
        assert_eq!(
            kind_given_up(&spare, 3),
            stream_turn_kind(&spare, 3).unwrap()
        );
        let mut restart = chained.clone();
        restart.stream_branch = None;
        assert_eq!(
            stream_turn_kind(&restart, 3),
            Ok(TurnKind::Restarts),
            "a chain's own restart is still one"
        );
        restart.truncate_kv_to = None;
        assert_eq!(stream_turn_kind(&restart, 3), Ok(TurnKind::Follows));
    }
}

#[cfg(test)]
mod forward_positions_tests {
    use super::turn_wait;
    use crate::inference::tensor_util::forward_positions;
    use crate::inference::tensor_util::{tensor_to_bytes, tensor_to_bytes_q8_0};
    use candle_core::{DType, Device, Tensor};

    /// Field report #004: a 20-token prompt pass of a 2048-wide model reached a
    /// later segment as 163,860 bytes and was counted as 40,965 tokens. Counted
    /// from the shape it is 20, in either encoding a peer may have chosen.
    #[test]
    fn a_hidden_state_prompt_pass_counts_its_positions_not_its_bytes() {
        let f32_pass =
            tensor_to_bytes(&Tensor::zeros((1, 20, 2048), DType::F32, &Device::Cpu).unwrap())
                .unwrap();
        assert_eq!(f32_pass.len(), 163_860, "fixture: the reported payload");
        assert_eq!(forward_positions(&f32_pass, true, true), 20);
        let q8_pass =
            tensor_to_bytes_q8_0(&Tensor::zeros((1, 366, 2048), DType::F32, &Device::Cpu).unwrap())
                .unwrap();
        assert_eq!(forward_positions(&q8_pass, true, true), 366);
        let step = tensor_to_bytes(&Tensor::zeros((1, 1, 2048), DType::F32, &Device::Cpu).unwrap())
            .unwrap();
        assert_eq!(
            forward_positions(&step, true, false),
            1,
            "a decode step is one"
        );
        let check =
            tensor_to_bytes(&Tensor::zeros((1, 5, 2048), DType::F32, &Device::Cpu).unwrap())
                .unwrap();
        assert_eq!(
            forward_positions(&check, true, false),
            5,
            "a check counts its guesses"
        );
    }

    #[test]
    fn a_first_segment_counts_its_text_or_its_token_ids() {
        assert_eq!(
            forward_positions("x".repeat(400).as_bytes(), false, true),
            100
        );
        assert_eq!(forward_positions(&7i64.to_le_bytes(), false, false), 1);
        let ids: Vec<u8> = [1i64, 2, 3, 4, 5]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        assert_eq!(forward_positions(&ids, false, false), 5);
        assert_eq!(forward_positions(&[], false, true), 1, "never zero");
    }

    /// A first segment reads TEXT only on a whole pass from 0: a piece of a
    /// pass (#171) and a resumed kept pass (#10) carry ids — 512 of them are 512
    /// positions, not the 1,024 the text estimate would read in 4,096 bytes.
    #[test]
    fn a_piece_of_a_prompt_is_counted_as_the_token_ids_it_carries() {
        use crate::inference::model_worker::first_segment_input_is_text;
        assert!(first_segment_input_is_text(0, false, false, false));
        assert!(
            !first_segment_input_is_text(0, false, true, false),
            "the first piece"
        );
        assert!(
            !first_segment_input_is_text(512, false, true, false),
            "a later piece"
        );
        assert!(
            !first_segment_input_is_text(2240, true, false, false),
            "a resumed pass"
        );
        assert!(
            !first_segment_input_is_text(17, false, false, false),
            "a decode step"
        );
        assert!(
            first_segment_input_is_text(0, true, false, true),
            "a picture's prompt, kept for the next question"
        );
        let piece: Vec<u8> = (0..512i64).flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(
            forward_positions(
                &piece,
                false,
                first_segment_input_is_text(0, false, true, false)
            ),
            512
        );
    }

    /// A piece of a prompt pass waits for the one before it as long as its
    /// coordinator would wait for a forward; a check keeps the short wait.
    #[test]
    fn a_piece_waits_its_turn_as_long_as_its_coordinator_would() {
        let mut f = crate::types::LayerForward {
            request_id: uuid::Uuid::nil(),
            sequence_num: 0,
            index_pos: 512,
            activations: Vec::new(),
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (12, 28),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: Some(1),
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: Some(crate::types::PromptSpan {
                start: 0,
                end: 2048,
            }),
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        };
        let piece = turn_wait(&f);
        assert_eq!(
            piece,
            std::time::Duration::from_secs(crate::inference::pipeline::SEGMENT_TIMEOUT_MAX_SECS)
        );
        f.prompt_span = None;
        assert_eq!(
            turn_wait(&f),
            crate::daemon::state::forward_streams::STREAM_TURN_WAIT
        );
        assert!(piece > turn_wait(&f));
    }
}
