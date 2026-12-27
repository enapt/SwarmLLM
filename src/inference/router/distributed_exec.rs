//! Distributed inference execution paths. Handles `execute_request` (the
//! per-request router entry), `execute_distributed_batch` (batched flavour),
//! and `finalize_request` (shared stats/credit accounting for both local and
//! distributed completions).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::mpsc;

use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::chat_template;
use crate::inference::pipeline::PipelineExecutor;
use crate::inference::scheduler::{PipelineScheduler, Purpose};
use crate::types::{InferenceRequest, NetworkCommand, PipelineAssignment};

use super::spot_check::{check_distributed_result, settle_participant_trust, ResultCheck};
use super::types::{deliver_result, InferenceOutput, QueuedRequest, StreamingTokenTx};

const MODEL_LOAD_WAIT_SECS: u64 = 60;

/// How long a request waits for the startup pass to register the models this
/// node holds (#460): the pass starts 2 s after the daemon and parses headers
/// only, so seconds; past this the request is planned without them, as before.
const LOCAL_MODELS_REGISTERED_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Finalize a completed request: update stats and apply credit charges.
/// When `escrow_id` is `Some`, the escrow already deducted credits — skip the
/// direct charge to avoid double-billing the local API consumer.
pub(super) async fn finalize_request(
    shared_state: &SharedState,
    // `None` only on the in-process local path, whose requests never reach a
    // peer. Every path that can plan peers passes its sender, so the peers it
    // ran segments on are told the request is over (`release_request_on_peers`).
    network_tx: Option<&mpsc::Sender<NetworkCommand>>,
    request: &InferenceRequest,
    output: &Result<InferenceOutput, SwarmError>,
    escrow_id: Option<uuid::Uuid>,
) {
    // A finished split reply is kept with its prompt where it ran, sent in
    // place of the release (FUTURE_WORK #433 (3)).
    let keep = crate::inference::pipeline::take_reply_keep(request.id);
    if let Some(network_tx) = network_tx {
        release_request_on_peers(shared_state, network_tx, request.id, keep.as_ref());
    }
    if let Err(ref e) = output {
        crate::log_failure!(
            e,
            request_id = %request.id,
            model = %request.model_id,
            error = %e,
            "Inference request failed"
        );
        // Told to the person at the dashboard — unless they are who ended it:
        // Stop pressed while a model loads or a prompt is read came back as an
        // "Inference failed" notice (#724).
        if !crate::inference::cancel::reader_left(request, Some(e)) {
            shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "inference",
                    "inference_failed",
                    format!("Inference failed: {}", e),
                )
                .with_model(request.model_id.0.clone())
                .with_detail_str(format!("{}", e))
                .with_toast("warning", 5000),
            );
        }

        // Refund the escrow if one was created. Without this, a failed
        // request leaves credits locked until the 5-minute cleanup tick
        // (which only fires on `expires_at` expiry — itself defaulted to
        // a generous window). Credit enforcement isn't gating real users
        // yet, but the bookkeeping has to be correct for when it is.
        if let Some(eid) = escrow_id {
            match shared_state
                .credits
                .escrow_manager
                .refund_escrow(eid, &shared_state.credits.credit_balance)
                .await
            {
                Ok(amount) => {
                    tracing::info!(
                        request_id = %request.id,
                        escrow_id = %eid,
                        amount,
                        "DIAG: refunded escrow on inference failure"
                    );
                }
                Err(re) if crate::credit::escrow::already_settled(&re) => {
                    // The expiry sweep got there first. `ESCROW_TTL_SECS` is
                    // 10 minutes and a distributed request can legitimately run
                    // longer, so this is the ORDINARY outcome for a long
                    // request, not a fault — the credits were refunded, by the
                    // other path. Warning about it (and claiming a retry that
                    // will never come, because the entry is gone) reported
                    // correct accounting as broken accounting: a tester whose
                    // request ran 816 s cited this line as evidence the ledger
                    // had been left "in a bad state".
                    tracing::debug!(
                        request_id = %request.id,
                        escrow_id = %eid,
                        "Escrow was already settled by the expiry sweep — nothing to refund"
                    );
                }
                Err(re) => {
                    // Don't propagate — the user already got their failure.
                    // Log so the cleanup sweep can still mop up.
                    tracing::warn!(
                        request_id = %request.id,
                        escrow_id = %eid,
                        error = %re,
                        "Escrow refund failed; cleanup tick will retry"
                    );
                }
            }
        }
    }

    // Local API requests use NodeId([0; 32]) as requester sentinel
    let is_local_api_request = request.requester == crate::types::NodeId([0u8; 32]);

    if let Ok(ref result) = output {
        // `requests_served` is deliberately NOT bumped here. This is the
        // router's own completion hook and it fires for local API requests too,
        // so counting it made a user's own chat register as "requests your
        // computer handled for others". Serving is recorded at
        // `SharedState::record_peer_serve`. The all-requests total is counted
        // in `publish_request_trace`, which every path crosses; counted here
        // as well, each request the router answered was two (#724).

        // Emit inference completion activity
        {
            let display = shared_state.model_registry.display_name(&request.model_id);
            let total_tokens = result.prompt_tokens + result.completion_tokens;
            shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "inference",
                    "inference_completed",
                    format!(
                        "Completed on {} — {} prompt + {} generated = {} total tokens ({})",
                        display,
                        result.prompt_tokens,
                        result.completion_tokens,
                        total_tokens,
                        result.finish_reason,
                    ),
                )
                .with_model(request.model_id.0.clone())
                .with_detail_num(total_tokens as i64)
                .with_detail_str(result.finish_reason.clone()),
            );
        }

        // Credit operations:
        // - Per-layer earn credits are handled in process_local_segment
        //   and handle_layer_forward (each node earns for layers it processed)
        // - Here we debit the local API consumer for requesting inference
        // - Skip if escrow was used — escrow already deducted the estimated cost
        // - Pool members (slaves): charge goes to the MASTER's balance via credit forward.
        //   The slave's dashboard is fully usable; usage is billed to the pool owner.
        // Snapshot both fields from a single pool_state read so the later
        // pool_tx-held branch doesn't need a nested pool_state.read(). Tokio's
        // RwLock is write-preferring; nesting two reads on different locks lets
        // a queued write on pool_state stall the inference completion path.
        let (is_pool_member, pool_id_opt) = {
            let ps = shared_state.credits.pool_state.read().await;
            let me = shared_state.identity.node_id();
            let pid = ps.as_ref().map(|s| s.pool_id.clone());
            let member = pid.as_ref().map(|p| p != me).unwrap_or(false);
            (member, pid)
        };
        if is_local_api_request && escrow_id.is_none() {
            let total_tokens = result.prompt_tokens + result.completion_tokens;
            let spent = crate::credit::ledger::RATE_INFERENCE_CONSUME * total_tokens as i64;

            if is_pool_member {
                // Slave device: forward the spend to the master's balance.
                // Use the same credit forward mechanism as earning, but negative.
                // Clone the sender out of the RwLock guard before awaiting so a
                // concurrent PoolManager start/stop doesn't stall behind this send.
                let pool_tx = shared_state.credits.pool_tx.read().await.clone();
                if let Some(tx) = pool_tx {
                    let my_id = shared_state.identity.node_id();
                    if let Some(pid) = pool_id_opt.clone() {
                        let forward = crate::pool::crypto::create_credit_forward(
                            &shared_state.identity,
                            &pid,
                            my_id,
                            &pid,
                            -spent, // negative = spend deduction
                        );
                        let _ = tx
                            .send(crate::pool::types::PoolCommand::ProcessCreditForward { forward })
                            .await;
                        tracing::info!(
                            spent,
                            request_id = %request.id,
                            "DIAG: forwarded inference spend to pool owner"
                        );
                    }
                }
            } else {
                // Normal node or pool owner: charge locally
                if let Err(e) = crate::credit::ledger::apply_credit_direct_noted(
                    &shared_state.credits.credit_balance,
                    &shared_state.db,
                    -spent,
                    crate::credit::ledger::CreditDelta::Spending,
                    "inference_charge",
                )
                .await
                {
                    tracing::warn!(error = %e, "Failed to persist credit spend");
                }
                tracing::info!(
                    spent,
                    total_tokens,
                    request_id = %request.id,
                    "DIAG: spent credits for consuming inference"
                );
            }
        }
    }

    // Release the KV this request holds in the WORKER, whose store is a
    // different process's and which nothing above reaches.
    //
    // Unconditional, session or not: the worker keys its entries by REQUEST id
    // — `session_id` rides along on the IPC message and nothing reads it — so
    // the next turn of a conversation arrives under a new id and can never
    // find this entry. What carries a conversation forward there is the prefix
    // cache, whose snapshot is taken before the entry is cleared.
    //
    // The `Generate` handlers already clear their own on the way out; a
    // SEGMENT's entry had nothing, and sat fully charged against the shared
    // budget until the ten-minute idle sweep. On a small node a few finished
    // turns then refuse the next prompt — reported live with `live_mb`
    // identical across three refusals spanning two conversations, one of them
    // already finished (report #019).
    if let Some(keep) = keep.filter(|k| k.reaches(shared_state.identity.node_id())) {
        crate::inference::pipeline::keep_reply_here(shared_state, request.id, &keep).await;
    }
    shared_state
        .model_process_pool
        .release_request_kv(request.id)
        .await;

    // Clean up per-request KV-cache entries now that the request is done.
    // EXCEPT when the request has a session_id — those entries persist for
    // multi-turn reuse. They'll be cleaned up by the TTL-based expiry instead.
    if request.session_id.is_none() {
        let req_id_str = request.id.to_string();
        shared_state.kv_cache_store.cleanup_request_id(&req_id_str);
    } else {
        tracing::debug!(
            request_id = %request.id,
            session_id = ?request.session_id,
            "Preserving KV-cache for multi-turn session"
        );
    }
}

/// Tell every peer this request ran segments on, in any attempt, that it is
/// over — so each frees the conversation's cache now (#238).
///
/// A peer serving a SEGMENT is told nothing else: `release_request_kv` reaches
/// only this node's workers, and a peer's cache for a finished reply stayed for
/// as long as its own timers allowed, refusing live conversations meanwhile
/// (report #005). The message is the existing `CancelInference`, which every
/// version handles — nothing is in flight to abort, the peer's pool forgets
/// the conversation, and its worker drops the cache. Called once per REQUEST,
/// after its last attempt: a cancel by request id reaches every worker, and a
/// retry under the same id must never meet one (gotcha #749). Best effort and
/// never waits: a full network queue only leaves the peer to its timers.
///
/// Where the reply registered a keep (FUTURE_WORK #433 (3)), a peer holding a
/// segment of its plan that advertises `features::KEEPS_REPLY` is sent
/// `KeepReply` instead: the same end, with the conversation stored first.
pub(super) fn release_request_on_peers(
    shared_state: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request_id: uuid::Uuid,
    keep: Option<&crate::inference::pipeline::ReplyKeep>,
) {
    let peers = shared_state.take_request_peers(request_id);
    let mut told = 0usize;
    let mut kept = 0usize;
    for peer in &peers {
        let Some(target_peer_bytes) = shared_state.resolve_peer_id_bytes(peer) else {
            continue;
        };
        let message = match keep.filter(|k| {
            k.reaches(peer)
                && shared_state.peer_advertises_feature(peer, swarmllm_types::features::KEEPS_REPLY)
        }) {
            Some(keep) => {
                kept += 1;
                crate::types::SwarmMessage::KeepReply(keep.message(request_id))
            }
            None => crate::types::SwarmMessage::CancelInference(swarmllm_types::CancelInference {
                request_id,
            }),
        };
        let sent = network_tx.try_send(NetworkCommand::SendDirectMessage {
            target_peer_bytes,
            message,
            delivery_request_id: None,
        });
        told += usize::from(sent.is_ok());
    }
    if !peers.is_empty() {
        tracing::debug!(
            %request_id,
            peers = peers.len(),
            told,
            kept,
            "Told the peers this request ran on that it is over, so they free its memory"
        );
    }
}

/// Execute a batch of distributed inference requests concurrently.
///
/// Each request gets its own pipeline. They share the active_count
/// and are finalized independently.
pub(super) async fn execute_distributed_batch(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    scheduler: PipelineScheduler,
    batch: Vec<QueuedRequest>,
    active_count: Arc<AtomicUsize>,
    queue_notify: Arc<tokio::sync::Notify>,
) {
    // Pair each JoinHandle with the request_id of the spawned task so the
    // panic-recovery arm below can clean up `active_pipelines` too — the
    // normal-completion path inside the spawn removes the entry, but a
    // panic bypasses that. Without the pair, a panicked request leaves a
    // permanent `active_pipelines` entry that blocks shard pruning and
    // inflates the scheduler's local-load metric.
    let mut handles: Vec<(uuid::Uuid, tokio::task::JoinHandle<bool>)> =
        Vec::with_capacity(batch.len());

    for queued in batch {
        let shared_state = shared_state.clone();
        let network_tx = network_tx.clone();
        let scheduler = scheduler.clone();
        let active_count = active_count.clone();
        let queue_notify = queue_notify.clone();

        let request_id = queued.request.id;
        handles.push((
            request_id,
            tokio::spawn(async move {
                let request = queued.request;
                let result_tx = queued.result_tx;
                let token_tx = queued.token_tx;
                let trace = queued.trace;
                trace.mark_dequeued();

                let output = execute_request(
                    shared_state.clone(),
                    network_tx.clone(),
                    scheduler,
                    request.clone(),
                    token_tx,
                    trace.clone(),
                )
                .await;
                // The attempt is over — there is no retry on the batched path.
                // Same point in the sequence as `dispatch_single`, so both
                // paths salvage before anything interprets the outcome.
                let output = super::salvaged_reply_if_lost(&shared_state, request.id, output);
                let output = super::naming_a_build_with_room(&shared_state, output, &request).await;
                trace.finish_from(&request, &output);
                shared_state.publish_request_trace(&trace);

                finalize_request(&shared_state, Some(&network_tx), &request, &output, None).await;
                shared_state.release_request_state(&request.id);
                // Decrement active_count and wake drain_queue so the next queued
                // request can dispatch (without notify, the queue stalls until a
                // new Submit arrives).
                active_count.fetch_sub(1, Ordering::Relaxed);
                queue_notify.notify_one();
                deliver_result(&request, result_tx, output, &trace, "distributed_batch");
                true // task completed normally, already decremented
            }),
        ));
    }

    // Wait for all requests in the batch to complete.
    // Only decrement if the task panicked BEFORE it could decrement itself.
    for (request_id, handle) in handles {
        match handle.await {
            Ok(_) => {} // task already decremented
            Err(_) => {
                // Panic: clean up both counters AND the active_pipelines
                // entry the panicked task would have removed on its
                // normal-exit path. Without this, the entry stays
                // forever and blocks shard pruning (gotcha #85).
                shared_state.release_request_state(&request_id);
                active_count.fetch_sub(1, Ordering::Relaxed);
                queue_notify.notify_one();
            }
        }
    }
}

/// How long to wait for the DHT provider results we just asked for before
/// giving up on assembling a pipeline.
///
/// The query fired a few lines earlier is fire-and-forget, so on the FIRST
/// request for a model — including every request after a restart, since holder
/// claims are rebuilt from gossip — the holder cache is still empty and assembly
/// fails with "No node available". The user sees a hard error and a manual retry
/// seconds later succeeds. Reproduced independently twice on 2026-07-26.
///
/// Kept short: a model that genuinely has no holder should still fail quickly.
const DHT_ASSEMBLY_GRACE: std::time::Duration = std::time::Duration::from_millis(1500);
const DHT_ASSEMBLY_POLL: std::time::Duration = std::time::Duration::from_millis(250);

/// How long after this node starts a plan that found no holder for part of a
/// model keeps waiting for its peers' parts lists (#575).
///
/// A peer's parts list lands a few seconds after a start, not at once: over
/// seven restarts of the live node on 2026-12-10 the Australian holder's list
/// of Qwen3.8-27B came 5.1-6.4 s after the first log line, once 22 s. A split
/// asked in between was refused "No reachable node holds layers 21-62 … the
/// peer that held that piece has gone" — 17:52:17.735Z, 24 ms after that list
/// arrived, the 1.5 s grace having just run out — of a computer that had not
/// gone anywhere. Every update restarts a node, so every release opened the
/// window for whoever asked first.
///
/// Prior art: Cassandra holds client traffic at a start until gossip settles
/// (`Gossiper.waitToSettle`: at least 5 s, polled each second until the
/// endpoint states stop changing; CASSANDRA-4288), and Petals' client builds no
/// route before its first reading of the swarm (`RemoteSequenceManager.ready`).
/// Here only the plan that already FAILED for lack of holders waits, polling as
/// the grace above does: a model held here, or one whose holders are known,
/// never waits, and a request the swarm can serve goes the moment the list
/// lands. One that cannot be served is answered at the window's end.
const START_HOLDERS_WINDOW: std::time::Duration = std::time::Duration::from_secs(30);

/// Whether a plan short of holders in this node's first seconds waits out the
/// start window (#575). A/B: `SWARMLLM_START_HOLDERS_WAIT=0` keeps the 1.5 s
/// grace alone, as before.
fn start_holders_wait_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_START_HOLDERS_WAIT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// How long a plan that found no holder for part of a model waits for one:
/// the grace, or — `since_start` into this node's life — until the start
/// window closes, whichever is longer.
fn holder_grace(since_start: std::time::Duration, start_window: bool) -> std::time::Duration {
    if !start_window {
        return DHT_ASSEMBLY_GRACE;
    }
    DHT_ASSEMBLY_GRACE.max(START_HOLDERS_WINDOW.saturating_sub(since_start))
}

/// Whether a plan refused for ROOM in the start window waits too. A/B:
/// `SWARMLLM_START_WAIT_FOR_ROOM=0` answers it at once, as before.
fn start_wait_for_room_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_START_WAIT_FOR_ROOM")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Whether a plan's FIRST failure waits for holders heard later, and for how
/// long — the one answer [`assemble_awaiting_dht`] asks.
///
/// No holder known for part of the model: the grace, or the start window's
/// rest ([`holder_grace`]). The known holders short of room: only inside the
/// start window, which it waits out the same way — in a node's first seconds
/// the holder with room can be one whose parts list has not landed. Twice on
/// 2026-12-21 the live node, asked ~20 s after a restart, was refused "Not
/// enough memory in the swarm" for a 3B model in ~150 ms: the one holder heard
/// from had no room; the other, connected, sent the list naming its copy 4 s
/// and 10 s later (a list past 512 parts goes in pieces, seconds apart). After
/// the window the holders are settled and the refusal is answered at once — a
/// wait there would only delay it. Anything else never waits.
fn wait_for_holders(
    first: &SwarmError,
    since_start: std::time::Duration,
    start_window: bool,
) -> Option<std::time::Duration> {
    if assembly_failed_for_lack_of_holders(first) {
        return Some(holder_grace(since_start, start_window));
    }
    let short_of_room = matches!(first, SwarmError::SwarmShortOfMemory { .. });
    (short_of_room
        && start_window
        && since_start < START_HOLDERS_WINDOW
        && start_wait_for_room_on())
    .then(|| holder_grace(since_start, true))
}

/// How long a request from a computer short of the parts it needs to use the
/// swarm is held while those parts are on their way (#517 (E)) — about what a
/// fresh install's first two parts took on the real swarm (asked ~20 s after
/// the start, landed ~10 s later, 2026-12-21), with room for a slower link.
const OWN_PARTS_WAIT: std::time::Duration = std::time::Duration::from_secs(60);
/// How long it is held while a part is being WRITTEN at [`OWN_PARTS_WAIT`]'s
/// end: something is coming, and refusing it then sent its owner away a few
/// seconds before it landed (a streamed probe, 2026-12-21: the pass asked its
/// parts ~57 s in, the minute ran out with both on their way).
const OWN_PARTS_WAIT_WHILE_WRITTEN: std::time::Duration = std::time::Duration::from_secs(120);
/// How often a held request looks again.
const OWN_PARTS_POLL: std::time::Duration = std::time::Duration::from_secs(1);
/// How long after the parts land before the held request is planned: a landed
/// part is announced at once (`announce_shard_acquired`, `finish_p2p_shard`),
/// and other computers judge this one by that announcement — a plan made the
/// instant the verdict here changed could reach a computer it had not reached.
const OWN_PARTS_ANNOUNCE_SETTLE: std::time::Duration = std::time::Duration::from_secs(2);
/// The first this long of a node's life counts as "on their way" before any
/// part is asked: the download pass asked a fresh install's parts ~20 s in.
const OWN_PARTS_ASKED_WITHIN: std::time::Duration = std::time::Duration::from_secs(90);

/// Whether a refused request waits for this computer's own parts (#517 (E)).
/// A/B: `SWARMLLM_WAIT_FOR_OWN_PARTS=0` refuses it at once, as before.
fn own_parts_wait_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_WAIT_FOR_OWN_PARTS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Whether the parts this computer needs before other computers run its
/// requests are on their way, `since_start` into its life: auto-manage
/// fetches them (on, and not held by a metered connection), and a part is
/// being written now or the first download pass has not had time to ask.
fn own_parts_on_their_way(shared: &SharedState, since_start: std::time::Duration) -> bool {
    shared
        .models
        .auto_manage_enabled
        .load(std::sync::atomic::Ordering::Relaxed)
        && !shared.metered_hold_now()
        && (!shared.models.shard_download_claims.is_empty() || since_start < OWN_PARTS_ASKED_WITHIN)
}

/// Room the download pass must have for a hold to wait on it: no part it
/// fetches is smaller (the smallest catalogue model's, qwen2.5-0.5b's, are
/// 335 MB).
const OWN_PARTS_MIN_ROOM_BYTES: u64 = 100 * 1024 * 1024;

/// Whether the download pass has room to fetch a part: the budget it plans by
/// (`scoring`'s `StorageReading`) leaves at least [`OWN_PARTS_MIN_ROOM_BYTES`]
/// — never under the disk's reserve (#1143) nor at this node's own limit,
/// where it fetches nothing and a hold would wait out its minute for nothing
/// (pre-release review, 2026-12-21).
fn room_to_fetch_a_part(shared: &SharedState) -> bool {
    let reading = crate::model::auto_manage::StorageReading::now(shared);
    reading.budget().remaining(reading.held_bytes) >= OWN_PARTS_MIN_ROOM_BYTES
}

/// Hold a request refused because this computer does not yet share the parts
/// other computers ask of it, while those parts are on their way — at most
/// [`OWN_PARTS_WAIT`]. True when they landed (and their announcement had
/// [`OWN_PARTS_ANNOUNCE_SETTLE`] to spread): plan it again. False when they
/// were not on their way, did not land in time, or its reader left: the
/// refusal stands.
///
/// A new install is refused for its first ~30 s on the real swarm, and its
/// owner's first question usually comes inside them: it was answered "this
/// one shares 0 … try again", 6 s before the parts that let it through landed
/// (the first-hour probe, 2026-12-21). Prior art: gRPC's `wait_for_ready` —
/// a call on a channel that is still connecting waits for it, bounded by the
/// call's deadline, instead of failing fast; and the Chrome component
/// updater's on-demand update for what the user is waiting on. Only a refusal
/// whose cause is already being fixed waits: the shortfall alone, with
/// auto-manage off or held, is answered at once as before.
async fn hold_for_own_parts(
    shared: &SharedState,
    request: &InferenceRequest,
    trace: &crate::inference::trace::RequestTrace,
    since_start: std::time::Duration,
    room_to_fetch: bool,
) -> bool {
    if !own_parts_wait_on() || !room_to_fetch || !own_parts_on_their_way(shared, since_start) {
        return false;
    }
    trace.note_fetching_own_parts(true);
    let landed = hold_while_they_come(shared, request, since_start).await;
    trace.note_fetching_own_parts(false);
    landed
}

/// [`hold_for_own_parts`]'s wait, once it is decided to hold.
async fn hold_while_they_come(
    shared: &SharedState,
    request: &InferenceRequest,
    since_start: std::time::Duration,
) -> bool {
    tracing::info!(
        request_id = %request.id,
        model = %request.model_id,
        parts_shared = shared.parts_toward_using_the_swarm(),
        parts_on_their_way = shared.models.shard_download_claims.len(),
        "DIAG: this computer's own parts are on their way — holding the request until they \
         land instead of refusing it (#517)"
    );
    // tokio's clock: a test with the runtime's time paused runs the wait.
    let held = tokio::time::Instant::now();
    loop {
        if shared.swarm_use_here().is_allowed() {
            tokio::time::sleep(OWN_PARTS_ANNOUNCE_SETTLE).await;
            tracing::info!(
                request_id = %request.id,
                held_ms = held.elapsed().as_millis() as u64,
                "DIAG: this computer's own parts landed — planning the request it held"
            );
            return true;
        }
        let waited = held.elapsed();
        let out_of_time = waited >= OWN_PARTS_WAIT
            && (shared.models.shard_download_claims.is_empty()
                || waited >= OWN_PARTS_WAIT_WHILE_WRITTEN);
        if out_of_time
            || request.is_cancelled()
            || !own_parts_on_their_way(shared, since_start + held.elapsed())
        {
            tracing::info!(
                request_id = %request.id,
                held_ms = held.elapsed().as_millis() as u64,
                cancelled = request.is_cancelled(),
                "DIAG: this computer's own parts did not land while the request was held — \
                 it is refused"
            );
            return false;
        }
        tokio::time::sleep(OWN_PARTS_POLL).await;
    }
}

/// Assemble a pipeline, giving holders' own announcements a brief chance to
/// land if the first attempt finds no holder — a peer that has just connected
/// sends its parts list straight after its capability (#359). A DHT provider
/// record is never one of them: it names a place to ask a download of, never
/// a holder a plan may send work to (`ModelRegistry::shard_holders`, #177).
///
/// Only retries the "nothing known to serve this" case. Any other scheduling
/// error is returned immediately — waiting would add latency without changing
/// the outcome.
#[allow(clippy::too_many_arguments)]
async fn assemble_awaiting_dht(
    shared: &SharedState,
    trace: &crate::inference::trace::RequestTrace,
    scheduler: &PipelineScheduler,
    model_id: &crate::types::ModelId,
    local_node_id: &crate::types::NodeId,
    request: &InferenceRequest,
    prompt: crate::inference::scheduler::cached_prefix::PromptPlan,
    since_start: std::time::Duration,
) -> Result<PipelineAssignment, SwarmError> {
    let request_id = request.id;
    let keep = request.keep;
    let prompt_tokens = prompt.tokens;
    // Learn the model's geometry BEFORE pricing anyone's memory, if this node
    // holds no part of it. `max_hostable_layers` charges a peer for the
    // prompt's KV cache from `head_count_kv` / `head_dim`, which live in the
    // header — and without them it charges nothing, which is how a warm 6 GB
    // card was handed 24 layers of an 8,111-token prompt and died in attention
    // with no standby (gotcha #447).
    //
    // Here rather than inside the scheduler because `assemble_pipeline_for` is
    // synchronous and this is a fetch; this function is already the place a
    // plan waits for something to land before being made, which is what its
    // DHT grace below does.
    //
    // Best effort and bounded — see `ensure_model_geometry`. It adds no fetch
    // that was not already happening: every distributed coordinator's
    // `extract_model_cache` pulls the same header into the same directory, so
    // this only moves it ahead of the plan that needed it.
    scheduler.ensure_model_geometry(model_id).await;
    // A real request: every routing line is wanted at `info`, which is what
    // the diagnostics guide's "why did my machine run this itself" answer
    // reads (`scheduler::Purpose`).
    let plan = || {
        scheduler.assemble_pipeline_for(
            model_id,
            local_node_id,
            request_id,
            Purpose::Route,
            prompt.clone(),
            keep,
        )
    };
    let mut first = plan();
    let asked = tokio::time::Instant::now();
    if matches!(first, Err(SwarmError::TooFewPartsToUseTheSwarm { .. }))
        && hold_for_own_parts(
            shared,
            request,
            trace,
            since_start,
            room_to_fetch_a_part(shared),
        )
        .await
    {
        first = plan();
    }
    // The node is older by the time held: the start window below must not
    // grant a second wait for a minute already spent (pre-release review,
    // 2026-12-21: a hold, then a stale 29 s window — ~90 s to a refusal).
    let since_start = since_start + asked.elapsed();
    let Err(err) = first else {
        if let Ok(ref a) = first {
            // Book this plan's demand on each peer before anyone else is
            // scheduled. A peer's own free-memory figure reaches us every 30 s
            // and cannot mention what we decided three milliseconds ago
            // (gotcha #457).
            scheduler.record_peer_commitments(a, local_node_id, prompt_tokens);
        }
        return first;
    };
    let Some(grace) = wait_for_holders(&err, since_start, start_holders_wait_on()) else {
        return Err(err);
    };
    if matches!(err, SwarmError::SwarmShortOfMemory { .. }) {
        tracing::info!(
            %request_id,
            model = %model_id,
            started_ms_ago = since_start.as_millis() as u64,
            wait_ms = grace.as_millis() as u64,
            short = %err,
            "DIAG: this node started moments ago and the holders heard from have no room — waiting \
             for the rest of its peers' parts lists before answering (#575)"
        );
    } else if grace > DHT_ASSEMBLY_GRACE {
        tracing::info!(
            %request_id,
            model = %model_id,
            started_ms_ago = since_start.as_millis() as u64,
            wait_ms = grace.as_millis() as u64,
            missing = %err,
            "DIAG: this node started moments ago — waiting for its peers' parts lists before \
             answering that no one holds part of this model (#575)"
        );
    }
    let assignment = retry_within_grace(
        err,
        grace,
        DHT_ASSEMBLY_POLL,
        a_holder_heard_later_may_change,
        || request.is_cancelled(),
        plan,
    )
    .await?;
    scheduler.record_peer_commitments(&assignment, local_node_id, prompt_tokens);
    tracing::info!(
        %request_id,
        model = %model_id,
        "Pipeline assembled after waiting for DHT provider results"
    );
    Ok(assignment)
}

/// Try `attempt` again every `poll` until it succeeds or `grace` has passed,
/// and answer with the LATEST failure, never the first.
///
/// The latest attempt was planned with every holder the first one knew and
/// whatever the DHT added since, so its gap is the real one; the first's is
/// only what this node knew before it asked. On 2026-10-27 the first read "No
/// reachable node holds layers 28-79" of a 70B whose far holder held all of
/// them — the second attempt lacked records for only 37, 42, 46 and 69, the
/// DHT's answers for those still on their way — and the hint told the owner to
/// download what was missing. The first was kept while the errors were
/// stringly typed and a retry could only say "No node available"; every
/// attempt now names its own gap.
///
/// An attempt that fails in a way no holder heard later can change
/// (`keep_waiting` false) is answered at once: a 30 s start window (#575) spent
/// re-planning a refusal this node's own settings made would hold the request
/// for nothing (pre-release review, 2026-12-10). A request its reader stopped
/// (`cancelled`) is answered at the next poll: the request runs in its own task,
/// so a dropped caller does not end the wait, which holds a router slot and the
/// model's in-use mark until it does (pre-release review, Fable, 2026-12-10).
/// The router records it as cancelled whatever it answers (`finish_from`).
/// Prior art: tokio-util's `CancellationToken` — a waiting task checks for
/// cancellation at each await point; this loop already wakes every poll.
async fn retry_within_grace<T>(
    first: SwarmError,
    grace: std::time::Duration,
    poll: std::time::Duration,
    keep_waiting: impl Fn(&SwarmError) -> bool,
    cancelled: impl Fn() -> bool,
    mut attempt: impl FnMut() -> Result<T, SwarmError>,
) -> Result<T, SwarmError> {
    // tokio's clock, not std's: the same clock in production, and a test with
    // the runtime's time paused can run the wait without sleeping through it.
    let deadline = tokio::time::Instant::now() + grace;
    let mut latest = first;
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(poll).await;
        if cancelled() {
            return Err(latest);
        }
        match attempt() {
            Ok(done) => return Ok(done),
            Err(later) if !keep_waiting(&later) => return Err(later),
            Err(later) => latest = later,
        }
    }
    Err(latest)
}

/// A gap the wait for holders did not close, as the caller should hear it:
/// held by nobody (`ModelPartialInSwarm`) or by a holder that may come back
/// (`ModelIncompleteInSwarm`) — [`SharedState::gap_in_the_swarm`] decides.
/// Any other failure passes through.
fn the_gap_as_it_stands(shared: &SharedState, err: SwarmError) -> SwarmError {
    match err {
        SwarmError::ModelIncompleteInSwarm {
            model_id,
            layer,
            span,
        } => shared.gap_in_the_swarm(&crate::types::ModelId(model_id), layer, span),
        other => other,
    }
}

/// Did assembly fail because no node is known to hold what we need, as opposed
/// to a real scheduling constraint?
///
/// Only this case benefits from waiting — the holder cache may simply not have
/// been populated yet.
fn assembly_failed_for_lack_of_holders(err: &SwarmError) -> bool {
    // Matched on the TYPE, because matching the prose broke silently. The
    // scheduler's wording changed to "No reachable node holds the part of …" on
    // 2026-08-10 and neither substring below matches it, so the DHT wait — the
    // whole point of which is "the holder cache may simply not be populated
    // yet" — stopped firing for the commonest missing-holder failure and nobody
    // saw a thing. The remaining substrings cover the `PipelineError` forms that
    // are still stringly-typed.
    if matches!(err, SwarmError::ModelIncompleteInSwarm { .. }) {
        return true;
    }
    let msg = err.to_string();
    msg.contains("No node available") || msg.contains("No shard holders")
}

/// Whether a plan's failure may still change as more holders are heard of:
/// none known for part of the model, or the known ones short of room — a holder
/// not heard from yet can answer either (#575: at a start, the computer with
/// room was the one whose parts list had not landed). Any other failure is
/// final for this wait and is answered at once.
fn a_holder_heard_later_may_change(err: &SwarmError) -> bool {
    assembly_failed_for_lack_of_holders(err) || matches!(err, SwarmError::SwarmShortOfMemory { .. })
}

/// At most this many holders a refused plan left out as not connected are
/// dialled after it ([`dial_holders_left_out`]).
const DIALS_AFTER_A_REFUSED_PLAN: usize = 4;

/// Ask the network to connect to holders of `model_id` this computer has heard
/// of but is not connected to, after a plan the connected ones could not make
/// ([`a_holder_heard_later_may_change`]: no holder of a part, or none with
/// room). A fresh install, 2026-12-21: its first question's plan found the one
/// connected holder of the reference model with no room and was refused — "Not
/// enough memory in the swarm" — for ~90 s, while the second holder, heard of
/// 47 s in, stayed unconnected until 107 s in (`left_out=not connected`).
///
/// Those holding the most of the model first, and only within the request's
/// scope (`pool::scope::request_scope`: private mode, a pool, a computer that
/// may not use the swarm yet). The refused request is not held for them — a
/// failure answers no later than before — the next one finds them connected.
/// The network loop skips a peer already connected or being dialled and looks
/// one up in the DHT when nothing here knows its address
/// (`NetworkCommand::DialPeer`, bounded there). Prior art: libp2p's
/// request-response dials an unconnected peer on demand. Returns how many were
/// asked for. A/B `SWARMLLM_DIAL_LEFT_OUT_HOLDERS=0`.
fn dial_holders_left_out(
    shared: &SharedState,
    network_tx: &mpsc::Sender<NetworkCommand>,
    model_id: &crate::types::ModelId,
    keep: crate::types::KeepAsked,
    err: &SwarmError,
) -> usize {
    if !a_holder_heard_later_may_change(err)
        || std::env::var("SWARMLLM_DIAL_LEFT_OUT_HOLDERS").as_deref() == Ok("0")
    {
        return 0;
    }
    let Some(manifest) = shared.model_registry.get_manifest(model_id) else {
        return 0;
    };
    let scope = crate::pool::scope::request_scope(shared, model_id, keep);
    let me = shared.identity.node_id().clone();
    let mut parts_held: std::collections::HashMap<crate::types::NodeId, usize> =
        std::collections::HashMap::new();
    for shard in &manifest.shards {
        let part = crate::types::ShardId {
            model_id: model_id.clone(),
            index: shard.index,
        };
        for holder in shared.model_registry.shard_holders(&part) {
            *parts_held.entry(holder).or_default() += 1;
        }
    }
    let mut left_out: Vec<(crate::types::NodeId, usize)> = parts_held
        .into_iter()
        .filter(|(node, _)| {
            *node != me
                && !shared.connected_node_ids.contains(node)
                && !shared.peer_reachable_via_relay(node)
                && scope.as_ref().is_none_or(|s| s.contains(node))
        })
        .collect();
    left_out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));
    let mut asked = 0;
    for (node, _) in left_out.into_iter().take(DIALS_AFTER_A_REFUSED_PLAN) {
        let Some(peer_id_bytes) = shared
            .resolve_peer_id_bytes(&node)
            .or_else(|| crate::network::transport::node_id_to_peer_id(&node).map(|p| p.to_bytes()))
        else {
            continue;
        };
        let hints = shared
            .peer_registry
            .get(&node)
            .map(|p| p.addresses.clone())
            .unwrap_or_default();
        if network_tx
            .try_send(NetworkCommand::DialPeer {
                peer_id_bytes,
                hints,
            })
            .is_ok()
        {
            asked += 1;
        }
    }
    if asked > 0 {
        tracing::info!(
            model = %model_id,
            dialled = asked,
            "DIAG: a plan was refused while holders of this model were heard of but not connected \
             — dialling them, so the next request can reach them (#517)"
        );
    }
    asked
}

/// The plan for a request naming a LoRA adapter: ONE segment, on this node,
/// over every layer — or a refusal saying why there cannot be one.
///
/// An adapter is registered on the computer it was added to and nowhere else,
/// so no peer can apply it, and a plan that mixed adapted local layers with
/// plain remote ones would answer from neither model. The scheduler is not
/// asked: it would price peers this request can never use. The adapter's
/// shapes are checked against the model's geometry here, so one made for a
/// different model is refused with a reason rather than failing inside a
/// matmul (`docs/FUTURE_WORK.md` #110).
fn lora_local_assignment(
    shared_state: &SharedState,
    model_id: &crate::types::ModelId,
    local_node_id: &crate::types::NodeId,
    request_id: uuid::Uuid,
    adapter_id: &str,
) -> Result<PipelineAssignment, SwarmError> {
    let meta = shared_state
        .adapter_registry
        .get(adapter_id)
        .ok_or_else(|| {
            SwarmError::Validation(format!(
                "LoRA adapter '{adapter_id}' is not registered on this computer"
            ))
        })?;
    if !shared_state.has_complete_split_model(model_id) {
        return Err(SwarmError::Validation(format!(
            "LoRA adapters run only on the computer they were added to, and it must hold ALL \
             of the model — {model_id} is not complete here. Download every part of it, or \
             leave out lora_adapter."
        )));
    }
    // Copied out at once: the header is a map guard, not to be held. No
    // header, no plan — the fit check is what keeps a half-applied adapter
    // from answering, so it is not skipped for want of one.
    let (architecture, block_count, embedding_length, q_width, kv_width, moe) = shared_state
        .gguf_meta_for(model_id)
        .map(|g| {
            (
                g.architecture.clone(),
                g.block_count,
                g.embedding_length,
                g.head_count * g.head_dim,
                g.head_count_kv * g.head_dim,
                g.expert_count > 0 || g.tensors.keys().any(|k| k.contains("_exps")),
            )
        })
        .ok_or_else(|| {
            SwarmError::Validation(format!(
                "LoRA adapter '{adapter_id}': {model_id}'s header is not readable here yet — \
                 try again once the model has finished loading"
            ))
        })?;
    let target = crate::model::lora::AdapterTarget {
        architecture: &architecture,
        block_count,
        embedding_length,
        q_width,
        kv_width,
        moe,
    };
    crate::model::lora::check_fits(&meta, &target).map_err(|why| {
        SwarmError::Validation(format!(
            "LoRA adapter '{adapter_id}' cannot be used with {model_id}: {why}."
        ))
    })?;
    let num_layers = shared_state
        .model_registry
        .get_manifest(model_id)
        .map(|m| m.num_layers)
        .unwrap_or(block_count as u32);
    tracing::info!(
        request_id = %request_id,
        model = %model_id,
        adapter = adapter_id,
        num_layers,
        "LoRA request — planned as one local segment over every layer"
    );
    Ok(PipelineAssignment {
        request_id,
        segments: vec![crate::types::PipelineSegment {
            node_id: local_node_id.clone(),
            shard_id: crate::types::ShardId {
                model_id: model_id.clone(),
                index: 0,
            },
            layer_range: (0, num_layers),
            fresh_slice: false,
        }],
        standbys: Vec::new(),
        tp_groups: Vec::new(),
        supports_speculative: false,
    })
}

/// Execute a single inference request — either locally or via distributed pipeline.
pub(super) async fn execute_request(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    scheduler: PipelineScheduler,
    request: InferenceRequest,
    token_tx: Option<StreamingTokenTx>,
    // `trace` is required, not optional: a path that quietly passes nothing
    // produces a trace with no route, which is indistinguishable from a local
    // request in every surface that renders it.
    trace: Arc<crate::inference::trace::RequestTrace>,
) -> Result<InferenceOutput, SwarmError> {
    let model_id = &request.model_id;

    // A request asked in the seconds after a start, before the startup pass has
    // registered the models held here, was planned without them: a split found
    // no drafter (`engine_drafter::chosen` reads what the same pass records as
    // held) and wrote its whole reply unguessed (#460). Every plan and drafter choice of a request
    // is made below, so it waits here, once; immediate once registered.
    let waited = std::time::Instant::now();
    if !shared_state
        .models
        .local_models_registered_within(LOCAL_MODELS_REGISTERED_WAIT)
        .await
    {
        tracing::warn!(
            request_id = %request.id,
            model = %model_id,
            waited_secs = LOCAL_MODELS_REGISTERED_WAIT.as_secs(),
            "This computer's models are still being registered after a start; planning without them"
        );
    } else if waited.elapsed() >= std::time::Duration::from_millis(1) {
        tracing::info!(
            request_id = %request.id,
            model = %model_id,
            waited_ms = waited.elapsed().as_millis() as u64,
            "DIAG: request waited for the startup pass to register this computer's models"
        );
    }

    // Update model trust on inference request — promotes to DemandVerified
    // after threshold, enabling auto-manage to propagate this model.
    {
        let mut trust = shared_state
            .models
            .model_trust
            .entry(model_id.clone())
            .or_insert_with(crate::types::ModelTrustInfo::new_discovered);
        trust.record_request();
        // Persist on promotion only (not every request)
        if trust.total_requests == 3 {
            let _ = shared_state
                .db
                .put_json("model_trust", &model_id.0, trust.value());
        }
    }

    // Check if we can handle this entirely locally, on the singleton executor.
    // `local_executor_serves` is the one answer: it holds THIS model (the bare
    // `model_loaded` flag asked here served any model from the resident one —
    // the bug `e9806ded` fixed at the other two gates) and the request names
    // no LoRA adapter, which this executor cannot apply (#110).
    let local_node_id = shared_state.identity.node_id().clone();
    let is_split_mode = shared_state.config.inference.shard_range.is_some();
    if !is_split_mode && shared_state.local_executor_serves(&request).await {
        // Local-only inference path (single node has the model loaded)
        let mut executor = shared_state.executor.lock().await;
        tracing::info!(
            request_id = %request.id,
            model = %model_id,
            "Executing inference locally"
        );

        let prompt = {
            let info = shared_state.loaded_model_info.read().await;
            match info.as_ref() {
                Some(i) => chat_template::build_prompt(
                    &request.messages,
                    i.chat_template.as_deref(),
                    &i.bos_token,
                    &i.eos_token,
                    Some(i.name.as_str()),
                    request.tools.as_deref(),
                    request.template_vars.as_ref(),
                ),
                // See local_exec: the model id alone is enough for the family
                // fallback, so don't collapse to ChatML.
                None => chat_template::build_prompt(
                    &request.messages,
                    None,
                    "",
                    "",
                    Some(request.model_id.0.as_str()),
                    request.tools.as_deref(),
                    request.template_vars.as_ref(),
                ),
            }
        };

        // Whether that prompt left the reply inside a reasoning block (#392):
        // this path renders its own prompt, so it says so itself.
        let opened = crate::inference::PromptOpened::of(&prompt);

        // Use streaming generation if token_tx is present
        if let Some(ref tx) = token_tx {
            let tx = tx.clone();
            tx.note_prompt_opened(opened);
            let mut accumulated = String::new();
            let gen_result = crate::inference::executor::without_starving_the_runtime(|| {
                executor.generate_stream(&prompt, &request.sampling_params, |token: &str| -> bool {
                    accumulated.push_str(token);
                    let event = super::types::StreamingTokenEvent {
                        text: token.to_string(),
                        finish_reason: None,
                        matched_stop_sequence: None,
                    };
                    // Waits for room — see `StreamingTokenTx::send_live_blocking`.
                    tx.send_live_blocking(event)
                })
            })?;
            // Send final done event
            let done_event = super::types::StreamingTokenEvent {
                text: String::new(),
                finish_reason: Some(gen_result.finish_reason.as_str().to_string()),
                matched_stop_sequence: gen_result.matched_stop_sequence.clone(),
            };
            // Waits for room: a terminal event dropped on a full buffer makes
            // the OpenAI encoder re-emit the whole reply as one delta.
            if !tx.send_live_blocking(done_event) {
                tracing::warn!(
                    request_id = %request.id,
                    "DIAG: streaming done_event send failed — receiver dropped"
                );
            }
            return Ok(InferenceOutput::from_gen_result(
                request.id,
                request.session_id.clone(),
                accumulated,
                gen_result.finish_reason.as_str().to_string(),
                &gen_result,
            ));
        }

        let (content, gen_result) =
            crate::inference::executor::without_starving_the_runtime(|| {
                executor.generate(&prompt, &request.sampling_params, opened)
            })?;

        return Ok(InferenceOutput::from_gen_result(
            request.id,
            request.session_id.clone(),
            content,
            gen_result.finish_reason.as_str().to_string(),
            &gen_result,
        ));
    }

    // ── On-demand shard loading ────────────────────────────────────────
    // If this model has shards on disk but they aren't loaded in split_models,
    // load them now (with LRU eviction if needed) instead of failing.
    {
        let already_loaded = shared_state
            .split_models
            .iter()
            .any(|e| e.key().0 == *model_id);
        if !already_loaded {
            let model_dir = shared_state.model_dir(&model_id.0);
            let has_shards_on_disk = model_dir.exists()
                && (model_dir.join("shard_000.bin").exists()
                    || model_dir.join("model.gguf").exists());

            if has_shards_on_disk {
                tracing::info!(
                    request_id = %request.id,
                    model = %model_id,
                    "On-demand loading: model has shards on disk but not loaded"
                );

                // check_and_load_model has internal TOCTOU guard via loading_models.
                // If another task is already loading, it returns immediately.
                // We then wait on the notify for up to 60s.
                let maybe_notify = shared_state
                    .models
                    .loading_models
                    .get(model_id)
                    .map(|r| r.value().clone());

                if let Some(notify) = maybe_notify {
                    // Another task is loading — wait for it
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(MODEL_LOAD_WAIT_SECS),
                        notify.notified(),
                    )
                    .await;
                } else {
                    // No one loading — trigger load (guard inside check_and_load_model)
                    let vram_budget = crate::model::auto_manage::compute_vram_budget(&shared_state);
                    crate::model::auto_manage::check_and_load_model(
                        &shared_state,
                        model_id,
                        vram_budget,
                    )
                    .await;
                }
            }
        }
    }

    // Distributed inference path: assemble pipeline across nodes
    // Check if the requested model exists in the registry before attempting pipeline assembly.
    // This gives a clearer error than "No model loaded" when the model name is wrong.
    {
        let has_manifest = shared_state.model_registry.get_manifest(model_id).is_some();
        let has_split = shared_state
            .split_models
            .iter()
            .any(|e| e.key().0 == *model_id);
        if !has_manifest && !has_split {
            return Err(shared_state.model_registry.model_not_found_error(model_id));
        }
    }

    // S5: Fire-and-forget DHT provider query, for the parts no connected
    // computer holds (`ModelRegistry::a_lookup_could_tell`, #766). Results
    // arrive asynchronously and are merged into model_registry by NetworkManager as places to ASK — what a
    // download of a missing part looks for — and the swarm-wide count prune
    // reads past the holder list's cap; never a holder a plan sends work to (#177).
    let _ = shared_state.dht_query_tx.try_send(model_id.clone());

    // The trace goes into `active_traces` BEFORE the scheduler runs, because
    // the scheduler writes into it.
    //
    // `note_predicted_route_cost` finds the trace by request id and is a no-op
    // when there is no entry — so with the insert after assembly, as it was,
    // EVERY prediction the scheduler recorded went nowhere. That is the second
    // time this instrument has shipped inert: `45d11f56` wired five more of
    // `assemble_pipeline_for`'s six returns, and all five still wrote into a
    // map the request was not in yet. Measured on the live node 2026-09-09 —
    // v0.3.166, five peers, five hours, a deliberately remote request that
    // completed fine, and `predicted_ms` absent from its completion line.
    //
    // Safe to register early: `release_request_state` is called after
    // `execute_request` on BOTH the Ok and Err paths of both dispatch paths, so
    // an assembly failure cannot strand the entry — which matters, because
    // `active_traces` is the oracle behind `model_is_in_use` and a stranded
    // entry would refuse to delete that model for the life of the daemon.
    shared_state.active_traces.insert(request.id, trace.clone());

    let schedule_start = std::time::Instant::now();
    tracing::info!(
        request_id = %request.id,
        model = %model_id,
        "Assembling distributed pipeline"
    );

    // Pipeline affinity: reuse previous pipeline if all nodes are still connected.
    // peer_registry is intentionally preserved across mid-pipeline disconnects
    // (gotcha #86); use connected_node_ids as the actual liveness oracle, same
    // gate as scheduler::gather_candidates.
    // Routing has to be able to tell a short prompt from a long one: prefill is
    // linear in prompt length and the hardware spread on it is far wider than on
    // decode. An estimate is enough — see `estimate_prompt_tokens` — EXCEPT when
    // this node's worker already holds part of the prompt: then the prompt is
    // tokenized so the local route is priced on what it will actually read
    // (`cached_prefix`, field report 2026-09-26), and the exact length comes
    // with it.
    let may_guess_ahead =
        crate::inference::pipeline::request_may_guess_ahead(&shared_state, &request);
    // The kind of reply a split is priced for (#469) — and the trace says so
    // beside the figure it read.
    let reply_kind = crate::inference::pipeline::reply_kind(&request);
    if may_guess_ahead {
        trace.note_reply_kind(reply_kind);
    }
    let prompt_plan =
        crate::inference::scheduler::cached_prefix::plan_prompt_off_thread(&shared_state, &request)
            .await
            .unwrap_or_else(|| {
                Some(crate::inference::estimate_prompt_tokens(
                    &request.messages,
                    request.tools.as_deref(),
                ))
                .into()
            })
            // A reply takes no more decode passes than the tokens it may use,
            // and the cost model charges its per-token terms for no more than
            // that (FUTURE_WORK #3: replies capped at 16 tokens priced at 64).
            .with_reply_of_at_most(request.sampling_params.max_tokens)
            // A chain holding none of this node is handed to its head, which
            // drives every token from there; it is priced that way only for a
            // request the hand-off would take (FUTURE_WORK #3 (a)).
            .with_head_leading(
                crate::inference::pipeline::remote_generate::request_may_be_led_by_its_head(
                    &shared_state,
                    &request,
                ),
                crate::inference::pipeline::remote_generate::features_a_head_needs(&request),
            )
            // A split driven from here crosses its hops once a ROUND, and a
            // round may carry several guessed tokens (FUTURE_WORK #3 (d)) —
            // priced from the drafter's prior until this model's own splits
            // are trusted (#3 (j)).
            .with_guessing_ahead(
                may_guess_ahead,
                if may_guess_ahead {
                    crate::inference::pipeline::split_yield_prior(
                        &shared_state,
                        model_id,
                        request.id,
                        reply_kind,
                    )
                } else {
                    crate::daemon::state::split_rounds::YieldPriors::both(
                        crate::daemon::state::split_rounds::YieldPrior::None,
                    )
                },
                // Priced by the splits of its kind of reply (#469): the same
                // scoring the split is recorded under.
                reply_kind,
            );
    if prompt_plan.cached_locally > 0 {
        tracing::info!(
            request_id = %request.id,
            model = %model_id,
            prompt_tokens = ?prompt_plan.tokens,
            cached_locally = prompt_plan.cached_locally,
            "This node's worker already holds the start of this prompt — pricing a run \
             here on the part it has not read"
        );
    }
    if !prompt_plan.handed_off.is_empty() {
        tracing::info!(
            request_id = %request.id,
            model = %model_id,
            prompt_tokens = ?prompt_plan.tokens,
            handed_off = ?prompt_plan.handed_off,
            "A peer this node handed this prompt's opening to still holds it — pricing a \
             whole-model run there on the part it has not read (FUTURE_WORK #3 (c))"
        );
    }

    // Whether anyone can read the request's picture is settled before a plan
    // is made: found out after one, it took 2-9 s to say no (#709).
    super::picture_reader::settle(&shared_state, &network_tx, &request, &trace).await?;

    let assignment = if let Some(adapter_id) = request.lora_adapter.as_deref() {
        lora_local_assignment(
            &shared_state,
            model_id,
            &local_node_id,
            request.id,
            adapter_id,
        )?
    } else {
        // A prompt whose length was COUNTED, longer than every holder in reach
        // of some part has said it serves, is refused now, in the words a
        // holder's refusal reaches the caller in (#590). Planned, each holder
        // was asked in turn and refused it: 433 s for a 28,089-token prompt
        // every holder of which served 8192 (field report, 2026-12-12).
        if let Some((tokens, (limit, layers))) = prompt_plan
            .tokens
            .filter(|_| prompt_plan.counted)
            .and_then(|tokens| {
                let parts = crate::inference::scheduler::served_context::parts_in_reach(
                    &shared_state,
                    model_id,
                    request.keep,
                )?;
                crate::inference::scheduler::served_context::no_route_serves(
                    &parts,
                    tokens as usize,
                )
                .map(|short| (tokens, short))
            })
        {
            tracing::info!(
                request_id = %request.id,
                model = %model_id,
                prompt_tokens = tokens,
                served_at_most = limit,
                layer_start = layers.0,
                layer_end = layers.1,
                "DIAG: refused at once — no computer in reach holding these layers serves a \
                 conversation this long (#590)"
            );
            return Err(
                crate::inference::pipeline::distributed::longer_than_the_swarm_serves(
                    tokens as usize,
                    limit,
                    layers,
                ),
            );
        }
        // Wall clock, as the uptime every surface shows: a few seconds of skew
        // only moves where a 30 s window ends.
        let since_start = {
            let started = shared_state.metrics.node_stats.read().await.uptime_start;
            (chrono::Utc::now() - started).to_std().unwrap_or_default()
        };
        assemble_awaiting_dht(
            &shared_state,
            &trace,
            &scheduler,
            model_id,
            &local_node_id,
            &request,
            prompt_plan,
            since_start,
        )
        .await
        .map_err(|err| {
            dial_holders_left_out(&shared_state, &network_tx, model_id, request.keep, &err);
            the_gap_as_it_stands(&shared_state, err)
        })?
    };
    let schedule_ms = schedule_start.elapsed().as_millis() as u64;

    tracing::info!(
        request_id = %request.id,
        segments = assignment.segments.len(),
        standbys = assignment.standbys.len(),
        schedule_ms,
        "DIAG: pipeline assembled"
    );
    for (i, seg) in assignment.segments.iter().enumerate() {
        tracing::info!(
            request_id = %request.id,
            segment = i,
            node = %seg.node_id,
            layer_start = seg.layer_range.0,
            layer_end = seg.layer_range.1,
            "Pipeline segment"
        );
    }

    // Record the route while the assignment is in hand
    // (`SharedState::trace_segments` says how each segment is labelled).
    {
        let segs = shared_state.trace_segments(&assignment.segments);
        trace.mark_assembled(
            crate::inference::trace::classify_route(&segs),
            segs,
            schedule_ms,
        );
    }

    // Store assignment in shared state for monitoring. `active_traces` was
    // inserted before scheduling (see above) and is removed at every site that
    // removes `active_pipelines`, so the two still share one cleanup path.
    let assignment_ref = assignment.clone();
    shared_state
        .active_pipelines
        .insert(request.id, assignment.clone());

    // Execute the distributed pipeline
    let execute_start = std::time::Instant::now();
    let mut pipeline = PipelineExecutor::new(
        shared_state.clone(),
        network_tx,
        request.clone(),
        assignment,
    );

    let result = pipeline.execute(token_tx).await;
    let execute_ms = execute_start.elapsed().as_millis() as u64;
    match &result {
        Ok(output) => {
            tracing::info!(
                request_id = %request.id,
                schedule_ms,
                execute_ms,
                total_ms = schedule_ms + execute_ms,
                prompt_tokens = output.prompt_tokens,
                completion_tokens = output.completion_tokens,
                finish_reason = %output.finish_reason,
                "DIAG: execute_request completed successfully"
            );

            // A peer earns trust from a request whose output came back
            // well-formed — checked first, credited second. Crediting every
            // participant up front and sampling the check afterwards made the
            // expected trust of a peer returning degenerate output POSITIVE
            // (+0.01 always against -0.1 on one in twenty), so such a peer
            // climbed the candidate ranking and stayed over the bar that
            // decides who may be handed a plaintext prompt. Issue #21.
            let verdict = check_distributed_result(
                &assignment_ref,
                &local_node_id,
                output,
                crate::inference::cancel::reader_left(&request, None),
            );
            // Every peer in the plan saw this request through, which forgives
            // whatever it failed before (`peer_outliers`): ejection is for a
            // peer that fails a model EVERY time, not one that failed once.
            // Not where the reader stopped it: that peer finished nothing.
            if verdict != ResultCheck::StoppedByItsReader {
                for seg in assignment_ref
                    .segments
                    .iter()
                    .filter(|s| s.node_id != local_node_id)
                {
                    shared_state.note_peer_completed_request(
                        request.id,
                        &seg.node_id,
                        &seg.shard_id.model_id,
                    );
                }
            }
            settle_participant_trust(
                &shared_state.credits.trust_manager,
                &shared_state.peer_registry,
                request.id,
                &assignment_ref,
                &local_node_id,
                &verdict,
            );
        }
        Err(ref e) => {
            crate::log_failure!(
                e,
                request_id = %request.id,
                schedule_ms,
                execute_ms,
                error = %e,
                "DIAG: execute_request failed"
            );

            // Apply credit penalty for distributed inference failure — but
            // only when a remote peer's serving actually let us down. See
            // `failure_is_penalty_worthy`.
            let penalty = shared_state.config.pool.credit_rates.penalty_serve_failure;
            let had_remote_segment = assignment_ref
                .segments
                .iter()
                .any(|seg| seg.node_id != local_node_id);
            if !failure_is_penalty_worthy(e, had_remote_segment) {
                tracing::info!(
                    request_id = %request.id,
                    error = %e,
                    had_remote_segment,
                    "Skipping credit penalty — failure is not attributable to a peer"
                );
                return result;
            }

            // Pool slaves: forward the negative delta to the master so the
            // pool owner sees the penalty, not the slave's local balance.
            // Without this branch the slave's local balance went negative on
            // failures even though it doesn't own the credits, which then
            // gated the slave's own future inference via MIN_BALANCE_FOR_INFERENCE.
            let pool_id_opt: Option<crate::types::NodeId> = {
                let ps = shared_state.credits.pool_state.read().await;
                let me = shared_state.identity.node_id();
                ps.as_ref().and_then(|s| {
                    if s.pool_id != *me {
                        Some(s.pool_id.clone())
                    } else {
                        None
                    }
                })
            };
            if let Some(pid) = pool_id_opt {
                let pool_tx = shared_state.credits.pool_tx.read().await.clone();
                if let Some(tx) = pool_tx {
                    let my_id = shared_state.identity.node_id();
                    let forward = crate::pool::crypto::create_credit_forward(
                        &shared_state.identity,
                        &pid,
                        my_id,
                        &pid,
                        -penalty,
                    );
                    if let Err(e) = tx
                        .send(crate::pool::types::PoolCommand::ProcessCreditForward { forward })
                        .await
                    {
                        tracing::warn!(error = %e, "Failed to forward failure penalty to pool master — falling back to local apply");
                        let _ = crate::credit::ledger::apply_credit_direct_noted(
                            &shared_state.credits.credit_balance,
                            &shared_state.db,
                            -penalty,
                            crate::credit::ledger::CreditDelta::Spending,
                            "inference_charge_retry",
                        )
                        .await;
                    }
                }
            } else if let Err(pe) = crate::credit::ledger::apply_credit_direct_noted(
                &shared_state.credits.credit_balance,
                &shared_state.db,
                -penalty,
                crate::credit::ledger::CreditDelta::Spending,
                "inference_charge",
            )
            .await
            {
                tracing::warn!(error = %pe, "Failed to apply failure penalty");
            } else {
                tracing::info!(
                    penalty,
                    request_id = %request.id,
                    "Applied credit penalty for distributed inference failure"
                );
            }
            // A failure is not announced to the swarm: the broadcast that did
            // so was only ever LOGGED by its receivers, and its text named the
            // model — telling every peer what failed here, private mode and
            // "Keep on this computer" included (#251). Receivers still decode
            // `SwarmMessage::InferenceError` from older senders.
        }
    }
    result
}

/// Should a failed distributed request cost the serving side credits?
///
/// Every failure used to apply the flat `penalty_serve_failure`, including
/// failures that were entirely our own doing. A user debugging the three bugs
/// in the 2026-07-21 report drove their own node from 0 to -470 credits
/// without a single peer ever misbehaving — the penalties came from an
/// unnecessary AllReduce group, a local GPU OOM, and a config setting that
/// wasn't being honoured.
///
/// The rule: penalise only when a remote peer was actually asked to serve and
/// the failure is consistent with that peer letting us down. Anything the
/// local node caused, or that failed before a peer was ever engaged, is free.
///
/// Being wrong in the "penalise" direction is the expensive mistake — it
/// pushes an honest, reachable, correctly-configured node toward Bronze tier
/// and eventually below `MIN_BALANCE_FOR_INFERENCE`, degrading a node for
/// bugs it did not cause. Being wrong the other way just means a genuinely
/// bad peer keeps its credits for one more request; trust scoring and
/// spot-checks still catch it.
pub(super) fn failure_is_penalty_worthy(err: &SwarmError, had_remote_segment: bool) -> bool {
    // Nobody else was involved — there is no peer to blame.
    if !had_remote_segment {
        return false;
    }
    match err {
        // Local-only failures. `ServiceUnavailable` is by definition "THIS
        // server can't serve" (worker died, subprocess spawn failed, GPU OOM);
        // `Internal` is our own bug; the rest are scheduling/config problems
        // that a peer has no part in.
        // The peer computed the whole answer correctly and the network lost
        // part of it on the way back. Nobody's hardware or conduct is at
        // fault, so nobody is docked.
        SwarmError::ReplyTruncated(_)
        | SwarmError::ServiceUnavailable(_)
        // This node's OWN memory budget refused the load. It names our machine
        // and nobody else's, so it can never justify docking a peer — the same
        // reason its `ServiceUnavailable` sibling sits here.
        | SwarmError::LocalMemoryUnavailable(_)
        // THIS node's own files disagree with each other. A peer's copy that
        // does reaches us sanitised as missing shards, never as this variant,
        // so it can only ever name our machine.
        | SwarmError::MixedModelCopy(_)
        // A segment that no longer holds a split's stored prompt: a cache may
        // forget, and the coordinator re-sends the prompt — nobody's fault.
        | SwarmError::PromptCacheMiss(_)
        // The model's context window is a property of the MODEL, not of the
        // peer that happened to be computing when the reply reached it. Docking
        // a peer for a reply that ran to its natural length would penalise
        // whoever served the longest answers.
        | SwarmError::ContextWindowReached { .. }
        | SwarmError::NotImplemented(_)
        | SwarmError::LocalOnly(_)
        | SwarmError::Internal(_)
        | SwarmError::Validation(_)
        // A peer's own configured context ceiling, honestly stated. Not a
        // fault, and the retry already routes around it.
        | SwarmError::LongerThanPeerServes(_)
        | SwarmError::Config(_)
        | SwarmError::NotFound(_)
        | SwarmError::Unauthorized(_)
        | SwarmError::NoModelLoaded
        | SwarmError::ModelNotAvailable(_)
        | SwarmError::InsufficientCapacity(_)
        | SwarmError::PrivateModeUnavailable { .. }
        | SwarmError::LocalNetworkOnlyUnavailable { .. }
        | SwarmError::NeedsTheInternet { .. }
        // This computer's own standing with the swarm (`swarm_use`).
        | SwarmError::TooFewPartsToUseTheSwarm { .. }
        | SwarmError::TooFarBehindToUseTheSwarm { .. }
        | SwarmError::KeptOnThisComputer { .. }
        | SwarmError::RequestKeptOnThisComputer { .. }
        | SwarmError::PromptPrivacyUnavailable { .. }
        // Our own setting, refusing because of what is on our own disk. Both
        // ends of it name this machine and nobody else's.
        | SwarmError::PromptPrivacyNeedsFinalShard { .. }
        // Our own config-file setting (#316). Where it refuses because the
        // first-layer peer is too old to take an embedded prompt, the peer
        // did nothing wrong either.
        | SwarmError::EmbeddingPrivacyUnavailable { .. }
        | SwarmError::ModelIncompleteInSwarm { .. }
        // Parts nobody holds: a swarm-wide gap that names no culprit.
        | SwarmError::ModelPartialInSwarm { .. }
        // Raised only when no computer in reach holds the model's mmproj shard
        // — a swarm-wide gap, the same shape as `InsufficientCapacity` and
        // `ModelIncompleteInSwarm` above it. The peer serving the text segment
        // of a multimodal pipeline has no part in it. Nor in a picture sent to
        // a model that reads none.
        | SwarmError::VisionEncoderUnavailable(_)
        | SwarmError::PicturesNotRead { .. }
        // What the model wrote, judged by the caller's own choice of tool.
        | SwarmError::ToolChoiceNotFollowed(_)
        | SwarmError::InsufficientCredits { .. }
        | SwarmError::InsufficientDisk { .. }
        | SwarmError::Database(_)
        // Failover exhaustion is a summary naming no culprit — the segment
        // failure that triggered it carries its own attribution.
        | SwarmError::SegmentFailoverExhausted(_)
        // Summaries the router writes after a failed re-plan (#218): the swarm
        // has no room for the model, or its holders said no. Neither names a
        // culprit, and a holder's refusal is its admission check doing its job.
        | SwarmError::SwarmShortOfMemory { .. }
        | SwarmError::HoldersDeclined { .. }
        | SwarmError::PipelineError(_) => false,

        // Everything else reaches the wire: network faults, timeouts waiting
        // on a peer, decryption failures on a peer's payload, shard integrity
        // mismatches, bad signatures, inference errors raised on a remote
        // segment. These are the failures the penalty exists for.
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    /// A reply the network chopped up must not be reported as a completion,
    /// must not blame the peer, and must not be retried through the caller's
    /// token channel.
    ///
    /// Each of those three was a live defect or a live hazard. It used to be
    /// handed over as `finish_reason: "stop"` — the model chose to stop after
    /// three tokens — which a client cannot distinguish from a real answer.
    #[test]
    fn a_truncated_reply_blames_nobody_and_is_not_retried() {
        let err = crate::error::SwarmError::ReplyTruncated("3 of 60 tokens arrived".into());

        assert!(
            !super::failure_is_penalty_worthy(&err, true),
            "the peer generated the whole answer; the path lost it, so nobody is docked"
        );

        // Retrying reuses the caller's token channel, so a streaming request
        // would emit its reply twice. This must stay out of that set.
        assert!(
            !crate::inference::router::is_transient_remote_failure(&err),
            "retrying a truncated stream would emit the reply twice"
        );

        // Reported as "this could not be served", not as a bug in this node.
        let (status, _msg, kind) = crate::error::classify_error(&err);
        assert_eq!(status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(kind, "server_error");

        // And it must carry advice, since the user can act on it.
        assert!(
            crate::error::error_hint_with_key(&err).is_some(),
            "a failure the user can retry must say so"
        );
    }

    use super::*;
    use crate::types::ModelId;

    /// A new install whose parts are on their way, as the first-hour probe
    /// found it (2026-12-21): nothing announced, auto-manage on.
    fn newcomer() -> (std::sync::Arc<SharedState>, tempfile::TempDir) {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let mut config = crate::config::Config::default();
        config.node.data_dir = temp.path().to_path_buf();
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state.models.own_shard_announce.store(None);
        state
            .models
            .auto_manage_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(!state.swarm_use_here().is_allowed(), "fixture: short");
        (state, temp)
    }

    fn asked() -> InferenceRequest {
        InferenceRequest::local(
            ModelId("llama-3.2-3b-instruct-q4-k-m".into()),
            vec![],
            Default::default(),
            false,
            None,
            None,
            None,
            None,
            Default::default(),
            Default::default(),
        )
    }

    /// The owner's first question, 5 s after the start, while the parts that
    /// let it through are on their way: held until they land (8 s later) and
    /// their announcement has spread, then planned — where it was refused
    /// "this one shares 0" 6 s before they landed (#517 (E)).
    #[tokio::test(start_paused = true)]
    async fn a_request_short_of_its_own_parts_is_held_while_they_come() {
        let (state, _temp) = newcomer();
        let lands = {
            let state = state.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(8)).await;
                state.announces_parts_for_the_swarm_use_gate(
                    crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM,
                );
            })
        };
        let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            uuid::Uuid::new_v4(),
            "m",
            "chat",
        ));
        trace.mark_dequeued();
        let shown = {
            let trace = trace.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(4)).await;
                trace.live_status().phase
            })
        };
        let began = tokio::time::Instant::now();
        let held = hold_for_own_parts(
            &state,
            &asked(),
            &trace,
            std::time::Duration::from_secs(5),
            true,
        )
        .await;
        lands.await.unwrap();
        assert!(held, "the parts landed inside the wait");
        assert_eq!(
            shown.await.unwrap(),
            crate::inference::trace::LivePhase::FetchingOwnParts,
            "its asker is told why it waits"
        );
        assert_eq!(
            trace.live_status().phase,
            crate::inference::trace::LivePhase::Planning,
            "and planning once they landed"
        );
        let took = began.elapsed();
        assert!(
            took >= std::time::Duration::from_secs(8) + OWN_PARTS_ANNOUNCE_SETTLE
                && took < std::time::Duration::from_secs(12),
            "planned a settle after they landed, not at the wait's end: {took:?}"
        );
    }

    /// The refusal stands, at once, where nothing is fetching the parts — and,
    /// bounded, where the parts never land.
    #[tokio::test(start_paused = true)]
    async fn a_request_is_held_only_while_its_own_parts_can_still_come() {
        let (state, _temp) = newcomer();
        let began = tokio::time::Instant::now();
        // Auto-manage off: no part is coming.
        state
            .models
            .auto_manage_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let trace = crate::inference::trace::RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        assert!(
            !hold_for_own_parts(
                &state,
                &asked(),
                &trace,
                std::time::Duration::from_secs(5),
                true
            )
            .await
        );
        state
            .models
            .auto_manage_enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        // No room for the pass to fetch a part into: nothing is coming.
        assert!(
            !hold_for_own_parts(
                &state,
                &asked(),
                &trace,
                std::time::Duration::from_secs(5),
                false
            )
            .await
        );
        // Long past the start, nothing being written: the pass asked nothing.
        assert!(!hold_for_own_parts(&state, &asked(), &trace, OWN_PARTS_ASKED_WITHIN, true).await);
        assert_eq!(
            began.elapsed(),
            std::time::Duration::ZERO,
            "answered at once"
        );

        // Coming, but they never land: refused at the wait's end.
        let held = hold_for_own_parts(
            &state,
            &asked(),
            &trace,
            std::time::Duration::from_secs(5),
            true,
        )
        .await;
        assert!(!held);
        assert!(
            began.elapsed() >= OWN_PARTS_WAIT
                && began.elapsed() < OWN_PARTS_WAIT + std::time::Duration::from_secs(2),
            "{:?}",
            began.elapsed()
        );

        // Its reader left: refused at the next look.
        let mut gone = asked();
        gone.cancel = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            true,
        )));
        let began = tokio::time::Instant::now();
        assert!(
            !hold_for_own_parts(
                &state,
                &gone,
                &trace,
                std::time::Duration::from_secs(5),
                true
            )
            .await
        );
        assert!(began.elapsed() <= OWN_PARTS_POLL, "{:?}", began.elapsed());
    }

    /// A part still being written when the minute ends keeps the request held
    /// — up to [`OWN_PARTS_WAIT_WHILE_WRITTEN`] — and it is planned when the
    /// part lands; one never landing is refused at that bound.
    #[tokio::test(start_paused = true)]
    async fn a_part_being_written_when_the_minute_ends_keeps_the_request_held() {
        let (state, _temp) = newcomer();
        let trace = crate::inference::trace::RequestTrace::new(uuid::Uuid::new_v4(), "m", "chat");
        let part = crate::types::ShardId {
            model_id: ModelId("llama-3.2-3b-instruct-q4-k-m".into()),
            index: 0,
        };
        let lands = {
            let state = state.clone();
            let part = part.clone();
            tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(50)).await;
                let claim = state.models.claim_shard_download(&part).expect("free");
                tokio::time::sleep(std::time::Duration::from_secs(40)).await;
                state.announces_parts_for_the_swarm_use_gate(
                    crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM,
                );
                drop(claim);
            })
        };
        let began = tokio::time::Instant::now();
        let held = hold_for_own_parts(
            &state,
            &asked(),
            &trace,
            std::time::Duration::from_secs(5),
            true,
        )
        .await;
        lands.await.unwrap();
        assert!(held, "the part being written landed at 90 s");
        assert!(
            began.elapsed() >= std::time::Duration::from_secs(90),
            "{:?}",
            began.elapsed()
        );

        // Written, never landing: refused at the bound.
        let (state, _temp) = newcomer();
        let _claim = state.models.claim_shard_download(&part).expect("free");
        let began = tokio::time::Instant::now();
        let held = hold_for_own_parts(
            &state,
            &asked(),
            &trace,
            std::time::Duration::from_secs(5),
            true,
        )
        .await;
        assert!(!held);
        assert!(
            began.elapsed() >= OWN_PARTS_WAIT_WHILE_WRITTEN
                && began.elapsed()
                    < OWN_PARTS_WAIT_WHILE_WRITTEN + std::time::Duration::from_secs(2),
            "{:?}",
            began.elapsed()
        );
    }

    /// **A refused plan dials the holders it left out as not connected**
    /// (2026-12-21: a fresh install was refused "Not enough memory in the
    /// swarm" for ~90 s while a holder it had heard of stayed unconnected):
    /// the most-holding first, at most [`DIALS_AFTER_A_REFUSED_PLAN`], never a
    /// connected one, and none for a failure a holder could not change.
    #[test]
    fn a_refused_plan_dials_the_holders_it_left_out_as_not_connected() {
        use crate::types::{ModelId, NodeId, ShardId};
        let (state, _temp) = newcomer();
        state.announces_parts_for_the_swarm_use_gate(
            crate::daemon::state::swarm_use::PARTS_TO_USE_THE_SWARM,
        );
        let mid = ModelId("held-elsewhere-3b".into());
        let shards = (0..2)
            .map(|index| crate::types::ShardInfo {
                index,
                layer_range: (index * 14, index * 14 + 14),
                size_bytes: 1_000_000_000,
                hash: [0u8; 32],
                tensors: vec![],
            })
            .collect();
        state
            .model_registry
            .register_manifest(crate::types::ModelManifest {
                id: mid.clone(),
                name: "Held elsewhere".into(),
                architecture: crate::types::ModelArchitecture::Llama,
                num_layers: 28,
                num_params_billions: 3.0,
                quantization: crate::types::Quantization::Q4KM,
                total_size_bytes: 2_000_000_000,
                shard_count: 2,
                shards,
                tokenizer_hash: [0u8; 32],
                manifest_hash: [0u8; 32],
                publisher: NodeId([0u8; 32]),
                publish_date: chrono::Utc::now(),
                license: "MIT".into(),
                mmproj: None,
                context_length: None,
                header: None,
            });
        let peer = || crate::identity::Identity::generate().node_id().clone();
        let (connected, whole, half) = (peer(), peer(), peer());
        state.connected_node_ids.insert(connected.clone());
        for index in 0..2 {
            let part = ShardId {
                model_id: mid.clone(),
                index,
            };
            state
                .model_registry
                .record_shard_holder(part.clone(), connected.clone());
            state
                .model_registry
                .record_shard_holder(part, whole.clone());
        }
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: mid.clone(),
                index: 0,
            },
            half.clone(),
        );
        let peer_bytes = |n: &NodeId| {
            crate::network::transport::node_id_to_peer_id(n)
                .unwrap()
                .to_bytes()
        };
        let short = SwarmError::SwarmShortOfMemory {
            model_id: mid.0.clone(),
            room: "none".into(),
            other_build: String::new(),
        };
        let keep = crate::types::KeepAsked::Unasked;
        let (tx, mut rx) = mpsc::channel(16);
        assert_eq!(dial_holders_left_out(&state, &tx, &mid, keep, &short), 2);
        let mut dialled = Vec::new();
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                NetworkCommand::DialPeer { peer_id_bytes, .. } => dialled.push(peer_id_bytes),
                other => panic!("only dials: {other:?}"),
            }
        }
        assert_eq!(
            dialled,
            vec![peer_bytes(&whole), peer_bytes(&half)],
            "the left-out holders, the one holding more first — never the connected one"
        );
        let final_failure = SwarmError::Validation("bad request".into());
        assert_eq!(
            dial_holders_left_out(&state, &tx, &mid, keep, &final_failure),
            0,
            "a failure no holder could change dials nobody"
        );
    }

    /// A limit with no room for a part is no room, whatever the disk has free.
    #[test]
    fn a_node_at_its_storage_limit_has_no_room_to_fetch_its_parts() {
        let (state, _temp) = newcomer();
        let mut full = crate::config::Config::clone(&state.cfg());
        full.auto_manage.max_storage_mb = 1;
        state.apply_live_config(full);
        assert!(!room_to_fetch_a_part(&state));
    }

    /// The DHT wait must key on the failure's TYPE, not its wording.
    ///
    /// The scheduler's message became "No reachable node holds the part of …"
    /// on 2026-08-10 and matched neither substring this predicate looked for, so
    /// the wait-and-retry — whose entire purpose is "the holder cache may not be
    /// populated yet" — stopped firing for the commonest missing-holder failure,
    /// silently. Reworded prose must never be able to switch routing off again.
    #[test]
    fn the_dht_wait_survives_a_reworded_message() {
        assert!(assembly_failed_for_lack_of_holders(
            &SwarmError::ModelIncompleteInSwarm {
                model_id: "m".into(),
                layer: 0,
                span: crate::error::describe_missing_layers(0, 1),
            }
        ));
    }

    /// A request that waited for holders answers with what its LAST attempt
    /// found missing, not its first. On 2026-10-27 the first attempt of a 70B
    /// knew none of its far holder's parts ("layers 28-79"), the second lacked
    /// records for four single layers, and the caller was told the first —
    /// with a hint to download 52 layers the swarm already held.
    #[tokio::test(start_paused = true)]
    async fn a_wait_for_holders_reports_the_gap_its_last_attempt_found() {
        let gap = |from: u32, to: u32| SwarmError::ModelIncompleteInSwarm {
            model_id: "m".into(),
            layer: from,
            span: crate::error::describe_missing_layers(from, to),
        };
        let mut attempts = 0;
        let result: Result<(), SwarmError> = retry_within_grace(
            gap(28, 80),
            DHT_ASSEMBLY_GRACE,
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                attempts += 1;
                Err(gap(37, 38))
            },
        )
        .await;
        assert!(attempts >= 1, "the wait tries again before answering");
        match result {
            Err(SwarmError::ModelIncompleteInSwarm { span, .. }) => assert_eq!(
                span, "layer 37",
                "the answer is the gap the best-informed attempt found"
            ),
            other => panic!("expected the last attempt's gap, got {other:?}"),
        }

        // And a later success is taken as soon as it comes.
        let mut tries = 0;
        let ok = retry_within_grace(
            gap(28, 80),
            DHT_ASSEMBLY_GRACE,
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                tries += 1;
                if tries < 2 {
                    Err(gap(37, 38))
                } else {
                    Ok(tries)
                }
            },
        )
        .await;
        assert_eq!(ok.ok(), Some(2));
    }

    /// A plan refused for ROOM in a node's first seconds waits for the rest of
    /// its peers' parts lists, as one with no holder does (2026-12-21: the live
    /// node, asked ~20 s after a restart, was refused "Not enough memory in the
    /// swarm" while the holder with room had not yet listed its copy) — and
    /// only then: after the window the refusal is the answer.
    #[test]
    fn a_plan_short_of_room_just_after_a_start_waits_for_the_peers_lists() {
        let s = std::time::Duration::from_secs;
        let short = SwarmError::SwarmShortOfMemory {
            model_id: "llama-3.2-3b-instruct-q4-k-m".into(),
            room: "room for 0 of its 28 layers".into(),
            other_build: String::new(),
        };
        assert_eq!(
            wait_for_holders(&short, s(17), true),
            Some(s(13)),
            "17 s into the node's life: the start window's rest"
        );
        assert_eq!(
            wait_for_holders(&short, s(31), true),
            None,
            "after the window the holders are settled — answered at once"
        );
        assert_eq!(
            wait_for_holders(&short, s(17), false),
            None,
            "the window off (`SWARMLLM_START_HOLDERS_WAIT=0`): as before"
        );
        let gap = SwarmError::ModelIncompleteInSwarm {
            model_id: "llama-3.2-3b-instruct-q4-k-m".into(),
            layer: 0,
            span: crate::error::describe_missing_layers(0, 28),
        };
        assert_eq!(
            wait_for_holders(&gap, s(31), true),
            Some(DHT_ASSEMBLY_GRACE),
            "no holder known still waits the grace after the window"
        );
        assert_eq!(
            wait_for_holders(&SwarmError::Validation("too long".into()), s(1), true),
            None,
            "a failure no holder could change never waits"
        );
    }

    /// A split asked in a node's first seconds waits for its peers' parts lists
    /// (#575). On 2026-12-10 the Australian holder's list of Qwen3.8-27B landed
    /// ~6 s after each restart; a request 3.7 s in was refused "No reachable
    /// node holds layers 21-62" when the 1.5 s grace ran out, 24 ms before the
    /// list arrived.
    #[tokio::test(start_paused = true)]
    async fn a_plan_short_of_holders_just_after_a_start_waits_for_the_peers_lists() {
        let gap = || SwarmError::ModelIncompleteInSwarm {
            model_id: "qwen3.8-27b-q4-k-m".into(),
            layer: 21,
            span: crate::error::describe_missing_layers(21, 63),
        };
        // The request comes 2 s into the node's life; the list lands at 6 s.
        let since_start = std::time::Duration::from_secs(2);
        let list_lands_in = std::time::Duration::from_secs(4);

        let lands_at = tokio::time::Instant::now() + list_lands_in;
        let waited = retry_within_grace(
            gap(),
            holder_grace(since_start, true),
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                if tokio::time::Instant::now() >= lands_at {
                    Ok(())
                } else {
                    Err(gap())
                }
            },
        )
        .await;
        assert!(
            waited.is_ok(),
            "in the start window the plan waits for the list and is made when it lands: {waited:?}"
        );

        // The control arm (`SWARMLLM_START_HOLDERS_WAIT=0`): the grace alone
        // runs out first — the refusal of 2026-12-10.
        let lands_at = tokio::time::Instant::now() + list_lands_in;
        let refused = retry_within_grace(
            gap(),
            holder_grace(since_start, false),
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                if tokio::time::Instant::now() >= lands_at {
                    Ok(())
                } else {
                    Err(gap())
                }
            },
        )
        .await;
        assert!(
            refused.is_err(),
            "without the window the grace ends before the list"
        );

        // A failure no holder heard later can change is answered at once, not
        // at the window's end (pre-release review, 2026-12-10).
        let began = tokio::time::Instant::now();
        let mut tries = 0;
        let settled: Result<(), SwarmError> = retry_within_grace(
            gap(),
            holder_grace(since_start, true),
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                tries += 1;
                Err(SwarmError::Validation("the prompt is too long".into()))
            },
        )
        .await;
        assert!(matches!(settled, Err(SwarmError::Validation(_))));
        assert_eq!(tries, 1, "a final failure is not planned again");
        assert_eq!(
            began.elapsed(),
            DHT_ASSEMBLY_POLL,
            "answered at the first attempt that found it"
        );

        // A request its reader stopped is answered at the next poll, not at the
        // window's end (pre-release review, Fable, 2026-12-10).
        let began = tokio::time::Instant::now();
        let stopped = std::cell::Cell::new(false);
        let mut tries = 0;
        let abandoned: Result<(), SwarmError> = retry_within_grace(
            gap(),
            holder_grace(since_start, true),
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || stopped.get(),
            || {
                tries += 1;
                stopped.set(true);
                Err(gap())
            },
        )
        .await;
        assert!(matches!(
            abandoned,
            Err(SwarmError::ModelIncompleteInSwarm { .. })
        ));
        assert_eq!(tries, 1, "no plan is made for a request nobody reads");
        assert_eq!(
            began.elapsed(),
            DHT_ASSEMBLY_POLL * 2,
            "answered at the poll after the reader left"
        );

        // Short of room is waited through: in the live arm of 2026-12-10 the
        // computer with room was the one whose list had not landed yet.
        let lands_at = tokio::time::Instant::now() + list_lands_in;
        let short_then_served = retry_within_grace(
            gap(),
            holder_grace(since_start, true),
            DHT_ASSEMBLY_POLL,
            a_holder_heard_later_may_change,
            || false,
            || {
                if tokio::time::Instant::now() >= lands_at {
                    Ok(())
                } else {
                    Err(SwarmError::SwarmShortOfMemory {
                        model_id: "qwen3.8-27b-q4-k-m".into(),
                        room: "room for about 58 of its 64 layers".into(),
                        other_build: String::new(),
                    })
                }
            },
        )
        .await;
        assert!(
            short_then_served.is_ok(),
            "short of room is waited through in the window: {short_then_served:?}"
        );

        // The window only ever lengthens the grace, and ends with it.
        let s = std::time::Duration::from_secs;
        assert_eq!(
            holder_grace(std::time::Duration::ZERO, true),
            START_HOLDERS_WINDOW
        );
        assert_eq!(holder_grace(s(20), true), s(10));
        assert_eq!(holder_grace(s(29), true), DHT_ASSEMBLY_GRACE);
        assert_eq!(holder_grace(s(3600), true), DHT_ASSEMBLY_GRACE);
        assert_eq!(holder_grace(s(2), false), DHT_ASSEMBLY_GRACE);
    }

    /// Only the "nothing known to serve this" failure benefits from waiting for
    /// DHT results. Waiting on anything else just adds latency to a verdict that
    /// will not change.
    #[test]
    fn only_missing_holder_failures_wait_for_dht() {
        assert!(assembly_failed_for_lack_of_holders(
            &SwarmError::PipelineError("No node available for layer 10".into())
        ));
        assert!(assembly_failed_for_lack_of_holders(
            &SwarmError::PipelineError("No shard holders for model".into())
        ));

        for e in [
            // The typed variant this failure now wears (2026-08-16) must keep
            // NOT waiting: the holders are known, one just failed — DHT
            // results cannot change the verdict.
            SwarmError::SegmentFailoverExhausted(
                "Segment 1 failed with no standby available".into(),
            ),
            // The typed variant a silent peer now wears (2026-08-25). Same
            // verdict as before: the holders are known, one just went quiet.
            SwarmError::PeerUnresponsive(
                "Timed out waiting for segment result (30s, 6 layers)".into(),
            ),
            SwarmError::ModelNotAvailable(ModelId("m".to_string())),
            SwarmError::ServiceUnavailable("worker spawn failed".into()),
            SwarmError::InsufficientCapacity(ModelId("m".to_string())),
        ] {
            assert!(
                !assembly_failed_for_lack_of_holders(&e),
                "must not wait on: {e}"
            );
        }
    }

    /// A peer that accepted a forward and went silent IS attributable to that
    /// A local memory refusal names THIS machine, so it can never dock a peer —
    /// even on a request where a peer really did serve a segment.
    #[test]
    fn a_local_memory_refusal_never_penalises_a_peer() {
        let err = SwarmError::LocalMemoryUnavailable(
            "qwen2.5-14b needs about 10374 MB but this node's budget allows 8890 MB".into(),
        );
        assert!(
            !failure_is_penalty_worthy(&err, true),
            "a peer must not be charged for THIS node running out of memory"
        );
    }

    /// peer — the case `failure_is_penalty_worthy`'s own comment names
    /// ("timeouts waiting on a peer") and the one it could never see, because
    /// the timeout site raised the penalty-exempt `PipelineError` instead.
    #[test]
    fn a_silent_peer_is_penalty_worthy() {
        assert!(failure_is_penalty_worthy(
            &SwarmError::PeerUnresponsive(
                "Timed out waiting for segment result (52s, 26 layers)".into(),
            ),
            true,
        ));
    }

    /// Both ends of the prompt-privacy refusal name THIS node's own setting and
    /// THIS node's own disk, so no peer may lose trust for either.
    ///
    /// The final-shard half was `PipelineError` until 2026-09-19, which
    /// `failure_is_penalty_worthy` exempts — so it was correct by accident,
    /// through a variant that also answered 500 and handed out retry advice
    /// that could never work (`docs/FUTURE_WORK.md` #86). Splitting it into its
    /// own variant fixes the status and the hint, and this is the third
    /// follow-up a new variant must not skip: the match arm defaults to
    /// `_ => true`, i.e. blame the peer.
    #[test]
    fn a_privacy_refusal_never_docks_a_peer() {
        for err in [
            SwarmError::PromptPrivacyUnavailable {
                model_id: "m".into(),
            },
            SwarmError::PromptPrivacyNeedsFinalShard {
                model_id: "m".into(),
            },
            SwarmError::EmbeddingPrivacyUnavailable {
                model_id: "m".into(),
            },
        ] {
            assert!(
                !failure_is_penalty_worthy(&err, true),
                "a peer had no part in our privacy setting: {err}"
            );
        }
    }

    #[test]
    fn local_only_pipeline_is_never_penalised() {
        // No remote segment means no peer to blame, whatever the error.
        assert!(!failure_is_penalty_worthy(
            &SwarmError::Network("connection reset".into()),
            false
        ));
        assert!(!failure_is_penalty_worthy(
            &SwarmError::InferenceTimeout(120),
            false
        ));
    }

    #[test]
    fn locally_attributable_failures_are_not_penalised() {
        // The three bug-report cases, in order.
        assert!(
            !failure_is_penalty_worthy(
                &SwarmError::Internal("AllReduce timeout after 10s for layer 0".into()),
                true
            ),
            "an unnecessary TP group is our scheduling mistake, not a peer's fault"
        );
        assert!(
            !failure_is_penalty_worthy(
                &SwarmError::ServiceUnavailable("worker fatal error: out of memory".into()),
                true
            ),
            "a local GPU OOM says nothing about the peer"
        );
        assert!(!failure_is_penalty_worthy(
            &SwarmError::ModelNotAvailable(ModelId("m".into())),
            true
        ));
        assert!(!failure_is_penalty_worthy(
            &SwarmError::PipelineError("no node available for layer 3".into()),
            true
        ));
        assert!(
            !failure_is_penalty_worthy(
                &SwarmError::SegmentFailoverExhausted(
                    "Segment 1 failed with no standby available".into()
                ),
                true
            ),
            "failover exhaustion names no culprit — attribution belongs to the \
             segment failure that triggered it"
        );
        assert!(
            !failure_is_penalty_worthy(
                &SwarmError::VisionEncoderUnavailable(ModelId("llava".into())),
                true
            ),
            "nobody in the swarm holding the vision encoder is a capacity gap, not \
             a fault of whichever peer happened to serve the text segment"
        );
        assert!(
            !failure_is_penalty_worthy(
                &SwarmError::PicturesNotRead {
                    model_id: ModelId("qwen2.5-7b".into()),
                    instead: None,
                },
                true
            ),
            "a picture sent to a text-only model is nobody's fault"
        );
    }

    /// AllReduce splits by attribution, not by subsystem: a peer that puts
    /// non-finite floats on the wire is chargeable, a ring that merely stalls
    /// is not — the slow member could be us, and R146 is the record of what
    /// charging an ambiguous failure costs an honest node.
    #[test]
    fn allreduce_failures_split_by_attribution() {
        // Peer sent poisoned data — `Inference`, chargeable.
        assert!(failure_is_penalty_worthy(
            &SwarmError::Inference(
                "Ring AllReduce step 2: received non-finite values from peer".into()
            ),
            true
        ));
        // Ring stalled — `Internal`, charges nobody.
        assert!(!failure_is_penalty_worthy(
            &SwarmError::Internal("Ring AllReduce timeout at step 2 for layer 0".into()),
            true
        ));
        // Our own partial was corrupt before it left this node — never a peer's
        // fault regardless of who else is in the ring.
        assert!(!failure_is_penalty_worthy(
            &SwarmError::Internal(
                "Ring AllReduce: local partial contains NaN/Inf — IPC corruption or hardware fault"
                    .into()
            ),
            true
        ));
    }

    #[test]
    fn genuine_remote_serve_failures_are_penalised() {
        assert!(failure_is_penalty_worthy(
            &SwarmError::Network("peer dropped mid-forward".into()),
            true
        ));
        assert!(failure_is_penalty_worthy(
            &SwarmError::InferenceTimeout(120),
            true
        ));
        assert!(failure_is_penalty_worthy(
            &SwarmError::ShardIntegrity {
                expected: "aaa".into(),
                actual: "bbb".into()
            },
            true
        ));
        assert!(failure_is_penalty_worthy(
            &SwarmError::DecryptionFailed,
            true
        ));
        assert!(failure_is_penalty_worthy(
            &SwarmError::InvalidSignature,
            true
        ));
        // A peer that took the request and went silent is the canonical
        // "timeout waiting on a peer". It escaped the penalty for as long as
        // it was filed under `PipelineError` (exempt as a local scheduling
        // problem).
        assert!(failure_is_penalty_worthy(
            &SwarmError::PeerUnresponsive("peer never acknowledged".into()),
            true
        ));
    }
}
