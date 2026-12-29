//! Tensor + streaming-token send paths and inbound tensor payload decoding.
//!
//! Outbound:
//! - `handle_send_tensor` — encrypts (or fails) a `LayerForward` for a peer
//!   and dispatches it as a `SwarmRequest::TensorPayload`.
//! - `handle_send_tensor_result` — delivers a `LayerResult` back to the
//!   coordinator: on the persistent pipeline stream when the forward arrived
//!   that way, otherwise as a fresh request.
//! - `send_tensor_result_as_request` — that request send. Since 2026-08-21 a
//!   result is ALWAYS its own request; no `ResponseChannel` is held open.
//! - `handle_send_streaming_token` / `handle_send_rr_message` — small JSON
//!   point-to-point helpers via request_response.
//!
//! Inbound:
//! - `handle_tensor_payload` decodes the WIRE_TAG_TENSOR-tagged payload
//!   (forward, result, encrypted) and dispatches into the daemon's
//!   AuthenticatedMessage stream.
//!
//! Plus `prepare_shard_read` (sync helper used by `requests.rs::handle_request`
//! before spawning blocking I/O) and `resolve_peer_id` (peer-bytes decode).

use crate::network::protocol::{self, SwarmRequest};
use crate::types::{NetworkCommand, SwarmMessage};

use super::NetworkManager;

/// Pause before re-sending a streaming token whose first copy is known to
/// have failed. Long enough that a momentarily full dispatcher on the other
/// side has drained; short against the requester's own hole wait, so the
/// re-send lands before it asks.
const STREAM_TOKEN_RESEND_DELAY_MS: u64 = 250;

/// How long after a lost catch-up it is sent again: past the burst of a
/// meeting that filled the connection's streams, well inside the 5 minutes
/// before the first quiet gossip repeat would have carried it.
const CATCH_UP_RESEND_DELAY: std::time::Duration = std::time::Duration::from_secs(3);

/// A peer's lost catch-up of one kind is sent again at most once in this
/// long (`resend_lost_catch_up`).
const CATCH_UP_RESEND_ONCE_PER: std::time::Duration = std::time::Duration::from_secs(60);

/// `SWARMLLM_FAULT_DROP_STREAM_TOKEN=<n>`: this node silently does not send
/// content token `n` of every fast-path reply it serves, once per reply. The
/// network-level test for the resend path (`examples/dropped_token_test.sh`)
/// — the only way to lose a token on demand without a lossy network. Unset
/// in production; read once.
fn fault_drop_stream_token() -> Option<u32> {
    use std::sync::OnceLock;
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_DROP_STREAM_TOKEN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    })
}

/// `SWARMLLM_FAULT_REFUSE_DECRYPT=<n>`: this node treats the `n`th encrypted
/// forward it receives (counting from 1) as one whose seal did not open, once,
/// and arms the repair handshake exactly as a real failure does. The
/// network-level test for a coordinator sending a refused forward again once
/// the link is re-keyed (`examples/split_rig.sh`, `FAULT=refuse_decrypt`) — the
/// only way to fail a decrypt on demand without breaking a key. Unset in
/// production; read once.
fn fault_refuse_decrypt_now() -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    static N: OnceLock<Option<u64>> = OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let Some(n) = *N.get_or_init(|| {
        std::env::var("SWARMLLM_FAULT_REFUSE_DECRYPT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    }) else {
        return false;
    };
    SEEN.fetch_add(1, Ordering::Relaxed) + 1 == n
}

/// What `SWARMLLM_FAULT_LOSE_FORWARD` does to a streamed forward.
#[derive(Clone, Copy)]
enum LostForward {
    /// It never left.
    OnTheWay,
    /// It arrives; only the receipt is lost.
    AfterItArrived,
}

/// `SWARMLLM_FAULT_LOSE_FORWARD=<n>[:arrived]`: every `n`th streamed forward
/// this node sends is reported as a connection that closed under it — dropped,
/// or with `:arrived` sent all the same. The network-level test for a forward
/// sent again (`pipeline::local`).
fn fault_loses_this_forward() -> Option<LostForward> {
    static FAULT: std::sync::LazyLock<Option<(u32, LostForward)>> =
        std::sync::LazyLock::new(|| {
            let set = std::env::var("SWARMLLM_FAULT_LOSE_FORWARD").ok()?;
            let (every, how) = match set.trim().split_once(':') {
                Some((every, "arrived")) => (every, LostForward::AfterItArrived),
                Some(_) => return None,
                None => (set.trim(), LostForward::OnTheWay),
            };
            Some((every.parse().ok().filter(|n| *n > 0)?, how))
        });
    static SENT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let (every, how) = (*FAULT)?;
    (SENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1)
        .is_multiple_of(every)
        .then_some(how)
}

/// `SWARMLLM_FAULT_RESULT=lose|duplicate` — the network-level test for a
/// serving node resending a result it could not deliver (#113), the only way to
/// lose one on demand without a lossy network. Inert unless set; read once.
///
/// - `lose`: the FIRST result this node would send to a coordinator that
///   matches results to steps is not sent, and is resent on the next sweep
///   tick exactly as an `OutboundFailure` would resend it.
/// - `duplicate`: every such result is sent AND resent on the next tick — the
///   dangerous case the step check exists for (the first copy arrived, only
///   its acknowledgement was lost, and the coordinator has moved on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultFault {
    Lose,
    Duplicate,
}

fn fault_result() -> Option<ResultFault> {
    use std::sync::OnceLock;
    static F: OnceLock<Option<ResultFault>> = OnceLock::new();
    *F.get_or_init(
        || match std::env::var("SWARMLLM_FAULT_RESULT").ok()?.trim() {
            "lose" => Some(ResultFault::Lose),
            "duplicate" => Some(ResultFault::Duplicate),
            _ => None,
        },
    )
}

/// A computed result on its way to the coordinator, sent as its own request.
pub(super) struct ResultInFlight {
    pub(super) request_id: uuid::Uuid,
    pub(super) sent_at: std::time::Instant,
    /// The encoded result, kept only while ONE resend is still allowed — a
    /// coordinator that matches results to steps (`features::RESULT_STEP`), and
    /// this copy not itself a resend. Freed with the entry on the response.
    pub(super) resend: Option<Vec<u8>>,
}

/// A result held back by `SWARMLLM_FAULT_RESULT`, resent on the sweep tick.
pub(super) struct ParkedResultResend {
    pub(super) peer: libp2p::PeerId,
    pub(super) request_id: uuid::Uuid,
    pub(super) payload: Vec<u8>,
}

impl NetworkManager {
    /// Does the coordinator behind `peer` match a result to the step it
    /// answers? Only then may a result it did not acknowledge be sent again —
    /// to one that matches by request alone, a resend landing after the first
    /// copy was in fact received would answer its NEXT step (#113).
    fn coordinator_matches_result_steps(&self, peer: &libp2p::PeerId) -> bool {
        self.coordinator_advertises(peer, crate::types::features::RESULT_STEP)
    }

    /// Does the coordinator behind `peer` advertise `feature`?
    fn coordinator_advertises(&self, peer: &libp2p::PeerId, feature: u64) -> bool {
        self.peer_to_node
            .get(peer)
            .map(|n| n.clone())
            .is_some_and(|node| self.shared_state.peer_advertises_feature(&node, feature))
    }

    /// Send, once more, a computed result whose delivery failed (#113).
    ///
    /// The serving node KNOWS when a result did not arrive — its send fails —
    /// and the coordinator does not: it waits out the whole segment deadline,
    /// minutes on a prompt pass, before failing over. The peer is often still
    /// connected over another link, so one resend delivers it. Safe only
    /// because the result names its step and the coordinator refuses a copy
    /// of a step it has moved past; the caller checks it may. Never repeated:
    /// the resend is tracked with nothing to resend.
    pub(super) fn resend_lost_result(
        &mut self,
        peer: libp2p::PeerId,
        request_id: uuid::Uuid,
        payload: Vec<u8>,
        why: &'static str,
    ) {
        if !self.swarm.is_connected(&peer) {
            tracing::warn!(
                %peer,
                inference_request_id = %request_id,
                why,
                "A computed segment result did not reach the coordinator and it is no longer \
                 connected — it will time out and fail over"
            );
            return;
        }
        tracing::info!(
            %peer,
            inference_request_id = %request_id,
            why,
            payload_len = payload.len(),
            "Resending a computed segment result the coordinator may not have received"
        );
        let outbound_id = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_request(&peer, SwarmRequest::TensorPayload(payload));
        self.pending_tensor_result_outbound.insert(
            outbound_id,
            ResultInFlight {
                request_id,
                sent_at: std::time::Instant::now(),
                resend: None,
            },
        );
    }

    /// Resend what `SWARMLLM_FAULT_RESULT` parked. Called on the sweep tick.
    pub(super) fn resend_parked_results(&mut self) {
        for parked in std::mem::take(&mut self.parked_result_resends) {
            self.resend_lost_result(
                parked.peer,
                parked.request_id,
                parked.payload,
                "fault injection",
            );
        }
    }

    /// Send a tensor forward to a specific peer via the unified binary tensor protocol.
    /// Uses WIRE_TAG_TENSOR (0x01) framing. With encryption on (the default) the
    /// activations are sealed with the peer's session key, and a forward that
    /// cannot be sealed FAILS — it never falls back to plaintext (#285).
    ///
    /// Encryption path (default config — `enable_encryption=true`) offloads the
    /// CPU-bound ChaCha20-Poly1305 sealing + protocol encoding to a
    /// `tokio::spawn` task so the NetworkManager event loop stays responsive
    /// during high-volume distributed inference. The spawn posts back a
    /// `NetworkCommand::SendEncodedTensor` once the wire-ready payload is in
    /// hand; the critical task then performs only `send_request` +
    /// `pending_tensor_outbound` bookkeeping. ~50–200µs saved per token on the
    /// event loop for 1MB activations; multiplied across concurrent decode
    /// traffic this is the difference between a smooth event loop and
    /// observable jitter on libp2p ping / gossip / connection events.
    ///
    /// Plaintext path stays inline — `encode_layer_forward` is memcpy-cheap
    /// and the spawn dispatch overhead would exceed the saving.
    pub(super) fn handle_send_tensor(
        &mut self,
        target_peer_bytes: Vec<u8>,
        forward: crate::types::LayerForward,
    ) {
        self.send_tensor(target_peer_bytes, forward, /*again*/ false);
    }

    /// `again`: a hop's second try of a check lost on its way (#761), of which
    /// no further copy is kept.
    pub(super) fn send_tensor(
        &mut self,
        target_peer_bytes: Vec<u8>,
        forward: crate::types::LayerForward,
        again: bool,
    ) {
        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, "tensor send") else {
            return;
        };
        let step = forward.step();
        // A node that forwards a request id it RECEIVED is handing the run on
        // (direct peer chaining). The request it received was acknowledged on
        // arrival (`requests.rs`), so there is no substream to release here —
        // the predecessor's request is already complete. What a hop DOES owe
        // is a failure report: if this onward forward dies (no receipt ACK,
        // OutboundFailure) or the next hop refuses it, nobody here is waiting,
        // the coordinator is — so remember whom to tell, and about which step
        // (`hop_forwards`). The coordinator's own sends name itself and are
        // skipped.
        if let Some(requester) = forward.requester_node_id {
            let coordinator = crate::types::NodeId(requester);
            if coordinator != *self.shared_state.identity.node_id() {
                if let Some(onward) = crate::network::transport::peer_id_to_node_id(&peer_id) {
                    if !again {
                        self.hop_forwards.keep_a_copy(
                            &target_peer_bytes,
                            &forward,
                            std::time::Instant::now(),
                        );
                    }
                    self.hop_forwards.record(
                        forward.request_id,
                        super::hop_forwards::HopForward {
                            coordinator,
                            onward,
                            step,
                            sent_at: std::time::Instant::now(),
                        },
                    );
                }
            }
        }

        // NETWORKING_PLAN tensor relay — when the target is unreachable OR
        // reachable only via a flaky relay *circuit*, route the forward through
        // a relay (ephemeral-sealed for the target) instead of the circuit RR.
        // Encode the plaintext forward here; `try_relay_tensor` seals it. Only
        // fall through to the direct send when there is no relay path.
        let connected = self.swarm.is_connected(&peer_id);
        if !connected || !self.has_direct_connection(&peer_id) {
            match crate::network::pipeline_stream::encode_plaintext_forward_for(
                &forward,
                &peer_id,
                &self.shared_state,
            ) {
                Ok(encoded) => {
                    if self.try_relay_tensor(
                        &target_peer_bytes,
                        &encoded,
                        /*is_result*/ false,
                        forward.request_id,
                        Some(step),
                    ) {
                        return;
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to encode forward for relay — will try direct");
                }
            }
            if !connected {
                tracing::warn!(
                    %peer_id,
                    request_id = %forward.request_id,
                    "Peer not connected and no relay path — failing tensor forward"
                );
                self.fail_tensor_forward(
                    forward.request_id,
                    &peer_id,
                    "Peer not connected".into(),
                    step,
                );
                return;
            }
            // Circuit-only but no relay path — fall through to a best-effort
            // direct send over the circuit.
        }

        // Sealed whenever encryption is on, never sent plain (#285): an id
        // with no key in it is failed here, and a seal that fails in the
        // encrypt task comes back as `FailEncodedTensor` — both through
        // `fail_tensor_forward`, so a chained hop tells its coordinator.
        let use_encryption =
            match crate::network::pipeline_stream::seal_for(&peer_id, &self.shared_state) {
                Ok(node) => node.is_some(),
                Err(e) => {
                    tracing::warn!(
                        %peer_id,
                        request_id = %forward.request_id,
                        "DIAG: the peer's id carries no key to seal for — failing the tensor \
                         forward instead of sending it unsealed"
                    );
                    self.fail_tensor_forward(forward.request_id, &peer_id, e.to_string(), step);
                    return;
                }
            };

        if use_encryption {
            // Encryption path — offload ChaCha20 sealing + encode to a spawn
            // task so the event loop is not blocked. The shared
            // `encode_forward_for_wire` helper (network/pipeline_stream.rs)
            // performs the same encrypt+encode as the inline pre-R139 path;
            // wire bytes are byte-identical with the persistent-stream path.
            let shared_state = self.shared_state.clone();
            let internal_cmd_tx = self.internal_cmd_tx.clone();
            tokio::spawn(async move {
                let request_id = forward.request_id;
                let cmd = sealed_or_failed(&forward, &peer_id, target_peer_bytes, &shared_state);
                if let Err(e) = internal_cmd_tx.send(cmd).await {
                    // The loop is gone: only a local waiter is left to tell.
                    tracing::warn!(
                        error = %e,
                        %request_id,
                        "internal_cmd_tx send failed — dropping encoded tensor"
                    );
                    fail_pending_forward(
                        &shared_state,
                        request_id,
                        &peer_id,
                        "Internal command queue closed",
                        step,
                    );
                }
            });
            return;
        }

        // Plaintext path — stays inline (encoding is memcpy-cheap).
        let payload = match crate::network::pipeline_stream::encode_plaintext_forward_for(
            &forward,
            &peer_id,
            &self.shared_state,
        ) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to encode tensor forward");
                // Said to the waiter, or it sits out its whole deadline.
                self.fail_tensor_forward(
                    forward.request_id,
                    &peer_id,
                    format!("Failed to encode tensor forward: {e}"),
                    step,
                );
                return;
            }
        };

        let activation_bytes = forward.activations.len();
        let request_id = forward.request_id;
        let sequence_num = forward.sequence_num;
        // Plaintext forwards go straight through — no spawn, no extra channel
        // hop. `dispatch_tensor_payload` is the shared write path for both
        // the inline-plaintext route here and the post-encrypt
        // `handle_send_encoded_tensor` continuation.
        self.dispatch_tensor_payload(
            peer_id,
            payload,
            request_id,
            Some(sequence_num),
            step,
            activation_bytes,
            /*encrypted*/ false,
        );
    }

    /// The other continuation of `handle_send_tensor`'s encryption branch:
    /// the spawned task could not seal or encode the forward. Failed here, on
    /// the loop, through the one failure path (#285).
    pub(super) fn handle_fail_encoded_tensor(
        &mut self,
        target_peer_bytes: Vec<u8>,
        request_id: uuid::Uuid,
        step: crate::types::ResultStep,
        reason: String,
    ) {
        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, "failed tensor encode")
        else {
            return;
        };
        self.fail_tensor_forward(request_id, &peer_id, reason, step);
    }

    /// Continuation of `handle_send_tensor`'s encryption branch. The spawned
    /// encrypt task posts a `NetworkCommand::SendEncodedTensor` back through
    /// `internal_cmd_tx` once the wire-ready payload is built; the
    /// NetworkManager event loop picks it up here and performs only the
    /// synchronous `send_request` + bookkeeping that requires `&mut self`.
    pub(super) fn handle_send_encoded_tensor(
        &mut self,
        target_peer_bytes: Vec<u8>,
        payload: Vec<u8>,
        request_id: uuid::Uuid,
        step: crate::types::ResultStep,
        activation_bytes: usize,
    ) {
        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, "encoded tensor send") else {
            return;
        };
        // Re-check connectivity — the peer may have disconnected during the
        // brief encrypt window. The original `handle_send_tensor` already
        // fast-failed at entry, so this catches only mid-encrypt disconnects.
        if !self.swarm.is_connected(&peer_id) {
            tracing::warn!(
                %peer_id,
                %request_id,
                "Peer disconnected during encrypt — failing tensor forward"
            );
            self.fail_tensor_forward(
                request_id,
                &peer_id,
                "Peer disconnected during encrypt".into(),
                step,
            );
            return;
        }
        self.dispatch_tensor_payload(
            peer_id,
            payload,
            request_id,
            None,
            step,
            activation_bytes,
            /*encrypted*/ true,
        );
    }

    /// Shared write path used by `handle_send_tensor` (plaintext) and
    /// `handle_send_encoded_tensor` (post-encrypt). Performs `send_request`
    /// and records the pending-outbound entry. R108 verbose DIAG logging is
    /// gated behind `tracing::Level::DEBUG` so default `info` builds pay
    /// nothing.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_tensor_payload(
        &mut self,
        peer_id: libp2p::PeerId,
        payload: Vec<u8>,
        request_id: uuid::Uuid,
        sequence_num: Option<u32>,
        step: crate::types::ResultStep,
        activation_bytes: usize,
        encrypted: bool,
    ) {
        if let Some(how) = step.stream_seq.and_then(|_| fault_loses_this_forward()) {
            tracing::warn!(
                %peer_id,
                %request_id,
                arrives = matches!(how, LostForward::AfterItArrived),
                "FAULT INJECTION: a streamed forward is reported lost (SWARMLLM_FAULT_LOSE_FORWARD)"
            );
            self.fail_tensor_forward(
                request_id,
                &peer_id,
                "OutboundFailure: lost by SWARMLLM_FAULT_LOSE_FORWARD".into(),
                step,
            );
            if matches!(how, LostForward::OnTheWay) {
                return;
            }
        }
        let payload_len = payload.len();
        if tracing::enabled!(tracing::Level::DEBUG) {
            let rr_is_connected = self
                .swarm
                .behaviour()
                .request_response
                .is_connected(&peer_id);
            tracing::debug!(
                %peer_id,
                %request_id,
                rr_is_connected,
                "DIAG: PRE-send_request state"
            );
        }
        let req = SwarmRequest::TensorPayload(payload);
        let outbound_id = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_request(&peer_id, req);
        self.pending_tensor_outbound.insert(
            outbound_id,
            super::OutboundForward {
                request_id,
                sent_at: std::time::Instant::now(),
                peer: peer_id,
                activation_bytes,
                step,
            },
        );
        if tracing::enabled!(tracing::Level::DEBUG) {
            let is_rr_pending = self
                .swarm
                .behaviour()
                .request_response
                .is_pending_outbound(&peer_id, &outbound_id);
            let peer_established_count = self
                .swarm
                .connected_peers()
                .filter(|p| **p == peer_id)
                .count();
            let total_conn_count = self
                .swarm
                .network_info()
                .connection_counters()
                .num_established();
            let all_conn_ids: Vec<_> = self
                .connection_addrs
                .iter()
                .map(|(cid, addr)| format!("{cid:?}→{addr}"))
                .collect();
            tracing::debug!(
                %peer_id,
                %request_id,
                seq = ?sequence_num,
                encrypted,
                payload_len,
                total_connections = total_conn_count,
                peer_established_count,
                is_rr_pending,
                pending_tensor_count = self.pending_tensor_outbound.len(),
                ?outbound_id,
                tracked_connections = ?all_conn_ids,
                "DIAG: sent tensor forward via send_request (verbose)"
            );
        }
    }

    /// Send a tensor result back to the requesting peer.
    ///
    /// The result travels as its own request (`send_tensor_result_as_request`)
    /// unless a persistent pipeline stream route is registered for it. The
    /// forward it answers was acknowledged on arrival (`requests.rs`,
    /// `features::FORWARD_ACK`), so there is no open substream to answer on:
    /// that is what lets a coordinator fail an unacknowledged forward at the
    /// ACK deadline instead of the whole segment deadline, and what lets a
    /// chained tail answer the coordinator rather than its predecessor with a
    /// single addressing rule (gotcha #354).
    pub(super) fn handle_send_tensor_result(
        &mut self,
        target_peer_bytes: Vec<u8>,
        result: crate::types::LayerResult,
    ) {
        // Persistent pipeline stream: if this request came in on a stream, the
        // handler task registered a oneshot in `pending_stream_result_routes`.
        // Delivering there writes the result frame back on the same stream —
        // no request_response traffic needed.
        //
        // Never for the rows that follow an answer (`rows_behind`, #814): the
        // route is one forward's, and by now it may be the next one's.
        let route = (!result.is_rows_behind())
            .then(|| {
                self.shared_state
                    .pending_stream_result_routes
                    .remove(&result.request_id)
            })
            .flatten();
        if let Some((_, tx)) = route {
            let request_id = result.request_id;
            let tokens = result.token_ids.len();
            if tx.send(result).is_err() {
                tracing::debug!(
                    %request_id,
                    "pipeline stream result route dropped — handler task exited"
                );
            } else {
                tracing::debug!(
                    %request_id,
                    tokens,
                    "DIAG: delivered result via pipeline stream route"
                );
            }
            return;
        }

        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, "tensor result") else {
            return;
        };

        let is_connected = self.swarm.is_connected(&peer_id);
        if !is_connected {
            tracing::error!(
                %peer_id,
                request_id = %result.request_id,
                "DIAG: cannot send tensor result — peer NOT connected"
            );
        }

        // The result always travels as its own request. Until 2026-08-21 the
        // forward's substream was held open and the result sent as the response
        // ("single substream per token"); receipt is now acknowledged on
        // arrival (`features::FORWARD_ACK`, see `requests.rs`) so a forward
        // that lands on a peer that never answers can be failed at the ACK
        // deadline instead of the whole segment deadline — and so a chained
        // tail can answer the coordinator rather than its predecessor without a
        // second addressing rule (gotcha #354).
        let mut result = result;
        // How long this node held the forward, for a coordinator that reads it
        // (#388); forgotten here either way.
        let held = result.answers_step.and_then(|step| {
            self.served_since
                .answered(&peer_id, result.request_id, step, std::time::Instant::now())
        });
        // Only to the peer that sent the forward, and only what it reads: the
        // one rule both ways an answer leaves ask.
        let reads = |feature| self.coordinator_advertises(&peer_id, feature);
        super::served_time::tell_the_recipient(&mut result, held.is_some(), held, reads);
        self.send_tensor_result_as_request(&peer_id, &result, is_connected);
    }

    /// Send a tensor result to the coordinator as a new outbound request.
    ///
    /// This is the normal path, not a recovery one: a forward is acknowledged on
    /// receipt (`features::FORWARD_ACK`) and its result travels as an
    /// independent request, so nothing holds a substream open while a segment
    /// computes. Relays back over the reverse route when the peer is
    /// unreachable directly.
    pub(super) fn send_tensor_result_as_request(
        &mut self,
        peer_id: &libp2p::PeerId,
        result: &crate::types::LayerResult,
        is_connected: bool,
    ) {
        // NETWORKING_PLAN tensor relay — the return path. When the coordinator
        // (origin) is unreachable OR reachable only via a circuit — the common
        // case for a forward we received THROUGH a relay — route the result back
        // via a relay instead of dropping it. Uses the reverse route we learned
        // when the forward arrived.
        if !is_connected || !self.has_direct_connection(peer_id) {
            match protocol::encode_layer_result(result) {
                Ok(encoded) => {
                    if self.try_relay_tensor(
                        &peer_id.to_bytes(),
                        &encoded,
                        /*is_result*/ true,
                        result.request_id,
                        None,
                    ) {
                        return;
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, request_id = %result.request_id, "Failed to encode result for relay");
                }
            }
            if !is_connected {
                tracing::warn!(
                    %peer_id,
                    request_id = %result.request_id,
                    "Dropping tensor result — peer not connected and no relay path"
                );
                return;
            }
            // Circuit-only but no relay path — fall through to best-effort direct.
        }
        match protocol::encode_layer_result(result) {
            Ok(payload) => {
                let payload_len = payload.len();
                // Keep a copy for ONE resend where that is safe (#113).
                let may_resend =
                    result.answers_step.is_some() && self.coordinator_matches_result_steps(peer_id);
                if may_resend {
                    match fault_result() {
                        Some(ResultFault::Lose) if !self.result_fault_fired => {
                            self.result_fault_fired = true;
                            tracing::warn!(
                                %peer_id,
                                request_id = %result.request_id,
                                "FAULT INJECTION: not sending this result (SWARMLLM_FAULT_RESULT=lose)"
                            );
                            self.parked_result_resends.push(ParkedResultResend {
                                peer: *peer_id,
                                request_id: result.request_id,
                                payload,
                            });
                            return;
                        }
                        Some(ResultFault::Duplicate) => {
                            self.parked_result_resends.push(ParkedResultResend {
                                peer: *peer_id,
                                request_id: result.request_id,
                                payload: payload.clone(),
                            });
                        }
                        _ => {}
                    }
                }
                let resend = may_resend.then(|| payload.clone());
                let req = SwarmRequest::TensorPayload(payload);
                let outbound_id = self
                    .swarm
                    .behaviour_mut()
                    .request_response
                    .send_request(peer_id, req);
                // Tracked so an OutboundFailure can name the result — and
                // resend it, where the coordinator can tell it from a stale copy.
                self.pending_tensor_result_outbound.insert(
                    outbound_id,
                    ResultInFlight {
                        request_id: result.request_id,
                        sent_at: std::time::Instant::now(),
                        resend,
                    },
                );
                // Debug: one per answer, one a token under a split; the answer's
                // info line is `DIAG: LayerForward processed via worker
                // subprocess` (sweep 2026-11-13).
                tracing::debug!(
                    %peer_id,
                    request_id = %result.request_id,
                    payload_len,
                    is_connected,
                    tokens = result.token_ids.len(),
                    activations_bytes = result.activations.len(),
                    finish = ?result.finish_reason,
                    ?outbound_id,
                    "DIAG: sent tensor result as new request"
                );
            }
            Err(e) => {
                tracing::warn!(error = %e, request_id = %result.request_id, "Failed to encode tensor result");
            }
        }
    }

    /// Process an inbound binary tensor payload (from either request or response).
    /// Returns `Some(request_id)` if this was a LayerForward (so the caller can
    /// save the ResponseChannel for sending the result back as a response).
    pub(super) fn handle_tensor_payload(
        &mut self,
        peer: libp2p::PeerId,
        payload: &[u8],
    ) -> Option<uuid::Uuid> {
        // A forward's arrival, for its answer's served time (#388).
        let arrived = std::time::Instant::now();
        let tag = payload.first().copied().unwrap_or(0);
        tracing::debug!(%peer, tag, payload_len = payload.len(), "handle_tensor_payload");
        match tag {
            protocol::TENSOR_TAG_FORWARD => {
                // R108: per-token; downgrade from info to debug to match the
                // `handle_tensor_payload` entry log at line 381.
                tracing::debug!(%peer, payload_len = payload.len(), "Received tensor LayerForward");
                match protocol::decode_layer_forward(payload) {
                    Ok(mut forward) => {
                        let request_id = forward.request_id;
                        let is_tp = forward.tp_meta.is_some();
                        self.served_since
                            .arrived(peer, request_id, forward.step(), arrived);
                        forward.sender_peer_bytes = Some(peer.to_bytes());
                        let msg = SwarmMessage::LayerForward(forward);
                        if let Err(e) = self.dispatch_authenticated(Some(&peer), msg) {
                            if let Some(burst) = self
                                .shared_state
                                .metrics
                                .channel_metrics
                                .network_out
                                .note_dropped()
                            {
                                tracing::warn!(
                                    error = %e,
                                    dropped_since_last = burst.suppressed,
                                    nothing_accepted_for_secs = burst.stalled_secs(),
                                    total_dropped = burst.total,
                                    "Outbound channel full, dropping tensor forward"
                                );
                            }
                            return None;
                        } else {
                            self.shared_state
                                .metrics
                                .channel_metrics
                                .network_out
                                .record_sent();
                        }
                        // TP forwards send their response via separate TpAllReduceRequest,
                        // NOT through the original request_response channel. Return None
                        // so the caller ACKs immediately instead of storing the channel.
                        if is_tp {
                            return None;
                        }
                        Some(request_id)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to decode tensor forward");
                        None
                    }
                }
            }
            protocol::TENSOR_TAG_RESULT => {
                tracing::debug!(%peer, payload_len = payload.len(), "Received tensor LayerResult");
                match protocol::decode_layer_result(payload) {
                    Ok(result) => {
                        tracing::debug!(
                            %peer,
                            request_id = %result.request_id,
                            tokens = result.token_ids.len(),
                            activations_bytes = result.activations.len(),
                            "Decoded tensor LayerResult, dispatching"
                        );
                        if let Err(e) =
                            self.dispatch_layer_result(self.peer_to_node_id(&peer), result)
                        {
                            if let Some(burst) = self
                                .shared_state
                                .metrics
                                .channel_metrics
                                .network_out
                                .note_dropped()
                            {
                                tracing::warn!(
                                    error = %e,
                                    dropped_since_last = burst.suppressed,
                                    nothing_accepted_for_secs = burst.stalled_secs(),
                                    total_dropped = burst.total,
                                    "Outbound channel full, dropping tensor result"
                                );
                            }
                        } else {
                            self.shared_state
                                .metrics
                                .channel_metrics
                                .network_out
                                .record_sent();
                        }
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to decode tensor result");
                    }
                }
                None
            }
            // The rows of a picture this computer sent there to be read (#738):
            // the message they are, from here on.
            protocol::TENSOR_TAG_PICTURE_ROWS => {
                let from = self.peer_to_node_id(&peer);
                let waited_for = |id: &uuid::Uuid| {
                    let waiting = &self.shared_state.pending_vision_results;
                    waiting
                        .get(id)
                        .is_some_and(|wait| Some(&wait.reader) == from.as_ref())
                };
                match protocol::decode_picture_rows(payload, waited_for) {
                    Some(rows) => {
                        let msg = SwarmMessage::VisionEncodeResponse(rows);
                        if let Err(e) = self.dispatch_authenticated(Some(&peer), msg) {
                            tracing::warn!(%peer, error = %e, "A picture's rows were not taken in");
                        }
                    }
                    None => tracing::warn!(
                        %peer,
                        payload_len = payload.len(),
                        "A picture's rows arrived that nothing here waits for, or unreadable"
                    ),
                }
                None
            }
            protocol::TENSOR_TAG_ENCRYPTED => {
                tracing::debug!(
                    %peer,
                    payload_len = payload.len(),
                    "DIAG: Received encrypted tensor"
                );
                // Decode the envelope on the critical task (cheap parse — just
                // header + trailer split, no crypto). ChaCha20 sealing of the
                // activation blob runs on a tokio::spawn so the event loop
                // is not blocked for ~50–200µs per inbound forward.
                let (forward, sealed, aad) = match protocol::decode_layer_forward_encrypted(payload)
                {
                    Ok(parts) => parts,
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to decode encrypted tensor");
                        return None;
                    }
                };
                let sender_node_id = self.peer_to_node_id(&peer);
                let request_id = forward.request_id;
                let is_tp = forward.tp_meta.is_some();
                // The step is in the sealed forward's clear, AAD-bound header.
                // Stamped before the seal is opened: a forged one lands in its
                // own sender's share only.
                self.served_since
                    .arrived(peer, request_id, forward.step(), arrived);
                tracing::debug!(
                    %peer,
                    %request_id,
                    sender_node_id = ?sender_node_id.as_ref().map(|n| format!("{}", n)),
                    aad_len = aad.len(),
                    sealed_len = sealed.len(),
                    has_session = sender_node_id.as_ref().is_some_and(|n| self.shared_state.session_manager.has_session(n)),
                    "DIAG: decrypting tensor"
                );
                let Some(node_id) = sender_node_id else {
                    tracing::warn!(%peer, "Encrypted tensor from unknown peer — dropping");
                    return None;
                };
                // Spawn decrypt + dispatch. The caller stores the
                // ResponseChannel keyed by the returned request_id; a decrypt
                // failure answers on it with `LayerResult::error` so the
                // coordinator can fail over at once.
                let shared_state = self.shared_state.clone();
                let outbound_tx = self.outbound_tx.clone();
                let self_command_tx = self.self_command_tx.clone();
                let peer_bytes = peer.to_bytes();
                tokio::spawn(async move {
                    let mut forward = forward;
                    let opened = if fault_refuse_decrypt_now() {
                        tracing::warn!(
                            %request_id,
                            %node_id,
                            "FAULT: treating this forward as undecryptable (SWARMLLM_FAULT_REFUSE_DECRYPT)"
                        );
                        // What a real failure does inside `open`, so the repair
                        // the coordinator waits for actually happens.
                        shared_state.session_manager.request_rekey(&node_id);
                        Err(crate::error::SwarmError::DecryptionFailed)
                    } else {
                        shared_state.session_manager.open(&node_id, &sealed, &aad)
                    };
                    let plaintext = match opened {
                        Ok(p) => p,
                        Err(e) => {
                            crate::log_failure!(
                                &e,
                                error = %e,
                                %request_id,
                                %node_id,
                                aad_len = aad.len(),
                                sealed_len = sealed.len(),
                                model_id = %forward.model_id,
                                layer_range = ?forward.layer_range,
                                seq = forward.sequence_num,
                                "DIAG: decrypt FAILED — possible AAD mismatch, key mismatch, or corruption"
                            );
                            // Answer, rather than leaving the coordinator to
                            // discover this by timing out. Dropping the forward
                            // silently cost it the WHOLE segment budget — 30s on
                            // a decode hop, up to several minutes on a prefill —
                            // and it then had no error to attribute, so it could
                            // not fail over promptly either. Observed live
                            // 2026-08-02: a 10-minute key rotation re-keyed this
                            // session between the prefill and the first decode
                            // token, the peer still held the old key, and a
                            // request that was otherwise healthy died 30s later.
                            //
                            // The reason is deliberately generic: we cannot tell
                            // a rotation race from a tampered ciphertext, and
                            // saying which would tell an attacker whether their
                            // forgery had the right key.
                            //
                            // What it DOES say, as a type, is that nothing ran:
                            // `open` has just armed the repair, so the sender's
                            // right move is this same forward again once the
                            // link is re-keyed (FUTURE_WORK #92). Only for a
                            // sender that advertises it can read that — see
                            // `features::FORWARD_REFUSAL_REASON`.
                            // `refusal_for_undecryptable` is the one construction,
                            // shared with the persistent-stream path; request-
                            // response forwards are never chunked, so it always
                            // answers here.
                            let Some(refusal) =
                                crate::network::pipeline_stream::refusal_for_undecryptable(
                                    &forward,
                                    shared_state.peer_advertises_feature(
                                        &node_id,
                                        swarmllm_types::node::features::FORWARD_REFUSAL_REASON,
                                    ),
                                )
                            else {
                                return;
                            };
                            let _ = self_command_tx
                                .send(crate::types::NetworkCommand::SendTensorResult {
                                    target_peer_bytes: peer_bytes.clone(),
                                    result: refusal,
                                })
                                .await;
                            return;
                        }
                    };
                    forward.activations = plaintext;
                    forward.sender_peer_bytes = Some(peer_bytes.clone());
                    // R139 Tier 4K — if this is a chunked transfer, route
                    // through the assembly state instead of dispatching to
                    // the worker. The worker only sees the reassembled
                    // single LayerForward once the final chunk lands.
                    let dispatch_forward = if forward.chunk_meta.is_some() {
                        match shared_state.try_assemble_chunked_forward(forward, peer_bytes) {
                            Ok(Some(complete)) => complete,
                            Ok(None) => {
                                // Accumulating — wait for more chunks. Don't
                                // dispatch and don't error.
                                return;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    %request_id,
                                    "Chunk assembly rejected — dropping forward"
                                );
                                return;
                            }
                        }
                    } else {
                        forward
                    };
                    let msg = crate::types::AuthenticatedMessage {
                        sender: Some(node_id),
                        message: SwarmMessage::LayerForward(dispatch_forward),
                        transport: crate::types::MessageTransport::Direct,
                    };
                    if let Err(e) = outbound_tx.try_send(msg) {
                        if let Some(burst) = shared_state
                            .metrics
                            .channel_metrics
                            .network_out
                            .note_dropped()
                        {
                            tracing::warn!(
                                error = %e,
                                %request_id,
                                dropped_since_last = burst.suppressed,
                                nothing_accepted_for_secs = burst.stalled_secs(),
                                total_dropped = burst.total,
                                "Outbound channel full, dropping decrypted tensor"
                            );
                        }
                    } else {
                        shared_state
                            .metrics
                            .channel_metrics
                            .network_out
                            .record_sent();
                    }
                });
                // TP forwards respond via TpAllReduceRequest, not the original
                // RR channel — caller should ACK rather than store the channel.
                if is_tp {
                    None
                } else {
                    Some(request_id)
                }
            }
            _ => {
                tracing::warn!(%peer, tag, "Unknown tensor message tag");
                None
            }
        }
    }

    /// Check if a shard is available locally and return its path, the offset
    /// asked and the bytes the answer may carry (`upload_pacer::bytes_to_book`).
    /// Returns None if the shard is not available. This is sync to avoid holding
    /// `&self` across async boundaries (NetworkManager is not Send).
    pub(super) fn prepare_shard_read(
        &self,
        req: &crate::types::ShardRequest,
    ) -> Option<(std::path::PathBuf, u64, u64, crate::types::ModelId, u32)> {
        let model_id = &req.shard_id.model_id;
        let shard_index = req.shard_id.index;

        let shard_path = self.shard_store.shard_path(model_id, shard_index);
        if let Ok(meta) = std::fs::metadata(&shard_path) {
            // What the answer may carry, so the upload limit is booked only
            // for bytes that exist (`upload_pacer::bytes_to_book`).
            let bytes =
                super::upload_pacer::bytes_to_book(meta.len(), req.chunk_offset, req.chunk_size);
            return Some((
                shard_path,
                req.chunk_offset,
                bytes,
                model_id.clone(),
                shard_index,
            ));
        }

        tracing::debug!(
            model = %model_id,
            shard = shard_index,
            "Shard not available locally"
        );
        None
    }

    /// Send a StreamingToken to a specific peer via the JSON request_response protocol.
    pub(super) fn handle_send_streaming_token(
        &mut self,
        target_peer_bytes: Vec<u8>,
        token: crate::types::StreamingToken,
    ) {
        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, "streaming token") else {
            return;
        };

        // The network-level drop test (`examples/dropped_token_test.sh`):
        // lose ONE content token per reply on purpose, and let its re-send
        // through. Inert unless the variable is set.
        if let Some(n) = fault_drop_stream_token() {
            if token.finish_reason.is_none()
                && token.token_id == n
                && self.faulted_stream_tokens.insert(token.request_id)
            {
                tracing::warn!(
                    request_id = %token.request_id,
                    token_id = n,
                    "FAULT INJECTION: not sending this streaming token (SWARMLLM_FAULT_DROP_STREAM_TOKEN)"
                );
                return;
            }
        }
        // A content token is re-sendable from the retained reply — once from
        // this side. A token that IS that re-send is tracked without the key,
        // so it cannot loop; anything further is the requester's to ask for.
        let stream_key = if token.finish_reason.is_none() {
            let key = (token.request_id, token.token_id);
            if self.resent_stream_tokens.remove(&key) {
                None
            } else {
                Some(key)
            }
        } else {
            None
        };

        let msg = SwarmMessage::StreamingToken(token);
        let connected = self.swarm.is_connected(&peer_id);
        // NETWORKING_PLAN Phase 1 — prefer the app-level relay when the
        // originator is unreachable OR reachable only via a flaky relay circuit
        // (a NAT'd coordinator we can't round-trip request_response to).
        if !connected || !self.has_direct_connection(&peer_id) {
            if self.try_relay_send(&target_peer_bytes, &msg, None) {
                return;
            }
            if !connected {
                tracing::warn!(
                    %peer_id,
                    "Dropping streaming token — peer not connected and no relay path"
                );
                return;
            }
            // Circuit-only but no relay path — fall through to a best-effort
            // send over the circuit.
        }
        let req = SwarmRequest::Message(Box::new(msg));
        let req_id = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_request(&peer_id, req);
        self.pending_rr_observability.insert(
            req_id,
            super::PendingRrSend::new("streaming_token").with_stream_token(stream_key),
        );
    }

    /// Re-send content token `token_id` of the fast-path reply `request_id`
    /// to `peer`, from what this node retained, after a short pause. Called
    /// when the send is known to have failed: the requester answered
    /// `Dropped`, or libp2p reported an `OutboundFailure`. One retry per
    /// token from this side — see `resent_stream_tokens`.
    pub(super) fn resend_dropped_stream_token(
        &mut self,
        peer: libp2p::PeerId,
        request_id: uuid::Uuid,
        token_id: u32,
        why: &str,
    ) {
        use crate::daemon::state::retained_replies::ResendOutcome;
        let key = (request_id, token_id);
        if self.resent_stream_tokens.contains(&key) {
            return;
        }
        let target = peer.to_bytes();
        let token = match self.shared_state.retained_replies.resend(
            request_id,
            token_id,
            token_id.saturating_add(1),
            &target,
        ) {
            ResendOutcome::Send { mut tokens, .. } if !tokens.is_empty() => tokens.remove(0),
            other => {
                tracing::debug!(
                    %request_id,
                    token_id,
                    why,
                    ?other,
                    "streaming token lost and not re-sendable"
                );
                return;
            }
        };
        self.resent_stream_tokens.insert(key);
        tracing::info!(
            %request_id,
            token_id,
            %peer,
            why,
            "DIAG: re-sending a streaming token the requester did not get"
        );
        let cmd_tx = self.internal_cmd_tx.clone();
        tokio::spawn(async move {
            // Not back to back: whatever dropped the first copy is likely
            // still true in the same instant (same reasoning as the
            // terminal-token repeats).
            tokio::time::sleep(std::time::Duration::from_millis(
                STREAM_TOKEN_RESEND_DELAY_MS,
            ))
            .await;
            let _ = cmd_tx
                .send(NetworkCommand::SendStreamingToken {
                    target_peer_bytes: target,
                    token,
                })
                .await;
        });
    }

    /// Does the peer behind this connection advertise `feature`? Unknown
    /// counts as no.
    pub(super) fn peer_advertises(&self, peer: &libp2p::PeerId, feature: u64) -> bool {
        let Some(node_id) = self.peer_to_node.get(peer).map(|r| r.clone()) else {
            return false;
        };
        self.shared_state.peer_advertises_feature(&node_id, feature)
    }

    /// Send an arbitrary SwarmMessage to a specific peer via request_response.
    /// Used for AllReduce and other point-to-point messages.
    ///
    /// `delivery_request_id` is the optional Uuid identifying a streaming
    /// request whose `streaming_token_txs` channel should be closed if no ACK
    /// arrives within `RR_ACK_TIMEOUT`. Used by the remote-generate fast path
    /// to fail fast on rare libp2p rr silent-drops; pass `None` for fire-and-
    /// forget messages.
    pub(super) fn handle_send_rr_message(
        &mut self,
        target_peer_bytes: Vec<u8>,
        msg: SwarmMessage,
        label: &str,
        delivery_request_id: Option<uuid::Uuid>,
    ) {
        if let Some(pieces) = super::commands::pieces_if_too_long(&msg) {
            // A parts list is never a streamed send, so there is no delivery
            // id to share; were there one, it goes with the first piece.
            let mut delivery = delivery_request_id;
            for piece in pieces {
                self.send_one_rr_message(
                    target_peer_bytes.clone(),
                    SwarmMessage::ShardAnnounce(piece),
                    label,
                    delivery.take(),
                    super::bulk_window::BulkTurn::Asked,
                );
            }
            return;
        }
        self.send_one_rr_message(
            target_peer_bytes,
            msg,
            label,
            delivery_request_id,
            super::bulk_window::BulkTurn::Asked,
        );
    }

    /// `turn`: [`BulkTurn::Asked`](super::bulk_window::BulkTurn) for every
    /// send but the window's own drain ([`Self::send_bulk_in_turn`]).
    fn send_one_rr_message(
        &mut self,
        target_peer_bytes: Vec<u8>,
        msg: SwarmMessage,
        label: &str,
        delivery_request_id: Option<uuid::Uuid>,
        turn: super::bulk_window::BulkTurn,
    ) {
        let Some(peer_id) = Self::resolve_peer_id(&target_peer_bytes, label) else {
            // Notify the streaming caller immediately — otherwise it sits at
            // FIRST_TOKEN_TIMEOUT (120s) waiting for a peer we can't even
            // reach.
            if let Some(uuid) = delivery_request_id {
                self.shared_state.streaming_token_txs.remove(&uuid);
            }
            return;
        };

        let connected = self.swarm.is_connected(&peer_id);
        // NETWORKING_PLAN Phase 1 — prefer the app-level relay when the target is
        // unreachable OR reachable only via a flaky relay circuit. Only the
        // remote-generate inference fast path is relay-eligible; anything else
        // (TP AllReduce) returns false and falls through.
        if !connected || !self.has_direct_connection(&peer_id) {
            if self.try_relay_send(&target_peer_bytes, &msg, delivery_request_id) {
                return;
            }
            if !connected {
                if self.cut_off.contains_key(&peer_id) {
                    // Cut off here for its release (`cut_off_peer`): what was
                    // queued to it goes with it, and saying so per message
                    // put dozens of WARN lines after each cut (41 at once,
                    // 2026-11-06), every 10 minutes per old computer.
                    tracing::debug!(
                        %peer_id,
                        label,
                        "Dropping a message to a computer cut off for its release"
                    );
                } else {
                    tracing::warn!(
                        %peer_id,
                        label,
                        "Dropping rr message — peer not connected and no relay path"
                    );
                }
                if let Some(uuid) = delivery_request_id {
                    self.shared_state.streaming_token_txs.remove(&uuid);
                }
                return;
            }
            // Circuit-only but no relay path — fall through to a best-effort
            // send over the circuit.
        }
        // A bulk kind goes only while its peer's window has room; the rest
        // wait their turn in order (`bulk_window`). One the window dequeued
        // has its turn already.
        let bulk = super::bulk_window::is_bulk(&msg);
        let now = std::time::Instant::now();
        if bulk && !self.bulk_window.goes_now(&peer_id, turn, now) {
            let held = super::bulk_window::Queued {
                target_peer_bytes,
                msg,
                label: label.to_string(),
            };
            if !self.bulk_window.hold(peer_id, held) {
                tracing::debug!(
                    %peer_id,
                    label,
                    "Dropping a bulk message — this peer's queue is full; it asks again on its own"
                );
            }
            // Room the window's expiry freed is used now: with every send in
            // flight expired and no event to come, nothing else would drain.
            self.send_bulk_in_turn(peer_id);
            return;
        }
        // Pictures handed over with a conversation take their time to cross (#741):
        // twice what a forward's bytes are given, for a home's slower way up.
        let pictures = match &msg {
            SwarmMessage::RemoteGenerateRequest(req) => req
                .delegation
                .iter()
                .flat_map(|split| &split.pictures)
                .map(|picture| 2 * picture.rows.len())
                .sum(),
            _ => 0,
        };
        let packed = protocol::packed::tells_of_the_swarm(&msg)
            && protocol::packed::packing_on()
            && self
                .peer_to_node
                .get(&peer_id)
                .is_some_and(|node| self.shared_state.peer_reads_packed(&node));
        let req = match packed {
            true => SwarmRequest::Packed(Box::new(msg)),
            false => SwarmRequest::Message(Box::new(msg)),
        };
        let req_id = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_request(&peer_id, req);
        if bulk {
            self.bulk_window.sent(peer_id, req_id, now);
        }
        // Size the ACK deadline for THIS peer. A caller blocked on the reply is
        // failed fast when the send is silently dropped, and the whole value of
        // that depends on not also failing a peer that is merely far away.
        let deadline = ack_deadline_with_payload(self.ack_deadline_secs(&peer_id), pictures);
        self.pending_rr_observability.insert(
            req_id,
            super::PendingRrSend::new(label)
                .with_delivery(delivery_request_id.map(|u| (u, deadline))),
        );
    }

    /// Request `request_id` was answered or failed: if it was a bulk send,
    /// its place in the peer's window is free, and what waits goes next.
    pub(super) fn bulk_send_settled(
        &mut self,
        request_id: &libp2p::request_response::OutboundRequestId,
    ) {
        let Some(peer_id) = self.bulk_window.settled(request_id) else {
            return;
        };
        // A failure from a connection that just closed: what waits goes with
        // the peer, never one "not connected" warning per message.
        if !self.swarm.is_connected(&peer_id) {
            self.bulk_window.forget(&peer_id);
            return;
        }
        self.send_bulk_in_turn(peer_id);
    }

    /// Send what waits for `peer` while its window has room, oldest first.
    /// Each goes with its turn ([`BulkTurn::ItsTurn`](super::bulk_window::BulkTurn)),
    /// so it is counted in flight and never queued again; the loop ends when
    /// the window is full or the queue empty.
    fn send_bulk_in_turn(&mut self, peer: libp2p::PeerId) {
        while let Some(next) = self.bulk_window.next_for(&peer, std::time::Instant::now()) {
            let label = next.label;
            self.send_one_rr_message(
                next.target_peer_bytes,
                next.msg,
                &label,
                None,
                super::bulk_window::BulkTurn::ItsTurn,
            );
        }
    }

    /// A catch-up that never reached a peer — its parts list or capability,
    /// sent once when it identifies us — is sent again, once, a moment later.
    /// Nothing else sends it before our next quiet gossip repeat, 5-40 minutes
    /// away, and until then the peer has no holder record for this computer
    /// and plans no split through it (Australia's, lost on this laptop's
    /// restart, 2026-12-10). The re-send carries what holds THEN, and goes as
    /// an ordinary direct message, so a second failure is not re-sent — and a
    /// parts list sent in pieces is sent again once per peer, however many of
    /// its pieces failed ([`CATCH_UP_RESEND_ONCE_PER`]). Off with the window
    /// (`bulk_window::bulk_window_on`, `SWARMLLM_BULK_WINDOW=0`).
    pub(super) fn resend_lost_catch_up(&mut self, peer: libp2p::PeerId, label: &str) {
        if !super::bulk_window::bulk_window_on() {
            return;
        }
        let (holdings, kind) = match label {
            "ShardAnnounceCatchUp" => (true, "ShardAnnounceCatchUp"),
            "CapabilityCatchUp" => (false, "CapabilityCatchUp"),
            _ => return,
        };
        if !self.swarm.is_connected(&peer) {
            return;
        }
        let now = std::time::Instant::now();
        self.catch_up_resent
            .retain(|_, at| now.saturating_duration_since(*at) < CATCH_UP_RESEND_ONCE_PER);
        if self.catch_up_resent.contains_key(&(peer, kind)) {
            return;
        }
        self.catch_up_resent.insert((peer, kind), now);
        let state = self.shared_state.clone();
        let cmd_tx = self.internal_cmd_tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(CATCH_UP_RESEND_DELAY).await;
            let message = if holdings {
                state
                    .models
                    .own_shard_announce
                    .load_full()
                    .map(|a| SwarmMessage::ShardAnnounce((*a).clone()))
            } else {
                state
                    .local_capability
                    .load_full()
                    .map(|c| SwarmMessage::NodeCapabilityUpdate((*c).clone()))
            };
            if let Some(message) = message {
                let _ = cmd_tx
                    .send(NetworkCommand::SendDirectMessage {
                        target_peer_bytes: peer.to_bytes(),
                        message,
                        delivery_request_id: None,
                    })
                    .await;
            }
        });
    }

    /// How long to wait for a peer's ACK before treating the send as dropped.
    ///
    /// `RR_ACK_TIMEOUT_SECS` is the floor, so nothing changes on a LAN. Beyond
    /// that it scales with the round trip we have actually measured to this
    /// peer, because the ACK IS a round trip: a fixed 10s deadline gives a peer
    /// 6 seconds away almost no margin, and declared one such peer dead on a
    /// request it was answering correctly. Capped so an implausible latency
    /// reading cannot switch the sweep off.
    pub(super) fn ack_deadline_secs(&self, peer_id: &libp2p::PeerId) -> u64 {
        let rtt_ms = crate::network::transport::peer_id_to_node_id(peer_id)
            .and_then(|nid| {
                self.shared_state
                    .peer_registry
                    .get(&nid)
                    .and_then(|p| p.latency_ms)
            })
            .unwrap_or(0);
        ack_deadline_from_rtt(rtt_ms)
    }
}

/// Per-peer estimator for how long that peer takes to acknowledge a forward.
///
/// **RFC 6298's retransmission-timer algorithm**, which is the standard answer to
/// "how long before I declare this lost". The part that matters here is that it
/// tracks VARIANCE as well as the mean: `RTO = SRTT + K*RTTVAR`, K=4,
/// alpha=1/8, beta=1/4. A peer whose acknowledgements are usually fast but
/// occasionally slow gets a deadline that reflects the spread, not the average.
///
/// **Why the RTT-only rule it replaces was wrong.** `ack_deadline_from_rtt`
/// scales a ping RTT, and a ping says nothing about queueing delay on a loaded
/// node — the ACK is emitted by the network event loop, so it is late exactly
/// when that loop is busy. Measured on the live swarm 2026-08-25: a peer at
/// ~500 ms RTT (so, the 10 s floor) spent about an hour failing every distributed
/// request with "no receipt acknowledgement within 10s" while it was busy, and
/// served the same request in 6.1 s once it settled. Its ACKs were arriving —
/// late, not missing (gotcha #386).
///
/// Samples are the observed send→ACK latency, so a peer that is slow to
/// acknowledge widens its own deadline; when it recovers, the estimate decays
/// back. `RR_ACK_TIMEOUT_SECS` remains the floor and `RR_ACK_TIMEOUT_MAX_SECS`
/// the ceiling, so this can only move the deadline within the range the fixed
/// rule already allowed.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AckRttEstimator {
    srtt_ms: f64,
    rttvar_ms: f64,
    samples: u32,
}

impl AckRttEstimator {
    /// Fold in one observed send→ACK latency. RFC 6298 §2, rules (2.2) and (2.3).
    pub(super) fn observe(&mut self, sample_ms: f64) {
        let r = sample_ms.max(0.0);
        if self.samples == 0 {
            self.srtt_ms = r;
            self.rttvar_ms = r / 2.0;
        } else {
            // RTTVAR is updated FIRST, using the pre-update SRTT — reversing
            // these makes the variance term collapse toward zero and the
            // deadline too tight, which is the failure this exists to stop.
            self.rttvar_ms = 0.75 * self.rttvar_ms + 0.25 * (self.srtt_ms - r).abs();
            self.srtt_ms = 0.875 * self.srtt_ms + 0.125 * r;
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// This peer missed its deadline — widen it, RFC 6298 §5.5.
    ///
    /// **Without this the estimator cannot learn.** It only ever sees the
    /// latency of acknowledgements that ARRIVE, and a forward abandoned at the
    /// deadline is one whose acknowledgement we stopped waiting for — so a peer
    /// that consistently takes longer than the current deadline can never
    /// produce a sample that would widen it. That is exactly the case measured
    /// on 2026-08-25: acknowledgements landing at ~11.6 s against a 10 s
    /// deadline, forever (gotcha #386).
    ///
    /// TCP has the same problem and the same answer: on timeout, back the timer
    /// off rather than waiting for a measurement that by definition cannot come.
    /// (RFC 6298 also discards RTT samples from retransmitted segments — Karn's
    /// algorithm — for the related reason that they cannot be attributed.)
    /// Doubling is bounded by the same ceiling as everything else here, so a
    /// peer that never answers costs at most `RR_ACK_TIMEOUT_MAX_SECS`.
    pub(super) fn observe_timeout(&mut self) {
        let current = self.deadline_secs().unwrap_or(super::RR_ACK_TIMEOUT_SECS) as f64 * 1000.0;
        // Push the ESTIMATE out, not the variance: the next deadline should be
        // about twice this one, and driving it through `srtt` keeps a later
        // real measurement able to pull it back down again.
        self.srtt_ms = (current * 2.0).min(super::RR_ACK_TIMEOUT_MAX_SECS as f64 * 1000.0);
        self.rttvar_ms = 0.0;
        self.samples = self.samples.max(1);
    }

    /// The smoothed round trip itself, in ms, or `None` before any sample.
    /// What routing reads (`PeerInfo::ack_srtt_ms`).
    pub(super) fn srtt_ms(&self) -> Option<f64> {
        (self.samples > 0).then_some(self.srtt_ms)
    }

    /// The deadline this peer has earned, in whole seconds, or `None` while no
    /// sample has been seen (the caller falls back to the RTT-based estimate).
    pub(super) fn deadline_secs(&self) -> Option<u64> {
        if self.samples == 0 {
            return None;
        }
        let rto_ms = self.srtt_ms + 4.0 * self.rttvar_ms;
        let secs = (rto_ms / 1000.0).ceil().max(0.0) as u64;
        Some(secs.clamp(super::RR_ACK_TIMEOUT_SECS, super::RR_ACK_TIMEOUT_MAX_SECS))
    }
}

/// Turn a measured round trip into an ACK deadline.
///
/// Split out from the lookup so it can be tested without a swarm. An unknown
/// latency (`0`) yields the floor, which is what a freshly-connected peer gets
/// before its first ping lands — generous is the safe direction, since being
/// wrong means failing a request the peer was answering correctly.
pub(super) fn ack_deadline_from_rtt(rtt_ms: u32) -> u64 {
    let scaled = (rtt_ms.saturating_mul(super::RR_ACK_RTT_HEADROOM) as u64).div_ceil(1000);
    scaled.clamp(super::RR_ACK_TIMEOUT_SECS, super::RR_ACK_TIMEOUT_MAX_SECS)
}

/// Bytes per second a forward is assumed to be delivered at when its PAYLOAD
/// is what takes the time — 1 MiB/s, 8 Mbit/s, slower than nearly any home
/// uplink, so the allowance errs generous.
///
/// The receipt-ACK deadline was a function of round-trip time alone, and an
/// acknowledgement is sent when the WHOLE message has arrived. A 20 MB
/// prompt-pass forward to a peer 625 ms away therefore had the same ten-second
/// floor as a 2 KB decode step — measured live 2026-09-03, the standby for an
/// 8,111-token gemma prefill was abandoned at that deadline with the transfer
/// still in flight, and the request failed. At agent-sized prompts a hop is
/// tens of megabytes (14k tokens × 5120 × f16 ≈ 79 MB on a 14B), so without
/// this term every WAN prefill forward of that size is failed by construction.
pub(super) const ACK_ASSUMED_TRANSFER_BYTES_PER_SEC: u64 = 1 << 20;

/// Forwards larger than this do not feed the acknowledgement-latency
/// estimator. The estimator prices the PEER — how long its event loop takes to
/// acknowledge — and routing reads it (`PeerInfo::ack_srtt_ms`, capped at
/// 10 s). A prompt-pass forward's acknowledgement is dominated by moving the
/// payload, which says nothing about the peer and would price it as slow for
/// every decode step that follows. Decode forwards are a few KB; this is well
/// above them and well below any prompt pass worth the name.
pub(super) const ACK_OBSERVE_MAX_BYTES: usize = 256 * 1024;

/// Below this a forward tells us nothing reliable about the peer's THROUGHPUT,
/// only about its latency — the mirror of [`ACK_OBSERVE_MAX_BYTES`], and
/// deliberately the same number. The RTT estimator takes the small forwards and
/// the goodput estimator takes the large ones, because a sample is either
/// dominated by the round trip or by the payload and cannot measure both.
///
/// Following BBR, a sample below this is *app-limited* rather than discarded:
/// it may RAISE the estimate but never lower it (see [`GoodputEstimator`]).
pub(super) const GOODPUT_SAMPLE_MIN_BYTES: usize = ACK_OBSERVE_MAX_BYTES;

/// How long one half of the goodput max-filter window lasts.
///
/// The reported estimate is the max over the current half-window and the
/// previous one, so an observation influences routing for between
/// `GOODPUT_WINDOW_HALF` and `2 * GOODPUT_WINDOW_HALF`. Matches
/// `peer_speed::RANKING_STALE_AFTER` in spirit and for the same stated reason:
/// a path that was bad ten minutes ago may be fine now, and a figure that never
/// decays is a ratchet.
const GOODPUT_WINDOW_HALF: std::time::Duration = std::time::Duration::from_secs(300);

/// A transfer shorter than this leaves nothing to divide by once the round trip
/// is taken out — the result would be an artefact of clock granularity.
const GOODPUT_MIN_TRANSFER_MS: f64 = 5.0;

/// What throughput this node actually gets to a peer, in bytes per second.
///
/// **This is the instrument the delivery-ratio term (#495) is not.** Loss on a
/// healthy TCP path is absorbed by retransmission, so it shows up as a transfer
/// taking longer rather than as a forward failing: the peer in issue #21 at
/// 60 ms with 3% loss sorted AHEAD of one at 81 ms with none, while being 2.9x
/// slower on a 513 KB round trip. Nothing measured throughput, so nothing could
/// see it. It also subsumes a rate limit, which no small-message probe can
/// detect at all.
///
/// **Shaped after BBR's bottleneck-bandwidth estimator**, which solves the same
/// problem — deriving a path's capacity from the transfers an application
/// happens to make — and whose two central rules are the ones that are easy to
/// get wrong:
///
/// - **A windowed MAX, not an average.** Bandwidth is a ceiling, so the best
///   observation is the least contaminated one; samples come in low for reasons
///   that say nothing about capacity (a busy peer, a queue, our own scheduling).
///   BBR: samples "are often below the typical bottleneck bandwidth available to
///   the flow, due to noise". This is the same argument
///   `mem_bandwidth::remeasure_keeping_the_best` already makes about the local
///   machine, and it is the OPPOSITE of the RFC 6298 smoothing `AckRttEstimator`
///   uses — latency wants an average, capacity wants a maximum.
/// - **App-limited samples may raise the estimate, never lower it.** BBR: "the
///   estimator discards application-limited samples, since by definition they
///   reflect application limits. However, the estimator does use
///   application-limited samples if the measured delivery rate happens to be
///   larger than the current estimate." A small forward that nonetheless shows
///   high throughput is real evidence of capacity — you cannot go faster than
///   the pipe — while a small forward showing low throughput proves nothing.
///   Most of our forwards are 2 KB decode steps, so without this rule the
///   estimate would be a measurement of the decode loop.
///
/// **The round trip is subtracted before dividing.** An acknowledgement is sent
/// when the WHOLE message has arrived (gotcha #446), so the observed time is
/// propagation plus transfer. `vertex_cost` adds a latency term of its own, so
/// leaving the round trip in here would charge it twice — and would understate
/// throughput worst on exactly the distant peers this is meant to rank.
///
/// Local to this node and NEVER gossiped, for the reason `ack_srtt_ms` is not:
/// it describes OUR path to that peer, which is not a fact about the peer.
#[derive(Clone, Debug, Default)]
pub(super) struct GoodputEstimator {
    /// Max filter as two half-windows: the current one and the one before it.
    /// Reporting the max of both gives a sliding window without keeping every
    /// sample — the cheap form of the same idea as Linux's `win_minmax`.
    windows: [Option<f64>; 2],
    window_started: Option<std::time::Instant>,
    samples: u32,
}

impl GoodputEstimator {
    /// Fold in one completed forward.
    ///
    /// `srtt_ms` is this peer's smoothed round trip when known; passing `None`
    /// makes the estimate conservative (the round trip stays in the divisor)
    /// rather than wrong.
    pub(super) fn observe(
        &mut self,
        bytes: usize,
        elapsed: std::time::Duration,
        srtt_ms: Option<f64>,
    ) {
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let transfer_ms = elapsed_ms - srtt_ms.unwrap_or(0.0);
        if transfer_ms < GOODPUT_MIN_TRANSFER_MS || bytes == 0 {
            return;
        }
        let rate = bytes as f64 / (transfer_ms / 1000.0);
        self.rotate_if_due();
        if bytes < GOODPUT_SAMPLE_MIN_BYTES {
            // App-limited. BBR uses such a sample only when it EXCEEDS the
            // current estimate — and with no current estimate there is nothing
            // to exceed, so it is discarded rather than allowed to establish
            // one.
            //
            // That second half is load-bearing and was missing: the max filter
            // stops a small sample lowering anything WITHIN a window, so the
            // rule looks redundant until the window rotates. A long
            // conversation is one prefill and then thousands of decode steps,
            // and two rotations later the large sample has aged out — at which
            // point a 2 KB forward would have established the figure at the
            // speed of the decode loop. A wrongly-low estimate is far worse
            // than none: unknown charges no transfer at all, while a low one
            // charges an enormous one and would route around a healthy peer.
            //
            // Caught by a null control — the first version of this rule was
            // never reached by its own test.
            if !self.estimate().is_some_and(|e| rate > e) {
                return;
            }
        }
        let current = self.windows[0];
        self.windows[0] = Some(current.map_or(rate, |c| c.max(rate)));
        self.samples = self.samples.saturating_add(1);
    }

    fn rotate_if_due(&mut self) {
        match self.window_started {
            None => self.window_started = Some(std::time::Instant::now()),
            Some(started) if started.elapsed() >= GOODPUT_WINDOW_HALF => {
                self.windows[1] = self.windows[0];
                self.windows[0] = None;
                self.window_started = Some(std::time::Instant::now());
            }
            Some(_) => {}
        }
    }

    /// Bytes per second, or `None` when nothing usable has been observed.
    ///
    /// Deliberately does NOT rotate: a reader must not be able to age the
    /// filter, or the estimate would depend on how often routing happened to
    /// ask. Staleness is handled by the writer rotating on the next sample and
    /// by the caller treating `None` as unknown.
    pub(super) fn estimate(&self) -> Option<f64> {
        match (self.windows[0], self.windows[1]) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    /// Advance the max filter by one half-window, as time would.
    ///
    /// The window is five minutes, so without this a test could only reach the
    /// behaviour that DEPENDS on rotation — which is the only behaviour the
    /// app-limited rule actually governs — by waiting. Found by a null control:
    /// the first version of `a_small_forward_cannot_lower_the_estimate` passed
    /// with the rule disabled, because within one window the max filter already
    /// prevents a low sample from lowering anything. The rule earns its place
    /// across rotations, and the test now goes there.
    #[cfg(test)]
    pub(super) fn rotate_for_test(&mut self) {
        self.windows[1] = self.windows[0];
        self.windows[0] = None;
        self.window_started = Some(std::time::Instant::now());
    }

    /// How many samples have moved the filter. Reported beside the estimate for
    /// the reason `peer_delivery_samples` is (#498): an unknown figure and a
    /// healthy one must be distinguishable from outside the process.
    pub(super) fn samples(&self) -> u32 {
        self.samples
    }
}

/// The receipt-ACK deadline for a forward carrying `activation_bytes`: the
/// round-trip-derived `base_secs` plus the time the payload itself takes at
/// [`ACK_ASSUMED_TRANSFER_BYTES_PER_SEC`], never past the request-response
/// protocol's own timeout (at which libp2p reports a failure anyway).
pub(super) fn ack_deadline_with_payload(base_secs: u64, activation_bytes: usize) -> u64 {
    // Whole seconds, rounded DOWN: a payload under a mebibyte — every decode
    // step — adds nothing, and the deadline for those stays what it was.
    let transfer = activation_bytes as u64 / ACK_ASSUMED_TRANSFER_BYTES_PER_SEC;
    base_secs
        .saturating_add(transfer)
        .min(super::MAX_TENSOR_FORWARD_SECS)
}

/// The encrypt task's work, off the event loop: seal and encode `forward` for
/// `peer_id`, and say what the loop does next — `SendEncodedTensor` with the
/// wire-ready payload, or `FailEncodedTensor` when it cannot be sealed (no
/// session with the peer yet, most often). Never a plain payload: a forward
/// that cannot be sealed fails (#285). The failure goes back to the loop
/// rather than to `fail_pending_forward` here, because only the loop's
/// `fail_tensor_forward` also tells a chained hop's coordinator — a hop has no
/// waiter of its own, and the coordinator waited out its whole deadline.
pub(super) fn sealed_or_failed(
    forward: &crate::types::LayerForward,
    peer_id: &libp2p::PeerId,
    target_peer_bytes: Vec<u8>,
    shared_state: &crate::daemon::SharedState,
) -> NetworkCommand {
    let request_id = forward.request_id;
    let activation_bytes = forward.activations.len();
    let step = forward.step();
    match crate::network::pipeline_stream::encode_forward_for_wire(forward, peer_id, shared_state) {
        Ok(payload) => NetworkCommand::SendEncodedTensor {
            target_peer_bytes,
            payload,
            request_id,
            step,
            activation_bytes,
        },
        Err(e) => {
            // SEC: never fall back to plaintext — fail the forward instead.
            tracing::warn!(
                error = %e,
                %request_id,
                %peer_id,
                activation_len = activation_bytes,
                "DIAG: tensor encrypt+encode failed — failing the forward"
            );
            NetworkCommand::FailEncodedTensor {
                target_peer_bytes,
                request_id,
                step,
                reason: format!("Encryption failed: {e}"),
            }
        }
    }
}

/// Resolve the `pending_layer_results` waiter for `request_id` with a
/// `LayerResult::error(reason)`. Used from within `tokio::spawn` closures that
/// don't have `&mut self` access (where the
/// `NetworkManager::fail_tensor_forward` method can't be called).
///
/// `target_peer` is the peer whose forward failed. The waiter is resolved only
/// if it is still expecting that peer — a request that has since failed over is
/// waiting on a standby, and must not be failed by the abandoned forward.
/// Silently returns when nothing matches. The failure answers the forward's
/// `step`, or a streamed wait never finds it.
pub(crate) fn fail_pending_forward(
    shared_state: &std::sync::Arc<crate::daemon::SharedState>,
    request_id: uuid::Uuid,
    target_peer: &libp2p::PeerId,
    reason: impl Into<String>,
    step: crate::types::ResultStep,
) {
    let result = crate::types::LayerResult::error(request_id, reason.into()).answering_step(step);
    let sender = crate::network::transport::peer_id_to_node_id(target_peer);
    shared_state.resolve_pending_layer_result(sender.as_ref(), result);
}

#[cfg(test)]
mod ack_deadline_tests {
    use super::ack_deadline_from_rtt;
    use crate::network::manager::{RR_ACK_TIMEOUT_MAX_SECS, RR_ACK_TIMEOUT_SECS};

    /// A LAN peer must be unaffected — the fast-fail this deadline drives is
    /// worth having, and nothing about it was wrong at 1ms.
    #[test]
    fn a_nearby_peer_keeps_the_floor() {
        assert_eq!(ack_deadline_from_rtt(1), RR_ACK_TIMEOUT_SECS);
        assert_eq!(ack_deadline_from_rtt(12), RR_ACK_TIMEOUT_SECS);
        assert_eq!(ack_deadline_from_rtt(600), RR_ACK_TIMEOUT_SECS);
    }

    /// The case that produced a false "peer never acknowledged": a peer ~6s
    /// away had under twice its round trip to answer in, against a deadline
    /// chosen when ACKs were sub-millisecond.
    #[test]
    fn a_distant_peer_gets_room_for_its_round_trip() {
        let d = ack_deadline_from_rtt(6278);
        assert!(
            d > RR_ACK_TIMEOUT_SECS,
            "a 6.3s round trip must not be judged against a 10s deadline"
        );
        assert!(d >= 18, "expected roughly 3x the round trip, got {d}");
    }

    /// An implausible reading must not switch the sweep off — the sweep is what
    /// turns a silent drop into a fast failure instead of a two-minute hang.
    #[test]
    fn an_absurd_latency_is_capped() {
        assert_eq!(ack_deadline_from_rtt(u32::MAX), RR_ACK_TIMEOUT_MAX_SECS);
        assert_eq!(ack_deadline_from_rtt(600_000), RR_ACK_TIMEOUT_MAX_SECS);
    }

    /// Never measured yet — take the floor rather than zero, which would fail
    /// every send to a peer we have not pinged.
    #[test]
    fn an_unknown_latency_takes_the_floor() {
        assert_eq!(ack_deadline_from_rtt(0), RR_ACK_TIMEOUT_SECS);
    }
}

#[cfg(test)]
mod ack_estimator_tests {
    use super::AckRttEstimator;

    /// A peer whose acknowledgements are consistently fast keeps the floor —
    /// the estimator must never make a healthy peer's deadline tighter than the
    /// fixed rule already allowed.
    #[test]
    fn a_fast_peer_keeps_the_floor() {
        let mut e = AckRttEstimator::default();
        for _ in 0..20 {
            e.observe(40.0);
        }
        assert_eq!(e.deadline_secs(), Some(super::super::RR_ACK_TIMEOUT_SECS));
    }

    /// The case this exists for. A peer that is usually quick but sometimes
    /// takes many seconds — a loaded event loop — must earn a deadline past the
    /// 10s floor, or every forward to it fails while it is busy even though its
    /// acknowledgements are arriving.
    #[test]
    fn a_peer_with_slow_spells_earns_a_longer_deadline() {
        let mut e = AckRttEstimator::default();
        for _ in 0..10 {
            e.observe(300.0);
        }
        let calm = e.deadline_secs().unwrap();
        for _ in 0..6 {
            e.observe(12_000.0);
        }
        let busy = e.deadline_secs().unwrap();
        assert_eq!(calm, super::super::RR_ACK_TIMEOUT_SECS);
        assert!(
            busy > calm,
            "a peer that acknowledges late must widen its own deadline; \
             got {busy}s, still at the {calm}s floor"
        );
    }

    /// Variance is what makes it widen, not the mean alone — that is the whole
    /// reason RFC 6298 carries RTTVAR, and the reason the ping-RTT rule this
    /// replaces could not see a loaded peer.
    #[test]
    fn spread_widens_the_deadline_even_at_the_same_average() {
        let mut steady = AckRttEstimator::default();
        let mut jittery = AckRttEstimator::default();
        for _ in 0..12 {
            steady.observe(6_000.0);
            jittery.observe(1_000.0);
            jittery.observe(11_000.0);
        }
        assert!(
            jittery.deadline_secs() > steady.deadline_secs(),
            "same rough average, wider spread — the jittery peer needs more room \
             (steady={:?} jittery={:?})",
            steady.deadline_secs(),
            jittery.deadline_secs()
        );
    }

    /// It can only move within the range the fixed rule already allowed, so a
    /// pathological peer cannot hold a forward open indefinitely.
    #[test]
    fn it_stays_within_the_existing_bounds() {
        let mut e = AckRttEstimator::default();
        for _ in 0..30 {
            e.observe(10_000_000.0);
        }
        assert_eq!(
            e.deadline_secs(),
            Some(super::super::RR_ACK_TIMEOUT_MAX_SECS)
        );
        assert_eq!(AckRttEstimator::default().deadline_secs(), None);
    }
}

#[cfg(test)]
mod ack_backoff_tests {
    use super::AckRttEstimator;

    /// The estimator must be able to learn from a peer it keeps abandoning.
    ///
    /// It only ever observes acknowledgements that arrive, so a peer whose
    /// acknowledgements land just past the deadline produces no sample that
    /// would widen it — the deadline that is cutting it off is the same one
    /// preventing the measurement. Backing off on a miss is the way out
    /// (RFC 6298 §5.5), and without it the whole adaptive scheme is inert
    /// exactly where it was needed.
    #[test]
    fn a_missed_deadline_widens_the_next_one() {
        let mut e = AckRttEstimator::default();
        for _ in 0..10 {
            e.observe(300.0);
        }
        let before = e.deadline_secs().unwrap();
        assert_eq!(before, super::super::RR_ACK_TIMEOUT_SECS);

        e.observe_timeout();
        let after = e.deadline_secs().unwrap();
        assert!(
            after > before,
            "a peer that missed its deadline must get a longer one, or it can \
             never demonstrate that it needed one ({before}s -> {after}s)"
        );
    }

    /// Backing off is bounded, and a peer that recovers is forgiven — otherwise
    /// one bad spell would hold a peer at the ceiling for the process's life.
    #[test]
    fn backoff_is_bounded_and_reversible() {
        let mut e = AckRttEstimator::default();
        for _ in 0..12 {
            e.observe_timeout();
        }
        assert_eq!(
            e.deadline_secs(),
            Some(super::super::RR_ACK_TIMEOUT_MAX_SECS),
            "repeated misses must not exceed the existing ceiling"
        );

        for _ in 0..60 {
            e.observe(200.0);
        }
        assert_eq!(
            e.deadline_secs(),
            Some(super::super::RR_ACK_TIMEOUT_SECS),
            "a peer that is answering promptly again must return to the floor"
        );
    }
}

#[cfg(test)]
mod payload_deadline_tests {
    use super::*;

    /// A decode step adds nothing to the deadline; a prompt pass adds the time
    /// its bytes take at the assumed slow uplink — the 20 MB gemma prefill that
    /// was abandoned at the 10 s floor gets 30 s.
    #[test]
    fn a_large_forward_earns_the_time_its_bytes_take() {
        let floor = super::super::RR_ACK_TIMEOUT_SECS;
        assert_eq!(ack_deadline_with_payload(floor, 0), floor);
        assert_eq!(
            ack_deadline_with_payload(floor, 5_000),
            floor,
            "a decode step"
        );
        assert_eq!(
            ack_deadline_with_payload(floor, 19_855_748),
            floor + 18,
            "the measured 8,111-token gemma prefill"
        );
        // 79 MB — a 14k-token prompt through a 14B — gets well over a minute.
        assert!(ack_deadline_with_payload(floor, 79 << 20) >= floor + 79);
    }

    /// Never past the protocol's own timeout, which fires regardless.
    #[test]
    fn the_payload_allowance_stops_at_the_protocol_timeout() {
        let cap = super::super::MAX_TENSOR_FORWARD_SECS;
        assert_eq!(ack_deadline_with_payload(90, usize::MAX), cap);
        assert_eq!(ack_deadline_with_payload(cap, 1), cap);
    }
}

#[cfg(test)]
mod goodput_tests {
    use super::*;
    use std::time::Duration;

    const BIG: usize = GOODPUT_SAMPLE_MIN_BYTES * 2; // 512 KiB, a real prefill hop
    const SMALL: usize = 2 * 1024; // a decode step

    /// Nothing observed is UNKNOWN, never zero — the standing contract of every
    /// routing input here, and what keeps a mixed swarm routable.
    #[test]
    fn an_unobserved_peer_has_no_estimate() {
        assert_eq!(GoodputEstimator::default().estimate(), None);
        assert_eq!(GoodputEstimator::default().samples(), 0);
    }

    /// 512 KiB in 500 ms of transfer is ~1 MiB/s.
    #[test]
    fn a_large_forward_yields_a_rate() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(500), Some(0.0));
        let r = g.estimate().expect("a large forward is a capacity sample");
        assert!(
            (r - (BIG as f64 * 2.0)).abs() < 1.0,
            "expected ~{} B/s, got {r}",
            BIG * 2
        );
        assert_eq!(g.samples(), 1);
    }

    /// **The round trip is subtracted before dividing.** An acknowledgement is
    /// sent once the whole message has ARRIVED, so the observed time is
    /// propagation plus transfer, and `vertex_cost` charges latency separately
    /// — leaving it in would both double-charge it and understate throughput
    /// worst on exactly the distant peers this exists to rank.
    #[test]
    fn the_round_trip_is_not_counted_as_transfer_time() {
        let near = {
            let mut g = GoodputEstimator::default();
            g.observe(BIG, Duration::from_millis(500), Some(0.0));
            g.estimate().unwrap()
        };
        let far = {
            let mut g = GoodputEstimator::default();
            // Same transfer, 400 ms further away.
            g.observe(BIG, Duration::from_millis(900), Some(400.0));
            g.estimate().unwrap()
        };
        assert!(
            (near - far).abs() < 1.0,
            "two identical transfers must measure the same throughput however \
             far away the peer is: near={near} far={far}"
        );
    }

    /// BBR's rule, and the one that matters most here: **an app-limited sample
    /// may raise the estimate but never lower it.** Most of our forwards are
    /// 2 KB decode steps, so without this the figure would be a measurement of
    /// the decode loop rather than of the path.
    #[test]
    fn a_small_forward_cannot_lower_the_estimate() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(500), Some(0.0));
        let before = g.estimate().unwrap();
        // A decode step: 2 KB in 100 ms reads as ~20 KB/s, far below the truth.
        g.observe(SMALL, Duration::from_millis(100), Some(0.0));
        assert_eq!(
            g.estimate().unwrap(),
            before,
            "a forward too small to fill the pipe measures the application, not \
             the path"
        );

        // **The case the rule actually governs**, which within a single window
        // the max filter would have covered on its own. A long conversation is
        // one prefill and then thousands of decode steps: two rotations later,
        // nothing but small samples remain, and without the rule the estimate
        // would have become a measurement of the decode loop.
        for _ in 0..2 {
            g.rotate_for_test();
            for _ in 0..50 {
                g.observe(SMALL, Duration::from_millis(100), Some(0.0));
            }
        }
        // Either the measurement still stands or it has aged out to unknown.
        // Never the decode-step rate: unknown charges no transfer, a wrongly
        // low figure charges a huge one.
        assert!(
            g.estimate().is_none_or(|e| e >= before),
            "a hundred decode steps across two windows must not talk the path \
             down: {:?} vs {before}",
            g.estimate()
        );
    }

    /// ...and the other half of the same rule, which is why app-limited samples
    /// are not simply discarded: you cannot transfer faster than the pipe
    /// allows, so a small forward showing HIGH throughput is real evidence.
    #[test]
    fn a_small_forward_may_still_raise_the_estimate() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(5000), Some(0.0)); // ~100 KB/s
        let before = g.estimate().unwrap();
        g.observe(SMALL * 64, Duration::from_millis(10), Some(0.0)); // ~12.8 MB/s
        assert!(
            g.estimate().unwrap() > before,
            "capacity is a ceiling: a sample above the current estimate is \
             evidence whatever its size"
        );
    }

    /// **A max, not an average.** Samples come in low for reasons that say
    /// nothing about capacity — a busy peer, a queue, our own scheduling — so
    /// the best observation is the least contaminated one. This is the same
    /// argument `mem_bandwidth::remeasure_keeping_the_best` makes locally, and
    /// the opposite of the RFC 6298 smoothing `AckRttEstimator` uses: latency
    /// wants an average, capacity wants a maximum.
    #[test]
    fn the_filter_keeps_the_best_observation_not_the_mean() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(500), Some(0.0)); // fast
        let fast = g.estimate().unwrap();
        for _ in 0..10 {
            g.observe(BIG, Duration::from_millis(5000), Some(0.0)); // slow
        }
        assert_eq!(
            g.estimate().unwrap(),
            fast,
            "ten contended samples must not talk down one clean one"
        );
    }

    /// A transfer with nothing left to divide by once the round trip is out is
    /// an artefact of clock granularity, not a measurement.
    #[test]
    fn a_transfer_shorter_than_its_round_trip_is_not_a_sample() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(100), Some(99.0));
        assert_eq!(g.estimate(), None);
        assert_eq!(g.samples(), 0);
    }

    /// Reading must not age the filter, or the estimate would depend on how
    /// often routing happened to ask.
    #[test]
    fn reading_the_estimate_does_not_rotate_the_window() {
        let mut g = GoodputEstimator::default();
        g.observe(BIG, Duration::from_millis(500), Some(0.0));
        let a = g.estimate();
        for _ in 0..5 {
            assert_eq!(g.estimate(), a);
        }
    }
}

#[cfg(test)]
mod seal_tests {
    use super::sealed_or_failed;
    use crate::types::NetworkCommand;
    use std::sync::Arc;

    fn forward() -> crate::types::LayerForward {
        crate::types::LayerForward {
            request_id: uuid::Uuid::new_v4(),
            sequence_num: 1,
            index_pos: 0,
            activations: vec![9u8; 64],
            format: crate::types::TensorFormat::FP32,
            model_id: crate::types::ModelId("m".into()),
            layer_range: (4, 8),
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
        }
    }

    /// **A forward the encrypt task cannot seal comes back to the loop as a
    /// failure** (#285). The task used to tell only a local waiter, and a
    /// chained hop has none, so its coordinator waited out the whole deadline;
    /// `FailEncodedTensor` reaches `fail_tensor_forward`, which tells it. It is
    /// never a plain payload, and with a session it is the sealed one.
    #[test]
    fn a_forward_that_cannot_be_sealed_comes_back_to_the_loop_as_a_failure() {
        let dir = tempfile::tempdir().unwrap();
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(dir.path()).unwrap(),
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let peer = crate::identity::Identity::generate();
        let peer_id = crate::network::transport::node_id_to_peer_id(peer.node_id()).unwrap();
        let fwd = forward();

        match sealed_or_failed(&fwd, &peer_id, peer_id.to_bytes(), &state) {
            NetworkCommand::FailEncodedTensor {
                target_peer_bytes,
                request_id,
                step,
                reason,
            } => {
                assert_eq!(target_peer_bytes, peer_id.to_bytes());
                assert_eq!(request_id, fwd.request_id);
                assert_eq!(
                    step,
                    fwd.step(),
                    "the failure answers the forward that failed"
                );
                assert!(reason.starts_with("Encryption failed"), "{reason}");
            }
            other => panic!("no session, yet the task asked the loop for {other:?}"),
        }

        let peer_sessions =
            crate::crypto::SessionManager::from_ed25519_key(&peer.signing_key_bytes());
        state
            .session_manager
            .establish_session(peer.node_id(), *peer_sessions.local_public_key());
        match sealed_or_failed(&fwd, &peer_id, peer_id.to_bytes(), &state) {
            NetworkCommand::SendEncodedTensor {
                payload,
                request_id,
                step,
                activation_bytes,
                ..
            } => {
                assert_eq!(request_id, fwd.request_id);
                assert_eq!((step, activation_bytes), (fwd.step(), 64));
                assert_ne!(
                    payload,
                    crate::network::protocol::encode_layer_forward(&fwd).unwrap(),
                    "sealed, never plain"
                );
            }
            other => panic!("a session, yet the task asked the loop for {other:?}"),
        }
    }
}
