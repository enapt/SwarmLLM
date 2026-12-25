//! Top-level swarm event dispatch.
//!
//! `handle_swarm_event` is the single match-on-`SwarmEvent` function that all
//! incoming libp2p activity flows through. It branches into the per-protocol
//! handlers in sibling modules — `requests.rs` for request_response,
//! `identify.rs` for Identify, `connections.rs` for ConnectionEstablished and
//! ConnectionClosed, `dht.rs` for DHT provider results — and handles the rest
//! inline: gossipsub Message (signed-seal verify + dispatcher push), gossipsub
//! Subscribed (replay buffered topic publishes), AutoNAT v2 client results
//! (reachable → ExternalAddrConfirmed; unreachable → `try_activate_relay`),
//! AutoNAT v2 server dial-back probes, UPnP mapping events, mDNS
//! Discovered/Expired (LAN peer count + peer_registry sync), Kademlia DHT
//! record verify, ExternalAddrConfirmed (Kademlia → Server mode), plus the
//! various connection-error edges.

use libp2p::gossipsub::{self, IdentTopic};
use libp2p::request_response;
use libp2p::swarm::SwarmEvent;
use libp2p::Multiaddr;

use crate::network::behaviour::SwarmBehaviourEvent;
use crate::network::helpers::{ensure_p2p_suffix, swarm_event_name};
use crate::network::protocol::{self, SwarmRequest, SwarmResponse};
use crate::types::SwarmMessage;

use super::NetworkManager;

/// Ceiling on the acknowledgement latency handed to routing, in ms. The
/// estimator doubles on every miss up to the ACK-deadline maximum, which is
/// the right deadline for a silent peer and the wrong latency for a route: a
/// peer at 90 s would take ~30 good samples to read as reachable again.
/// Ten seconds already loses every comparison against a healthy peer.
const ACK_SRTT_ROUTING_CAP_MS: f64 = 10_000.0;

/// How old a timed gossip message may be when it arrives (NET-M10).
const GOSSIP_MAX_AGE_SECS: u64 = 300;

/// How far AHEAD of this computer's clock a timed gossip message may be
/// stamped (#416). It was 30 s, which a home computer's clock passes between
/// two of its time syncs: a standalone Windows PC sets its clock once a week
/// (`SpecialPollInterval` 604,800 s, Microsoft KB 3205089), and a clock off by
/// 20-50 parts per million drifts 12-30 s in that week. Past it EVERY peer
/// dropped what that computer gossiped — a computer 33 s fast had all 150 of
/// its health pings, parts lists and credit messages dropped here in its hour
/// online (2026-11-06), so the swarm never heard its parts change.
///
/// Health pings and parts lists are each kept per SENDER (a holder's own record,
/// its own health), and nothing reads their stamps past this gate, so a message
/// stamped ahead can win no slot another sender holds (gotcha #73's squat needs
/// one); only an author whose own clock is ahead gains replay life by it — the
/// honest case this lets in. Gotcha #44 still holds: the bound is one-sided and
/// explicit, never `.abs()`. Credit gossip keeps the ledger's own bound
/// ([`crate::credit::ledger::CLOCK_SKEW_TOLERANCE_SECS`], which signed credit
/// messages and pool notices share, gotcha #82): `verify_balance_report` refuses
/// past it anyway, with a warning for each message, so it is dropped here as
/// quietly as before. Credits are dormant; widening that bound is #416's residual.
///
/// Prior art: MIT Kerberos accepts 300 s of skew by default (`clockskew`);
/// Bitcoin Core accepts a block stamped up to 2 h ahead and reads its peers'
/// clock offsets only to WARN its owner (`node/timeoffsets.cpp`, PR #28956
/// removed adjusting the clock by them). The other timed checks — pool notices,
/// nicknames, demand gossip (30 s) and relayed messages (60 s) — each sit on a
/// replay memory or a slot shared between senders and are weighed one by one
/// (`docs/FUTURE_WORK.md` #416). A peer's capability stamp is kept no further
/// ahead than this (`swarm_use::issued_at_as_kept`, #402).
pub(crate) const GOSSIP_AHEAD_SECS: u64 = 300;

/// Is this gossip message's own timestamp outside what is accepted — older than
/// [`GOSSIP_MAX_AGE_SECS`] or further ahead of `now_secs` than its kind allows
/// ([`GOSSIP_AHEAD_SECS`]; credit gossip the ledger's bound)? Kinds that carry
/// no timestamp are never out of time here.
fn gossip_out_of_time(msg: &SwarmMessage, now_secs: u64) -> bool {
    let fresh = |ts: u64, ahead_secs: u64, kind: &'static str| {
        crate::daemon::dispatch::timestamp_fresh_one_sided(
            ts,
            now_secs,
            GOSSIP_MAX_AGE_SECS,
            ahead_secs,
            kind,
        )
    };
    match msg {
        SwarmMessage::HealthPing { timestamp, .. } | SwarmMessage::HealthPong { timestamp, .. } => {
            !fresh(*timestamp, GOSSIP_AHEAD_SECS, "gossip_health")
        }
        SwarmMessage::ShardAnnounce(ann) => !fresh(
            ann.timestamp.timestamp() as u64,
            GOSSIP_AHEAD_SECS,
            "gossip_shard_announce",
        ),
        SwarmMessage::CreditGossip(gossip) => !fresh(
            gossip.timestamp.timestamp() as u64,
            crate::credit::ledger::CLOCK_SKEW_TOLERANCE_SECS.unsigned_abs(),
            "gossip_credit",
        ),
        _ => false,
    }
}

impl NetworkManager {
    pub(super) async fn handle_swarm_event(&mut self, event: SwarmEvent<SwarmBehaviourEvent>) {
        tracing::debug!(event_type = %swarm_event_name(&event), "DIAG: processing swarm event");
        match event {
            // ── GossipSub messages ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Gossipsub(gossipsub::Event::Message {
                propagation_source,
                message,
                ..
            })) => {
                // SEC: All gossip MUST be signed + sealed. No unsigned fallback.
                let decoded = self
                    .shared_state
                    .gossip_sealer
                    .open_signed(&message.data)
                    .map_err(|e| {
                        // Rate-limited per peer, and careful about blame. The
                        // overwhelmingly likely cause is a neighbour running a
                        // PRIVATE network — before topic scoping those nodes
                        // published onto the public topics, and one such
                        // neighbour produced 97 warnings in 40 minutes here
                        // (2026-08-09). Calling that "unsigned/invalid" reads as
                        // an attack and sends the reader hunting; it is a
                        // configuration difference, and a node too old to scope
                        // its topics will keep doing it.
                        let peer = message.source.or(Some(propagation_source));
                        let decision = match peer {
                            Some(p) => {
                                self.observe_repeated_peer_failure(p, "gossip_undecryptable")
                            }
                            None => super::PeerFailureLog::Emit { suppressed: 0 },
                        };
                        if let super::PeerFailureLog::Emit { suppressed } = decision {
                            tracing::warn!(
                                source = ?message.source,
                                error = %e,
                                suppressed_since_last = suppressed,
                                "Gossip from a peer we cannot decrypt — most likely a node on a \
                                 different private network (network.gossip_network_id); ignoring"
                            );
                        }
                        e
                    })
                    .and_then(|(sender_pub, plaintext)| {
                        let msg = protocol::decode_message(&plaintext)?;
                        Ok((crate::types::NodeId(sender_pub), msg))
                    });

                match decoded {
                    Ok((sender_node_id, msg)) => {
                        // The stall line names the kind (#314).
                        self.arm_detail.message = Some(msg.kind_name());
                        // What this topic is actually made OF. Recorded here
                        // because this is the one place an inbound gossip
                        // message exists both as bytes and as a variant —
                        // GossipSub's own counters stop at the topic, and
                        // `swarm/models` carries six variants whose fixes are
                        // different pieces of work (`docs/FUTURE_WORK.md` #91).
                        // `message.data` is the sealed frame as it arrived, so
                        // it is comparable with the per-topic byte counters.
                        self.shared_state
                            .metrics
                            .gossip_by_kind
                            .note_recv(msg.kind_name(), message.data.len());
                        let too_old =
                            gossip_out_of_time(&msg, chrono::Utc::now().timestamp() as u64);
                        if too_old {
                            tracing::debug!(
                                source = %propagation_source,
                                sender = %sender_node_id,
                                "Dropping gossip stamped more than 5 min from this computer's clock"
                            );
                        } else {
                            tracing::debug!(
                                source = %propagation_source,
                                sender = %sender_node_id,
                                "Received signed GossipSub message"
                            );
                            let authed = crate::types::AuthenticatedMessage {
                                sender: Some(sender_node_id),
                                message: msg,
                                transport: crate::types::MessageTransport::Gossip,
                            };
                            if let Err(e) = self.outbound_tx.try_send(authed) {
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
                                        "Dispatcher backpressured, dropping gossipsub message"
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
                    }
                    Err(e) => {
                        tracing::debug!(error = %e, "Failed to decode/verify gossipsub message");
                    }
                }
            }

            // ── JSON request/response (control messages, shard transfers) ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RequestResponse(
                request_response::Event::Message { peer, message, .. },
            )) => match message {
                request_response::Message::Request {
                    request, channel, ..
                } => {
                    let kind = match &request {
                        SwarmRequest::Message(_) => "message",
                        SwarmRequest::ShardTransfer(_) => "shard",
                        SwarmRequest::TensorPayload(_) => "tensor",
                        SwarmRequest::PrefixKvFetch(_) => "prefix_kv_fetch",
                        SwarmRequest::ModelHeaderFetch(_) => "model_header_fetch",
                        SwarmRequest::RelayedTensor(_) => "relayed_tensor",
                    };
                    // debug, not info: this fires for EVERY request_response
                    // message, and during inference every streamed token is
                    // one. At info an idle node spent three quarters of its
                    // log on these three lines, and a 500-token reply added
                    // ~1500 more. Failures below stay at info/warn — those are
                    // what an operator needs without asking.
                    tracing::debug!(%peer, kind, "Received request");
                    self.handle_request(peer, request, channel).await;
                }
                request_response::Message::Response {
                    request_id,
                    response,
                } => {
                    let kind = match &response {
                        SwarmResponse::Message(_) => "message",
                        SwarmResponse::ShardData(_) => "shard",
                        SwarmResponse::Ack => "ack",
                        SwarmResponse::Dropped => "dropped",
                        SwarmResponse::TensorPayload(_) => "tensor",
                        SwarmResponse::PrefixKvData(_) => "prefix_kv_data",
                        SwarmResponse::ModelHeaderData(_) => "model_header_data",
                    };
                    let was_tensor = self.pending_tensor_outbound.contains_key(&request_id);
                    tracing::debug!(
                        %peer,
                        kind,
                        ?request_id,
                        was_tensor_forward = was_tensor,
                        pending_tensor_out = self.pending_tensor_outbound.len(),
                        "DIAG: received response"
                    );
                    // The peer answered, so it is not the silent-but-connected case
                    // the failure counter exists for. Reset before anything else so
                    // a peer that answers even one request never accumulates.
                    self.rr_failures.remove(&peer);
                    // Clean up tensor outbound tracking (response received = not a failure)
                    if let Some(super::OutboundForward {
                        request_id: forward_of,
                        sent_at,
                        activation_bytes,
                        step,
                        ..
                    }) = self.pending_tensor_outbound.remove(&request_id)
                    {
                        // Kept until the forward's result comes, so its time can
                        // be cut at this receipt (`receipts`): any size — a
                        // large forward's ACK carries its transfer, and says so.
                        self.forward_receipts.note_ack(
                            forward_of,
                            step,
                            sent_at,
                            sent_at.elapsed(),
                            peer,
                            activation_bytes,
                        );
                        // How long this peer actually took to acknowledge. Feeds
                        // the per-peer deadline, so a peer whose loop is busy
                        // widens its own window instead of being declared dead
                        // on a ping-derived guess (gotcha #386).
                        //
                        // Only for a forward small enough that the time was the
                        // peer's, not the payload's: a prompt pass of tens of
                        // megabytes acknowledges when it has ARRIVED, and that
                        // sample would price the peer as slow for every decode
                        // step after it (`tensors::ACK_OBSERVE_MAX_BYTES`).
                        let elapsed = sent_at.elapsed();
                        if activation_bytes <= super::tensors::ACK_OBSERVE_MAX_BYTES {
                            let est = self.ack_rtt.entry(peer).or_default();
                            est.observe(elapsed.as_secs_f64() * 1000.0);
                            // Hand the smoothed figure to routing. The health ping
                            // it otherwise reads cannot see queueing on a busy peer;
                            // this was measured on the forward that just completed.
                            // Bounded so a timed-out estimator (which doubles on a
                            // miss) reads as "slow", not as a number that never
                            // decays back.
                            let srtt = est
                                .srtt_ms()
                                .map(|ms| ms.min(ACK_SRTT_ROUTING_CAP_MS) as u32);
                            if let Some(node_id) = self.peer_to_node.get(&peer).map(|r| r.clone()) {
                                if let Some(mut info) =
                                    self.shared_state.peer_registry.get_mut(&node_id)
                                {
                                    info.ack_srtt_ms = srtt;
                                }
                                // Same sample, second consumer: the network
                                // coordinate. It wants the RAW round trip, not
                                // the smoothed-and-capped routing figure —
                                // `srtt` doubles on a miss and is clamped at
                                // `ACK_SRTT_ROUTING_CAP_MS`, both of which
                                // would teach the coordinate a distance
                                // nothing travelled. Vivaldi does its own
                                // smoothing through the error weight.
                                // An acknowledgement carries no coordinate: the
                                // peer's published one is the reference.
                                self.shared_state.observe_network_coord(
                                    &node_id,
                                    elapsed.as_secs_f64() as f32 * 1000.0,
                                    None,
                                );
                            }
                        }
                        // Throughput, from the same completed forward. This one
                        // takes EVERY forward: the large ones are the real
                        // capacity samples, and a small one is app-limited —
                        // able to raise the estimate but never to lower it, per
                        // BBR. The round trip we just measured is subtracted
                        // before dividing, because an acknowledgement is sent
                        // once the whole message has ARRIVED and `vertex_cost`
                        // charges latency separately.
                        {
                            let srtt_ms = self.ack_rtt.get(&peer).and_then(|e| e.srtt_ms());
                            let gp = self.peer_goodput.entry(peer).or_default();
                            gp.observe(activation_bytes, elapsed, srtt_ms);
                            let (estimate, samples) = (gp.estimate(), gp.samples());
                            if let Some(node_id) = self.peer_to_node.get(&peer).map(|r| r.clone()) {
                                if let Some(mut info) =
                                    self.shared_state.peer_registry.get_mut(&node_id)
                                {
                                    info.goodput_bytes_per_sec = estimate.map(|r| r as u64);
                                    info.goodput_samples = samples;
                                }
                            }
                        }
                        // A hop's record of this forward stays: the next hop
                        // refuses one whose seal did not open AFTER it
                        // acknowledged it, and to this node (`hop_forwards`).
                    }
                    self.pending_tensor_result_outbound.remove(&request_id);
                    // A Response proves the peer received the request — the send was
                    // NOT silently dropped, so the RR_ACK_TIMEOUT (10s) sweep must no
                    // longer apply. Without this, a remote-generate whose first token
                    // legitimately takes longer than 10s (a cold model load, a slow
                    // CPU peer, a large prompt) has its streaming channel closed at
                    // 10s and is reported as "peer never acknowledged" — even though
                    // the peer DID acknowledge and is working. From here the proper
                    // FIRST_TOKEN_TIMEOUT (120s) governs. streaming_token_txs is left
                    // intact so tokens keep flowing.
                    let mut pending = self.pending_rr_observability.remove(&request_id);
                    self.bulk_send_settled(&request_id);
                    // A relayed envelope this node carried on: the computer
                    // that handed it here hears the target's acknowledgement
                    // now, and nothing else — dropped unanswered, its send
                    // fails at once (#610).
                    if let Some((_, upstream)) =
                        pending.as_mut().and_then(|p| p.answer_upstream.take())
                    {
                        if let Some(answer) = super::PendingRrSend::answer_for_upstream(&response) {
                            let _ = self
                                .swarm
                                .behaviour_mut()
                                .request_response
                                .send_response(upstream, answer);
                        }
                    }
                    // The peer took the message off the wire and could not
                    // keep it. For a fast-path token that is a hole in the
                    // requester's reply; fill it from what was retained.
                    if matches!(response, SwarmResponse::Dropped) {
                        if let Some((rid, tid)) = pending.as_ref().and_then(|p| p.stream_token) {
                            self.resend_dropped_stream_token(
                                peer,
                                rid,
                                tid,
                                "the requester's dispatcher dropped it",
                            );
                        }
                    }
                    self.handle_response(peer, request_id, response).await;
                }
            },

            // ── Request/response failures ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RequestResponse(
                request_response::Event::OutboundFailure {
                    peer,
                    request_id,
                    error,
                    ..
                },
            )) => {
                // Throttled on the same rule as the `rr-message` line below.
                //
                // Suppressing only that one was a half-fix: both lines describe
                // the SAME failure, and measured over a 6.2h soak the throttled
                // site fell to 33 while this one stayed at 209 — so the log was
                // still dominated by one bad link. Keyed separately so the two
                // sites do not consume each other's window.
                //
                // The key is per-peer rather than per-message-type because the
                // label is not known this early; the emitted count keeps the
                // real rate visible, which is the property that matters.
                let diag_decision =
                    self.observe_repeated_peer_failure(peer, "\u{0}outbound-failure-diag");
                if let crate::network::manager::PeerFailureLog::Emit { suppressed } = diag_decision
                {
                    tracing::warn!(
                    %peer,
                    ?request_id,
                    %error,
                    is_connected = self.swarm.is_connected(&peer),
                    pending_tensor_out = self.pending_tensor_outbound.len(),
                        suppressed_since_last = suppressed,
                        "DIAG: OutboundFailure"
                    );
                }
                self.note_rr_failure(peer, &error);
                // Check if this was a pending tensor forward — notify the pipeline
                if let Some(super::OutboundForward {
                    request_id: inference_uuid,
                    sent_at,
                    step,
                    ..
                }) = self.pending_tensor_outbound.remove(&request_id)
                {
                    let age_ms = sent_at.elapsed().as_millis();
                    if self.tensor_forward_is_superseded(inference_uuid, step, sent_at) {
                        // The pipeline has already re-sent this request; this
                        // failure is the abandoned attempt's and the waiter
                        // belongs to the new one. Reporting it would fail the
                        // retry 1 ms after it was sent (see the helper's doc).
                        tracing::warn!(
                            %peer,
                            inference_request_id = %inference_uuid,
                            %error,
                            age_ms,
                            "Tensor forward OutboundFailure for a SUPERSEDED forward — a newer one is pending, not notifying the pipeline"
                        );
                    } else {
                        tracing::error!(
                            %peer,
                            inference_request_id = %inference_uuid,
                            %error,
                            age_ms,
                            "Tensor forward OutboundFailure — notifying pipeline"
                        );
                        // Send an error LayerResult so the pipeline can failover immediately
                        self.fail_tensor_forward(
                            inference_uuid,
                            &peer,
                            format!("OutboundFailure: {error}"),
                            step,
                        );
                    }
                }
                // Log result-send fallback failures with UUID context.
                // We can't notify the upstream requester from here — their pipeline
                // has its own timeout via their pending_tensor_outbound watchdog.
                if let Some(in_flight) = self.pending_tensor_result_outbound.remove(&request_id) {
                    match in_flight.resend {
                        // The coordinator can tell this from a stale copy:
                        // send it once more rather than let it wait out its
                        // segment deadline (#113).
                        Some(payload) => self.resend_lost_result(
                            peer,
                            in_flight.request_id,
                            payload,
                            "OutboundFailure",
                        ),
                        // An older coordinator (or this was already the
                        // resend): its own deadline handles the failure.
                        // warn! is enough; error! would page on every retry.
                        None => tracing::warn!(
                            %peer,
                            inference_request_id = %in_flight.request_id,
                            %error,
                            "Tensor result fallback OutboundFailure — upstream will timeout"
                        ),
                    }
                }
                self.bulk_send_settled(&request_id);
                if let Some(pending) = self.pending_rr_observability.remove(&request_id) {
                    let label = pending.label;
                    let delivery_uuid = pending.delivery;
                    // A lost catch-up goes again, once (`resend_lost_catch_up`).
                    self.resend_lost_catch_up(peer, &label);
                    // A content token of a reply this node is serving never
                    // reached the wire. The requester cannot know; re-send it
                    // once from the retained reply (gotcha #438).
                    if let Some((rid, tid)) = pending.stream_token {
                        self.resend_dropped_stream_token(peer, rid, tid, "OutboundFailure");
                    }
                    // A caller blocked on this failure needs to hear about it
                    // every time; a fire-and-forget notification failing the
                    // same way every 30s does not. Suppression is keyed on
                    // (peer, label) so one broken link cannot hide a second,
                    // different failure.
                    let decision = if delivery_uuid.is_some() {
                        crate::network::manager::PeerFailureLog::Emit { suppressed: 0 }
                    } else {
                        self.observe_repeated_peer_failure(peer, &label)
                    };
                    if let crate::network::manager::PeerFailureLog::Emit { suppressed } = decision {
                        tracing::warn!(
                            %peer,
                            label,
                            %error,
                            suppressed_since_last = suppressed,
                            "rr-message OutboundFailure — upstream will handle via its own timeout"
                        );
                    }
                    // A layer forward the relay never took: its wait hears of it
                    // now, as a direct send's does, and sends it again (#761).
                    if let Some((uuid, target, step)) = pending.relayed_forward {
                        self.fail_tensor_forward(
                            uuid,
                            &target,
                            format!("{}: {error}", crate::inference::pipeline::LOST_TO_ITS_RELAY),
                            step,
                        );
                    }
                    // Close the streaming caller's channel immediately so it
                    // sees the failure now, not after FIRST_TOKEN_TIMEOUT —
                    // unless it was a relayed hand-off another relay can still
                    // carry (#610): the relay that left it unanswered forwarded
                    // nothing, so a second copy cannot run twice.
                    if let Some((uuid, _deadline)) = delivery_uuid {
                        let sent_again = pending
                            .relayed_hand_off
                            .is_some_and(|hand_off| self.relay_hand_off_again(*hand_off, uuid));
                        if !sent_again {
                            self.shared_state.streaming_token_txs.remove(&uuid);
                        }
                    }
                }
                // #589: and a header ask.
                self.model_header_failed(&request_id);
                // Item 8 Phase 2: unblock a pending prefix-KV fetch on failure.
                if let Some(uuid) = self.pending_prefix_kv_outbound.remove(&request_id) {
                    if let Some((_, tx)) = self.shared_state.pending_prefix_kv_fetches.remove(&uuid)
                    {
                        let _ = tx.send(None);
                    }
                }
                // Check if this was a pending shard download request
                if let Some((_peer_id, shard_id)) = self.pending_shard_requests.remove(&request_id)
                {
                    let progress = self
                        .shard_download_progress
                        .get(&shard_id)
                        .map_or(0, |t| t.next_offset);
                    // Self-healing path — retry_shard_or_fallback tries up to
                    // MAX_P2P_RETRIES other peers and only then falls back to HF.
                    // The exhausted-all-peers case surfaces its own error-level
                    // event in shard_transfer.rs, so warn! here keeps normal
                    // single-peer hiccups out of the operator triage queue.
                    tracing::warn!(
                        %peer,
                        model = %shard_id.model_id,
                        shard_index = shard_id.index,
                        %error,
                        bytes_downloaded = progress,
                        "DIAG: shard download OutboundFailure — attempting peer failover"
                    );
                    self.retry_shard_or_fallback(shard_id, peer, &format!("{error}"));
                }
            }
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RequestResponse(
                request_response::Event::InboundFailure {
                    peer,
                    request_id,
                    error,
                    ..
                },
            )) => {
                // A failed response here is an ACK that did not go — the
                // result itself travels as its own request. One left
                // unanswered ON PURPOSE (`ResponseOmission`: a relayed envelope
                // this node did not take, or a hand-off its dispatcher could
                // not, #610) is how the sender is told at once, and a sender
                // can make as many as it likes: never one line each.
                let deliberate =
                    matches!(error, request_response::InboundFailure::ResponseOmission);
                let decision = self.observe_repeated_peer_failure(
                    peer,
                    if deliberate {
                        "\u{0}inbound-left-unanswered"
                    } else {
                        "\u{0}inbound-failure"
                    },
                );
                if let crate::network::manager::PeerFailureLog::Emit { suppressed } = decision {
                    if deliberate {
                        tracing::debug!(
                            %peer,
                            suppressed_since_last = suppressed,
                            "a request this node did not take was left unanswered, so its sender hears at once"
                        );
                    } else {
                        tracing::warn!(
                            %peer,
                            ?request_id,
                            %error,
                            suppressed_since_last = suppressed,
                            "DIAG: InboundFailure — response send may have failed, stale cleanup will reclaim"
                        );
                    }
                }
            }
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RequestResponse(
                request_response::Event::ResponseSent {
                    peer, request_id, ..
                },
            )) => {
                tracing::debug!(%peer, ?request_id, "DIAG: ResponseSent event — response written to wire");
            }

            // ── GossipSub peer too slow to take what we are sending it ──
            //
            // A peer whose send queue is full. GossipSub has already counted
            // these messages as SENT — `msg_sent` runs at the top of
            // `send_message`, before the queue can refuse them — and it records
            // the refusal in no metric family at all, so this event is the only
            // way the figure leaves the crate. Without it a node that cannot
            // keep up with relaying reports the traffic it INTENDED, and the
            // gap against the transport counters reads as a broken counter
            // rather than as a node falling behind (reported from the field
            // 2026-09-21: `swarm/models sent = 389 MB` on a node whose
            // `out_bytes` was 179 MB).
            //
            // Logged at `debug` deliberately: gossipsub drains this per peer on
            // every heartbeat that had a failure, so a `warn` here would be the
            // per-message ActivityEvent mistake in another costume. The counter
            // is the durable record.
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Gossipsub(gossipsub::Event::SlowPeer {
                peer_id,
                failed_messages,
            })) => {
                tracing::debug!(
                    %peer_id,
                    publish = failed_messages.publish,
                    forward = failed_messages.forward,
                    timeout = failed_messages.timeout,
                    "DIAG: gossip send queue full — messages counted as sent were dropped"
                );
                self.shared_state
                    .metrics
                    .gossip
                    .note_slow_peer(failed_messages.publish, failed_messages.forward);
            }

            // ── GossipSub peer subscribed — flush matching buffered messages (NET-I4) ──
            //
            // Only the just-subscribed topic is eligible for replay — a
            // Subscribed{peer_id, topic=X} event tells us the mesh now has
            // at least one peer on topic X, but says nothing about topic Y.
            // Before this filter, ANY Subscribed event iterated the whole
            // buffer and called publish() on every entry; publish() would
            // still return Err for topics with no subscribers (gossipsub
            // routes correctly, so this wasn't an info leak), but the
            // entry got re-buffered, wasting a full O(buffer) pass per
            // Subscribed event on a multi-topic mesh.
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Gossipsub(
                gossipsub::Event::Subscribed { peer_id, topic },
            )) => {
                tracing::debug!(%peer_id, %topic, "Peer subscribed to topic");
                let subscribed_topic_str = topic.to_string();
                let has_match = self
                    .buffered_gossip
                    .iter()
                    .any(|(t, _)| t == &subscribed_topic_str);
                if has_match {
                    let mut remaining = Vec::with_capacity(self.buffered_gossip.len());
                    let mut replayed = 0;
                    for (topic_str, data) in std::mem::take(&mut self.buffered_gossip) {
                        if topic_str != subscribed_topic_str {
                            remaining.push((topic_str, data));
                            continue;
                        }
                        let gossip_topic = IdentTopic::new(&topic_str);
                        match self
                            .swarm
                            .behaviour_mut()
                            .gossipsub
                            .publish(gossip_topic, data.clone())
                        {
                            Ok(_) => replayed += 1,
                            Err(_) => remaining.push((topic_str, data)),
                        }
                    }
                    self.buffered_gossip = remaining;
                    if replayed > 0 {
                        tracing::info!(
                            topic = %subscribed_topic_str,
                            count = replayed,
                            "Replayed buffered GossipSub messages for newly-subscribed topic"
                        );
                    }
                }
            }

            // ── Relay server events ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RelayServer(event)) => {
                // The record of own-network reservers follows the server's
                // events, and a circuit it no longer carries ends as it opens
                // (#586, `relay::after_relay_server_event`).
                let relay_for = self.shared_state.relay_for_now();
                let ended = crate::network::relay::after_relay_server_event(
                    &event,
                    relay_for,
                    &self.own_network_reservers,
                    &mut self.reserved_here,
                    |peer| self.swarm.is_connected(peer),
                    std::time::Instant::now(),
                );
                self.publish_relay_reservations();
                if let Some(peer) = ended {
                    tracing::info!(
                        %peer, ?relay_for,
                        "A circuit opened to a computer this node no longer relays for: ending it"
                    );
                    let _ = self.swarm.disconnect_peer_id(peer);
                }
                crate::network::relay::handle_relay_server_event(event, &self.shared_state);
            }

            // ── DCUtR — hole-punch outcomes ──
            //
            // These were previously swallowed by the catch-all arm, which is
            // how a *structurally disabled* DCUtR (the per-peer connection cap
            // denied the direct connection a hole punch needs) went unnoticed
            // through several releases: NAT traversal is the load-bearing
            // mechanism of this project and it emitted nothing either way.
            // Success/failure is logged at INFO so a support log shows whether a
            // node ever escapes the relay, and counted so
            // `GET /api/admin/diagnostics` can report it without log scraping.
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Dcutr(event)) => {
                use std::sync::atomic::Ordering;
                match &event.result {
                    Ok(connection_id) => {
                        self.shared_state
                            .hole_punch_successes
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::info!(
                            peer = %event.remote_peer_id,
                            ?connection_id,
                            "DIAG: hole punch succeeded — upgraded to a direct connection"
                        );
                    }
                    Err(e) => {
                        self.shared_state
                            .hole_punch_failures
                            .fetch_add(1, Ordering::Relaxed);
                        // Expected against symmetric NAT / CGNAT, where hole
                        // punching cannot work at all — the relay carries the
                        // traffic instead. Not an error condition on its own.
                        tracing::info!(
                            peer = %event.remote_peer_id,
                            error = %e,
                            "DIAG: hole punch failed — staying on the relay path"
                        );
                    }
                }
            }

            // ── AutoNAT v2 client — reachability test results for OUR addresses ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::AutonatClient(event)) => {
                let tested_addr = event.tested_addr;
                let server = event.server;
                let reachable = event.result.is_ok();
                match autonat_verdict(reachable, &tested_addr) {
                    NatVerdict::Public => {
                        tracing::info!(%tested_addr, %server, "AutoNAT: address confirmed reachable (public)");
                        if let Ok(mut stats) = self.shared_state.metrics.node_stats.try_write() {
                            stats.nat_status = Some("Public".to_string());
                        }
                    }
                    NatVerdict::Private
                        if self
                            .shared_state
                            .publicly_reachable
                            .load(std::sync::atomic::Ordering::Relaxed) =>
                    {
                        // This node is reachable at a confirmed address; the
                        // probe failed for ANOTHER one — most often a port its
                        // router chose for an outbound connection (udp/1031,
                        // 1032, 1149: 9 a day here, 2026-11-16), which no router
                        // opens to strangers. It says that address is not
                        // reachable, never that this node is not: logged at
                        // info as "activating relay", it read as a node behind
                        // NAT in every pasted log. The dashboard already reads
                        // `publicly_reachable` (`api::admin::nat_headline`), and
                        // every node keeps a home relay anyway (#464).
                        tracing::debug!(
                            %tested_addr, %server, error = ?event.result.err(),
                            "AutoNAT: another address of this node is not reachable \
                             from outside; it is reachable at its confirmed address"
                        );
                    }
                    NatVerdict::Private => {
                        // Address is NOT reachable — we're behind NAT/CGNAT for it.
                        // Reserve a relay so peers can still reach us. (v2 fixes
                        // v1's false-"Public" that silently skipped this.)
                        let err = event.result.err();
                        tracing::info!(
                            %tested_addr, %server, error = ?err,
                            "AutoNAT: address not reachable — activating relay"
                        );
                        if let Ok(mut stats) = self.shared_state.metrics.node_stats.try_write() {
                            stats.nat_status = Some("Private (relay)".to_string());
                        }
                        self.try_activate_relay("AutoNAT reported our address unreachable");
                    }
                    NatVerdict::Uninformative => {
                        tracing::debug!(
                            %tested_addr, %server, reachable,
                            "AutoNAT: probed a non-internet address — the outcome was \
                             settled before the probe ran, so it says nothing about NAT"
                        );
                    }
                }
            }

            // ── AutoNAT v2 server — we answered another node's dial-back probe ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::AutonatServer(event)) => {
                tracing::debug!(?event, "AutoNAT server: served a dial-back probe");
            }

            // ── UPnP gateway port-mapping ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Upnp(event)) => {
                use libp2p_upnp::Event as UpnpEvent;
                match event {
                    UpnpEvent::NewExternalAddr {
                        local_addr,
                        external_addr: addr,
                    } => {
                        self.upnp_watch.note_mapped();
                        // The router vouches for it: the one source besides the
                        // owner's config a round trip may be read against (#656).
                        self.vouched_addresses.vouch(addr.clone());
                        // The UPnP behaviour has already confirmed this address
                        // with the swarm (ExternalAddrConfirmed), which our
                        // handler above catches. Refresh explicitly too so the
                        // invite-code snapshot picks up the public address even
                        // if the confirm event ordering differs, and let the
                        // user know their node is now internet-reachable.
                        tracing::info!(%addr, "UPnP mapped a public address — node is now reachable from the internet");
                        // vendor/libp2p-upnp maps another external port when the
                        // router forwards ours to another computer (two nodes behind
                        // one router, 2026-10-24) — say so where the owner reads it.
                        match (port_of(&local_addr), port_of(&addr)) {
                            (Some(local), Some(public)) if local != public => tracing::info!(
                                %addr,
                                "UPnP: peers reach this node on public port {public}, not {local}: \
                                 the router forwards {local} to another device (or did when this \
                                 node first mapped it, and the router still holds {public} for it)"
                            ),
                            _ => {}
                        }
                        if let Ok(mut stats) = self.shared_state.metrics.node_stats.try_write() {
                            stats.nat_status = Some("Public (UPnP-mapped)".to_string());
                        }
                        self.refresh_listen_multiaddrs();
                        self.shared_state.emit_activity(
                            crate::daemon::state::ActivityEvent::new(
                                "network",
                                "upnp_mapped",
                                format!("Your router opened a public address — this computer is now reachable across the internet ({addr})"),
                            )
                            .with_detail_str(addr.to_string())
                            .with_toast("success", 6000),
                        );
                    }
                    UpnpEvent::ExpiredExternalAddr {
                        external_addr: addr,
                        ..
                    } => {
                        self.upnp_watch.note_expired();
                        self.vouched_addresses.withdraw(&addr);
                        tracing::warn!(%addr, "UPnP external address mapping expired");
                        self.refresh_listen_multiaddrs();
                    }
                    UpnpEvent::GatewayNotFound => {
                        // vendor/libp2p-upnp looks again on a backoff (FUTURE_WORK
                        // #329; upstream searched once), so this repeats: say it once.
                        if self.upnp_watch.note_no_gateway() {
                            tracing::info!(
                                "UPnP: no IGD gateway found — router has UPnP disabled or none is present. \
                                 Internet peers will need a relay or a manually port-forwarded address. \
                                 This node looks for the router again (after 2 minutes, then less often, \
                                 at least every 30 minutes), so UPnP turned on at the router later is used \
                                 without a restart."
                            );
                        } else {
                            tracing::debug!("UPnP: still no IGD gateway");
                        }
                    }
                    UpnpEvent::GatewayFound => {
                        // vendor/libp2p-upnp's patch (#439): a router found by a
                        // later search makes the earlier "no router" history, so a
                        // refusal after it is explained as one.
                        self.upnp_watch
                            .note_gateway_found(std::time::Instant::now());
                        tracing::debug!("UPnP: found the IGD gateway");
                    }
                    UpnpEvent::NonRoutableGateway => {
                        self.upnp_watch.note_behind_another_nat();
                        // The gateway exists but is itself behind another NAT —
                        // the classic carrier-grade NAT (CGNAT) signature. Port
                        // mapping cannot make this node publicly reachable.
                        tracing::warn!(
                            "UPnP: gateway is not routable (behind carrier-grade NAT). This node cannot be \
                             reached directly from the internet — it will need a public relay to receive inbound connections."
                        );
                        if let Ok(mut stats) = self.shared_state.metrics.node_stats.try_write() {
                            stats.nat_status = Some("Private (CGNAT — relay required)".to_string());
                        }
                    }
                }
                self.publish_upnp_verdict();
            }

            // ── Identify ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Identify(
                libp2p::identify::Event::Received {
                    peer_id,
                    info,
                    connection_id,
                },
            )) => {
                self.handle_identify_received(peer_id, info, connection_id);
            }

            // ── Kademlia ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Kademlia(
                libp2p::kad::Event::OutboundQueryProgressed { id, result, .. },
            )) => {
                use libp2p::kad::QueryResult;
                match result {
                    // S5: DHT provider query results — merge discovered holders
                    // into the bounded shard_holders cache.
                    QueryResult::GetProviders(Ok(
                        libp2p::kad::GetProvidersOk::FoundProviders { providers, .. },
                    )) => {
                        self.handle_dht_providers_found(id, &providers);
                    }
                    QueryResult::GetProviders(Ok(
                        libp2p::kad::GetProvidersOk::FinishedWithNoAdditionalRecord { .. },
                    )) => {
                        // Query finished — clean up tracking
                        self.pending_provider_queries.remove(&id);
                    }
                    QueryResult::GetProviders(Err(ref e)) => {
                        tracing::debug!(error = ?e, "DHT provider query failed — cleaning up");
                        self.pending_provider_queries.remove(&id);
                    }
                    // A chained run's next hop this node had no address for
                    // (`NetworkCommand::DialPeer`): dialled with what the DHT
                    // answered, a lookup that timed out included.
                    QueryResult::GetClosestPeers(ref closest)
                        if self.next_hop_lookups.contains_key(&id) =>
                    {
                        let target = self.next_hop_lookups.remove(&id).expect("checked above");
                        let addrs = self.addresses_the_dht_found(target, closest);
                        if addrs.is_empty() {
                            self.next_hop_misses.note(target, std::time::Instant::now());
                            tracing::debug!(peer_id = %target, "Next-hop lookup found no address");
                        } else if !self.swarm.is_connected(&target) {
                            match self.dial_peer(
                                target,
                                addrs.clone(),
                                libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing,
                                false,
                                "next_hop_lookup",
                            ) {
                                Ok(()) => tracing::info!(
                                    peer_id = %target,
                                    addrs = addrs.len(),
                                    "Dialing a peer asked for, as the DHT found it"
                                ),
                                Err(e) => {
                                    tracing::debug!(peer_id = %target, error = %e, "Next-hop dial skipped")
                                }
                            }
                        }
                    }
                    // A lost peer this node looked up (#465,
                    // `look_up_lost_peers`). The walk itself dials the peer at
                    // the address its neighbours hold, so it may be connected
                    // already; else what the answer names is dialled.
                    QueryResult::GetClosestPeers(ref closest)
                        if self.lost_peer_lookups.contains_key(&id) =>
                    {
                        let target = self.lost_peer_lookups.remove(&id).expect("checked above");
                        let addrs = self.addresses_the_dht_found(target, closest);
                        let connected = self.swarm.is_connected(&target);
                        tracing::info!(
                            peer_id = %target,
                            found = addrs.len(),
                            connected,
                            "DIAG: a lost peer's DHT lookup answered (#465)"
                        );
                        if !connected && !addrs.is_empty() {
                            if let Err(e) = self.dial_peer(
                                target,
                                addrs,
                                libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing,
                                false,
                                "lost_peer_lookup",
                            ) {
                                tracing::debug!(peer_id = %target, error = %e, "Lost-peer dial skipped");
                            }
                        }
                    }
                    _ => {
                        tracing::debug!(?result, "Kademlia query progressed");
                    }
                }
            }

            // A request another node sent this node's Kademlia and libp2p
            // answered. Counted by kind so the answering cost
            // (`by_protocol`'s Kademlia `peer` row) can be read as the
            // lookups it is made of (#91).
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Kademlia(
                libp2p::kad::Event::InboundRequest { request },
            )) => {
                self.shared_state.metrics.kad_inbound.note(&request);
            }

            // ── mDNS ──
            SwarmEvent::Behaviour(SwarmBehaviourEvent::Mdns(libp2p::mdns::Event::Discovered(
                peers,
            ))) => {
                // Group the batch by peer so a peer advertising several
                // interfaces — the norm on WSL2/Docker: loopback + LAN +
                // NAT-gateway (`10.255.255.254`) + link-local (`169.254/16`) —
                // gets ONE dial carrying all of its addresses, not a separate
                // concurrent dial per address. libp2p tries the addresses within
                // a single dial and keeps exactly one connection, aborting the
                // rest. The previous per-address loop fired N concurrent dials
                // to the same peer; under `max_established_per_peer = 1` the
                // extras are denied inconsistently, leaving a stale connection
                // entry that silently breaks request_response routing — a lost
                // tensor forward, and the residual of the NET-I5 churn bug.
                //
                // Do NOT add mDNS addresses to Kademlia (its periodic refresh
                // would re-dial them all every 30s, recreating the churn);
                // identify handles address exchange once connected.
                let mut by_peer: std::collections::HashMap<libp2p::PeerId, Vec<libp2p::Multiaddr>> =
                    std::collections::HashMap::new();
                for (peer_id, addr) in peers {
                    by_peer.entry(peer_id).or_default().push(addr);
                }
                // Deterministic dialer: only the node with the smaller PeerId
                // initiates the mDNS auto-dial; the larger-PeerId node waits to
                // be dialed. Both sides run this rule, so exactly ONE of the pair
                // dials — eliminating the bidirectional simultaneous-dial race
                // where A→B and B→A both connect, `max_established_per_peer = 1`
                // denies one on each side inconsistently, and the survivor can be
                // a half-open connection that silently breaks request_response
                // routing (a lost tensor forward; the core of the NET-I5 churn).
                // Only affects LAN mDNS auto-discovery — bootstrap/DHT/relay dials
                // are unchanged. The larger-PeerId side is still reached: the
                // smaller side dials it, and the redial-with-jitter tick recovers
                // if that dial is lost.
                let local_bytes = self.swarm.local_peer_id().to_bytes();
                for (peer_id, addrs) in by_peer {
                    let we_dial = local_bytes < peer_id.to_bytes();
                    if !self.swarm.is_connected(&peer_id) && we_dial {
                        tracing::info!(
                            %peer_id, addr_count = addrs.len(),
                            "LAN peer discovered automatically — no configuration needed"
                        );
                        // Use Disconnected (not DisconnectedAndNotDialing) so mDNS
                        // can override a failing bootstrap dial attempt. Without this,
                        // a peer that restarts with a new identity can't reconnect
                        // because the stale bootstrap dial blocks mDNS.
                        if let Err(e) = self.dial_peer(
                            peer_id,
                            addrs,
                            libp2p::swarm::dial_opts::PeerCondition::Disconnected,
                            false,
                            "mdns",
                        ) {
                            tracing::debug!(%peer_id, error = %e, "mDNS: dial skipped");
                        }
                    } else {
                        tracing::debug!(%peer_id, we_dial, "mDNS: not dialing (already connected or peer is designated dialer)");
                    }
                    // Mark as LAN peer if we can derive their NodeId
                    if let Some(node_id) = self.peer_to_node.get(&peer_id) {
                        if let Some(mut peer) = self.shared_state.peer_registry.get_mut(&*node_id) {
                            if !peer.is_lan_peer {
                                peer.is_lan_peer = true;
                                drop(peer);
                                // Increment LAN peer count and notify via unified activity event
                                let count = self
                                    .shared_state
                                    .lan_peer_count
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                    + 1;
                                let msg = format!(
                                    "Found {} peer{} on your local network",
                                    count,
                                    if count == 1 { "" } else { "s" }
                                );
                                tracing::info!(lan_peers = count, message = %msg, "LAN peer discovery update");
                                self.shared_state.emit_activity(
                                    crate::daemon::state::ActivityEvent::new(
                                        "network",
                                        "lan_peer_discovered",
                                        msg,
                                    )
                                    .with_detail_num(count as i64)
                                    .with_toast("success", 8000),
                                );
                            }
                        }
                    }
                }
            }

            SwarmEvent::Behaviour(SwarmBehaviourEvent::Mdns(libp2p::mdns::Event::Expired(
                peers,
            ))) => {
                for (peer_id, _addr) in peers {
                    tracing::debug!(%peer_id, "mDNS: peer expired");
                    // Decrement LAN peer count if this was a tracked LAN peer
                    if let Some(node_id) = self.peer_to_node.get(&peer_id) {
                        if let Some(mut peer) = self.shared_state.peer_registry.get_mut(&*node_id) {
                            if peer.is_lan_peer {
                                peer.is_lan_peer = false;
                                drop(peer);
                                // Decrement, never below zero. A plain
                                // compare-exchange loop: `fetch_update` is
                                // deprecated from Rust 1.99 and its successor
                                // `try_update` does not exist at our MSRV.
                                let count = &self.shared_state.lan_peer_count;
                                let mut current = count.load(std::sync::atomic::Ordering::Relaxed);
                                while current > 0 {
                                    match count.compare_exchange_weak(
                                        current,
                                        current - 1,
                                        std::sync::atomic::Ordering::Relaxed,
                                        std::sync::atomic::Ordering::Relaxed,
                                    ) {
                                        Ok(_) => break,
                                        Err(actual) => current = actual,
                                    }
                                }
                            }
                        }
                    }
                }
            }

            SwarmEvent::ConnectionEstablished {
                peer_id,
                connection_id,
                num_established,
                endpoint,
                ..
            } => {
                self.handle_connection_established(
                    peer_id,
                    connection_id,
                    num_established,
                    &endpoint,
                );
            }

            SwarmEvent::ConnectionClosed {
                peer_id,
                connection_id,
                cause,
                num_established,
                ..
            } => {
                self.handle_connection_closed(peer_id, connection_id, cause, num_established);
            }

            SwarmEvent::NewListenAddr { address, .. } => {
                tracing::info!(%address, "New listen address");
                self.refresh_listen_multiaddrs();
            }

            SwarmEvent::ExpiredListenAddr { address, .. } => {
                tracing::info!(%address, "Listen address expired");
                if crate::network::relay::is_relay_circuit_addr(&address) {
                    self.note_relay_circuit_lost("reservation expired");
                }
                self.refresh_listen_multiaddrs();
            }

            SwarmEvent::ListenerClosed {
                listener_id,
                addresses,
                reason,
            } => {
                tracing::debug!(?addresses, ?reason, "Listener closed");
                // Our relay listener by its id, not only by a circuit address:
                // a reservation that failed before the relay granted one closes
                // with NO address, and the latch then held a reservation that
                // did not exist — no retry, ever (#464, 2026-11-16). Prior art:
                // libp2p-relay 0.21.1 `priv_client.rs` — a listen request made
                // while not yet connected to the relay dials it with the default
                // `DisconnectedAndNotDialing`, so beside our own bootstrap dial
                // it fails `DialPeerConditionFalse`, and `on_swarm_event`'s
                // `DialFailure` arm drops the request and its listener's sender.
                let ours = self.relay_listener.is_some_and(|(id, _)| id == listener_id);
                if let Some((_, relay)) = self.relay_listener.filter(|_| ours) {
                    self.relay_listener = None;
                    // Refused: wait longer, and ask another relay first next time
                    // (#467, `relay::relay_retry_gap`). A relay that was only gone
                    // — restarting, or our dial to it lost — is asked again at the
                    // next tick, as before (`relay::relay_refused_us`).
                    if crate::network::relay::relay_refused_us(&reason) {
                        self.relay_refusals = self.relay_refusals.saturating_add(1);
                        self.relay_refused = Some(relay);
                        tracing::info!(
                            relay_peer = %relay,
                            refusals = self.relay_refusals,
                            ?reason,
                            "Relay refused our reservation — backing off (#467)"
                        );
                    } else {
                        tracing::info!(
                            relay_peer = %relay,
                            "Relay reservation ended with the relay connection — asking again"
                        );
                    }
                }
                // A circuit address closing counts only while no listener of
                // ours is tracked: an OLDER listener's close, delivered after the
                // tick opened a new one, must not clear the latch for the live
                // one (#467).
                if ours
                    || (self.relay_listener.is_none()
                        && addresses
                            .iter()
                            .any(crate::network::relay::is_relay_circuit_addr))
                {
                    self.note_relay_circuit_lost("listener closed");
                }
                self.refresh_listen_multiaddrs();
            }

            // A relay granted the reservation: the back-off starts over (#467).
            // Until now nothing read this event — `relay_activated` is set when a
            // listener opens, before any relay has answered.
            SwarmEvent::Behaviour(SwarmBehaviourEvent::RelayClient(
                libp2p::relay::client::Event::ReservationReqAccepted {
                    relay_peer_id,
                    renewal,
                    ..
                },
            )) => {
                if !renewal {
                    tracing::info!(
                        relay_peer = %relay_peer_id,
                        after_refusals = self.relay_refusals,
                        "Relay reservation granted"
                    );
                }
                self.relay_refusals = 0;
                self.relay_refused = None;
            }

            // NET-I7: Switch Kademlia to Server mode when external address is confirmed
            SwarmEvent::ExternalAddrConfirmed { address } => {
                tracing::info!(%address, "External address confirmed — switching Kademlia to Server mode");
                self.swarm
                    .behaviour_mut()
                    .kademlia
                    .set_mode(Some(libp2p::kad::Mode::Server));
                self.refresh_listen_multiaddrs();
                self.offer_our_addresses_for_hole_punch();
            }

            // What peers report seeing us at: with our own confirmed addresses,
            // the whole list DCUtR offers a hole-punch partner (#466). Each one
            // once, bounded — it decides whether a punch can work at all, and
            // nothing else shows it.
            SwarmEvent::NewExternalAddrCandidate { address } => {
                if self.seen_candidates.len() < 64 && self.seen_candidates.insert(address.clone()) {
                    tracing::info!(%address, "DIAG: new hole-punch candidate for this node");
                }
            }

            // The other half: an address that stops being external must lower
            // `publicly_reachable` too, or the node keeps saying it is reachable
            // (and keeps donating relay capacity) on an address it has lost.
            // UPnP's own expiry already refreshed; this arm fell to the
            // catch-all.
            SwarmEvent::ExternalAddrExpired { address } => {
                tracing::info!(%address, "External address expired");
                self.refresh_listen_multiaddrs();
            }

            SwarmEvent::OutgoingConnectionError {
                peer_id,
                error,
                connection_id,
            } => {
                self.dial_sites.remove(&connection_id);
                tracing::debug!(
                    ?peer_id, %error,
                    "Outgoing connection failed"
                );
                // A relay whose dial failed releases the circuits held for it
                // (#576): those that were a peer's whole dial are dialled as
                // before, and fail as before, so each peer's failure path runs.
                // When: `RelayOutcome::of`.
                if let Some(relay) = peer_id {
                    if let Some(outcome) = crate::network::relay::RelayOutcome::of(
                        crate::network::relay::RelayEvent::DialFailed {
                            direct_connection_remains: self.has_direct_connection(&relay),
                        },
                    ) {
                        self.release_circuits_held_for(relay, outcome, "circuit_relay_failed");
                    }
                }
                if let Some((peer, address)) = super::dht::pair_proven_wrong(peer_id, &error) {
                    let address = address.clone();
                    self.forget_address_answered_by_another(peer, &address);
                }
                if let Some(peer) = peer_id {
                    self.leave_the_table_if_out_of_reach(peer, &error, std::time::Instant::now());
                }
                // A dial that fails raises THIS event, not `ConnectionClosed`,
                // so the re-dial scheduled when the peer dropped is not
                // re-enqueued by anything. One attempt is not enough: it lands
                // 2-5s after the drop, which is exactly when a rebooting peer is
                // still down. Retry on a bounded backoff.
                if let Some(peer_id) = peer_id {
                    self.schedule_redial_retry(peer_id);
                }
            }

            SwarmEvent::IncomingConnectionError { error, .. } => {
                tracing::debug!(
                    %error,
                    "Incoming connection failed"
                );
            }

            other => {
                tracing::trace!(?other, "Unhandled swarm event");
            }
        }
    }

    /// Drop the `relay_activated` latch after the relay circuit we were reachable
    /// through is lost (relay peer restarted, connection dropped, or reservation
    /// expired). This re-arms the recovery paths: the liveness-tick fallback
    /// (`mod.rs`) re-checks reachability every tick and, seeing the latch clear +
    /// no internet-reachable address, calls `try_activate_relay` again — which
    /// re-reserves once a relay peer is reachable (bootstrap re-dial handles the
    /// reconnect). Without this reset the one-shot latch stays set forever and a
    /// NAT'd node never regains internet reachability until a manual restart
    /// (found live 2026-07-23: an anchor restart mid-test stranded the test node).
    /// `last_relay_attempt` is deliberately left intact so a flapping relay is
    /// still rate-limited by `relay::relay_retry_gap`.
    pub(super) fn note_relay_circuit_lost(&mut self, reason: &str) {
        if !self.relay_activated {
            return; // we had no relay reservation to lose
        }
        self.relay_activated = false;
        tracing::info!(
            reason,
            "Relay circuit lost — will re-reserve on the next liveness tick"
        );
    }

    /// Reserve a relay circuit on a bootstrap peer: the only way in for a node
    /// that isn't directly reachable (NAT/CGNAT), and every other node's HOME
    /// relay (#464, `relay::reason_to_reserve`) — a peer that knows it only by
    /// its relay address still reaches it, then goes direct.
    ///
    /// Called from three places: the startup (the home relay), the AutoNAT v2
    /// client's "address not reachable" result, and the liveness tick (re-arms
    /// after a lost circuit; the fallback when AutoNAT never answers).
    /// Idempotent: latches `relay_activated` once a relay listen succeeds, and
    /// rate-limits attempts by `relay::relay_retry_gap` (20 s, doubling per
    /// refusal in a row to 10 min, #467) until then,
    /// so repeated triggers don't spam `listen_on`. No-op when `auto_relay` is off
    /// or there are no bootstrap peers to relay through; never relays through
    /// this node itself (an anchor lists its own address).
    pub(super) fn try_activate_relay(&mut self, reason: &str) {
        if self.relay_activated || !self.shared_state.config.network.auto_relay {
            return;
        }
        // Offline mode is air-gapped — "no internet, mDNS only" — and a
        // reservation dials the relay: libp2p-relay dials one it is not connected
        // to itself. So none is asked for, as the bootstrap and discovery dials
        // and the lookup of a lost peer skip it (pre-release review, 2026-11-16:
        // every node offline with no public address dialled an anchor here).
        if self
            .shared_state
            .credits
            .offline_mode
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        // `network.enable_relay_client` is documented as "use relays when behind
        // a firewall" and was read NOWHERE — a node set to false relayed anyway.
        // Honour it here, which is the only place relaying is turned on, and say
        // what it costs: relaying is what makes a node behind a home router
        // reachable at all, so switching it off can leave this node able to dial
        // out but impossible to dial in to.
        if !self.shared_state.config.network.enable_relay_client {
            if !self.relay_disabled_explained {
                self.relay_disabled_explained = true;
                tracing::warn!(
                    reason,
                    "Not using a relay because network.enable_relay_client is off. \
                     This node can still reach others, but others may not be able to \
                     reach it — relaying is what makes a machine behind a home router \
                     reachable. Set enable_relay_client = true to allow it."
                );
            }
            return;
        }
        let now = std::time::Instant::now();
        if let Some(last) = self.last_relay_attempt {
            if now.duration_since(last)
                < crate::network::relay::relay_retry_gap(self.relay_refusals)
            {
                return;
            }
        }
        let bootstrap_addrs = self.shared_state.config.network.bootstrap_peers.clone();
        if bootstrap_addrs.is_empty() {
            return; // nothing publicly-reachable to relay through
        }
        self.last_relay_attempt = Some(now);
        tracing::info!(reason, "Activating relay listener");
        let mut relayed = false;
        let local = *self.swarm.local_peer_id();
        let mut relays: Vec<(libp2p::PeerId, Multiaddr)> = bootstrap_addrs
            .iter()
            .filter_map(|addr_str| crate::network::relay::bootstrap_relay(addr_str, &local))
            .collect();
        // A relay we are connected to first (the reservation then rides that
        // connection — see the `ListenerClosed` arm), the one that just refused
        // us last, the rest in an order of this node's own (#467).
        relays.sort_by_key(|(pid, _)| {
            crate::network::relay::relay_preference(
                &local,
                pid,
                self.swarm.is_connected(pid),
                self.relay_refused == Some(*pid),
            )
        });
        for (relay_pid, base) in relays {
            let relay_addr = crate::network::relay::relay_listen_addr(&relay_pid, &base);
            match self.swarm.listen_on(relay_addr.clone()) {
                Ok(listener_id) => {
                    tracing::info!(relay_peer = %relay_pid, %relay_addr, "Relay listen activated");
                    self.relay_listener = Some((listener_id, relay_pid));
                    relayed = true;
                    break; // one relay is sufficient
                }
                Err(e) => {
                    tracing::debug!(relay_peer = %relay_pid, error = %e, "Failed to listen via relay peer");
                }
            }
        }
        if relayed {
            self.relay_activated = true;
        } else {
            tracing::warn!(
                "No relay peers accepted yet — will retry; node may be unreachable meanwhile"
            );
        }
    }

    /// Hand every confirmed direct internet address of ours to DCUtR as a
    /// hole-punch candidate (#466, `relay::offer_for_hole_punch`): a computer
    /// that met us through a relay then dials a port that lets it in, not only
    /// the ports peers happened to see. Called when an address is confirmed
    /// and on every liveness tick — DCUtR sends its 20 most recently reported
    /// candidates, newest first, and peers report theirs all the time.
    ///
    /// ⚠ Straight to DCUtR, never raised as a candidate through the swarm:
    /// libp2p-swarm 0.47.1 DROPS a candidate that is already confirmed
    /// (`lib.rs`, `if !self.confirmed_external_addr.contains(&addr)`) — ours by
    /// definition, and every peer's report of it too. Seen 2026-11-16: UPnP
    /// confirmed our public address at startup, so DCUtR held only a LAN
    /// address, and the Australian peer, on our relay for 50 minutes, was
    /// handed nothing it could dial. Only DCUtR reads a candidate for this.
    /// The addresses a DHT walk for `target` found that are worth dialling from
    /// here: the target's own entries in the answer, public ones only — a DHT
    /// answer is any peer's word, and a private one would point this node at its
    /// own network for a stranger (security review, 10-20) — through
    /// `dialable_from_here`. Two machines on one network meet by mDNS, or by
    /// the addresses the dial was handed first. Both lookups read their answer
    /// here: a chained run's next hop and a lost peer (#465).
    fn addresses_the_dht_found(
        &self,
        target: libp2p::PeerId,
        closest: &Result<libp2p::kad::GetClosestPeersOk, libp2p::kad::GetClosestPeersError>,
    ) -> Vec<Multiaddr> {
        let peers = match closest {
            Ok(ok) => &ok.peers,
            Err(libp2p::kad::GetClosestPeersError::Timeout { peers, .. }) => peers,
        };
        let found: Vec<String> = peers
            .iter()
            .filter(|p| p.peer_id == target)
            .flat_map(|p| {
                p.addrs
                    .iter()
                    .filter(|a| !crate::network::peer_cache::addr_is_private(a))
                    .map(|a| a.to_string())
            })
            .collect();
        self.dialable_from_here(&found)
    }

    pub(super) fn offer_our_addresses_for_hole_punch(&mut self) {
        use libp2p::swarm::NetworkBehaviour as _;
        if !self.swarm.behaviour().dcutr.is_enabled() {
            return;
        }
        let ours: Vec<Multiaddr> = self
            .swarm
            .external_addresses()
            .filter(|a| crate::network::relay::offer_for_hole_punch(a))
            .cloned()
            .collect();
        for addr in &ours {
            self.swarm.behaviour_mut().dcutr.on_swarm_event(
                libp2p::swarm::FromSwarm::NewExternalAddrCandidate(
                    libp2p::swarm::NewExternalAddrCandidate { addr },
                ),
            );
            if self.seen_candidates.len() < 64 && self.seen_candidates.insert(addr.clone()) {
                tracing::info!(address = %addr, "DIAG: hole punches now offer this confirmed address");
            }
        }
    }

    /// Rebuild `state.listen_multiaddrs` from the swarm's current listeners
    /// **unioned with its confirmed external addresses**.
    ///
    /// The listeners are the bound sockets — on a NAT'd node those are private
    /// LAN IPs (`192.168.x`, `10.x`), useless to a remote dialer. The confirmed
    /// external addresses (UPnP-mapped, AutoNAT-confirmed, relay-circuit, or
    /// manually declared via `network.external_address`) are the ones an
    /// internet peer can actually reach. Without the union the invite code
    /// silently ships a LAN-only address that works on the LAN and dies over
    /// the internet — the exact failure a fresh node hits.
    ///
    /// Each entry is appended with `/p2p/<local_peer_id>` (when it doesn't
    /// already terminate in a peer id) so a remote dialer can both connect and
    /// verify the target identity. We deliberately keep LAN + Tailscale CGN
    /// (100.64.0.0/10) addresses too — those are reachable by a node on the
    /// same overlay. Only loopback / unspecified / link-local / metadata
    /// addresses are dropped: nothing a remote dialer could productively use.
    /// An invite code, handed to a person rather than a peer, carries less:
    /// `pool::invite::addresses_for_invite`.
    pub(super) fn refresh_listen_multiaddrs(&self) {
        let local_peer_id = *self.swarm.local_peer_id();
        let candidates = self
            .swarm
            .listeners()
            .cloned()
            .chain(self.swarm.external_addresses().cloned());
        let addrs = build_reachable_multiaddr_list(candidates, local_peer_id);

        // This computer's own interface addresses, for the relay's
        // own-network check (#586): bound listeners only, never an external
        // address a peer reported.
        let mut own: Vec<std::net::IpAddr> = self
            .swarm
            .listeners()
            .filter_map(|addr| match addr.iter().next() {
                Some(libp2p::multiaddr::Protocol::Ip4(v4)) => Some(std::net::IpAddr::V4(v4)),
                Some(libp2p::multiaddr::Protocol::Ip6(v6)) => {
                    Some(std::net::IpAddr::V6(v6).to_canonical())
                }
                _ => None,
            })
            .collect();
        own.sort_unstable();
        own.dedup();
        self.own_addresses.store(std::sync::Arc::new(own));

        // NETWORKING_PLAN Phase 3 — re-evaluate whether we can donate relay
        // capacity. Derived from the swarm's CONFIRMED external addresses only
        // (UPnP-mapped / AutoNAT-confirmed / manually declared), never from a
        // bound listener: binding a socket says nothing about whether anyone
        // outside can reach it.
        let publicly_reachable = self
            .swarm
            .external_addresses()
            .any(multiaddr_is_public_relay_candidate);
        let was = self
            .shared_state
            .publicly_reachable
            .swap(publicly_reachable, std::sync::atomic::Ordering::Relaxed);
        if was != publicly_reachable {
            tracing::info!(
                publicly_reachable,
                relay_forwarding = self.shared_state.relay_forwarding_enabled(),
                "NETWORKING_PLAN: public reachability changed — relay-donation status updated"
            );
        }

        self.shared_state
            .listen_multiaddrs
            .store(std::sync::Arc::new(addrs));
    }
}

/// Whether an address makes this node a viable **relay for others**.
///
/// Stricter than `addr_is_remotely_reachable` (which keeps LAN + CGNAT so peers
/// on the same overlay can connect) and stricter than
/// `pool::invite::any_internet_reachable` (which counts `/p2p-circuit`, correct
/// for an invite code but wrong here). To forward for others a node needs an
/// address strangers can dial directly:
///
/// - a **global** IPv4/IPv6 address, or a DNS name — yes;
/// - `/p2p-circuit` — no: reachable only *through* someone else's relay means
///   this node is itself NAT'd and cannot forward;
/// - RFC1918 / CGNAT / ULA / loopback / link-local — no.
fn multiaddr_is_public_relay_candidate(addr: &libp2p::Multiaddr) -> bool {
    use libp2p::multiaddr::Protocol;
    let mut public = false;
    for proto in addr.iter() {
        match proto {
            Protocol::P2pCircuit => return false,
            Protocol::Ip4(ip) => {
                if !ip.is_private()
                    && !ip.is_loopback()
                    && !ip.is_link_local()
                    && !ip.is_broadcast()
                    && !ip.is_documentation()
                    && !ip.is_unspecified()
                    // CGNAT 100.64.0.0/10 — a carrier-NAT address is not
                    // dialable from outside the carrier's network.
                    && !(ip.octets()[0] == 100 && (64..128).contains(&ip.octets()[1]))
                {
                    public = true;
                }
            }
            Protocol::Ip6(ip) => {
                // Unique-local (fc00::/7) and link-local (fe80::/10) are not
                // globally dialable.
                let seg = ip.segments()[0];
                if !ip.is_loopback()
                    && !ip.is_unspecified()
                    && (seg & 0xfe00) != 0xfc00
                    && (seg & 0xffc0) != 0xfe80
                {
                    public = true;
                }
            }
            Protocol::Dns(_) | Protocol::Dns4(_) | Protocol::Dns6(_) | Protocol::Dnsaddr(_) => {
                public = true;
            }
            _ => {}
        }
    }
    public
}

/// Build the deduped, `/p2p`-suffixed, remotely-reachable multiaddr string list
/// from an iterator of candidate addresses (listeners ∪ external addresses).
/// Extracted from `refresh_listen_multiaddrs` so the filter/suffix/dedup logic
/// is unit-testable without a live swarm.
fn build_reachable_multiaddr_list(
    candidates: impl Iterator<Item = Multiaddr>,
    local_peer_id: libp2p::PeerId,
) -> Vec<String> {
    let mut addrs: Vec<String> = candidates
        .filter(addr_is_remotely_reachable)
        .map(|addr| ensure_p2p_suffix(addr, local_peer_id).to_string())
        .collect();
    addrs.sort();
    addrs.dedup();
    addrs
}

/// What one AutoNAT probe result actually tells us about NAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NatVerdict {
    /// Reachable at an address the open internet can route to.
    Public,
    /// Unreachable at an address the open internet could have routed to.
    Private,
    /// The probe tested an address that is not internet-routable, so its
    /// outcome was determined before it ran and carries no information.
    Uninformative,
}

/// Read an AutoNAT probe result, given the address it tested.
///
/// **The address decides whether the result means anything, in BOTH
/// directions.** An AutoNAT server is an ordinary peer somewhere else on the
/// internet, so:
///
/// - a *success* on `192.168.1.5` only proves that this particular server
///   happens to share our LAN — it says nothing about the internet. Concluding
///   "Public" from one is the false-Public observed live on 2026-08-05, where a
///   NAT'd node reported `nat: Public` on the strength of confirmations for
///   `192.168.1.53`, `10.255.255.254` and even the link-local `169.254.83.107`.
/// - a *failure* on `127.0.0.1` proves nothing either, and for a stronger
///   reason: no remote server could ever have dialled it. The probe was
///   arithmetic, not a measurement.
///
/// Only the first half was guarded originally, and the asymmetry was the bug.
/// This node's own log carried 84 failures on addresses that could not
/// possibly succeed — 52 on `192.168.1.53`, 19 on `127.0.0.1`, 7 on
/// `10.255.255.254`, 6 on link-local — each one setting a "Private" verdict and
/// asking for a relay. On a NAT'd node that verdict is right by luck; on a
/// genuinely reachable one (a port-forwarded home machine, a VPS, the anchor
/// itself) it overwrites a correct "Public" and reserves a relay circuit that
/// is not needed, out of a pool the anchor caps at 64 — crowding out the peers
/// that have no other way in.
///
/// Returning a verdict rather than a bool is what keeps the two arms honest:
/// "says nothing" is a distinct outcome from "says private", and a caller has
/// to name which one it is handling.
pub(crate) fn autonat_verdict(reachable: bool, tested_addr: &Multiaddr) -> NatVerdict {
    if !crate::pool::invite::multiaddr_is_internet_reachable(tested_addr) {
        return NatVerdict::Uninformative;
    }
    if reachable {
        NatVerdict::Public
    } else {
        NatVerdict::Private
    }
}

/// The TCP or UDP port an address names, if any.
fn port_of(addr: &Multiaddr) -> Option<u16> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Tcp(port) | libp2p::multiaddr::Protocol::Udp(port) => {
            Some(port)
        }
        _ => None,
    })
}

/// Decide whether an address is something a remote peer could plausibly dial.
/// Excludes loopback, unspecified, IPv4 link-local, and the AWS/GCP IMDS
/// address; keeps everything else (LAN, CGN/Tailscale, public).
///
/// Shared with `network::peer_cache::filter_dialable` — the same question is
/// asked of our own listen addresses before we advertise them and of a peer's
/// advertised addresses before we cache and re-dial them. Keep it one
/// predicate; a cache that admits addresses the advertiser would have
/// suppressed just relocates the problem.
pub(crate) fn addr_is_remotely_reachable(addr: &Multiaddr) -> bool {
    for proto in addr.iter() {
        match proto {
            libp2p::multiaddr::Protocol::Ip4(ip)
                if ip.is_loopback()
                    || ip.is_unspecified()
                    || ip.is_link_local()
                    || ip == std::net::Ipv4Addr::new(169, 254, 169, 254) =>
            {
                return false;
            }
            libp2p::multiaddr::Protocol::Ip6(ip)
                if ip.is_loopback()
                    || ip.is_unspecified()
                    // IPv6 link-local (fe80::/10)
                    || (ip.segments()[0] & 0xffc0) == 0xfe80 =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

#[cfg(test)]
mod listen_filter_tests {
    use super::*;

    fn addr(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    /// **The bug this closes.** Every one of these appeared as a *failed*
    /// AutoNAT probe in a real node's log, and each one set a "Private" verdict
    /// and asked for a relay circuit. None of them could ever have succeeded:
    /// no remote server can dial this machine's loopback, its LAN address or
    /// its link-local address.
    #[test]
    fn a_failed_probe_of_an_undialable_address_decides_nothing() {
        for a in [
            "/ip4/127.0.0.1/tcp/8810",              // 19 failures in the live log
            "/ip4/192.168.1.53/udp/8800/quic-v1",   // 52
            "/ip4/10.255.255.254/udp/8800/quic-v1", // 7
            "/ip4/169.254.83.107/udp/8800/quic-v1", // 6
            "/ip6/::1/tcp/8810",
            "/ip6/fe80::1/tcp/8810",
        ] {
            assert_eq!(
                autonat_verdict(false, &addr(a)),
                NatVerdict::Uninformative,
                "{a}: a probe that could not have succeeded must not prove NAT"
            );
        }
    }

    /// The half that was already guarded, kept here so the two directions are
    /// stated together and neither can drift.
    #[test]
    fn a_successful_probe_of_a_lan_address_decides_nothing_either() {
        for a in [
            "/ip4/192.168.1.53/tcp/8810",
            "/ip4/10.255.255.254/tcp/8810",
            "/ip4/169.254.83.107/tcp/8810",
            "/ip4/100.64.10.5/tcp/8810", // CGNAT/Tailscale: overlay, not internet
        ] {
            assert_eq!(
                autonat_verdict(true, &addr(a)),
                NatVerdict::Uninformative,
                "{a}: reachable on the LAN is not reachable on the internet"
            );
        }
    }

    /// A probe of an address the internet *can* route to is the only kind that
    /// decides anything — and then it decides in whichever direction it landed.
    #[test]
    fn only_an_internet_routable_address_settles_it() {
        for a in [
            "/ip4/203.0.113.5/udp/8800/quic-v1",
            "/ip4/171.97.115.138/tcp/8810", // this node's real observed address
            "/ip6/2001:db8::1/tcp/8810",
            "/dns4/swarmllm.duckdns.org/tcp/8810",
        ] {
            assert_eq!(autonat_verdict(true, &addr(a)), NatVerdict::Public, "{a}");
            assert_eq!(autonat_verdict(false, &addr(a)), NatVerdict::Private, "{a}");
        }
    }

    /// A relay circuit is reachable from the internet by construction — that is
    /// what a relay is for — so a probe of one is informative even though the
    /// address embedded in it is private.
    #[test]
    fn a_relay_circuit_counts_as_internet_routable() {
        let via_relay = addr(
            "/ip4/192.168.1.53/tcp/8810/p2p/12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G/p2p-circuit",
        );
        assert_eq!(autonat_verdict(true, &via_relay), NatVerdict::Public);
        assert_eq!(autonat_verdict(false, &via_relay), NatVerdict::Private);
    }

    #[test]
    fn drops_loopback_and_unspecified() {
        assert!(!addr_is_remotely_reachable(&addr(
            "/ip4/127.0.0.1/tcp/8810"
        )));
        assert!(!addr_is_remotely_reachable(&addr("/ip4/0.0.0.0/tcp/8810")));
        assert!(!addr_is_remotely_reachable(&addr("/ip6/::1/tcp/8810")));
        assert!(!addr_is_remotely_reachable(&addr("/ip6/::/tcp/8810")));
    }

    #[test]
    fn drops_link_local_and_metadata() {
        assert!(!addr_is_remotely_reachable(&addr(
            "/ip4/169.254.1.5/tcp/8810"
        )));
        assert!(!addr_is_remotely_reachable(&addr(
            "/ip4/169.254.169.254/tcp/8810"
        )));
        assert!(!addr_is_remotely_reachable(&addr("/ip6/fe80::1/tcp/8810")));
    }

    #[test]
    fn keeps_lan_and_tailscale_and_public() {
        // RFC 1918 LAN
        assert!(addr_is_remotely_reachable(&addr(
            "/ip4/192.168.1.5/tcp/8810"
        )));
        assert!(addr_is_remotely_reachable(&addr("/ip4/10.0.0.5/tcp/8810")));
        // Tailscale CGN
        assert!(addr_is_remotely_reachable(&addr(
            "/ip4/100.64.10.5/tcp/8810"
        )));
        // Public
        assert!(addr_is_remotely_reachable(&addr(
            "/ip4/203.0.113.5/udp/8800/quic-v1"
        )));
        // IPv6 ULA + global
        assert!(addr_is_remotely_reachable(&addr("/ip6/fc00::1/tcp/8810")));
        assert!(addr_is_remotely_reachable(&addr(
            "/ip6/2001:db8::1/tcp/8810"
        )));
    }

    #[test]
    fn union_includes_external_address_and_drops_loopback() {
        let pid = libp2p::PeerId::random();
        let candidates = vec![
            addr("/ip4/127.0.0.1/tcp/8810"),   // loopback listener → dropped
            addr("/ip4/192.168.1.5/tcp/8810"), // LAN listener → kept
            addr("/ip4/203.0.113.5/tcp/8810"), // confirmed external → kept
        ];
        let list = build_reachable_multiaddr_list(candidates.into_iter(), pid);
        assert_eq!(list.len(), 2);
        assert!(list.iter().all(|s| s.contains(&pid.to_string())));
        assert!(list.iter().any(|s| s.contains("192.168.1.5")));
        assert!(list.iter().any(|s| s.contains("203.0.113.5")));
        assert!(!list.iter().any(|s| s.contains("127.0.0.1")));
    }

    #[test]
    fn ensure_p2p_suffix_appends_when_absent_and_preserves_when_present() {
        let pid = libp2p::PeerId::random();
        let suffixed = ensure_p2p_suffix(addr("/ip4/203.0.113.5/tcp/8810"), pid);
        assert!(suffixed.to_string().ends_with(&format!("/p2p/{pid}")));

        // Already carries a peer id → returned verbatim, no double-append.
        let already = addr(&format!("/ip4/203.0.113.5/tcp/8810/p2p/{pid}"));
        let out = ensure_p2p_suffix(already.clone(), pid);
        assert_eq!(out, already);
        assert_eq!(out.to_string().matches("/p2p/").count(), 1);
    }

    /// A node may only donate itself as a relay when strangers can dial it
    /// directly. The permissive direction is the dangerous one: a NAT'd node
    /// that advertised `relay_capable` would attract forwards it then drops.
    #[test]
    fn only_genuinely_public_addresses_qualify_as_relay_candidates() {
        for a in [
            // Real globally-routable addresses. Deliberately NOT the RFC 5737
            // documentation ranges (192.0.2/198.51.100/203.0.113): those are
            // excluded by `is_documentation()` and would make this vacuous.
            "/ip4/93.184.216.34/tcp/8810",
            "/ip4/8.8.8.8/tcp/8810",
            "/ip6/2606:4700:4700::1111/tcp/8810",
            "/dns4/anchor.example.org/tcp/8810",
            "/dnsaddr/bootstrap.example.org",
        ] {
            let parsed: libp2p::Multiaddr = a.parse().unwrap();
            assert!(
                super::multiaddr_is_public_relay_candidate(&parsed),
                "{a} should qualify as a relay candidate"
            );
        }

        for a in [
            // RFC1918 LAN + Docker bridge.
            "/ip4/192.168.1.10/tcp/8810",
            "/ip4/10.0.0.5/tcp/8810",
            "/ip4/172.17.0.1/tcp/8810",
            // CGNAT / Tailscale — reachable on the overlay, not from outside.
            "/ip4/100.64.12.9/tcp/8810",
            "/ip4/100.127.255.1/tcp/8810",
            // Loopback + link-local.
            "/ip4/127.0.0.1/tcp/8810",
            "/ip4/169.254.1.1/tcp/8810",
            // IPv6 ULA + link-local.
            "/ip6/fd00::1/tcp/8810",
            "/ip6/fe80::1/tcp/8810",
            // RFC 5737 documentation ranges are not globally routable.
            "/ip4/203.0.113.7/tcp/8810",
            "/ip4/192.0.2.1/tcp/8810",
        ] {
            let parsed: libp2p::Multiaddr = a.parse().unwrap();
            assert!(
                !super::multiaddr_is_public_relay_candidate(&parsed),
                "{a} must NOT qualify as a relay candidate"
            );
        }
    }

    /// Reachability *through* someone else's relay means this node is itself
    /// NAT'd — it cannot forward for others regardless of what the address
    /// looks like before the circuit hop.
    #[test]
    fn circuit_addresses_never_qualify_as_relay_candidates() {
        let relay = libp2p::PeerId::random();
        for a in [
            format!("/ip4/93.184.216.34/tcp/8810/p2p/{relay}/p2p-circuit"),
            format!("/dns4/anchor.example.org/tcp/8810/p2p/{relay}/p2p-circuit"),
        ] {
            let parsed: libp2p::Multiaddr = a.parse().unwrap();
            assert!(
                !super::multiaddr_is_public_relay_candidate(&parsed),
                "a /p2p-circuit address must never make us a relay: {a}"
            );
        }
    }

    #[test]
    fn relay_circuit_address_gets_our_suffix() {
        let pid = libp2p::PeerId::random();
        let relay = libp2p::PeerId::random();
        // A relay-reservation listener ends in /p2p-circuit; our id appends.
        let circuit = addr(&format!(
            "/ip4/203.0.113.9/tcp/8810/p2p/{relay}/p2p-circuit"
        ));
        let s = ensure_p2p_suffix(circuit, pid).to_string();
        assert!(s.ends_with(&format!("/p2p-circuit/p2p/{pid}")), "got {s}");
    }

    #[test]
    fn union_dedups_listener_and_external_overlap() {
        let pid = libp2p::PeerId::random();
        let candidates = vec![
            addr("/ip4/203.0.113.5/tcp/8810"),
            addr("/ip4/203.0.113.5/tcp/8810"), // same addr present in both sets
        ];
        let list = build_reachable_multiaddr_list(candidates.into_iter(), pid);
        assert_eq!(list.len(), 1);
    }
}

#[cfg(test)]
mod gossip_clock_tests {
    use super::*;

    fn ping_at(timestamp: u64) -> SwarmMessage {
        SwarmMessage::HealthPing {
            nonce: 1,
            timestamp,
            node_id: Some(crate::types::NodeId([7u8; 32])),
            active_request_count: 0,
        }
    }

    fn parts_list_at(secs: i64) -> SwarmMessage {
        let mut announce = crate::model::manifest::shard_announce(
            &crate::model::registry::ModelRegistry::new(),
            crate::types::NodeId([7u8; 32]),
            vec![],
            vec![],
        );
        announce.timestamp = chrono::DateTime::from_timestamp(secs, 0).unwrap();
        SwarmMessage::ShardAnnounce(announce)
    }

    /// #416: a computer whose clock is a week's drift fast (33 s, measured on
    /// the live swarm) is heard — its parts list and its health ping alike —
    /// while one stamped past the bound, either way, is still dropped.
    #[test]
    fn gossip_from_a_clock_a_minute_fast_is_heard_and_one_far_off_is_not() {
        let now: u64 = 1_793_967_820;
        for ahead in [0, 33, 60, GOSSIP_AHEAD_SECS] {
            assert!(
                !gossip_out_of_time(&ping_at(now + ahead), now),
                "{ahead} s ahead"
            );
            assert!(
                !gossip_out_of_time(&parts_list_at((now + ahead) as i64), now),
                "a parts list {ahead} s ahead"
            );
        }
        assert!(gossip_out_of_time(
            &ping_at(now + GOSSIP_AHEAD_SECS + 1),
            now
        ));
        assert!(gossip_out_of_time(
            &parts_list_at((now + 3_600) as i64),
            now
        ));
        assert!(!gossip_out_of_time(
            &ping_at(now - GOSSIP_MAX_AGE_SECS),
            now
        ));
        assert!(gossip_out_of_time(
            &ping_at(now - GOSSIP_MAX_AGE_SECS - 1),
            now
        ));

        // Credit gossip keeps the ledger's bound, which refuses past it anyway
        // (with a warning per message) — so it is still dropped quietly here.
        let credit_at = |secs: u64| {
            SwarmMessage::CreditGossip(crate::types::CreditGossip {
                node_id: crate::types::NodeId([7u8; 32]),
                balance_bucket: 0,
                timestamp: chrono::DateTime::from_timestamp(secs as i64, 0).unwrap(),
                signature: vec![1],
            })
        };
        let ledger_ahead = crate::credit::ledger::CLOCK_SKEW_TOLERANCE_SECS.unsigned_abs();
        assert!(!gossip_out_of_time(&credit_at(now + ledger_ahead), now));
        assert!(gossip_out_of_time(&credit_at(now + 33), now));
    }
}
