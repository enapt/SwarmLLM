//! Request/response handlers for the libp2p request_response substream.
//!
//! `handle_request` services inbound `SwarmRequest` (Message/PEX, ShardTransfer,
//! PrefixKvFetch, TensorPayload). `handle_response` processes inbound replies
//! to our outbound requests (PEX response, ShardData chunks, TensorPayload
//! results, PrefixKvData snapshots, plain Ack).
//!
//! Both fire from `events.rs::handle_swarm_event` when the swarm surfaces a
//! `request_response::Event::Message`. They mutate a wide swath of
//! NetworkManager state: `pex_inbound_timestamps`, `pending_shard_requests`,
//! `pending_prefix_kv_*`, `shard_*` progress maps.

use libp2p::request_response::{self, OutboundRequestId};

use crate::model::acquisition::AcquisitionCommand;
use crate::network::helpers::{is_non_public_addr, label_address_with_peer};
use crate::network::protocol::{PrefixKvDataResp, SwarmRequest, SwarmResponse};
use crate::types::{NetworkCommand, SwarmMessage};

use super::{
    NetworkManager, MAX_INBOUND_PREFIX_FETCHES, MAX_INBOUND_SHARD_FETCHES,
    MAX_PENDING_SHARD_REQUESTS, PEX_MAX_PER_WINDOW, PEX_WINDOW,
};

impl NetworkManager {
    /// The computers that reach the swarm only through this node — reserved on
    /// it over its own network (`relay::OwnNetworkReservers`), still connected
    /// — each as `helpers::bare_circuit_through` names it, for `asker`'s
    /// peer-exchange answer (#586). Only while this node carries circuits, and
    /// only to an asker that reads the bare form (`features::PEX_CIRCUITS`): an
    /// older one would dial it as given and fail.
    fn circuits_to_name_for(&self, asker: &libp2p::PeerId) -> Vec<String> {
        let reads_them = self
            .peer_to_node
            .get(asker)
            .map(|node| node.clone())
            .is_some_and(|node| self.target_speaks(&node, crate::types::features::PEX_CIRCUITS));
        crate::network::helpers::circuits_to_name(
            self.shared_state.relay_for_now(),
            reads_them,
            *self.swarm.local_peer_id(),
            asker,
            &self.own_network_reservers,
            |peer| self.swarm.is_connected(peer),
        )
    }

    pub(super) async fn handle_request(
        &mut self,
        peer: libp2p::PeerId,
        request: SwarmRequest,
        channel: request_response::ResponseChannel<SwarmResponse>,
    ) {
        self.refresh_peer_last_seen(&peer);
        match request {
            SwarmRequest::Message(mut msg) => {
                // Handle PEX messages inline instead of forwarding to dispatcher
                match *msg {
                    SwarmMessage::PeerExchangeRequest => {
                        let now_pex = std::time::Instant::now();
                        self.pex_inbound_timestamps
                            .retain(|t| now_pex.duration_since(*t) < PEX_WINDOW);
                        if self.pex_inbound_timestamps.len() >= PEX_MAX_PER_WINDOW {
                            tracing::debug!(%peer, limit = PEX_MAX_PER_WINDOW, window_secs = PEX_WINDOW.as_secs(), "PEX rate limit exceeded, dropping request");
                            let _ = self
                                .swarm
                                .behaviour_mut()
                                .request_response
                                .send_response(channel, SwarmResponse::Ack);
                            return;
                        }
                        self.pex_inbound_timestamps.push(now_pex);
                        tracing::debug!(%peer, "Handling PEX request");
                        // Respond with known peers' addresses (never our own):
                        // `helpers::pex_answer` chooses which, a few per peer,
                        // connected peers first, in a new order each answer (#465).
                        //
                        // Every address is terminated with `/p2p/<peer_id>`.
                        // The receiver's only way to tell whose address it has
                        // been handed is to read it off the address itself, and
                        // it needs that answer twice: to skip a peer it is
                        // already connected to, and to run the not-a-SwarmLLM-node
                        // gate. A bare address answers neither, so it becomes an
                        // unconditional dial — which is how one peer with a
                        // reachable public TCP address collected a fresh
                        // duplicate connection on every PEX round, up to
                        // `max_connections_per_peer`, until the request_response
                        // layer started picking a dead one (gotcha #405).
                        let local_node_id = self.shared_state.identity.node_id();
                        let known: Vec<(bool, Vec<String>)> = self
                            .shared_state
                            .peer_registry
                            .iter()
                            .filter(|entry| entry.key() != local_node_id)
                            .map(|entry| {
                                let peer_id = entry
                                    .peer_id_bytes
                                    .as_deref()
                                    .and_then(|b| libp2p::PeerId::from_bytes(b).ok());
                                let connected =
                                    peer_id.is_some_and(|p| self.swarm.is_connected(&p));
                                let addrs = entry
                                    .addresses
                                    .iter()
                                    .map(|addr| label_address_with_peer(addr, peer_id))
                                    .filter(|addr| !is_non_public_addr(addr))
                                    .collect::<Vec<_>>();
                                (connected, addrs)
                            })
                            .filter(|(_, addrs)| !addrs.is_empty())
                            .collect();
                        let circuits = self.circuits_to_name_for(&peer);
                        let peers = crate::network::helpers::pex_answer(
                            known,
                            circuits,
                            &mut rand::thread_rng(),
                        );
                        // Our coordinate as it stands now: the asker times this
                        // answer and needs our position for that very sample (#91).
                        let pex_resp = SwarmMessage::PeerExchangeResponse(
                            crate::types::PeerExchangeResponse {
                                peers,
                                coord: self.shared_state.network_coord_now(),
                            },
                        );
                        let resp = SwarmResponse::Message(Box::new(pex_resp));
                        if self
                            .swarm
                            .behaviour_mut()
                            .request_response
                            .send_response(channel, resp)
                            .is_err()
                        {
                            tracing::debug!(%peer, "Failed to send PEX response (channel closed)");
                        }
                        return;
                    }
                    SwarmMessage::PeerExchangeResponse(ref pex_resp) => {
                        // SEC: Only process PEX from registered peers to prevent topology manipulation
                        let is_registered = self
                            .peer_to_node
                            .get(&peer)
                            .is_some_and(|n| self.shared_state.peer_registry.contains_key(&*n));
                        if !is_registered {
                            tracing::debug!(%peer, "Ignoring PEX response from unregistered peer");
                        } else {
                            tracing::debug!(%peer, count = pex_resp.peers.len(), "Received PEX response (via request)");
                            self.handle_pex_response(peer, &pex_resp.peers);
                        }
                        // ACK and return
                        let _ = self
                            .swarm
                            .behaviour_mut()
                            .request_response
                            .send_response(channel, SwarmResponse::Ack);
                        return;
                    }
                    SwarmMessage::RelayedEnvelope(env) => {
                        // NETWORKING_PLAN Phase 1 — handled inline like PEX (in
                        // the NetworkManager, not the dispatch loop): either
                        // forward to the target or open + inject the inner
                        // message. An ACK means the TARGET took it (#610):
                        // carried on, the hop is answered when the target
                        // answers; not taken, it is left unanswered, and the
                        // sender's request fails now instead of its caller
                        // waiting out a first-token budget.
                        let channel = match self.handle_relayed_envelope(peer, env) {
                            super::relay::RelayHop::Taken => channel,
                            super::relay::RelayHop::SentOn(onward) => {
                                let held = super::PendingRrSend::hops_held_for(
                                    self.pending_rr_observability.values(),
                                    &peer,
                                );
                                match self.pending_rr_observability.get_mut(&onward) {
                                    Some(pending) if held < super::MOST_HOPS_HELD_PER_PEER => {
                                        pending.answer_upstream = Some((peer, channel));
                                        return;
                                    }
                                    // Past the cap: acknowledged on receipt,
                                    // as a relay always did.
                                    _ => channel,
                                }
                            }
                            super::relay::RelayHop::NotTaken => {
                                drop(channel);
                                return;
                            }
                        };
                        let _ = self
                            .swarm
                            .behaviour_mut()
                            .request_response
                            .send_response(channel, SwarmResponse::Ack);
                        return;
                    }
                    _ => {
                        // Attach sender peer identity for messages that need it
                        match &mut *msg {
                            SwarmMessage::VisionEncodeRequest(ref mut req) => {
                                req.sender_peer_bytes = Some(peer.to_bytes());
                            }
                            SwarmMessage::TpAllReduceRequest(ref mut req) => {
                                req.sender_peer_bytes = Some(peer.to_bytes());
                            }
                            _ => {}
                        }
                        // Forward all other messages to dispatcher with authenticated sender
                        tracing::debug!(%peer, "Handling protocol message request");
                        let is_stream_token = matches!(&*msg, SwarmMessage::StreamingToken(_));
                        // A hand-off someone is waiting on (#610): see below.
                        let someone_waits = matches!(&*msg, SwarmMessage::RemoteGenerateRequest(_));
                        if let Err(e) = self.dispatch_authenticated(Some(&peer), *msg) {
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
                                    "Dispatcher backpressured, dropping request message"
                                );
                            }
                            // An acknowledgement must come from the code that
                            // accepted the message, and nothing did. A peer
                            // that can act on the truth is told it (gotcha
                            // #438); an older one could not decode the reply
                            // and gets the ACK it always got.
                            if is_stream_token
                                && self.peer_advertises(
                                    &peer,
                                    swarmllm_types::node::features::RESEND_TOKENS,
                                )
                            {
                                if self
                                    .swarm
                                    .behaviour_mut()
                                    .request_response
                                    .send_response(channel, SwarmResponse::Dropped)
                                    .is_err()
                                {
                                    tracing::debug!(%peer, "Failed to send Dropped (channel closed)");
                                }
                                return;
                            }
                            // A hand-off is left unanswered: its sender's send
                            // fails at once, and the caller waiting on it
                            // re-plans now instead of sitting out a first-token
                            // budget for work nothing here took (#610). Every
                            // sender already reads a closed stream as a failure.
                            if someone_waits {
                                drop(channel);
                                return;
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
                // NET-M7: Log send_response errors
                if self
                    .swarm
                    .behaviour_mut()
                    .request_response
                    .send_response(channel, SwarmResponse::Ack)
                    .is_err()
                {
                    tracing::debug!(%peer, "Failed to send ACK (channel closed)");
                }
            }
            SwarmRequest::ShardTransfer(shard_req) => {
                // SEC: Only serve shards to peers in our peer_registry (authenticated + known).
                // Without this, any node that completes a Noise handshake can exfiltrate shards.
                let peer_node_id = self.peer_to_node.get(&peer).map(|r| r.clone());
                if let Some(ref nid) = peer_node_id {
                    if !self.shared_state.peer_registry.contains_key(nid) {
                        tracing::warn!(%peer, "Shard transfer from unknown peer — rejecting");
                        let _ = self.swarm.behaviour_mut().request_response.send_response(
                            channel,
                            SwarmResponse::ShardData(crate::types::ShardResponse::empty()),
                        );
                        return;
                    }
                } else {
                    tracing::warn!(%peer, "Shard transfer from unmapped peer — rejecting");
                    let _ = self.swarm.behaviour_mut().request_response.send_response(
                        channel,
                        SwarmResponse::ShardData(crate::types::ShardResponse::empty()),
                    );
                    return;
                }

                tracing::info!(
                    %peer,
                    model = %shard_req.shard_id.model_id,
                    index = shard_req.shard_id.index,
                    offset = shard_req.chunk_offset,
                    chunk_size = shard_req.chunk_size,
                    "Shard transfer request"
                );

                // This node's copy of the model is not the swarm's upload and
                // is being switched (`ModelRegistry::model_is_withheld`): its
                // parts are offered to nobody, so a peer still holding an old
                // claim of ours is answered as if we had none.
                if self
                    .shared_state
                    .model_registry
                    .model_is_withheld(&shard_req.shard_id.model_id)
                {
                    tracing::info!(
                        %peer,
                        model = %shard_req.shard_id.model_id,
                        index = shard_req.shard_id.index,
                        "Not serving a part of a copy that is not the swarm's upload"
                    );
                    let _ = self.swarm.behaviour_mut().request_response.send_response(
                        channel,
                        SwarmResponse::ShardData(crate::types::ShardResponse::empty()),
                    );
                    return;
                }

                // This node holds back on a metered connection (#277,
                // `daemon::metered`): a part would go up the metered link, so
                // the peer is answered as if we had none and fetches it from
                // another holder (`retry_shard_or_fallback` — no penalty). Our
                // holder claim stays: the copy is still here, and is served
                // again once the connection is not metered.
                if self.shared_state.metered_hold_now() {
                    tracing::debug!(
                        %peer,
                        model = %shard_req.shard_id.model_id,
                        index = shard_req.shard_id.index,
                        "Not serving a part — this connection is metered"
                    );
                    let _ = self.swarm.behaviour_mut().request_response.send_response(
                        channel,
                        SwarmResponse::ShardData(crate::types::ShardResponse::empty()),
                    );
                    return;
                }

                // SEC: do the disk read + bandwidth-throttle sleep OFF the
                // swarm event loop (gotcha #11). Awaiting them inline
                // suspends ALL network activity for the duration — at a
                // 1 Mbps cap, a 4 MB chunk would freeze the loop ~32s.
                // Stash the channel and spawn a task that posts the
                // response back via internal_cmd_tx; same pattern as the
                // PrefixKvFetch path immediately below.
                if self.pending_shard_responses.len() >= MAX_INBOUND_SHARD_FETCHES {
                    tracing::warn!(%peer, "ShardTransfer: inbound queue full, replying busy");
                    self.upload_pacer.answered_busy_before_grant(
                        peer,
                        super::upload_pacer::Fetched::Part(shard_req.shard_id.clone()),
                    );
                    self.answer_part_request_busy(channel, &peer, BUSY_QUEUE_FULL_RETRY);
                    return;
                }
                let bw_limit = self
                    .shared_state
                    .cfg()
                    .resources
                    .shard_upload_mbps(self.shared_state.contribution());
                // ONE upload limit for every part served (#335): the answer
                // books its share on the node's one timeline and goes when its
                // share ends — fewer bytes than asked where the limit is low,
                // busy where the queue would keep the downloader past its
                // patience. It was a wait per request, so N parts at once went
                // up at N times the limit. No network holds more than half of
                // it (#340), counted by the connection's own network.
                let from = super::upload_pacer::network_share_on().then(|| {
                    self.peer_remote_addrs
                        .get(&peer)
                        .map_or(crate::network::helpers::NetGroup::UNADDRESSED, |r| r.group)
                });
                let (prepared, release) = match self.prepare_shard_read(&shard_req) {
                    Some((path, offset, asked, model_id, shard_index)) => {
                        // A reply crossing this computer comes first (#642).
                        let yielding = self.uploads_yield_now();
                        // Its size follows how the last answer fared (#642).
                        let asking = self.asking(
                            peer,
                            super::upload_pacer::Fetched::Part(shard_req.shard_id.clone()),
                            offset,
                        );
                        let (grant, news) = self.upload_pacer.grant(
                            std::time::Instant::now(),
                            asking,
                            asked,
                            bw_limit,
                            from,
                            yielding,
                        );
                        super::upload_pacer::log_size_news(&peer, news);
                        match grant {
                            super::upload_pacer::Grant::Serve { bytes, release } => {
                                (Some((path, offset, bytes, model_id, shard_index)), release)
                            }
                            super::upload_pacer::Grant::Busy { retry_after, why } => {
                                tracing::debug!(
                                    %peer,
                                    model = %shard_req.shard_id.model_id,
                                    index = shard_req.shard_id.index,
                                    retry_after_ms = retry_after.as_millis() as u64,
                                    upload_mbps = bw_limit,
                                    network_share =
                                        why == super::upload_pacer::BusyWhy::NetworkShare,
                                    ?why,
                                    "ShardTransfer: the upload limit is spoken for — replying busy"
                                );
                                self.answer_part_request_busy(channel, &peer, retry_after);
                                return;
                            }
                        }
                    }
                    None => (None, std::time::Instant::now()),
                };
                let granted_at = std::time::Instant::now();
                let ticket = uuid::Uuid::new_v4();
                self.pending_shard_responses
                    .insert(ticket, (granted_at, peer, channel));
                let net_tx = self.internal_cmd_tx.clone();
                // Moved into the task so the count happens where the bytes are,
                // off the swarm event loop.
                let shared_for_count = self.shared_state.clone();
                tokio::spawn(async move {
                    let mut held = false;
                    let (data, total_size) = match prepared {
                        Some((path, offset, chunk_size, model_id, shard_index)) => {
                            let resp = super::shard_transfer::read_shard_chunk_async(
                                path,
                                offset,
                                chunk_size,
                                model_id,
                                shard_index,
                            )
                            .await;
                            // Sent when its share of the upload limit ends
                            // (booked above; at once with no limit); a failed
                            // read is answered at once. Only part serving is
                            // paced, never a tensor forward — and a reply that
                            // began crossing this computer while the answer
                            // waited turns it busy (#642).
                            if matches!(&resp, SwarmResponse::ShardData(sr) if !sr.data.is_empty())
                            {
                                tokio::time::sleep_until(tokio::time::Instant::from_std(release))
                                    .await;
                                held = super::upload_pacer::turned_busy_at_release(
                                    granted_at,
                                    release,
                                    &shared_for_count.metrics.inference,
                                );
                            }
                            match resp {
                                SwarmResponse::ShardData(_) if held => (Vec::new(), 0),
                                SwarmResponse::ShardData(sr) => {
                                    // Counted HERE, beside the throttle, so the
                                    // figure and the cap can never describe
                                    // different sets of bytes.
                                    //
                                    // That means bytes READ, not bytes
                                    // delivered: if `net_tx` is closed below,
                                    // this chunk is counted and never sent.
                                    // Deliberate — the alternative is a counter
                                    // that disagrees with the limit it exists to
                                    // make checkable, and the only way to reach
                                    // that branch is a daemon already shutting
                                    // down, where the counter dies with it.
                                    shared_for_count.metrics.shard_bytes_out.fetch_add(
                                        sr.data.len() as u64,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    (sr.data, sr.total_size)
                                }
                                _ => (Vec::new(), 0),
                            }
                        }
                        None => (Vec::new(), 0),
                    };
                    let bytes_served = data.len() as u64;
                    let cmd = NetworkCommand::DeliverShardResponse {
                        ticket,
                        data,
                        total_size,
                        held,
                    };
                    if net_tx.send(cmd).await.is_err() {
                        tracing::debug!(
                            %ticket,
                            bytes_served,
                            "ShardTransfer: internal_cmd_tx closed before delivery"
                        );
                    }
                });
            }
            SwarmRequest::ModelHeaderFetch(req) => self.serve_model_header(peer, req, channel),
            SwarmRequest::PrefixKvFetch(req) => {
                // Item 8 Phase 2b: inbound cross-node prefix KV fetch.
                // Authenticated-peer gate mirrors TensorPayload. Spawn a
                // task to pull the snapshot from the local worker via IPC,
                // and stash the ResponseChannel so the eventual
                // `DeliverPrefixKvResponse` command can emit the reply.
                let peer_node_id = self.peer_to_node.get(&peer).map(|r| r.clone());
                let is_authenticated = match &peer_node_id {
                    Some(nid) => self.shared_state.peer_registry.contains_key(nid),
                    None => false,
                };
                // Serving this hands over `SnapshotHeader.tokens` — the prompt
                // itself, as token IDs — so it is gated on the same opt-in as
                // the announce. Refused with the ordinary empty response rather
                // than an error, so a scanner cannot tell a refusal from a
                // cache that simply does not hold that block.
                let sharing_enabled = self
                    .shared_state
                    .cfg()
                    .inference
                    .share_prefix_cache_with_peers;
                // A model kept on this computer shares nothing of its prompts,
                // whatever the node-wide setting says (#251).
                let kept = self.shared_state.kept_on_this_computer(&req.model_id);
                // A snapshot is megabytes up a metered link (#277).
                let metered = self.shared_state.metered_hold_now();
                if !is_authenticated || !sharing_enabled || kept || metered {
                    if !is_authenticated {
                        tracing::warn!(%peer, "PrefixKvFetch from unauthenticated peer — rejecting");
                    } else if metered {
                        tracing::debug!(%peer, "PrefixKvFetch declined — this connection is metered");
                    } else if kept {
                        tracing::debug!(
                            %peer,
                            model = %req.model_id,
                            "PrefixKvFetch declined — the model is kept on this computer"
                        );
                    } else {
                        tracing::debug!(
                            %peer,
                            "PrefixKvFetch declined — prefix-cache sharing is off on this node"
                        );
                    }
                    let resp = SwarmResponse::PrefixKvData(PrefixKvDataResp {
                        request_id: req.request_id,
                        payload: None,
                    });
                    let _ = self
                        .swarm
                        .behaviour_mut()
                        .request_response
                        .send_response(channel, resp);
                    return;
                }
                if self.pending_prefix_kv_inbound.len() >= MAX_INBOUND_PREFIX_FETCHES {
                    tracing::warn!(%peer, "PrefixKvFetch: inbound queue full, replying miss");
                    let resp = SwarmResponse::PrefixKvData(PrefixKvDataResp {
                        request_id: req.request_id,
                        payload: None,
                    });
                    let _ = self
                        .swarm
                        .behaviour_mut()
                        .request_response
                        .send_response(channel, resp);
                    return;
                }
                let ticket = uuid::Uuid::new_v4();
                let inner_request_id = req.request_id;
                self.pending_prefix_kv_inbound.insert(
                    ticket,
                    (inner_request_id, std::time::Instant::now(), channel),
                );
                let state = self.shared_state.clone();
                let net_tx = self.internal_cmd_tx.clone();
                let model_id = req.model_id.clone();
                let model_id_for_task = model_id.clone();
                let block_hash = req.block_hash;
                tokio::spawn(async move {
                    let payload = state
                        .model_process_pool
                        .fetch_local_snapshot(&model_id_for_task, block_hash)
                        .await;
                    let cmd = NetworkCommand::DeliverPrefixKvResponse {
                        ticket,
                        request_id: inner_request_id,
                        payload,
                    };
                    if let Err(e) = net_tx.send(cmd).await {
                        tracing::debug!(error = %e, "PrefixKvFetch serve: command send failed");
                    }
                });
                tracing::debug!(
                    %peer,
                    request_id = %inner_request_id,
                    model = %model_id,
                    %ticket,
                    "DIAG: PrefixKvFetch: serving inbound fetch via worker IPC"
                );
            }
            SwarmRequest::TensorPayload(payload) => {
                // SEC: Only accept tensor payloads from authenticated peers in peer_registry.
                // Without this, any node completing a Noise handshake can inject activations
                // into in-flight inference pipelines, corrupting output silently.
                let peer_node_id = self.peer_to_node.get(&peer).map(|r| r.clone());
                let is_authenticated = match &peer_node_id {
                    Some(nid) => self.shared_state.peer_registry.contains_key(nid),
                    None => false,
                };
                if !is_authenticated {
                    tracing::warn!(%peer, "TensorPayload from unauthenticated peer — rejecting");
                    let _ = self
                        .swarm
                        .behaviour_mut()
                        .request_response
                        .send_response(channel, SwarmResponse::Ack);
                    return;
                }

                // Debug: one per forward, so one a token a hop under a split
                // (sweep 2026-11-13; its siblings went to debug on 05-09). The
                // forward's own info line is `DIAG: processing LayerForward
                // locally`.
                tracing::debug!(
                    %peer,
                    payload_len = payload.len(),
                    "DIAG: inbound TensorPayload request"
                );
                if let Some(request_id) = self.handle_tensor_payload(peer, &payload) {
                    // Acknowledge RECEIPT now; the computed result travels back
                    // as its own request (`send_tensor_result_as_request`).
                    //
                    // Until 2026-08-21 the channel was held open and the result
                    // sent as the response — "single substream per token". The
                    // price was that a forward landing on a peer that never
                    // answers was indistinguishable, to the coordinator, from
                    // one that is computing: it waited the whole segment
                    // deadline (300 s, twice in one request that day) where a
                    // missing receipt would have said "dead path" in ten
                    // seconds. With the ACK here and `features::FORWARD_ACK`
                    // advertised, the coordinator's sweep fails an unacknowledged
                    // forward at the ACK deadline and the pipeline fails over.
                    // The compute deadline stays with the pipeline, sized from
                    // measured peer speed — this never reaps a slow answer.
                    // Older coordinators accept both halves unchanged.
                    let acked = self
                        .swarm
                        .behaviour_mut()
                        .request_response
                        .send_response(channel, SwarmResponse::Ack)
                        .is_ok();
                    tracing::debug!(%peer, %request_id, acked, "DIAG: acknowledged tensor forward on receipt");
                } else {
                    // LayerResult or decode failure — just ACK since there's no round-trip
                    if self
                        .swarm
                        .behaviour_mut()
                        .request_response
                        .send_response(channel, SwarmResponse::Ack)
                        .is_err()
                    {
                        tracing::debug!(%peer, "Failed to send tensor ACK (channel closed)");
                    }
                }
            }
            SwarmRequest::RelayedTensor(rt) => {
                // NETWORKING_PLAN tensor relay — handled inline (forward to the
                // target, or open + dispatch if we are the target). The ACK
                // confirms delivery to this hop; the computed result returns as
                // a SEPARATE relayed tensor, never on this substream (avoids the
                // bidirectional-over-relay problem).
                self.handle_relayed_tensor(peer, rt);
                if self
                    .swarm
                    .behaviour_mut()
                    .request_response
                    .send_response(channel, SwarmResponse::Ack)
                    .is_err()
                {
                    tracing::debug!(%peer, "Failed to ACK relayed tensor (channel closed)");
                }
            }
        }
    }

    pub(super) async fn handle_response(
        &mut self,
        peer: libp2p::PeerId,
        request_id: OutboundRequestId,
        response: SwarmResponse,
    ) {
        self.refresh_peer_last_seen(&peer);
        // A header ask (#589) is resolved by ANY answer — one of another kind
        // is a refusal, never a wait for the asker's timeout.
        if self.model_header_arrived(request_id, &response) {
            return;
        }
        match response {
            SwarmResponse::Message(msg) => {
                // Handle PEX response inline
                if let SwarmMessage::PeerExchangeResponse(ref pex_resp) = *msg {
                    // Measure RTT from rr_ping send time
                    if let Some((_sent_peer, sent_at)) = self.ping_sent_times.remove(&request_id) {
                        let rtt_ms = sent_at.elapsed().as_millis() as u32;
                        // Clone NodeId out of peer_to_node Ref before touching peer_registry —
                        // holding a Ref across another DashMap mutating call is the gotcha #10
                        // pattern that has bitten us before.
                        let node_id = self.peer_to_node.get(&peer).map(|r| r.clone());
                        // A LAN's round trip says LAN only for a peer reached at
                        // one of this node's own vouched public addresses (#656).
                        let says_lan = self.peer_remote_addrs.get(&peer).is_some_and(|remote| {
                            super::exchange_says_lan(rtt_ms, &remote.addr, &self.vouched_addresses)
                        });
                        if let Some(node_id) = node_id {
                            if let Some(mut peer_info) =
                                self.shared_state.peer_registry.get_mut(&node_id)
                            {
                                peer_info.latency_ms = Some(rtt_ms);
                                // Auto-detect a LAN peer from a short PHYSICAL round
                                // trip — the sample times a whole exchange, which is
                                // one or two round trips depending on negotiation —
                                // behind this node's own router.
                                if says_lan && !peer_info.is_lan_peer {
                                    peer_info.is_lan_peer = true;
                                    drop(peer_info);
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
                                    tracing::info!(%peer, rtt_ms, lan_peers = count, message = %msg, "LAN peer discovery update");
                                    self.shared_state.emit_activity(
                                        crate::daemon::state::ActivityEvent::new(
                                            "network",
                                            "lan_peer_discovered",
                                            msg,
                                        )
                                        .with_detail_num(count as i64)
                                        .with_toast("success", 8000),
                                    );
                                } else {
                                    tracing::debug!(%peer, rtt_ms, "Peer RTT measured");
                                }
                            }
                            // Feed the network coordinate. **This is its
                            // primary source**, not the tensor path: the
                            // acknowledged-forward samples only exist while
                            // this node is actually serving a distributed
                            // request, so a node that is merely connected
                            // would never accumulate one and would publish
                            // `None` for ever. The PEX ping runs against every
                            // peer on a timer regardless of load, which is
                            // what makes a coordinate converge at all.
                            //
                            // Placed AFTER the `peer_info` borrow above has
                            // been dropped: `observe_network_coord` reads
                            // `peer_registry` itself, and holding a `get_mut`
                            // Ref across another call on the same map is
                            // gotcha #10. The answer carries the peer's coordinate as
                            // it stood when it answered — the right reference for this
                            // sample (#91); an older peer's carries none.
                            self.shared_state.observe_network_coord(
                                &node_id,
                                rtt_ms as f32,
                                pex_resp.coord,
                            );
                            // The same sample prices the peer until a forward
                            // to it is timed (#616) — the raw last one stays
                            // `latency_ms` for the waits built from it.
                            self.shared_state.note_exchange_round_trip(&node_id, rtt_ms);
                        }
                    }
                    // SEC: Only process PEX from registered peers
                    let is_registered = self
                        .peer_to_node
                        .get(&peer)
                        .is_some_and(|n| self.shared_state.peer_registry.contains_key(&*n));
                    if is_registered {
                        tracing::debug!(%peer, count = pex_resp.peers.len(), "Received PEX response");
                        self.handle_pex_response(peer, &pex_resp.peers);
                    } else {
                        tracing::debug!(%peer, "Ignoring PEX response from unregistered peer");
                    }
                    return;
                }
                if let Err(e) = self.dispatch_authenticated(Some(&peer), *msg) {
                    if let Some(burst) = self
                        .shared_state
                        .metrics
                        .channel_metrics
                        .network_out
                        .note_dropped()
                    {
                        tracing::warn!(
                            %peer,
                            error = %e,
                            dropped_since_last = burst.suppressed,
                            nothing_accepted_for_secs = burst.stalled_secs(),
                            total_dropped = burst.total,
                            "Dispatcher backpressured, dropping response message"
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
            SwarmResponse::ShardData(data) => {
                tracing::debug!(
                    %peer,
                    bytes = data.data.len(),
                    total_size = data.total_size,
                    "Received shard data chunk"
                );
                // Before the pending-request lookup on purpose: a late or
                // duplicated response still crossed this node's link and still
                // cost its owner the bandwidth, which is the question this
                // counter answers. It is NOT a count of shards acquired.
                //
                // A relaxed atomic add is the only work done on the event loop
                // here, which is what gotcha #11 requires of this function.
                self.shared_state
                    .metrics
                    .shard_bytes_in
                    .fetch_add(data.data.len() as u64, std::sync::atomic::Ordering::Relaxed);
                // Route to AcquisitionManager — always clean up tracking state
                // NET-C1: Look up by OutboundRequestId for correct correlation
                if let Some((_, shard_id)) = self.pending_shard_requests.remove(&request_id) {
                    // A holder too busy to serve (#335): keep the bytes we have
                    // and ask again at the same offset. Read before the size
                    // cap below, which the busy marker's size would trip.
                    if let Some(retry_after_ms) = data.busy_retry_after_ms() {
                        self.ask_again_after_busy(shard_id, peer, retry_after_ms);
                        return;
                    }
                    // Cap total_size to prevent unbounded download loops from malicious
                    // peers: twice the size every upload is cut at, or the manifest's own
                    // larger size for a part holding a tensor cut whole (a 70B's output
                    // head, 1.41 GB, was refused on every holder), read only past the cut.
                    let registry = &self.shared_state.model_registry;
                    if let Some(max_shard_bytes) = crate::model::manifest::part_claim_past_its_bound(
                        data.total_size,
                        shard_id.index,
                        || registry.get_manifest(&shard_id.model_id),
                    ) {
                        tracing::warn!(
                            %peer,
                            model = %shard_id.model_id,
                            shard = shard_id.index,
                            total_size = data.total_size,
                            max = max_shard_bytes,
                            "Rejecting shard download — total_size exceeds limit"
                        );
                        // The next holder, or the origin — the slot and its
                        // claim go only with the transfer (#418's review: they
                        // stayed parked until the 180 s sweep, at a peer's will).
                        self.retry_shard_or_fallback(shard_id, peer, "total size past the limit");
                        return;
                    }
                    let offset = self
                        .shard_download_progress
                        .get(&shard_id)
                        .map_or(0, |t| t.next_offset);
                    // Empty response = peer doesn't have the shard — retry with next peer or HF
                    if data.total_size == 0 || data.data.is_empty() {
                        tracing::warn!(
                            %peer,
                            model = %shard_id.model_id,
                            shard = shard_id.index,
                            "Peer returned empty shard data — trying next peer or HF fallback"
                        );
                        self.retry_shard_or_fallback(shard_id, peer, "empty response");
                        return;
                    }

                    // Stop here if the user cancelled this model's download.
                    // Checked before the write, so a cancel does not first grow
                    // the file it is about to have deleted.
                    if self.abort_shard_transfer_if_cancelled(&shard_id) {
                        return;
                    }
                    // …or because the shard is now being fetched another way
                    // and this transfer no longer owns the file it would write.
                    if self.abandon_shard_transfer_if_not_ours(&shard_id) {
                        return;
                    }
                    // A chunk arrived, so this transfer is not stalled. The
                    // auto-manage sweep reads this; without the refresh it is
                    // measuring time since the transfer STARTED and declares a
                    // healthy slow download dead at 180 s.
                    self.shared_state
                        .models
                        .note_p2p_transfer_progress(&shard_id);

                    // NetworkManager is the sole writer for shard chunks (both
                    // user-initiated acquisitions and auto-manage P2P downloads),
                    // on the blocking pool: the write waited 100-400 ms on the
                    // disk here, with every message of this node behind it (#619).
                    self.write_received_chunk(ReceivedChunk {
                        shard_id,
                        peer,
                        offset,
                        total_size: data.total_size,
                        data: data.data,
                    });
                } else {
                    tracing::warn!(
                        %peer,
                        "Received shard data but no pending request found"
                    );
                }
            }
            SwarmResponse::TensorPayload(payload) => {
                // Tensor data in a response (e.g. LayerResult sent as response)
                tracing::info!(
                    %peer,
                    payload_len = payload.len(),
                    "DIAG: received TensorPayload response"
                );
                let _ = self.handle_tensor_payload(peer, &payload);
            }
            SwarmResponse::Ack => {
                tracing::debug!(%peer, "Received ACK");
            }
            SwarmResponse::Dropped => {
                // The re-send, when there is one, was scheduled where the
                // pending-send entry was still in hand (`events.rs`).
                tracing::debug!(%peer, "Received Dropped — the peer could not take the message");
            }
            // Answered above, or an answer for no ask (timed out).
            SwarmResponse::ModelHeaderData(_) => {}
            SwarmResponse::PrefixKvData(resp) => {
                // Item 8 Phase 2: route to the caller's oneshot via the
                // Uuid→libp2p OutboundRequestId mapping. SharedState owns
                // the oneshot so the daemon caller's RAII guard can clean
                // up on cancellation without us noticing.
                let bytes_len = resp.payload.as_ref().map(|b| b.len()).unwrap_or(0);
                let hit = resp.payload.is_some();
                tracing::debug!(
                    %peer,
                    ?request_id,
                    inner_request_id = %resp.request_id,
                    hit,
                    bytes_len,
                    "DIAG: received PrefixKvData response"
                );
                if let Some(uuid) = self.pending_prefix_kv_outbound.remove(&request_id) {
                    if let Some((_, tx)) = self.shared_state.pending_prefix_kv_fetches.remove(&uuid)
                    {
                        let _ = tx.send(resp.payload);
                    } else {
                        tracing::debug!(
                            %peer,
                            fetch_uuid = %uuid,
                            "PrefixKvData response: no matching oneshot (caller cancelled?)"
                        );
                    }
                } else {
                    tracing::debug!(
                        %peer,
                        ?request_id,
                        "PrefixKvData response for unknown fetch (already timed out?)"
                    );
                }
            }
        }
    }
}

/// A chunk of a part a peer sent, to be written to its file
/// ([`NetworkManager::write_received_chunk`]).
pub(super) struct ReceivedChunk {
    pub(super) shard_id: crate::types::ShardId,
    pub(super) peer: libp2p::PeerId,
    /// Where in the part it starts — where the transfer's record stood.
    pub(super) offset: u64,
    /// The part's size, as its sender stated it (bounded before this).
    pub(super) total_size: u64,
    pub(super) data: Vec<u8>,
}

/// A received chunk's write, done on the blocking pool and posted back to the
/// event loop (`chunk_written_rx`), which carries the transfer on
/// ([`NetworkManager::after_chunk_write`]).
pub(super) struct ChunkWritten {
    pub(super) shard_id: crate::types::ShardId,
    pub(super) peer: libp2p::PeerId,
    pub(super) offset: u64,
    pub(super) chunk_len: u64,
    pub(super) total_size: u64,
    pub(super) outcome: Result<(), crate::error::SwarmError>,
}

/// Are received chunks written on the blocking pool (#619)? Off
/// (`SWARMLLM_CHUNK_WRITE=loop`), on the event loop, as before 2026-12-17.
fn writes_chunks_off_the_loop() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| {
        std::env::var("SWARMLLM_CHUNK_WRITE").is_ok_and(|v| v.eq_ignore_ascii_case("loop"))
    })
}

impl NetworkManager {
    /// **The one place a chunk a peer sent is written** (guard
    /// `the_network_loop_never_writes_a_chunk_inline`). On the blocking pool:
    /// on the event loop the 8 MiB write waited 100-400 ms on the disk while
    /// the kernel flushed dirty pages (both this project's nodes, off the
    /// processor; under WSL2 sometimes on it, reclaiming), with every ping,
    /// gossip message and split token of this node behind it (#619). Its
    /// completion comes back through `chunk_written_tx` and the transfer goes
    /// on from there — the next chunk is asked only once this one is written,
    /// as before, so one write a part is in flight at most, and the record of
    /// it (`chunk_writes_in_flight`) keeps a second start of the part from
    /// calling the transfer stranded meanwhile. Prior art: libtorrent's disk
    /// thread — the network thread never waits on a piece write; the write is
    /// queued and its completion posted back, as #108 does for the hash.
    pub(super) fn write_received_chunk(&mut self, chunk: ReceivedChunk) {
        let ReceivedChunk {
            shard_id,
            peer,
            offset,
            total_size,
            data,
        } = chunk;
        let chunk_len = data.len() as u64;
        tracing::debug!(
            model = %shard_id.model_id,
            shard = shard_id.index,
            write_offset = offset,
            chunk_len,
            total_size,
            off_the_loop = writes_chunks_off_the_loop(),
            "DIAG: writing shard chunk to disk"
        );
        if !writes_chunks_off_the_loop() {
            let outcome =
                self.shard_store
                    .write_chunk(&shard_id.model_id, shard_id.index, offset, &data);
            self.after_chunk_write(ChunkWritten {
                shard_id,
                peer,
                offset,
                chunk_len,
                total_size,
                outcome,
            });
            return;
        }
        self.chunk_writes_in_flight.insert(shard_id.clone());
        let store = self.shard_store.clone();
        let written_tx = self.chunk_written_tx.clone();
        tokio::spawn(async move {
            let (model_id, index) = (shard_id.model_id.clone(), shard_id.index);
            let outcome = tokio::task::spawn_blocking(move || {
                store.write_chunk(&model_id, index, offset, &data)
            })
            .await
            .unwrap_or_else(|e| {
                Err(crate::error::SwarmError::Internal(format!(
                    "chunk write task failed: {e}"
                )))
            });
            let _ = written_tx
                .send(ChunkWritten {
                    shard_id,
                    peer,
                    offset,
                    chunk_len,
                    total_size,
                    outcome,
                })
                .await;
        });
    }

    /// A received chunk is written (or its write failed): carry the transfer
    /// on — the next chunk, or the part's check once the last has landed. On
    /// the event loop. A transfer that ended while its chunk was written —
    /// cancelled, its file handed to another download, or forgotten — goes no
    /// further.
    pub(super) fn after_chunk_write(&mut self, written: ChunkWritten) {
        let ChunkWritten {
            shard_id,
            peer,
            offset,
            chunk_len,
            total_size,
            outcome,
        } = written;
        self.chunk_writes_in_flight.remove(&shard_id);
        if !self.shard_download_progress.contains_key(&shard_id)
            || self.abort_shard_transfer_if_cancelled(&shard_id)
            || self.abandon_shard_transfer_if_not_ours(&shard_id)
        {
            tracing::debug!(
                model = %shard_id.model_id,
                shard = shard_id.index,
                offset,
                "A part's transfer ended while its chunk was written — going no further"
            );
            return;
        }
        // AcquisitionManager only tracks progress and verifies the final file;
        // this node writes every chunk itself (p2p dual-writer race fix).
        if let Err(e) = outcome {
            crate::log_failure!(
                &e,
                model = %shard_id.model_id,
                shard = shard_id.index,
                error = %e,
                "Failed to write P2P shard chunk to disk"
            );
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "download",
                    "shard_write_failed",
                    format!(
                        "Failed to write part {} of {} to disk: {}",
                        crate::types::ShardId::display_index_short(shard_id.index),
                        shard_id.model_id,
                        e
                    ),
                )
                .with_model(shard_id.model_id.0.clone())
                .with_detail_num(shard_id.index as i64)
                .with_toast("error", 6000),
            );
            // Asking for the rest would write it past a hole (#191).
            self.end_transfer_after_a_write_failure(&shard_id);
            return;
        }
        // Written: the record moves past it, noting who sent it —
        // a failed check may blame only a part's one sender (#191).
        self.shard_download_progress
            .entry(shard_id.clone())
            .or_insert_with(|| super::shard_transfer::PartTransfer::starting_at(offset))
            .landed(peer, offset, chunk_len);
        self.announce_part_progress(&shard_id, offset.saturating_add(chunk_len), total_size);

        // Tell AcquisitionManager, if it has a job for this model
        // (user-initiated downloads via the "Download" button), where a
        // chunk that reached the disk starts and how long it is — never
        // the chunk: a job counts progress, and the copy cost the loop
        // an 8 MiB clone a chunk (#619). Auto-manage P2P downloads
        // don't have jobs; this node writes every chunk itself either way.
        if let Some(ref acq_tx) = self.acquisition_tx {
            let _ = acq_tx.try_send(AcquisitionCommand::ShardDataReceived {
                shard_id: shard_id.clone(),
                offset,
                chunk_len,
                total_size,
            });
        }

        // How long this chunk actually took: `shard_last_progress_at`
        // is stamped when the request is sent and again on every
        // continuation, so the stored value is when the PREVIOUS
        // chunk was asked for. Read it before the update below.
        //
        // This used to assign `chunk_len` straight into a field
        // named bytes-per-SECOND — a size reported as a rate. At a
        // 32 MiB chunk taking ~26 s the dashboard read 33.5 MB/s
        // for a 1.26 MB/s transfer, and `eta_secs` in
        // `admin_models::helpers` divides the remaining bytes by
        // this figure, so the time remaining was short by the same
        // factor and never converged.
        let chunk_secs = self
            .shard_last_progress_at
            .get(&shard_id)
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        // What this holder delivered, for the ranking of this
        // part's holders and of every next part's (#517 C): the
        // chunk's rate times the parts it is sending us, this one
        // included — its delivery to this node as a whole. A slow
        // holder answers in small pieces, so they are summed (#774).
        let holder = self.peer_to_node.get(&peer).map(|r| r.clone());
        let reading = self
            .shard_download_progress
            .get_mut(&shard_id)
            .and_then(|t| t.rate_reading(peer, chunk_len, chunk_secs));
        if let (Some(holder), Some((bytes, secs))) = (&holder, reading) {
            let from_it = self
                .shared_state
                .models
                .p2p_transfers_by_source(&shard_id)
                .get(holder)
                .copied()
                .unwrap_or(0)
                + 1;
            self.shared_state
                .models
                .note_part_rate_from(holder, bytes, secs, from_it);
        }

        // Update acquisition_progress so the frontend download bar moves
        if let Some(mut entry) = self
            .shared_state
            .models
            .acquisition_progress
            .get_mut(&shard_id.model_id)
        {
            entry.downloaded_bytes = entry.downloaded_bytes.saturating_add(chunk_len);
            if let Some(sp) = entry.shard_progress.get_mut(&shard_id.index) {
                sp.downloaded_bytes = sp.downloaded_bytes.saturating_add(chunk_len);
            }
            // A rate needs both terms. An immeasurably short gap is
            // no measurement, so the previous figure is kept rather
            // than replaced by a division that would blow up.
            if chunk_len > 0 && chunk_secs > 0.001 {
                entry.speed_bytes_per_sec = (chunk_len as f64 / chunk_secs) as u64;
            }
        }

        // Update progress tracking
        let new_offset = offset + chunk_len;
        if new_offset < total_size {
            // More chunks needed — re-register and request next chunk
            // SEC: enforce cap even for continuation requests to prevent unbounded growth
            if self.pending_shard_requests.len() >= MAX_PENDING_SHARD_REQUESTS {
                // Don't just drop the local maps: that leaves
                // `acquisition_progress` / `p2p_download_permits`
                // orphaned (UI shows perpetual download, semaphore
                // permit blocks future fetches). Route through the
                // standard retry/fallback path so HF takeover and
                // permit release happen.
                tracing::warn!(
                    %peer,
                    model = %shard_id.model_id,
                    index = shard_id.index,
                    "Shard download continuation dropped — pending_shard_requests at cap; routing to retry/fallback"
                );
                self.retry_shard_or_fallback(
                    shard_id,
                    peer,
                    "pending_shard_requests at cap on continuation",
                );
            } else {
                self.shard_last_progress_at
                    .insert(shard_id.clone(), std::time::Instant::now());
                // A holder that served a chunk is not busy, and
                // busy answers count only while nothing lands
                // (#335): a long part on a busy swarm may take many
                // — nothing from that holder, of any part (#340).
                self.shard_busy_holders.remove(&shard_id);
                self.note_chunk_landed_from(&peer);

                let next_req = crate::types::ShardRequest {
                    shard_id: shard_id.clone(),
                    chunk_offset: new_offset,
                    chunk_size: crate::network::protocol::SHARD_CHUNK_SIZE,
                };
                // A holder measured giving this part less than half
                // what another has for it hands the rest over at
                // this chunk's end; the bytes on disk stay (#517 C).
                if let Some(faster) = holder
                    .as_ref()
                    .and_then(|h| self.faster_connected_part_source(&shard_id, h))
                {
                    self.handle_send_shard_request(
                        faster,
                        next_req,
                        super::shard_transfer::PartAsk::Continues,
                    );
                    return;
                }
                let req = SwarmRequest::ShardTransfer(next_req);
                let new_req_id = self
                    .swarm
                    .behaviour_mut()
                    .request_response
                    .send_request(&peer, req);
                self.pending_shard_requests
                    .insert(new_req_id, (peer, shard_id));
            }
        } else {
            // Download complete for this shard. Who sent it decides
            // whom a failed check may blame (#191).
            let sole_sender = self
                .shard_download_progress
                .remove(&shard_id)
                .and_then(|t| t.sole_sender());
            self.shard_p2p_retries.remove(&shard_id);
            self.shard_busy_holders.remove(&shard_id);
            self.note_chunk_landed_from(&peer);
            self.shard_last_progress_at.remove(&shard_id);
            // Allow future P2P attempts for this shard if it gets re-downloaded later.
            self.shared_state.models.shard_p2p_failed.remove(&shard_id);
            // Success clears any accumulated download backoff.
            self.shared_state
                .models
                .clear_shard_download_backoff(&shard_id);
            // A verified copy has landed, so any repair request for
            // this shard is satisfied.
            self.shared_state.clear_shard_repair(&shard_id);

            // Finalize: rename .tmp → .bin atomically
            if let Err(e) = self
                .shard_store
                .finalize_shard(&shard_id.model_id, shard_id.index)
            {
                crate::log_failure!(
                    &e,
                    model = %shard_id.model_id,
                    shard = shard_id.index,
                    error = %e,
                    "Failed to finalize P2P shard (.tmp → .bin rename)"
                );
                self.shared_state.emit_activity(
                    crate::daemon::state::ActivityEvent::new(
                        "download",
                        "shard_finalize_failed",
                        format!(
                            "Failed to finalize part {} of {}: {}",
                            crate::types::ShardId::display_index_short(shard_id.index),
                            shard_id.model_id,
                            e
                        ),
                    )
                    .with_model(shard_id.model_id.0.clone())
                    .with_detail_num(shard_id.index as i64)
                    .with_toast("error", 6000),
                );
            }

            // Verify the content hash BEFORE this shard becomes visible
            // to anyone else.
            //
            // This is the untrusted path — the bytes came from a peer —
            // and it was the one path that did not check. The
            // HuggingFace download verifies (auto_manage/download.rs),
            // and a load-time check exists, but between finalize and
            // those the shard was already recorded as held and
            // announced to the swarm, so a corrupt or forged shard was
            // advertised and re-served to other nodes until a periodic
            // scan happened to re-hash it (~5 min). Reported by an
            // external security review, 2026-07-28.
            //
            // Policy on failure is the one documented in CLAUDE.md for
            // shard integrity errors: quarantine, penalise the sender's
            // trust, and let the normal retry path fetch it again —
            // crucially without announcing ourselves as a holder.
            let shard_info = self
                .shared_state
                .model_registry
                .get_manifest(&shard_id.model_id)
                .and_then(|m| crate::model::manifest::expected_part(&m, shard_id.index));
            // Whether the manifest carries a hash decides HOW the
            // bytes are checked, not WHETHER they are trusted.
            //
            // `verify_shard` treats an all-zero hash as a FAILURE
            // ("placeholder required"), which is right for a
            // deliberate integrity audit but wrong as a gate here: a
            // manifest without hashes means we have nothing to
            // compare to, not that the bytes are bad. Enforcing it
            // unconditionally — as this did when first written —
            // rejected and quarantined every P2P shard of any model
            // whose manifest lacks hashes, making that model
            // impossible to acquire over the network at all. Caught
            // by a soak run against meta-llama-3.1-8b within hours
            // of shipping.
            //
            // But the answer to "nothing to compare to" is not to
            // accept anyway — that is what spread a corrupt shard
            // between peers. It is to get something to compare to:
            // `classify_p2p_shard_acceptance` sends that case to the
            // model's ORIGIN instead. See the branch below.
            let manifest_has_hash = shard_info.as_ref().is_some_and(|i| i.hash != [0u8; 32]);
            if !manifest_has_hash {
                // Nothing to check these bytes against — so do not
                // accept them on trust.
                //
                // "No hash available" is not a verdict, and treating
                // it as one made this path a PROPAGATION channel: a
                // shard taken on trust is recorded as held and
                // re-served, so one bad copy becomes several, each
                // making the bad copy look more authoritative.
                // Measured 2026-08-24 — two independent peers
                // serving byte-identical corrupt bytes for the same
                // shard, confirmed corrupt against the origin repo
                // (gotcha #382).
                //
                // But the node is NOT out of options: it knows where
                // the model came from. Discarding the peer's copy and
                // forcing the HuggingFace path fetches the bytes from
                // the ORIGIN, and that path hashes what it writes —
                // so the shard arrives verified AND the manifest
                // gains the real hash, which then spreads by gossip
                // (`manifest::merge_known_shard_hashes`) and lets
                // later P2P transfers of other shards verify
                // normally. The cost is one origin download for a
                // model whose hashes nobody knew yet; it is not a
                // permanent fallback to HuggingFace.
                //
                // The peer is deliberately NOT penalised. It may
                // have served perfect bytes — we cannot tell, and
                // "cannot tell" must not be recorded as either fine
                // or as the peer's fault.
                // "Will the origin fetch actually HAPPEN?" — not
                // "does an origin exist?". Discarding the peer's
                // copy when nothing would replace it is worse than
                // keeping it, so every condition that can stop the
                // fetch belongs here.
                //
                // Two so far. Auto-manage being off is NOT one of
                // them: `complete_pending_shard_fetches` runs
                // outside that gate deliberately. Offline mode IS —
                // `trigger_download` skips the HuggingFace branch
                // entirely when it is set, by design, since the
                // whole point is not to reach the internet.
                let origin_fetch_available = self
                    .shared_state
                    .can_fetch_shard_from_origin(&shard_id.model_id);
                let decision = crate::model::manifest::classify_p2p_shard_acceptance(
                    manifest_has_hash,
                    origin_fetch_available,
                    shard_id.is_mmproj(),
                );
                if decision == crate::model::manifest::P2pShardAcceptance::Refuse {
                    // No pin to check a vision encoder against
                    // (#422). The peer is not penalised: we cannot
                    // tell its bytes are wrong, only that we have
                    // nothing to check them with.
                    tracing::warn!(
                        model = %shard_id.model_id,
                        peer = %peer,
                        "No pinned vision encoder to check this copy against — \
                         discarding it"
                    );
                    let _ = self
                        .shard_store
                        .delete_shard(&shard_id.model_id, shard_id.index);
                    if let Some(mut entry) = self
                        .shared_state
                        .models
                        .acquisition_progress
                        .get_mut(&shard_id.model_id)
                    {
                        entry.shard_progress.remove(&shard_id.index);
                    }
                    self.shared_state
                        .models
                        .p2p_download_permits
                        .remove(&shard_id);
                    return;
                }
                if decision == crate::model::manifest::P2pShardAcceptance::FetchFromOrigin {
                    tracing::warn!(
                        model = %shard_id.model_id,
                        shard = shard_id.index,
                        peer = %peer,
                        "No hash to verify this shard against — discarding the \
                         peer copy and fetching from the origin instead"
                    );
                    let _ = self
                        .shard_store
                        .delete_shard(&shard_id.model_id, shard_id.index);
                    // Force the HF path (see shard_transfer.rs's
                    // exhausted-retries branch, same mechanism), and
                    // clear the per-shard progress entry so
                    // `is_shard_in_progress` lets it through.
                    self.shared_state
                        .models
                        .shard_p2p_failed
                        .insert(shard_id.clone());
                    if let Some(mut entry) = self
                        .shared_state
                        .models
                        .acquisition_progress
                        .get_mut(&shard_id.model_id)
                    {
                        entry.shard_progress.remove(&shard_id.index);
                    }
                    self.shared_state.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "download",
                            "shard_download_started",
                            format!(
                                "Shard {} of {} could not be checked against a known \
                                 fingerprint — fetching it from the original source \
                                 instead",
                                crate::types::ShardId::display_index_short(shard_id.index),
                                shard_id.model_id
                            ),
                        )
                        .with_model(shard_id.model_id.0.clone())
                        .with_detail_num(shard_id.index as i64)
                        .with_detail_str("hf_fallback".to_string()),
                    );
                    // The origin fetch needs the claim this
                    // transfer holds.
                    self.shared_state
                        .models
                        .p2p_download_permits
                        .remove(&shard_id);
                    self.shared_state.models.auto_manage_notify.notify_one();
                    return;
                }
                // No origin to fall back to (a model published
                // locally by a peer, say). Accepting is the only way
                // the model can be acquired at all — refusing here
                // was shipped once and soak-caught. The shard is
                // UNCHECKED, not verified: the background sweep now
                // counts and reports it as such, and verifies it as
                // soon as a hash reaches us by gossip.
                tracing::warn!(
                    model = %shard_id.model_id,
                    shard = shard_id.index,
                    peer = %peer,
                    "Accepting a shard with no hash and no origin to check it \
                     against — it stays unchecked until a hash arrives"
                );
            }
            // #108: the hash is a single-threaded BLAKE3 pass over
            // the whole file — 229 ms for a 512 MB shard from page
            // cache — and it ran HERE, on the swarm event loop, over
            // the loop's own 100 ms stall tripwire, with every ping,
            // gossip message and tensor forward of any split this
            // node serves waiting behind it. It runs on the blocking
            // pool now and the verdict comes back through
            // `shard_verdict_tx`; `finish_p2p_shard` does the rest ON
            // the loop, because what follows mutates state only the
            // loop may touch. The download's claim stays parked until
            // then, so nothing else can start writing this shard.
            // libtorrent draws the same line: pieces are hashed on
            // dedicated threads and the verdict is posted back to the
            // network thread.
            match shard_info.filter(|_| manifest_has_hash) {
                Some(info) => {
                    let store = self.shard_store.clone();
                    let verdict_tx = self.shard_verdict_tx.clone();
                    let model_id = shard_id.model_id.clone();
                    // A hash only says what some node's bytes were:
                    // for a part this node did not hold, the one in
                    // its manifest came from gossip, and gossip can
                    // carry another upload's. Where the swarm's
                    // upload is known, the bytes are also compared
                    // with it (`auto_manage::canonical::part_is_from`).
                    // Layer parts only: the vision encoder travels
                    // under `MMPROJ_SHARD_INDEX`, a file of its own
                    // that is no part of the upload's layout.
                    let canonical = self
                        .shared_state
                        .canonical_build(&shard_id.model_id)
                        .filter(|b| {
                            crate::model::canonical::canonical_uploads_enabled()
                                && (shard_id.index as usize) < b.shard_first_tensor.len()
                        });
                    let path = self
                        .shard_store
                        .shard_path(&shard_id.model_id, shard_id.index);
                    let synced = path.clone();
                    let checks = self.shared_state.parts_checked();
                    tokio::spawn(async move {
                        let outcome = tokio::task::spawn_blocking(move || {
                            // The disk's word first: a write-back
                            // that failed is reported by `sync_all`
                            // and nothing else — Linux marks the
                            // pages clean after the error, so the
                            // hash below would read back bytes the
                            // disk does not hold ("fsyncgate",
                            // https://lwn.net/Articles/752063/;
                            // FUTURE_WORK #217). Opened for writing:
                            // Windows syncs only a writable handle.
                            std::fs::OpenOptions::new()
                                .write(true)
                                .open(&synced)
                                .and_then(|f| f.sync_all())
                                .map_err(crate::error::SwarmError::Io)?;
                            // The accept gate for untrusted bytes:
                            // these have just arrived from a peer and
                            // nothing else holds them, so bytes that
                            // are not what was asked for are
                            // discarded rather than kept.
                            store
                                .verify_shard(
                                    &model_id,
                                    &info,
                                    crate::model::shard::OnMismatch::Quarantine,
                                    &checks,
                                    crate::model::shard::Reread::Always,
                                )
                                .map(|_| ())
                        })
                        .await
                        .unwrap_or_else(|e| {
                            Err(crate::error::SwarmError::Internal(format!(
                                "shard verification task failed: {e}"
                            )))
                        });
                        let another_upload = match (&outcome, canonical) {
                            (Ok(()), Some(build)) => {
                                match crate::model::auto_manage::canonical::part_is_from(
                                    &build,
                                    path,
                                    shard_id.index,
                                )
                                .await
                                {
                                    Ok(same) => !same,
                                    // No verdict without HuggingFace: the
                                    // hash passed, and the copy is checked
                                    // again by `auto_manage::canonical`.
                                    Err(e) => {
                                        tracing::debug!(
                                            model = %shard_id.model_id,
                                            shard = shard_id.index,
                                            error = %e,
                                            "Could not compare a peer's part with the \
                                             swarm's upload — accepting on its hash"
                                        );
                                        false
                                    }
                                }
                            }
                            _ => false,
                        };
                        let _ = verdict_tx
                            .send(ShardVerdict {
                                shard_id,
                                peer,
                                sole_sender,
                                outcome,
                                another_upload,
                            })
                            .await;
                    });
                }
                // Nothing to check against and no origin to fetch
                // from: accepted unchecked, as logged just above.
                None => self.finish_p2p_shard(shard_id, peer, sole_sender, Ok(())),
            }
        }
    }
}

/// A peer-served shard's hash verdict, computed off the event loop (#108).
pub(super) struct ShardVerdict {
    pub(super) shard_id: crate::types::ShardId,
    /// The computer that sent the last chunk (for the log and the activity
    /// line).
    pub(super) peer: libp2p::PeerId,
    /// The computer every byte came from, if one did (#191) — the only one a
    /// failed check may blame.
    pub(super) sole_sender: Option<libp2p::PeerId>,
    pub(super) outcome: Result<(), crate::error::SwarmError>,
    /// The bytes matched the manifest's hash but are not the swarm's upload
    /// (`auto_manage::canonical::part_is_from`) — the hash was another
    /// upload's. Handled by [`NetworkManager::refuse_part_of_another_upload`].
    pub(super) another_upload: bool,
}

/// How long a downloader turned away by a full inbound queue waits before it
/// asks this holder again — it asks a holder that is not busy at once.
const BUSY_QUEUE_FULL_RETRY: std::time::Duration = std::time::Duration::from_secs(5);

impl NetworkManager {
    /// Answer a part request this node will not serve now (#335): BUSY to a
    /// downloader advertising `features::SHARD_BUSY`, which keeps the bytes
    /// it has and asks again at the same offset; EMPTY to an older one, which
    /// starts the part again elsewhere — all an older build understands.
    pub(super) fn answer_part_request_busy(
        &mut self,
        channel: request_response::ResponseChannel<SwarmResponse>,
        peer: &libp2p::PeerId,
        retry_after: std::time::Duration,
    ) {
        let resp = if self.peer_advertises(peer, crate::types::features::SHARD_BUSY) {
            crate::types::ShardResponse::busy(
                u32::try_from(retry_after.as_millis()).unwrap_or(u32::MAX),
            )
        } else {
            crate::types::ShardResponse::empty()
        };
        let _ = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_response(channel, SwarmResponse::ShardData(resp));
    }

    /// A peer's part matched the hash this node's manifest carries and is
    /// still not the swarm's upload: the hash came from a node holding another
    /// upload. Discard it and fetch the part from the upload itself — which
    /// writes the upload's own hash into the manifest, so the next transfer is
    /// checked against that. The peer is not penalised: it sent the bytes we
    /// asked for, and the hash it was judged by was ours.
    pub(super) fn refuse_part_of_another_upload(
        &mut self,
        shard_id: crate::types::ShardId,
        peer: libp2p::PeerId,
    ) {
        tracing::warn!(
            model = %shard_id.model_id,
            shard = shard_id.index,
            %peer,
            "A peer's part matched our hash but is not the swarm's upload of this model — \
             discarding it and fetching the part from the upload itself"
        );
        let _ = self
            .shard_store
            .delete_shard(&shard_id.model_id, shard_id.index);
        self.shared_state
            .models
            .shard_p2p_failed
            .insert(shard_id.clone());
        if let Some(mut entry) = self
            .shared_state
            .models
            .acquisition_progress
            .get_mut(&shard_id.model_id)
        {
            entry.shard_progress.remove(&shard_id.index);
        }
        self.shared_state
            .models
            .p2p_download_permits
            .remove(&shard_id);
        self.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "download",
                "shard_download_started",
                format!(
                    "Part {} of {} from another computer was not the swarm's shared copy — \
                     fetching it from the original source instead",
                    crate::types::ShardId::display_index_short(shard_id.index),
                    shard_id.model_id
                ),
            )
            .with_model(shard_id.model_id.0.clone())
            .with_detail_num(shard_id.index as i64)
            .with_detail_str("hf_fallback".to_string()),
        );
        self.shared_state.models.auto_manage_notify.notify_one();
    }

    /// The rest of a peer-served shard's arrival, once its hash verdict is in:
    /// quarantine and re-fetch on a failure, or register, announce and load on
    /// success. Runs ON the event loop (`shard_verdict_rx`), because both halves
    /// touch state only the loop may — the hash itself does not, and runs on the
    /// blocking pool (FUTURE_WORK #108).
    pub(super) fn finish_p2p_shard(
        &mut self,
        shard_id: crate::types::ShardId,
        peer: libp2p::PeerId,
        sole_sender: Option<libp2p::PeerId>,
        outcome: Result<(), crate::error::SwarmError>,
    ) {
        // The model may have been deleted while the hash ran off the loop, and
        // registering a shard that is no longer on disk would advertise bytes
        // this node cannot serve.
        if outcome.is_ok()
            && !self
                .shard_store
                .shard_path(&shard_id.model_id, shard_id.index)
                .exists()
        {
            tracing::info!(
                model = %shard_id.model_id,
                shard = shard_id.index,
                "A downloaded shard was removed while it was being checked — not registering it"
            );
            self.shared_state
                .models
                .p2p_download_permits
                .remove(&shard_id);
            return;
        }
        if let Err(e) = outcome {
            // An INCOMPLETE transfer is not evidence about
            // the sender: the bytes that did arrive may be
            // perfectly good and the connection simply
            // dropped. Only bytes that arrived in FULL and
            // still hash wrong implicate the peer.
            //
            // Observed 2026-07-29: one peer produced four
            // failures whose computed hash differed every
            // time for the same shard — the signature of a
            // truncated transfer, not corrupt storage —
            // while also timing out constantly. Penalising
            // trust there lowers the reputation of an
            // honest node on a bad link.
            let incomplete = matches!(e, crate::error::SwarmError::ShardIncomplete { .. });
            // `incomplete` decides ATTRIBUTION (whether the
            // sender's trust is docked, below) and must stay.
            // The SEVERITY is a separate question and is
            // derived, so a third `verify_shard` outcome —
            // `ShardNotFound` is a 404, i.e. nobody's fault —
            // does not inherit this branch's ERROR.
            if incomplete {
                crate::log_failure!(
                    &e,
                    model = %shard_id.model_id,
                    shard = shard_id.index,
                    peer = %peer,
                    error = %e,
                    "P2P shard transfer incomplete — discarding and retrying, \
                     NOT penalising the sender"
                );
            } else {
                crate::log_failure!(
                    &e,
                    model = %shard_id.model_id,
                    shard = shard_id.index,
                    peer = %peer,
                    error = %e,
                    "P2P shard failed hash verification — quarantining, not announcing"
                );
            }
            let _ = self
                .shard_store
                .delete_shard(&shard_id.model_id, shard_id.index);
            self.shared_state
                .models
                .shard_p2p_failed
                .insert(shard_id.clone());
            // Ask for a good copy, not just discard the bad
            // one. Shares the one repair path with the
            // background sweep and the rescan.
            self.shared_state.mark_shard_for_repair(&shard_id);
            // The transfer is over, and its claim goes with it: parked until the
            // 180 s stall sweep, it held off the very fetch asked for here.
            self.shared_state
                .models
                .p2p_download_permits
                .remove(&shard_id);
            // Our own hashing task failing, or our own disk refusing to read
            // or sync the file, is nobody's fault but ours.
            let ours = matches!(
                e,
                crate::error::SwarmError::Internal(_) | crate::error::SwarmError::Io(_)
            );
            // A part several computers sent blames none of them (#191): its one
            // hash cannot say whose bytes differed, and docking the one that
            // sent the last chunk would dock an honest computer for another's
            // bytes. The re-fetch below asks for it whole, from one.
            match sole_sender {
                Some(sender) if !incomplete && !ours => {
                    if let Some(node) = self.peer_to_node.get(&sender).map(|n| n.clone()) {
                        self.shared_state.credits.trust_manager.update_trust(
                            &self.shared_state.peer_registry,
                            &node,
                            crate::credit::trust::TrustEvent::ShardVerificationFail,
                        );
                    }
                }
                None if !incomplete && !ours => {
                    tracing::info!(
                        model = %shard_id.model_id,
                        shard = shard_id.index,
                        last_sender = %peer,
                        "The part came from more than one computer — not blaming any of them"
                    );
                    // Nor moving a part to the last of them again (#517 C).
                    self.bar_part_moves_to(&peer);
                }
                _ => {}
            }
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "download",
                    "shard_verification_failed",
                    format!(
                        "Part {} of {} did not arrive intact and will be fetched again",
                        crate::types::ShardId::display_index_short(shard_id.index),
                        shard_id.model_id
                    ),
                )
                .with_model(shard_id.model_id.0.clone())
                .with_detail_num(shard_id.index as i64)
                .with_toast("warn", 6000),
            );
            return;
        }

        // Mark acquisition as complete so frontend clears the download bar
        if let Some(mut entry) = self
            .shared_state
            .models
            .acquisition_progress
            .get_mut(&shard_id.model_id)
        {
            let was_complete = entry
                .shard_progress
                .get(&shard_id.index)
                .map(|sp| matches!(sp.state, crate::model::acquisition::ShardState::Complete))
                .unwrap_or(false);
            if let Some(sp) = entry.shard_progress.get_mut(&shard_id.index) {
                sp.state = crate::model::acquisition::ShardState::Complete;
                sp.downloaded_bytes = sp.total_bytes;
            }
            if !was_complete {
                entry.downloaded_shards = entry.downloaded_shards.saturating_add(1);
            }
            if entry.total_shards > 0
                && entry.downloaded_shards >= entry.total_shards
                && !entry.a_part_in_flight()
            {
                entry.state = crate::model::acquisition::AcquisitionState::Complete;
                entry.downloaded_bytes = entry.total_bytes;
            }
        }
        // Remove the acquisition entry after a delay only when the
        // entire model is done — not after each individual shard.
        let model_done = self
            .shared_state
            .models
            .acquisition_progress
            .get(&shard_id.model_id)
            .map(|e| {
                matches!(
                    e.state,
                    crate::model::acquisition::AcquisitionState::Complete
                )
            })
            .unwrap_or(false);
        if model_done {
            self.shared_state
                .schedule_acquisition_cleanup(shard_id.model_id.clone());
        }

        // New bytes, checked against the manifest's hash: whatever this node
        // disagreed with the swarm about before, it no longer holds.
        self.shared_state.clear_shard_dispute(&shard_id);

        // Register ourselves as a holder of this shard
        let local_node_id = self.shared_state.identity.node_id().clone();
        self.shared_state
            .model_registry
            .record_shard_holder(shard_id.clone(), local_node_id.clone());

        // Queue shard announce — can't call handle_broadcast inline
        // because we're inside a swarm event handler (causes re-entrant panic).
        // The announce will be sent on the next event loop iteration.
        self.deferred_broadcasts
            .push(crate::types::SwarmMessage::ShardAnnounce(
                // One shard we just fetched — incremental.
                crate::model::manifest::shard_announce(
                    &self.shared_state.model_registry,
                    local_node_id,
                    vec![shard_id.clone()],
                    Vec::new(),
                ),
            ));

        // Load the model with the new shard (spawned async — can't block event loop)
        crate::model::auto_manage::spawn_check_and_load(
            self.shared_state.clone(),
            shard_id.model_id.clone(),
        );
        self.shared_state.models.auto_manage_notify.notify_one();

        // Release the P2P download semaphore permit parked by
        // AutoShardManager::trigger_download. The shard is
        // verified on disk; the slot is free for the next one.
        self.shared_state
            .models
            .p2p_download_permits
            .remove(&shard_id);

        tracing::info!(
            model = %shard_id.model_id,
            index = shard_id.index,
            "P2P shard download complete — registered and announced"
        );
        let mname = self
            .shared_state
            .model_registry
            .get_manifest(&shard_id.model_id)
            .map(|m| m.name.clone());
        let peer_node_id = self.peer_to_node.get(&peer).map(|r| r.clone());
        // Nickname-or-short-id via the canonical helper when we know the
        // NodeId; fall back to the libp2p peer id only when we don't.
        let peer_label = peer_node_id
            .as_ref()
            .map(|nid| {
                crate::identity::nickname::short_display_name(
                    nid,
                    &self.shared_state.nickname_registry,
                )
            })
            .unwrap_or_else(|| format!("{}", peer).chars().take(12).collect());
        self.shared_state.emit_activity(
            crate::daemon::state::ActivityEvent::new(
                "download",
                "shard_p2p_complete",
                format!(
                    "Part {} of {} downloaded from computer {}",
                    crate::types::ShardId::display_index_short(shard_id.index),
                    mname.as_deref().unwrap_or(&shard_id.model_id.0),
                    peer_label
                ),
            )
            .with_model(shard_id.model_id.0.clone())
            .with_node(format!("{}", peer))
            .with_detail_num(shard_id.index as i64),
        );
    }
}
