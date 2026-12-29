//! Per-connection lifecycle handlers.
//!
//! `handle_connection_established` tracks the new ConnectionId/remote address,
//! sends the initial PEX request on first connection, and bumps the peer count.
//! `handle_connection_closed` cleans up `peer_registry`, encryption sessions,
//! pending shard downloads, and active-pipeline reconciliation. Both fire from
//! the swarm event loop in `events.rs`.

use libp2p::request_response::OutboundRequestId;

use crate::network::protocol::SwarmRequest;
use crate::types::SwarmMessage;

use super::{
    NetworkManager, MAX_CONNECTION_ADDRS, MAX_CONSECUTIVE_RR_FAILURES, MAX_PEER_REMOTE_ADDRS,
    MAX_PENDING_REDIAL, MAX_PING_ENTRIES, MAX_REDIAL_ATTEMPTS, MAX_REDIAL_TRACKED_PEERS,
    MOST_DIALS_LABELLED, PING_SENT_TIMES_CUTOFF_SECS, REDIAL_BACKOFF_MS, REDIAL_JITTER_MIN_MS,
    REDIAL_JITTER_RANGE_MS, RR_FAILURES_AFTER_SILENCE, RR_SILENCE_BEFORE_SHORT_RUN_COUNTS,
};

/// Addresses to attempt when re-dialling a peer whose last connection just
/// closed, most-specific first.
///
/// `closed_addr` is the address of the connection that died, and is `None`
/// whenever that connection was INBOUND — `handle_connection_established`
/// records addresses only for connections we dialled, because an inbound
/// connection's remote address is the peer's ephemeral source port (gotcha
/// #165). It is therefore never sufficient on its own, and `advertised_dialable`
/// (the peer's own identify-advertised listen addresses, already filtered by
/// [`crate::network::peer_cache::filter_dialable`]) carries the rest.
///
/// A relay-circuit `closed_addr` is dropped: re-dialling the circuit we just
/// lost rebuilds a relayed path to a peer we may well reach directly, and the
/// advertised set is the better answer. An empty result is legitimate — the
/// caller dials by peer id and lets the behaviours supply addresses.
fn redial_addresses(
    closed_addr: Option<&libp2p::Multiaddr>,
    advertised_dialable: &[String],
) -> Vec<libp2p::Multiaddr> {
    let mut out: Vec<libp2p::Multiaddr> = Vec::new();
    if let Some(addr) = closed_addr {
        if !crate::network::relay::is_relay_circuit_addr(addr) {
            out.push(addr.clone());
        }
    }
    for s in advertised_dialable {
        if let Ok(a) = s.parse::<libp2p::Multiaddr>() {
            if !out.contains(&a) {
                out.push(a);
            }
        }
    }
    out
}

/// Does this request failure count towards closing the peer's connection?
///
/// The counter exists for ONE condition: a connection that stays up while
/// nothing comes back on it. Only a `Timeout` says that — the request went out
/// and no answer arrived. `UnsupportedProtocols` keeps counting as it always
/// has: it is permanent, so there is nothing to wait for.
///
/// Everything else is the transport reporting that the connection or the
/// stream already broke, and closing it again fixes nothing. A connection the
/// transport lost fails every request still in flight on it at once — QUIC as
/// `Io(NotConnected)` ("connection lost"), yamux as `Io(WriteZero)`
/// ("connection is closed") or an EOF, the rest as `ConnectionClosed` — and
/// they reach us BEFORE the close event that resets the count. On 2026-10-16
/// that was 14 of the live node's 16 "has not answered 20 requests in a row"
/// warnings: twenty requests in flight on a connection that had just died, not
/// a silent peer. In one, the peer had a second connection, and the close
/// took that healthy one down too. Lighthouse's peer manager draws the same
/// line (`handle_rpc_error`): no penalty for a disconnection, a tolerated one
/// for an I/O error.
fn failure_counts_as_silence(error: &libp2p::request_response::OutboundFailure) -> bool {
    use libp2p::request_response::OutboundFailure;
    matches!(
        error,
        OutboundFailure::Timeout | OutboundFailure::UnsupportedProtocols
    )
}

/// Should a peer with this failure run, silent for this long, be disconnected?
///
/// Two ways in, because the two signals fail differently. A long run alone
/// (`MAX_CONSECUTIVE_RR_FAILURES`) catches a peer that answers occasionally but
/// mostly does not. A shorter run plus sustained silence
/// (`RR_FAILURES_AFTER_SILENCE` after `RR_SILENCE_BEFORE_SHORT_RUN_COUNTS`)
/// catches a dead return path in about two minutes instead of ten.
///
/// The short path cannot be reached by a merely busy peer: any successful
/// response resets both the run and the clock, so reaching it requires
/// answering NOTHING for the whole window. Neither threshold may go near the
/// anchor's measured worst healthy run of 5.
fn should_close_unresponsive(failures: u32, silent_for: std::time::Duration) -> bool {
    if failures >= MAX_CONSECUTIVE_RR_FAILURES {
        return true;
    }
    failures >= RR_FAILURES_AFTER_SILENCE && silent_for >= RR_SILENCE_BEFORE_SHORT_RUN_COUNTS
}

/// Backoff before the next re-dial, or `None` once the peer should be treated
/// as departed.
///
/// Indexing the schedule through this function is what makes "we have run out
/// of attempts" and "how long until the next one" the same decision, so a
/// schedule change cannot leave a stale bound behind or index past the end.
fn redial_backoff_ms(attempts_so_far: u32) -> Option<u64> {
    REDIAL_BACKOFF_MS.get(attempts_so_far as usize).copied()
}

impl NetworkManager {
    /// Drop what this node keeps about `nid` only while it is connected: the
    /// network it connects from, the release it stated, its place in the
    /// connected set. `true` when it was in that set. Asked by the last close
    /// and by a registry eviction that disconnects — which removes
    /// `peer_to_node` first, so the close finds nothing to clean.
    pub(super) fn forget_connected_node(&self, nid: &crate::types::NodeId) -> bool {
        self.shared_state.connected_networks.remove(nid);
        self.shared_state.forget_peers_own_version(nid);
        self.shared_state.forget_the_home_distance(nid);
        let was_connected = self.shared_state.connected_node_ids.remove(nid).is_some();
        if was_connected {
            // A pool device seen to go is off line from now (`member_is_online`).
            crate::pool::types::note_connection_lost(&self.shared_state, nid, chrono::Utc::now());
        }
        was_connected
    }

    /// Handle new peer connection — track address, send PEX request.
    pub(super) fn handle_connection_established(
        &mut self,
        peer_id: libp2p::PeerId,
        connection_id: libp2p::swarm::ConnectionId,
        num_established: std::num::NonZeroU32,
        endpoint: &libp2p::core::ConnectedPoint,
    ) {
        // Reached: out of reach counts again from its next close, and what a
        // wrong answer proved about it no longer holds (`stale_peers`, #413).
        self.last_reached
            .reached(peer_id, std::time::Instant::now());
        self.proven_wrong.reached(&peer_id);
        // A relay just reached releases the circuits held for it (#576); the
        // relay client already counts it connected (`FromSwarm` comes first),
        // so they go to its handler, not to a second relay dial. Which
        // connection releases them, and as what: `RelayOutcome::of`.
        if let Some(outcome) = crate::network::relay::RelayOutcome::of(
            crate::network::relay::RelayEvent::Reached(endpoint),
        ) {
            self.release_circuits_held_for(peer_id, outcome, "circuit_after_relay");
        }
        self.lost_peers.note_found(&peer_id);
        let remote_addr = endpoint.get_remote_address();
        // How this connection was made, for the peers list and the report
        // (`PeerLinks`): a circuit names its relay in the address dialled, or,
        // arriving, in the listen address it came in on — except through a
        // relay that dialled us, which is the connection whose own remote
        // address the circuit arrived on.
        let site = self.dial_sites.remove(&connection_id);
        let circuit_at = match endpoint {
            libp2p::core::ConnectedPoint::Dialer { address, .. } => address,
            libp2p::core::ConnectedPoint::Listener { local_addr, .. } => local_addr,
        };
        let relayed = endpoint.is_relayed();
        let relayed_via = if relayed {
            crate::network::relay::relay_named_by(circuit_at).or_else(|| {
                crate::network::relay::address_before_circuit(circuit_at)
                    .and_then(|at| self.shared_state.metrics.peer_links.peer_at(&at))
            })
        } else {
            None
        };
        self.shared_state.metrics.peer_links.up(
            peer_id,
            crate::daemon::state::PeerLink {
                connection: connection_id,
                relayed,
                relayed_via,
                remote: remote_addr.clone(),
                we_dialled: endpoint.is_dialer(),
                site,
                since: std::time::Instant::now(),
            },
        );
        let is_loopback = remote_addr.iter().any(|proto| {
            matches!(proto, libp2p::multiaddr::Protocol::Ip4(ip) if ip.is_loopback())
                || matches!(proto, libp2p::multiaddr::Protocol::Ip6(ip) if ip.is_loopback())
        });
        tracing::info!(
            %peer_id, %connection_id, count = num_established,
            remote_addr = %remote_addr,
            is_loopback,
            is_dialer = endpoint.is_dialer(),
            dial_site = site.unwrap_or("-"),
            relayed,
            relayed_via = ?relayed_via,
            total_established = self.swarm.network_info().connection_counters().num_established(),
            total_peers = self.swarm.connected_peers().count(),
            pending_tensor_forwards = self.pending_tensor_outbound.len(),
            "DIAG: connection established"
        );
        // The home relay is reserved once a relay is reached (#464,
        // `relay::reason_to_reserve`): asked earlier, the relay client dials the
        // relay beside our own bootstrap dial and the request is lost (the
        // `ListenerClosed` arm in `events.rs`). A peer that cannot be dialled
        // comes back only through the address it holds for us, so this is as
        // early as the reservation can land.
        if !self.relay_activated
            && !endpoint.is_relayed()
            && !self.shared_state.config.node.anchor_mode
            && self
                .shared_state
                .config
                .network
                .bootstrap_peers
                .iter()
                .any(|a| {
                    crate::network::relay::bootstrap_relay(a, self.swarm.local_peer_id())
                        .is_some_and(|(relay, _)| relay == peer_id)
                })
        {
            self.try_activate_relay(crate::network::relay::HOME_RELAY);
        }
        // Reaching the peer is what the retry schedule was counting down to, so
        // the budget resets here rather than expiring — a peer that flaps gets a
        // fresh set of attempts each time it comes back.
        self.redial_attempts.remove(&peer_id);
        // And it is no longer departed, so its forwards are no longer doomed.
        self.departed_peer_nodes.remove(&peer_id);
        // A fresh connection starts with a clean slate — the count is about one
        // connection's silence, not the peer's history.
        self.rr_failures.remove(&peer_id);
        // So is its manifest catch-up (BEP 3's bitfield, per connection): a
        // peer that restarted is told our versions again and its pulls are
        // answered again (#91 (2), `ManifestSync::note_new_connection`).
        if let Some(node) = crate::network::transport::peer_id_to_node_id(&peer_id) {
            self.shared_state
                .models
                .manifest_sync
                .note_new_connection(&node);
        }
        // Track which address each connection uses — the Identify handler
        // uses this to add only the connected address to Kademlia.
        // SEC: Cap connection_addrs to prevent unbounded memory growth.
        if self.connection_addrs.len() >= MAX_CONNECTION_ADDRS {
            // Evict oldest half — stale ConnectionIds from missed close events.
            let mut ids: Vec<_> = self.connection_addrs.keys().cloned().collect();
            ids.sort();
            for id in ids.iter().take(MAX_CONNECTION_ADDRS / 2) {
                self.connection_addrs.remove(id);
            }
        }
        // Only record the address for a connection WE dialled. For an outbound
        // connection the remote address is the peer's real listen address, so it
        // is dialable. For an INBOUND connection it is the peer's ephemeral
        // source port — recording it makes Kademlia hand out an address nothing
        // is listening on, and every later dial to that peer gets
        // "Connection refused".
        //
        // Confirmed live 2026-07-25: an external tester could not dial us back
        // even though our gossip reached them. Their node had learned four
        // ephemeral TCP ports for us (36986/37384/39802/39846) from OUR outbound
        // connections to THEM, and was dialling those instead of a real address.
        // Shared code, so both ends did it to each other; only the NAT'd side
        // shows the symptom, because the reachable side can always be dialled on
        // its real port anyway.
        if matches!(endpoint, libp2p::core::ConnectedPoint::Dialer { .. }) {
            self.connection_addrs
                .insert(connection_id, remote_addr.clone());
        } else if !is_loopback {
            // A remote peer dialled US and it worked — the only direct proof
            // that inbound reaches this node. Outbound succeeds from behind
            // almost any firewall, so nothing else in a healthy-looking node
            // distinguishes "reachable" from "silently dropping inbound".
            // Loopback is excluded: the dashboard's own browser would satisfy
            // it while proving nothing about the LAN.
            self.shared_state.record_inbound_connection_observed();
        }
        // NETWORKING_PLAN Phase 1 — record DIRECT connections so the relay
        // send path can prefer the app-level relay over a peer reachable only
        // via a flaky relay circuit. "Direct" means a real transport hop: a
        // relay-carried INBOUND connection has a bare `/p2p/<peer>` here and
        // must not be booked as direct (gotcha #179). Bounded alongside
        // connection_addrs (evict arbitrarily if a missed close leaked entries).
        if crate::network::relay::addr_is_direct_transport(remote_addr) {
            if self.peer_direct_conns.len() >= MAX_CONNECTION_ADDRS {
                let stale: Vec<_> = self
                    .peer_direct_conns
                    .keys()
                    .take(MAX_CONNECTION_ADDRS / 2)
                    .copied()
                    .collect();
                for p in stale {
                    self.peer_direct_conns.remove(&p);
                }
            }
            self.peer_direct_conns
                .entry(peer_id)
                .or_default()
                .insert(connection_id);
        }
        // Cap peer_remote_addrs at MAX_PEER_REMOTE_ADDRS — disconnected peers'
        // entries are removed in handle_connection_closed, but a cap defends
        // against missed close events leaking entries indefinitely. Drop only
        // those: a connected peer's entry is its network, which keys its share
        // of the relayed-body replay memory, and an explicit `max_peers` may
        // exceed the cap (security review of #299).
        if self.peer_remote_addrs.len() >= MAX_PEER_REMOTE_ADDRS {
            let swarm = &self.swarm;
            self.peer_remote_addrs
                .retain(|peer, _| swarm.is_connected(peer));
        }
        let names = crate::network::helpers::ConfiguredNames::of_bootstrap(
            &self.shared_state.cfg().network.bootstrap_peers,
        );
        super::record_peer_remote(&mut self.peer_remote_addrs, peer_id, endpoint, &names);
        self.update_peer_count();

        // Layer 5: Peer Exchange — send PEX request on first connection only
        if num_established.get() == 1 && self.shared_state.config.network.peer_exchange {
            // SEC: Cap ping_sent_times to prevent unbounded growth from connection storms.
            // Prune stale entries before inserting.
            if self.ping_sent_times.len() >= MAX_PING_ENTRIES {
                let stale = std::time::Duration::from_secs(PING_SENT_TIMES_CUTOFF_SECS);
                self.ping_sent_times
                    .retain(|_, (_, sent_at)| sent_at.elapsed() < stale);
            }
            let req = SwarmRequest::Message(Box::new(SwarmMessage::PeerExchangeRequest));
            let outbound_id = self
                .swarm
                .behaviour_mut()
                .request_response
                .send_request(&peer_id, req);
            // Track send time for RTT measurement
            self.ping_sent_times
                .insert(outbound_id, (peer_id, std::time::Instant::now()));
            tracing::debug!(%peer_id, "Sent PEX request");
        }
    }

    /// Handle peer disconnection — cleanup registry, sessions, downloads.
    pub(super) fn handle_connection_closed(
        &mut self,
        peer_id: libp2p::PeerId,
        connection_id: libp2p::swarm::ConnectionId,
        cause: Option<libp2p::swarm::ConnectionError>,
        num_established: u32,
    ) {
        let closed_addr = self.connection_addrs.remove(&connection_id);
        self.shared_state
            .metrics
            .peer_links
            .down(&peer_id, connection_id);
        // One of several is enough: a laptop carried out of the home is back
        // over a relay before its connection here times out, and that close is
        // then not its last (security review, 2026-12-26).
        if let Some(nid) = self.peer_to_node.get(&peer_id).map(|n| n.clone()) {
            self.shared_state.forget_the_home_distance(&nid);
        }
        // Drop the failure count with the connection it described. Also the
        // only place the map shrinks, so cap it against a churn storm.
        self.rr_failures.remove(&peer_id);
        if self.rr_failures.len() > MAX_REDIAL_TRACKED_PEERS {
            self.rr_failures.clear();
        }
        // NETWORKING_PLAN Phase 1 — drop this connection from the peer's direct
        // set (no-op if it was a relay circuit, which was never inserted).
        if let Some(set) = self.peer_direct_conns.get_mut(&peer_id) {
            set.remove(&connection_id);
            if set.is_empty() {
                self.peer_direct_conns.remove(&peer_id);
            }
        }
        // `num_established == 0` for THIS close event does not mean the peer is
        // gone — a peer with two transports (TCP + QUIC) or a fast reconnect can
        // have a fresh connection the swarm already counts. The rest of this
        // function guards the identical race with `!is_connected` (see the branch
        // below); the abort path must too, or a benign TCP blip kills a live
        // remote-generate that is still returnable over the surviving connection.
        if num_established == 0 && !self.swarm.is_connected(&peer_id) {
            self.peer_remote_addrs.remove(&peer_id);
            // Gone before its Identify was handled: nothing it sent goes on.
            self.held_until_identified.forget(&peer_id);
            // Nor does anything waiting for room in its bulk window.
            self.bulk_window.forget(&peer_id);
            // Out of reach is counted from here (`stale_peers`, #413).
            self.last_reached
                .reached(peer_id, std::time::Instant::now());
            // Abort any inbound remote-generations we were running for this
            // coordinator. With their last connection gone there is no route to
            // stream tokens back — a NAT'd coordinator can't be re-dialed (the
            // reverse token path relies on the existing connection), so
            // continuing only burns compute and worker time on output nobody
            // can receive (external report 2026-07-23). Aborting the task drops
            // the generate future, which cancels the worker via its
            // ResponseGuard (R147). Explicit CancelInference still handles the
            // connected-but-cancelled case; this covers the silent disconnect.
            let peer_bytes = peer_id.to_bytes();
            let orphaned: Vec<uuid::Uuid> = self
                .shared_state
                .inbound_generate_aborts
                .iter()
                .filter(|e| e.value().1 == peer_bytes)
                .map(|e| *e.key())
                .collect();
            for rid in orphaned {
                if let Some((_, (abort, _))) =
                    self.shared_state.inbound_generate_aborts.remove(&rid)
                {
                    abort.abort();
                    tracing::info!(
                        request_id = %rid,
                        %peer_id,
                        "Coordinator disconnected — aborting inbound remote-generate (no route to return tokens)"
                    );
                }
            }
            // Same reasoning for segment forwards: with the coordinator gone
            // there is nowhere to send the computed activations, so finishing
            // one only burns the worker on output nobody can receive — and
            // holds up every other request queued behind it.
            let orphaned_forwards: Vec<uuid::Uuid> = self
                .shared_state
                .inbound_forward_aborts
                .iter()
                .filter(|e| e.value().iter().any(|f| f.coordinator_bytes == peer_bytes))
                .map(|e| *e.key())
                .collect();
            for rid in orphaned_forwards {
                if self.shared_state.abort_inbound_forwards(&rid) > 0 {
                    tracing::info!(
                        request_id = %rid,
                        %peer_id,
                        "Coordinator disconnected — abandoning inbound segment forward (no route to return it)"
                    );
                }
            }
        }
        // Check if any in-flight tensor forwards are affected
        let affected_tensors: Vec<_> = self
            .pending_tensor_outbound
            .values()
            .map(|f| f.request_id.to_string())
            .collect();
        // Classify the close reason so operators can triage dropouts at a glance
        // without having to parse nested ConnectionError Debug output.
        let reason = match &cause {
            None => "clean_close",
            Some(libp2p::swarm::ConnectionError::KeepAliveTimeout) => "idle_timeout",
            Some(libp2p::swarm::ConnectionError::IO(_)) => "io_error",
        };
        // Emit at info! for clean and idle-timeout closes — those are normal
        // network churn and would otherwise drown warn-level alerting (in a
        // 20-peer node, ~20 idle-timeout closes fire per IDLE_CONNECTION_TIMEOUT
        // cycle). Reserve warn! for io_error which signals a real transport
        // problem worth a triage glance.
        let warn_level = matches!(reason, "io_error");
        if warn_level {
            tracing::warn!(
                %peer_id, %connection_id,
                reason,
                ?cause,
                ?closed_addr,
                remaining = num_established,
                pending_tensor_forwards = self.pending_tensor_outbound.len(),
                affected_request_ids = ?affected_tensors.iter().take(5).collect::<Vec<_>>(),
                total_peers = self.swarm.connected_peers().count(),
                "DIAG: connection closed"
            );
        } else {
            tracing::info!(
                %peer_id, %connection_id,
                reason,
                ?cause,
                ?closed_addr,
                remaining = num_established,
                pending_tensor_forwards = self.pending_tensor_outbound.len(),
                affected_request_ids = ?affected_tensors.iter().take(5).collect::<Vec<_>>(),
                total_peers = self.swarm.connected_peers().count(),
                "DIAG: connection closed"
            );
        }

        // Skip cleanup if other connections to this peer remain
        if num_established > 0 {
            tracing::debug!(%peer_id, remaining = num_established, "Other connections remain, skipping cleanup");
        } else if self.swarm.is_connected(&peer_id) {
            // Swarm still considers peer connected (race: another
            // connection was just established) — skip cleanup.
            tracing::debug!(%peer_id, "Peer still connected per swarm, skipping cleanup");
            self.update_peer_count();
        } else {
            self.update_peer_count();
            // The peer's last connection is gone: one that named a direct
            // internet address this run is looked up in the DHT until it is
            // back, should its address have changed (#465). Whatever branch the
            // close takes below — a peer stopping reconnects for a moment and
            // closes before its Identify registers it again.
            self.lost_peers
                .note_lost(peer_id, std::time::Instant::now());

            // NET-I1: Drain pending shard requests for this peer and kick each
            // into the failover path. Without this, libp2p's subsequent
            // OutboundFailure events fire AFTER we've already dropped the
            // pending_shard_requests entries, so the retry handler no-ops and
            // the user just sees a dead download.
            let drained_ids: Vec<OutboundRequestId> = self
                .pending_shard_requests
                .iter()
                .filter(|(_, (pid, _))| *pid == peer_id)
                .map(|(rid, _)| *rid)
                .collect();
            for rid in &drained_ids {
                if let Some((_, shard_id)) = self.pending_shard_requests.remove(rid) {
                    tracing::debug!(
                        %peer_id,
                        model = %shard_id.model_id,
                        index = shard_id.index,
                        "Disconnected peer had pending shard request — routing to failover"
                    );
                    self.retry_shard_or_fallback(shard_id, peer_id, "peer disconnected");
                }
            }

            // NET-I3: Clean up peer_shard_downloads for disconnected peer.
            // Entries for peers that disconnect mid-download would otherwise
            // be orphaned permanently, accumulating stale data.
            // The manifest catch-up's record of this peer's connection goes
            // with its LAST connection, keyed as it was filed
            // (`peer_id_to_node_id`) — never through `peer_to_node`, which only
            // a peer that identified as one of ours enters: a stranger closing
            // before Identify left its record for ever (security review,
            // 2026-10-20).
            if let Some(node) = crate::network::transport::peer_id_to_node_id(&peer_id) {
                self.shared_state
                    .models
                    .manifest_sync
                    .forget_connection(&node);
            }
            let node_id_for_cleanup = self.peer_to_node.get(&peer_id).map(|r| r.clone());
            if let Some(ref nid) = node_id_for_cleanup {
                // Remove from libp2p-connected ground-truth set so HealthMonitor
                // can now evict the peer_registry entry if it goes stale.
                if self.forget_connected_node(nid) {
                    // Pairs with "Peer connected" in identify.rs. Between them,
                    // every change to the peer count an operator sees has a
                    // line, which it did not before.
                    tracing::info!(
                        %peer_id,
                        node = %nid,
                        peers = self.shared_state.connected_node_ids.len(),
                        "Peer disconnected"
                    );
                }
                // R110: refresh swarm-capacity so the banner contributor count
                // and serveable-models list reflect the lost peer immediately
                // (the WS stats-cache otherwise lags by ~1.5s, leaving the
                // peer-list panel and the banner inconsistent under churn).
                crate::daemon::state::refresh_swarm_capacity(&self.shared_state);
                self.shared_state
                    .models
                    .peer_shard_downloads
                    .retain(|_shard_id, peers| {
                        peers.retain(|(n, _)| n != nid);
                        !peers.is_empty()
                    });

                // NET-I4: Clean up stale peer_credit_balances entry.
                // Prevents unbounded growth and stale entries skewing priority tier percentiles.
                self.shared_state.credits.peer_credit_balances.remove(nid);
            }

            // NET-I2: Remove peer from registry, but skip if in active pipelines.
            // Clone the NodeId and drop the DashMap Ref BEFORE calling remove(),
            // otherwise get() holds a read lock and remove() needs a write lock
            // on the same shard → synchronous deadlock that freezes the event loop.
            let node_id_opt = node_id_for_cleanup;
            if let Some(node_id) = node_id_opt {
                // Remember who this peer WAS. If the re-dial scheduled below
                // fails, `fail_forwards_awaiting_departed_peer` needs the node
                // id to name the waiters this departure has orphaned, and the
                // registry entry it would otherwise read is removed a few
                // lines down (kept only for an active-pipeline peer).
                if self.departed_peer_nodes.len() >= MAX_REDIAL_TRACKED_PEERS {
                    self.departed_peer_nodes.clear();
                }
                self.departed_peer_nodes.insert(peer_id, node_id.clone());
                // Addresses to re-dial this peer on. MUST be read before the
                // `peer_registry` removal below, which is the only place that
                // still knows where this peer listens.
                //
                // `closed_addr` alone is not enough. It is populated only for
                // connections WE dialled (see `handle_connection_established` —
                // an inbound connection's remote address is the peer's
                // ephemeral source port, and recording it poisoned Kademlia,
                // gotcha #165). So for a peer that dialled US, `closed_addr` is
                // always `None`, and gating the re-dial on it meant no re-dial
                // was ever scheduled for that peer. That silently disabled the
                // 2026-07-27 fix for exactly the case it was written for:
                // observed 2026-08-02 with two LAN nodes 2 ms apart, mutually
                // invisible for over two hours after one inbound connection
                // dropped, both still connected to the same anchor, zero dial
                // attempts between them.
                //
                // A relay-circuit address is skipped as a *hint* — re-dialling
                // the circuit we just lost recreates a relayed path to a peer
                // we may be able to reach directly. The peer's own advertised
                // listen addresses are the better answer, and libp2p dials the
                // whole set concurrently.
                let advertised: Vec<String> = self
                    .shared_state
                    .peer_registry
                    .get(&node_id)
                    .map(|entry| entry.addresses.clone())
                    .unwrap_or_default();
                let local_addrs = self.shared_state.listen_multiaddrs.load();
                let dialable = crate::network::peer_cache::filter_dialable(
                    &advertised,
                    self.swarm.local_peer_id(),
                    &local_addrs,
                );
                let redial_addrs = redial_addresses(closed_addr.as_ref(), &dialable);
                let in_active_pipeline = self.shared_state.active_pipelines.iter().any(|entry| {
                    entry
                        .value()
                        .segments
                        .iter()
                        .any(|seg| seg.node_id == node_id)
                });
                // Retire the encryption session on a full disconnect, so the
                // reconnect performs a fresh handshake and both ends derive the
                // same key. Skipped only when a new connection has already been
                // established (the reconnect beat the close event to us).
                //
                // **An active pipeline is no longer an exemption**, and the
                // exemption is what report #016 measured: 29 forwards to one
                // peer, 29 `Could not decrypt forward`, zero successes, every
                // request routed through it dead. The SERVING node retires its
                // session on the same disconnect — `active_pipelines` is the
                // COORDINATOR's map and holds nothing for work a node is doing
                // for someone else (gotcha #194) — and comes back with a fresh
                // static key, while the coordinator kept whatever it had. If
                // that was an ephemeral key from a rotation, nothing can open
                // what the coordinator seals, for as long as it holds it.
                //
                // The exemption was written in April, when this call was the
                // only thing that could cost us a key and `establish_session`
                // reinstalled on every Identify — so "reconnection will refresh
                // it" was then true. It has not been true since that became
                // idempotent, and the comment asserting it is how the
                // contradiction survived: a reconnect now leaves the stale key
                // exactly where it is.
                //
                // What it was protecting against is gone too. It bought a
                // sealable key across the gap, but a peer we are not connected
                // to cannot be sent to, and after the reconnect that peer has
                // no session to open it with — so the seal it saved produced a
                // forward nobody could read. In-flight results sealed under the
                // old key still open here: `remove_session` RETIRES rather than
                // destroys (report #028).
                if !self.swarm.is_connected(&peer_id) {
                    self.shared_state.session_manager.remove_session(&node_id);
                }

                if !in_active_pipeline {
                    // Capture info before removing
                    let label = crate::identity::nickname::short_display_name(
                        &node_id,
                        &self.shared_state.nickname_registry,
                    );

                    // Remove peer_to_node BEFORE peer_registry to prevent
                    // dispatch from resolving NodeId for a peer that's being removed
                    self.peer_to_node.remove(&peer_id);
                    self.shared_state.peer_registry.remove(&node_id);
                    // Also evict from shard holder registry. Without this, the
                    // pipeline scheduler keeps offering the dead peer as a
                    // candidate for ~90s (until the health-monitor stale-peer
                    // sweep runs), causing remote-generate to time out at the
                    // first-token timeout (120s) instead of routing to a live
                    // holder immediately.
                    self.shared_state
                        .model_registry
                        .remove_peer_from_all_shards(&node_id);
                    self.shared_state
                        .signal_dashboard(crate::daemon::state::DashboardSignal::PeersChanged);

                    self.shared_state.emit_activity(
                        crate::daemon::state::ActivityEvent::new(
                            "network",
                            "peer_disconnected",
                            format!("Computer disconnected: {}", label),
                        )
                        .with_node(format!("{}", node_id)),
                    );
                    tracing::debug!(%peer_id, "Removed disconnected peer from registry");

                    // Schedule one re-dial. Dropping the peer from the registry
                    // above is correct — a disconnected peer must not stay
                    // schedulable — but on its own it also meant we simply
                    // forgot a peer that is still running, and nothing brought
                    // it back: re-discovery relies on the peer ANNOUNCING
                    // itself, which only happens when it restarts. Two healthy
                    // LAN nodes were observed staying mutually invisible for
                    // 17+ minutes after transient `io_err` churn, both still
                    // connected to the same anchor, with zero dial attempts
                    // between them; restarting either one reconnected the pair
                    // in 6 seconds, which is what pinned it here rather than on
                    // addresses or discovery.
                    //
                    // Jittered like the unregistered-peer path below so both
                    // ends re-dialling at once don't recreate the
                    // simultaneous-dial race. `try_enqueue_redial` dedups and
                    // caps, so a peer that has genuinely left costs one attempt.
                    use std::hash::{Hash, Hasher};
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    peer_id.hash(&mut hasher);
                    let jitter_ms =
                        REDIAL_JITTER_MIN_MS + (hasher.finish() % REDIAL_JITTER_RANGE_MS);
                    tracing::info!(
                        %peer_id,
                        addr_count = redial_addrs.len(),
                        jitter_ms,
                        "Scheduling re-dial for disconnected peer"
                    );
                    self.try_enqueue_redial(peer_id, redial_addrs, jitter_ms);
                } else {
                    tracing::info!(%peer_id, "Keeping peer in registry (active pipeline) — scheduling reconnect");
                    // Active pipeline needs this peer — reconnect immediately.
                    self.try_enqueue_redial(peer_id, redial_addrs, 500);
                }
            } else if self.cut_off.contains_key(&peer_id) {
                // Cut off at Identify for running too old a release, before it
                // was registered: no entry BY DECISION, as for a foreign peer.
                tracing::trace!(%peer_id, "Not re-dialling a computer cut off for its release");
            } else if self.foreign_peers.contains(&peer_id) {
                // Identify succeeded and told us this peer does not speak
                // SwarmLLM, so it has no registry entry BY DECISION rather than
                // because Identify never ran. Without this arm the branch below
                // reads that absence as "disconnected too early" and re-dials it
                // forever — declining to register a foreign peer would otherwise
                // trade a wrong peer-list entry for an endless dial loop.
                tracing::trace!(%peer_id, "Not re-dialling a peer that does not speak SwarmLLM");
            } else {
                // Peer was never registered (connection died before Identify).
                // This typically happens during mDNS simultaneous-dial race.
                // Schedule a re-dial with random jitter to break symmetry.
                // No registry entry exists yet, so `closed_addr` is all we have;
                // when it is absent the dial falls back to whatever addresses
                // the behaviours know for this peer.
                let redial_addrs: Vec<libp2p::Multiaddr> = closed_addr.into_iter().collect();
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                peer_id.hash(&mut hasher);
                let jitter_ms = REDIAL_JITTER_MIN_MS + (hasher.finish() % REDIAL_JITTER_RANGE_MS);
                tracing::info!(
                    %peer_id,
                    addr_count = redial_addrs.len(),
                    jitter_ms,
                    "Scheduling re-dial after connection race"
                );
                self.try_enqueue_redial(peer_id, redial_addrs, jitter_ms);
            }
        } // end else (num_established == 0)
    }

    /// **Every outbound dial goes through here.** Refuses a peer Identify has
    /// already shown does not speak SwarmLLM, and names the site that asked so
    /// a log can say which path dialled.
    ///
    /// A choke point rather than a check per site, because the check-per-site
    /// version is what shipped and it did not hold: two of the six sites
    /// consulted `foreign_peers` and the node still opened 17 connections to
    /// three `openhydra` nodes in seven minutes — each one disconnected 43 ms
    /// later by the Identify gate, then dialled again. Finding *which* of the
    /// remaining four was responsible took a `-vv` capture and got no further
    /// than "not the ones with the guard"; making the wrong call
    /// unrepresentable is cheaper than the investigation, and
    /// `every_dial_goes_through_the_foreign_peer_gate` in
    /// `tests/repo_consistency.rs` keeps it that way.
    ///
    /// A dial with no peer id in it — an invite code, a bootstrap address —
    /// cannot be checked and is passed through. That is correct rather than a
    /// gap: those are addresses a user or operator named explicitly, and the
    /// Identify gate still refuses whatever answers.
    pub(super) fn dial_checked(
        &mut self,
        opts: impl Into<libp2p::swarm::dial_opts::DialOpts>,
        site: &'static str,
    ) -> Result<(), libp2p::swarm::DialError> {
        let opts = opts.into();
        if let Some(peer_id) = opts.get_peer_id() {
            // Never dial ourselves. A third party can hand our own address back
            // to us — PEX relays whatever its registry holds, and a relay
            // circuit terminating at us names us in its last `/p2p/` hop — and
            // the sender-side self-filter cannot help, because the sender is
            // someone else. libp2p refuses it, so this was never harmful, just
            // permanently wasteful: measured on a test node, 36 dials to its
            // own peer id in nine minutes, every one failing.
            //
            // `peer_cache::filter_storable` already drops self-routing
            // addresses for the cache; this is the same rule for every other
            // source, applied where all of them meet.
            if &peer_id == self.swarm.local_peer_id() {
                tracing::debug!(site, "Not dialling ourselves");
                return Ok(());
            }
            if self.foreign_peers.contains(&peer_id) {
                // DEBUG, not TRACE: this is the line that says the gate is
                // working, and looking for it at `-vv` and finding nothing is
                // how a run that proved nothing was briefly read as a run that
                // proved the gate useless.
                tracing::debug!(
                    %peer_id, site,
                    "Not dialling a peer that does not speak SwarmLLM"
                );
                return Ok(());
            }
            if self.cut_off.contains_key(&peer_id) {
                tracing::debug!(
                    %peer_id, site,
                    "Not dialling a computer cut off for running too old a release"
                );
                return Ok(());
            }
        }
        // DEBUG, not TRACE, and for the same reason the refusal above is: the
        // only way to answer "was that connection our doing?" is to have said
        // so at a level a running node actually emits. Twice now an
        // investigation has turned on that question (#404, #405) and had to
        // rebuild to answer it.
        tracing::debug!(peer_id = ?opts.get_peer_id(), site, "Dialing");
        let connection = opts.connection_id();
        let dialled = self.swarm.dial(opts);
        if dialled.is_ok() {
            // Kept so the connection, once up, says which dial made it
            // (`PeerLinks`, #586's field check). Past the bound the labels are
            // dropped, never the dials.
            if self.dial_sites.len() >= MOST_DIALS_LABELLED {
                self.dial_sites.clear();
            }
            self.dial_sites.insert(connection, site);
        }
        dialled
    }

    /// Dial `peer_id` at `addrs` — the one by-peer dial, so every site holds a
    /// circuit back until its relay is connected (#576,
    /// `relay::circuits_waiting_for_their_relay`). A circuit is held only while
    /// this node's own dial to its relay is under way — started here, as the
    /// relay client would have, or already in flight — and that dial's outcome
    /// releases it ([`Self::release_circuits_held_for`]): a connection dials one
    /// held circuit each for a few peers with `PeerCondition::Disconnected`,
    /// racing a direct attempt still in flight instead of waiting out its
    /// timeout; a failure dials the holds that were a peer's whole dial as
    /// given, which is what happened before #576. `Disconnected` is the one
    /// exception to `DisconnectedAndNotDialing` (gotcha #405's duplicates): only
    /// a held circuit, only to a peer still not connected, within the per-relay
    /// share of three.
    ///
    /// A peer this node will not dial, or one connected that the condition
    /// refuses, is dialled as given — refused as before, starting no relay dial
    /// (pre-release review, 2026-12-10). `extend` lets Kademlia and Identify add
    /// what they know; a dial left with no address and no `extend` is not made
    /// — its circuits are held, and are then the peer's whole dial (`alone`):
    /// their outcome is the peer's failure path, so a hold is never dropped
    /// without one.
    ///
    /// Prior art: none fixes it upstream — rust-libp2p discussion #5324 reports
    /// the same "Response from behaviour was canceled" on a circuit dial right
    /// after a start (unanswered); go-libp2p's relay transport dials the relay
    /// inside the circuit dial itself, so its dial cannot be refused this way.
    pub(super) fn dial_peer(
        &mut self,
        peer_id: libp2p::PeerId,
        addrs: Vec<libp2p::Multiaddr>,
        condition: libp2p::swarm::dial_opts::PeerCondition,
        extend: bool,
        site: &'static str,
    ) -> Result<(), libp2p::swarm::DialError> {
        use libp2p::swarm::dial_opts::PeerCondition;
        let refused_anyway = self.will_not_dial(&peer_id)
            || (self.swarm.is_connected(&peer_id)
                && matches!(
                    condition,
                    PeerCondition::Disconnected | PeerCondition::DisconnectedAndNotDialing
                ));
        if refused_anyway || !crate::network::relay::circuit_awaits_relay() {
            return self
                .dial_as_given(peer_id, addrs, condition, extend, site)
                .map(|_| ());
        }
        let (mut now, waiting) =
            crate::network::relay::circuits_waiting_for_their_relay(addrs, |relay| {
                self.swarm.is_connected(relay)
            });
        let at = std::time::Instant::now();
        let mut relays: Vec<libp2p::PeerId> = waiting.iter().map(|(r, _, _)| *r).collect();
        relays.sort();
        relays.dedup();
        // Held whole or not at all, asked before any relay dial starts.
        let room = !waiting.is_empty() && self.circuits_awaiting_relay.has_room(relays.len(), at);
        let mut relays_under_way: Vec<(libp2p::PeerId, bool)> = Vec::new();
        let mut to_hold: Vec<(libp2p::PeerId, libp2p::Multiaddr)> = Vec::new();
        for (relay, relay_addr, circuit) in waiting {
            if !room {
                now.push(circuit);
                continue;
            }
            let under_way = match relays_under_way.iter().find(|(r, _)| *r == relay) {
                Some((_, under_way)) => *under_way,
                None => {
                    let under_way = self.relay_dial_under_way(relay, relay_addr);
                    relays_under_way.push((relay, under_way));
                    under_way
                }
            };
            if under_way {
                to_hold.push((relay, circuit));
            } else {
                now.push(circuit);
            }
        }
        let dialled = if now.is_empty() && !extend {
            None
        } else {
            Some(self.dial_as_given(peer_id, now, condition, extend, site))
        };
        // Nothing of this dial is in flight: the held circuits ARE the dial.
        let alone = matches!(
            dialled,
            None | Some(Err(libp2p::swarm::DialError::NoAddresses))
        );
        let held_any = !to_hold.is_empty();
        for (relay, circuit) in to_hold {
            if self
                .circuits_awaiting_relay
                .hold(relay, peer_id, circuit, alone, at)
            {
                tracing::debug!(
                    %peer_id, %relay, site, alone,
                    "DIAG: a circuit waits for its relay's connection (#576)"
                );
            }
        }
        match dialled {
            None => Ok(()),
            Some(Err(libp2p::swarm::DialError::NoAddresses)) if held_any => Ok(()),
            Some(result) => result.map(|_| ()),
        }
    }

    /// Whether [`Self::dial_checked`] refuses a dial to `peer` outright: this
    /// node itself, a peer that does not speak SwarmLLM, or one cut off.
    fn will_not_dial(&self, peer: &libp2p::PeerId) -> bool {
        peer == self.swarm.local_peer_id()
            || self.foreign_peers.contains(peer)
            || self.cut_off.contains_key(peer)
    }

    /// Whether this node's dial to `relay` is under way: started now (with the
    /// relay client's own `extend`), or refused because one is already in
    /// flight. A relay this node will not dial (itself, a foreign or cut-off
    /// peer) or one whose dial could not start is not: its circuits are dialled
    /// at once, as before #576.
    fn relay_dial_under_way(
        &mut self,
        relay: libp2p::PeerId,
        relay_addr: libp2p::Multiaddr,
    ) -> bool {
        if self.will_not_dial(&relay) {
            return false;
        }
        match self.dial_as_given(
            relay,
            vec![relay_addr],
            libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing,
            true,
            "circuit_relay",
        ) {
            Ok(_) | Err(libp2p::swarm::DialError::DialPeerConditionFalse(_)) => true,
            Err(e) => {
                tracing::debug!(%relay, error = %e, "Relay dial for a held circuit failed to start");
                false
            }
        }
    }

    /// The circuits held for `relay` (#576), now that its dial has an outcome —
    /// `Connected` from `handle_connection_established` (a DIRECT connection:
    /// the relay client uses no other), `Failed` on the relay's dial failure or
    /// a relayed connection to it. `relay::circuits_to_release` says which are
    /// dialled: one circuit each for the first three peers on a connection
    /// (`Disconnected`, racing a direct dial still in flight), the whole-dial
    /// holds as given on a failure (they fail as they did before #576). A
    /// whole-dial hold left undialled runs the peer's failure path (pre-release
    /// review, 2026-12-10). A circuit released beside the peer's own dial is
    /// not told apart: if both fail, the peer's redial count moves twice — at
    /// most three peers per relay connection, and none at a start, when no
    /// peer is being redialled. Suppressing one of the two could swallow the
    /// round's only failure once the peer's own dial had already ended, and
    /// stall its redials (second pre-release review, 2026-12-10).
    pub(super) fn release_circuits_held_for(
        &mut self,
        relay: libp2p::PeerId,
        outcome: crate::network::relay::RelayOutcome,
        site: &'static str,
    ) {
        use crate::network::relay::RelayOutcome;
        let held = self
            .circuits_awaiting_relay
            .take(&relay, std::time::Instant::now());
        if held.is_empty() {
            return;
        }
        let held_peers = held.len();
        let release = crate::network::relay::circuits_to_release(held, outcome, |peer| {
            self.swarm.is_connected(peer)
        });
        if held_peers > release.dial.len() {
            tracing::debug!(
                %relay, ?outcome, held_peers, released = release.dial.len(),
                "Held circuits not dialled are left to their peers' own dial or redial (#576)"
            );
        }
        let condition = match outcome {
            RelayOutcome::Connected => libp2p::swarm::dial_opts::PeerCondition::Disconnected,
            RelayOutcome::Failed => {
                libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing
            }
        };
        for (peer, circuits, alone) in release.dial {
            tracing::info!(
                %peer, %relay, site, alone,
                "DIAG: dialling a circuit held for its relay's dial (#576)"
            );
            let _ = self.dial_as_given(peer, circuits, condition, false, site);
        }
        for peer in release.failed_alone {
            self.schedule_redial_retry(peer);
        }
    }

    /// The by-peer `DialOpts`, built here only (guard
    /// `every_dial_by_peer_holds_its_circuits_for_their_relay`); private, so a
    /// site in another module goes through [`Self::dial_peer`]. Answers the
    /// dial's connection id, which its outcome event carries.
    fn dial_as_given(
        &mut self,
        peer_id: libp2p::PeerId,
        addrs: Vec<libp2p::Multiaddr>,
        condition: libp2p::swarm::dial_opts::PeerCondition,
        extend: bool,
        site: &'static str,
    ) -> Result<libp2p::swarm::ConnectionId, libp2p::swarm::DialError> {
        let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer_id)
            .addresses(addrs)
            .condition(condition);
        let opts = if extend {
            opts.extend_addresses_through_behaviour().build()
        } else {
            opts.build()
        };
        let dial = opts.connection_id();
        self.dial_checked(opts, site).map(|()| dial)
    }

    /// Dial bootstrap / cached peers — **one dial per peer**, through the
    /// foreign-peer gate.
    ///
    /// Replaces `discovery::bootstrap_peers`, which dialled every address
    /// separately with a bare `swarm.dial(addr)`: no `PeerCondition`, so
    /// libp2p's per-peer dedup could not see it, and no foreign-peer gate,
    /// because it never reached [`Self::dial_checked`]. That is how a peer
    /// cached at two addresses collected three connections (gotcha #405), and
    /// why the #404 audit missed this site — the repo test looked for
    /// `self.swarm.dial(` and this was a free function taking `&mut Swarm`.
    ///
    /// `DisconnectedAndNotDialing` is libp2p's own default and the point of the
    /// change: it refuses a second dial while one is still in flight, which
    /// `Disconnected` does not.
    ///
    /// Handing one attempt every address is not slower than dialling each
    /// separately — libp2p races them concurrently inside the attempt and keeps
    /// only the first to connect.
    pub(super) fn dial_bootstrap_peers(&mut self, addrs: &[String]) -> usize {
        let mut dialed = 0;
        for entry in crate::network::discovery::plan_bootstrap_dials(addrs) {
            let opts = match entry.peer {
                Some(peer_id) => {
                    if self.swarm.is_connected(&peer_id) {
                        continue;
                    }
                    // Seeding Kademlia puts the peer in its table, which hands it
                    // to every node that asks. One out of reach for an hour left
                    // the table on a failed dial and is not seeded back: it is
                    // still dialled, and a connection puts it back (#413).
                    if !self
                        .last_reached
                        .out_of_reach_long(&peer_id, std::time::Instant::now())
                    {
                        // Oldest first: the table drops from that end
                        // (`stale_peers::past_the_newest`), the cache lists from the other.
                        for addr in entry.addrs.iter().rev() {
                            self.swarm
                                .behaviour_mut()
                                .kademlia
                                .add_address(&peer_id, addr.clone());
                        }
                    }
                    self.dial_peer(
                        peer_id,
                        entry.addrs.clone(),
                        libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing,
                        false,
                        "bootstrap",
                    )
                }
                // Names nobody, so there is nothing to dedup against and
                // nothing for the gate to check. Genuine first contact.
                None => match entry.addrs.first() {
                    Some(addr) => self.dial_checked(addr.clone(), "bootstrap"),
                    None => continue,
                },
            };
            match opts {
                Ok(()) => {
                    dialed += 1;
                    tracing::debug!(
                        peer_id = ?entry.peer,
                        addr_count = entry.addrs.len(),
                        "Dialing bootstrap peer"
                    );
                }
                Err(e) => {
                    tracing::debug!(peer_id = ?entry.peer, error = %e, "DIAG: bootstrap dial failed");
                }
            }
        }
        dialed
    }

    /// Is a re-dial of this peer queued?
    fn redial_waits(&self, peer_id: &libp2p::PeerId) -> bool {
        self.pending_redial.iter().any(|(pid, _, _)| pid == peer_id)
    }

    /// Enqueue a re-dial unless this peer already has one queued or the
    /// queue is at `MAX_PENDING_REDIAL`. Shared by both the active-pipeline
    /// and the unregistered-peer reconnect paths so the dedup+cap
    /// invariant lives in one place (R97).
    ///
    /// `addrs` may be empty: the dial is then made by peer id alone and the
    /// behaviours supply the addresses. An empty list is NOT a reason to skip
    /// the re-dial — that gate is what left two LAN peers mutually invisible
    /// (see the note in `handle_connection_closed`).
    pub(super) fn try_enqueue_redial(
        &mut self,
        peer_id: libp2p::PeerId,
        addrs: Vec<libp2p::Multiaddr>,
        delay_ms: u64,
    ) {
        // A computer cut off for its release is let back by the liveness
        // tick, and dials US when it has updated; a re-dial would be refused.
        if self.cut_off.contains_key(&peer_id) {
            return;
        }
        if !self.redial_waits(&peer_id) && self.pending_redial.len() < MAX_PENDING_REDIAL {
            let scheduled = std::time::Instant::now() + std::time::Duration::from_millis(delay_ms);
            // Remember the addresses so a dial FAILURE can retry with the same
            // set; the entry is also what marks this peer as one we have been
            // connected to, and so may retry at all.
            if self.redial_attempts.len() >= MAX_REDIAL_TRACKED_PEERS {
                self.redial_attempts.clear();
            }
            self.redial_attempts
                .entry(peer_id)
                .or_insert_with(|| (addrs.clone(), 0));
            self.pending_redial.push((peer_id, addrs, scheduled));
        }
    }

    /// Count a request/response failure against `peer`, and close the
    /// connection once the peer has failed `MAX_CONSECUTIVE_RR_FAILURES` in a
    /// row without answering anything.
    ///
    /// A live connection is not evidence a peer is usable. libp2p holds a
    /// TCP+yamux connection open indefinitely while every request to it times
    /// out, and `connected_node_ids` — which the scheduler treats as the
    /// liveness oracle — is derived from exactly that. Closing the connection
    /// is what removes the peer from it, and `handle_connection_closed` then
    /// schedules the bounded-backoff re-dial, so a peer that recovers comes
    /// back on its own.
    ///
    /// A peer serving an active pipeline is never closed on this path. A long
    /// forward legitimately keeps a node busy for minutes, and tearing down the
    /// connection mid-pipeline would fail a request that was about to succeed —
    /// the same exemption `check_peer_health` already makes for staleness.
    ///
    /// Only a failure that means silence is counted (`failure_counts_as_silence`)
    /// — the decision is made here, so a caller cannot count a connection the
    /// transport already lost.
    pub(super) fn note_rr_failure(
        &mut self,
        peer: libp2p::PeerId,
        error: &libp2p::request_response::OutboundFailure,
    ) {
        if !failure_counts_as_silence(error) {
            return;
        }
        let now = std::time::Instant::now();
        let entry = self.rr_failures.entry(peer).or_insert((0, now));
        entry.0 += 1;
        let failures = entry.0;
        let silent_for = now.saturating_duration_since(entry.1);
        if !should_close_unresponsive(failures, silent_for) {
            return;
        }
        if let Some(node_id) = self.peer_to_node.get(&peer).map(|r| r.clone()) {
            let in_active_pipeline = self.shared_state.active_pipelines.iter().any(|entry| {
                entry
                    .value()
                    .segments
                    .iter()
                    .any(|seg| seg.node_id == node_id)
            });
            if in_active_pipeline {
                tracing::debug!(
                    %peer,
                    failures,
                    "Peer is unresponsive but is serving an active pipeline — not closing"
                );
                return;
            }
        }
        self.rr_failures.remove(&peer);
        tracing::warn!(
            %peer,
            failures,
            "Peer has not answered {} requests in a row — closing the connection so it \
             stops being offered work; a re-dial is scheduled",
            failures
        );
        // Triggers ConnectionClosed → registry eviction + jittered re-dial.
        let _ = self.swarm.disconnect_peer_id(peer);
    }

    /// A peer whose connection has closed AND whose re-dial has just failed
    /// cannot deliver a result — there is no connection for one to arrive on.
    /// Fail every forward still waiting on it now, so the pipeline fails over
    /// in seconds (or, with no standby, reports the failure at once) instead
    /// of waiting out the segment's compute deadline — 600 s for a cold
    /// prefill.
    ///
    /// **This is not the gamble the receipt-ACK fast-fail's standby gate
    /// protects against** (gotcha #386). That gate exists because a CONNECTED
    /// peer that has not acknowledged may still be computing, and abandoning
    /// it with nowhere to fail over to converts a slow success into a hard
    /// 503 — measured, a result arrived 1.6 s after we gave up on it. Here
    /// there is no slow success left to discard: the connection is gone, the
    /// peer could not be reached again, and the serving side abandons an
    /// inbound forward the moment it sees its coordinator's connection close
    /// (`handle_connection_closed`, "abandoning inbound segment forward"), so
    /// the work is not being done anywhere either. That is why this needs no
    /// standby gate.
    ///
    /// Seen twice on 2026-09-01 (gotcha #436): an external tester's 14B
    /// request lost a segment's peer mid-request (`connection closed`, then
    /// `Dial failed — retrying` cascading) and streamed 0 tokens for 392 s
    /// before their client gave up; our own 14B stream waited a 240 s decode
    /// deadline on a peer that had stopped answering. The close and the
    /// failed dial were both in the log while the pipeline waited.
    ///
    /// A peer that is connected again by the time its dial failure is
    /// reported — it dialled US while our dial was in flight — keeps every
    /// deadline: its result can still arrive.
    fn fail_forwards_awaiting_departed_peer(&mut self, peer_id: &libp2p::PeerId) {
        if self.swarm.is_connected(peer_id) {
            return;
        }
        let Some(node_id) = self
            .departed_peer_nodes
            .get(peer_id)
            .cloned()
            .or_else(|| self.peer_to_node.get(peer_id).map(|r| r.clone()))
        else {
            return;
        };
        let failed = self.shared_state.fail_layer_results_awaiting(
            &node_id,
            "Peer departed: its connection closed and it could not be reached again",
        );
        if failed.is_empty() {
            return;
        }
        tracing::warn!(
            %peer_id,
            node = %node_id,
            failed = failed.len(),
            request_ids = ?failed.iter().take(5).map(|u| u.to_string()).collect::<Vec<_>>(),
            "DIAG: peer departed with forwards outstanding — failed them so the pipeline can fail over"
        );
    }

    /// Re-enqueue a re-dial after a dial failure, on a bounded backoff.
    ///
    /// Only peers with a `redial_attempts` entry are retried — that entry is
    /// created by `try_enqueue_redial`, so it means "we were connected to this
    /// peer and lost it", not "some dial somewhere failed". Bootstrap, PEX and
    /// DHT dial targets are therefore untouched, which is what keeps this from
    /// becoming a dial storm.
    pub(super) fn schedule_redial_retry(&mut self, peer_id: libp2p::PeerId) {
        if !self.redial_attempts.contains_key(&peer_id) {
            return;
        }
        // This dial failure is the second half of the departure proof (the
        // close was the first): the peer is gone AND cannot be reached, so any
        // forward still waiting on it is failed NOW rather than at its compute
        // deadline. Runs on every failed attempt, not only the last — the
        // waiters exist on the first failure or not at all, and later
        // attempts find nothing left to fail.
        self.fail_forwards_awaiting_departed_peer(&peer_id);
        // The next re-dial is still waiting, so this was somebody else's dial: a
        // cached address, a lookup, a circuit. It spends nothing. Until 2026-12-29
        // it did, a third of the attempts in two months of one node's log, and the
        // fifth came a median of 75 s after the first, not the 185 s of the schedule.
        if self.redial_waits(&peer_id) {
            return;
        }
        let Some((addrs, attempts)) = self.redial_attempts.get_mut(&peer_id) else {
            return;
        };
        let Some(delay_ms) = redial_backoff_ms(*attempts) else {
            tracing::debug!(
                %peer_id,
                attempts = *attempts,
                "Giving up re-dialling peer — treating it as departed"
            );
            self.redial_attempts.remove(&peer_id);
            self.departed_peer_nodes.remove(&peer_id);
            return;
        };
        *attempts += 1;
        let attempt_no = *attempts;
        let addrs = addrs.clone();
        tracing::info!(
            %peer_id,
            attempt = attempt_no,
            max_attempts = MAX_REDIAL_ATTEMPTS,
            delay_ms,
            addr_count = addrs.len(),
            "Dial failed — retrying re-dial after backoff"
        );
        // Not `try_enqueue_redial`: it would re-create the attempts entry we are
        // counting down.
        if self.pending_redial.len() < MAX_PENDING_REDIAL {
            let scheduled = std::time::Instant::now() + std::time::Duration::from_millis(delay_ms);
            self.pending_redial.push((peer_id, addrs, scheduled));
        }
    }
}

/// The connected peers offline mode closes: those whose connection's far end is
/// on the open internet, by the dial gate's own predicate
/// (`pool::invite::multiaddr_is_internet_reachable`). A circuit we dialled names
/// its relay and counts as off this network; an inbound circuit's remote is a
/// bare `/p2p/<source>`, judged by the connection to its relay, itself a peer.
fn peers_off_this_network(
    remotes: &std::collections::HashMap<libp2p::PeerId, super::PeerRemote>,
) -> Vec<libp2p::PeerId> {
    remotes
        .iter()
        .filter(|(_, remote)| crate::pool::invite::multiaddr_is_internet_reachable(&remote.addr))
        .map(|(peer, _)| *peer)
        .collect()
}

impl NetworkManager {
    /// Offline mode closes the connections it would not have let open (#468).
    /// The transport refuses every new one to or from the open internet
    /// (`network::transport::OfflineGate`), but one opened before the switch was
    /// turned on would go on carrying gossip, lookups, requests and new relay
    /// circuits — so the liveness tick closes each peer whose connection is to
    /// an address off this network, within a tick of the switch. One record a
    /// peer (`peer_remote_addrs`, its newest connection): a peer whose newest is
    /// on this network keeps an older one to the open internet until it closes.
    pub(super) fn close_internet_connections_while_offline(&mut self) {
        if !self
            .shared_state
            .credits
            .offline_mode
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        for peer in peers_off_this_network(&self.peer_remote_addrs) {
            tracing::info!(
                %peer,
                "Offline mode: closed the connection to a computer on the open internet (#468)"
            );
            let _ = self.swarm.disconnect_peer_id(peer);
        }
    }

    /// "Local network only" turned off (#564): rejoin the swarm as a start
    /// does — the cached peers, the configured bootstrap peers, a Kademlia
    /// bootstrap. A node that started with the switch on dialled none of them,
    /// and the bootstrap retry stands down once any peer (a LAN one) is
    /// connected, so the swarm was reached again only after a restart; the
    /// discovery tick's redial covers the cache alone, five minutes later.
    pub(super) fn rejoin_the_swarm_after_offline(&mut self) {
        let cached = self.dialable_peer_cache();
        let boots = self.shared_state.config.network.bootstrap_peers.clone();
        let dialled = self.dial_bootstrap_peers(&cached) + self.dial_bootstrap_peers(&boots);
        let _ = crate::network::discovery::trigger_bootstrap(&mut self.swarm);
        tracing::info!(
            dialled,
            "Local network only is off — rejoining the swarm (#564)"
        );
    }
}

/// The OFF edge of "Local network only", seen from the liveness tick (#564):
/// the switch is an atomic the Dashboard flips, so the network manager learns
/// of a change only by reading it.
pub(super) struct OfflineEdge {
    was_on: bool,
}

impl OfflineEdge {
    pub(super) fn starting(on: bool) -> Self {
        Self { was_on: on }
    }

    /// True on the one tick the switch is first read off after being on.
    pub(super) fn turned_off(&mut self, on: bool) -> bool {
        let edge = self.was_on && !on;
        self.was_on = on;
        edge
    }
}

#[cfg(test)]
mod offline_edge_tests {
    use super::OfflineEdge;

    /// Rejoining fires once a turn-off, never while the switch stays where it
    /// is, and again after it is turned on and off a second time.
    #[test]
    fn the_swarm_is_rejoined_once_each_time_the_switch_turns_off() {
        let mut edge = OfflineEdge::starting(true);
        assert!(!edge.turned_off(true));
        assert!(edge.turned_off(false));
        assert!(!edge.turned_off(false), "once, not every tick");
        assert!(!edge.turned_off(true));
        assert!(edge.turned_off(false));
        let mut never_on = OfflineEdge::starting(false);
        assert!(
            !never_on.turned_off(false),
            "a node that was never offline has nothing to rejoin"
        );
    }
}

#[cfg(test)]
mod offline_sweep_tests {
    use super::peers_off_this_network;
    use libp2p::core::ConnectedPoint;
    use libp2p::PeerId;

    /// The connections open when offline mode is turned on: one a peer on the
    /// internet made to us, one we made to the anchor over QUIC, a circuit we
    /// dialled, and one from the computer next to us. All but the last close.
    #[test]
    fn offline_mode_closes_the_peers_reached_over_the_open_internet() {
        let names = crate::network::helpers::ConfiguredNames::of_bootstrap(
            &crate::config::network::default_bootstrap_peers(),
        );
        let mut remotes = std::collections::HashMap::new();
        let (from_far, to_far, by_circuit, next_door) = (
            PeerId::random(),
            PeerId::random(),
            PeerId::random(),
            PeerId::random(),
        );
        let listener = |from: &str| ConnectedPoint::Listener {
            local_addr: "/ip4/0.0.0.0/tcp/8810".parse().unwrap(),
            send_back_addr: from.parse().unwrap(),
        };
        let dialer = |to: String| ConnectedPoint::Dialer {
            address: to.parse().unwrap(),
            role_override: libp2p::core::Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        };
        for (peer, endpoint) in [
            (from_far, listener("/ip4/95.233.105.157/tcp/40000")),
            (
                to_far,
                dialer("/ip4/212.132.104.177/udp/8800/quic-v1".into()),
            ),
            (
                by_circuit,
                dialer(format!(
                    "/ip4/192.168.1.200/tcp/8810/p2p/{}/p2p-circuit/p2p/{by_circuit}",
                    PeerId::random()
                )),
            ),
            (next_door, listener("/ip4/192.168.1.200/tcp/51000")),
        ] {
            crate::network::manager::record_peer_remote(&mut remotes, peer, &endpoint, &names);
        }
        let mut closed = peers_off_this_network(&remotes);
        closed.sort();
        let mut expected = vec![from_far, to_far, by_circuit];
        expected.sort();
        assert_eq!(closed, expected);
    }
}

#[cfg(test)]
mod redial_address_tests {
    use super::{redial_addresses, redial_backoff_ms, MAX_REDIAL_ATTEMPTS};
    use libp2p::Multiaddr;

    use super::{
        failure_counts_as_silence, should_close_unresponsive, MAX_CONSECUTIVE_RR_FAILURES,
        RR_FAILURES_AFTER_SILENCE, RR_SILENCE_BEFORE_SHORT_RUN_COUNTS,
    };
    use std::time::Duration;

    /// A connection the transport has lost fails every request in flight on it
    /// at once; those failures must not read as a peer that stopped answering
    /// (14 of 16 warnings on 2026-10-16), or the close takes down the peer's
    /// other, healthy connection.
    #[test]
    fn a_connection_the_transport_lost_is_not_counted_as_a_silent_peer() {
        use libp2p::request_response::OutboundFailure;
        use std::io::{Error, ErrorKind};
        assert!(failure_counts_as_silence(&OutboundFailure::Timeout));
        assert!(failure_counts_as_silence(
            &OutboundFailure::UnsupportedProtocols
        ));
        for (what, failure) in [
            ("closed", OutboundFailure::ConnectionClosed),
            ("never dialled", OutboundFailure::DialFailure),
            (
                "QUIC connection lost",
                OutboundFailure::Io(Error::new(ErrorKind::NotConnected, "connection lost")),
            ),
            (
                "yamux connection closed",
                OutboundFailure::Io(Error::new(ErrorKind::WriteZero, "connection is closed")),
            ),
            (
                "stream ended",
                OutboundFailure::Io(Error::from(ErrorKind::UnexpectedEof)),
            ),
        ] {
            assert!(
                !failure_counts_as_silence(&failure),
                "a {what} failure is the transport's report, not the peer's silence"
            );
        }
    }

    /// The anchor — a healthy, critical relay — was measured reaching 5
    /// consecutive failures in normal operation. Neither route to closing may
    /// fire anywhere near that, whatever the elapsed time.
    #[test]
    fn a_healthy_peers_worst_measured_run_never_closes() {
        for secs in [0u64, 90, 600, 3600] {
            assert!(
                !should_close_unresponsive(5, Duration::from_secs(secs)),
                "5 failures must never close, even after {secs}s — that is the relay's worst run"
            );
        }
    }

    /// A burst of failures with no elapsed silence must not close: a busy peer
    /// fails in bursts while still answering in between, and any answer resets
    /// both signals.
    #[test]
    fn a_burst_without_silence_does_not_close() {
        assert!(!should_close_unresponsive(
            RR_FAILURES_AFTER_SILENCE,
            Duration::from_secs(1)
        ));
    }

    /// The point of the change: a dead return path is caught in about two
    /// minutes rather than ten.
    #[test]
    fn sustained_silence_closes_on_the_shorter_run() {
        assert!(should_close_unresponsive(
            RR_FAILURES_AFTER_SILENCE,
            RR_SILENCE_BEFORE_SHORT_RUN_COUNTS
        ));
        assert!(
            !should_close_unresponsive(
                RR_FAILURES_AFTER_SILENCE - 1,
                RR_SILENCE_BEFORE_SHORT_RUN_COUNTS
            ),
            "the short route still needs its own failure count"
        );
    }

    /// The long run remains a route on its own, for a peer that answers
    /// occasionally and so keeps resetting the clock without ever recovering.
    #[test]
    fn a_long_run_closes_regardless_of_elapsed_time() {
        assert!(should_close_unresponsive(
            MAX_CONSECUTIVE_RR_FAILURES,
            Duration::from_secs(0)
        ));
    }

    #[test]
    fn the_retry_schedule_is_bounded_and_increasing() {
        let mut prev = 0;
        for attempt in 0..MAX_REDIAL_ATTEMPTS {
            let d = redial_backoff_ms(attempt).expect("attempt within budget has a delay");
            assert!(d > prev, "delays must grow: {d} after {prev}");
            prev = d;
        }
        assert_eq!(
            redial_backoff_ms(MAX_REDIAL_ATTEMPTS),
            None,
            "the budget must run out — an unbounded retry is a dial storm"
        );
    }

    #[test]
    fn the_retry_window_outlasts_a_peer_reboot() {
        // The point of retrying at all: the first re-dial lands 2-5s after the
        // drop, when a rebooting peer is still down. If the whole schedule
        // expired before it came back, the retry would buy nothing.
        let total: u64 = (0..MAX_REDIAL_ATTEMPTS).filter_map(redial_backoff_ms).sum();
        assert!(
            total >= 300_000,
            "retry window {total}ms is too short to cover a restart"
        );
    }

    const LAN: &str = "/ip4/192.168.1.60/udp/8800/quic-v1";
    const LAN_TCP: &str = "/ip4/192.168.1.60/tcp/8810";
    const CIRCUIT: &str = "/ip4/212.132.104.177/tcp/8810/p2p/12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G/p2p-circuit";

    #[test]
    fn an_inbound_close_still_yields_addresses_to_dial() {
        // The regression, in one assertion. `closed_addr` is None for every
        // connection the PEER dialled, and the re-dial used to be gated on it —
        // so a peer that reached us inbound was never re-dialled at all. Two LAN
        // nodes 2 ms apart stayed mutually invisible for over two hours.
        let advertised = vec![LAN.to_string(), LAN_TCP.to_string()];
        let out = redial_addresses(None, &advertised);

        assert_eq!(out.len(), 2, "advertised addresses must be used: {out:?}");
        assert_eq!(out[0], LAN.parse::<Multiaddr>().unwrap());
    }

    #[test]
    fn the_closed_address_is_tried_first() {
        let closed: Multiaddr = LAN_TCP.parse().unwrap();
        let out = redial_addresses(Some(&closed), &[LAN.to_string()]);

        assert_eq!(out[0], closed, "the address that just worked leads");
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn a_relay_circuit_is_not_re_dialled_as_a_hint() {
        // Re-dialling the circuit we just lost rebuilds a relayed path to a peer
        // we may be able to reach directly — which is how the observed pair ended
        // up talking through an anchor in another country while 2 ms apart.
        let closed: Multiaddr = CIRCUIT.parse().unwrap();
        let out = redial_addresses(Some(&closed), &[LAN.to_string()]);

        assert_eq!(out, vec![LAN.parse::<Multiaddr>().unwrap()]);
    }

    #[test]
    fn no_hints_and_no_advertised_addresses_is_allowed() {
        // Empty is a legitimate answer: the caller dials by peer id and the
        // behaviours supply addresses. It must NOT be turned back into a
        // "skip the re-dial" signal.
        assert!(redial_addresses(None, &[]).is_empty());
    }

    #[test]
    fn duplicates_are_collapsed() {
        let closed: Multiaddr = LAN.parse().unwrap();
        let out = redial_addresses(Some(&closed), &[LAN.to_string(), LAN_TCP.to_string()]);

        assert_eq!(out.len(), 2, "the shared address is listed once: {out:?}");
    }
}
