//! Identify protocol handler — peer NodeId derivation, encryption session
//! establishment, peer_registry/peer_to_node insertion, LAN auto-detection,
//! anti-gaming subnet tracking, and bounded eviction of distant peers.
//!
//! Called from `events.rs::handle_swarm_event` on `IdentifyEvent::Received`.
//! Must remain synchronous (no `.await`) — the swarm event loop cannot tolerate
//! suspending here. All cross-task state access uses try_lock / DashMap /
//! atomics for that reason.

use crate::network::helpers::{extract_ipv4_bytes, is_non_public_ipv4_bytes};
use crate::types::{NodeId, PeerInfo};

use super::{NetworkManager, MAX_FOREIGN_PEERS};

/// Most `peer_registry` entries kept as peers identify (S3); past it one is
/// dropped per identify (`NetworkManager::evict_one_registered_peer`).
const MAX_PEER_REGISTRY: usize = 200;
/// Most `peer_registry` entries for nodes this node is NOT connected to that
/// proven relayed origins may hold (#299), on top of the peers that identified:
/// a relayed origin is registered by its first proven body, and each body
/// re-registers it, so dropping one costs only a re-registration.
pub(super) const MAX_UNCONNECTED_REGISTERED: usize = 64;
/// Most NodeId ↔ PeerId mappings kept, in `peer_to_node` and in the persistent
/// `peer_id_map` (NET-C4).
pub(super) const MAX_PEER_TO_NODE: usize = 10_000;

/// The most computers blocked at once for running a release too far behind
/// ([`NetworkManager::cut_off_peer`]) — the cap `MAX_FOREIGN_PEERS` puts on
/// the other list a stranger's key can grow.
pub(super) const MAX_CUT_OFF: usize = 1024;

impl NetworkManager {
    /// The nodes in a pipeline this node is running, which keep their registry
    /// entry whatever the cap.
    fn active_pipeline_nodes(&self) -> std::collections::HashSet<NodeId> {
        self.shared_state
            .active_pipelines
            .iter()
            .flat_map(|e| {
                e.value()
                    .segments
                    .iter()
                    .map(|s| s.node_id.clone())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The `peer_registry` entries that can go without touching a connection:
    /// nodes this node is not connected to — a proven relayed origin, or a peer
    /// gone and not yet swept — never a LAN peer, a node in a running pipeline
    /// or `keep`. How many there are, and the one to give up: one that has
    /// said nothing of itself (no capability) before one that has, then the
    /// one unseen longest. A relayed origin's entry is where its gossiped
    /// capability lands, and without one the use gate refuses it
    /// (`swarm_use::unheard`), so a stranger minting origins — each a signed
    /// relayed body, blank — must not push out an honest relay-only
    /// computer's entry and keep it refused (security review of #403).
    pub(super) fn unconnected_registry_entries(&self, keep: &NodeId) -> (usize, Option<NodeId>) {
        let in_pipelines = self.active_pipeline_nodes();
        let mut count = 0;
        let mut first_to_go: Option<((bool, chrono::DateTime<chrono::Utc>), NodeId)> = None;
        for entry in self.shared_state.peer_registry.iter() {
            if entry.is_lan_peer
                || entry.key() == keep
                || in_pipelines.contains(entry.key())
                || self.shared_state.connected_node_ids.contains(entry.key())
            {
                continue;
            }
            count += 1;
            // `false` sorts first: nothing said goes before something said.
            let rank = (entry.capability.is_some(), entry.last_seen);
            if first_to_go.as_ref().is_none_or(|(held, _)| rank < *held) {
                first_to_go = Some((rank, entry.key().clone()));
            }
        }
        (count, first_to_go.map(|(_, id)| id))
    }

    /// Drop one `peer_registry` entry to stay under [`MAX_PEER_REGISTRY`]: a
    /// node this node is not connected to first, the one unseen longest, so
    /// proven relayed origins — anyone can mint one — never cost a connection
    /// (#299); only then the connected peer with the highest measured latency,
    /// which is disconnected. Never a LAN peer, a node in a running pipeline or
    /// `keep` (the peer that just identified).
    pub(super) fn evict_one_registered_peer(&mut self, keep: &NodeId) {
        if let (_, Some(unconnected)) = self.unconnected_registry_entries(keep) {
            self.shared_state.peer_registry.remove(&unconnected);
            tracing::debug!(
                evicted = %unconnected,
                registry_size = self.shared_state.peer_registry.len(),
                "Dropped an unconnected node's entry to stay under the registry cap"
            );
            return;
        }
        let in_pipelines = self.active_pipeline_nodes();
        let evict_candidate = self
            .shared_state
            .peer_registry
            .iter()
            .filter(|e| !e.is_lan_peer && !in_pipelines.contains(e.key()) && e.key() != keep)
            // Prefer evicting peers with known high latency over unmeasured peers.
            // Unmeasured peers (None) get 0 so they survive until measured.
            .max_by_key(|e| e.latency_ms.unwrap_or(0))
            .map(|e| e.key().clone());
        if let Some(evict_id) = evict_candidate {
            self.shared_state.peer_registry.remove(&evict_id);
            // Also remove from peer_to_node and disconnect
            let evict_peer = self
                .peer_to_node
                .iter()
                .find(|e| *e.value() == evict_id)
                .map(|e| *e.key());
            if let Some(pid) = evict_peer {
                self.peer_to_node.remove(&pid);
                let _ = self.swarm.disconnect_peer_id(pid);
                // The close path finds nothing to clean once `peer_to_node`
                // has gone, so what it would have dropped is dropped here.
                if self.forget_connected_node(&evict_id) {
                    tracing::info!(
                        node = %evict_id,
                        peers = self.shared_state.connected_node_ids.len(),
                        "Peer disconnected — the farthest, to stay under the peer list's cap"
                    );
                }
            }
            tracing::debug!(
                evicted = %evict_id,
                registry_size = self.shared_state.peer_registry.len(),
                "Evicted distant peer to stay under registry cap"
            );
        }
    }

    /// Record `node_id`'s PeerId in the persistent `peer_id_map`, within
    /// [`MAX_PEER_TO_NODE`] — the one writer for both Identify and a proven
    /// relayed origin (#299). At the cap, a mapping for a node no longer in
    /// `peer_registry` makes room (the health monitor drops those too,
    /// `cleanup_stale_peer_id_map`); with none, the map is left as it is.
    pub(super) fn remember_peer_id(&self, node_id: &NodeId, peer_bytes: Vec<u8>) {
        let map = &self.shared_state.peer_id_map;
        if map.len() >= MAX_PEER_TO_NODE && !map.contains_key(node_id) {
            let stale = map
                .iter()
                .find(|e| !self.shared_state.peer_registry.contains_key(e.key()))
                .map(|e| e.key().clone());
            match stale {
                Some(stale) => {
                    map.remove(&stale);
                }
                None => return,
            }
        }
        map.insert(node_id.clone(), peer_bytes);
    }
}

impl NetworkManager {
    /// Stop talking to a computer running a release too far behind
    /// (`swarm_use::cut_off_for`): block it for `CUT_OFF_FOR` — its
    /// connections close and new ones in either direction are refused — and
    /// drop it from the DHT's table, so this node neither dials it nor names
    /// it to others. Gossip, parts and requests go with the connection. When
    /// the time is up it may connect again and is judged on what it says then
    /// (`cut_off_peers_too_far_behind`).
    pub(super) fn cut_off_peer(
        &mut self,
        peer_id: libp2p::PeerId,
        node_id: &NodeId,
        verdict: &crate::daemon::state::swarm_use::SwarmUse,
    ) {
        let crate::daemon::state::swarm_use::SwarmUse::TooFarBehind { running, newest } = verdict
        else {
            return;
        };
        // Anyone can mint keys that each claim an old release, so the blocks
        // are capped as `foreign_peers` is; past the cap a computer is only
        // disconnected.
        let cut_off_for = crate::daemon::state::swarm_use::CUT_OFF_FOR;
        let blocked = self.cut_off.len() < MAX_CUT_OFF || self.cut_off.contains_key(&peer_id);
        if blocked {
            self.swarm.behaviour_mut().blocked_peers.block_peer(peer_id);
            self.cut_off
                .insert(peer_id, std::time::Instant::now() + cut_off_for);
        }
        let _ = self.swarm.disconnect_peer_id(peer_id);
        self.swarm.behaviour_mut().kademlia.remove_peer(&peer_id);
        // What it said of itself while it was still connected — whether it
        // installs updates, and its system — so a computer that STAYS behind
        // can be told from one an update has not reached yet. `f56aa4ca` was
        // cut off 44 times overnight (2026-12-07) and the log said nothing
        // that could tell why. `None` when it was never connected here on a
        // build that says (`NodeCapability::updates_itself`, `os`).
        let (updates_itself, os) = self
            .shared_state
            .peer_registry
            .get(node_id)
            .and_then(|entry| {
                let cap = entry.capability.as_ref()?;
                Some((cap.updates_itself, cap.os.clone()))
            })
            .unwrap_or((None, None));
        // INFO for a block — at most once per peer per `CUT_OFF_FOR` — the one
        // line that says the rule acted. Past the cap a computer is only
        // disconnected and may come straight back, so that is DEBUG, or a
        // flood of old keys would fill the log.
        if blocked {
            tracing::info!(
                %peer_id,
                node = %node_id,
                running = %running,
                newest = %newest,
                updates_itself = ?updates_itself,
                os = os.as_deref().unwrap_or("unknown"),
                again_in_min = cut_off_for.as_secs() / 60,
                "Disconnected a computer two or more releases behind the newest — it may \
                 connect again after a while, and stays once it has updated"
            );
        } else {
            tracing::debug!(
                %peer_id,
                node = %node_id,
                running = %running,
                newest = %newest,
                "Disconnected a computer two or more releases behind the newest (too many \
                 blocked already to block it too)"
            );
        }
    }

    /// The liveness tick: let back the computers whose cut-off is over, then
    /// cut any connected computer whose own stated release is now too far
    /// behind — an older release states it in the capability it sends as it
    /// connects, and a release published since can put one behind.
    pub(super) fn cut_off_peers_too_far_behind(&mut self) {
        let now = std::time::Instant::now();
        let swarm = &mut self.swarm;
        self.cut_off.retain(|peer_id, until| {
            let keep = *until > now;
            if !keep {
                swarm.behaviour_mut().blocked_peers.unblock_peer(*peer_id);
            }
            keep
        });
        let connected: Vec<libp2p::PeerId> = self.swarm.connected_peers().cloned().collect();
        for peer_id in connected {
            let Some(node_id) = self.peer_to_node.get(&peer_id).map(|n| n.clone()) else {
                continue;
            };
            if let Some(verdict) = self.shared_state.cut_off_verdict(&node_id) {
                self.cut_off_peer(peer_id, &node_id, &verdict);
            }
        }
    }
}

/// Does this peer speak SwarmLLM at all?
///
/// The libp2p `identify` protocol (`/ipfs/id/1.0.0`) is spoken by EVERY libp2p
/// node on the internet — IPFS and every other rust-libp2p project included —
/// so completing it says nothing
/// whatever about whether the peer is one of ours. This is the check that
/// answers that question, and it uses the peer's own advertisement from the
/// same Identify message we are already processing: our identify
/// `protocol_version` (`/swarmllm/id/1.0.0`, unchanged since the first P2P
/// commit, so no released SwarmLLM node fails it) or any `/swarmllm/…` entry
/// in its supported-protocol list.
///
/// **Why it exists.** Without it, `handle_identify_received` registered any
/// libp2p peer we happened to dial as a SwarmLLM peer: minting a NodeId from
/// its Ed25519 key, establishing an encryption session, and counting it in
/// `connected_node_ids` — the number the dashboard shows. Measured on the live
/// swarm 2026-08-25/26: five foreign nodes on Linode (port 4001, relaying
/// through one another via `p2p-circuit`) appeared in every node's peer list
/// with no version, no shards and no latency, and the first real SwarmLLM
/// request to each answered
/// `OutboundFailure … The remote supports none of the requested protocols` —
/// the peer stating plainly that it does not speak our protocol. They arrive
/// via PEX, which dials an address without ever asking whose it is, so every
/// node that joins picks up the same cluster: a brand-new node with a fresh
/// identity and an empty data directory acquired all five within 90 seconds.
///
/// Takes `&str`s rather than an `identify::Info` so the rule is testable
/// without constructing a libp2p keypair.
pub(crate) fn peer_speaks_swarmllm<S: AsRef<str>>(
    protocol_version: &str,
    protocols: impl IntoIterator<Item = S>,
) -> bool {
    const NAMESPACE: &str = "/swarmllm/";
    protocol_version.starts_with(NAMESPACE)
        || protocols
            .into_iter()
            .any(|p| p.as_ref().starts_with(NAMESPACE))
}

impl NetworkManager {
    /// Handle Identify protocol — peer identified, establish encryption, register in peer_registry.
    ///
    /// Must remain `fn` (not `async fn`): this is called from inside the
    /// swarm event loop and any `.await` on a lock / I/O would stall the
    /// entire NetworkManager. All state access below uses `try_lock` /
    /// DashMap / atomics for exactly this reason.
    pub(super) fn handle_identify_received(
        &mut self,
        peer_id: libp2p::PeerId,
        info: libp2p::identify::Info,
        connection_id: libp2p::swarm::ConnectionId,
    ) {
        tracing::debug!(
            %peer_id,
            protocol_version = %info.protocol_version,
            listen_addrs = ?info.listen_addrs,
            "Identified peer"
        );
        // A foreign libp2p node is not a peer of ours. Gate BEFORE the
        // Kademlia insert below, so it never enters the routing table either:
        // this is the single point at which Identify turns a connection into a
        // SwarmLLM peer, which is why the check lives here rather than at the
        // several call sites that dial.
        if !peer_speaks_swarmllm(&info.protocol_version, &info.protocols) {
            let newly_seen = if self.foreign_peers.len() < MAX_FOREIGN_PEERS {
                self.foreign_peers.insert(peer_id)
            } else {
                false
            };
            if newly_seen {
                // INFO once per peer, not per Identify: Identify re-pushes
                // constantly and these nodes reconnect on their own.
                tracing::info!(
                    %peer_id,
                    protocol_version = %info.protocol_version,
                    agent = %info.agent_version,
                    "Ignoring a peer that does not speak SwarmLLM — it completed \
                     libp2p Identify, which every libp2p node does, but advertises \
                     no /swarmllm/ protocol"
                );
            }
            // Block, then drop. Dropping alone was not enough: the node kept
            // re-connecting to the same three foreign peers roughly every
            // 20 s-4 min — measured over two 7-minute runs with every one of
            // our own dial sites routed through `dial_checked`, which refused
            // none of them. So the dials originate inside libp2p, and the
            // swarm-level block list is the mechanism that stops them without
            // having to identify which behaviour is responsible.
            //
            // Holding the connection costs a slot and buys nothing either:
            // every SwarmLLM request to this peer can only fail protocol
            // negotiation.
            self.swarm.behaviour_mut().blocked_peers.block_peer(peer_id);
            let _ = self.swarm.disconnect_peer_id(peer_id);
            self.held_until_identified.forget(&peer_id);
            return;
        }
        // Add ONLY the connected address to Kademlia — not all listen_addrs.
        // Adding all addresses causes Kademlia to route DHT queries through
        // addresses we haven't connected on, triggering redundant dials that
        // create multiple connections per peer. request_response round-robins
        // across connections, and degraded connections silently drop messages.
        if let Some(connected_addr) = self.connection_addrs.get(&connection_id) {
            self.swarm
                .behaviour_mut()
                .kademlia
                .add_address(&peer_id, connected_addr.clone());
            tracing::debug!(
                %peer_id,
                addr = %connected_addr,
                "Added connected address to Kademlia (skipped {} other listen_addrs)",
                info.listen_addrs.len().saturating_sub(1)
            );
        } else {
            // No tracked connection address. This is the NORMAL case for an
            // INBOUND connection: we deliberately do not record the remote
            // address of a connection we didn't dial, because it is the peer's
            // ephemeral source port rather than anything it listens on
            // (see `handle_connection_established`).
            //
            // So fall back to what the peer ADVERTISES, filtered for addresses
            // worth dialling — `first()` alone could hand Kademlia the peer's
            // loopback or a private address from a network we aren't on, which
            // then fails every dial.
            let dialable = info.listen_addrs.iter().find(|a| {
                super::events::addr_is_remotely_reachable(a)
                    && !crate::network::relay::is_relay_circuit_addr(a)
            });
            match dialable {
                Some(addr) => {
                    self.swarm
                        .behaviour_mut()
                        .kademlia
                        .add_address(&peer_id, addr.clone());
                    tracing::debug!(
                        %peer_id,
                        addr = %addr,
                        "Inbound connection — used the peer's advertised address for Kademlia"
                    );
                }
                None => {
                    // Nothing dialable advertised: a fully NAT'd peer reachable
                    // only via a relay. Adding nothing is correct — a bogus entry
                    // would make every future dial to it fail with a refusal.
                    tracing::debug!(
                        %peer_id,
                        advertised = info.listen_addrs.len(),
                        "Inbound connection with no directly dialable advertised \
                         address — leaving Kademlia untouched (relay-only peer)"
                    );
                }
            }
        }
        // Verify announced key matches the authenticated PeerId from Noise handshake
        // to prevent NodeId spoofing via forged Identify messages.
        let announced_peer_id = info.public_key.to_peer_id();
        if announced_peer_id != peer_id {
            tracing::warn!(
                %peer_id,
                announced = %announced_peer_id,
                "Peer announced mismatched public key in Identify — ignoring"
            );
            self.held_until_identified.forget(&peer_id);
            return;
        }

        // Derive NodeId from the peer's Ed25519 public key (32 bytes)
        // per spec: NodeId(verifying_key.to_bytes())
        let node_id = if let Ok(ed_key) = info.public_key.clone().try_into_ed25519() {
            crate::types::NodeId(ed_key.to_bytes())
        } else {
            // Fallback for non-Ed25519 keys: hash the peer_id
            let hash = blake3::hash(&peer_id.to_bytes());
            crate::types::NodeId(*hash.as_bytes())
        };

        // A computer too far behind is cut off here, before it is registered
        // or caught up — on the release its Identify names (v0.3.271 on), or
        // for libp2p's own agent, which every older release sends, the newest
        // such a release can be (`swarm_use::release_in_agent`): waiting for an
        // older one's direct capability missed it twice (#415, gotcha #1079).
        // The liveness tick judges it again as releases are published
        // (`cut_off_peers_too_far_behind`).
        if let Some(running) =
            crate::daemon::state::swarm_use::release_in_agent(&info.agent_version)
        {
            if let Some(verdict) = self.shared_state.cut_off_for(&node_id, running) {
                self.cut_off_peer(peer_id, &node_id, &verdict);
                self.held_until_identified.forget(&peer_id);
                return;
            }
            self.shared_state.note_peers_own_version(&node_id, running);
            // And to the watch of newer releases: a computer every peer cuts
            // off hears none of their capability gossip, only each one's
            // Identify before it goes — the one place it can learn it is
            // behind when its own update check does not run
            // (`release_peers_run_unconfirmed`).
            self.shared_state
                .events
                .note_peer_version(&node_id, running);
        }

        // Establish encryption session from the peer's Ed25519 public key
        if let Ok(ed_key) = info.public_key.clone().try_into_ed25519() {
            if let Some(x25519_pub) =
                crate::crypto::session::ed25519_pubkey_to_x25519(&ed_key.to_bytes())
            {
                // Identify fires constantly, and this is a no-op whenever a
                // session already exists. Log only when something actually
                // changed: the previous pair of INFO lines announced an
                // establishment on every event, which reads as continuous key
                // churn and would send anyone reading these logs after a
                // decryption failure straight down the wrong path.
                let installed = self
                    .shared_state
                    .session_manager
                    .establish_session(&node_id, x25519_pub);
                if installed {
                    tracing::info!(
                        %peer_id,
                        node_id = %node_id,
                        session_type = "static",
                        session_count = self.shared_state.session_manager.session_count(),
                        "DIAG: encryption session established"
                    );
                } else {
                    tracing::trace!(
                        %peer_id,
                        node_id = %node_id,
                        "DIAG: session already present — Identify left it intact"
                    );
                }
            }
        }

        let now_ts = crate::types::unix_now_secs();
        // Preserve first_seen from existing entry or use current time
        let first_seen = self
            .shared_state
            .peer_registry
            .get(&node_id)
            .map(|p| p.first_seen)
            .unwrap_or(now_ts);
        // Preserve trust, capability, and verified count from existing entry
        let existing = self.shared_state.peer_registry.get(&node_id);
        let trust_score = existing.as_ref().map(|p| p.trust_score).unwrap_or(0.5);
        let capability = existing.as_ref().and_then(|p| p.capability.clone());
        let vtc = existing
            .as_ref()
            .map(|p| p.verified_transaction_count)
            .unwrap_or(0);
        let was_lan = existing.as_ref().map(|p| p.is_lan_peer).unwrap_or(false);
        // Measured state must survive an Identify too.
        //
        // This handler REPLACES the registry entry, and Identify fires
        // constantly — 172 times for a single peer in one log. Everything not
        // carried across is therefore erased every few seconds. `latency_ms`
        // was being reset to None and `active_request_count` to 0, so a
        // measurement taken from a health pong lived only until the next
        // Identify. Observed 2026-08-05: three of four peers had a live
        // latency 100s after startup and all four read `None` by 4.5 minutes.
        //
        // Neither is cosmetic. `inference.tp_max_latency_ms` admits peers to a
        // tensor-parallel group on the latency, and the scheduler's
        // load-awareness reads the request count — both were being handed a
        // freshly-blanked value.
        let prev_latency_ms = existing.as_ref().and_then(|p| p.latency_ms);
        let prev_active_requests = existing
            .as_ref()
            .map(|p| p.active_request_count)
            .unwrap_or(0);
        drop(existing);
        // A peer is on our LAN only if the ACTUAL connection to it runs over a
        // private/loopback/link-local address (or an earlier sighting already
        // said so — `was_lan`). We deliberately do NOT infer LAN from
        // the peer's advertised `listen_addrs`: a public node bound to 0.0.0.0
        // advertises `127.0.0.1` (and often a private cloud-interface IP) too,
        // which used to mislabel every remote peer — e.g. a public relay anchor
        // reached over its public IP — as "LAN".
        // ⚠ ONLY evidence WE observed. `info.observed_addr` is deliberately NOT
        // consulted: it is the PEER's claim about what address it sees us on,
        // i.e. attacker-controlled input, and `is_lan_peer` is a privacy
        // boundary — `pool::scope::allowed_node_set` admits every LAN peer when
        // `pool.private_mode_allow_lan` is on, which is the DEFAULT. Trusting
        // it let any peer place itself inside private mode by reporting that it
        // observed us at `192.168.x.x`, and prompts would then be routed to it.
        //
        // Found in the field 2026-09-19: a node on a public IP in another
        // country, 1220 ms away, reading `is_lan_peer: true`. libp2p makes the
        // same call for the same reason — go-libp2p#577 accepts an observed
        // address only when it corroborates something already advertised, and
        // only after repeated sightings. We need none of that here, because the
        // connection's own remote address is evidence we gather ourselves.
        let addr_is_lan = self
            .peer_remote_addrs
            .get(&peer_id)
            .map(|remote| multiaddr_is_local(&remote.addr))
            .unwrap_or(false);
        let is_lan = was_lan || addr_is_lan;
        let peer_info = PeerInfo {
            node_id: node_id.clone(),
            addresses: crate::network::helpers::addresses_worth_passing_on(
                &info.listen_addrs,
                crate::network::helpers::PEER_ADDRESSES_KEPT,
            ),
            capability,
            last_seen: chrono::Utc::now(),
            latency_ms: prev_latency_ms,
            trust_score,
            peer_id_bytes: Some(peer_id.to_bytes()),
            ack_srtt_ms: None,
            active_request_count: prev_active_requests,
            first_seen,
            verified_transaction_count: vtc,
            is_lan_peer: is_lan,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        };
        // A peer that names a direct internet address is one this node may look
        // up in the DHT once lost (#465) — remembered apart from this entry,
        // which a later Identify can replace with a poorer list.
        if super::lost_peers::worth_looking_up(&peer_info.addresses) {
            self.lost_peers
                .note_dialable(peer_id, std::time::Instant::now());
        }
        // Insert peer_registry BEFORE peer_to_node to prevent TOCTOU race
        // where dispatch can resolve NodeId from peer_to_node but peer_registry
        // check fails because insert hasn't happened yet.
        self.shared_state
            .peer_registry
            .insert(node_id.clone(), peer_info);
        // If identify just newly marked this peer as LAN, say so. This covers peers reached over a genuinely
        // private address where mDNS never fired.
        //
        // The comment here used to say "based on its advertised addresses" and
        // the log line said "from listen_addrs" — both were wrong, and wrong in
        // the reassuring direction: they described a rule the code had already
        // been written to avoid, which is exactly what stopped anyone noticing
        // that the real input included the peer's own claim about us.
        if !was_lan && addr_is_lan {
            self.shared_state
                .note_lan_peer_found(&node_id, "the connection's own remote address");
        }
        // Restore persisted trust score from DB (survives restarts)
        let persisted_trust = self.shared_state.credits.trust_manager.get_trust(&node_id);
        if (persisted_trust - 0.5_f32).abs() > f32::EPSILON {
            if let Some(mut peer) = self.shared_state.peer_registry.get_mut(&node_id) {
                peer.trust_score = persisted_trust;
            }
        }
        self.shared_state
            .signal_dashboard(crate::daemon::state::DashboardSignal::PeersChanged);

        // S3: Cap peer_registry to prevent unbounded growth at 10K+ nodes.
        if self.shared_state.peer_registry.len() > MAX_PEER_REGISTRY {
            self.evict_one_registered_peer(&node_id);
        }

        // NET-C4: Populate reverse PeerId → NodeId lookup (capped)
        let mapped = map_within_cap(
            &self.peer_to_node,
            peer_id,
            &node_id,
            MAX_PEER_TO_NODE,
            |p| self.swarm.is_connected(p),
        );
        if !mapped {
            // Its close is never mapped back to it, so nothing would forget it:
            // not its version, and not its place in the connected set below.
            self.shared_state.forget_peers_own_version(&node_id);
            tracing::warn!(
                %peer_id,
                node = %node_id,
                mapped = self.peer_to_node.len(),
                "A computer connected while every slot of the peer map holds a connected peer — not counted as connected"
            );
        }
        // Ground-truth connection set — consumed by HealthMonitor to skip eviction.
        // Populated here (not at ConnectionEstablished) because we only learn
        // the NodeId after Identify. Identify also re-pushes periodically;
        // DashSet insert is idempotent so repeat inserts are harmless.
        // Log only a real transition. Identify re-pushes periodically and the
        // insert is idempotent, so logging every call would be pure noise —
        // but logging none of them is why an operator reported the peer count
        // "flapping with no log" (2026-08-10): the number they watch is the
        // size of THIS set, it falls inside the logged disconnect path, and it
        // rose here in silence.
        // The network it connects from, beside the set (#339): its newest
        // connection's, re-read on every Identify.
        // Only a MAPPED peer is counted (#362): its close finds its node id
        // through `peer_to_node`, and an unmapped one would stay "connected"
        // after it left.
        if let Some(remote) = self.peer_remote_addrs.get(&peer_id).filter(|_| mapped) {
            self.shared_state
                .connected_networks
                .insert(node_id.clone(), remote.group);
        }
        if mapped && self.shared_state.connected_node_ids.insert(node_id.clone()) {
            tracing::info!(
                %peer_id,
                node = %node_id,
                peers = self.shared_state.connected_node_ids.len(),
                "Peer connected"
            );
            // Here again: a pool device's earlier departure no longer holds.
            crate::pool::types::note_connection_back(&self.shared_state, &node_id);

            // The activity event belongs to the same TRANSITION as the line
            // above, and used to sit 90 lines earlier where it fired on every
            // Identify. Identify re-pushes constantly — the foreign-peer branch
            // at the top of this function says so in as many words, and gates
            // its own INFO on a set insert for exactly that reason — so a
            // connected peer re-announced itself into the user's activity list
            // indefinitely, three consecutive identical entries for one
            // computer being an ordinary sight. Both logs next to it were
            // gated; the one surface a person actually reads was not.
            let label = crate::identity::nickname::short_display_name(
                &node_id,
                &self.shared_state.nickname_registry,
            );
            let gpu_name = self.shared_state.peer_registry.get(&node_id).and_then(|p| {
                p.capability
                    .as_ref()
                    .and_then(|c| c.gpu.as_ref().map(|g| g.name.clone()))
            });
            let detail = if is_lan { "LAN" } else { "WAN" };
            self.shared_state.emit_activity(
                crate::daemon::state::ActivityEvent::new(
                    "network",
                    "peer_connected",
                    format!(
                        "Computer connected: {}{}",
                        label,
                        gpu_name
                            .as_ref()
                            .map(|g| format!(" ({})", g))
                            .unwrap_or_default()
                    ),
                )
                .with_node(format!("{}", node_id))
                .with_detail_str(detail.to_string()),
            );

            // Tell the newcomer what this node can do NOW, point to point. It
            // otherwise learns it from our next capability broadcast, up to a
            // health tick (30 s) away — and a coordinator that knows nothing
            // about a peer prices it unbounded on every routing rung. Seen live
            // (#120): a plan made 0.7 s after a connection handed a whole 14B
            // to a peer that had published nothing yet; it refused for memory.
            // Gossip says what CHANGED, to everyone; what one peer lacks goes to
            // that peer (#673), as the manifest catch-up already does — an
            // existing variant over the existing direct path, so no feature bit.
            if let Some(cap) = self.shared_state.local_capability.load_full() {
                self.handle_send_rr_message(
                    peer_id.to_bytes(),
                    crate::types::SwarmMessage::NodeCapabilityUpdate((*cap).clone()),
                    "CapabilityCatchUp",
                    None,
                );
            }
            // And which parts of which models this node holds, the same way.
            // Gossip sends them on a change and in full again at a wait that
            // starts near 5 minutes and doubles while nothing changes
            // (`health::monitor::QuietRepeat`), and a planner only routes to a
            // connected peer it has a holder record for — so a node that had
            // just started, or a peer that had just come back, could not be
            // given a split until then. Seen live 2026-10-27: a 70B refused 4
            // minutes after a restart and again 6 s after its far holder
            // reconnected, each time with the request's own DHT query still
            // answering (FUTURE_WORK #359). The same existing variant over the
            // same direct path as the capability above, which an older peer's
            // dispatcher takes exactly as a gossiped one (authenticated
            // sender, same checks), so no feature bit. Nothing new is told:
            // every part held is already a DHT provider record anyone can read.
            if holdings_catch_up_enabled() {
                if let Some(announce) = self.shared_state.models.own_shard_announce.load_full() {
                    self.handle_send_rr_message(
                        peer_id.to_bytes(),
                        crate::types::SwarmMessage::ShardAnnounce((*announce).clone()),
                        "ShardAnnounceCatchUp",
                        None,
                    );
                }
            }
            // And the name this computer's owner gave it, while it is shown
            // (#417): a rename is gossiped once, so a computer that connected
            // after it showed only our node id, for good. The existing variant
            // over the same direct path, taken by an older peer's dispatcher
            // as a gossiped one. Like the two above, it reaches every peer that
            // passes Identify, outside `gossip_network_id`'s topics too — which
            // isolate nothing (CLAUDE.md); gate the three together if that
            // ever changes.
            if let Some(record) =
                crate::identity::nickname::own_record_for_a_newcomer(&self.shared_state)
            {
                self.handle_send_rr_message(
                    peer_id.to_bytes(),
                    crate::types::SwarmMessage::NicknameGossip(crate::types::NicknameGossip {
                        record,
                    }),
                    "NicknameCatchUp",
                    None,
                );
            }
        }
        // What the peer sent before this Identify was handled — its own
        // catch-up, above all — goes on now that it is mapped, registered and
        // connected, which is what each handler assumes (`before_identify`).
        // Unmapped (the reverse map is full), it has no sender to go with.
        if self.peer_to_node.contains_key(&peer_id) {
            self.release_held_until_identified(&peer_id, &node_id);
        } else {
            self.held_until_identified.forget(&peer_id);
        }
        // R110: refresh swarm-capacity snapshot so the dashboard banner
        // reflects the new contributor without waiting for the next ~1.5s
        // stats-cache tick.
        crate::daemon::state::refresh_swarm_capacity(&self.shared_state);
        // Persistent NodeId → PeerId mapping (survives disconnects, same cap)
        self.remember_peer_id(&node_id, peer_id.to_bytes());

        // Layer 6: Track subnet for anti-gaming — extract IPv4 from listen addrs.
        // Skip non-public IPs (loopback, RFC 1918, link-local, CGN/Tailscale,
        // unspecified) so subnet clustering can't false-positive on internal
        // addresses. Uses the shared helper rather than re-implementing the
        // RFC checks inline (the inline version was missing 169.254.x.x and
        // the CGN range, leaking those into the anti-gaming tracker).
        for addr in &info.listen_addrs {
            if let Some(ip_bytes) = extract_ipv4_bytes(addr) {
                if is_non_public_ipv4_bytes(&ip_bytes) {
                    continue;
                }
                // Use try_lock() to avoid blocking the event loop.
                // If contended, skip — next Identify event will catch it.
                if let Ok(mut anti_gaming) = self.shared_state.credits.anti_gaming.try_lock() {
                    anti_gaming.register_subnet(&node_id, ip_bytes);
                }
                break; // One IP per peer is enough
            }
        }
    }
}

/// Does this connection's address show that it runs over a local network: is it
/// ONE hop, and that hop a private / loopback / link-local address? Applied by
/// the identify handler to the ACTUAL connection address only — never to the
/// peer's observed view of us (its claim) nor its advertised listen_addrs (those
/// include 127.0.0.1 for any 0.0.0.0-bound node, which would mislabel remote
/// peers as LAN).
///
/// ⚠ **One hop, because the text of an address this node DIALLED is the peer's
/// own.** An address with more than one proves nothing by any of them, and a
/// private one anywhere in it used to be enough (security review, 2026-12-26):
/// - `/ip4/192.168.1.9/tcp/8810/p2p/<relay>/p2p-circuit/p2p/<peer>`: libp2p's
///   relay client never dials the relay's address where it is connected to the
///   relay already, so the made-up one is never tried;
/// - `/ip4/192.168.1.9/ip4/<public>/tcp/8810`: the TCP transport reads an
///   address from its END and ignores what stands before (`libp2p-tcp`,
///   `multiaddr_to_socketaddr`).
///
/// Either put a stranger inside private mode, which admits every LAN peer.
fn multiaddr_is_local(a: &libp2p::Multiaddr) -> bool {
    use libp2p::multiaddr::Protocol;
    let mut hops = a.iter().filter(|proto| {
        !matches!(
            proto,
            Protocol::Tcp(_)
                | Protocol::Udp(_)
                | Protocol::Quic
                | Protocol::QuicV1
                | Protocol::P2p(_)
        )
    });
    let local = match hops.next() {
        Some(Protocol::Ip4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        Some(Protocol::Ip6(ip)) => ip.is_loopback() || (ip.segments()[0] & 0xfe00) == 0xfc00,
        _ => false,
    };
    local && hops.next().is_none()
}

/// `SWARMLLM_HOLDINGS_CATCH_UP=0` sends a newly connected peer no parts list,
/// leaving it to gossip and the DHT — the behaviour before 2026-10-27, for A/B
/// inside one binary.
fn holdings_catch_up_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_HOLDINGS_CATCH_UP").ok().as_deref(),
            Some("0")
        )
    })
}

/// Map `peer_id` to `node_id` in the network manager's `peer_to_node`, within
/// `cap` ([`MAX_PEER_TO_NODE`]); whether `peer_id` is mapped afterwards.
///
/// At the cap, a mapping for a peer this node no longer holds a connection to
/// makes room. Those are what fill the map: a close during an active pipeline
/// keeps its mapping (`connections.rs`), and nothing else removes one but an
/// eviction. With none, the peer is left unmapped — and the caller must then
/// not count it as connected, because its close is found only through this
/// map (#362: such a peer stayed in `connected_node_ids` after it left). The
/// persistent map makes room the same way (`remember_peer_id`); so do
/// libp2p's peer stores, which drop a peer with no live connection first.
fn map_within_cap(
    map: &dashmap::DashMap<libp2p::PeerId, NodeId>,
    peer_id: libp2p::PeerId,
    node_id: &NodeId,
    cap: usize,
    still_connected: impl Fn(&libp2p::PeerId) -> bool,
) -> bool {
    if map.len() >= cap && !map.contains_key(&peer_id) {
        // The guard ends with this statement, before the removal below.
        let gone = map
            .iter()
            .find(|e| !still_connected(e.key()))
            .map(|e| *e.key());
        match gone {
            Some(gone) => {
                map.remove(&gone);
            }
            None => return false,
        }
    }
    map.insert(peer_id, node_id.clone());
    true
}

#[cfg(test)]
mod peer_map_tests {
    use super::map_within_cap;
    use crate::types::NodeId;

    fn node(i: u8) -> NodeId {
        NodeId([i; 32])
    }

    /// #362: a full map makes room with a peer that has gone, so the newcomer
    /// is mapped and its close will find it.
    #[test]
    fn a_full_peer_map_makes_room_with_a_peer_that_has_gone() {
        let map = dashmap::DashMap::new();
        let (gone, here) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        map.insert(gone, node(1));
        map.insert(here, node(2));
        let newcomer = libp2p::PeerId::random();
        assert!(map_within_cap(&map, newcomer, &node(3), 2, |p| *p == here));
        assert_eq!(map.len(), 2);
        assert!(map.contains_key(&newcomer) && map.contains_key(&here));
        assert!(!map.contains_key(&gone));
    }

    /// With every mapped peer still connected, the newcomer is NOT mapped, and
    /// the answer says so — the caller then leaves it out of the connected set.
    #[test]
    fn a_full_peer_map_of_connected_peers_maps_no_newcomer() {
        let map = dashmap::DashMap::new();
        map.insert(libp2p::PeerId::random(), node(1));
        map.insert(libp2p::PeerId::random(), node(2));
        let newcomer = libp2p::PeerId::random();
        assert!(!map_within_cap(&map, newcomer, &node(3), 2, |_| true));
        assert_eq!(map.len(), 2);
        assert!(!map.contains_key(&newcomer));
    }

    /// A peer already mapped is re-mapped at the cap, never refused: Identify
    /// re-pushes every few minutes.
    #[test]
    fn a_peer_already_mapped_is_mapped_again_at_the_cap() {
        let map = dashmap::DashMap::new();
        let known = libp2p::PeerId::random();
        map.insert(known, node(1));
        map.insert(libp2p::PeerId::random(), node(2));
        assert!(map_within_cap(&map, known, &node(1), 2, |_| true));
        assert_eq!(map.len(), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::multiaddr_is_local;

    fn a(s: &str) -> libp2p::Multiaddr {
        s.parse().unwrap()
    }

    #[test]
    fn public_addr_is_not_local() {
        // The bug this fixes: a public relay anchor reached over its public IP
        // must NOT be classified as LAN.
        assert!(!multiaddr_is_local(&a("/ip4/212.132.104.177/tcp/8810")));
        assert!(!multiaddr_is_local(&a("/ip4/8.8.8.8/udp/8800/quic-v1")));
        assert!(!multiaddr_is_local(&a("/ip6/2001:db8::1/tcp/8810")));
    }

    #[test]
    fn private_and_loopback_are_local() {
        assert!(multiaddr_is_local(&a("/ip4/192.168.1.5/tcp/8810")));
        assert!(multiaddr_is_local(&a("/ip4/10.0.0.7/tcp/8810")));
        assert!(multiaddr_is_local(&a("/ip4/127.0.0.1/tcp/8810")));
        assert!(multiaddr_is_local(&a("/ip6/::1/tcp/8810")));
        assert!(multiaddr_is_local(&a("/ip6/fc00::1/tcp/8810")));
        assert!(multiaddr_is_local(&a("/ip4/192.168.1.5/udp/8800/quic-v1")));
        let peer = libp2p::PeerId::random();
        assert!(multiaddr_is_local(&a(&format!(
            "/ip4/192.168.1.5/tcp/8810/p2p/{peer}"
        ))));
    }

    /// A peer writes the addresses this node dials it at, so a private hop
    /// beside another one says nothing: the transport takes the last address,
    /// and a circuit's relay is not dialled where it is connected already.
    /// Either was enough to be taken for a computer at home (2026-12-26).
    #[test]
    fn a_private_hop_beside_another_is_not_a_local_connection() {
        let (relay, peer) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        for made_up in [
            format!("/ip4/192.168.1.9/tcp/8810/p2p/{relay}/p2p-circuit/p2p/{peer}"),
            format!("/ip4/192.168.1.9/udp/8800/quic-v1/p2p/{relay}/p2p-circuit/p2p/{peer}"),
            "/ip4/192.168.1.9/ip4/212.132.104.177/tcp/8810".to_string(),
            "/ip4/212.132.104.177/ip4/192.168.1.9/tcp/8810".to_string(),
            "/ip4/192.168.1.9/ip4/192.168.1.8/tcp/8810".to_string(),
            "/dns4/example.com/ip4/192.168.1.9/tcp/8810".to_string(),
            format!("/p2p/{peer}"),
        ] {
            assert!(!multiaddr_is_local(&a(&made_up)), "{made_up}");
        }
    }
}

#[cfg(test)]
mod foreign_peer_tests {
    use super::peer_speaks_swarmllm;

    /// The value `behaviour.rs` has passed to `identify::Config::new` since the
    /// first P2P commit. If this ever changes, every node on the old string is
    /// dropped by the gate — which is why the test names it explicitly rather
    /// than importing it.
    const OUR_IDENTIFY_VERSION: &str = "/swarmllm/id/1.0.0";

    #[test]
    fn our_own_identify_version_is_accepted() {
        // No protocols advertised at all: protocol_version alone must carry it,
        // because that is the field every released SwarmLLM node sets.
        assert!(peer_speaks_swarmllm(
            OUR_IDENTIFY_VERSION,
            Vec::<&str>::new()
        ));
    }

    #[test]
    fn a_peer_is_accepted_on_its_protocol_list_alone() {
        // Belt and braces for a future build that changes protocol_version:
        // advertising the request_response protocol is equally conclusive.
        assert!(peer_speaks_swarmllm(
            "ipfs/0.1.0",
            ["/swarmllm/1.0.0", "/ipfs/ping/1.0.0"]
        ));
        assert!(peer_speaks_swarmllm("", ["/swarmllm/kad/1.0.0"]));
        assert!(peer_speaks_swarmllm("", ["/swarmllm/pipeline/1.0.0"]));
    }

    /// The exact shape observed on the live swarm on 2026-08-25/26: a foreign
    /// node that completes libp2p Identify — which every libp2p node does — and
    /// speaks none of our protocols. Before the gate, this was registered as a
    /// SwarmLLM peer and shown in the dashboard with no version or shards.
    ///
    /// The real ones identified as `openhydra/0.1.0` on `rust-libp2p/0.45.0`,
    /// which is only knowable because the rejection log line reports
    /// `agent_version`. Their port (4001) is the libp2p convention and says
    /// nothing about who they are — inferring IPFS from it was wrong. The test
    /// keeps an IPFS-shaped protocol list anyway: the rule must reject any
    /// foreign namespace, not one particular project.
    #[test]
    fn a_foreign_libp2p_node_is_rejected() {
        assert!(!peer_speaks_swarmllm(
            "ipfs/0.1.0",
            [
                "/ipfs/id/1.0.0",
                "/ipfs/kad/1.0.0",
                "/ipfs/ping/1.0.0",
                "/libp2p/circuit/relay/0.2.0/hop",
                "/x/",
            ]
        ));
    }

    #[test]
    fn a_bare_libp2p_node_advertising_nothing_is_rejected() {
        assert!(!peer_speaks_swarmllm("", Vec::<&str>::new()));
    }

    /// The namespace must be matched as a PREFIX, not as a substring, or a
    /// foreign peer could claim membership by naming us anywhere in a string
    /// it fully controls.
    #[test]
    fn the_namespace_is_not_matched_as_a_substring() {
        assert!(!peer_speaks_swarmllm(
            "ipfs/0.1.0",
            ["/evil/swarmllm/1.0.0", "/notswarmllm/1.0.0"]
        ));
        assert!(!peer_speaks_swarmllm(
            "totally/swarmllm/id/1.0.0",
            Vec::<&str>::new()
        ));
    }
}

#[cfg(test)]
mod cut_off_tests {
    use super::*;
    use libp2p::swarm::ConnectionId;
    use std::sync::Arc;
    use tokio::sync::{mpsc, watch};

    fn manager() -> NetworkManager {
        manager_and_dispatch().0
    }

    /// The manager and the dispatcher's end of what it dispatches.
    fn manager_and_dispatch() -> (
        NetworkManager,
        mpsc::Receiver<crate::types::AuthenticatedMessage>,
    ) {
        let dir = tempfile::tempdir().unwrap().keep();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let config = crate::config::Config::default();
        let (state, _, _) = crate::daemon::SharedState::new(
            config.clone(),
            crate::identity::Identity::generate(),
            db,
            Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        crate::daemon::state::swarm_use::list_every_release_up_to_this_one(&state);
        let (command_tx, command_rx) = mpsc::channel(8);
        let (out_tx, dispatched) = mpsc::channel(64);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let (_dht_tx, dht_rx) = mpsc::channel(8);
        let manager = NetworkManager::new(
            state.clone(),
            &state.identity,
            &config,
            command_rx,
            command_tx,
            out_tx,
            shutdown_rx,
            None,
            dht_rx,
        )
        .unwrap();
        (manager, dispatched)
    }

    /// The capabilities the dispatcher was handed, with their senders.
    fn capabilities_dispatched(
        dispatched: &mut mpsc::Receiver<crate::types::AuthenticatedMessage>,
    ) -> Vec<(
        Option<NodeId>,
        crate::types::NodeCapability,
        crate::types::MessageTransport,
    )> {
        let mut out = Vec::new();
        while let Ok(msg) = dispatched.try_recv() {
            if let crate::types::SwarmMessage::NodeCapabilityUpdate(cap) = msg.message {
                out.push((msg.sender, cap, msg.transport));
            }
        }
        out
    }

    /// **A capability that lands before its sender's Identify is handed on
    /// AFTER it, with its sender** — so a computer before v0.3.271, whose
    /// Identify names no release, is judged on the release its capability
    /// names. On 2026-11-06 a v0.3.268 computer stayed connected to the live
    /// node after a restart: its catch-up came first, had no sender, and was
    /// dropped (`before_identify`).
    #[tokio::test]
    async fn a_capability_that_arrives_before_identify_is_handed_on_after_it() {
        let (mut manager, mut dispatched) = manager_and_dispatch();
        let key = libp2p::identity::Keypair::generate_ed25519();
        let peer = key.public().to_peer_id();
        let node = node_of(&key);
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.node_id = node.clone();
        cap.version = own_patch(-2);
        manager
            .dispatch_authenticated(
                Some(&peer),
                crate::types::SwarmMessage::NodeCapabilityUpdate(cap),
            )
            .unwrap();
        assert!(
            capabilities_dispatched(&mut dispatched).is_empty(),
            "held until its Identify"
        );
        // An agent naming no release, so its capability is its only word on
        // one (libp2p's own agent is judged at Identify since gotcha #1079).
        manager.handle_identify_received(
            peer,
            identify_from(&key, "another-agent/1.0".into()),
            ConnectionId::new_unchecked(1),
        );
        let handed_on = capabilities_dispatched(&mut dispatched);
        assert_eq!(handed_on.len(), 1, "handed on once Identify was handled");
        let (sender, cap, transport) = &handed_on[0];
        assert_eq!(sender.as_ref(), Some(&node), "with its sender");
        assert!(manager.shared_state.connected_node_ids.contains(&node));
        // What the dispatcher's arm does with it, then the tick's verdict.
        manager
            .shared_state
            .note_capability_heard(&node, &cap.version, *transport);
        assert!(
            manager.shared_state.cut_off_verdict(&node).is_some(),
            "judged on the release it named"
        );
    }

    /// **A computer refused at Identify has nothing it sent handed on** —
    /// one cut off there for the release its Identify names.
    #[tokio::test]
    async fn what_a_computer_cut_off_at_identify_sent_first_is_dropped() {
        let (mut manager, mut dispatched) = manager_and_dispatch();
        let key = libp2p::identity::Keypair::generate_ed25519();
        let peer = key.public().to_peer_id();
        let mut cap = crate::health::monitor::tests::capability_for_test();
        cap.node_id = node_of(&key);
        cap.version = own_patch(-2);
        manager
            .dispatch_authenticated(
                Some(&peer),
                crate::types::SwarmMessage::NodeCapabilityUpdate(cap),
            )
            .unwrap();
        manager.handle_identify_received(
            peer,
            identify_from(&key, format!("swarmllm/{}", own_patch(-2))),
            ConnectionId::new_unchecked(1),
        );
        assert!(manager.cut_off.contains_key(&peer), "cut off at Identify");
        assert!(capabilities_dispatched(&mut dispatched).is_empty());
        assert!(manager.held_until_identified.release(&peer).is_empty());
    }

    /// This build's version with its patch number moved by `delta`.
    fn own_patch(delta: i64) -> String {
        let core = env!("CARGO_PKG_VERSION").split('-').next().unwrap();
        let mut parts = core.split('.').map(|p| p.parse::<i64>().unwrap());
        let (major, minor, patch) = (
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
        );
        format!("{major}.{minor}.{}-alpha", patch + delta)
    }

    fn identify_from(key: &libp2p::identity::Keypair, agent: String) -> libp2p::identify::Info {
        libp2p::identify::Info {
            public_key: key.public(),
            protocol_version: "/swarmllm/id/1.0.0".into(),
            agent_version: agent,
            listen_addrs: vec![],
            protocols: vec![],
            observed_addr: "/ip4/127.0.0.1/tcp/1".parse().unwrap(),
            signed_peer_record: None,
        }
    }

    fn node_of(key: &libp2p::identity::Keypair) -> NodeId {
        NodeId(key.public().try_into_ed25519().unwrap().to_bytes())
    }

    /// **A computer whose Identify names a release two behind is cut off
    /// there**: blocked, never registered, never dialled — and let back when
    /// its time is up, to be judged on what it says then. One on this release
    /// is registered as before, its release noted.
    #[tokio::test]
    async fn a_computer_two_releases_behind_is_cut_off_at_identify() {
        let mut manager = manager();
        let old = libp2p::identity::Keypair::generate_ed25519();
        let old_peer = old.public().to_peer_id();
        manager.handle_identify_received(
            old_peer,
            identify_from(&old, format!("swarmllm/{}", own_patch(-2))),
            ConnectionId::new_unchecked(1),
        );
        assert!(manager.cut_off.contains_key(&old_peer));
        assert!(manager
            .swarm
            .behaviour()
            .blocked_peers
            .blocked_peers()
            .contains(&old_peer));
        assert!(!manager
            .shared_state
            .peer_registry
            .contains_key(&node_of(&old)));
        assert!(manager.shared_state.peers_own_versions.is_empty());

        // Its time is up: let back, to be judged again.
        *manager.cut_off.get_mut(&old_peer).unwrap() = std::time::Instant::now();
        manager.cut_off_peers_too_far_behind();
        assert!(manager.cut_off.is_empty());
        assert!(!manager
            .swarm
            .behaviour()
            .blocked_peers
            .blocked_peers()
            .contains(&old_peer));

        // An older release names none: libp2p's own agent, sent by every
        // release before v0.3.271, is cut off here too, as v0.3.270 at most —
        // waiting for its direct capability left one connected 7.5 h, 12
        // releases behind (gotcha #1079). This build is v0.3.272 or newer.
        let older = libp2p::identity::Keypair::generate_ed25519();
        let older_peer = older.public().to_peer_id();
        manager.handle_identify_received(
            older_peer,
            identify_from(&older, "rust-libp2p/0.47.0".into()),
            ConnectionId::new_unchecked(4),
        );
        assert!(manager.cut_off.contains_key(&older_peer));
        assert!(!manager
            .shared_state
            .peer_registry
            .contains_key(&node_of(&older)));

        // THE CONTROL: one release behind, and an Identify from another agent
        // that names no release, are registered as before.
        for (n, agent) in [
            (2, format!("swarmllm/{}", own_patch(-1))),
            (3, "another-agent/1.0".to_string()),
        ] {
            let key = libp2p::identity::Keypair::generate_ed25519();
            let peer = key.public().to_peer_id();
            manager.handle_identify_received(
                peer,
                identify_from(&key, agent),
                ConnectionId::new_unchecked(n),
            );
            assert!(!manager.cut_off.contains_key(&peer));
            assert!(manager
                .shared_state
                .peer_registry
                .contains_key(&node_of(&key)));
        }
        assert_eq!(
            manager.shared_state.peers_own_versions.len(),
            1,
            "only the Identify that named a release noted one"
        );
    }

    /// **The liveness tick cuts a connected computer on the release it
    /// stated itself** — one whose Identify named no release states it in the
    /// capability it sends as it connects, after Identify.
    #[tokio::test]
    async fn the_liveness_tick_cuts_a_computer_whose_own_capability_names_an_old_release() {
        let mut manager = manager();
        let key = libp2p::identity::Keypair::generate_ed25519();
        let peer = key.public().to_peer_id();
        let node = node_of(&key);
        manager.handle_identify_received(
            peer,
            identify_from(&key, "another-agent/1.0".into()),
            ConnectionId::new_unchecked(1),
        );
        assert!(manager.peer_to_node.contains_key(&peer));
        manager
            .shared_state
            .note_peers_own_version(&node, &own_patch(-2));
        // No real connection in a unit test: cut it as the tick would, on
        // the tick's own verdict.
        let verdict = manager
            .shared_state
            .cut_off_verdict(&node)
            .expect("two behind");
        manager.cut_off_peer(peer, &node, &verdict);
        assert!(manager.cut_off.contains_key(&peer));
        manager.try_enqueue_redial(peer, vec![], 0);
        assert!(
            !manager.pending_redial.iter().any(|(p, _, _)| *p == peer),
            "never re-dialled while cut off"
        );
    }

    /// **The blocks are capped**: keys are free, and each that claims an old
    /// release would otherwise hold a block for 10 minutes. Past the cap a
    /// computer is disconnected, not blocked.
    #[tokio::test]
    async fn computers_cut_off_are_blocked_only_up_to_a_cap() {
        let mut manager = manager();
        let until = std::time::Instant::now() + crate::daemon::state::swarm_use::CUT_OFF_FOR;
        for _ in 0..MAX_CUT_OFF {
            manager.cut_off.insert(libp2p::PeerId::random(), until);
        }
        let key = libp2p::identity::Keypair::generate_ed25519();
        let peer = key.public().to_peer_id();
        manager.handle_identify_received(
            peer,
            identify_from(&key, format!("swarmllm/{}", own_patch(-2))),
            ConnectionId::new_unchecked(1),
        );
        assert_eq!(manager.cut_off.len(), MAX_CUT_OFF);
        assert!(!manager
            .swarm
            .behaviour()
            .blocked_peers
            .blocked_peers()
            .contains(&peer));
        assert!(
            !manager
                .shared_state
                .peer_registry
                .contains_key(&node_of(&key)),
            "still cut: never registered"
        );
    }
}
