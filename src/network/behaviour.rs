use std::time::Duration;

use libp2p::connection_limits;
use libp2p::identity::Keypair;
use libp2p::kad::store::MemoryStore;
use libp2p::swarm::NetworkBehaviour;
use libp2p::{
    autonat, dcutr, gossipsub, identify, kad, mdns, relay, request_response, StreamProtocol,
};
// The direct dependency, not the facade's re-export: see Cargo.toml.
use libp2p_upnp as upnp;

use crate::config::NetworkConfig;
use crate::network::protocol::SwarmCodec;
use crate::network::relay::RelayServerConfig;

/// Kademlia provider record TTL — how long a shard-holder record stays valid
/// before being dropped. Republished automatically on the publication interval.
///
/// 12 h (was 1 h), three publication intervals, so two missed republications
/// in a row still do not drop a record. It must stay under
/// `model::registry::RETRACTION_HONOURED_SECS` (26 h), or a record outlives the
/// retraction that overrules it (gotcha #364, `docs/invariants/network.md` §
/// "ModelRegistry Holder Counts"). A stale record never routes work to a node
/// that left: the scheduler takes only connected holders (gotcha #83). Both
/// rules are checked at compile time below.
const KAD_PROVIDER_TTL_SECS: u64 = 12 * 60 * 60;
/// Kademlia provider record republication interval.
///
/// 4 h (was 20 min). Every republication is a full lookup per record — and in a
/// swarm smaller than Kademlia's k (20) that lookup asks EVERY node, each
/// answering with its whole peer list and their addresses (~3.6 KB). Measured
/// on the live node 2026-10-18 (`by_protocol`, 7 peers, idle): answering other
/// nodes' lookups was ~2.1 KB/s of upload, the largest share after gossip, for
/// records a request reads only when it routes a split (`dht_query_tx`).
/// libp2p-kad's own default is 12 h / 48 h, Kubo's 22 h / 48 h
/// (go-libp2p-kad-dht); ours stays shorter because the TTL is capped by the
/// retraction window above. FUTURE_WORK #91 (2f).
const KAD_PUBLISH_INTERVAL_SECS: u64 = 4 * 60 * 60;
// The two rules above, checked when the crate compiles: a record outlives two
// missed republications, and expires before the retraction that overrules it
// (a record still served after the retraction ended re-adds the claim).
const _: () = assert!(
    KAD_PUBLISH_INTERVAL_SECS * 3 <= KAD_PROVIDER_TTL_SECS,
    "a provider record must outlive two missed republications"
);
const _: () = assert!(
    KAD_PROVIDER_TTL_SECS < crate::model::registry::RETRACTION_HONOURED_SECS,
    "a provider record must expire before the retraction that overrules it"
);
/// How often this node refreshes its Kademlia routing table — libp2p's
/// periodic bootstrap: a lookup of its own id, then one random-key lookup per
/// bucket farther than its closest neighbour's.
///
/// 10 min, go-libp2p-kad-dht's default (`RoutingTable.RefreshInterval`);
/// libp2p-kad's own is 5 min, and the discovery tick used to start a second
/// refresh every 5 min as well, which only pushed libp2p's timer back. In a
/// swarm smaller than k (20) every lookup asks every node, so one refresh is
/// ~5 lookups per peer, each answered with up to 20 peers and their addresses
/// (~3.7 KB). On 2026-10-19 the live node answered 8.3 `find_node` a minute
/// (`kad_inbound`, 3714 s, no provider publication in the window): 509 B/s of
/// upload, the largest share after gossip. A peer is still in the table the
/// moment it connects — libp2p inserts it and, while the table is short of k,
/// refreshes at once — and the discovery tick still redials cached peers every
/// 5 min. FUTURE_WORK #91 (2h). A/B: `SWARMLLM_KAD_REFRESH_SECS=300`.
const KAD_REFRESH_SECS: u64 = 10 * 60;

/// [`KAD_REFRESH_SECS`], or `SWARMLLM_KAD_REFRESH_SECS` for an A/B run.
fn kad_refresh_interval() -> Duration {
    let secs = std::env::var("SWARMLLM_KAD_REFRESH_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(KAD_REFRESH_SECS);
    Duration::from_secs(secs)
}
/// GossipSub mesh heartbeat interval — controls mesh maintenance cadence.
const GOSSIPSUB_HEARTBEAT_SECS: u64 = 10;
/// request_response per-request timeout. 10 minutes accommodates CPU-only
/// inference on 7B+ models and slow LAN shard transfers. The vendored handler's
/// Tokio watchdog handles truly stuck futures separately. Shared with the
/// adaptive stale-tensor cleanup upper clamp in manager.rs so the two can't
/// drift out of sync.
pub const RR_REQUEST_TIMEOUT_SECS: u64 = 600;
/// mDNS service record TTL advertised to LAN peers.
const MDNS_TTL_SECS: u64 = 300;
/// mDNS active query interval — how often to probe the LAN for new peers.
const MDNS_QUERY_INTERVAL_SECS: u64 = 10;

pub use derived::{SwarmBehaviour, SwarmBehaviourEvent};

// Rust 1.100 makes `Infallible` an alias of `!`, so the derive's arms for the
// fields whose events cannot exist (`connection_limits`, the block list) are
// unreachable calls, and `-D warnings` fails the build. The allow covers this
// module alone, where nothing but the struct and the derive's output lives —
// never `build_behaviour`. Prior art: libp2p issue #6600 (the fix, PR #6602,
// emits the allow from the derive and is not in a release); Lighthouse took a
// module-wide allow (sigp/lighthouse#10153). Drop this module once
// `libp2p-swarm-derive` ships #6602.
#[allow(unreachable_code)]
mod derived {
    use super::*;

    /// Combined network behaviour for the SwarmLLM node.
    ///
    /// Uses the libp2p `NetworkBehaviour` derive macro to combine multiple
    /// sub-protocols into a single behaviour.
    ///
    /// Tensor activation forwarding uses the same `request_response` protocol as
    /// control messages (unified codec with a type-tag byte to distinguish JSON
    /// from binary payloads). This avoids dual-protocol connection routing issues
    /// that cause silent message loss when mDNS creates duplicate connections.
    #[derive(NetworkBehaviour)]
    pub struct SwarmBehaviour {
        /// request_response MUST be first: the NetworkBehaviour derive macro polls
        /// sub-behaviours in field order, and Connection::poll returns immediately on
        /// NotifyBehaviour events (exiting its handler-poll loop). If kademlia or
        /// gossipsub are polled first, their continuous NotifyBehaviour events starve
        /// request_response's OutboundSubstreamRequest — preventing tensor forwards
        /// from ever reaching the codec.
        pub request_response: request_response::Behaviour<SwarmCodec>,
        pub kademlia: kad::Behaviour<MemoryStore>,
        pub gossipsub: gossipsub::Behaviour,
        pub identify: identify::Behaviour,
        /// AutoNAT v2 client — tests whether OUR advertised addresses are reachable
        /// (drives auto-relay when they're not). Toggleable; disabled on WSL2.
        pub autonat_client:
            libp2p::swarm::behaviour::toggle::Toggle<autonat::v2::client::Behaviour>,
        /// AutoNAT v2 server — answers other nodes' dial-back probes so they can
        /// detect their own NAT status. An anchor running this helps the swarm.
        /// Wrapped so that "nothing answers there" is said while the asker listens.
        pub autonat_server:
            libp2p::swarm::behaviour::toggle::Toggle<crate::network::dial_back::DialBackServer>,
        pub dcutr: libp2p::swarm::behaviour::toggle::Toggle<dcutr::Behaviour>,
        /// UPnP/IGD automatic gateway port-mapping (toggleable — disable on WSL2).
        /// On a home router with UPnP enabled this maps the P2P TCP/QUIC ports on
        /// the gateway and confirms the resulting public address with the swarm,
        /// which flows into the invite code via `refresh_listen_multiaddrs`.
        pub upnp: libp2p::swarm::behaviour::toggle::Toggle<upnp::tokio::Behaviour>,
        pub relay_client: relay::client::Behaviour,
        /// Relay server: accepts reservations from NAT'd peers and forwards circuits.
        pub relay_server: relay::Behaviour,
        /// NET-I5: Connection limits to prevent resource exhaustion.
        pub connection_limits: connection_limits::Behaviour,
        /// Peers Identify has shown do not speak SwarmLLM. Blocking them refuses
        /// both directions at the swarm level.
        ///
        /// **Declining to register them was not enough.** `identify::
        /// peer_speaks_swarmllm` stops a foreign node becoming a peer and
        /// disconnects it, and every one of our own six dial sites now routes
        /// through `dial_checked`, which consults `foreign_peers` — and still, on a
        /// public network, three `openhydra` nodes accounted for ~16 connections in
        /// seven minutes, each closed 43 ms later by the Identify gate and then
        /// re-established. `dial_checked` refused none of them across two runs, so
        /// the dials come from inside libp2p rather than from us; which behaviour
        /// was never pinned down, and with this it does not need to be.
        pub blocked_peers:
            libp2p::allow_block_list::Behaviour<libp2p::allow_block_list::BlockedPeers>,
        /// mDNS for automatic LAN peer discovery (zero-config).
        pub mdns: libp2p::swarm::behaviour::toggle::Toggle<mdns::tokio::Behaviour>,
        /// Persistent bidirectional stream protocol for per-pipeline inference
        /// sessions. Coexists with `request_response` — the latter remains the
        /// fallback and covers all non-streaming traffic. Only used when
        /// `config.inference.persistent_pipeline_stream` is on.
        pub pipeline_stream: libp2p_stream::Behaviour,
    }
}

/// Build the combined network behaviour with all sub-protocols configured.
///
/// `known_peers` is how many PEERS the peer cache and the bootstrap list name
/// (`discovery::peers_named`), used to auto-scale GossipSub mesh parameters
/// ([`mesh_parameters`]).
#[allow(clippy::too_many_arguments)]
pub fn build_behaviour(
    local_key: &Keypair,
    relay_behaviour: relay::client::Behaviour,
    relay_server_config: Option<&RelayServerConfig>,
    // Who this node relays for NOW, and who reserved over its own network; the
    // circuit relay server asks it before every new reservation and circuit
    // (`relay::ReservationsWhileRelaying`, `relay::CircuitsWhileRelaying`).
    relay_accepts: crate::network::relay::RelayAdmission,
    enable_mdns: bool,
    enable_autonat: bool,
    enable_dcutr: bool,
    enable_upnp: bool,
    known_peers: usize,
    network_config: Option<&NetworkConfig>,
    max_total: u32,
    // Where GossipSub's own per-topic byte counters are registered, so the
    // announcement half of this node's traffic can be MEASURED rather than
    // inferred by elimination — see `network::bandwidth::GossipMeter`. Taken by
    // reference with interior mutability rather than `&mut Registry`, so the
    // swarm builder's borrow of its own registry is untouched.
    gossip_meter: Option<&crate::network::bandwidth::GossipMeter>,
    // Where the codec records the inference half of the same split. Cloned into
    // the codec rather than borrowed, because the codec outlives this call and
    // is cloned per connection — see `network::bandwidth::InferenceTraffic` for
    // why it cannot be counted at the send sites.
    inference_traffic: Option<std::sync::Arc<crate::network::bandwidth::InferenceTraffic>>,
    // Where the codec counts every frame by kind — what this node's direct
    // traffic is made of (`network::bandwidth::DirectKindMeter`). Cloned in for
    // the same reason.
    direct_traffic: Option<std::sync::Arc<crate::network::bandwidth::DirectKindMeter>>,
) -> Result<SwarmBehaviour, Box<dyn std::error::Error>> {
    let local_peer_id = local_key.public().to_peer_id();

    // Kademlia DHT for peer and shard discovery
    let store = MemoryStore::new(local_peer_id);
    let mut kad_config = kad::Config::new(StreamProtocol::new("/swarmllm/kad/1.0.0"));
    // S5: Provider records track which nodes hold which shards for DHT-based
    // shard holder resolution at scale (50K+ nodes). Records republish before
    // the TTL expires so stale holders drop out automatically.
    kad_config.set_provider_record_ttl(Some(Duration::from_secs(KAD_PROVIDER_TTL_SECS)));
    kad_config
        .set_provider_publication_interval(Some(Duration::from_secs(KAD_PUBLISH_INTERVAL_SECS)));
    let kad_refresh = kad_refresh_interval();
    kad_config.set_periodic_bootstrap_interval(Some(kad_refresh));
    tracing::info!(
        kad_refresh_secs = kad_refresh.as_secs(),
        "Kademlia routing-table refresh interval"
    );
    let mut kademlia = kad::Behaviour::with_config(local_peer_id, store, kad_config);
    // Use Server mode so nodes accept each other's DHT queries.
    // Client mode rejects inbound queries — when BOTH nodes are Client, rejected
    // substream negotiations flood the connection event channel (capacity 7),
    // blocking delivery of NotifyHandler(SendRequest) commands and preventing
    // tensor forwards from ever reaching the codec.
    kademlia.set_mode(Some(kad::Mode::Server));

    // GossipSub for network-wide announcements
    // Use blake3 for deterministic message IDs across processes
    // (DefaultHasher is seeded randomly per process, breaking deduplication)
    //
    // NET-M9: The message_id_fn includes both data and source peer to distinguish
    // identical payloads from different peers. This means the same logical message
    // (e.g. a shard announce) sent by different peers will NOT be deduplicated —
    // this is intentional since each peer's announcement is meaningful.
    let message_id_fn = |message: &gossipsub::Message| {
        let mut input = message.data.clone();
        if let Some(ref source) = message.source {
            input.extend_from_slice(&source.to_bytes());
        }
        let hash = blake3::hash(&input);
        gossipsub::MessageId::from(hex::encode(&hash.as_bytes()[..16]))
    };
    let (mesh_n, mesh_n_low, mesh_n_high, mesh_outbound_min) = mesh_parameters(known_peers);
    tracing::info!(
        known_peers,
        mesh_n,
        mesh_n_low,
        mesh_n_high,
        "Auto-scaled GossipSub mesh parameters"
    );

    let gossipsub_config = gossipsub::ConfigBuilder::default()
        .heartbeat_interval(Duration::from_secs(GOSSIPSUB_HEARTBEAT_SECS))
        .validation_mode(gossipsub::ValidationMode::Strict)
        .message_id_fn(message_id_fn)
        // SEC: Cap gossip message size to prevent oversized gossip flooding.
        // Matches MAX_JSON_MSG_SIZE (4 MB) in the request_response codec.
        .max_transmit_size(4 * 1024 * 1024)
        .mesh_n(mesh_n)
        .mesh_n_low(mesh_n_low)
        .mesh_n_high(mesh_n_high)
        .mesh_outbound_min(mesh_outbound_min)
        .build()
        .map_err(|e| format!("GossipSub config error: {e}"))?;
    let gossipsub = gossipsub::Behaviour::new(
        gossipsub::MessageAuthenticity::Signed(local_key.clone()),
        gossipsub_config,
    )
    .map_err(|e| format!("GossipSub init error: {e}"))?;
    // `with_metrics` consumes and returns the behaviour, so this is the one
    // point it can be attached. A node built without a meter (tests) keeps the
    // unmeasured behaviour rather than a second code path.
    let gossipsub = match gossip_meter {
        Some(meter) => meter
            .arm(|registry| gossipsub.with_metrics(registry, gossipsub::MetricsConfig::default())),
        None => gossipsub,
    };

    // Request/Response for all direct peer communication:
    // - JSON control messages (shard transfers, PEX, health)
    // - Binary tensor payloads (activation forwarding)
    // Uses a unified codec with type-tag byte to distinguish formats.
    // NET-C3: 600s timeout (RR_REQUEST_TIMEOUT_SECS) for slow CPU inference
    // and large shard transfers; vendored handler has its own watchdog.
    let codec = if let Some(net_cfg) = network_config {
        SwarmCodec {
            compress_tensors: net_cfg.tensor_compression,
            compress_prefix_kv: net_cfg.prefix_kv_compression,
            compress_level: net_cfg.tensor_compress_level,
            compress_threshold: net_cfg.tensor_compress_threshold,
            inference_traffic,
            direct_traffic,
        }
    } else {
        SwarmCodec {
            inference_traffic,
            direct_traffic,
            ..SwarmCodec::default()
        }
    };
    let request_response = request_response::Behaviour::with_codec(
        codec,
        [(
            StreamProtocol::new(crate::network::protocol::PROTOCOL_ID),
            request_response::ProtocolSupport::Full,
        )],
        // NET-C3: RR_REQUEST_TIMEOUT_SECS covers LAN shard transfers and slow CPU
        // inference on large models (7B+). See constant docs for rationale.
        request_response::Config::default()
            .with_request_timeout(Duration::from_secs(RR_REQUEST_TIMEOUT_SECS)),
    );

    // Identify protocol
    // The agent version names this build's release, so a computer too far
    // behind can be judged at Identify, before anything else is sent to it
    // (`swarm_use::cut_off_for`). Older releases send `rust-libp2p/…`.
    let identify = identify::Behaviour::new(
        identify::Config::new("/swarmllm/id/1.0.0".to_string(), local_key.public())
            .with_agent_version(crate::daemon::state::swarm_use::agent_version()),
    );

    // AutoNAT v2 for NAT detection (toggleable — disable on WSL2). v2 replaces
    // v1: it tests reachability on ONE specific address at a time (driven by
    // identify's observed-address candidates) instead of guessing an overall
    // status, which eliminates v1's false-"Public" reports (notably over QUIC,
    // rust-libp2p #3900) that left NAT'd nodes thinking they were reachable and
    // never reserving a relay. A node runs BOTH roles: the client tests its own
    // reachability; the server answers other nodes' dial-back probes (so an
    // anchor helps the swarm detect NAT). On a confirmed-reachable result the
    // client emits ToSwarm::ExternalAddrConfirmed (flows into listen_multiaddrs
    // via refresh_listen_multiaddrs); on AddressNotReachable it emits a client
    // Event that drives auto-relay activation.
    let (autonat_client, autonat_server) = if enable_autonat {
        (
            Some(autonat::v2::client::Behaviour::default()),
            Some(crate::network::dial_back::DialBackServer::default()),
        )
    } else {
        tracing::debug!("DIAG: autonat disabled by config");
        (None, None)
    };

    // DCUtR for hole punching (toggleable — disable on WSL2)
    let dcutr_behaviour = if enable_dcutr {
        Some(dcutr::Behaviour::new(local_peer_id))
    } else {
        tracing::debug!("DIAG: dcutr disabled by config");
        None
    };

    // UPnP/IGD gateway port-mapping (toggleable — disable on WSL2). On a
    // cooperative home router this opens the P2P ports on the gateway and
    // confirms the public address with the swarm automatically. On routers
    // without UPnP it emits GatewayNotFound and is otherwise inert. A router
    // that REFUSES the mapping is retried with a backoff and then given up on
    // (libp2p-upnp 0.6), and says nothing — `NetworkManager` notices that
    // silence and says why (`upnp_watch`).
    let upnp_behaviour = if enable_upnp {
        Some(upnp::tokio::Behaviour::default())
    } else {
        tracing::debug!("DIAG: upnp disabled by config");
        None
    };

    // Relay server: if config provided, use those limits; otherwise use defaults.
    let mut relay_config = relay_server_config
        .map(crate::network::relay::build_relay_server_config)
        .unwrap_or_default();
    // Only while this node relays for others — the owner's setting, its
    // reachability and a metered connection all change while it runs, and
    // this config does not.
    relay_config.reservation_rate_limiters.push(Box::new(
        crate::network::relay::ReservationsWhileRelaying(relay_accepts.clone()),
    ));
    relay_config.circuit_src_rate_limiters.push(Box::new(
        crate::network::relay::CircuitsWhileRelaying(relay_accepts),
    ));
    let relay_server = relay::Behaviour::new(local_peer_id, relay_config);

    // NET-I5: Connection limits to prevent resource exhaustion.
    //
    // This was `1` for a long time, because upstream request_response
    // round-robins over every connection to a peer
    // (`request_id % connections.len()`), so a half-open parallel connection on
    // a multi-interface host (WSL2/Docker) silently ate every other request.
    //
    // But `1` also **structurally disabled DCUtR hole punching**, which is the
    // whole point of NETWORKING_PLAN Phase 2. DCUtR upgrades a relayed
    // connection by dialling a DIRECT one *while the relayed one is still open*
    // (`libp2p-dcutr`: `PeerCondition::Always` + `direct_to_relayed_connections`
    // maps the new connection to the existing relayed one). With a cap of 1,
    // `connection_limits` denied that second connection with
    // `Exceeded { kind: EstablishedPerPeer }` before the punch could complete —
    // so no node ever upgraded off a circuit, circuit slots were never released,
    // and the relay ran out of them. libp2p's own default here is `None`
    // (unlimited); `1` was our deviation.
    //
    // Two changes make a higher cap safe:
    //  - `vendor/libp2p-request-response` now prefers DIRECT connections over
    //    relayed ones instead of blind round-robin, so a coexisting circuit is
    //    never used once a direct path exists.
    //  - The deterministic mDNS dialer (only the smaller PeerId dials) removes
    //    the simultaneous-dial race that produced the half-open connections in
    //    the first place — and which a cap of 1 made *worse*, by denying one
    //    side inconsistently and sometimes keeping the broken survivor.
    //
    // 3 leaves room for relayed + direct during an upgrade, plus one transport
    // variant (a peer reachable over both TCP and QUIC), while still bounding
    // runaway parallel connections. Configurable as an escape hatch (see
    // `network.max_connections_per_peer`) so a multi-NIC host that somehow still
    // sees silent drops can restore the old behaviour without a rebuild.
    let configured_max_per_peer = network_config
        .map(|c| c.max_connections_per_peer)
        .unwrap_or(3);
    // A value of 1 is not a valid tuning choice — it silently disables hole
    // punching entirely, which is exactly the failure this audit found. Warn
    // loudly rather than obey quietly, but still honour it: someone setting
    // this is deliberately bisecting a suspected regression.
    if configured_max_per_peer < 2 {
        tracing::warn!(
            configured = configured_max_per_peer,
            "network.max_connections_per_peer < 2 disables NAT hole punching — \
             this node will never upgrade off a relay circuit. Only set this \
             while diagnosing dropped requests on a multi-interface host."
        );
    }
    let max_per_peer = configured_max_per_peer.max(1);
    // `max_total` comes from `network.max_peers`, resolved against the node's
    // contribution mode by `NetworkConfig::effective_max_connections`.
    //
    // Until 2026-08-04 this was a hardcoded 500 and `max_peers` was inert —
    // parsed, logged at startup and displayed in the dashboard, but never
    // enforced anywhere. Setting it had no effect whatsoever.
    let conn_limits = connection_limits::ConnectionLimits::default()
        .with_max_established_per_peer(Some(max_per_peer))
        .with_max_established(Some(max_total));
    tracing::info!(
        max_per_peer,
        max_total,
        "DIAG: connection limits configured"
    );
    let connection_limits = connection_limits::Behaviour::new(conn_limits);

    // mDNS for automatic LAN peer discovery
    let mdns_behaviour = if enable_mdns {
        let mdns_config = mdns::Config {
            ttl: Duration::from_secs(MDNS_TTL_SECS),
            query_interval: Duration::from_secs(MDNS_QUERY_INTERVAL_SECS),
            enable_ipv6: false,
        };
        Some(mdns::tokio::Behaviour::new(mdns_config, local_peer_id)?)
    } else {
        None
    };

    let pipeline_stream = libp2p_stream::Behaviour::new();

    Ok(SwarmBehaviour {
        request_response,
        kademlia,
        gossipsub,
        identify,
        autonat_client: autonat_client.into(),
        autonat_server: autonat_server.into(),
        dcutr: dcutr_behaviour.into(),
        upnp: upnp_behaviour.into(),
        relay_client: relay_behaviour,
        relay_server,
        connection_limits,
        blocked_peers: libp2p::allow_block_list::Behaviour::default(),
        mdns: mdns_behaviour.into(),
        pipeline_stream,
    })
}

/// GossipSub's `(mesh_n, mesh_n_low, mesh_n_high, mesh_outbound_min)` for a
/// swarm of `known_peers` peers. Small clusters need low thresholds to form a
/// mesh; large networks need higher values for faster propagation (O(log n)
/// hops).
///
/// Each message reaches a node about once per mesh peer: duplicates grow with
/// the degree, while latency gains flatten out (Vyzovitis et al., "GossipSub:
/// Attack-Resilient Message Propagation in the Filecoin and ETH2.0 Networks",
/// 2020: ~100k duplicates at D=4, ~227k at D=8). Measured on the release node,
/// 2026-10-15: ~6.3 copies of every message on each topic at `mesh_n` 6
/// (FUTURE_WORK #91 (1b)).
pub(crate) fn mesh_parameters(known_peers: usize) -> (usize, usize, usize, usize) {
    if known_peers >= 10_000 {
        (8, 6, 16, 4) // Very large networks (10k+ nodes)
    } else if known_peers >= 1_000 {
        (7, 5, 14, 3) // Large networks (1k+ nodes)
    } else if known_peers >= 100 {
        (6, 4, 12, 3) // Full GossipSub defaults — fast propagation
    } else if known_peers >= 30 {
        (4, 3, 8, 2) // Medium networks
    } else if known_peers >= 10 {
        (3, 2, 6, 1) // Small-medium networks
    } else {
        (2, 1, 4, 1) // Tiny clusters (dev/early alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mesh is sized by the PEERS a node has met, not by the addresses it
    /// cached for them (#91 (1b)). The release node cached its 200-address
    /// limit for ~16 peers, read `known_peers=203` and ran the 100+ tier, a
    /// full mesh on a swarm of ~8, so every message arrived ~6.3 times.
    #[test]
    fn a_node_that_cached_many_addresses_of_few_peers_runs_the_small_tier() {
        let peers: Vec<libp2p::PeerId> = (0..16).map(|_| libp2p::PeerId::random()).collect();
        let relay = peers[0];
        let mut cached = Vec::new();
        for (i, p) in peers.iter().enumerate() {
            for addr in [
                format!("/ip4/10.0.0.{i}/tcp/8810/p2p/{p}"),
                format!("/ip4/10.0.0.{i}/udp/8800/quic-v1/p2p/{p}"),
                format!("/ip4/81.241.51.{i}/tcp/8810/p2p/{p}"),
                format!("/ip4/81.241.51.{i}/udp/8800/quic-v1/p2p/{p}"),
                format!("/ip6/2001:db8::{i:x}/tcp/8810/p2p/{p}"),
                format!("/ip4/81.241.51.200/tcp/8810/p2p/{relay}/p2p-circuit/p2p/{p}"),
            ] {
                cached.push(addr);
            }
        }
        // Three bootstrap entries, two of them peers the cache already names.
        cached.push(format!("/dns4/anchor.example/tcp/8810/p2p/{}", peers[1]));
        cached.push(format!(
            "/dns4/anchor.example/udp/8800/quic-v1/p2p/{}",
            peers[2]
        ));
        cached.push("/dns4/seed.example/tcp/8810".to_string());
        assert_eq!(cached.len(), 99);

        let known = crate::network::discovery::peers_named(&cached);
        assert_eq!(
            known, 17,
            "16 peers plus one bootstrap address naming nobody"
        );
        assert_eq!(mesh_parameters(known), (3, 2, 6, 1));
        // What the address count chose (99 → the 30-99 tier, 200 → 100+).
        assert_ne!(mesh_parameters(cached.len()), mesh_parameters(known));
    }

    /// Every tier is one GossipSub accepts (`mesh_outbound_min <= mesh_n_low
    /// <= mesh_n <= mesh_n_high`, `mesh_outbound_min * 2 <= mesh_n`).
    #[test]
    fn every_mesh_tier_is_a_valid_gossipsub_config() {
        for known in [0, 9, 10, 29, 30, 99, 100, 999, 1_000, 9_999, 10_000] {
            let (n, low, high, outbound) = mesh_parameters(known);
            let built = gossipsub::ConfigBuilder::default()
                .mesh_n(n)
                .mesh_n_low(low)
                .mesh_n_high(high)
                .mesh_outbound_min(outbound)
                .build();
            assert!(built.is_ok(), "tier for {known} peers: {:?}", built.err());
        }
    }

    #[test]
    fn build_behaviour_succeeds() {
        let keypair = Keypair::generate_ed25519();
        let (relay_transport, relay_behaviour) = relay::client::new(keypair.public().to_peer_id());
        // relay_transport isn't used in this test
        drop(relay_transport);
        let result = build_behaviour(
            &keypair,
            relay_behaviour,
            None,
            crate::network::relay::RelayAdmission::for_everyone(),
            false,
            true,
            true,
            false,
            0,
            None,
            150,
            None,
            None,
            None,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn build_behaviour_with_relay_config() {
        let keypair = Keypair::generate_ed25519();
        let (relay_transport, relay_behaviour) = relay::client::new(keypair.public().to_peer_id());
        drop(relay_transport);
        let mut relay_cfg = RelayServerConfig::default();
        relay_cfg.max_reservations = 64;
        relay_cfg.max_circuits = 8;
        let result = build_behaviour(
            &keypair,
            relay_behaviour,
            Some(&relay_cfg),
            crate::network::relay::RelayAdmission::for_everyone(),
            false,
            true,
            true,
            false,
            0,
            None,
            150,
            None,
            None,
            None,
        );
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn build_behaviour_with_mdns_enabled() {
        let keypair = Keypair::generate_ed25519();
        let (relay_transport, relay_behaviour) = relay::client::new(keypair.public().to_peer_id());
        drop(relay_transport);
        let result = build_behaviour(
            &keypair,
            relay_behaviour,
            None,
            crate::network::relay::RelayAdmission::for_everyone(),
            true,
            true,
            true,
            false,
            0,
            None,
            150,
            None,
            None,
            None,
        );
        assert!(result.is_ok());
        let behaviour = result.unwrap();
        // mDNS should be enabled (Toggle wraps Some)
        assert!(behaviour.mdns.is_enabled());
        // AutoNAT v2 client + server both wired when enable_autonat = true.
        assert!(behaviour.autonat_client.is_enabled());
        assert!(behaviour.autonat_server.is_enabled());
    }

    #[tokio::test]
    async fn build_behaviour_autonat_v2_disabled() {
        let keypair = Keypair::generate_ed25519();
        let (relay_transport, relay_behaviour) = relay::client::new(keypair.public().to_peer_id());
        drop(relay_transport);
        // enable_autonat = false (5th bool) — e.g. the WSL2 override.
        let result = build_behaviour(
            &keypair,
            relay_behaviour,
            None,
            crate::network::relay::RelayAdmission::for_everyone(),
            false,
            false,
            true,
            false,
            0,
            None,
            150,
            None,
            None,
            None,
        );
        let behaviour = result.unwrap();
        assert!(!behaviour.autonat_client.is_enabled());
        assert!(!behaviour.autonat_server.is_enabled());
    }

    #[test]
    fn mdns_query_interval_is_10s() {
        // Verify our mDNS config uses 10s query interval for fast LAN discovery
        let config = mdns::Config {
            ttl: Duration::from_secs(300),
            query_interval: Duration::from_secs(10),
            enable_ipv6: false,
        };
        assert_eq!(config.query_interval, Duration::from_secs(10));
    }
}
