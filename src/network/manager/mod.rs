use std::collections::HashMap;
use std::sync::Arc;

use dashmap::DashMap;
use futures::StreamExt;
use libp2p::request_response::{self, OutboundRequestId};
use libp2p::{Multiaddr, Swarm, SwarmBuilder};
use tokio::sync::{mpsc, watch};

use crate::config::Config;
use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::identity::Identity;
use crate::model::acquisition::AcquisitionCommand;
use crate::model::shard::ShardStore;
use crate::network::behaviour::{self, SwarmBehaviour};
use crate::network::discovery;
use crate::network::protocol::{SwarmRequest, SwarmResponse};
use crate::network::transport;
use crate::types::{NetworkCommand, SwarmMessage};

mod at_home;
mod before_identify;
mod bulk_window;
mod commands;
mod connections;
mod dht;
mod events;
pub(crate) use events::GOSSIP_AHEAD_SECS;
mod hop_forwards;
mod hop_timings;
/// Shared with `network::peer_cache` so the advertise path and the cache path
/// apply one reachability predicate rather than two that can drift.
pub(crate) use events::addr_is_remotely_reachable;
mod identify;
mod loop_stall;
mod lost_peers;
mod model_header;
mod receipts;
mod relay;
mod requests;
pub(in crate::network) mod served_time;
mod shard_transfer;
mod stale_peers;
mod tensors;
mod upload_pacer;
mod upnp_watch;

pub use upnp_watch::UpnpVerdict;

/// The TCP port the P2P listener takes beside `listen_port` (QUIC's UDP port):
/// ten up, clear of the HTTP API on `listen_port` itself. The one spelling —
/// the listener, the owner's UPnP explanation and the dashboard's advice all
/// name it.
pub fn p2p_tcp_port(listen_port: u16) -> u16 {
    listen_port.saturating_add(10)
}

/// Maximum in-flight shard chunk requests before dropping new ones.
const MAX_PENDING_SHARD_REQUESTS: usize = 1024;
/// Maximum lifetime (seconds) for a tensor channel or outbound forward before eviction.
/// Used for both channel cleanup and adaptive timeout upper clamp. Must match
/// the libp2p request_response timeout so our cleanup fires at or just before
/// libp2p's own failure notification — not before (spurious double-failures)
/// and not after (stuck entries outliving the transport).
const MAX_TENSOR_FORWARD_SECS: u64 = behaviour::RR_REQUEST_TIMEOUT_SECS;
/// A single network-loop iteration slower than this is logged with the arm
/// that took it (see the check at the bottom of `run`).
const NETWORK_LOOP_STALL_WARN: std::time::Duration = std::time::Duration::from_millis(100);

/// Why `NetworkManager::close_every_connection` runs, which decides whether
/// the closes it waits for are handled or only waited out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Closing {
    /// A restart into an update; the node runs on if the exec fails.
    BeforeRestart,
    /// The node is stopping.
    AtStop,
}

/// Per-message ACK deadline for streaming-tracked rr sends (`SendDirectMessage`
/// with `delivery_request_id = Some(_)`). When elapsed without a Response or
/// OutboundFailure event, treat as silent-drop and close the streaming
/// caller's channel so it fails fast instead of waiting FIRST_TOKEN_TIMEOUT.
/// 10s is generous on LAN (sub-millisecond ACKs in practice) but short enough
/// to convert a 2-minute hang into a 10-second retry window.
const RR_ACK_TIMEOUT_SECS: u64 = 10;
/// Headroom over a peer's measured round trip before its ACK is treated as lost.
///
/// The floor above was chosen on a LAN, where ACKs are sub-millisecond, and is a
/// fixed deadline on a quantity that varies by three orders of magnitude across
/// real peers — the shape `.claude/rules/architecture.md` § "Timeouts: bound
/// what actually varies" exists to prevent. A peer 6 seconds away has almost no
/// margin under it, and one such peer produced a spurious
/// "peer never acknowledged" on a request it was answering perfectly well
/// (observed 2026-08-09).
const RR_ACK_RTT_HEADROOM: u32 = 3;
/// Ceiling on the scaled ACK deadline, so a nonsense latency reading cannot
/// disable the sweep this constant exists to drive.
const RR_ACK_TIMEOUT_MAX_SECS: u64 = 90;
/// libp2p swarm idle connection timeout. Connections with no traffic for this long are closed.
const IDLE_CONNECTION_TIMEOUT_SECS: u64 = 120;

/// How this node negotiates the protocol on a substream it opens: `V1Lazy`
/// (0-RTT when one protocol is offered), or `V1` with `SWARMLLM_SUBSTREAM_V1=1`
/// for an A/B inside one binary. See the swarm config for why. Read once: the
/// swarm is built with it, and the distance conversion below must agree.
fn substream_negotiation() -> libp2p::core::upgrade::Version {
    static MODE: std::sync::OnceLock<libp2p::core::upgrade::Version> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        substream_negotiation_from(std::env::var("SWARMLLM_SUBSTREAM_V1").ok().as_deref())
    })
}

/// Round trips one request-response exchange this node opens costs: the
/// exchange itself, plus the protocol confirmation V1 waits for first.
fn round_trips_per_exchange(mode: libp2p::core::upgrade::Version) -> f32 {
    match mode {
        libp2p::core::upgrade::Version::V1 => 2.0,
        _ => 1.0,
    }
}

/// The physical round trip a request-response sample stands for — **the one
/// conversion for anything that reads such a sample as DISTANCE**: the LAN
/// heuristic and the network coordinate.
///
/// `PeerInfo::latency_ms` (the PEX ping) and the forward-ACK samples time a
/// whole exchange, which under V1 was TWO round trips (gotcha #356's addendum:
/// "~2×RTT … never read it as an RTT"). V1Lazy made it one, so the same peer
/// now reads half. Cost terms — routing, the hand-off bound, ACK deadlines — read
/// the raw sample and SHOULD see the halving, because every exchange they price
/// really is that much cheaper. A distance must not: a LAN boundary that doubled
/// with a transport change would admit a machine across town to private mode.
pub(crate) fn physical_rtt_ms(exchange_ms: f32) -> f32 {
    physical_rtt_ms_under(substream_negotiation(), exchange_ms)
}

fn physical_rtt_ms_under(mode: libp2p::core::upgrade::Version, exchange_ms: f32) -> f32 {
    exchange_ms / round_trips_per_exchange(mode)
}

/// Below this PHYSICAL round trip a pinged peer is taken for one on our LAN —
/// the bound `< 5 ms` on a two-round-trip exchange enforced since the heuristic
/// was written, now stated as the distance it always meant.
pub(crate) const LAN_PHYSICAL_RTT_MS: f32 = 2.5;

/// Does an exchange sample put this peer on our LAN? Only a peer reached at
/// one of THIS node's own public addresses — behind the same router, its
/// connection looped back through it (hairpin NAT) — and only a LAN's round
/// trip away ([`physical_rtt_ms`], so the boundary is a distance whatever the
/// negotiation). `remote` is the connection's own remote address; `ours` the
/// public addresses the owner or the router vouches for
/// (`NetworkManager::vouched_addresses`), never an AutoNAT confirmation.
///
/// #656: the round trip alone was the rule, and `is_lan_peer` admits a peer
/// to private mode (`pool::scope::allowed_node_set`, `private_mode_allow_lan`
/// on by default). A computer across the city on the same provider is under
/// 2.5 ms too, so it could receive this owner's private prompts. The round trip
/// stays as evidence for one case only, the one it serves here: this WSL
/// node reaches the household's other computer at the household's public
/// address (the router's UPnP mapping), its private one behind Windows' own
/// translation. Prior art: Plex's "Treat WAN IP As LAN Bandwidth" counts a
/// connection from the server's own public address as local; Syncthing's LAN
/// test reads the address (private ranges, its interfaces' networks), never a
/// latency.
///
/// What the security review (2026-12-21) closed before it shipped: an
/// AutoNAT v2 confirmation is the word of the peer that served the probe, so a
/// nearby attacker answering it could have its own address confirmed as ours;
/// a relay reservation confirms a circuit address whose first IP is the
/// relay's; and an IPv6 /64 is one link, which hosting providers and bridged
/// access networks share among strangers. So: owner- or router-vouched
/// addresses only, direct transports only on both sides
/// (`relay::addr_is_direct_transport`), IPv4 only, the same address exactly.
/// A router whose own WAN address is a provider's shared one (carrier-grade
/// NAT, `100.64.0.0/10`) maps nothing a hairpinned peer arrives from, so it
/// fails closed.
pub(crate) fn exchange_says_lan(
    exchange_ms: u32,
    remote: &Multiaddr,
    ours: &VouchedAddresses,
) -> bool {
    physical_rtt_ms(exchange_ms as f32) < LAN_PHYSICAL_RTT_MS
        && reached_at_our_address(remote, ours)
}

/// This node's public addresses the owner (`network.external_addresses`) or
/// the router (a UPnP mapping) vouches for — the only addresses
/// [`exchange_says_lan`] reads, a type of its own so `Swarm::external_addresses`
/// (AutoNAT's confirmations among them, a peer's word) cannot be handed to it.
#[derive(Debug, Default)]
pub(crate) struct VouchedAddresses(std::collections::HashSet<Multiaddr>);

impl VouchedAddresses {
    /// The owner declared it, or the router mapped it.
    pub(crate) fn vouch(&mut self, addr: Multiaddr) {
        self.0.insert(addr);
    }

    /// The router's mapping expired.
    pub(crate) fn withdraw(&mut self, addr: &Multiaddr) {
        self.0.remove(addr);
    }
}

/// Is `remote` a direct connection to one of `ours`' IPv4 addresses, `ours`
/// direct too? A circuit, a DNS name or an IPv6 address matches nothing.
fn reached_at_our_address(remote: &Multiaddr, ours: &VouchedAddresses) -> bool {
    let ip4_of = |a: &Multiaddr| {
        if !crate::network::relay::addr_is_direct_transport(a) {
            return None;
        }
        a.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::Ip4(ip) => Some(ip),
            _ => None,
        })
    };
    let Some(theirs) = ip4_of(remote) else {
        return false;
    };
    ours.0.iter().filter_map(ip4_of).any(|mine| mine == theirs)
}

fn substream_negotiation_from(v1_switch: Option<&str>) -> libp2p::core::upgrade::Version {
    match v1_switch {
        Some("1") => libp2p::core::upgrade::Version::V1,
        _ => libp2p::core::upgrade::Version::V1Lazy,
    }
}
/// Interval for periodic PEX ping health checks. Keeps the outbound queue shallow so
/// tensor forwards get immediate service instead of queueing behind stale requests.
const RR_PING_INTERVAL_SECS: u64 = 120;
/// Interval for stale tensor forward cleanup — catches requests silently dropped by libp2p
/// (no OutboundFailure event) due to stale ConnectionIds or handler starvation.
const STALE_TENSOR_CLEANUP_SECS: u64 = 10;
/// Cancel a shard download after this many seconds without any chunk progress.
/// Catches silent connection drops and handler starvation where no OutboundFailure fires.
///
/// **Layering with `model/auto_manage/manager.rs::P2P_PERMIT_STALL_SECS` (180s):**
/// This is the network-layer first-line guard — fires on a single peer-shard
/// transfer that stalls, triggering `retry_shard_or_fallback` (try another peer
/// for this shard). The auto-manage permit sweep is the second-line escalation
/// — after 180s of no progress on the whole acquisition it releases the
/// semaphore permit so the HF fallback path can run. Keep this strictly less
/// than `P2P_PERMIT_STALL_SECS` so per-peer retries get a chance before the
/// outer permit gives up.
const SHARD_STALL_SECS: u64 = 30;
/// NETWORKING_PLAN Phase 3 — target number of connected relay-capable peers.
/// While a node has fewer than this, each discovery tick queries the DHT for
/// more relays to dial, so relaying survives the loss of any single relay
/// (including the bootstrap anchor). Low, since a couple of relay paths suffice.
const MIN_RELAY_CONNECTIONS: usize = 2;
/// Retention cutoff (seconds) for ping_sent_times entries when pruning under pressure.
const PING_SENT_TIMES_CUTOFF_SECS: u64 = 120;
/// Staleness threshold for PEX health-ping bookkeeping. Entries older than this
/// are dropped from `ping_sent_times` at each rr_ping tick because their
/// response is never arriving. Distinct from the 120s storm-guard cutoff —
/// this is the normal-operation liveness window.
const PEX_PING_STALENESS_SECS: u64 = 30;
/// Sliding window for inbound PEX rate limiting.
const PEX_WINDOW: std::time::Duration = std::time::Duration::from_secs(60);
/// Maximum inbound PEX requests allowed per window before dropping.
const PEX_MAX_PER_WINDOW: usize = 50;
/// Maximum pending provider model-list queries before pruning oldest.
const MAX_PENDING_PROVIDER_QUERIES: usize = 500;
/// Maximum queued redial attempts for recently-disconnected peers.
const MAX_PENDING_REDIAL: usize = 50;
/// Maximum buffered gossip messages when no peers are connected at startup.
const MAX_BUFFERED_GOSSIP: usize = 64;
/// Maximum concurrent inbound prefix-KV fetch requests before replying miss.
const MAX_INBOUND_PREFIX_FETCHES: usize = 256;
/// Maximum concurrent inbound shard-transfer requests being served off the
/// swarm event loop. Beyond this cap, new requests reply with an empty
/// chunk so the requester can retry / fall back rather than waiting on the
/// serving task to drain. Bound is generous because each ticket only holds
/// a `ResponseChannel` (cheap) — the actual disk + throttle work is in the
/// spawned task.
const MAX_INBOUND_SHARD_FETCHES: usize = 256;
/// Maximum age of a stale `pending_shard_responses` ticket before the sweep
/// drops it. An answer is released within `upload_pacer::RELEASED_WITHIN`
/// (20 s) of its request at any upload limit (#335), plus the disk read.
/// Beyond this, the serving task likely panicked or was orphaned; the channel
/// will close on drop.
const PENDING_SHARD_TICKET_TTL_SECS: u64 = 60;
/// Maximum entries in connection_addrs before half-eviction of oldest ConnectionIds.
const MAX_CONNECTION_ADDRS: usize = 1024;
/// Entries in peer_remote_addrs past which those of peers no longer connected are dropped.
/// Disconnected peers' entries are removed in `handle_connection_closed`, but
/// the cap defends against missed close events leaking entries into the map.
const MAX_PEER_REMOTE_ADDRS: usize = 1024;

/// A connected peer's most recent connection, as the swarm recorded it.
pub(super) struct PeerRemote {
    /// Its remote address — for an inbound circuit, a bare `/p2p/<source>`.
    pub(super) addr: Multiaddr,
    /// Did this node open it: was the peer reached AT that address?
    pub(super) dialled: bool,
    /// The network it reaches this node from, read from the whole endpoint.
    pub(super) group: crate::network::helpers::NetGroup,
    /// The network of its most recent DIRECT connection, kept while any
    /// connection to it lasts — a later circuit does not replace it.
    pub(super) direct: Option<crate::network::helpers::Network>,
}

/// Record `peer`'s newest connection. The one writer of `peer_remote_addrs`'
/// entries, so the swarm and the tests file a connection the same way.
pub(super) fn record_peer_remote(
    remotes: &mut HashMap<libp2p::PeerId, PeerRemote>,
    peer: libp2p::PeerId,
    endpoint: &libp2p::core::ConnectedPoint,
    names: &crate::network::helpers::ConfiguredNames,
) {
    use crate::network::helpers::NetGroup;
    let group = NetGroup::of_connection(endpoint, names, |relay| relay_network(remotes, relay));
    let direct = match group {
        NetGroup::Direct(network) => Some(network),
        NetGroup::Circuit(_) => remotes.get(&peer).and_then(|remote| remote.direct),
    };
    remotes.insert(
        peer,
        PeerRemote {
            addr: endpoint.get_remote_address().clone(),
            dialled: endpoint.is_dialer(),
            group,
            direct,
        },
    );
}

/// The network a circuit through `relay` is counted in: that of this node's
/// own direct connection to the relay, even when a circuit to the relay came
/// later (a relay never serves a circuit over a relayed connection, so a
/// circuit through it rides a direct one — third security-review pass on
/// #299). None for a relay never reached directly, or not on record.
pub(super) fn relay_network(
    remotes: &HashMap<libp2p::PeerId, PeerRemote>,
    relay: &libp2p::PeerId,
) -> Option<crate::network::helpers::Network> {
    remotes.get(relay)?.direct
}
/// Maximum entries in ping_sent_times before pruning stale entries.
const MAX_PING_ENTRIES: usize = 2048;
/// Most dials whose site is kept until their connection is up or fails
/// (`NetworkManager::dial_sites`): a few dozen are under way at once.
const MOST_DIALS_LABELLED: usize = 1024;
/// How often the run loop wakes to process the pending_redial queue.
const REDIAL_CHECK_INTERVAL_SECS: u64 = 1;
/// Polling cadence for the Kademlia bootstrap backoff schedule.
const BOOTSTRAP_POLL_INTERVAL_SECS: u64 = 5;
/// Cadence for the "no peers connected" WARN log while isolated.
const NO_PEERS_WARN_INTERVAL_SECS: u64 = 30;
/// Cadence for the liveness heartbeat that refreshes `last_seen` on connected peers.
const LIVENESS_INTERVAL_SECS: u64 = 30;
/// Grace period after startup before the belt-and-suspenders relay fallback fires
/// (gives UPnP + AutoNAT a chance to confirm a direct address first). Checked on
/// the liveness tick, so the effective first check lands at the next 30s tick past
/// this delay.
const RELAY_FALLBACK_DELAY_SECS: u64 = 45;
/// Minimum redial delay added to peers that never completed Identify handshake.
/// Jitter breaks mDNS simultaneous-dial race symmetry.
const REDIAL_JITTER_MIN_MS: u64 = 2000;
/// Random window added on top of `REDIAL_JITTER_MIN_MS` (effective delay 2-5s).
const REDIAL_JITTER_RANGE_MS: u64 = 3000;
/// How many times a dial to a peer we were previously connected to is retried
/// before we accept it has left. A single attempt was not enough: a re-dial that
/// lands while the peer is still rebooting fails, and a failed dial raises
/// `OutgoingConnectionError` rather than `ConnectionClosed`, so nothing
/// re-enqueued it and the peer stayed forgotten until it announced itself.
const MAX_REDIAL_ATTEMPTS: u32 = 5;
/// Backoff before each successive retry. Reaches ~8 minutes in total, which
/// covers a peer reboot without becoming a re-dial storm against one that has
/// genuinely gone: attempts are capped and only peers we have actually been
/// connected to are ever retried.
const REDIAL_BACKOFF_MS: [u64; MAX_REDIAL_ATTEMPTS as usize] =
    [5_000, 15_000, 45_000, 120_000, 300_000];
/// Cap on `redial_attempts` so a churn storm cannot grow it without bound.
const MAX_REDIAL_TRACKED_PEERS: usize = 256;

/// Cap on `foreign_peers` — peers that completed libp2p Identify but do not
/// speak SwarmLLM. Bounded because the set is fed by whatever we happen to
/// dial, which on a public network is unbounded. Oldest-first eviction is not
/// needed: re-learning a foreign peer costs exactly one Identify.
const MAX_FOREIGN_PEERS: usize = 1024;

/// One tracked outbound rr send: a label for logging, when it went out, and —
/// when a streaming caller is blocked on it — that caller's request id together
/// with the ACK deadline sized for the peer it was sent to.
/// One outbound request_response send this node is still waiting to hear
/// about. See the `pending_rr_observability` field for the three uses.
pub(super) struct PendingRrSend {
    /// What kind of send, for logging.
    label: String,
    sent_at: std::time::Instant,
    /// `Some((request uuid, ack deadline secs))` for a streaming caller whose
    /// `streaming_token_txs[uuid]` is closed if no ACK arrives in time.
    delivery: Option<(uuid::Uuid, u64)>,
    /// `Some((request_id, token_id))` for a content token of a fast-path reply
    /// this node is serving, so a `SwarmResponse::Dropped` or an
    /// `OutboundFailure` can re-send it from the retained reply (gotcha
    /// #438). `None` for everything else, and for a token that IS a re-send —
    /// one retry from this side; the requester asks for anything further.
    stream_token: Option<(uuid::Uuid, u32)>,
    /// A relayed envelope this node carried on to its target: the computer
    /// that handed it here, answered only with the target's acknowledgement
    /// ([`PendingRrSend::answer_for_upstream`], FUTURE_WORK #610). Every other
    /// end of this entry — a failure, the sweep, a refusal — drops the
    /// channel, which leaves that computer's request unanswered and failing at
    /// once; and so does [`RELAY_ANSWER_WITHIN_SECS`] without an answer.
    /// With the peer that hop came from, for [`MOST_HOPS_HELD_PER_PEER`].
    answer_upstream: Option<(
        libp2p::PeerId,
        request_response::ResponseChannel<SwarmResponse>,
    )>,
    /// A hand-off someone waits on, sent through a relay: its message, so a
    /// relay that leaves it unanswered is passed over for another, once
    /// (`relay_hand_off_again`, #610).
    relayed_hand_off: Option<Box<relay::RelayedHandOff>>,
    /// A layer forward sent through a relay: whose it is and the step it asks
    /// for, so its failure ends the wait on it as a direct one's does
    /// (`fail_tensor_forward`, #761).
    relayed_forward: Option<(uuid::Uuid, libp2p::PeerId, crate::types::ResultStep)>,
}

/// The most hops a relay holds open for one peer while their targets answer
/// (FUTURE_WORK #610); past it an envelope is acknowledged on receipt, as a
/// relay always did. Each held hop is an open stream on that peer's
/// connection, which carries at most `max_concurrent_streams` (100, the
/// request-response default) of everything: a target that stops answering
/// while a reply's tokens stream to it through here must not use them all.
/// A hand-off — the send someone waits on — is held unless that many already
/// are; a stalled reply's later tokens are not, and lose nothing they had
/// before.
pub(super) const MOST_HOPS_HELD_PER_PEER: usize = 16;

/// How long a relay holds the hop that handed it an envelope while the
/// target has not answered (FUTURE_WORK #610). Past it the hop is let go
/// unanswered — the sender fails the send, which it hears as a closed stream,
/// never as a silent peer: held to the sender's own request timeout
/// (`RR_REQUEST_TIMEOUT_SECS`, 600 s) it would expire there as a `Timeout`,
/// which counts as silence against the RELAY's connection
/// (`connections::failure_counts_as_silence`). Twice the longest ACK deadline:
/// a sender tracking a relayed send waits at most one deadline per hop.
pub(super) const RELAY_ANSWER_WITHIN_SECS: u64 = 2 * RR_ACK_TIMEOUT_MAX_SECS;

impl PendingRrSend {
    pub(super) fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            sent_at: std::time::Instant::now(),
            delivery: None,
            stream_token: None,
            answer_upstream: None,
            relayed_hand_off: None,
            relayed_forward: None,
        }
    }

    /// The answer the target gave a carried envelope, for the computer that
    /// handed it here: its acknowledgement and nothing else — a `Dropped`
    /// (its dispatcher could not take it) or anything unexpected leaves that
    /// computer unanswered, as a refusal at the target does (#610).
    pub(super) fn answer_for_upstream(target_answered: &SwarmResponse) -> Option<SwarmResponse> {
        matches!(target_answered, SwarmResponse::Ack).then_some(SwarmResponse::Ack)
    }

    /// How many hops this relay holds open for `peer` now.
    pub(super) fn hops_held_for<'a>(
        pending: impl Iterator<Item = &'a PendingRrSend>,
        peer: &libp2p::PeerId,
    ) -> usize {
        pending
            .filter(|p| {
                p.answer_upstream
                    .as_ref()
                    .is_some_and(|(from, _)| from == peer)
            })
            .count()
    }

    /// Let the held hop go unanswered once it has waited
    /// [`RELAY_ANSWER_WITHIN_SECS`]; true when it did.
    pub(super) fn let_upstream_go_after(&mut self, age_secs: u64) -> bool {
        if age_secs >= RELAY_ANSWER_WITHIN_SECS && self.answer_upstream.is_some() {
            self.answer_upstream = None;
            return true;
        }
        false
    }

    pub(super) fn with_delivery(mut self, delivery: Option<(uuid::Uuid, u64)>) -> Self {
        self.delivery = delivery;
        self
    }

    pub(super) fn with_stream_token(mut self, key: Option<(uuid::Uuid, u32)>) -> Self {
        self.stream_token = key;
        self
    }
}

/// Consecutive request/response failures to one peer before the connection is
/// closed as unusable.
///
/// libp2p keeps a TCP+yamux connection open long after the peer stopped
/// answering: blocking one direction of a peer's traffic left every request
/// timing out for 200s with `is_connected=true` the whole time, so it stayed in
/// `connected_node_ids` — the scheduler's liveness oracle — and kept being
/// offered work it could not do. A QUIC connection in the same state dropped in
/// ~30s, so which transport a peer happens to be on decided whether this was a
/// half-minute problem or an unbounded one.
///
/// Any successful response resets the count, so this only fires on a peer that
/// has answered NOTHING across the whole run.
///
/// The number is measured, not guessed. Counting the worst consecutive-failure
/// run per peer across a full day of this node's logs: the **anchor — a healthy,
/// critical relay — reached 5**, while peers that were genuinely gone reached
/// 34, 40, 56 and 121. A threshold of 5 would therefore have disconnected the
/// relay during normal operation, which is a far worse outcome than the bug
/// being fixed. 20 sits in the gap: four times the worst healthy run observed,
/// and well under the shortest dead-peer run.
///
/// Re-measure before changing it. The cost of being wrong is asymmetric — too
/// low disconnects working peers (and the relay a NAT'd node depends on), too
/// high just delays eviction of one that has already stopped answering.
const MAX_CONSECUTIVE_RR_FAILURES: u32 = 20;

/// A shorter failure run is enough once the peer has also been silent this long.
///
/// The count alone cannot be lowered: the anchor's measured worst healthy run is
/// 5, so anything near that disconnects the relay a NAT'd node depends on. But
/// 20 failures took roughly ten minutes to accumulate, which is a long time to
/// keep offering work to a machine that cannot do it.
///
/// The two signals fail differently, which is why pairing them is safe. A busy
/// peer produces failures in bursts while still answering *something* in
/// between — and any success resets both the count and the clock. A peer whose
/// return path is dead produces failures AND answers nothing at all, so it is
/// the only one that accumulates a run while the clock runs uninterrupted.
/// Ninety seconds matches the existing staleness window
/// (`PING_INTERVAL` × `MAX_MISSED_PINGS`), so this does not invent a second
/// notion of how long silence may last.
const RR_SILENCE_BEFORE_SHORT_RUN_COUNTS: std::time::Duration = std::time::Duration::from_secs(90);

/// Failure run that suffices once `RR_SILENCE_BEFORE_SHORT_RUN_COUNTS` has
/// passed with no successful response at all.
///
/// Above the anchor's measured worst healthy run of 5, and reached in about two
/// minutes rather than ten.
const RR_FAILURES_AFTER_SILENCE: u32 = 8;

/// The anchor — a healthy, critical relay — was measured reaching 5 consecutive
/// failures during normal operation. Both thresholds must stay clear of that,
/// or a routine bad patch disconnects the relay a NAT'd node depends on.
///
/// Enforced at compile time rather than by a test: these are constants, so a
/// change that violates the invariant should fail the build immediately rather
/// than wait for the suite.
const _: () = assert!(
    RR_FAILURES_AFTER_SILENCE > 5,
    "the short-run threshold must exceed the measured healthy worst run"
);
const _: () = assert!(
    MAX_CONSECUTIVE_RR_FAILURES > RR_FAILURES_AFTER_SILENCE,
    "the long-run threshold must be the more conservative of the two"
);

/// Per-(peer, label) state for throttling repeated identical rr failures.
#[derive(Debug, Clone)]
pub(crate) struct PeerFailureSuppression {
    /// When the most recent warning was actually emitted.
    last_logged: std::time::Instant,
    /// Failures swallowed since then, reported with the next emitted line so
    /// the rate is never hidden — only the repetition is.
    suppressed: u64,
}

/// How long to hold identical rr failures for the same peer before emitting
/// another line.
///
/// Five minutes against a 30-second failure cadence turns 10 lines into 1,
/// which is enough to stop one broken link drowning a log without ever making
/// the reader wait long to learn the link is broken.
pub(crate) const PEER_FAILURE_LOG_WINDOW: std::time::Duration = std::time::Duration::from_secs(300);

/// Cap on distinct (peer, label) pairs tracked, so a churn of peers cannot grow
/// this without bound. Far above any real peer count for a single node's
/// message labels; the map is cleared wholesale if it is ever exceeded, since
/// losing suppression state costs at most one extra log line per pair.
pub(crate) const MAX_PEER_FAILURE_SUPPRESSION_ENTRIES: usize = 4096;

/// What to do with an rr failure that is about to be logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerFailureLog {
    /// Emit a warning. Carries how many identical failures were suppressed
    /// since the last emitted one (0 on the first).
    Emit { suppressed: u64 },
    /// Identical to one logged recently — count it and stay quiet.
    Suppress,
}

impl PeerFailureSuppression {
    /// Decide whether this failure should be logged, updating the state.
    ///
    /// Deliberately time-based rather than count-based: a peer failing once an
    /// hour should say so every time, while one failing twice a minute should
    /// not. A count-based rule ("every 50th") gets both of those wrong.
    fn observe(&mut self, now: std::time::Instant, window: std::time::Duration) -> PeerFailureLog {
        if now.duration_since(self.last_logged) >= window {
            let suppressed = self.suppressed;
            self.last_logged = now;
            self.suppressed = 0;
            PeerFailureLog::Emit { suppressed }
        } else {
            self.suppressed += 1;
            PeerFailureLog::Suppress
        }
    }
}

/// NetworkManager owns the libp2p Swarm and is the sole interface to the P2P network.
/// A tensor forward this node sent and has not seen acknowledged.
struct OutboundForward {
    /// The inference request it belongs to.
    request_id: uuid::Uuid,
    sent_at: std::time::Instant,
    peer: libp2p::PeerId,
    /// Sizes the receipt deadline (`forward_ack_deadline_secs`) and decides
    /// whether an acknowledgement's time was the peer's or the payload's.
    activation_bytes: usize,
    /// The forward's step: a failure of it answers this (`fail_tensor_forward`).
    step: crate::types::ResultStep,
}

impl OutboundForward {
    /// Is this forward a newer attempt at the one for `request_id` answering
    /// `step`, sent at `sent_at`? A streamed forward's answer finds its waiter
    /// by its number, so only the same number sent again replaces it: a flow
    /// keeps eight out, and where a connection closed under them every one but
    /// the newest went unreported, each a wait of 30 s (2026-12-25).
    fn is_a_newer_attempt_at(
        &self,
        request_id: uuid::Uuid,
        step: crate::types::ResultStep,
        sent_at: std::time::Instant,
    ) -> bool {
        self.request_id == request_id
            && self.sent_at > sent_at
            && (step.stream_seq.is_none() || self.step.stream_seq == step.stream_seq)
    }
}

pub struct NetworkManager {
    shared_state: Arc<SharedState>,
    /// Writes the peer cache on the blocking pool (#314).
    peer_cache_writer: crate::network::peer_cache::CacheWriter,
    swarm: Swarm<SwarmBehaviour>,
    /// Receives commands from daemon tasks (broadcast, send tensor, etc.)
    inbound_rx: mpsc::Receiver<NetworkCommand>,
    /// A sender into our OWN `inbound_rx`, for spawned tasks that must post a
    /// command back into the event loop. The loop owns state a `tokio::spawn`
    /// cannot borrow the manager's own maps, so a detached
    /// task answers a peer by queueing a command rather than touching it.
    self_command_tx: mpsc::Sender<NetworkCommand>,
    /// Sends decoded network messages to the dispatcher for routing.
    /// Each message carries the transport-authenticated sender identity.
    outbound_tx: mpsc::Sender<crate::types::AuthenticatedMessage>,
    /// Sends shard data to the AcquisitionManager when received from peers.
    acquisition_tx: Option<mpsc::Sender<AcquisitionCommand>>,
    /// Deferred broadcasts queued during swarm event handling (can't publish gossip inline).
    deferred_broadcasts: Vec<crate::types::SwarmMessage>,
    /// Shard store for serving shard data to peers.
    shard_store: ShardStore,
    /// Maps OutboundRequestId → (PeerId, ShardId) for in-flight shard download requests.
    pending_shard_requests: HashMap<OutboundRequestId, (libp2p::PeerId, crate::types::ShardId)>,
    /// Each part's peer transfer as it stands: the next byte to ask for, and
    /// who sent the bytes before it (#191). Removed when the transfer ends.
    shard_download_progress: HashMap<crate::types::ShardId, shard_transfer::PartTransfer>,
    /// P2P retry count per shard (max 5 before HF fallback).
    shard_p2p_retries: HashMap<crate::types::ShardId, u32>,
    /// Last time a shard download made forward progress (chunk received or request dispatched).
    /// Used by the stale shard watchdog to detect stalled downloads that never fire
    /// OutboundFailure (e.g., silent connection drops, handler starvation).
    shard_last_progress_at: HashMap<crate::types::ShardId, std::time::Instant>,
    /// Which holders answered a part request BUSY, and how often (#335): the
    /// downloader keeps its offset and asks a holder that is not busy, or the
    /// first to come free when its wait ends. Gone with the transfer.
    shard_busy_holders: HashMap<crate::types::ShardId, shard_transfer::BusyHolders>,
    /// Holders that took over a part mid-transfer which then failed its check,
    /// and when (#517 C): never moved to again for
    /// [`shard_transfer::NO_MOVE_TO_AFTER_A_FAILED_PART`]. A part with two
    /// senders blames neither (#191), so a computer sending bad bytes only
    /// after a move would cost others a part each time, unblamed.
    no_part_move_to: HashMap<crate::types::NodeId, std::time::Instant>,
    /// The one timeline every part this node serves books its share of the
    /// upload limit on (#335) — never a wait per request.
    upload_pacer: upload_pacer::UploadPacer,
    /// Reverse lookup: PeerId → NodeId for O(1) peer identification.
    peer_to_node: DashMap<libp2p::PeerId, crate::types::NodeId>,
    /// Buffered GossipSub messages that failed to publish at startup (no peers yet).
    buffered_gossip: Vec<(String, Vec<u8>)>,
    /// Whether this node holds a relay listener now — its home relay, kept
    /// whether or not it is directly reachable (#464). Cleared when the circuit
    /// is lost, so the liveness tick reserves again.
    relay_activated: bool,
    /// Circuits held until their relay's connection exists (#576): written by
    /// `dial_peer`, released by `handle_connection_established`.
    circuits_awaiting_relay: crate::network::relay::CircuitsAwaitingRelay,
    /// The relay listener `try_activate_relay` opened and the relay it asked, so
    /// its close clears the latch even when it closes with no address — a
    /// reservation that never landed (#464) — and the next try avoids that relay.
    relay_listener: Option<(libp2p::core::transport::ListenerId, libp2p::PeerId)>,
    /// Reservations refused or lost in a row, and the relay of the last one:
    /// the back-off (`relay::relay_retry_gap`) and the next relay to try
    /// (`relay::relay_preference`, #467). Cleared when a relay grants one.
    relay_refusals: u32,
    relay_refused: Option<libp2p::PeerId>,
    /// Address candidates already logged — what peers report seeing us at,
    /// which is what DCUtR offers a hole-punch partner (#466). Bounded.
    seen_candidates: std::collections::HashSet<Multiaddr>,
    /// Whether we have already explained that relaying is off by configuration.
    /// `try_activate_relay` is called repeatedly, and the consequence is worth
    /// stating once rather than every time.
    relay_disabled_explained: bool,
    /// Last time we attempted relay activation, to rate-limit retries until one
    /// succeeds (the startup, AutoNAT-unreachable results and the liveness tick
    /// all trigger `try_activate_relay`).
    last_relay_attempt: Option<std::time::Instant>,
    /// The tensor forwards this node has sent and not yet seen acknowledged,
    /// by request-response id: what an `OutboundFailure`, the ACK sweep and
    /// the stale sweep fail, and what an acknowledgement measures.
    pending_tensor_outbound: HashMap<OutboundRequestId, OutboundForward>,
    /// Per-peer send→ACK latency estimator (RFC 6298). Sets each peer's
    /// receipt-ACK deadline from its OWN observed acknowledgement latency and
    /// its variance, instead of a ping RTT that says nothing about how loaded
    /// the peer's event loop is. See `tensors::AckRttEstimator`.
    ack_rtt: HashMap<libp2p::PeerId, tensors::AckRttEstimator>,
    /// Acknowledged forwards awaiting their results, so each result's time can
    /// be cut at its receipt: the network, then the far side (`receipts`).
    forward_receipts: receipts::ForwardReceipts,
    /// What throughput we actually get to each peer. Sibling of `ack_rtt` and
    /// held the same way — in the manager rather than in `SharedState` — so the
    /// per-forward update costs no lock, and only the resulting figure is
    /// published to `peer_registry` for routing to read.
    peer_goodput: HashMap<libp2p::PeerId, tensors::GoodputEstimator>,
    /// For forwards THIS node sent onward as a chain hop: the coordinator the
    /// run must answer and the step handed on. A failure of that forward —
    /// this node's own (no receipt ACK, OutboundFailure) or the next hop's
    /// refusal — is reported to THAT node, not only dispatched locally (where
    /// no waiter exists): otherwise the coordinator waits out the whole
    /// chained deadline (56 s measured against a 10 s ACK deadline,
    /// 2026-08-21; #305). See `hop_forwards`.
    hop_forwards: hop_forwards::HopForwards,
    /// Tensor *results* in flight to their coordinator, each sent as its own
    /// request (`send_tensor_result_as_request`). On an OutboundFailure the
    /// entry names the result that did not arrive — and, where the coordinator
    /// can tell a resend from a stale copy (`features::RESULT_STEP`), carries
    /// the encoded result so it is sent once more (`resend_lost_result`, #113)
    /// instead of leaving the coordinator to wait out its segment deadline.
    pending_tensor_result_outbound: HashMap<OutboundRequestId, tensors::ResultInFlight>,
    /// When each forward served here arrived, for its answer's served time
    /// (#388, `features::SERVED_TIME`). See `served_time`.
    served_since: served_time::ServedSince,
    /// How long this node held each request's decode steps as a hop of a
    /// chain another node coordinates, told to that coordinator when it
    /// cancels the request (#427, `features::HOP_TIMINGS`). See `hop_timings`.
    hop_held: hop_timings::HopHeld,
    /// Results `SWARMLLM_FAULT_RESULT` held back, resent on the sweep tick.
    /// Always empty in production.
    parked_result_resends: Vec<tensors::ParkedResultResend>,
    /// `SWARMLLM_FAULT_RESULT=lose` has already lost its one result.
    result_fault_fired: bool,
    /// Track outbound rr-message sends. Three uses:
    /// 1. Attribute OutboundFailure events to a label for logging.
    /// 2. Stale-sweep: an entry older than its ACK deadline indicates libp2p
    ///    never delivered the message (silent-drop case observed under load —
    ///    neither Response nor OutboundFailure fires).
    /// 3. When the third value is `Some((uuid, deadline_secs))`, the entry
    ///    corresponds to a streaming caller (typically remote-generate fast
    ///    path) whose `streaming_token_txs[uuid]` should be closed on
    ///    stale/failure so the caller fails fast instead of waiting 120s for
    ///    first-token. The deadline is sized for that specific peer at send
    ///    time by `NetworkManager::ack_deadline_secs`, because the ACK is a
    ///    round trip and a fixed one declares a distant peer dead.
    pending_rr_observability: HashMap<OutboundRequestId, PendingRrSend>,
    /// Which signed relayed bodies addressed to this node were taken, so a
    /// relay cannot deliver one twice (FUTURE_WORK #298). Only this loop opens
    /// relayed bodies (`relay.rs`), so it is a plain field.
    relay_replay: crate::crypto::relay_seal::RelayReplayGuard,
    /// Fast-path content tokens this node has already re-sent once after a
    /// `Dropped` response or an `OutboundFailure` (gotcha #438). A re-send
    /// is tracked without a `stream_token` key, so a second failure is left
    /// to the requester's `ResendTokens`. Bounded by periodic clearing.
    resent_stream_tokens: std::collections::HashSet<(uuid::Uuid, u32)>,
    /// This node's bulk point-to-point sends (manifest digests, pulls,
    /// manifests, upload claims) in flight per peer, and those waiting for
    /// room (`bulk_window`): a meeting's burst past the 100 streams a
    /// connection takes dropped a far peer's parts list (2026-12-10).
    bulk_window: bulk_window::BulkWindow<OutboundRequestId>,
    /// When a lost catch-up was last sent again, per peer and kind
    /// (`resend_lost_catch_up`): a parts list sent in pieces fails piece by
    /// piece, and each failure must not re-send the whole list.
    catch_up_resent: std::collections::HashMap<(libp2p::PeerId, &'static str), std::time::Instant>,
    /// Replies on which `SWARMLLM_FAULT_DROP_STREAM_TOKEN` has already fired,
    /// so the fault drops one send per reply and lets the re-send through.
    faulted_stream_tokens: std::collections::HashSet<uuid::Uuid>,
    /// Suppression state for repeated identical rr failures, keyed by
    /// (peer, message label).
    ///
    /// A peer that fails the same way every 30 seconds produces one warning
    /// every 30 seconds forever. Measured 2026-08-04: **1928 identical
    /// `OutboundFailure` warnings over three days**, all to one peer, all
    /// `label="DirectMessage"`, all `Timeout while waiting for a response` —
    /// 247 in a single four-hour window, which was 80% of that node's entire
    /// warning volume.
    ///
    /// That is worse than noise. This project's diagnosis rules turn on being
    /// able to read a log and trust what is and is not in it, and a repeating
    /// line at that rate buries everything else — including the second and
    /// third contributors to whatever is actually wrong.
    ///
    /// The failure is still reported; it is reported *once* per window, with a
    /// count of what it stood in for, which is strictly more information than
    /// the same line 247 times.
    peer_failure_log_suppression: HashMap<(libp2p::PeerId, String), PeerFailureSuppression>,
    /// Holds ResponseChannels for pending tensor forwards, keyed by inference UUID.
    /// Maps ConnectionId → remote Multiaddr for each established connection.
    /// Used by the Identify handler to add only the *connected* address to Kademlia,
    /// not all listen_addrs (which causes redundant connections to the same peer on
    /// different addresses, leading to request_response round-robin routing failures).
    connection_addrs: HashMap<libp2p::swarm::ConnectionId, Multiaddr>,
    /// PeerId → set of DIRECT (non-relay-circuit) connection ids. Populated on
    /// ConnectionEstablished when the remote address is not a `/p2p-circuit`,
    /// cleared on ConnectionClosed. Lets the relay send path (NETWORKING_PLAN
    /// Phase 1) prefer the application-level relay over a flaky relay *circuit*
    /// when the circuit is the only path to a peer — a peer "connected" only via
    /// a circuit still can't reliably round-trip request_response.
    peer_direct_conns:
        HashMap<libp2p::PeerId, std::collections::HashSet<libp2p::swarm::ConnectionId>>,
    /// Maps PeerId → its most recent connection: the remote Multiaddr, which the
    /// Identify handler reads to mark a peer LAN when it is loopback/private (even
    /// if its advertised listen_addrs are empty or public), and the network it
    /// reaches us from, which keys its share of the relayed-body replay memory
    /// (`NetworkManager::admit_relayed`, #299).
    peer_remote_addrs: HashMap<libp2p::PeerId, PeerRemote>,
    /// This node's public addresses that the OWNER (`network.external_addresses`)
    /// or the ROUTER (a UPnP mapping) vouches for — never an AutoNAT
    /// confirmation, which is the word of whichever peer answered the probe
    /// (#656, security review 2026-12-21). The address half of
    /// [`exchange_says_lan`] reads only these.
    vouched_addresses: VouchedAddresses,
    /// Tracks rr_ping send times per OutboundRequestId for RTT measurement.
    /// When the PEX response arrives, RTT is calculated and stored as `latency_ms`
    /// on the peer's PeerInfo, enabling tensor-parallelism group detection.
    ping_sent_times: HashMap<OutboundRequestId, (libp2p::PeerId, std::time::Instant)>,
    shutdown_rx: watch::Receiver<bool>,
    /// Peers to re-dial after a short delay (e.g., mDNS simultaneous-dial race).
    /// Stores (peer_id, address, scheduled_time). Checked every second in the event loop.
    /// Peers to re-dial, with the addresses to try. The address list may be
    /// empty — the dial then goes by peer id alone and the behaviours supply
    /// addresses. See `handle_connection_closed`.
    pending_redial: Vec<(libp2p::PeerId, Vec<Multiaddr>, std::time::Instant)>,
    /// Re-dial attempts spent on peers we have previously been connected to,
    /// with the addresses to keep trying. An entry exists only once
    /// `try_enqueue_redial` has run for that peer, which is what confines the
    /// retry to peers we actually know rather than every failed dial target.
    /// Cleared when a connection to the peer is established.
    redial_attempts: HashMap<libp2p::PeerId, (Vec<Multiaddr>, u32)>,
    /// The node id each registered peer had when its last connection closed,
    /// kept until the peer is reached again. A failed re-dial needs to say
    /// WHICH node's forwards it has just proved undeliverable, and by then the
    /// registry entry — the usual answer — is gone unless the peer was serving
    /// an active pipeline. Bounded alongside `redial_attempts`; entries clear
    /// on reconnect and when the retry budget is spent.
    departed_peer_nodes: HashMap<libp2p::PeerId, crate::types::NodeId>,
    /// Peers that completed libp2p Identify but advertise no `/swarmllm/…`
    /// protocol — i.e. foreign libp2p nodes, not ours. Recorded so the
    /// unregistered-peer re-dial path and PEX both skip them; without it,
    /// declining to register such a peer would leave it being dialled forever
    /// (`handle_connection_closed` re-dials any peer with no registry entry,
    /// on the assumption it disconnected before Identify). See
    /// `identify::peer_speaks_swarmllm`. Capped at `MAX_FOREIGN_PEERS`.
    foreign_peers: std::collections::HashSet<libp2p::PeerId>,
    /// Computers cut off for running a release too far behind
    /// (`swarm_use::cut_off_for`), blocked until the instant named, then let
    /// back to be judged again. Written only by `cut_off_peer`, emptied by
    /// `cut_off_peers_too_far_behind` (the liveness tick); `dial_checked` and
    /// `try_enqueue_redial` skip a peer in it.
    cut_off: HashMap<libp2p::PeerId, std::time::Instant>,
    /// A peer's catch-up that arrived before its Identify was handled, held to
    /// be handed on once it has been (`before_identify`).
    held_until_identified: before_identify::HeldUntilIdentified,
    /// (peer, address) pairs another computer answered at this run, kept out
    /// of the peer cache (#413, `stale_peers`).
    proven_wrong: stale_peers::ProvenWrong,
    /// When each peer was last reached, so one out of reach for an hour leaves
    /// Kademlia's table on its next failed dial (#413, `stale_peers`).
    last_reached: stale_peers::LastReached,
    /// Consecutive request/response failures per peer, with when that peer last
    /// answered anything. Both are reset by any success. See
    /// `MAX_CONSECUTIVE_RR_FAILURES` and `RR_FAILURES_AFTER_SILENCE`.
    rr_failures: HashMap<libp2p::PeerId, (u32, std::time::Instant)>,
    /// S5: Receives model IDs for DHT provider queries from scheduler/auto-manage.
    dht_query_rx: mpsc::Receiver<crate::types::ModelId>,
    /// S5: Maps Kademlia QueryId → ShardId for routing GetProviders results.
    pending_provider_queries: HashMap<libp2p::kad::QueryId, crate::types::ShardId>,
    /// Kademlia lookups for a chained run's next hop this node had no address
    /// for (`NetworkCommand::DialPeer`): QueryId → the peer, dialled with the
    /// addresses the lookup finds. At most `MAX_NEXT_HOP_LOOKUPS`, one per peer.
    next_hop_lookups: HashMap<libp2p::kad::QueryId, libp2p::PeerId>,
    /// Peers this node lost that had a direct internet address, looked up in
    /// the DHT on the liveness tick until they are back (#465,
    /// `lost_peers::LostPeers`), and the lookups in flight: QueryId → the peer.
    lost_peers: lost_peers::LostPeers,
    lost_peer_lookups: HashMap<libp2p::kad::QueryId, libp2p::PeerId>,
    /// Next hops a lookup found no address for, and when: not looked up again
    /// for `NEXT_HOP_MISS_MEMORY` (`commands::NextHopMisses`).
    next_hop_misses: commands::NextHopMisses,
    /// NETWORKING_PLAN Phase 3 — set once this node has registered as a DHT
    /// relay-service provider (only if it forwards relay traffic). Retried each
    /// discovery tick until Kademlia has peers, then latched.
    relay_provider_registered: bool,
    /// The computers holding a reservation here made over this node's own
    /// network — the record the circuit relay server's limiters write (#586,
    /// `relay::RelayAdmission`).
    own_network_reservers: crate::network::relay::OwnNetworkReservers,
    /// Every computer holding a reservation here, whatever its network — kept
    /// from the relay server's events (`relay::after_relay_server_event`) so
    /// one this node stops relaying for is released at once
    /// (`relay::circuits_to_end`).
    reserved_here: std::collections::HashSet<libp2p::PeerId>,
    /// The site each dial under way came from (`dial_checked`), taken when its
    /// connection is established (`PeerLinks`) or fails. Bounded by
    /// `MOST_DIALS_LABELLED`: past it the labels are dropped, never the dials.
    dial_sites: std::collections::HashMap<libp2p::swarm::ConnectionId, &'static str>,
    /// This computer's own interface addresses, as the reservation limiter
    /// compares a computer's address with them (`relay::OwnAddresses`);
    /// written by `refresh_listen_multiaddrs`.
    own_addresses: crate::network::relay::OwnAddresses,
    /// Who this node relayed for at the last one-second check: a change ends
    /// the circuits it no longer carries then, not at the next discovery tick
    /// (security review of #586, 2026-12-12).
    relay_for_seen: crate::network::relay::RelayFor,
    /// What UPnP has done for this node: explains a router that stays silent,
    /// and says whether there is a mapping to hand back at shutdown.
    upnp_watch: upnp_watch::UpnpWatch,
    /// The P2P listeners `run` opened — closed at a clean shutdown so UPnP
    /// hands their port mappings back (see `release_upnp_mappings`).
    p2p_listeners: Vec<libp2p::core::transport::ListenerId>,
    /// NETWORKING_PLAN Phase 3 — the in-flight `get_providers` query for the
    /// relay-service key, so its `GetProviders` results are recognized as relay
    /// discovery (dial the peers) rather than shard-holder resolution.
    pending_relay_provider_query: Option<libp2p::kad::QueryId>,
    /// Aggregate PEX rate limiter: timestamps of recent inbound PEX requests.
    /// Bounded to a sliding window — rejects requests when the budget is exhausted.
    pex_inbound_timestamps: Vec<std::time::Instant>,
    /// Item 8 Phase 2: maps libp2p `OutboundRequestId` (minted on
    /// `send_request`) to the fetcher's `request_id` Uuid. On
    /// `SwarmResponse::PrefixKvData` arrival we pop the mapping, look up
    /// the caller-installed oneshot in `state.pending_prefix_kv_fetches`,
    /// and fulfil it with the payload. On `OutboundFailure` we resolve
    /// with `None`.
    pending_prefix_kv_outbound: HashMap<OutboundRequestId, uuid::Uuid>,
    /// Item 8 Phase 2b: inbound `SwarmRequest::PrefixKvFetch` reply
    /// channels. Manager stashes the `ResponseChannel` here keyed by a
    /// fresh `ticket` Uuid, spawns a task that fetches from the local
    /// worker, and emits `NetworkCommand::DeliverPrefixKvResponse {
    /// ticket, ... }` when the worker replies. Manager pops the stored
    /// channel and sends the response on its substream.
    pending_prefix_kv_inbound: HashMap<
        uuid::Uuid,
        (
            uuid::Uuid,
            std::time::Instant,
            request_response::ResponseChannel<SwarmResponse>,
        ),
    >,
    /// #589: header asks this node is serving, by ticket — the asker's
    /// request id, when it was taken, and the channel the piece goes back on
    /// (`model_header::serve_model_header`). Swept with the prefix-KV ones.
    pending_model_header_inbound: HashMap<
        uuid::Uuid,
        (
            uuid::Uuid,
            std::time::Instant,
            request_response::ResponseChannel<SwarmResponse>,
        ),
    >,
    /// #589: header asks this node sent, libp2p's id → the asker's request id
    /// in `state.models.pending_header_fetches`.
    pending_model_header_outbound: HashMap<OutboundRequestId, uuid::Uuid>,
    /// Inbound shard-transfer reply channels. Manager stashes the
    /// `ResponseChannel` here keyed by a fresh ticket Uuid, spawns a task
    /// that does the disk read + bandwidth-throttle sleep OFF the swarm
    /// event loop (per gotcha #11), and emits
    /// `NetworkCommand::DeliverShardResponse { ticket, ... }` when the
    /// task completes. Manager then pops the stored channel and sends the
    /// response on its substream. Without this indirection a 4 MB chunk
    /// at a 1 Mbps cap would suspend the swarm task for ~32s. The peer is
    /// kept for an answer turned busy at its release (#642): busy goes only
    /// to a downloader that reads it (`answer_part_request_busy`).
    pending_shard_responses: HashMap<
        uuid::Uuid,
        (
            std::time::Instant,
            libp2p::PeerId,
            request_response::ResponseChannel<SwarmResponse>,
        ),
    >,
    /// Item 8 Phase 2b: internal sender used by the manager's own spawned
    /// tasks to push commands back into the event loop (e.g. the
    /// `DeliverPrefixKvResponse` reply after the serving-side worker
    /// IPC completes). Bounded — full queue means the manager is
    /// overloaded; callers (internal tasks) drop their reply rather than
    /// block.
    internal_cmd_tx: mpsc::Sender<NetworkCommand>,
    internal_cmd_rx: mpsc::Receiver<NetworkCommand>,
    /// Tensor sends held back by `SWARMLLM_TEST_TENSOR_DELAY_MS`
    /// ([`commands::test_tensor_delay`]) come back through here once their
    /// delay has passed, and `releasing_delayed` exempts them from a second one.
    /// A test knob: it lets one machine play a link of a chosen round trip.
    delayed_cmd_tx: mpsc::Sender<NetworkCommand>,
    delayed_cmd_rx: mpsc::Receiver<NetworkCommand>,
    releasing_delayed: bool,
    /// What the running arm was handling — the stall line's `command` and
    /// `message` ([`loop_stall::ArmDetail`]); cleared after every arm.
    arm_detail: loop_stall::ArmDetail,
    /// The slowest poll of the swarm past the warning time since the loop last
    /// logged one ([`loop_stall::TimedNext`]).
    slow_swarm_poll: Option<loop_stall::SlowPoll>,
    /// Hash verdicts for peer-served shards, computed on the blocking pool so
    /// a BLAKE3 pass over a whole shard never runs on this loop
    /// (`docs/FUTURE_WORK.md` #108). Its own channel rather than
    /// `internal_cmd_tx` because the verdict carries a `SwarmError` — whether a
    /// failure implicates the sender depends on which error it is — and
    /// `NetworkCommand` lives in the types crate, which cannot name it.
    shard_verdict_tx: mpsc::Sender<requests::ShardVerdict>,
    shard_verdict_rx: mpsc::Receiver<requests::ShardVerdict>,
    /// A received chunk's write, done on the blocking pool so the loop never
    /// waits on the disk (#619), comes back here
    /// (`requests::NetworkManager::write_received_chunk`).
    chunk_written_tx: mpsc::Sender<requests::ChunkWritten>,
    chunk_written_rx: mpsc::Receiver<requests::ChunkWritten>,
    /// The parts with a chunk being written now: their transfer waits on that
    /// write, not on an answer, and is not stranded (`shard_transfer.rs`).
    chunk_writes_in_flight: std::collections::HashSet<crate::types::ShardId>,
}

/// Build the startup error for a failed `listen_on`.
///
/// Two things made the original message useless in the most common case.
/// libp2p's `TransportError::Other` renders its inner error, and for the QUIC
/// transport that can be EMPTY — a node whose port was taken exited with the
/// bare text "Failed to listen on QUIC: " and nothing after the colon
/// (reproduced 2026-07-26 by starting a second node on a port already in use,
/// which is the single most likely way a first-time user fails to start).
///
/// So: never emit an empty detail, and when the port really is occupied, say
/// so in terms the user can act on rather than making them interpret a
/// transport error.
fn listen_failure_message<E: std::fmt::Display + std::fmt::Debug>(
    transport: &str,
    listen_ip: &str,
    port: u16,
    err: &E,
) -> String {
    let detail = {
        let shown = format!("{err}");
        if shown.trim().is_empty() {
            format!("{err:?}")
        } else {
            shown
        }
    };
    if port_is_taken(transport, listen_ip, port) {
        format!(
            "Port {port} is already in use, so this node cannot start. \
             Another SwarmLLM node is most likely already running — stop it first, \
             or start this one on a different port with `--port <number>`. \
             ({transport} listen failed: {detail})"
        )
    } else {
        format!("Failed to listen on {transport} port {port}: {detail}")
    }
}

/// Whether `port` is already bound for the transport that just failed.
///
/// Probes the protocol that actually failed: QUIC runs over UDP, so a QUIC
/// failure must test a UDP bind. Testing both and requiring both to fail —
/// the obvious-looking version — reports nothing in the common case where UDP
/// is taken but TCP is free, which is precisely the QUIC failure this exists
/// to explain.
///
/// Only used to phrase an error that has already occurred, so a false negative
/// costs nothing beyond a less specific message.
fn port_is_taken(transport: &str, listen_ip: &str, port: u16) -> bool {
    use std::net::{TcpListener, UdpSocket};
    let host = if listen_ip.is_empty() {
        "0.0.0.0"
    } else {
        listen_ip
    };
    let addr = format!("{host}:{port}");
    if transport.eq_ignore_ascii_case("quic") {
        UdpSocket::bind(&addr).is_err()
    } else {
        TcpListener::bind(&addr).is_err()
    }
}

impl NetworkManager {
    /// Create a new NetworkManager and initialize the libp2p Swarm.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        shared_state: Arc<SharedState>,
        identity: &Identity,
        config: &Config,
        inbound_rx: mpsc::Receiver<NetworkCommand>,
        self_command_tx: mpsc::Sender<NetworkCommand>,
        outbound_tx: mpsc::Sender<crate::types::AuthenticatedMessage>,
        shutdown_rx: watch::Receiver<bool>,
        acquisition_tx: Option<mpsc::Sender<AcquisitionCommand>>,
        dht_query_rx: mpsc::Receiver<crate::types::ModelId>,
    ) -> Result<Self, SwarmError> {
        let keypair = transport::ed25519_to_libp2p_keypair(identity.signing_key_bytes())?;
        let peer_id = keypair.public().to_peer_id();

        tracing::info!(%peer_id, "Initializing network");

        // The relay server, if this node relays (`relay::server_config_for`).
        let relay_server_config = crate::network::relay::server_config_for(&config.network);

        let keypair_for_behaviour = keypair.clone();
        let relay_cfg = relay_server_config;
        let relay_accepts = crate::network::relay::RelayAdmission {
            gate: {
                let state = shared_state.clone();
                std::sync::Arc::new(move || state.relay_for_now())
            },
            reservers: std::sync::Arc::default(),
            here: std::sync::Arc::new(arc_swap::ArcSwap::from_pointee(Vec::new())),
        };
        let own_network_reservers = relay_accepts.reservers.clone();
        let own_addresses = relay_accepts.here.clone();
        let relay_for_seen = shared_state.relay_for_now();
        let enable_mdns = config.network.enable_mdns;
        let enable_autonat = config.network.enable_autonat;
        let enable_dcutr = config.network.enable_dcutr;
        let enable_upnp = config.network.enable_upnp;
        // Under WSL2 the advice for an unreachable node is Windows' to take
        // (`UpnpVerdict`): NAT mode's safe defaults bind the P2P listener to
        // loopback (`config::network::wsl_network_adaptation`), and mirrored
        // mode hears the router only on a network Windows classes Private.
        let wsl = if !crate::config::network::is_wsl2()
            || crate::config::network::running_in_container()
        {
            upnp_watch::Wsl::No
        } else if config
            .network
            .listen_address
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
        {
            upnp_watch::Wsl::DefaultNetworking
        } else if crate::config::network::wsl_networking_is_mirrored() {
            upnp_watch::Wsl::Mirrored
        } else {
            upnp_watch::Wsl::No
        };
        // Load cached peer count to auto-scale GossipSub mesh parameters.
        // This is the one call that genuinely is a restore from the last
        // session, so it is the one that says so — see `load_peer_cache`.
        // Sized by the PEERS the cache and the bootstrap list name, never by
        // their address count (`discovery::peers_named`, #91 (1b)).
        let mut named = crate::network::peer_cache::load_peer_cache(&shared_state.db);
        let cached_addresses = named.len();
        named.extend(config.network.bootstrap_peers.iter().cloned());
        let known_peers = crate::network::discovery::peers_named(&named);
        if cached_addresses > 0 {
            tracing::info!(
                count = cached_addresses,
                known_peers,
                "Loaded cached peers from last session"
            );
        }
        // The whole builder runs inside `arm` because `with_bandwidth_metrics`
        // borrows the registry for the call that consumes the builder, and the
        // registry lives behind a lock this node keeps so the totals can be
        // read later. See `network::bandwidth`.
        // Where GossipSub's per-topic byte counters land. Its own registry, not
        // the bandwidth one, so the builder's `&mut` borrow above is untouched
        // and the two readings stay independently parseable.
        let gossip_meter = shared_state.metrics.gossip.clone();
        let inference_traffic = shared_state.metrics.inference.clone();
        let direct_traffic = shared_state.metrics.direct_by_kind.clone();
        // Where each substream's bytes are booked to the protocol it
        // negotiated (`network::protocol_traffic`): every connection's muxer
        // is wrapped — yamux through its multiplexer argument (TCP in
        // `swarm_transport`, relayed circuits here), QUIC where it is added —
        // so the rows add up to the totals `with_bandwidth_metrics` counts on
        // the same streams.
        let by_protocol = shared_state.metrics.by_protocol.clone();
        let offline_state = shared_state.clone();
        let swarm = shared_state.metrics.bandwidth.clone().arm(|bw_registry| {
            let swarm = SwarmBuilder::with_existing_identity(keypair)
                .with_tokio()
                // TCP and QUIC, each connection metered by protocol, names
                // resolved, and offline mode's gate outside them all, so no
                // behaviour can dial the internet while it is on (#468) — built
                // in one place, shared with `protocol_traffic`'s known-answer
                // test (`network::transport::swarm_transport`).
                .with_other_transport(|key| {
                    crate::network::transport::swarm_transport(key, by_protocol.clone(), {
                        let state = offline_state;
                        move || {
                            state
                                .credits
                                .offline_mode
                                .load(std::sync::atomic::Ordering::Relaxed)
                        }
                    })
                })
                .map_err(|e| SwarmError::Network(format!("{e}")))?
                .with_relay_client(
                    libp2p::noise::Config::new,
                    crate::network::protocol_traffic::metered_muxer(
                        libp2p::yamux::Config::default,
                        by_protocol,
                    ),
                )
                .map_err(|e| SwarmError::Network(format!("Relay client error: {e}")))?
                // Count the bytes. This is the only phase of the builder where a
                // transport can be wrapped, and it is after every other layer, so
                // what it counts is what actually goes over the link — relay
                // circuits, DNS-resolved dials, QUIC and TCP alike. Read back by
                // `BandwidthMeter::totals`; see that module for why the counting is
                // upstream's and the reading is ours.
                .with_bandwidth_metrics(bw_registry)
                .with_behaviour(|_key, relay_behaviour| {
                    behaviour::build_behaviour(
                        &keypair_for_behaviour,
                        relay_behaviour,
                        relay_cfg.as_ref(),
                        relay_accepts,
                        enable_mdns,
                        enable_autonat,
                        enable_dcutr,
                        enable_upnp,
                        known_peers,
                        Some(&config.network),
                        config
                            .network
                            .effective_max_connections(config.node.contribution.clone()),
                        Some(&gossip_meter),
                        Some(inference_traffic.clone()),
                        Some(direct_traffic.clone()),
                    )
                    .map_err(|e| {
                        Box::new(std::io::Error::other(e.to_string()))
                            as Box<dyn std::error::Error + Send + Sync>
                    })
                })
                .map_err(|e| SwarmError::Network(format!("Behaviour error: {e}")))?
                .with_swarm_config(|c| {
                    c.with_idle_connection_timeout(std::time::Duration::from_secs(
                        IDLE_CONNECTION_TIMEOUT_SECS,
                    ))
                    .with_notify_handler_buffer_size(
                        std::num::NonZeroUsize::new(256).expect("256 > 0"),
                    )
                    // Increase connection→swarm event buffer from default 7 to 64.
                    // With many sub-behaviours (identify, kademlia, gossipsub, mdns),
                    // the default 7-slot buffer fills during post-connect bursts,
                    // blocking the connection task at events.send().await and preventing
                    // it from processing inbound NotifyHandler commands (tensor forwards).
                    .with_per_connection_event_buffer_size(64)
                    // Send a substream's first message WITH its protocol proposal
                    // instead of a round trip later (multistream-select V1Lazy).
                    // Under V1 every substream waits for the listener's confirmation
                    // before any data, and request-response opens one substream per
                    // message — so every token of a split request paid a whole extra
                    // round trip each way (838 ms/token over request-response
                    // against 351 on the persistent stream, 412 ms link,
                    // 2026-09-27). Wire-identical to V1 for the listener: only the
                    // dialer stops waiting, so an older peer needs nothing.
                    // Substrate runs it for every substream and measured request
                    // answer time halved (paritytech/substrate#7606). Protocols
                    // offering several versions (gossipsub) still negotiate in full.
                    // `SWARMLLM_SUBSTREAM_V1=1` restores V1 for an A/B in one binary.
                    .with_substream_upgrade_protocol_override(substream_negotiation())
                })
                .build();
            Ok::<_, SwarmError>(swarm)
        })?;

        let shard_store = ShardStore::new(&config.node.data_dir);
        let (internal_cmd_tx, internal_cmd_rx) = mpsc::channel::<NetworkCommand>(256);
        let (delayed_cmd_tx, delayed_cmd_rx) = mpsc::channel::<NetworkCommand>(1024);
        // One verdict per in-flight shard download, and those are bounded by the
        // download permits — 64 is headroom, not a limit anyone reaches.
        let (shard_verdict_tx, shard_verdict_rx) = mpsc::channel::<requests::ShardVerdict>(64);
        // One write a part at most, and parts in flight are bounded by the
        // pending-request cap: headroom, as above.
        let (chunk_written_tx, chunk_written_rx) = mpsc::channel::<requests::ChunkWritten>(64);

        let reached_before = crate::network::peer_cache::load_reached(&shared_state.db);
        Ok(Self {
            shared_state,
            peer_cache_writer: Default::default(),
            swarm,
            inbound_rx,
            self_command_tx,
            outbound_tx,
            acquisition_tx,
            deferred_broadcasts: Vec::new(),
            shard_store,
            pending_shard_requests: HashMap::new(),
            shard_download_progress: HashMap::new(),
            shard_p2p_retries: HashMap::new(),
            shard_last_progress_at: HashMap::new(),
            shard_busy_holders: HashMap::new(),
            no_part_move_to: HashMap::new(),
            upload_pacer: upload_pacer::UploadPacer::default(),
            peer_to_node: DashMap::new(),
            buffered_gossip: Vec::new(),
            relay_activated: false,
            circuits_awaiting_relay: Default::default(),
            relay_listener: None,
            relay_refusals: 0,
            relay_refused: None,
            seen_candidates: std::collections::HashSet::new(),
            relay_disabled_explained: false,
            last_relay_attempt: None,
            pending_tensor_outbound: HashMap::new(),
            ack_rtt: HashMap::new(),
            forward_receipts: receipts::ForwardReceipts::default(),
            peer_goodput: HashMap::new(),
            hop_forwards: hop_forwards::HopForwards::default(),
            pending_tensor_result_outbound: HashMap::new(),
            served_since: served_time::ServedSince::default(),
            hop_held: hop_timings::HopHeld::default(),
            parked_result_resends: Vec::new(),
            result_fault_fired: false,
            pending_rr_observability: HashMap::new(),
            relay_replay: Default::default(),
            resent_stream_tokens: std::collections::HashSet::new(),
            bulk_window: Default::default(),
            catch_up_resent: std::collections::HashMap::new(),
            faulted_stream_tokens: std::collections::HashSet::new(),
            peer_failure_log_suppression: HashMap::new(),
            connection_addrs: HashMap::new(),
            peer_direct_conns: HashMap::new(),
            peer_remote_addrs: HashMap::new(),
            vouched_addresses: VouchedAddresses::default(),
            ping_sent_times: HashMap::new(),
            shutdown_rx,
            pending_redial: Vec::new(),
            redial_attempts: HashMap::new(),
            departed_peer_nodes: HashMap::new(),
            foreign_peers: std::collections::HashSet::new(),
            cut_off: HashMap::new(),
            held_until_identified: before_identify::HeldUntilIdentified::default(),
            proven_wrong: stale_peers::ProvenWrong::default(),
            // Seeded from when the cache last reached each peer, so a restart
            // gives no dead identity a fresh hour in Kademlia's table (#472).
            last_reached: stale_peers::LastReached::seeded(
                std::time::Instant::now(),
                std::time::SystemTime::now(),
                reached_before,
            ),
            rr_failures: HashMap::new(),
            dht_query_rx,
            pending_provider_queries: HashMap::new(),
            next_hop_lookups: HashMap::new(),
            lost_peers: lost_peers::LostPeers::default(),
            lost_peer_lookups: HashMap::new(),
            next_hop_misses: commands::NextHopMisses::default(),
            relay_provider_registered: false,
            own_network_reservers,
            reserved_here: std::collections::HashSet::new(),
            dial_sites: std::collections::HashMap::new(),
            own_addresses,
            relay_for_seen,
            upnp_watch: upnp_watch::UpnpWatch::new(enable_upnp, wsl, std::time::Instant::now()),
            p2p_listeners: Vec::new(),
            pending_relay_provider_query: None,
            pending_prefix_kv_outbound: HashMap::new(),
            pending_prefix_kv_inbound: HashMap::new(),
            pending_model_header_inbound: HashMap::new(),
            pending_model_header_outbound: HashMap::new(),
            pending_shard_responses: HashMap::new(),
            internal_cmd_tx,
            internal_cmd_rx,
            delayed_cmd_tx,
            delayed_cmd_rx,
            releasing_delayed: false,
            arm_detail: loop_stall::ArmDetail::default(),
            slow_swarm_poll: None,
            shard_verdict_tx,
            shard_verdict_rx,
            chunk_written_tx,
            chunk_written_rx,
            chunk_writes_in_flight: std::collections::HashSet::new(),
            // Pre-allocate at the rate-limit cap so the Vec never grows past
            // PEX_MAX_PER_WINDOW (R93 — capacity creep otherwise persists
            // across bursts).
            pex_inbound_timestamps: Vec::with_capacity(PEX_MAX_PER_WINDOW),
        })
    }

    /// Resolve a PeerId to a NodeId using the peer_to_node mapping.
    fn peer_to_node_id(&self, peer: &libp2p::PeerId) -> Option<crate::types::NodeId> {
        self.peer_to_node.get(peer).map(|r| r.value().clone())
    }

    /// Refresh `last_seen` on any inbound request/response traffic. Health monitor
    /// evicts peers at PING_INTERVAL × MAX_MISSED_PINGS (90s) of silence. On slow
    /// transports (e.g. WSL2 QUIC substream negotiation at 14–25s) PEX replies can
    /// arrive successfully but after specific dispatch handlers already declared
    /// the peer stale. Any rr activity proves liveness — treat it as a heartbeat.
    /// Record an rr failure and decide whether it should be logged now.
    ///
    /// See `peer_failure_log_suppression` for why this exists: one peer failing
    /// identically every 30s produced 1928 warnings in three days and drowned
    /// everything else in that node's log.
    pub(super) fn observe_repeated_peer_failure(
        &mut self,
        peer: libp2p::PeerId,
        label: &str,
    ) -> PeerFailureLog {
        let now = std::time::Instant::now();
        if self.peer_failure_log_suppression.len() >= MAX_PEER_FAILURE_SUPPRESSION_ENTRIES {
            // Losing this state costs at most one extra line per pair, so a
            // wholesale clear is a fine way to stay bounded under peer churn.
            self.peer_failure_log_suppression.clear();
        }
        match self
            .peer_failure_log_suppression
            .get_mut(&(peer, label.to_string()))
        {
            Some(state) => state.observe(now, PEER_FAILURE_LOG_WINDOW),
            None => {
                // First failure of this shape — always say so immediately.
                self.peer_failure_log_suppression.insert(
                    (peer, label.to_string()),
                    PeerFailureSuppression {
                        last_logged: now,
                        suppressed: 0,
                    },
                );
                PeerFailureLog::Emit { suppressed: 0 }
            }
        }
    }

    fn refresh_peer_last_seen(&self, peer: &libp2p::PeerId) {
        if let Some(node_id) = self.peer_to_node.get(peer) {
            if let Some(mut peer_info) = self.shared_state.peer_registry.get_mut(&*node_id) {
                peer_info.last_seen = chrono::Utc::now();
            }
        }
    }

    /// Send a SwarmMessage to the dispatcher with transport-authenticated sender.
    ///
    /// A peer whose Identify has not been handled yet has no NodeId here, so
    /// its catch-up is HELD and handed on by the Identify handler
    /// (`before_identify`) instead of reaching the dispatcher with no sender —
    /// where it was dropped. Anything else from such a peer goes on as before.
    #[allow(clippy::result_large_err)]
    fn dispatch_authenticated(
        &mut self,
        sender_peer: Option<&libp2p::PeerId>,
        msg: SwarmMessage,
    ) -> Result<(), mpsc::error::TrySendError<crate::types::AuthenticatedMessage>> {
        let sender = sender_peer.and_then(|p| self.peer_to_node_id(p));
        let msg = match (sender_peer, &sender) {
            (Some(peer), None) => {
                let network = self.peer_remote_addrs.get(peer).map(|remote| remote.group);
                match self.held_until_identified.hold(
                    *peer,
                    network,
                    msg,
                    std::time::Instant::now(),
                ) {
                    None => {
                        tracing::debug!(
                            %peer,
                            "Holding a message that arrived before the peer's Identify"
                        );
                        return Ok(());
                    }
                    Some(msg) => msg,
                }
            }
            _ => msg,
        };
        self.dispatch_authenticated_as(sender, msg)
    }

    /// Hand on what `peer` sent before its Identify, now that the Identify
    /// handler has mapped it to `node` and counted it connected — in the
    /// order it came, with its sender.
    fn release_held_until_identified(
        &mut self,
        peer: &libp2p::PeerId,
        node: &crate::types::NodeId,
    ) {
        let held = self.held_until_identified.release(peer);
        if held.is_empty() {
            return;
        }
        tracing::debug!(
            %peer,
            node = %node,
            messages = held.len(),
            "Handing on the messages that arrived before the peer's Identify"
        );
        for msg in held {
            if let Err(e) = self.dispatch_authenticated_as(Some(node.clone()), msg) {
                tracing::warn!(%peer, error = %e, "Could not hand on a message held for Identify");
            }
        }
    }

    /// Inject a message into the dispatch feed with an EXPLICIT logical sender.
    /// Used by the relay-unwrap path (NETWORKING_PLAN Phase 1): an inner message
    /// extracted from a `RelayedEnvelope` is dispatched as though `origin` sent
    /// it directly, even though the transport-authenticated sender was the
    /// relay. All the dispatch handlers' "requires authenticated sender" gates
    /// then see `origin`, exactly as a direct send would.
    #[allow(clippy::result_large_err)]
    fn dispatch_authenticated_as(
        &self,
        sender: Option<crate::types::NodeId>,
        msg: SwarmMessage,
    ) -> Result<(), mpsc::error::TrySendError<crate::types::AuthenticatedMessage>> {
        self.outbound_tx
            .try_send(crate::types::AuthenticatedMessage {
                sender,
                message: msg,
                // Both callers are point-to-point: an inbound request-response
                // message, or the inner message of a relayed envelope.
                transport: crate::types::MessageTransport::Direct,
            })
    }

    /// Decode peer ID bytes; logs and returns None on failure.
    /// Used by `tensors.rs`, `commands.rs`, and `shard_transfer.rs` —
    /// keeping it on the parent so the call sites read uniformly as
    /// `Self::resolve_peer_id(...)` regardless of which sibling file they're in.
    fn resolve_peer_id(bytes: &[u8], label: &str) -> Option<libp2p::PeerId> {
        match libp2p::PeerId::from_bytes(bytes) {
            Ok(id) => Some(id),
            Err(e) => {
                tracing::warn!(error = %e, label, "Invalid peer ID bytes");
                None
            }
        }
    }

    /// Send an error LayerResult to the pipeline for a failed tensor forward.
    /// Whether a forward for `inference_uuid` that was sent at `sent_at` has
    /// since been RE-SENT — i.e. a newer forward for the same request is still
    /// pending. A failure of the older one then belongs to an abandoned
    /// attempt and must NOT be reported to the pipeline as the request's
    /// result: the waiter is the new attempt's, and
    /// `resolve_pending_layer_result`'s awaiting-node check cannot tell two
    /// forwards to the SAME node apart (a chained run re-run unchained, or a
    /// failover that kept the holder). Observed 2026-08-21: the re-sent
    /// forward replaced the remote's stored channel for this request id, the
    /// old substream reset, and the fresh attempt "failed" 1 ms after it was
    /// sent — it had consumed the old forward's error (gotcha #229's shape).
    fn tensor_forward_is_superseded(
        &self,
        inference_uuid: uuid::Uuid,
        step: crate::types::ResultStep,
        sent_at: std::time::Instant,
    ) -> bool {
        self.pending_tensor_outbound
            .values()
            .any(|f| f.is_a_newer_attempt_at(inference_uuid, step, sent_at))
    }

    /// The receipt-ACK deadline for a forward to `peer`, or `None` if the peer
    /// does not advertise `features::FORWARD_ACK` (it answers only with the
    /// result, which may legitimately take minutes). Scaled from the peer's
    /// measured round trip the same way streaming ACKs are.
    /// Is there a standby this request could actually fail over to?
    ///
    /// The receipt-ACK fast-fail is only worth doing when the answer is yes —
    /// see the call site. Absence of the pipeline entry is treated as "yes" so
    /// the previous behaviour stands for anything that is not a coordinator-side
    /// distributed request (a chain hop, say), rather than silently disabling
    /// the fast-fail for paths this check cannot see.
    ///
    /// Asks about the SEGMENT this peer is serving, not the request as a whole:
    /// standbys are chosen per segment, so a plan reporting `standbys=1` can
    /// have four segments with no backup at all, and abandoning a peer serving
    /// one of those buys nothing. See `scheduler::peer_segment_has_standby`.
    fn request_has_standby(&self, request_id: &uuid::Uuid, peer: &libp2p::PeerId) -> bool {
        let Some(assignment) = self.shared_state.active_pipelines.get(request_id) else {
            // Absence counts as yes — paths this check cannot see keep the
            // behaviour they had before the gate existed.
            return true;
        };
        let Some(node_id) = self.peer_to_node.get(peer).map(|r| r.clone()) else {
            // Cannot place the peer in the plan; fall back to the whole-request
            // question rather than guessing.
            return !assignment.standbys.is_empty();
        };
        crate::inference::scheduler::peer_segment_has_standby(
            &assignment.segments,
            &assignment.standbys,
            &node_id,
        )
    }

    fn forward_ack_deadline_secs(
        &self,
        peer: &libp2p::PeerId,
        activation_bytes: usize,
    ) -> Option<u64> {
        let node_id = self.peer_to_node.get(peer).map(|r| r.clone())?;
        let (features, rtt) = {
            let p = self.shared_state.peer_registry.get(&node_id)?;
            (
                p.capability.as_ref().map(|c| c.features).unwrap_or(0),
                p.latency_ms.unwrap_or(0),
            )
        };
        if !swarmllm_types::node::features::supports(
            features,
            swarmllm_types::node::features::FORWARD_ACK,
        ) {
            return None;
        }
        // What this peer's acknowledgements have ACTUALLY cost, when we have
        // measured any. The ping-derived figure is the fallback for a peer we
        // have not yet forwarded to.
        // Plus the time the payload itself takes to arrive: an acknowledgement
        // is sent on receipt of the WHOLE message, and a prompt pass is tens
        // of megabytes where a decode step is a few KB (see
        // `tensors::ack_deadline_with_payload`).
        let base = self
            .ack_rtt
            .get(peer)
            .and_then(|e| e.deadline_secs())
            .unwrap_or_else(|| tensors::ack_deadline_from_rtt(rtt));
        Some(tensors::ack_deadline_with_payload(base, activation_bytes))
    }

    /// Fail a forward this node sent to `peer`: the error answers the
    /// forward's `step` — a streamed wait is found by its number, and an
    /// unnamed failure reached no one (#303's shape) — and is taken in as if
    /// `peer` had sent it, so on a chain hop it goes on to the coordinator
    /// ([`Self::dispatch_layer_result`]).
    fn fail_tensor_forward(
        &mut self,
        request_id: uuid::Uuid,
        peer: &libp2p::PeerId,
        reason: String,
        step: crate::types::ResultStep,
    ) {
        let error_result =
            crate::types::LayerResult::error(request_id, reason).answering_step(step);
        let failed = self
            .peer_to_node_id(peer)
            .or_else(|| crate::network::transport::peer_id_to_node_id(peer));
        if let Err(e) = self.dispatch_layer_result(failed, error_result) {
            tracing::warn!(error = %e, "Failed to send error LayerResult to pipeline");
        }
    }

    /// Take in a `LayerResult` — from a peer, a relayed one from its proven
    /// origin, or a failure this node manufactured about a forward it sent.
    /// Every one passes here, so a chain hop passes on a failure of the
    /// forward it handed on wherever that failure arises (`hop_forwards`,
    /// #305). The local dispatch stays: on a coordinator it IS the waiter, and
    /// on a hop it finds none, harmlessly.
    #[allow(clippy::result_large_err)]
    fn dispatch_layer_result(
        &mut self,
        sender: Option<crate::types::NodeId>,
        result: crate::types::LayerResult,
    ) -> Result<(), mpsc::error::TrySendError<crate::types::AuthenticatedMessage>> {
        if let Some(split) = result
            .answers_step
            .and_then(|step| self.forward_receipts.take(result.request_id, step))
        {
            tracing::debug!(
                request_id = %result.request_id,
                acked_by = %split.acked_by,
                answered_by = %sender.as_ref().map(|n| n.to_string()).unwrap_or_default(),
                bytes = split.bytes,
                ack_ms = split.ack_ms.round() as u64,
                answer_ms = split.answer_ms.round() as u64,
                after_receipt_ms = split.after_receipt_ms().round() as u64,
                "DIAG: a forward's round trip, split at its receipt"
            );
        }
        if crate::inference::pipeline::resends_a_lost_forward() {
            let now = std::time::Instant::now();
            if let Some((to, forward)) =
                self.hop_forwards
                    .take_the_lost(sender.as_ref(), &result, now)
            {
                tracing::info!(
                    request_id = %result.request_id,
                    stream_seq = ?forward.stream_seq,
                    reason = ?result.finish_reason,
                    "DIAG: chained hop — a check lost on the way to the next hop is handed on again"
                );
                self.send_tensor(to, forward, /*again*/ true);
                return Ok(());
            }
        }
        if let Some((hop, report)) = self
            .hop_forwards
            .take_onward_failure(sender.as_ref(), &result)
        {
            let reason = match &report.finish_reason {
                Some(crate::types::NetworkFinishReason::Error(r)) => r.as_str(),
                _ => "",
            };
            match self.shared_state.resolve_peer_id_bytes(&hop.coordinator) {
                Some(bytes) => {
                    tracing::warn!(
                        request_id = %result.request_id,
                        coordinator = %hop.coordinator,
                        onward = %hop.onward,
                        reason,
                        "DIAG: chained hop — passing the next hop's failure to the coordinator"
                    );
                    self.handle_send_tensor_result(bytes, report);
                }
                None => tracing::warn!(
                    request_id = %result.request_id,
                    coordinator = %hop.coordinator,
                    reason,
                    "DIAG: chained hop — the forward it handed on failed, and the coordinator \
                     cannot be reached to be told"
                ),
            }
        }
        self.dispatch_authenticated_as(sender, SwarmMessage::LayerResult(result))
    }

    /// Say why UPnP has not made this node reachable — once, when the router
    /// has stayed silent (`upnp_watch`). A refused mapping is otherwise said
    /// only at libp2p's `debug` level, and a tester read that silence as "this
    /// computer cannot do UPnP" for days (2026-10-08).
    fn explain_a_silent_router(&mut self) {
        // Every tick, so a router that stays silent reads `Refused` once the
        // quiet period is over.
        self.publish_upnp_verdict();
        let reachable = self
            .shared_state
            .publicly_reachable
            .load(std::sync::atomic::Ordering::Relaxed);
        if !self
            .upnp_watch
            .silence_to_explain(std::time::Instant::now(), reachable)
        {
            return;
        }
        let port = self.shared_state.config.node.listen_port;
        let message = upnp_watch::refused_mapping_message(port, p2p_tcp_port(port));
        tracing::info!("{message}");
        self.shared_state
            .emit_activity(crate::daemon::state::ActivityEvent::new(
                "network",
                "upnp_refused",
                message,
            ));
    }

    /// Tell the dashboard what stands between this node and a direct
    /// connection ([`UpnpVerdict`]): after every UPnP event and on the
    /// discovery tick. Written only here, read only by
    /// `SharedState::reachability_json`.
    pub(super) fn publish_upnp_verdict(&self) {
        *self.shared_state.metrics.upnp_verdict.lock() =
            self.upnp_watch.verdict(std::time::Instant::now());
    }

    /// Hand this node's port mappings back to the router on a clean shutdown.
    ///
    /// A mapping is leased for an hour and renewed every half hour, so a node
    /// that simply stopped kept its ports on the router for up to an hour — and
    /// another node behind the same router, waiting for them, could not have
    /// them: a tester's second node was mapped ~40 min after the first one was
    /// stopped (2026-10-08). Closing the P2P listeners is what makes
    /// libp2p-upnp remove their mappings, and the network has to keep running
    /// for the router's answer. Bounded, and only when there is a mapping.
    async fn release_upnp_mappings(&mut self) {
        if !self.upnp_watch.holds_a_mapping() {
            return;
        }
        for listener in std::mem::take(&mut self.p2p_listeners) {
            self.swarm.remove_listener(listener);
        }
        let asked = tokio::time::Instant::now();
        let holds = |swarm: &Swarm<SwarmBehaviour>| {
            let upnp = swarm.behaviour().upnp.as_ref();
            upnp.is_some_and(|upnp| upnp.has_mappings())
        };
        while holds(&self.swarm) && asked.elapsed() < upnp_watch::UPNP_RELEASE_WAIT {
            // The router's answer is no event: look again every few milliseconds.
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(20),
                self.swarm.select_next_some(),
            )
            .await;
        }
        tracing::info!(
            waited_ms = asked.elapsed().as_millis() as u64,
            unanswered = holds(&self.swarm),
            "UPnP: asked the router to release this node's port mappings"
        );
    }

    /// Close every connection this node holds, wait at most
    /// `update_restart::CLOSE_CONNECTIONS_WITHIN` for each to report closed,
    /// then give quinn's connection drivers `CLOSE_FRAMES_FLUSH` to send the
    /// close frames (2026-11-05). Before a restart into an update
    /// (`update_restart::CloseBeforeRestart`) and at a stop: a QUIC peer is told
    /// nothing otherwise and holds the dead connection until its idle timeout,
    /// and a node that restarted meanwhile reconnected beside it.
    ///
    /// Before a restart the closes are handled like any other event, so the
    /// registry is right if the exec fails and the node runs on (its peers and
    /// its discovery tick re-dial). At a stop they are only waited for: the
    /// loop is ending, and the subsystems the handlers talk to are stopping.
    async fn close_every_connection(&mut self, closing: Closing) {
        let peers: Vec<libp2p::PeerId> = self.swarm.connected_peers().copied().collect();
        if peers.is_empty() {
            return;
        }
        for peer in &peers {
            let _ = self.swarm.disconnect_peer_id(*peer);
        }
        let deadline =
            tokio::time::Instant::now() + crate::update_restart::CLOSE_CONNECTIONS_WITHIN;
        while self.swarm.connected_peers().next().is_some() {
            let Ok(event) = tokio::time::timeout_at(deadline, self.swarm.select_next_some()).await
            else {
                break;
            };
            if closing == Closing::BeforeRestart {
                self.handle_swarm_event(event).await;
            }
        }
        let still_open = self.swarm.connected_peers().count();
        tracing::info!(
            target: "swarmllm::network::manager",
            computers = peers.len(),
            still_open,
            ?closing,
            "Closed this node's connections so other computers drop it now, not at their timeout"
        );
        tokio::time::sleep(crate::update_restart::CLOSE_FRAMES_FLUSH).await;
    }

    /// Start the network manager event loop. Listens for inbound libp2p
    /// `SwarmEvent`s, daemon `NetworkCommand`s, internal commands, and
    /// `dht_query_rx` model IDs, dispatching each to the appropriate
    /// per-protocol handler in the sibling modules (events.rs, requests.rs,
    /// identify.rs, connections.rs, commands.rs, dht.rs, tensors.rs,
    /// shard_transfer.rs). Returns when the shutdown signal fires or the
    /// inbound channel closes.
    pub async fn run(mut self) -> Result<(), SwarmError> {
        let config = self.shared_state.config.clone();
        let port = config.node.listen_port;

        // Listen on QUIC and TCP
        // TCP P2P uses port+10 to avoid conflicting with the HTTP API server on the same TCP port.
        let listen_ip = &config.network.listen_address;
        let tcp_port = p2p_tcp_port(port);
        let tcp_addr: Multiaddr = format!("/ip4/{listen_ip}/tcp/{tcp_port}")
            .parse()
            .map_err(|e| SwarmError::Network(format!("Invalid TCP address: {e}")))?;

        if config.network.enable_quic {
            let quic_addr: Multiaddr = format!("/ip4/{listen_ip}/udp/{port}/quic-v1")
                .parse()
                .map_err(|e| SwarmError::Network(format!("Invalid QUIC address: {e}")))?;
            let quic = self.swarm.listen_on(quic_addr.clone()).map_err(|e| {
                SwarmError::Network(listen_failure_message("QUIC", listen_ip, port, &e))
            })?;
            self.p2p_listeners.push(quic);

            match self.swarm.listen_on(tcp_addr.clone()) {
                Ok(tcp) => {
                    self.p2p_listeners.push(tcp);
                    tracing::info!(%quic_addr, %tcp_addr, "Listening for P2P connections")
                }
                Err(e) => {
                    tracing::warn!(%quic_addr, error = %e, "TCP listen unavailable, using QUIC only");
                }
            }
        } else {
            let tcp = self.swarm.listen_on(tcp_addr.clone()).map_err(|e| {
                SwarmError::Network(listen_failure_message("TCP", listen_ip, tcp_port, &e))
            })?;
            self.p2p_listeners.push(tcp);
            tracing::info!(%tcp_addr, "Listening for P2P connections (QUIC disabled)");
        }

        // Manual external-address override: a node that already knows how it is
        // reachable from the internet — a port-forwarded box, a VPS, or a
        // dynamic-DNS anchor — declares it via `network.external_addresses`.
        // Confirm each with the swarm so it flows into identify, the DHT, and
        // every invite code this node mints. List both transports (TCP + QUIC)
        // to advertise a readable DNS name over each. Load-bearing path for a
        // self-hosted anchor node behind CGNAT-free hosting.
        for ext in &config.network.external_addresses.0 {
            let ext = ext.trim();
            if ext.is_empty() {
                continue;
            }
            match ext.parse::<Multiaddr>() {
                Ok(mut maddr) => {
                    // The swarm tracks external addresses without our own peer
                    // id; strip a trailing /p2p if the user added one.
                    if matches!(
                        maddr.iter().last(),
                        Some(libp2p::multiaddr::Protocol::P2p(_))
                    ) {
                        maddr.pop();
                    }
                    self.swarm.add_external_address(maddr.clone());
                    self.vouched_addresses.vouch(maddr.clone());
                    tracing::info!(%maddr, "Declared external address from config (network.external_addresses)");
                }
                Err(e) => {
                    tracing::warn!(
                        external_address = %ext,
                        error = %e,
                        "network.external_addresses entry is not a valid multiaddr — ignoring. \
                         Expected e.g. /dns4/anchor.example.net/tcp/8810 or /ip4/203.0.113.5/tcp/8810"
                    );
                }
            }
        }

        // listen_on returns before NewListenAddr fires (the listener task hasn't
        // finished binding the socket yet), so the listen_multiaddrs snapshot
        // stays empty until the event loop pumps. NewListenAddr will refresh
        // again with the bound address shortly — but if an invite code is
        // minted in that tiny window we'd hand out an empty address list. Seed
        // the snapshot now from the swarm's known listeners; usually still
        // empty here, but the cost is one ArcSwap store.
        self.refresh_listen_multiaddrs();

        // Subscribe to GossipSub topics
        discovery::subscribe_topics(
            &mut self.swarm,
            self.shared_state
                .config
                .network
                .gossip_network_id
                .as_deref(),
        )?;

        // Persistent pipeline stream: obtain a Control, register the protocol
        // acceptor, publish the client to SharedState, and spawn the accept
        // loop. Off-switch is `config.inference.persistent_pipeline_stream`,
        // enforced at the call site in `forward_through_segments` — the
        // protocol always registers so remote peers can connect regardless of
        // who flipped the flag first.
        {
            let mut control = self.swarm.behaviour().pipeline_stream.new_control();
            let incoming = control
                .accept(libp2p::StreamProtocol::new(
                    crate::network::pipeline_stream::PROTOCOL_PIPELINE,
                ))
                .map_err(|e| SwarmError::Network(format!("pipeline_stream accept: {e}")))?;
            let client = std::sync::Arc::new(
                crate::network::pipeline_stream::PipelineStreamClient::new(control),
            );
            if self
                .shared_state
                .pipeline_stream_client
                .set(client)
                .is_err()
            {
                tracing::warn!("pipeline_stream_client already set — ignoring");
            }
            crate::network::pipeline_stream::spawn_accept_loop(
                incoming,
                self.shared_state.clone(),
                self.outbound_tx.clone(),
                self.shutdown_rx.clone(),
            );
            tracing::info!(
                protocol = crate::network::pipeline_stream::PROTOCOL_PIPELINE,
                "pipeline_stream behaviour armed"
            );
        }
        // Each QUIC connection's packet losses, logged beside the decode rounds
        // they are read against (FUTURE_WORK #642).
        crate::network::quic_loss::spawn_loss_log(self.shutdown_rx.clone());

        // Layer 2: Load cached peers from last session and dial them. Offline
        // mode is read from the switch, not the boot snapshot: the Dashboard's
        // "Local network only" is kept in `node_modes`, which wins at boot over
        // `config.toml` (#564).
        let offline_at_start = self
            .shared_state
            .credits
            .offline_mode
            .load(std::sync::atomic::Ordering::Relaxed);
        if offline_at_start {
            tracing::info!(
                "Offline LAN mode — skipping bootstrap peers and peer cache, mDNS discovery only"
            );
        } else {
            let cached_peers = self.dialable_peer_cache();
            if !cached_peers.is_empty() {
                let cached_count = self.dial_bootstrap_peers(&cached_peers);
                if cached_count > 0 {
                    tracing::info!(
                        count = cached_count,
                        "Dialing cached peers from last session"
                    );
                }
            }

            // Bootstrap with configured peers
            let bootstrap_count = self.dial_bootstrap_peers(&config.network.bootstrap_peers);
            if bootstrap_count > 0 || !cached_peers.is_empty() {
                discovery::trigger_bootstrap(&mut self.swarm)?;
            }

            // Loopback probe: find same-host peers, which mDNS cannot on WSL2.
            // Cheap — only fires a handful of TCP dials on 127.0.0.1.
            // ⚠ UNCONDITIONAL: it runs whatever the peer cache, bootstrap list
            // or `enable_mdns` say (an earlier comment here claimed otherwise),
            // and it covers the 8800/8900/… bases — so NO same-host node is
            // isolated from another, and peer exchange then shares whatever
            // either knows. `examples/split_rig.sh` refuses to run beside any
            // other SwarmLLM process for this reason (gotcha #708).
            discovery::probe_loopback_peers(
                &mut self.swarm,
                self.shared_state.config.node.listen_port,
            );
        }

        // Periodic discovery timer
        let mut discovery_interval = tokio::time::interval(discovery::DISCOVERY_INTERVAL);
        discovery_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Periodic peer cache save timer (every 5 minutes)
        let mut peer_cache_interval = tokio::time::interval(discovery::PEER_CACHE_SAVE_INTERVAL);
        peer_cache_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Periodic send_request health check via PeerExchangeRequest.
        // Keeps the outbound queue nearly empty so tensor forwards get immediate service.
        let mut rr_ping_interval =
            tokio::time::interval(std::time::Duration::from_secs(RR_PING_INTERVAL_SECS));
        rr_ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut rr_ping_seq: u64 = 0;

        // Periodic stale tensor forward cleanup — catches requests that are silently dropped
        // by libp2p (no OutboundFailure event) due to stale ConnectionIds or handler starvation.
        let mut stale_tensor_interval =
            tokio::time::interval(std::time::Duration::from_secs(STALE_TENSOR_CLEANUP_SECS));
        stale_tensor_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Periodic redial check — processes pending_redial queue for peers that failed
        // initial connection (e.g., mDNS simultaneous-dial race).
        let mut redial_interval =
            tokio::time::interval(std::time::Duration::from_secs(REDIAL_CHECK_INTERVAL_SECS));
        redial_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Kademlia bootstrap backoff — retries at 10s, 30s, 60s, 120s after a
        // no-peers startup instead of waiting the full 300s discovery tick.
        // `bootstrap_backoff_secs` is the next retry delay; resets to 10s once
        // any peer connects. Works in tandem with the loopback probe and
        // discovery_interval.
        let backoff_schedule: [u64; 4] = [10, 30, 60, 120];
        let mut backoff_idx: usize = 0;
        let mut bootstrap_retry_deadline: Option<std::time::Instant> = if offline_at_start {
            None
        } else {
            Some(std::time::Instant::now() + std::time::Duration::from_secs(backoff_schedule[0]))
        };
        let mut offline_edge = connections::OfflineEdge::starting(offline_at_start);
        let mut bootstrap_retry_interval =
            tokio::time::interval(std::time::Duration::from_secs(BOOTSTRAP_POLL_INTERVAL_SECS));
        bootstrap_retry_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // "No peers" WARN loop — surfaces the "node is running but totally
        // isolated" state (happens on fresh WSL2 installs with mDNS disabled
        // and no bootstrap peers configured). Fires every 30s while
        // connected_peers == 0.
        let mut no_peers_interval = tokio::time::interval_at(
            tokio::time::Instant::now()
                + std::time::Duration::from_secs(NO_PEERS_WARN_INTERVAL_SECS),
            std::time::Duration::from_secs(NO_PEERS_WARN_INTERVAL_SECS),
        );
        no_peers_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let startup_instant = std::time::Instant::now();

        // Liveness heartbeat — every 30s, refresh `last_seen` on every peer
        // libp2p still reports as connected. The HealthMonitor evicts peers at
        // 90s of silence, but rr_ping fires every 120s — so a peer with no
        // other inbound traffic in its first 90s would be evicted while still
        // having a live TCP/QUIC connection (especially on WSL2 where QUIC
        // substream negotiation is slow). This tick is the floor.
        let mut liveness_interval =
            tokio::time::interval(std::time::Duration::from_secs(LIVENESS_INTERVAL_SECS));
        liveness_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        tracing::info!(
            target: "swarmllm::network::manager",
            port = self.shared_state.config.node.listen_port,
            "NetworkManager running"
        );

        // A restart into an update is answered only while this loop runs.
        let shared = self.shared_state.clone();
        let close_before_restart = &shared.events.close_before_restart;
        let _answering_close = close_before_restart.listen();

        // Set as the first statement of every `select!` arm below; read after it.
        let mut arm_started: loop_stall::ArmStart;
        let mut last_arm: std::borrow::Cow<'static, str>;
        loop {
            tokio::select! {
                // Shutdown signal
                _ = self.shutdown_rx.changed() => {
                    last_arm = "shutdown".into();
                    arm_started = loop_stall::ArmStart::now();
                    if *self.shutdown_rx.borrow() {
                        // Waited for: the cache is what the next start dials.
                        // Saved BEFORE the close, which empties the connected
                        // peers the cache puts first.
                        let _ = self.save_peer_cache().await;
                        tracing::info!(target: "swarmllm::network::manager", "NetworkManager shutting down");
                        self.close_every_connection(Closing::AtStop).await;
                        self.release_upnp_mappings().await;
                        break;
                    }
                }
                // A restart into an update asks every connection to close
                // first (`update_restart::CloseBeforeRestart`). A deliberate
                // wait of at most ~1.2 s right before the process is replaced,
                // so it skips the stall tripwire below.
                _ = close_before_restart.asked() => {
                    self.close_every_connection(Closing::BeforeRestart).await;
                    close_before_restart.closed();
                    continue;
                }
                // Periodic discovery — skip when tensor forwards are in-flight to avoid
                // Kademlia event bursts that create back-pressure in the connection task's
                // event channel, delaying NotifyHandler delivery for tensor forwards.
                _ = discovery_interval.tick() => {
                    last_arm = "discovery_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    // Whatever else the tick skips: ending a circuit this node
                    // no longer carries costs a walk of the open circuits.
                    self.end_circuits_it_no_longer_relays();
                    if !self.pending_tensor_outbound.is_empty() {
                        tracing::debug!(
                            pending = self.pending_tensor_outbound.len(),
                            "Skipping discovery tick — tensor forwards pending"
                        );
                    } else if self.shared_state.credits.offline_mode.load(std::sync::atomic::Ordering::Relaxed) {
                        // Offline mode: skip bootstrap/cache redials, rely on mDNS only
                    } else {
                        tracing::debug!("Discovery tick");
                        self.explain_a_silent_router();
                        // No routing-table refresh here: libp2p runs its own
                        // (`behaviour::KAD_REFRESH_SECS`), and a second one
                        // every tick only pushed its timer back while peers
                        // answered ~5 lookups each (FUTURE_WORK #91 (2h)).
                        // Re-dial cached peers that we're not currently connected to.
                        // This handles peers that went offline and came back.
                        let cached = self.dialable_peer_cache();
                        if !cached.is_empty() {
                            let _ = self.dial_bootstrap_peers(&cached);
                        }
                        // NETWORKING_PLAN Phase 3 — DHT relay discovery.
                        // Register ourselves as a relay provider (once Kademlia
                        // has peers), and — when short on relay connections —
                        // query the DHT for more relays to dial, so the relay
                        // role decentralizes past the bootstrap anchor.
                        // And withdraw it when this node stops relaying, or
                        // peers keep finding a relay that refuses them.
                        let relaying = self.is_relay_forwarder();
                        if relaying && !self.relay_provider_registered {
                            self.relay_provider_registered =
                                discovery::start_providing_relay_service(&mut self.swarm);
                        } else if !relaying && self.relay_provider_registered {
                            discovery::stop_providing_relay_service(&mut self.swarm);
                            self.relay_provider_registered = false;
                        }
                        if self.count_connected_relays() < MIN_RELAY_CONNECTIONS {
                            self.pending_relay_provider_query =
                                Some(discovery::query_relay_providers(&mut self.swarm));
                        }
                    }
                    self.update_peer_count();
                }
                // Periodic peer cache save
                _ = peer_cache_interval.tick() => {
                    last_arm = "peer_cache_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    drop(self.save_peer_cache()); // runs on; nothing waits for it
                }
                // Kademlia bootstrap retry with exponential backoff.
                // Checks every 5s whether we've passed the next retry deadline
                // AND are still peerless; fires bootstrap + loopback probe if so,
                // then advances the backoff schedule. Resets to the first step
                // once any peer connects.
                _ = bootstrap_retry_interval.tick() => {
                    last_arm = "bootstrap_retry_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    let connected = self.swarm.connected_peers().count();
                    if connected > 0 {
                        backoff_idx = 0;
                        bootstrap_retry_deadline = None;
                    } else if let Some(deadline) = bootstrap_retry_deadline {
                        if std::time::Instant::now() >= deadline
                            && !self.shared_state.credits.offline_mode.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            tracing::info!(
                                attempt_delay_secs = backoff_schedule[backoff_idx],
                                "Bootstrap retry — still no peers, re-triggering Kademlia bootstrap + loopback probe"
                            );
                            let _ = discovery::trigger_bootstrap(&mut self.swarm);
                            // Re-dial bootstrap + cached peers
                            let boots = self.shared_state.config.network.bootstrap_peers.clone();
                            let _ = self.dial_bootstrap_peers(&boots);
                            let cached = self.dialable_peer_cache();
                            if !cached.is_empty() {
                                let _ = self.dial_bootstrap_peers(&cached);
                            }
                            discovery::probe_loopback_peers(
                                &mut self.swarm,
                                self.shared_state.config.node.listen_port,
                            );
                            backoff_idx = (backoff_idx + 1).min(backoff_schedule.len() - 1);
                            bootstrap_retry_deadline = Some(
                                std::time::Instant::now()
                                    + std::time::Duration::from_secs(backoff_schedule[backoff_idx]),
                            );
                        }
                    }
                }
                // "No peers" visibility loop — every 30s while isolated, log a
                // WARN that lists every discovery path with its state so the
                // operator can see *why* no peers are being found.
                _ = no_peers_interval.tick() => {
                    last_arm = "no_peers_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    let connected = self.swarm.connected_peers().count();
                    if connected == 0 {
                        let cfg = &self.shared_state.config.network;
                        let age_secs = startup_instant.elapsed().as_secs();
                        // Report the dialable count, not the raw one — an
                        // operator acting on this line needs the number of
                        // addresses actually being tried.
                        let cached = self.dialable_peer_cache();
                        let offline = self.shared_state.credits.offline_mode
                            .load(std::sync::atomic::Ordering::Relaxed);
                        tracing::warn!(
                            age_secs,
                            mdns = cfg.enable_mdns,
                            quic = cfg.enable_quic,
                            autonat = cfg.enable_autonat,
                            dcutr = cfg.enable_dcutr,
                            bootstrap_peers = cfg.bootstrap_peers.len(),
                            cached_peers = cached.len(),
                            offline_mode = offline,
                            listen_addr = %cfg.listen_address,
                            "No peers connected — all active discovery paths listed. If all counters are 0 and mDNS is off, configure bootstrap_peers in config.toml or share an invite code."
                        );
                    }
                }
                // Liveness heartbeat — refresh `last_seen` for every peer
                // libp2p still considers connected. Prevents the HealthMonitor
                // from evicting peers whose only proof of life is their TCP/QUIC
                // connection (no rr / gossip / identify traffic in the window).
                _ = liveness_interval.tick() => {
                    last_arm = "liveness_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    let connected: Vec<libp2p::PeerId> =
                        self.swarm.connected_peers().cloned().collect();
                    for peer_id in &connected {
                        self.refresh_peer_last_seen(peer_id);
                    }
                    self.cut_off_peers_too_far_behind();
                    self.close_internet_connections_while_offline();
                    if offline_edge.turned_off(
                        self.shared_state
                            .credits
                            .offline_mode
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ) {
                        self.rejoin_the_swarm_after_offline();
                    }
                    let expired = self
                        .held_until_identified
                        .expire(std::time::Instant::now());
                    if expired > 0 {
                        tracing::debug!(
                            messages = expired,
                            "Dropped messages whose sender's Identify never came"
                        );
                    }
                    self.last_reached.prune(std::time::Instant::now());
                    // Our confirmed direct addresses stay among the candidates
                    // DCUtR sends first (#466, `relay::offer_for_hole_punch`).
                    self.offer_our_addresses_for_hole_punch();
                    self.look_up_lost_peers();
                    // The relay is re-armed here: after a lost circuit (relay
                    // restart, lapsed reservation — `note_relay_circuit_lost`
                    // clears the latch), and as the fallback for a node AutoNAT
                    // never answers about. Reachable or not, a node keeps its
                    // home relay (#464, `relay::reason_to_reserve`);
                    // `try_activate_relay` is idempotent and rate-limited.
                    if startup_instant.elapsed().as_secs() >= RELAY_FALLBACK_DELAY_SECS {
                        let reachable = crate::pool::invite::any_internet_reachable(
                            self.shared_state.listen_multiaddrs.load().as_ref(),
                        );
                        if let Some(reason) = crate::network::relay::reason_to_reserve(
                            self.relay_activated,
                            self.shared_state.config.node.anchor_mode,
                            reachable,
                        ) {
                            self.try_activate_relay(reason);
                        }
                    }
                }
                // Periodic request_response health ping.
                // Skip when tensor forwards are pending — each ping consumes a substream
                // slot that could carry a tensor forward, and on slow QUIC transports the
                // queue backlog can exceed the pipeline timeout (30s).
                _ = rr_ping_interval.tick() => {
                    last_arm = "rr_ping_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    if !self.pending_tensor_outbound.is_empty() {
                        tracing::debug!(
                            pending = self.pending_tensor_outbound.len(),
                            "Skipping health ping — tensor forwards pending"
                        );
                    } else {
                        // Clean up stale ping_sent_times (response never arrived)
                        let stale = std::time::Duration::from_secs(PEX_PING_STALENESS_SECS);
                        self.ping_sent_times
                            .retain(|_, (_, sent_at)| sent_at.elapsed() < stale);

                        let peers: Vec<libp2p::PeerId> = self.swarm.connected_peers().cloned().collect();
                        if !peers.is_empty() {
                            rr_ping_seq += 1;
                            for peer_id in &peers {
                                let rr_connected = self.swarm.behaviour().request_response.is_connected(peer_id);
                                let req = SwarmRequest::Message(Box::new(SwarmMessage::PeerExchangeRequest));
                                let outbound_id = self.swarm.behaviour_mut().request_response.send_request(peer_id, req);
                                self.ping_sent_times.insert(outbound_id, (*peer_id, std::time::Instant::now()));
                                tracing::debug!(
                                    %peer_id,
                                    ?outbound_id,
                                    seq = rr_ping_seq,
                                    rr_connected,
                                    total_peers = peers.len(),
                                    pending_tensor_out = self.pending_tensor_outbound.len(),
                                    "DIAG: rr_ping sent (health check)"
                                );
                            }
                        }
                    }
                }
                // Stale tensor forward cleanup — catches requests stuck in the handler
                // due to yamux/connection-task stalls where the libp2p SubstreamRequested
                // timeout (futures_timer::Delay) fails to fire. When detected, we disconnect
                // the stale peer to force a fresh TCP+yamux session on the next exchange.
                _ = stale_tensor_interval.tick() => {
                    last_arm = "stale_tensor_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    // Also sweep the results-in-flight map.
                    self.pending_tensor_result_outbound.retain(|_id, in_flight| {
                        in_flight.sent_at.elapsed().as_secs() < MAX_TENSOR_FORWARD_SECS
                    });
                    // Fault injection only (#113's rig test): what it held back.
                    if !self.parked_result_resends.is_empty() {
                        self.resend_parked_results();
                    }
                    // Streaming-tracked entries (`delivery_request_id = Some`)
                    // get the much shorter `RR_ACK_TIMEOUT_SECS` window so the
                    // remote-generate fast path fails fast on libp2p rr
                    // silent-drops. On expiry we close the caller's channel
                    // so it sees Err immediately. Untracked entries (label-
                    // only) keep the existing long sweep window.
                    let now = std::time::Instant::now();
                    let mut closed_streaming: Vec<(uuid::Uuid, u64)> = Vec::new();
                    // A relayed hand-off unanswered past both hops' deadlines:
                    // the route through that relay is forgotten, so the
                    // caller's re-plan looks for another (#610). Never resent
                    // — it may still arrive late.
                    let mut late_relayed: Vec<Box<relay::RelayedHandOff>> = Vec::new();
                    self.pending_rr_observability.retain(|_id, pending| {
                        let age = now.duration_since(pending.sent_at).as_secs();
                        // A carried envelope's target never answered: its
                        // sender hears it now, as a closed stream (#610).
                        if pending.let_upstream_go_after(age) {
                            tracing::debug!(
                                label = %pending.label,
                                age_secs = age,
                                "relay: the target never answered a carried envelope — \
                                 leaving its sender unanswered"
                            );
                        }
                        match pending.delivery {
                            Some((uuid, deadline)) => {
                                if age >= deadline {
                                    closed_streaming.push((uuid, deadline));
                                    late_relayed.extend(pending.relayed_hand_off.take());
                                    false
                                } else {
                                    true
                                }
                            }
                            None => age < MAX_TENSOR_FORWARD_SECS,
                        }
                    });
                    // The re-send bookkeeping is a set of keys that only ever
                    // grows between sweeps; a reply's keys are useless once it
                    // is over, and the retained replies they refer to expire
                    // on their own.
                    if self.resent_stream_tokens.len() > 4096 {
                        self.resent_stream_tokens.clear();
                    }
                    if self.faulted_stream_tokens.len() > 4096 {
                        self.faulted_stream_tokens.clear();
                    }
                    for hand_off in late_relayed {
                        self.forget_route_through(&hand_off.target_peer_bytes, &hand_off.relay);
                    }
                    for (uuid, deadline) in closed_streaming {
                        if self.shared_state.streaming_token_txs.remove(&uuid).is_some() {
                            tracing::warn!(
                                request_id = %uuid,
                                ack_timeout_secs = deadline,
                                "DIAG: rr ACK timeout — closing streaming caller (silent-drop suspected)"
                            );
                        }
                    }
                    // Sweep pending_prefix_kv_inbound tickets whose serving task
                    // panicked or whose DeliverPrefixKvResponse command was dropped
                    // (internal_cmd_tx full). Without this, under load the 256-entry
                    // cap silently fills with orphans and all new fetches reply miss.
                    let before_prefix = self.pending_prefix_kv_inbound.len();
                    self.pending_prefix_kv_inbound.retain(|_ticket, (_, inserted, _chan)| {
                        inserted.elapsed().as_secs() < MAX_TENSOR_FORWARD_SECS
                    });
                    let removed_prefix = before_prefix - self.pending_prefix_kv_inbound.len();
                    if removed_prefix > 0 {
                        tracing::warn!(
                            removed = removed_prefix,
                            remaining = self.pending_prefix_kv_inbound.len(),
                            "Swept stale pending_prefix_kv_inbound tickets"
                        );
                    }
                    // And for header asks (#589): one whose task died would
                    // hold a place among the few served at once.
                    self.pending_model_header_inbound.retain(|_, (_, inserted, _)| {
                        inserted.elapsed().as_secs() < MAX_TENSOR_FORWARD_SECS
                    });
                    // Same defence for shard-serve tickets: if the spawned
                    // task panicked or its DeliverShardResponse was dropped
                    // because internal_cmd_tx was full, the channel here
                    // would otherwise sit until the request_response timeout
                    // (30s) closes the substream — but the entry counts
                    // against MAX_INBOUND_SHARD_FETCHES until then.
                    let before_shard = self.pending_shard_responses.len();
                    self.pending_shard_responses.retain(|_ticket, (inserted, _peer, _chan)| {
                        inserted.elapsed().as_secs() < PENDING_SHARD_TICKET_TTL_SECS
                    });
                    let removed_shard = before_shard - self.pending_shard_responses.len();
                    if removed_shard > 0 {
                        tracing::warn!(
                            removed = removed_shard,
                            remaining = self.pending_shard_responses.len(),
                            "Swept stale pending_shard_responses tickets"
                        );
                    }
                    let unasked = self.hop_held.expire(std::time::Instant::now());
                    if unasked > 0 {
                        tracing::debug!(
                            unasked,
                            "forgot chain-hop timings no coordinator asked for"
                        );
                    }
                    let forgotten = self.hop_forwards.expire(std::time::Instant::now());
                    if forgotten > 0 {
                        tracing::debug!(
                            forgotten,
                            remaining = self.hop_forwards.len(),
                            "forgot forwards handed on as a chain hop that are past any deadline"
                        );
                    }
                    if !self.pending_tensor_outbound.is_empty() {
                        let now = std::time::Instant::now();
                        let mut stale: Vec<(OutboundRequestId, uuid::Uuid, libp2p::PeerId, crate::types::ResultStep)> = Vec::new();
                        let mut unacked: Vec<(OutboundRequestId, uuid::Uuid, libp2p::PeerId, u64, crate::types::ResultStep)> = Vec::new();
                        for (req_id, f) in &self.pending_tensor_outbound {
                            let (uuid, target_peer) = (&f.request_id, &f.peer);
                            let age = now.duration_since(f.sent_at);
                            // This sweep is a BACKSTOP for sends libp2p dropped
                            // silently — not a second, competing deadline. It
                            // must therefore never fire before the pipeline's
                            // own `SegmentBudget`, which is the deadline that
                            // knows how fast this peer is and whether it still
                            // has to load the model.
                            //
                            // It used to recompute `layers x 15s` here and a
                            // comment claimed it "matches pipeline.rs logic".
                            // That stopped being true the moment the pipeline
                            // learned to size deadlines from measured peer
                            // speed (v0.3.60): the pipeline would allow 600s
                            // while this reaped the same forward at 120s and
                            // synthesised "Tensor forward timed out", so the
                            // whole point of measuring peers was defeated for
                            // exactly the slow peers it was built for.
                            // Observed live on v0.3.61 — a 2000-token prefill
                            // over 8 layers, killed at 130s against a 600s
                            // budget, twice, and surfaced as the misleading
                            // "Tensor bytes too short".
                            //
                            // `MAX_TENSOR_FORWARD_SECS` is the request_response
                            // protocol's own timeout, so libp2p reports a real
                            // `OutboundFailure` at that point anyway; this is
                            // the correct ceiling and there is nothing to gain
                            // from guessing a tighter one.
                            let timeout_secs = MAX_TENSOR_FORWARD_SECS;
                            let is_rr_pending = self.swarm.behaviour()
                                .request_response.is_pending_outbound(target_peer, req_id);
                            let is_connected = self.swarm.is_connected(target_peer);
                            let rr_connected = self.swarm.behaviour()
                                .request_response.is_connected(target_peer);
                            tracing::debug!(
                                ?req_id,
                                request_id = %uuid,
                                %target_peer,
                                age_secs = age.as_secs(),
                                timeout_secs,
                                is_rr_pending,
                                is_connected,
                                rr_connected,
                                "DIAG: pending tensor forward status"
                            );
                            if age.as_secs() > timeout_secs {
                                stale.push((*req_id, *uuid, *target_peer, f.step));
                            } else if let Some(deadline_secs) =
                                self.forward_ack_deadline_secs(target_peer, f.activation_bytes)
                            {
                                // A peer that acknowledges receipt has not: the
                                // path is dead, whatever the compute deadline
                                // says. Fail it now so the pipeline fails over in
                                // seconds instead of minutes. Gated on the peer
                                // advertising `FORWARD_ACK`; an older peer answers
                                // only with the result, which may take minutes.
                                //
                                // ...but ONLY where there is somewhere to fail
                                // over TO. This whole mechanism is justified by
                                // the failover it enables — the same premise as
                                // hedged requests in Dean & Barroso's "The Tail
                                // at Scale", which issue a SECOND copy to a
                                // different replica. With no standby there is no
                                // second replica, so abandoning cannot buy a
                                // failover; it can only convert a slow success
                                // into a hard 503. Measured on the live swarm
                                // 2026-08-25: the peer's result arrived 1.6 s
                                // after we gave up on it, and was discarded
                                // (gotcha #386). With no standby the compute
                                // deadline governs, which is what bounds the
                                // genuinely-dead case.
                                if age.as_secs() > deadline_secs
                                    && self.request_has_standby(uuid, target_peer)
                                {
                                    unacked.push((*req_id, *uuid, *target_peer, deadline_secs, f.step));
                                }
                            }
                        }
                        for (req_id, uuid, target_peer, deadline_secs, step) in unacked {
                            let sent_at = self.pending_tensor_outbound.get(&req_id).map(|e| e.sent_at);
                            self.pending_tensor_outbound.remove(&req_id);
                            // Widen this peer's deadline (RFC 6298 §5.5). The
                            // estimator only ever sees acknowledgements that
                            // ARRIVE, so without backing off on a miss it can
                            // never learn that a peer needs longer than the
                            // deadline currently cutting it off.
                            self.ack_rtt.entry(target_peer).or_default().observe_timeout();
                            if sent_at.is_some_and(|s| self.tensor_forward_is_superseded(uuid, step, s)) {
                                continue;
                            }
                            tracing::warn!(
                                ?req_id,
                                request_id = %uuid,
                                %target_peer,
                                deadline_secs,
                                "DIAG: tensor forward not acknowledged within the ACK deadline — failing it so the pipeline can fail over"
                            );
                            self.fail_tensor_forward(
                                uuid,
                                &target_peer,
                                format!("no receipt acknowledgement within {deadline_secs}s"),
                                step,
                            );
                        }
                        // Collect unique stale peers for disconnection
                        let mut stale_peers: std::collections::HashSet<libp2p::PeerId> = std::collections::HashSet::new();
                        for (req_id, uuid, target_peer, step) in stale {
                            tracing::warn!(
                                ?req_id,
                                request_id = %uuid,
                                %target_peer,
                                "DIAG: stale tensor forward — notifying pipeline + disconnecting peer"
                            );
                            let sent_at = self.pending_tensor_outbound.get(&req_id).map(|e| e.sent_at);
                            self.pending_tensor_outbound.remove(&req_id);
                            if sent_at.is_some_and(|s| self.tensor_forward_is_superseded(uuid, step, s)) {
                                // Abandoned attempt with a newer one in flight to
                                // this peer: neither fail the request nor reset the
                                // session the new attempt is using.
                                tracing::warn!(
                                    ?req_id,
                                    request_id = %uuid,
                                    %target_peer,
                                    "stale tensor forward is SUPERSEDED by a newer one — dropped without notifying or disconnecting"
                                );
                                continue;
                            }
                            stale_peers.insert(target_peer);
                            self.fail_tensor_forward(uuid, &target_peer, "Tensor forward timed out".into(), step);
                        }
                        // Disconnect stale peers to reset the yamux session.
                        // The connection task may be stuck (handler not polled, SubstreamRequested
                        // timeout not firing). Disconnecting kills the stale TCP+yamux session.
                        // The peer will be reconnected on the next send_request() or the
                        // discovery tick's redial of cached peers (`discovery::DISCOVERY_INTERVAL`,
                        // 5 min).
                        for peer in &stale_peers {
                            if self.swarm.is_connected(peer) {
                                tracing::warn!(
                                    %peer,
                                    "DIAG: disconnecting stale peer to reset yamux session"
                                );
                                let _ = self.swarm.disconnect_peer_id(*peer);
                            }
                        }
                    }

                    // Stale shard download watchdog — catches downloads that stopped
                    // making progress without firing OutboundFailure (silent connection
                    // drops, handler starvation). After SHARD_STALL_SECS of no chunks,
                    // cancel and retry via retry_shard_or_fallback.
                    let now = std::time::Instant::now();
                    let stalled: Vec<(crate::types::ShardId, libp2p::PeerId, OutboundRequestId)> = self
                        .pending_shard_requests
                        .iter()
                        .filter_map(|(req_id, (peer_id, shard_id))| {
                            let last = self
                                .shard_last_progress_at
                                .get(shard_id)
                                .copied()
                                .unwrap_or(now);
                            if now.duration_since(last).as_secs() > SHARD_STALL_SECS {
                                Some((shard_id.clone(), *peer_id, *req_id))
                            } else {
                                None
                            }
                        })
                        .collect();
                    for (shard_id, peer_id, req_id) in stalled {
                        tracing::warn!(
                            %peer_id,
                            model = %shard_id.model_id,
                            shard = shard_id.index,
                            stall_secs = SHARD_STALL_SECS,
                            "DIAG: stalled shard download — cancelling + retrying"
                        );
                        self.pending_shard_requests.remove(&req_id);
                        self.retry_shard_or_fallback(
                            shard_id,
                            peer_id,
                            &format!("stalled (no progress >{SHARD_STALL_SECS}s)"),
                        );
                    }
                }
                // Process pending re-dials (mDNS simultaneous-dial race recovery).
                // When both sides discover each other via mDNS at the same time, both dial,
                // and with max_established_per_peer=1, the loser's connection is immediately
                // closed. We schedule a re-dial with random jitter (2-5s) so one side wins.
                _ = redial_interval.tick() => {
                    last_arm = "redial_interval".into();
                    arm_started = loop_stall::ArmStart::now();
                    let relay_for = self.shared_state.relay_for_now();
                    if relay_for != self.relay_for_seen {
                        self.relay_for_seen = relay_for;
                        self.end_circuits_it_no_longer_relays();
                    }
                    // Cap queue unconditionally — push sites may race past the
                    // soft check or skip it entirely. Truncating before dispatch
                    // evicts oldest (front) first in FIFO fashion: reverse,
                    // truncate, reverse so the newest entries survive.
                    if self.pending_redial.len() > MAX_PENDING_REDIAL {
                        self.pending_redial.reverse();
                        self.pending_redial.truncate(MAX_PENDING_REDIAL);
                        self.pending_redial.reverse();
                    }
                    if !self.pending_redial.is_empty() {
                        let now = std::time::Instant::now();
                        let ready: Vec<_> = self.pending_redial
                            .iter()
                            .enumerate()
                            .filter(|(_, (_, _, scheduled))| now >= *scheduled)
                            .map(|(i, (peer_id, addrs, _))| (i, *peer_id, addrs.clone()))
                            .collect();
                        // Remove in reverse order to preserve indices
                        for (i, peer_id, addrs) in ready.iter().rev() {
                            self.pending_redial.remove(*i);
                            if !self.swarm.is_connected(peer_id) {
                                // `extend_addresses_through_behaviour` lets
                                // Kademlia and the identify address book add
                                // what they know on top of our hints, so a peer
                                // whose recorded address has gone stale is still
                                // reachable. With an empty hint list it is the
                                // only source — which is the inbound-connection
                                // case that previously got no dial at all.
                                match self.dial_peer(
                                    *peer_id,
                                    addrs.clone(),
                                    libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing,
                                    true,
                                    "connection_race",
                                ) {
                                    Ok(()) => tracing::info!(
                                        %peer_id, addr_count = addrs.len(),
                                        "Re-dialing peer after connection race"
                                    ),
                                    Err(e) => tracing::debug!(
                                        %peer_id, error = %e,
                                        "Re-dial skipped"
                                    ),
                                }
                            }
                        }
                    }
                }
                // S5: DHT provider queries from scheduler/auto-manage
                Some(model_id) = self.dht_query_rx.recv() => {
                    last_arm = "dht_query".into();
                    arm_started = loop_stall::ArmStart::now();
                    self.handle_dht_provider_query(&model_id);
                }
                // Outbound commands from other daemon tasks
                cmd = self.inbound_rx.recv() => {
                    last_arm = "inbound_cmd".into();
                    arm_started = loop_stall::ArmStart::now();
                    match cmd {
                        Some(cmd) => {
                            self.handle_outbound_command(cmd).await;
                            // A part transfer's start announces itself (#620).
                            self.flush_deferred_broadcasts().await;
                        },
                        None => {
                            let _ = self.save_peer_cache().await;
                            tracing::info!("Inbound channel closed, shutting down");
                            break;
                        }
                    }
                }
                // Item 8 Phase 2b: internal commands from spawned serve
                // tasks (e.g. `DeliverPrefixKvResponse` after an inbound
                // fetch has been served by the local worker).
                Some(cmd) = self.internal_cmd_rx.recv() => {
                    last_arm = "internal_cmd".into();
                    arm_started = loop_stall::ArmStart::now();
                    self.handle_outbound_command(cmd).await;
                }
                // A tensor send whose test delay has passed
                // (`SWARMLLM_TEST_TENSOR_DELAY_MS`); never taken otherwise.
                Some(cmd) = self.delayed_cmd_rx.recv() => {
                    last_arm = "delayed_cmd".into();
                    arm_started = loop_stall::ArmStart::now();
                    self.releasing_delayed = true;
                    self.handle_outbound_command(cmd).await;
                    self.releasing_delayed = false;
                }
                // A peer-served shard's hash verdict (#108): the hash ran on the
                // blocking pool; registering or rejecting it happens here.
                Some(verdict) = self.shard_verdict_rx.recv() => {
                    last_arm = "shard_verdict".into();
                    arm_started = loop_stall::ArmStart::now();
                    if verdict.another_upload {
                        self.refuse_part_of_another_upload(verdict.shard_id, verdict.peer);
                    } else {
                        self.finish_p2p_shard(
                            verdict.shard_id,
                            verdict.peer,
                            verdict.sole_sender,
                            verdict.outcome,
                        );
                    }
                    // The success path queues its ShardAnnounce here, as it
                    // did inside a swarm event; flush it the same way.
                    self.flush_deferred_broadcasts().await;
                }
                // A received chunk is on disk (#619): the write ran on the
                // blocking pool; the transfer goes on here.
                Some(written) = self.chunk_written_rx.recv() => {
                    last_arm = "chunk_written".into();
                    arm_started = loop_stall::ArmStart::now();
                    self.after_chunk_write(written);
                    // The last chunk's check may queue a broadcast, as the
                    // swarm event that carried the chunk did; flush it the same way.
                    self.flush_deferred_broadcasts().await;
                }
                // Swarm events from the network
                event = loop_stall::TimedNext::new(
                    &mut self.swarm,
                    &mut self.slow_swarm_poll,
                    NETWORK_LOOP_STALL_WARN,
                    crate::network::helpers::swarm_event_name,
                ) => {
                    last_arm = crate::network::helpers::swarm_event_arm(&event).into();
                    arm_started = loop_stall::ArmStart::now();
                    self.handle_swarm_event(event).await;
                    // Process any broadcasts queued during event handling
                    self.flush_deferred_broadcasts().await;
                }
            }
            // Every latency this node measures — the PEX ping that becomes
            // `peer_registry.latency_ms`, the per-hop pipeline timings, the
            // ACK deadlines — is measured across THIS loop, so a stall here is
            // not a local curiosity: it is added to every number routing uses.
            // Observed 2026-08-21: idle test nodes measured 2-10 ms to the same
            // LAN peer the live nodes measured at 60-800 ms. Named per arm so
            // the culprit is in the log, not in a guess — and with what the
            // arm's thread was doing, so a stall in an arm that only touches
            // memory names its cause too (`loop_stall`, #314).
            let took = arm_started.elapsed();
            let detail = std::mem::take(&mut self.arm_detail);
            if took >= NETWORK_LOOP_STALL_WARN {
                let command = detail.command.unwrap_or("-");
                let message = detail.message.unwrap_or("-");
                match arm_started.thread_spent() {
                    Some(spent) => tracing::warn!(
                        arm = %last_arm,
                        command,
                        message,
                        took_ms = took.as_millis() as u64,
                        on_cpu_ms = spent.on_cpu_ms,
                        off_cpu_ms = spent.off_cpu_ms,
                        disk_faults = spent.disk_faults,
                        waits = spent.waits,
                        preempted = spent.preempted,
                        likely = spent.likely(),
                        "DIAG: network event loop stalled — every latency this node measures includes this"
                    ),
                    None => tracing::warn!(
                        arm = %last_arm,
                        command,
                        message,
                        took_ms = took.as_millis() as u64,
                        "DIAG: network event loop stalled — every latency this node measures includes this"
                    ),
                }
            }
            // libp2p's own work, which the arms' tripwire starts too late to see.
            if let Some(slow) = self.slow_swarm_poll.take() {
                tracing::warn!(
                    took_ms = slow.took.as_millis() as u64,
                    produced = slow.produced.unwrap_or("nothing"),
                    "DIAG: network event loop stalled inside libp2p's own poll — every latency this node measures includes this"
                );
            }
        }

        Ok(())
    }

    /// Update the peer count in shared state.
    ///
    /// Uses `try_write()` instead of `.write().await` to avoid deadlocking the
    /// event loop. The WebSocket stats pusher holds a long-lived read lock on
    /// `node_stats` (across DashMap iteration + JSON serialization), so a
    /// `.write().await` here suspends the entire swarm event loop until that
    /// read lock is released — causing the event loop to freeze and preventing
    /// reconnection. With `try_write()`, a contended update is simply skipped;
    /// the next connection event or discovery tick will correct it.
    fn update_peer_count(&self) {
        let count = self.swarm.connected_peers().count() as u32;
        if let Ok(mut stats) = self.shared_state.metrics.node_stats.try_write() {
            stats.peers_connected = count;
        }
    }

    /// Save current peer addresses to the persistent cache.
    /// Appends `/p2p/<peer_id>` to each address so that `bootstrap_peers` can
    /// skip already-connected peers via the `is_connected()` check.
    /// Cached peer addresses worth dialling, with unreachable and
    /// self-referencing entries removed. Filtering on *read* (not only on
    /// write) is what repairs a cache poisoned by an older build — the write
    /// path is skipped entirely while no peers are connected, so a bad cache
    /// would otherwise outlive every restart.
    ///
    /// A (peer, address) pair another computer answered at this run is left out
    /// too: the stored cache still holds it until the next save (#413).
    fn dialable_peer_cache(&self) -> Vec<String> {
        let mut cached = crate::network::peer_cache::load_peer_cache(&self.shared_state.db);
        cached.retain(|entry| !self.proven_wrong.names(entry));
        let local_addrs = self.shared_state.listen_multiaddrs.load();
        crate::network::peer_cache::filter_dialable(
            &cached,
            self.swarm.local_peer_id(),
            &local_addrs,
        )
    }

    /// A relayed circuit has no limit to run out (#473 (c)), so a circuit this
    /// node no longer relays for — its owner's setting, a metered connection,
    /// no longer reachable from the internet, or (#586) a destination that did
    /// not reserve over this node's own network while it relays only for that
    /// — ends here, by its destination's connection (`relay::circuits_to_end`).
    /// Reservers past their reservation's lifetime are let go first.
    fn end_circuits_it_no_longer_relays(&mut self) {
        self.own_network_reservers
            .retain(|_, held_since| crate::network::relay::own_network_reserver_holds(*held_since));
        // A reservation lives on a connection: one whose close went unseen
        // holds nothing here.
        let swarm = &self.swarm;
        self.reserved_here.retain(|peer| swarm.is_connected(peer));
        self.publish_relay_reservations();
        let relay_for = self.shared_state.relay_for_now();
        let circuits: Vec<(libp2p::PeerId, libp2p::PeerId)> = self
            .shared_state
            .active_relay_circuits
            .iter()
            .map(|entry| *entry.key())
            .collect();
        let ends = crate::network::relay::circuits_to_end(
            relay_for,
            circuits.iter().copied(),
            self.reserved_here.iter().copied(),
            |dst| self.own_network_reservers.contains_key(dst),
        );
        if ends.is_empty() {
            return;
        }
        tracing::info!(
            circuits = circuits.len(),
            reservations = self.reserved_here.len(),
            peers = ends.len(),
            ?relay_for,
            "This node stopped relaying for some computers: ending the relayed connections and reservations it still held for them"
        );
        for peer in ends {
            let _ = self.swarm.disconnect_peer_id(peer);
        }
    }

    /// The relay server's reservation counts, for the diagnostics report
    /// (`SharedState::relay_reservations_here`). Display only.
    fn publish_relay_reservations(&self) {
        use std::sync::atomic::Ordering;
        self.shared_state
            .relay_reservations_here
            .store(self.reserved_here.len(), Ordering::Relaxed);
        self.shared_state
            .relay_reservations_own_network
            .store(self.own_network_reservers.len(), Ordering::Relaxed);
    }

    /// Save the peer cache, off this loop: the commit waits for the disk
    /// (`peer_cache::CacheWriter`, #314).
    fn save_peer_cache(&self) -> tokio::task::JoinHandle<()> {
        let addrs: Vec<String> = self
            .shared_state
            .peer_registry
            .iter()
            .flat_map(|entry| {
                // Resolve PeerId from the reverse index so we can append /p2p/<id>
                let peer_id = entry
                    .peer_id_bytes
                    .as_ref()
                    .and_then(|b| libp2p::PeerId::from_bytes(b).ok());
                entry
                    .addresses
                    .iter()
                    .map(move |addr| {
                        if let Some(ref pid) = peer_id {
                            // Only append if not already present
                            if !addr.contains("/p2p/") {
                                return format!("{addr}/p2p/{pid}");
                            }
                        }
                        addr.clone()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        // Carry forward addresses already in the cache. `peer_registry` holds
        // only CURRENTLY connected peers — `handle_connection_closed` removes a
        // peer the moment its last connection drops — and this save replaces the
        // whole tree, so building it from the registry alone erased a peer from
        // the cache within one save interval of it going quiet. The cache exists
        // so "two machines in one house find each other again after a reboot"
        // (see `filter_storable`), and that promise does not hold if a peer has
        // to be connected at save time to stay in it.
        //
        // Connected peers go FIRST so that when `save_peer_cache` truncates at
        // MAX_CACHED_PEERS it is peers that have genuinely left that fall off,
        // not live ones. `filter_storable` still runs over the union, so a bad
        // address is evicted on the next save exactly as before — merging keeps
        // stale-but-valid entries, it does not make the cache unpurgeable.
        // When each peer was last reached (#472): the connected ones now, the
        // rest as `last_reached` keeps them; the writer merges the stored times.
        let (now, now_wall) = (std::time::Instant::now(), std::time::SystemTime::now());
        let mut reached = self.last_reached.stamps(now, now_wall);
        reached.extend(self.swarm.connected_peers().map(|peer| (*peer, now_wall)));
        self.peer_cache_writer.save(
            &self.shared_state.db,
            addrs,
            *self.swarm.local_peer_id(),
            self.proven_wrong.pairs(),
            reached,
            now_wall,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every substream this node opens sends its first message without waiting
    /// a round trip for the protocol confirmation, unless the A/B switch asks
    /// for the old behaviour.
    #[test]
    fn substreams_negotiate_lazily_unless_the_switch_restores_v1() {
        use libp2p::core::upgrade::Version;
        assert_eq!(substream_negotiation_from(None), Version::V1Lazy);
        assert_eq!(substream_negotiation_from(Some("0")), Version::V1Lazy);
        assert_eq!(substream_negotiation_from(Some("1")), Version::V1);
    }

    /// Several numbered forwards of one request are out at once: a newer one is
    /// not a second attempt at an older one, and a loss of either is reported.
    /// Only the same number sent again takes its place. Without numbers a newer
    /// forward still does.
    #[test]
    fn a_later_number_does_not_hide_the_loss_of_an_earlier_one() {
        let request_id = uuid::Uuid::new_v4();
        let sent_at = std::time::Instant::now();
        let step = |stream_seq| crate::types::ResultStep {
            index_pos: 41,
            layer_range: (0, 8),
            stream_seq,
        };
        let later = |stream_seq| OutboundForward {
            request_id,
            sent_at: sent_at + std::time::Duration::from_millis(1),
            peer: libp2p::PeerId::random(),
            activation_bytes: 4,
            step: step(stream_seq),
        };
        let hides = |newer: Option<u32>, lost: Option<u32>| {
            later(newer).is_a_newer_attempt_at(request_id, step(lost), sent_at)
        };
        assert!(!hides(Some(6), Some(5)), "another check of the same flow");
        assert!(hides(Some(5), Some(5)), "the same check sent again");
        assert!(hides(None, None), "a step of a plain reply, tried again");
        assert!(!later(Some(5)).is_a_newer_attempt_at(
            uuid::Uuid::new_v4(),
            step(Some(5)),
            sent_at
        ));
    }

    /// The LAN boundary is a DISTANCE, whatever the negotiation costs an
    /// exchange. Under V1 a 4 ms ping was two 2 ms round trips (LAN, as it always
    /// was); under V1Lazy the same 4 ms is ONE 4 ms round trip — a machine across
    /// town, which private mode's LAN allowance must not admit. Without the
    /// conversion the lazy node would read it as LAN.
    #[test]
    fn a_lan_boundary_means_the_same_distance_whatever_the_negotiation() {
        use libp2p::core::upgrade::Version;
        let lan = |mode, ms: f32| physical_rtt_ms_under(mode, ms) < LAN_PHYSICAL_RTT_MS;
        // The pre-V1Lazy rule, `rtt_ms < 5` on a two-round-trip exchange, is kept exactly.
        assert!(lan(Version::V1, 4.0) && !lan(Version::V1, 5.0));
        // The same peer, now timed in one round trip, lands on the same side.
        assert!(lan(Version::V1Lazy, 2.0) && !lan(Version::V1Lazy, 2.5));
        assert!(
            !lan(Version::V1Lazy, 4.0),
            "4 ms is one physical round trip under V1Lazy"
        );
        // And the coordinate is fed the same distance for the same link either way.
        assert_eq!(
            physical_rtt_ms_under(Version::V1, 412.0),
            physical_rtt_ms_under(Version::V1Lazy, 206.0)
        );
    }

    /// #656: a LAN's round trip says LAN only for a peer reached at one of
    /// this node's own vouched public addresses — the household's other
    /// computer through its own router (this WSL node's Proxmox case,
    /// 2026-12-21: both at 171.97.115.199, 1-2 ms) — never for a computer
    /// across the city at 1 ms on another address, which private mode would
    /// then have sent this owner's prompts to. Never through a relay circuit
    /// (its first IP is the relay's), never by IPv6 or a DNS name.
    #[test]
    fn a_short_round_trip_says_lan_only_behind_this_nodes_own_router() {
        let a = |s: &str| s.parse::<Multiaddr>().expect("multiaddr");
        let relay = "/ip4/212.132.104.177/tcp/8810/p2p/12D3KooWD3eckifWpRn9wQpMG9R9hX3sD158z7EqHWmweQAJU5SA";
        let mut ours = VouchedAddresses::default();
        for vouched in [
            a("/ip4/171.97.115.199/udp/47681/quic-v1"),
            a("/dns4/example.org/tcp/8810"),
            a("/ip6/2001:db8:1:2::10/udp/8800/quic-v1"),
            a(&format!("{relay}/p2p-circuit")),
        ] {
            ours.vouch(vouched);
        }
        let home = a("/ip4/171.97.115.199/udp/8800/quic-v1");
        let across_town = a("/ip4/171.97.40.12/udp/8800/quic-v1");
        let says = |ms, remote: &Multiaddr| exchange_says_lan(ms, remote, &ours);
        assert!(says(1, &home), "behind our router, a LAN's round trip away");
        assert!(
            !says(1, &across_town),
            "a LAN's round trip on another address"
        );
        assert!(!says(30, &home), "behind our router but far: not a LAN");
        assert!(
            !says(1, &a("/ip6/2001:db8:1:2::10/tcp/8810")),
            "IPv6, even our own address: mDNS answers for an IPv6 network"
        );
        assert!(
            !says(1, &a("/ip4/212.132.104.177/tcp/8810")),
            "the relay our circuit address names is not behind our router"
        );
        assert!(
            !says(
                1,
                &a(&format!(
                    "{relay}/p2p-circuit/p2p/12D3KooWD3eckifWpRn9wQpMG9R9hX3sD158z7EqHWmweQAJU5SB"
                ))
            ),
            "nor a peer reached through that relay"
        );
        assert!(
            !exchange_says_lan(1, &home, &VouchedAddresses::default()),
            "no vouched address of ours: nothing"
        );
        // A mapping the router let expire vouches no more.
        ours.withdraw(&a("/ip4/171.97.115.199/udp/47681/quic-v1"));
        assert!(!exchange_says_lan(1, &home, &ours), "the expired mapping");
    }

    /// One peer failing identically every 30s produced **1928 warnings over
    /// three days** — 247 in one four-hour window, 80% of that node's entire
    /// warning volume. A log at that rate hides everything else in it,
    /// including the second and third contributors to whatever is wrong.
    #[test]
    fn a_repeating_failure_is_logged_once_per_window_with_its_count() {
        let t0 = std::time::Instant::now();
        let window = std::time::Duration::from_secs(300);
        let mut s = PeerFailureSuppression {
            last_logged: t0,
            suppressed: 0,
        };

        // The 30s cadence that produced the real spam: 9 more inside the
        // window, all held.
        for i in 1..=9u64 {
            assert_eq!(
                s.observe(t0 + std::time::Duration::from_secs(30 * i), window),
                PeerFailureLog::Suppress,
                "failure at +{}s should have been held",
                30 * i
            );
        }
        // Window elapses: one line, carrying what it stood in for. The count is
        // the point — suppressing silently would understate the problem.
        assert_eq!(
            s.observe(t0 + std::time::Duration::from_secs(301), window),
            PeerFailureLog::Emit { suppressed: 9 }
        );
        // ...and the counter resets, so the next line is not cumulative.
        assert_eq!(
            s.observe(t0 + std::time::Duration::from_secs(602), window),
            PeerFailureLog::Emit { suppressed: 0 }
        );
    }

    /// Time-based, not count-based. A peer failing once an hour should say so
    /// every time; a count rule ("every 50th") would silence it for two days.
    #[test]
    fn an_infrequent_failure_is_never_suppressed() {
        let t0 = std::time::Instant::now();
        let window = std::time::Duration::from_secs(300);
        let mut s = PeerFailureSuppression {
            last_logged: t0,
            suppressed: 0,
        };
        for i in 1..=5u64 {
            assert_eq!(
                s.observe(t0 + std::time::Duration::from_secs(3600 * i), window),
                PeerFailureLog::Emit { suppressed: 0 }
            );
        }
    }

    /// **Both log sites for one failure must be throttled, not just one.**
    ///
    /// The first fix suppressed only the `rr-message OutboundFailure` line and
    /// left its sibling `DIAG: OutboundFailure` alone. Measured over a 6.2h soak
    /// on a live node: the throttled site fell to 33 while the untouched one
    /// stayed at 209, so one bad link still dominated the log. Distinct keys, so
    /// the two sites cannot consume each other's window.
    #[test]
    fn the_two_sites_for_one_failure_suppress_independently() {
        let t0 = std::time::Instant::now();
        let window = std::time::Duration::from_secs(300);
        let mut diag = PeerFailureSuppression {
            last_logged: t0,
            suppressed: 0,
        };
        let mut rr = PeerFailureSuppression {
            last_logged: t0,
            suppressed: 0,
        };
        // Same event observed at both sites, inside the window.
        for _ in 0..5 {
            assert_eq!(
                diag.observe(t0 + std::time::Duration::from_secs(30), window),
                PeerFailureLog::Suppress
            );
            assert_eq!(
                rr.observe(t0 + std::time::Duration::from_secs(30), window),
                PeerFailureLog::Suppress
            );
        }
        // Each carries its OWN count — neither swallowed the other's window.
        assert_eq!(
            diag.observe(t0 + std::time::Duration::from_secs(400), window),
            PeerFailureLog::Emit { suppressed: 5 }
        );
        assert_eq!(
            rr.observe(t0 + std::time::Duration::from_secs(400), window),
            PeerFailureLog::Emit { suppressed: 5 }
        );
    }

    /// Long enough to collapse a 30s cadence, short enough that a reader is
    /// never left wondering whether a broken link is still broken.
    #[test]
    fn rr_failure_window_collapses_the_observed_cadence() {
        assert!(PEER_FAILURE_LOG_WINDOW >= std::time::Duration::from_secs(120));
        assert!(PEER_FAILURE_LOG_WINDOW <= std::time::Duration::from_secs(900));
    }

    #[test]
    fn resolve_peer_id_round_trips_valid_bytes() {
        // Generate a random PeerId and verify the bytes form round-trips through the helper.
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let pid = kp.public().to_peer_id();
        let bytes = pid.to_bytes();
        let resolved = NetworkManager::resolve_peer_id(&bytes, "test")
            .expect("valid PeerId bytes should resolve");
        assert_eq!(resolved, pid);
    }

    #[test]
    fn resolve_peer_id_returns_none_for_garbage() {
        // Random bytes can decode but not always — explicitly bad bytes (too short)
        // must return None without panicking.
        let bad: [u8; 3] = [0xff, 0x01, 0x02];
        assert!(NetworkManager::resolve_peer_id(&bad, "test").is_none());

        let empty: [u8; 0] = [];
        assert!(NetworkManager::resolve_peer_id(&empty, "test").is_none());
    }
}

#[cfg(test)]
mod listen_failure_tests {
    use super::*;

    /// libp2p's QUIC transport error can render as an empty string, which
    /// produced the bare "Failed to listen on QUIC: " a user actually saw. A
    /// message must never end at the colon.
    #[test]
    fn empty_transport_error_still_produces_a_detail() {
        #[derive(Debug)]
        struct Blank;
        impl std::fmt::Display for Blank {
            fn fmt(&self, _f: &mut std::fmt::Formatter) -> std::fmt::Result {
                Ok(())
            }
        }
        // Port 0 is never bound, so this takes the non-occupied branch.
        let msg = listen_failure_message("QUIC", "127.0.0.1", 0, &Blank);
        assert!(msg.contains("Blank"), "must fall back to Debug: {msg}");
        assert!(
            !msg.trim_end().ends_with(':'),
            "message ends at the colon: {msg}"
        );
    }

    /// When the port really is taken, say that in terms the user can act on —
    /// this is the most common way a first run fails.
    #[test]
    fn occupied_tcp_port_is_reported_as_such() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let msg = listen_failure_message("TCP", "127.0.0.1", port, &"whatever");
        assert!(msg.contains("already in use"), "got {msg}");
        assert!(msg.contains("--port"), "must suggest the fix: {msg}");
        assert!(msg.contains(&port.to_string()), "must name the port: {msg}");
    }

    /// A QUIC failure must probe UDP, not TCP. Requiring both to be unbindable
    /// would stay silent here — a UDP port taken while TCP is free is exactly
    /// how the live failure presented.
    #[test]
    fn occupied_udp_port_is_reported_for_quic() {
        let sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = sock.local_addr().unwrap().port();
        // TCP on the same number is deliberately left free.
        let msg = listen_failure_message("QUIC", "127.0.0.1", port, &"whatever");
        assert!(msg.contains("already in use"), "got {msg}");
        assert!(msg.contains(&port.to_string()), "got {msg}");
    }

    /// A free port keeps the plain message — no misleading "in use" claim.
    #[test]
    fn free_port_keeps_the_plain_message() {
        let msg = listen_failure_message("QUIC", "127.0.0.1", 0, &"some cause");
        assert!(msg.contains("some cause"));
        assert!(!msg.contains("already in use"), "got {msg}");
    }
}
