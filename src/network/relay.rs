use std::time::Duration;

use libp2p::{Multiaddr, PeerId};

/// How long a relayed circuit may stay open before this relay closes it: a
/// BACKSTOP, never reached in use (#473 (c)). A circuit is this swarm's data
/// path between two computers a hole punch could not join, so it lasts while
/// both hold it: either end's connection closing ends it, and libp2p's idle
/// timeout closes one nobody uses. At one hour it was the commonest way a
/// relayed connection ended here — 43 of 72 closed 58-62 min after opening,
/// 2026-11-03 → 11-16, on 13 of those 14 days, every gossip mesh, request and
/// catch-up starting over. libp2p-relay 0.21.1 always arms this timer (0 would
/// close a circuit at once) and refuses one past `u32::MAX` seconds.
/// Prior art: the circuit v2 spec — a limit of 0 means none, and LIMITED relays
/// exist for hole punching; go-libp2p's `WithInfiniteLimits` is the option for
/// a relay that carries data.
const RELAY_CIRCUIT_DURATION_SECS: u64 = 30 * 24 * 60 * 60;
/// Whether a circuit this node has recorded as open for `open_for` can only be
/// one whose close was never reported — the health tick's sweep of
/// `active_relay_circuits`. Never a live one: libp2p-relay 0.21.1 reports every
/// accepted circuit's end (`CircuitClosed`, from the circuit's own end and from
/// `on_connection_closed`), so only a circuit older than the longest one
/// [`RELAY_CIRCUIT_DURATION_SECS`] allows, an hour past it, is stale. The sweep
/// once dropped any entry past one hour — right while circuits were cut there,
/// and since #473 (c) it dropped every long circuit while it was still open:
/// [`circuits_to_end`] missed it and its relay seconds went uncounted
/// (pre-release review of v0.3.296).
pub(crate) fn relay_circuit_record_is_stale(open_for: Duration) -> bool {
    open_for > Duration::from_secs(RELAY_CIRCUIT_DURATION_SECS + 3600)
}

/// Max reservation TTL granted to a NAT'd peer before it must re-reserve.
const RELAY_RESERVATION_DURATION_SECS: u64 = 3600;

/// Configuration for the relay server role.
///
/// When a node has `config.network.enable_relay = true` and is publicly
/// reachable, it acts as a relay server — accepting reservations from
/// NAT'd peers and forwarding circuit traffic.
pub struct RelayServerConfig {
    pub max_reservations: usize,
    pub max_circuits: usize,
    /// [`RELAY_CIRCUIT_DURATION_SECS`] — private: no caller may cut a circuit
    /// sooner (#473 (c)).
    max_circuit_duration: Duration,
    /// NET-M5: Reservation duration is independently configurable from circuit duration.
    reservation_duration: Duration,
    max_circuit_bytes: u64,
}

impl Default for RelayServerConfig {
    fn default() -> Self {
        Self {
            max_reservations: 128,
            // libp2p's own default is 16, but that is tuned for its intended
            // use — a *brief* bootstrap circuit (upstream defaults:
            // `max_circuit_duration` 2 min, `max_circuit_bytes` 128 KiB) held
            // only until DCUtR upgrades to direct. We use the circuit as a
            // real data path, held while both ends hold it (below), so each
            // slot is occupied far longer than upstream assumes.
            // Keeping 16 alongside long circuits means a relay serving
            // more than 16 concurrent NAT'd pairs starts refusing circuits —
            // and a refused circuit doesn't degrade gracefully, it removes the
            // peer from `connected_node_ids` and therefore from scheduling
            // entirely. 128 matches `max_reservations` so a node that was
            // granted a reservation can actually open a circuit.
            max_circuits: 128,
            max_circuit_duration: Duration::from_secs(RELAY_CIRCUIT_DURATION_SECS),
            reservation_duration: Duration::from_secs(RELAY_RESERVATION_DURATION_SECS),
            // No limit (0: libp2p-relay 0.21.1 checks `> 0`, the spec's "no
            // limit"). A cap bounds nothing — the two ends open another circuit
            // at once — so 1 GiB only cut a busy pair mid-transfer: a part is
            // ~500 MB. What this relay carries is bounded by `max_circuits`, the
            // circuit rate limiters and whether it relays at all (below).
            max_circuit_bytes: 0,
        }
    }
}

/// Whether this node relays for others NOW — `SharedState::relay_forwarding_enabled`,
/// handed to the circuit relay server as [`OnlyWhileRelaying`].
pub type RelayGate = std::sync::Arc<dyn Fn() -> bool + Send + Sync>;

/// A rate limiter that is a switch: the circuit relay server accepts a new
/// reservation or circuit only while the gate says this node relays for
/// others.
///
/// libp2p fixes a relay server's config when the swarm is built, while the
/// answer changes as the node runs — the owner turns donation off in Settings,
/// the node stops being reachable from the internet, or its connection becomes
/// metered (#277). Until 2026-10-15 nothing connected them: a node whose owner
/// had declined relaying stopped ADVERTISING it, but still accepted
/// reservations and opened circuits of up to an hour and 1 GB for any peer that
/// already knew it. The server asks every rate limiter at every reservation and
/// circuit request (`libp2p-relay` 0.21, `Behaviour::on_connection_handler_event`),
/// and a refusal is `RESOURCE_LIMIT_EXCEEDED`, so the peer goes to another
/// relay. A circuit already open has no limit to run out (#473 (c)), so the
/// liveness tick ends it ([`circuits_to_end`]).
pub struct OnlyWhileRelaying(pub RelayGate);

/// The peers whose connections end the circuits this node carries while it
/// does not relay for others: each circuit's destination, the computer that
/// reserved here, once — closing its connection ends its circuits and its
/// reservation, so it reserves on another relay (ours refuses it now) and the
/// pair meets there. Nothing while this node relays. libp2p-relay 0.21.1 has
/// no call that closes a circuit, and reports each one a closed connection
/// ended (`CircuitClosed`), so the list `active_relay_circuits` keeps is the
/// one that is open.
pub(crate) fn circuits_to_end(
    relaying: bool,
    circuits: impl IntoIterator<Item = (PeerId, PeerId)>,
) -> Vec<PeerId> {
    if relaying {
        return Vec::new();
    }
    let mut ends: Vec<PeerId> = circuits.into_iter().map(|(_src, dst)| dst).collect();
    ends.sort();
    ends.dedup();
    ends
}

impl libp2p::relay::RateLimiter for OnlyWhileRelaying {
    fn try_next(&mut self, _peer: PeerId, _addr: &Multiaddr, _now: std::time::Instant) -> bool {
        (self.0)()
    }
}

/// The relay server this node runs, from its network settings: `None` when
/// relaying is off. The ONE place the node builds it — the circuit limits come
/// from [`RelayServerConfig::default`] alone.
///
/// No setting reaches the circuit's limits (#473 (c)): an owner's
/// `relay_max_circuit_duration_secs` replaced the 30-day backstop with its
/// default hour on every node from v0.3.296 to v0.3.297, and a value past
/// `u32::MAX` seconds panics libp2p-relay at the first circuit — the setting is
/// retired (`config::RETIRED_SETTINGS`) and the limits are private here.
pub fn server_config_for(network: &crate::config::NetworkConfig) -> Option<RelayServerConfig> {
    network.enable_relay.then(|| RelayServerConfig {
        max_circuits: network.relay_max_circuits,
        ..Default::default()
    })
}

/// Build a relay server configuration for libp2p.
pub fn build_relay_server_config(config: &RelayServerConfig) -> libp2p::relay::Config {
    libp2p::relay::Config {
        max_reservations: config.max_reservations,
        max_reservations_per_peer: 4,
        // NET-M5: Use independent reservation_duration instead of reusing max_circuit_duration
        reservation_duration: config.reservation_duration,
        max_circuits: config.max_circuits,
        max_circuits_per_peer: 4,
        max_circuit_duration: config.max_circuit_duration,
        max_circuit_bytes: config.max_circuit_bytes,
        ..Default::default()
    }
}

/// The reason a directly reachable node gives for reserving a relay anyway.
pub(crate) const HOME_RELAY: &str =
    "keep a home relay, so a computer that knows this node only by its relay address can still reach it";

/// The reason a node with no internet-reachable address gives.
pub(crate) const NOT_REACHABLE: &str = "no internet-reachable address after startup";

/// Whether this node should reserve a relay now, and why — `None` when not.
///
/// **Every node keeps a HOME relay, directly reachable or not (2026-11-16, #464).**
/// A computer that cannot be dialled (no public address, no relay of its own —
/// the Australian peer since its address began changing) reconnects only by
/// dialling US, at the addresses it already holds. It met this node through
/// the relay, so those were the relay's. After a restart in which UPnP worked,
/// this node reserved nothing — only AutoNAT's "unreachable" did — and that
/// computer's redials (5 s → 300 s, then given up) and its five-minute cache
/// dial all hit a relay holding no reservation: India came back after 14
/// minutes, by luck of a third node's 20-address peer list, and Australia not
/// at all. With a home relay the address it holds keeps working, and the
/// connection goes direct from there (DCUtR: this node, the relayed listener,
/// starts the upgrade, and the far side can always dial a public node).
///
/// Prior art: Tailscale starts every connection on DERP and upgrades it to
/// direct; Syncthing announces its relay listener beside its direct ones and
/// replaces a relayed connection when a direct one lands. go-libp2p's AutoRelay
/// reserves only while private, because its peers re-find a public node
/// through the DHT — ours find a lost peer only by the addresses they already
/// hold (#465).
///
/// An anchor is a relay and everyone's bootstrap address, so a reachable one
/// keeps none; an unreachable one reserves as before.
pub(crate) fn reason_to_reserve(
    already_reserved: bool,
    anchor_mode: bool,
    reachable: bool,
) -> Option<&'static str> {
    if already_reserved {
        None
    } else if !reachable {
        Some(NOT_REACHABLE)
    } else if anchor_mode {
        None
    } else {
        Some(HOME_RELAY)
    }
}

/// The relay a bootstrap address names — its peer id and its address without
/// the `/p2p` part — or `None` when it names no peer, or names this node (an
/// anchor's bootstrap list lists itself). The one reading of a bootstrap entry
/// as a relay: `try_activate_relay` reserves on these, and a connection to one
/// is what starts the home relay.
pub(crate) fn bootstrap_relay(addr: &str, local: &PeerId) -> Option<(PeerId, Multiaddr)> {
    let maddr = addr.parse::<Multiaddr>().ok()?;
    let pid = maddr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::P2p(pid) => Some(pid),
        _ => None,
    })?;
    if pid == *local {
        return None;
    }
    let base = maddr
        .iter()
        .take_while(|p| !matches!(p, libp2p::multiaddr::Protocol::P2p(_)))
        .collect();
    Some((pid, base))
}

/// Generate the relay listener address for connecting through a relay peer.
///
/// A node calls this to establish a relayed listen address — its only way in
/// when it is not directly reachable, its home relay when it is
/// ([`reason_to_reserve`]).
pub fn relay_listen_addr(relay_peer_id: &PeerId, relay_addr: &Multiaddr) -> Multiaddr {
    relay_addr
        .clone()
        .with(libp2p::multiaddr::Protocol::P2p(*relay_peer_id))
        .with(libp2p::multiaddr::Protocol::P2pCircuit)
}

/// The relay a circuit address goes through, and the relay's own address:
/// `<relay addr>/p2p/<relay>/p2p-circuit/p2p/<peer>` → `(relay, <relay addr>)`.
/// `None` for a direct address, or a circuit that names no relay.
pub(crate) fn circuit_relay(addr: &Multiaddr) -> Option<(PeerId, Multiaddr)> {
    let mut base = Multiaddr::empty();
    let mut relay = None;
    for p in addr.iter() {
        match (p, relay) {
            // A circuit naming no address for its relay is left to the relay
            // client, which looks the relay up itself.
            (libp2p::multiaddr::Protocol::P2pCircuit, Some(r)) => {
                return (!base.is_empty()).then_some((r, base))
            }
            (libp2p::multiaddr::Protocol::P2pCircuit, None) => return None,
            (libp2p::multiaddr::Protocol::P2p(pid), None) => relay = Some(pid),
            // Anything between the relay's id and the circuit hop is not a
            // shape the relay client dials.
            (_, Some(_)) => return None,
            (other, None) => base.push(other),
        }
    }
    None
}

/// A peer's addresses split into those to dial now and the circuits whose relay
/// this node is not connected to yet (#576), each with its relay and the relay's
/// own address. Of the circuits through a CONNECTED relay only the first is
/// kept (the rest ride the same relay connection).
///
/// A circuit dialled before its relay's connection exists makes the relay
/// client ask the swarm to dial the relay itself, with libp2p's default
/// `PeerCondition::DisconnectedAndNotDialing` (libp2p-relay 0.21.1,
/// `priv_client.rs`, the `DialReq` arm). While this node's own dial to that
/// relay is still in flight — every start, where the bootstrap dials the relay
/// and the cached peers together — that dial is refused, the circuit request is
/// dropped with it, and the circuit fails "Response from behaviour was
/// canceled: oneshot canceled". Measured 2026-12-10 (`natdial_1211`, three
/// restarts): our dials to a NAT'd peer went out 125-230 ms before the relay
/// connected, all four circuits failed that way, the peer's one unreachable
/// direct address held the attempt open 10 s, and every later dial was refused
/// as already dialling; the peer came back only when IT redialled us — after
/// 5 s, and after 100 s once its backoff had grown.
pub(crate) fn circuits_waiting_for_their_relay(
    addrs: Vec<Multiaddr>,
    relay_connected: impl Fn(&PeerId) -> bool,
) -> (Vec<Multiaddr>, Vec<(PeerId, Multiaddr, Multiaddr)>) {
    let mut now = Vec::with_capacity(addrs.len());
    let mut waiting = Vec::new();
    let mut relays_now: Vec<PeerId> = Vec::new();
    for addr in addrs {
        match circuit_relay(&addr) {
            Some((relay, base)) if !relay_connected(&relay) => waiting.push((relay, base, addr)),
            // ONE circuit per connected relay: the relay client sends every one
            // of them over the same relay connection, so a second is a second
            // HOP request — a second token of the 30 a relay grants each source
            // before it allows one every 2 min (libp2p-relay 0.21.1 defaults,
            // kept by `behaviour.rs`), and a second circuit if both succeed.
            Some((relay, _)) => {
                if !relays_now.contains(&relay) {
                    relays_now.push(relay);
                    now.push(addr);
                }
            }
            None => now.push(addr),
        }
    }
    (now, waiting)
}

/// How long a circuit waits for its relay's connection before it is dropped.
/// A relay connection lands in under a second, or its dial fails within the
/// swarm's dial timeout; past this the relay is not coming.
pub(crate) const CIRCUIT_HOLD: Duration = Duration::from_secs(60);

/// How many peers may have circuits held at once; past it a circuit is dialled
/// at once, as before #576.
pub(crate) const MAX_HELD_CIRCUIT_PEERS: usize = 256;

/// A circuit held for its relay (#576): the peer, its circuits through that
/// relay, and whether the hold is the peer's WHOLE dial (`alone`: nothing else
/// of that dial is in flight, so the circuit's own outcome is the peer's failure
/// path — `schedule_redial_retry` runs on a failed dial, and a hold dropped
/// without one would end a redial chain; pre-release review, Fable, 2026-12-10).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HeldCircuit {
    pub(crate) peer: PeerId,
    pub(crate) circuits: Vec<Multiaddr>,
    pub(crate) alone: bool,
    since: std::time::Instant,
}

/// Circuits held until their relay's dial has an outcome (#576), keyed by
/// relay. Written by `NetworkManager::dial_peer`, released by
/// `release_circuits_held_for`.
#[derive(Debug, Default)]
pub(crate) struct CircuitsAwaitingRelay {
    held: std::collections::HashMap<PeerId, Vec<HeldCircuit>>,
}

impl CircuitsAwaitingRelay {
    fn sweep(&mut self, now: std::time::Instant) {
        self.held.retain(|_, peers| {
            peers.retain(|h| now.duration_since(h.since) < CIRCUIT_HOLD);
            !peers.is_empty()
        });
    }

    /// Whether a dial's circuits through `relays` relays can be held now, under
    /// [`MAX_HELD_CIRCUIT_PEERS`] holds in all. Asked before any is held, so a
    /// dial is held whole or not at all.
    pub(crate) fn has_room(&mut self, relays: usize, now: std::time::Instant) -> bool {
        self.sweep(now);
        self.held.values().map(Vec::len).sum::<usize>() + relays <= MAX_HELD_CIRCUIT_PEERS
    }

    /// Hold `circuit` to `peer` until `relay`'s dial has an outcome. `false`
    /// when at the cap: the caller dials it now instead. A peer held by an
    /// earlier dial stays `alone` if either dial was.
    pub(crate) fn hold(
        &mut self,
        relay: PeerId,
        peer: PeerId,
        circuit: Multiaddr,
        alone: bool,
        now: std::time::Instant,
    ) -> bool {
        self.sweep(now);
        let peers = self.held.entry(relay).or_default();
        if let Some(h) = peers.iter_mut().find(|h| h.peer == peer) {
            if !h.circuits.contains(&circuit) {
                h.circuits.push(circuit);
            }
            h.alone |= alone;
            h.since = now;
            return true;
        }
        let total: usize = self.held.values().map(Vec::len).sum();
        if total >= MAX_HELD_CIRCUIT_PEERS {
            return false;
        }
        self.held.entry(relay).or_default().push(HeldCircuit {
            peer,
            circuits: vec![circuit],
            alone,
            since: now,
        });
        true
    }

    /// The circuits held for `relay`, now that its dial has an outcome — those
    /// held longer than [`CIRCUIT_HOLD`] are dropped.
    pub(crate) fn take(&mut self, relay: &PeerId, now: std::time::Instant) -> Vec<HeldCircuit> {
        self.held
            .remove(relay)
            .unwrap_or_default()
            .into_iter()
            .filter(|h| now.duration_since(h.since) < CIRCUIT_HOLD)
            .collect()
    }
}

/// How many peers' held circuits one relay's connection releases (#576). A
/// relay refuses a circuit past `max_circuits_per_peer` (4 in
/// `server_config_for`, as libp2p-relay's default), counting every circuit this
/// node is either end of, and rate-limits each source; three leaves room for a
/// circuit another peer opens to us. Measured 2026-12-10 (`ab576_1211`):
/// releasing every held circuit sent one relay 51-73 requests at once (13-19
/// peers × up to four addresses), 32-61 came back RESOURCE_LIMIT_EXCEEDED and
/// none connected — the same relay answered NO_RESERVATION to others, a check
/// libp2p-relay 0.21.1 makes after the limits, so it was relaying
/// (`OnlyWhileRelaying` refuses everything otherwise) and the refusals were the
/// count. The peers past the three come back as they did before #576, when they
/// dial us.
pub(crate) const CIRCUITS_RELEASED_PER_RELAY: usize = 3;
// Under the relay's per-peer circuit cap (`max_circuits_per_peer: 4` below).
const _: () = assert!(CIRCUITS_RELEASED_PER_RELAY < 4);

/// What a relay's dial came to (#576).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelayOutcome {
    Connected,
    Failed,
}

/// What happened to a relay, as the circuits held for it see it (#576).
#[derive(Debug, Clone, Copy)]
pub(crate) enum RelayEvent<'a> {
    /// A connection to the relay was established, either way.
    Reached(&'a libp2p::core::ConnectedPoint),
    /// A dial to the relay failed.
    DialFailed { direct_connection_remains: bool },
}

impl RelayOutcome {
    /// What `event` means for the circuits held for its relay, or `None`
    /// where it says nothing yet — the one answer for both the connection
    /// and the dial-failure handler. The relay client serves circuits only
    /// over a DIRECT connection to the relay (libp2p-relay 0.21.1
    /// `priv_client.rs` fills `directly_connected_peers` with
    /// `!endpoint.is_relayed()`, and `ConnectedPoint::is_relayed` reads the
    /// dialled address or the local one, so both directions of a circuit
    /// count). So: a direct connection either way is `Connected`; OUR dial
    /// answered through another relay is `Failed`, that attempt being over; a
    /// connection the relay opened to us through another relay says nothing,
    /// our own dial's outcome being still to come; and a failed dial is
    /// `Failed` only with no direct connection left — with one, the
    /// `Connected` release already ran (pre-release reviews, 2026-12-10).
    pub(crate) fn of(event: RelayEvent<'_>) -> Option<Self> {
        match event {
            RelayEvent::Reached(endpoint) if !endpoint.is_relayed() => Some(Self::Connected),
            RelayEvent::Reached(endpoint) if endpoint.is_dialer() => Some(Self::Failed),
            RelayEvent::Reached(_) => None,
            RelayEvent::DialFailed {
                direct_connection_remains,
            } => (!direct_connection_remains).then_some(Self::Failed),
        }
    }
}

/// What becomes of the circuits held for a relay once its dial has an outcome.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Release {
    /// Dialled now, each peer's circuits as one dial, with whether the hold was
    /// the peer's whole dial (`HeldCircuit::alone`).
    pub(crate) dial: Vec<(PeerId, Vec<Multiaddr>, bool)>,
    /// Held alone and not dialled: their failure path runs as if the circuit
    /// had failed, which is what it did before #576.
    pub(crate) failed_alone: Vec<PeerId>,
}

/// The held circuits to dial once their relay's dial has an outcome; peers
/// connected meanwhile are left out.
///
/// - **Connected**: ONE circuit per peer — every circuit of a peer through one
///   relay rides the same relay connection, so a second is only a second
///   request against the relay's limits — for the first
///   [`CIRCUITS_RELEASED_PER_RELAY`] peers in held order (the bootstrap's
///   cached-peer order). A peer past them held `alone` is `failed_alone`.
/// - **Failed**: a peer held `alone` is dialled as given — its circuits fail as
///   they did before #576, one failure for its one dial; the rest are dropped,
///   since their own dial still in flight drives their failure path (two
///   failures per round would spend their redial attempts twice as fast;
///   pre-release review, Fable, 2026-12-10).
pub(crate) fn circuits_to_release(
    held: Vec<HeldCircuit>,
    outcome: RelayOutcome,
    connected: impl Fn(&PeerId) -> bool,
) -> Release {
    let mut release = Release::default();
    for h in held.into_iter().filter(|h| !connected(&h.peer)) {
        match outcome {
            RelayOutcome::Connected => {
                if release.dial.len() < CIRCUITS_RELEASED_PER_RELAY {
                    if let Some(first) = h.circuits.into_iter().next() {
                        release.dial.push((h.peer, vec![first], h.alone));
                    }
                } else if h.alone {
                    release.failed_alone.push(h.peer);
                }
            }
            RelayOutcome::Failed => {
                if h.alone {
                    release.dial.push((h.peer, h.circuits, true));
                }
            }
        }
    }
    release
}

/// Whether a circuit waits for its relay's connection (#576). A/B
/// `SWARMLLM_CIRCUIT_AWAITS_RELAY=0` dials it at once, as before.
pub(crate) fn circuit_awaits_relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CIRCUIT_AWAITS_RELAY").as_deref() != Ok("0"))
}

/// Whether `addr` contains a `/p2p-circuit` hop — i.e. it's a relay-circuit
/// address (our own relayed listen address, or any relayed dial form).
///
/// The swarm event loop uses this to notice when the relay circuit we were
/// reachable through has gone (`ListenerClosed` / `ExpiredListenAddr` carrying a
/// circuit address), so it can drop the one-shot `relay_activated` latch and let
/// the liveness-tick fallback re-reserve a relay. Without that reset, a NAT'd
/// node never recovers internet reachability after the relay peer restarts or
/// the reservation lapses — found live 2026-07-23, when an anchor restart
/// mid-test left the test node unreachable until it was manually bounced.
pub(crate) fn is_relay_circuit_addr(addr: &Multiaddr) -> bool {
    addr.iter()
        .any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit))
}

/// The shortest wait between two home-relay reservations.
pub(crate) const RELAY_RETRY_MIN_SECS: u64 = 20;
/// The longest, after refusals in a row — a relay full or not serving.
pub(crate) const RELAY_RETRY_MAX_SECS: u64 = 600;

/// Did the relay REFUSE us, judged from our relay listener's close? Only a
/// refusal counts toward [`relay_retry_gap`]. libp2p-relay 0.21.1 closes the
/// listener with `Err(Error::Reservation(..))` when the relay answered the
/// reservation with an error (`priv_client/transport.rs`, `ToListenerMsg::
/// Reservation(Err)`), and with `Ok(())` when the request's channel was dropped:
/// a dial to the relay that failed (`priv_client.rs`, `DialFailure`) or its
/// connection closing — a relay restarting, as every anchor does at a deploy.
/// Counted as refusals, those backed a node off for minutes and it stayed
/// unreachable that long after the anchor was back (review, 2026-11-16).
pub(crate) fn relay_refused_us<E>(reason: &Result<(), E>) -> bool {
    reason.is_err()
}

/// The wait before the next reservation after `refusals` in a row (#467): 20 s,
/// doubling, at most 10 min; a granted reservation sets it back to 20 s.
///
/// Since #464 every node keeps a home relay, so a relay that is full (128
/// reservations) or not serving was asked by every node every liveness tick,
/// forever. Prior art: go-libp2p's AutoRelay backs a candidate off after a
/// failed reservation, per peer (`WithBackoff`), and drops it after
/// `WithMaxAttempts`.
pub(crate) fn relay_retry_gap(refusals: u32) -> Duration {
    let secs = RELAY_RETRY_MIN_SECS.saturating_mul(1u64 << refusals.min(6));
    Duration::from_secs(secs.min(RELAY_RETRY_MAX_SECS))
}

/// The order this node tries its bootstrap relays in — the smallest first: one
/// it is connected to (the reservation rides that connection), the one that
/// just refused it last, and among the rest a rank keyed by this
/// node's own id (#467). Taken in the listed order, every node reserved on the
/// FIRST relay, and with reachable nodes reserving too (#464) they could fill
/// it and leave a computer behind a home router, which needs the place, none.
pub(crate) fn relay_preference(
    local: &PeerId,
    relay: &PeerId,
    connected: bool,
    refused_last: bool,
) -> (bool, bool, [u8; 32]) {
    let mut key = local.to_bytes();
    key.extend_from_slice(&relay.to_bytes());
    (!connected, refused_last, *blake3::hash(&key).as_bytes())
}

/// Whether a confirmed external address of ours goes to a hole-punch partner
/// (#466): direct — no relay circuit — and reachable from the internet (a
/// public IP or a DNS name; never a LAN, CGNAT or Tailscale address).
///
/// DCUtR's `CONNECT` carries address CANDIDATES only — what peers reported
/// seeing us at (libp2p-dcutr 0.12 changelog: "exchange address candidates
/// instead of external addresses"; 0.14.1 `behaviour.rs` `observed_addresses`)
/// — so a port UPnP forwarded, or one the config declares, reached the far
/// side only if a peer happened to observe us on exactly that port. A computer
/// that cannot be dialled then dialled ports that drop it, and stayed on the
/// relay. Prior art: go-libp2p's hole punch offers the host's own public
/// addresses, the NAT-mapped ones included.
pub(crate) fn offer_for_hole_punch(addr: &Multiaddr) -> bool {
    !is_relay_circuit_addr(addr) && crate::pool::invite::multiaddr_is_internet_reachable(addr)
}

/// Does this address describe a real, direct transport path to the peer?
///
/// True only when it carries a concrete network hop (`/ip4`, `/ip6`, `/dns*`)
/// and no `/p2p-circuit`. The case `is_relay_circuit_addr` cannot see: a
/// relay-carried INBOUND connection, whose send-back address is a bare
/// `/p2p/<peer>` — no hop at all. Counting that as direct is how two LAN
/// nodes 0.7 ms apart came to forward every tensor through a relay in another
/// continent (gotcha #179, re-found 2026-08-21). Use this, not the circuit
/// check alone, wherever "direct connection" is bookkept.
pub(crate) fn addr_is_direct_transport(addr: &Multiaddr) -> bool {
    use libp2p::multiaddr::Protocol;
    let mut has_transport = false;
    for p in addr.iter() {
        match p {
            Protocol::P2pCircuit => return false,
            Protocol::Ip4(_)
            | Protocol::Ip6(_)
            | Protocol::Dns(_)
            | Protocol::Dns4(_)
            | Protocol::Dns6(_)
            | Protocol::Dnsaddr(_) => has_transport = true,
            _ => {}
        }
    }
    has_transport
}

/// Handle relay server events — log reservations and circuit lifecycle.
/// Tracks circuit open/close for relay service credit accrual.
pub fn handle_relay_server_event(
    event: libp2p::relay::Event,
    shared_state: &std::sync::Arc<crate::daemon::SharedState>,
) {
    use libp2p::relay::Event;
    match event {
        Event::ReservationReqAccepted {
            src_peer_id,
            renewed,
        } => {
            tracing::info!(
                peer = %src_peer_id,
                renewed,
                "DIAG: relay reservation accepted"
            );
        }
        Event::CircuitReqAccepted {
            src_peer_id,
            dst_peer_id,
        } => {
            tracing::debug!(
                src = %src_peer_id,
                dst = %dst_peer_id,
                "Relay circuit opened"
            );
            // Track circuit start time for credit accrual
            shared_state
                .active_relay_circuits
                .insert((src_peer_id, dst_peer_id), std::time::Instant::now());
        }
        Event::CircuitClosed {
            src_peer_id,
            dst_peer_id,
            error,
        } => {
            // Calculate circuit duration and accumulate relay seconds
            if let Some((_, start)) = shared_state
                .active_relay_circuits
                .remove(&(src_peer_id, dst_peer_id))
            {
                let duration_secs = start.elapsed().as_secs();
                if duration_secs > 0 {
                    shared_state
                        .relay_seconds_served
                        .fetch_add(duration_secs, std::sync::atomic::Ordering::Relaxed);
                }
            }
            tracing::debug!(
                src = %src_peer_id,
                dst = %dst_peer_id,
                ?error,
                "Relay circuit closed"
            );
        }
        // NET-M6: Log relay denial events at warn level. libp2p 0.56 added
        // a `status` field describing the denial reason (rate-limit /
        // resource-cap / explicit reject) — surface it in logs so operators
        // can tell apart the categories.
        Event::ReservationReqDenied {
            src_peer_id,
            status,
        } => {
            tracing::warn!(
                peer = %src_peer_id,
                ?status,
                "Relay reservation denied"
            );
        }
        Event::CircuitReqDenied {
            src_peer_id,
            dst_peer_id,
            status,
        } => {
            tracing::warn!(
                src = %src_peer_id,
                dst = %dst_peer_id,
                ?status,
                "Relay circuit denied"
            );
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_relay_config() {
        let config = RelayServerConfig::default();
        assert_eq!(config.max_reservations, 128);

        // A granted reservation must be able to become an actual circuit.
        // libp2p's upstream default pairs 128 reservations with only 16
        // circuits, which is coherent for its intended 2-minute bootstrap
        // circuit but not for ours: we hold circuits for an hour as a data
        // path, so a 16-circuit ceiling is reached by a small swarm and every
        // peer past it is dropped from scheduling rather than degraded.
        assert!(
            config.max_circuits >= config.max_reservations,
            "max_circuits ({}) must not be below max_reservations ({}) — \
             a peer granted a reservation could not open a circuit",
            config.max_circuits,
            config.max_reservations
        );
    }

    /// #473 (c): a circuit lasts while both ends hold it. Cut at an hour, it
    /// was the commonest way a relayed connection ended; cut at 1 GiB, a busy
    /// pair lost it mid-transfer. The backstop stays where libp2p-relay can
    /// send it (`u32::MAX` seconds, else a panic building the STOP message) and
    /// longer than any run between two releases.
    #[test]
    fn a_circuit_is_not_cut_while_both_ends_hold_it() {
        let config = build_relay_server_config(&RelayServerConfig::default());
        assert_eq!(config.max_circuit_bytes, 0, "no byte limit");
        assert!(config.max_circuit_duration >= Duration::from_secs(7 * 24 * 60 * 60));
        assert!(config.max_circuit_duration.as_secs() <= u64::from(u32::MAX));
    }

    /// #473 (c) as a node RUNS it: the relay built from the default settings
    /// (`server_config_for`, what the network manager builds) — never the
    /// struct's default alone, which the setting it read replaced with one hour
    /// on every node from v0.3.296 (a circuit through the .297 anchor ended at
    /// 60:00, 2026-11-18).
    #[test]
    fn the_relay_a_node_runs_never_cuts_a_circuit_at_an_hour() {
        let mut network = crate::config::NetworkConfig {
            enable_relay: true,
            ..Default::default()
        };
        let config =
            build_relay_server_config(&server_config_for(&network).expect("relaying is on"));
        assert!(config.max_circuit_duration >= Duration::from_secs(7 * 24 * 60 * 60));
        assert!(config.max_circuit_duration.as_secs() <= u64::from(u32::MAX));
        assert_eq!(config.max_circuit_bytes, 0, "no byte limit");
        network.enable_relay = false;
        assert!(server_config_for(&network).is_none());
    }

    /// With no limit to run out, a node that stops relaying ends the circuits
    /// it carries — by each destination, once — and none while it relays.
    #[test]
    fn a_node_that_stops_relaying_ends_its_circuits() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let circuits = [(a, b), (c, b), (b, c)];
        assert!(circuits_to_end(true, circuits).is_empty());
        let mut ends = circuits_to_end(false, circuits);
        ends.sort();
        let mut want = vec![b, c];
        want.sort();
        assert_eq!(ends, want);
    }

    /// A circuit open for hours, or for days, is still recorded as open; only
    /// one past the 30-day backstop is a record whose close went unreported.
    #[test]
    fn a_long_open_circuit_stays_on_the_record() {
        let hour = Duration::from_secs(3600);
        assert!(!relay_circuit_record_is_stale(2 * hour));
        assert!(!relay_circuit_record_is_stale(Duration::from_secs(
            RELAY_CIRCUIT_DURATION_SECS
        )));
        assert!(relay_circuit_record_is_stale(Duration::from_secs(
            RELAY_CIRCUIT_DURATION_SECS + 2 * 3600
        )));
    }

    #[test]
    fn relay_listen_addr_format() {
        let relay_peer = PeerId::random();
        let relay_addr: Multiaddr = "/ip4/1.2.3.4/tcp/8800".parse().unwrap();

        let addr = relay_listen_addr(&relay_peer, &relay_addr);
        let addr_str = addr.to_string();

        // Should contain the relay peer ID and p2p-circuit
        assert!(addr_str.contains("/p2p/"));
        assert!(addr_str.contains("/p2p-circuit"));
        assert!(addr_str.starts_with("/ip4/1.2.3.4/tcp/8800"));
    }

    #[test]
    fn auto_relay_flag_defaults_to_true() {
        let config = crate::config::Config::default();
        assert!(config.network.auto_relay);
    }

    #[test]
    fn a_directly_reachable_node_still_keeps_a_home_relay() {
        // The 2026-11-16 failure: UPnP worked, so nothing reserved, and a peer
        // that knew this node only by its relay address never got back in.
        assert_eq!(
            reason_to_reserve(false, false, true),
            Some(HOME_RELAY),
            "a reachable node reserves too"
        );
        assert_eq!(reason_to_reserve(false, false, false), Some(NOT_REACHABLE));
    }

    #[test]
    fn a_reservation_is_made_once_and_a_reachable_anchor_needs_none() {
        assert_eq!(reason_to_reserve(true, false, true), None);
        assert_eq!(reason_to_reserve(true, false, false), None);
        // An anchor IS the relay, and every node's bootstrap address.
        assert_eq!(reason_to_reserve(false, true, true), None);
        // An anchor nobody can reach still needs a way in.
        assert_eq!(reason_to_reserve(false, true, false), Some(NOT_REACHABLE));
    }

    #[test]
    fn the_home_relay_is_reserved_on_reaching_a_relay_and_re_armed_on_the_tick() {
        // The reservation on reaching a relay, the tick's re-arm and the latch
        // reset on our listener's close are what make the home relay last; any
        // one missing brings a 2026-11-16 failure back.
        let connections = include_str!("manager/connections.rs");
        assert!(
            connections.contains("self.try_activate_relay(crate::network::relay::HOME_RELAY)"),
            "reaching a relay no longer reserves a home relay"
        );
        let mod_rs = include_str!("manager/mod.rs");
        assert!(
            mod_rs.contains("crate::network::relay::reason_to_reserve("),
            "the liveness tick no longer asks reason_to_reserve"
        );
        let events = include_str!("manager/events.rs");
        assert!(
            events.contains(".is_some_and(|(id, _)| id == listener_id);"),
            "a relay listener that closes with no address no longer clears the latch"
        );
        assert!(
            events.contains("libp2p::relay::client::Event::ReservationReqAccepted {")
                && events.contains("self.relay_refusals = 0;"),
            "a granted reservation no longer resets the back-off"
        );
        assert!(
            events.contains("crate::network::relay::relay_retry_gap(self.relay_refusals)"),
            "the retry gate no longer backs off after refusals"
        );
        let activate = &events[events
            .find("fn try_activate_relay(")
            .expect("try_activate_relay moved")..];
        let activate = &activate[..activate.find("\n    }\n").unwrap_or(activate.len())];
        assert!(
            activate.contains(".offline_mode"),
            "a node in offline mode (air-gapped) asks a relay for a reservation again, which dials it"
        );
        assert!(
            events.contains("if crate::network::relay::relay_refused_us(&reason) {"),
            "a relay that was only gone (restarting, or our dial lost) counts as a refusal again"
        );
    }

    #[test]
    fn only_a_relays_answer_counts_as_a_refusal() {
        // A relay that answered the reservation with an error refused us …
        assert!(relay_refused_us::<std::io::Error>(&Err(
            std::io::Error::other("reservation refused")
        )));
        // … a listener whose channel was dropped (the relay gone, or our dial to
        // it failing) closes Ok — no refusal, no back-off.
        assert!(!relay_refused_us::<std::io::Error>(&Ok(())));
    }

    #[test]
    fn a_refused_reservation_backs_off_and_a_granted_one_starts_over() {
        assert_eq!(relay_retry_gap(0), Duration::from_secs(20));
        assert_eq!(relay_retry_gap(1), Duration::from_secs(40));
        assert_eq!(relay_retry_gap(3), Duration::from_secs(160));
        assert_eq!(
            relay_retry_gap(5),
            Duration::from_secs(600),
            "capped at 10 min"
        );
        assert_eq!(
            relay_retry_gap(u32::MAX),
            Duration::from_secs(600),
            "no overflow"
        );
    }

    #[test]
    fn nodes_spread_their_home_relays_and_avoid_the_one_that_refused() {
        let relays: Vec<PeerId> = (0..3).map(|_| PeerId::random()).collect();
        let first = |local: &PeerId, refused: Option<PeerId>, connected: &[PeerId]| {
            relays
                .iter()
                .min_by_key(|r| {
                    relay_preference(local, r, connected.contains(r), refused == Some(**r))
                })
                .copied()
                .unwrap()
        };
        // Every relay connected: 60 nodes do not all pick the same one.
        let picks: std::collections::HashSet<PeerId> = (0..60)
            .map(|_| first(&PeerId::random(), None, &relays))
            .collect();
        assert!(picks.len() >= 2, "nodes all chose one relay: {picks:?}");
        // One node: the relay it chose refused it, so the next try is another.
        let me = PeerId::random();
        let chosen = first(&me, None, &relays);
        assert_ne!(first(&me, Some(chosen), &relays), chosen);
        // A connected relay still comes before one that would need a dial.
        assert_eq!(first(&me, None, &relays[2..]), relays[2]);
        // And a node with one relay keeps asking it — after the back-off.
        assert_eq!(
            relays[..1]
                .iter()
                .min_by_key(|r| relay_preference(&me, r, true, true))
                .copied(),
            Some(relays[0])
        );
    }

    #[test]
    fn a_hole_punch_partner_is_offered_our_direct_internet_addresses_only() {
        let offered = |a: &str| offer_for_hole_punch(&a.parse::<Multiaddr>().unwrap());
        assert!(
            offered("/ip4/171.97.115.249/udp/8800/quic-v1"),
            "a UPnP-mapped public address"
        );
        assert!(offered("/ip4/171.97.115.249/tcp/8810"));
        assert!(
            offered("/dns4/node.example/tcp/8810"),
            "a declared DNS name"
        );
        let relay = PeerId::random();
        assert!(
            !offered(&format!(
                "/dns4/relay.example/tcp/8810/p2p/{relay}/p2p-circuit"
            )),
            "a relay circuit is not a direct address, though its relay has a DNS name"
        );
        assert!(
            !offered("/ip4/192.168.0.146/udp/8800/quic-v1"),
            "a LAN address"
        );
        assert!(
            !offered("/ip4/100.70.76.52/udp/8800/quic-v1"),
            "a Tailscale address"
        );
        assert!(
            !offered("/ip4/172.17.0.1/udp/8800/quic-v1"),
            "a Docker bridge"
        );
    }

    #[test]
    fn our_confirmed_addresses_reach_the_hole_punch_and_stay_fresh() {
        // Offered when confirmed AND on every liveness tick — DCUtR keeps the
        // 20 most recently reported candidates and sends them in that order,
        // so an address offered once falls behind peers' steady reports.
        let events = include_str!("manager/events.rs");
        assert!(
            events.contains("self.offer_our_addresses_for_hole_punch();"),
            "a newly confirmed address no longer reaches DCUtR's candidates"
        );
        let mod_rs = include_str!("manager/mod.rs");
        assert!(
            mod_rs.contains("self.offer_our_addresses_for_hole_punch();"),
            "the liveness tick no longer refreshes our hole-punch candidates"
        );
        // Straight to DCUtR: raised through the swarm, a confirmed address is
        // dropped before any behaviour sees it (libp2p-swarm 0.47.1) — the first
        // build of this fix did exactly that, and its unit test passed.
        assert!(
            events.contains(".dcutr.on_swarm_event(")
                && events.contains("libp2p::swarm::FromSwarm::NewExternalAddrCandidate("),
            "our addresses no longer go straight to DCUtR"
        );
        assert!(
            !events.contains("ToSwarm::NewExternalAddrCandidate"),
            "a confirmed address raised as a swarm candidate is dropped by the swarm"
        );
    }

    #[test]
    fn a_bootstrap_entry_names_its_relay_and_never_this_node() {
        let relay = PeerId::random();
        let local = PeerId::random();
        let (pid, base) =
            bootstrap_relay(&format!("/dns4/relay.example/tcp/8810/p2p/{relay}"), &local)
                .expect("a bootstrap entry with a peer id names a relay");
        assert_eq!(pid, relay);
        assert_eq!(
            base,
            "/dns4/relay.example/tcp/8810".parse::<Multiaddr>().unwrap()
        );
        assert!(bootstrap_relay(&format!("/ip4/1.2.3.4/tcp/8810/p2p/{local}"), &local).is_none());
        assert!(bootstrap_relay("/ip4/1.2.3.4/tcp/8810", &local).is_none());
        assert!(bootstrap_relay("not an address", &local).is_none());
    }

    #[test]
    fn is_relay_circuit_addr_detects_circuit() {
        let relay_peer = PeerId::random();
        let base: Multiaddr = "/ip4/1.2.3.4/tcp/8800".parse().unwrap();

        // Our own relayed listen address is a circuit.
        assert!(is_relay_circuit_addr(&relay_listen_addr(
            &relay_peer,
            &base
        )));

        // A full relayed dial form (…/p2p-circuit/p2p/<target>) is a circuit.
        let target = PeerId::random();
        let full: Multiaddr =
            format!("/ip4/1.2.3.4/tcp/8800/p2p/{relay_peer}/p2p-circuit/p2p/{target}")
                .parse()
                .unwrap();
        assert!(is_relay_circuit_addr(&full));

        // A direct address is NOT a circuit — resetting the relay latch on a
        // plain listener close would needlessly re-reserve.
        let direct: Multiaddr = "/ip4/1.2.3.4/tcp/8800".parse().unwrap();
        assert!(!is_relay_circuit_addr(&direct));
        let quic: Multiaddr = "/ip4/1.2.3.4/udp/8800/quic-v1".parse().unwrap();
        assert!(!is_relay_circuit_addr(&quic));
    }

    #[test]
    fn relay_latch_clears_on_circuit_loss_and_rearms_recovery() {
        // Mirrors `note_relay_circuit_lost` + the liveness-tick fallback: once a
        // reserved circuit is lost the latch must clear, so the fallback (latch
        // false + not reachable) can re-fire and re-reserve. The one-shot tests
        // above cover idempotency *within* a single live reservation; this is the
        // recovery-after-loss case the latch previously blocked forever.
        let mut relay_activated = true; // reserved earlier this session

        // Circuit lost (relay restart / reservation expiry): drop the latch.
        if relay_activated {
            relay_activated = false;
        }
        assert!(
            !relay_activated,
            "latch must clear when the circuit is lost"
        );

        // Next liveness tick: latch clear → re-reserve, reachable or not.
        for reachable in [false, true] {
            assert!(
                reason_to_reserve(relay_activated, false, reachable).is_some(),
                "recovery must re-arm after the latch clears (reachable: {reachable})"
            );
        }
    }

    #[test]
    fn a_bare_p2p_address_is_not_a_direct_transport() {
        let bare: Multiaddr = "/p2p/12D3KooWKwvCNmumN89DftJbEC1yRcnP1YxVFKEXMLCo7EzifsaY"
            .parse()
            .unwrap();
        assert!(
            !addr_is_direct_transport(&bare),
            "no hop at all = relay-carried inbound"
        );
        let circuit: Multiaddr = "/ip4/212.132.104.177/udp/8800/quic-v1/p2p/12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G/p2p-circuit/p2p/12D3KooWKwvCNmumN89DftJbEC1yRcnP1YxVFKEXMLCo7EzifsaY".parse().unwrap();
        assert!(!addr_is_direct_transport(&circuit));
        assert!(
            is_relay_circuit_addr(&circuit),
            "the circuit check still sees an explicit circuit"
        );
        assert!(
            !is_relay_circuit_addr(&bare),
            "…but not the bare form — which is the whole reason the new helper exists"
        );
        let lan: Multiaddr = "/ip4/192.168.1.200/udp/50446/quic-v1".parse().unwrap();
        assert!(addr_is_direct_transport(&lan));
        let dns: Multiaddr = "/dns4/swarmllm.duckdns.org/tcp/8810".parse().unwrap();
        assert!(addr_is_direct_transport(&dns));
    }

    /// #576: a circuit whose relay is not connected waits for it; a direct
    /// address, and a circuit through a connected relay, are dialled now.
    #[test]
    fn a_circuit_waits_for_its_relays_connection() {
        let relay = PeerId::random();
        let other_relay = PeerId::random();
        let peer = PeerId::random();
        let circuit: Multiaddr =
            format!("/ip4/203.0.113.7/udp/8800/quic-v1/p2p/{relay}/p2p-circuit/p2p/{peer}")
                .parse()
                .unwrap();
        let dns_circuit: Multiaddr =
            format!("/dns4/relay.example/tcp/8810/p2p/{relay}/p2p-circuit/p2p/{peer}")
                .parse()
                .unwrap();
        let via_connected: Multiaddr =
            format!("/ip4/198.51.100.2/tcp/8810/p2p/{other_relay}/p2p-circuit/p2p/{peer}")
                .parse()
                .unwrap();
        let direct: Multiaddr = format!("/ip4/115.0.0.1/udp/49206/quic-v1/p2p/{peer}")
            .parse()
            .unwrap();

        assert_eq!(
            circuit_relay(&circuit),
            Some((relay, "/ip4/203.0.113.7/udp/8800/quic-v1".parse().unwrap()))
        );
        assert_eq!(
            circuit_relay(&dns_circuit),
            Some((relay, "/dns4/relay.example/tcp/8810".parse().unwrap()))
        );
        assert_eq!(circuit_relay(&direct), None);
        let bare_circuit: Multiaddr = format!("/p2p-circuit/p2p/{peer}").parse().unwrap();
        assert_eq!(
            circuit_relay(&bare_circuit),
            None,
            "a circuit naming no relay is not held"
        );
        let no_relay_addr: Multiaddr = format!("/p2p/{relay}/p2p-circuit/p2p/{peer}")
            .parse()
            .unwrap();
        assert_eq!(
            circuit_relay(&no_relay_addr),
            None,
            "a circuit naming no address for its relay is not held"
        );

        let (now, waiting) = circuits_waiting_for_their_relay(
            vec![
                circuit.clone(),
                direct.clone(),
                via_connected.clone(),
                dns_circuit.clone(),
            ],
            |r| *r == other_relay,
        );
        assert_eq!(now, vec![direct.clone(), via_connected.clone()]);
        assert_eq!(
            waiting
                .iter()
                .map(|(r, _, a)| (*r, a.clone()))
                .collect::<Vec<_>>(),
            vec![(relay, circuit.clone()), (relay, dns_circuit.clone())]
        );
        // With every relay connected nothing waits, and of a relay's circuits
        // only the first goes: the others would ride the same relay connection
        // as extra requests against the relay's per-source budget.
        let (now, waiting) = circuits_waiting_for_their_relay(
            vec![
                circuit.clone(),
                direct.clone(),
                dns_circuit.clone(),
                via_connected.clone(),
            ],
            |_| true,
        );
        assert_eq!(now, vec![circuit.clone(), direct, via_connected]);
        assert!(waiting.is_empty());
    }

    /// Which connection to a relay releases the circuits held for it, and as
    /// what (#576): a DIRECT one either way connects them; our dial answered
    /// through another relay fails them; one the relay opened to us through
    /// another relay waits for our own dial; a failed dial fails them only with
    /// no direct connection left. Each arm was red with its answer flipped.
    #[test]
    fn a_relays_connection_or_failure_is_read_as_the_relay_client_reads_it() {
        use libp2p::core::{ConnectedPoint, Endpoint};
        let dialed = |address: &str| ConnectedPoint::Dialer {
            address: address.parse().unwrap(),
            role_override: Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        };
        let accepted = |local: &str| ConnectedPoint::Listener {
            local_addr: local.parse().unwrap(),
            send_back_addr: "/ip4/203.0.113.9/tcp/40001".parse().unwrap(),
        };
        let relay = PeerId::random();
        let other_relay = PeerId::random();
        let through_other = format!("/ip4/198.51.100.2/tcp/8810/p2p/{other_relay}/p2p-circuit");
        let reached = |endpoint: &ConnectedPoint| RelayOutcome::of(RelayEvent::Reached(endpoint));

        assert_eq!(
            reached(&dialed("/ip4/198.51.100.1/tcp/8810")),
            Some(RelayOutcome::Connected),
            "our direct dial reached it"
        );
        assert_eq!(
            reached(&accepted("/ip4/0.0.0.0/tcp/8810")),
            Some(RelayOutcome::Connected),
            "it dialled us directly"
        );
        assert_eq!(
            reached(&dialed(&format!("{through_other}/p2p/{relay}"))),
            Some(RelayOutcome::Failed),
            "our dial was answered through another relay: no circuit runs over it"
        );
        assert_eq!(
            reached(&accepted(&through_other)),
            None,
            "it reached us through another relay: our own dial is still to come"
        );
        assert_eq!(
            RelayOutcome::of(RelayEvent::DialFailed {
                direct_connection_remains: false
            }),
            Some(RelayOutcome::Failed)
        );
        assert_eq!(
            RelayOutcome::of(RelayEvent::DialFailed {
                direct_connection_remains: true
            }),
            None,
            "a direct connection already released them as connected"
        );
    }

    /// #576: a relay's connection releases ONE circuit per peer, for at most
    /// [`CIRCUITS_RELEASED_PER_RELAY`] peers not connected, in the order held —
    /// all of them at once was 51-73 requests the relay refused. A peer past
    /// them whose hold was its whole dial is reported, so its failure path
    /// runs; a relay that failed dials only those, as given.
    #[test]
    fn a_relay_releases_one_circuit_each_to_a_few_peers() {
        let relay = PeerId::random();
        let peers: Vec<PeerId> = (0..7).map(|_| PeerId::random()).collect();
        let circuit = |peer: &PeerId, port: u16| -> Multiaddr {
            format!("/ip4/203.0.113.7/tcp/{port}/p2p/{relay}/p2p-circuit/p2p/{peer}")
                .parse()
                .unwrap()
        };
        let t0 = std::time::Instant::now();
        let mut store = CircuitsAwaitingRelay::default();
        for (i, p) in peers.iter().enumerate() {
            // Peers 4 and 6 were held by a dial that sent nothing else.
            let alone = i == 4 || i == 6;
            assert!(store.hold(relay, *p, circuit(p, 8810), alone, t0));
            assert!(store.hold(relay, *p, circuit(p, 8811), alone, t0));
        }
        let held = store.take(&relay, t0);
        let connected_peer = peers[1];
        let released = circuits_to_release(held.clone(), RelayOutcome::Connected, |p| {
            *p == connected_peer
        });
        assert_eq!(
            released.dial,
            vec![
                (peers[0], vec![circuit(&peers[0], 8810)], false),
                (peers[2], vec![circuit(&peers[2], 8810)], false),
                (peers[3], vec![circuit(&peers[3], 8810)], false),
            ],
            "one circuit each, connected peers skipped, the first three in held order"
        );
        assert_eq!(
            released.failed_alone,
            vec![peers[4], peers[6]],
            "a peer past the three whose hold was its whole dial is not dropped silently"
        );

        let failed = circuits_to_release(held, RelayOutcome::Failed, |p| *p == connected_peer);
        assert_eq!(
            failed.dial,
            vec![
                (
                    peers[4],
                    vec![circuit(&peers[4], 8810), circuit(&peers[4], 8811)],
                    true
                ),
                (
                    peers[6],
                    vec![circuit(&peers[6], 8810), circuit(&peers[6], 8811)],
                    true
                ),
            ],
            "a failed relay dials only the holds that were a whole dial, as given — \
             the others' own dial is still in flight and fails once"
        );
        assert!(failed.failed_alone.is_empty());
    }

    /// #576: held circuits are released once, merged per peer, dropped after
    /// [`CIRCUIT_HOLD`], and refused past the cap so the caller dials at once.
    #[test]
    fn held_circuits_are_released_when_their_relay_connects() {
        let relay = PeerId::random();
        let peer = PeerId::random();
        let a: Multiaddr = format!("/ip4/203.0.113.7/tcp/8810/p2p/{relay}/p2p-circuit/p2p/{peer}")
            .parse()
            .unwrap();
        let b: Multiaddr =
            format!("/ip4/203.0.113.7/udp/8800/quic-v1/p2p/{relay}/p2p-circuit/p2p/{peer}")
                .parse()
                .unwrap();
        let t0 = std::time::Instant::now();
        let mut held = CircuitsAwaitingRelay::default();
        assert!(held.hold(relay, peer, a.clone(), false, t0));
        assert!(held.hold(relay, peer, b.clone(), true, t0));
        assert!(
            held.hold(relay, peer, a.clone(), false, t0),
            "the same circuit twice is one"
        );
        assert!(
            held.take(&PeerId::random(), t0).is_empty(),
            "another relay releases nothing"
        );
        let taken = held.take(&relay, t0);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].peer, peer);
        assert_eq!(taken[0].circuits, vec![a.clone(), b]);
        assert!(taken[0].alone, "alone if any dial that held it was");
        assert!(held.take(&relay, t0).is_empty(), "released once");

        assert!(held.hold(relay, peer, a.clone(), false, t0));
        assert!(
            held.take(&relay, t0 + CIRCUIT_HOLD).is_empty(),
            "a relay that took longer than the hold releases nothing"
        );

        for _ in 0..MAX_HELD_CIRCUIT_PEERS {
            assert!(held.has_room(1, t0));
            assert!(held.hold(relay, PeerId::random(), a.clone(), false, t0));
        }
        let late = PeerId::random();
        assert!(!held.has_room(1, t0), "the cap is asked before holding");
        assert!(
            !held.hold(relay, late, a.clone(), false, t0),
            "past the cap the caller dials at once"
        );
        // Expired holds make room again.
        assert!(held.has_room(1, t0 + CIRCUIT_HOLD));
        assert!(held.hold(relay, late, a, false, t0 + CIRCUIT_HOLD));
    }
}
