//! Pure helpers for the network manager — address filtering, event naming,
//! IP extraction. Kept separate from the `NetworkManager` impl so they can be
//! unit-tested in isolation and do not bloat the main event loop file.

use libp2p::swarm::SwarmEvent;
use libp2p::Multiaddr;

use super::behaviour::SwarmBehaviourEvent;

/// Append `/p2p/<peer_id>` to `addr` unless it already terminates in a peer-id
/// component. A relay-circuit listener ends in `/p2p-circuit`, so it correctly
/// gets the id appended (`.../p2p-circuit/p2p/<peer>` — the canonical relayed
/// dial form). A bare `/ip4/.../tcp/port` address gets the id appended. An
/// address that already names a peer is returned verbatim so we never
/// double-append.
pub(crate) fn ensure_p2p_suffix(addr: Multiaddr, peer_id: libp2p::PeerId) -> Multiaddr {
    if matches!(
        addr.iter().last(),
        Some(libp2p::multiaddr::Protocol::P2p(_))
    ) {
        addr
    } else {
        addr.with(libp2p::multiaddr::Protocol::P2p(peer_id))
    }
}

/// Which peer does this address lead to?
///
/// The LAST `/p2p/` component names the target. A relay-circuit address is
/// `…/p2p/<relay>/p2p-circuit/p2p/<target>`, so reading the FIRST one yields
/// the RELAY — and a dial built from that asks libp2p to reach the relay at an
/// address that resolves to somebody else, while every "do we already know
/// this peer?" check upstream asks about the wrong node.
pub(crate) fn target_peer_from_address(addr: &Multiaddr) -> Option<libp2p::PeerId> {
    addr.iter()
        .filter_map(|proto| match proto {
            libp2p::multiaddr::Protocol::P2p(pid) => Some(pid),
            _ => None,
        })
        .last()
}

/// Terminate a peer's advertised address with `/p2p/<peer_id>` so whoever
/// receives it can tell **whose** address it is.
///
/// An address is the only thing a PEX response carries, so it has to answer
/// that question on its own: the receiver needs it to skip a peer it is already
/// connected to, and to apply the not-a-SwarmLLM-node gate. Returns the address
/// unchanged when the peer id is unknown or the string does not parse — the
/// receiver then falls back to resolving it from its own registry.
pub(crate) fn label_address_with_peer(addr: &str, peer_id: Option<libp2p::PeerId>) -> String {
    let Some(peer_id) = peer_id else {
        return addr.to_string();
    };
    match addr.parse::<Multiaddr>() {
        Ok(parsed) => ensure_p2p_suffix(parsed, peer_id).to_string(),
        Err(_) => addr.to_string(),
    }
}

/// Check if a multiaddr string contains a private/loopback/link-local/CGN IP.
/// Used for PEX filtering to prevent leaking internal topology.
pub(crate) fn is_non_public_addr(addr_str: &str) -> bool {
    match addr_str.parse::<Multiaddr>() {
        Ok(addr) => multiaddr_is_non_public(&addr),
        Err(_) => true, // unparseable addresses are not public
    }
}

fn multiaddr_is_non_public(addr: &Multiaddr) -> bool {
    addr.iter().any(|proto| match proto {
        libp2p::multiaddr::Protocol::Ip4(ip) => is_non_public_ipv4_bytes(&ip.octets()),
        libp2p::multiaddr::Protocol::Ip6(ip) => is_non_public_ipv6(&ip),
        _ => false,
    })
}

/// The most of a peer's advertised addresses kept in its registry entry
/// (`PeerInfo::addresses`), which peer exchange, the next-hop dial and invite
/// codes read.
pub(crate) const PEER_ADDRESSES_KEPT: usize = 8;

/// The addresses of a peer worth keeping, at most `cap`, ranked by use to
/// OTHER machines: public, then private, then loopback and unspecified (kept
/// for nodes on one host — rigs, a second node on one PC — but first to fall
/// past the cap); within each, direct before a relay circuit and QUIC before
/// TCP, and otherwise in the order advertised.
///
/// The cap used to take the first 8 as advertised. A peer with Docker,
/// Tailscale and LAN interfaces advertises 12, in a different order each time.
/// So whichever of its two public addresses fell past the eighth never
/// reached peer exchange, and a fresh node met the Melbourne peer over TCP or
/// QUIC by coin toss (2026-10-23, `pexrace.sh`). Over TCP that means Cubic
/// plus slow start after idle, instead of the BBR every QUIC connection runs.
/// The order is go-libp2p's `DefaultDialRanker`'s: QUIC first, TCP 250 ms
/// later (RFC 8305), relays after both, "because the goal is to end up with a
/// QUIC connection". A receiver that dials one address at a time (before
/// v0.3.249) then takes the QUIC one.
pub(crate) fn addresses_worth_passing_on(listen_addrs: &[Multiaddr], cap: usize) -> Vec<String> {
    use libp2p::multiaddr::Protocol;
    let reach = |a: &Multiaddr| -> u8 {
        let this_host_only = a.iter().any(|p| match p {
            Protocol::Ip4(ip) => ip.is_loopback() || ip.is_unspecified(),
            Protocol::Ip6(ip) => ip.is_loopback() || ip.is_unspecified(),
            _ => false,
        });
        if this_host_only {
            2
        } else {
            u8::from(multiaddr_is_non_public(a))
        }
    };
    let mut ranked: Vec<&Multiaddr> = listen_addrs.iter().collect();
    ranked.sort_by_key(|a| {
        (
            reach(a),
            !crate::network::relay::addr_is_direct_transport(a),
            !a.iter().any(|p| matches!(p, Protocol::QuicV1)),
        )
    });
    ranked
        .into_iter()
        .take(cap)
        .map(|a| a.to_string())
        .collect()
}

/// How many addresses a peer-exchange answer names in all, and at most how many
/// of one peer's (#465).
pub(crate) const PEX_ANSWER_ADDRESSES: usize = 20;
pub(crate) const PEX_ADDRESSES_PER_PEER: usize = 2;

/// The addresses a peer-exchange answer names (#465): each peer's best
/// `PEX_ADDRESSES_PER_PEER` (in the order the registry keeps them, ranked by
/// `addresses_worth_passing_on`), connected peers before the rest, and within
/// each the peers in a fresh random order every answer — at most
/// `PEX_ANSWER_ADDRESSES`. `peers` is (connected, the peer's addresses that may
/// be passed on).
///
/// Taken in the registry's own order, every address of the first few peers
/// filled the answer, the same peers each time: a node late in that order was
/// never named however often the anchor was asked, and a computer that cannot be
/// dialled — whose one way back to a peer whose address changed is an answer
/// naming it — waited on luck (India 14 min, the Australian peer longer,
/// 2026-11-16). Prior art: Bitcoin Core answers `getaddr` with a random subset
/// of its address manager, never a fixed prefix.
///
/// `circuits` are the computers that reach the swarm only through THIS node,
/// each as [`bare_circuit_through`] names it (#586): at most
/// `PEX_CIRCUITS_NAMED`, in a fresh random order, FIRST — a receiver dials a
/// few entries an answer (`MAX_PEX_DIALS` in `manager/dht.rs`), and a peer it
/// can find elsewhere does not need the slot as much as a computer nobody
/// else can name.
pub(crate) fn pex_answer<R: rand::Rng + ?Sized>(
    mut peers: Vec<(bool, Vec<String>)>,
    mut circuits: Vec<String>,
    rng: &mut R,
) -> Vec<String> {
    use rand::seq::SliceRandom;
    circuits.shuffle(rng);
    circuits.truncate(PEX_CIRCUITS_NAMED);
    peers.shuffle(rng);
    // Stable: the shuffle survives within the connected and the rest.
    peers.sort_by_key(|(connected, _)| !connected);
    circuits
        .into_iter()
        .chain(
            peers
                .into_iter()
                .flat_map(|(_, addrs)| a_peers_best_for_pex(addrs)),
        )
        .take(PEX_ANSWER_ADDRESSES)
        .collect()
}

/// The most computers one peer-exchange answer names by a circuit through the
/// answerer (#586), leaving the receiver's last dial of an answer for the rest.
pub(crate) const PEX_CIRCUITS_NAMED: usize = 4;

/// A computer that reserved a relay slot on THIS node over its own network
/// (`relay::OwnNetworkReservers`), as a peer-exchange answer names it (#586):
/// `/p2p/<this node>/p2p-circuit/p2p/<it>`, with no address of this node in
/// front. The receiver puts there the address of the connection it already
/// has to this node ([`pex_entry_to_dial`]), so none of this node's private
/// addresses travels — a bridge behind NAT names its Tailscale or LAN address
/// in every circuit it listens on, which is why its reservers' own circuit
/// addresses never pass `is_non_public_addr` and were never passed on.
pub(crate) fn bare_circuit_through(relay: libp2p::PeerId, reserver: libp2p::PeerId) -> String {
    use libp2p::multiaddr::Protocol;
    Multiaddr::empty()
        .with(Protocol::P2p(relay))
        .with(Protocol::P2pCircuit)
        .with(Protocol::P2p(reserver))
        .to_string()
}

/// The computers a peer-exchange answer for `asker` names by a bare circuit
/// through this node (#586): those reserved on it over its own network, the
/// record live and the computer still connected, never the asker itself — and
/// none while this node carries no circuits, or to an asker that does not read
/// the bare form (`features::PEX_CIRCUITS`; an older node would dial it as
/// given, and fail).
pub(crate) fn circuits_to_name(
    relay_for: crate::network::relay::RelayFor,
    asker_reads_them: bool,
    here: libp2p::PeerId,
    asker: &libp2p::PeerId,
    reservers: &crate::network::relay::OwnNetworkReservers,
    connected: impl Fn(&libp2p::PeerId) -> bool,
) -> Vec<String> {
    if relay_for == crate::network::relay::RelayFor::Nobody || !asker_reads_them {
        return Vec::new();
    }
    reservers
        .iter()
        .filter(|entry| {
            entry.key() != asker
                && crate::network::relay::own_network_reserver_holds(*entry.value())
                && connected(entry.key())
        })
        .map(|entry| bare_circuit_through(here, *entry.key()))
        .collect()
}

/// What an entry of `answerer`'s peer-exchange answer is dialled at, or `None`
/// — the one reading of an entry (#586).
///
/// A circuit through `answerer` itself (`…/p2p/<answerer>/p2p-circuit/p2p/<it>`,
/// the bare form [`bare_circuit_through`] writes) is dialled behind
/// `answerer_at`, the remote address of this node's own DIRECT connection to
/// the answerer, whatever address the entry put there: libp2p's relay client
/// opens a circuit over a connection it already holds to the relay
/// (`libp2p-relay` 0.21.1 `priv_client.rs`, `DialReq`), so the dial reaches
/// nothing new, and if that connection has just closed it redials only the
/// address this node already reached the answerer at. With no such connection
/// the entry is dropped: its relay address would be the answerer's word.
/// Every other entry is dialled only where it is public — the guard against an
/// answer steering this node's dials into its own network.
pub(crate) fn pex_entry_to_dial(
    entry: &str,
    answerer: libp2p::PeerId,
    answerer_at: Option<&Multiaddr>,
) -> Option<Multiaddr> {
    use libp2p::multiaddr::Protocol;
    let addr: Multiaddr = entry.parse().ok()?;
    let parts: Vec<Protocol<'_>> = addr.iter().collect();
    let circuit = parts.iter().position(|p| matches!(p, Protocol::P2pCircuit));
    let relay = circuit
        .and_then(|i| i.checked_sub(1))
        .and_then(|i| match parts[i] {
            Protocol::P2p(relay) => Some(relay),
            _ => None,
        });
    let (Some(at_circuit), Some(relay)) = (circuit, relay) else {
        return (!multiaddr_is_non_public(&addr)).then_some(addr);
    };
    if relay != answerer {
        return (!multiaddr_is_non_public(&addr)).then_some(addr);
    }
    let &[Protocol::P2p(reserver)] = &parts[at_circuit + 1..] else {
        return None;
    };
    let at: Multiaddr = answerer_at?
        .iter()
        .take_while(|p| !matches!(p, Protocol::P2p(_) | Protocol::P2pCircuit))
        .collect();
    if at.is_empty() {
        return None;
    }
    Some(
        at.with(Protocol::P2p(answerer))
            .with(Protocol::P2pCircuit)
            .with(Protocol::P2p(reserver)),
    )
}

/// A peer's `PEX_ADDRESSES_PER_PEER` (2) for a peer-exchange answer: its best,
/// then its best over the OTHER transport where it has one — QUIC ranks first
/// (`addresses_worth_passing_on`), so a peer listening on IPv4 and IPv6 had its
/// two QUIC addresses named and no TCP one, and a receiver whose UDP is blocked
/// had nothing to dial (review, 2026-11-16).
fn a_peers_best_for_pex(addrs: Vec<String>) -> Vec<String> {
    let is_quic = |a: &str| a.contains("/quic");
    let Some(first) = addrs.first().cloned() else {
        return Vec::new();
    };
    let other = addrs
        .iter()
        .skip(1)
        .position(|a| is_quic(a) != is_quic(&first))
        .map(|i| i + 1)
        .unwrap_or(1);
    let mut picked = vec![first];
    picked.extend(addrs.into_iter().nth(other));
    picked.truncate(PEX_ADDRESSES_PER_PEER);
    picked
}

/// The `arm=` a slow swarm event is reported under (`DIAG: network event loop
/// stalled`): its kind, and for a request-response event which way it went
/// and the message it carried — `swarm_event:RequestResponse:in:ShardTransfer`.
/// `RequestResponse` alone named every direct message at once, so none of the
/// stalls reported under it could be traced to its handler (#314, 2026-11-02).
/// The names are the traffic meter's, so a stall reads against the same kinds
/// `direct_by_kind` counts.
pub(crate) fn swarm_event_arm(event: &SwarmEvent<SwarmBehaviourEvent>) -> String {
    use crate::network::protocol::{request_kind, response_kind};
    use libp2p::request_response::{Event, Message};
    let name = swarm_event_name(event);
    let SwarmEvent::Behaviour(SwarmBehaviourEvent::RequestResponse(rr)) = event else {
        return format!("swarm_event:{name}");
    };
    // No `_` arm: a new event kind must be named here, not reported as its
    // neighbour.
    let (way, what) = match rr {
        Event::Message {
            message: Message::Request { request, .. },
            ..
        } => ("in", request_kind(request)),
        Event::Message {
            message: Message::Response { response, .. },
            ..
        } => ("reply", response_kind(response)),
        Event::OutboundFailure { .. } => ("failed", "outbound"),
        Event::InboundFailure { .. } => ("failed", "inbound"),
        Event::ResponseSent { .. } => ("sent", "response"),
    };
    format!("swarm_event:{name}:{way}:{what}")
}

/// Get a human-readable name for a SwarmEvent (for debug logging).
pub(crate) fn swarm_event_name(event: &SwarmEvent<SwarmBehaviourEvent>) -> &'static str {
    match event {
        SwarmEvent::Behaviour(b) => match b {
            SwarmBehaviourEvent::Gossipsub(_) => "Gossipsub",
            SwarmBehaviourEvent::RequestResponse(_) => "RequestResponse",
            SwarmBehaviourEvent::Kademlia(_) => "Kademlia",
            SwarmBehaviourEvent::Identify(_) => "Identify",
            SwarmBehaviourEvent::AutonatClient(_) => "AutoNATClient",
            SwarmBehaviourEvent::AutonatServer(_) => "AutoNATServer",
            SwarmBehaviourEvent::Dcutr(_) => "DCUtR",
            SwarmBehaviourEvent::Upnp(_) => "UPnP",
            SwarmBehaviourEvent::RelayClient(_) => "RelayClient",
            SwarmBehaviourEvent::RelayServer(_) => "RelayServer",
            SwarmBehaviourEvent::ConnectionLimits(_) => "ConnectionLimits",
            SwarmBehaviourEvent::BlockedPeers(_) => "BlockedPeers",
            SwarmBehaviourEvent::Mdns(_) => "mDNS",
            SwarmBehaviourEvent::PipelineStream(_) => "PipelineStream",
        },
        SwarmEvent::ConnectionEstablished { .. } => "ConnectionEstablished",
        SwarmEvent::ConnectionClosed { .. } => "ConnectionClosed",
        SwarmEvent::IncomingConnection { .. } => "IncomingConnection",
        SwarmEvent::IncomingConnectionError { .. } => "IncomingConnectionError",
        SwarmEvent::OutgoingConnectionError { .. } => "OutgoingConnectionError",
        SwarmEvent::NewListenAddr { .. } => "NewListenAddr",
        SwarmEvent::ExpiredListenAddr { .. } => "ExpiredListenAddr",
        SwarmEvent::ListenerClosed { .. } => "ListenerClosed",
        SwarmEvent::ListenerError { .. } => "ListenerError",
        SwarmEvent::Dialing { .. } => "Dialing",
        SwarmEvent::NewExternalAddrCandidate { .. } => "NewExternalAddrCandidate",
        SwarmEvent::ExternalAddrConfirmed { .. } => "ExternalAddrConfirmed",
        SwarmEvent::ExternalAddrExpired { .. } => "ExternalAddrExpired",
        _ => "Unknown",
    }
}

/// Check whether a 4-byte IPv4 address is non-public (loopback, RFC 1918,
/// link-local, CGN/Tailscale, unspecified). Single source of truth for the
/// "this peer's IP shouldn't count toward subnet anti-gaming or PEX leakage"
/// rule. Mirrors the parse-from-string `is_non_public_addr` for callers that
/// already have raw bytes (Identify handler, anti-gaming subnet tracker).
pub(crate) fn is_non_public_ipv4_bytes(b: &[u8; 4]) -> bool {
    let ip = std::net::Ipv4Addr::new(b[0], b[1], b[2], b[3]);
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_unspecified()
        // RFC 6598 CGN / Tailscale 100.64.0.0/10
        || (b[0] == 100 && (64..128).contains(&b[1]))
        // link-local metadata
        || ip == std::net::Ipv4Addr::new(169, 254, 169, 254)
}

/// The IPv6 half of [`is_non_public_ipv4_bytes`]: loopback, link-local
/// (`fe80::/10`) and unique-local (`fc00::/7`).
pub(crate) fn is_non_public_ipv6(ip: &std::net::Ipv6Addr) -> bool {
    ip.is_loopback()
        || (ip.segments()[0] & 0xffc0) == 0xfe80 // link-local
        || (ip.segments()[0] & 0xfe00) == 0xfc00 // unique local (fd/fc)
}

/// Extract IPv4 bytes from a multiaddr, if present.
pub(crate) fn extract_ipv4_bytes(addr: &Multiaddr) -> Option<[u8; 4]> {
    for proto in addr.iter() {
        if let libp2p::multiaddr::Protocol::Ip4(ip) = proto {
            return Some(ip.octets());
        }
    }
    None
}

/// Which network an address reaches this node from — see [`NetGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Network {
    /// A public IPv4 address's /16.
    Ipv4Slash16([u8; 2]),
    /// A public IPv6 address's /32.
    Ipv6Slash32([u8; 4]),
    /// A private, loopback, link-local or CGN address: the host itself.
    Host(std::net::IpAddr),
    /// A host name this node's own configuration dials (a bootstrap address),
    /// by the first 8 bytes of a BLAKE3 hash of it.
    Configured([u8; 8]),
    /// No IP and no name of ours: ONE network for every such address.
    Unaddressed,
}

impl Network {
    /// The network of a DIRECT connection's address: its first IP, or its
    /// first host name if that is one of `names`.
    pub(crate) fn of_address(addr: &Multiaddr, names: &ConfiguredNames) -> Self {
        use libp2p::multiaddr::Protocol;
        for proto in addr.iter() {
            match &proto {
                Protocol::Ip4(ip) => return Self::of_ipv4(*ip),
                Protocol::Ip6(ip) => return Self::of_ipv6(*ip),
                Protocol::P2pCircuit => break,
                other => {
                    if let Some(name) = dns_name(other) {
                        return names.network_of(name);
                    }
                }
            }
        }
        Self::Unaddressed
    }

    fn of_ipv4(ip: std::net::Ipv4Addr) -> Self {
        let o = ip.octets();
        if is_non_public_ipv4_bytes(&o) {
            Self::Host(ip.into())
        } else {
            Self::Ipv4Slash16([o[0], o[1]])
        }
    }

    fn of_ipv6(ip: std::net::Ipv6Addr) -> Self {
        match ip.to_ipv4_mapped() {
            Some(v4) => Self::of_ipv4(v4),
            None if is_non_public_ipv6(&ip) => Self::Host(ip.into()),
            None => {
                let o = ip.octets();
                Self::Ipv6Slash32([o[0], o[1], o[2], o[3]])
            }
        }
    }

    /// A tag, then the prefix.
    fn key_bytes(&self) -> [u8; 17] {
        let mut out = [0u8; 17];
        match self {
            Self::Ipv4Slash16(p) => {
                out[0] = 1;
                out[1..3].copy_from_slice(p);
            }
            Self::Ipv6Slash32(p) => {
                out[0] = 2;
                out[1..5].copy_from_slice(p);
            }
            Self::Host(std::net::IpAddr::V4(ip)) => {
                out[0] = 3;
                out[1..5].copy_from_slice(&ip.octets());
            }
            Self::Host(std::net::IpAddr::V6(ip)) => {
                out[0] = 4;
                out[1..17].copy_from_slice(&ip.octets());
            }
            Self::Configured(h) => {
                out[0] = 5;
                out[1..9].copy_from_slice(h);
            }
            Self::Unaddressed => {}
        }
        out
    }
}

/// The host names this node's own configuration dials — its bootstrap
/// addresses — which are the only names that count as a network of their own.
/// libp2p records a dial by the address it was given, unresolved, so the
/// default anchor (`/dns4/swarmllm.duckdns.org/…`) has no IP to count by.
#[derive(Default)]
pub(crate) struct ConfiguredNames(Vec<String>);

impl ConfiguredNames {
    pub(crate) fn of_bootstrap(addresses: &[String]) -> Self {
        let mut names = Vec::new();
        for addr in addresses.iter().filter_map(|a| a.parse::<Multiaddr>().ok()) {
            for proto in addr.iter() {
                if let Some(name) = dns_name(&proto) {
                    let name = name.to_ascii_lowercase();
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }
            }
        }
        Self(names)
    }

    fn network_of(&self, name: &str) -> Network {
        let name = name.to_ascii_lowercase();
        if self.0.contains(&name) {
            let hash = blake3::hash(name.as_bytes());
            Network::Configured(hash.as_bytes()[..8].try_into().expect("8 bytes"))
        } else {
            Network::Unaddressed
        }
    }
}

/// The relay a circuit address runs through: the peer named just before
/// `/p2p-circuit`.
fn circuit_relay(addr: &Multiaddr) -> Option<libp2p::PeerId> {
    use libp2p::multiaddr::Protocol;
    let mut relay = None;
    for proto in addr.iter() {
        match proto {
            Protocol::P2p(id) => relay = Some(id),
            Protocol::P2pCircuit => return relay,
            _ => {}
        }
    }
    None
}

fn dns_name<'a>(proto: &'a libp2p::multiaddr::Protocol<'a>) -> Option<&'a str> {
    use libp2p::multiaddr::Protocol;
    match proto {
        Protocol::Dns(n) | Protocol::Dns4(n) | Protocol::Dns6(n) | Protocol::Dnsaddr(n) => Some(n),
        _ => None,
    }
}

/// Which network a connection reaches this node from — the unit a resource
/// shared out per sender is counted by (FUTURE_WORK #299: the relayed-body
/// replay memory). A key pair costs nothing to mint and an address in another
/// network does, so a share per PeerId is a share per wish.
///
/// Bitcoin Core's rule (`NetGroupManager::GetGroup`): a public IPv4 address
/// counts as its /16, a public IPv6 address as its /32. Departures:
/// - a private, loopback, link-local or CGN address counts as its HOST, where
///   Bitcoin pools every unroutable address into one group: a peer can show
///   such a source only from inside that network, and pooling would put every
///   machine on a LAN behind one share. Anyone inside it can still add hosts
///   (a tailnet, a LAN) — an accepted risk, the network being the owner's;
/// - a host name counts as a network only when this node's own configuration
///   names it ([`ConfiguredNames`]); any other name is the peer's to choose,
///   so it is [`Network::Unaddressed`], one network for all of them;
/// - a relay circuit is [`NetGroup::Circuit`] of its relay's network — never
///   the relay's own share, which an attacker reaching this node through that
///   relay's circuits could otherwise fill (security review of #299: the
///   anchor relays for every NAT'd node) — and that network is the one the
///   connection TO the relay was counted in, never an address written in the
///   circuit's (see [`Self::of_connection`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NetGroup {
    /// A direct connection from this network.
    Direct(Network),
    /// A circuit through a relay whose own connection is in this network.
    Circuit(Network),
}

impl NetGroup {
    /// Where a peer with no connection on record is counted.
    pub(crate) const UNADDRESSED: Self = Self::Direct(Network::Unaddressed);

    /// The network of one connection, from the swarm's own record of it.
    ///
    /// A circuit's is `Circuit` of `relay_network(relay)`, the network this
    /// node's own connection to the relay was counted in — never an IP or a
    /// name written in the circuit's address. libp2p-relay 0.21 opens a circuit
    /// over an existing connection to the relay and never dials the address it
    /// was handed (`priv_client.rs`, `DialReq` and the reservation alike), so
    /// that part says whatever its advertiser wrote (second security-review
    /// pass on #299: one relay plus a PEX reply of fake prefixes minted a group
    /// per prefix). The relay's peer id IS authenticated — the circuit runs
    /// over the connection to it. An inbound circuit is found by the address it
    /// arrived on, since libp2p-relay's listener reports the remote as a bare
    /// `/p2p/<source>` (gotcha #179).
    pub(crate) fn of_connection(
        endpoint: &libp2p::core::ConnectedPoint,
        names: &ConfiguredNames,
        relay_network: impl Fn(&libp2p::PeerId) -> Option<Network>,
    ) -> Self {
        use crate::network::relay::is_relay_circuit_addr;
        let (circuit, remote) = match endpoint {
            libp2p::core::ConnectedPoint::Dialer { address, .. } => {
                (is_relay_circuit_addr(address).then_some(address), address)
            }
            libp2p::core::ConnectedPoint::Listener {
                local_addr,
                send_back_addr,
            } => (
                is_relay_circuit_addr(local_addr).then_some(local_addr),
                send_back_addr,
            ),
        };
        match circuit {
            Some(addr) => Self::Circuit(
                circuit_relay(addr)
                    .and_then(|relay| relay_network(&relay))
                    .unwrap_or(Network::Unaddressed),
            ),
            None => Self::Direct(Network::of_address(remote, names)),
        }
    }

    /// The bytes that name this group: direct or circuit, then the network.
    pub(crate) fn key_bytes(&self) -> [u8; 18] {
        let (tag, network) = match self {
            Self::Direct(n) => (0, n),
            Self::Circuit(n) => (1, n),
        };
        let mut out = [0u8; 18];
        out[0] = tag;
        out[1..].copy_from_slice(&network.key_bytes());
        out
    }
}

#[cfg(test)]
mod netgroup_tests {
    use super::{ConfiguredNames, NetGroup, Network};
    use libp2p::core::{ConnectedPoint, Endpoint};
    use libp2p::{Multiaddr, PeerId};

    fn net(s: &str) -> Network {
        Network::of_address(
            &s.parse::<Multiaddr>().expect("test multiaddr"),
            &ConfiguredNames::default(),
        )
    }

    fn dialed(address: &str) -> ConnectedPoint {
        ConnectedPoint::Dialer {
            address: address.parse().unwrap(),
            role_override: Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        }
    }

    fn default_names() -> ConfiguredNames {
        ConfiguredNames::of_bootstrap(&crate::config::network::default_bootstrap_peers())
    }

    /// FUTURE_WORK #299: what it costs to be a second group. A public address
    /// is its /16 (IPv4) or /32 (IPv6), so another port, another host in the
    /// same block or an IPv4-mapped spelling is the same group; a private
    /// address is its own host; and nothing a peer names freely — a DNS name,
    /// a circuit relay with no connection here — buys a group of its own.
    #[test]
    fn a_group_is_a_network_not_a_name() {
        let a = net("/ip4/203.0.113.5/tcp/8810");
        assert_eq!(a, Network::Ipv4Slash16([203, 0]));
        assert_eq!(a, net("/ip4/203.0.200.9/udp/8800/quic-v1"));
        assert_eq!(a, net("/ip6/::ffff:203.0.7.7/tcp/1"));
        assert_ne!(a, net("/ip4/203.1.113.5/tcp/8810"));

        assert_eq!(
            net("/ip6/2001:db8:1:2::5/tcp/1"),
            net("/ip6/2001:db8:ffff::9/tcp/2")
        );
        assert_ne!(net("/ip6/2001:db8::1/tcp/1"), net("/ip6/2001:db9::1/tcp/1"));

        for (one, other) in [
            ("/ip4/192.168.1.10/tcp/1", "/ip4/192.168.1.11/tcp/1"),
            ("/ip4/100.64.0.1/tcp/1", "/ip4/100.64.0.2/tcp/1"),
            ("/ip6/fd00::1/tcp/1", "/ip6/fd00::2/tcp/1"),
        ] {
            assert!(matches!(net(one), Network::Host(_)), "{one}");
            assert_ne!(net(one), net(other), "two LAN machines are two groups");
        }

        assert_eq!(net("/dns4/a.example/tcp/1"), Network::Unaddressed);
        assert_eq!(net("/dns4/b.example/tcp/1"), Network::Unaddressed);
        let unknown_relay = format!(
            "/p2p/{}/p2p-circuit/p2p/{}",
            PeerId::random(),
            PeerId::random()
        );
        assert_eq!(
            NetGroup::of_connection(&dialed(&unknown_relay), &default_names(), |_| None),
            NetGroup::Circuit(Network::Unaddressed)
        );

        let groups = [
            NetGroup::Direct(a),
            NetGroup::Direct(net("/ip6/2001:db8::1/tcp/1")),
            NetGroup::Direct(net("/ip4/192.168.1.10/tcp/1")),
            NetGroup::Direct(net("/ip6/fd00::1/tcp/1")),
            NetGroup::UNADDRESSED,
            NetGroup::Circuit(Network::Unaddressed),
            NetGroup::Circuit(a),
            NetGroup::Direct(Network::Configured([7; 8])),
        ];
        for (i, x) in groups.iter().enumerate() {
            for y in &groups[i + 1..] {
                assert_ne!(x.key_bytes(), y.key_bytes(), "{x:?} vs {y:?}");
            }
        }
    }

    /// Security review of #299: libp2p records a dial by the name it was
    /// given, so the default anchor has no IP. Its name — ours, from the
    /// configuration — is a network of its own; any other name is the peer's
    /// choice and counts with every unaddressed one, never with the anchor.
    #[test]
    fn only_a_name_this_node_configured_is_a_network_of_its_own() {
        let names = default_names();
        let of = |s: &str| Network::of_address(&s.parse().unwrap(), &names);
        let anchor = of("/dns4/swarmllm.duckdns.org/tcp/8810");
        assert!(matches!(anchor, Network::Configured(_)));
        assert_eq!(anchor, of("/dns4/SwarmLLM.duckdns.org/udp/8800/quic-v1"));
        assert_eq!(of("/dns4/elsewhere.example/tcp/8810"), Network::Unaddressed);
        assert_eq!(of("/dns4/a.example/tcp/1"), of("/dns6/b.example/tcp/1"));
    }

    /// A circuit is counted by the network of this node's own connection to
    /// its relay — whichever side the swarm saw it from (an inbound one's
    /// remote is a bare `/p2p/<source>`, so its relay is read from the address
    /// it arrived on) — never as the relay's own direct share, and never by the
    /// IP or name its address carries, which nobody dialed (second
    /// security-review pass on #299).
    #[test]
    fn a_circuit_is_counted_by_its_relays_own_connection() {
        let names = default_names();
        let relay = PeerId::random();
        let relays_network = Network::Ipv4Slash16([198, 51]);
        let relay_network = |p: &PeerId| (*p == relay).then_some(relays_network);
        let through_relay = NetGroup::Circuit(relays_network);

        for written in [
            "/ip4/198.51.100.7",
            "/ip4/1.0.0.1",
            "/dns4/swarmllm.duckdns.org",
        ] {
            let circuit = format!("{written}/tcp/8810/p2p/{relay}/p2p-circuit");
            assert_eq!(
                NetGroup::of_connection(
                    &dialed(&format!("{circuit}/p2p/{}", PeerId::random())),
                    &names,
                    relay_network
                ),
                through_relay,
                "{written}: a dialed circuit names no network of its own"
            );
            for _ in 0..2 {
                let inbound = ConnectedPoint::Listener {
                    local_addr: circuit.parse().unwrap(),
                    send_back_addr: format!("/p2p/{}", PeerId::random()).parse().unwrap(),
                };
                assert_eq!(
                    NetGroup::of_connection(&inbound, &names, relay_network),
                    through_relay,
                    "{written}: one group per relay, never one per source"
                );
            }
        }
        assert_ne!(through_relay, NetGroup::Direct(relays_network));

        let direct = ConnectedPoint::Listener {
            local_addr: "/ip4/0.0.0.0/tcp/8810".parse().unwrap(),
            send_back_addr: "/ip4/203.0.113.5/tcp/40000".parse().unwrap(),
        };
        assert_eq!(
            NetGroup::of_connection(&direct, &names, relay_network),
            NetGroup::Direct(Network::Ipv4Slash16([203, 0]))
        );
    }
}

#[cfg(test)]
mod pex_address_tests {
    use super::{
        a_peers_best_for_pex, addresses_worth_passing_on, bare_circuit_through, circuits_to_name,
        label_address_with_peer, pex_answer, pex_entry_to_dial, target_peer_from_address,
        PEER_ADDRESSES_KEPT, PEX_ADDRESSES_PER_PEER, PEX_ANSWER_ADDRESSES, PEX_CIRCUITS_NAMED,
    };
    use libp2p::Multiaddr;

    /// 40 peers of 4 addresses each, as an anchor's registry holds them.
    fn registry(connected: usize) -> Vec<(bool, Vec<String>)> {
        (0..40)
            .map(|i| {
                let addrs = (0..4)
                    .map(|j| format!("/ip4/8.8.{i}.{j}/tcp/8810"))
                    .collect();
                (i < connected, addrs)
            })
            .collect()
    }

    fn named(answer: &[String]) -> std::collections::HashSet<String> {
        answer
            .iter()
            .map(|a| a.split('.').nth(2).unwrap().to_string())
            .collect()
    }

    #[test]
    fn a_peer_exchange_answer_names_many_peers_a_few_addresses_each() {
        let answer = pex_answer(registry(40), Vec::new(), &mut rand::thread_rng());
        assert_eq!(answer.len(), PEX_ANSWER_ADDRESSES);
        assert_eq!(
            named(&answer).len(),
            PEX_ANSWER_ADDRESSES / PEX_ADDRESSES_PER_PEER
        );
        // Each peer's FIRST addresses: the registry keeps them best first.
        assert!(answer
            .iter()
            .all(|a| a.ends_with(".0/tcp/8810") || a.ends_with(".1/tcp/8810")));
    }

    #[test]
    fn a_dual_stack_peer_is_named_by_both_transports() {
        let quic4 = "/ip4/1.2.3.4/udp/8800/quic-v1".to_string();
        let quic6 = "/ip6/2001:db8::1/udp/8800/quic-v1".to_string();
        let tcp4 = "/ip4/1.2.3.4/tcp/8810".to_string();
        let tcp6 = "/ip6/2001:db8::1/tcp/8810".to_string();
        assert_eq!(
            a_peers_best_for_pex(vec![quic4.clone(), quic6.clone(), tcp4.clone(), tcp6]),
            vec![quic4.clone(), tcp4.clone()]
        );
        // One transport only: its best two, as before.
        assert_eq!(
            a_peers_best_for_pex(vec![quic4.clone(), quic6.clone()]),
            vec![quic4.clone(), quic6]
        );
        assert_eq!(a_peers_best_for_pex(vec![tcp4.clone()]), vec![tcp4]);
        assert!(a_peers_best_for_pex(Vec::new()).is_empty());
    }

    #[test]
    fn every_peer_is_named_by_some_answer_and_connected_peers_come_first() {
        // Taken in the registry's order, the first five peers filled every
        // answer and the other 35 were never named (2026-11-16).
        let mut ever = std::collections::HashSet::new();
        let mut rng = rand::thread_rng();
        for _ in 0..200 {
            ever.extend(named(&pex_answer(registry(40), Vec::new(), &mut rng)));
        }
        assert_eq!(ever.len(), 40, "some peer was never named in 200 answers");
        // Four connected peers out of 40: every answer names all four.
        for _ in 0..20 {
            let n = named(&pex_answer(registry(4), Vec::new(), &mut rng));
            assert!((0..4).all(|i| n.contains(&i.to_string())), "{n:?}");
        }
    }

    fn addr(s: &str) -> Multiaddr {
        s.parse().expect("test multiaddr")
    }

    #[test]
    fn an_answer_names_the_computers_behind_its_answerer_first_and_few_of_them() {
        let bridge = libp2p::PeerId::random();
        let behind: Vec<String> = (0..7)
            .map(|_| bare_circuit_through(bridge, libp2p::PeerId::random()))
            .collect();
        let answer = pex_answer(registry(40), behind.clone(), &mut rand::thread_rng());
        assert_eq!(answer.len(), PEX_ANSWER_ADDRESSES);
        assert!(answer[..PEX_CIRCUITS_NAMED]
            .iter()
            .all(|a| behind.contains(a)));
        assert!(answer[PEX_CIRCUITS_NAMED..]
            .iter()
            .all(|a| !a.contains("p2p-circuit")));
        // None behind it: the answer is what it was.
        let answer = pex_answer(registry(40), Vec::new(), &mut rand::thread_rng());
        assert!(answer.iter().all(|a| !a.contains("p2p-circuit")));
    }

    #[test]
    fn a_bridge_names_its_own_networks_reservers_only_to_an_asker_that_reads_them() {
        use crate::network::relay::{OwnNetworkReservers, RelayFor};
        let here = libp2p::PeerId::random();
        let (vm, asker, gone, lapsed) = (
            libp2p::PeerId::random(),
            libp2p::PeerId::random(),
            libp2p::PeerId::random(),
            libp2p::PeerId::random(),
        );
        let reservers = OwnNetworkReservers::default();
        let now = std::time::Instant::now();
        for peer in [vm, asker, gone] {
            reservers.insert(peer, now);
        }
        // Recorded long ago and never renewed: no longer a live reservation.
        if let Some(long_ago) = now.checked_sub(std::time::Duration::from_secs(5 * 3600)) {
            reservers.insert(lapsed, long_ago);
        }
        let connected = |p: &libp2p::PeerId| *p != gone;
        let named = |relay_for, reads| {
            circuits_to_name(relay_for, reads, here, &asker, &reservers, connected)
        };
        assert_eq!(
            named(RelayFor::ItsOwnNetwork, true),
            vec![bare_circuit_through(here, vm)],
            "the asker itself, one gone and one lapsed are not named"
        );
        assert_eq!(
            named(RelayFor::Everyone, true),
            vec![bare_circuit_through(here, vm)]
        );
        assert!(
            named(RelayFor::ItsOwnNetwork, false).is_empty(),
            "an older asker would dial the bare form and fail"
        );
        assert!(
            named(RelayFor::Nobody, true).is_empty(),
            "a node that carries no circuits names none"
        );
    }

    /// The field report's case (#586): the VM reaches the swarm only through the
    /// bridge, which sits behind NAT and names the VM by a circuit; a peer
    /// connected to the bridge dials the VM over the connection it already has.
    #[test]
    fn a_circuit_through_the_answerer_rides_the_connection_already_open_to_it() {
        let bridge = libp2p::PeerId::random();
        let vm = libp2p::PeerId::random();
        let other = libp2p::PeerId::random();
        let at = addr("/ip4/203.0.113.5/tcp/40312");
        let through = format!("/ip4/203.0.113.5/tcp/40312/p2p/{bridge}/p2p-circuit/p2p/{vm}");
        let bare = bare_circuit_through(bridge, vm);
        assert_eq!(
            pex_entry_to_dial(&bare, bridge, Some(&at)),
            Some(addr(&through))
        );
        // Our connection's address may name the bridge already (we dialled it).
        let dialled = addr(&format!("/ip4/203.0.113.5/tcp/40312/p2p/{bridge}"));
        assert_eq!(
            pex_entry_to_dial(&bare, bridge, Some(&dialled)),
            Some(addr(&through))
        );
        // Whatever address the answer put in front, ours is used: an answer
        // cannot point the dial at this node's own network.
        let steered = format!("/ip4/192.168.1.1/tcp/22/p2p/{bridge}/p2p-circuit/p2p/{vm}");
        assert_eq!(
            pex_entry_to_dial(&steered, bridge, Some(&at)),
            Some(addr(&through))
        );
        // No direct connection to the answerer: dropped.
        assert_eq!(pex_entry_to_dial(&bare, bridge, None), None);
        // A circuit through the answerer that names no one, or more than one.
        assert_eq!(
            pex_entry_to_dial(&format!("/p2p/{bridge}/p2p-circuit"), bridge, Some(&at)),
            None
        );
        assert_eq!(
            pex_entry_to_dial(
                &format!("/p2p/{bridge}/p2p-circuit/p2p/{vm}/p2p/{other}"),
                bridge,
                Some(&at)
            ),
            None
        );
        // Through someone else: public only, as every other entry.
        let elsewhere = format!("/ip4/8.8.8.8/tcp/8810/p2p/{other}/p2p-circuit/p2p/{vm}");
        assert_eq!(
            pex_entry_to_dial(&elsewhere, bridge, Some(&at)),
            Some(addr(&elsewhere))
        );
        let private = format!("/ip4/10.0.0.2/tcp/8810/p2p/{other}/p2p-circuit/p2p/{vm}");
        assert_eq!(pex_entry_to_dial(&private, bridge, Some(&at)), None);
        assert_eq!(
            pex_entry_to_dial(&bare_circuit_through(other, vm), bridge, Some(&at)),
            Some(addr(&bare_circuit_through(other, vm))),
            "a bare circuit through a third party names no address, as before"
        );
        assert_eq!(
            pex_entry_to_dial("/ip4/8.8.4.4/udp/8800/quic-v1", bridge, Some(&at)),
            Some(addr("/ip4/8.8.4.4/udp/8800/quic-v1"))
        );
        assert_eq!(
            pex_entry_to_dial("/ip4/192.168.0.9/tcp/8810", bridge, Some(&at)),
            None
        );
        assert_eq!(pex_entry_to_dial("not an address", bridge, Some(&at)), None);
    }

    /// The Melbourne peer's advertisement as a fresh probe node received it
    /// (2026-10-23, `pexrace.sh` new-1), in its order: 12 addresses, the
    /// public QUIC one ninth. The first eight as advertised kept only the
    /// public TCP one, and the node behind this entry's peer exchange met
    /// the peer over TCP.
    #[test]
    fn both_public_addresses_survive_the_cap_quic_first() {
        let advertised: Vec<Multiaddr> = [
            "/ip4/127.0.0.1/tcp/8810",
            "/ip4/100.70.76.52/udp/8800/quic-v1",
            "/ip4/172.18.0.1/tcp/8810",
            "/ip4/192.168.0.154/udp/8800/quic-v1",
            "/ip4/14.2.57.117/tcp/8810",
            "/ip4/172.17.0.1/udp/8800/quic-v1",
            "/ip4/192.168.0.154/tcp/8810",
            "/ip4/172.18.0.1/udp/8800/quic-v1",
            "/ip4/14.2.57.117/udp/8800/quic-v1",
            "/ip4/100.70.76.52/tcp/8810",
            "/ip4/127.0.0.1/udp/8800/quic-v1",
            "/ip4/172.17.0.1/tcp/8810",
        ]
        .iter()
        .map(|s| addr(s))
        .collect();
        let first_eight: Vec<String> = advertised
            .iter()
            .take(PEER_ADDRESSES_KEPT)
            .map(|a| a.to_string())
            .collect();
        assert!(
            !first_eight.contains(&"/ip4/14.2.57.117/udp/8800/quic-v1".to_string()),
            "the old cut, as observed"
        );

        let kept = addresses_worth_passing_on(&advertised, PEER_ADDRESSES_KEPT);
        assert_eq!(kept.len(), PEER_ADDRESSES_KEPT);
        assert_eq!(
            kept[..2],
            [
                "/ip4/14.2.57.117/udp/8800/quic-v1".to_string(),
                "/ip4/14.2.57.117/tcp/8810".to_string(),
            ],
            "public first, QUIC before TCP: {kept:?}"
        );
        assert!(
            kept.iter().all(|a| !a.contains("127.0.0.1")),
            "this host's addresses are the first to fall past the cap: {kept:?}"
        );
    }

    /// Nothing is dropped below the cap: nodes on one host still find each
    /// other's loopback address, last; a circuit ranks after a direct address.
    #[test]
    fn under_the_cap_every_address_is_kept_and_this_host_comes_last() {
        let relay = libp2p::PeerId::random();
        let advertised: Vec<Multiaddr> = [
            "/ip4/127.0.0.1/tcp/8810".to_string(),
            format!("/ip4/203.0.113.7/udp/8800/quic-v1/p2p/{relay}/p2p-circuit"),
            "/ip4/192.168.1.52/tcp/8810".to_string(),
            "/ip4/203.0.113.9/tcp/8810".to_string(),
        ]
        .iter()
        .map(|s| addr(s))
        .collect();
        let kept = addresses_worth_passing_on(&advertised, PEER_ADDRESSES_KEPT);
        assert_eq!(
            kept,
            vec![
                "/ip4/203.0.113.9/tcp/8810".to_string(),
                format!("/ip4/203.0.113.7/udp/8800/quic-v1/p2p/{relay}/p2p-circuit"),
                "/ip4/192.168.1.52/tcp/8810".to_string(),
                "/ip4/127.0.0.1/tcp/8810".to_string(),
            ]
        );
    }

    /// A PEX response is nothing but addresses, so an address that names nobody
    /// leaves the receiver unable to tell whether it already holds a connection
    /// to that peer. It then dials unconditionally, every round.
    #[test]
    fn an_advertised_address_is_labelled_with_its_owner() {
        let pid = libp2p::PeerId::random();
        let out = label_address_with_peer("/ip4/203.0.113.5/tcp/8810", Some(pid));
        assert_eq!(out, format!("/ip4/203.0.113.5/tcp/8810/p2p/{pid}"));
        assert_eq!(
            target_peer_from_address(&addr(&out)),
            Some(pid),
            "the receiver must read back exactly the peer the sender labelled"
        );
    }

    /// Never double-append, and never claim ownership we cannot support: an
    /// unknown peer id leaves the address exactly as it was, so the receiver
    /// falls back to resolving it from its own registry.
    #[test]
    fn an_address_is_left_alone_when_it_is_already_labelled_or_the_owner_is_unknown() {
        let pid = libp2p::PeerId::random();
        let labelled = format!("/ip4/203.0.113.5/tcp/8810/p2p/{pid}");
        assert_eq!(label_address_with_peer(&labelled, Some(pid)), labelled);
        assert_eq!(labelled.matches("/p2p/").count(), 1);

        assert_eq!(
            label_address_with_peer("/ip4/203.0.113.5/tcp/8810", None),
            "/ip4/203.0.113.5/tcp/8810"
        );
        assert_eq!(
            label_address_with_peer("not-a-multiaddr", Some(pid)),
            "not-a-multiaddr"
        );
    }

    /// A relay circuit names TWO peers and only the last one is the
    /// destination. Reading the first yields the relay, and a dial built from
    /// that asks libp2p to reach the relay at an address belonging to someone
    /// else — while the already-connected check upstream asks about a node
    /// nobody was talking about.
    #[test]
    fn a_relay_circuit_resolves_to_the_target_not_the_relay() {
        let relay = libp2p::PeerId::random();
        let target = libp2p::PeerId::random();
        let circuit = addr(&format!(
            "/dns4/relay.example/udp/8800/quic-v1/p2p/{relay}/p2p-circuit/p2p/{target}"
        ));

        assert_eq!(target_peer_from_address(&circuit), Some(target));
        assert_ne!(
            target_peer_from_address(&circuit),
            Some(relay),
            "the relay is the path, not the peer"
        );
    }

    /// An address with no peer component at all is the pre-upgrade case and
    /// must report honestly that it names nobody, rather than guessing.
    #[test]
    fn a_bare_address_names_nobody() {
        assert_eq!(
            target_peer_from_address(&addr("/ip4/203.0.113.5/tcp/8810")),
            None
        );
    }
}
