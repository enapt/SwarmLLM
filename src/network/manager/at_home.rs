//! Does a connection show that the computer at its other end is at home (`PeerInfo::is_lan_peer`)? Private mode admits such a computer while
//! "computers on my network" is allowed there, which is the default (`pool::scope::allowed_node_set`), so a wrong yes hands a stranger prompts.
//!
//! The address decides, and who opened the connection decides how much it says. One this computer DIALLED over TCP reached the peer at that
//! address: its identity was proven there. One the peer opened shows only who handed it over: Docker Desktop's port forwarding, a Windows `portproxy` into WSL,
//! a router that rewrites the sender and a tunnel ending on this computer all deliver every stranger from a private or loopback address of ours
//! (FUTURE_WORK #780, found by the security review of #775). So an inbound address counts only inside a network this computer has an interface in,
//! and never where it is that network's gateway, this computer itself, or loopback.
//!
//! ⛔ One dialled over UDP says no more than an inbound one. A stranger that came in through a forwarder is told the address it was seen at
//! (Identify), may advertise it as its own, and the forwarder still hands on whatever is sent back there: a QUIC dial from the listening socket
//! reads as the reply it is waiting for, and reaches the stranger at a private address this computer "dialled" (security review, 2026-12-27).
//! A TCP forwarder listens on no such port.
//!
//! What it turns away: a home computer that connects to a node in a container or behind WSL's NAT, where its address says nothing. The same two
//! computers are at home once the node inside opens the connection, over TCP; a pool needs none of this.
//!
//! Prior art: Syncthing's `isLAN` (`lib/connections/service.go`) counts its own interfaces' networks and a list, with no gateway rule, and Docker
//! users see strangers as "LAN"; Jellyfin counts every private address; Home Assistant's `trusted_networks` refuses a known proxy outright.
//! ⛔ Not "loopback where the peer names this computer's address": every node listening on all addresses advertises `127.0.0.1`.

use libp2p::{multiaddr::Protocol, Multiaddr};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// How long a reading of this computer's networks is good for.
const READ_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// The networks this computer has an interface in, its own addresses in them, and the gateways of its default routes.
#[derive(Debug, Default)]
pub(super) struct OwnNetworks {
    /// An interface's own address and how many of its first bits name the network.
    interfaces: Vec<(IpAddr, u32)>,
    gateways: Vec<IpAddr>,
}

impl OwnNetworks {
    /// As they were at most [`READ_AGAIN_AFTER`] ago: every connection a forwarder hands over asks, at a pace strangers set.
    pub(super) fn now() -> std::sync::Arc<Self> {
        type Read = (std::time::Instant, std::sync::Arc<OwnNetworks>);
        static LAST: parking_lot::Mutex<Option<Read>> = parking_lot::const_mutex(None);
        let mut last = LAST.lock();
        if let Some((_, networks)) = last
            .as_ref()
            .filter(|(at, _)| at.elapsed() < READ_AGAIN_AFTER)
        {
            return networks.clone();
        }
        let networks = std::sync::Arc::new(Self::read());
        *last = Some((std::time::Instant::now(), networks.clone()));
        networks
    }

    /// The gateways are read on Linux only, where containers and WSL run; elsewhere a router that rewrites the sender still reads as a computer at
    /// home.
    fn read() -> Self {
        let interfaces: Vec<_> = sysinfo::Networks::new_with_refreshed_list()
            .values()
            .flat_map(|i| i.ip_networks())
            .filter(|network| !network.addr.is_loopback())
            .map(|network| (network.addr, u32::from(network.prefix)))
            .collect();
        if cfg!(target_os = "linux") {
            Self::with_routes(
                interfaces,
                std::fs::read_to_string("/proc/net/route").ok(),
                std::fs::read_to_string("/proc/net/ipv6_route").ok(),
            )
        } else {
            Self {
                interfaces,
                gateways: Vec::new(),
            }
        }
    }

    /// `v4`, `v6`: Linux's tables of routes. Where one cannot be read the gateway is not known, so no network of its kind counts.
    fn with_routes(
        mut interfaces: Vec<(IpAddr, u32)>,
        v4: Option<String>,
        v6: Option<String>,
    ) -> Self {
        interfaces.retain(|(own, _)| {
            if own.is_ipv4() {
                v4.is_some()
            } else {
                v6.is_some()
            }
        });
        let mut gateways = gateways_v4(&v4.unwrap_or_default());
        gateways.extend(gateways_v6(&v6.unwrap_or_default()));
        Self {
            interfaces,
            gateways,
        }
    }

    /// Is `ip` another computer in one of these networks, not the one that hands connections on?
    fn has_a_neighbour_at(&self, ip: IpAddr) -> bool {
        !self.gateways.contains(&ip)
            && !self.interfaces.iter().any(|(own, _)| *own == ip)
            && self.interfaces.iter().any(|&(own, bits)| match (own, ip) {
                (IpAddr::V4(own), IpAddr::V4(ip)) => {
                    // A network of one address (`/32`, a tunnel's end) has no neighbours, and a mask of nothing is no network.
                    (1..32).contains(&bits)
                        && (u32::from(own) ^ u32::from(ip)).leading_zeros() >= bits
                }
                (IpAddr::V6(own), IpAddr::V6(ip)) => {
                    (1..128).contains(&bits)
                        && (u128::from(own) ^ u128::from(ip)).leading_zeros() >= bits
                }
                _ => false,
            })
    }
}

/// The IPv4 gateways of `/proc/net/route`: a line a route, its third field the gateway as the bytes of memory, in hexadecimal.
fn gateways_v4(table: &str) -> Vec<IpAddr> {
    table
        .lines()
        .skip(1)
        .filter_map(|line| u32::from_str_radix(line.split_whitespace().nth(2)?, 16).ok())
        .filter(|&gateway| gateway != 0)
        .map(|gateway| IpAddr::V4(Ipv4Addr::from(gateway.to_ne_bytes())))
        .collect()
}

/// The IPv6 gateways of `/proc/net/ipv6_route`, the fifth field of a line.
fn gateways_v6(table: &str) -> Vec<IpAddr> {
    table
        .lines()
        .filter_map(|line| u128::from_str_radix(line.split_whitespace().nth(4)?, 16).ok())
        .filter(|&gateway| gateway != 0)
        .map(|gateway| IpAddr::V6(Ipv6Addr::from(gateway)))
        .collect()
}

/// The private, loopback or link-local address `addr` runs over, where that is its ONE hop.
///
/// ⚠ **One hop, because the text of an address this node DIALLED is the peer's own.** An address with more than one proves nothing by any of
/// them, and a private one anywhere in it used to be enough (security review, 2026-12-26):
/// - `/ip4/192.168.1.9/tcp/8810/p2p/<relay>/p2p-circuit/p2p/<peer>`: libp2p's relay client never dials the relay's address where it is connected
///   to the relay already, so the made-up one is never tried;
/// - `/ip4/192.168.1.9/ip4/<public>/tcp/8810`: the TCP transport reads an address from its END and ignores what stands before (`libp2p-tcp`,
///   `multiaddr_to_socketaddr`).
///
/// Either put a stranger inside private mode, which admits every LAN peer.
fn the_one_local_hop(addr: &Multiaddr) -> Option<IpAddr> {
    let mut hops = addr.iter().filter(|proto| {
        !matches!(
            proto,
            Protocol::Tcp(_)
                | Protocol::Udp(_)
                | Protocol::Quic
                | Protocol::QuicV1
                | Protocol::P2p(_)
        )
    });
    let ip = match hops.next()? {
        Protocol::Ip4(ip) if ip.is_loopback() || ip.is_private() || ip.is_link_local() => {
            IpAddr::V4(ip)
        }
        Protocol::Ip6(ip) if ip.is_loopback() || (ip.segments()[0] & 0xfe00) == 0xfc00 => {
            IpAddr::V6(ip)
        }
        _ => return None,
    };
    hops.next().is_none().then_some(ip)
}

/// Does the connection at `addr`, opened by this computer (`dialled`) or by the peer, show a computer at home? Applied to the ACTUAL connection
/// address only, never to the peer's observed view of us (its claim) nor to its advertised listen addresses.
pub(super) fn shows_a_computer_at_home(
    addr: &Multiaddr,
    dialled: bool,
    networks: impl FnOnce() -> std::sync::Arc<OwnNetworks>,
) -> bool {
    match the_one_local_hop(addr) {
        Some(_) if dialled && addr.iter().any(|p| matches!(p, Protocol::Tcp(_))) => true,
        Some(ip) => !ip.is_loopback() && networks().has_a_neighbour_at(ip),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// A home network, a container network and a tunnel's end, their gateways, and a private IPv6 network.
    fn networks() -> std::sync::Arc<OwnNetworks> {
        std::sync::Arc::new(OwnNetworks {
            interfaces: vec![
                (ip("192.168.1.50"), 24),
                (ip("172.17.0.2"), 16),
                (ip("10.9.0.7"), 32),
                (ip("fd00:1::50"), 64),
            ],
            gateways: vec![ip("192.168.1.1"), ip("172.17.0.1"), ip("fd00:1::1")],
        })
    }

    fn dialled(s: &str) -> bool {
        shows_a_computer_at_home(&a(s), true, networks)
    }

    fn came_in(s: &str) -> bool {
        shows_a_computer_at_home(&a(s), false, networks)
    }

    #[test]
    fn a_public_address_is_never_at_home() {
        // A public relay anchor reached over its public address was once labelled LAN.
        for public in [
            "/ip4/212.132.104.177/tcp/8810",
            "/ip4/8.8.8.8/udp/8800/quic-v1",
            "/ip6/2001:db8::1/tcp/8810",
        ] {
            assert!(!dialled(public) && !came_in(public), "{public}");
        }
    }

    #[test]
    fn a_private_address_this_computer_dialled_is_at_home() {
        let peer = libp2p::PeerId::random();
        for local in [
            "/ip4/192.168.1.5/tcp/8810",
            "/ip4/10.0.0.7/tcp/8810",
            "/ip4/127.0.0.1/tcp/8810",
            "/ip6/::1/tcp/8810",
            "/ip6/fc00::1/tcp/8810",
            "/ip4/10.44.0.7/tcp/8810",
            "/ip4/192.168.1.5/udp/8800/quic-v1",
            &format!("/ip4/192.168.1.5/tcp/8810/p2p/{peer}"),
        ] {
            assert!(dialled(local), "{local}");
        }
    }

    /// #780: who opened the connection to us is known only by who handed it over. Every one of these was a computer at home.
    #[test]
    fn a_stranger_handed_over_by_a_forwarder_is_not_at_home() {
        for (from, what) in [
            (
                "/ip4/172.17.0.1/tcp/51000",
                "Docker's gateway, a Windows portproxy into WSL",
            ),
            (
                "/ip4/192.168.1.1/udp/51000/quic-v1",
                "a router that rewrites the sender",
            ),
            ("/ip6/fd00:1::1/tcp/51000", "the same over IPv6"),
            (
                "/ip4/127.0.0.1/tcp/51000",
                "a tunnel that ends on this computer",
            ),
            ("/ip6/::1/tcp/51000", "the same over IPv6"),
            (
                "/ip4/192.168.1.50/tcp/51000",
                "one that connects from this computer's own address",
            ),
            (
                "/ip4/10.1.2.3/tcp/51000",
                "a private network this computer has no part in",
            ),
            ("/ip4/10.9.0.7/tcp/51000", "a tunnel's own end"),
        ] {
            assert!(!came_in(from), "{what}");
        }
        for neighbour in [
            "/ip4/192.168.1.7/tcp/51000",
            "/ip4/172.17.3.9/udp/51000/quic-v1",
            "/ip6/fd00:1::7/tcp/51000",
        ] {
            assert!(came_in(neighbour), "{neighbour}");
        }
        // Nothing could be read: nothing that came in counts.
        let blind = std::sync::Arc::<OwnNetworks>::default;
        assert!(!shows_a_computer_at_home(
            &a("/ip4/192.168.1.7/tcp/51000"),
            false,
            blind
        ));
    }

    /// A stranger advertises the address a UDP forwarder showed it at, and this computer's dial there goes back to it: dialled over UDP, an
    /// address is held to what an inbound one is (security review of #780, 2026-12-27).
    #[test]
    fn an_address_dialled_over_udp_says_no_more_than_one_that_came_in() {
        for forwarder in [
            "/ip4/172.17.0.1/udp/51000/quic-v1",
            "/ip4/127.0.0.1/udp/51000/quic-v1",
            "/ip4/10.44.0.7/udp/51000/quic-v1",
            "/ip6/fd00:1::1/udp/51000/quic-v1",
        ] {
            assert!(!dialled(forwarder), "{forwarder}");
        }
        assert!(dialled("/ip4/192.168.1.7/udp/8800/quic-v1"), "a neighbour");
    }

    /// Where Linux's routes cannot be read the gateway is unknown, and it is the one address that must not count.
    #[test]
    fn a_network_whose_gateway_cannot_be_read_does_not_count() {
        let interfaces = vec![(ip("192.168.1.50"), 24), (ip("fd00:1::50"), 64)];
        let v4_only = OwnNetworks::with_routes(interfaces.clone(), Some(String::new()), None);
        assert!(v4_only.has_a_neighbour_at(ip("192.168.1.1")));
        assert!(!v4_only.has_a_neighbour_at(ip("fd00:1::1")));
        let none = OwnNetworks::with_routes(interfaces, None, None);
        assert!(!none.has_a_neighbour_at(ip("192.168.1.1")));
        // What Windows says of a prefix it does not know, and a mask of nothing.
        for bits in [0, 255] {
            let odd = OwnNetworks {
                interfaces: vec![(ip("192.168.1.50"), bits), (ip("fd00:1::50"), bits)],
                gateways: Vec::new(),
            };
            assert!(!odd.has_a_neighbour_at(ip("192.168.1.7")), "{bits}");
            assert!(!odd.has_a_neighbour_at(ip("fd00:1::7")), "{bits}");
        }
    }

    /// A peer writes the addresses this node dials it at, so a private hop beside another one says nothing: the transport takes the last address,
    /// and a circuit's relay is not dialled where it is connected already. Either was enough to be taken for a computer at home (2026-12-26).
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
            assert!(!dialled(&made_up) && !came_in(&made_up), "{made_up}");
        }
    }

    /// The kernel's own tables, as this project's test computer prints them.
    #[test]
    fn the_gateways_are_read_from_the_kernels_tables() {
        let v4 =
            "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n\
                  eth0\t00000000\t0101A8C0\t0003\t0\t0\t25\t00000000\t0\t0\t0\n\
                  eth0\t0001A8C0\t00000000\t0001\t0\t0\t281\t00FFFFFF\t0\t0\t0\n";
        if cfg!(target_endian = "little") {
            assert_eq!(gateways_v4(v4), [ip("192.168.1.1")]);
        }
        let v6 = "fe800000000000000000000000000000 40 00000000000000000000000000000000 00 \
                  00000000000000000000000000000000 00000119 00000001 00000000 00000001     eth0\n\
                  00000000000000000000000000000000 00 00000000000000000000000000000000 00 \
                  fd000001000000000000000000000001 00000400 00000001 00000000 00000003     eth0\n";
        assert_eq!(gateways_v6(v6), [ip("fd00:1::1")]);
        assert!(gateways_v4("").is_empty() && gateways_v6("nonsense").is_empty());
    }
}
