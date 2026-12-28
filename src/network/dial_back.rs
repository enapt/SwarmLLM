//! AutoNAT's answering side, which says "not reachable" while the asker is still listening.
//!
//! A computer asks another to dial one of its addresses (AutoNAT v2) and keeps the
//! stream open for the answer. libp2p-autonat 0.15 gives the whole exchange 10 s on
//! both ends, and a TCP dial nothing answers — what a home router does with a
//! connection it was never told about — runs 10 s by itself (`libp2p::SwarmBuilder`'s
//! connection timeout). So the exchange always ended first: no answer was sent, the
//! asker read a failure of the ANSWERER and put the address back among the untested,
//! and asked somebody else within 5 s, for as long as it ran. Every ask uploads
//! 30-100 KB first (the protocol's guard against using a server to flood somebody
//! else). One idle node received 697 asks and 39.6 MB in 3 h 20 min of 2026-12-28,
//! more than all its gossip.
//!
//! [`DialBackServer`] gives a dial-back [`ANSWER_WITHIN`]: past it the inner
//! behaviour is told the dial failed, which it answers with `E_DIAL_ERROR`, and the
//! asker files the address as unreachable and stops. An older asker does too, so
//! each updated computer ends the loop for everybody who asks it.
//!
//! It also dials only what a node listens at on the open internet
//! ([`listens_on_the_open_internet`]). The library dials whatever it is asked to
//! (`rust-libp2p` #6610), so any peer could have used a node to feel out the addresses
//! behind that node's router. Nothing is lost: what a test of a private address found
//! is no verdict (`events::autonat_verdict`).
//!
//! Prior art: go-libp2p gives the dial 10 s inside a stream that lasts 15
//! (`p2p/protocol/autonatv2/autonat.go`: `dialBackDialTimeout`, `streamTimeout`) and
//! answers `E_DIAL_REFUSED` for a private address (`server.go`). rust-libp2p has the
//! endless re-asking open since 2023 (#3986, there of v1). A wrapper rather than a
//! vendored copy: everything it needs crosses the behaviour's public interface.

use std::collections::VecDeque;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use libp2p::core::transport::PortUse;
use libp2p::core::Endpoint;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::behaviour::DialFailure;
use libp2p::swarm::{
    ConnectionDenied, ConnectionId, DialError, FromSwarm, NetworkBehaviour, THandler,
    THandlerInEvent, THandlerOutEvent, ToSwarm,
};
use libp2p::{autonat, Multiaddr, PeerId};
use tokio::time::{Instant, Sleep};

/// How long a dial-back may take before the asker is told the address does not
/// answer. What the exchange's 10 s leaves is for the asker's upload before it
/// (~2 s from a slow uplink half a world away) and the answer's way back; the
/// library's own QUIC dials end at 5 s as well.
const ANSWER_WITHIN: Duration = Duration::from_secs(5);

type Inner = autonat::v2::server::Behaviour;

/// See the module's own words.
pub struct DialBackServer {
    inner: Inner,
    answer_within: Duration,
    /// Dial-backs under way, oldest first, each with the moment it is given up.
    /// One that connected stays until then: the inner behaviour has forgotten it by
    /// that time and ignores the word.
    under_way: VecDeque<(Instant, ConnectionId, PeerId)>,
    next_give_up: Option<Pin<Box<Sleep>>>,
    may_dial: fn(&Multiaddr) -> bool,
}

impl Default for DialBackServer {
    fn default() -> Self {
        Self::answering_within(ANSWER_WITHIN, listens_on_the_open_internet)
    }
}

impl DialBackServer {
    fn answering_within(answer_within: Duration, may_dial: fn(&Multiaddr) -> bool) -> Self {
        Self {
            inner: Inner::default(),
            answer_within,
            under_way: VecDeque::new(),
            next_give_up: None,
            may_dial,
        }
    }
}

/// Is `addr` an address a node listens at on the open internet, and nothing more: an
/// IP, then `tcp` or `udp` with `quic-v1`, then at most whose it is?
///
/// Its whole shape is read, never its first part: the transports find the IP they dial
/// from the END of an address and pass over what stands before it (libp2p-tcp's
/// `multiaddr_to_socketaddr`), and libp2p-dns resolves a name wherever it stands. So
/// `/ip4/8.8.8.8/ip4/192.168.1.1/tcp/80` is a dial to a router (review, 2026-12-28).
fn listens_on_the_open_internet(addr: &Multiaddr) -> bool {
    let mut parts = addr.iter();
    let ip = match parts.next() {
        Some(Protocol::Ip4(ip)) => IpAddr::V4(ip),
        Some(Protocol::Ip6(ip)) => IpAddr::V6(ip),
        _ => return false,
    };
    let carried = match parts.next() {
        Some(Protocol::Tcp(_)) => true,
        Some(Protocol::Udp(_)) => parts.next() == Some(Protocol::QuicV1),
        _ => false,
    };
    let nothing_more = match parts.next() {
        None => true,
        Some(Protocol::P2p(_)) => parts.next().is_none(),
        _ => false,
    };
    carried && nothing_more && is_one_computers_on_the_open_internet(ip)
}

/// Narrower than `pool::invite::ip_is_internet_reachable`, which offline mode asks and
/// which counts whatever it does not know as the internet: no group of computers
/// (multicast), nothing reserved, and no IPv6 address that carries an IPv4 one, which a
/// translator on the way may turn into a computer behind it (NAT64, 6to4, Teredo).
fn is_one_computers_on_the_open_internet(ip: IpAddr) -> bool {
    crate::pool::invite::ip_is_internet_reachable(ip)
        && match ip {
            IpAddr::V4(ip) => {
                let [a, b, ..] = ip.octets();
                (1..224).contains(&a) && !(a == 198 && (b == 18 || b == 19))
            }
            IpAddr::V6(ip) => {
                let [a, b, ..] = ip.segments();
                a & 0xe000 == 0x2000 && a != 0x2002 && (a, b) != (0x2001, 0)
            }
        }
}

/// A dial-back this node does not make.
#[derive(Debug, thiserror::Error)]
#[error("not an address a computer listens at on the open internet")]
struct NotOnTheOpenInternet;

impl NetworkBehaviour for DialBackServer {
    type ConnectionHandler = <Inner as NetworkBehaviour>::ConnectionHandler;
    type ToSwarm = <Inner as NetworkBehaviour>::ToSwarm;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        self.inner
            .handle_pending_inbound_connection(connection_id, local_addr, remote_addr)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.inner.handle_established_inbound_connection(
            connection_id,
            peer,
            local_addr,
            remote_addr,
        )
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        addresses: &[Multiaddr],
        effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        let a_dial_back = self.under_way.iter().any(|(_, id, _)| *id == connection_id);
        if a_dial_back && !addresses.iter().all(self.may_dial) {
            tracing::debug!(
                asker = ?maybe_peer,
                "AutoNAT server: not dialling what no computer listens at on the open internet"
            );
            // The swarm hands this back as a failed dial, which the inner behaviour answers.
            return Err(ConnectionDenied::new(NotOnTheOpenInternet));
        }
        self.inner.handle_pending_outbound_connection(
            connection_id,
            maybe_peer,
            addresses,
            effective_role,
        )
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        role_override: Endpoint,
        port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.inner.handle_established_outbound_connection(
            connection_id,
            peer,
            addr,
            role_override,
            port_use,
        )
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        self.inner.on_swarm_event(event);
    }

    fn on_connection_handler_event(
        &mut self,
        peer: PeerId,
        connection_id: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        self.inner
            .on_connection_handler_event(peer, connection_id, event);
    }

    fn poll(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        while let Some(&(give_up, connection_id, peer)) = self.under_way.front() {
            let timer = self
                .next_give_up
                .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(give_up)));
            if timer.as_mut().poll(cx).is_pending() {
                break;
            }
            self.next_give_up = None;
            self.under_way.pop_front();
            self.inner
                .on_swarm_event(FromSwarm::DialFailure(DialFailure {
                    peer_id: Some(peer),
                    error: &DialError::Aborted,
                    connection_id,
                }));
        }
        let event = self.inner.poll(cx);
        if let Poll::Ready(ToSwarm::Dial { opts }) = &event {
            if let Some(peer) = opts.get_peer_id() {
                // Polled again at once after an event, so the timer is armed then.
                self.under_way.push_back((
                    Instant::now() + self.answer_within,
                    opts.connection_id(),
                    peer,
                ));
            }
        }
        event
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use libp2p::autonat::v2::client;
    use libp2p::swarm::{NewExternalAddrCandidate, SwarmEvent};
    use libp2p::Swarm;
    use std::sync::Arc;

    /// Identify beside each role: from it the asker learns who answers such asks.
    #[allow(unreachable_code)] // the derive's, as in `behaviour::derived`
    mod with_identify {
        use super::*;

        #[derive(NetworkBehaviour)]
        pub struct Answers {
            pub identify: libp2p::identify::Behaviour,
            pub server: DialBackServer,
        }

        #[derive(NetworkBehaviour)]
        pub struct Asks {
            pub identify: libp2p::identify::Behaviour,
            pub client: client::Behaviour,
        }
    }
    use with_identify::{Answers, Asks, AsksEvent};

    fn swarm<B: NetworkBehaviour>(
        behaviour: impl FnOnce(libp2p::identify::Behaviour) -> B,
    ) -> Swarm<B> {
        libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_other_transport(|key| {
                crate::network::transport::swarm_transport(
                    key,
                    Arc::new(crate::network::protocol_traffic::ProtocolTrafficMeter::default()),
                    || false,
                )
            })
            .expect("transport")
            .with_behaviour(|key| {
                let config = libp2p::identify::Config::new("/test/1".to_string(), key.public());
                behaviour(libp2p::identify::Behaviour::new(config))
            })
            .expect("behaviour")
            .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
            .build()
    }

    /// A TCP address that takes a connection and never says a word: to the dialler the
    /// same as a router that drops it, and the same on every system.
    async fn an_address_that_never_answers() -> (tokio::net::TcpListener, Multiaddr) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        (
            listener,
            format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap(),
        )
    }

    /// Asks `server` about `addr` and says what the asker was told, or `None` if
    /// nothing was within `wait`.
    async fn asked(
        server: DialBackServer,
        addr: Multiaddr,
        wait: Duration,
    ) -> Option<Result<(), String>> {
        let mut server = swarm(|identify| Answers { identify, server });
        server
            .listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap())
            .unwrap();
        let at = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = server.select_next_some().await {
                break address;
            }
        };
        let mut asker = swarm(|identify| Asks {
            identify,
            client: client::Behaviour::new(
                rand::rngs::OsRng,
                client::Config::default().with_probe_interval(Duration::from_millis(200)),
            ),
        });
        asker.dial(at).unwrap();
        asker
            .behaviour_mut()
            .client
            .on_swarm_event(FromSwarm::NewExternalAddrCandidate(
                NewExternalAddrCandidate { addr: &addr },
            ));
        tokio::time::timeout(wait, async {
            loop {
                tokio::select! {
                    e = asker.select_next_some() => if let SwarmEvent::Behaviour(AsksEvent::Client(e)) = e {
                        // Identify offers the address this side was seen at, too.
                        if e.tested_addr == addr {
                            return e.result.map_err(|e| e.to_string());
                        }
                    },
                    _ = server.select_next_some() => {}
                }
            }
        })
        .await
        .ok()
    }

    /// The exchange lasts 10 s and so does a dial nothing answers: without the limit
    /// the asker hears nothing and asks for ever (red with a limit past 10 s).
    #[tokio::test]
    async fn an_asker_is_told_that_nothing_answers_at_its_address() {
        let (_kept, addr) = an_address_that_never_answers().await;
        let told = asked(
            DialBackServer::answering_within(Duration::from_secs(1), |_| true),
            addr,
            Duration::from_secs(8),
        )
        .await;
        assert_eq!(
            told,
            Some(Err("server failed to establish a connection".to_string()))
        );
    }

    /// The limit leaves room for the asker's upload before the dial and the answer
    /// after it, inside the 10 s libp2p-autonat gives the exchange.
    #[test]
    fn a_dial_back_ends_well_before_the_exchange_does() {
        assert!(ANSWER_WITHIN * 2 <= Duration::from_secs(10));
    }

    #[test]
    fn only_what_a_computer_listens_at_on_the_open_internet_is_dialled_back() {
        const WHOSE: &str = "/p2p/12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G";
        let at = |s: &str| s.parse::<Multiaddr>().unwrap();
        for public in [
            "/ip4/203.0.113.9/tcp/8810",
            "/ip4/203.0.113.9/udp/8800/quic-v1",
            "/ip6/2a01:4f8::1/tcp/8810",
            "/ip6/2a01:4f8::1/udp/8800/quic-v1",
        ] {
            assert!(listens_on_the_open_internet(&at(public)), "{public}");
            let named = format!("{public}{WHOSE}");
            assert!(listens_on_the_open_internet(&at(&named)), "{named}");
        }
        for not in [
            "/ip4/192.168.1.1/tcp/80",
            "/ip4/127.0.0.1/tcp/8800",
            "/ip4/10.0.0.4/udp/53/quic-v1",
            "/ip4/100.64.0.7/tcp/8810",
            "/ip6/::1/tcp/1000",
            "/ip6/::ffff:127.0.0.1/tcp/8800",
            // What a name stands for is the asker's to choose.
            "/dns4/localhost/tcp/8800",
            "/dns4/example.org/tcp/8810",
            "/dnsaddr/example.org",
            // The transports dial the LAST address, and a name wherever it stands.
            "/ip4/203.0.113.9/ip4/192.168.1.1/tcp/80",
            "/ip4/203.0.113.9/tcp/80/ip4/192.168.1.1/tcp/80",
            "/ip4/203.0.113.9/dns4/localhost/tcp/80",
            "/ip4/203.0.113.9/dnsaddr/example.org",
            "/ip4/203.0.113.9/tcp/80/tcp/81",
            "/ip4/203.0.113.9/udp/8800",
            "/ip4/203.0.113.9",
            // Many computers, none, or one behind a translator.
            "/ip4/239.255.255.250/udp/1900/quic-v1",
            "/ip4/240.0.0.1/tcp/80",
            "/ip4/0.1.2.3/tcp/80",
            "/ip4/198.18.0.1/tcp/80",
            "/ip6/ff02::1/udp/5353/quic-v1",
            "/ip6/64:ff9b::c0a8:101/tcp/80",
            "/ip6/2002:c0a8:101::1/tcp/80",
            "/ip6/2001:0:c0a8:101::1/tcp/80",
        ] {
            assert!(!listens_on_the_open_internet(&at(not)), "{not}");
        }
        let through_another = format!("/ip4/203.0.113.9/tcp/8810{WHOSE}/p2p-circuit{WHOSE}");
        assert!(!listens_on_the_open_internet(&at(&through_another)));
    }

    /// Only a dial-back is refused: this node's own dials go where it likes.
    #[test]
    fn a_dial_of_this_nodes_own_is_not_judged_by_what_strangers_may_ask() {
        let mut server = DialBackServer::default();
        let (own, dial_back) = (
            ConnectionId::new_unchecked(8),
            ConnectionId::new_unchecked(9),
        );
        let peer = PeerId::random();
        server
            .under_way
            .push_back((Instant::now(), dial_back, peer));
        let mut dial = |id, addr: &str| {
            let addr = [addr.parse().unwrap()];
            server
                .handle_pending_outbound_connection(id, Some(peer), &addr, Endpoint::Dialer)
                .is_ok()
        };
        assert!(dial(own, "/ip4/192.168.1.9/tcp/8810"));
        assert!(!dial(dial_back, "/ip4/192.168.1.9/tcp/8810"));
        assert!(dial(dial_back, "/ip4/203.0.113.9/tcp/8810"));
    }
}
