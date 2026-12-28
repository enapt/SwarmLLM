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
//! It also dials no address the open internet cannot route to, but for a computer
//! asking about the very one it is connected from. The library dials whatever it is
//! asked to (`rust-libp2p` #6610), so any peer could have used a node to feel out the
//! addresses behind that node's router. A NAME is not dialled at all: whoever asks
//! chooses what it resolves to.
//!
//! Prior art: go-libp2p gives the dial 10 s inside a stream that lasts 15
//! (`p2p/protocol/autonatv2/autonat.go`: `dialBackDialTimeout`, `streamTimeout`) and
//! answers `E_DIAL_REFUSED` for a private address (`server.go`); AutoNAT v1 dials only
//! the IP the asker is seen at, the rule kept here for private ones. rust-libp2p has the
//! endless re-asking open since 2023 (#3986, there of v1). A wrapper rather than a
//! vendored copy: everything it needs crosses the behaviour's public interface.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use libp2p::core::transport::PortUse;
use libp2p::core::Endpoint;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::behaviour::{ConnectionClosed, DialFailure, ListenFailure};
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
    /// Connections that came from an address the open internet cannot route to: whose
    /// they are, and from where.
    from_private: HashMap<ConnectionId, (PeerId, IpAddr)>,
}

impl Default for DialBackServer {
    fn default() -> Self {
        Self::answering_within(ANSWER_WITHIN)
    }
}

impl DialBackServer {
    fn answering_within(answer_within: Duration) -> Self {
        Self {
            inner: Inner::default(),
            answer_within,
            under_way: VecDeque::new(),
            next_give_up: None,
            from_private: HashMap::new(),
        }
    }

    /// Whether `addr` may be dialled because `asker` asked for it: a public IP, or
    /// the one `asker` is connected from.
    fn may_dial_for(&self, asker: Option<PeerId>, addr: &Multiaddr) -> bool {
        first_ip(addr).is_some_and(|ip| {
            crate::pool::invite::ip_is_internet_reachable(ip)
                || asker.is_some_and(|asker| self.from_private.values().any(|c| *c == (asker, ip)))
        })
    }
}

/// The IP `addr` begins with. A name has none, nor has a relayed connection.
fn first_ip(addr: &Multiaddr) -> Option<IpAddr> {
    match addr.iter().next()? {
        Protocol::Ip4(ip) => Some(ip.into()),
        Protocol::Ip6(ip) => Some(IpAddr::V6(ip).to_canonical()),
        _ => None,
    }
}

/// A dial-back this node does not make.
#[derive(Debug, thiserror::Error)]
#[error("neither a public address nor the one the asker is connected from")]
struct NotAnAddressForTheAsker;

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
        // Asks come over connections the asker opened, so these are all that matter.
        if let Some(ip) = first_ip(remote_addr) {
            if !crate::pool::invite::ip_is_internet_reachable(ip) {
                self.from_private.insert(connection_id, (peer, ip));
            }
        }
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
        if a_dial_back && !addresses.iter().all(|a| self.may_dial_for(maybe_peer, a)) {
            tracing::debug!(
                asker = ?maybe_peer,
                "AutoNAT server: not dialling an address that is neither public nor the asker's own"
            );
            // The swarm hands this back as a failed dial, which the inner behaviour answers.
            return Err(ConnectionDenied::new(NotAnAddressForTheAsker));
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
        // A connection another behaviour refused never opened, so it is never closed.
        if let FromSwarm::ConnectionClosed(ConnectionClosed { connection_id, .. })
        | FromSwarm::ListenFailure(ListenFailure { connection_id, .. }) = &event
        {
            self.from_private.remove(connection_id);
        }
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
            DialBackServer::answering_within(Duration::from_secs(1)),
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
    fn a_private_address_is_dialled_only_for_the_computer_connected_from_it() {
        let (near, far) = (PeerId::random(), PeerId::random());
        let mut server = DialBackServer::default();
        let at = |s: &str| s.parse::<Multiaddr>().unwrap();
        let here = at("/ip4/192.168.1.20/tcp/8810");
        for (n, peer, from) in [
            (1, near, "/ip4/192.168.1.9/tcp/50123"),
            (2, far, "/ip4/203.0.113.7/tcp/50123"),
            (
                3,
                far,
                "/p2p/12D3KooWNisnVha2jYj1gqqY5WP82vNQbRhFtBcKzj4XrYmGEn8G",
            ),
        ] {
            let id = ConnectionId::new_unchecked(n);
            assert!(server
                .handle_established_inbound_connection(id, peer, &here, &at(from))
                .is_ok());
        }
        let nears_own = at("/ip4/192.168.1.9/tcp/8810");
        assert!(server.may_dial_for(Some(near), &nears_own));
        assert!(!server.may_dial_for(Some(far), &nears_own));
        for nobodys in [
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
        ] {
            for asker in [Some(near), Some(far), None] {
                assert!(!server.may_dial_for(asker, &at(nobodys)), "{nobodys}");
            }
        }
        for public in ["/ip4/203.0.113.9/tcp/8810", "/ip6/2001:db8::1/tcp/8810"] {
            assert!(server.may_dial_for(Some(far), &at(public)), "{public}");
        }

        // Only a dial-back is refused: this node's own dials go where it likes.
        let own = ConnectionId::new_unchecked(8);
        let dial_back = ConnectionId::new_unchecked(9);
        server.under_way.push_back((Instant::now(), dial_back, far));
        let mut dial = |id, peer| {
            server
                .handle_pending_outbound_connection(
                    id,
                    Some(peer),
                    &[at("/ip4/192.168.1.9/tcp/8810")],
                    Endpoint::Dialer,
                )
                .is_ok()
        };
        assert!(dial(own, far));
        assert!(!dial(dial_back, far));
        assert!(dial(dial_back, near));

        // One another behaviour refused is reported as failed, never as closed.
        server.on_swarm_event(FromSwarm::ListenFailure(ListenFailure {
            local_addr: &here,
            send_back_addr: &at("/ip4/192.168.1.9/tcp/50123"),
            error: &libp2p::swarm::ListenError::Aborted,
            connection_id: ConnectionId::new_unchecked(1),
            peer_id: Some(near),
        }));
        assert!(!server.may_dial_for(Some(near), &nears_own));
    }
}
