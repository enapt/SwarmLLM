//! How this node is connected to each peer, as its connections stand now.
//!
//! #586's field check asks "which dial connected": a computer reached only
//! through a bridge can be found by a circuit a peer-exchange answer named, or
//! by the relay record its bridge publishes, and the two race. The answer was
//! in no report — only in a debug line on the computer that dialled. Each live
//! connection is kept here as the network manager saw it established: direct
//! or a circuit through a named relay, who dialled, and the site that dialled
//! it (`NetworkManager::dial_checked`'s `site`).
//!
//! Written ONLY by the network manager's connection handlers
//! (`handle_connection_established` / `handle_connection_closed`); read by the
//! peers list (`/api/admin/peers`, `links`; `reached` on every peer list, the
//! dashboard's too) and the diagnostics report. Memory only, display only:
//! nothing routes, prices or refuses by it.
//!
//! Prior art: Kubo's `ipfs swarm peers -v` — each connection's address, where a
//! circuit names its relay, and its direction.

use dashmap::DashMap;
use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};

/// One live connection to a peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerLink {
    pub connection: ConnectionId,
    /// A circuit through a relay, not a direct connection.
    pub relayed: bool,
    /// The relay a circuit goes through, where it could be named; `None` for a
    /// direct connection, and for a circuit whose relay no address names.
    pub relayed_via: Option<PeerId>,
    /// The connection's remote address: a relay that dialled this node is
    /// found by it ([`PeerLinks::peer_at`]). Never printed — the report
    /// redacts addresses.
    pub remote: Multiaddr,
    /// This node dialled it; else the peer did.
    pub we_dialled: bool,
    /// Where this node's dial came from — "pex", "relay_providers",
    /// "bootstrap", … — `None` where the peer dialled, or where libp2p dialled
    /// by itself (the relay client reaching its relay).
    pub site: Option<&'static str>,
    pub since: std::time::Instant,
}

impl PeerLink {
    /// Who made the connection, in the words the report and the peers list use.
    pub fn dialled_by(&self) -> &'static str {
        if self.we_dialled {
            "us"
        } else {
            "them"
        }
    }
}

/// How a peer is reached now ([`PeerLinks::reached`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reached {
    /// At least one live connection is direct.
    Direct,
    /// Only through circuits, via this relay where one names it.
    Relayed(Option<PeerId>),
}

/// Most connections kept for one peer. libp2p holds a few at most (a circuit,
/// and the direct one a hole punch adds beside it); the bound keeps a peer
/// that opens connection after connection from growing the map.
const MOST_LINKS_A_PEER: usize = 8;

/// Every peer's live connections (see the module comment).
#[derive(Default)]
pub struct PeerLinks(DashMap<PeerId, Vec<PeerLink>>);

impl PeerLinks {
    /// A connection to `peer` was established.
    pub fn up(&self, peer: PeerId, link: PeerLink) {
        let mut links = self.0.entry(peer).or_default();
        links.retain(|l| l.connection != link.connection);
        if links.len() >= MOST_LINKS_A_PEER {
            links.remove(0);
        }
        links.push(link);
    }

    /// The connection `connection` to `peer` closed.
    pub fn down(&self, peer: &PeerId, connection: ConnectionId) {
        let none_left = match self.0.get_mut(peer) {
            Some(mut links) => {
                links.retain(|l| l.connection != connection);
                links.is_empty()
            }
            None => false,
        };
        if none_left {
            self.0.remove_if(peer, |_, links| links.is_empty());
        }
    }

    /// The peer whose direct connection has `remote` as its remote address.
    /// An inbound circuit through a relay that dialled this node names the
    /// relay in no address: libp2p's relay client builds the circuit's local
    /// address from that connection's remote address alone (libp2p-relay
    /// 0.21.1 `priv_client/transport.rs`, `relay_peer_id: _`).
    pub fn peer_at(&self, remote: &Multiaddr) -> Option<PeerId> {
        self.0.iter().find_map(|e| {
            e.value()
                .iter()
                .any(|l| !l.relayed && &l.remote == remote)
                .then(|| *e.key())
        })
    }

    /// `peer`'s live connections, oldest first.
    pub fn of(&self, peer: &PeerId) -> Vec<PeerLink> {
        self.0.get(peer).map(|l| l.clone()).unwrap_or_default()
    }

    /// How `peer` is reached now, in one word for the dashboard's computers
    /// table (#578 (3)): directly where ANY live connection is direct — a hole
    /// punch adds a direct connection beside the circuit it upgraded, and
    /// traffic takes it — else through a relay, named where its circuit names
    /// one; `None` with no connection recorded. Display only, like the rest of
    /// this map.
    ///
    /// Prior art: Syncthing's device panel shows each device's connection type
    /// (relay or direct) in its row; Kubo's WebUI peers table its latency and
    /// connection — the direction #578 (3) took from both.
    pub fn reached(&self, peer: &PeerId) -> Option<Reached> {
        let links = self.0.get(peer)?;
        if links.is_empty() {
            return None;
        }
        if links.iter().any(|l| !l.relayed) {
            return Some(Reached::Direct);
        }
        Some(Reached::Relayed(links.iter().find_map(|l| l.relayed_via)))
    }

    /// Every live connection, with its peer.
    pub fn all(&self) -> Vec<(PeerId, PeerLink)> {
        self.0
            .iter()
            .flat_map(|e| {
                let peer = *e.key();
                e.value()
                    .iter()
                    .cloned()
                    .map(move |l| (peer, l))
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(
        connection: usize,
        relayed_via: Option<PeerId>,
        site: Option<&'static str>,
    ) -> PeerLink {
        PeerLink {
            connection: ConnectionId::new_unchecked(connection),
            relayed: relayed_via.is_some(),
            relayed_via,
            remote: Multiaddr::empty(),
            we_dialled: site.is_some(),
            site,
            since: std::time::Instant::now(),
        }
    }

    /// A circuit and the direct connection a hole punch adds are both kept; a
    /// close takes away only its own, and the last close forgets the peer.
    #[test]
    fn each_connection_is_kept_until_it_closes() {
        let links = PeerLinks::default();
        let (peer, relay) = (PeerId::random(), PeerId::random());
        links.up(peer, link(1, Some(relay), Some("pex")));
        links.up(peer, link(2, None, None));
        let now = links.of(&peer);
        assert_eq!(now.len(), 2);
        assert_eq!(now[0].relayed_via, Some(relay));
        assert_eq!(now[0].site, Some("pex"));
        assert_eq!(now[1].dialled_by(), "them");

        links.down(&peer, ConnectionId::new_unchecked(1));
        assert_eq!(links.of(&peer).len(), 1);
        assert_eq!(links.all().len(), 1);
        links.down(&peer, ConnectionId::new_unchecked(2));
        assert!(links.of(&peer).is_empty());
        assert!(links.0.is_empty(), "a peer with no connection is forgotten");
    }

    /// A relay that dialled this node is found by the address its connection
    /// came from — the address an inbound circuit through it arrives on — and
    /// a circuit with that address is never taken for the relay.
    #[test]
    fn a_relay_is_found_by_the_address_its_connection_came_from() {
        let links = PeerLinks::default();
        let (relay, other) = (PeerId::random(), PeerId::random());
        let at: Multiaddr = "/ip4/192.0.2.7/tcp/50123".parse().unwrap();
        let mut relay_link = link(1, None, None);
        relay_link.remote = at.clone();
        links.up(relay, relay_link);
        let mut circuit = link(2, Some(relay), None);
        circuit.remote = at.clone();
        links.up(other, circuit);
        assert_eq!(links.peer_at(&at), Some(relay));
        assert_eq!(
            links.peer_at(&"/ip4/192.0.2.8/tcp/1".parse().unwrap()),
            None
        );
    }

    /// A peer is reached directly once any connection is direct — the one a
    /// hole punch adds beside its circuit — through its relay while only
    /// circuits stand, and not at all once the last closes.
    #[test]
    fn a_peer_is_reached_directly_once_any_connection_is_direct() {
        let links = PeerLinks::default();
        let (peer, relay) = (PeerId::random(), PeerId::random());
        assert_eq!(links.reached(&peer), None);
        links.up(peer, link(1, Some(relay), Some("pex")));
        assert_eq!(links.reached(&peer), Some(Reached::Relayed(Some(relay))));
        links.up(peer, link(2, None, None));
        assert_eq!(links.reached(&peer), Some(Reached::Direct));
        links.down(&peer, ConnectionId::new_unchecked(2));
        assert_eq!(links.reached(&peer), Some(Reached::Relayed(Some(relay))));
        links.down(&peer, ConnectionId::new_unchecked(1));
        assert_eq!(links.reached(&peer), None);

        // A circuit whose relay no address names is still a relayed one.
        let mut unnamed = link(3, None, None);
        unnamed.relayed = true;
        links.up(peer, unnamed);
        assert_eq!(links.reached(&peer), Some(Reached::Relayed(None)));
    }

    /// A peer that opens connection after connection keeps only the newest few.
    #[test]
    fn a_peers_connections_are_bounded() {
        let links = PeerLinks::default();
        let peer = PeerId::random();
        for c in 0..(MOST_LINKS_A_PEER + 5) {
            links.up(peer, link(c, None, None));
        }
        let kept = links.of(&peer);
        assert_eq!(kept.len(), MOST_LINKS_A_PEER);
        assert_eq!(kept[0].connection, ConnectionId::new_unchecked(5));
    }
}
