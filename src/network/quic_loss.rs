//! A QUIC connection's packet losses, logged as they happen (FUTURE_WORK #642).
//!
//! A far split's decode round sometimes waits several times its ping: to the
//! Australian card most rounds spend ~150 ms on the network, some 350-820 ms.
//! Two causes fit and want opposite fixes. A lost LAST packet of a small
//! message has no later packet to reveal it and waits for QUIC's probe timeout
//! (RFC 9002 § 6.2), which a resent tail or an earlier probe cures; a queue
//! behind this computer's own uploads raises the round trip with no loss, which
//! pausing the uploads cures. quinn counts the first (`PathStats::lost_packets`)
//! and measures the second (`PathStats::rtt`), so each connection that lost
//! packets in the last [`EVERY`] is logged with both, beside the rounds'
//! `DIAG: segment result received` lines it is read against.
//!
//! The figures come from the vendored `libp2p-quic`'s registry of open
//! connections (`libp2p::quic::path_snapshots`, SwarmLLM patch): values, never
//! a handle, so nothing here keeps a connection open.
//!
//! Prior art: RFC 9002 § 6.2 (the probe timeout), RFC 8985 (a tail loss probe at
//! ~2 SRTT), quinn's `PathStats` — read to tell loss from queueing before
//! choosing a fix.

use std::collections::HashMap;
use std::time::Duration;

use libp2p::quic::PathSnapshot;
use tokio::sync::watch;

/// How often the connections are read: often enough that a bad minute stands
/// out against the decode rounds beside it, rarely enough that a node with a
/// hundred connections reads them in no time worth counting.
pub(crate) const EVERY: Duration = Duration::from_secs(10);

/// What one connection did between two readings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Losses {
    pub remote: std::net::SocketAddr,
    pub sent: u64,
    pub lost: u64,
    pub congestion_events: u64,
    pub rtt: Duration,
    pub cwnd: u64,
    /// Packets that carried a second copy of a small message's data (#762).
    pub copied: u64,
}

/// The connections that lost packets since `before`, each with what it sent
/// and lost in between. A connection first seen now is compared with nothing
/// — its whole count would read as one burst — and is only remembered.
pub(crate) fn losses_since(
    before: &HashMap<usize, PathSnapshot>,
    now: &[PathSnapshot],
) -> Vec<Losses> {
    now.iter()
        .filter_map(|n| {
            let b = before.get(&n.id).filter(|b| b.remote == n.remote)?;
            let lost = n.lost_packets.saturating_sub(b.lost_packets);
            (lost > 0).then(|| Losses {
                remote: n.remote,
                sent: n.sent_packets.saturating_sub(b.sent_packets),
                lost,
                congestion_events: n.congestion_events.saturating_sub(b.congestion_events),
                rtt: n.rtt,
                cwnd: n.cwnd,
                copied: n.copied_packets.saturating_sub(b.copied_packets),
            })
        })
        .collect()
}

/// What a direct QUIC connection's own packets say of the line to a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Line {
    /// Packets in a thousand lost lately.
    pub lost_per_mille: u32,
    /// How far a packet's round trip stands over the least one: the queue on
    /// the way. A lost packet does not raise it — what replaces the packet is
    /// timed on its own (RFC 9002 § 5.1) — so it tells a line that is full from
    /// one that loses, which a message's delay cannot (#762).
    pub queue: Duration,
    /// The least round trip of a packet: the line alone, no computer's work.
    pub least: Duration,
}

/// The share of packets lost, in a thousand, from which a line counts as one
/// that loses them (`quinn_proto`'s `early_copies` ends its copies under it).
const LOSES_PER_MILLE: u32 = 5;

impl Line {
    fn of(path: &PathSnapshot) -> Self {
        Self {
            lost_per_mille: path.lost_per_mille,
            queue: path.rtt.saturating_sub(path.least_rtt),
            least: path.least_rtt,
        }
    }

    pub(crate) fn loses_packets(&self) -> bool {
        self.lost_per_mille >= LOSES_PER_MILLE
    }
}

/// The lines to `nodes`, as their direct QUIC connections read them now; none
/// for a peer reached another way.
pub(crate) fn lines_to<'a>(
    links: &crate::daemon::state::PeerLinks,
    nodes: impl Iterator<Item = &'a crate::types::NodeId>,
) -> Vec<Line> {
    let remotes: Vec<std::net::SocketAddr> = nodes
        .filter_map(crate::network::transport::node_id_to_peer_id)
        .flat_map(|peer| links.of(&peer))
        .filter(|link| !link.relayed)
        .filter_map(|link| udp_address(&link.remote))
        .collect();
    if remotes.is_empty() {
        return Vec::new();
    }
    libp2p::quic::path_snapshots()
        .iter()
        .filter(|path| remotes.contains(&path.remote))
        .map(Line::of)
        .collect()
}

/// The UDP address a QUIC multiaddr names.
fn udp_address(addr: &libp2p::Multiaddr) -> Option<std::net::SocketAddr> {
    use libp2p::multiaddr::Protocol;
    let mut parts = addr.iter();
    let ip: std::net::IpAddr = match parts.next()? {
        Protocol::Ip4(ip) => ip.into(),
        Protocol::Ip6(ip) => ip.into(),
        _ => return None,
    };
    match parts.next()? {
        Protocol::Udp(port) => Some((ip, port).into()),
        _ => None,
    }
}

/// Read every open connection each [`EVERY`] and log those that lost packets,
/// until shutdown.
pub(crate) fn spawn_loss_log(mut shutdown: watch::Receiver<bool>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut before: HashMap<usize, PathSnapshot> = HashMap::new();
        loop {
            tokio::select! {
                _ = tick.tick() => {}
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        return;
                    }
                    continue;
                }
            }
            let now = libp2p::quic::path_snapshots();
            for l in losses_since(&before, &now) {
                tracing::info!(
                    remote = %l.remote,
                    lost = l.lost,
                    sent = l.sent,
                    congestion_events = l.congestion_events,
                    rtt_ms = l.rtt.as_millis() as u64,
                    cwnd_kb = l.cwnd / 1024,
                    sent_twice = l.copied,
                    "DIAG: a QUIC connection lost packets in the last 10 s (#642)"
                );
            }
            before = now.into_iter().map(|s| (s.id, s)).collect();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(id: usize, port: u16, sent: u64, lost: u64) -> PathSnapshot {
        PathSnapshot {
            id,
            remote: std::net::SocketAddr::from(([192, 0, 2, 1], port)),
            sent_packets: sent,
            lost_packets: lost,
            congestion_events: lost / 2,
            rtt: Duration::from_millis(135),
            least_rtt: Duration::from_millis(128),
            cwnd: 64 * 1024,
            copied_packets: 0,
            lost_per_mille: 0,
        }
    }

    /// Only a connection that lost packets since the last reading is named,
    /// with what it sent and lost in between, never its lifetime's totals.
    #[test]
    fn a_connection_is_named_for_the_packets_it_lost_since_the_last_reading() {
        let before: HashMap<usize, PathSnapshot> = [snap(1, 8800, 1_000, 4), snap(2, 8801, 500, 0)]
            .into_iter()
            .map(|s| (s.id, s))
            .collect();
        let now = [snap(1, 8800, 1_400, 7), snap(2, 8801, 900, 0)];
        let named = losses_since(&before, &now);
        assert_eq!(named.len(), 1, "{named:?}");
        assert_eq!((named[0].sent, named[0].lost), (400, 3));
    }

    /// A line that loses packets shows no queue in its packets' round trip; a full one does, whatever it loses.
    #[test]
    fn a_line_that_loses_is_told_from_one_that_is_full() {
        let mut path = snap(1, 8800, 1_000, 60);
        path.lost_per_mille = 60;
        let line = Line::of(&path);
        assert!(line.loses_packets());
        assert_eq!(line.queue, Duration::from_millis(7));
        path.rtt = Duration::from_millis(330);
        assert_eq!(Line::of(&path).queue, Duration::from_millis(202));
        path.lost_per_mille = 1;
        assert!(!Line::of(&path).loses_packets());
    }

    #[test]
    fn a_quic_address_names_its_udp_socket_and_others_none() {
        let named = |a: &str| udp_address(&a.parse().unwrap());
        assert_eq!(
            named("/ip4/192.0.2.7/udp/8800/quic-v1"),
            Some("192.0.2.7:8800".parse().unwrap())
        );
        assert_eq!(
            named("/ip6/2001:db8::7/udp/8800/quic-v1"),
            Some("[2001:db8::7]:8800".parse().unwrap())
        );
        assert_eq!(named("/ip4/192.0.2.7/tcp/8810"), None);
    }

    /// A connection first seen now, or an id quinn handed to a new connection
    /// at another address, is compared with nothing: its count is a lifetime,
    /// not a burst.
    #[test]
    fn a_new_connection_is_remembered_not_reported() {
        let before: HashMap<usize, PathSnapshot> = [snap(1, 8800, 1_000, 4)]
            .into_iter()
            .map(|s| (s.id, s))
            .collect();
        assert!(losses_since(&before, &[snap(2, 8802, 50, 9)]).is_empty());
        assert!(losses_since(&before, &[snap(1, 9000, 1_200, 9)]).is_empty());
    }
}
