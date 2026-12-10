//! How many of this node's bulk point-to-point messages one peer has in
//! flight at once.
//!
//! Every request-response message — inbound and outbound together — holds one
//! stream of its connection until the peer's ACK comes back, a full round
//! trip, and libp2p's request-response handler takes at most
//! `max_concurrent_streams` (100) of them per connection. Past that it DROPS
//! an inbound stream ("Dropping inbound stream because we are at capacity",
//! logged under libp2p's own target, naming no peer) and refuses an outbound
//! one ("max sub-streams reached"). Two computers meeting send each other a
//! burst: their catch-ups (capability, parts list, name), then a manifest
//! digest with one upload claim per model they know (~70), then a pull answer
//! of up to two messages per model the other lacks (up to ~128). Between two
//! computers 150-220 ms apart that is well over 100 streams inside one round
//! trip, so whatever lands last is dropped — on 2026-12-10 it was Australia's
//! parts list on this laptop's restart (16 inbound drops on the next one), and
//! nothing sends a parts list again until the holder's quiet gossip repeat,
//! 5-40 minutes later. Until then the planner has no holder record for that
//! computer and cannot route a split through it.
//!
//! So the bulk kinds — the manifest digest, pull, manifests and upload claims,
//! all of which a peer re-asks for on its own (`PULL_PATIENCE`) — go out at
//! most [`BULK_IN_FLIGHT_PER_PEER`] at a time per peer; the rest wait here in
//! order and go as each earlier one is answered or fails. Everything else —
//! the catch-ups, inference, parts — is sent at once as before, and still
//! fits beside the window: two computers that both keep it leave
//! `100 - 2 x 32` streams for the rest.
//!
//! Prior art: HTTP/2's `SETTINGS_MAX_CONCURRENT_STREAMS` (RFC 9113 § 5.1.2) —
//! "an endpoint MUST NOT exceed the limit set by its peer", and a client
//! queues the requests past it rather than failing them; QUIC's
//! `MAX_STREAMS` (RFC 9000 § 4.6) is the same rule at the transport. libp2p
//! request-response gives the sender no view of the receiver's room, so this
//! keeps well under the one figure both ends share.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::time::{Duration, Instant};

use libp2p::PeerId;

use crate::types::SwarmMessage;

/// Bulk messages one peer may have in flight from this node at once. Two
/// computers both keeping it use at most 64 of the 100 streams their
/// connection's handlers take, leaving room for the catch-ups and inference.
pub(super) const BULK_IN_FLIGHT_PER_PEER: usize = 32;

/// Bulk messages held for one peer at most, beyond those in flight. One
/// meeting is about 70 claims and up to 128 pull answers; a peer re-asks for
/// what was not sent (`PULL_PATIENCE`), so past this the newest is dropped.
pub(super) const BULK_QUEUED_PER_PEER: usize = 256;

/// A send not settled by then no longer holds its place: every request ends
/// in a response or an `OutboundFailure`, so this only guards the window
/// against an event that never comes. An ACK past it is already treated as
/// lost by the slowest deadline this node keeps for one (`RR_ACK_TIMEOUT_MAX_SECS`).
const BULK_IN_FLIGHT_EXPIRES: Duration = Duration::from_secs(60);

/// Is this a kind the window paces? Only what a peer asks for again on its
/// own if it is late or lost — never a catch-up, a part or inference.
/// `SWARMLLM_BULK_WINDOW=0` paces nothing, as before #569, for A/B inside one
/// binary.
pub(super) fn is_bulk(msg: &SwarmMessage) -> bool {
    bulk_window_on() && is_bulk_kind(msg)
}

/// Is #569 on: the window, and the one re-send of a lost catch-up
/// (`resend_lost_catch_up`)? `SWARMLLM_BULK_WINDOW=0` turns both off, so its
/// control arm is the build before #569 (a pre-release review, 2026-12-10:
/// switched off, the re-send still ran).
pub(super) fn bulk_window_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_BULK_WINDOW").ok().as_deref(),
            Some("0")
        )
    })
}

fn is_bulk_kind(msg: &SwarmMessage) -> bool {
    matches!(
        msg,
        SwarmMessage::ManifestDigest(_)
            | SwarmMessage::ManifestPull(_)
            | SwarmMessage::ModelManifest(_)
            | SwarmMessage::HfSourceGossip(_)
    )
}

/// How a message reaches the send: as asked, so a bulk kind takes its place
/// in the peer's window — or as the window's own next, already given its
/// turn. A dequeued message sent "as asked" would find the rest of the queue
/// still waiting and go to its back, again and again, on the event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BulkTurn {
    Asked,
    ItsTurn,
}

/// A bulk message waiting for room in its peer's window.
pub(super) struct Queued {
    pub(super) target_peer_bytes: Vec<u8>,
    pub(super) msg: SwarmMessage,
    pub(super) label: String,
}

/// The window itself, generic over the request id so it can be tested
/// without a swarm (libp2p's `OutboundRequestId` has no public constructor).
pub(super) struct BulkWindow<Id> {
    in_flight: HashMap<PeerId, HashMap<Id, Instant>>,
    owner: HashMap<Id, PeerId>,
    queued: HashMap<PeerId, VecDeque<Queued>>,
}

impl<Id> Default for BulkWindow<Id> {
    fn default() -> Self {
        Self {
            in_flight: HashMap::new(),
            owner: HashMap::new(),
            queued: HashMap::new(),
        }
    }
}

impl<Id: Copy + Eq + Hash> BulkWindow<Id> {
    /// May one more bulk message go to `peer` now? Nothing may jump a queue
    /// that is already waiting, so the order sent is the order asked.
    pub(super) fn has_room(&mut self, peer: &PeerId, now: Instant) -> bool {
        self.expire(peer, now);
        let flying = self.in_flight.get(peer).map_or(0, HashMap::len);
        let waiting = self.queued.get(peer).map_or(0, VecDeque::len);
        flying < BULK_IN_FLIGHT_PER_PEER && waiting == 0
    }

    /// May this message go to `peer` now? One the window dequeued has its
    /// turn ([`BulkTurn::ItsTurn`]) — asked again, it would find the rest of
    /// the queue waiting and go to its back, again and again — and one asked
    /// goes only where there is room ([`Self::has_room`]).
    pub(super) fn goes_now(&mut self, peer: &PeerId, turn: BulkTurn, now: Instant) -> bool {
        turn == BulkTurn::ItsTurn || self.has_room(peer, now)
    }

    /// Hold `queued` until `peer` has room. False when its queue is full and
    /// the message was dropped.
    pub(super) fn hold(&mut self, peer: PeerId, queued: Queued) -> bool {
        let queue = self.queued.entry(peer).or_default();
        if queue.len() >= BULK_QUEUED_PER_PEER {
            return false;
        }
        queue.push_back(queued);
        true
    }

    /// A bulk message went to `peer` as request `id`.
    pub(super) fn sent(&mut self, peer: PeerId, id: Id, now: Instant) {
        self.in_flight.entry(peer).or_default().insert(id, now);
        self.owner.insert(id, peer);
    }

    /// Request `id` was answered or failed. The peer it went to, if it was a
    /// bulk message — whose next queued one may now go.
    pub(super) fn settled(&mut self, id: &Id) -> Option<PeerId> {
        let peer = self.owner.remove(id)?;
        if let Some(flying) = self.in_flight.get_mut(&peer) {
            flying.remove(id);
            if flying.is_empty() {
                self.in_flight.remove(&peer);
            }
        }
        Some(peer)
    }

    /// The next held message for `peer`, if its window has room for it.
    pub(super) fn next_for(&mut self, peer: &PeerId, now: Instant) -> Option<Queued> {
        self.expire(peer, now);
        let flying = self.in_flight.get(peer).map_or(0, HashMap::len);
        if flying >= BULK_IN_FLIGHT_PER_PEER {
            return None;
        }
        let queue = self.queued.get_mut(peer)?;
        let next = queue.pop_front();
        if queue.is_empty() {
            self.queued.remove(peer);
        }
        next
    }

    /// `peer`'s last connection closed: what waits for it goes with it. Its
    /// sends in flight end in `OutboundFailure`s, which settle them.
    pub(super) fn forget(&mut self, peer: &PeerId) -> usize {
        self.queued.remove(peer).map_or(0, |q| q.len())
    }

    /// Messages held for `peer`.
    #[cfg(test)]
    pub(super) fn held_for(&self, peer: &PeerId) -> usize {
        self.queued.get(peer).map_or(0, VecDeque::len)
    }

    fn expire(&mut self, peer: &PeerId, now: Instant) {
        let Some(flying) = self.in_flight.get_mut(peer) else {
            return;
        };
        let stale: Vec<Id> = flying
            .iter()
            .filter(|(_, sent)| now.saturating_duration_since(**sent) >= BULK_IN_FLIGHT_EXPIRES)
            .map(|(id, _)| *id)
            .collect();
        for id in stale {
            flying.remove(&id);
            self.owner.remove(&id);
        }
        if flying.is_empty() {
            self.in_flight.remove(peer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest() -> SwarmMessage {
        SwarmMessage::ManifestDigest(crate::types::ManifestDigest { versions: vec![] })
    }

    fn queued(tag: &str) -> Queued {
        Queued {
            target_peer_bytes: vec![],
            msg: digest(),
            label: tag.to_string(),
        }
    }

    /// **A meeting's burst never puts more than the window in flight to one
    /// peer**, and the rest go, in order, as each earlier one is answered —
    /// the property whose absence dropped Australia's parts list (2026-12-10).
    #[test]
    fn a_burst_waits_for_the_window_and_goes_in_order() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        let now = Instant::now();
        let mut next_id = 0u64;
        let mut sent_order = Vec::new();
        for i in 0..200 {
            let tag = format!("m{i}");
            if w.has_room(&peer, now) {
                w.sent(peer, next_id, now);
                next_id += 1;
                sent_order.push(tag);
            } else {
                assert!(w.hold(peer, queued(&tag)));
            }
        }
        assert_eq!(sent_order.len(), BULK_IN_FLIGHT_PER_PEER);
        assert_eq!(w.held_for(&peer), 200 - BULK_IN_FLIGHT_PER_PEER);
        // Answers come back; each frees one place, never more.
        let mut answered = 0u64;
        while answered < next_id {
            assert_eq!(w.settled(&answered), Some(peer));
            answered += 1;
            while let Some(q) = w.next_for(&peer, now) {
                w.sent(peer, next_id, now);
                next_id += 1;
                sent_order.push(q.label);
                let flying = w.in_flight.get(&peer).map_or(0, HashMap::len);
                assert!(flying <= BULK_IN_FLIGHT_PER_PEER);
            }
        }
        let expected: Vec<String> = (0..200).map(|i| format!("m{i}")).collect();
        assert_eq!(sent_order, expected);
        assert_eq!(w.held_for(&peer), 0);
        assert!(w.in_flight.is_empty() && w.owner.is_empty());
    }

    /// **A dequeued message goes with its turn** — the drain loop sends each
    /// one the window hands it, and the loop ends when the window is full.
    /// Asked through `has_room`, a dequeued message found the rest of the
    /// queue waiting, went to its back, and the loop never ended (caught in
    /// review before the first build, 2026-12-10).
    #[test]
    fn the_drain_sends_each_dequeued_message_once_and_ends() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        let now = Instant::now();
        for id in 0..BULK_IN_FLIGHT_PER_PEER as u64 {
            w.sent(peer, id, now);
        }
        for i in 0..5 {
            assert!(!w.goes_now(&peer, BulkTurn::Asked, now));
            assert!(w.hold(peer, queued(&format!("q{i}"))));
        }
        assert_eq!(w.settled(&0), Some(peer));
        assert_eq!(w.settled(&1), Some(peer));
        // The manager's drain (`send_bulk_in_turn`), step for step.
        let mut next_id = 100u64;
        let mut sent = Vec::new();
        let mut steps = 0;
        while let Some(q) = w.next_for(&peer, now) {
            steps += 1;
            assert!(steps <= 5, "the drain must end");
            assert!(
                !w.goes_now(&peer, BulkTurn::Asked, now),
                "asked again it would wait behind the rest"
            );
            assert!(w.goes_now(&peer, BulkTurn::ItsTurn, now));
            w.sent(peer, next_id, now);
            next_id += 1;
            sent.push(q.label);
        }
        assert_eq!(
            sent,
            vec!["q0", "q1"],
            "two places freed, two sent, in order"
        );
        assert_eq!(w.held_for(&peer), 3);
    }

    /// **A window whose sends all expired drains on the next ask**: with no
    /// event left to come, the queue would otherwise wait for ever.
    #[test]
    fn an_expired_window_drains_on_the_next_ask() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        let then = Instant::now();
        for id in 0..BULK_IN_FLIGHT_PER_PEER as u64 {
            w.sent(peer, id, then);
        }
        assert!(w.hold(peer, queued("waiting")));
        let later = then + BULK_IN_FLIGHT_EXPIRES;
        // The asked message still queues behind the one waiting ...
        assert!(!w.goes_now(&peer, BulkTurn::Asked, later));
        assert!(w.hold(peer, queued("asked")));
        // ... and the drain the manager runs after a hold sends both.
        let mut sent = Vec::new();
        let mut id = 100u64;
        while let Some(q) = w.next_for(&peer, later) {
            w.sent(peer, id, later);
            id += 1;
            sent.push(q.label);
        }
        assert_eq!(sent, vec!["waiting", "asked"]);
    }

    /// Nothing jumps a waiting queue: a new message asked for while others
    /// wait is held behind them even when a place has just come free.
    #[test]
    fn a_new_message_never_jumps_the_queue() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        let now = Instant::now();
        for id in 0..BULK_IN_FLIGHT_PER_PEER as u64 {
            w.sent(peer, id, now);
        }
        assert!(w.hold(peer, queued("first")));
        w.settled(&0);
        assert!(!w.has_room(&peer, now), "a held message is first in line");
        assert_eq!(
            w.next_for(&peer, now).map(|q| q.label),
            Some("first".into())
        );
    }

    /// One peer's window says nothing about another's.
    #[test]
    fn each_peer_has_its_own_window() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let (a, b) = (PeerId::random(), PeerId::random());
        let now = Instant::now();
        for id in 0..BULK_IN_FLIGHT_PER_PEER as u64 {
            w.sent(a, id, now);
        }
        assert!(!w.has_room(&a, now));
        assert!(w.has_room(&b, now));
    }

    /// A held queue is bounded, and a gone peer's queue goes with it.
    #[test]
    fn the_queue_is_bounded_and_a_gone_peer_is_forgotten() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        for i in 0..BULK_QUEUED_PER_PEER {
            assert!(w.hold(peer, queued(&format!("{i}"))));
        }
        assert!(!w.hold(peer, queued("one too many")));
        assert_eq!(w.forget(&peer), BULK_QUEUED_PER_PEER);
        assert_eq!(w.held_for(&peer), 0);
    }

    /// A send whose answer never comes stops holding its place after the
    /// expiry, so one lost event cannot wedge a peer's window for good.
    #[test]
    fn an_unanswered_send_stops_holding_its_place() {
        let mut w: BulkWindow<u64> = BulkWindow::default();
        let peer = PeerId::random();
        let then = Instant::now();
        for id in 0..BULK_IN_FLIGHT_PER_PEER as u64 {
            w.sent(peer, id, then);
        }
        assert!(!w.has_room(&peer, then));
        assert!(w.has_room(&peer, then + BULK_IN_FLIGHT_EXPIRES));
        // Its late answer is no longer the window's.
        assert_eq!(w.settled(&0), None);
    }

    /// Only kinds a peer asks for again are paced — never a catch-up,
    /// whose loss is what the window exists to prevent.
    #[test]
    fn only_kinds_a_peer_asks_for_again_are_paced() {
        assert!(is_bulk_kind(&digest()));
        let announce = crate::model::manifest::shard_announce(
            &crate::model::registry::ModelRegistry::new(),
            crate::types::NodeId([1u8; 32]),
            vec![],
            vec![],
        );
        assert!(!is_bulk_kind(&SwarmMessage::ShardAnnounce(announce)));
    }
}
