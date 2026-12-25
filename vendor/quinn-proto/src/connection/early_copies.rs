//! A second copy of a small message's packets, sent before a loss is noticed (SwarmLLM patch).
//!
//! A lost packet is noticed a round trip after it left, and what replaces it takes another half.
//! A model split between far computers sends a small message every few tens of milliseconds, each
//! useless until whole and each holding back those after it: where 6% of packets are lost, five of
//! six messages of 30 packets wait an extra round trip. So while a path loses packets, each packet
//! of a small finished stream is sent once more, a moment later, when the connection has nothing
//! else to send. The receiver needs nothing new: RFC 9000 § 2.2 lets stream data arrive any number
//! of times.
//!
//! What bounds it, after RFC 9265 (coding must not hide congestion or add to it):
//! - the path loses [`LOSSY`] of its packets or more, and no more than [`LOST_CAUSE`];
//! - no queue shows: the smoothed round trip is within [`queue_shows`] of the least one;
//! - nothing else waits, and the congestion window and the pacer have room, as for any packet;
//! - a stream longer than [`LONGEST_STREAM`] is a transfer, which a round trip more does not
//!   change;
//! - a packet is copied once, and never where it was acknowledged or declared lost meanwhile.
//!
//! Prior art: Flach et al., "Reducing Web Latency: the Virtue of Gentle Aggression" (SIGCOMM 2013:
//! "Proactive" sends each packet of a short flow twice), libwebrtc's padding made of packets
//! already sent, FlEC (repair only for a flight's tail, in spare window).

use std::collections::VecDeque;

use crate::{Duration, Instant};

/// The share of packets lost from which copies are sent, and the share they stop under.
const LOSSY: f32 = 0.01;
const LOSSY_NO_MORE: f32 = 0.005;

/// Past this share the path is failing, or dropping what exceeds a limit: more packets are no cure.
const LOST_CAUSE: f32 = 0.2;

/// Weight of one packet in the share: about the last 256 packets speak.
const WEIGHT: f32 = 1.0 / 256.0;

/// How long after a packet its copy leaves: a burst of losses that takes the packet should be over.
const AFTER: Duration = Duration::from_millis(5);

/// The longest stream whose packets are copied: a check of 24 rows is ~100 KB, the smallest piece
/// of a model part 128 KiB and its header.
pub(super) const LONGEST_STREAM: u64 = 128 * 1024;

/// The most packets waiting for their copy, so a connection that is never idle keeps no list.
const MOST_WAITING: usize = 512;

#[derive(Debug, Default)]
pub(super) struct EarlyCopies {
    on: bool,
    /// The share of packets lost, smoothed ([`WEIGHT`]).
    lost: f32,
    lossy: bool,
    /// Packets with stream data, in the order sent, and when each left.
    waiting: VecDeque<(u64, Instant)>,
    /// Copies queued that no packet has carried yet.
    queued: usize,
    /// Packets that carried copies, ever.
    pub(super) sent: u64,
}

impl EarlyCopies {
    pub(super) fn new(on: bool) -> Self {
        Self {
            on,
            ..Self::default()
        }
    }

    pub(super) fn is_on(&self) -> bool {
        self.on
    }

    pub(super) fn lost_share(&self) -> f32 {
        self.lost
    }

    /// `packets` were acknowledged, or declared lost.
    pub(super) fn settled(&mut self, packets: usize, lost: bool) {
        for _ in 0..packets.min(MOST_WAITING) {
            self.lost += WEIGHT * (if lost { 1.0 } else { 0.0 } - self.lost);
        }
        self.lossy = self.lost >= if self.lossy { LOSSY_NO_MORE } else { LOSSY };
    }

    /// Whether copies are to be sent now, on a path of this smoothed and least round trip.
    fn wanted(&self, rtt: Duration, least_rtt: Duration) -> bool {
        self.on && self.lossy && self.lost <= LOST_CAUSE && !queue_shows(rtt, least_rtt)
    }

    /// A packet carrying stream data left. Whether it was one of ours.
    pub(super) fn on_sent(&mut self, packet: u64, now: Instant) -> bool {
        if self.queued > 0 {
            self.queued -= 1;
            self.sent += 1;
            return true;
        }
        if self.on && self.lossy {
            if self.waiting.len() == MOST_WAITING {
                self.waiting.pop_front();
            }
            self.waiting.push_back((packet, now));
        }
        false
    }

    /// The next packet whose copy is due.
    pub(super) fn next_due(
        &mut self,
        now: Instant,
        rtt: Duration,
        least_rtt: Duration,
    ) -> Option<u64> {
        if self.waiting.is_empty() {
            return None;
        }
        if !self.wanted(rtt, least_rtt) {
            self.waiting.clear();
            return None;
        }
        let &(packet, sent) = self.waiting.front()?;
        if now < sent + AFTER {
            return None;
        }
        self.waiting.pop_front();
        Some(packet)
    }

    /// The copy asked for by [`Self::next_due`] is queued: the next packet carries it.
    pub(super) fn on_queued(&mut self) {
        self.queued += 1;
    }

    /// When the first packet waiting is due, if that is still to come: the connection wakes for it.
    /// One due already waits for the window, the pacer or other data, each of which wakes the
    /// connection itself; a timer set in the past would have it asked again and again meanwhile.
    pub(super) fn due_at(&self, now: Instant) -> Option<Instant> {
        self.waiting
            .front()
            .map(|&(_, sent)| sent + AFTER)
            .filter(|&due| due > now)
    }

    /// Nothing waits to be sent, so no copy does: one queued was acknowledged before it left.
    pub(super) fn none_queued(&mut self) {
        self.queued = 0;
    }
}

/// Whether the round trip stands far enough over the least one to be a queue: a quarter of it, and
/// 10 ms at least.
fn queue_shows(rtt: Duration, least: Duration) -> bool {
    rtt > least + (least / 4).max(Duration::from_millis(10))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTT: Duration = Duration::from_millis(150);

    fn lossy() -> EarlyCopies {
        let mut c = EarlyCopies::new(true);
        for _ in 0..40 {
            c.settled(15, false);
            c.settled(1, true);
        }
        c
    }

    #[test]
    fn a_clean_path_sends_no_copies() {
        let mut c = EarlyCopies::new(true);
        let t = Instant::now();
        c.settled(500, false);
        assert!(!c.on_sent(1, t));
        assert_eq!(c.due_at(t), None);
        assert_eq!(c.next_due(t + RTT, RTT, RTT), None);
    }

    #[test]
    fn a_lossy_path_copies_each_packet_once_a_moment_later() {
        let mut c = lossy();
        assert!((0.03..0.1).contains(&c.lost_share()), "{}", c.lost_share());
        let t = Instant::now();
        assert!(!c.on_sent(7, t));
        assert_eq!(c.next_due(t, RTT, RTT), None, "not at once");
        assert_eq!(c.due_at(t), Some(t + AFTER));
        assert_eq!(c.due_at(t + AFTER), None, "no timer for what is due already");
        assert_eq!(c.next_due(t + AFTER, RTT, RTT), Some(7));
        c.on_queued();
        assert!(c.on_sent(8, t + AFTER), "the copy is not copied");
        assert_eq!(c.next_due(t + RTT, RTT, RTT), None);
        assert_eq!(c.sent, 1);
    }

    #[test]
    fn a_copy_acknowledged_before_it_left_is_not_counted_against_the_next_packet() {
        let mut c = lossy();
        let t = Instant::now();
        c.on_sent(7, t);
        assert_eq!(c.next_due(t + AFTER, RTT, RTT), Some(7));
        c.on_queued();
        c.none_queued();
        assert!(!c.on_sent(8, t + AFTER));
        assert_eq!(c.sent, 0);
    }

    #[test]
    fn a_queue_or_a_failing_path_ends_the_copies() {
        let t = Instant::now();
        let mut c = lossy();
        c.on_sent(1, t);
        assert_eq!(c.next_due(t + AFTER, RTT + RTT / 2, RTT), None);
        assert_eq!(c.due_at(t), None, "and what waited is dropped");
        let mut c = lossy();
        c.settled(400, true);
        c.on_sent(1, t);
        assert_eq!(c.next_due(t + AFTER, RTT, RTT), None);
    }

    #[test]
    fn copies_end_once_the_path_is_clean_again() {
        let mut c = lossy();
        for _ in 0..6 {
            c.settled(256, false);
        }
        let t = Instant::now();
        assert!(!c.on_sent(1, t));
        assert_eq!(c.due_at(t), None);
    }
}
