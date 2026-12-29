//! Whether a line has shown that it drops what is sent over the rate measured on it (SwarmLLM patch).
//!
//! A sender with little to send never fills the line, so its measured rate is a floor, not the
//! line's rate, and a window sized from it spreads each burst out: on a fast clean line a 280 kB
//! message arrived 27-45 ms later. A window far over it sends the burst at the full speed of the
//! computer's own link, and a router with a short queue then drops a quarter of a 600 kB one. So
//! the window may stand [`HEADROOM`] times over what the rate asks for until a round trip loses
//! packets as BBRv3 counts it (draft-ietf-ccwg-bbr-03: over 2%, and at least 6), and for
//! [`REMEMBERED`] after that it may not.

use crate::{Duration, Instant};

/// How far over the measured rate's window a sender may go on a line that has not lost packets.
pub(super) const HEADROOM: u64 = 4;

/// How long a round trip that lost packets counts. A line that still drops such bursts then loses
/// one a minute; one that had a bad moment is not held to it for the connection's life.
const REMEMBERED: Duration = Duration::from_secs(60);

/// BBRv3's `BBRStartupFullLossCnt`: one or two packets lost from a small message say nothing.
const FEWEST_PACKETS: u64 = 6;

#[derive(Clone, Debug, Default)]
pub(super) struct LineLoss {
    /// Bytes lost and acked in the round trip being counted.
    lost: u64,
    acked: u64,
    until: Option<Instant>,
}

impl LineLoss {
    /// Counts one ACK batch; `is_round_start` says that it closes the round trip.
    pub(super) fn on_batch(
        &mut self,
        now: Instant,
        lost: u64,
        acked: u64,
        is_round_start: bool,
        mtu: u64,
    ) {
        self.lost = self.lost.saturating_add(lost);
        self.acked = self.acked.saturating_add(acked);
        if !is_round_start {
            return;
        }
        let over_2_percent = self.lost > self.lost.saturating_add(self.acked) / 50;
        if over_2_percent && self.lost >= FEWEST_PACKETS * mtu {
            self.until = Some(now + REMEMBERED);
        }
        self.lost = 0;
        self.acked = 0;
    }

    pub(super) fn is_lossy(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MTU: u64 = 1200;

    fn after_a_round(lost_packets: u64, acked_packets: u64) -> (LineLoss, Instant) {
        let now = Instant::now();
        let mut line = LineLoss::default();
        line.on_batch(now, 0, acked_packets * MTU, false, MTU);
        line.on_batch(now, lost_packets * MTU, 0, true, MTU);
        (line, now)
    }

    #[test]
    fn a_round_trip_that_loses_packets_counts_for_a_minute() {
        let (line, now) = after_a_round(100, 400);
        assert!(line.is_lossy(now));
        assert!(line.is_lossy(now + Duration::from_secs(59)));
        assert!(!line.is_lossy(now + Duration::from_secs(60)));
    }

    #[test]
    fn a_few_lost_packets_do_not_count() {
        // 5 of 36 packets is 14%, of a message too small to say so; 6 of 600 is 1%.
        for (lost, acked) in [(0, 500), (5, 31), (6, 594)] {
            let (line, now) = after_a_round(lost, acked);
            assert!(!line.is_lossy(now), "{lost} lost, {acked} acked");
        }
        let (line, now) = after_a_round(6, 30);
        assert!(line.is_lossy(now));
    }

    #[test]
    fn a_round_trip_starts_from_nothing() {
        // Three packets lost in each of many round trips never add up to six.
        let now = Instant::now();
        let mut line = LineLoss::default();
        for _ in 0..20 {
            line.on_batch(now, 3 * MTU, 30 * MTU, true, MTU);
        }
        assert!(!line.is_lossy(now));
    }
}
