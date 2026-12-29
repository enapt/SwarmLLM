//! The path's own round trip, measured again while the connection is in use (SwarmLLM patch).
//!
//! BBR lets out twice what the measured rate delivers in the smallest round trip. A path that
//! becomes more than twice as long (a busy 4G cell, somebody else's upload in the router's
//! queue, another route) then delivers less than the measured rate, whatever the line could
//! carry: the rate reads lower, the window follows it, and so on down to a few packets. Upstream
//! took the smallest round trip of the connection's life, and its rate never fell; since the rate
//! follows the line (PR #3102) that pair ends in a crawl for good: 15.5 Mbit/s became 1 when 20 ms
//! became 120.
//!
//! So the smallest round trip is what the last ProbeRtt measured, with the window kept small so
//! that no queue of ours is in it (BBRv3's `bbr_probe_rtt_min_delay`; quiche and Linux take a new
//! sample every 10 s). And a whole round trip over which nothing came back in twice the smallest
//! contradicts it: that is asked about at once, before the rate has forgotten the line. 10 s
//! later, as quiche and Linux do, the window is at its floor and grows by a quarter every eight
//! round trips from there.

use crate::{Duration, Instant};

/// A ProbeRtt out of its turn comes at most this often. It holds a transfer at three quarters of
/// its window or less for 200 ms. At 2 s a path that jumped twice in a row crawled for a second.
const ASKED_AT_MOST_EVERY: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Default)]
pub(super) struct PathLength {
    /// The smallest sample of the round trip under way, and whether the window bound it at all:
    /// a connection with little to send lowers no estimate, so it has nothing to ask.
    round: Option<Duration>,
    window_bound: bool,
    /// The smallest sample of the ProbeRtt under way.
    probe: Option<Duration>,
    probing: bool,
    probed_at: Option<Instant>,
    /// How much of its usual window the next ProbeRtt gets, where a round trip asked for it.
    share: Option<f32>,
}

impl PathLength {
    pub(super) fn on_ack(&mut self, sample: Duration, app_limited: bool) {
        self.round = Some(self.round.map_or(sample, |least| least.min(sample)));
        self.window_bound |= !app_limited;
        if self.probing {
            self.probe = Some(self.probe.map_or(sample, |least| least.min(sample)));
        }
    }

    /// A round trip has ended. Was all of it over twice `min_rtt`, so that a full window delivers
    /// less than the measured rate? `may_ask`: it did deliver less, and Startup is over (there the
    /// window never shrinks, so nothing is lost by waiting). A window with an ACK or two more than
    /// twice the path's worth queues as long, but delivers the rate: asked then, 600 KB on
    /// 16 Mbit/s took 389 ms instead of 328.
    pub(super) fn contradicts(&mut self, now: Instant, min_rtt: Duration, may_ask: bool) -> bool {
        let window_bound = std::mem::take(&mut self.window_bound);
        let Some(least) = self.round.take() else {
            return false;
        };
        let explained = min_rtt.max(super::MIN_BDP_RTT) * 2;
        let asks = may_ask
            && window_bound
            && least > explained
            && self
                .probed_at
                .is_none_or(|at| now.saturating_duration_since(at) >= ASKED_AT_MOST_EVERY);
        if asks {
            // What comes back is this much less than the measured rate. If the line became slower,
            // three quarters of the old window would still be a queue, and read as distance.
            self.share = Some(explained.as_secs_f32() / least.as_secs_f32());
        }
        asks
    }

    /// The part of its usual window a ProbeRtt runs at.
    pub(super) fn probe_share(&self) -> f32 {
        self.share.unwrap_or(1.0)
    }

    pub(super) fn probe_begins(&mut self) {
        self.probing = true;
        self.probe = None;
    }

    /// The path's round trip as the ProbeRtt that ends now measured it.
    pub(super) fn probe_ends(&mut self, now: Instant) -> Option<Duration> {
        self.probing = false;
        self.share = None;
        self.probed_at = Some(now);
        self.probe.take()
    }
}
