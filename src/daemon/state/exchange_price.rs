//! What one exchange with a peer is PRICED at before any forward to it has
//! been timed (FUTURE_WORK #616).
//!
//! Until a forward to a peer is acknowledged (`PeerInfo::ack_srtt_ms`), the
//! planner priced it by `PeerInfo::latency_ms` — the LAST raw sample of either
//! the PEX exchange (direct request-response, every 120 s) or the health pong
//! (a ping flood-published over gossip, answered direct, every 30 s). After a
//! restart that is every peer, and one sample can read 3-7x its link: the 27B's
//! first plan on 2026-12-16 priced Australia at 956 ms against the 128 it read
//! three minutes later, and on 12-17 Italy's first sample was 1,188 against a
//! direct-exchange minimum of 339 (`n1216b/pingsrc/s1.txt`).
//!
//! **The price is the least of the last four samples, from both writers.** The
//! spikes are one-sided — queueing behind a busy event loop or a gossip hop
//! only ever ADDS — so the low end of a short history predicts the next
//! exchange. On `s1.txt` the least of four sat at 340 against Italy's 339
//! minimum, where RFC 6298's smoothing (seeded by the spike) priced it at 833
//! on average and the median of three at 400; on the other seven peers all
//! three were within ~15% of the minimum.
//!
//! Prior art: Ledlie, Pietzuch, Seltzer, "Stable and Accurate Network
//! Coordinates" (ICDCS 2006) § 4.1 — the Moving Percentile filter; of the
//! windows and percentiles they tried, "taking the 25th percentile of the
//! previous four observations (i.e., the minimum)" best predicted the next
//! observation on PlanetLab's "rare but persistent" high outliers. Their
//! NSDI 2007 follow-up on Azureus used "a simple, short, moving median" for
//! the coordinate. We take the predictor, not the coordinate: the distance
//! the coordinate is fed stays `LatencyFilter`'s 30-minute minimum
//! (`metrics.network_coord_samples`), which is a DISTANCE, never a price.
//!
//! What stays raw: `PeerInfo::latency_ms` itself. Its other readers build a
//! DEADLINE from it (`prompt_admission`'s answer wait, `remote_generate`'s
//! hole wait) or subtract it from a measured wait (`whole_prompt_floor`),
//! where a low figure would cut a slow peer's wait short exactly when it is
//! slow. Only the two pricing readers — `PipelineScheduler::get_peer_metrics`
//! and `allocate_offline` — go through
//! [`super::SharedState::priced_round_trip_ms`].
//!
//! A/B: `SWARMLLM_EXCHANGE_PRICE=last` prices the last raw sample as before.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How many recent samples the price is the least of (Ledlie et al.'s `h`).
pub(crate) const EXCHANGE_PRICE_SAMPLES: usize = 4;

/// Past this, a sample no longer describes the link. Four pongs take two
/// minutes, so a connected peer refills the window long before; the age only
/// matters for a peer that went away and came back, whose old best must not
/// price it until three new samples had pushed it out.
pub(crate) const EXCHANGE_SAMPLE_MAX_AGE: Duration = Duration::from_secs(600);

/// The last few round trips of one peer's exchanges, oldest first.
#[derive(Debug, Default)]
pub(crate) struct ExchangeSamples {
    recent: VecDeque<(Instant, u32)>,
}

impl ExchangeSamples {
    /// Record one exchange's round trip, keeping the last
    /// [`EXCHANGE_PRICE_SAMPLES`].
    pub(crate) fn note(&mut self, at: Instant, ms: u32) {
        self.recent.push_back((at, ms));
        while self.recent.len() > EXCHANGE_PRICE_SAMPLES {
            self.recent.pop_front();
        }
    }

    /// The least round trip among the samples still young enough to count;
    /// `None` when there is none.
    pub(crate) fn least(&self, now: Instant) -> Option<u32> {
        self.recent
            .iter()
            .filter(|(at, _)| now.saturating_duration_since(*at) <= EXCHANGE_SAMPLE_MAX_AGE)
            .map(|(_, ms)| *ms)
            .min()
    }
}

/// Which figure prices a peer whose forwards have not been timed yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExchangePrice {
    /// The least of the last [`EXCHANGE_PRICE_SAMPLES`] (the default).
    LeastOfRecent,
    /// The last raw sample (`SWARMLLM_EXCHANGE_PRICE=last`), as before #616.
    Last,
}

impl ExchangePrice {
    pub(crate) fn from_env() -> Self {
        static MODE: std::sync::OnceLock<ExchangePrice> = std::sync::OnceLock::new();
        *MODE.get_or_init(
            || match std::env::var("SWARMLLM_EXCHANGE_PRICE").as_deref() {
                Ok("last") => ExchangePrice::Last,
                _ => ExchangePrice::LeastOfRecent,
            },
        )
    }
}

impl super::SharedState {
    /// Record a round trip timed on an exchange with `peer` — the PEX answer
    /// and the health pong, the two writers of `PeerInfo::latency_ms`. Called
    /// after their `peer_registry` guard drops.
    pub fn note_exchange_round_trip(&self, peer: &crate::types::NodeId, ms: u32) {
        self.metrics
            .exchange_samples
            .entry(peer.clone())
            .or_default()
            .note(Instant::now(), ms);
    }

    /// `peer`'s last connection closed: what was measured to a computer on this
    /// network goes at once, not with its age like any other's. A laptop that
    /// leaves the home and comes back over an overlay network would else be a
    /// millisecond away for another quarter of an hour, and be sent parts past
    /// the owner's upload limit (`SharedState::is_in_this_home`, #775). Nothing
    /// is lost by it: such a computer is measured again by its first exchange.
    pub fn forget_the_home_distance(&self, peer: &crate::types::NodeId) {
        let on_this_network = self.peer_registry.get(peer).is_some_and(|p| p.is_lan_peer);
        if on_this_network {
            self.metrics.network_coord_samples.remove(peer);
        }
    }

    /// Drop the round-trip records of peers that have gone (#616's residual,
    /// pre-release review 2026-12-17): `exchange_samples` gained an entry per
    /// peer ever heard — PEX answers included, outside the registry check —
    /// and `network_coord_samples` one per peer ever pinged, and nothing
    /// removed either. Run every health tick, at ONE place rather than at each
    /// of the five that take a peer out of `peer_registry`, so a sixth cannot
    /// forget it. An exchange record goes once no sample in it is young enough
    /// to price ([`ExchangeSamples::least`] answers `None`, as no record
    /// does); a coordinate window once its peer is out of the registry AND its
    /// newest sample is past the age the next sample would flush
    /// (`LatencyFilter::is_stale`) — a peer that reconnects within it keeps
    /// its minimum. Returns how many records went.
    pub fn forget_round_trips_of_departed_peers(&self) -> usize {
        self.forget_round_trips_of_departed_peers_at(
            Instant::now(),
            chrono::Utc::now().timestamp_millis().max(0) as u64,
        )
    }

    pub(crate) fn forget_round_trips_of_departed_peers_at(
        &self,
        now: Instant,
        now_ms: u64,
    ) -> usize {
        let before = self.metrics.exchange_samples.len() + self.metrics.network_coord_samples.len();
        self.metrics
            .exchange_samples
            .retain(|_, samples| samples.least(now).is_some());
        // The registry's keys first: no registry guard is held while the
        // coordinate map's shards are locked.
        let registered: std::collections::HashSet<crate::types::NodeId> =
            self.peer_registry.iter().map(|e| e.key().clone()).collect();
        self.metrics
            .network_coord_samples
            .retain(|peer, window| registered.contains(peer) || !window.is_stale(now_ms));
        before.saturating_sub(
            self.metrics.exchange_samples.len() + self.metrics.network_coord_samples.len(),
        )
    }

    /// What one exchange with this peer is PRICED at (ms): forwarding to it
    /// where a forward has been acknowledged (`ack_srtt_ms`), else the least of
    /// its recent exchanges ([`ExchangeSamples::least`]), else its last sample.
    /// `None` before any was measured. The single answer for the planner's
    /// pricing readers; a deadline reads `PeerInfo::round_trip_ms` raw.
    pub fn priced_round_trip_ms(&self, peer: &crate::types::PeerInfo) -> Option<u32> {
        self.priced_round_trip_ms_as(peer, ExchangePrice::from_env(), Instant::now())
    }

    pub(crate) fn priced_round_trip_ms_as(
        &self,
        peer: &crate::types::PeerInfo,
        mode: ExchangePrice,
        now: Instant,
    ) -> Option<u32> {
        if let Some(forwarded) = peer.ack_srtt_ms {
            return Some(forwarded);
        }
        if mode == ExchangePrice::Last {
            return peer.latency_ms;
        }
        self.metrics
            .exchange_samples
            .get(&peer.node_id)
            .and_then(|s| s.least(now))
            .or(peer.latency_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lone_spike_does_not_price_the_link() {
        let t0 = Instant::now();
        let mut s = ExchangeSamples::default();
        for (i, ms) in [339u32, 355, 1_188].into_iter().enumerate() {
            s.note(t0 + Duration::from_secs(30 * i as u64), ms);
        }
        assert_eq!(s.least(t0 + Duration::from_secs(90)), Some(339));
    }

    #[test]
    fn only_the_last_four_count_so_a_link_that_got_slower_is_priced_slower() {
        let t0 = Instant::now();
        let mut s = ExchangeSamples::default();
        for (i, ms) in [130u32, 600, 610, 605, 620].into_iter().enumerate() {
            s.note(t0 + Duration::from_secs(30 * i as u64), ms);
        }
        assert_eq!(s.least(t0 + Duration::from_secs(150)), Some(600));
    }

    #[test]
    fn a_sample_from_before_the_peer_went_away_prices_nothing() {
        let t0 = Instant::now();
        let mut s = ExchangeSamples::default();
        s.note(t0, 130);
        let back = t0 + EXCHANGE_SAMPLE_MAX_AGE + Duration::from_secs(60);
        s.note(back, 480);
        assert_eq!(s.least(back), Some(480));
        assert_eq!(s.least(back + EXCHANGE_SAMPLE_MAX_AGE * 2), None);
    }

    /// #616's residual: a peer heard once — a PEX answer, a pong — left an
    /// entry in both round-trip maps for the life of the process. The sweep
    /// drops an exchange record once none of its samples could price, and a
    /// coordinate window once its peer has left the registry and the window
    /// is past the age the next sample flushes. A registered peer's window,
    /// and a young record, stay.
    #[test]
    fn the_round_trips_of_a_peer_that_has_gone_are_forgotten() {
        let state = test_state();
        let gone = crate::types::NodeId([0xA1; 32]);
        let here = crate::types::NodeId([0xB2; 32]);
        let fresh = crate::types::NodeId([0xC3; 32]);
        state.peer_registry.insert(
            here.clone(),
            crate::types::PeerInfo {
                node_id: here.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(40),
                trust_score: 0.5,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        let t0 = Instant::now();
        let t0_ms: u64 = 10_000_000_000;
        for node in [&gone, &here] {
            state
                .metrics
                .exchange_samples
                .entry(node.clone())
                .or_default()
                .note(t0, 120);
            state
                .metrics
                .network_coord_samples
                .entry(node.clone())
                .or_default()
                .observe(t0_ms, 120.0);
        }
        let later = t0 + EXCHANGE_SAMPLE_MAX_AGE + Duration::from_secs(1);
        let later_ms = t0_ms + swarmllm_types::netcoord::LATENCY_SAMPLE_MAX_AGE_MS + 1;
        state
            .metrics
            .exchange_samples
            .entry(fresh.clone())
            .or_default()
            .note(later, 90);
        state
            .metrics
            .network_coord_samples
            .entry(fresh.clone())
            .or_default()
            .observe(later_ms, 90.0);

        assert_eq!(
            state.forget_round_trips_of_departed_peers_at(t0, t0_ms),
            0,
            "control: every record is young, nothing goes"
        );
        assert_eq!(
            state.forget_round_trips_of_departed_peers_at(later, later_ms),
            3,
            "both aged exchange records and the gone peer's aged window go"
        );
        let exchange = &state.metrics.exchange_samples;
        let coords = &state.metrics.network_coord_samples;
        assert!(!exchange.contains_key(&gone) && !coords.contains_key(&gone));
        assert!(
            !exchange.contains_key(&here),
            "an exchange record that prices nothing goes, registered or not"
        );
        assert!(
            coords.contains_key(&here),
            "a registered peer keeps its coordinate window"
        );
        assert!(exchange.contains_key(&fresh) && coords.contains_key(&fresh));
    }

    fn test_state() -> std::sync::Arc<crate::daemon::SharedState> {
        let temp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(temp.path()).unwrap();
        let executor = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = crate::daemon::SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }
}
