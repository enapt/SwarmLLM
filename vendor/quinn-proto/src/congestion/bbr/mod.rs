use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;

use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg32;

use crate::congestion::ControllerMetrics;
use crate::congestion::bbr::bw_estimation::BandwidthEstimation;
use crate::congestion::bbr::line_loss::LineLoss;
use crate::congestion::bbr::min_max::MinMax;
use crate::congestion::bbr::path_length::PathLength;
use crate::connection::RttEstimator;
use crate::{Duration, Instant};

use super::{BASE_DATAGRAM_SIZE, Controller, ControllerFactory};

mod bw_estimation;
mod line_loss;
mod min_max;
mod path_length;

/// Experimental! Use at your own risk.
///
/// Aims for reduced buffer bloat and improved performance over high bandwidth-delay product networks.
/// Based on google's quiche implementation <https://source.chromium.org/chromium/chromium/src/+/master:net/third_party/quiche/src/quic/core/congestion_control/bbr_sender.cc>
/// of BBR <https://datatracker.ietf.org/doc/html/draft-cardwell-iccrg-bbr-congestion-control>.
/// More discussion and links at <https://groups.google.com/g/bbr-dev>.
#[derive(Debug, Clone)]
pub struct Bbr {
    config: Arc<BbrConfig>,
    current_mtu: u64,
    max_bandwidth: BandwidthEstimation,
    acked_bytes: u64,
    mode: Mode,
    loss_state: LossState,
    recovery_state: RecoveryState,
    recovery_window: u64,
    is_at_full_bandwidth: bool,
    pacing_gain: f32,
    high_gain: f32,
    drain_gain: f32,
    cwnd_gain: f32,
    high_cwnd_gain: f32,
    last_cycle_start: Option<Instant>,
    current_cycle_offset: u8,
    init_cwnd: u64,
    min_cwnd: u64,
    prev_in_flight_count: u64,
    exit_probe_rtt_at: Option<Instant>,
    min_rtt: Duration,
    /// When `min_rtt` was last taken; it expires 10 s later (quiche's `min_rtt_timestamp_`).
    min_rtt_timestamp: Option<Instant>,
    /// Set by an ACK that found `min_rtt` expired; ProbeRtt is entered on it.
    min_rtt_expired: bool,
    exiting_quiescence: bool,
    pacing_rate: u64,
    max_acked_packet_number: u64,
    max_sent_packet_number: u64,
    end_recovery_at_packet_number: u64,
    cwnd: u64,
    current_round_trip_end_packet_number: u64,
    round_count: u64,
    bw_at_last_round: u64,
    round_wo_bw_gain: u64,
    /// The connection was app-limited at the last ACK batch.
    app_limited: bool,
    /// Whether the line has lost what went over its measured rate (SwarmLLM patch).
    line_loss: LineLoss,
    /// The path's length, measured again while in use (SwarmLLM patch).
    path_length: PathLength,
    /// How many round trips in a row the connection had more to send than the window let out
    /// (SwarmLLM patch).
    filled_rounds: u32,
    ack_aggregation: AckAggregationState,
    random_number_generator: Pcg32,
}

impl Bbr {
    /// Construct a state using the given `config` and current time `now`
    pub fn new(config: Arc<BbrConfig>, current_mtu: u16) -> Self {
        let initial_window = config.initial_window;
        Self {
            config,
            current_mtu: current_mtu as u64,
            max_bandwidth: BandwidthEstimation::default(),
            acked_bytes: 0,
            mode: Mode::Startup,
            loss_state: Default::default(),
            recovery_state: RecoveryState::NotInRecovery,
            recovery_window: 0,
            is_at_full_bandwidth: false,
            pacing_gain: K_DEFAULT_HIGH_GAIN,
            high_gain: K_DEFAULT_HIGH_GAIN,
            drain_gain: 1.0 / K_DEFAULT_HIGH_GAIN,
            cwnd_gain: K_DEFAULT_HIGH_GAIN,
            high_cwnd_gain: K_DEFAULT_HIGH_GAIN,
            last_cycle_start: None,
            current_cycle_offset: 0,
            init_cwnd: initial_window,
            min_cwnd: calculate_min_window(current_mtu as u64),
            prev_in_flight_count: 0,
            exit_probe_rtt_at: None,
            min_rtt: Default::default(),
            min_rtt_timestamp: None,
            min_rtt_expired: false,
            exiting_quiescence: false,
            pacing_rate: 0,
            max_acked_packet_number: 0,
            max_sent_packet_number: 0,
            end_recovery_at_packet_number: 0,
            cwnd: initial_window,
            current_round_trip_end_packet_number: 0,
            round_count: 0,
            bw_at_last_round: 0,
            round_wo_bw_gain: 0,
            app_limited: false,
            line_loss: LineLoss::default(),
            path_length: PathLength::default(),
            filled_rounds: 0,
            ack_aggregation: AckAggregationState::default(),
            random_number_generator: Pcg32::from_rng(&mut rand::rng()),
        }
    }

    fn enter_startup_mode(&mut self) {
        self.mode = Mode::Startup;
        self.pacing_gain = self.high_gain;
        self.cwnd_gain = self.high_cwnd_gain;
    }

    fn enter_probe_bandwidth_mode(&mut self, now: Instant) {
        self.mode = Mode::ProbeBw;
        self.cwnd_gain = K_DERIVED_HIGH_CWNDGAIN;
        self.last_cycle_start = Some(now);
        // Pick a random offset for the gain cycle out of {0, 2..7} range. 1 is
        // excluded because in that case increased gain and decreased gain would not
        // follow each other.
        let mut rand_index = self
            .random_number_generator
            .random_range(0..K_PACING_GAIN.len() as u8 - 1);
        if rand_index >= 1 {
            rand_index += 1;
        }
        self.current_cycle_offset = rand_index;
        self.pacing_gain = K_PACING_GAIN[rand_index as usize];
    }

    fn update_recovery_state(&mut self, is_round_start: bool) {
        // Exit recovery when there are no losses for a round.
        if self.loss_state.has_losses() {
            self.end_recovery_at_packet_number = self.max_sent_packet_number;
        }
        match self.recovery_state {
            // Enter conservation on the first loss.
            RecoveryState::NotInRecovery if self.loss_state.has_losses() => {
                self.recovery_state = RecoveryState::Conservation;
                // This will cause the |recovery_window| to be set to the
                // correct value in CalculateRecoveryWindow().
                self.recovery_window = 0;
                // Since the conservation phase is meant to be lasting for a whole
                // round, extend the current round as if it were started right now.
                self.current_round_trip_end_packet_number = self.max_sent_packet_number;
            }
            RecoveryState::Growth | RecoveryState::Conservation => {
                if self.recovery_state == RecoveryState::Conservation && is_round_start {
                    self.recovery_state = RecoveryState::Growth;
                }
                // Exit recovery if appropriate.
                if !self.loss_state.has_losses()
                    && self.max_acked_packet_number > self.end_recovery_at_packet_number
                {
                    self.recovery_state = RecoveryState::NotInRecovery;
                }
            }
            _ => {}
        }
    }

    fn update_gain_cycle_phase(&mut self, now: Instant, in_flight: u64) {
        // In most cases, the cycle is advanced after an RTT passes.
        let mut should_advance_gain_cycling = self
            .last_cycle_start
            .map(|last_cycle_start| now.duration_since(last_cycle_start) > self.min_rtt)
            .unwrap_or(false);
        // If the pacing gain is above 1.0, the connection is trying to probe the
        // bandwidth by increasing the number of bytes in flight to at least
        // pacing_gain * BDP.  Make sure that it actually reaches the target, as
        // long as there are no losses suggesting that the buffers are not able to
        // hold that much.
        if self.pacing_gain > 1.0
            && !self.loss_state.has_losses()
            && self.prev_in_flight_count < self.get_target_cwnd(self.pacing_gain)
        {
            should_advance_gain_cycling = false;
        }

        // If pacing gain is below 1.0, the connection is trying to drain the extra
        // queue which could have been incurred by probing prior to it.  If the
        // number of bytes in flight falls down to the estimated BDP value earlier,
        // conclude that the queue has been successfully drained and exit this cycle
        // early.
        if self.pacing_gain < 1.0 && in_flight <= self.get_target_cwnd(1.0) {
            should_advance_gain_cycling = true;
        }

        if should_advance_gain_cycling {
            self.current_cycle_offset = (self.current_cycle_offset + 1) % K_PACING_GAIN.len() as u8;
            self.last_cycle_start = Some(now);
            // Stay in low gain mode until the target BDP is hit.  Low gain mode
            // will be exited immediately when the target BDP is achieved.
            if DRAIN_TO_TARGET
                && self.pacing_gain < 1.0
                && (K_PACING_GAIN[self.current_cycle_offset as usize] - 1.0).abs() < f32::EPSILON
                && in_flight > self.get_target_cwnd(1.0)
            {
                return;
            }
            self.pacing_gain = K_PACING_GAIN[self.current_cycle_offset as usize];
        }
    }

    fn maybe_exit_startup_or_drain(&mut self, now: Instant, in_flight: u64) {
        if self.mode == Mode::Startup && self.is_at_full_bandwidth {
            self.mode = Mode::Drain;
            self.pacing_gain = self.drain_gain;
            self.cwnd_gain = self.high_cwnd_gain;
        }
        if self.mode == Mode::Drain && in_flight <= self.get_target_cwnd(1.0) {
            self.enter_probe_bandwidth_mode(now);
        }
    }

    /// Whether the min RTT sample is more than 10 s old. A connection without one yet has
    /// nothing to expire: the first sample starts the clock, as in quiche.
    fn is_min_rtt_expired(&self, now: Instant, app_limited: bool) -> bool {
        !app_limited
            && self
                .min_rtt_timestamp
                .is_some_and(|taken| now.saturating_duration_since(taken) > K_MIN_RTT_EXPIRY)
    }

    fn maybe_enter_or_exit_probe_rtt(
        &mut self,
        now: Instant,
        is_round_start: bool,
        bytes_in_flight: u64,
    ) {
        let min_rtt_expired = std::mem::take(&mut self.min_rtt_expired);
        if min_rtt_expired && !self.exiting_quiescence && self.mode != Mode::ProbeRtt {
            self.mode = Mode::ProbeRtt;
            self.pacing_gain = 1.0;
            // Do not decide on the time to exit ProbeRtt until the
            // |bytes_in_flight| is at the target small value.
            self.exit_probe_rtt_at = None;
            self.path_length.probe_begins();
        }

        if self.mode == Mode::ProbeRtt {
            match self.exit_probe_rtt_at {
                None => {
                    // If the window has reached the appropriate size, schedule exiting
                    // ProbeRtt.  The CWND during ProbeRtt is
                    // kMinimumCongestionWindow, but we allow an extra packet since QUIC
                    // checks CWND before sending a packet.
                    if bytes_in_flight < self.get_probe_rtt_cwnd().saturating_add(self.current_mtu)
                    {
                        const K_PROBE_RTT_TIME: Duration = Duration::from_millis(200);
                        self.exit_probe_rtt_at = Some(now + K_PROBE_RTT_TIME);
                    }
                }
                Some(exit_time) if is_round_start && now >= exit_time => {
                    if let Some(measured) = self.path_length.probe_ends(now) {
                        self.min_rtt = measured;
                    }
                    self.min_rtt_timestamp = Some(now);
                    if !self.is_at_full_bandwidth {
                        self.enter_startup_mode();
                    } else {
                        self.enter_probe_bandwidth_mode(now);
                    }
                }
                Some(_) => {}
            }
        }

        self.exiting_quiescence = false;
    }

    fn get_target_cwnd(&self, gain: f32) -> u64 {
        let bw = self.max_bandwidth.get_estimate();
        let rtt = Ord::max(self.min_rtt, MIN_BDP_RTT);
        let bdp = rtt.as_micros().saturating_mul(u128::from(bw));
        let bdpf = bdp as f64;
        let cwnd = ((gain as f64 * bdpf) / 1_000_000f64) as u64;
        // BDP estimate will be zero if no bandwidth samples are available yet.
        if cwnd == 0 {
            return self.init_cwnd;
        }
        cwnd.max(self.min_cwnd)
    }

    fn get_probe_rtt_cwnd(&self) -> u64 {
        const K_MODERATE_PROBE_RTT_MULTIPLIER: f32 = 0.75;
        if PROBE_RTT_BASED_ON_BDP {
            return self
                .get_target_cwnd(K_MODERATE_PROBE_RTT_MULTIPLIER * self.path_length.probe_share());
        }
        self.min_cwnd
    }

    fn calculate_pacing_rate(&mut self) {
        let bw = self.max_bandwidth.get_estimate();
        if bw == 0 {
            return;
        }
        let target_rate = (bw as f64 * self.pacing_gain as f64) as u64;
        if self.is_at_full_bandwidth {
            self.pacing_rate = target_rate;
            return;
        }

        // Pace at the rate of initial_window / RTT as soon as RTT measurements are
        // available.
        if self.pacing_rate == 0 && self.min_rtt.as_nanos() != 0 {
            self.pacing_rate =
                BandwidthEstimation::bw_from_delta(self.init_cwnd, self.min_rtt).unwrap();
            return;
        }

        // Do not decrease the pacing rate during startup.
        if self.pacing_rate < target_rate {
            self.pacing_rate = target_rate;
        }
    }

    fn calculate_cwnd(&mut self, now: Instant, bytes_acked: u64, excess_acked: u64) {
        if self.mode == Mode::ProbeRtt {
            return;
        }
        let mut target_window = self.get_target_cwnd(self.cwnd_gain);
        if self.is_at_full_bandwidth {
            // Add the max recently measured ack aggregation to CWND.
            target_window = target_window.saturating_add(self.ack_aggregation.max_ack_height.get());
        } else {
            // Add the most recent excess acked.  Because CWND never decreases in
            // STARTUP, this will automatically create a very localized max filter.
            target_window = target_window.saturating_add(excess_acked);
        }
        // Instead of immediately setting the target CWND as the new one, BBR grows
        // the CWND towards |target_window| by only increasing it |bytes_acked| at a
        // time.
        if self.is_at_full_bandwidth {
            self.cwnd = target_window.min(self.cwnd.saturating_add(bytes_acked));
        } else {
            // Startup, which a connection with little to send never leaves. quiche stops growing
            // here at |target_window|; `line_loss.rs` says why this goes over it, and until when.
            // Twice the initial window is what quiche's rule reaches before it has a rate.
            let enough = target_window.max(self.init_cwnd.saturating_mul(2));
            if self.line_loss.is_lossy(now) {
                self.cwnd = self.cwnd.saturating_add(bytes_acked).min(enough);
            } else if self.cwnd < enough.saturating_mul(line_loss::HEADROOM) {
                self.cwnd = self.cwnd.saturating_add(bytes_acked);
            }
        }

        // Enforce the limits on the congestion window.
        if self.cwnd < self.min_cwnd {
            self.cwnd = self.min_cwnd;
        }
    }

    fn calculate_recovery_window(&mut self, bytes_acked: u64, bytes_lost: u64, in_flight: u64) {
        if !self.recovery_state.in_recovery() {
            return;
        }
        // Set up the initial recovery window.
        if self.recovery_window == 0 {
            self.recovery_window = self.min_cwnd.max(in_flight + bytes_acked);
            return;
        }

        // Remove losses from the recovery window, while accounting for a potential
        // integer underflow.
        if self.recovery_window >= bytes_lost {
            self.recovery_window -= bytes_lost;
        } else {
            // k_max_segment_size = current_mtu
            self.recovery_window = self.current_mtu;
        }
        // In CONSERVATION mode, just subtracting losses is sufficient.  In GROWTH,
        // release additional |bytes_acked| to achieve a slow-start-like behavior.
        if self.recovery_state == RecoveryState::Growth {
            self.recovery_window += bytes_acked;
        }

        // Sanity checks.  Ensure that we always allow to send at least an MSS or
        // |bytes_acked| in response, whichever is larger.
        self.recovery_window = self
            .recovery_window
            .max(in_flight + bytes_acked)
            .max(self.min_cwnd);
    }

    /// <https://datatracker.ietf.org/doc/html/draft-cardwell-iccrg-bbr-congestion-control#section-4.3.2.2>
    fn check_if_full_bw_reached(&mut self, app_limited: bool) {
        if app_limited {
            return;
        }
        let target = (self.bw_at_last_round as f64 * K_STARTUP_GROWTH_TARGET as f64) as u64;
        let bw = self.max_bandwidth.get_estimate();
        if bw >= target {
            self.bw_at_last_round = bw;
            self.round_wo_bw_gain = 0;
            self.ack_aggregation.max_ack_height.reset();
            return;
        }

        self.round_wo_bw_gain += 1;
        if self.round_wo_bw_gain >= K_ROUND_TRIPS_WITHOUT_GROWTH_BEFORE_EXITING_STARTUP as u64
            || (self.recovery_state.in_recovery())
        {
            self.is_at_full_bandwidth = true;
        }
    }
}

impl Controller for Bbr {
    fn on_sent(&mut self, now: Instant, _bytes: u64, last_packet_number: u64) {
        self.max_sent_packet_number = last_packet_number;
        // What ProbeRtt's small window delivers says nothing about the path's bandwidth, nor
        // does what a packet sent while the connection had nothing more to send delivers: their
        // samples count as app-limited, as in quiche and Linux, which mark each packet at send.
        // quinn tells the controller whether it is app-limited only with an ACK, so a packet
        // takes the last ACK batch's answer.
        self.max_bandwidth
            .on_sent(now, self.mode == Mode::ProbeRtt || self.app_limited);
    }

    fn on_ack(
        &mut self,
        now: Instant,
        sent: Instant,
        bytes: u64,
        app_limited: bool,
        _rtt: &RttEstimator,
    ) {
        self.max_bandwidth.on_ack(now, sent, bytes);
        self.acked_bytes += bytes;
        // Not `rtt.min()`: that is the smallest since the connection began, so a path that
        // became longer kept a window made for the short one.
        let sample = now.saturating_duration_since(sent);
        self.path_length.on_ack(sample, app_limited);
        if self.min_rtt_timestamp.is_none() || sample < self.min_rtt {
            self.min_rtt = sample;
            self.min_rtt_timestamp = Some(now);
        }
        self.min_rtt_expired |= self.is_min_rtt_expired(now, app_limited);
    }

    fn on_end_acks(
        &mut self,
        now: Instant,
        in_flight: u64,
        app_limited: bool,
        largest_packet_num_acked: Option<u64>,
    ) {
        let bytes_acked = self.max_bandwidth.bytes_acked_this_window();
        let excess_acked = self.ack_aggregation.update_ack_aggregation_bytes(
            bytes_acked,
            now,
            self.round_count,
            self.max_bandwidth.get_estimate(),
        );
        self.max_bandwidth
            .end_acks(now, self.round_count, app_limited, in_flight);
        self.app_limited = app_limited;
        if let Some(largest_acked_packet) = largest_packet_num_acked {
            self.max_acked_packet_number = largest_acked_packet;
        }

        let mut is_round_start = false;
        if bytes_acked > 0 {
            is_round_start =
                self.max_acked_packet_number > self.current_round_trip_end_packet_number;
            if is_round_start {
                self.current_round_trip_end_packet_number = self.max_sent_packet_number;
                self.round_count += 1;
                // A queue of our own delivers the measured rate; a longer path does not.
                let estimate = self.max_bandwidth.get_estimate();
                let delivers_less = self
                    .max_bandwidth
                    .take_round_best()
                    .is_some_and(|best| best < estimate / 100 * 95);
                let may_ask = self.is_at_full_bandwidth && delivers_less;
                self.min_rtt_expired |= self.path_length.contradicts(now, self.min_rtt, may_ask);
            }
        }

        self.line_loss.on_batch(
            now,
            self.loss_state.lost_bytes,
            bytes_acked,
            is_round_start,
            self.current_mtu,
        );
        if app_limited {
            self.filled_rounds = 0;
        } else if is_round_start {
            self.filled_rounds = self.filled_rounds.saturating_add(1);
        }
        self.update_recovery_state(is_round_start);

        if self.mode == Mode::ProbeBw {
            self.update_gain_cycle_phase(now, in_flight);
        }

        if is_round_start && !self.is_at_full_bandwidth {
            self.check_if_full_bw_reached(app_limited);
        }

        self.maybe_exit_startup_or_drain(now, in_flight);

        self.maybe_enter_or_exit_probe_rtt(now, is_round_start, in_flight);

        // After the model is updated, recalculate the pacing rate and congestion window.
        self.calculate_pacing_rate();
        self.calculate_cwnd(now, bytes_acked, excess_acked);
        self.calculate_recovery_window(bytes_acked, self.loss_state.lost_bytes, in_flight);

        self.prev_in_flight_count = in_flight;
        self.loss_state.reset();
    }

    fn on_congestion_event(
        &mut self,
        _now: Instant,
        _sent: Instant,
        _is_persistent_congestion: bool,
        lost_bytes: u64,
    ) {
        self.loss_state.lost_bytes += lost_bytes;
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.current_mtu = new_mtu as u64;
        self.min_cwnd = calculate_min_window(self.current_mtu);
        self.init_cwnd = self.config.initial_window.max(self.min_cwnd);
        self.cwnd = self.cwnd.max(self.min_cwnd);
    }

    fn window(&self) -> u64 {
        if self.mode == Mode::ProbeRtt {
            return self.get_probe_rtt_cwnd();
        } else if self.recovery_state.in_recovery() && self.mode != Mode::Startup {
            return self.cwnd.min(self.recovery_window);
        }
        self.cwnd
    }

    /// BBR's own rate, once a transfer has filled the line long enough to have measured it.
    ///
    /// The window is two round trips' worth, so pacing by it sends 2.5 times what the line
    /// carries: a short queue drops half of that, and whatever else is sent meanwhile waits
    /// behind the rest. A connection that does not fill the line keeps the window's pace: the
    /// rate measured on it is a floor, and would spread each burst out.
    fn pacing_rate(&self) -> Option<u64> {
        (self.is_at_full_bandwidth && self.filled_rounds >= K_ROUND_TRIPS_THAT_MEASURE_A_LINE)
            .then_some(self.pacing_rate)
            .filter(|rate| *rate > 0)
    }

    fn metrics(&self) -> ControllerMetrics {
        ControllerMetrics {
            congestion_window: self.window(),
            ssthresh: None,
            pacing_rate: Some(self.pacing_rate.saturating_mul(8)),
        }
    }

    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(self.clone())
    }

    fn initial_window(&self) -> u64 {
        self.config.initial_window
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

/// Configuration for the [`Bbr`] congestion controller
#[derive(Debug, Clone)]
pub struct BbrConfig {
    initial_window: u64,
}

impl BbrConfig {
    /// Default limit on the amount of outstanding data in bytes.
    ///
    /// Recommended value: `min(10 * max_datagram_size, max(2 * max_datagram_size, 14720))`
    pub fn initial_window(&mut self, value: u64) -> &mut Self {
        self.initial_window = value;
        self
    }
}

impl Default for BbrConfig {
    fn default() -> Self {
        Self {
            initial_window: K_MAX_INITIAL_CONGESTION_WINDOW * BASE_DATAGRAM_SIZE,
        }
    }
}

impl ControllerFactory for BbrConfig {
    fn build(self: Arc<Self>, _now: Instant, current_mtu: u16) -> Box<dyn Controller> {
        Box::new(Bbr::new(self, current_mtu))
    }
}

#[derive(Debug, Default, Copy, Clone)]
struct AckAggregationState {
    max_ack_height: MinMax,
    aggregation_epoch_start_time: Option<Instant>,
    aggregation_epoch_bytes: u64,
}

impl AckAggregationState {
    fn update_ack_aggregation_bytes(
        &mut self,
        newly_acked_bytes: u64,
        now: Instant,
        round: u64,
        max_bandwidth: u64,
    ) -> u64 {
        // Compute how many bytes are expected to be delivered, assuming max
        // bandwidth is correct. The epoch stays open while idle, so saturate
        // if the product exceeds `u64::MAX`.
        let elapsed =
            now.saturating_duration_since(self.aggregation_epoch_start_time.unwrap_or(now));
        let expected_bytes_acked = u64::try_from(
            u128::from(max_bandwidth).saturating_mul(elapsed.as_micros()) / 1_000_000,
        )
        .unwrap_or(u64::MAX);

        // Reset the current aggregation epoch as soon as the ack arrival rate is
        // less than or equal to the max bandwidth.
        if self.aggregation_epoch_bytes <= expected_bytes_acked {
            // Reset to start measuring a new aggregation epoch.
            self.aggregation_epoch_bytes = newly_acked_bytes;
            self.aggregation_epoch_start_time = Some(now);
            return 0;
        }

        // Compute how many extra bytes were delivered vs max bandwidth.
        // Include the bytes most recently acknowledged to account for stretch acks.
        self.aggregation_epoch_bytes += newly_acked_bytes;
        let diff = self.aggregation_epoch_bytes - expected_bytes_acked;
        self.max_ack_height.update_max(round, diff);
        diff
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Mode {
    // Startup phase of the connection.
    Startup,
    // After achieving the highest possible bandwidth during the startup, lower
    // the pacing rate in order to drain the queue.
    Drain,
    // Cruising mode.
    ProbeBw,
    // Temporarily slow down sending in order to empty the buffer and measure
    // the real minimum RTT.
    ProbeRtt,
}

// Indicates how the congestion control limits the amount of bytes in flight.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum RecoveryState {
    // Do not limit.
    NotInRecovery,
    // Allow an extra outstanding byte for each byte acknowledged.
    Conservation,
    // Allow two extra outstanding bytes for each byte acknowledged (slow
    // start).
    Growth,
}

impl RecoveryState {
    pub(super) fn in_recovery(&self) -> bool {
        !matches!(self, Self::NotInRecovery)
    }
}

#[derive(Debug, Clone, Default)]
struct LossState {
    lost_bytes: u64,
}

impl LossState {
    pub(super) fn reset(&mut self) {
        self.lost_bytes = 0;
    }

    pub(super) fn has_losses(&self) -> bool {
        self.lost_bytes != 0
    }
}

fn calculate_min_window(current_mtu: u64) -> u64 {
    4 * current_mtu
}

// The gain used for the STARTUP, equal to 2/ln(2).
const K_DEFAULT_HIGH_GAIN: f32 = 2.885;
// The newly derived CWND gain for STARTUP, 2.
const K_DERIVED_HIGH_CWNDGAIN: f32 = 2.0;
// The cycle of gains used during the ProbeBw stage.
const K_PACING_GAIN: [f32; 8] = [1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

const K_STARTUP_GROWTH_TARGET: f32 = 1.25;
const K_ROUND_TRIPS_WITHOUT_GROWTH_BEFORE_EXITING_STARTUP: u8 = 3;

// Do not allow initial congestion window to be greater than 200 packets.
const K_MAX_INITIAL_CONGESTION_WINDOW: u64 = 200;

// Round trips a transfer fills the line before its rate is what packets are spaced by.
const K_ROUND_TRIPS_THAT_MEASURE_A_LINE: u32 = 4;

const PROBE_RTT_BASED_ON_BDP: bool = true;
// How long a min RTT sample stands before ProbeRtt measures it again.
const K_MIN_RTT_EXPIRY: Duration = Duration::from_secs(10);
const DRAIN_TO_TARGET: bool = true;

/// Floor on the RTT used for the target window, so sub-millisecond paths aren't starved.
const MIN_BDP_RTT: Duration = Duration::from_millis(1);

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    #[test]
    fn target_window_uses_min_bdp_rtt_floor() {
        let mut bbr = Bbr::new(Arc::new(BbrConfig::default()), 1200);
        bbr.min_rtt = Duration::from_micros(30);

        // 120 KB sent and acknowledged within a millisecond: 120 MB/s.
        let start = Instant::now();
        let acked = start + Duration::from_millis(1);
        bbr.max_bandwidth.on_sent(start, false);
        bbr.max_bandwidth.on_ack(acked, start, 120_000);
        bbr.max_bandwidth.end_acks(acked, 0, false, 0);
        let bw = bbr.max_bandwidth.get_estimate();
        assert_eq!(bw, 120_000_000);

        let expected = 2 * bw * MIN_BDP_RTT.as_micros() as u64 / 1_000_000;
        assert!(expected > bbr.min_cwnd);
        assert_eq!(bbr.get_target_cwnd(2.0), expected);
    }

    #[test]
    fn ack_aggregation_does_not_overflow_after_long_idle_period() {
        let start = Instant::now();
        let rtt = RttEstimator::new(Duration::from_millis(100));
        let mut bbr = Bbr::new(Arc::new(BbrConfig::default()), BASE_DATAGRAM_SIZE as u16);

        // A packet acknowledged 50ns after it was sent is rated at 24 GB/s.
        bbr.on_sent(start, BASE_DATAGRAM_SIZE, 0);
        let first_ack = start + Duration::from_nanos(50);
        bbr.on_ack(first_ack, start, BASE_DATAGRAM_SIZE, false, &rtt);
        bbr.on_end_acks(first_ack, 0, false, Some(0));
        assert_eq!(bbr.max_bandwidth.get_estimate(), 24_000_000_000);

        // An hour at 24 GB/s is more bytes than u64::MAX.
        let later = first_ack + Duration::from_secs(60 * 60);
        bbr.on_sent(later, BASE_DATAGRAM_SIZE, 1);
        let ack_after_idle = later + Duration::from_millis(100);
        bbr.on_ack(ack_after_idle, later, BASE_DATAGRAM_SIZE, false, &rtt);
        bbr.on_end_acks(ack_after_idle, 0, false, Some(1));

        assert_eq!(
            bbr.ack_aggregation.aggregation_epoch_start_time,
            Some(ack_after_idle)
        );
    }

    #[test]
    fn startup_pacing_rate_does_not_overflow_with_large_initial_window() {
        let pacing_rate = |initial_window| {
            let start = Instant::now();
            let rtt = RttEstimator::new(Duration::from_millis(100));
            let mut config = BbrConfig::default();
            config.initial_window(initial_window);
            let mut bbr = Bbr::new(Arc::new(config), BASE_DATAGRAM_SIZE as u16);

            bbr.on_sent(start, BASE_DATAGRAM_SIZE, 0);
            bbr.on_sent(start + Duration::from_millis(1), BASE_DATAGRAM_SIZE, 1);
            let first_ack = start + Duration::from_millis(100);
            bbr.on_ack(first_ack, start, BASE_DATAGRAM_SIZE, false, &rtt);
            bbr.on_end_acks(first_ack, BASE_DATAGRAM_SIZE, false, Some(0));
            let second_ack = first_ack + Duration::from_millis(1);
            bbr.on_ack(second_ack, start, BASE_DATAGRAM_SIZE, false, &rtt);
            bbr.on_end_acks(second_ack, 0, false, Some(1));
            bbr.metrics().pacing_rate
        };

        assert_eq!(pacing_rate(20_000_000_000), Some(200_000_000_000 * 8));
        assert_eq!(pacing_rate(u64::MAX), Some(u64::MAX));
    }

    #[test]
    fn target_cwnd_does_not_overflow_on_high_rtt_burst() {
        let start = Instant::now();
        let rtt = RttEstimator::new(Duration::from_secs(20));
        let mut bbr = Bbr::new(Arc::new(BbrConfig::default()), BASE_DATAGRAM_SIZE as u16);

        // 1.2 TB/s over a 20 s round trip is more than u64::MAX.
        bbr.on_sent(start, BASE_DATAGRAM_SIZE, 0);
        let ack = start + Duration::from_nanos(1);
        bbr.on_ack(ack, start, BASE_DATAGRAM_SIZE, false, &rtt);
        bbr.min_rtt = Duration::from_secs(20);
        bbr.on_end_acks(ack, 0, false, Some(0));
        bbr.window();
    }

    /// A transfer that never stops, or one message after another ([`Self::message`]), over a line of `rate` bytes a second and a round trip of
    /// `delay`, both of which may change; what the line has not sent yet waits in a queue.
    struct Line {
        bbr: Bbr,
        rtt: RttEstimator,
        start: Instant,
        /// Milliseconds since the start.
        t: u64,
        rate: f64,
        delay: u64,
        /// When the line will have sent all it was given, in milliseconds.
        free_at: f64,
        /// Packets on their way: when each was sent and when its ACK arrives.
        flying: VecDeque<(u64, f64)>,
        pn: u64,
        credit: f64,
        /// Packets there still are to send.
        left: u64,
    }

    impl Line {
        const PACKET: u64 = 1200;

        fn new(rate: f64, delay: u64) -> Self {
            Self {
                bbr: Bbr::new(Arc::new(BbrConfig::default()), Self::PACKET as u16),
                rtt: RttEstimator::new(Duration::from_millis(delay)),
                start: Instant::now(),
                t: 0,
                rate,
                delay,
                free_at: 0.0,
                flying: VecDeque::new(),
                pn: 0,
                credit: 0.0,
                left: u64::MAX,
            }
        }

        /// Sends `bytes` and nothing else; the milliseconds until all of it is acknowledged.
        fn message(&mut self, bytes: u64) -> u64 {
            self.left = bytes / Self::PACKET;
            let start = self.t;
            while self.left > 0 || !self.flying.is_empty() {
                self.run(1);
            }
            self.t - start
        }

        /// How long what is sent now waits before the line takes it, in milliseconds.
        fn waits(&self) -> f64 {
            (self.free_at - self.t as f64).max(0.0)
        }

        /// Sends for `ms`; how many bytes a second were delivered meanwhile.
        fn run(&mut self, ms: u64) -> f64 {
            let mut delivered = 0;
            for _ in 0..ms {
                self.t += 1;
                let now = self.start + Duration::from_millis(self.t);
                let mut newest = None;
                while let Some(&(sent, _)) = self.flying.front().filter(|p| p.1 <= self.t as f64) {
                    self.flying.pop_front();
                    let sent = self.start + Duration::from_millis(sent);
                    self.rtt.update(Duration::ZERO, now - sent);
                    self.bbr
                        .on_ack(now, sent, Self::PACKET, self.left == 0, &self.rtt);
                    newest = Some(self.pn - 1 - self.flying.len() as u64);
                    delivered += Self::PACKET;
                }
                if newest.is_some() {
                    let in_flight = self.flying.len() as u64 * Self::PACKET;
                    self.bbr
                        .on_end_acks(now, in_flight, self.left == 0, newest);
                }
                // As a connection spaces its packets: by the controller's rate where it has one,
                // else by 1.25 windows a round trip (`PathData::pacing_window`).
                let window = self.bbr.window();
                let by_window = 1.25 * window as f64 / self.rtt.get().as_secs_f64().max(1e-3);
                let pace = self.bbr.pacing_rate().map_or(by_window, |rate| rate as f64);
                self.credit = (self.credit + pace / 1000.0).min(window as f64);
                while self.left > 0
                    && self.credit >= Self::PACKET as f64
                    && (self.flying.len() as u64 + 1) * Self::PACKET <= window
                {
                    self.credit -= Self::PACKET as f64;
                    self.left -= 1;
                    self.bbr.on_sent(now, Self::PACKET, self.pn);
                    self.pn += 1;
                    let gone =
                        self.free_at.max(self.t as f64) + Self::PACKET as f64 * 1000.0 / self.rate;
                    self.free_at = gone;
                    self.flying.push_back((self.t, gone + self.delay as f64));
                }
            }
            delivered as f64 * 1000.0 / ms as f64
        }
    }

    /// The way to a computer 20 ms off becomes 120 ms long (a busy 4G cell, somebody else's
    /// upload in the router's queue): what the line carries stays, and so must the transfer.
    #[test]
    fn a_line_that_becomes_longer_keeps_its_speed() {
        let mut line = Line::new(2e6, 20);
        line.run(10_000);
        let before = line.run(2_000);
        assert!(before > 1.8e6, "{before:.0} bytes a second at first");
        line.delay = 120;
        line.run(3_000);
        let after = line.run(5_000);
        assert!(
            after > 1.5e6,
            "{after:.0} bytes a second, {before:.0} before"
        );
        // Short again: a window for the long way would now be a queue.
        line.delay = 20;
        line.run(3_000);
        let after = line.run(2_000);
        assert!(after > 1.8e6, "{after:.0} bytes a second on the short way");
        assert!(line.waits() < 60.0, "{:.0} ms of queue", line.waits());
    }

    /// The line itself slows down to a fifth: our own packets make the round trip longer. Asked,
    /// the path is found as short as before, and the rate follows the line.
    #[test]
    fn a_line_that_becomes_slower_is_not_taken_for_a_longer_one() {
        let mut line = Line::new(2e6, 20);
        line.run(12_000);
        line.rate = 4e5;
        line.run(10_000);
        let after = line.run(5_000);
        assert!(after > 3.8e5, "{after:.0} bytes a second of 400,000");
        assert!(line.waits() < 150.0, "{:.0} ms of queue", line.waits());
    }

    /// A message of several windows on a connection that has filled its line before queues for
    /// longer than twice the path, and it is our own queue: the line delivers all it can.
    #[test]
    fn a_message_of_several_windows_is_not_taken_for_a_longer_path() {
        let mut line = Line::new(2e6, 20);
        line.run(12_000);
        line.message(1200);
        let mut took: Vec<u64> = (0..15)
            .map(|_| {
                line.left = 0;
                line.run(900);
                line.message(600_000)
            })
            .collect();
        took.sort_unstable();
        // 300 ms for the line, 20 for the path.
        assert!(took[7] < 345, "{took:?}");
    }

    /// A LAN over Wi-Fi: 2 ms at best, mostly 5 to 30.
    #[test]
    fn a_line_whose_round_trip_jumps_about_keeps_its_speed() {
        let mut line = Line::new(5e6, 2);
        line.run(3_000);
        let mut slowest = f64::MAX;
        for ms in [8, 25, 5, 30, 12, 2, 28, 6, 18, 30, 9, 26, 4, 30, 15] {
            line.delay = ms;
            slowest = slowest.min(line.run(1_000));
        }
        // 1.3 to 2.7 MB/s in 300 runs (the gain cycle starts anywhere); 0.2 to 0.4 without it.
        assert!(
            slowest > 1e6,
            "{slowest:.0} bytes a second in the slowest second"
        );
    }

    /// A connection that sends 600 kB each second over a 200 ms round trip and is otherwise
    /// idle: 3 MB/s is measured, whatever the line could carry.
    struct Bursts {
        bbr: Bbr,
        rtt: RttEstimator,
        now: Instant,
        pn: u64,
    }

    impl Bursts {
        const PACKETS: u64 = 500;
        const RTT: Duration = Duration::from_millis(200);

        fn new() -> Self {
            Self {
                bbr: Bbr::new(Arc::new(BbrConfig::default()), 1200),
                rtt: RttEstimator::new(Self::RTT),
                now: Instant::now(),
                pn: 0,
            }
        }

        /// Sends `count` bursts, the first `lost` packets of each lost. As a connection does,
        /// it tells the controller of the loss after the ACK that showed it.
        fn send(&mut self, count: u64, lost: u64) {
            for _ in 0..count {
                let first = self.pn;
                self.pn += Self::PACKETS;
                for pn in first..self.pn {
                    self.bbr.on_sent(self.now, 1200, pn);
                }
                let acked = self.now + Self::RTT;
                self.rtt.update(Duration::ZERO, Self::RTT);
                for _ in lost..Self::PACKETS {
                    self.bbr.on_ack(acked, self.now, 1200, true, &self.rtt);
                }
                self.bbr.on_end_acks(acked, 0, true, Some(self.pn - 1));
                if lost > 0 {
                    self.bbr
                        .on_congestion_event(acked, self.now, false, lost * 1200);
                }
                self.now += Duration::from_secs(1);
            }
        }

        /// The window in kB.
        fn window(&self) -> u64 {
            self.bbr.window() / 1000
        }
    }

    // What the measured rate asks for in Startup: 2.885 round trips of 3 MB/s, 1,731 kB.

    #[test]
    fn on_a_line_that_loses_nothing_the_window_stands_four_times_over_the_rate() {
        // Upstream's stood at every byte ever acked: 120 MB after these.
        let mut line = Bursts::new();
        line.send(200, 0);
        let window = line.window();
        assert!((6_900..7_600).contains(&window), "{window} kB");
    }

    #[test]
    fn a_line_that_loses_part_of_a_burst_gets_the_measured_rate_for_a_minute() {
        let mut line = Bursts::new();
        line.send(30, 0);
        line.send(1, 100);
        // The loss counts with the next round trip's ACKs.
        line.send(2, 0);
        let bound = line.window();
        assert!((1_100..1_800).contains(&bound), "{bound} kB");
        line.send(50, 0);
        let bound = line.window();
        assert!(
            (1_100..1_800).contains(&bound),
            "{bound} kB within the minute"
        );
        line.send(30, 0);
        let window = line.window();
        assert!(
            (6_900..7_600).contains(&window),
            "{window} kB a minute later"
        );
    }

    #[test]
    fn a_trickle_acked_once_the_window_is_full_does_not_lower_the_estimate() {
        // 1 MB/s for 2 s, then a packet every 20 ms while the connection is app-limited, and
        // from 4 s a window full of data (not sent here): the trickle's last packets are acked
        // while the connection is not app-limited. Their 50 kB/s must not replace the 1 MB/s,
        // which is 20 round trips old by then.
        const RTT: Duration = Duration::from_millis(100);
        let start = Instant::now();
        let mut bbr = Bbr::new(Arc::new(BbrConfig::default()), 1200);
        let mut rtt = RttEstimator::new(RTT);
        let mut in_flight = std::collections::VecDeque::<(Duration, u64)>::new();
        let (mut pn, mut next) = (0, Duration::ZERO);
        for step in 0..=42_000 {
            let t = Duration::from_micros(step * 100);
            let app_limited = (Duration::from_secs(2)..Duration::from_secs(4)).contains(&t);
            // The receiver acks every second packet.
            while in_flight.len() >= 2 && in_flight[1].0 + RTT <= t {
                let now = start + in_flight[1].0 + RTT;
                let mut largest = 0;
                for (sent, n) in in_flight.drain(..2) {
                    rtt.update(Duration::ZERO, now - (start + sent));
                    bbr.on_ack(now, start + sent, 1000, app_limited, &rtt);
                    largest = n;
                }
                let bytes = in_flight.len() as u64 * 1000;
                bbr.on_end_acks(now, bytes, app_limited, Some(largest));
            }
            if t < Duration::from_secs(4) && t >= next {
                bbr.on_sent(start + t, 1000, pn);
                in_flight.push_back((t, pn));
                pn += 1;
                next = t + Duration::from_millis(if app_limited { 20 } else { 1 });
            }
        }
        let bw = bbr.max_bandwidth.get_estimate();
        assert!((950_000..1_050_000).contains(&bw), "{bw} B/s");
    }

    #[test]
    fn a_transfer_that_fills_the_line_is_paced_at_the_lines_rate() {
        // 1 MB/s over a 100 ms round trip, always more to send.
        const RTT: Duration = Duration::from_millis(100);
        let start = Instant::now();
        let mut bbr = Bbr::new(Arc::new(BbrConfig::default()), 1200);
        let mut rtt = RttEstimator::new(RTT);
        rtt.update(Duration::ZERO, RTT);
        let ack = |bbr: &mut Bbr, pn: u64, app_limited| {
            let sent = start + Duration::from_millis(pn);
            bbr.on_ack(sent + RTT, sent, 1000, app_limited, &rtt);
            bbr.on_end_acks(sent + RTT, 100_000, app_limited, Some(pn));
        };
        let mut first_paced = None;
        for ms in 0..3_000 {
            if ms >= 100 {
                ack(&mut bbr, ms - 100, false);
            }
            bbr.on_sent(start + Duration::from_millis(ms), 1000, ms);
            if bbr.pacing_rate().is_some() && first_paced.is_none() {
                first_paced = Some(ms);
            }
        }
        // Not before its round trips have measured the line.
        assert!(first_paced.is_some_and(|ms| ms >= 400), "{first_paced:?}");
        // Probing sends 1.25 and 0.75 of the measured rate in turn.
        let rate = bbr.pacing_rate().unwrap();
        assert!((700_000..1_300_000).contains(&rate), "{rate} B/s");
        // With nothing more to send, bursts go at the window's pace again.
        ack(&mut bbr, 2_900, true);
        assert_eq!(bbr.pacing_rate(), None);
    }

    /// A path with no bottleneck: each round sends a burst of packets, and one ACK batch
    /// acks all of them a round trip later. As a connection does, it updates its
    /// `RttEstimator` after BBR has seen the ACK.
    struct Path {
        bbr: Bbr,
        rtt: RttEstimator,
        start: Instant,
        now: Instant,
        pn: u64,
    }

    impl Path {
        fn new() -> Self {
            let start = Instant::now();
            Self {
                bbr: Bbr::new(Arc::new(BbrConfig::default()), 1200),
                rtt: RttEstimator::new(Duration::from_millis(333)),
                start,
                now: start,
                pn: 0,
            }
        }

        /// Sends `packets` packets of 1200 bytes and acks them `rtt` later.
        fn round(&mut self, packets: u64, rtt: Duration, app_limited: bool) {
            let sent = self.now;
            for _ in 0..packets {
                self.bbr.on_sent(sent, 1200, self.pn);
                self.pn += 1;
            }
            self.now += rtt;
            for _ in 0..packets {
                self.bbr
                    .on_ack(self.now, sent, 1200, app_limited, &self.rtt);
            }
            self.bbr
                .on_end_acks(self.now, 0, app_limited, Some(self.pn - 1));
            self.rtt.update(Duration::ZERO, rtt);
        }

        fn elapsed(&self) -> Duration {
            self.now - self.start
        }
    }

    #[test]
    fn the_first_ack_does_not_enter_probe_rtt() {
        // With no min RTT sample yet, there is nothing to expire: the connection starts in
        // Startup and stays there, its window growing.
        let mut path = Path::new();
        path.round(10, Duration::from_millis(50), false);
        assert!(path.bbr.mode == Mode::Startup, "{:?}", path.bbr.mode);
        assert!(path.bbr.window() >= path.bbr.init_cwnd);
    }

    #[test]
    fn probe_rtt_comes_when_the_min_rtt_is_10_s_old() {
        let mut path = Path::new();
        let mut first_probe_rtt = None;
        while path.elapsed() < Duration::from_secs(12) {
            path.round(10, Duration::from_millis(50), false);
            if path.bbr.mode == Mode::ProbeRtt {
                first_probe_rtt.get_or_insert(path.elapsed());
            }
        }
        let at = first_probe_rtt.expect("ProbeRtt within 12 s");
        assert!(
            at > K_MIN_RTT_EXPIRY && at <= K_MIN_RTT_EXPIRY + Duration::from_millis(200),
            "first ProbeRtt at {at:?}"
        );
    }
}
