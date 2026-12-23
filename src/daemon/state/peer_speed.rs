//! What we have learned about how fast each peer actually computes, and how
//! reliably the path to it delivers.
//!
//! Those are two different questions and the answers must not be mixed. Speed
//! is a property of the peer's hardware; delivery is a property of the link
//! between here and there. Folding a delivery failure into a speed figure is
//! what recorded an RTX 4050 at 345 ms/layer against the 3.1 it had measured
//! minutes earlier — see `delivery_intact_ratio`.
//!
//! # Why prefill and decode are tracked separately
//!
//! They differ by roughly two orders of magnitude on the *same* hardware, and
//! they scale with different things:
//!
//! - **Prefill** processes the whole prompt at once. Its cost is linear in
//!   both the layer count and the prompt size, so it is normalised by
//!   `layers × activation_bytes`.
//! - **Decode** processes a single token. Its cost is linear in layers only.
//!
//! Measured live on 2026-08-01 against one CPU-only peer serving an 8B model
//! over an 8-layer segment: prefill ran at **1275 ms/layer** (10.2s for 213 KB
//! of activations) while decode ran at **18.75 ms/layer** (150 ms). The single
//! blended EMA that preceded this module sat at **239 ms/layer** — a figure
//! that predicts neither, and which is simply an artefact of whatever mix of
//! prefill and decode samples happened to arrive.
//!
//! # Why every figure is kept per model
//!
//! `activation_bytes = tokens × hidden_dim × 4`, so dividing by
//! `layers × activation_bytes` cancels the prompt length. It was once taken to
//! cancel the model too, so one coefficient per peer would transfer across
//! models; it does not — a layer's work grows with its weights, roughly the
//! square of the width, and a mixture-of-experts layer reads only the experts
//! a token is routed to. Since #250 (2026-10-12) every speed figure is kept
//! per (peer, model) — [`ModelSpeed`] — and a model a peer has not run for us
//! is priced from its advertised capability. Prefill remains a first-order
//! model: attention is quadratic in prompt length, so the coefficient drifts
//! with very long prompts. It sizes a *timeout* with a safety factor, not a
//! precise promise.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::types::ModelId;

/// Which half of inference a sample came from. Prefill and decode have
/// separate coefficients — see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkKind {
    Prefill,
    Decode,
    /// A whole model run on the peer, one decode step's share of it.
    ///
    /// **Kept apart from [`WorkKind::Decode`] because the two measure different
    /// things.** A mid-chain decode sample is a coordinator round trip: we send
    /// activations, the peer computes its layers, it sends them back, once per
    /// token. A delegated sample has no per-token round trip at all — the peer
    /// holds the whole model and streams tokens out. Folding them into one EMA
    /// would price a delegated run using a figure that carries a round trip it
    /// will never pay, which is exactly how the delegated option came to be
    /// systematically overcharged (see `docs/FUTURE_WORK.md`).
    Delegated,
}

/// Weight given to the newest sample in each EMA. Responsive enough to follow
/// a peer that has genuinely changed (another workload arriving, thermal
/// throttling) without letting one outlier dominate.
const ALPHA: f32 = 0.3;

/// How long a measured speed keeps influencing ranking.
///
/// Long enough that a peer in steady use is always measured — an active
/// coordinator re-measures a peer on every request it routes there — and short
/// enough that a peer which fell out of rotation returns to a neutral price
/// rather than staying frozen at whatever it happened to score once.
///
/// Ten minutes was picked to sit well above a normal request's gap and well
/// below the timescale over which hardware actually changes.
const RANKING_STALE_AFTER: Duration = Duration::from_secs(600);

/// How long a whole hand-off's prompt floor
/// ([`ModelSpeed::whole_prompt_floor_ms_per_layer_token`]) is believed after its
/// last sample — the health monitor's `PEER_SPEED_MAX_AGE`. Longer than the
/// ranking figures' ten minutes on purpose: the floor steers requests AWAY from
/// the peer, so nothing re-measures it while it holds, and a prompt that ran
/// out of time teaches the next request only while it is remembered (#430).
const WHOLE_PROMPT_FLOOR_FOR: Duration = Duration::from_secs(3_600);

/// How much of a reply may go missing before a peer is priced as unreliable.
///
/// Bounds the penalty rather than letting a run of losses price a peer out
/// permanently: at this floor the multiplier is 20x, which is already decisive
/// against any competitor, and a peer that recovers climbs back out. Without a
/// floor a ratio of zero is an infinite cost, and infinity is not a number a
/// peer can ever come back from.
const MIN_INTACT_DELIVERY_RATIO: f32 = 0.05;

/// The smallest prompt forward, in activation bytes, whose time measures a
/// RATE from below ([`ModelSpeed::prompt_rate`]).
///
/// **Below it the time is the visit, not the bytes.** A forward of "Hi" to a
/// peer abroad spends its ~700 ms on the round trip and the peer's per-visit
/// costs; divided by the 40 KB it carried, that is a rate a 3,700-token prompt
/// then multiplies by ninety. A tester's 5-segment route was priced at
/// `prompt:63277600` — 17.6 hours — and took 145 s (field report 2026-10-16).
/// BBR treats such a sample as app-limited: a throughput sample that did not
/// fill the pipe may RAISE the estimate, never lower it. A per-token TIME is the
/// inverse, so a small forward says what the rate is at MOST, never at least. The
/// same number as `network::manager::tensors::GOODPUT_SAMPLE_MIN_BYTES`, where
/// the same split — a sample is either the round trip or the payload — divides
/// the goodput estimator from the RTT one.
pub(crate) const PROMPT_RATE_MIN_BYTES: usize = 256 * 1024;

/// The prompt a timed forward READ, from the hidden state that carried it: its
/// positions and that hidden state's size. Built only by
/// `PipelineExecutor::prompt_read`, which believes a shape only where the bytes
/// that arrived bear it out. The size, not the segment's answer, says whether
/// the forward was big enough to measure a rate ([`PROMPT_RATE_MIN_BYTES`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptRead {
    pub positions: u32,
    pub bytes: usize,
}

/// A prompt a forward read and the round trip its time carried: 0 for this
/// computer's own. Built only by `SharedState::record_peer_segment_latency`,
/// which knows the link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptTimed {
    pub read: PromptRead,
    pub round_trip_ms: f32,
}

/// The most of a prompt forward's time, beside its round trip, that may be the
/// visit and not the reading. A card left idle ~2 s has dropped its clocks and
/// pays for the climb once a request, however long the prompt: 140-190 ms on
/// an RTX 3070 Laptop (`~/swarmllm-gate/n1223day/prompt699.out`: 60 tokens in
/// 40 ms after a 2 s pause, 227 after 8 s; 1,000 tokens in 300 and 436). In a
/// split its drafter reads the same prompt beside it: 200 recorded passes of
/// at most 80 tokens there, 3-30 s after the last work, took a median 167 ms
/// and 740 at the 90th percentile, against 19 on a card still awake.
///
/// Set at that 90th percentile, not lower: too small an allowance prices a
/// fast computer out of long prompts, and one no longer asked is not measured
/// again; too large a one is put right by the first long prompt it reads.
const VISIT_COSTS_AT_MOST_MS: f32 = 750.0;

/// What the prompts a peer read say of its rate, in ms per (layer × token): no
/// less than `least`, no more than `most`.
///
/// **One timed prompt cannot tell a fixed cost from a rate, only bound the
/// rate** (2026-12-23, #699). Its whole time over layers × tokens is the most
/// the rate can be, and that time less what a visit may cost
/// ([`VISIT_COSTS_AT_MOST_MS`], the round trip) the least. The figure was the
/// first of the two: over eight questions of ~60 tokens, 12-19 s apart, this
/// laptop's card went from 0.036 to 0.256 on the same work, so a 2,000-token
/// prompt over 20 layers was charged ten seconds where the card needs one.
///
/// A long prompt closes the range and the measurement is the price; a short one
/// on a fast computer leaves the prior standing under a ceiling; a short one on
/// a slow computer, seconds long, closes it too.
///
/// Prior art: a passive-aggressive learner moves its estimate only as far as
/// the sample's tolerance asks (Crammer et al. 2006), and BBR's app-limited
/// samples bound a rate from one side ([`PROMPT_RATE_MIN_BYTES`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptRate {
    pub least: f32,
    pub most: f32,
}

impl PromptRate {
    /// What one warm forward of `layers` that took `segment_ms` says. `None`
    /// where it measured nothing: no positions, or under the clock's
    /// millisecond — a 0 would hold the price at nothing (the pre-release
    /// review, 2026-11-12).
    fn of(segment_ms: u64, layers: u32, timed: PromptTimed) -> Option<Self> {
        let work = layers as f64 * timed.read.positions as f64;
        if segment_ms == 0 || work <= 0.0 {
            return None;
        }
        let visit = f64::from(VISIT_COSTS_AT_MOST_MS) + f64::from(timed.round_trip_ms.max(0.0));
        let reading = if timed.read.bytes >= PROMPT_RATE_MIN_BYTES {
            (segment_ms as f64 - visit).max(0.0)
        } else {
            0.0
        };
        Some(Self {
            least: (reading / work) as f32,
            most: (segment_ms as f64 / work) as f32,
        })
    }

    /// This range after another sample: what both allow. Where they allow
    /// nothing in common the peer has changed, and the range moves towards the
    /// new sample by [`ALPHA`], as every average here does.
    fn after(self, sample: Self) -> Self {
        let (least, most) = (self.least.max(sample.least), self.most.min(sample.most));
        if least <= most {
            return Self { least, most };
        }
        let towards = |prev: f32, new: f32| ALPHA * new + (1.0 - ALPHA) * prev;
        Self {
            least: towards(self.least, sample.least),
            most: towards(self.most, sample.most),
        }
    }

    /// The rate to charge a computer whose device-class prior is `prior`: the
    /// prior, held inside what its own prompts have shown.
    pub fn held(self, prior: f32) -> f32 {
        // `max` first: a prior that is not a number answers `least`.
        prior.max(self.least).min(self.most)
    }

    /// A rate known exactly, for a test that prices by one.
    #[cfg(test)]
    pub(crate) fn exactly(rate: f32) -> Self {
        Self {
            least: rate,
            most: rate,
        }
    }
}

/// Least samples before a two-term fit is trusted over the proportional EMA.
///
/// Two points define a line, so three is the first count that can disagree with
/// them — and a fit from two samples is an interpolation dressed as a model.
const TWO_TERM_MIN_SAMPLES: u32 = 4;

/// Least weighted variance in the layer count before the two terms can be told
/// apart at all.
///
/// A peer always given the SAME segment width gives a singular system: every
/// `(fixed, slope)` pair through that one point fits it equally, and solving
/// anyway returns whatever the floating-point noise decides. A peer holding one
/// shard of one model is exactly that case, which is why the proportional EMA
/// stays as the fallback rather than being replaced.
const TWO_TERM_MIN_LAYER_VARIANCE: f32 = 1.0;

/// One peer's `segment_ms ≈ fixed + slope × layers`, fitted online.
///
/// **Why a second term at all.** Measured 2026-09-20 (gotcha #659): a peer given
/// **2 of 32 layers** took a chain's time-per-token from 152 ms to 3768 ms —
/// the other 30 layers cost less than those 2. A model with only a per-layer
/// coefficient cannot express that, in either direction: it under-prices a
/// small segment on an expensive peer and over-prices a large one on a cheap
/// peer, and the first mistake is the one that routes work to the machine that
/// will ruin the request.
///
/// ⚠ **The fixed cost is NOT the round trip and must not be derived from one.**
/// Same session, solo on one model: 105 ms RTT → 5.39 tok/s, 1043 ms → 2.66,
/// 643 ms → **0.48**. The peer 1043 ms away is five times faster than the one
/// 643 ms away, so ping predicts nothing about what a peer does to a chain. It
/// is whatever that peer spends per visit — scheduling, worker IPC, cache
/// handling, its own load — and the only honest way to know it is to measure it.
///
/// Decayed least squares, weighted like the EMAs beside it so one sample moves
/// it by [`ALPHA`]: every accumulator is scaled by `1 - ALPHA` before the new
/// sample is added at `ALPHA`.
#[derive(Debug, Clone, Default)]
struct LinearFit {
    /// Σw, Σwx, Σwx², Σwy, Σwxy with x = layers, y = ms.
    w: f64,
    wx: f64,
    wxx: f64,
    wy: f64,
    wxy: f64,
    samples: u32,
}

impl LinearFit {
    fn observe(&mut self, layers: u32, ms: f64) {
        let decay = (1.0 - ALPHA) as f64;
        let a = ALPHA as f64;
        let x = layers as f64;
        self.w = self.w * decay + a;
        self.wx = self.wx * decay + a * x;
        self.wxx = self.wxx * decay + a * x * x;
        self.wy = self.wy * decay + a * ms;
        self.wxy = self.wxy * decay + a * x * ms;
        self.samples = self.samples.saturating_add(1);
    }

    /// `(fixed_ms, ms_per_layer)`, or `None` when the samples cannot tell the
    /// two apart — too few, or all at one width.
    ///
    /// **A negative SLOPE declines.** Cost falling as a segment gets wider is
    /// not something a peer does; it is what one stall on a narrow segment
    /// looks like, and the proportional EMA is the better answer about those
    /// samples.
    ///
    /// **A negative FIXED term is clamped to zero, not declined.** It is an
    /// estimate of a quantity that cannot be negative, so a peer whose cost
    /// really is proportional fits it at zero plus noise and lands below it
    /// about half the time. Declining there would make this fire only for
    /// expensive peers and never for cheap ones, which is a bias, not a
    /// safeguard. Clamping leaves the slope carrying the whole cost — the
    /// pessimistic direction, and the one this codebase already prefers for a
    /// candidate it is unsure about.
    fn terms(&self) -> Option<(f32, f32)> {
        if self.samples < TWO_TERM_MIN_SAMPLES || self.w <= 0.0 {
            return None;
        }
        // w · Σwx² − (Σwx)² is the weighted variance of x, times w². Zero when
        // every sample had the same layer count.
        let denom = self.w * self.wxx - self.wx * self.wx;
        let variance = denom / (self.w * self.w);
        if !variance.is_finite() || variance < TWO_TERM_MIN_LAYER_VARIANCE as f64 {
            return None;
        }
        let slope = (self.w * self.wxy - self.wx * self.wy) / denom;
        let fixed = (self.wy - slope * self.wx) / self.w;
        if !slope.is_finite() || !fixed.is_finite() || slope < 0.0 {
            return None;
        }
        Some((fixed.max(0.0) as f32, slope as f32))
    }

    /// The samples' mean width in layers, weighted as every figure beside it
    /// is — the width the proportional decode figure was timed at, which is
    /// what a reader needs to take a round trip back OUT of it
    /// ([`TimedOn::DecodeSteps`]'s `layers`). `None` before any sample.
    fn mean_layers(&self) -> Option<f64> {
        (self.w > 0.0 && self.samples > 0).then(|| self.wx / self.w)
    }
}

/// Observed compute speed of one peer on ONE model (#250).
///
/// Kept per model because a layer of one model is not a layer of another: a
/// 30B-A3B's reads ~35 MB a token, a dense 32B's ~310 MB, and before this one
/// figure per peer priced both from whichever model it had last run. Scaling a
/// sample by bytes would not fix it: a card's decode step is bound by how many
/// kernels it submits rather than the bytes they read, so a small model's layer
/// costs more than its bytes say, and a decode figure has the round trip folded
/// into it, which does not scale with the layer at all. A model this peer has
/// not run for us is priced from its advertised capability — what an
/// unmeasured or stale peer has always been priced from.
#[derive(Debug, Clone)]
pub struct ModelSpeed {
    /// EMA of ms per (layer × activation byte) during prefill.
    prefill_ms_per_layer_byte: Option<f32>,
    /// The same coefficient from WARM samples only — the one that may RANK.
    ///
    /// `prefill_ms_per_layer_byte` keeps cold samples on purpose: it sizes how
    /// long to wait, where pessimism is safe. Ranking read it too, as its
    /// fallback when no decode step had been timed, and a single cold segment
    /// — one layer that paid for spawning a worker and loading the model —
    /// then priced a whole node. Measured on the live node 2026-09-27: 2448 ms
    /// for one layer of an 8B, carrying 204,564 bytes, became
    /// `observed_ms_per_layer = 196` for an RTX 3070 that decodes in ~1 ms a
    /// layer — 224x its advertised figure — and it was the node's OWN price,
    /// since this map is keyed by node id, ours included.
    warm_prefill_ms_per_layer_byte: Option<f32>,
    /// What WARM forwards say of the prompt's rate per layer and TOKEN
    /// ([`PromptRate`]) — what a prompt's PRICE is held to
    /// (`parallax::prefill_ms_per_layer`). Kept apart from the two above: the
    /// timeout wants the pessimism of a cold sample, ranking converts its
    /// figure to ONE token where a visit's fixed cost belongs, and a prompt's
    /// price scales a rate to thousands, where it does not.
    prompt_rate: Option<PromptRate>,
    /// A WHOLE hand-off's prompt read, timed at the coordinator — ms per layer
    /// and token, a FLOOR under the price of handing this peer the whole model
    /// (`parallax::prefill_ms_per_layer`), never a discount — and when it was
    /// last fed. See [`Self::note_whole_prompt_read`].
    whole_prompt_floor: Option<(f32, Instant)>,
    /// A first-token wait that came back, waiting for a second before it binds:
    /// alone it may hold a reload or another reply's work, and a peer priced out
    /// by it is not re-measured (the pre-release review, 2026-11-12).
    whole_prompt_unconfirmed: Option<(f32, Instant)>,
    /// EMA of ms per layer for a single-token decode step.
    decode_ms_per_layer: Option<f32>,
    /// EMA of ms per layer for one decode step of a WHOLE model run on the
    /// peer — no per-token round trip. See [`WorkKind::Delegated`].
    delegated_ms_per_layer: Option<f32>,
    /// The same decode samples, fitted as `fixed + slope × layers` instead of
    /// forced through the origin. See [`LinearFit`] for the measurement that
    /// makes the second term necessary. Decode only: it is the token hot path,
    /// and the one where a mispriced small segment ruins a whole reply.
    decode_fit: LinearFit,
    prefill_samples: u32,
    decode_samples: u32,
    delegated_samples: u32,
    /// What the peer itself said it held each decode step of a chain this
    /// node drove, per layer (`SwarmMessage::HopTimings`, #427): an EMA of its
    /// reports, how many, and when the last came. The peer's own word, on its
    /// own clock — it never refreshes `updated_at`, so it cannot keep a figure
    /// this node measured alive past its expiry. See [`Self::note_held_steps`].
    held: Option<(f32, u32, Instant)>,
    updated_at: Instant,
    /// What one of this model's layers weighs, in reference layers
    /// (`scheduler::layer_work_for`), taken at the model's first sample. Only
    /// gossip converts by it: what we send is per reference layer, and what we
    /// receive is put on this model's scale.
    layer_work: f32,
}

impl Default for ModelSpeed {
    fn default() -> Self {
        Self::new(1.0, None)
    }
}

impl ModelSpeed {
    /// A model's first entry for a peer. `gossip_seed` is what other nodes
    /// reported of the peer, per reference layer: it starts the decode EMA on
    /// this model's scale and never ranks by itself (`decode_samples` stays 0
    /// — see [`Self::ranking_ms_per_layer`]).
    pub fn new(layer_work: f32, gossip_seed: Option<f32>) -> Self {
        let layer_work = if layer_work.is_finite() && layer_work > 0.0 {
            layer_work
        } else {
            1.0
        };
        Self {
            prefill_ms_per_layer_byte: None,
            warm_prefill_ms_per_layer_byte: None,
            prompt_rate: None,
            whole_prompt_floor: None,
            whole_prompt_unconfirmed: None,
            decode_ms_per_layer: gossip_seed.map(|s| s * layer_work),
            delegated_ms_per_layer: None,
            decode_fit: LinearFit::default(),
            prefill_samples: 0,
            decode_samples: 0,
            delegated_samples: 0,
            held: None,
            updated_at: Instant::now(),
            layer_work,
        }
    }

    /// A chain hop's own report of how long it held this node's decode steps,
    /// per layer of its segment (#427) — the per-visit work no chained answer
    /// carries: the inbound open, the dispatch, the wait for its turn, the
    /// worker and the queue out. Timed end to end, a chain shows only its
    /// whole round; scaled from prompt passes, a hop priced 545 ms a pass
    /// against ~600 measured.
    ///
    /// It ranks only where this node timed no decode step of the peer, and
    /// reaches only the scheduler's price ([`Self::ranking`]), which floors it
    /// at the peer's stated speed: a peer's word may price it slower, never
    /// faster. Never gossiped ([`Self::ranking_ms_per_layer`]).
    pub fn note_held_steps(&mut self, ms_per_layer: f32, now: Instant) {
        if !ms_per_layer.is_finite() || ms_per_layer <= 0.0 {
            return;
        }
        let fresh = self
            .held
            .filter(|(_, _, at)| now.saturating_duration_since(*at) < RANKING_STALE_AFTER);
        self.held = Some(match fresh {
            Some((prev, reports, _)) => (
                ALPHA * ms_per_layer + (1.0 - ALPHA) * prev,
                reports.saturating_add(1),
                now,
            ),
            None => (ms_per_layer, 1, now),
        });
    }

    /// The hops' own figure while it is fresh, and how many reports it holds.
    fn held_now(&self) -> Option<(f32, u32)> {
        self.held
            .filter(|(_, _, at)| at.elapsed() < RANKING_STALE_AFTER)
            .map(|(ms, reports, _)| (ms, reports))
    }

    /// Fold one completed segment into the matching EMA.
    ///
    /// Samples that cannot be normalised are ignored rather than poisoning the
    /// average: a zero layer count, a prefill with no activation bytes, or a
    /// non-finite duration. `segment_ms` is the wall-clock round trip, so it
    /// includes network time — which is what we want, since the number is used
    /// to decide how long to wait for this peer.
    /// `warm` is whether this peer already had the model resident when the
    /// segment ran. A COLD segment paid for loading the model as well as
    /// running it, so it says almost nothing about how fast the peer computes —
    /// at a few hundred ms of round trip it can be an order of magnitude out.
    ///
    /// A cold sample still updates the PREFILL coefficient, because that sizes
    /// how long we are willing to wait and being pessimistic there is safe. It
    /// must not update the DECODE coefficient, which is what ranks the peer:
    /// ranking on a load time is how a fast machine gets classified as slow and
    /// then never gets another chance to prove otherwise.
    ///
    /// `prompt`: the prompt a forward read ([`PromptTimed`]). The PRICE figure
    /// is per layer and token, so a prompt sample without it prices nothing
    /// ([`Self::prompt_rate`]).
    pub fn observe(
        &mut self,
        kind: WorkKind,
        segment_ms: u64,
        layers: u32,
        activation_bytes: usize,
        prompt: Option<PromptTimed>,
        warm: bool,
    ) {
        if layers == 0 {
            return;
        }
        // The price, per layer and TOKEN, from warm prompt forwards only —
        // judged by the hidden state that carried the prompt, before the byte
        // figure below returns on an answer of no bytes: the end of the model
        // answers with a token, and a last segment's prompt was never priced
        // (rig, 2026-11-12).
        if warm && kind == WorkKind::Prefill {
            if let Some(said) = prompt.and_then(|p| PromptRate::of(segment_ms, layers, p)) {
                self.prompt_rate = Some(self.prompt_rate.map_or(said, |held| held.after(said)));
            }
        }
        let sample = match kind {
            WorkKind::Prefill => {
                if activation_bytes == 0 {
                    return;
                }
                segment_ms as f64 / (layers as f64 * activation_bytes as f64)
            }
            WorkKind::Decode | WorkKind::Delegated => segment_ms as f64 / layers as f64,
        } as f32;
        if !sample.is_finite() {
            return;
        }

        // A cold decode sample is a load time wearing a compute figure's clothes.
        if !warm && matches!(kind, WorkKind::Decode | WorkKind::Delegated) {
            return;
        }
        // And so is a cold PREFILL sample, for anything that ranks: only warm
        // ones reach the figure `ranking_ms_per_layer` falls back to.
        if warm && matches!(kind, WorkKind::Prefill) {
            let slot = &mut self.warm_prefill_ms_per_layer_byte;
            *slot = Some(match *slot {
                Some(prev) => ALPHA * sample + (1.0 - ALPHA) * prev,
                None => sample,
            });
        }
        // The same sample, unnormalised, for the two-term fit. Fed the RAW
        // wall-clock and layer count rather than the per-layer figure above,
        // because dividing by `layers` is precisely what makes the fixed term
        // unrecoverable.
        if matches!(kind, WorkKind::Decode) {
            self.decode_fit.observe(layers, segment_ms as f64);
        }
        let (slot, count) = match kind {
            WorkKind::Prefill => (
                &mut self.prefill_ms_per_layer_byte,
                &mut self.prefill_samples,
            ),
            WorkKind::Decode => (&mut self.decode_ms_per_layer, &mut self.decode_samples),
            WorkKind::Delegated => (
                &mut self.delegated_ms_per_layer,
                &mut self.delegated_samples,
            ),
        };
        *slot = Some(match *slot {
            Some(prev) => ALPHA * sample + (1.0 - ALPHA) * prev,
            None => sample,
        });
        *count = count.saturating_add(1);
        self.updated_at = Instant::now();
    }

    /// Predicted milliseconds for a segment of this shape on this peer, or
    /// `None` when we have never seen the relevant kind of work from it.
    pub fn predict_ms(&self, kind: WorkKind, layers: u32, activation_bytes: usize) -> Option<f32> {
        let predicted = match kind {
            WorkKind::Prefill => {
                self.prefill_ms_per_layer_byte? * layers as f32 * activation_bytes as f32
            }
            // Two-term where the samples can support one. This also sizes the
            // per-segment deadline, where the proportional model was wrong in
            // the dangerous direction: a small segment on a peer with a large
            // fixed cost got a correspondingly small budget and was failed over
            // before it could possibly have answered.
            WorkKind::Decode => match self.decode_terms() {
                Some((fixed, per_layer)) => fixed + per_layer * layers as f32,
                None => self.decode_ms_per_layer? * layers as f32,
            },
            WorkKind::Delegated => self.delegated_ms_per_layer? * layers as f32,
        };
        predicted.is_finite().then_some(predicted)
    }

    /// `(fixed_ms_per_visit, ms_per_layer)` for a decode step, when the samples
    /// can tell the two apart. `None` falls the caller back to the proportional
    /// EMA, which is what every peer used before this existed.
    ///
    /// **Expires with the ranking figure**, for the same reason: a fit nobody
    /// has refreshed in [`RANKING_STALE_AFTER`] describes a peer as it was, and
    /// a stale price is how the routing ratchet starts.
    pub fn decode_terms(&self) -> Option<(f32, f32)> {
        if self.updated_at.elapsed() > RANKING_STALE_AFTER {
            return None;
        }
        self.decode_fit.terms()
    }

    /// Per-layer cost used for *ranking* peers against each other, in ms.
    ///
    /// Ranking wants one comparable number per peer, and decode dominates a
    /// generated answer (one prefill, then one decode step per token), so the
    /// decode coefficient is the honest choice where we have it. Prefill is
    /// converted at a nominal activation width when decode is unseen, so a
    /// peer we have only ever prefilled through still ranks.
    /// **An observation expires.** Past [`RANKING_STALE_AFTER`] this returns
    /// `None`, so the scheduler prices the peer from its advertised capability
    /// instead — the same path a peer we have never measured already takes.
    ///
    /// Without an expiry the EMA has no decay and is only ever updated when we
    /// route to a peer, so a single bad sample is permanent: a peer measured
    /// slow once — during a cold model load, or a momentary load spike — keeps
    /// that number for the life of the process, is priced badly, is therefore
    /// not routed to, and so is never re-measured. That is a ratchet, and it
    /// falls hardest on modest hardware, which is also the hardware most likely
    /// to produce one slow sample while loading.
    ///
    /// Expiring rather than decaying is deliberate: there is no prior stored
    /// here to decay *toward*, and the capability estimate the caller already
    /// falls back to is exactly that prior. Falling back cannot price a peer
    /// worse than one that was never measured at all, which bounds the risk.
    ///
    /// **Only what THIS node timed** — what is gossiped (`ranking_for_gossip`)
    /// and what sorts holders. A hop's own report is not in it: it reaches the
    /// scheduler's price alone, through [`Self::ranking`].
    pub fn ranking_ms_per_layer(&self) -> Option<f32> {
        self.ranking_timed_here().map(|r| r.ms_per_layer)
    }

    /// The figure the scheduler PRICES the peer by, AND what it was timed on —
    /// one answer, so a reader that needs to know whether the figure carries
    /// the round trip (`parallax::vertex_cost_as`) cannot get the number from
    /// one function and its source from another.
    ///
    /// Decode steps this node timed first; else the hops' own reports of a
    /// chain (`TimedOn::HeldSteps`, #427), never under what this node timed of
    /// the peer's prompt passes; else those passes. The scheduler floors a
    /// `HeldSteps` figure at the peer's stated speed (`gather_candidates`).
    pub fn ranking(&self) -> Option<Ranking> {
        let timed_here = self.ranking_timed_here();
        if let Some(
            r @ Ranking {
                timed_on: TimedOn::DecodeSteps { .. },
                ..
            },
        ) = timed_here
        {
            return Some(r);
        }
        match self.held_now() {
            Some((held, reports)) => Some(Ranking {
                ms_per_layer: timed_here.map_or(held, |r| held.max(r.ms_per_layer)),
                timed_on: TimedOn::HeldSteps { reports },
            }),
            None => timed_here,
        }
    }

    /// The ranking figure from what this node timed alone.
    fn ranking_timed_here(&self) -> Option<Ranking> {
        if self.updated_at.elapsed() >= RANKING_STALE_AFTER {
            return None;
        }
        // Only a figure THIS node measured may rank a peer. `merge_ranking_sample`
        // seeds `decode_ms_per_layer` from gossip without touching the sample
        // count, so `decode_samples == 0` means "a stranger's number", and a
        // stranger's number describes the path from THEM to that peer, not from
        // here.
        //
        // This is the same rule the prefill coefficient has always followed —
        // gossip deliberately cannot seed it, because "a figure we did not
        // measure ourselves must not be able to shorten how long we are willing
        // to wait for a peer". Ranking had the identical exposure and no such
        // guard, and the consequence was worse than a bad timeout: an inherited
        // figure OUTRANKS the peer's own advertised speed, because
        // `parallax::vertex_cost` prefers any observation over the static
        // estimate and drops the network term when it has one.
        //
        // Measured 2026-08-19. A probe node that had been alive for minutes and
        // had never sent that peer a single segment already held 1063 ms/layer
        // for an RTX 4050 advertising 20.45 tok/s, against 83 ms/layer for an
        // i5-10500T advertising 0.82. Over 16 layers that priced the GPU at
        // 17,008 ms against 1,328 — a 13x margin against hardware 25x faster —
        // and the request it lost came back at 0.23 tok/s where the same box
        // serves a larger model locally at 36. One node's bad sample had become
        // every node's opinion, because observations travel in
        // `NodeCapability.observed_latencies`.
        if self.decode_samples > 0 {
            if let Some(d) = self.decode_ms_per_layer {
                return Some(Ranking {
                    ms_per_layer: d,
                    timed_on: TimedOn::DecodeSteps {
                        samples: self.decode_samples,
                        layers: self
                            .decode_fit
                            .mean_layers()
                            .map_or(0, |l| l.round().max(1.0) as u32),
                    },
                });
            }
        }
        // Prefill is local by construction, so it can always rank — from WARM
        // samples. A cold one timed a model load (see
        // `warm_prefill_ms_per_layer_byte`); with no warm sample the caller
        // prices from the advertised capability, which is what a node never
        // measured gets, so this can never price one worse than that.
        //
        // ⚠ It does NOT carry the round trip: a prompt pass crosses it once for
        // every position it carries, so scaled to one position it is nearly
        // gone (gotcha #1073 — a 5090 217 ms away read 3.0 ms a layer).
        self.warm_prefill_ms_per_layer_byte.map(|c| Ranking {
            ms_per_layer: c * NOMINAL_DECODE_ACTIVATION_BYTES as f32,
            timed_on: TimedOn::PromptPasses,
        })
    }

    /// Measured prefill coefficient, in ms per (layer x activation byte), or
    /// `None` when this node has never prefilled through this peer.
    ///
    /// Separate from [`Self::ranking_ms_per_layer`] because prefill and decode
    /// are not the same work and do not scale with the same thing: prefill is
    /// linear in prompt length, decode is not. Measured on the same hardware
    /// they differ by roughly two orders of magnitude (see the module docs).
    ///
    /// Expires on the same clock as ranking, and carries the same rule: only a
    /// figure THIS node measured may price a peer, because a stranger's number
    /// describes the path from them to that peer rather than from here.
    /// `merge_ranking_sample` deliberately cannot seed this coefficient, so the
    /// sample check is belt-and-braces rather than the only guard.
    pub fn prefill_ms_per_layer_byte(&self) -> Option<f32> {
        if self.updated_at.elapsed() >= RANKING_STALE_AFTER {
            return None;
        }
        if self.prefill_samples == 0 {
            return None;
        }
        self.prefill_ms_per_layer_byte
    }

    /// What this peer's prompts say of the rate one is PRICED at, in ms per
    /// (layer x token): warm forwards only ([`PromptRate`]). `None` prices the
    /// prompt from the device-class prior alone, as for a peer never measured.
    ///
    /// **Per TOKEN, never per activation byte** (2026-11-12). It was per byte
    /// of the forward's RESULT and priced at a nominal 16,384 bytes a token
    /// (4,096 × f32) — but hidden states cross as Q8_0 by default, ~1.06
    /// bytes a value, so Llama-3.3-70B's 8,704 bytes a token (width 8,192)
    /// priced each measured segment's prompt 1.88× what it took, and a width
    /// of 4,096 3.8× (this node's own 70B segment, 2026-11-09:
    /// `activation_bytes=417812` for 48 tokens). A token is the unit the price
    /// multiplies whatever the width and the encoding, as Petals states a
    /// server's forward speed in tokens a second per block.
    ///
    /// **Why not the coefficient the timeout reads.** That one keeps cold
    /// samples, and a segment that paid for loading the model then priced every
    /// prompt sent there for ten minutes; and it keeps small ones, whose time is
    /// the round trip. A tester's route was priced `prompt:63277600` that way
    /// (report #037). Expires like the others.
    pub fn prompt_rate(&self) -> Option<PromptRate> {
        if self.updated_at.elapsed() >= RANKING_STALE_AFTER {
            return None;
        }
        self.prompt_rate
    }

    /// One whole hand-off's prompt read, timed at the coordinator (#430), in ms
    /// per layer and token: its first token's wait less the round trip and one
    /// step, over the model's layers and the prompt's tokens — or, where no
    /// first token came, the wait that ran out (a right-censored duration: the
    /// read took at least that). Both are LOWER bounds on what the peer's
    /// prompt costs — the peer may have held part of the prompt already, and a
    /// read that was cut off took longer than the wait — so the figure is only
    /// ever a floor ([`Self::whole_prompt_floor_ms_per_layer_token`]). Kept
    /// apart from [`Self::prompt_rate`]: a split segment on the
    /// same machine may run on its card, a whole model mostly on its processor.
    ///
    /// A wait that `ran_out` sets the floor by itself — it is the failure the
    /// floor exists for, ten minutes a time. A wait that came back sets it only
    /// once a second agrees, at the lesser of the two; once set, every sample
    /// moves it (α).
    pub fn note_whole_prompt_read(&mut self, ms_per_layer_token: f32, ran_out: bool, now: Instant) {
        if !ms_per_layer_token.is_finite() || ms_per_layer_token <= 0.0 {
            return;
        }
        let live = |sample: Option<(f32, Instant)>| {
            sample
                .filter(|(_, at)| now.saturating_duration_since(*at) < WHOLE_PROMPT_FLOOR_FOR)
                .map(|(figure, _)| figure)
        };
        let next = match (
            self.whole_prompt_floor_at(now),
            live(self.whole_prompt_unconfirmed),
        ) {
            (Some(prev), _) => ALPHA * ms_per_layer_token + (1.0 - ALPHA) * prev,
            (None, _) if ran_out => ms_per_layer_token,
            (None, Some(first)) => first.min(ms_per_layer_token),
            (None, None) => {
                self.whole_prompt_unconfirmed = Some((ms_per_layer_token, now));
                return;
            }
        };
        self.whole_prompt_floor = Some((next, now));
        self.whole_prompt_unconfirmed = None;
    }

    /// The least this peer's prompt costs a whole-model run, ms per layer and
    /// token, while [`WHOLE_PROMPT_FLOOR_FOR`] has not passed since its last
    /// sample. A price reads it as `max(it × tokens, its own figure)`, never in
    /// place of one.
    pub fn whole_prompt_floor_ms_per_layer_token(&self) -> Option<f32> {
        self.whole_prompt_floor_at(Instant::now())
    }

    fn whole_prompt_floor_at(&self, now: Instant) -> Option<f32> {
        self.whole_prompt_floor
            .filter(|(_, at)| now.saturating_duration_since(*at) < WHOLE_PROMPT_FLOOR_FOR)
            .map(|(floor, _)| floor)
    }

    /// The newest thing this model's entry learned: a sample, a gossip merge or
    /// a hand-off's prompt floor — what keeps the entry from being forgotten.
    fn last_touched(&self) -> Instant {
        [self.whole_prompt_floor, self.whole_prompt_unconfirmed]
            .into_iter()
            .flatten()
            .map(|(_, at)| at)
            .chain(self.held.map(|(_, _, at)| at))
            .fold(self.updated_at, std::cmp::max)
    }

    /// Per-layer cost of running a **whole model** on this peer, in ms — the
    /// delegated shape, with no per-token round trip in it.
    ///
    /// Separate from [`Self::ranking_ms_per_layer`] on purpose, and the two must
    /// not substitute for each other. A mid-chain decode sample carries the
    /// coordinator's round trip amortised over however many layers that segment
    /// happened to own; reusing it to price a delegated run charges that round
    /// trip several times over for a trip the delegated run never makes. Measured
    /// at roughly 2.7x for a 16-layer delegation priced from a 6-layer mid-chain
    /// observation, which is why the router kept preferring a split that ran
    /// 11.2s → 17.8s.
    ///
    /// Expires on the same clock as ranking, and for the same reason: an EMA with
    /// no decay that is only updated when we route to a peer would freeze a peer
    /// at one bad sample and then never re-measure it.
    ///
    /// Like ranking, this returns only a figure **this node measured**. Gossip
    /// cannot seed it — `merge_ranking_sample` writes the decode coefficient and
    /// never touches this one — but the sample count is checked anyway so the
    /// rule holds by construction rather than by where a caller happens to write.
    pub fn delegated_ms_per_layer(&self) -> Option<f32> {
        if self.updated_at.elapsed() >= RANKING_STALE_AFTER {
            return None;
        }
        if self.delegated_samples == 0 {
            return None;
        }
        self.delegated_ms_per_layer
    }

    pub fn delegated_samples(&self) -> u32 {
        self.delegated_samples
    }

    /// Fold in a per-layer figure that another node gossiped to us, weighted
    /// by how much we trust the reporter.
    ///
    /// Gossip carries "this peer computes a layer in about X ms", which is the
    /// ranking-scale quantity, so it merges into the decode coefficient. It
    /// deliberately cannot seed the *prefill* coefficient: prefill sizes a
    /// timeout, and a figure we did not measure ourselves must not be able to
    /// shorten how long we are willing to wait for a peer.
    ///
    /// An unseen peer is only seeded by a sufficiently trusted reporter
    /// (`seed_threshold`); below that the sample refines an existing estimate
    /// but cannot create one.
    pub fn merge_ranking_sample(
        &mut self,
        sample_ms_per_layer: f32,
        weight: f32,
        seed_threshold: f32,
    ) {
        if !sample_ms_per_layer.is_finite() || sample_ms_per_layer <= 0.0 || weight <= 0.0 {
            return;
        }
        let weight = weight.clamp(0.0, 1.0);
        let effective_alpha = ALPHA * weight;
        match self.decode_ms_per_layer {
            Some(prev) => {
                self.decode_ms_per_layer =
                    Some(effective_alpha * sample_ms_per_layer + (1.0 - effective_alpha) * prev);
                self.updated_at = Instant::now();
            }
            None => {
                if weight >= seed_threshold {
                    self.decode_ms_per_layer = Some(sample_ms_per_layer);
                    self.updated_at = Instant::now();
                }
            }
        }
    }

    pub fn prefill_samples(&self) -> u32 {
        self.prefill_samples
    }

    pub fn decode_samples(&self) -> u32 {
        self.decode_samples
    }

    pub fn updated_at(&self) -> Instant {
        self.updated_at
    }
}

/// What we have measured of one peer: how fast it computes each model it ran
/// for us, and how reliably the path to it delivers.
#[derive(Debug, Clone)]
pub struct PeerSpeed {
    /// Per model — see [`ModelSpeed`] for why one model's figure never prices
    /// another's layers. As many entries as models this node routes through
    /// the peer; `forget_models_idle_for` drops the ones it stopped running.
    models: HashMap<ModelId, ModelSpeed>,
    /// A decode figure gossiped about this peer, in ms per REFERENCE layer (a
    /// 7B Q4's), kept to seed a model we have not measured it on yet.
    gossip_seed: Option<f32>,
    /// When a gossip merge last moved [`Self::gossip_seed`], or the entry was
    /// made. [`Self::updated_at`] adds the models' own clocks.
    updated_at: Instant,
    /// EMA over "did this reply arrive intact", 1.0 = nothing lost.
    ///
    /// **This measures the PATH, not the hardware.** Every `StreamingToken` is
    /// an independent fire-and-forget send with no acknowledgement and no
    /// retransmission, so one drop truncates a reply permanently — the
    /// reassembler may only release the consecutive run. Measured 2026-08-20:
    /// all six losses in a session were on peers 450-650 ms away and none on
    /// the peer at 1 ms, despite that one serving more requests.
    ///
    /// Kept apart from the speed coefficients because a lossy link says nothing
    /// about how fast a peer computes — conflating them is what recorded an RTX
    /// 4050 at 345 ms/layer against its real 3.1. Kept apart from trust because
    /// **nobody is at fault**: the peer generated the whole answer and we asked
    /// for it correctly; the path between lost it. Docking a peer's reputation
    /// for that is the wrong-culprit mistake this codebase has made twice.
    ///
    /// Starts optimistic at 1.0 and needs no minimum sample count: with
    /// `ALPHA` at 0.3 a single loss moves it to 0.7, a 1.4x penalty, which is a
    /// nudge rather than a verdict, and a genuinely lossy path converges down
    /// fast.
    delivery_intact_ratio: f32,
    delivery_samples: u32,
    /// Separate from `updated_at` on purpose. A truncated stream records a
    /// delivery sample but deliberately records NO speed sample, so sharing one
    /// timestamp would let losses keep a stale speed figure alive for as long
    /// as they kept arriving.
    delivery_updated_at: Instant,
}

impl Default for PeerSpeed {
    fn default() -> Self {
        Self {
            models: HashMap::new(),
            gossip_seed: None,
            updated_at: Instant::now(),
            delivery_intact_ratio: 1.0,
            delivery_samples: 0,
            delivery_updated_at: Instant::now(),
        }
    }
}

impl PeerSpeed {
    /// `model`'s figures for this peer, or `None` when it has never run that
    /// model for us — the caller then prices it as an unmeasured peer.
    pub fn model(&self, model: &ModelId) -> Option<&ModelSpeed> {
        self.models.get(model)
    }

    /// `model`'s figures for this peer, made on its first sample. `layer_work`
    /// is asked only then.
    pub fn model_mut(
        &mut self,
        model: &ModelId,
        layer_work: impl FnOnce() -> f32,
    ) -> &mut ModelSpeed {
        let seed = self.gossip_seed;
        self.models
            .entry(model.clone())
            .or_insert_with(|| ModelSpeed::new(layer_work(), seed))
    }

    /// The model this peer was measured on most recently — for DISPLAY, which
    /// has no model to ask about. Never for pricing (see [`ModelSpeed`]).
    pub fn latest(&self) -> Option<&ModelSpeed> {
        self.models.values().max_by_key(|m| m.updated_at)
    }

    /// What we gossip about this peer: the freshest ranking figure, per layer
    /// of the model it came from, and that model's weight in reference layers
    /// (`LatencyObservation::layer_work`). The figure stays per layer of its
    /// own model because that is how an older node reads it (#250).
    pub fn ranking_for_gossip(&self) -> Option<(f32, f32)> {
        self.models
            .values()
            .filter_map(|m| {
                m.ranking_ms_per_layer()
                    .map(|ms| (m.updated_at, ms, m.layer_work))
            })
            .max_by_key(|(at, _, _)| *at)
            .map(|(_, ms, work)| (ms, work))
    }

    /// Fold in a figure another node gossiped about this peer, per reference
    /// layer, weighted by how much we trust the reporter. It refines each
    /// model's decode figure on that model's scale and seeds the models
    /// measured later; [`ModelSpeed::merge_ranking_sample`] carries the trust
    /// rules, unchanged.
    pub fn merge_ranking_sample(
        &mut self,
        sample_ms_per_reference_layer: f32,
        weight: f32,
        seed_threshold: f32,
    ) {
        let sample = sample_ms_per_reference_layer;
        if !sample.is_finite() || sample <= 0.0 || weight <= 0.0 {
            return;
        }
        let effective_alpha = ALPHA * weight.clamp(0.0, 1.0);
        match self.gossip_seed {
            Some(prev) => {
                self.gossip_seed = Some(effective_alpha * sample + (1.0 - effective_alpha) * prev);
                self.updated_at = Instant::now();
            }
            None if weight >= seed_threshold => {
                self.gossip_seed = Some(sample);
                self.updated_at = Instant::now();
            }
            None => {}
        }
        for speed in self.models.values_mut() {
            let on_its_scale = sample * speed.layer_work;
            speed.merge_ranking_sample(on_its_scale, weight, seed_threshold);
        }
    }

    /// Drop the models this peer has not run for us within `ttl`.
    pub fn forget_models_idle_for(&mut self, now: Instant, ttl: Duration) {
        self.models
            .retain(|_, m| now.saturating_duration_since(m.last_touched()) <= ttl);
    }

    /// The newest speed sample or gossip merge, on any model.
    pub fn updated_at(&self) -> Instant {
        self.models
            .values()
            .map(ModelSpeed::last_touched)
            .fold(self.updated_at, std::cmp::max)
    }

    /// Has this peer gone quiet for longer than `ttl`? Stale entries are
    /// evicted rather than decayed: a peer we have not routed to in an hour
    /// tells us nothing useful, and keeping the old figure is what let slow
    /// nodes stay permanently de-ranked ("the routing ratchet") while departed
    /// peers accumulated in the map.
    pub fn is_stale(&self, now: Instant, ttl: std::time::Duration) -> bool {
        now.duration_since(self.updated_at()) > ttl
    }

    /// Record whether one completed reply from this peer arrived intact.
    ///
    /// Binary rather than the fraction delivered, because a truncated answer is
    /// a failed answer whether it lost two tokens or fifty-seven — the caller
    /// cannot use either.
    pub fn observe_delivery(&mut self, intact: bool) {
        let sample = if intact { 1.0 } else { 0.0 };
        self.delivery_intact_ratio = ALPHA * sample + (1.0 - ALPHA) * self.delivery_intact_ratio;
        self.delivery_samples = self.delivery_samples.saturating_add(1);
        self.delivery_updated_at = Instant::now();
    }

    /// Fraction of recent replies from this peer that arrived intact, or `None`
    /// when we have not delivered from it recently enough to say.
    ///
    /// Expires on the same clock as the speed figures, for the same reason: a
    /// link that was lossy an hour ago may be fine now, and a figure that never
    /// decays is a ratchet. Falling back to "unknown" prices the peer exactly
    /// like one we have never used, which cannot be worse than never having
    /// tried it.
    pub fn intact_delivery_ratio(&self) -> Option<f32> {
        if self.delivery_samples == 0 || self.delivery_updated_at.elapsed() >= RANKING_STALE_AFTER {
            return None;
        }
        Some(self.delivery_intact_ratio)
    }

    pub fn delivery_samples(&self) -> u32 {
        self.delivery_samples
    }

    /// How much more work it takes, in expectation, to get one intact answer
    /// out of this peer.
    ///
    /// This is not a tuning knob: if a fraction `p` of replies arrive intact,
    /// getting one intact reply costs `1/p` attempts in expectation. A perfect
    /// path multiplies by 1 and changes nothing; a path delivering 5% of
    /// replies multiplies by 20. Clamped by [`MIN_INTACT_DELIVERY_RATIO`] so a
    /// bad run cannot price a peer out beyond recovery.
    pub fn expected_attempts_multiplier(&self) -> f32 {
        match self.intact_delivery_ratio() {
            None => 1.0,
            Some(p) => 1.0 / p.clamp(MIN_INTACT_DELIVERY_RATIO, 1.0),
        }
    }
}

/// Activation size of a single-token decode step at a typical hidden width
/// (4096 × 4 bytes). Used only to put a prefill-only coefficient on the same
/// scale as a decode one for ranking.
pub(crate) const NOMINAL_DECODE_ACTIVATION_BYTES: usize = 4096 * 4;

/// What ranks a peer on a model: its figure per layer, and what that figure
/// was timed on ([`ModelSpeed::ranking`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ranking {
    pub ms_per_layer: f32,
    pub timed_on: TimedOn,
}

/// What a ranking figure was timed on — which says whether this node's round
/// trip to the peer is inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimedOn {
    /// Decode steps this node timed end to end: each crossed the round trip
    /// once, so the figure carries it — spread over `layers`, the steps' mean
    /// width (0 = unknown). A price that must not pay that trip per layer — a
    /// whole-model hand-off, which crosses it once a reply — takes it back out
    /// over that width (`NodeCandidate::decode_figure_off_our_link`).
    DecodeSteps { samples: u32, layers: u32 },
    /// Warm prompt passes, scaled to one position: the round trip was crossed
    /// once for EVERY position, so the figure carries almost none of it. A
    /// peer that only ever runs chained (it hands the next computer every
    /// forward) has only this — `forward_verify_through_segments` times no
    /// chained check (gotcha #1073).
    PromptPasses,
    /// The peer's own reports of how long it held each decode step of a chain
    /// this node drove (#427, `ModelSpeed::note_held_steps`): its per-visit
    /// work, none of the link. Its word, so the scheduler floors it at the
    /// peer's stated speed (`NodeCandidate::floor_a_peers_own_word`).
    HeldSteps { reports: u32 },
}

impl TimedOn {
    /// Whether a figure timed this way already holds this node's round trip
    /// to the peer, so a price must not charge it again.
    pub fn carries_the_round_trip(self) -> bool {
        matches!(self, TimedOn::DecodeSteps { .. })
    }

    /// Whether the figure is the peer's own word rather than this node's
    /// timing — never priced faster than the peer's stated speed.
    pub fn is_the_peers_own_word(self) -> bool {
        matches!(self, TimedOn::HeldSteps { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers here are the ones measured live on 2026-08-01 — the case
    /// that motivated splitting the EMA.
    #[test]
    fn prefill_and_decode_do_not_contaminate_each_other() {
        let mut s = ModelSpeed::default();
        // 8-layer segment, 213268 bytes of activations, 10199 ms.
        s.observe(WorkKind::Prefill, 10_199, 8, 213_268, None, true);
        // Same peer, same segment, single-token decode: 150 ms.
        s.observe(WorkKind::Decode, 150, 8, 16_384, None, true);

        let p = s.predict_ms(WorkKind::Prefill, 8, 213_268).unwrap();
        let d = s.predict_ms(WorkKind::Decode, 8, 16_384).unwrap();
        assert!(
            (p - 10_199.0).abs() < 1.0,
            "prefill prediction should reproduce its own sample, got {p}"
        );
        assert!(
            (d - 150.0).abs() < 1.0,
            "decode prediction should reproduce its own sample, got {d}"
        );
        // The blended figure this replaced was 239 ms/layer, which is ~1900ms
        // for this segment — 5x short of the real prefill.
        assert!(p > 5.0 * d, "prefill and decode must stay distinguishable");
    }

    /// Normalising by activation bytes means a longer prompt scales the
    /// prediction, which is the whole point — a flat per-layer budget is what
    /// cut off a legitimately slow prefill.
    #[test]
    fn prediction_scales_with_prompt_size_and_layers() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 1_000, 4, 100_000, None, true);

        let base = s.predict_ms(WorkKind::Prefill, 4, 100_000).unwrap();
        let double_tokens = s.predict_ms(WorkKind::Prefill, 4, 200_000).unwrap();
        let double_layers = s.predict_ms(WorkKind::Prefill, 8, 100_000).unwrap();

        assert!((base - 1_000.0).abs() < 1.0);
        assert!((double_tokens - 2_000.0).abs() < 1.0);
        assert!((double_layers - 2_000.0).abs() < 1.0);
    }

    #[test]
    fn unseen_work_kinds_predict_nothing_rather_than_guessing() {
        let mut s = ModelSpeed::default();
        assert_eq!(s.predict_ms(WorkKind::Prefill, 4, 1000), None);
        assert_eq!(s.predict_ms(WorkKind::Decode, 4, 1000), None);

        s.observe(WorkKind::Decode, 100, 4, 16_384, None, true);
        assert!(s.predict_ms(WorkKind::Decode, 4, 16_384).is_some());
        assert_eq!(
            s.predict_ms(WorkKind::Prefill, 4, 1000),
            None,
            "a decode sample must not be used to predict prefill"
        );
    }

    #[test]
    fn unnormalisable_samples_are_ignored() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 500, 0, 1000, None, true); // zero layers
        s.observe(WorkKind::Prefill, 500, 4, 0, None, true); // zero bytes
        assert_eq!(s.prefill_samples(), 0);
        assert_eq!(s.predict_ms(WorkKind::Prefill, 4, 1000), None);

        s.observe(WorkKind::Decode, 500, 0, 1000, None, true);
        assert_eq!(s.decode_samples(), 0);
    }

    #[test]
    fn the_ema_follows_a_peer_that_changes_speed() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Decode, 100, 1, 0, None, true);
        let first = s.predict_ms(WorkKind::Decode, 1, 0).unwrap();
        assert!((first - 100.0).abs() < 0.01, "first sample seeds directly");

        for _ in 0..20 {
            s.observe(WorkKind::Decode, 400, 1, 0, None, true);
        }
        let settled = s.predict_ms(WorkKind::Decode, 1, 0).unwrap();
        assert!(
            settled > 380.0,
            "EMA should converge toward the new speed, got {settled}"
        );
    }

    #[test]
    fn ranking_prefers_decode_but_falls_back_to_prefill() {
        let mut only_prefill = ModelSpeed::default();
        only_prefill.observe(WorkKind::Prefill, 10_199, 8, 213_268, None, true);
        assert!(
            only_prefill.ranking_ms_per_layer().is_some(),
            "a prefill-only peer must still be rankable"
        );

        let mut both = ModelSpeed::default();
        both.observe(WorkKind::Prefill, 10_199, 8, 213_268, None, true);
        both.observe(WorkKind::Decode, 150, 8, 16_384, None, true);
        assert!((both.ranking_ms_per_layer().unwrap() - 18.75).abs() < 0.1);
    }

    /// The figure says what it was timed on, from the same reading: a peer
    /// timed only on prompt passes (one only ever run chained, gotcha #1073)
    /// is `PromptPasses`, which a price must charge the round trip; one decode
    /// step makes it `DecodeSteps`, which already carries it.
    #[test]
    fn the_ranking_figure_says_what_it_was_timed_on() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 10_199, 8, 213_268, None, true);
        let r = s.ranking().unwrap();
        assert_eq!(r.timed_on, TimedOn::PromptPasses);
        assert!(!r.timed_on.carries_the_round_trip());
        assert_eq!(Some(r.ms_per_layer), s.ranking_ms_per_layer());

        s.observe(WorkKind::Decode, 150, 8, 16_384, None, true);
        let r = s.ranking().unwrap();
        assert_eq!(
            r.timed_on,
            TimedOn::DecodeSteps {
                samples: 1,
                layers: 8
            }
        );
        assert!(r.timed_on.carries_the_round_trip());
        assert_eq!(Some(r.ms_per_layer), s.ranking_ms_per_layer());
    }

    /// A chain hop's own report (#427) prices the peer only where this node
    /// timed no decode step of it, never under what this node timed of its
    /// prompt passes — and never reaches the figure that is gossiped or sorts
    /// holders (`ranking_ms_per_layer`).
    #[test]
    fn a_hops_own_report_prices_it_but_is_never_passed_on() {
        let now = Instant::now();
        let mut s = ModelSpeed::default();
        s.note_held_steps(5.0, now);
        assert_eq!(
            s.ranking(),
            Some(Ranking {
                ms_per_layer: 5.0,
                timed_on: TimedOn::HeldSteps { reports: 1 },
            })
        );
        assert!(!s.ranking().unwrap().timed_on.carries_the_round_trip());
        assert_eq!(
            s.ranking_ms_per_layer(),
            None,
            "a peer's word is not ours to gossip"
        );

        // A prompt-pass figure of 8 ms a layer (8 ms over one layer of the
        // nominal width): the hop's 5 may not undercut it.
        s.observe(
            WorkKind::Prefill,
            8,
            1,
            NOMINAL_DECODE_ACTIVATION_BYTES,
            None,
            true,
        );
        let r = s.ranking().unwrap();
        assert_eq!(r.timed_on, TimedOn::HeldSteps { reports: 1 });
        assert!((r.ms_per_layer - 8.0).abs() < 1e-3, "{}", r.ms_per_layer);
        assert!((s.ranking_ms_per_layer().unwrap() - 8.0).abs() < 1e-3);
        s.note_held_steps(20.0, now);
        let r = s.ranking().unwrap();
        assert_eq!(r.timed_on, TimedOn::HeldSteps { reports: 2 });
        assert!((r.ms_per_layer - (0.3 * 20.0 + 0.7 * 5.0)).abs() < 1e-3);

        // A decode step this node timed outranks every report.
        s.observe(WorkKind::Decode, 30, 10, 16_384, None, true);
        assert_eq!(
            s.ranking().unwrap().timed_on,
            TimedOn::DecodeSteps {
                samples: 1,
                layers: 10
            }
        );
        assert_eq!(s.ranking_ms_per_layer(), Some(3.0));

        // Nonsense is no report.
        let mut t = ModelSpeed::default();
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            t.note_held_steps(bad, now);
        }
        assert_eq!(t.ranking(), None);
    }

    /// Gossip must not be able to shorten a timeout we size from our own
    /// measurements — it can rank a peer, never claim how fast it prefills.
    #[test]
    fn gossip_cannot_seed_the_prefill_coefficient() {
        let mut s = ModelSpeed::default();
        s.merge_ranking_sample(500.0, 1.0, 0.3);
        assert!(
            s.predict_ms(WorkKind::Prefill, 8, 213_268).is_none(),
            "a gossiped figure must never size a prefill timeout"
        );
        // Asserted on the seeded field rather than through
        // `ranking_ms_per_layer`, which deliberately no longer surfaces a figure
        // this node did not measure — see
        // `ranking_trusts_only_what_it_measured`. The seeding behaviour under
        // test here is unchanged.
        assert!(s.decode_ms_per_layer.is_some());
    }

    #[test]
    fn gossip_only_seeds_an_unseen_peer_when_trusted_enough() {
        let mut low = ModelSpeed::default();
        low.merge_ranking_sample(500.0, 0.29, 0.3);
        assert_eq!(low.decode_ms_per_layer, None);

        let mut high = ModelSpeed::default();
        high.merge_ranking_sample(500.0, 0.3, 0.3);
        assert_eq!(high.decode_ms_per_layer, Some(500.0));
    }

    /// A direct observation must dominate hearsay about the same peer.
    #[test]
    fn gossip_refines_but_does_not_overwrite_a_measurement() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Decode, 100, 1, 0, None, true);
        s.merge_ranking_sample(10_000.0, 1.0, 0.3);
        let after = s.ranking_ms_per_layer().unwrap();
        assert!(
            after < 3_100.0,
            "one gossiped outlier should not swamp a measurement, got {after}"
        );
        assert!(after > 100.0, "but it should still move the estimate");
    }

    #[test]
    fn staleness_is_measured_from_the_last_observation() {
        let s = PeerSpeed::default();
        let now = Instant::now();
        assert!(!s.is_stale(now, std::time::Duration::from_secs(60)));
        assert!(s.is_stale(
            now + std::time::Duration::from_secs(120),
            std::time::Duration::from_secs(60)
        ));
    }
}

#[cfg(test)]
mod ranking_staleness_tests {
    use super::*;

    fn measured_slow() -> ModelSpeed {
        let mut s = ModelSpeed::default();
        // One slow decode sample, as a cold model load would produce.
        s.observe(WorkKind::Decode, 2_200, 22, 4096, None, true);
        s
    }

    /// A fresh measurement must still rank — expiry must not simply disable
    /// observed latency, which is the whole point of measuring peers.
    #[test]
    fn a_fresh_observation_still_ranks() {
        let s = measured_slow();
        assert!(
            s.ranking_ms_per_layer().is_some(),
            "a just-taken measurement must be used"
        );
    }

    /// **The ratchet.** The EMA is only updated when we route to a peer, and it
    /// has no decay — so one slow sample (a cold load, a load spike) used to
    /// price that peer badly forever, which stopped it being routed to, which
    /// stopped it ever being re-measured. Expiring the observation returns it
    /// to the neutral capability-based price a never-measured peer gets.
    #[test]
    fn a_stale_observation_stops_ranking_so_the_peer_is_repriced() {
        let mut s = measured_slow();
        s.updated_at = Instant::now()
            .checked_sub(RANKING_STALE_AFTER + Duration::from_secs(1))
            .expect("up for longer than the staleness window");
        assert!(
            s.ranking_ms_per_layer().is_none(),
            "a stale measurement must stop pricing the peer — otherwise one bad \
             sample is permanent and the peer can never earn its way back"
        );
    }

    /// Re-measuring must lift the expiry, or a peer that came back would still
    /// be treated as unknown despite fresh evidence.
    #[test]
    fn re_measuring_restores_ranking() {
        let mut s = measured_slow();
        s.updated_at = Instant::now()
            .checked_sub(RANKING_STALE_AFTER + Duration::from_secs(1))
            .expect("up for longer than the staleness window");
        assert!(s.ranking_ms_per_layer().is_none());
        s.observe(WorkKind::Decode, 30, 22, 4096, None, true);
        assert!(
            s.ranking_ms_per_layer().is_some(),
            "a fresh sample must make the peer measurable again"
        );
    }
}

#[cfg(test)]
mod ranking_trusts_only_what_it_measured {
    use super::*;

    /// A figure that arrived by gossip must not rank a peer.
    ///
    /// The live case, 2026-08-19: a probe node that had never sent an RTX 4050
    /// a single segment already held 1063 ms/layer for it, inherited through
    /// `NodeCapability.observed_latencies`. Because `vertex_cost` prefers any
    /// observation over the peer's advertised speed, that number outranked a
    /// self-reported 20.45 tok/s and the work went to an 0.82 tok/s processor
    /// instead — 0.23 tok/s end to end, against 36 for the same box locally.
    #[test]
    fn a_gossiped_figure_does_not_rank_a_peer_we_have_never_used() {
        let mut s = ModelSpeed::default();
        s.merge_ranking_sample(1063.0, 1.0, 0.0);
        assert_eq!(
            s.ranking_ms_per_layer(),
            None,
            "a stranger's measurement describes THEIR path to that peer, not ours"
        );
        // It is still recorded, so anything that wants the hint can have it.
        assert_eq!(s.decode_ms_per_layer, Some(1063.0));
    }

    /// ...but once we have measured the peer ourselves, ranking uses it, and
    /// gossip may refine it.
    #[test]
    fn our_own_measurement_ranks_and_gossip_may_then_refine_it() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Decode, 160, 16, 16_384, None, true);
        let mine = s.ranking_ms_per_layer().expect("our own sample must rank");
        assert!(
            (mine - 10.0).abs() < 0.01,
            "160ms / 16 layers = 10ms, got {mine}"
        );
        s.merge_ranking_sample(1063.0, 1.0, 0.0);
        let blended = s.ranking_ms_per_layer().expect("still ranks");
        assert!(blended > mine, "gossip should move it");
        assert!(blended < 1063.0, "but must not replace it wholesale");
    }

    /// The first segment to a peer pays to LOAD the model. Ranking on that is
    /// how a fast machine is classified as slow and then never gets another
    /// chance — the sample that ranks it is the one it can never repeat.
    #[test]
    fn a_cold_segment_does_not_set_the_ranking_figure() {
        let mut cold = ModelSpeed::default();
        cold.observe(WorkKind::Decode, 17_000, 16, 16_384, None, false);
        assert_eq!(
            cold.ranking_ms_per_layer(),
            None,
            "a load time must not become this peer's compute speed"
        );

        // The same segment once the model is resident is a real measurement.
        let mut warm = ModelSpeed::default();
        warm.observe(WorkKind::Decode, 160, 16, 16_384, None, true);
        assert!(warm.ranking_ms_per_layer().is_some());
    }

    /// Being pessimistic about how long to WAIT is safe, so a cold sample still
    /// feeds the prefill coefficient that sizes timeouts.
    #[test]
    fn a_cold_segment_still_sizes_the_timeout() {
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 10_000, 8, 200_000, None, false);
        assert!(
            s.predict_ms(WorkKind::Prefill, 8, 200_000).is_some(),
            "timeout sizing must keep the cold sample — waiting too long is safe, \
             waiting too little is not"
        );
    }

    /// **...but a cold prefill sample must not RANK.** The live node's own
    /// numbers (2026-09-27): one layer of an 8B, 204,564 bytes, 2448 ms of which
    /// most was spawning the worker and loading the model. Ranking fell back to
    /// the prefill coefficient and priced an RTX 3070 at 196 ms a layer.
    #[test]
    fn a_cold_prefill_sample_times_a_load_and_does_not_rank() {
        let mut cold = ModelSpeed::default();
        cold.observe(WorkKind::Prefill, 2448, 1, 204_564, None, false);
        assert!(
            cold.predict_ms(WorkKind::Prefill, 1, 204_564).is_some(),
            "it still sizes the wait"
        );
        assert_eq!(
            cold.ranking_ms_per_layer(),
            None,
            "a load time must not price the node — with no warm figure the caller \
             uses the advertised speed, as for a node never measured"
        );

        // The control: the same segment once the model is resident ranks.
        let mut warm = ModelSpeed::default();
        warm.observe(WorkKind::Prefill, 2448, 1, 204_564, None, true);
        let ranked = warm
            .ranking_ms_per_layer()
            .expect("a warm prefill sample ranks");
        assert!(
            (ranked - 196.066).abs() < 0.01,
            "the fallback's arithmetic: {ranked}"
        );

        // And a cold sample after a warm one does not move the ranking figure.
        warm.observe(WorkKind::Prefill, 60_000, 1, 204_564, None, false);
        assert!((warm.ranking_ms_per_layer().unwrap() - 196.066).abs() < 0.01);
    }

    /// **A prompt is priced from warm forwards that carried enough to measure a
    /// rate** (report #037: a route priced `prompt:63277600`, 17.6 h, took
    /// 145 s). A cold forward timed a load; a forward of a few tokens timed the
    /// visit — ~700 ms over 40 KB is a rate a 3,700-token prompt multiplies by
    /// ninety. Neither sets the price; a small one may only lower it.
    #[test]
    fn a_prompt_is_priced_from_warm_forwards_large_enough_to_measure_a_rate() {
        let (hi_tokens, long_tokens) = (10, 3_729);
        let hi = 10 * 4_096;
        let long = 3_729 * 4_096;
        assert!(hi < PROMPT_RATE_MIN_BYTES && long >= PROMPT_RATE_MIN_BYTES);

        let read = |positions: u32, bytes: usize| here(PromptRead { positions, bytes });
        let mut s = ModelSpeed::default();
        s.observe(
            WorkKind::Prefill,
            60_000,
            2,
            long,
            read(long_tokens, long),
            false,
        );
        s.observe(WorkKind::Prefill, 700, 2, hi, read(hi_tokens, hi), true);
        assert_eq!(
            s.prompt_rate().map(|r| r.held(0.05)),
            Some(0.05),
            "a load and a visit set no price: the prior stands, as for a node never measured"
        );
        assert!(
            s.prefill_ms_per_layer_byte().is_some(),
            "the timeout keeps both"
        );

        // A prompt forward whose positions were not read prices nothing.
        let before = s.prompt_rate();
        s.observe(WorkKind::Prefill, 1_124, 2, long, None, true);
        assert_eq!(s.prompt_rate(), before);

        // A warm prompt of its own size measures the rate, per layer and token.
        s.observe(
            WorkKind::Prefill,
            1_124,
            2,
            long,
            read(long_tokens, long),
            true,
        );
        let rate = s.prompt_rate().expect("measured");
        let work = 2.0 * long_tokens as f32;
        assert!((rate.most - 1_124.0 / work).abs() < 1e-6);
        assert!((rate.least - (1_124.0 - VISIT_COSTS_AT_MOST_MS) / work).abs() < 1e-6);
        // A short one after it is the visit again: it does not raise the price…
        s.observe(WorkKind::Prefill, 700, 2, hi, read(hi_tokens, hi), true);
        assert_eq!(s.prompt_rate(), Some(rate));
        // …but one that ran faster still per token may lower it.
        s.observe(WorkKind::Prefill, 1, 2, hi, read(hi_tokens, hi), true);
        assert!(s.prompt_rate().unwrap().most < rate.most);
    }

    /// **A prompt is priced per TOKEN, whatever the width or encoding of the
    /// hidden states it timed** (2026-11-12). This node's own Llama-3.3-70B
    /// segment carried 48 prompt tokens as 417,812 bytes (Q8_0 at width
    /// 8,192, 8,704 a token); priced per byte at a nominal 16,384 a token,
    /// that prompt cost 1.88× its time, a width of 4,096 3.8×. The price of
    /// the prompt it timed is the time it took.
    #[test]
    fn a_prompt_is_priced_at_the_time_it_took_whatever_its_width() {
        let tokens: u32 = 48;
        let read = |positions: u32, bytes: usize| here(PromptRead { positions, bytes });
        for (width, bytes_a_value) in [
            (8_192usize, 34.0 / 32.0),
            (4_096, 34.0 / 32.0),
            (5_120, 4.0),
        ] {
            let bytes = 20 + (tokens as f64 * width as f64 * bytes_a_value) as usize;
            let bytes = bytes.max(PROMPT_RATE_MIN_BYTES);
            let mut s = ModelSpeed::default();
            s.observe(
                WorkKind::Prefill,
                2_400,
                4,
                bytes,
                read(tokens, bytes),
                true,
            );
            let rate = s.prompt_rate().expect("measured");
            let work = 4.0 * tokens as f32;
            let priced = (rate.least * work, rate.most * work);
            assert!(
                (priced.1 - 2_400.0).abs() < 1e-2
                    && (priced.0 - 2_400.0 + VISIT_COSTS_AT_MOST_MS).abs() < 1e-2,
                "width {width}: the prompt it timed priced {priced:?} ms against 2,400"
            );
        }
    }

    /// **The end of the model is priced from the prompt it READ** (rig,
    /// 2026-11-12): a last segment answers with a token — no bytes — and judged
    /// by its answer the far computer of a two-machine TinyLlama split was
    /// never priced (no measured rate after three warm
    /// asks, a 909,588-byte prompt read in 7.6 s each time). And a forward is
    /// big enough to measure a rate by what it READ, never by what it sent on.
    #[test]
    fn the_end_of_the_model_is_priced_from_the_prompt_it_read() {
        let mut s = ModelSpeed::default();
        let read_it = here(PromptRead {
            positions: 423,
            bytes: 920_468,
        });
        s.observe(WorkKind::Prefill, 7_592, 10, 0, read_it, true);
        let rate = s.prompt_rate().expect("priced from what it read");
        assert!((rate.most - 7_592.0 / (10.0 * 423.0)).abs() < 1e-4);
        assert!(rate.least > 0.9 * rate.most, "a slow computer's own time");
        assert_eq!(
            s.prefill_ms_per_layer_byte(),
            None,
            "an answer of no bytes still feeds no per-byte figure"
        );

        // Ten tokens read is the visit, however much the segment handed on.
        let mut t = ModelSpeed::default();
        let ten = here(PromptRead {
            positions: 10,
            bytes: 21_780,
        });
        t.observe(WorkKind::Prefill, 700, 10, 1_000_000, ten, true);
        assert_eq!(t.prompt_rate().map(|r| r.least), Some(0.0));
    }

    /// A prompt timed at 0 ms — under the clock's millisecond, or a piece
    /// answered no later than the one before it — is not a measurement: it
    /// neither seeds the price at nothing nor drags a measured one down.
    #[test]
    fn a_prompt_timed_at_nothing_prices_nothing() {
        let read = here(PromptRead {
            positions: 512,
            bytes: 1_114_112,
        });
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 0, 12, 1_114_112, read, true);
        assert_eq!(s.prompt_rate(), None, "never seeded at 0");
        s.observe(WorkKind::Prefill, 6_144, 12, 1_114_112, read, true);
        let measured = s.prompt_rate().expect("a real sample");
        s.observe(WorkKind::Prefill, 0, 12, 1_114_112, read, true);
        assert_eq!(s.prompt_rate(), Some(measured), "not dragged down");
    }

    /// A prompt this computer's own card or processor read: no link in it.
    fn here(read: PromptRead) -> Option<PromptTimed> {
        Some(PromptTimed {
            read,
            round_trip_ms: 0.0,
        })
    }

    /// **A card's wake-up is not charged again for every token of a long
    /// prompt** (#699). This laptop's card over the session `n1223v1fix`: the
    /// same ~60 tokens over 17-21 layers in ~45 ms right after the warm-up,
    /// then 230-400 ms, 12-19 s apart. As one average that made a 2,000-token
    /// prompt over 20 layers ten seconds; it takes one.
    #[test]
    fn a_cards_wake_up_is_not_charged_for_every_token() {
        let prompt = PromptRead {
            positions: 60,
            bytes: 60 * 5_120 * 4,
        };
        assert!(prompt.bytes >= PROMPT_RATE_MIN_BYTES);
        // What the card's stated speed says of this model's layers.
        let prior = 0.018;
        let mut s = ModelSpeed::default();
        for (ms, layers) in [(230, 17), (45, 21), (400, 21), (310, 17), (290, 21)] {
            s.observe(WorkKind::Prefill, ms, layers, 0, here(prompt), true);
            let charged = s.prompt_rate().expect("timed").held(prior) * 20.0 * 2_000.0;
            assert!(
                charged < 1_500.0,
                "{ms} ms over {layers} layers: a long prompt is charged {charged} ms"
            );
        }
    }

    /// The same short prompt on a computer that is SLOW is a measurement: 60
    /// tokens over 8 layers in 12 s is no wake-up, and a long prompt there is
    /// charged what it will take, whatever its stated speed promised. A round
    /// trip is no reading either: taken off a peer's time, never added to it.
    #[test]
    fn a_slow_computers_short_prompt_still_prices_a_long_one() {
        let prompt = PromptRead {
            positions: 60,
            bytes: 60 * 5_120 * 4,
        };
        let mut s = ModelSpeed::default();
        s.observe(WorkKind::Prefill, 12_000, 8, 0, here(prompt), true);
        let rate = s.prompt_rate().expect("timed").held(0.018);
        assert!(
            (23.0..=25.0).contains(&rate),
            "ms a layer and token: {rate}"
        );

        let far = Some(PromptTimed {
            read: prompt,
            round_trip_ms: 1_000.0,
        });
        let mut far_card = ModelSpeed::default();
        far_card.observe(WorkKind::Prefill, 1_200, 8, 0, far, true);
        assert_eq!(far_card.prompt_rate().map(|r| r.held(0.018)), Some(0.018));
    }

    /// A computer that has CHANGED is followed, both ways: samples that share
    /// no rate with the range move it, a few of them all the way.
    #[test]
    fn a_rate_follows_a_computer_that_changed() {
        let prompt = PromptRead {
            positions: 4_000,
            bytes: 4_000 * 5_120,
        };
        let mut s = ModelSpeed::default();
        let mut read = |ms: u64| {
            s.observe(WorkKind::Prefill, ms, 20, 0, here(prompt), true);
            s.prompt_rate().expect("timed").held(0.0) * 80_000.0
        };
        assert!((1_249.0..=2_001.0).contains(&read(2_000)));
        assert!(read(8_000) < 4_000.0, "one busy pass is not the new speed");
        let busy = (0..12).map(|_| read(8_000)).last().unwrap();
        assert!((7_000.0..=8_000.0).contains(&busy), "{busy}");
        let back = (0..16).map(|_| read(2_000)).last().unwrap();
        assert!((1_249.0..=2_100.0).contains(&back), "{back}");
    }

    /// A whole hand-off's prompt floor (#430): a wait that came back binds only
    /// once a second agrees, at the lesser; a wait that ran out binds alone;
    /// then samples are averaged, a 0 or a NaN no sample, believed for
    /// [`WHOLE_PROMPT_FLOOR_FOR`] after the last — and while believed it keeps
    /// its model's entry, whose other figures may have aged out: nothing
    /// re-measures a peer the floor steers requests from.
    #[test]
    fn a_whole_prompt_floor_lasts_an_hour_and_keeps_its_entry() {
        let t0 = Instant::now();
        let mut m = ModelSpeed::default();
        m.note_whole_prompt_read(2.0, false, t0);
        assert_eq!(
            m.whole_prompt_floor_at(t0),
            None,
            "one wait may be a reload"
        );
        m.note_whole_prompt_read(3.0, false, t0);
        assert_eq!(
            m.whole_prompt_floor_at(t0),
            Some(2.0),
            "two agree on the lesser"
        );
        m.note_whole_prompt_read(1.0, false, t0);
        let averaged = m.whole_prompt_floor_at(t0).expect("set");
        assert!((averaged - (ALPHA * 1.0 + (1.0 - ALPHA) * 2.0)).abs() < 1e-6);
        m.note_whole_prompt_read(0.0, true, t0);
        m.note_whole_prompt_read(f32::NAN, true, t0);
        assert_eq!(m.whole_prompt_floor_at(t0), Some(averaged));
        assert_eq!(m.whole_prompt_floor_at(t0 + WHOLE_PROMPT_FLOOR_FOR), None);
        let mut ran_out = ModelSpeed::default();
        ran_out.note_whole_prompt_read(2.28, true, t0);
        assert_eq!(
            ran_out.whole_prompt_floor_at(t0),
            Some(2.28),
            "the failure binds alone"
        );

        let model = ModelId("floor".into());
        let mut peer = PeerSpeed::default();
        let fed_at = t0 + Duration::from_secs(50 * 60);
        peer.model_mut(&model, || 1.0)
            .note_whole_prompt_read(2.0, true, fed_at);
        let later = t0 + Duration::from_secs(70 * 60);
        peer.forget_models_idle_for(later, Duration::from_secs(3_600));
        assert!(
            peer.model(&model).is_some(),
            "a floor fed 20 min ago keeps an entry last sampled 70 min ago"
        );
        assert!(!peer.is_stale(later, Duration::from_secs(3_600)));
    }

    /// The reliability figure must start optimistic, fall with losses, and
    /// recover — and it must never turn a peer into a permanent outcast.
    #[test]
    fn delivery_reliability_falls_with_losses_and_recovers() {
        let mut s = PeerSpeed::default();

        // Never used: unmeasured, and priced exactly like any other unknown.
        assert_eq!(s.intact_delivery_ratio(), None);
        assert_eq!(s.expected_attempts_multiplier(), 1.0);

        // A clean reply keeps it at 1.0 — no penalty for working correctly.
        s.observe_delivery(true);
        assert_eq!(s.expected_attempts_multiplier(), 1.0);

        // One loss is a nudge, not a verdict.
        s.observe_delivery(false);
        let after_one = s.expected_attempts_multiplier();
        assert!(
            after_one > 1.0 && after_one < 2.0,
            "one loss should nudge, got {after_one}"
        );

        // A persistently lossy path converges to a decisive penalty, and the
        // clamp stops it running away to infinity.
        for _ in 0..50 {
            s.observe_delivery(false);
        }
        let settled = s.expected_attempts_multiplier();
        assert_eq!(
            settled,
            1.0 / MIN_INTACT_DELIVERY_RATIO,
            "a path that loses everything must be clamped, not infinite"
        );

        // ...and it can climb back out once the path recovers.
        for _ in 0..50 {
            s.observe_delivery(true);
        }
        let recovered = s.expected_attempts_multiplier();
        assert!(
            recovered < 1.05,
            "a recovered path must stop being penalised, got {recovered}"
        );
    }

    /// Losing replies must not silently keep a stale SPEED figure alive. A
    /// truncated stream records a delivery sample and deliberately records no
    /// speed sample, so the two timestamps have to be separate.
    #[test]
    fn a_delivery_sample_does_not_refresh_the_speed_clock() {
        let mut s = PeerSpeed::default();
        s.model_mut(&ModelId("m".into()), || 1.0).observe(
            WorkKind::Decode,
            160,
            16,
            16_384,
            None,
            true,
        );
        let speed_clock = s.updated_at();

        s.observe_delivery(false);

        assert_eq!(
            s.updated_at(),
            speed_clock,
            "a delivery observation must leave the speed clock untouched"
        );
        assert!(s.intact_delivery_ratio().is_some());
    }
}

/// The second term, against the numbers that showed it was missing.
#[cfg(test)]
mod two_term_tests {
    use super::*;

    /// Feed a peer whose real behaviour is `fixed + per_layer × layers`, at
    /// widths a router would actually give it, and check both terms come back.
    fn observe_synthetic(s: &mut ModelSpeed, fixed: u64, per_layer: u64, widths: &[u32]) {
        for &layers in widths {
            s.observe(
                WorkKind::Decode,
                fixed + per_layer * layers as u64,
                layers,
                4096,
                None,
                true,
            );
        }
    }

    /// **The defect, in the shape it was measured in (gotcha #659).**
    ///
    /// A peer whose cost is nearly all fixed — 1000 ms per visit, 5 ms per
    /// layer — is given 2 layers. The proportional model divides its 32-layer
    /// observation by 32 and multiplies back by 2, pricing it at a sixteenth of
    /// what it will actually cost, which is exactly the mistake that put 2 of
    /// 32 layers on the peer that took a chain from 152 ms/token to 3768.
    #[test]
    fn a_small_segment_on_an_expensive_peer_is_not_priced_as_a_small_cost() {
        let mut s = ModelSpeed::default();
        observe_synthetic(&mut s, 1000, 5, &[32, 16, 24, 8, 32, 16]);

        let (fixed, per_layer) = s
            .decode_terms()
            .expect("widths vary, so the fit identifies");
        assert!(
            (fixed - 1000.0).abs() < 60.0,
            "fixed term {fixed} should recover ~1000 ms"
        );
        assert!(
            (per_layer - 5.0).abs() < 3.0,
            "slope {per_layer} should recover ~5 ms/layer"
        );

        let predicted = s.predict_ms(WorkKind::Decode, 2, 4096).unwrap();
        assert!(
            predicted > 900.0,
            "2 layers on this peer costs ~1010 ms, predicted {predicted}"
        );

        // What the proportional model says about the same peer, for contrast:
        // its EMA sits near the mean of segment_ms/layers, and 2 layers priced
        // through it is an order of magnitude cheaper than the truth.
        let proportional = s.ranking_ms_per_layer().unwrap() * 2.0;
        assert!(
            proportional < predicted / 4.0,
            "the proportional price ({proportional}) must be the one that is \
             badly wrong here, or this test is not about the defect"
        );
    }

    /// **The fallback is the whole safety argument.** A peer holding one shard
    /// of one model is always given the same width, so the two terms are not
    /// separable and nothing about its pricing may change.
    #[test]
    fn a_peer_always_given_the_same_width_keeps_the_proportional_price() {
        let mut s = ModelSpeed::default();
        observe_synthetic(&mut s, 1000, 5, &[16, 16, 16, 16, 16, 16]);
        assert!(
            s.decode_terms().is_none(),
            "one width cannot identify two terms; every (fixed, slope) through \
             that point fits it equally"
        );
        // And the prediction is exactly what it always was.
        let expected = s.ranking_ms_per_layer().unwrap() * 16.0;
        let got = s.predict_ms(WorkKind::Decode, 16, 4096).unwrap();
        assert!((got - expected).abs() < 0.01);
    }

    /// Too few samples is the other way the fit must decline. Two points define
    /// a line and cannot disagree with it.
    #[test]
    fn a_fit_needs_more_samples_than_it_has_parameters() {
        let mut s = ModelSpeed::default();
        observe_synthetic(&mut s, 1000, 5, &[32, 8]);
        assert!(s.decode_terms().is_none());
        observe_synthetic(&mut s, 1000, 5, &[24, 16]);
        assert!(
            s.decode_terms().is_some(),
            "four samples across four widths"
        );
    }

    /// A peer whose cost really is proportional must fit a fixed term near
    /// zero, not invent one — otherwise this makes every peer look expensive to
    /// visit and suppresses splitting everywhere.
    #[test]
    fn a_genuinely_proportional_peer_fits_almost_no_fixed_cost() {
        let mut s = ModelSpeed::default();
        observe_synthetic(&mut s, 0, 20, &[32, 16, 24, 8, 32, 16]);
        let (fixed, per_layer) = s.decode_terms().expect("widths vary");
        assert!(fixed < 40.0, "fixed term {fixed} should be ~0");
        assert!((per_layer - 20.0).abs() < 3.0, "slope {per_layer} ~20");
    }

    /// Samples the shape cannot explain — a cold load, a load spike — push the
    /// fit negative. That is not a rounding error to clamp: it means the model
    /// does not describe these samples, and the EMA is the better answer.
    #[test]
    fn a_fit_that_comes_out_negative_declines_rather_than_clamping() {
        let mut s = ModelSpeed::default();
        // Cost FALLING with width is not something a peer does; it is what a
        // one-off stall on a narrow segment looks like.
        for (layers, ms) in [(4u32, 5_000u64), (8, 3_000), (16, 1_500), (32, 400)] {
            s.observe(WorkKind::Decode, ms, layers, 4096, None, true);
        }
        assert!(
            s.decode_terms().is_none(),
            "a negative slope means the samples are about something else"
        );
    }

    /// The fit expires with the ranking figure it sits beside, or a peer that
    /// fell out of rotation keeps its price for ever — the routing ratchet.
    #[test]
    fn the_fit_goes_stale_with_the_rest_of_the_measurement() {
        let mut s = ModelSpeed::default();
        observe_synthetic(&mut s, 1000, 5, &[32, 16, 24, 8]);
        assert!(s.decode_terms().is_some());
        s.updated_at = Instant::now()
            .checked_sub(RANKING_STALE_AFTER + Duration::from_secs(1))
            .expect("up for longer than the staleness window");
        assert!(
            s.decode_terms().is_none(),
            "a stale fit must fall back like a stale EMA does"
        );
    }
}

/// One model's figure never prices another's layers (#250).
#[cfg(test)]
mod per_model_tests {
    use super::*;

    fn model(name: &str) -> ModelId {
        ModelId(name.into())
    }

    fn decode_warm(s: &mut PeerSpeed, m: &ModelId, work: f32, ms_per_layer: u64) {
        for _ in 0..3 {
            s.model_mut(m, || work).observe(
                WorkKind::Decode,
                ms_per_layer * 16,
                16,
                16_384,
                None,
                true,
            );
        }
    }

    /// The defect: a peer measured on a small model priced a large one's
    /// layers at the small one's figure, and the other way round.
    #[test]
    fn a_peers_figure_on_one_model_never_prices_another() {
        let mut s = PeerSpeed::default();
        decode_warm(&mut s, &model("small"), 0.1, 2);
        assert_eq!(
            s.model(&model("small"))
                .and_then(ModelSpeed::ranking_ms_per_layer),
            Some(2.0)
        );
        assert!(
            s.model(&model("large")).is_none(),
            "a model this peer never ran for us is priced as unmeasured"
        );
    }

    /// Gossip carries its model's weight and lands on each model's scale.
    #[test]
    fn gossip_is_put_on_the_scale_of_each_model_it_prices() {
        let mut measured = PeerSpeed::default();
        decode_warm(&mut measured, &model("dense-32b"), 2.0, 40);
        let (ms, work) = measured.ranking_for_gossip().unwrap();
        assert_eq!(
            (ms, work),
            (40.0, 2.0),
            "the raw figure, as older nodes read it"
        );

        let mut heard = PeerSpeed::default();
        heard.merge_ranking_sample(ms / work, 1.0, 0.3);
        let moe = heard.model_mut(&model("moe-30b-a3b"), || 0.25);
        assert_eq!(moe.decode_ms_per_layer, Some(5.0));
        assert!(
            moe.ranking_ms_per_layer().is_none(),
            "a gossiped seed still never ranks a peer we have not measured"
        );
    }

    #[test]
    fn a_model_the_peer_stopped_running_is_forgotten() {
        let mut s = PeerSpeed::default();
        decode_warm(&mut s, &model("m"), 1.0, 5);
        let later = Instant::now() + Duration::from_secs(120);
        s.forget_models_idle_for(later, Duration::from_secs(60));
        assert!(s.model(&model("m")).is_none());
        assert!(s.latest().is_none());
    }
}
