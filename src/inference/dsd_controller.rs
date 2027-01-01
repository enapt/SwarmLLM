//! How many tokens to guess per round of speculation across computers
//! (Decentralized Speculative Decoding, `pipeline::dsd`; arXiv 2511.11733 /
//! 2511.21669).
//!
//! γ trades the per-round cost of guessing and checking against the round
//! trips it saves, and the best γ depends on how often the guesses are kept
//! and on what a round actually costs — both measured here, per request:
//! [`AcceptanceEstimate`] for how often, [`CheckCost`] for what a check of `n`
//! positions costs, [`best_gamma_for_check`] for the choice (Leviathan et al.
//! 2023 §3.4). Two controllers came before it and are gone: a multiplicative
//! "dynamic window" that rounding pinned at γ = 4, and a constant-cost choice
//! that drove a processor-bound check to γ = 14-16 (2026-09-28).

/// The longest guess run [`best_gamma_for_check`] will propose — the same cap
/// every speculating path reads through `InferenceConfig::guesses_per_check`.
pub const BEST_GAMMA_MAX: u32 = crate::config::MAX_GUESSES_PER_CHECK;

/// Expected tokens one round yields: `γ` drafts, each kept with probability `α`
/// while every one before it was kept, plus the token sampled where they stop —
/// `(1 - α^(γ+1)) / (1 - α)` (Leviathan et al., 2023, "Fast inference from
/// transformers via speculative decoding", eq. 1).
pub fn expected_tokens_per_round(alpha: f64, gamma: u32) -> f64 {
    let a = alpha.clamp(0.0, 0.999_999);
    (1.0 - a.powi(gamma as i32 + 1)) / (1.0 - a)
}

/// What a check costs as a line in the positions it reads:
/// `fixed + per_position × positions`, fitted from measured rounds.
///
/// **Why a line and not a constant.** The controller this replaced
/// (`best_gamma`, Leviathan et al. §3.4 with the costs measured) treated the
/// check as a fixed cost — right for a round trip beside a card that reads 15
/// positions as fast as 5, wrong for a check that runs on a PROCESSOR, where
/// reading more positions costs more. Measured on the live TH↔BE split 2026-09-28
/// (`~/swarmllm-bench-0928`), the far node checking on its processor: the
/// constant model saw a 1.4 s round, answered γ = 14-16, and every round then
/// cost 1.1-2.8 s — 3.35 tok/s against a 7.3 tok/s warm-up that had run at
/// γ = 4. Dovetail (arXiv 2412.18934) names the same trap for verifying on a
/// processor and keeps its candidate count small for it.
///
/// Weighted least squares with forgetting (each new round weighs 1, older
/// ones decay by [`CheckCost::DECAY`]), so a node whose load changes is
/// re-learned in a few rounds. A slope needs rounds of DIFFERENT lengths:
/// until the positions have spread, [`CheckCost::predict`] answers the mean
/// cost — the constant model — and [`best_gamma_for_check`] moves γ at most
/// [`GAMMA_STEP`] per round, which is what produces the spread.
///
/// **One stalled check is held back, not fitted** (FUTURE_WORK #244). On the
/// 12h split rig (2026-10-12) one streamed check of 3 positions took 4.5 s
/// among ~40 ms ones — the forward waited ~4.4 s before it was even sent — and
/// the fit became 0 ms fixed + 468 ms a position: guessing never pays on a line
/// through the origin, so γ went to 0 for the rest of the reply and, remembered,
/// for the next request. A point at a position count the fit has seen little
/// of has the leverage to do that, so capping its value is not enough. A check
/// over [`Self::OUTLIER_FACTOR`] times what it should cost waits for the next
/// round: a normal one drops it as a stall, a second slow one records both — a
/// lasting change is learned one round late. The drafter's cost had the same
/// fault and went to a median ([`RecentMedian`]); robust filters bound one
/// sample's influence the same way (Ruckdeschel's clipped RLS, arXiv 1204.3358),
/// and servers that time their checks take medians over repeats (D-cut, arXiv
/// 2607.14647). `SWARMLLM_DSD_CHECK_OUTLIERS=keep` fits every check as it came.
///
/// **A check that crosses to a peer costs at least the round trip, and the
/// line is never fitted below it** ([`Self::floor_ms`]). The hold above
/// needs [`Self::HOLD_AFTER`] rounds of a fit, so a stall in a request's first
/// rounds is fitted. On the real TH↔AU link (2026-10-23, `realdelay.sh` arm 2,
/// the first request of a fresh node) three streamed checks — 3 rows at
/// ~771 ms, 3 at ~1,529 (the stall), 1 at ~406 — fitted 12.4 ms fixed + 393.1
/// a position. A line through the origin says guessing never pays, so the
/// request remembered γ = 0 and the next two 400-token replies stepped aside
/// to the n-gram loop: 2.58 and 2.17 tok/s, against ~13 for the flow on the
/// same machines, for up to [`REPROBE_AFTER`]. The other five first requests
/// of that run fitted 398-409 ms fixed + 3-6 a position. Where the free fit's
/// intercept is under the floor, the fit is the least-squares line through
/// `(0, floor)` instead: bounded-variable least squares (Stark & Parker 1995;
/// with a single bound, the optimum lies on it). It fitted those checks at
/// 406 + 243 a position, γ = 2.
///
/// **A peer not yet measured is still a peer** ([`CheckReach`]). The plan's
/// round trip is unknown until the first pings to the peer have been read
/// (gotcha #942), and the floor once rode on it: unknown read as "this
/// computer", no floor — #943's fix covered only a measured peer. On the real
/// TH↔AU link (2026-11-01, `real_link.sh` TAG=deadwait1101) 3 of 12 fresh nodes
/// asked before that reading, and one fitted its warm-up's three checks at
/// 0 ms + 440.5 a position, remembered γ = 0, and ran its next two replies
/// with no guessing at 3.5 and 4.3 tok/s against 6.1-7.6 and 17.7-18.6 for the
/// arms beside it. Unmeasured, the floor is the cheapest check this request
/// timed — the round trip plus one check's work, as BBR seeds its least round
/// trip from the connection's own samples (Cardwell et al., ACM Queue 2016).
#[derive(Debug, Clone)]
pub struct CheckCost {
    w: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
    /// Rounds fitted — nothing is held back before [`Self::HOLD_AFTER`].
    rounds: u32,
    /// A check held back as a possible stall: `(positions, ms)`.
    held: Option<(u32, f64)>,
    /// Checks ever held back — see [`Self::held_back`].
    held_back: u32,
    /// Where the plan's checks go (`pipeline::check_reach`). See
    /// [`Self::floor_ms`].
    reach: CheckReach,
    /// The cheapest check ever recorded, held back or fitted.
    least_check_ms: Option<f64>,
    /// What a row cost when checks of two widths last measured it — see
    /// [`Self::fit_for_rows`].
    row_ms: Option<f64>,
    /// Fits started over by a check far under them — see
    /// [`Self::record_trusting_a_faster`].
    started_over: u32,
    /// What each width cost lately (index = positions − 1), for checks that
    /// stay on this computer — see [`Self::width_price`].
    by_width: Vec<RecentMedian>,
}

/// `SWARMLLM_ROW_PRICE=forget`: [`CheckCost::fit_for_rows`] is
/// [`CheckCost::fit`], for A/B inside one binary.
fn row_price_is_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var("SWARMLLM_ROW_PRICE").as_deref() != Ok("forget"))
}

/// The most [`best_gamma_for_check`] moves γ in one round: far enough to
/// learn the check's slope from the next round, near enough that a wrong
/// guess about it costs one slow round, not a reply's worth.
pub const GAMMA_STEP: u32 = 2;

/// Rounds of guesses declined after which the next are checked anyway — a
/// refusal fitted from a few checks must not decline a whole reply that turns
/// to copying. One that pays starts the count over; one that does not doubles
/// it, up to [`MOST_PROBE_AFTER`] (`SpecBackoff`'s doubling). Read by
/// `model_worker::LocalSpec` and a split's block drafter (`pipeline::block_draft`).
pub const FIRST_PROBE_AFTER: u32 = 8;
/// The longest run of declined rounds before a probe.
pub const MOST_PROBE_AFTER: u32 = 64;

/// The guesses a block drafter's first checked round makes, before any check
/// has been timed ([`first_block_guesses`]).
pub const FIRST_BLOCK_GUESSES: u32 = 3;

/// How many of `room` guesses a block drafter's round checks before any check
/// has been timed — the one rule for a whole model (`model_worker::LocalSpec`)
/// and a split (`pipeline::block_draft::Guesser`); from then on the measured
/// line prices every round, up to the whole block where checks are cheap (a
/// card). It was the whole block: on a processor a 16-wide check costs ~10
/// plain steps (Gemma 4 12B, debug build: 78 + 201 ms a position against a
/// 319 ms step), and a story that kept none of it ran slower than with no
/// drafter (3.0 against 3.5 tok/s at 96 tokens, #428 (b)). The block stays
/// CHECKED — a first block judged unchecked was tried and dropped
/// (`docs/invariants/scheduling.md`); only its width changes, to a guess
/// head's first count. Prior art: DFlash (arXiv 2602.06036 § 5.5.4: a drafter
/// trained on blocks of 16 keeps its quality on smaller ones, and wide blocks
/// cost where the check is compute-bound); llama.cpp's DFlash path cuts a
/// block at its first unsure guess (`p_min`); HF's assistant schedule starts
/// narrow and widens on a fully kept round. A/B `SWARMLLM_BLOCK_FIRST=whole`.
pub fn first_block_guesses(room: u32) -> u32 {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *WHOLE.get_or_init(|| std::env::var("SWARMLLM_BLOCK_FIRST").as_deref() == Ok("whole")) {
        room
    } else {
        FIRST_BLOCK_GUESSES.min(room)
    }
}

impl CheckCost {
    const DECAY: f64 = 0.8;
    /// How many times its expected cost a check must take to be held back.
    pub const OUTLIER_FACTOR: f64 = 3.0;
    /// Rounds the fit needs before it can call a check an outlier.
    const HOLD_AFTER: u32 = 3;

    /// An empty fit for a plan whose checks go as far as `reach` — required,
    /// so no speculating path fits its checks without the floor
    /// ([`Self::floor_ms`]).
    pub fn for_a_plan(reach: CheckReach) -> Self {
        Self {
            w: 0.0,
            x: 0.0,
            y: 0.0,
            xx: 0.0,
            xy: 0.0,
            rounds: 0,
            held: None,
            held_back: 0,
            reach,
            least_check_ms: None,
            row_ms: None,
            started_over: 0,
            by_width: Vec::new(),
        }
    }

    /// A fit remembered from an earlier request ([`recall`]), floored by THIS
    /// request's reading of the same machines.
    pub fn on_a_plan(mut self, reach: CheckReach) -> Self {
        self.reach = reach;
        self
    }

    pub fn record(&mut self, positions: u32, ms: f64) {
        self.record_with(positions, ms, hold_outlying_checks());
    }

    /// [`Self::record`] for checks on ONE computer, which run slow by chance
    /// — a stall — and never fast: a check under [`RecentMedian::FASTER`] of
    /// what the line says its width costs shows the line is stale, and the
    /// fit starts over from it. The hold above lets one stalled check by, not
    /// two running: under WSL2 a growing card pool stalls seconds (gotcha
    /// #883), and two stalled checks fitted a Qwen3.5-4B card's checks at
    /// 214 ms against a real 19. Every guesser then declined at that price,
    /// each probe was judged at it and never paid, and a story ran without
    /// guessing to its end (#428, 2026-11-08). A check that crosses to a peer
    /// keeps [`Self::record`] — its round trip varies both ways.
    /// Prior art: the plain step's own rule
    /// ([`RecentMedian::record_trusting_a_faster`]); BBR trusts the least
    /// round trip because a queue only ever adds to it (Cardwell et al., ACM
    /// Queue 2016).
    pub fn record_trusting_a_faster(&mut self, positions: u32, ms: f64) {
        if self
            .predict(positions)
            .is_some_and(|line| ms < line * RecentMedian::FASTER)
        {
            self.w = 0.0;
            self.x = 0.0;
            self.y = 0.0;
            self.xx = 0.0;
            self.xy = 0.0;
            self.row_ms = None;
            self.held = None;
            self.started_over = self.started_over.saturating_add(1);
        }
        self.record(positions, ms);
    }

    /// Fits started over since this one began — carried from request to
    /// request like [`Self::held_back`].
    pub fn started_over(&self) -> u32 {
        self.started_over
    }

    fn record_with(&mut self, positions: u32, ms: f64, hold: bool) {
        if ms.is_finite() && ms >= 0.0 {
            self.least_check_ms = Some(self.least_check_ms.map_or(ms, |least| least.min(ms)));
        }
        if hold && self.rounds >= Self::HOLD_AFTER && self.is_outlier(positions, ms) {
            match self.held.take() {
                None => {
                    self.held = Some((positions, ms));
                    self.held_back = self.held_back.saturating_add(1);
                    return;
                }
                // Two slow rounds running: the cost changed. Fit both.
                Some((p, held_ms)) => self.fit_round(p, held_ms),
            }
        } else {
            self.held = None;
        }
        self.fit_round(positions, ms);
    }

    /// Slower than [`Self::OUTLIER_FACTOR`] times its expected cost — the
    /// line's prediction, or the mean cost scaled by positions, whichever is
    /// higher: a check the line has not seen this long yet may cost
    /// proportionally more without being a stall (a processor check of 25 ms +
    /// 95 ms a position costs 3.4× more at 4 positions than at 1).
    fn is_outlier(&self, positions: u32, ms: f64) -> bool {
        let Some(line) = self.predict(positions) else {
            return false;
        };
        let proportional = (self.y / self.w) * f64::from(positions) / (self.x / self.w).max(1.0);
        ms > Self::OUTLIER_FACTOR * line.max(proportional)
    }

    fn fit_round(&mut self, positions: u32, ms: f64) {
        if self.reach == CheckReach::Here && (1..=Self::WIDTHS_PRICED).contains(&positions) {
            let at = positions as usize - 1;
            if self.by_width.len() <= at {
                self.by_width.resize_with(at + 1, RecentMedian::default);
            }
            self.by_width[at].record_trusting_a_faster(ms);
        }
        let d = Self::DECAY;
        let x = f64::from(positions);
        self.w = self.w * d + 1.0;
        self.x = self.x * d + x;
        self.y = self.y * d + ms;
        self.xx = self.xx * d + x * x;
        self.xy = self.xy * d + x * ms;
        self.rounds = self.rounds.saturating_add(1);
        if self.slope_is_measured() {
            self.row_ms = self.fit().map(|(_, slope)| slope);
        }
    }

    /// The price a tree of guesses is cut by: [`Self::fit`], with the row's
    /// price as it was last measured where the rounds since were all of one
    /// width. `None` before any round; a slope of 0 before the first measured.
    ///
    /// [`Self::fit`] forgets a slope after ~10 rounds of one width and reads
    /// 0, which says a row is free. A reply that went word by word for a while
    /// then checked every guess it held: on a split ending on a processor, 173
    /// rows of 8-10 ms each to keep 12, a 120-word reply in 7.0 s instead of
    /// 5.4 (Llama 3.2 3B, 1 ms link, 2026-12-26, #763).
    ///
    /// Prior art: estimator windup, a recursive least squares with
    /// exponential forgetting losing what its data no longer excites; the
    /// remedy is to forget only in the direction new data speaks of
    /// (SIFt-RLS, arXiv 2404.10844).
    pub fn fit_for_rows(&self) -> Option<(f64, f64)> {
        let (fixed, slope) = self.fit()?;
        match self.row_ms {
            Some(row) if !self.slope_is_measured() && row_price_is_kept() => {
                let mean = self.y / self.w - row * self.x / self.w;
                Some((mean.max(self.floor_ms().unwrap_or(0.0)), row))
            }
            _ => Some((fixed, slope)),
        }
    }

    /// Has any two widths' difference shown what a row costs?
    pub fn row_was_priced(&self) -> bool {
        self.row_ms.is_some() || !row_price_is_kept()
    }

    /// The fitted `(fixed, per_position)`, or `None` before any round. The
    /// slope is 0 until the positions have spread (variance under a quarter of
    /// a position squared) and never negative — a check that reads more cannot
    /// cost less, and a noisy fit saying so must not make long runs look free.
    /// The fixed part is never under [`Self::floor_ms`].
    pub fn fit(&self) -> Option<(f64, f64)> {
        self.line().map(|(fixed, slope, _)| (fixed, slope))
    }

    /// Did the floor move the fit — the free line's fixed part was under it?
    /// Logged with every request's costs, to show the floor binding.
    pub fn fit_is_floored(&self) -> bool {
        self.line().is_some_and(|(_, _, floored)| floored)
    }

    /// Have the checks fitted read different numbers of positions — enough
    /// that [`Self::fit`]'s slope is measured, not the 0 it reads before? A
    /// stream that sends one width only never learns what a row costs, and
    /// must try the other to choose between them (`dsd_stream::StreamWidth`).
    /// The fit decays, so a width not sent for ~10 checks is forgotten and
    /// tried again.
    pub fn slope_is_measured(&self) -> bool {
        self.w > 0.0 && {
            let mx = self.x / self.w;
            self.xx / self.w - mx * mx >= 0.25
        }
    }

    fn line(&self) -> Option<(f64, f64, bool)> {
        if self.w <= 0.0 {
            return None;
        }
        let mx = self.x / self.w;
        let my = self.y / self.w;
        let var = self.xx / self.w - mx * mx;
        // The mean of checks is never under the cheapest of them, so the
        // constant line is never under the floor.
        if var < 0.25 {
            return Some((my, 0.0, false));
        }
        let slope = ((self.xy / self.w - mx * my) / var).max(0.0);
        let fixed = (my - slope * mx).max(0.0);
        match self.floor_ms() {
            // Least squares of `y − floor` on `x` through the origin.
            Some(floor) if fixed < floor && self.xx > 0.0 => {
                Some((floor, ((self.xy - floor * self.x) / self.xx).max(0.0), true))
            }
            _ => Some((fixed, slope, false)),
        }
    }

    /// The least a check can cost: the round trip to the farthest peer it
    /// crosses to, as its windowed minimum read it — but never more than the
    /// cheapest check recorded. On the first request of a fresh node
    /// that reading was 757-809 ms on a 380 ms link (4 of 6 runs, 2026-10-23),
    /// and a check cannot cost less than what one was measured at. A peer not
    /// yet measured is floored by that cheapest check alone, once there is
    /// one. A check that stays on this computer has no floor.
    pub fn floor_ms(&self) -> Option<f64> {
        match self.reach {
            CheckReach::Here => None,
            CheckReach::Peer {
                round_trip_ms: Some(round_trip),
            } => {
                let round_trip = f64::from(round_trip);
                Some(
                    self.least_check_ms
                        .map_or(round_trip, |least| round_trip.min(least)),
                )
            }
            CheckReach::Peer {
                round_trip_ms: None,
            } => self.least_check_ms,
        }
    }

    /// Predicted cost of a check reading `positions`.
    pub fn predict(&self, positions: u32) -> Option<f64> {
        self.fit()
            .map(|(fixed, slope)| fixed + slope * f64::from(positions))
    }

    /// Predicted cost of a check reading `positions` on the computer whose
    /// forward of ONE position — a step — costs `step_ms`: the fitted line once
    /// checks of more than one width have been timed ([`Self::fit`]'s spread);
    /// before that, the line through the step and the mean check.
    ///
    /// A fit from one width has no slope, so it prices every check as that
    /// one — and a request's first checks are all as wide as it may guess.
    /// Qwen3.5-4B on the processor (2026-10-25): an 11-position check at 305 ms
    /// beside a 95 ms step priced a check of 2 at 305, so the count chose zero
    /// and checked nothing for 30 rounds, at 13.1 tok/s against 15.7 checking
    /// every guess; the fitted line was 40-49 ms + 21-22 a position. Through
    /// the step it is 116 ms at 2 — dearer than the truth, still worth a
    /// check, and the check of another width it buys fits the slope. That is
    /// optimism where a cost is unknown, as UCB prices an arm not yet tried
    /// (BanditSpec, Hou et al., ICML 2025, picks γ that way); a check that
    /// crosses to a peer ([`Self::floor_ms`]) is priced by its fit alone.
    ///
    /// A width timed [`Self::WIDTH_SAMPLES_TRUSTED`] times here is priced at
    /// its own recent median instead ([`Self::width_price`]).
    pub fn predict_beside_a_step(&self, positions: u32, step_ms: f64) -> Option<f64> {
        if self.reach != CheckReach::Here {
            return self.predict(positions);
        }
        self.width_price(positions)
            .or_else(|| self.predict_through_a_step(positions, step_ms))
    }

    /// The widest check whose own cost is kept ([`Self::width_price`]).
    pub const WIDTHS_PRICED: u32 = 64;
    /// Checks of one width timed before its own median prices it.
    pub const WIDTH_SAMPLES_TRUSTED: usize = 2;

    /// What a check of `positions` cost lately on this computer — the median
    /// of its last [`RecentMedian::WINDOW`] fitted checks (a held-back stall is
    /// not one; a sample under [`RecentMedian::FASTER`] of it starts it over) —
    /// once [`Self::WIDTH_SAMPLES_TRUSTED`] have been timed; `None` for a check
    /// that crosses to a peer, whose round trip varies both ways and is pooled
    /// by the line.
    ///
    /// One line through every width priced a card's narrow checks from its
    /// wide ones. A card's check is one recorded graph per width, and its cost
    /// is a step function of the width, not a line: the vendored matmul sends
    /// a k-quant's products of 4 rows and more to llama.cpp's MMQ and fewer to
    /// the one-row kernels (`mmq_few_rows_line`), as llama.cpp's own build
    /// switches at `MMVQ_MAX_BATCH_SIZE`; vLLM likewise pads a batch to a
    /// recorded size and is costed per size. With the block drafter's wide
    /// checks beside the guess head's 3-4 positions (Qwen3.5-4B, RTX 3070,
    /// 2026-11-08) the line read 15.2 + 0.52 a position, the head's checks
    /// priced ~16.8 ms against the 14.4-15.3 its line read without the block,
    /// and the head — judged by what it writes at that price — was declined
    /// 47-67 rounds of a story against 11-29: the story ran 72.9-76.2 tok/s
    /// with the drafter against 82.8 without it.
    pub fn width_price(&self, positions: u32) -> Option<f64> {
        if self.reach != CheckReach::Here {
            return None;
        }
        let at = usize::try_from(positions).ok()?.checked_sub(1)?;
        self.by_width
            .get(at)
            .filter(|m| m.len() >= Self::WIDTH_SAMPLES_TRUSTED)
            .and_then(RecentMedian::median)
    }

    /// Every width priced by its own median ([`Self::width_price`]), as
    /// `(positions, ms)`, for the request's closing line.
    pub fn width_prices(&self) -> Vec<(u32, f64)> {
        (1..=u32::try_from(self.by_width.len()).unwrap_or(u32::MAX))
            .filter_map(|p| self.width_price(p).map(|ms| (p, ms)))
            .collect()
    }

    /// [`Self::predict_beside_a_step`] at any reach, for a step timed over
    /// the machines every check crosses ([`Step::OverTheChecksRoute`]): it
    /// carries the round trip a check does, so the line through it and the
    /// mean check is no cheaper than the route. A LOCAL step is never read
    /// here — it would price a peer's check as this computer's.
    fn predict_through_a_step(&self, positions: u32, step_ms: f64) -> Option<f64> {
        if self.w <= 0.0 {
            return None;
        }
        let mx = self.x / self.w;
        let my = self.y / self.w;
        let spread = self.xx / self.w - mx * mx >= 0.25;
        if spread || mx <= 1.0 {
            return self.predict(positions);
        }
        let slope = ((my - step_ms) / (mx - 1.0)).max(0.0);
        Some(step_ms + slope * (f64::from(positions) - 1.0))
    }

    /// Checks held back as possible stalls since this fit began — it is
    /// carried from request to request ([`Learned::check`]), so a request
    /// reports the difference across itself.
    pub fn held_back(&self) -> u32 {
        self.held_back
    }
}

/// Tests only: production names where its plan's checks go
/// ([`CheckCost::for_a_plan`]).
#[cfg(test)]
impl Default for CheckCost {
    fn default() -> Self {
        Self::for_a_plan(CheckReach::Here)
    }
}

/// Where a plan's checks go — what floors their fitted cost
/// ([`CheckCost::floor_ms`]). A required argument of
/// [`CheckCost::for_a_plan`] and [`CheckCost::on_a_plan`]: an `Option` of the
/// round trip read "not yet measured" exactly as "on this computer", and a
/// fresh node's first request to a peer was fitted with no floor (see
/// [`CheckCost`]). Built by `pipeline::check_reach`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckReach {
    /// Every segment the check reads runs on this computer.
    Here,
    /// The check crosses to a peer. `round_trip_ms` is the least round trip
    /// measured to the farthest one (`pipeline::farthest_segment_round_trip_ms`),
    /// `None` until every peer of the plan has been measured.
    Peer { round_trip_ms: Option<u32> },
}

/// `SWARMLLM_DSD_CHECK_OUTLIERS=keep` fits every check as it came, the rule
/// before [`CheckCost::OUTLIER_FACTOR`], for A/B inside one binary.
fn hold_outlying_checks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DSD_CHECK_OUTLIERS").ok().as_deref(),
            Some("keep")
        )
    })
}

/// The guess-run length that maximizes tokens per SECOND (Leviathan et al.
/// §3.4's choice of γ, with the costs MEASURED rather than assumed) for a check
/// whose cost is the fitted line in the positions it reads — γ guesses and the
/// token they follow — plus `draft_ms_each` per guess, moved at most
/// [`GAMMA_STEP`] from `current` (see [`CheckCost`]). A long link with a check
/// that costs the same at any length climbs to long runs (≈12 at a 300 ms
/// trip, 25 ms drafts, α = 0.92); a free round trip, or a check that grows
/// with every position, settles short.
///
/// **Zero is an answer**: a round that guesses nothing — the token already
/// sampled checked alone, a plain decode step through the same path — where
/// guessing costs more than the round trips it saves. SmartSpec (arXiv
/// 2406.14066, the vLLM team) chooses each request's speculation length from
/// zero up by estimated goodput for the same reason: speculation that does not
/// pay makes a reply SLOWER. Measured 2026-09-29 on a two-node split with ~0 ms
/// between the machines and the drafter on the processor (150-185 ms a guess):
/// 6.8 tok/s where plain decoding ran 38-42 — this function could not go below
/// one guess. Zero-guess rounds still feed [`CheckCost`], so a round trip that
/// grows brings the guesses back.
pub fn best_gamma_for_check(
    alpha: f64,
    check: &CheckCost,
    draft_ms_each: f64,
    current: u32,
    max: u32,
) -> u32 {
    // A starting γ from configuration may lie outside [0, max]; the answer
    // never does — past `max` a verify can exceed what a peer accepts on the
    // wire (`protocol::MAX_DRAFT_TOKENS`).
    let max = max.max(1);
    let current = current.min(max);
    let Some((fixed, slope)) = check.fit() else {
        return current;
    };
    let lo = current.saturating_sub(GAMMA_STEP);
    let hi = (current + GAMMA_STEP).min(max).max(lo);
    best_in(lo..=hi, alpha, fixed, slope, draft_ms_each)
}

/// [`best_gamma_for_check`] over the WHOLE range `0..=max` — for a request that
/// measured its costs without walking γ: a streamed one (`pipeline::dsd_stream`)
/// guesses a fixed chunk and never moves γ itself, so what it remembers
/// (`remember`) must be the rounds' verdict on those costs, or a split where
/// guessing does not pay would stream guesses for ever — zero is what makes the
/// next request on the same machines step aside (`steps_aside`; before zero
/// existed, guessing ran 6× slower than plain on a near split, FUTURE_WORK #140).
/// `fallback` before any check was timed.
pub fn best_gamma_overall(
    alpha: f64,
    check: &CheckCost,
    draft_ms_each: f64,
    fallback: u32,
    max: u32,
) -> u32 {
    match check.fit() {
        Some((fixed, slope)) => best_in(0..=max.max(1), alpha, fixed, slope, draft_ms_each),
        None => fallback.min(max.max(1)),
    }
}

/// The guess count for a round on ONE computer, where a round that guesses
/// nothing is a different forward from a check — [`best_gamma_overall`] with
/// the step priced on its own. On a card a step of one position is one
/// captured CUDA graph (`cuda_graph`), and a check of several either a graph
/// of its own shape or, where its attention reads a mask (Qwen 3.5's), op by
/// op. One line through both prices a short check as nearly a step, so the
/// worst buy — a whole check for a token or two — looks cheapest. Here
/// `step_ms` prices a round of one position and the line `check`, fitted from
/// checks only, every round of more.
///
/// `None` until a step and a check have both been timed: the caller guesses
/// as far as it may, which is how the line is learned. A check of a width not
/// yet timed is priced through the step ([`CheckCost::predict_beside_a_step`]).
/// Zero is an answer (SmartSpec, as [`best_gamma_for_check`]); ties go to the
/// smaller γ.
///
/// `draft_ms_each` is what one guess costs to make before the check: nothing
/// for a guess copied out of the conversation (the n-gram lookup), a card
/// forward for one the card makes on its own (`model_worker::CardGuesses`,
/// 2026-10-28). Required, so a source that pays for its guesses cannot be
/// priced as one that does not.
pub fn best_gamma_beside_a_step(
    alpha: f64,
    step_ms: Option<f64>,
    check: &CheckCost,
    max: u32,
    draft_ms_each: f64,
) -> Option<u32> {
    rated_beside_a_step_per_guess(
        |g| expected_tokens_per_round(alpha, g),
        step_ms.map(Step::Here),
        check,
        max,
        draft_ms_each,
    )
    .map(|(g, _)| g)
}

/// A step — a round of one position — and where it was timed, which decides
/// the checks it may price.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step {
    /// On this computer alone (`model_worker::LocalSpec`): it prices a check
    /// that stays here; a check that crosses to a peer keeps its fit
    /// ([`CheckCost::predict_beside_a_step`]).
    Here(f64),
    /// Over the machines every check crosses — a split's one-token round
    /// (`pipeline::block_draft`, #428 stage 3). It prices a check of any reach:
    /// with every check as wide as the block, the fit alone is flat, and priced
    /// a 16-row check as a step — the split chose 15 guesses in every round it
    /// guessed on a story, keeping ~1.1 a round at 0.56× the speed without.
    OverTheChecksRoute(f64),
}

impl Step {
    pub fn ms(self) -> f64 {
        match self {
            Self::Here(ms) | Self::OverTheChecksRoute(ms) => ms,
        }
    }
}

/// [`best_gamma_beside_a_step`] for guesses made all at once: a block
/// drafter (`model_worker::BlockGuesses`, #428) pays `draft_ms_round` for a
/// round of any count — one forward over its block — where a chain drafter
/// pays per guess. Apart, so neither is priced as the other. The step says
/// where it was timed ([`Step`]).
pub fn best_gamma_beside_a_step_per_round(
    alpha: f64,
    step: Option<Step>,
    check: &CheckCost,
    max: u32,
    draft_ms_round: f64,
) -> Option<u32> {
    rated_beside_a_step_per_round(
        |g| expected_tokens_per_round(alpha, g),
        step,
        check,
        max,
        draft_ms_round,
    )
    .map(|(g, _)| g)
}

/// [`best_gamma_beside_a_step_per_round`] with the rate its count is
/// expected to write at, in tokens a millisecond — so two guessers priced
/// over the same step and line can be weighed against each other (a split's
/// block drafter and guess head, #425 (a)). `expected` is the tokens a round
/// of `g` guesses writes: [`expected_tokens_per_round`] at one α, or a
/// guesser's own curve ([`DepthAcceptance::expected_tokens`]).
pub fn rated_beside_a_step_per_round(
    expected: impl Fn(u32) -> f64,
    step: Option<Step>,
    check: &CheckCost,
    max: u32,
    draft_ms_round: f64,
) -> Option<(u32, f64)> {
    let round = draft_ms_round.max(0.0);
    best_beside_a_step(
        expected,
        step,
        check,
        max,
        |g| if g == 0 { 0.0 } else { round },
    )
}

/// [`best_gamma_beside_a_step`] for a step timed anywhere ([`Step`]), with
/// the rate its count is expected to write at: guesses made one forward each
/// (a split's guess head, #425 (a)), priced beside a block drafter's
/// [`rated_beside_a_step_per_round`].
pub fn rated_beside_a_step_per_guess(
    expected: impl Fn(u32) -> f64,
    step: Option<Step>,
    check: &CheckCost,
    max: u32,
    draft_ms_each: f64,
) -> Option<(u32, f64)> {
    let each = draft_ms_each.max(0.0);
    best_beside_a_step(expected, step, check, max, |g| each * f64::from(g))
}

/// The count with the most tokens a millisecond, and that rate. Ties go to
/// the smaller count.
fn best_beside_a_step(
    expected: impl Fn(u32) -> f64,
    step: Option<Step>,
    check: &CheckCost,
    max: u32,
    draft_ms: impl Fn(u32) -> f64,
) -> Option<(u32, f64)> {
    let step = step?;
    let step_ms = step.ms();
    check.predict(2)?;
    let cost = |g: u32| {
        let forward = match (g, step) {
            (0, _) => Some(step_ms),
            (_, Step::Here(_)) => check.predict_beside_a_step(1 + g, step_ms),
            (_, Step::OverTheChecksRoute(_)) => check.predict_through_a_step(1 + g, step_ms),
        };
        forward.unwrap_or(step_ms).max(0.1) + draft_ms(g)
    };
    Some(
        (0..=max)
            .map(|g| (g, expected(g) / cost(g)))
            .fold((0, f64::MIN), |best, c| if c.1 > best.1 { c } else { best }),
    )
}

/// The γ in `range` with the most tokens per millisecond: a round costs the
/// fitted check over γ + 1 positions plus `draft_ms_each` per guess. Ties go
/// to the smaller γ.
fn best_in(
    range: std::ops::RangeInclusive<u32>,
    alpha: f64,
    fixed: f64,
    slope: f64,
    draft_ms_each: f64,
) -> u32 {
    let each = draft_ms_each.max(0.0);
    let lo = *range.start();
    range
        .map(|g| {
            let cost = (fixed + slope * f64::from(g + 1)).max(0.1) + each * f64::from(g);
            (g, expected_tokens_per_round(alpha, g) / cost)
        })
        .fold(
            (lo, f64::MIN),
            |best, c| if c.1 > best.1 { c } else { best },
        )
        .0
}

/// A running estimate of the per-token acceptance α from whole rounds: a round
/// that keeps `k` of `γ` drafts saw `k` acceptances, and one rejection when
/// `k < γ` — the maximum-likelihood estimate is acceptances over trials. Starts
/// from a prior worth a few rounds, so the first round cannot swing γ to an end.
#[derive(Debug, Clone)]
pub struct AcceptanceEstimate {
    prior_accepted: f64,
    prior_trials: f64,
    accepted: f64,
    trials: f64,
    /// What each round keeps of the rounds before it: 1 remembers the whole
    /// request ([`Self::new`]), less follows a reply that changes ([`Self::recent`]).
    keep: f64,
}

impl AcceptanceEstimate {
    /// Prior: α = 0.7 over 10 trials; every round remembered.
    pub fn new() -> Self {
        Self {
            prior_accepted: 7.0,
            prior_trials: 10.0,
            accepted: 0.0,
            trials: 0.0,
            keep: 1.0,
        }
    }

    /// An estimate of the LAST few rounds, for guesses copied out of the
    /// context (`model_worker::LocalSpec`): whether the text is being copied
    /// changes inside one reply — a preamble, then the model quoting the prompt
    /// back — so each round weighs the ones before it by 0.9, and
    /// [`Self::fade`] lets a round that checked nothing forget too. The prior
    /// (0.7 over 2 trials) is never forgotten: evidence that turned guessing
    /// off fades back towards it, and the guesses come back where the prior
    /// says checking pays — sooner the cheaper a check is.
    pub fn recent() -> Self {
        Self {
            prior_accepted: 1.4,
            prior_trials: 2.0,
            accepted: 0.0,
            trials: 0.0,
            keep: 0.9,
        }
    }

    pub fn record(&mut self, accepted: u32, proposed: u32) {
        self.fade();
        self.accepted += f64::from(accepted);
        self.trials += f64::from(accepted) + f64::from(u32::from(accepted < proposed));
    }

    /// A round that had guesses and checked none of them: what came before
    /// weighs less, as a checked round would make it.
    pub fn fade(&mut self) {
        self.accepted *= self.keep;
        self.trials *= self.keep;
    }

    pub fn alpha(&self) -> f64 {
        (self.prior_accepted + self.accepted) / (self.prior_trials + self.trials)
    }
}

impl Default for AcceptanceEstimate {
    fn default() -> Self {
        Self::new()
    }
}

/// How deep a guesser's runs are kept, depth by depth: at each depth, the
/// share of rounds that reached it (every guess before it kept) and stopped
/// there — a survival curve over rounds, as Kaplan-Meier's estimate is built,
/// a round that ended before its rejection was seen (every guess kept)
/// counting only where it reached. [`AcceptanceEstimate`]'s one α prices
/// every depth alike (Leviathan et al.'s i.i.d. guesses), and a block
/// drafter's are not alike: once its block is on the reply's track the rest
/// follow. A split judges the block's whole block on every round it does not
/// take (`pipeline::block_draft`, [`BlockShadow`]); one α fitted from such
/// rounds, kept whole or not at all, prices four guesses at ~4.4 tokens and
/// fifteen at ~10 where the rounds wrote 3 and 8.5
/// (`a_depth_curve_prices_a_run_that_is_kept_whole_or_not_at_all`) — and the
/// count chosen from it is the count it misprices. Prior art: per-position
/// acceptance is the measured shape in DIVERSED (arXiv 2604.07622, "the
/// acceptance probability of a draft token is highly related to its
/// position"), DeLS-Spec (2607.07409, P(acceptance length ≥ i)) and
/// SpecBlock (2605.07243, per position within a block).
///
/// Each depth's estimate is drawn towards the pooled α by
/// [`Self::SHRINK_ROUNDS`] rounds' worth, so with little evidence at a depth
/// the curve is the one-α curve, and it leaves it only as that depth is seen
/// (a hierarchical prior). Every round weighs those before it by 0.9, as
/// [`AcceptanceEstimate::recent`] does.
#[derive(Debug, Clone)]
pub struct DepthAcceptance {
    pooled: AcceptanceEstimate,
    /// Rounds that reached each depth (index 0 = the first guess).
    reached: Vec<f64>,
    /// Of those, the rounds whose guess there was not kept.
    stopped: Vec<f64>,
}

impl DepthAcceptance {
    /// Rounds' worth of the pooled α each depth starts from.
    pub const SHRINK_ROUNDS: f64 = 2.0;

    /// From [`AcceptanceEstimate::recent`]'s prior, no depth yet seen.
    pub fn recent() -> Self {
        Self {
            pooled: AcceptanceEstimate::recent(),
            reached: Vec::new(),
            stopped: Vec::new(),
        }
    }

    /// A round kept `accepted` of `proposed` guesses.
    pub fn record(&mut self, accepted: u32, proposed: u32) {
        self.pooled.record(accepted, proposed);
        self.fade_depths();
        let stopped = accepted < proposed;
        let reached = accepted as usize + usize::from(stopped);
        if self.reached.len() < reached {
            self.reached.resize(reached, 0.0);
            self.stopped.resize(reached, 0.0);
        }
        for r in &mut self.reached[..reached] {
            *r += 1.0;
        }
        if stopped {
            self.stopped[accepted as usize] += 1.0;
        }
    }

    /// A round that had guesses and checked none of them
    /// ([`AcceptanceEstimate::fade`]).
    pub fn fade(&mut self) {
        self.pooled.fade();
        self.fade_depths();
    }

    fn fade_depths(&mut self) {
        let keep = self.pooled.keep;
        for v in self.reached.iter_mut().chain(self.stopped.iter_mut()) {
            *v *= keep;
        }
    }

    /// The one α over every depth.
    pub fn alpha(&self) -> f64 {
        self.pooled.alpha()
    }

    /// The tokens a round of `gamma` guesses is expected to write: the token
    /// the check samples where the run stops, plus each depth's chance of
    /// being reached kept — `1 + Σ S(d)`. With no depth seen, exactly
    /// [`expected_tokens_per_round`] at [`Self::alpha`].
    pub fn expected_tokens(&self, gamma: u32) -> f64 {
        let miss = 1.0 - self.alpha().clamp(0.0, 0.999_999);
        let (mut kept, mut tokens) = (1.0, 1.0);
        for d in 0..gamma as usize {
            let reached = self.reached.get(d).copied().unwrap_or(0.0);
            let stopped = self.stopped.get(d).copied().unwrap_or(0.0);
            let stop = (stopped + Self::SHRINK_ROUNDS * miss) / (reached + Self::SHRINK_ROUNDS);
            kept *= 1.0 - stop;
            tokens += kept;
        }
        tokens
    }
}

/// A block drafter's guesses drafted and NOT checked (#428): the reply's next
/// tokens then say how many of them a check would have kept. A check keeps a
/// guess only where it matches the token drawn there (`ngram_spec_eligible`'s
/// rule), and the token the reply commits is a draw of the same distribution
/// after the same prefix, so the run it follows is the run a check would have
/// kept — exactly under greedy decoding, in distribution when sampling.
/// One computer judges a block PROBE this way where checking the whole block
/// is dear (`model_worker::LocalSpec`, `model_worker::SHADOW_FROM_STEPS`);
/// a split judges the block on every round another guesser or a plain step
/// takes (`pipeline::block_draft::SplitBlockDrafter`), so its record never
/// waits for a round of its own.
///
/// Checked, a probe read the whole block: on the processor ~400 ms for 16
/// positions against a ~60 ms step, ~4 a reply, and the drafter ran 10-20%
/// under its absence (Qwen3.5-4B, 2026-11-08). Prior art: HedgeSpec ("Not a
/// Bandit: provably no-regret drafter selection", Liu et al., ICLR 2026,
/// arXiv 2510.20064) scores every drafter after each check from the checked
/// tokens, where a bandit (BanditSpec, Hou et al., ICML 2025; MetaSD, ACL
/// 2026 Findings) learns only from the drafter it ran — full information.
#[derive(Debug)]
pub(crate) struct BlockShadow {
    /// The position of its first guess.
    pub(crate) from: usize,
    pub(crate) guesses: Vec<u32>,
    /// Its guesses the reply has followed so far.
    pub(crate) followed: usize,
    pub(crate) draft_ms: f64,
}

impl BlockShadow {
    /// The reply's `committed` tokens from position `at`: `Some(kept)` once
    /// they decide it — a token unlike its guess there, or every guess
    /// followed.
    pub(crate) fn follow(&mut self, at: usize, committed: &[u32]) -> Option<usize> {
        for (i, &t) in committed.iter().enumerate() {
            if (at + i).checked_sub(self.from) != Some(self.followed) {
                continue;
            }
            match self.guesses.get(self.followed) {
                Some(&g) if g == t => self.followed += 1,
                _ => return Some(self.followed),
            }
        }
        (self.followed >= self.guesses.len()).then_some(self.followed)
    }
}

/// What one guesser's rounds have written lately against what they cost
/// (`model_worker::LocalSpec`, #428): tokens per millisecond, each round
/// weighing the ones before it by [`Self::KEEP`].
///
/// A guesser's count is priced from a geometric acceptance model
/// ([`expected_tokens_per_round`]), and one whose guesses are kept all or
/// nothing reads optimistic there: a block drafter on a story on the card
/// read α 0.74 while keeping ~0.94 of ~4.9 guesses a round, ~18 ms a token
/// against a 13.4 ms plain step — 54-61 tokens/s where the model's own head
/// wrote 72-74 (2026-11-08). The record is what the rounds gave, so whether a
/// guesser beats a plain step reads it, not the model ([`delivers_less`]). Two
/// guessers' records are not compared with each other: an all-or-nothing
/// round swings a record, and a block drafter set aside by the head's ran
/// code 15-25% slower (`model_worker::LocalSpec`).
///
/// Prior art: BanditSpec (ICML 2025, arXiv 2505.15141) chooses among
/// speculative configurations by the tokens a unit of time they realise,
/// with no model of acceptance; vLLM's and SmartSpec's goodput price a round
/// the same way.
#[derive(Debug, Clone, Default)]
pub struct Delivered {
    tokens: f64,
    ms: f64,
}

impl Delivered {
    /// As [`AcceptanceEstimate::recent`]'s: a reply changes inside itself.
    pub const KEEP: f64 = 0.9;

    /// A round that wrote `tokens` (its guesses kept and the one after) at a
    /// cost of `ms`, its guesses' own time included.
    pub fn record(&mut self, tokens: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.fade();
        self.tokens += tokens as f64;
        self.ms += ms;
    }

    /// A round it sat out: what came before weighs less against the next.
    pub fn fade(&mut self) {
        self.tokens *= Self::KEEP;
        self.ms *= Self::KEEP;
    }

    /// The same pace with the weight of one round at most: a start the reply's
    /// own first round outweighs.
    pub fn worth_one_round(&self) -> Self {
        let share = 1.0 - Self::KEEP;
        Self {
            tokens: self.tokens * share,
            ms: self.ms * share,
        }
    }

    /// Tokens per millisecond, once a round has been recorded.
    pub fn per_ms(&self) -> Option<f64> {
        (self.ms > 0.0).then_some(self.tokens / self.ms)
    }
}

/// Whether a guesser's record says another way writes faster: its tokens a
/// millisecond below the best of `others` (a plain step's, another
/// guesser's). A guesser with no record is never set aside — a round is how
/// it gets one.
pub fn delivers_less(own: Option<f64>, others: impl IntoIterator<Item = Option<f64>>) -> bool {
    own.is_some_and(|own| others.into_iter().flatten().any(|other| own < other))
}

/// What one request's speculation learned — how often the guesses were kept,
/// what a check cost, what a guess cost, and the γ it settled on — handed to
/// the next request on the same model and machines.
///
/// Each request used to learn from nothing: its first round guessed at the
/// configured length and γ moved [`GAMMA_STEP`] a round from there, so where
/// guessing does not pay every request spent its first few rounds (a second,
/// with a drafter on the processor) proving it again.
/// The median of a cost's last [`RecentMedian::WINDOW`] samples — what the
/// guess-count choice reads for the drafter's time per guess.
///
/// It was an average (0.7 old + 0.3 new), and ONE slow call moved it: on the
/// split rig (2026-09-30) a few 68-76 ms drafting calls among 12 ms ones
/// took it to 41-85 ms a guess, `best_gamma_for_check` then chose γ = 0, a
/// round that guesses nothing records no new cost, so the figure could not
/// recover for the rest of the request — and, remembered, for ten minutes.
/// A median ignores a few outliers either way.
#[derive(Debug, Clone, Default)]
pub struct RecentMedian {
    samples: std::collections::VecDeque<f64>,
}

impl RecentMedian {
    pub const WINDOW: usize = 8;

    /// Start from a remembered figure, if there is one.
    pub fn seeded(from: Option<f64>) -> Self {
        let mut m = Self::default();
        if let Some(v) = from {
            m.record(v);
        }
        m
    }

    pub fn record(&mut self, sample: f64) {
        if !sample.is_finite() {
            return;
        }
        if self.samples.len() == Self::WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }

    /// Under this share of the median, a sample starts the window over
    /// ([`Self::record_trusting_a_faster`]).
    pub const FASTER: f64 = 0.75;

    /// [`Self::record`] for a cost that runs slow by chance — a stall, a busy
    /// machine — and never fast, such as a plain decode step: a sample under
    /// [`Self::FASTER`] of the median says the figure is stale, and starts
    /// the window over. Recorded plainly, a slow spell's steps held a card's
    /// step at 31-36 ms against a real 13 until five fast ones had come
    /// (#428, 2026-11-08).
    pub fn record_trusting_a_faster(&mut self, sample: f64) {
        if self.median().is_some_and(|m| sample < m * Self::FASTER) {
            self.samples.clear();
        }
        self.record(sample);
    }

    /// Samples held, at most [`Self::WINDOW`].
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// The median (the lower middle of an even count), or `None` before any sample.
    pub fn median(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        Some(sorted[(sorted.len() - 1) / 2])
    }
}

/// The far end's own time for a streamed chunk at each of the stream's two
/// widths, read from the gap between two answers where the later chunk was
/// already waiting there (`dsd_stream::StreamWidth::note_arrival`). It is the
/// machines' figure, not the reply's, so it is remembered with the rest
/// ([`Learned`]).
#[derive(Debug, Clone, Default)]
pub struct FarPace {
    pub narrow: RecentMedian,
    pub wide: RecentMedian,
}

impl FarPace {
    pub fn at(&self, wide: bool) -> &RecentMedian {
        if wide {
            &self.wide
        } else {
            &self.narrow
        }
    }

    pub fn record(&mut self, wide: bool, ms: f64) {
        if wide {
            self.wide.record(ms);
        } else {
            self.narrow.record(ms);
        }
    }
}

#[derive(Debug, Clone)]
pub struct Learned {
    pub acceptance: AcceptanceEstimate,
    pub check: CheckCost,
    pub draft_ms_each: Option<f64>,
    pub far_pace: FarPace,
    pub gamma: u32,
    /// When it was learned — see [`steps_aside`].
    pub at: std::time::Instant,
}

/// How long a "guessing does not pay here" verdict stands before speculation
/// is tried again on the same model and machines — links and loads change.
pub const REPROBE_AFTER: std::time::Duration = std::time::Duration::from_secs(600);

/// Should speculation stay out of this request altogether? Yes when the last
/// request on the same model and machines settled on γ = 0 within
/// [`REPROBE_AFTER`]: entering anyway loads the drafter and has it read the
/// prompt before the first token — +0.3 s of time to first token on every
/// request of a near split (2026-09-29), and the drafter's memory held for
/// nothing — to run plain rounds the ordinary loop runs as well.
pub fn steps_aside(learned: &Learned, now: std::time::Instant) -> bool {
    learned.gamma == 0 && now.duration_since(learned.at) < REPROBE_AFTER
}

/// The most distinct (model, machines) pairs remembered; past it the memory
/// starts again rather than growing with every plan a node ever made.
const LEARNED_CAPACITY: usize = 64;

fn learned_store() -> &'static std::sync::Mutex<std::collections::HashMap<String, Learned>> {
    static STORE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Learned>>,
    > = std::sync::OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// What the last request on `key` learned, if any. `key` names the model and
/// the machines of the plan, in order — a check's cost is theirs.
pub fn recall(key: &str) -> Option<Learned> {
    learned_store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .cloned()
}

/// Keep what this request learned for the next one on `key`.
pub fn remember(key: String, learned: Learned) {
    let mut store = learned_store().lock().unwrap_or_else(|e| e.into_inner());
    if store.len() >= LEARNED_CAPACITY && !store.contains_key(&key) {
        store.clear();
    }
    store.insert(key, learned);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The story on the card (2026-11-08): the block drafter's rounds wrote
    /// ~1.9 tokens for ~30 ms where a plain step writes one in 13.4 — set
    /// aside; on code they wrote ~5 for ~30 ms — kept. A guesser with no
    /// record is tried; an alternative with none sets nothing aside.
    #[test]
    fn a_faster_step_starts_a_stale_figure_over() {
        let mut fresh = RecentMedian::default();
        for ms in [31.0, 36.0, 34.0] {
            fresh.record_trusting_a_faster(ms);
        }
        // 13.5 is under three quarters of 34: the figure starts from it,
        // where a plain record would keep 31 until more fast ones came.
        let mut plain = fresh.clone();
        plain.record(13.5);
        assert_eq!(plain.median(), Some(31.0));
        fresh.record_trusting_a_faster(13.5);
        assert_eq!(fresh.median(), Some(13.5));
        // A slow one never does: the median stands.
        fresh.record_trusting_a_faster(13.2);
        fresh.record_trusting_a_faster(60.0);
        assert_eq!(fresh.median(), Some(13.5));
    }

    #[test]
    fn a_guesser_is_set_aside_only_by_a_record_another_way_beats() {
        let plain = Some(1.0 / 13.4);
        let mut story = Delivered::default();
        for (tokens, ms) in [(1, 30.0), (3, 31.0), (1, 30.0), (2, 31.0)] {
            story.record(tokens, ms);
        }
        assert!(delivers_less(story.per_ms(), [plain]));
        let mut code = Delivered::default();
        for (tokens, ms) in [(6, 30.0), (4, 31.0), (5, 30.0)] {
            code.record(tokens, ms);
        }
        assert!(!delivers_less(code.per_ms(), [plain]));
        // Beaten by the head's record, not by the plain step.
        assert!(delivers_less(code.per_ms(), [plain, Some(0.2)]));
        assert!(!delivers_less(None, [plain, Some(0.2)]));
        assert!(!delivers_less(story.per_ms(), [None, None]));
        // A round sat out fades the record; it does not change its rate,
        // and the next round counts for more.
        let before = story.per_ms().unwrap();
        story.fade();
        assert!((story.per_ms().unwrap() - before).abs() < 1e-12);
        // A round with no cost recorded is no round.
        let mut none = Delivered::default();
        none.record(3, 0.0);
        none.record(3, f64::NAN);
        assert_eq!(none.per_ms(), None);
    }

    /// A check fitted only from checks, with the step priced on its own: a
    /// card's captured step of 7.7 ms against op-by-op checks of ~20 ms at
    /// any width — guessing pays only while nearly every guess is kept.
    #[test]
    fn a_check_dearer_than_a_step_is_bought_only_when_its_guesses_are_kept() {
        let mut check = CheckCost::default();
        for p in [2u32, 5, 8, 3, 8, 6] {
            check.record(p, 19.5 + 0.1 * f64::from(p));
        }
        let step = Some(7.7);
        assert_eq!(best_gamma_beside_a_step(0.5, step, &check, 7, 0.0), Some(0));
        assert_eq!(
            best_gamma_beside_a_step(0.95, step, &check, 7, 0.0),
            Some(7)
        );
        // A captured check of a few positions, nearly a step: guess at once —
        // four, where a fifth guess kept half the time adds less than its row.
        let mut captured = CheckCost::default();
        for p in [2u32, 8, 4, 8] {
            captured.record(p, 8.6 + 0.2 * f64::from(p));
        }
        assert_eq!(
            best_gamma_beside_a_step(0.5, step, &captured, 7, 0.0),
            Some(4)
        );
        // Checks of one width only, all as wide as the round may guess (a
        // request's first, Qwen3.5-4B on the processor): no slope yet, so a
        // narrower check is priced through the step — dearer than it is, and
        // still bought. Priced as the wide one, it was not, and nothing more
        // was ever timed.
        let mut one_width = CheckCost::default();
        one_width.record(11, 305.0);
        assert_eq!(
            best_gamma_beside_a_step(0.5, Some(95.0), &one_width, 10, 0.0),
            Some(1)
        );
        assert_eq!(
            one_width
                .predict_beside_a_step(2, 95.0)
                .map(|ms| ms.round()),
            Some(116.0)
        );
        // Once a second width is timed, the fitted line alone.
        one_width.record(5, 152.0);
        assert_eq!(
            one_width.predict_beside_a_step(2, 95.0),
            one_width.predict(2)
        );
        // A check that crosses to a peer is its fit's, whatever the widths.
        let mut remote = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(400),
        });
        remote.record(11, 420.0);
        assert_eq!(remote.predict_beside_a_step(2, 95.0), remote.predict(2));
        // Nothing timed yet: no answer, the caller explores.
        assert_eq!(best_gamma_beside_a_step(0.5, None, &check, 7, 0.0), None);
        assert_eq!(
            best_gamma_beside_a_step(0.5, step, &CheckCost::default(), 7, 0.0),
            None
        );
    }

    /// A guess the card makes on its own costs a card forward, and the count
    /// pays for it (2026-10-28): a 14B split's step of 150 ms, a check a few
    /// rows wider barely dearer (the processor reads its weights once for
    /// every row), a guess 20 ms. At the card's measured agreement (≈ 0.77)
    /// several guesses still pay; at a fifth of it none do — where free
    /// guesses would still buy one.
    #[test]
    fn guesses_that_cost_a_forward_each_are_bought_only_while_they_pay() {
        let mut check = CheckCost::default();
        for p in [2u32, 3, 4, 5, 6] {
            check.record(p, 150.0 + 6.0 * f64::from(p));
        }
        let step = Some(150.0);
        let paid = best_gamma_beside_a_step(0.77, step, &check, 7, 20.0).unwrap();
        assert!((3..=7).contains(&paid), "{paid}");
        assert_eq!(
            best_gamma_beside_a_step(0.2, step, &check, 7, 20.0),
            Some(0)
        );
        assert!(best_gamma_beside_a_step(0.2, step, &check, 7, 0.0).unwrap() >= 1);
        // Dearer guesses buy fewer of them.
        let dear = best_gamma_beside_a_step(0.77, step, &check, 7, 60.0).unwrap();
        assert!(dear < paid, "{dear} vs {paid}");
    }

    /// A block drafter pays once a round whatever it guesses (#428): priced
    /// that way it buys its block where the same cost charged per guess buys
    /// a few; free, the two agree; dear enough, it buys none.
    #[test]
    fn a_draft_paid_once_a_round_is_not_priced_per_guess() {
        let mut check = CheckCost::default();
        for p in [2u32, 4, 8, 12, 16] {
            check.record(p, 150.0 + 6.0 * f64::from(p));
        }
        let step = Some(150.0);
        let here = step.map(Step::Here);
        let round = best_gamma_beside_a_step_per_round(0.9, here, &check, 15, 40.0).unwrap();
        let each = best_gamma_beside_a_step(0.9, step, &check, 15, 40.0).unwrap();
        assert!(round > each, "{round} vs {each}");
        assert!(round >= 10, "{round}");
        assert_eq!(
            best_gamma_beside_a_step_per_round(0.9, here, &check, 15, 0.0),
            best_gamma_beside_a_step(0.9, step, &check, 15, 0.0)
        );
        assert_eq!(
            best_gamma_beside_a_step_per_round(0.3, here, &check, 15, 400.0),
            Some(0)
        );
    }

    /// A split's block drafter (#428 stage 3) checks every round as wide as
    /// its block, so its checks alone fit no slope. Its step is the one-token
    /// round over the same peers, and the line through it prices a peer's
    /// check — the rig's story (Qwen3.5-9B split over 130 ms, processors): a
    /// step of 302 ms, a 16-row check of 1,262, a draft of 247, ~1.1 kept a
    /// round (α ≈ 0.52). Priced by the flat fit — a 16-row check as cheap as a
    /// step — every round guessed 15, at 0.56× the speed without the drafter.
    #[test]
    fn a_step_timed_over_the_route_prices_a_peers_check_through_it() {
        let mut checks = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(130),
        });
        for _ in 0..3 {
            checks.record(16, 1_262.0);
        }
        let route = Some(Step::OverTheChecksRoute(302.0));
        assert_eq!(
            best_gamma_beside_a_step_per_round(0.52, route, &checks, 15, 247.0),
            Some(0)
        );
        // The fit alone, as before: the step priced as a check, and 15.
        let flat = Some(Step::OverTheChecksRoute(checks.predict(1).unwrap()));
        assert_eq!(
            best_gamma_beside_a_step_per_round(0.52, flat, &checks, 15, 247.0),
            Some(15)
        );
        // Where the guesses are kept (code, α ≈ 0.9), several pay — fewer
        // than the block: the line prices a narrower check below the widest.
        let kept = best_gamma_beside_a_step_per_round(0.9, route, &checks, 15, 150.0).unwrap();
        assert!((4..=14).contains(&kept), "{kept}");
        // A local step prices no peer's check: every width is the fitted
        // 16-row check, so it buys the whole block or nothing.
        assert_eq!(
            best_gamma_beside_a_step_per_round(0.9, Some(Step::Here(302.0)), &checks, 15, 150.0),
            Some(15)
        );
    }

    /// The recent estimate follows a reply that turns to copying, and one that
    /// checked nothing fades back to its prior; the whole-request one does not.
    #[test]
    fn a_recent_acceptance_follows_the_reply_and_fades_to_its_prior() {
        let mut recent = AcceptanceEstimate::recent();
        let mut whole = AcceptanceEstimate::new();
        for _ in 0..20 {
            recent.record(0, 7);
            whole.record(0, 7);
        }
        assert!(recent.alpha() < 0.15, "{}", recent.alpha());
        for _ in 0..3 {
            recent.record(7, 7);
            whole.record(7, 7);
        }
        assert!(recent.alpha() > 0.6, "copying again: {}", recent.alpha());
        assert!(whole.alpha() < 0.6, "{}", whole.alpha());
        let mut faded = AcceptanceEstimate::recent();
        for _ in 0..20 {
            faded.record(0, 7);
        }
        for _ in 0..60 {
            faded.fade();
        }
        assert!((faded.alpha() - 0.7).abs() < 0.05, "{}", faded.alpha());
        // `new` is unchanged: 7 of 10, then counts.
        let mut e = AcceptanceEstimate::new();
        assert!((e.alpha() - 0.7).abs() < 1e-12);
        e.record(3, 4);
        assert!((e.alpha() - 10.0 / 14.0).abs() < 1e-12);
    }

    /// Where guessing costs more than the round trips it saves, the controller
    /// stops guessing — the split of 2026-09-29: ~25 ms checks, a drafter on
    /// the processor at ~170 ms a guess, α ≈ 0.68.
    #[test]
    fn guessing_that_does_not_pay_goes_to_zero_and_comes_back_when_it_does() {
        let fast = settle(0.68, |p| 25.0 + 0.5 * f64::from(p), 170.0);
        assert_eq!(fast, 0, "a near link and a slow drafter: plain rounds");
        // From zero, a long round trip brings the guesses back (a plain round
        // still feeds the check's cost).
        let mut check = CheckCost::default();
        let mut g = 0;
        for _ in 0..10 {
            check.record(g + 1, 500.0);
            g = best_gamma_for_check(0.7, &check, 30.0, g, BEST_GAMMA_MAX);
        }
        assert!(g >= 2, "a 500 ms check with 30 ms drafts: {g}");
    }

    /// A streamed request walks no γ; what it remembers comes from the whole
    /// range at once. From the stream's default of 4 a near split must reach
    /// zero in ONE step — `best_gamma_for_check` moves at most `GAMMA_STEP` —
    /// and a long link must keep guessing.
    #[test]
    fn a_streamed_request_remembers_the_verdict_over_the_whole_range() {
        // Near: the 2026-09-29 split (25 ms checks, a processor drafter at 170 ms).
        let mut near = CheckCost::default();
        for p in [1, 2, 3, 3, 2, 1, 3] {
            near.record(p, 25.0 + 0.5 * f64::from(p));
        }
        assert_eq!(best_gamma_overall(0.68, &near, 170.0, 4, BEST_GAMMA_MAX), 0);
        assert!(
            best_gamma_for_check(0.68, &near, 170.0, 4, BEST_GAMMA_MAX) > 0,
            "the step-wise search cannot reach zero from 4 in one call — why this exists"
        );
        // Far: TH↔IT measured 2026-10-01 (checks ~330 ms fixed + ~22 ms a
        // position, 8 ms guesses on the card, α ≈ 0.68).
        let mut far = CheckCost::default();
        for p in [4, 4, 3, 4, 2, 4] {
            far.record(p, 330.0 + 22.0 * f64::from(p));
        }
        assert!(best_gamma_overall(0.68, &far, 8.0, 4, BEST_GAMMA_MAX) >= 2);
        // Nothing timed: the stream's own starting point, clamped.
        assert_eq!(
            best_gamma_overall(0.7, &CheckCost::default(), 8.0, 4, 16),
            4
        );
        assert_eq!(
            best_gamma_overall(0.7, &CheckCost::default(), 8.0, 40, 16),
            16
        );
    }

    #[test]
    fn what_a_request_learned_is_there_for_the_next_one() {
        let key = format!("m|test-{}", std::process::id());
        assert!(recall(&key).is_none());
        let mut check = CheckCost::default();
        check.record(2, 25.0);
        remember(
            key.clone(),
            Learned {
                acceptance: AcceptanceEstimate::new(),
                check,
                draft_ms_each: Some(170.0),
                far_pace: FarPace::default(),
                gamma: 0,
                at: std::time::Instant::now(),
            },
        );
        let got = recall(&key).expect("remembered");
        assert_eq!(got.gamma, 0);
        assert_eq!(got.draft_ms_each, Some(170.0));
        assert!(got.check.fit().is_some());
    }

    #[test]
    fn a_zero_verdict_keeps_speculation_out_until_it_is_worth_asking_again() {
        let t0 = std::time::Instant::now();
        let learned = |gamma| Learned {
            acceptance: AcceptanceEstimate::new(),
            check: CheckCost::default(),
            draft_ms_each: Some(170.0),
            far_pace: FarPace::default(),
            gamma,
            at: t0,
        };
        assert!(steps_aside(
            &learned(0),
            t0 + std::time::Duration::from_secs(5)
        ));
        assert!(
            !steps_aside(&learned(2), t0),
            "guessing that paid keeps its place"
        );
        assert!(
            !steps_aside(&learned(0), t0 + REPROBE_AFTER),
            "after a while the link may have changed: probe again"
        );
    }

    #[test]
    fn expected_tokens_follow_the_closed_form() {
        assert!((expected_tokens_per_round(0.0, 4) - 1.0).abs() < 1e-9);
        assert!((expected_tokens_per_round(0.5, 1) - 1.5).abs() < 1e-9);
        // α → 1 keeps every draft: γ + 1 tokens.
        assert!((expected_tokens_per_round(1.0, 8) - 9.0).abs() < 1e-3);
    }

    /// Where γ settles against a check costing `check_ms(positions)`, from 4.
    fn settle(alpha: f64, check_ms: impl Fn(u32) -> f64, draft_ms: f64) -> u32 {
        let mut check = CheckCost::default();
        let mut g = 4;
        for _ in 0..30 {
            check.record(g + 1, check_ms(g + 1));
            g = best_gamma_for_check(alpha, &check, draft_ms, g, BEST_GAMMA_MAX);
        }
        g
    }

    /// A long link wants long runs, a free round trip short ones — the whole point
    /// of measuring the costs instead of fixing γ. A check that costs the same at
    /// any length climbs there one step at a time.
    #[test]
    fn a_long_round_trip_buys_a_long_run_and_a_free_one_a_short_run() {
        let wan = settle(0.92, |_| 300.0, 25.0);
        assert!((10..=14).contains(&wan), "300 ms trip: {wan}");
        let lan = settle(0.92, |_| 5.0, 40.0);
        assert!(lan <= 2, "a 5 ms trip beside 40 ms drafts: {lan}");
        // Poor agreement shortens the run whatever the link.
        assert!(settle(0.5, |_| 300.0, 25.0) < wan);
    }

    /// The live case: a check on a processor, ~95 ms per position over a 230 ms
    /// round trip. From γ = 4 the controller explores up, sees the rounds get
    /// dearer, and settles short — never at the 14-16 the constant model chose.
    #[test]
    fn a_check_that_grows_with_its_positions_settles_on_a_short_run() {
        let true_cost = |positions: u32| 230.0 + 95.0 * f64::from(positions);
        let mut check = CheckCost::default();
        let mut g = 4;
        for _ in 0..30 {
            check.record(g + 1, true_cost(g + 1));
            g = best_gamma_for_check(0.9, &check, 20.0, g, BEST_GAMMA_MAX);
        }
        let (fixed, slope) = check.fit().unwrap();
        assert!(
            (slope - 95.0).abs() < 1.0 && (fixed - 230.0).abs() < 5.0,
            "{fixed} + {slope}x"
        );
        assert!((2..=7).contains(&g), "settled at {g}");
        // Read as a constant (the controller this replaced), the same first
        // round's cost climbs to a long run.
        assert!(settle(0.9, |_| true_cost(5), 20.0) >= 12);
    }

    /// A configured starting γ past the cap is brought inside it at once, with
    /// or without a measurement to go on.
    #[test]
    fn a_starting_gamma_past_the_cap_is_clamped() {
        assert_eq!(
            best_gamma_for_check(0.9, &CheckCost::default(), 10.0, 40, 16),
            16
        );
        let mut check = CheckCost::default();
        check.record(41, 300.0);
        assert!(best_gamma_for_check(0.99, &check, 1.0, 40, 16) <= 16);
        // Zero is a γ of its own now (a plain round), kept until a
        // measurement says otherwise.
        assert_eq!(
            best_gamma_for_check(0.9, &CheckCost::default(), 10.0, 0, 16),
            0
        );
    }

    #[test]
    fn gamma_moves_at_most_one_step_per_round() {
        // A dear check and cheap, good guesses: longer is better — one step.
        let mut dear = CheckCost::default();
        dear.record(5, 5000.0);
        assert_eq!(
            best_gamma_for_check(0.99, &dear, 1.0, 4, 16),
            4 + GAMMA_STEP
        );
        // A cheap check and dear, poor guesses: shorter is better — one step,
        // down to no guesses at all (a plain round) where none pays.
        let mut cheap = CheckCost::default();
        cheap.record(9, 5.0);
        assert_eq!(
            best_gamma_for_check(0.1, &cheap, 1000.0, 8, 16),
            8 - GAMMA_STEP
        );
        assert_eq!(best_gamma_for_check(0.1, &cheap, 1000.0, 1, 16), 0);
    }

    #[test]
    fn the_acceptance_estimate_counts_a_rejection_only_when_a_run_stopped_early() {
        let mut e = AcceptanceEstimate::new();
        for _ in 0..100 {
            e.record(4, 4); // every draft kept: no rejection
        }
        assert!(e.alpha() > 0.99);
        let mut e = AcceptanceEstimate::new();
        for _ in 0..100 {
            e.record(0, 4); // the first draft refused every time
        }
        assert!(e.alpha() < 0.1);
    }

    /// Two slow calls among fast ones do not make guessing look dear — the
    /// average they replaced went from 12 to 41 ms a guess on exactly that.
    #[test]
    fn a_few_slow_drafting_calls_do_not_move_the_draft_cost() {
        let mut cost = RecentMedian::seeded(Some(12.0));
        for x in [11.5, 70.0, 12.5, 76.0, 12.0] {
            cost.record(x);
        }
        let m = cost.median().unwrap();
        assert!((11.0..=13.0).contains(&m), "median {m}");
        // It does follow a lasting change.
        for _ in 0..RecentMedian::WINDOW {
            cost.record(30.0);
        }
        assert_eq!(cost.median(), Some(30.0));
        assert_eq!(RecentMedian::default().median(), None);
    }

    /// The streamed check of the 12h rig (2026-10-12): 1-2 rows a check at
    /// ~35 ms + 10 ms a row, then ONE of 3 rows that waited 4.5 s to be sent.
    /// Fitted, it made the line 0 + ~2 s a position and the stream's verdict
    /// zero guesses — remembered for the next request too.
    #[test]
    fn one_stalled_check_does_not_end_the_guessing() {
        let rows = [1, 2, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1];
        let run = |hold: bool| {
            let mut check = CheckCost::default();
            for p in rows {
                check.record_with(p, 35.0 + 10.0 * f64::from(p), hold);
            }
            check.record_with(3, 4524.0, hold);
            check
        };
        let kept = run(false);
        assert_eq!(
            best_gamma_overall(0.622, &kept, 7.2, 3, BEST_GAMMA_MAX),
            0,
            "fitting the stall is what the rig saw"
        );
        assert_eq!(kept.held_back(), 0);
        let held = run(true);
        assert_eq!(held.held_back(), 1);
        let (fixed, slope) = held.fit().unwrap();
        assert!(fixed > 30.0 && slope < 20.0, "{fixed} + {slope}x");
        assert!(best_gamma_overall(0.622, &held, 7.2, 3, BEST_GAMMA_MAX) > 0);
        // The next normal round drops it.
        let mut after = held.clone();
        after.record_with(2, 55.0, true);
        assert!(after.held.is_none());
        assert!(best_gamma_overall(0.622, &after, 7.2, 3, BEST_GAMMA_MAX) > 0);
    }

    #[test]
    fn a_stalled_check_fit_starts_over_at_the_next_fast_check() {
        let mut fit = CheckCost::for_a_plan(CheckReach::Here);
        for _ in 0..3 {
            fit.record(2, 19.0);
        }
        // Two stalled checks running: the hold fits both.
        fit.record(2, 1000.0);
        fit.record(2, 1000.0);
        assert!(fit.predict(2).unwrap() > 400.0);

        // Recorded plainly, a fast check leaves the stall in the price.
        let mut plain = fit.clone();
        plain.record(2, 19.0);
        assert!(plain.predict(2).unwrap() > 300.0);

        // Trusting a faster check, the price is that check again.
        let mut trusting = fit.clone();
        trusting.record_trusting_a_faster(2, 19.0);
        assert!((trusting.predict(2).unwrap() - 19.0).abs() < 1e-9);
        assert_eq!(trusting.started_over(), 1);

        // A check a little under the line is noise, not a stale line.
        trusting.record_trusting_a_faster(2, 17.0);
        assert_eq!(trusting.started_over(), 1);
    }

    /// The first request of a fresh node on the real TH↔AU link (2026-10-23,
    /// `realdelay.sh` arm 2): three streamed checks, the stall second — too
    /// early for the hold — fitted 12.4 ms + 393.1 a position (these points
    /// give 12.9 + 393.1), and the zero it remembered sent the next two
    /// replies to the n-gram loop at ~2.4 tok/s. The plan's round-trip reading
    /// was then 757 ms, twice the link's 380, so the cheapest check (406) is
    /// the floor.
    #[test]
    fn a_check_is_never_fitted_below_the_round_trip_it_crossed() {
        let peer = |ms: u32| CheckReach::Peer {
            round_trip_ms: Some(ms),
        };
        let fitted = |reach: CheckReach| {
            let mut check = CheckCost::for_a_plan(reach);
            for (rows, ms) in [(3, 771.0), (3, 1529.0), (1, 406.0)] {
                check.record_with(rows, ms, true);
            }
            check
        };
        let free = fitted(CheckReach::Here);
        let (fixed, slope) = free.fit().unwrap();
        assert!(fixed < 20.0 && slope > 380.0, "{fixed} + {slope}x");
        assert!(!free.fit_is_floored());
        assert_eq!(
            best_gamma_overall(0.706, &free, 8.6, 4, BEST_GAMMA_MAX),
            0,
            "the free line is what the request remembered"
        );

        let floored = fitted(peer(757));
        assert_eq!(
            floored.floor_ms(),
            Some(406.0),
            "capped by the cheapest check"
        );
        let (fixed, slope) = floored.fit().unwrap();
        assert_eq!(fixed, 406.0);
        assert!((200.0..300.0).contains(&slope), "{slope}");
        assert!(floored.fit_is_floored());
        assert!(best_gamma_overall(0.706, &floored, 8.6, 4, BEST_GAMMA_MAX) > 0);

        // The link's own reading floors it the same way.
        let at_the_link = fitted(peer(380));
        assert_eq!(at_the_link.fit().unwrap().0, 380.0);
        assert!(best_gamma_overall(0.706, &at_the_link, 8.6, 4, BEST_GAMMA_MAX) > 0);

        // A remembered fit takes the new request's reading.
        assert_eq!(free.on_a_plan(peer(380)).floor_ms(), Some(380.0));
    }

    /// A fresh node's first request reached its peer before any round trip to
    /// it was read (2026-11-01, `deadwait1101` arm 9: `farthest_round_trip_ms=None`,
    /// `check_floor_ms=None`, 0 ms + 440.5 a position, γ = 0 remembered, the
    /// next two replies at 3.5 and 4.3 tok/s). Still a peer: its checks are
    /// floored by the cheapest one timed, and guessing goes on.
    #[test]
    fn a_check_to_a_peer_not_yet_measured_is_floored_by_its_cheapest_check() {
        let unmeasured = CheckReach::Peer {
            round_trip_ms: None,
        };
        let mut check = CheckCost::for_a_plan(unmeasured);
        assert_eq!(check.floor_ms(), None, "nothing timed yet");
        for (rows, ms) in [(3, 771.0), (3, 1529.0), (1, 406.0)] {
            check.record_with(rows, ms, true);
        }
        assert_eq!(check.floor_ms(), Some(406.0));
        let (fixed, slope) = check.fit().unwrap();
        assert_eq!(fixed, 406.0);
        assert!((200.0..300.0).contains(&slope), "{slope}");
        assert!(check.fit_is_floored());
        assert!(best_gamma_overall(0.706, &check, 8.6, 4, BEST_GAMMA_MAX) > 0);

        // A fit remembered from such a request, on a plan now measured, takes
        // the reading.
        let measured = check.on_a_plan(CheckReach::Peer {
            round_trip_ms: Some(380),
        });
        assert_eq!(measured.floor_ms(), Some(380.0));
    }

    /// A check that crosses to a peer is priced by its fit alone, measured or
    /// not — never through this computer's own step, which prices a LOCAL
    /// check (`predict_beside_a_step`).
    #[test]
    fn a_check_to_any_peer_is_never_priced_through_the_local_step() {
        let checks = |reach: CheckReach| {
            let mut check = CheckCost::for_a_plan(reach);
            for _ in 0..3 {
                check.record_with(4, 450.0, true);
            }
            check
        };
        let here = checks(CheckReach::Here);
        let unmeasured = checks(CheckReach::Peer {
            round_trip_ms: None,
        });
        assert!(
            here.predict_beside_a_step(2, 20.0).unwrap() < 450.0,
            "through the step"
        );
        assert_eq!(
            unmeasured.predict_beside_a_step(2, 20.0),
            unmeasured.predict(2)
        );
    }

    /// Where the line already starts above the round trip, the floor changes
    /// nothing: a far node checking on its processor, 405 ms + 95 a position
    /// over a 380 ms link.
    #[test]
    fn a_line_above_the_round_trip_is_left_alone() {
        let mut floored = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(380),
        });
        let mut free = CheckCost::for_a_plan(CheckReach::Here);
        for rows in [1, 3, 5, 2, 4, 1, 3] {
            let ms = 405.0 + 95.0 * f64::from(rows);
            floored.record_with(rows, ms, true);
            free.record_with(rows, ms, true);
        }
        assert_eq!(floored.fit(), free.fit());
        assert!(!floored.fit_is_floored());
        let (fixed, slope) = floored.fit().unwrap();
        assert!((fixed - 405.0).abs() < 1e-6 && (slope - 95.0).abs() < 1e-6);
    }

    /// A cost that really changed is learned one round late, not never.
    #[test]
    fn a_lasting_slowdown_is_learned_one_round_late() {
        let mut check = CheckCost::default();
        for p in [4, 3, 4, 2, 4, 3, 4, 4] {
            check.record_with(p, 35.0 + 10.0 * f64::from(p), true);
        }
        let slow = |p: u32| 10.0 * (35.0 + 10.0 * f64::from(p));
        check.record_with(4, slow(4), true);
        assert!(check.held.is_some(), "one slow round could be a stall");
        let before = check.predict(4).unwrap();
        check.record_with(3, slow(3), true);
        assert!(check.held.is_none());
        assert!(
            check.predict(4).unwrap() > 4.0 * before,
            "both slow rounds fitted: {before} -> {}",
            check.predict(4).unwrap()
        );
    }

    /// A long check on a processor costs several times a short one — never a
    /// stall. 25 ms + 95 ms a position: 3.4× more at 4 positions than at 1,
    /// met first by a line that has only seen 1-position checks (no slope yet),
    /// then alternating.
    #[test]
    fn a_check_that_costs_more_for_more_positions_is_never_held() {
        let mut check = CheckCost::default();
        for i in 0..20 {
            let p = if i < 6 || i % 2 == 0 { 1 } else { 4 };
            check.record_with(p, 25.0 + 95.0 * f64::from(p), true);
            assert!(check.held.is_none(), "round {i} held");
        }
        let (fixed, slope) = check.fit().unwrap();
        assert!(
            (fixed - 25.0).abs() < 1.0 && (slope - 95.0).abs() < 1.0,
            "{fixed} + {slope}x"
        );
    }

    /// A stream that sends one width learns nothing about a row's price —
    /// the fit's 0 slope is a default, not a measurement — and a width left
    /// unsent is forgotten, so the stream tries it again.
    #[test]
    fn a_rows_price_is_measured_only_across_two_widths_and_then_forgotten() {
        let mut check = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(420),
        });
        assert!(!check.slope_is_measured(), "an empty fit");
        for _ in 0..4 {
            check.record_with(3, 1250.0, false);
        }
        assert!(!check.slope_is_measured(), "one width only");
        check.record_with(5, 1400.0, false);
        assert!(check.slope_is_measured(), "a check of a second width");
        let (_, slope) = check.fit().unwrap();
        assert!((slope - 75.0).abs() < 1.0, "{slope}");
        for _ in 0..12 {
            check.record_with(5, 1400.0, false);
        }
        assert!(
            !check.slope_is_measured(),
            "twelve checks of one width later, the other is forgotten"
        );
    }

    /// A reply that goes word by word for a while does not make the rows of
    /// its next check free: the price is the one last measured, until two
    /// widths measure another (#763).
    #[test]
    fn a_tree_is_priced_by_the_last_row_measured() {
        let near = CheckReach::Peer {
            round_trip_ms: Some(1),
        };
        let mut check = CheckCost::for_a_plan(near);
        assert_eq!(check.fit_for_rows(), None);
        let word_by_word = |check: &mut CheckCost, step_ms: f64| {
            for _ in 0..20 {
                check.record_with(1, step_ms, false);
            }
        };
        word_by_word(&mut check, 50.0);
        assert!(!check.row_was_priced(), "one width shows no row's price");
        assert_eq!(check.fit_for_rows(), check.fit());
        check.record_with(3, 70.0, false);
        assert!(check.row_was_priced());
        word_by_word(&mut check, 50.0);
        assert_eq!(check.fit().unwrap().1, 0.0, "the fit forgets");
        let (fixed, row) = check.fit_for_rows().unwrap();
        assert!((row - 10.0).abs() < 0.5, "{row}");
        assert!((fixed - 40.0).abs() < 0.6, "{fixed}");
        // The fixed part goes on being learned, never under the round trip.
        word_by_word(&mut check, 80.0);
        let (fixed, row) = check.fit_for_rows().unwrap();
        assert!((fixed + row - 80.0).abs() < 1.0, "{fixed} + {row}");
        word_by_word(&mut check, 5.0);
        assert_eq!(check.fit_for_rows().unwrap().0, 1.0);
        // Two widths measure it anew.
        check.record_with(5, 17.0, false);
        assert!(check.fit_for_rows().unwrap().1 < 4.0);
    }

    /// A card's check costs what its width's recorded graph costs — a step
    /// function (the matmul kernel changes at 4 rows), not a line — so a
    /// width timed here is priced at its own median. One line through narrow
    /// and wide checks priced the guess head's narrow ones from the block
    /// drafter's wide ones (#428, 2026-11-08).
    #[test]
    fn a_width_timed_here_is_priced_at_its_own_cost() {
        let record = |check: &mut CheckCost| {
            for _ in 0..4 {
                check.record_with(3, 12.0, true);
                check.record_with(16, 20.0, true);
                check.record_with(4, 20.0, true);
            }
        };
        let mut here = CheckCost::for_a_plan(CheckReach::Here);
        record(&mut here);
        let line = here.predict(3).unwrap();
        assert!(
            line > 15.0,
            "the line prices the narrow check from the wide ones: {line}"
        );
        assert_eq!(here.predict_beside_a_step(3, 10.0), Some(12.0));
        assert_eq!(here.predict_beside_a_step(16, 10.0), Some(20.0));
        assert_eq!(here.width_prices(), vec![(3, 12.0), (4, 20.0), (16, 20.0)]);
        // A width timed once is still the line's.
        here.record_with(8, 20.0, true);
        assert_eq!(here.width_price(8), None);
        // A stall held back is no width's sample.
        here.record_with(3, 200.0, true);
        assert_eq!(here.width_price(3), Some(12.0));

        // A check that crosses to a peer is pooled by the line.
        let mut far = CheckCost::for_a_plan(CheckReach::Peer {
            round_trip_ms: Some(1),
        });
        record(&mut far);
        assert_eq!(far.width_price(3), None);
        assert_eq!(far.predict_beside_a_step(3, 10.0), far.predict(3));
    }

    /// Kept is the run of guesses the reply's tokens follow, read across
    /// rounds, as a check would have kept them.
    #[test]
    fn a_shadow_keeps_the_run_the_reply_follows() {
        // Drafted beside the token at position 10: its first guess is at 11.
        let shadow = |guesses: &[u32]| BlockShadow {
            from: 11,
            guesses: guesses.to_vec(),
            followed: 0,
            draft_ms: 80.0,
        };
        let mut s = shadow(&[5, 6, 7]);
        // A plain step commits only the token it was given: nothing to judge.
        assert_eq!(s.follow(10, &[9]), None);
        // The head's round commits 9 then 5: one followed, not yet decided.
        assert_eq!(s.follow(10, &[9, 5]), None);
        // The next round commits 6 then 8 where 7 was guessed.
        assert_eq!(s.follow(12, &[6, 8]), Some(2));

        let mut s = shadow(&[5, 6]);
        assert_eq!(s.follow(10, &[9, 5, 6, 4]), Some(2), "every guess followed");

        let mut s = shadow(&[5, 6]);
        assert_eq!(s.follow(10, &[9, 4]), Some(0), "the first guess missed");
    }

    /// With no depth seen, the curve is the one-α curve, at every count.
    #[test]
    fn a_depth_curve_with_no_depth_seen_is_the_one_alpha_curve() {
        let fresh = DepthAcceptance::recent();
        for g in 0..=15 {
            let one = expected_tokens_per_round(fresh.alpha(), g);
            assert!((fresh.expected_tokens(g) - one).abs() < 1e-9, "γ = {g}");
        }
    }

    /// A block that is on the reply's track keeps its whole block, and off
    /// it keeps nothing: one α from those rounds (15 of 16 trials kept)
    /// prices four guesses at ~4.4 tokens and fifteen at ~10, where the
    /// rounds wrote 3 and 8.5. The depth curve follows the rounds.
    #[test]
    fn a_depth_curve_prices_a_run_that_is_kept_whole_or_not_at_all() {
        let mut depth = DepthAcceptance::recent();
        for i in 0..40 {
            if i % 2 == 0 {
                depth.record(15, 15);
            } else {
                depth.record(0, 15);
            }
        }
        let one_alpha = |g| expected_tokens_per_round(depth.alpha(), g);
        for (g, written) in [(4, 3.0), (15, 8.5)] {
            let by_depth = depth.expected_tokens(g);
            assert!(
                (by_depth - written).abs() < 0.5,
                "γ = {g}: {by_depth:.2} against {written}"
            );
            assert!(
                (by_depth - written).abs() < (one_alpha(g) - written).abs(),
                "γ = {g}: one α {:.2} is nearer {written} than the curve {by_depth:.2}",
                one_alpha(g)
            );
        }
    }

    /// A round that stopped at a depth counts there; one kept whole counts
    /// only as far as it reached, never as a stop past it.
    #[test]
    fn a_round_kept_whole_is_never_counted_as_a_stop() {
        let mut depth = DepthAcceptance::recent();
        for _ in 0..30 {
            depth.record(3, 3);
        }
        // Depths 1-3 always kept; depth 4 never seen: the curve's step there
        // is the pooled α's, not a stop.
        let three = depth.expected_tokens(3);
        assert!(three > 3.8, "three always-kept guesses price {three:.2}");
        let step4 = depth.expected_tokens(4) - three;
        assert!(step4 > 0.8, "the unseen fourth adds {step4:.2}");
    }
}
