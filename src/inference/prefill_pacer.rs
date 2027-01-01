//! Adaptive sizing for the chunked-prefill quantum.
//!
//! Chunked prefill exists so a long admission cannot stall the decode slots
//! already running: each tick advances every `Prefilling` slot by at most one
//! chunk before the batched decode runs. `slot_table.rs` states the guarantee
//! as "a long admission can no longer block decode for more than
//! `prefill_chunk_tokens` of compute", and that holds exactly as written.
//!
//! **The trap is the unit.** The bound is expressed in *tokens of compute*, and
//! a token is not a fixed amount of time — 128 prompt tokens is milliseconds on
//! a GPU and 45–59 seconds on a modest CPU (measured 2026-07-28, gotcha #191).
//! On the slow machine the per-tick bound is honoured while a co-scheduled slot
//! decodes **one token per tick** for the whole of the long prefill: 8 tokens in
//! 5.5 minutes beside a 3 968-token prompt, which a client reasonably reads as a
//! hang.
//!
//! So the quantum is sized here from *measured wall time* instead: keep an EWMA
//! of ms-per-prompt-token and pick the token count that lands near
//! `target_ms`. That self-calibrates across a GPU and a CPU node instead of
//! asking an operator to pick a number whose meaning depends on their hardware.
//!
//! Two properties worth not undoing:
//!
//! - **Only paces when it would matter.** With a single slot in the table there
//!   is nobody to starve, so the full configured chunk is used and throughput is
//!   untouched. Smaller chunks mean more `forward` calls over the same total
//!   work, so shrinking unconditionally would slow every solo long prompt to buy
//!   fairness nobody needed.
//! - **A floor, because the trade is bounded.** On a machine slow enough that
//!   even one token overruns `target_ms`, no chunk size meets the target and
//!   driving it to 1 would pay maximum per-call overhead for the last sliver of
//!   responsiveness. `MIN_CHUNK_TOKENS` stops there and the target is simply not
//!   met — the honest outcome (`PrefillPacer::meeting_target`, which the tests
//!   read).

use std::time::Duration;

/// Smallest quantum the pacer will choose. Below this, per-call overhead
/// dominates: the same prompt is split into 16x more `forward` invocations for
/// a share of a second's extra responsiveness.
pub const MIN_CHUNK_TOKENS: usize = 8;

/// The fewest prompt tokens one forward reads on a model that runs ENTIRELY on
/// the card, whatever `inference.prefill_chunk_tokens` says.
///
/// That setting's default (128) was sized for the processor, where 128 tokens
/// can take seconds (gotcha #191). On the card 128 is milliseconds, and a
/// prompt read 128 at a time repeats every per-forward cost and hands each
/// quantized matmul too few rows to fill the card: measured 2026-09-28 on an
/// RTX 3070 Laptop, Llama-3.1-8B, one prompt alone — 742 → 856 tok/s at 512
/// (1,835 tokens) and 740 → 852 (3,035), replies byte-identical; 1,024 added
/// ~1% more. 512 is also llama.cpp's default `n_ubatch`, and it is where the
/// f16 tensor-core matmul (≥ 64 rows, vendored `quantized/cuda.rs`) amortises
/// its per-chunk weight dequantization.
pub const CARD_CHUNK_TOKENS: usize = 512;

/// The most prompt tokens one forward of a split that copies its weights to
/// the card may read, however much room the card has (#138 (1e)). Past it a
/// forward's copies are a small share of its time: llama.cpp users with
/// experts in RAM report prompt speed rising to `-ub` 8192 (380 → 2,091 tok/s
/// on an RTX 3090), but each step past 4096 halves an already small share,
/// and the card's room is the limit long before it on the cards we measure.
pub const COPIED_CHUNK_MAX_TOKENS: usize = 4096;

/// The prompt forward a mixture placed by use is left room for beside a full
/// conversation (`process_pool::expert_banks_for_card`, #829): each forward
/// copies every layer's picked experts, as much for 512 tokens as for these.
/// KTransformers copies whole layers for a prompt from about this length on.
pub const WIDE_PROMPT_TOKENS: usize = 2048;

/// The fewest prompt tokens one forward reads where a Mac's graphics read them
/// (`inference::apple_graphics`, #1).
///
/// A forward's every product and attention is a command of its own there, with a
/// copy in, a wait and a check, and an attention takes the whole cache along: at
/// 128 rows that is paid four times as often. Measured on GitHub's virtual M1,
/// best of two or three (run 53099681486): Llama 3.2 3B read 841 tokens in 21.2 s
/// at 128, 13.7 at 256, 10.4 at 512; 2,246 in 29.7, 22.3, 19.6, and 19.4 at
/// 1,024, with the same words. llama.cpp reads 512 a forward on every backend
/// (`n_ubatch`), mlx-lm 2,048 (`DEFAULT_PREFILL_STEP_SIZE`). What ends a long
/// prompt on a Mac is ONE command that keeps the screen waiting (mlx #3658), not
/// the forward, and a command here never holds more than one product.
pub const MAC_CHUNK_TOKENS: usize = 512;

/// What reads a prompt's heavy work on a model — `SplitModel::prompt_reader`'s
/// answer, and what [`prompt_chunk_ceiling`] sizes a forward by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptReader {
    /// The processor, or a split part of which reads on it: the configured
    /// ceiling — 512 tokens there can be tens of seconds (gotcha #191).
    Processor,
    /// The processor of a Mac whose graphics read this model's prompts
    /// (`apple_graphics::Graphics::reads_prompts`).
    MacGraphics,
    /// A card holding every layer.
    Card,
    /// A card/processor split whose processor-held layers copy their weights
    /// to the card for every forward (#138 (1)-(1d)): a forward of `t` tokens
    /// re-copies all of them, so fewer, larger forwards copy less.
    /// `room_tokens` is what the card has room for, as
    /// `SplitModel::prompt_reader` measured it.
    CardCopyingWeights { room_tokens: usize },
}

impl PromptReader {
    /// What reads, now, the prompts of layers this worker keeps off a card.
    pub(crate) fn off_the_card_now() -> Self {
        #[cfg(target_os = "macos")]
        if crate::inference::apple_graphics::read_prompts_now() {
            return Self::MacGraphics;
        }
        Self::Processor
    }

    /// The same before that is known: a Mac's graphics open beside the load and
    /// may be given up in the middle of a reply, so what a cache must hold is
    /// planned for the wider of the two.
    pub(crate) fn off_the_card() -> Self {
        #[cfg(target_os = "macos")]
        if crate::inference::apple_graphics::may_read_prompts() {
            return Self::MacGraphics;
        }
        Self::Processor
    }
}

/// The most prompt tokens one forward may read: `configured`, raised to
/// [`CARD_CHUNK_TOKENS`] on a card, to [`MAC_CHUNK_TOKENS`] on a Mac's
/// graphics, and on a split copying its weights to the card to the tokens the
/// card has room for, up to [`COPIED_CHUNK_MAX_TOKENS`] (never below [`CARD_CHUNK_TOKENS`], the size
/// such a split read at before it was measured). A larger configured ceiling
/// is the operator's and stands.
///
/// The ONE answer for every prompt pass — the batched table's solo prompt
/// ([`PrefillPacer::chunk_size_for`]), a pipeline segment's prompt pass
/// (`SplitModel::forward_prompt_in_chunks`) and the drafter's.
pub fn prompt_chunk_ceiling(configured: usize, reader: PromptReader) -> usize {
    match reader {
        PromptReader::Processor => configured,
        PromptReader::MacGraphics => configured.max(MAC_CHUNK_TOKENS),
        PromptReader::Card => configured.max(CARD_CHUNK_TOKENS),
        PromptReader::CardCopyingWeights { room_tokens } => {
            configured.max(room_tokens.clamp(CARD_CHUNK_TOKENS, COPIED_CHUNK_MAX_TOKENS))
        }
    }
}

/// The widest forward a worker reading prompts as `reader` takes, with
/// `configured` as `inference.prefill_chunk_tokens` (0: a prompt in ONE
/// forward, as long as `context`) — what a sliding-window layer's cache must
/// hold beside its window (`kv_budget::KvGrowth::widened_to`, FUTURE_WORK #281).
/// The ONE answer for the worker's budget (`SplitModel::widest_prompt_forward`)
/// and every estimate before a load (`kv_budget::KvPrice::reading`).
pub fn widest_prompt_forward(configured: usize, reader: PromptReader, context: usize) -> usize {
    match configured {
        0 => context,
        configured => prompt_chunk_ceiling(configured, reader),
    }
}

/// Weight of each new observation in the ms-per-token EWMA. Deliberately
/// sluggish: prompt-token cost climbs with `index_pos` (attention is quadratic
/// in context), so a single late chunk should nudge the estimate rather than
/// redefine it.
const EWMA_ALPHA: f64 = 0.3;

/// A shrink must bring tick time below this fraction of the previous tick to
/// count as having worked. Above it, the reduction is within noise of "no
/// change" and the machine's cost is dominated by fixed per-call overhead
/// rather than per-token work.
const SHRINK_MUST_BEAT: f64 = 0.9;

/// A shrink is judged only against a chunk at least this many times its size.
/// Where cost is proportional to tokens halving the chunk halves the step,
/// far past [`SHRINK_MUST_BEAT`]; the token or two the estimate drifts by from
/// step to step saves a few percent, which a step's noise hides. Judged by
/// itself such a drift switched pacing off for good (2026-12-19, FUTURE_WORK
/// #632: 22 → 21 tokens took longer, and every chunk after was the whole 128).
const SHRINK_JUDGED_AT: usize = 2;

/// Where a worker reads its prompts, as the pacer's latch needs it (#632):
/// the one place a step's fixed cost can outweigh its tokens is the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOn {
    /// A card reads the prompt's heavy work (`SplitModel::reads_prompts_on_card`):
    /// a forward's fixed cost can make 8 tokens cost what 128 do, so a shrink
    /// that bought nothing switches pacing off.
    Card,
    /// The processor: a prompt token's cost is its own work (gotcha #191), and
    /// it climbs with the token's position, so a smaller chunk further into
    /// the prompt can take longer for that reason alone. A shrink here is never
    /// judged; [`MIN_CHUNK_TOKENS`] bounds what a forward's own cost can add.
    Processor,
}

/// The A/B switch for #632: `SWARMLLM_PREFILL_LATCH=pair` judges every shrink
/// against the step before it, wherever the prompt is read, as before.
fn latch_judges_pairs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PREFILL_LATCH").as_deref() == Ok("pair"))
}

/// Chooses the chunked-prefill quantum from measured wall time.
///
/// Construct one per worker (the cost of a prompt token is a property of the
/// machine and the loaded model, both fixed for a worker's lifetime).
#[derive(Debug)]
pub struct PrefillPacer {
    /// Configured ceiling — `inference.prefill_chunk_tokens`. Also the value
    /// used verbatim whenever no other slot could be starved.
    max_tokens: usize,
    /// Wall-time budget for one tick's prefill work while slots are shared.
    target_ms: u64,
    /// EWMA of milliseconds per prompt token; `None` until the first
    /// observation, when `max_tokens` is used as the opening guess.
    ms_per_token: Option<f64>,
    /// The observation a shrink is judged against, as (tokens, elapsed_ms):
    /// the largest chunk seen since the last judgement ([`SHRINK_JUDGED_AT`]).
    reference: Option<(usize, f64)>,
    /// Set once shrinking has been shown NOT to reduce tick time on this
    /// machine. See [`Self::observe`].
    shrink_ineffective: bool,
}

impl PrefillPacer {
    pub fn new(max_tokens: usize, target_ms: u64) -> Self {
        Self {
            max_tokens: max_tokens.max(1),
            target_ms: target_ms.max(1),
            ms_per_token: None,
            reference: None,
            shrink_ineffective: false,
        }
    }

    /// The quantum to use for this tick.
    ///
    /// `sharing` is whether any OTHER slot is waiting on this tick — i.e.
    /// whether shrinking the chunk buys anyone anything. Pass the count of
    /// active slots via [`Self::is_sharing`] rather than deriving it here, so
    /// the caller's definition of "active" stays the single one.
    pub fn chunk_size(&self, sharing: bool) -> usize {
        if !sharing || self.shrink_ineffective {
            return self.max_tokens;
        }
        match self.ms_per_token {
            // No measurement yet: start at the ceiling. The first chunk pays the
            // un-paced cost once, which is also what produces the measurement.
            None => self.max_tokens,
            Some(ms) if ms <= 0.0 => self.max_tokens,
            Some(ms) => {
                let budgeted = (self.target_ms as f64 / ms).floor() as usize;
                budgeted.clamp(MIN_CHUNK_TOKENS.min(self.max_tokens), self.max_tokens)
            }
        }
    }

    /// [`Self::chunk_size`] for a model that may read its prompts on the card:
    /// a prompt with nobody waiting on the tick reads at
    /// [`prompt_chunk_ceiling`], `reader` asked only then (it may read the
    /// card); while slots share the tick the pacer's own choice stands, since
    /// a larger chunk there is a longer stall for every chat decoding beside it.
    pub fn chunk_size_for(&self, sharing: bool, reader: impl FnOnce() -> PromptReader) -> usize {
        if sharing {
            self.chunk_size(true)
        } else {
            prompt_chunk_ceiling(self.max_tokens, reader())
        }
    }

    /// Record how long a chunk of `tokens` prompt tokens actually took, read on
    /// `read_on` — REQUIRED: whether a shrink may be judged at all ([`ReadOn`]).
    ///
    /// Ignores empty or zero-duration observations: a zero would drive
    /// ms-per-token to 0 and re-inflate the quantum to the ceiling on the next
    /// tick, which is the oscillation this is meant to damp.
    pub fn observe(&mut self, tokens: usize, elapsed: Duration, read_on: ReadOn) {
        if tokens == 0 {
            return;
        }
        let total_ms = elapsed.as_secs_f64() * 1000.0;
        let ms = total_ms / tokens as f64;
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }

        // **Does shrinking actually buy anything on this machine?**
        //
        // The whole model above assumes tick time is proportional to tokens.
        // On a GPU it is not: a forward pass is dominated by fixed per-call
        // cost, so an 8-token chunk costs nearly what a 128-token chunk does.
        // Measured on an RTX 3070 (2026-07-28): 128 tokens/tick ≈ 130ms
        // (1.0 ms/token) but 8 tokens/tick ≈ 790ms (99 ms/token).
        //
        // Left unchecked that is a feedback loop pointing the wrong way —
        // dividing a near-constant tick time by fewer tokens *raises* the
        // apparent ms-per-token, which shrinks the chunk further, which raises
        // it again, pinning the quantum at the floor while making every tick
        // slower than doing nothing. It made the co-scheduled request WORSE,
        // which is the opposite of the point.
        //
        // So: where the card reads the prompt, if a chunk at most half the
        // reference's size did not make the step meaningfully cheaper, stop
        // pacing on this worker. The check is one-way and permanent for the
        // worker's life — a machine's cost structure does not change, and
        // re-probing would re-enter the loop it exists to break. A smaller
        // shrink is not judged ([`SHRINK_JUDGED_AT`]): its saving is inside a
        // step's noise. The reference is the largest chunk since the last
        // judgement, not the previous step, so a slide of small shrinks is
        // judged once it adds up to a halving. On the processor nothing is
        // judged ([`ReadOn::Processor`]): the chunks slide down as a prompt's
        // later tokens cost more, and a halving deep in the prompt took longer
        // than the chunk at its start (2026-12-19, #632: 42 tokens at 0 in
        // 0.19 s, 17 at 174 in 0.49 s).
        let pairs = latch_judges_pairs();
        let judged_here = pairs || read_on == ReadOn::Card;
        let judged_size = |ref_tokens: usize| {
            if pairs {
                tokens < ref_tokens
            } else {
                tokens.saturating_mul(SHRINK_JUDGED_AT) <= ref_tokens
            }
        };
        match self.reference {
            Some((ref_tokens, ref_ms)) if judged_here && judged_size(ref_tokens) => {
                if total_ms > ref_ms * SHRINK_MUST_BEAT && !self.shrink_ineffective {
                    self.shrink_ineffective = true;
                    tracing::info!(
                        tokens,
                        ms = %format_args!("{total_ms:.0}"),
                        reference_tokens = ref_tokens,
                        reference_ms = %format_args!("{ref_ms:.0}"),
                        "DIAG: prompt chunks are no longer shrunk beside other replies on this worker — a chunk half the size did not make a step cheaper on the card (#632)"
                    );
                }
                self.reference = Some((tokens, total_ms));
            }
            Some((ref_tokens, _)) if !pairs && tokens < ref_tokens => {}
            _ => self.reference = Some((tokens, total_ms)),
        }

        self.ms_per_token = Some(match self.ms_per_token {
            None => ms,
            Some(prev) => prev * (1.0 - EWMA_ALPHA) + ms * EWMA_ALPHA,
        });
    }

    /// Whether this tick has anyone to starve. `active_slots` is the number of
    /// slots in the table, prefilling and decoding alike — a second *prefilling*
    /// slot is starved by a big chunk just as a decoding one is.
    pub fn is_sharing(active_slots: usize) -> bool {
        active_slots > 1
    }

    // The two readers below are test-only, so they sit after every production
    // item: repo guards treat a file's first `#[cfg(test)]` as where its tests start.

    /// Whether the chosen quantum can actually meet `target_ms`, i.e. the floor
    /// is not binding. False means this machine is slow enough that a single
    /// prompt token overruns the per-tick budget. Only the tests read it.
    #[cfg(test)]
    pub fn meeting_target(&self) -> bool {
        match self.ms_per_token {
            None => true,
            Some(ms) => ms * MIN_CHUNK_TOKENS as f64 <= self.target_ms as f64,
        }
    }

    /// Current cost estimate in milliseconds per prompt token; `None` before the
    /// first observation. Only the tests read it (a prompt's ETA is the
    /// request trace's, `RequestTrace::set_progress`).
    #[cfg(test)]
    pub fn ms_per_token(&self) -> Option<f64> {
        self.ms_per_token
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_request_always_gets_the_full_configured_chunk() {
        let mut p = PrefillPacer::new(128, 150);
        // Even after observing a punishingly slow machine, a solo request is
        // not paced — there is nobody to starve and smaller chunks would only
        // add per-call overhead.
        p.observe(128, Duration::from_secs(50), ReadOn::Card);
        assert_eq!(p.chunk_size(false), 128);
    }

    #[test]
    fn a_slow_machine_shrinks_the_quantum_when_sharing() {
        let mut p = PrefillPacer::new(128, 150);
        // The measured CPU case: 128 tokens in ~46s => ~360ms per token.
        p.observe(128, Duration::from_millis(46_000), ReadOn::Card);
        let c = p.chunk_size(true);
        assert_eq!(
            c, MIN_CHUNK_TOKENS,
            "360ms/token cannot meet a 150ms budget at any size above the floor"
        );
        assert!(
            !p.meeting_target(),
            "the floor is binding here and the pacer should say so"
        );
    }

    #[test]
    fn a_fast_machine_keeps_the_full_chunk_even_when_sharing() {
        let mut p = PrefillPacer::new(128, 150);
        // GPU case: 128 tokens in 4ms => 0.03ms/token, budget allows far more
        // than the ceiling, so the ceiling wins.
        p.observe(128, Duration::from_millis(4), ReadOn::Card);
        assert_eq!(p.chunk_size(true), 128);
        assert!(p.meeting_target());
    }

    #[test]
    fn quantum_lands_near_the_target_on_a_middling_machine() {
        let mut p = PrefillPacer::new(512, 200);
        // 10ms per token => a 200ms budget should buy about 20 tokens.
        p.observe(100, Duration::from_millis(1000), ReadOn::Card);
        assert_eq!(p.chunk_size(true), 20);
        assert!(p.meeting_target());
    }

    #[test]
    fn zero_and_empty_observations_do_not_reset_the_estimate() {
        let mut p = PrefillPacer::new(128, 150);
        p.observe(100, Duration::from_millis(1000), ReadOn::Card); // 10ms/token
        let before = p.chunk_size(true);
        p.observe(0, Duration::from_millis(5), ReadOn::Card); // no tokens — ignored
        p.observe(10, Duration::ZERO, ReadOn::Card); // zero duration — ignored
        assert_eq!(
            p.chunk_size(true),
            before,
            "a degenerate observation must not re-inflate the quantum"
        );
    }

    #[test]
    fn the_floor_never_exceeds_a_small_configured_ceiling() {
        // An operator who deliberately sets a tiny chunk must not have it
        // silently raised to the floor.
        let mut p = PrefillPacer::new(4, 150);
        p.observe(4, Duration::from_secs(10), ReadOn::Card);
        assert_eq!(p.chunk_size(true), 4);
    }

    #[test]
    fn estimate_moves_gradually_rather_than_jumping() {
        let mut p = PrefillPacer::new(128, 150);
        p.observe(100, Duration::from_millis(1000), ReadOn::Card); // 10ms/token
        p.observe(100, Duration::from_millis(2000), ReadOn::Card); // 20ms/token
        let ms = p.ms_per_token().unwrap();
        assert!(
            ms > 10.0 && ms < 20.0,
            "EWMA should sit between the two observations, got {ms}"
        );
    }

    #[test]
    fn stops_pacing_when_shrinking_does_not_make_ticks_cheaper() {
        // The measured GPU case (RTX 3070, 2026-07-28): tick time barely moves
        // with chunk size because fixed per-call cost dominates. Pacing there
        // is pure loss — 128 tokens in 130ms became 8 tokens in 790ms.
        let mut p = PrefillPacer::new(128, 200);
        p.observe(128, Duration::from_millis(400), ReadOn::Card); // 3.1ms/token -> wants ~64
        let shrunk = p.chunk_size(true);
        assert!(shrunk < 128, "should try shrinking first, got {shrunk}");

        // The smaller chunk costs essentially the same wall time.
        p.observe(shrunk, Duration::from_millis(390), ReadOn::Card);
        assert_eq!(
            p.chunk_size(true),
            128,
            "shrinking bought nothing, so pacing must switch itself off"
        );
    }

    #[test]
    fn keeps_pacing_when_shrinking_genuinely_helps() {
        // The CPU case: time really is roughly proportional to tokens, so a
        // smaller chunk really is a shorter tick. Pacing must stay on.
        let mut p = PrefillPacer::new(128, 200);
        p.observe(128, Duration::from_millis(46_000), ReadOn::Card);
        let shrunk = p.chunk_size(true);
        assert_eq!(shrunk, MIN_CHUNK_TOKENS);

        // 8 tokens costs ~1/16th of what 128 did — proportional, so it worked.
        p.observe(shrunk, Duration::from_millis(2_875), ReadOn::Card);
        assert_eq!(
            p.chunk_size(true),
            MIN_CHUNK_TOKENS,
            "shrinking worked, so pacing must stay engaged"
        );
    }

    #[test]
    fn a_drift_of_a_token_or_two_never_switches_pacing_off() {
        // The field case (2026-12-19, #632), a 0.5B reading a 284-token prompt
        // beside a decoding reply: the estimate moves the chunk a token at a
        // time, and a step's noise is larger than a token's work — 22 → 21
        // tokens took LONGER. Judged by itself that switched pacing off, and
        // the next chunk was the whole 128. Read on the card here, where the
        // latch still judges: a drift is noise there too.
        let mut p = PrefillPacer::new(128, 200);
        for (tokens, ms) in [(17, 170), (20, 180), (21, 210), (22, 250), (21, 320)] {
            p.observe(tokens, Duration::from_millis(ms), ReadOn::Card);
        }
        let chunk = p.chunk_size(true);
        assert!(
            chunk < 128,
            "a drift of one token is noise, not proof pacing fails: {chunk}"
        );
    }

    #[test]
    fn a_slide_of_small_shrinks_is_judged_once_it_adds_up_to_a_halving() {
        // Fixed per-call cost (the card), approached a little at a time: no
        // single tick halves the chunk, but against the chunk it slid from,
        // half the tokens cost the same, so pacing stops.
        let mut p = PrefillPacer::new(128, 200);
        p.observe(128, Duration::from_millis(400), ReadOn::Card);
        for tokens in [100, 90, 80, 70] {
            p.observe(tokens, Duration::from_millis(395), ReadOn::Card);
        }
        assert!(
            p.chunk_size(true) < 128,
            "no halving yet, so nothing is judged"
        );
        p.observe(60, Duration::from_millis(395), ReadOn::Card);
        assert_eq!(p.chunk_size(true), 128, "half the chunk bought nothing");
    }

    #[test]
    fn a_prompt_read_on_the_processor_never_switches_pacing_off() {
        // The second rig of #632 (2026-12-19): the chunks slid 42 → 17 as the
        // prompt's later tokens cost more, and the halving deep in the prompt
        // took LONGER than the chunk at its start — the position, not a fixed
        // cost. Judged, it switched pacing off and the last 93 tokens went in
        // one chunk while a reply decoded beside them.
        let mut p = PrefillPacer::new(128, 200);
        for (tokens, ms) in [
            (42, 190),
            (42, 310),
            (37, 370),
            (30, 420),
            (23, 440),
            (17, 490),
        ] {
            p.observe(tokens, Duration::from_millis(ms), ReadOn::Processor);
        }
        let chunk = p.chunk_size(true);
        assert!(
            chunk < 128,
            "a processor's position cost is not a fixed cost: {chunk}"
        );
        // The card's case, the same figures: judged there, and pacing stops.
        let mut card = PrefillPacer::new(128, 200);
        for (tokens, ms) in [
            (42, 190),
            (42, 310),
            (37, 370),
            (30, 420),
            (23, 440),
            (17, 490),
        ] {
            card.observe(tokens, Duration::from_millis(ms), ReadOn::Card);
        }
        assert_eq!(card.chunk_size(true), 128);
    }

    #[test]
    fn a_disabled_pacer_still_reports_full_chunks_when_solo() {
        let mut p = PrefillPacer::new(128, 200);
        p.observe(128, Duration::from_millis(400), ReadOn::Card);
        let shrunk = p.chunk_size(true);
        p.observe(shrunk, Duration::from_millis(395), ReadOn::Card);
        assert_eq!(p.chunk_size(false), 128);
        assert_eq!(p.chunk_size(true), 128);
    }

    #[test]
    fn growing_the_chunk_never_trips_the_ineffective_check() {
        // Only a SHRINK that failed is evidence. A chunk getting bigger and
        // slower is exactly what should happen and must not disable pacing.
        let mut p = PrefillPacer::new(128, 200);
        p.observe(8, Duration::from_millis(50), ReadOn::Card);
        p.observe(128, Duration::from_millis(800), ReadOn::Card);
        assert!(
            p.chunk_size(true) < 128,
            "a larger-and-slower observation is normal, not proof pacing fails"
        );
    }

    #[test]
    fn is_sharing_only_counts_more_than_one_slot() {
        assert!(!PrefillPacer::is_sharing(0));
        assert!(!PrefillPacer::is_sharing(1));
        assert!(PrefillPacer::is_sharing(2));
    }

    #[test]
    fn a_prompt_alone_on_the_card_reads_in_card_sized_chunks() {
        assert_eq!(
            prompt_chunk_ceiling(128, PromptReader::Card),
            CARD_CHUNK_TOKENS
        );
        // A larger configured ceiling is the operator's and stands.
        assert_eq!(prompt_chunk_ceiling(2048, PromptReader::Card), 2048);
        // The processor keeps what was configured — 512 tokens there can be
        // tens of seconds of one forward (gotcha #191).
        assert_eq!(prompt_chunk_ceiling(128, PromptReader::Processor), 128);
        assert_eq!(prompt_chunk_ceiling(32, PromptReader::Processor), 32);

        let p = PrefillPacer::new(128, 200);
        assert_eq!(
            p.chunk_size_for(false, || PromptReader::Card),
            CARD_CHUNK_TOKENS
        );
        assert_eq!(p.chunk_size_for(false, || PromptReader::Processor), 128);
    }

    /// #1: a Mac's graphics read a lone prompt in pieces of their own size, and
    /// what its caches must hold is planned for them before they are open.
    #[test]
    fn a_macs_graphics_read_a_lone_prompt_in_pieces_of_their_own() {
        let p = PrefillPacer::new(128, 200);
        let mac = || PromptReader::MacGraphics;
        assert_eq!(p.chunk_size_for(false, mac), MAC_CHUNK_TOKENS);
        assert_eq!(p.chunk_size_for(true, mac), 128, "another chat is waiting");
        assert_eq!(prompt_chunk_ceiling(2048, PromptReader::MacGraphics), 2048);
        for configured in [1, 128, 4096] {
            let now = prompt_chunk_ceiling(configured, PromptReader::off_the_card_now());
            let planned = widest_prompt_forward(configured, PromptReader::off_the_card(), 65_536);
            assert!(now <= planned, "{now} read, {planned} planned for");
        }
    }

    /// #138 (1e): a split copying its weights to the card reads what the card
    /// has room for — never less than it read before it was measured, never
    /// more than the cap — and an operator's larger ceiling still stands.
    #[test]
    fn a_split_copying_its_weights_reads_what_the_card_has_room_for() {
        let copying = |room_tokens| PromptReader::CardCopyingWeights { room_tokens };
        assert_eq!(prompt_chunk_ceiling(128, copying(1500)), 1500);
        assert_eq!(prompt_chunk_ceiling(128, copying(0)), CARD_CHUNK_TOKENS);
        assert_eq!(prompt_chunk_ceiling(128, copying(100)), CARD_CHUNK_TOKENS);
        assert_eq!(
            prompt_chunk_ceiling(128, copying(usize::MAX)),
            COPIED_CHUNK_MAX_TOKENS
        );
        assert_eq!(prompt_chunk_ceiling(8192, copying(1500)), 8192);
    }

    #[test]
    fn chats_sharing_the_card_keep_the_pacers_choice() {
        // A bigger chunk while another slot decodes is a longer stall for it;
        // only a prompt with nobody waiting gets the card-sized chunk — and the
        // card is not read for one that will not get it.
        let mut p = PrefillPacer::new(128, 200);
        p.observe(128, Duration::from_millis(640), ReadOn::Card); // 5 ms/token → 40 fits 200 ms
        let never = || -> PromptReader { panic!("a shared tick must not read the card") };
        assert_eq!(p.chunk_size_for(true, never), p.chunk_size(true));
        assert!(p.chunk_size(true) < 128);
    }
}
