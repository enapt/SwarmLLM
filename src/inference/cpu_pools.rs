//! Separate CPU thread pools for the two phases of inference.
//!
//! # Why
//!
//! Reading a prompt and writing a reply want opposite thread counts, and one
//! pool cannot serve both. Measured on an 8-physical-core Ryzen 7 5800H,
//! llama-3.2-3b Q4_K_M, 896-token prompt (`examples/prefill_bench.rs`):
//!
//! | threads | prompt processing tok/s | decode tok/s |
//! |---|---|---|
//! | 2  | 12.98 | 3.92 |
//! | 3  | 18.53 | 4.54 |
//! | **4**  | 23.64 | **5.26** |
//! | 6  | 30.78 | 5.11 |
//! | 8  | 35.59 | 4.56 |
//! | 12 | 41.78 | 3.54 |
//! | **14** | **43.25** | 2.94 |
//! | 16 | 43.09 | 2.64 |
//!
//! Prompt processing scales to **1.83x** past decode's optimum; decode peaks at
//! 4 and then falls off a cliff, **2.0x worse at 14**. So a node given more of
//! its owner's machine got faster at reading prompts and *slower at replying* —
//! a setting that asks people to contribute more compute made the thing they
//! notice most get worse. That is the defect this fixes.
//!
//! # Why decode falls off, and what the cap may therefore assume
//!
//! Decode is memory-bandwidth-bound, not compute-bound: one generated token
//! streams the whole weight set through the CPU to do one row of arithmetic,
//! measured at 22.1 GB/s against 31-33 GB/s achievable on the box above (69% of
//! roofline — see `docs/FUTURE_WORK.md`). Threads beyond the number needed to
//! saturate memory bandwidth add contention without adding bandwidth.
//!
//! **The count that saturates bandwidth is a property of the machine, and a
//! fraction of the core count does not predict it.** The first version of this
//! module capped decode at `max(4, physical/2)`, which is right for the Ryzen
//! above and WRONG for a second machine measured on 2026-08-08 — an Intel
//! i5-10500T (6 physical / 12 logical, DDR4-2666, 35 W), where decode climbs
//! monotonically to all six cores:
//!
//! | threads | prompt processing tok/s | decode tok/s |
//! |---|---|---|
//! | 2 | 12.43 | 4.37 |
//! | 3 | 16.82 | 5.36 |
//! | 4 | 20.70 | 5.76 |
//! | 5 | 22.62 | 6.24 |
//! | **6** | **28.50** | **7.10** |
//!
//! Capping that machine at 4 would have made its replies **23% slower**. The
//! mechanism explains both: a Zen 3 core pulls ~10-12 GB/s so three or four
//! saturate the Ryzen's ~32 GB/s, while a 35 W Comet Lake core at 2.3 GHz pulls
//! far less and six do not saturate its ~41 GB/s. Peak threads = bandwidth
//! divided by per-core draw, which core count alone cannot tell you.
//!
//! So this now caps at what BOTH machines support and the mechanism predicts:
//! **decode never uses more threads than there are physical cores.** SMT
//! siblings share a core's load/store ports, so they add contention to a
//! bandwidth-bound loop without adding a path to memory. Neither machine is
//! harmed by that rule, and it recovers the large loss when someone sets
//! `max_cpu_threads` to their logical count — a natural thing to do.
//!
//! # The sub-physical optimum is measured, not guessed (2026-08-22)
//!
//! The cap above is a ceiling, and on a machine whose cores each pull a lot of
//! bandwidth the real optimum sits well below it. That was known and deferred
//! when the loss was 15% (5.26 vs 4.56 tok/s at 8 on the Ryzen). **The v0.3.112
//! CPU kernels changed the premise**: with the arithmetic per byte cut, decode
//! became far more bandwidth-bound and the same comparison is now much wider.
//! Re-measured 2026-08-22, llama-3.2-3b Q4_K_M, 256-token prompt, min of 2:
//!
//! | decode threads | tok/s |
//! |---|---|
//! | 1 | 6.8 |
//! | 2 | 12.7 |
//! | **4** | **18.9** |
//! | 6 | 15.0 |
//! | 8 (= the cap here, so the global pool) | 8.3 |
//!
//! A node set to `contribution = "maximum"` therefore replied **much slower**
//! than the same node on the default `minimal`, because minimal's ceiling of 4
//! happens to land on the optimum. Giving the swarm more of your machine made
//! your own replies worse — the same defect this module was written to fix,
//! reopened by making the kernels faster.
//!
//! No constant fixes it, and the second machine proves it: on the i5-10500T
//! llama-3.2-1b Q8_0 still climbs monotonically to all six cores (4.9 → 13.95
//! tok/s) while tinyllama Q4_K_M on that same box peaks around three. The
//! optimum depends on the machine AND the model, so it is now **calibrated at
//! run time**: the first decode steps of a worker's life are timed round-robin
//! across candidate widths and the best is kept. A worker process serves one
//! model, so a process-global calibration is per-model by construction.
//!
//! The measurement is free — those are real tokens the user asked for, not a
//! synthetic probe — and self-correcting: it only moves off the widest
//! candidate when the margin exceeds `CALIBRATION_MARGIN_PCT`, so noise leaves
//! the previous behaviour in place.
//!
//! Measured A/B inside one binary (`SWARMLLM_DECODE_CALIBRATE=0` is the off
//! arm), 3 interleaved reps per arm, on BOTH machines — which is the part that
//! matters, because the first version of this passed on one machine and
//! regressed the other.
//!
//! Ryzen 5800H, llama-3.2-3b Q4_K_M, 896-token prompt, `offered = 8`
//! (`contribution = "maximum"`), the case this exists for:
//!
//! | calibration off | on | it chose | its own timings |
//! |---|---|---|---|
//! | 7.68-7.94 tok/s | **14.17-14.52** | 4 of 8, every run | 8:126-133 6:74-82 4:59-66 2:83-92 ms |
//!
//! **1.85-1.89x**, prompt processing unchanged (both arms use everything
//! offered). i5-10500T, `offered = 6`: it keeps **6 of 6 on every run** for both
//! tinyllama Q4_K_M and llama-3.2-1b Q8_0 — the right answer there, and it must
//! not be talked out of it by noise.
//!
//! # Deciding, and why the obvious rules are wrong
//!
//! Comparisons use the MEDIAN of `SAMPLES_PER_CANDIDATE`, and a width is only
//! taken when its WORST timing still beats the offered width's typical one.
//! Both of those were paid for:
//!
//! - **Min-of-N is wrong here**, though it is this project's rule for
//!   benchmarks. There the environment is controlled and every error adds time,
//!   so the fastest run is the least contaminated. Here each sample is a
//!   different token, at a different cache length, on a machine doing whatever
//!   else its owner asked — so the minimum is the LUCKIEST sample. On the i5 it
//!   picked 4 of 6 on one run and 6 of 6 on the next for the same model, and
//!   cost 6-8%.
//! - **A percentage margin alone is wrong too.** On the i5 the gap between
//!   widths (~16 ms) is the size of the spread of ONE width re-measured (6
//!   threads: 48, 52, 36 ms across three runs), so any threshold small enough to
//!   catch a real win also catches noise. On the Ryzen the gap is 69 ms against
//!   a ~3 ms spread. The question is "is the gain bigger than this machine's own
//!   noise", and 15% only happened to be a proxy for that on one box.
//!
//! # What it costs, and why a benchmark overstates it
//!
//! The measurement is paid in the user's own first tokens, once per worker
//! process **per processor depth** — a forward that runs no layers on the
//! processor is never timed, and one that runs a different number of them gets
//! its own measurement (see [`Calibrations`] for the live case that made this
//! necessary). A bench pays that inside a single short run; a real worker pays
//! it once and then serves for hours. Measured on the i5 (tinyllama, same binary,
//! calibration on vs off):
//!
//! | decode tokens | on | off |
//! |---|---|---|
//! | 48 | 25.38 tok/s | 27.87 (**-8.9%**) |
//! | 256 | 26.18 | 25.83 (**level**) |
//!
//! So the visible cost is a short-run artefact. It is minimised anyway:
//! `ELIMINATION_RATIO` drops a hopeless width after one look, and
//! `EARLY_SETTLE_SAMPLES` stops the whole search once the offered width is
//! holding its own — the common case, since most machines have no sub-physical
//! optimum worth taking.
//!
//! Prefill is left on the global pool untouched. Decode always runs INSIDE a
//! pool, even at the global pool's own width — the default contribution's case;
//! run from the caller it paid a cross-thread handoff per parallel op (see
//! [`pool_for`], #137).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Timed decode steps per candidate width before a choice is made. Three is
/// enough to take a min that survives one scheduler hiccup, and costs only the
/// first ~dozen tokens of a worker's life.
const SAMPLES_PER_CANDIDATE: usize = 5;

/// How much faster a narrower pool must be before decode moves off the widest
/// candidate. Below this the two are indistinguishable on a busy machine and
/// the previous behaviour (use what the owner offered) stands.
///
/// **Sized for the flat case, not the sharp one.** Where narrowing genuinely
/// helps it helps enormously — the Ryzen measures 60 ms against 129 ms, which
/// clears any threshold — so nothing is lost by being strict. Where the curve
/// is flat, as on the i5 (23.7 vs 22.5 tok/s across four widths, ~7% end to
/// end), a small margin just lets sampling noise pick a winner, and the choice
/// came out differently on two consecutive runs of the same model. 3% did
/// exactly that. Where the paired re-check runs, the search only screens at
/// [`SCREEN_MARGIN_PCT`] and the re-check decides (#599); this margin is the
/// search's own decision where none runs.
const CALIBRATION_MARGIN_PCT: u64 = 15;

/// After one full cycle, a candidate this much slower than the best so far is
/// dropped instead of being sampled again.
///
/// Calibration is paid for out of the user's own first tokens, so its cost is
/// worst on a short reply. On the Ryzen the narrowest candidate measured 156 ms
/// against 70 ms — hopeless after one look, and re-timing it twice more was
/// most of the price. 3/2 is deliberately loose: it only ever discards a
/// candidate that lost badly, never one that is merely behind.
const ELIMINATION_RATIO: (u64, u64) = (3, 2);

/// Samples per candidate after which, if nothing is beating the width the owner
/// offered, calibration stops and keeps it.
///
/// Most machines have no sub-physical optimum worth taking — the i5 measured
/// here wants all six cores for both its models — and on those every further
/// sample is pure cost to the user, paid in their own first tokens. Settling
/// early takes that from ~15 tokens to ~6. The sharp case is unaffected: where
/// a narrower width really wins it is already ahead by 2x after two samples, so
/// this never fires and the full comparison runs.
const EARLY_SETTLE_SAMPLES: usize = 2;

/// Timings per width in the paired re-check that confirms a narrower pick
/// before decode leaves the widest (#396). Taken in alternation — widest,
/// pick, pick, widest, … — so both widths are timed at the same cache lengths
/// and the same moment of the machine's day, after the first steps; odd, so
/// the median is a timing, robust to two bad ones of five.
///
/// The search above compares widths timed at DIFFERENT moments: the widest
/// always takes a worker's first decode step, and a step that alternates card
/// and processor every layer reads slower for its first tokens (the card's
/// clock ramp is one lead, gotcha #825), and one slow first sample is enough
/// for [`ELIMINATION_RATIO`] to drop the widest after one look. On the gate's
/// mixture-of-experts arm 16 workers chose 4 threads 8 times, 3 threads 7 and 2
/// once, while 4 threads pinned decoded ~12% faster than 3. Ten more of the
/// user's tokens, paid only when the search would move off the widest.
///
/// The re-check is against the calibration's DEFAULT width
/// (`Calibration::base`): the widest for a contribution's calibration, the
/// contribution's own width for the owner's decode of experts in RAM (#399).
const CONFIRM_SAMPLES: usize = 5;

/// How much faster, timed side by side, a width WIDER than the default must
/// be before the owner's decode of experts in RAM takes it (#399).
///
/// Smaller than [`CALIBRATION_MARGIN_PCT`] because the paired re-check is far
/// quieter than the search: its two medians differed by 0-4% in the six
/// re-checks of 2026-11-04 where both widths were equal or near it. Not zero:
/// a tie goes to the contribution's width. Measured on an 8-core laptop at the
/// default contribution (4), one binary, ABBA, live node stopped
/// (`cg/ab399v.sh`, `cg/ab399w.sh`): gpt-oss-20b, experts of 16 layers in RAM,
/// re-checked 8 threads 10% and 20% faster than 4 (45/50, 44/55 ms) and
/// decoded 16.2 tok/s median at 8 against 14.4 at 4 (20 and 12 replies);
/// Qwen3-30B-A3B Q2_K re-checked 8 and 4 EQUAL (38/38, 36/36 ms). With the
/// widest as the default that tie kept 8, at 19.8 tok/s; with this rule it
/// keeps 4, at 21.4 — level with the build before (21.2).
const WIDEN_MARGIN_PCT: u64 = 5;

/// How much faster a narrower width's SEARCH median must read before the
/// paired re-check is asked about it (#599), where a re-check runs.
///
/// The search only nominates. Its medians come from widths timed at different
/// moments, and on the 8-core laptop they read the best narrower width 0-16%
/// ahead of 8 where it is 4.6-8.3% faster end to end. Asked for
/// [`CALIBRATION_MARGIN_PCT`], 51 runs of 51 kept 8 and none reached the
/// re-check, the quiet instrument. Racing and benchmark comparison work this
/// way (irace, Criterion): a cheap screen nominates, a paired comparison
/// decides with a floor sized to its own spread. The search's 15% and its
/// worst-timing condition stay where no re-check runs
/// (`SWARMLLM_DECODE_CONFIRM=0`) and in the A/B arm
/// `SWARMLLM_DECODE_SCREEN=strict`. Measured: `docs/invariants/memory.md` § "The
/// search only nominates a narrower width".
const SCREEN_MARGIN_PCT: u64 = 5;

/// How much faster, timed side by side, a width NARROWER than the default
/// must be before decode takes it, where the search screened at
/// [`SCREEN_MARGIN_PCT`] (#599).
///
/// The paired re-check's medians for equal widths differ by 0-4% (#399's six),
/// so 5% — about twice that spread, the floor the racing literature sets —
/// takes a pick at worst ~1% slower, where [`CALIBRATION_MARGIN_PCT`] asked a
/// gain the laptop's real 4.6-8.3% never reaches. [`WIDEN_MARGIN_PCT`]'s
/// figure, for the same reason.
const NARROW_MARGIN_PCT: u64 = 5;

/// Plain steps in each block of the run that PROVES a wider pick before decode
/// keeps it (#453): pick, default, default, pick — each width timed over two
/// blocks of steady steps, the first [`PROVE_SETTLE_STEPS`] of a block not
/// counted.
///
/// The paired re-check alternates the two widths every step, and on the
/// release checks' mixture-of-experts arm (Qwen3-30B-A3B Q2_K, experts of 26
/// card-held layers in RAM, the owner's request) that reading did not hold
/// over a reply: v0.3.288 re-checked "4:63ms against 8:46ms", took 8 and
/// decoded the whole reply at 63 ms a token, where workers that kept 4 decoded
/// at 45-48; three of five wider picks across v0.3.284/.288 decoded slower
/// than the default they left (FUTURE_WORK #453). Timed in blocks, each width
/// runs as it would for the rest of the reply.
///
/// Prior art: FFTW's measured planner and TVM's tuner time each candidate in
/// one short burst (repeats, min-of-N) and guard only against timer noise;
/// llama.cpp does not tune at all (physical cores, `common_cpu_get_num_math`)
/// and its issue #1437 shows decode flat in threads once memory-bound. The
/// thermal-benchmarking literature (Emurian et al., "Pitfalls of Accurately
/// Benchmarking Thermally Adaptive Chips": 8%+ between a short run and steady
/// state) is why the proof is timed on the reply's own steady steps and
/// compared like with like — both widths in blocks, alternated so neither
/// owns the hotter or longer-cache end. No tuner found re-validates a pick
/// under sustained load; this is ours.
const PROVE_BLOCK_STEPS: usize = 8;

/// The first steps of a proving block after the width changes, not counted: a
/// pool whose threads slept since its last step pays their wake-up and a cold
/// cache, which the rest of the block does not.
const PROVE_SETTLE_STEPS: usize = 2;

/// Blocks in the proof: pick, default, default, pick.
const PROVE_BLOCKS: usize = 4;

/// How many threads decode should use, given what the owner offered and what
/// the machine has.
///
/// `offered` is the global rayon pool size — the contribution ceiling the
/// daemon already applied. `physical` is physical cores, NOT logical: that is
/// the whole rule. See the module docs for the two machines this is drawn
/// from, and for why a fraction of the core count was wrong.
///
/// Pure so the policy is testable without building pools or owning a CPU.
pub(crate) fn decode_threads(offered: usize, physical: usize) -> usize {
    // A cap, never a request: `offered` is what the owner agreed to give.
    offered.max(1).min(physical.max(1))
}

/// Explicit override, read once. `0` disables the cap (decode uses the global
/// pool, i.e. the behaviour before this module existed).
fn env_decode_threads() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("SWARMLLM_DECODE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
}

/// Candidate decode widths for this machine, widest first.
///
/// Anchored on [`decode_threads`] — the cap is still a cap, calibration only
/// chooses beneath it — and thinned out to quarters so at most four pools are
/// ever built. Both measured optima are members: 4 of the Ryzen's 8, and all 6
/// of the i5's 6 (the widest candidate is always present).
pub(crate) fn decode_candidates(offered: usize, physical: usize) -> Vec<usize> {
    let cap = decode_threads(offered, physical);
    let mut v: Vec<usize> = [cap, cap * 3 / 4, cap / 2, cap / 4]
        .into_iter()
        .map(|n| n.max(1))
        .collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.dedup();
    v
}

/// Which candidate to time next, and the bookkeeping to decide between them.
///
/// The cursor alternates direction every cycle. That matters: the KV cache
/// grows with every token, so decode gets steadily slower on its own, and a
/// fixed round-robin order would hand the first candidate every short-KV slot
/// and the last one every long-KV slot — measuring position, not width.
struct Calibration {
    candidates: Vec<usize>,
    cursor: AtomicUsize,
    /// Decided width, or 0 while still measuring.
    chosen: AtomicUsize,
    state: Mutex<CalibrationState>,
    /// Whether a narrower pick is re-checked against the widest before it is
    /// taken ([`CONFIRM_SAMPLES`]; `SWARMLLM_DECODE_CONFIRM=0` is the off arm).
    confirm: bool,
    /// Whether a WIDER pick the re-check took is proved in blocks of steady
    /// steps before it is kept ([`PROVE_BLOCK_STEPS`]; `SWARMLLM_DECODE_PROVE=0`
    /// is the off arm). Only a re-check runs one, so `confirm` off means none.
    prove: bool,
    /// The owner's decode of experts kept in RAM ([`owner_decode_threads`]),
    /// for the log line only.
    for_the_owner: bool,
    /// Index of the DEFAULT width — what decode keeps unless another width
    /// beats it side by side: `0`, the widest, for a contribution's
    /// calibration; the widest candidate within the contribution's own width
    /// for the owner's ([`calibration_for`]), so a wider width earns its cores
    /// ([`WIDEN_MARGIN_PCT`]).
    base: usize,
    /// Whether the search only screens a narrower width
    /// ([`SCREEN_MARGIN_PCT`]) and the re-check decides
    /// ([`NARROW_MARGIN_PCT`]), #599. Off — no re-check, or
    /// `SWARMLLM_DECODE_SCREEN=strict` — the search asks
    /// [`CALIBRATION_MARGIN_PCT`] and a candidate's worst timing below the
    /// widest's typical one, and the re-check asks the same margin.
    loose: bool,
}

/// A pick's paired re-check against the default width ([`CONFIRM_SAMPLES`]).
struct Confirming {
    /// The default's candidate index (`Calibration::base`).
    base: usize,
    /// The candidate index under re-check.
    pick: usize,
    /// Timings: `[0]` the default's, `[1]` the pick's.
    ns: [Vec<u64>; 2],
    /// Steps handed out so far, for the alternation.
    step: usize,
}

/// A wider pick's proof in blocks of steady steps ([`PROVE_BLOCK_STEPS`]).
struct Proving {
    /// The default's candidate index (`Calibration::base`).
    base: usize,
    /// The wider candidate index the re-check took.
    pick: usize,
    /// What the re-check read, the default's and the pick's, for the log.
    rechecked: (u64, u64),
    /// Counted timings: `[0]` the default's, `[1]` the pick's.
    ns: [Vec<u64>; 2],
    /// Steps handed out so far, for the blocks.
    step: usize,
    /// Timings recorded so far, for the settle steps a block does not count.
    recorded: usize,
}

impl Proving {
    /// Which width the proof's `n`th step runs: pick, default, default, pick.
    fn index_of_step(&self, n: usize) -> usize {
        if matches!((n / PROVE_BLOCK_STEPS) % PROVE_BLOCKS, 0 | 3) {
            self.pick
        } else {
            self.base
        }
    }
}

struct CalibrationState {
    /// Every timing seen per candidate. Compared by MEDIAN, deliberately not by
    /// minimum.
    ///
    /// Min-of-N is this project's rule for benchmarks, where the environment is
    /// controlled and every error source only adds time — there the fastest run
    /// is the least contaminated. It is the wrong statistic HERE: each sample is
    /// a different token, at a different cache length, on a machine doing
    /// whatever else its owner asked of it. The minimum is then the luckiest
    /// sample rather than the truest one, and on a machine whose widths are
    /// close together the luckiest sample decides the winner. Measured on the
    /// i5 (2026-08-22): the same model chose 4 of 6 on one run and 6 of 6 on the
    /// next, from single samples that disagreed by 30%.
    samples_ns: Vec<Vec<u64>>,
    counts: Vec<usize>,
    /// Candidates that lost their first cycle badly enough not to be re-timed.
    eliminated: Vec<bool>,
    /// Set once the search has chosen a narrower width and the paired re-check
    /// is running; the search's own samples are no longer added to.
    confirming: Option<Confirming>,
    /// Set once the re-check has taken a WIDER width and its proof in blocks
    /// is running (#453).
    proving: Option<Proving>,
}

/// Median of a set of timings, or `None` when there are none.
///
/// See `CalibrationState::samples_ns` for why this is a median and not a
/// minimum.
fn median_ns(v: &[u64]) -> Option<u64> {
    if v.is_empty() {
        return None;
    }
    let mut sorted = v.to_vec();
    sorted.sort_unstable();
    Some(sorted[sorted.len() / 2])
}

impl Calibration {
    /// A width is chosen — or never will be, its lock poisoned
    /// ([`decode_width_settled`]).
    fn settled(&self) -> bool {
        self.chosen.load(Ordering::Relaxed) != 0 || self.state.is_poisoned()
    }

    fn new(candidates: Vec<usize>, confirm: bool) -> Self {
        let n = candidates.len();
        Self {
            candidates,
            cursor: AtomicUsize::new(0),
            chosen: AtomicUsize::new(0),
            state: Mutex::new(CalibrationState {
                samples_ns: vec![Vec::new(); n],
                counts: vec![0; n],
                eliminated: vec![false; n],
                confirming: None,
                proving: None,
            }),
            confirm,
            prove: confirm,
            for_the_owner: false,
            base: 0,
            loose: confirm,
        }
    }

    /// How much faster than the widest the search's best must read to go on:
    /// to the re-check where the screen is loose (#599), to the pick where not.
    fn search_margin(&self) -> u64 {
        if self.loose {
            SCREEN_MARGIN_PCT
        } else {
            CALIBRATION_MARGIN_PCT
        }
    }

    /// Settle on the search's choice `idx`, or — where it is not the default
    /// width and the re-check is on — start the paired re-check of the two.
    fn conclude(&self, st: &mut CalibrationState, idx: usize, medians: &[Option<u64>]) {
        if idx != self.base && self.confirm {
            st.confirming = Some(Confirming {
                base: self.base,
                pick: idx,
                ns: [Vec::new(), Vec::new()],
                step: 0,
            });
            return;
        }
        self.chosen.store(self.candidates[idx], Ordering::Relaxed);
        self.announce(st, idx, medians, None, None);
    }

    /// Report the decision once, the same way from either exit.
    ///
    /// `paired` is the re-check's outcome where one ran: the default's and the
    /// pick's indices and the medians they read, in that order. `proved` is
    /// the proof in blocks where one ran (#453): the default's and the pick's
    /// medians over their steady steps.
    fn announce(
        &self,
        st: &CalibrationState,
        final_idx: usize,
        medians: &[Option<u64>],
        paired: Option<(usize, usize, u64, u64)>,
        proved: Option<(u64, u64)>,
    ) {
        let _ = st;
        let table: Vec<String> = self
            .candidates
            .iter()
            .zip(medians.iter())
            .map(|(t, ns)| format!("{t}:{}ms", ns.map(|v| v / 1_000_000).unwrap_or(0)))
            .collect();
        let rechecked = paired
            .map(|(base, pick, b, p)| {
                format!(
                    "{}:{}ms against {}:{}ms side by side",
                    self.candidates[base],
                    b / 1_000_000,
                    self.candidates[pick],
                    p / 1_000_000
                )
            })
            .unwrap_or_default();
        let in_blocks = match (paired, proved) {
            (Some((base, pick, _, _)), Some((b, p))) => format!(
                "{}:{}ms against {}:{}ms in blocks of {PROVE_BLOCK_STEPS} steps",
                self.candidates[base],
                b / 1_000_000,
                self.candidates[pick],
                p / 1_000_000
            ),
            _ => String::new(),
        };
        let prefetch_bytes = weight_prefetch_for(
            self.candidates[final_idx],
            num_cpus::get_physical(),
            env_weight_prefetch(),
        );
        tracing::info!(
            decode_threads = self.candidates[final_idx],
            offered = self.candidates[0],
            default = self.candidates[self.base],
            for_the_owner = self.for_the_owner,
            prefetch_bytes,
            measured = %table.join(" "),
            rechecked = %rechecked,
            proved = %in_blocks,
            "Decode thread width calibrated on this machine from real tokens"
        );
        // The benches run without a tracing subscriber, and a calibration you
        // cannot see is a calibration you cannot check.
        if std::env::var("SWARMLLM_DECODE_CALIBRATE_VERBOSE").is_ok() {
            eprintln!(
                "CALIB chose {} of {} (prefetch {prefetch_bytes} bytes) — {} {rechecked} {in_blocks}",
                self.candidates[final_idx],
                self.candidates[0],
                table.join(" ")
            );
        }
    }

    /// Index of the candidate to time on this call, skipping any already
    /// eliminated. Falls back to the raw rotation if the state is unreadable.
    fn next_index(&self) -> usize {
        let n = self.candidates.len();
        let raw = |step: usize| {
            let (cycle, pos) = (step / n, step % n);
            if cycle % 2 == 0 {
                pos
            } else {
                n - 1 - pos
            }
        };
        let step = self.cursor.fetch_add(1, Ordering::Relaxed);
        let Ok(mut st) = self.state.lock() else {
            return raw(step);
        };
        if let Some(p) = st.proving.as_mut() {
            let n = p.step;
            p.step += 1;
            return p.index_of_step(n);
        }
        if let Some(c) = st.confirming.as_mut() {
            // Default, pick, pick, default: neither width owns the earlier slots.
            let i = c.step;
            c.step += 1;
            return if matches!(i % 4, 0 | 3) {
                c.base
            } else {
                c.pick
            };
        }
        if st.eliminated.iter().all(|e| !e) {
            return raw(step);
        }
        // Walk forward to the next live candidate so the rotation still
        // alternates over whichever ones remain.
        for extra in 0..n {
            let idx = raw(step + extra);
            if !st.eliminated[idx] {
                return idx;
            }
        }
        raw(step)
    }

    /// Record one timing and, once every candidate has been seen enough, settle.
    fn record(&self, idx: usize, ns: u64) {
        let mut st = match self.state.lock() {
            Ok(g) => g,
            // A poisoned lock means another thread panicked mid-forward. Losing
            // calibration is not worth propagating that: keep the widest.
            Err(_) => return,
        };
        if st.proving.is_some() {
            self.record_proving(&mut st, idx, ns);
            return;
        }
        if st.confirming.is_some() {
            self.record_confirming(&mut st, idx, ns);
            return;
        }
        st.counts[idx] += 1;
        st.samples_ns[idx].push(ns);
        // Once every candidate has been seen once, drop the hopeless ones so
        // the user does not pay to re-time them. One sample is enough to spot
        // hopeless — it is not enough to pick a winner, which is why only the
        // elimination step reads a single measurement.
        if st.counts.iter().all(|c| *c >= 1) {
            if let Some(best) = st
                .samples_ns
                .iter()
                .filter_map(|v| v.iter().min())
                .min()
                .copied()
            {
                for i in 0..st.samples_ns.len() {
                    if let Some(v) = st.samples_ns[i].iter().min().copied() {
                        if v * ELIMINATION_RATIO.1 > best * ELIMINATION_RATIO.0 {
                            st.eliminated[i] = true;
                        }
                    }
                }
            }
        }
        // Early settle: if the offered width is holding its own after a couple
        // of looks, there is nothing here worth the user's tokens to find.
        let live_seen = |n: usize| {
            st.counts
                .iter()
                .zip(st.eliminated.iter())
                .all(|(c, dead)| *dead || *c >= n)
        };
        if live_seen(EARLY_SETTLE_SAMPLES) {
            let medians: Vec<Option<u64>> = st.samples_ns.iter().map(|v| median_ns(v)).collect();
            let best_live = medians
                .iter()
                .enumerate()
                .filter(|(i, _)| !st.eliminated[*i])
                .filter_map(|(_, ns)| *ns)
                .min();
            if let (Some(w), Some(b)) = (medians[0], best_live) {
                if b * 100 > w * (100 - self.search_margin()) {
                    self.conclude(&mut st, 0, &medians);
                    return;
                }
            }
        }
        let unfinished = st
            .counts
            .iter()
            .zip(st.eliminated.iter())
            .any(|(c, dead)| !*dead && *c < SAMPLES_PER_CANDIDATE);
        if unfinished {
            return;
        }
        let medians: Vec<Option<u64>> = st.samples_ns.iter().map(|v| median_ns(v)).collect();
        let widest_ns = medians[0];
        let best = medians
            .iter()
            .enumerate()
            .filter(|(i, _)| !st.eliminated[*i])
            .filter_map(|(i, ns)| ns.map(|v| (i, v)))
            .min_by_key(|(_, v)| *v);
        let (pick_idx, pick_ns) = match (best, widest_ns) {
            (Some(b), Some(_)) => b,
            _ => (0, 0),
        };
        // Only move off the widest when the gain is real. Two conditions, and
        // the second is the one that separates the two machines this was
        // measured on:
        //
        //   1. a percentage margin, so a hair's difference is ignored; and
        //   2. the candidate's WORST timing must still beat the widest's
        //      typical one.
        //
        // A percentage alone cannot tell the cases apart. On the flat i5 the
        // gap between widths (~16 ms) is the same size as the spread of one
        // width measured repeatedly (6 threads came out at 48, 52 and 36 ms
        // across three runs), so any threshold small enough to catch a real
        // win also catches noise — and it did, moving to 3 threads on one run
        // in six. On the Ryzen the gap is 69 ms against a spread of ~2 ms.
        // "Bigger than the noise" is the question; "bigger than 15%" only
        // happened to be a proxy for it on one machine.
        let pick_worst = st.samples_ns[pick_idx].iter().max().copied();
        let keep_widest = match (widest_ns, pick_worst) {
            // A loose screen only nominates: the re-check decides (#599).
            (Some(w), _) if self.loose => pick_ns * 100 > w * (100 - SCREEN_MARGIN_PCT),
            (Some(w), Some(worst)) => {
                pick_ns * 100 > w * (100 - CALIBRATION_MARGIN_PCT) || worst >= w
            }
            _ => true,
        };
        let final_idx = if keep_widest { 0 } else { pick_idx };
        self.conclude(&mut st, final_idx, &medians);
    }

    /// One timing of the paired re-check; once both widths have
    /// [`CONFIRM_SAMPLES`], take the pick only where its median is still a
    /// margin faster than the default's, timed side by side: the search's
    /// margin to go narrower, [`WIDEN_MARGIN_PCT`] to go wider.
    fn record_confirming(&self, st: &mut CalibrationState, idx: usize, ns: u64) {
        let Some(c) = st.confirming.as_mut() else {
            return;
        };
        let slot = if idx == c.base {
            0
        } else if idx == c.pick {
            1
        } else {
            // A step handed out before the re-check began.
            return;
        };
        c.ns[slot].push(ns);
        if c.ns.iter().any(|v| v.len() < CONFIRM_SAMPLES) {
            return;
        }
        let (base, pick) = (c.base, c.pick);
        let (b, p) = (
            median_ns(&c.ns[0]).unwrap_or(0),
            median_ns(&c.ns[1]).unwrap_or(u64::MAX),
        );
        let margin = if self.candidates[pick] > self.candidates[base] {
            WIDEN_MARGIN_PCT
        } else if self.loose {
            NARROW_MARGIN_PCT
        } else {
            CALIBRATION_MARGIN_PCT
        };
        let take = p.saturating_mul(100) <= b.saturating_mul(100 - margin);
        if take && self.prove && self.candidates[pick] > self.candidates[base] {
            // A wider width is kept only once it holds in blocks (#453). The
            // re-check's record stays for inspection; `proving` now leads.
            st.proving = Some(Proving {
                base,
                pick,
                rechecked: (b, p),
                ns: [Vec::new(), Vec::new()],
                step: 0,
                recorded: 0,
            });
            return;
        }
        let final_idx = if take { pick } else { base };
        self.chosen
            .store(self.candidates[final_idx], Ordering::Relaxed);
        let medians: Vec<Option<u64>> = st.samples_ns.iter().map(|v| median_ns(v)).collect();
        self.announce(st, final_idx, &medians, Some((base, pick, b, p)), None);
    }

    /// One timing of a wider pick's proof in blocks; once every block has run,
    /// keep the pick only where its median over its steady steps is still
    /// faster than the default's over theirs — a tie, or worse, goes back to
    /// the default (#453).
    ///
    /// No margin: the re-check already asked [`WIDEN_MARGIN_PCT`], and the
    /// proof is there to catch a REVERSAL (v0.3.288: re-checked 46 against 63,
    /// decoded at 63 against the default's 45-48). Asking the margin a second
    /// time sent gpt-oss-20b back to 4 threads on "4:44ms against 8:41ms" in
    /// blocks, a win of under 5% (2026-11-14, `cg/ab453g.sh`).
    ///
    /// A block's first [`PROVE_SETTLE_STEPS`] timings are not counted. The
    /// position is the timing's own count, so a step handed out and recorded
    /// out of order by a second request on the same depth lands at most one
    /// slot off — never in the other width's samples, which go by `idx`.
    fn record_proving(&self, st: &mut CalibrationState, idx: usize, ns: u64) {
        let Some(p) = st.proving.as_mut() else {
            return;
        };
        let n = p.recorded;
        p.recorded += 1;
        let slot = if idx == p.base {
            0
        } else if idx == p.pick {
            1
        } else {
            // A step handed out before the proof began.
            return;
        };
        if n % PROVE_BLOCK_STEPS >= PROVE_SETTLE_STEPS {
            p.ns[slot].push(ns);
        }
        if p.recorded < PROVE_BLOCKS * PROVE_BLOCK_STEPS || p.ns.iter().any(|v| v.is_empty()) {
            return;
        }
        let (base, pick, rechecked) = (p.base, p.pick, p.rechecked);
        let (b, q) = (
            median_ns(&p.ns[0]).unwrap_or(0),
            median_ns(&p.ns[1]).unwrap_or(u64::MAX),
        );
        let final_idx = if q < b { pick } else { base };
        self.chosen
            .store(self.candidates[final_idx], Ordering::Relaxed);
        let medians: Vec<Option<u64>> = st.samples_ns.iter().map(|v| median_ns(v)).collect();
        self.announce(
            st,
            final_idx,
            &medians,
            Some((base, pick, rechecked.0, rechecked.1)),
            Some((b, q)),
        );
    }
}

/// One rayon pool per decode width, built on first use and shared after —
/// **including the global pool's own width** (2026-10-11, FUTURE_WORK #137).
///
/// That width used to resolve to `None`, "use the global pool", so that the
/// common case built nothing. It was the slow case, and the common one: at the
/// default contribution the global pool is exactly decode's width on nearly
/// every machine, so decode ran as plain `f()` on the worker's tokio thread.
/// That thread is no rayon worker, and rayon-core (1.13, `Registry::
/// in_worker_cold`) answers every parallel call made from outside a pool by
/// injecting a job and blocking the caller on a latch — one cross-thread
/// handoff per parallel op, a few hundred per token, with the caller doing no
/// work. `install` pays that handoff once per forward and runs every op inside
/// it on a pool thread. Same binary, same 4 threads, Ryzen 7 5800H, mean ms of
/// 95-127 tokens after a 60 s cool-down, two passes in ABBA order
/// (`~/swarmllm-137/pool.sh`):
///
/// | forward | outside the pool | installed |
/// |---|---|---|
/// | llama-3.2-3b Q4_K_M, processor only | 110.9, 112.2 | 83.1, 80.5 (1.36x) |
/// | Qwen2.5-14B Q4_K_M, 18 of 48 layers on the processor | 180.6, 189.5 | 159.8, 160.0 (1.16x) |
/// | llama-3.2-3b whole on the card (no processor layers, null) | 3.7, 4.2 | 4.2, 4.0 |
///
/// Through a real node at the default contribution (`~/swarmllm-137/node_ab.sh`,
/// one binary, `SWARMLLM_DECODE_INSTALL=0` the other arm, ABBA): the 14B split
/// 5.64/5.93 → 6.79/6.93 tok/s, llama.cpp's own figure at that placement
/// (6.8-7.0); the 3B processor-only 10.97/13.04 → 14.53/15.29 — the 13.04 is a
/// run where calibration fled to 3 threads, an installed pool, which is how the
/// defect half-hid on some machines.
///
/// No benchmark saw it: they run under the default global pool (every logical
/// core), wider than decode, so decode was always installed there; only a node's
/// worker, started with `RAYON_NUM_THREADS` at the contribution width, ran
/// outside. The extra pool's threads sleep whenever decode is not running.
/// `SWARMLLM_DECODE_INSTALL=0` restores the old path, for A/B in one binary.
/// Prompt chunks still run from the caller on the global pool: their ops are
/// hundreds of times larger, so the same handoff is noise there.
fn pool_for(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Option<Arc<rayon::ThreadPool>>>>> = OnceLock::new();
    if !env_decode_install() && threads >= rayon::current_num_threads() {
        return None;
    }
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().ok()?;
    guard
        .entry(threads)
        .or_insert_with(|| {
            let ahead = weight_prefetch_for(threads, num_cpus::get_physical(), env_weight_prefetch());
            match rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(move |i| format!("swarm-decode{threads}-{i}"))
                .start_handler(move |_| candle_core::quantized::repack::set_weight_prefetch(ahead))
                .build()
            {
                Ok(p) => Some(Arc::new(p)),
                Err(e) => {
                    // Falling back to the global pool is the previous
                    // behaviour, so this costs speed and nothing else.
                    tracing::warn!(error = %e, threads, "Could not build a decode thread pool — using the global one");
                    None
                }
            }
        })
        .clone()
}

/// How far ahead, in bytes, a decode pool on at most half the physical cores
/// asks for its weights, every repacked kind at every width
/// (`repack::set_weight_prefetch`, #559). Two Q5_K groups of four rows; a sweep of 704-5632 bytes put
/// 1408-2816 best.
///
/// A prefetch puts more of a core's reads in flight: worth it while the cores
/// decoding leave memory bandwidth spare, a cost once every core streams and
/// the prefetches queue beside the loads they were meant to hide. Measured on a
/// Ryzen 7 5800H, 8 cores (`test-split --gpu-layers 0`, 200 decoded tokens, one
/// binary, alternating, min of four; `night1213/pfnode/`): at 4 threads
/// Qwen2.5-1.5B Q5_K_M 27.4 → 26.7 ms a token, Qwen2.5-Coder-7B Q4_K_M 99.6 →
/// 97.9, Llama-3.2-3B Q4_K_M level; at 2 the 1.5B 35.4 → 29.5 and the 3B 56.6 →
/// 51.6; at all 8 cores the three 4-9% SLOWER. Those were Q4_K and Q5_K; Q6_K,
/// Q2_K, Q3_K and Q8_0 added the same way read level at 4 threads (Q2_K 2%
/// faster) and 3-10% faster at 2 (`night1213/pfnode/{q6k,more}ab.sh`). Those
/// were one-row decodes; a check of 2-8 rows prefetching too (`prefill_bench`,
/// a switch inside the kernels, min of seven) read level or better — at 2
/// threads two rows 8-9% faster, four 2.6-4.5%, eight level; at 4 threads
/// level to 2.5% (`rowsab.sh`). A product past one pass of eight rows (a
/// prompt) does not prefetch (`repack::PrefetchPaused`): with the prefetch a
/// 64-token prompt read 1-1.3% slower; what the pause gives back is not
/// measured.
/// Replies the same bits. Prior art: llama.cpp prefetches two blocks ahead in
/// `ggml_vec_dot_q4_0_q8_0`; software prefetch lifts a Zen 2 matrix-vector
/// product 1.02-1.58× (arXiv 2412.16001).
const WEIGHT_PREFETCH_BYTES: usize = 1408;

/// `SWARMLLM_REPACK_PREFETCH=<bytes>` sets [`WEIGHT_PREFETCH_BYTES`]; `0` is
/// the off arm — no decode pool prefetches, the behaviour before — for A/B
/// inside one binary.
fn env_weight_prefetch() -> usize {
    static AHEAD: OnceLock<usize> = OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("SWARMLLM_REPACK_PREFETCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(WEIGHT_PREFETCH_BYTES)
    })
}

/// The prefetch distance a decode pool of `threads` sets on its threads:
/// `ahead` on at most half the `physical` cores, none wider.
fn weight_prefetch_for(threads: usize, physical: usize, ahead: usize) -> usize {
    if threads * 2 <= physical {
        ahead
    } else {
        0
    }
}

/// The distances a decode pool measures ([`FetchProof`]): none, [`WEIGHT_PREFETCH_BYTES`] and twice that.
const FETCH_DISTANCES: [usize; 3] = [0, WEIGHT_PREFETCH_BYTES, 2 * WEIGHT_PREFETCH_BYTES];

/// How much faster another distance must read than the rule's before a pool
/// changes to it.
const FETCH_MARGIN_PCT: u64 = 2;

/// How far ahead a decode pool of one width fetches its weights, measured on
/// this machine's own steps.
///
/// [`weight_prefetch_for`] is a guess from ONE processor, and others answer
/// otherwise. A written token of Llama 3.2 3B Q4_K_M on both cores of two
/// (GitHub's machines, 2026-12-28), fetching nothing / 1,408 / 2,816 bytes
/// ahead, in ms: Zen 3 64-67 / 58-60 / 59-60, Granite Rapids 82-85 / 73-75 /
/// 75-76, Zen 4 62-66 / 61-64 / 60-64, Zen 5 46-52 / 44-51 / 43-47 — where
/// the rule, made on eight cores of a laptop, fetches nothing. So once a
/// width is settled its pool runs six blocks of [`PROVE_BLOCK_STEPS`]
/// one-position steps, the three distances and the same backwards (a step
/// grows with the reply), and leaves the rule's only for one whose median is
/// [`FETCH_MARGIN_PCT`] faster. The bits are the same at every distance.
/// Prior art: RPG2 (ASPLOS 2024) tunes a prefetch's distance while the program
/// runs, since a fixed one is wrong for some inputs; llama.cpp fixes its two
/// blocks.
struct FetchProof {
    /// [`FETCH_DISTANCES`], the rule's first.
    distance: [usize; 3],
    settled: AtomicBool,
    state: Mutex<FetchState>,
}

#[derive(Default)]
struct FetchState {
    /// Counted timings, by `FetchProof::distance`.
    ns: [Vec<u64>; 3],
    /// Steps handed out and timings recorded so far.
    step: usize,
    recorded: usize,
    /// Which distance the pool's threads hold.
    held: usize,
    /// How many layers the timed steps run here: those of the first. A step of
    /// another depth is another amount of work, as in [`Calibrations`].
    layers: Option<usize>,
}

impl FetchProof {
    fn new(rule: usize) -> Self {
        let mut distance = FETCH_DISTANCES;
        if let Some(at) = distance.iter().position(|&d| d == rule) {
            distance.swap(0, at);
        }
        Self {
            distance,
            settled: AtomicBool::new(false),
            state: Mutex::new(FetchState::default()),
        }
    }

    /// Steps timed before the pool has its answer.
    const STEPS: usize = 2 * FETCH_DISTANCES.len() * PROVE_BLOCK_STEPS;

    /// Which distance the proof's `n`th step runs with: the rule's in the first
    /// and the last block.
    fn slot_of_step(n: usize) -> usize {
        let (block, last) = (n / PROVE_BLOCK_STEPS, 2 * FETCH_DISTANCES.len() - 1);
        block.min(last.saturating_sub(block))
    }

    fn hold(&self, st: &mut FetchState, pool: &rayon::ThreadPool, slot: usize) {
        if st.held != slot {
            let ahead = self.distance[slot];
            pool.broadcast(|_| candle_core::quantized::repack::set_weight_prefetch(ahead));
            st.held = slot;
        }
    }

    /// The distance the next step, of `layers`, is timed with, set on the pool's
    /// threads; `None` once the pool has its answer, or for a step of a depth it
    /// does not time.
    fn next(&self, pool: &rayon::ThreadPool, layers: usize) -> Option<usize> {
        if self.settled.load(Ordering::Relaxed) {
            return None;
        }
        let mut st = self.state.lock().ok()?;
        if *st.layers.get_or_insert(layers) != layers {
            return None;
        }
        let slot = Self::slot_of_step(st.step);
        st.step += 1;
        self.hold(&mut st, pool, slot);
        Some(slot)
    }

    /// One step's timing. After the last one the pool's threads hold the
    /// answer from then on.
    fn record(&self, pool: &rayon::ThreadPool, slot: usize, ns: u64) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        let n = st.recorded;
        st.recorded += 1;
        if n % PROVE_BLOCK_STEPS >= PROVE_SETTLE_STEPS {
            st.ns[slot].push(ns);
        }
        if st.recorded < Self::STEPS || self.settled.load(Ordering::Relaxed) {
            return;
        }
        let mut us = [0; 3];
        for (us, ns) in us.iter_mut().zip(&st.ns) {
            let Some(median) = median_ns(ns) else {
                return;
            };
            *us = median / 1_000;
        }
        let keep = distance_to_keep(us);
        self.hold(&mut st, pool, keep);
        self.settled.store(true, Ordering::Relaxed);
        let threads = pool.current_num_threads();
        let bytes = self.distance[keep];
        tracing::info!(
            decode_threads = threads,
            prefetch_bytes = bytes,
            measured = ?self.distance.iter().zip(us).collect::<Vec<_>>(),
            "How far ahead decode fetches its weights, measured on this machine from real tokens (bytes, microseconds a token; the rule's first)"
        );
        if std::env::var("SWARMLLM_DECODE_CALIBRATE_VERBOSE").is_ok() {
            eprintln!(
                "FETCH {threads} threads keep {bytes} bytes — (bytes, us a token), the rule's first: {:?}",
                self.distance.iter().zip(us).collect::<Vec<_>>()
            );
        }
    }
}

/// Which of three medians a pool keeps: the fastest where it is
/// [`FETCH_MARGIN_PCT`] faster than the rule's (`[0]`), else the rule's.
fn distance_to_keep(us: [u64; 3]) -> usize {
    let best = if us[2] < us[1] { 2 } else { 1 };
    if us[best].saturating_mul(100) <= us[0].saturating_mul(100 - FETCH_MARGIN_PCT) {
        best
    } else {
        0
    }
}

/// The proof for the decode pool of `threads`, or `None` where there is
/// nothing to prove: a distance the owner set (`SWARMLLM_REPACK_PREFETCH`,
/// `rule` for the rule alone — the behaviour before), no repacked weights, or
/// a processor whose kernels read no distance (ARM).
fn fetch_proof_for(threads: usize) -> Option<Arc<FetchProof>> {
    static PROOFS: OnceLock<Mutex<HashMap<usize, Arc<FetchProof>>>> = OnceLock::new();
    static SET: OnceLock<bool> = OnceLock::new();
    if !cfg!(target_arch = "x86_64")
        || !candle_core::quantized::repack::cpu_repack()
        || *SET.get_or_init(|| std::env::var_os("SWARMLLM_REPACK_PREFETCH").is_some())
    {
        return None;
    }
    let mut proofs = PROOFS.get_or_init(Default::default).lock().ok()?;
    let rule = || weight_prefetch_for(threads, num_cpus::get_physical(), WEIGHT_PREFETCH_BYTES);
    Some(
        proofs
            .entry(threads)
            .or_insert_with(|| Arc::new(FetchProof::new(rule())))
            .clone(),
    )
}

/// A decode-shaped forward on the pool of its settled width. One position is a
/// step the pool's [`FetchProof`] may time.
fn on_settled_width<R: Send>(
    threads: usize,
    cpu_layers: usize,
    seq_len: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    let Some(pool) = pool_for(threads) else {
        return f();
    };
    let proof = (seq_len == 1).then(|| fetch_proof_for(threads)).flatten();
    let Some((proof, slot)) = proof.and_then(|p| p.next(&pool, cpu_layers).map(|slot| (p, slot)))
    else {
        return pool.install(f);
    };
    let started = Instant::now();
    let out = pool.install(f);
    proof.record(&pool, slot, started.elapsed().as_nanos() as u64);
    out
}

/// One calibration per processor DEPTH — the number of layers a forward runs
/// on the processor — and none at all for a depth of zero.
///
/// **Why per depth, and why zero is excluded.** A worker process serves every
/// forward its model is asked for, and those are not all the same shape: the
/// same worker that will run a 32-layer model split across the card and the
/// processor can, while that model is still loading, serve a one-layer segment
/// of it entirely on the card for a peer's pipeline. Measured on the live
/// node 2026-09-01: two such segments answered a boomerang request while the
/// hybrid 8B loaded behind them, their tokens cost 1-5 ms, and the process-wide
/// calibration settled on ONE thread from them (`4:5ms 3:2ms 2:2ms 1:1ms`).
/// The full model then decoded its 20 processor layers single-threaded for
/// the life of the worker — 2.9 tok/s, below what the same model manages on
/// the processor alone, with the card doing a third of the work. Re-run with
/// the cold request kept local so the first tokens were the real ones, the
/// calibration read `4:211ms 3:194ms 2:221ms 1:351ms`, chose 4, and the same
/// model did 5.2-5.6 tok/s (gotcha #432).
///
/// A forward with no processor layers has nothing for this to decide — the
/// processor only launches kernels — so it is never timed. And a forward of
/// one depth says nothing about another: the optimum is set by memory
/// bandwidth per layer, but a shallow forward is dominated by fixed
/// per-forward costs and reads narrower than it should. Each depth therefore
/// earns its own verdict from its own tokens. The map is bounded by the
/// model's layer count.
struct Calibrations {
    candidates: Vec<usize>,
    confirm: bool,
    /// `Calibration::prove` for each depth.
    prove: bool,
    for_the_owner: bool,
    /// Each depth's `Calibration::base`.
    base: usize,
    /// Each depth's `Calibration::loose`.
    loose: bool,
    by_depth: Mutex<HashMap<usize, Arc<Calibration>>>,
}

impl Calibrations {
    fn new(candidates: Vec<usize>, for_the_owner: bool, confirm: bool, prove: bool) -> Self {
        Self {
            candidates,
            confirm,
            prove: confirm && prove,
            for_the_owner,
            base: 0,
            loose: confirm,
            by_depth: Mutex::new(HashMap::new()),
        }
    }

    /// The calibration for forwards that run `cpu_layers` layers on the
    /// processor, or `None` when there is nothing to calibrate.
    fn for_depth(&self, cpu_layers: usize) -> Option<Arc<Calibration>> {
        if cpu_layers == 0 {
            return None;
        }
        let mut map = self.by_depth.lock().ok()?;
        Some(
            map.entry(cpu_layers)
                .or_insert_with(|| {
                    let mut c = Calibration::new(self.candidates.clone(), self.confirm);
                    c.prove = self.prove;
                    c.for_the_owner = self.for_the_owner;
                    c.base = self.base;
                    c.loose = self.loose;
                    Arc::new(c)
                })
                .clone(),
        )
    }
}

/// The calibrator for this processor depth, or `None` when there is nothing
/// to choose between (an explicit width, calibration switched off, one core,
/// or no processor layers at all).
///
/// `owner_wide` is the owner's decode of a forward whose processor work is
/// only routed experts kept in RAM: its candidates reach
/// [`owner_decode_threads`], so it has a calibration of its own — unless that
/// is no wider than the contribution's (a node at Maximum), where the two are
/// one and nothing is timed twice. Its default is the widest candidate within
/// the contribution's width: a wider one is taken only where it wins side by
/// side ([`WIDEN_MARGIN_PCT`]).
fn calibration_for(cpu_layers: usize, owner_wide: bool) -> Option<Arc<Calibration>> {
    static SWARM: OnceLock<Option<Calibrations>> = OnceLock::new();
    static OWNER: OnceLock<Option<Calibrations>> = OnceLock::new();
    let offered = rayon::current_num_threads();
    let build = |cap: usize, for_the_owner: bool| {
        // An explicit width (or an explicit 0) is a decision already made.
        if env_decode_threads().is_some() || !env_calibration_enabled() {
            return None;
        }
        let physical = num_cpus::get_physical();
        let candidates = decode_candidates(cap, physical);
        if candidates.len() < 2 {
            return None;
        }
        let mut c = Calibrations::new(
            candidates,
            for_the_owner,
            env_confirm_enabled(),
            env_prove_enabled(),
        );
        c.loose = c.confirm && env_loose_screen();
        if for_the_owner {
            c.base = owner_default_index(&c.candidates, decode_threads(offered, physical));
        }
        Some(c)
    };
    if owner_wide {
        let owner = owner_decode_threads();
        if owner > decode_threads(offered, num_cpus::get_physical()) {
            return OWNER
                .get_or_init(|| build(owner, true))
                .as_ref()?
                .for_depth(cpu_layers);
        }
    }
    SWARM
        .get_or_init(|| build(offered, false))
        .as_ref()?
        .for_depth(cpu_layers)
}

/// Has decode at this processor depth settled on its width — or is there no
/// width to settle (see [`calibration_for`])?
///
/// The calibration is fed only by plain one-token steps (`in_phase_pool`), and
/// a worker that speculates takes few of them: with the card guessing beside
/// the n-gram (`model_worker::CardGuesses`), a 14B split took none in three
/// replies, so every plain step it did take rotated through the candidate
/// widths, one in four on a single thread (318 ms against 144 at four), and the
/// speculation controller priced its guesses against that mix. A speculating
/// loop asks this first and steps plainly until it is true — the few tokens the
/// calibration was always meant to cost, once per worker and depth. A
/// calibration whose lock is poisoned never settles (`Calibration::record`
/// gives up on it), so it counts as settled: otherwise that worker would
/// never speculate again.
///
/// `owner_wide` as for [`calibration_for`]: the owner's decode of experts kept
/// in RAM settles on a calibration of its own. A wider pick's proof in blocks
/// ([`PROVE_BLOCK_STEPS`], #453) is not settled either: it needs plain steps,
/// at most [`PROVE_BLOCKS`] blocks of them, once per worker and depth.
pub(crate) fn decode_width_settled(cpu_layers: usize, owner_wide: bool) -> bool {
    calibration_for(cpu_layers, owner_wide).is_none_or(|c| c.settled())
}

/// `SWARMLLM_DECODE_INSTALL=0` runs decode at the global pool's width from the
/// calling thread again (see [`pool_for`]), for A/B inside one binary.
fn env_decode_install() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DECODE_INSTALL").ok().as_deref(),
            Some("0")
        )
    })
}

/// `SWARMLLM_DECODE_CALIBRATE=0` pins the previous behaviour, for A/B inside
/// one binary — the same discipline as `SWARMLLM_FORCE_STANDARD_ATTN`.
fn env_calibration_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DECODE_CALIBRATE").ok().as_deref(),
            Some("0")
        )
    })
}

/// `SWARMLLM_DECODE_CONFIRM=0` takes a narrower width as soon as the search
/// picks it, without the paired re-check ([`CONFIRM_SAMPLES`]) — the
/// behaviour before #396, for A/B inside one binary.
fn env_confirm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DECODE_CONFIRM").ok().as_deref(),
            Some("0")
        )
    })
}

/// `SWARMLLM_DECODE_SCREEN=strict` asks the search for
/// [`CALIBRATION_MARGIN_PCT`] before a narrower width is re-checked, and the
/// re-check for the same — the behaviour before #599, for A/B inside one binary.
fn env_loose_screen() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DECODE_SCREEN").ok().as_deref(),
            Some("strict")
        )
    })
}

/// `SWARMLLM_DECODE_PROVE=0` keeps a wider width as soon as the paired
/// re-check takes it, without the proof in blocks ([`PROVE_BLOCK_STEPS`]) —
/// the behaviour before #453, for A/B inside one binary.
fn env_prove_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_DECODE_PROVE").ok().as_deref(),
            Some("0")
        )
    })
}

/// How wide the OWNER's decode step may go when the forward's processor work
/// is only routed experts kept in RAM (#399), or weights of three bits and less
/// (`SplitModel::a_step_may_use_every_core`): the owner's prompt width — every
/// physical core, or an explicit `max_cpu_threads` ([`owner_prefill_threads`])
/// — never past the physical cores and never narrower than the contribution's.
/// `SWARMLLM_OWNER_DECODE=contribution` keeps it at the contribution's width,
/// the behaviour before, for A/B inside one binary.
///
/// Dense decode keeps the contribution's width: there the calibrated optimum
/// was measured at or below it (#237: 16 threads 37% slower than 6), and a
/// wider widest would make a flat machine's default the slower width. A step
/// whose experts sit in RAM is not that shape. llama.cpp decodes on every
/// physical core, dense or MoE, `--n-cpu-moe` included (`common_cpu_get_num_math`),
/// and gpt-oss-20b with the experts of 15 layers in RAM stepped 1.21-1.30x
/// faster at 8 threads than 4 in `test-split` (2026-11-02).
fn owner_decode_threads() -> usize {
    static OFF: OnceLock<bool> = OnceLock::new();
    let physical = num_cpus::get_physical();
    let offered = rayon::current_num_threads();
    let off = *OFF.get_or_init(|| {
        matches!(
            std::env::var("SWARMLLM_OWNER_DECODE").ok().as_deref(),
            Some("contribution")
        )
    });
    owner_decode_width(offered, owner_prefill_threads(), physical, off)
}

/// [`owner_decode_threads`]' rule, pure: the owner's prompt width (0 = none
/// wider than the contribution's) within the physical cores, never narrower
/// than the contribution's decode width; that width alone when `off`.
fn owner_decode_width(offered: usize, owner_prefill: usize, physical: usize, off: bool) -> usize {
    let base = decode_threads(offered, physical);
    if off {
        return base;
    }
    decode_threads(owner_prefill.max(offered), physical).max(base)
}

/// The owner's calibration's default (`Calibration::base`): the widest of its
/// `candidates` (widest first) within the contribution's decode width
/// `within`, or the widest where none is.
fn owner_default_index(candidates: &[usize], within: usize) -> usize {
    candidates.iter().position(|&t| t <= within).unwrap_or(0)
}

/// The decode width when calibration is not choosing one (a pinned width, or
/// nothing to choose between), or `None` for `SWARMLLM_DECODE_THREADS=0`.
///
/// Its pool is built through [`pool_for`] like every other decode width, so it is a pool
/// even when its width equals the global pool's — see there for why that is
/// the case that matters.
fn decode_width() -> Option<usize> {
    static WANT: OnceLock<Option<usize>> = OnceLock::new();
    *WANT.get_or_init(|| {
        let offered = rayon::current_num_threads();
        let want = match env_decode_threads() {
            Some(0) => return None,
            Some(n) => n.min(offered),
            None => decode_threads(offered, num_cpus::get_physical()),
        };
        tracing::info!(
            decode_threads = want,
            offered,
            physical = num_cpus::get_physical(),
            "Decode runs on its own thread pool, no wider than prompt processing's — decode is \
             bandwidth-bound and slows down with more threads"
        );
        Some(want)
    })
}

/// How many threads the machine OWNER's own prompts are read on, in this
/// worker: all physical cores, or the operator's explicit `max_cpu_threads`
/// (`ResourceConfig::owner_prefill_threads`). Passed by the daemon in
/// `SWARMLLM_OWNER_PREFILL_THREADS` beside `RAYON_NUM_THREADS`; 0 or unset
/// means none wider than the global pool.
static OWNER_PREFILL_THREADS: AtomicUsize = AtomicUsize::new(usize::MAX);

fn owner_prefill_threads() -> usize {
    let v = OWNER_PREFILL_THREADS.load(Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let from_env = std::env::var("SWARMLLM_OWNER_PREFILL_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    OWNER_PREFILL_THREADS.store(from_env, Ordering::Relaxed);
    from_env
}

#[cfg(test)]
pub(crate) fn set_owner_prefill_threads_for_test(threads: usize) {
    OWNER_PREFILL_THREADS.store(threads, Ordering::Relaxed);
}

/// The pool the owner's prompt is read on, or `None` when it would be no
/// wider than the global one — the case on a node at Maximum, where nothing
/// extra is ever built.
fn owner_prefill_pool() -> Option<Arc<rayon::ThreadPool>> {
    let threads = owner_prefill_threads();
    if threads <= rayon::current_num_threads() {
        return None;
    }
    static POOLS: OnceLock<Mutex<HashMap<usize, Option<Arc<rayon::ThreadPool>>>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().ok()?;
    guard
        .entry(threads)
        .or_insert_with(|| {
            match rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(move |i| format!("swarm-owner{threads}-{i}"))
                .build()
            {
                Ok(p) => {
                    tracing::info!(
                        owner_prefill_threads = threads,
                        swarm_threads = rayon::current_num_threads(),
                        "This computer's own prompts are read on every core; the swarm's \
                         stay within the contribution level"
                    );
                    Some(Arc::new(p))
                }
                Err(e) => {
                    tracing::warn!(error = %e, threads, "Could not build the owner's prompt pool — using the global one");
                    None
                }
            }
        })
        .clone()
}

/// Wrap `f` to run on a pool's thread with the thread-locals the layers read
/// set as they are on THIS thread — `None` included.
///
/// A pool runs `f` on ITS thread, which never saw a thread-local the caller
/// set. The layers read two: the attention override a speculating loop sets
/// so its guesses and its check run one kernel
/// (`attn_kernel::ForceStandardAttnGuard`, "created on the thread that runs
/// the forward" — it was lost on every decode-shaped forward with processor
/// layers), and a tree's row positions and visibility (`layers::RowPositions`,
/// #134).
/// Carried across here, the one place a forward changes thread — tracing's
/// rule for a span entering rayon. Each is SET for the job, never left as the
/// pool thread has it: a thread waiting in one forward's parallel work runs
/// other jobs meanwhile — a second forward too — and a tree's positions left
/// in place refused that forward or, at the tree's length, turned it wrong
/// (seen as "a forward of 1 rows inside a tree of 4 positions" between tests
/// sharing the decode pool).
///
/// Beside them, whose request the forward runs (`for_the_owner`), for the work
/// a layer hands to threads of its own (`this_step_is_the_owners`).
fn with_the_callers_scope<R>(
    for_the_owner: bool,
    f: impl FnOnce() -> R + Send,
) -> impl FnOnce() -> R + Send {
    let force_standard = crate::inference::attn_kernel::is_force_standard_attn();
    let rows = crate::inference::layers::tree_scope_now();
    move || {
        let _same_kernel =
            crate::inference::attn_kernel::ForceStandardAttnGuard::new(force_standard);
        let _same_rows = crate::inference::layers::RowPositions::carried(rows);
        let _whose = Whose(FOR_THE_OWNER.replace(for_the_owner));
        f()
    }
}

thread_local! {
    /// Is the forward on this thread the machine owner's ([`in_phase_pool`])?
    static FOR_THE_OWNER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Puts [`FOR_THE_OWNER`] back as it was, a panic included.
struct Whose(bool);

impl Drop for Whose {
    fn drop(&mut self) {
        FOR_THE_OWNER.set(self.0);
    }
}

/// Does the forward on this thread serve this machine's owner? False outside a
/// forward: nobody's work is the swarm's, the narrower of the two.
#[cfg(any(test, feature = "candle-cuda"))]
pub(crate) fn this_step_is_the_owners() -> bool {
    FOR_THE_OWNER.get()
}

/// Threads for processor work that runs BESIDE a card's step, on threads of its
/// own: the owner's request's and the swarm's. Both as a decode step's
/// ([`owner_decode_threads`], [`decode_threads`]), one core left to the thread
/// that records the steps. Asked outside a forward, where the pool is the
/// contribution's.
#[cfg(feature = "candle-cuda")]
pub(crate) fn threads_beside_a_step() -> (usize, usize) {
    beside_a_step(
        owner_decode_threads(),
        rayon::current_num_threads(),
        num_cpus::get_physical(),
    )
}

/// [`threads_beside_a_step`]'s rule, pure.
#[cfg(any(test, feature = "candle-cuda"))]
fn beside_a_step(owner: usize, offered: usize, physical: usize) -> (usize, usize) {
    let cores = physical.saturating_sub(1).max(1);
    let swarm = decode_threads(offered, cores);
    (decode_threads(owner, cores).max(swarm), swarm)
}

/// Run one forward pass on the pool that suits its phase — and its owner.
///
/// `seq_len` is the number of query positions: `1` is decode (one new token
/// against the cache), anything more is prompt processing. That is the same
/// predicate the attention dispatch uses to pick a kernel, and for the same
/// underlying reason — the two phases are different shapes of work.
///
/// Prefill returns `f()` directly, so it keeps the global pool and pays
/// nothing — UNLESS `for_the_owner`: a prompt this machine's owner sent is
/// read on every physical core ([`owner_prefill_pool`]). The contribution
/// level is "how much of your computer SwarmLLM may use to answer requests
/// from the swarm" (the Settings page), and it had been capping the owner's
/// own prompts too: a default node read them on half its cores, where
/// llama.cpp uses all of them — most of a reported 3x gap (FUTURE_WORK #119:
/// 28.8 → 41.6 tok/s at 6,911 tokens on a Ryzen 7 5800H). Dense decode is
/// left alone: it is bandwidth-bound and its calibrated optimum sits at or
/// below the cap; a step whose processor work is experts kept in RAM is
/// calibrated up to the owner's width (`every_core` below). It is REQUIRED
/// so no caller can forget whose request it is.
///
/// `cpu_layers` is how many of the forward's layers run on the processor. It is
/// what the decode pool is FOR — the quantized matmuls of those layers — so a
/// forward with none (a segment placed entirely on the card) runs on the
/// global pool and is never timed: it has nothing to calibrate and its tokens
/// would mislead the calibration for a forward that does. See
/// [`Calibrations`] for the case that made this a parameter.
///
/// `every_core` says the forward's processor work is not bound by the memory's
/// speed (`SplitModel::a_step_may_use_every_core`: only the routed experts of
/// card-held layers, or weights of three bits and less). The owner's one-token step of such a forward is calibrated up to every
/// physical core ([`owner_decode_threads`], #399) — the one decode the owner's
/// width reaches.
pub(crate) fn in_phase_pool<R: Send>(
    seq_len: usize,
    cpu_layers: usize,
    for_the_owner: bool,
    every_core: bool,
    f: impl FnOnce() -> R + Send,
) -> R {
    let f = with_the_callers_scope(for_the_owner, f);
    if cpu_layers > 0 && seq_len > DECODE_SHAPED_MAX_TOKENS && for_the_owner {
        if let Some(pool) = owner_prefill_pool() {
            return pool.install(f);
        }
    }
    let checks = check_pool();
    if cpu_layers > 0 && seq_len > 1 && for_the_owner && checks != CheckPool::Narrow {
        if let Some(pool) = owner_prefill_pool() {
            return pool.install(f);
        }
    }
    if cpu_layers > 0
        && (2..=DECODE_SHAPED_MAX_TOKENS).contains(&seq_len)
        && checks == CheckPool::Wide
    {
        // A check the owner's pool did not take: at the contribution level's
        // width, never the decode width one position calibrated (see `CheckPool`).
        return match pool_for(swarm_check_threads()) {
            Some(pool) => pool.install(f),
            None => f(),
        };
    }
    if seq_len > DECODE_SHAPED_MAX_TOKENS || cpu_layers == 0 {
        return f();
    }
    let Some(calib) = calibration_for(cpu_layers, for_the_owner && every_core) else {
        // Pinned width, or nothing to choose between: the original path.
        return match decode_width() {
            Some(threads) => on_settled_width(threads, cpu_layers, seq_len, f),
            None => f(),
        };
    };
    let settled = calib.chosen.load(Ordering::Relaxed);
    if settled != 0 {
        return on_settled_width(settled, cpu_layers, seq_len, f);
    }
    if seq_len != 1 {
        // Decode-SHAPED but not a decode token. It gets the narrow pool, and it
        // must NOT be timed: the calibration compares candidate widths by the
        // cost of one token, and a sample from a different query length is not
        // that measurement. Mixing shapes into the rotation is the same class of
        // error as taking the fastest sample instead of a typical one — it makes
        // the comparison decide something other than what it is asked (#367).
        return match decode_width().and_then(pool_for) {
            Some(pool) => pool.install(f),
            None => f(),
        };
    }
    // Still measuring: time this token on the next candidate in the rotation.
    let idx = calib.next_index();
    let threads = calib.candidates[idx];
    let started = Instant::now();
    let out = match pool_for(threads) {
        Some(pool) => pool.install(f),
        None => f(),
    };
    calib.record(idx, started.elapsed().as_nanos() as u64);
    out
}

/// Whether the owner's forwards of a few positions — a speculative check, a
/// short prompt — run on the owner's pool (every physical core) rather than
/// the decode width calibrated on ONE position. llama.cpp gives every forward
/// of more than one token `n_threads_batch` (`llama_context::graph_compute`,
/// `batched = n_tokens > 1`, read at `4b1a27f`). A split's check on this
/// machine cost ~96 ms plus ~37 ms per position at the 3-4 threads one token
/// calibrates to (2026-10-28): the weights stream once, each extra position
/// is compute, and compute scales with cores where bandwidth does not. The
/// microbench under [`DECODE_SHAPED_MAX_TOKENS`] compared 8 threads with 16 on
/// a projection that fits in L3, never 4 with 8 on one that streams — the
/// owner's pool is every PHYSICAL core, never the SMT siblings that lost there.
///
/// Measured 2026-10-28 (`~/swarmllm-gate/deep/cg/ab4.sh`, one CUDA binary,
/// arms narrow, owner, owner, narrow; Qwen2.5-14B Q4_K_M split 24 of 48 on an
/// RTX 3070 Laptop with the card guessing, Ryzen 7 5800H): a check's extra
/// position cost 9-19 ms on every core against 34-54 ms at the 4 threads one
/// token settles on, so the speculation controller bought more guesses (127-140
/// a reply against 93-105) and decode rose 8.09 → 9.75-9.87 tok/s on code,
/// 7.70 → 8.25-8.64 on a summary, 8.32 → 8.80-9.24 on prose. A/B
/// `SWARMLLM_CHECK_POOL=narrow`.
///
/// **The swarm's checks too (2026-10-30).** A machine checking ANOTHER's
/// guesses — every processor peer of a split — still ran them at the decode
/// width, which calibration settles at or below the contribution level's (4 of
/// this machine's 8 at Maximum). The contribution level is what the owner
/// offered the swarm, and the swarm's prompts already run at it, so its checks
/// now do too ([`swarm_check_threads`]: the contribution width on physical
/// cores, never past it), as do the owner's where the owner's pool is no wider
/// (a node at Maximum). The 70B split's far end, its processor reading 41 of
/// its 64 layers, paid ~42 ms a position at the decode width (the stream's own
/// reading of its pace, 700 → 784 ms from 3 guesses a chunk to 5).
/// `SWARMLLM_CHECK_POOL=owner-only` keeps the swarm's checks narrow (v0.3.262);
/// `=narrow` keeps every check narrow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CheckPool {
    /// Every check at the decode width (before 2026-10-28).
    Narrow,
    /// The owner's on the owner's pool, the swarm's at the decode width (v0.3.262).
    OwnerOnly,
    /// The owner's on the owner's pool, every other at the contribution width.
    Wide,
}

fn check_pool() -> CheckPool {
    static SETTING: OnceLock<CheckPool> = OnceLock::new();
    *SETTING.get_or_init(|| {
        match std::env::var("SWARMLLM_CHECK_POOL")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("narrow") => CheckPool::Narrow,
            Some("owner-only") => CheckPool::OwnerOnly,
            _ => CheckPool::Wide,
        }
    })
}

/// The width a check of a few positions runs at when the owner's pool does not
/// take it: the contribution level's (the global pool), on physical cores only
/// — the same cap decode's width sits under ([`decode_threads`]), without the
/// calibration that narrows decode for ONE position.
fn swarm_check_threads() -> usize {
    decode_threads(rayon::current_num_threads(), num_cpus::get_physical())
}

/// Longest query block still treated as decode-shaped, i.e. narrow-pool work.
///
/// The phase predicate used to be `seq_len == 1`, which reads as the obvious
/// definition of decode and is the wrong question to ask here. What the pool
/// choice actually turns on is whether the matmuls are bandwidth-bound, and
/// they stay bandwidth-bound well past one row: a speculative verify of 4
/// tokens re-reads the same weights a single token does, it just brings three
/// more activation rows along.
///
/// Measured on this machine (Ryzen 7 5800H, 8 physical / 16 logical) with
/// `examples/qmatmul_bench`, ms for one Q4_K projection (k=3072, n=8192):
///
/// ```text
///   threads    m=1     m=2     m=4     m=8    m=16    m=32   m=128
///         8   0.157   0.273   0.349   0.844   1.644   2.943  10.844
///        16   0.339   0.424   0.629   1.564   3.096   4.207  10.941
/// ```
///
/// The narrow pool wins at every width up to 32 — by 1.4x-2.2x — and the two
/// draw level at 128. So the boundary is not sharp and does not need to be:
/// anywhere in 32..128 costs nothing either way, while classifying a 2-token
/// forward as prompt processing costs ~1.5x. 32 sits at the last width with a
/// measured margin.
///
/// Prompt chunks (`inference.prefill_chunk_tokens`, 128 by default) stay on the
/// global pool, which is what the prefill measurements behind `cpu_pools` were
/// taken on.
const DECODE_SHAPED_MAX_TOKENS: usize = 32;

/// Is the machine currently too hot? Observed by [`super::thermal`] and reported
/// to the user; it does NOT narrow the pools.
///
/// **A thermal throttle was built here on 2026-08-10 and removed the same day
/// because it measurably did nothing.** Routing both phases through a
/// half-width pool while hot left CPU usage unchanged — 744% peak against 741%,
/// wall 118 s against 115 s, on llama-3.2-3b Q4_K_M with a ~700-token prompt at
/// `contribution = "maximum"`. The pool was genuinely built and genuinely
/// installed (its `swarm-cool-*` threads are visible in `/proc/<pid>/task`), yet
/// the work kept running ~8 threads wide, so `install` is not confining
/// candle's `par_chunks_mut` on this path and the reason is not yet known. See
/// `docs/FUTURE_WORK_ARCHIVE.md` § "Thermal throttling had no measurable effect".
///
/// Kept because the *observation* is worth having on its own: the user is told
/// the machine is hot, which is what nothing did before.
static MACHINE_IS_HOT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn machine_is_hot() -> bool {
    MACHINE_IS_HOT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Record the hot/not-hot state. Returns whether it changed, so the caller can
/// log a transition rather than a level.
pub fn set_machine_is_hot(hot: bool) -> bool {
    MACHINE_IS_HOT.swap(hot, std::sync::atomic::Ordering::Relaxed) != hot
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cap is still the ceiling, and both machines' measured optima are
    /// candidates: 4 of the Ryzen's 8, and all 6 of the i5's 6.
    #[test]
    fn candidates_span_the_measured_optima_and_never_exceed_the_cap() {
        let ryzen = decode_candidates(8, 8);
        assert_eq!(
            ryzen[0], 8,
            "the widest candidate is what the owner offered"
        );
        assert!(
            ryzen.contains(&4),
            "the Ryzen's measured optimum: {ryzen:?}"
        );
        let i5 = decode_candidates(6, 6);
        assert_eq!(
            i5[0], 6,
            "the i5 wants all six and must be able to keep them"
        );
        assert!(i5.contains(&3), "tinyllama peaked near three there: {i5:?}");
        for c in decode_candidates(16, 8) {
            assert!(c <= 8, "calibration must not reach past physical cores");
        }
        assert!(
            decode_candidates(1, 1).len() < 2,
            "one core leaves nothing to choose between, so no calibration runs"
        );
    }

    /// The KV cache grows every token, so decode slows down on its own. A fixed
    /// rotation would give the first candidate every short-KV slot — measuring
    /// position rather than width. Direction alternates to cancel that.
    #[test]
    fn the_rotation_alternates_so_a_growing_cache_cannot_pick_the_winner() {
        let c = Calibration::new(vec![8, 6, 4, 2], false);
        let seen: Vec<usize> = (0..8).map(|_| c.next_index()).collect();
        assert_eq!(seen, vec![0, 1, 2, 3, 3, 2, 1, 0]);
        for i in 0..4 {
            let slots: Vec<usize> = seen
                .iter()
                .enumerate()
                .filter(|(_, v)| **v == i)
                .map(|(pos, _)| pos % 4)
                .collect();
            assert_ne!(
                slots[0], slots[1],
                "candidate {i} saw the same slot twice — the bias is not cancelled"
            );
        }
    }

    /// The i5 case, replayed: four widths within a few percent of each other,
    /// and one lucky sample on the narrower one. Deciding on the minimum picked
    /// that sample's width — differently on two consecutive runs of the same
    /// model — and cost real speed. The median ignores it.
    #[test]
    fn one_lucky_sample_cannot_decide_a_flat_machine() {
        let c = Calibration::new(vec![6, 4], false);
        // 6 is genuinely a touch faster; 4 gets one outlier far below its norm.
        c.record(0, 44_000_000);
        c.record(1, 33_000_000); // the lucky one
        for _ in 1..SAMPLES_PER_CANDIDATE {
            c.record(0, 44_000_000);
            c.record(1, 47_000_000);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            6,
            "a single lucky sample decided the width — this is the i5 regression"
        );
    }

    /// On a machine with nothing to find, calibration must stop early rather
    /// than spend the user's tokens confirming it. The i5's own figures: every
    /// width within a few ms of the six it was offered.
    #[test]
    fn a_machine_with_nothing_to_find_stops_looking() {
        let c = Calibration::new(vec![6, 4, 3, 1], false);
        for _ in 0..EARLY_SETTLE_SAMPLES {
            c.record(0, 45_000_000);
            c.record(1, 42_000_000);
            c.record(2, 47_000_000);
            c.record(3, 83_000_000);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            6,
            "settled on what was offered"
        );
        let st = c.state.lock().unwrap();
        assert!(
            st.counts.iter().all(|c| *c <= EARLY_SETTLE_SAMPLES),
            "kept sampling after there was nothing to find: {:?}",
            st.counts
        );
    }

    /// ...but a machine that DOES have something to find is not settled early:
    /// the Ryzen's 4 is already 2x ahead after two samples, so the comparison
    /// runs to completion and takes it.
    #[test]
    fn a_real_optimum_is_not_settled_away_early() {
        let c = Calibration::new(vec![8, 4], false);
        for _ in 0..EARLY_SETTLE_SAMPLES {
            c.record(0, 129_000_000);
            c.record(1, 60_000_000);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            0,
            "settled before confirming a 2x difference"
        );
        for _ in EARLY_SETTLE_SAMPLES..SAMPLES_PER_CANDIDATE {
            c.record(0, 129_000_000);
            c.record(1, 60_000_000);
        }
        assert_eq!(c.chosen.load(Ordering::Relaxed), 4);
    }

    /// The real i5 numbers, where a percentage margin is not enough: 3 threads
    /// posted the best median (36 ms) against 6 threads' 52 ms — a 31% gap that
    /// clears any sane threshold — but 3's own timings ranged up past what 6
    /// typically does, which is what "this machine is flat and noisy" looks
    /// like. It must keep the width its owner offered.
    #[test]
    fn a_gap_no_bigger_than_the_noise_does_not_move_the_width() {
        let c = Calibration::new(vec![6, 3], false);
        for v in [52_000_000, 48_000_000, 52_000_000, 36_000_000, 52_000_000] {
            c.record(0, v);
        }
        // Best median, but its worst run is slower than 6's typical run.
        for v in [36_000_000, 30_000_000, 36_000_000, 60_000_000, 36_000_000] {
            c.record(1, v);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            6,
            "moved on a gap the size of the machine's own noise — the i5 regression"
        );
    }

    /// And the sharp case still wins: where narrowing genuinely helps it helps
    /// by far more than any margin, so being strict costs nothing.
    #[test]
    fn a_machine_with_a_real_optimum_still_finds_it() {
        let c = Calibration::new(vec![8, 4], false);
        // The Ryzen's actual figures, including their real run-to-run spread:
        // 4 reproduced at 59/60/62 ms against 8's 125-129.
        for v in [
            129_000_000,
            125_000_000,
            126_000_000,
            128_000_000,
            127_000_000,
        ] {
            c.record(0, v);
        }
        for v in [60_000_000, 59_000_000, 62_000_000, 59_000_000, 61_000_000] {
            c.record(1, v);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            4,
            "a 69ms gap against a 3ms spread is exactly what this should catch"
        );
    }

    /// Calibration is paid for out of the user's own first tokens, so a
    /// candidate that lost its first cycle badly is not timed again.
    #[test]
    fn a_hopeless_candidate_is_dropped_after_one_look() {
        let c = Calibration::new(vec![8, 6, 4, 2], false);
        // One cycle: 2 threads is more than 1.5x off the best and is hopeless.
        c.record(0, 90_000_000);
        c.record(1, 76_000_000);
        c.record(2, 60_000_000);
        c.record(3, 160_000_000);
        {
            let st = c.state.lock().unwrap();
            assert!(
                st.eliminated[3],
                "160ms against 60ms should not be re-timed"
            );
            assert!(!st.eliminated[2], "the leader must survive");
            assert!(
                !st.eliminated[1],
                "76ms is behind but not hopeless — keep it"
            );
            // 90 against 60 is EXACTLY the ratio, and the rule discards only
            // what is strictly past it. Pinned deliberately: the boundary is
            // where a loose threshold would start throwing away real
            // candidates, which is the failure mode that matters here.
            assert!(
                !st.eliminated[0],
                "a candidate exactly at the ratio must survive"
            );
        }
        // The rotation must now only offer the survivors.
        for _ in 0..8 {
            let idx = c.next_index();
            let st = c.state.lock().unwrap();
            assert!(
                !st.eliminated[idx],
                "the rotation offered an eliminated candidate"
            );
        }
        // Finishing the survivors is enough to settle, without the dead ones.
        for _ in 0..SAMPLES_PER_CANDIDATE {
            c.record(0, 90_000_000);
            c.record(1, 76_000_000);
            c.record(2, 60_000_000);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            4,
            "settled on the fastest survivor without ever re-timing the hopeless one"
        );
        assert_eq!(
            c.state.lock().unwrap().counts[3],
            1,
            "the eliminated candidate was timed exactly once"
        );
    }

    /// A clear winner is taken; a photo finish leaves the owner's own setting
    /// alone rather than chasing noise.
    #[test]
    fn calibration_takes_a_real_gain_and_ignores_a_marginal_one() {
        let c = Calibration::new(vec![8, 4], false);
        for _ in 0..SAMPLES_PER_CANDIDATE {
            c.record(0, 100_000_000);
            c.record(1, 50_000_000);
        }
        assert_eq!(
            c.chosen.load(Ordering::Relaxed),
            4,
            "twice as fast at half the width and it was not taken"
        );

        let tie = Calibration::new(vec![8, 4], false);
        for _ in 0..SAMPLES_PER_CANDIDATE {
            tie.record(0, 100_000_000);
            tie.record(1, 91_000_000);
        }
        assert_eq!(
            tie.chosen.load(Ordering::Relaxed),
            8,
            "9% is inside the spread of a flat machine — keep what was offered"
        );
    }

    /// The rule, stated once: never more threads than physical cores, and
    /// never more than the owner offered.
    #[test]
    fn decode_never_uses_smt_siblings() {
        // Ryzen 5800H, 8 physical / 16 logical.
        assert_eq!(
            decode_threads(16, 8),
            8,
            "logical count offered -> physical"
        );
        assert_eq!(decode_threads(14, 8), 8);
        assert_eq!(decode_threads(8, 8), 8, "already at physical -> unchanged");
        // Intel i5-10500T, 6 physical / 12 logical.
        assert_eq!(decode_threads(12, 6), 6);
        assert_eq!(decode_threads(6, 6), 6);
    }

    /// **The regression this rule exists to avoid.** An earlier version capped
    /// at `max(4, physical/2)`, which measured correctly on the Ryzen and would
    /// have made the 6-core Intel 23% slower at generating (5.76 tok/s at four
    /// threads against 7.10 at six). A fraction of the core count does not
    /// predict where memory bandwidth saturates.
    #[test]
    fn a_six_core_machine_keeps_all_six_for_decode() {
        assert_eq!(decode_threads(6, 6), 6);
        assert_ne!(decode_threads(6, 6), 4, "the measured regression");
    }

    /// Every contribution level is at or below physical cores, so none of them
    /// changes behaviour — this only bites when someone sets `max_cpu_threads`
    /// above the physical count.
    #[test]
    fn no_contribution_level_is_affected() {
        for physical in [2usize, 4, 6, 8, 16, 64] {
            for fraction in [0.5f64, 0.75, 1.0] {
                let offered = ((physical as f64 * fraction).round() as usize).max(1);
                assert_eq!(
                    decode_threads(offered, physical),
                    offered,
                    "physical={physical} offered={offered} must be untouched"
                );
            }
        }
    }

    /// It is a cap on what the owner offered, never a request for more. A node
    /// told to contribute two threads must not quietly run more.
    #[test]
    fn never_exceeds_what_was_offered() {
        for offered in 1..=64 {
            for physical in [1usize, 2, 4, 6, 8, 16, 64] {
                assert!(
                    decode_threads(offered, physical) <= offered,
                    "offered={offered} physical={physical}"
                );
            }
        }
    }

    /// Zero and one must not produce a 0-thread pool — rayon reads 0 as "every
    /// core", the behaviour being fixed.
    #[test]
    fn degenerate_inputs_stay_sane() {
        assert!(decode_threads(0, 0) >= 1);
        assert_eq!(decode_threads(1, 1), 1);
        assert!(decode_threads(8, 0) >= 1);
    }

    /// The live-node case of 2026-09-01 (gotcha #432), replayed. One worker
    /// served two one-layer card-only segments of an 8B while the full hybrid
    /// model loaded behind them; their 1-5 ms tokens settled the process-wide
    /// calibration on ONE thread, and the 32-layer model that finished loading
    /// seconds later decoded its 20 processor layers single-threaded for the
    /// life of the worker — 2.9 tok/s against the 5.2-5.6 it does when its own
    /// tokens decide. A forward with no processor layers must not be timed at
    /// all, and one processor depth must never settle another's verdict.
    #[test]
    fn a_card_only_forward_is_not_timed_and_cannot_decide_a_deeper_ones_width() {
        let set = Calibrations::new(vec![4, 3, 2, 1], false, false, false);
        assert!(
            set.for_depth(0).is_none(),
            "a forward with no processor layers has nothing to calibrate"
        );
        let shallow = set
            .for_depth(1)
            .expect("a one-layer processor forward is calibrated");
        let deep = set
            .for_depth(20)
            .expect("a twenty-layer processor forward is calibrated");
        assert!(
            !Arc::ptr_eq(&shallow, &deep),
            "two processor depths share one verdict — the poisoning is still possible"
        );
        assert!(
            Arc::ptr_eq(&shallow, &set.for_depth(1).unwrap()),
            "the same depth must keep accumulating into the same calibration"
        );
        // Settle the shallow one on 1 thread the way the card-only segments did
        // (`4:5ms 3:2ms 2:2ms 1:1ms` in the live log).
        for _ in 0..SAMPLES_PER_CANDIDATE {
            for (idx, ms) in [5u64, 2, 2, 1].iter().enumerate() {
                shallow.record(idx, ms * 1_000_000);
            }
        }
        assert_eq!(
            shallow.chosen.load(Ordering::Relaxed),
            1,
            "the shallow forward's own tokens should still settle it"
        );
        assert_eq!(
            deep.chosen.load(Ordering::Relaxed),
            0,
            "the deep model's width was decided by another shape's tokens"
        );
    }

    /// A speculating loop steps plainly until decode's width settles (gotcha
    /// #984, `decode_width_settled`) — so a calibration that can never settle,
    /// its lock poisoned by a panic, must count as settled or that worker never
    /// speculates again.
    #[test]
    fn a_width_is_settled_once_chosen_or_once_it_never_can_be() {
        let calib = Calibration::new(vec![4, 3, 2, 1], false);
        assert!(!calib.settled(), "nothing timed yet, nothing chosen");
        for _ in 0..SAMPLES_PER_CANDIDATE {
            for (idx, ms) in [5u64, 2, 2, 1].iter().enumerate() {
                calib.record(idx, ms * 1_000_000);
            }
        }
        assert!(calib.settled(), "a chosen width is settled");

        let poisoned = Arc::new(Calibration::new(vec![4, 3, 2, 1], false));
        let holder = poisoned.clone();
        let _ = std::thread::spawn(move || {
            let _held = holder.state.lock();
            panic!("a thread dies holding the calibration's lock");
        })
        .join();
        assert_eq!(poisoned.chosen.load(Ordering::Relaxed), 0);
        assert!(
            poisoned.settled(),
            "a calibration that can never choose held speculation off for good"
        );
    }

    /// Only a decode pool on at most half the physical cores prefetches (#559):
    /// asserted on what each pool's own threads read, not on a speed.
    #[test]
    fn a_decode_pool_on_half_the_cores_or_fewer_asks_for_its_weights_ahead() {
        assert_eq!(weight_prefetch_for(4, 8, 1408), 1408);
        assert_eq!(weight_prefetch_for(5, 8, 1408), 0);
        assert_eq!(weight_prefetch_for(8, 8, 1408), 0, "every core streaming");
        assert_eq!(weight_prefetch_for(1, 1, 1408), 0, "one core has no half");
        assert_eq!(weight_prefetch_for(2, 8, 0), 0, "the off arm");
        let read = |pool: Arc<rayon::ThreadPool>| {
            pool.install(|| rayon::broadcast(|_| candle_core::quantized::repack::weight_prefetch()))
        };
        let physical = num_cpus::get_physical();
        let widest = swarm_check_threads();
        let at = read(pool_for(widest).expect("the default width got no pool"));
        let want = weight_prefetch_for(widest, physical, env_weight_prefetch());
        assert!(
            at.iter().all(|&b| b == want),
            "{at:?} at {widest} of {physical} cores"
        );
        if physical >= 2 {
            let half = read(pool_for(physical / 2).expect("half the cores got no pool"));
            assert!(
                half.iter().all(|&b| b == env_weight_prefetch()),
                "{half:?} — the pool's threads never set the distance"
            );
        }
        assert_eq!(
            candle_core::quantized::repack::weight_prefetch(),
            0,
            "the test's own thread"
        );
    }

    /// The default contribution's case (#137): decode's width equals the
    /// global pool's, and that width must still be a POOL — run from the
    /// calling thread, every parallel op is injected from outside rayon
    /// (`in_worker_cold`) and a 3B decoded 25% slower. Asserted on where the
    /// work ran (`current_thread_index` is `None` outside every pool), not on
    /// a speed.
    #[test]
    fn decode_at_the_global_pools_width_still_runs_inside_a_pool() {
        let global = rayon::current_num_threads();
        let pool = pool_for(global)
            .expect("the global pool's own width got no decode pool — decode runs outside rayon");
        assert_eq!(pool.install(rayon::current_num_threads), global);
        assert!(
            rayon::current_thread_index().is_none(),
            "the test itself must start outside every pool"
        );
        // A processor depth no other test uses (calibration state is shared).
        assert!(
            in_phase_pool(1, 9_998, false, false, || rayon::current_thread_index()
                .is_some()),
            "a decode step with processor layers ran on the calling thread"
        );
    }

    /// Work a layer hands to threads of its own goes by whose request the step
    /// runs: the owner's on every core but the one recording it, a default node's
    /// swarm on the contribution's four of eight (the rule read the pool alone,
    /// so the owner's got four too, 2026-12-31).
    #[test]
    fn work_beside_a_step_goes_by_whose_request_it_is() {
        assert_eq!(beside_a_step(8, 4, 8), (7, 4), "a default node");
        assert_eq!(beside_a_step(4, 4, 8), (4, 4), "the owner said four");
        assert_eq!(beside_a_step(6, 8, 6), (5, 5), "everything offered");
        assert_eq!(beside_a_step(1, 1, 1), (1, 1), "one core");
        assert!(!this_step_is_the_owners(), "outside a forward");
        for (cpu_layers, seq_len) in [(0, 1), (9_997, 1), (9_997, 4), (9_997, 64)] {
            for owners in [true, false] {
                let seen = in_phase_pool(seq_len, cpu_layers, owners, false, || {
                    // A forward run meanwhile on this thread is its own.
                    let inner = in_phase_pool(1, 0, !owners, false, this_step_is_the_owners);
                    (this_step_is_the_owners(), inner)
                });
                assert_eq!(
                    seen,
                    (owners, !owners),
                    "{cpu_layers} layers, {seq_len} rows"
                );
            }
        }
        assert!(!this_step_is_the_owners(), "put back after the last");
    }

    /// A job handed to a pool thread reads its CALLER's tree positions — none,
    /// for an ordinary forward — whatever the thread running it has set: a
    /// thread waiting inside a tree's forward may run another forward, and it
    /// read the tree's positions ("a forward of 1 rows inside a tree of 4
    /// positions" between tests sharing the decode pool, #134).
    #[test]
    fn a_job_reads_its_callers_tree_positions_not_the_threads_it_runs_on() {
        use crate::inference::layers::{row_positions_now, RowPositions};
        let plain = std::thread::spawn(|| with_the_callers_scope(false, row_positions_now))
            .join()
            .unwrap();
        let tree = RowPositions::new(vec![5, 6, 6, 7]);
        assert_eq!(plain(), None, "the tree on this thread reached the job");
        assert_eq!(
            row_positions_now(),
            Some(vec![5, 6, 6, 7]),
            "the thread's own positions are put back after the job"
        );
        let carried = with_the_callers_scope(false, row_positions_now);
        drop(tree);
        assert_eq!(
            std::thread::spawn(carried).join().unwrap(),
            Some(vec![5, 6, 6, 7]),
            "a tree's forward handed to a pool keeps its positions"
        );
        // And which keys each row reads, which a card's tree attention reads.
        let t = crate::inference::draft_tree::DraftTree::new(4, vec![None, Some(0), None]).unwrap();
        let (positions, seen) = t.rows_for(4, 3).unwrap();
        let _tree = RowPositions::for_tree(positions, seen.clone());
        let carried = with_the_callers_scope(false, || {
            crate::inference::layers::tree_scope_now().and_then(|s| s.visibility)
        });
        assert_eq!(
            std::thread::spawn(carried).join().unwrap().as_deref(),
            Some(&seen),
            "a tree's forward handed to a pool keeps its rows' visibility"
        );
    }

    /// The attention override a speculating loop sets on its own thread is in
    /// force on the pool thread the step runs on — it was not, for every
    /// decode-shaped forward with processor layers.
    #[test]
    fn the_callers_attention_override_reaches_the_pool_thread() {
        assert!(
            rayon::current_thread_index().is_none(),
            "the test itself must start outside every pool"
        );
        let _forced = crate::inference::attn_kernel::ForceStandardAttnGuard::new(true);
        // A processor depth no other test uses (calibration state is shared).
        let (on_a_pool, seen) = in_phase_pool(1, 9_997, false, false, || {
            (
                rayon::current_thread_index().is_some(),
                crate::inference::attn_kernel::is_force_standard_attn(),
            )
        });
        assert!(
            on_a_pool,
            "the step ran on the calling thread: nothing was tested"
        );
        assert!(seen, "the caller's override did not reach the pool thread");
        drop(_forced);
        assert!(!crate::inference::attn_kernel::is_force_standard_attn());
        let seen = in_phase_pool(
            1,
            9_997,
            false,
            false,
            crate::inference::attn_kernel::is_force_standard_attn,
        );
        assert!(
            !seen,
            "an override the caller did not set appeared on the pool thread"
        );
    }

    /// The owner's prompt — and the owner's check of a few positions
    /// (`check_pool`, as llama.cpp's `n_threads_batch`) — run on
    /// the owner's width; the swarm's work and every one-token decode step do
    /// not. Asserted on the pool the work RAN on (`current_num_threads` inside
    /// it), not on a speed.
    #[test]
    fn only_the_owners_prompts_and_checks_run_on_the_owners_width() {
        let global = rayon::current_num_threads();
        let wide = global + 2;
        set_owner_prefill_threads_for_test(wide);
        // A processor depth no other test uses: the decode-shaped call below
        // touches that depth's calibration entry, which is shared state.
        let width = |seq_len, for_owner| {
            in_phase_pool(seq_len, 9_999, for_owner, false, rayon::current_num_threads)
        };
        assert_eq!(width(128, true), wide, "the owner's prompt: every core");
        assert_eq!(
            width(128, false),
            global,
            "the swarm's prompt: the contribution level"
        );
        assert_ne!(width(1, true), wide, "a decode token is never widened");
        assert_eq!(
            width(4, true),
            wide,
            "the owner's check of a few positions: every core"
        );
        assert_ne!(
            width(4, false),
            wide,
            "the swarm's check: the contribution level"
        );
        assert_eq!(
            in_phase_pool(128, 0, true, false, rayon::current_num_threads),
            global,
            "a forward with no processor layers has no prompt to read here"
        );
    }

    /// The swarm's check of a few positions — what every processor peer of a
    /// split runs for its coordinator — runs at the contribution level's width,
    /// not the width ONE position calibrated decode to; a decode step keeps the
    /// calibrated one. Asserted on the pool the work RAN on, with a depth's
    /// calibration settled at one thread. Fails with `SWARMLLM_CHECK_POOL=owner-only`.
    #[test]
    fn the_swarms_check_runs_at_the_contribution_width_not_the_decode_width() {
        // A processor depth no other test uses (calibration state is shared).
        const DEPTH: usize = 9_997;
        let contribution = swarm_check_threads();
        let width =
            |seq_len| in_phase_pool(seq_len, DEPTH, false, false, rayon::current_num_threads);
        let Some(calib) = calibration_for(DEPTH, false) else {
            // One core, or a pinned width: decode has no narrower width to
            // fall to, and the check still runs at the contribution width.
            assert_eq!(width(4), contribution.min(rayon::current_num_threads()));
            return;
        };
        calib.chosen.store(1, Ordering::Relaxed);
        assert_eq!(width(1), 1, "a decode step keeps the width it calibrated");
        for seq_len in [2, 4, 8, DECODE_SHAPED_MAX_TOKENS] {
            assert_eq!(
                width(seq_len),
                contribution,
                "the swarm's check of {seq_len} positions ran at the decode width"
            );
        }
        assert!(
            contribution <= rayon::current_num_threads()
                && contribution <= num_cpus::get_physical(),
            "never past what the owner offered, never on an SMT sibling"
        );
    }

    /// Drive a calibration the way `in_phase_pool` does — `next_index`, then
    /// `record` — with each width's step time from `ns`, until it settles.
    fn run_until_settled(c: &Calibration, ns: impl Fn(usize, usize) -> u64) -> usize {
        for step in 0..200 {
            let idx = c.next_index();
            c.record(idx, ns(c.candidates[idx], step));
            let chosen = c.chosen.load(Ordering::Relaxed);
            if chosen != 0 {
                return chosen;
            }
        }
        panic!("never settled");
    }

    /// **A narrower pick is taken only where it wins side by side** (#396).
    /// The gate's MoE arm: 4 threads decode faster than 3 at steady state, but
    /// a worker's first decode step reads slow and always falls on the widest
    /// — one such sample is enough to drop it as hopeless after the first
    /// cycle, and the search alone then settles on 3. Timed in alternation once
    /// the steps are steady, 4 is faster and is kept. Without the re-check the
    /// search's pick stands (the off arm, `confirm: false`).
    #[test]
    fn a_narrower_pick_is_taken_only_when_it_wins_side_by_side() {
        let moe_arm = |threads: usize, step: usize| match (threads, step) {
            (4, 0..=5) => 120_000_000,
            (4, _) => 47_000_000,
            _ => 53_000_000,
        };
        let off = Calibration::new(vec![4, 3], false);
        assert_eq!(
            run_until_settled(&off, moe_arm),
            3,
            "the search alone picks 3"
        );
        let on = Calibration::new(vec![4, 3], true);
        assert_eq!(
            run_until_settled(&on, moe_arm),
            4,
            "the side-by-side re-check keeps the faster widest"
        );
    }

    /// The re-check does not talk decode out of a real win: the Ryzen's dense
    /// 3B, 4 of 8 at 60 ms against 129, still moves to 4.
    #[test]
    fn a_real_win_survives_the_side_by_side_recheck() {
        let ryzen = |threads: usize, _step: usize| match threads {
            8 => 129_000_000,
            6 => 78_000_000,
            4 => 60_000_000,
            _ => 88_000_000,
        };
        let on = Calibration::new(vec![8, 6, 4, 2], true);
        assert_eq!(run_until_settled(&on, ryzen), 4);
        // The re-check alternates the widest and the pick, never another.
        let st = on.state.lock().unwrap();
        let c = st.confirming.as_ref().expect("the re-check ran");
        assert_eq!(c.pick, 2);
        assert_eq!(c.ns[0].len(), CONFIRM_SAMPLES);
        assert_eq!(c.ns[1].len(), CONFIRM_SAMPLES);
        assert!(st.proving.is_none(), "a narrower pick is never proved");
    }

    /// **The owner's decode of experts in RAM may use every physical core**
    /// (#399), never more, never fewer than the contribution's width, and
    /// none wider where no owner width was passed or the A/B switch is off.
    #[test]
    fn the_owners_experts_in_ram_decode_reaches_every_physical_core() {
        // The 8-core laptop at the default contribution (4 offered).
        assert_eq!(owner_decode_width(4, 8, 8, false), 8);
        assert_eq!(
            owner_decode_width(4, 8, 8, true),
            4,
            "SWARMLLM_OWNER_DECODE=contribution"
        );
        assert_eq!(
            owner_decode_width(4, 0, 8, false),
            4,
            "no owner width passed"
        );
        // An owner width counting SMT siblings stays on physical cores.
        assert_eq!(owner_decode_width(4, 16, 8, false), 8);
        // A node at Maximum: the owner's width is the contribution's.
        assert_eq!(owner_decode_width(8, 8, 8, false), 8);
        // An explicit max_cpu_threads below the contribution never narrows it.
        assert_eq!(owner_decode_width(6, 4, 8, false), 6);
        // Its candidates reach the owner's width and keep the measured optima.
        assert_eq!(
            decode_candidates(owner_decode_width(4, 8, 8, false), 8),
            vec![8, 6, 4, 2]
        );
        // Its default is the contribution's width, or the widest candidate
        // within it where that width is not a candidate.
        assert_eq!(owner_default_index(&[8, 6, 4, 2], 4), 2);
        assert_eq!(owner_default_index(&[8, 6, 4, 2], 5), 2);
        assert_eq!(owner_default_index(&[12, 9, 6, 3], 6), 2);
        assert_eq!(owner_default_index(&[8, 6, 4, 2], 8), 0);
    }

    /// The owner's calibration of experts in RAM: 8 of 8 cores offered, 4 the
    /// contribution's width (`base` 2), the widest's first steps slow.
    fn owner_calibration() -> Calibration {
        let mut c = Calibration::new(vec![8, 6, 4, 2], true);
        c.for_the_owner = true;
        c.base = 2;
        c
    }

    /// **A width wider than the contribution's must WIN side by side** (#399).
    /// Qwen3-30B-A3B Q2_K on 2026-11-04 (`cg/ab399v.sh`): the search read
    /// `8:82ms 6:39ms 4:35ms 2:43ms` — 8 slow only in its first steps — and the
    /// re-check against the widest read 8 and 4 equal, so the widest stayed and
    /// decoded 20.1 tok/s where 4 decoded 21.9. Against the contribution's
    /// width as the default, the tie keeps 4.
    #[test]
    fn a_tie_keeps_the_contributions_width() {
        let qwen3_30b = |threads: usize, step: usize| match (threads, step) {
            (8, 0..=5) => 82_000_000,
            (8, _) => 36_000_000,
            (6, _) => 39_000_000,
            (4, _) => 36_000_000,
            _ => 43_000_000,
        };
        let mut widest_default = owner_calibration();
        widest_default.base = 0;
        assert_eq!(
            run_until_settled(&widest_default, qwen3_30b),
            8,
            "the widest as the default keeps 8 on the tie"
        );
        assert_eq!(run_until_settled(&owner_calibration(), qwen3_30b), 4);
    }

    /// The other half: gpt-oss-20b, experts of 16 layers in RAM, where 8
    /// threads re-checked ~11% faster than 4 and decoded 16.2 tok/s against
    /// 14.2 — the wider width is still taken, after a side-by-side win against
    /// the contribution's.
    #[test]
    fn a_wider_width_that_wins_side_by_side_is_taken() {
        let gpt_oss = |threads: usize, step: usize| match (threads, step) {
            (8, 0..=3) => 73_000_000,
            (8, _) => 49_000_000,
            (6, _) => 52_000_000,
            (4, _) => 55_000_000,
            _ => 85_000_000,
        };
        let c = owner_calibration();
        assert_eq!(run_until_settled(&c, gpt_oss), 8);
        let st = c.state.lock().unwrap();
        let r = st.confirming.as_ref().expect("the re-check ran");
        assert_eq!((r.base, r.pick), (2, 0), "8 timed against 4, not 6");
        assert_eq!(r.ns[0].len(), CONFIRM_SAMPLES);
        assert_eq!(r.ns[1].len(), CONFIRM_SAMPLES);
    }

    /// Narrower than the default is taken only where it wins side by side: a
    /// flat machine whose search reads 2 threads ~9% ahead of the
    /// contribution's 4, and whose steady steps read them equal, keeps 4.
    #[test]
    fn a_narrower_width_than_the_contributions_needs_a_side_by_side_win() {
        let search = |threads: usize, step: usize| match (threads, step) {
            (8, 0..=5) => 90_000_000,
            (8, _) => 60_000_000,
            (6, _) => 58_000_000,
            (4, _) => 55_000_000,
            _ => 50_000_000,
        };
        let flat = |threads: usize| if threads == 8 { 60_000_000 } else { 55_000_000 };
        let c = owner_calibration();
        assert_eq!(run_search_then_paired(&c, search, flat), 4);
        let st = c.state.lock().unwrap();
        let r = st
            .confirming
            .as_ref()
            .expect("the search nominated 2, the re-check ran");
        assert_eq!((r.base, r.pick), (2, 3), "2 timed against 4");
    }

    /// Drive a calibration as [`run_until_settled`] does, timing a step by
    /// `search` until the paired re-check begins and by `paired` once it has:
    /// a machine whose search reads differently from its steady steps (#599).
    fn run_search_then_paired(
        c: &Calibration,
        search: impl Fn(usize, usize) -> u64,
        paired: impl Fn(usize) -> u64,
    ) -> usize {
        for step in 0..200 {
            let confirming = c.state.lock().unwrap().confirming.is_some();
            let idx = c.next_index();
            let threads = c.candidates[idx];
            let ns = if confirming {
                paired(threads)
            } else {
                search(threads, step)
            };
            c.record(idx, ns);
            let chosen = c.chosen.load(Ordering::Relaxed);
            if chosen != 0 {
                return chosen;
            }
        }
        panic!("never settled");
    }

    /// **The search nominates, the side-by-side re-check decides** (#599). The
    /// 8-core laptop: 4 threads decode ~7% faster than 8 and the search reads
    /// it so — under the search's 15% it never reached the re-check and 8 was
    /// kept (the strict arm, `SWARMLLM_DECODE_SCREEN=strict`); screened at 5%,
    /// the re-check times 4 against 8 and takes it.
    #[test]
    fn a_modest_win_is_nominated_by_the_search_and_taken_side_by_side() {
        let laptop = |threads: usize| match threads {
            8 => 100_000_000,
            6 => 96_000_000,
            4 => 93_000_000,
            _ => 118_000_000,
        };
        let loose = Calibration::new(vec![8, 6, 4, 2], true);
        assert_eq!(run_search_then_paired(&loose, |t, _| laptop(t), laptop), 4);
        let mut strict = Calibration::new(vec![8, 6, 4, 2], true);
        strict.loose = false;
        assert_eq!(run_search_then_paired(&strict, |t, _| laptop(t), laptop), 8);
        assert!(
            strict.state.lock().unwrap().confirming.is_none(),
            "the strict search never asked the re-check"
        );
    }

    /// A flat machine whose search reads a narrower width ahead by noise keeps
    /// the widest: the re-check, timing both side by side, reads them equal.
    #[test]
    fn a_search_reading_noise_is_not_taken_once_timed_side_by_side() {
        let noisy = |threads: usize, _step: usize| match threads {
            8 => 60_000_000,
            6 => 58_000_000,
            4 => 57_000_000,
            _ => 55_000_000,
        };
        let c = Calibration::new(vec![8, 6, 4, 2], true);
        assert_eq!(run_search_then_paired(&c, noisy, |_| 60_000_000), 8);
        assert!(
            c.state.lock().unwrap().confirming.is_some(),
            "the screen nominated and the re-check ran"
        );
    }

    /// Drive a calibration as [`run_until_settled`] does, timing a step by
    /// `burst` while the search and the re-check run and by `in_blocks` once a
    /// proof in blocks has begun — the two readings of a machine where they
    /// differ (#453). `in_blocks` is told whether the width just changed.
    fn run_with_a_proof(
        c: &Calibration,
        burst: impl Fn(usize, usize) -> u64,
        in_blocks: impl Fn(usize, bool) -> u64,
    ) -> usize {
        let mut last = 0;
        for step in 0..200 {
            let proving = c.state.lock().unwrap().proving.is_some();
            let idx = c.next_index();
            let threads = c.candidates[idx];
            let ns = if proving {
                in_blocks(threads, threads != last)
            } else {
                burst(threads, step)
            };
            last = threads;
            c.record(idx, ns);
            let chosen = c.chosen.load(Ordering::Relaxed);
            if chosen != 0 {
                return chosen;
            }
        }
        panic!("never settled");
    }

    /// **A wider pick that does not hold in blocks goes back to the default**
    /// (#453). v0.3.288's `moe/cand/3`: the re-check read "4:63ms against
    /// 8:46ms" and took 8, which then decoded the whole reply at 63 ms a token
    /// where workers keeping 4 decoded at 45-48. Timed in blocks, the proof
    /// sees that and keeps 4; without it (`SWARMLLM_DECODE_PROVE=0`) the
    /// re-check's 8 stands.
    #[test]
    fn a_wider_pick_that_is_slower_in_blocks_goes_back_to_the_default() {
        let burst = |threads: usize, _step: usize| match threads {
            8 => 46_000_000,
            6 => 70_000_000,
            4 => 63_000_000,
            _ => 90_000_000,
        };
        let in_blocks = |threads: usize, _switched: bool| match threads {
            8 => 63_000_000,
            _ => 46_000_000,
        };
        let mut off = owner_calibration();
        off.prove = false;
        assert_eq!(
            run_with_a_proof(&off, burst, in_blocks),
            8,
            "the re-check alone takes 8"
        );
        let on = owner_calibration();
        assert_eq!(run_with_a_proof(&on, burst, in_blocks), 4);
        let st = on.state.lock().unwrap();
        let p = st.proving.as_ref().expect("the proof ran");
        assert_eq!((p.base, p.pick), (2, 0), "8 proved against 4");
        let counted = 2 * (PROVE_BLOCK_STEPS - PROVE_SETTLE_STEPS);
        assert_eq!((p.ns[0].len(), p.ns[1].len()), (counted, counted));
    }

    /// The other half: gpt-oss-20b's 8 threads hold ~11% over 4 in blocks
    /// too, so 8 is kept — the first step after each change of width reading
    /// slow does not move it.
    #[test]
    fn a_wider_pick_that_holds_in_blocks_is_kept() {
        let burst = |threads: usize, step: usize| match (threads, step) {
            (8, 0..=3) => 73_000_000,
            (8, _) => 49_000_000,
            (6, _) => 52_000_000,
            (4, _) => 55_000_000,
            _ => 85_000_000,
        };
        let in_blocks = |threads: usize, switched: bool| match (threads, switched) {
            (_, true) => 300_000_000,
            (8, false) => 49_000_000,
            _ => 55_000_000,
        };
        let c = owner_calibration();
        assert_eq!(run_with_a_proof(&c, burst, in_blocks), 8);
        assert!(c.state.lock().unwrap().proving.is_some(), "the proof ran");
        // 2026-11-14's gpt-oss arm: "4:44ms against 8:41ms" in blocks, under
        // 5% apart (the margin asked again sent it back to 4) — still a win.
        let near = |threads: usize, _switched: bool| match threads {
            8 => 41_900_000,
            _ => 44_000_000,
        };
        assert_eq!(run_with_a_proof(&owner_calibration(), burst, near), 8);
        // A tie in blocks goes back to the contribution's width.
        let tie = |_threads: usize, _switched: bool| 46_000_000;
        assert_eq!(run_with_a_proof(&owner_calibration(), burst, tie), 4);
    }

    /// The proof's blocks: pick, default, default, pick — neither width owns
    /// the reply's earlier or later steps.
    #[test]
    fn a_proofs_blocks_alternate_pick_default_default_pick() {
        let p = Proving {
            base: 2,
            pick: 0,
            rechecked: (0, 0),
            ns: [Vec::new(), Vec::new()],
            step: 0,
            recorded: 0,
        };
        let order: Vec<usize> = (0..PROVE_BLOCKS * PROVE_BLOCK_STEPS)
            .step_by(PROVE_BLOCK_STEPS)
            .map(|n| p.index_of_step(n))
            .collect();
        assert_eq!(order, vec![0, 2, 2, 0]);
        assert_eq!(p.index_of_step(PROVE_BLOCK_STEPS - 1), 0);
        assert_eq!(p.index_of_step(PROVE_BLOCK_STEPS), 2);
    }

    /// Every distance takes two blocks of the proof, one in each half of it, so
    /// steps that grow with the reply favour none.
    #[test]
    fn a_fetch_proof_times_each_distance_forwards_and_back() {
        for rule in FETCH_DISTANCES {
            let p = FetchProof::new(rule);
            assert_eq!(p.distance[0], rule);
            let mut all = p.distance;
            all.sort_unstable();
            assert_eq!(all, FETCH_DISTANCES);
        }
        let order: Vec<usize> = (0..FetchProof::STEPS)
            .step_by(PROVE_BLOCK_STEPS)
            .map(FetchProof::slot_of_step)
            .collect();
        assert_eq!(order, [0, 1, 2, 2, 1, 0]);
        // Two forwards at once: a step handed out past the last block.
        assert_eq!(FetchProof::slot_of_step(FetchProof::STEPS + 40), 0);
    }

    #[test]
    fn a_pool_leaves_the_rules_distance_only_for_one_clearly_faster() {
        assert_eq!(distance_to_keep([85_348, 74_177, 75_010]), 1);
        assert_eq!(distance_to_keep([45_950, 44_350, 42_750]), 2);
        assert_eq!(distance_to_keep([62_000, 61_200, 61_500]), 0, "a tie");
        assert_eq!(distance_to_keep([58_000, 64_000, 59_000]), 0);
    }

    /// The pool's threads hold the distance under test at every step, and the
    /// answer from the last one on.
    #[test]
    fn a_pools_threads_hold_the_distance_its_proof_kept() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let held = || pool.broadcast(|_| candle_core::quantized::repack::weight_prefetch());
        let p = FetchProof::new(0);
        while let Some(slot) = p.next(&pool, 28) {
            assert_eq!(p.next(&pool, 4), None, "a part of the model's layers");
            let ahead = p.distance[slot];
            assert_eq!(held(), [ahead; 2]);
            p.record(
                &pool,
                slot,
                if ahead == 1408 {
                    70_000_000
                } else {
                    80_000_000
                },
            );
        }
        assert_eq!(p.state.lock().unwrap().step, FetchProof::STEPS);
        assert_eq!(held(), [1408; 2]);
        let p = FetchProof::new(1408);
        while let Some(slot) = p.next(&pool, 28) {
            p.record(&pool, slot, 80_000_000);
        }
        assert_eq!(held(), [1408; 2], "none clearly faster: the rule's");
    }
}
