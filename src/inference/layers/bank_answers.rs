//! The processor's side of an expert bank's step (`moe_bank.cu`,
//! `moe_bank_ask` / `moe_bank_answer`): a banked layer's missing experts are
//! multiplied here, where they lie, while the card multiplies the ones it
//! holds, and their copies into the bank are made beside the step.
//!
//! Until 2026-12-31 a step copied every missing expert over the bus before it
//! could multiply by it: 42 copies of 1.63 MB a word of Qwen3-30B-A3B on an
//! 8 GB card, 11 of the word's 24 ms. The experts are in this machine's memory
//! already, behind a wider road to the processor than to the card.
//!
//! One thread watches a word a layer in memory the card writes to
//! ([`Mail::number`]) while steps run, multiplies what is asked and writes one
//! row a token back; another keeps the copies going on a card stream of their
//! own. Neither is ever waited for without a bound: the card takes a late
//! layer's experts over the bus itself, and [`Lateness`] stops the asking for a
//! while where that keeps happening. The answering thread calls nothing of the
//! card's: the running step waits for it, so it may wait for nothing the step
//! holds.
//!
//! Prior art: Ostinato (arXiv 2611.11533), unslothai/llama.cpp #677 — see
//! `moe_bank.cu`.

use super::answer_team::Team;
use super::moe_bank::{ExpertBank, BANK_MOST_TOKENS};
use super::{Activation, MoeFfn};
use candle_core::quantized::{matmul_task, QTensor, QuantizedRows, MATMUL_COLS_PER_TASK};
use candle_core::Result;
use std::sync::Arc;

/// Does the processor answer for the experts a bank misses?
/// `SWARMLLM_BANK_ANSWERS=0` is the A/B: every one copied inside the step.
/// On Windows as on Linux (2026-12-31: 1 answer in 70,000 came late there).
pub(crate) fn asked_for() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BANK_ANSWERS").as_deref() != Ok("0"))
}

/// A number from the environment, or `or`.
#[cfg(feature = "candle-cuda")]
fn number_from(name: &str, or: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(or)
}

/// How long the card waits for a layer's rows before it reads the experts
/// itself; [`patience_each_us`] longer for each pick asked. One that is not
/// there by then is on a processor busy elsewhere, and reading what it was
/// asked for in place costs about as long as the wait did.
#[cfg(feature = "candle-cuda")]
const PATIENCE_US: u64 = 3000;

/// How much longer the card waits for each pick asked of experts of `bytes`: an
/// answer reads them from memory once, 0.065 ms for 1.6 MB and 0.56 ms for
/// gpt-oss's 13 MB on a laptop, so the wait goes by their size, at 4 GB/s. A
/// fixed 0.4 ms called the larger ones late while they were on their way, and
/// the asking rested. Capped: a layer's 64 picks stay below the display driver's 2 s.
#[cfg(any(test, feature = "candle-cuda"))]
fn patience_each_us(bytes: usize) -> u64 {
    (bytes as u64 / 4000).clamp(400, 10_000)
}

/// Asks a late layer lets go by unasked, their experts read in place: a
/// processor taken for a moment is not waited for at each of the next layers.
#[cfg(feature = "candle-cuda")]
const HOLD_LAYERS: usize = 16;

/// Blocks of the fill beside the step: more take the link from the answers
/// (`moe_bank.cu`).
#[cfg(feature = "candle-cuda")]
const FILL_BLOCKS_BESIDE: usize = 2;

/// Megabytes of copies that may wait to cross beside the steps, all banks
/// together. A slot is given up when its copy is QUEUED, so a queue longer than
/// a step or two empties the slots of experts in use for ones that come after
/// they were wanted: a missing expert is then multiplied by the processor and
/// earns no copy. `SWARMLLM_BANK_BACKLOG_MB`.
#[cfg(feature = "candle-cuda")]
const BACKLOG_MB: usize = 64;

/// Threads the answer for a small expert spreads over, the watching one among
/// them. 1.6 MB is read in 0.065 ms, and two barriers cost as much: 3, 4 and 6
/// threads wrote Qwen3-30B-A3B at 80, 80 and 82 tokens a second.
#[cfg(any(feature = "candle-cuda", test))]
const ANSWER_THREADS: usize = 4;

/// Threads an answer spreads over where its experts are `expert_bytes` large and
/// `offered` may work for this request (`cpu_pools::threads_beside_a_step`: the
/// owner's own by every core, the swarm's by the contribution level's). A large
/// one is a read worth every core: 13 MB took four threads 0.5 ms, ten of the
/// 14.5 ms of a gpt-oss-20b word, and 4, 6 and 8 threads wrote it at 54.7, 60.4
/// and 62.9 tokens a second (Ryzen 7 5800H, eight cores, 2026-12-31). They stay
/// awake while replies are written ([`Team`]). `SWARMLLM_BANK_ANSWER_THREADS`.
#[cfg(any(feature = "candle-cuda", test))]
fn answer_threads(expert_bytes: usize, offered: usize) -> usize {
    let most = if expert_bytes > super::moe_bank::LARGE_EXPERT_BYTES {
        usize::MAX
    } else {
        ANSWER_THREADS
    };
    most.min(offered).max(1)
}

/// One pick of a step: the expert, the token (a row of the step) and its weight.
type Pick = (usize, usize, f32);

/// A step's `picks` of `ffn`, in expert order, summed a token: `out[t][j]` = the
/// sum of `weight * (down . act(gate . x[t], up . x[t]))[j]` — what
/// [`MoeFfn::experts_for_tokens`] makes of them, cut into tasks of 64 weight rows
/// for `team`: gate, up and the activation in one, then down. An expert several
/// tokens picked is read once for all of them.
fn answer_picks(
    ffn: &MoeFfn,
    picks: &[Pick],
    x: &[f32],
    hidden: usize,
    team: &mut Team,
    out: &mut [f32],
) -> Result<()> {
    const ROWS: usize = MATMUL_COLS_PER_TASK;
    let tokens = x.len() / hidden.max(1);
    if ffn.routing.weight_before_ffn
        || x.len() != tokens * hidden
        || out.len() != x.len()
        || picks.iter().any(|&(_, t, _)| t >= tokens)
    {
        candle_core::bail!(
            "not a step the processor answers: {} rows of {hidden}",
            x.len()
        )
    }
    // The experts picked, each with its picks' place in `picks`.
    let mut experts: Vec<([Arc<QTensor>; 3], std::ops::Range<usize>)> = Vec::new();
    for (at, &(e, ..)) in picks.iter().enumerate() {
        if at > 0 && picks[at - 1].0 == e {
            if let Some((_, theirs)) = experts.last_mut() {
                theirs.end = at + 1;
                continue;
            }
        }
        let held = ffn.experts.get(e).and_then(|e| {
            Some([
                e.gate.quantized_weight()?.clone(),
                e.up.quantized_weight()?.clone(),
                e.down.quantized_weight()?.clone(),
            ])
        });
        let Some(held) = held else {
            candle_core::bail!("no quantized expert {e} to answer with")
        };
        experts.push((held, at..at + 1));
    }
    let Some((first, _)) = experts.first() else {
        out.fill(0.0);
        return Ok(());
    };
    let width = first[0].shape().dims2()?.0;
    // Each picked expert's own biases on its gate, up and down (gpt-oss).
    let biases = experts
        .iter()
        .map(|(_, theirs)| {
            let e = picks[theirs.start].0;
            ffn.expert_biases.as_ref().map_or(Ok(None), |b| {
                let rows = [b.gate.row(e)?, b.up.row(e)?, b.down.row(e)?];
                if [rows[0].len(), rows[1].len(), rows[2].len()] != [width, width, hidden] {
                    candle_core::bail!("expert biases of the wrong width for this layer");
                }
                Ok(Some(rows))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let biased = |y: &mut [f32], x: usize, p: usize, at: usize| {
        if let Some(rows) = biases[x] {
            y.iter_mut().zip(&rows[p][at..]).for_each(|(v, b)| *v += b);
        }
    };
    // The rows as gate and up read them, once a type.
    let mut read: Vec<QuantizedRows> = Vec::new();
    let mut reads = Vec::with_capacity(experts.len());
    for ([gate, up, _], _) in &experts {
        let mut of = |w: &QTensor| -> Result<usize> {
            if let Some(at) = read.iter().position(|r| r.fits(w)) {
                return Ok(at);
            }
            read.push(w.quantize_rows(x)?);
            Ok(read.len() - 1)
        };
        reads.push([of(gate)?, of(up)?]);
    }
    /// Rows several tasks write, each its own spans.
    struct Apart(*mut f32);
    // SAFETY: every task writes the spans only it names.
    unsafe impl Sync for Apart {}
    impl Apart {
        /// # Safety
        /// `at..at + len` is inside the rows and no other task's.
        #[allow(clippy::mut_from_ref)]
        unsafe fn span(&self, at: usize, len: usize) -> &mut [f32] {
            unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
        }
    }
    let failed = std::sync::atomic::AtomicBool::new(false);
    let checked = |r: Result<()>| {
        if r.is_err() {
            failed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let mut act = vec![0f32; picks.len() * width];
    {
        let (acts, pieces) = (Apart(act.as_mut_ptr()), width.div_ceil(ROWS));
        let ran = team.run(experts.len() * pieces, &|i| {
            let (x, at) = (i / pieces, i % pieces * ROWS);
            let len = ROWS.min(width - at);
            let ([gate, up, _], theirs) = &experts[x];
            for p in theirs.clone() {
                let t = picks[p].1;
                let (mut g, mut u) = ([0f32; ROWS], [0f32; ROWS]);
                checked(matmul_task(gate, &read[reads[x][0]], t, at, &mut g[..len]));
                checked(matmul_task(up, &read[reads[x][1]], t, at, &mut u[..len]));
                biased(&mut g[..len], x, 0, at);
                biased(&mut u[..len], x, 1, at);
                // SAFETY: pick `p`'s outputs `at..at + len`, this task's alone.
                let a = unsafe { acts.span(p * width + at, len) };
                use crate::inference::fast_math::{
                    gelu_mul_into, silu_mul_into, situ_mul_into, swiglu_oai_mul_into,
                };
                match ffn.activation {
                    Activation::SiLU => silu_mul_into(&g[..len], &u[..len], a),
                    Activation::Gelu => gelu_mul_into(&g[..len], &u[..len], a),
                    Activation::SwigluOai => swiglu_oai_mul_into(&g[..len], &u[..len], a),
                    Activation::Situ => situ_mul_into(&g[..len], &u[..len], a),
                }
            }
        });
        checked(ran);
    }
    let acts = experts
        .iter()
        .map(|([_, _, down], theirs)| {
            down.quantize_rows(&act[theirs.start * width..theirs.end * width])
        })
        .collect::<Result<Vec<_>>>()?;
    let sums = Apart(out.as_mut_ptr());
    let ran = team.run(hidden.div_ceil(ROWS), &|i| {
        let at = i * ROWS;
        let len = ROWS.min(hidden - at);
        // SAFETY (both): every token's outputs `at..at + len`, this task's alone.
        (0..tokens).for_each(|t| unsafe { sums.span(t * hidden + at, len) }.fill(0.0));
        let mut y = [0f32; ROWS];
        for (x, (([_, _, down], theirs), a)) in experts.iter().zip(&acts).enumerate() {
            for (row, &(_, t, w)) in picks[theirs.clone()].iter().enumerate() {
                checked(matmul_task(down, a, row, at, &mut y[..len]));
                biased(&mut y[..len], x, 2, at);
                let sum = unsafe { sums.span(t * hidden + at, len) };
                sum.iter_mut().zip(&y).for_each(|(s, v)| *s += v * w);
            }
        }
    });
    checked(ran);
    if failed.into_inner() {
        candle_core::bail!("a step's experts could not be multiplied")
    }
    Ok(())
}

/// Where in the mapped memory a bank's words and rows lie.
#[derive(Debug, Clone, Copy)]
struct Mail {
    /// The word the card counts its asks in.
    number: usize,
    /// The word the processor repeats when the rows are there.
    answered: usize,
    /// `moe_bank.cu`'s `Asked`, then ids, weights and rows.
    asked: usize,
    /// The answer's rows.
    rows: usize,
    most_ids: usize,
    hidden: usize,
}

/// A cache line apart, so that neither side's word sits on a line the other
/// side writes.
const LINE: usize = 64;

/// The mail of `banks` (picks a step, hidden width) and the bytes it takes; the
/// first line is the card's count of late layers and, at [`QUEUED`], the copies it
/// queued.
const QUEUED: usize = 4;

fn lay_out(banks: &[(usize, usize)]) -> (Vec<Mail>, usize) {
    let words = |n: usize| (n * 4).div_ceil(LINE) * LINE;
    let mut at = LINE;
    let mut mail = Vec::with_capacity(banks.len());
    for &(most_ids, hidden) in banks {
        let number = at;
        let answered = number + LINE;
        let asked = answered + LINE;
        let rows_words = BANK_MOST_TOKENS * hidden;
        let rows = asked + words(4 + 2 * most_ids + rows_words);
        at = rows + words(rows_words);
        mail.push(Mail {
            number,
            answered,
            asked,
            rows,
            most_ids,
            hidden,
        });
    }
    (mail, at)
}

/// Late layers counted, and how long the asking rests for them.
#[derive(Debug, Default)]
pub(crate) struct Lateness {
    seen: u32,
    /// Late layers since the last quiet stretch, one forgiven every
    /// [`Self::FORGIVEN_AFTER`] steps.
    recent: u32,
    steps: u32,
    resting: u32,
    rest: u32,
}

impl Lateness {
    /// A late layer costs its step some 6 ms, once; asking saves 3-5 ms every
    /// step (Qwen3-30B-A3B on an 8 GB laptop card). So one in eight steps is
    /// worth it, and a model just loaded may be late a few times: at one in 32
    /// and four, three late layers of the first words rested it for 256 more,
    /// at 69 words a second for 80 (2026-12-31).
    const FORGIVEN_AFTER: u32 = 8;
    const TOO_MANY: u32 = 12;
    const FIRST_REST: u32 = 256;
    const LONGEST_REST: u32 = 16_384;

    /// One more step begins, `late` layers having been late since the start:
    /// does it ask? `Some(steps)` in the second place where a rest begins now.
    pub(crate) fn step(&mut self, late: u32) -> (bool, Option<u32>) {
        self.recent += late.wrapping_sub(self.seen);
        self.seen = late;
        if self.resting > 0 {
            self.resting -= 1;
            self.recent = 0;
            return (self.resting == 0, None);
        }
        self.steps += 1;
        if self.steps >= Self::FORGIVEN_AFTER {
            self.steps = 0;
            self.recent = self.recent.saturating_sub(1);
            if self.recent == 0 {
                self.rest = (self.rest / 2).max(Self::FIRST_REST / 2);
            }
        }
        if self.recent < Self::TOO_MANY {
            return (true, None);
        }
        self.rest = (self.rest.max(Self::FIRST_REST / 2) * 2).min(Self::LONGEST_REST);
        self.resting = self.rest;
        (false, Some(self.rest))
    }
}

/// Which way of filling a bank writes words faster on THIS machine: the
/// processor asked, or every copy made inside the step. Measured on the model's
/// own steps, because nothing else decides it: a miss costs the step either a
/// crossing of the bus (0.27 ms an expert on a laptop's 6 GB/s link, 0.06 on a
/// desktop's 25) or the processor's product, and both vary by machine and by
/// what else it is doing.
///
/// One word's step is timed from its beginning to the next one's. After the
/// bank has filled, blocks of [`Self::BLOCK`] steps alternate between the two
/// ways, mirrored so that neither has the warmer bank; the way with the shorter
/// mean step (the two slowest of each left out: something else had the machine)
/// is kept for [`Self::KEPT_FOR`] steps and then asked again.
///
/// Prior art: unslothai/llama.cpp #677 gained 12% where the link was slow and
/// lost on a fast one, with the choice left to a flag; `cpu_pools`' calibration
/// of the decode width is this repo's own pattern for it.
#[derive(Debug)]
pub(crate) struct Pace {
    /// When the last step began, in microseconds, and how it was run.
    last: Option<(u64, bool)>,
    /// Steps of the trial so far; past its end, steps the answer has served.
    at: u32,
    settled: Option<bool>,
    took: [Vec<u32>; 2],
}

/// What a trial found: the way kept, and the mean step of asking and of
/// copying, in microseconds.
pub(crate) type Settled = (bool, u32, u32);

impl Pace {
    /// Steps before the first trial: an empty bank misses nearly everything.
    const WARM: u32 = 64;
    const BLOCK: u32 = 10;
    /// The first steps of a block still pay for the change between the ways.
    const SKIPPED: u32 = 3;
    const BLOCKS: u32 = 8;
    const KEPT_FOR: u32 = 4096;
    /// A longer gap is a pause between replies, not a step.
    const LONGEST_STEP_US: u64 = 250_000;

    pub(crate) fn new() -> Self {
        Self {
            last: None,
            at: 0,
            settled: None,
            took: [Vec::new(), Vec::new()],
        }
    }

    /// Does block `b` of a trial ask? Asked, copied, copied, asked, and again.
    fn block_asks(b: u32) -> bool {
        matches!(b % 4, 0 | 3)
    }

    /// A step of one word (`one`) or more begins at `now`: does it ask?
    pub(crate) fn step(&mut self, now: u64, one: bool) -> (bool, Option<Settled>) {
        let before = self.last.take();
        if !one {
            return (self.settled.unwrap_or(true), None);
        }
        if let Some(asks) = self.settled {
            self.at += 1;
            if self.at < Self::KEPT_FOR {
                return (asks, None);
            }
            self.settled = None;
            self.at = Self::WARM;
        }
        // The step before this one, if it belongs to the trial and was no
        // block's first ones.
        let of_trial = |at: u32| at.checked_sub(Self::WARM);
        if let (Some((then, asked)), Some(i)) =
            (before, of_trial(self.at).and_then(|i| i.checked_sub(1)))
        {
            let gap = now.saturating_sub(then);
            if i % Self::BLOCK >= Self::SKIPPED && gap <= Self::LONGEST_STEP_US {
                self.took[usize::from(!asked)].push(gap as u32);
            }
        }
        let mut found = None;
        let asks = match of_trial(self.at) {
            None => true,
            Some(i) if i < Self::BLOCK * Self::BLOCKS => Self::block_asks(i / Self::BLOCK),
            Some(_) => {
                let [asked, copied] = &mut self.took;
                // Not the median: a word that misses many experts is the slow
                // step a reply waits for, and the one the two ways differ in.
                let mean = |v: &mut Vec<u32>| {
                    v.sort_unstable();
                    let kept = &v[..v.len().checked_sub(2).filter(|&n| n > 0)?];
                    let sum: u64 = kept.iter().map(|&us| u64::from(us)).sum();
                    Some((sum / kept.len() as u64) as u32)
                };
                let answer = match (mean(asked), mean(copied)) {
                    (Some(a), Some(c)) => {
                        found = Some((a <= c, a, c));
                        a <= c
                    }
                    // Nothing was timed (a pause at every step): as it was.
                    _ => true,
                };
                self.took = [Vec::new(), Vec::new()];
                self.settled = Some(answer);
                self.at = 0;
                self.last = Some((now, answer));
                return (answer, found);
            }
        };
        self.at += 1;
        self.last = Some((now, asks));
        (asks, None)
    }
}

#[cfg(feature = "candle-cuda")]
pub(crate) use card::seat_the_banks;

#[cfg(feature = "candle-cuda")]
mod card {
    use super::super::moe_bank::{BankForFills, PinnedHost};
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaContext};
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::cuda_backend::WrapErr;
    use candle_core::{DType, Device, Tensor};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};

    /// How long the two threads stay awake after a step began.
    const AWAKE: Duration = Duration::from_millis(60);

    /// A card stream the copies run on, made plainly: cudarc's own
    /// `new_stream` turns on its tracking of every buffer's last stream, which
    /// every operation of the model would then pay for.
    #[derive(Debug)]
    struct SideStream {
        context: Arc<CudaContext>,
        stream: sys::CUstream,
        done: sys::CUevent,
    }
    // SAFETY: CUDA's handles may be used from any thread that has their context
    // bound; each use here binds it first.
    unsafe impl Send for SideStream {}
    unsafe impl Sync for SideStream {}

    impl SideStream {
        fn new(card: &Device) -> Result<Self> {
            let context = card.as_cuda_device()?.cuda_stream().context().clone();
            context.bind_to_thread().w()?;
            let stream = result::stream::create(result::stream::StreamKind::NonBlocking).w()?;
            let done = result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).w()?;
            Ok(Self {
                context,
                stream,
                done,
            })
        }

        /// Everything given to it has run.
        fn drained(&self) -> Result<()> {
            self.context.bind_to_thread().w()?;
            // SAFETY: a live stream of the bound context.
            unsafe { result::stream::synchronize(self.stream) }.w()
        }
    }

    impl Drop for SideStream {
        fn drop(&mut self) {
            if self.drained().is_ok() {
                // SAFETY: made in `new`, drained, and not used again.
                unsafe {
                    let _ = result::event::destroy(self.done);
                    let _ = result::stream::destroy(self.stream);
                }
            }
        }
    }

    /// What the two threads and the steps share.
    #[derive(Debug)]
    struct Shared {
        memory: PinnedHost,
        mail: Vec<Mail>,
        /// Each bank's layer, without its bank (the answers never hold a bank:
        /// the banks hold them).
        layers: Vec<MoeFfn>,
        side: SideStream,
        /// The card's queue of copies and its table of banks, held for the
        /// kernels that are given their addresses.
        _queue: Tensor,
        _banks: Tensor,
        queue_at: u64,
        banks_at: u64,
        /// The copies ended for good (a card error): nothing is asked, so that
        /// no more slots are given to copies that never come.
        filled_no_more: AtomicBool,
        stop: AtomicBool,
        began: Instant,
        /// Microseconds after `began` until which steps may run.
        awake_until: AtomicU64,
        /// The team's helpers this step's answers may use: the owner's or the
        /// swarm's share.
        helpers: AtomicUsize,
        /// What the answers took, for the reply's line.
        answered_us: AtomicU64,
        answered_picks: AtomicU64,
        fills: AtomicU64,
    }

    impl Shared {
        fn now(&self) -> u64 {
            self.began.elapsed().as_micros() as u64
        }

        fn awake(&self) -> bool {
            self.now() < self.awake_until.load(Ordering::Relaxed)
        }

        /// The helpers that should be awake now.
        fn helping(&self) -> usize {
            if self.awake() {
                self.helpers.load(Ordering::Relaxed)
            } else {
                0
            }
        }

        fn word(&self, at: usize) -> &AtomicU32 {
            // SAFETY: `at` is one of `lay_out`'s line-aligned words inside the
            // block, which lives as long as `self`; the card's aligned stores
            // to it are atomic (CUDA C++ memory model).
            unsafe { AtomicU32::from_ptr(self.memory.host().add(at) as *mut u32) }
        }

        /// Bank `l`'s ask number `n`, multiplied and written back.
        fn answer(&self, l: usize, n: u32, picks: &mut Vec<Pick>, team: &mut Team) -> Result<()> {
            let mail = self.mail[l];
            let ffn = &self.layers[l];
            // SAFETY: `lay_out` gave this bank the header, `most_ids` ids and
            // weights and `BANK_MOST_TOKENS` rows from `asked`; the card wrote
            // them before the number read with `Acquire`, and writes the next
            // ask only once its step has taken (or given up) this answer. A
            // torn read after giving up makes rows nobody reads.
            let (k, ids, weights, rows, out) = unsafe {
                let head = self.memory.host().add(mail.asked) as *const i32;
                let tokens = head.read_volatile() as usize;
                let k = head.add(1).read_volatile() as usize;
                if tokens == 0 || tokens > BANK_MOST_TOKENS || k == 0 || tokens * k > mail.most_ids
                {
                    candle_core::bail!("an ask of {tokens} tokens and {k} picks each")
                }
                let ids = head.add(4);
                let weights = ids.add(mail.most_ids) as *const f32;
                let rows = weights.add(mail.most_ids);
                (
                    k,
                    std::slice::from_raw_parts(ids, tokens * k),
                    std::slice::from_raw_parts(weights, tokens * k),
                    std::slice::from_raw_parts(rows, tokens * mail.hidden),
                    std::slice::from_raw_parts_mut(
                        self.memory.host().add(mail.rows) as *mut f32,
                        tokens * mail.hidden,
                    ),
                )
            };
            picks.clear();
            picks.extend(
                ids.iter()
                    .zip(weights)
                    .enumerate()
                    .filter_map(|(i, (&e, &w))| {
                        let e = usize::try_from(e).ok()?;
                        (e < ffn.experts.len()).then_some((e, i / k, w))
                    }),
            );
            picks.sort_by_key(|&(e, ..)| e);
            answer_picks(ffn, picks, rows, mail.hidden, team, out)?;
            self.word(mail.answered).store(n, Ordering::Release);
            self.answered_picks
                .fetch_add(picks.len() as u64, Ordering::Relaxed);
            Ok(())
        }

        /// Answers whatever is asked, with `team`, until told to stop.
        fn answer_all(&self, mut team: Team) {
            let mut done: Vec<u32> = self
                .mail
                .iter()
                .map(|m| self.word(m.number).load(Ordering::Acquire))
                .collect();
            let mut picks = Vec::new();
            let mut idle = 0u32;
            while !self.stop.load(Ordering::Relaxed) {
                let mut any = false;
                for (l, seen) in done.iter_mut().enumerate() {
                    let n = self.word(self.mail[l].number).load(Ordering::Acquire);
                    if n == *seen {
                        continue;
                    }
                    *seen = n;
                    any = true;
                    team.wake(self.helping());
                    let began = Instant::now();
                    if let Err(e) = self.answer(l, n, &mut picks, &mut team) {
                        // The card gives the wait up and reads them itself.
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| {
                            tracing::warn!(error = %e, "expert bank: the processor could not answer for a layer");
                        });
                    }
                    self.answered_us
                        .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if any {
                    idle = 0;
                    continue;
                }
                idle += 1;
                if idle >= 1024 {
                    idle = 0;
                    team.wake(self.helping());
                    if !self.awake() {
                        std::thread::park_timeout(Duration::from_millis(50));
                        // Whoever is answered next finds them up.
                        team.wake(self.helping());
                    }
                }
                std::hint::spin_loop();
            }
        }

        /// Keeps the queued copies going, one launch at a time, until told to
        /// stop.
        fn fill_all(&self, blocks: i32) -> Result<()> {
            self.side.context.bind_to_thread().w()?;
            let mut launched = 0u32;
            while !self.stop.load(Ordering::Relaxed) {
                let want = self.word(QUEUED).load(Ordering::Acquire);
                if want == launched {
                    if self.awake() {
                        std::thread::sleep(Duration::from_micros(30));
                    } else {
                        std::thread::park_timeout(Duration::from_millis(50));
                    }
                    continue;
                }
                launched = want;
                self.fills.fetch_add(1, Ordering::Relaxed);
                // SAFETY: the queue and the table are this value's live card
                // buffers; what the table names is the banks', whose drop stops
                // this thread and drains the stream first (`BankAnswers::shut`).
                unsafe {
                    ffi::moe_bank_fill_beside(
                        self.queue_at as *mut _,
                        self.banks_at as *const _,
                        blocks,
                        self.side.stream as i64,
                    );
                    result::event::record(self.side.done, self.side.stream).w()?;
                }
                loop {
                    // SAFETY: recorded just above, destroyed only with `side`.
                    match unsafe { result::event::query(self.side.done) } {
                        Ok(()) => break,
                        Err(e) if e.0 == sys::CUresult::CUDA_ERROR_NOT_READY => {
                            std::thread::sleep(Duration::from_micros(30))
                        }
                        Err(e) => return Err(e).w(),
                    }
                }
            }
            Ok(())
        }
    }

    /// The answers of all of one model's banks.
    #[derive(Debug)]
    pub(crate) struct BankAnswers {
        shared: Arc<Shared>,
        threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
        lateness: Mutex<Lateness>,
        pace: Mutex<Pace>,
        /// Whether the step under way asks (said by its first bank).
        asking: AtomicBool,
        /// Helpers for the owner's requests, and for the swarm's.
        shares: [usize; 2],
        patience: i64,
        patience_each: i64,
    }

    /// Where one bank's asks go: the card addresses its kernels are given.
    #[derive(Debug, Clone)]
    pub(crate) struct Seat {
        pub(crate) answers: Arc<BankAnswers>,
        pub(crate) index: usize,
        pub(crate) most_ids: usize,
        pub(crate) number: u64,
        pub(crate) answered: u64,
        pub(crate) asked: u64,
        pub(crate) rows: u64,
        pub(crate) lates: u64,
        pub(crate) queued: u64,
        pub(crate) queue: u64,
        pub(crate) most_queued: i32,
    }

    impl BankAnswers {
        /// `a_copy`: the bytes of the largest expert its banks hold.
        fn new(
            card: &Device,
            layers: Vec<(MoeFfn, BankForFills)>,
            a_copy: usize,
        ) -> Result<Arc<Self>> {
            let (mail, bytes) = lay_out(
                &layers
                    .iter()
                    .map(|(_, b)| (b.most_ids, b.hidden))
                    .collect::<Vec<_>>(),
            );
            let mut memory = PinnedHost::from_the_driver(card, bytes)?;
            memory.bytes_mut().fill(0);
            // SAFETY: returns a constant.
            let queue_bytes = unsafe { ffi::moe_bank_queue_bytes() } as usize;
            let queue = Tensor::zeros(queue_bytes, DType::U8, card)?;
            let table: Vec<i64> = layers
                .iter()
                .flat_map(|(_, b)| {
                    [b.host, b.slot_base, b.bytes, b.coming, b.n_experts as u64].map(|v| v as i64)
                })
                .collect();
            let n = table.len();
            let banks = Tensor::from_vec(table, n, card)?;
            let side = SideStream::new(card)?;
            let khz = side
                .context
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)
                .w()?;
            let ticks = |us: u64| (us as i64) * i64::from(khz.max(1000)) / 1000;
            let shared = Arc::new(Shared {
                memory,
                mail,
                layers: layers.into_iter().map(|(ffn, _)| ffn).collect(),
                side,
                queue_at: super::super::moe_bank::card_address(&queue)?,
                banks_at: super::super::moe_bank::card_address(&banks)?,
                _queue: queue,
                _banks: banks,
                filled_no_more: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                began: Instant::now(),
                awake_until: AtomicU64::new(0),
                helpers: AtomicUsize::new(0),
                answered_us: AtomicU64::new(0),
                answered_picks: AtomicU64::new(0),
                fills: AtomicU64::new(0),
            });
            let width = |offered| match number_from("SWARMLLM_BANK_ANSWER_THREADS", 0) {
                0 => answer_threads(a_copy, offered),
                asked => asked,
            };
            let (owners, swarms) = crate::inference::cpu_pools::threads_beside_a_step();
            let (owners, swarms) = (width(owners), width(swarms));
            let team = Team::new(owners.max(swarms) - 1).map_err(candle_core::Error::wrap)?;
            let blocks = number_from("SWARMLLM_BANK_FILL_BLOCKS", FILL_BLOCKS_BESIDE) as i32;
            let (answering, filling) = (shared.clone(), shared.clone());
            // Made before its threads: where the second cannot be had, its drop
            // ends the first.
            let answers = Self {
                shared: shared.clone(),
                threads: Mutex::default(),
                lateness: Mutex::new(Lateness::default()),
                pace: Mutex::new(Pace::new()),
                asking: AtomicBool::new(true),
                shares: [owners - 1, swarms - 1],
                patience: ticks(PATIENCE_US),
                patience_each: ticks(patience_each_us(a_copy)),
            };
            let named = |name: &str| std::thread::Builder::new().name(name.into());
            let answering = named("bank-answers")
                .spawn(move || answering.answer_all(team))
                .map_err(candle_core::Error::wrap)?;
            answers.threads().push(answering);
            let filling = named("bank-fills")
                .spawn(move || {
                    if let Err(e) = filling.fill_all(blocks) {
                        filling.filled_no_more.store(true, Ordering::Relaxed);
                        tracing::error!(error = %e, "expert bank: the copies beside the steps stopped");
                    }
                })
                .map_err(candle_core::Error::wrap)?;
            answers.threads().push(filling);
            tracing::info!(
                banks = shared.mail.len(),
                threads = owners,
                threads_for_the_swarm = swarms,
                fill_blocks = blocks,
                mail_kb = bytes >> 10,
                "DIAG: the processor answers for the experts a bank misses (#366 (5))"
            );
            Ok(Arc::new(answers))
        }

        fn threads(&self) -> std::sync::MutexGuard<'_, Vec<std::thread::JoinHandle<()>>> {
            self.threads.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Bank `index`'s layer of a step begins: is it asked for? The step's
        /// first bank says for all of them. Only a step that asks keeps the
        /// threads awake.
        pub(crate) fn begins(&self, index: usize, tokens: usize) -> bool {
            let s = &self.shared;
            if index == 0 {
                let owners = crate::inference::cpu_pools::this_step_is_the_owners();
                s.helpers
                    .store(self.shares[usize::from(!owners)], Ordering::Relaxed);
                let late = s.word(0).load(Ordering::Relaxed);
                let (in_time, rests) = self
                    .lateness
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .step(late);
                let (quicker, found) = self
                    .pace
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .step(s.now(), in_time && tokens == 1);
                if let Some((asks, asked_us, copied_us)) = found {
                    tracing::info!(
                        asks,
                        asked_us,
                        copied_us,
                        "DIAG: a bank's step timed both ways: the processor asked, every expert copied inside the step"
                    );
                }
                self.asking.store(in_time && quicker, Ordering::Relaxed);
                if let Some(steps) = rests {
                    tracing::info!(
                        late,
                        steps,
                        "DIAG: the processor kept answering a bank late — its experts are copied inside the step for a while"
                    );
                }
            }
            let asks =
                self.asking.load(Ordering::Relaxed) && !s.filled_no_more.load(Ordering::Relaxed);
            if asks {
                let was_awake = s.awake();
                s.awake_until
                    .store(s.now() + AWAKE.as_micros() as u64, Ordering::Relaxed);
                if !was_awake {
                    self.threads().iter().for_each(|t| t.thread().unpark());
                }
            }
            asks
        }

        pub(crate) fn patience(&self) -> (i64, i64, i32) {
            (self.patience, self.patience_each, HOLD_LAYERS as i32)
        }

        /// Milliseconds the answers took, picks answered, launches of the fill.
        pub(crate) fn took(&self) -> (f64, u64, u64) {
            let s = &self.shared;
            (
                s.answered_us.load(Ordering::Relaxed) as f64 / 1e6,
                s.answered_picks.load(Ordering::Relaxed),
                s.fills.load(Ordering::Relaxed),
            )
        }

        /// Both threads ended and the copies drained: called by the first bank
        /// dropped, before any bank's buffers are freed.
        pub(crate) fn shut(&self) {
            self.shared.stop.store(true, Ordering::Release);
            let threads = std::mem::take(&mut *self.threads());
            for t in threads {
                t.thread().unpark();
                let _ = t.join();
            }
            if let Err(e) = self.shared.side.drained() {
                tracing::error!(error = %e, "expert bank: the copies' stream could not be drained");
            }
        }
    }

    impl Drop for BankAnswers {
        fn drop(&mut self) {
            self.shut();
        }
    }

    /// Gives every bank of a model a seat at one set of answers; how many got
    /// one. A layer whose products the two-launch step does not make (more
    /// picks than its sum takes) keeps copying inside the step.
    pub(crate) fn seat_the_banks(moes: Vec<(Arc<ExpertBank>, MoeFfn)>) -> Result<usize> {
        let mut moes: Vec<_> = moes
            .into_iter()
            .filter(|(bank, ffn)| bank.may_be_answered(ffn))
            .collect();
        let Some((first, _)) = moes.first() else {
            return Ok(0);
        };
        let card = first.card().clone();
        moes.retain(|(bank, _)| bank.on(&card));
        let a_copy = moes.iter().map(|(b, _)| b.slot_bytes()).max().unwrap_or(1);
        let answers = BankAnswers::new(
            &card,
            moes.iter()
                .map(|(bank, ffn)| {
                    let mut ffn = ffn.clone();
                    ffn.bank = None;
                    (ffn, bank.for_fills())
                })
                .collect(),
            a_copy,
        )?;
        let base = answers.shared.memory.device_address();
        let backlog = number_from("SWARMLLM_BANK_BACKLOG_MB", BACKLOG_MB) << 20;
        let most_queued = (backlog / a_copy.max(1)).clamp(1, 1 << 20) as i32;
        for (index, (bank, _)) in moes.iter().enumerate() {
            let mail = answers.shared.mail[index];
            bank.take_seat(Seat {
                answers: answers.clone(),
                index,
                most_ids: mail.most_ids,
                number: base + mail.number as u64,
                answered: base + mail.answered as u64,
                asked: base + mail.asked as u64,
                rows: base + mail.rows as u64,
                lates: base,
                queued: base + QUEUED as u64,
                queue: answers.shared.queue_at,
                most_queued,
            });
        }
        Ok(moes.len())
    }
}

#[cfg(feature = "candle-cuda")]
pub(crate) use card::Seat;

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn seat_the_banks(_moes: Vec<(std::sync::Arc<ExpertBank>, MoeFfn)>) -> Result<usize> {
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;

    /// A large expert is answered by every core offered, a small one by a few,
    /// and neither by more than the owner gives.
    #[test]
    fn a_large_expert_is_answered_by_every_core_offered() {
        let (small, large) = (1_630_000, 13_000_000);
        assert_eq!(answer_threads(large, 7), 7);
        assert_eq!(answer_threads(small, 7), ANSWER_THREADS);
        for bytes in [small, large] {
            assert_eq!(answer_threads(bytes, 2), 2);
            assert_eq!(answer_threads(bytes, 0), 1);
        }
    }

    use candle_core::{Device, Tensor};

    /// An answer is what the layer's own processor products make of the same
    /// picks, bit for bit, for one word or several, whoever helps.
    #[test]
    fn an_answer_is_the_layers_own_product() {
        let (n, hidden, width) = (6, 256, 512);
        let wave = |count: usize, seed: f32| -> Vec<f32> {
            (0..count).map(|i| (i as f32 * seed).sin() * 0.4).collect()
        };
        let q = |rows: usize, cols: usize, seed: f32, t: GgmlDType| {
            let v = Tensor::from_vec(wave(rows * cols, seed), (rows, cols), &Device::Cpu).unwrap();
            super::super::QMatMul::from_qtensor(QTensor::quantize(&v, t).unwrap()).unwrap()
        };
        for (t, down) in [
            (GgmlDType::Q2K, GgmlDType::Q3K),
            (GgmlDType::Q4K, GgmlDType::Q8_0),
        ] {
            let mut ffn = MoeFfn {
                gate: Tensor::zeros((n, hidden), candle_core::DType::F32, &Device::Cpu).unwrap(),
                experts: (0..n)
                    .map(|e| super::super::ExpertFfn {
                        gate: q(width, hidden, 0.011 + e as f32 * 0.003, t),
                        up: q(width, hidden, 0.017 + e as f32 * 0.005, t),
                        down: q(hidden, width, 0.023 + e as f32 * 0.007, down),
                    })
                    .collect(),
                stacked: None,
                prompt_card: None,
                bank: None,
                shared_gate: None,
                shared_down: None,
                shared_up: None,
                shared_gate_inp: None,
                n_experts_used: 3,
                routing: Default::default(),
                activation: Activation::SiLU,
                expert_scales: None,
                selection_bias: None,
                router_bias: None,
                expert_biases: None,
                gate_up_scales: None,
                beside: None,
            };
            let rows = |width: usize, seed: f32| {
                let v: Vec<f32> = wave(n * width, seed).iter().map(|v| v * 5.0).collect();
                super::super::ExpertRows::new(v, n, &Device::Cpu).unwrap()
            };
            for activation in [Activation::SiLU, Activation::Gelu, Activation::SwigluOai] {
                ffn.activation = activation;
                // gpt-oss: each expert's own biases beside its three weights.
                ffn.expert_biases = (activation == Activation::SwigluOai).then(|| {
                    Box::new(super::super::ExpertBiases {
                        gate: rows(width, 0.31),
                        up: rows(width, 0.37),
                        down: rows(hidden, 0.41),
                    })
                });
                for (tokens, picks) in [
                    (1, vec![(4, 0, 0.7f32)]),
                    (1, vec![(0, 0, 0.2), (3, 0, 0.5), (5, 0, 0.3)]),
                    (1, vec![]),
                    (3, vec![(1, 0, 0.9), (1, 2, 0.4), (2, 2, 0.6), (5, 0, 0.1)]),
                ] {
                    let x = wave(tokens * hidden, 0.19);
                    let mut batches = vec![Vec::new(); n];
                    picks.iter().for_each(|&(e, t, w)| batches[e].push((t, w)));
                    let mut want = vec![0f32; tokens * hidden];
                    ffn.experts_for_tokens(&x, &batches, 0..tokens, hidden, &mut want)
                        .unwrap();
                    for helpers in [0, 3] {
                        let mut team = Team::new(helpers).unwrap();
                        team.wake(helpers);
                        let mut got = vec![9f32; tokens * hidden];
                        answer_picks(&ffn, &picks, &x, hidden, &mut team, &mut got).unwrap();
                        assert_eq!(got, want, "{t:?} {activation:?} {picks:?}");
                    }
                }
            }
        }
    }

    /// The card waits by what an answer has to read: gpt-oss's experts are
    /// eight times Qwen3 30B-A3B's, and no size outwaits the display driver.
    #[test]
    fn the_wait_for_an_answer_goes_by_the_size_of_the_experts() {
        assert_eq!(patience_each_us(1_600_000), 400);
        assert_eq!(patience_each_us(13_200_000), 3300);
        assert!(64 * patience_each_us(usize::MAX) < 1_000_000);
    }

    /// No bank's words share a line with another's, and nothing overlaps.
    #[test]
    fn every_banks_mail_has_lines_of_its_own() {
        let banks = [(64, 2048), (64, 2048), (32, 1000)];
        let (mail, bytes) = lay_out(&banks);
        let mut spans = vec![(0, QUEUED + 4)];
        for (m, (most_ids, hidden)) in mail.iter().zip(banks) {
            let rows = BANK_MOST_TOKENS * hidden * 4;
            spans.push((m.number, 4));
            spans.push((m.answered, 4));
            spans.push((m.asked, 16 + 8 * most_ids + rows));
            spans.push((m.rows, rows));
        }
        for w in spans.windows(2) {
            assert_eq!(w[1].0 % LINE, 0);
            assert!(w[0].0 + w[0].1 <= w[1].0, "{w:?}");
        }
        let last = spans[spans.len() - 1];
        assert!(last.0 + last.1 <= bytes);
    }

    /// The way that writes words faster is kept, whichever it is, and asked
    /// again later; pauses and steps of several words are not timed.
    #[test]
    fn the_quicker_way_is_kept_and_asked_for_again() {
        for (asked_us, copied_us) in [(15_000, 20_000), (20_000, 15_000)] {
            let (mut pace, mut now) = (Pace::new(), 0);
            let mut trials = Vec::new();
            for i in 0..3 * u64::from(Pace::KEPT_FOR) {
                let (asks, found) = pace.step(now, true);
                if let Some(found) = found {
                    trials.push(i);
                    assert_eq!(found, (asked_us < copied_us, asked_us, copied_us));
                    assert_eq!(asks, asked_us < copied_us);
                }
                now += u64::from(if asks { asked_us } else { copied_us });
                // A pause between replies, and a check of several words.
                if i % 50 == 49 {
                    now += 3_000_000;
                    pace.step(now, false);
                    now += 40_000;
                }
            }
            assert!(trials.len() >= 2, "{trials:?}");
            assert!(trials[0] < 200, "{trials:?}");
        }
    }

    /// A few late layers in a row stop the asking for a while, longer each
    /// time; one now and then does not.
    #[test]
    fn asking_rests_where_the_answers_keep_coming_late() {
        let mut l = Lateness::default();
        // A model just loaded, then a layer now and then.
        let mut late = 4;
        for i in 0..2000 {
            if i % 10 == 0 {
                late += 1;
            }
            assert_eq!(l.step(late), (true, None), "step {i}");
        }
        late += Lateness::TOO_MANY;
        let (asks, first) = l.step(late);
        assert!(!asks);
        let first = first.expect("no rest began");
        let mut steps = 0;
        while !l.step(late).0 {
            steps += 1;
            assert!(steps < 100_000);
        }
        assert_eq!(steps + 1, first);
        late += Lateness::TOO_MANY;
        let (asks, second) = l.step(late);
        assert!(!asks);
        assert_eq!(second, Some(2 * first));
    }
}
