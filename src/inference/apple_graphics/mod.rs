//! A prompt's matrix products on the graphics of an Apple Silicon Mac
//! (`docs/plans/apple_gpu.md`; [`ASKED`] turns it off).
//!
//! Reading a prompt is multiplying the same weights by hundreds of rows, which
//! those graphics do faster than the processor; writing a word is one row, and
//! both wait for the same memory. The weight stays where the processor's own
//! kernels read it (`QTensor::four_rows`): nothing is copied, nothing is held
//! twice.
//!
//! **Metal fails without saying so** (candle #4105: wrong rows for an input at
//! an offset; #3705: an error dropped), so no product leaves here unchecked.
//! Every row of every product is checked against the processor's own reading of
//! the weight, by one random vector ([`Checked`]): a tile left out, a block
//! read shifted, a command that never ran and an earlier product handed back all
//! fail it. One failure and the graphics are off for this process, that product
//! being done again on the processor.
//!
//! Which of the two is faster depends on the chip, the weight's shape and the
//! number of rows, so both are timed on the prompt itself ([`Times`]): a model's
//! layers ask for the same few shapes again and again.
//!
//! **Both at once** ([`AtOnce`]): the two share the memory and not the arithmetic, so
//! the first rows of a product go to the graphics while the processor multiplies the
//! rest, each as many as it does in the same time. They took turns
//! before (2027-01-02), one waiting for the other.
//!
//! This file is the part that is plain arithmetic and decisions, tested on every
//! system with graphics that are made to fail ([`tests`]); `metal.rs` is the chip.
//!
//! Prior art: Freivalds (1977) for the check, and Slalom (Tramèr and Boneh, ICLR
//! 2019), where a trusted processor so checks the matrix products a graphics card
//! did for it; FusionML (arXiv 2607.22785) for the rows shared by both sides of an
//! Apple chip, 1.15-1.38 times as fast on five of them, and for its trap: how many
//! each side takes is measured while both work, since each is slower then; llama.cpp's `ggml-metal` for the tile product and for a buffer
//! laid over memory that starts in the middle of a page.

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Result as CandleResult, Storage, Tensor};
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use swarmllm_types::{AppleGraphics, SidesShared, SidesTimed};

pub(crate) mod attention;
mod mark;
#[cfg(target_os = "macos")]
mod metal;

/// `SWARMLLM_APPLE_GRAPHICS=0` leaves a Mac's prompts to its processor; `any` lets
/// its graphics read them also where the chip calls itself older than an M1
/// (GitHub's virtual Macs do).
#[cfg(target_os = "macos")]
pub(crate) const ASKED: &str = "SWARMLLM_APPLE_GRAPHICS";

/// The fewest rows ever sent there: below a tile of them no chip gains.
const FEWEST_ROWS: usize = 32;

/// The rows of a tile there (`product.metal`), and the fewest left to the processor
/// beside it: what its widest kernels take at a time.
const TILE_ROWS: usize = 32;
const FEWEST_BESIDE: usize = 8;

/// What these files are, for what is remembered of them ([`mark::Build`]): a
/// release that changes none of them would only do the same again.
#[cfg(target_os = "macos")]
const SOURCES: u64 = {
    // FNV-1a.
    const fn on(mut h: u64, bytes: &[u8]) -> u64 {
        let mut i = 0;
        while i < bytes.len() {
            h = (h ^ bytes[i] as u64).wrapping_mul(0x100_0000_01b3);
            i += 1;
        }
        h
    }
    let h = on(0xcbf2_9ce4_8422_2325, include_bytes!("mod.rs"));
    let h = on(h, include_bytes!("attention.rs"));
    let h = on(h, include_bytes!("metal.rs"));
    let h = on(h, include_bytes!("product.metal"));
    on(h, include_bytes!("attention.metal"))
};

/// Why the graphics did not answer. Each is a reason to do the product on the
/// processor, and to ask them no more.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub(crate) enum Fault {
    /// No device, or one without the matrix instructions (before Apple7, the M1).
    #[cfg(target_os = "macos")]
    #[error("no usable graphics: {0}")]
    None(String),
    /// Metal refused to make something: a buffer, a kernel.
    #[error("the graphics refused: {0}")]
    Refused(String),
    /// A command ended in an error.
    #[error("the graphics failed: {0}")]
    Failed(String),
    /// A command had not ended after this long.
    #[error("the graphics had not answered after {0:?}")]
    TooLong(Duration),
    /// The answer is not the product.
    #[error("the graphics answered row {row} of {rows} wrongly")]
    Wrong { row: usize, rows: usize },
}

impl Fault {
    const WRONG: &'static str = "wrong";

    /// For the swarm (`swarmllm_types::AppleGraphics::trouble`).
    fn word(&self) -> &'static str {
        match self {
            #[cfg(target_os = "macos")]
            Self::None(_) => "too_old",
            Self::Refused(_) => "refused",
            // macOS ends a command that holds the screen up: a reason of its own, and one to make them shorter.
            Self::Failed(why) if why.contains("nteractivity") => "held_the_screen_up",
            Self::Failed(_) => "failed",
            Self::TooLong(_) => "too_long",
            Self::Wrong { .. } => Self::WRONG,
        }
    }
}

/// The weights `product.metal` reads, and its kernel for each: every layout of four rows
/// there is (`repack::Kind`). A file called Q4_K_M holds four of them, and one weight of a
/// kind not read kept those that share its rows with the processor too: 673 of a Qwen3.5
/// 4B's 1,472 products (2027-01-02).
const READ: [(GgmlDType, &str); 7] = [
    (GgmlDType::Q4K, "product_q4k"),
    (GgmlDType::Q6K, "product_q6k"),
    (GgmlDType::Q5K, "product_q5k"),
    (GgmlDType::Q3K, "product_q3k"),
    (GgmlDType::Q2K, "product_q2k"),
    (GgmlDType::Q8_0, "product_q80"),
    (GgmlDType::Ptq1_0, "product_ptq"),
];

/// One weight's product: `rows` of `inputs` numbers become `rows` of `outputs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    pub(crate) outputs: usize,
    pub(crate) inputs: usize,
    pub(crate) rows: usize,
}

/// A chip that multiplies. `metal::Metal`, and in tests ones that fail.
pub(crate) trait Multiplier: Send {
    /// A weight as the chip reads it, kept beside the weight and dropped before
    /// its memory is.
    type Weight: Send + Sync + 'static;

    /// Can it read this type of weight?
    fn reads(&self, dtype: GgmlDType) -> bool {
        READ.iter().any(|(read, _)| *read == dtype)
    }

    fn weight(&self, q: &QTensor) -> Result<Self::Weight, Fault>;

    /// `lhs` times each weight, row by row; the answers are the chip's own
    /// memory until its next product, and the time is what the chip took
    /// (nothing where it does not say). `meanwhile` is called once it is at work.
    /// After an error it is not asked again.
    fn multiply(
        &mut self,
        asked: &[(&Self::Weight, Shape)],
        lhs: &[f32],
        limit: Duration,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<(Vec<&[f32]>, Duration), Fault>;
}

/// What a weight's products are checked by: a number an output, and the weight's
/// rows added up, each times its number — read by the PROCESSOR
/// (`QTensor::rows_summed`). Then `Σ by·y = x·sums` for every row `y` that is
/// `x` times the weight, and a `y` that is not one fails it unless its errors
/// happen to cancel against numbers it has never seen.
struct Checked {
    by: Vec<f32>,
    sums: Vec<f32>,
}

impl Checked {
    fn of(q: &QTensor, outputs: usize) -> Option<Self> {
        // Between 0.5 and 1.5, either sign: no output counts for little, no two
        // for the same.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let by: Vec<f32> = (0..outputs)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let size = 0.5 + (s >> 40) as f32 / (1u64 << 24) as f32;
                if s & 1 == 0 {
                    size
                } else {
                    -size
                }
            })
            .collect();
        let sums = q.rows_summed(&by)?;
        Some(Self { by, sums })
    }

    /// Copy one row of an answer out, and say how far it is from `x`'s product: a
    /// share of the line, past which (or no number) it is another's.
    ///
    /// The graphics add in another order than the check does, so the two sums
    /// differ by rounding: by about 5e-6 of the row's size (GitHub's virtual M1,
    /// every shape tried, 2026-12-31). The line is 200 times that. What passes
    /// under it — an error smaller than a thousandth of the row — is a tenth of
    /// what rounding the activations to 8 bits costs the processor's own product.
    fn takes(&self, x: &[f32], answered: &[f32], out: &mut [MaybeUninit<f32>]) -> f64 {
        const LANES: usize = 8;
        let (mut summed, mut squared) = ([0f32; LANES], [0f32; LANES]);
        let rows = answered.chunks(LANES).zip(self.by.chunks(LANES));
        for (out, (y, by)) in out.chunks_mut(LANES).zip(rows) {
            for (i, ((out, y), by)) in out.iter_mut().zip(y).zip(by).enumerate() {
                out.write(*y);
                summed[i] += by * y;
                squared[i] += y * y;
            }
        }
        let (mut wanted, mut size) = ([0f32; LANES], [0f32; LANES]);
        for (x, s) in x.chunks(LANES).zip(self.sums.chunks(LANES)) {
            for (i, (x, s)) in x.iter().zip(s).enumerate() {
                wanted[i] += x * s;
                size[i] += (x * s).abs();
            }
        }
        let all = |lanes: [f32; LANES]| lanes.iter().map(|v| *v as f64).sum::<f64>();
        let off = (all(summed) - all(wanted)).abs();
        if off == 0.0 {
            return 0.0;
        }
        // An infinite answer makes the line infinite too: no number either.
        off / (1e-3 * all(squared).sqrt() + 1e-5 * all(size))
    }
}

/// Is an error this share of its line a right answer's? One that is no number is not.
fn is_right(share: f64) -> bool {
    share <= 1.0
}

/// What one operation's answers were like, for whoever cannot see this Mac.
#[derive(Default)]
struct Seen {
    /// The largest error of a right answer, in percent of the line that makes it a wrong one.
    worst_pct: AtomicU32,
    longest_ms: AtomicU32,
    /// The largest kind both sides were timed at.
    largest: Mutex<Option<SidesTimed>>,
}

impl Seen {
    fn error(&self, share: f64) {
        self.worst_pct
            .fetch_max((share * 100.0).ceil() as u32, Ordering::Relaxed);
    }

    fn command(&self, took: Duration) {
        let ms = u32::try_from(took.as_millis()).unwrap_or(u32::MAX);
        self.longest_ms.fetch_max(ms, Ordering::Relaxed);
    }

    /// Both sides are known at a kind of `rows` and `products` multiplications, or what
    /// they take at once (0: not known).
    fn timed(
        &self,
        rows: usize,
        products: usize,
        [graphics_ms, processor_ms]: [f64; 2],
        at_once_ms: f64,
    ) {
        let millions = u32::try_from(products / 1_000_000).unwrap_or(u32::MAX);
        let mut largest = lock(&self.largest);
        if largest.is_none_or(|l| l.millions <= millions) {
            *largest = Some(SidesTimed {
                rows: u32::try_from(rows).unwrap_or(u32::MAX),
                millions,
                graphics_us: (graphics_ms * 1e3) as u32,
                processor_us: (processor_ms * 1e3) as u32,
                at_once_us: (at_once_ms * 1e3) as u32,
                ..Default::default()
            });
        }
    }

    fn told(&self) -> Option<SidesTimed> {
        let mut timed = (*lock(&self.largest))?;
        timed.worst_error_pct = self.worst_pct.load(Ordering::Relaxed).min(100) as u8;
        timed.longest_ms = self.longest_ms.load(Ordering::Relaxed);
        Some(timed)
    }
}

/// What either side did of the prompt being read, for the one line and the word to
/// the swarm when it is over. "The graphics may be used" said nothing of whether
/// they were (an M4's owner, 2026-12-31, had to ask macOS).
#[derive(Default)]
struct Reading {
    /// Read at every step of a reply: no lock there.
    under_way: AtomicBool,
    /// The forward that runs reads a piece of it. Said by the forward, not asked of a
    /// product: of a mixture of experts' prompt an expert gets a few rows, as a
    /// reply's word does, and a guesser beside the model takes the prompt's rows in
    /// with a step of its own, which was told in the prompt's place (2027-01-01).
    in_this_forward: AtomicBool,
    /// Products of the reply's own model are of a kind the chip reads.
    it_reads_them: AtomicBool,
    did: Mutex<[Did; 3]>,
    /// Tokens read, and the most in one forward.
    read: Mutex<[u32; 2]>,
    last: Mutex<Option<SidesShared>>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Did {
    products: u32,
    attentions: u32,
    took: Duration,
}

impl Reading {
    /// The reply's own model begins a forward of `rows`.
    fn a_forward_begins(&self, rows: usize) {
        if rows < FEWEST_ROWS {
            return;
        }
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
        let mut read = lock(&self.read);
        *read = [read[0].saturating_add(rows), read[1].max(rows)];
        self.under_way.store(true, Ordering::Relaxed);
        self.in_this_forward.store(true, Ordering::Relaxed);
    }

    fn did(&self, side: usize, products: u32, attentions: u32, took: Duration) {
        if !self.in_this_forward.load(Ordering::Relaxed) {
            return;
        }
        let did = &mut lock(&self.did)[side];
        did.products += products;
        did.attentions += attentions;
        did.took += took;
    }

    /// A forward ended, a guesser's too. `true` where it was the first after a prompt's last piece: that one is read.
    fn a_forward_is_over(&self) -> bool {
        if !self.under_way.load(Ordering::Relaxed)
            || self.in_this_forward.swap(false, Ordering::Relaxed)
            || !self.under_way.swap(false, Ordering::Relaxed)
        {
            return false;
        }
        let [graphics, processor, at_once] = std::mem::take(&mut *lock(&self.did));
        let [tokens, piece] = std::mem::take(&mut *lock(&self.read));
        let ms = |d: Did| u32::try_from(d.took.as_millis()).unwrap_or(u32::MAX);
        tracing::info!(
            tokens,
            piece,
            graphics_products = graphics.products,
            graphics_attentions = graphics.attentions,
            graphics_ms = ms(graphics),
            processor_products = processor.products,
            processor_attentions = processor.attentions,
            processor_ms = ms(processor),
            at_once_products = at_once.products,
            at_once_ms = ms(at_once),
            "A prompt was read: what this Mac's graphics did of it, and its processor"
        );
        *lock(&self.last) = Some(SidesShared {
            graphics_calls: graphics.products + graphics.attentions,
            processor_calls: processor.products + processor.attentions,
            graphics_ms: ms(graphics),
            processor_ms: ms(processor),
            at_once_calls: at_once.products,
            at_once_ms: ms(at_once),
            tokens,
            piece,
        });
        true
    }
}

/// A weight's place beside its memory: how the chip reads it, how it is checked.
struct Known<W> {
    there: W,
    checked: Checked,
}

/// How long products of one kind took on each side, for [`Times::graphics_next`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct Times {
    tried: [u32; 2],
    /// Least nanoseconds a row.
    least: [f64; 2],
    /// Since when both are known.
    known: Option<Instant>,
    /// Calls in a row the faster side took over twice what the other had.
    late: u32,
}

const GRAPHICS: usize = 0;
const PROCESSOR: usize = 1;
/// Where [`Reading::did`] counts what both did at once.
const BOTH: usize = 2;

impl Times {
    /// Enough to pass over a first product that met cold caches.
    const TRIES: u32 = 3;

    /// How long an answer to "which is faster" stands: a game may have begun, or the Mac grown hot.
    const STANDS: Duration = Duration::from_secs(300);

    /// `true` as the last try is in and the faster side is known.
    fn note(&mut self, side: usize, took: Duration, rows: usize) -> bool {
        let a_row = took.as_nanos() as f64 / rows as f64;
        if self.known.is_some() {
            let late = a_row > 2.0 * self.least[1 - side];
            self.late = if late { self.late + 1 } else { 0 };
            if self.late >= Self::TRIES {
                *self = Self::default();
                return false;
            }
        }
        self.tried[side] += 1;
        self.least[side] = self.least[side].min(a_row);
        let known = self.tried[GRAPHICS].min(self.tried[PROCESSOR]) >= Self::TRIES;
        let now = known && self.known.is_none();
        if now {
            self.known = Some(Instant::now());
        }
        now
    }

    /// Both are to be tried again where their times have stood long enough by `now`.
    fn forget_what_is_old(&mut self, now: Instant) {
        if self
            .known
            .is_some_and(|at| now.duration_since(at) >= Self::STANDS)
        {
            *self = Self::default();
        }
    }

    /// Both sides' milliseconds for `rows`, in whole hundredths.
    fn of(&self, rows: usize) -> [f64; 2] {
        self.least
            .map(|ns| (ns * rows as f64 / 1e4).round() / 100.0)
    }

    /// Turn and turn about until both were tried, then the faster.
    fn graphics_next(&self) -> bool {
        let [graphics, processor] = self.tried;
        if graphics.min(processor) < Self::TRIES {
            graphics <= processor
        } else {
            self.least[GRAPHICS] < self.least[PROCESSOR]
        }
    }
}

impl Default for Times {
    fn default() -> Self {
        Self {
            tried: [0; 2],
            least: [f64::MAX; 2],
            known: None,
            late: 0,
        }
    }
}

/// How long products of one kind took with their rows shared by both sides, working at the
/// same time, and how they are shared.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AtOnce {
    tried: u32,
    /// Least nanoseconds a row.
    least: f64,
    /// The share of the rows that goes to the graphics. From each side's own time at
    /// first, then from what each took beside the other.
    share: Option<f64>,
    /// Calls in a row that gained nothing ([`Self::NO_GAIN`]).
    late: u32,
}

impl AtOnce {
    /// Sharing takes at most this much of the faster side's time alone, or it is not
    /// kept: on GitHub's virtual M1s of three cores it won 0 to 20 in 100 of a product
    /// and nothing of a prompt (2027-01-02), and while it runs the Mac has no side free.
    const AT_MOST: f64 = 0.85;

    /// Kept, and three calls in a row take over this much of the faster side's time
    /// alone: all is timed again. The side alone is held to twice the other's time
    /// ([`Times::note`]), which is too loose here: a try made before the Mac grew hot,
    /// or beside graphics still at a low clock, kept a share that was slower than the
    /// faster side for five minutes (found in review, 2027-01-02). Over one, since a
    /// side's time is its LEAST.
    const NO_GAIN: f64 = 1.1;

    /// The rows the graphics get, where sharing them is to be tried, or known to be worth
    /// it: whole tiles. `None` too where one side's part would be too small.
    fn rows_there(&self, alone: &Times, rows: usize) -> Option<usize> {
        alone.known?;
        let [graphics, processor] = alone.least;
        if self.tried >= Times::TRIES && self.least > Self::AT_MOST * graphics.min(processor) {
            return None;
        }
        // A side's speed is one over its time.
        let share = self.share.unwrap_or(processor / (graphics + processor));
        let there = (share * rows as f64 / TILE_ROWS as f64).round() as usize * TILE_ROWS;
        (there >= TILE_ROWS && there + FEWEST_BESIDE <= rows).then_some(there)
    }

    /// `rows` were shared, `there` of them the graphics', in `took`; each side had its
    /// part done after `sides`. `true` as the last try is in.
    fn note(
        &mut self,
        alone: &Times,
        took: Duration,
        rows: usize,
        there: usize,
        sides: [Duration; 2],
    ) -> bool {
        let a_row = took.as_nanos() as f64 / rows as f64;
        let late = self.tried >= Times::TRIES
            && a_row > Self::NO_GAIN * alone.least[0].min(alone.least[1]);
        self.late = if late { self.late + 1 } else { 0 };
        let [graphics, processor] = sides.map(|d| d.as_secs_f64());
        if graphics > 0.0 && processor > 0.0 {
            let (a, b) = (there as f64 / graphics, (rows - there) as f64 / processor);
            let (found, had) = (a / (a + b), there as f64 / rows as f64);
            self.share = Some((found + had) / 2.0);
        }
        self.tried += 1;
        self.least = self.least.min(a_row);
        self.tried == Times::TRIES
    }
}

impl Default for AtOnce {
    fn default() -> Self {
        Self {
            tried: 0,
            least: f64::MAX,
            share: None,
            late: 0,
        }
    }
}

/// Who does a product: one side, or the graphics that many of its rows and the processor the rest.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Turn {
    Graphics,
    Processor,
    Both(usize),
}

/// What is known of one kind of product.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Kind {
    alone: Times,
    at_once: AtOnce,
}

impl Kind {
    fn turn(&mut self, rows: usize, at_once: bool, now: Instant) -> Turn {
        self.alone.forget_what_is_old(now);
        if self.alone.known.is_none() {
            self.at_once = AtOnce::default();
        }
        match self.at_once.rows_there(&self.alone, rows) {
            Some(there) if at_once => Turn::Both(there),
            _ if self.alone.graphics_next() => Turn::Graphics,
            _ => Turn::Processor,
        }
    }

    /// Both did it. `true` where that is known now.
    fn both(&mut self, took: Duration, rows: usize, there: usize, sides: [Duration; 2]) -> bool {
        let known = self.at_once.note(&self.alone, took, rows, there, sides);
        if self.at_once.late >= Times::TRIES {
            *self = Self::default();
        }
        known
    }
}

/// Products that cost alike: the rows to within a factor of two, and each
/// weight's shape and type.
type AKind = (u32, Vec<(usize, usize, GgmlDType)>);

/// What came of a product there.
struct Done {
    out: Vec<Tensor>,
    took: Duration,
    /// How long each side was at its part, where both had one.
    sides: [Duration; 2],
}

pub(crate) struct Graphics<M: Multiplier> {
    chip: Mutex<M>,
    /// One switch for all they do: a command that did not end may still use the buffers the next would.
    off: AtomicBool,
    /// What a later worker is told, where one is kept.
    mark: Option<mark::Mark>,
    times: Mutex<HashMap<AKind, Kind>>,
    /// May both sides work on a product at once?
    at_once: bool,
    seen: Seen,
    attention: attention::Attention,
    reading: Reading,
    /// What the swarm is told of them, but for what [`Self::tell`] adds.
    are: AppleGraphics,
}

impl<M: Multiplier> Graphics<M> {
    pub(crate) fn new(chip: M, mark: Option<mark::Mark>) -> Self {
        Self {
            chip: Mutex::new(chip),
            off: AtomicBool::new(false),
            mark,
            times: Mutex::default(),
            // `SWARMLLM_APPLE_AT_ONCE=0` leaves each product to one side, for A/B inside one binary.
            at_once: std::env::var("SWARMLLM_APPLE_AT_ONCE").as_deref() != Ok("0"),
            seen: Seen::default(),
            attention: attention::Attention::default(),
            reading: Reading::default(),
            are: AppleGraphics::default(),
        }
    }

    /// The same, `ready` making the chip's kernels: the mark is held around that
    /// too, since it is the system's compiler and the chip's driver that do it.
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    fn opened(
        mark: Option<mark::Mark>,
        mut are: AppleGraphics,
        ready: impl FnOnce() -> Result<M, Fault>,
    ) -> Result<Self, Fault> {
        let say = |state: &str, trouble: &str, are: &AppleGraphics| {
            if let Some(mark) = &mark {
                mark.tell(AppleGraphics {
                    state: state.into(),
                    trouble: trouble.into(),
                    ..are.clone()
                });
            }
        };
        say("compiling", "", &are);
        let began = Instant::now();
        let chip = {
            let _inside = mark.as_ref().map(mark::Mark::inside);
            ready()
        };
        are.opened_ms = u32::try_from(began.elapsed().as_millis()).unwrap_or(u32::MAX);
        match chip {
            Ok(chip) => {
                say("on", "", &are);
                Ok(Self {
                    are,
                    ..Self::new(chip, mark)
                })
            }
            Err(fault) => {
                if let Some(mark) = &mark {
                    mark.failed(&fault);
                }
                say("off", fault.word(), &are);
                Err(fault)
            }
        }
    }

    /// What they did so far, for the node to pass on.
    fn tell(&self) {
        if let Some(mark) = &self.mark {
            let off = self.off.load(Ordering::Relaxed);
            mark.tell(AppleGraphics {
                state: if off { "off" } else { "on" }.into(),
                products: self.seen.told(),
                attention: self.attention.seen.told(),
                last_prompt: *lock(&self.reading.last),
                ..self.are.clone()
            });
        }
    }

    /// `ws`' products with `xs`, on whichever side is faster or on both at once;
    /// `here` does the rows it is given on the processor.
    pub(crate) fn products(
        &self,
        xs: &Tensor,
        ws: &[&QMatMul],
        here: impl Fn(&Tensor) -> CandleResult<Vec<Tensor>>,
    ) -> CandleResult<Vec<Tensor>> {
        if self.off.load(Ordering::Relaxed) {
            return here(xs);
        }
        let Some((weights, kind, rows)) = self.asked(xs, ws) else {
            let inputs = xs.dims().last().copied().unwrap_or(1).max(1);
            if xs.elem_count() / inputs < FEWEST_ROWS {
                return here(xs);
            }
            // A prompt's, and of a kind the chip does not read.
            let began = Instant::now();
            let out = here(xs)?;
            self.reading.did(PROCESSOR, 1, 0, began.elapsed());
            return Ok(out);
        };
        if self.reading.in_this_forward.load(Ordering::Relaxed) {
            self.reading.it_reads_them.store(true, Ordering::Relaxed);
        }
        let turn = {
            let mut times = lock(&self.times);
            let t = times.entry(kind.clone()).or_default();
            t.turn(rows, self.at_once, Instant::now())
        };
        // Who did it, in how long, and where both did each side's own part of that.
        let note = |turn, took, sides| {
            let side = match turn {
                Turn::Graphics => GRAPHICS,
                Turn::Processor => PROCESSOR,
                Turn::Both(_) => BOTH,
            };
            self.reading.did(side, 1, 0, took);
            let known = lock(&self.times).get_mut(&kind).and_then(|t| {
                let known = match turn {
                    Turn::Both(there) => t.both(took, rows, there, sides),
                    _ => t.alone.note(side, took, rows),
                };
                let at_once = (t.at_once.tried > 0).then_some(t.at_once.least * rows as f64 / 1e6);
                known.then(|| {
                    (
                        t.alone.of(rows),
                        at_once.unwrap_or_default(),
                        t.at_once.share,
                    )
                })
            });
            if let Some(([graphics_ms, processor_ms], at_once_ms, share)) = known {
                tracing::info!(rows, weights = ?kind.1, graphics_ms, processor_ms, at_once_ms, graphics_share = ?share,
                    "A prompt's product, timed on this Mac's graphics and its processor");
                let products = kind.1.iter().map(|(outputs, inputs, _)| outputs * inputs);
                self.seen.timed(
                    rows,
                    products.sum::<usize>() * rows,
                    [graphics_ms, processor_ms],
                    at_once_ms,
                );
                self.tell();
            }
        };
        let rows_there = match turn {
            Turn::Processor => {
                let began = Instant::now();
                let out = here(xs)?;
                note(turn, began.elapsed(), [Duration::ZERO; 2]);
                return Ok(out);
            }
            Turn::Graphics => rows,
            Turn::Both(there) => there,
        };
        let inside = self.mark.as_ref().map(mark::Mark::inside);
        let there = self.there(xs, &weights, rows, rows_there, &here);
        if let Some(inside) = inside {
            inside.over(match &there {
                Err(Asked::Graphics(fault)) => Some(fault),
                _ => None,
            });
        }
        match there {
            Ok(done) => {
                note(turn, done.took, done.sides);
                Ok(done.out)
            }
            Err(Asked::Tensor(e)) => Err(e),
            Err(Asked::NoNumber) => here(xs),
            Err(Asked::Graphics(fault)) => {
                self.no_more(&fault);
                here(xs)
            }
        }
    }

    /// Is a prompt read on the chip: nothing wrong with it, and this model's weights such as it reads? Known
    /// from the first piece on. Of other weights a larger piece gains nothing (841 tokens in 21 s at 128 and
    /// 23 at 512 on a processor alone, GitHub's M1) and keeps another chat waiting longer.
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub(crate) fn reads_prompts(&self) -> bool {
        !self.off.load(Ordering::Relaxed) && self.reading.it_reads_them.load(Ordering::Relaxed)
    }

    /// The reply's own model goes through its layers once, for `rows` of a prompt or a word of the reply.
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub(crate) fn a_forward_begins(&self, rows: usize) {
        self.reading.a_forward_begins(rows);
    }

    /// It did, or a guesser beside it.
    pub(crate) fn a_forward_is_over(&self) {
        if self.reading.a_forward_is_over() {
            self.tell();
        }
    }

    /// They failed: this process asks them nothing more, and a later one hears of it.
    fn no_more(&self, fault: &Fault) {
        if !self.off.swap(true, Ordering::Relaxed) {
            if let Some(mark) = &self.mark {
                mark.failed(fault);
            }
            tracing::warn!(
                %fault,
                "This Mac's graphics did not answer right — the processor reads prompts from here on"
            );
            self.tell();
        }
    }

    /// The weights, their kind and the rows, where the chip can take them: a
    /// prompt's worth of f32 rows in one piece on the processor, every weight in
    /// a layout it reads.
    fn asked<'a>(
        &self,
        xs: &Tensor,
        ws: &[&'a QMatMul],
    ) -> Option<(Vec<&'a QTensor>, AKind, usize)> {
        let inputs = *xs.dims().last()?;
        let rows = xs.elem_count() / inputs.max(1);
        if rows < FEWEST_ROWS
            || !matches!(xs.device(), Device::Cpu)
            || xs.dtype() != candle_core::DType::F32
            || !xs.is_contiguous()
        {
            return None;
        }
        let chip = lock(&self.chip);
        let mut weights = Vec::with_capacity(ws.len());
        let mut shapes = Vec::with_capacity(ws.len());
        for w in ws {
            let QMatMul::QTensor(q) = w else { return None };
            let four = q.four_rows()?;
            let q: &QTensor = q;
            if four.blocks_a_row * four.dtype.block_size() != inputs || !chip.reads(four.dtype) {
                return None;
            }
            weights.push(q);
            shapes.push((four.rows, inputs, four.dtype));
        }
        Some((weights, (rows.ilog2(), shapes), rows))
    }

    /// The first `rows_there` of the `rows` on the chip, the rest by `here` while it works.
    fn there(
        &self,
        xs: &Tensor,
        ws: &[&QTensor],
        rows: usize,
        rows_there: usize,
        here: &dyn Fn(&Tensor) -> CandleResult<Vec<Tensor>>,
    ) -> Result<Done, Asked> {
        let mut chip = lock(&self.chip);
        let known = ws
            .iter()
            .map(|q| known::<M>(&chip, q))
            .collect::<Result<Vec<_>, Fault>>()?;
        let (storage, layout) = xs.storage_and_layout();
        let Storage::Cpu(cpu) = &*storage else {
            return Err(Fault::Refused("rows that are not on the processor".into()).into());
        };
        let from = layout.start_offset();
        let lhs = &cpu.as_slice::<f32>()?[from..from + xs.elem_count()];
        let inputs = lhs.len() / rows;
        let lhs = &lhs[..rows_there * inputs];
        let rest = match rows - rows_there {
            0 => None,
            n => Some(xs.reshape((rows, inputs))?.narrow(0, rows_there, n)?),
        };
        let asked: Vec<(&M::Weight, Shape)> = known
            .iter()
            .map(|k| {
                let outputs = k.checked.by.len();
                (
                    &k.there,
                    Shape {
                        outputs,
                        inputs,
                        rows: rows_there,
                    },
                )
            })
            .collect();
        // Timed from here: a weight is made known once.
        let began = Instant::now();
        let (mut beside, mut beside_took) = (Ok(Ok(Vec::new())), Duration::ZERO);
        let mut meanwhile = || {
            if let Some(rest) = &rest {
                let began = Instant::now();
                // A panic goes on once the chip is done: it reads and writes memory of ours until then
                // (`std::thread::scope` waits so too).
                beside = catch_unwind(AssertUnwindSafe(|| here(rest)));
                beside_took = began.elapsed();
            }
        };
        let (answers, chip_took) = chip.multiply(&asked, lhs, limit(&asked), &mut meanwhile)?;
        let beside = beside.unwrap_or_else(|panic| resume_unwind(panic));
        // The chip's own time, where it had to wait for the processor.
        let chips = if rest.is_some() && !chip_took.is_zero() {
            chip_took
        } else {
            began.elapsed()
        };
        self.seen.command(chips);
        let beside: Vec<Tensor> = beside?;
        let mut out = Vec::with_capacity(ws.len());
        for (i, ((_, shape), (known, answer))) in
            asked.iter().zip(known.iter().zip(answers)).enumerate()
        {
            let rest = beside.get(i).map(Tensor::storage_and_layout);
            let rest: &[f32] = match &rest {
                None => &[],
                Some((storage, layout)) => match &**storage {
                    Storage::Cpu(s) => &s.as_slice::<f32>()?[layout.start_offset()..]
                        [..layout.shape().elem_count()],
                    _ => return Err(Fault::Refused("rows that left the processor".into()).into()),
                },
            };
            let row = checked_copy(&known.checked, *shape, lhs, answer, rest, &self.seen);
            let row = match row {
                Err(Fault::Wrong { row, .. })
                    if lhs[row * inputs..][..inputs].iter().any(|x| !x.is_finite()) =>
                {
                    return Err(Asked::NoNumber);
                }
                row => row?,
            };
            let mut dims = xs.dims().to_vec();
            if let Some(last) = dims.last_mut() {
                *last = shape.outputs;
            }
            out.push(Tensor::from_vec(row, dims, &Device::Cpu)?);
        }
        Ok(Done {
            out,
            took: began.elapsed(),
            sides: [chip_took, beside_took],
        })
    }
}

impl<M: Multiplier + attention::Attends> Graphics<M> {
    /// `asked`'s answer, where they are the faster at it and right; `None` leaves it to the processor.
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub(crate) fn attention(&self, asked: &attention::Asked<'_>) -> Option<Vec<f32>> {
        if self.off.load(Ordering::Relaxed) {
            return None;
        }
        let began = Instant::now();
        match self.attention.there(&self.chip, self.mark.as_ref(), asked) {
            Ok(there) => {
                let (out, known) = there?;
                self.reading.did(GRAPHICS, 0, 1, began.elapsed());
                if known {
                    self.tell();
                }
                Some(out)
            }
            Err(fault) => {
                self.no_more(&fault);
                None
            }
        }
    }

    /// The processor answered `asked` in `took`.
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub(crate) fn attention_by_the_processor(&self, asked: &attention::Asked<'_>, took: Duration) {
        if asked.rows >= FEWEST_ROWS {
            self.reading.did(PROCESSOR, 0, 1, took);
        }
        if self.attention.note(asked, PROCESSOR, took) {
            self.tell();
        }
    }
}

/// What went wrong on the way there: the graphics, our own tensors, or a model
/// that handed us a row with no number in it, whose product nobody gets right.
enum Asked {
    Graphics(Fault),
    Tensor(candle_core::Error),
    NoNumber,
}
impl From<Fault> for Asked {
    fn from(f: Fault) -> Self {
        Self::Graphics(f)
    }
}
impl From<candle_core::Error> for Asked {
    fn from(e: candle_core::Error) -> Self {
        Self::Tensor(e)
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What is known of `q` for this chip, made on its first product.
fn known<M: Multiplier>(chip: &M, q: &QTensor) -> Result<Arc<Known<M::Weight>>, Fault> {
    let unread = || Fault::Refused("a weight in a layout of its own".into());
    let four = q.four_rows().ok_or_else(unread)?;
    if let Some(known) = four.beside.get() {
        return known.clone().downcast().map_err(|_| unread());
    }
    let made = Arc::new(Known {
        there: chip.weight(q)?,
        checked: Checked::of(q, four.rows).ok_or_else(unread)?,
    });
    // Set by nobody else: the chip's lock is held.
    let _ = four.beside.set(made.clone());
    Ok(made)
}

/// A wait's end: five seconds for a chip busy with somebody else's work, and a
/// tenth of a nanosecond a multiplication, tens of times what GitHub's virtual M1 takes.
fn limit<W>(asked: &[(&W, Shape)]) -> Duration {
    let products: usize = asked
        .iter()
        .map(|(_, s)| s.outputs.saturating_mul(s.inputs).saturating_mul(s.rows))
        .fold(0, usize::saturating_add);
    Duration::from_secs(5) + Duration::from_nanos(products as u64 / 10)
}

/// `answer` copied out of the chip's memory, every row of it checked, and after it `rest`,
/// the rows the processor did.
fn checked_copy(
    checked: &Checked,
    shape: Shape,
    lhs: &[f32],
    answer: &[f32],
    rest: &[f32],
    seen: &Seen,
) -> Result<Vec<f32>, Fault> {
    let Shape {
        outputs,
        inputs,
        rows,
    } = shape;
    if answer.len() != rows * outputs {
        return Err(Fault::Refused(format!(
            "{} answers for {rows} x {outputs}",
            answer.len()
        )));
    }
    let all = answer.len() + rest.len();
    let mut out: Vec<f32> = Vec::with_capacity(all);
    let (there, beside) = out.spare_capacity_mut()[..all].split_at_mut(answer.len());
    beside
        .par_chunks_mut(outputs)
        .zip(rest.par_chunks(outputs))
        .for_each(|(out, y)| {
            for (out, y) in out.iter_mut().zip(y) {
                out.write(*y);
            }
        });
    let wrong = there
        .par_chunks_mut(outputs)
        .zip(answer.par_chunks(outputs))
        .zip(lhs.par_chunks(inputs))
        .position_any(|((out, y), x)| {
            let share = checked.takes(x, y, out);
            seen.error(share);
            !is_right(share)
        });
    if let Some(row) = wrong {
        return Err(Fault::Wrong { row, rows });
    }
    // SAFETY: `takes` writes every element of the row it is given, whatever it
    // answers, and none was passed over: `position_any` stops early only at a
    // wrong row, which left above. What is after them was copied from as many.
    unsafe { out.set_len(all) };
    Ok(out)
}

#[cfg(target_os = "macos")]
static OURS: std::sync::OnceLock<Option<Graphics<metal::Metal>>> = std::sync::OnceLock::new();

/// Let this process read prompts on the Mac's graphics, where they can and nobody
/// said no. Called by a model worker as it starts, never by the node: a crash in
/// there costs a reply, not the computer's node. `data_dir`: where it hears what
/// they did to earlier workers and leaves word for later ones ([`mark`]).
///
/// Prompts that come before it is done are the processor's ([`products`]).
#[cfg(target_os = "macos")]
pub fn open_for_this_process(data_dir: Option<&std::path::Path>) {
    OURS.get_or_init(|| {
        let dir = data_dir.map(marks_in);
        let (major, whole) = metal::system_version();
        let are = AppleGraphics {
            macos: major,
            ..Default::default()
        };
        let here = |chip: &str| {
            let on = format!("on macOS {whole}, {chip}");
            mark::Build {
                release: format!("{} {on}", env!("CARGO_PKG_VERSION")),
                sources: format!("{SOURCES:016x} {on}"),
                boot: crate::daemon::state::last_run::this_boot(),
            }
        };
        // Left to the processor before there was a mark: said all the same.
        let left = |chip: &str, trouble: &str| {
            if let Some(dir) = &dir {
                let said = AppleGraphics {
                    state: "off".into(),
                    trouble: trouble.into(),
                    ..are.clone()
                };
                mark::tell(dir, &here(chip), said);
            }
        };
        let any = match std::env::var(ASKED).as_deref() {
            Ok("0") => {
                left("", "asked_off");
                return None;
            }
            asked => asked == Ok("any"),
        };
        let device = match metal::device(any) {
            Ok(device) => device,
            Err(fault) => {
                tracing::info!(%fault, "Prompts stay on the processor");
                left("", fault.word());
                return None;
            }
        };
        let chip = metal::name_of(&device);
        let mark = match &dir {
            None => None,
            Some(dir) => {
                // SAFETY: signal 0 asks whether the process is there and does nothing to it.
                let alive = |pid: u32| {
                    i32::try_from(pid).is_ok_and(|pid| unsafe { libc::kill(pid, 0) } == 0)
                };
                let me = std::process::id();
                // Before there is a mark to leave behind.
                mark::forget_when_stopped(dir, me);
                match mark::Mark::open(dir, here(&chip), me, alive) {
                    Ok(mark) => Some(mark),
                    Err(why) => {
                        tracing::warn!(chip, why = why.said, "Prompts stay on the processor");
                        left(&chip, &why.word);
                        return None;
                    }
                }
            }
        };
        match Graphics::opened(mark, are, || metal::Metal::on(device)) {
            Ok(graphics) => {
                let opened_ms = graphics.are.opened_ms;
                tracing::info!(
                    chip,
                    opened_ms,
                    "Prompts may be read on this Mac's graphics"
                );
                Some(graphics)
            }
            Err(fault) => {
                tracing::warn!(chip, %fault, "Prompts stay on the processor");
                None
            }
        }
    });
}

#[cfg(target_os = "macos")]
fn marks_in(data_dir: &std::path::Path) -> std::path::PathBuf {
    data_dir.join("apple-graphics")
}

/// The node ends worker `pid` on purpose, and it still runs: what it was doing is no trouble of the graphics.
#[cfg(target_os = "macos")]
pub(crate) fn stopped_on_purpose(data_dir: &std::path::Path, pid: u32) {
    mark::forget(&marks_in(data_dir), pid);
}

/// This process ends itself on purpose, whatever it is in the middle of.
#[cfg(target_os = "macos")]
pub(crate) fn ends_on_purpose() {
    mark::forget_mine();
}

/// What this Mac's graphics did in this release's model workers, for the node to
/// tell the swarm; `None` where none has said a word.
#[cfg(target_os = "macos")]
pub(crate) fn told(data_dir: &std::path::Path) -> Option<AppleGraphics> {
    mark::told(&marks_in(data_dir))
}

/// `ws`' products with `xs`: on a Mac's graphics, alone or beside the processor, where they
/// are open and that is faster, else as `here` does them.
#[cfg(target_os = "macos")]
pub(crate) fn products(
    xs: &Tensor,
    ws: &[&QMatMul],
    here: impl Fn(&Tensor) -> CandleResult<Vec<Tensor>>,
) -> CandleResult<Vec<Tensor>> {
    match OURS.get() {
        Some(Some(graphics)) => graphics.products(xs, ws, here),
        _ => here(xs),
    }
}

/// The reply's own model begins a forward of `rows` (`pace::Step::reads`).
#[cfg(target_os = "macos")]
pub(crate) fn a_forward_begins(rows: usize) {
    if let Some(Some(graphics)) = OURS.get() {
        graphics.a_forward_begins(rows);
    }
}

/// Do this worker's graphics read its prompts now ([`Graphics::reads_prompts`])?
#[cfg(target_os = "macos")]
pub(crate) fn read_prompts_now() -> bool {
    may_read_prompts() && matches!(OURS.get(), Some(Some(g)) if g.reads_prompts())
}

/// May a model worker of this computer have them read prompts? Asked by the node, and by a
/// worker before they are open ([`open_for_this_process`] says what may still keep them off).
/// `SWARMLLM_APPLE_PIECES=0` leaves their prompts the processor's pieces, for A/B inside one binary.
#[cfg(target_os = "macos")]
pub(crate) fn may_read_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let refused = |switch: &str| std::env::var(switch).as_deref() == Ok("0");
        cfg!(target_arch = "aarch64") && !refused(ASKED) && !refused("SWARMLLM_APPLE_PIECES")
    })
}

/// A worker's forward ended (`pace::Step`, which every one of them opens).
#[cfg(target_os = "macos")]
pub(crate) fn a_forward_is_over() {
    if let Some(Some(graphics)) = OURS.get() {
        graphics.a_forward_is_over();
    }
}

/// Are this Mac's graphics open to this process? Asked before a question is put together for [`attention`].
#[cfg(target_os = "macos")]
pub(crate) fn open_here() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `SWARMLLM_APPLE_ATTENTION=0` leaves the graphics the products alone, for A/B inside one binary.
    matches!(OURS.get(), Some(Some(_)))
        && *ON.get_or_init(|| std::env::var("SWARMLLM_APPLE_ATTENTION").as_deref() != Ok("0"))
}

/// A prompt chunk's attention, where this Mac's graphics are open, faster at it and right.
#[cfg(target_os = "macos")]
pub(crate) fn attention(asked: &attention::Asked<'_>) -> Option<Vec<f32>> {
    OURS.get()?.as_ref()?.attention(asked)
}

/// The processor did what [`attention`] left to it, in `took`.
#[cfg(target_os = "macos")]
pub(crate) fn attention_took_here(asked: &attention::Asked<'_>, took: Duration) {
    if let Some(Some(graphics)) = OURS.get() {
        graphics.attention_by_the_processor(asked, took);
    }
}

#[cfg(test)]
mod tests;
