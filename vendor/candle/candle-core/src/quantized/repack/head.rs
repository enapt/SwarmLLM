//! SwarmLLM patch (FUTURE_WORK #800 (d)): a Q6_K output head on the processor, read in two goes.
//!
//! The head is the widest weight a written token reads whole: 308 MB of Llama 3.2 3B's 2 GB, 484 MB of
//! Gemma 2 2B's 1.7 GB, at the memory's pace. A draw reads the scores of a few words only (greedy: one;
//! `top_k` 40: forty). So the blocks of [`BlockQ6KR4`] are kept in two streams — each weight's top two
//! bits with the scales ([`Top`], 39% of the bytes) and its low four bits ([`Low`]) — and a row's likeliest
//! words are found from the first alone ([`HeadInTwo::likeliest`]): every word scored from its top bits,
//! the `best` of those scored exactly, and then every word whose score from the top bits could still reach
//! them ([`SURE`]) exactly too. The rest are told a score below all of those.
//!
//! **An exact score is the whole product's, bit for bit**: a group's blocks are put together again and go
//! through the kernel every Q6_K weight goes through ([`HeadInTwo::group`]), so a draw that reads the
//! `best` alone picks the same word either way.
//!
//! **What "could still reach" rests on.** What the top bits leave out of a row, times the activation, is a
//! sum of thousands of small terms of either sign; its size is judged by the row's own norm of what is
//! left out and the activation's ([`Judged::left_out`]). A few columns carry most of an activation (Gemma
//! 2: a third of its energy in eight of 2,304), and there the sum is not many small terms, so
//! [`HEAVY`] columns, learned from the first rows read, are scored exactly. Over 700 positions of prose,
//! code and nine languages on five models the worst of 150,000-262,000 rows stood 7.4 such norms off; the
//! line is at 8. It is a judgement, not a proof: a word past it would lose its place among the likeliest.
//!
//! Prior art: SVD-softmax (Shim et al., NeurIPS 2017) previews with a low-rank head and scores the best
//! again; vLLM #60566 (a draft, 2026) previews in FP8 with a bound per row and reads the whole head for
//! every other sampler; llama.cpp #34304 (closed) and others keep a second, coarser copy and a fixed
//! number of candidates. Here there is no second copy — the preview is the file's own bits — and the
//! number of candidates is what the bound asks for. Never a fixed number: on Gemma 2 the word at place 1
//! stood 355th in the preview.
use super::*;

/// Four rows' blocks of [`BlockQ6KR4`] without the quants' low four bits.
#[derive(Clone, Copy)]
#[repr(C)]
struct Top {
    d: [f16; 4],
    scales: [i8; 64],
    qh: [u8; 256],
}

/// The low four bits ([`BlockQ6KR4::ql`]).
type Low = [u8; 512];

const _: () = assert!(std::mem::size_of::<Top>() + std::mem::size_of::<Low>() == std::mem::size_of::<BlockQ6KR4>());

/// A quant 0..63 whose top two bits are `h` stands for `BY_TOP * h + TOP_AT` in the first reading: the
/// line through the four bins' mean values, 0.1 off on every head read (Llama 3.2, Gemma 2 and 3, Qwen 2.5).
const BY_TOP: f32 = 15.5;
const TOP_AT: f32 = -24.25;

/// How far a row's score from its top bits may stand from its exact one, in norms of what is left out.
const SURE: f32 = 8.0;

/// Columns scored exactly in the first reading, and the activation rows they are learned from. Eight rows
/// find columns with 0.95 or more of the energy the best 32 have, on four models.
const HEAVY: usize = 32;
const LEARNED_FROM: usize = 8;

/// Activation rows of one product answered this way. They share ONE first reading ([`HeadInTwo::first_scores`]), as the
/// whole product reads the head once for all of them: a check of guesses, or several replies written at once. Past four
/// the whole product's shared reading is as quick (`test-split --check-rows`, a Ryzen 7 5800H: a check of 2 words 7-14%
/// quicker this way, of 4 up to 6%, of 8 level, of 16 up to 8% slower on Gemma 2 2B).
const MOST_ROWS: usize = 4;

/// After a row whose first reading told too little apart, this many rows at most are read whole before the
/// next is tried: 1, 2, 4 ... while none succeeds. A text whose every word is as likely as the next (one
/// token over and over, on Gemma 2) would otherwise pay for both readings at each of them.
const MOST_PASSED_OVER: u32 = 64;

/// Words told apart at a time where the whole head's scores are searched.
const A_SEARCH: usize = 16 * 1024;

/// What the first reading leaves out of each row, once the heavy columns are known.
struct Judged {
    /// The heavy columns, in ascending order.
    columns: Vec<usize>,
    /// What the top bits leave out of each row in those columns, `[rows / 4][4 rows][HEAVY]`, and its step.
    heavy: Vec<[[i8; HEAVY]; 4]>,
    step: Vec<f32>,
    /// Each row's norm of what is left out elsewhere (the mean row taken off), over the square root of the width.
    left_out: Vec<f32>,
}

/// What one activation row asks of the first reading.
struct Asked {
    /// The mean row's part of what is left out: the same for every word.
    same: f32,
    /// How far a word's first score may stand from its exact one, over the word's own norm.
    line: f32,
    /// The activation in the heavy columns, in steps of `unit`.
    heavy: [i16; HEAVY],
    unit: f32,
    /// What rounding both sides of the heavy columns' sum may add, at most, in a word's steps.
    rounded: f32,
}

/// The first activation rows' energy a column.
struct Learning {
    rows: usize,
    energy: Vec<f64>,
}

/// How many activation rows had their likeliest words found this way, how many groups of four rows were
/// scored exactly for them, and how many read the whole head after all ([`readings`]).
static READ: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// What this process's heads did since it began: rows answered from a first reading, groups of four words
/// scored exactly for them, rows that read the whole head instead.
pub fn readings() -> [u64; 3] {
    READ.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// A Q6_K head of `rows` words, `kb` blocks wide, in two streams (the module's doc).
pub struct HeadInTwo {
    top: Vec<Top>,
    low: Vec<Low>,
    rows: usize,
    kb: usize,
    /// The mean over the words of what the top bits leave out, a column (from some of them: any row
    /// serves, the norms are taken with this one off).
    mean: Vec<f32>,
    /// Each row's squared norm of what is left out, the mean row off, over every column.
    left_out: Vec<f32>,
    judged: std::sync::OnceLock<Judged>,
    learning: std::sync::Mutex<Learning>,
    /// Rows still to be read whole, and how many the last failure passed over ([`MOST_PASSED_OVER`]).
    pass_over: std::sync::atomic::AtomicU32,
    passed_over: std::sync::atomic::AtomicU32,
}

/// What a quant's top bits leave out, in its own steps: `BY_TOP * h + TOP_AT - (16 h + l - 32)`.
#[inline(always)]
fn off_by(q: u8) -> f32 {
    let (h, l) = ((q >> 4) as f32, (q & 0xf) as f32);
    (BY_TOP - 16.0) * h + (TOP_AT + 32.0) - l
}

impl HeadInTwo {
    /// A head of `rows` words, `kb` blocks each, read off `reader` a few megabytes at a time
    /// ([`read_in_parts`]): no other copy of it is held.
    pub(super) fn read<R: std::io::Read>(reader: &mut R, rows: usize, kb: usize) -> Result<Self> {
        let groups = rows / 4;
        let (mut top, mut low) = (Vec::<Top>::new(), Vec::<Low>::new());
        // The count is a file's word (its tensor's shape): refused, never an abort.
        let n = groups.checked_mul(kb).filter(|&n| top.try_reserve_exact(n).is_ok() && low.try_reserve_exact(n).is_ok());
        let Some(n) = n else {
            crate::bail!("an output head of {rows} rows of {kb} blocks is more than this computer can hold")
        };
        let a_part = groups_a_read::<KindQ6K>(groups, kb, READ_BYTES) * kb;
        let parts = top.spare_capacity_mut()[..n].chunks_mut(a_part).zip(low.spare_capacity_mut()[..n].chunks_mut(a_part));
        read_in_parts::<KindQ6K, _, _>(reader, groups, kb, READ_BYTES, parts, |plain, (top, low)| {
            top.par_chunks_mut(kb).zip(low.par_chunks_mut(kb)).enumerate().with_min_len(16).for_each(|(g, (top, low))| {
                for (ibl, (t, l)) in top.iter_mut().zip(low).enumerate() {
                    let b = pack_q6k(std::array::from_fn(|k| &plain[(4 * g + k) * kb + ibl]));
                    t.write(Top { d: b.d, scales: b.scales, qh: b.qh });
                    l.write(b.ql);
                }
            });
        })?;
        // SAFETY: every part of the first `n` of both was written above, or an error returned.
        unsafe {
            top.set_len(n);
            low.set_len(n);
        }
        let learning = std::sync::Mutex::new(Learning { rows: 0, energy: vec![0.0; kb * QK_K] });
        let judged = std::sync::OnceLock::new();
        let (pass_over, passed_over) = Default::default();
        let mut head = Self { top, low, rows, kb, mean: Vec::new(), left_out: Vec::new(), judged, learning, pass_over, passed_over };
        head.measure();
        Ok(head)
    }

    fn groups(&self) -> usize {
        self.rows / 4
    }

    /// Group `g`'s blocks as [`Repacked`] keeps them, into `out`.
    #[inline(always)]
    fn group<'a>(&self, g: usize, out: &'a mut Vec<BlockQ6KR4>) -> &'a [BlockQ6KR4] {
        out.clear();
        let at = g * self.kb..(g + 1) * self.kb;
        out.extend(self.top[at.clone()].iter().zip(&self.low[at]).map(|(t, l)| BlockQ6KR4 { d: t.d, scales: t.scales, qh: t.qh, ql: *l }));
        out
    }

    /// Calls `f(column of the block's first weight, row of the group, what the top bits leave out of 16 weights)`.
    #[inline(always)]
    fn each_sixteen(blocks: &[BlockQ6KR4], mut f: impl FnMut(usize, usize, &[f32; 16])) {
        for (ibl, b) in blocks.iter().enumerate() {
            for k in 0..4 {
                let plain = unpack_q6k(b, k);
                let q = values_q6k(&plain);
                let d = plain.d.to_f32();
                for (j, sixteen) in q.as_chunks::<16>().0.iter().enumerate() {
                    let s = d * plain.scales[j] as f32;
                    f(ibl * QK_K + 16 * j, k, &sixteen.map(|q| s * off_by(q)));
                }
            }
        }
    }

    /// The mean row and every row's norm.
    fn measure(&mut self) {
        let (groups, width) = (self.groups(), self.kb * QK_K);
        // From up to 1,024 groups spread over the vocabulary.
        let every = groups.div_ceil(1024).max(1);
        let sampled = groups.div_ceil(every);
        let sum = (0..sampled)
            .into_par_iter()
            .with_min_len(32)
            .fold(
                || (vec![0f32; width], Vec::new()),
                |(mut sum, mut blocks), i| {
                    Self::each_sixteen(self.group(i * every, &mut blocks), |at, _, e| {
                        sum[at..at + 16].iter_mut().zip(e).for_each(|(s, e)| *s += e);
                    });
                    (sum, blocks)
                },
            )
            .map(|(sum, _)| sum)
            .reduce(
                || vec![0f32; width],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            );
        let mean: Vec<f32> = sum.iter().map(|s| s / (4 * sampled) as f32).collect();
        let mut left_out = vec![0f32; self.rows];
        left_out.par_chunks_mut(4).enumerate().with_min_len(64).for_each_init(Vec::new, |blocks, (g, out)| {
            Self::each_sixteen(self.group(g, blocks), |at, k, e| {
                let mut sum = [0f32; 16];
                for (s, (e, m)) in sum.iter_mut().zip(e.iter().zip(&mean[at..at + 16])) {
                    *s = (e - m) * (e - m);
                }
                out[k] += sum.iter().sum::<f32>();
            });
        });
        (self.mean, self.left_out) = (mean, left_out);
    }

    /// The heavy columns once enough rows were seen — `None` until then: `ys` is added to what is known.
    fn judged(&self, ys: &[BlockQ8K]) -> Option<&Judged> {
        if let Some(j) = self.judged.get() {
            return Some(j);
        }
        let columns = {
            let mut seen = self.learning.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for row in ys.chunks(self.kb) {
                for (b, e) in row.iter().zip(seen.energy.chunks_mut(QK_K)) {
                    let d2 = b.d as f64 * b.d as f64;
                    e.iter_mut().zip(&b.qs).for_each(|(e, &q)| *e += d2 * (q as i32 * q as i32) as f64);
                }
                seen.rows += 1;
            }
            if seen.rows < LEARNED_FROM {
                return None;
            }
            let mut by: Vec<usize> = (0..seen.energy.len()).collect();
            by.select_nth_unstable_by(HEAVY - 1, |&a, &b| seen.energy[b].total_cmp(&seen.energy[a]));
            by.truncate(HEAVY);
            by.sort_unstable();
            by
        };
        // Judged before the cell is asked: a thread of the pool that waits inside it may take up another
        // forward on this head, which would wait for the cell in its turn, on the same thread, for ever.
        let judged = self.judge(columns);
        Some(self.judged.get_or_init(|| judged))
    }

    /// Is the next product tried, or passed over after some that told too little apart ([`MOST_PASSED_OVER`])?
    /// Forwards on one head run one at a time; two at once would at worst try one more.
    fn worth_a_first_reading(&self) -> bool {
        let left = self.pass_over.load(Ordering::Relaxed);
        self.pass_over.store(left.saturating_sub(1), Ordering::Relaxed);
        left == 0
    }

    fn learn_from(&self, found: bool) {
        let over = if found { 0 } else { (2 * self.passed_over.load(Ordering::Relaxed)).clamp(1, MOST_PASSED_OVER) };
        self.passed_over.store(over, Ordering::Relaxed);
        self.pass_over.store(over, Ordering::Relaxed);
    }

    fn judge(&self, columns: Vec<usize>) -> Judged {
        let kb = self.kb;
        let width = (kb * QK_K) as f32;
        let mut heavy = vec![[[0i8; HEAVY]; 4]; self.groups()];
        let mut step = vec![0f32; self.rows];
        let mut left_out = self.left_out.clone();
        heavy
            .par_iter_mut()
            .zip(step.par_chunks_mut(4))
            .zip(left_out.par_chunks_mut(4))
            .enumerate()
            .with_min_len(64)
            .for_each(|(g, ((heavy, step), left))| {
                for k in 0..4 {
                    let e: [f32; HEAVY] = std::array::from_fn(|i| {
                        let (ibl, at) = (columns[i] / QK_K, columns[i] % QK_K);
                        self.off(g * kb + ibl, k, at)
                    });
                    let of_them: f32 = e.iter().zip(&columns).map(|(e, &c)| (e - self.mean[c]) * (e - self.mean[c])).sum();
                    left[k] = ((left[k] - of_them).max(0.0) / width).sqrt();
                    let most = e.iter().fold(0f32, |a, e| a.max(e.abs()));
                    step[k] = most / 127.0;
                    let by = if most > 0.0 { 127.0 / most } else { 0.0 };
                    heavy[k] = e.map(|e| (e * by).round() as i8);
                }
            });
        Judged { columns, heavy, step, left_out }
    }

    /// What the top bits leave out of weight `at` of row `k` of block `b` ([`pack_q6k`]'s places).
    fn off(&self, b: usize, k: usize, at: usize) -> f32 {
        let (ib, half, i) = (at / 32, at % 32 / 16, at % 4);
        // The four fours of a half: 0-3 low and 8-11 high in one byte of `ql`, 4-7 and 12-15 in another.
        let four = at % 16 / 4;
        let byte = self.low[b][64 * ib + 4 * k + i + 16 * half + 32 * (four & 1)];
        let l = if four & 2 == 0 { byte & 0xf } else { byte >> 4 };
        let bits = self.top[b].qh[32 * ib + 4 * k + i + 16 * half];
        // Places 0, 4, 2, 6 for the fours 0, 1, 2, 3.
        let h = (bits >> (4 * (four & 1) + (four & 2))) & 3;
        self.top[b].d[k].to_f32() * self.top[b].scales[8 * ib + 4 * half + k] as f32 * off_by((h << 4) | l)
    }

    /// What activation row `y` asks of the first reading.
    fn asked(&self, y: &[BlockQ8K], judged: &Judged) -> Asked {
        // The activation's own sums per 16 are its blocks' (`bsums`), as every k-quant kernel reads them.
        let of_mean: f32 = y
            .iter()
            .zip(self.mean.chunks(QK_K))
            .map(|(b, m)| b.d * b.qs.iter().zip(m).map(|(&q, m)| q as f32 * m).sum::<f32>())
            .sum();
        let mut heavy = [0f32; HEAVY];
        let mut elsewhere: f32 = y.iter().map(|b| b.d * b.d * b.qs.iter().map(|&q| q as i32 * q as i32).sum::<i32>() as f32).sum();
        let mut mean_of_heavy = 0f32;
        for (v, &c) in heavy.iter_mut().zip(&judged.columns) {
            *v = y[c / QK_K].d * y[c / QK_K].qs[c % QK_K] as f32;
            elsewhere -= *v * *v;
            mean_of_heavy += *v * self.mean[c];
        }
        // What is left out is the mean row's part, the same for every word, the heavy columns' and the rest.
        let same = of_mean - mean_of_heavy;
        let line = SURE * elsewhere.max(0.0).sqrt();
        let (most, heavy_size) = heavy.iter().fold((0f32, 0f32), |(a, b), v| (a.max(v.abs()), b + v.abs()));
        let by = if most > 0.0 { 32767.0 / most } else { 0.0 };
        let heavy: [i16; HEAVY] = heavy.map(|v| (v * by).round() as i16);
        let unit = most / 32767.0;
        // Both sides of the heavy columns' sum are rounded: at most this much of a word's step.
        let rounded = heavy_size / 2.0 + HEAVY as f32 * 127.0 * unit / 2.0;
        Asked { same, line, heavy, unit, rounded }
    }

    /// Every word's first score for each row of `ys`, `[rows of ys, words]` into `out`. A group's top bits are read
    /// from memory once and stay in the core's own cache for every row, so the rows share the reading.
    fn first_scores(&self, ys: &[BlockQ8K], asked: &[Asked], judged: &Judged, out: &mut [f32]) {
        let (kb, n) = (self.kb, self.rows);
        assert!(ys.len() == asked.len() * kb && out.len() == asked.len() * n);
        let out = Out(out.as_mut_ptr());
        // Tasks of one activation row, as `Repacked::matmul_t` cuts them.
        (0..self.groups()).into_par_iter().with_min_len(32).with_max_len(128).for_each(|g| {
            let out = out;
            let top = &self.top[g * kb..(g + 1) * kb];
            for (r, (y, a)) in ys.chunks_exact(kb).zip(asked).enumerate() {
                let mut z = [0f32; 4];
                from_the_top(top, y, &mut z);
                for k in 0..4 {
                    let sum: i32 = judged.heavy[g][k].iter().zip(&a.heavy).map(|(&e, &v)| e as i32 * v as i32).sum();
                    let score = z[k] - a.same - judged.step[4 * g + k] * a.unit * sum as f32;
                    // SAFETY: r < the rows of `ys` and 4 g + k < n, so inside `out`; group `g` is this task's alone.
                    unsafe { *out.0.add(r * n + 4 * g + k) = score }
                }
            }
        });
    }

    /// Activation row `y`'s `best` likeliest words, told in `out` by their exact scores; every other word
    /// is told a score below them (or its own). `out` holds its first scores ([`Self::first_scores`]).
    /// `false`: too many words might be among them, and the whole head is to be read.
    fn likeliest_of(&self, y: &[BlockQ8K], asked: &Asked, judged: &Judged, best: usize, out: &mut [f32]) -> bool {
        let &Asked { line, rounded, .. } = asked;
        let first = highest(out, best);
        let mut done = vec![false; self.groups()];
        let mut groups: Vec<usize> = first.iter().map(|&w| w as usize / 4).collect();
        groups.sort_unstable();
        groups.dedup();
        self.exactly(y, &groups, out);
        groups.iter().for_each(|&g| done[g] = true);
        // The `best`-th likeliest word scores this or more.
        let reach = first.iter().map(|&w| out[w as usize]).fold(f32::INFINITY, f32::min);
        if !reach.is_finite() {
            return false;
        }
        let below = reach.next_down();
        let more: Vec<usize> = out
            .par_chunks_mut(A_SEARCH)
            .enumerate()
            .flat_map_iter(|(i, words)| {
                let mut more = Vec::new();
                for (j, four) in words.chunks_mut(4).enumerate() {
                    let g = i * (A_SEARCH / 4) + j;
                    if done[g] {
                        continue;
                    }
                    let of = 4 * g..4 * g + 4;
                    let left = judged.left_out[of.clone()].iter().zip(&judged.step[of]);
                    // A weight that is no number tells its word's score none, as the whole product does.
                    if four.iter().zip(left).any(|(z, (l, step))| z + line * l + rounded * step >= reach || z.is_nan()) {
                        more.push(g);
                    } else {
                        four.iter_mut().for_each(|z| *z = z.min(below));
                    }
                }
                more
            })
            .collect();
        let read = groups.len() + more.len();
        // Past a third of the head the two readings cost what one whole reading does.
        if read > self.groups() / 3 {
            return false;
        }
        self.exactly(y, &more, out);
        READ[1].fetch_add(read as u64, Ordering::Relaxed);
        true
    }

    /// The words of `groups` scored as the whole product scores them.
    fn exactly(&self, y: &[BlockQ8K], groups: &[usize], out: &mut [f32]) {
        let out = Out(out.as_mut_ptr());
        groups.par_iter().with_min_len(16).for_each_init(Vec::new, |blocks, &g| {
            let out = out;
            group_rows::<KindQ6K>(self.group(g, blocks), y, &[], self.kb, 0, 1, |_, k, v| {
                // SAFETY: `g` is a group of this head, `out` holds a score a word, and no other task has `g`.
                unsafe { *out.0.add(4 * g + k) = v }
            });
        });
    }

    /// Weight rows `first..first + width` against activation rows `ys`, each value to `put(activation row,
    /// weight row - first, value)`: [`Repacked::product`]'s bits.
    fn product(&self, ys: &[BlockQ8K], m: usize, first: usize, width: usize, mut put: impl FnMut(usize, usize, f32)) {
        let (mut one, mut two) = (Vec::new(), Vec::new());
        let kb = self.kb;
        let pairs = m > 1 && KindQ6K::two_groups_a_pass(m) && pairs();
        let (mut g, last) = (first / 4, (first + width) / 4);
        while g < last {
            let a = self.group(g, &mut one);
            if pairs && g + 1 < last {
                let w = [a, self.group(g + 1, &mut two)];
                for r0 in (0..m).step_by(ROWS_A_PASS) {
                    group_pair_rows::<KindQ6K>(w, ys, &[], kb, r0, (m - r0).min(ROWS_A_PASS), |r, k, v| put(r, 4 * g + k - first, v));
                }
                g += 2;
                continue;
            }
            for r0 in (0..m).step_by(ROWS_A_PASS) {
                group_rows::<KindQ6K>(a, ys, &[], kb, r0, (m - r0).min(ROWS_A_PASS), |r, k, v| put(r, 4 * g + k - first, v));
            }
            g += 1;
        }
    }

    /// Every word's score for the `m` rows of `ys`: [`Repacked`]'s `matmul_t`, the same tasks and bits.
    fn whole(&self, ys: &[BlockQ8K], m: usize, dst: &mut [f32]) {
        let n = self.rows;
        if m == 1 {
            dst.par_chunks_mut(4).enumerate().with_min_len(32).with_max_len(128).for_each_init(Vec::new, |blocks, (g, four)| {
                group_rows::<KindQ6K>(self.group(g, blocks), ys, &[], self.kb, 0, 1, |_, k, v| four[k] = v);
            });
            return;
        }
        let out = Out(dst.as_mut_ptr());
        (0..n.div_ceil(COLS_A_TASK)).into_par_iter().for_each(|t| {
            let out = out;
            let first = t * COLS_A_TASK;
            self.product(ys, m, first, COLS_A_TASK.min(n - first), |r, j, v| {
                // SAFETY: r < m and first + j < n, so inside dst; column first + j is this task's alone.
                unsafe { *out.0.add(r * n + first + j) = v }
            });
        });
    }

    fn plain_block(&self, row: usize, ibl: usize) -> BlockQ6K {
        let at = (row / 4) * self.kb + ibl;
        let (t, l) = (&self.top[at], &self.low[at]);
        unpack_q6k(&BlockQ6KR4 { d: t.d, scales: t.scales, qh: t.qh, ql: *l }, row % 4)
    }
}

/// The `best` highest of `scores` (their places, in no order; any NaN is passed over).
fn highest(scores: &[f32], best: usize) -> Vec<u32> {
    let kept = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
    let cut = |v: &mut Vec<(f32, u32)>| {
        if v.len() > best {
            v.select_nth_unstable_by(best - 1, kept);
            v.truncate(best);
        }
    };
    let mut all = scores
        .par_chunks(A_SEARCH)
        .enumerate()
        .map(|(i, part)| {
            let mut found: Vec<(f32, u32)> = Vec::with_capacity(4 * best + 32);
            let mut line = f32::NEG_INFINITY;
            for (j, some) in part.chunks(32).enumerate() {
                if !some.iter().fold(false, |any, &v| any | (v > line)) {
                    continue;
                }
                let at = (i * A_SEARCH + 32 * j) as u32;
                found.extend(some.iter().zip(at..).filter(|(v, _)| **v > line).map(|(&v, w)| (v, w)));
                if found.len() > 4 * best {
                    cut(&mut found);
                    line = found.iter().fold(f32::INFINITY, |a, v| a.min(v.0));
                }
            }
            cut(&mut found);
            found
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            cut(&mut a);
            a
        });
    cut(&mut all);
    all.into_iter().map(|(_, w)| w).collect()
}

/// A group's four scores from its top bits alone: `out[k]` = row `k`'s [`BY_TOP`] line · the activation.
#[inline(always)]
fn from_the_top(x: &[Top], y: &[BlockQ8K], out: &mut [f32; 4]) {
    simd_or_scalar!(x86::from_the_top(x, y, out), arm::from_the_top(x, y, out), from_the_top_scalar(x, y, out));
}

/// [`from_the_top`] without SIMD (tests, and a build with no kernel).
#[allow(dead_code)]
fn from_the_top_scalar(x: &[Top], y: &[BlockQ8K], out: &mut [f32; 4]) {
    *out = [0.0; 4];
    for (t, y) in x.iter().zip(y) {
        for (k, out) in out.iter_mut().enumerate() {
            let (mut top, mut sum) = (0i32, 0i32);
            for at in 0..QK_K {
                let (ib, half, four, i) = (at / 32, at % 32 / 16, at % 16 / 4, at % 4);
                let h = (t.qh[32 * ib + 4 * k + i + 16 * half] >> (4 * (four & 1) + (four & 2))) & 3;
                let s = t.scales[8 * ib + 4 * half + k] as i32 * y.qs[at] as i32;
                top += s * h as i32;
                sum += s;
            }
            *out += t.d[k].to_f32() * y.d * (BY_TOP * top as f32 + TOP_AT * sum as f32);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    /// [`avx2::dot_q6k`]'s walk with 0..3 in place of 0..63: the four products of a 16-bit lane are inside
    /// ±3,048, so a group's scales go on as integers, one `madd`, and a block takes one float step.
    #[inline(always)]
    pub(super) unsafe fn from_the_top(x: &[Top], ys: &[BlockQ8K], out: &mut [f32; 4]) {
        let m3 = _mm256_set1_epi8(3);
        let mut acc = _mm256_setzero_ps();
        let ahead = weight_prefetch();
        for (b, y) in x.iter().zip(ys) {
            if ahead != 0 {
                avx2::prefetch_block(b, ahead);
            }
            let dl = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
            let [s1, s2, s3, s4] = avx2::scales_by_sixteens(&b.scales);
            let bsums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
            let mut sum = _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
            let mut top = _mm256_setzero_si256();
            for ib in 0..8 {
                let h = _mm256_loadu_si256((b.qh.as_ptr() as *const __m256i).add(ib));
                let v = _mm256_loadu_si256((y.qs.as_ptr() as *const __m256i).add(ib));
                let q0 = _mm256_and_si256(h, m3);
                let q1 = _mm256_and_si256(_mm256_srli_epi16(h, 4), m3);
                let q2 = _mm256_and_si256(_mm256_srli_epi16(h, 2), m3);
                let q3 = _mm256_and_si256(_mm256_srli_epi16(h, 6), m3);
                let a = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q0, _mm256_shuffle_epi32(v, 0x00)),
                    _mm256_maddubs_epi16(q1, _mm256_shuffle_epi32(v, 0x55)),
                );
                let c = _mm256_add_epi16(
                    _mm256_maddubs_epi16(q2, _mm256_shuffle_epi32(v, 0xaa)),
                    _mm256_maddubs_epi16(q3, _mm256_shuffle_epi32(v, 0xff)),
                );
                let s = _mm_loadl_epi64(b.scales.as_ptr().add(8 * ib) as *const __m128i);
                let s = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(s, s));
                top = _mm256_add_epi32(top, _mm256_madd_epi16(s, _mm256_add_epi16(a, c)));
            }
            let v = _mm256_fmadd_ps(
                _mm256_set1_ps(BY_TOP),
                _mm256_cvtepi32_ps(top),
                _mm256_mul_ps(_mm256_set1_ps(TOP_AT), _mm256_cvtepi32_ps(sum)),
            );
            acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set_m128(dl, dl), _mm256_set1_ps(y.d)), v, acc);
        }
        _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
mod arm {
    use super::*;
    use core::arch::aarch64::*;

    /// [`neon::dot_q6k`]'s walk with 0..3 in place of the quants.
    #[inline(always)]
    pub(super) unsafe fn from_the_top(x: &[Top], ys: &[BlockQ8K], out: &mut [f32; 4]) {
        let m3 = vdupq_n_u8(3);
        let mut acc = vdupq_n_f32(0.0);
        for (b, y) in x.iter().zip(ys) {
            let (mut top, mut sum) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for ib in 0..8 {
                let scales = vmovl_s8(vld1_s8(b.scales.as_ptr().add(8 * ib)));
                for half in 0..2 {
                    let s = if half == 0 { vmovl_s16(vget_low_s16(scales)) } else { vmovl_s16(vget_high_s16(scales)) };
                    let h = vld1q_u8(b.qh.as_ptr().add(32 * ib + 16 * half));
                    let v = vld1q_s8(y.qs.as_ptr().add(32 * ib + 16 * half));
                    let q = |bits: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(bits, m3));
                    let mut four = vdupq_n_s32(0);
                    four = neon::sdot_lane::<0>(four, q(h), v);
                    four = neon::sdot_lane::<1>(four, q(vshrq_n_u8(h, 4)), v);
                    four = neon::sdot_lane::<2>(four, q(vshrq_n_u8(h, 2)), v);
                    four = neon::sdot_lane::<3>(four, vreinterpretq_s8_u8(vshrq_n_u8(h, 6)), v);
                    top = vmlaq_s32(top, s, four);
                    sum = vmlaq_n_s32(sum, s, y.bsums[2 * ib + half] as i32);
                }
            }
            let d = b.d.map(|v| v.to_f32());
            let v = vfmaq_n_f32(vmulq_n_f32(vcvtq_f32_s32(sum), TOP_AT), vcvtq_f32_s32(top), BY_TOP);
            acc = vfmaq_f32(acc, vmulq_n_f32(vld1q_f32(d.as_ptr()), y.d), v);
        }
        vst1q_f32(out.as_mut_ptr(), acc);
    }
}

impl QuantizedType for HeadInTwo {
    fn dtype(&self) -> GgmlDType {
        GgmlDType::Q6K
    }

    fn matmul_t(&self, (m, k, n): (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        if k != self.kb * QK_K || n != self.rows || lhs.len() != m * k || dst.len() != m * n {
            crate::bail!("output head: ({m}, {k}, {n}) against {} rows of {} blocks", self.rows, self.kb)
        }
        self.whole(&quantize_lhs::<BlockQ8K>(lhs, k, self.kb), m, dst);
        Ok(())
    }

    fn likeliest(&self, (m, k, n): (usize, usize, usize), lhs: &[f32], best: usize, dst: &mut [f32]) -> Result<()> {
        // A row that is not finite says so in every score, as the whole product tells it.
        if best == 0 || best > n / 64 || m > MOST_ROWS && self.judged.get().is_some() || !lhs.iter().all(|v| v.is_finite()) {
            return self.matmul_t((m, k, n), lhs, dst);
        }
        if k != self.kb * QK_K || n != self.rows || lhs.len() != m * k || dst.len() != m * n {
            crate::bail!("output head: ({m}, {k}, {n}) against {} rows of {} blocks", self.rows, self.kb)
        }
        let ys = quantize_lhs::<BlockQ8K>(lhs, k, self.kb);
        let Some(judged) = self.judged(&ys) else {
            self.whole(&ys, m, dst);
            return Ok(());
        };
        if !self.worth_a_first_reading() {
            READ[2].fetch_add(m as u64, Ordering::Relaxed);
            self.whole(&ys, m, dst);
            return Ok(());
        }
        let asked: Vec<Asked> = ys.chunks_exact(self.kb).map(|y| self.asked(y, judged)).collect();
        self.first_scores(&ys, &asked, judged, dst);
        let mut unsure = Vec::new();
        for (r, ((y, a), out)) in ys.chunks_exact(self.kb).zip(&asked).zip(dst.chunks_exact_mut(n)).enumerate() {
            if !self.likeliest_of(y, a, judged, best, out) {
                unsure.push(r);
            }
        }
        // One lesson a product: a row read whole after the first reading costs more than the first reading saved.
        self.learn_from(unsure.is_empty());
        READ[0].fetch_add((m - unsure.len()) as u64, Ordering::Relaxed);
        READ[2].fetch_add(unsure.len() as u64, Ordering::Relaxed);
        match unsure[..] {
            [] => {}
            [r] => self.whole(&ys[r * self.kb..(r + 1) * self.kb], 1, &mut dst[r * n..(r + 1) * n]),
            // One reading of the head for all of them, the told ones' best the same bits.
            _ => self.whole(&ys, m, dst),
        }
        Ok(())
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        let lhs: Vec<f32> = lhs.iter().map(|v| v.to_f32()).collect();
        let mut out = vec![0f32; dst.len()];
        self.matmul_t(mkn, &lhs, &mut out)?;
        for (d, v) in dst.iter_mut().zip(out) {
            *d = f16::from_f32(v);
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        let width = self.kb * QK_K;
        if elem_count != self.rows * width {
            crate::bail!("output head: {elem_count} values of {} rows of {width}", self.rows)
        }
        ys.par_chunks_mut(width).enumerate().with_min_len(16).for_each(|(row, out)| {
            for (ibl, out) in out.chunks_mut(QK_K).enumerate() {
                BlockQ6K::to_float(std::slice::from_ref(&self.plain_block(row, ibl)), out);
            }
        });
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.rows * self.kb * std::mem::size_of::<BlockQ6K>()
    }

    /// The first stream. Nothing outside this storage may read it as the file's type: raw bytes leave
    /// through [`QuantizedType::bytes`] (plain).
    fn as_ptr(&self) -> *const u8 {
        self.top.as_ptr() as *const u8
    }

    fn bytes(&self) -> Cow<'_, [u8]> {
        let a_row = self.kb * std::mem::size_of::<BlockQ6K>();
        let mut out = vec![0u8; self.rows * a_row];
        out.par_chunks_mut(a_row).enumerate().with_min_len(16).for_each(|(row, dst)| {
            for (ibl, dst) in dst.chunks_mut(std::mem::size_of::<BlockQ6K>()).enumerate() {
                dst.copy_from_slice(plain_bytes(std::slice::from_ref(&self.plain_block(row, ibl))));
            }
        });
        Cow::Owned(out)
    }

    fn rows_bytes(&self, row_bytes: usize, rows: &mut dyn Iterator<Item = usize>) -> Result<Vec<u8>> {
        if row_bytes != self.kb * std::mem::size_of::<BlockQ6K>() {
            crate::bail!("rows_bytes: rows of {row_bytes} bytes from rows of {} blocks", self.kb)
        }
        let mut out = Vec::new();
        for row in rows {
            if row >= self.rows {
                crate::bail!("rows_bytes: row {row} of {}", self.rows)
            }
            for ibl in 0..self.kb {
                out.extend_from_slice(plain_bytes(std::slice::from_ref(&self.plain_block(row, ibl))));
            }
        }
        Ok(out)
    }

    fn stays_as_it_is(&self) -> bool {
        true
    }

    fn block_size(&self) -> usize {
        QK_K
    }

    fn from_float(&mut self, _: &[f32]) {
        unreachable!("an output head is read off its file ([`HeadInTwo::read`]), never quantized in place")
    }

    fn from_float_imatrix(&mut self, xs: &[f32], _: &[f32], _: usize) {
        self.from_float(xs)
    }

    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }

    fn input_blocks(&self) -> crate::quantized::InputBlocks {
        crate::quantized::InputBlocks::of::<BlockQ8K>()
    }

    fn quantize_rows(&self, xs: &[f32], k: usize) -> Box<dyn QuantizedBlocks> {
        Box::new(quantize_lhs::<BlockQ8K>(xs, k, k.div_ceil(QK_K)))
    }

    fn matmul_rows(
        &self,
        k: usize,
        lhs: &(dyn std::any::Any + Send + Sync),
        lhs_rows: std::ops::Range<usize>,
        first: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let Some(lhs) = lhs.downcast_ref::<Vec<BlockQ8K>>() else {
            crate::bail!("matmul_rows: the activation was not quantized for a Q6_K weight")
        };
        let (kb, rows) = (self.kb, lhs_rows.len());
        let width = dst.len() / rows.max(1);
        if k != kb * QK_K
            || rows == 0
            || lhs_rows.end * kb > lhs.len()
            || dst.len() != rows * width
            || !first.is_multiple_of(4)
            || !width.is_multiple_of(4)
            || first + width > self.rows
        {
            crate::bail!("output head: rows {lhs_rows:?} against words {first}..{} of {} ({k} wide)", first + width, self.rows)
        }
        let ys = &lhs[lhs_rows.start * kb..lhs_rows.end * kb];
        self.product(ys, rows, first, width, |r, j, v| dst[j * rows + r] = v);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        }
    }

    /// `rows` words of `kb` blocks, plain, as the head and as every other Q6_K weight is kept.
    fn heads(rows: usize, kb: usize, seed: u64) -> (Vec<BlockQ6K>, HeadInTwo, RepackedQ6K) {
        let mut r = numbers(seed);
        let mut plain = vec![BlockQ6K::zeros(); rows * kb];
        for row in plain.chunks_mut(kb) {
            // Words of different lengths, as a vocabulary's are.
            let long = 0.05 * (1.2 + r());
            let f: Vec<f32> = (0..kb * QK_K).map(|_| (r() + r() + r()) * long).collect();
            BlockQ6K::from_float(&f, row);
        }
        let head = HeadInTwo::read(&mut plain_bytes(&plain), rows, kb).unwrap();
        let repacked = Repacked::new(rows, kb, &plain);
        (plain, head, repacked)
    }

    /// Activations near some words, so that a few stand out, with two columns that carry most of them.
    fn activations(plain: &[BlockQ6K], kb: usize, m: usize, seed: u64) -> Vec<f32> {
        let mut r = numbers(seed);
        let (k, rows) = (kb * QK_K, plain.len() / kb);
        let mut out = Vec::new();
        for _ in 0..m {
            let mut near = vec![0f32; k];
            BlockQ6K::to_float(&plain[((r() + 1.0) / 2.0 * (rows - 1) as f32) as usize * kb..][..kb], &mut near);
            near.iter_mut().for_each(|v| *v = *v * 8.0 + r());
            near[7] += 40.0;
            near[k - 3] -= 25.0;
            out.extend(near);
        }
        out
    }

    fn whole(w: &dyn QuantizedType, m: usize, k: usize, n: usize, lhs: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        w.matmul_t((m, k, n), lhs, &mut out).unwrap();
        out
    }

    #[test]
    fn the_whole_head_is_the_same_bits_as_any_q6_k_weight() {
        let (rows, kb) = (4 * 37, 3);
        let (plain, head, repacked) = heads(rows, kb, 11);
        let k = kb * QK_K;
        for m in [1usize, 2, 3, 7, 8, 9, 17, 33] {
            let lhs = activations(&plain, kb, m, 5 + m as u64);
            let (a, b) = (whole(&head, m, k, rows, &lhs), whole(&repacked, m, k, rows, &lhs));
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "{m} rows");
            let ys = head.quantize_rows(&lhs, k);
            let (mut a, mut b) = (vec![0f32; m * 8], vec![0f32; m * 8]);
            head.matmul_rows(k, ys.as_any(), 0..m, 12, &mut a).unwrap();
            repacked.matmul_rows(k, ys.as_any(), 0..m, 12, &mut b).unwrap();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn a_head_gives_back_the_files_bytes() {
        let (rows, kb) = (4 * 9, 2);
        let (plain, head, repacked) = heads(rows, kb, 3);
        assert_eq!(head.bytes(), plain_bytes(&plain));
        let a_row = kb * std::mem::size_of::<BlockQ6K>();
        let some = [35usize, 0, 17, 17];
        assert_eq!(head.rows_bytes(a_row, &mut some.into_iter()).unwrap(), repacked.rows_bytes(a_row, &mut some.into_iter()).unwrap());
        assert!(head.rows_bytes(a_row, &mut [36usize].into_iter()).is_err());
        let (a, b) = (head.dequantize(rows * kb * QK_K).unwrap(), repacked.dequantize(rows * kb * QK_K).unwrap());
        assert_eq!(a.as_slice::<f32>().unwrap(), b.as_slice::<f32>().unwrap());
    }

    /// The kernel, the scalar walk and the plain arithmetic of the module's doc: one score.
    #[test]
    fn the_first_reading_is_the_line_through_the_top_bits() {
        let (rows, kb) = (4 * 5, 3);
        let (plain, head, _) = heads(rows, kb, 23);
        let lhs = activations(&plain, kb, 1, 9);
        let y = quantize_lhs::<BlockQ8K>(&lhs, kb * QK_K, kb);
        for g in 0..rows / 4 {
            let x = &head.top[g * kb..(g + 1) * kb];
            let (mut a, mut b) = ([0f32; 4], [0f32; 4]);
            from_the_top(x, &y, &mut a);
            from_the_top_scalar(x, &y, &mut b);
            for k in 0..4 {
                let mut want = 0f64;
                for ibl in 0..kb {
                    let p = &plain[(4 * g + k) * kb + ibl];
                    for (at, q) in values_q6k(p).iter().enumerate() {
                        let w = p.d.to_f32() as f64 * p.scales[at / 16] as f64 * (BY_TOP * (q >> 4) as f32 + TOP_AT) as f64;
                        want += w * (y[ibl].d * y[ibl].qs[at] as f32) as f64;
                    }
                }
                assert!((a[k] as f64 - want).abs() < 1e-4 * (1.0 + want.abs()), "{} for {want}", a[k]);
                assert!((b[k] as f64 - want).abs() < 1e-4 * (1.0 + want.abs()), "{} for {want}", b[k]);
            }
        }
    }

    /// The one weight's place [`HeadInTwo::off`] reads is the one the whole block's walk finds.
    #[test]
    fn what_is_left_out_is_the_same_read_alone() {
        let (_, head, _) = heads(8, 2, 31);
        let mut blocks = Vec::new();
        for g in 0..2 {
            HeadInTwo::each_sixteen(head.group(g, &mut blocks), |at, k, e| {
                for (i, e) in e.iter().enumerate() {
                    let at = at + i;
                    assert_eq!(head.off(g * 2 + at / QK_K, k, at % QK_K), *e, "row {k} weight {at}");
                }
            });
        }
    }

    #[test]
    fn the_highest_are_a_sorts() {
        let mut r = numbers(77);
        for n in [4usize, 40, 1000, 3 * A_SEARCH + 8] {
            let mut v: Vec<f32> = (0..n).map(|_| (r() * 300.0).round()).collect();
            v[n / 2] = f32::NAN;
            for best in [1usize, 3, 40] {
                let mut want: Vec<f32> = v.iter().copied().filter(|v| !v.is_nan()).collect();
                want.sort_by(|a, b| b.total_cmp(a));
                want.truncate(best);
                let mut got: Vec<f32> = highest(&v, best).into_iter().map(|w| v[w as usize]).collect();
                got.sort_by(|a, b| b.total_cmp(a));
                assert_eq!(got, want, "{best} of {n}");
            }
        }
    }

    /// The reason for all of it: the likeliest words and their scores are the whole head's, and no other
    /// word is told a score that would put it among them.
    #[test]
    fn the_likeliest_words_are_the_whole_heads() {
        let (rows, kb) = (8192, 2);
        let k = kb * QK_K;
        let (plain, head, _) = heads(rows, kb, 101);
        // Until enough rows were seen every score is exact.
        let lhs = activations(&plain, kb, 3, 1);
        let mut out = vec![0f32; 3 * rows];
        head.likeliest((3, k, rows), &lhs, 40, &mut out).unwrap();
        assert_eq!(out, whole(&head, 3, k, rows, &lhs));
        assert!(head.judged.get().is_none());
        head.likeliest((LEARNED_FROM, k, rows), &activations(&plain, kb, LEARNED_FROM, 2), 1, &mut vec![0f32; LEARNED_FROM * rows]).unwrap();
        let judged = head.judged.get().expect("enough rows were seen");
        assert!(judged.columns.contains(&7) && judged.columns.contains(&(k - 3)), "{:?}", judged.columns);
        let mut few = 0;
        for (i, best) in [1usize, 1, 5, 40, 40].into_iter().enumerate() {
            let m = [1, 2, 3, 9, MOST_ROWS][i];
            let lhs = activations(&plain, kb, m, 50 + i as u64);
            let want = whole(&head, m, k, rows, &lhs);
            let mut got = vec![0f32; m * rows];
            let before = readings();
            head.likeliest((m, k, rows), &lhs, best, &mut got).unwrap();
            few += readings()[0] - before[0];
            for (want, got) in want.chunks(rows).zip(got.chunks(rows)) {
                let mut order: Vec<usize> = (0..rows).collect();
                order.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
                let line = want[order[best - 1]];
                for &w in &order {
                    if want[w] >= line {
                        assert_eq!(got[w].to_bits(), want[w].to_bits(), "word {w} of the {best} likeliest");
                    } else {
                        assert!(got[w] < line, "word {w}: {} is not below {line}", got[w]);
                    }
                }
            }
        }
        assert!(few > 0, "no row was answered from its first reading");
    }

    /// Rows of one product share a reading and nothing else: each is told what it is told alone, and one that cannot be
    /// told apart is read whole without the others.
    #[test]
    fn a_row_is_told_the_same_among_others_as_alone() {
        let (rows, kb) = (4096, 1);
        let (plain, head, _) = heads(rows, kb, 19);
        let learn = activations(&plain, kb, LEARNED_FROM, 2);
        head.likeliest((LEARNED_FROM, QK_K, rows), &learn, 1, &mut vec![0f32; LEARNED_FROM * rows]).unwrap();
        let mut lhs = activations(&plain, kb, MOST_ROWS, 8);
        let mut r = numbers(4);
        lhs[2 * QK_K..3 * QK_K].iter_mut().for_each(|v| *v = r() * 0.01);
        let mut together = vec![0f32; MOST_ROWS * rows];
        let before = readings();
        head.likeliest((MOST_ROWS, QK_K, rows), &lhs, 40, &mut together).unwrap();
        let after = readings();
        assert!(after[0] >= before[0] + MOST_ROWS as u64 - 1 && after[2] > before[2], "{before:?} {after:?}");
        for (i, (y, got)) in lhs.chunks(QK_K).zip(together.chunks(rows)).enumerate() {
            let mut alone = vec![0f32; rows];
            head.pass_over.store(0, Ordering::Relaxed);
            head.likeliest((1, QK_K, rows), y, 40, &mut alone).unwrap();
            assert!(got.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()), "row {i}");
        }
        assert_eq!(together[2 * rows..3 * rows], whole(&head, 1, QK_K, rows, &lhs[2 * QK_K..3 * QK_K]));
    }

    /// An activation of the heavy columns alone leaves nothing for the norms to judge: what is left is the
    /// rounding of those columns, and it counts.
    #[test]
    fn a_row_of_the_heavy_columns_alone_is_told_apart_as_exactly() {
        let (rows, kb) = (4096, 1);
        let (plain, head, _) = heads(rows, kb, 77);
        let learn = activations(&plain, kb, LEARNED_FROM, 2);
        head.likeliest((LEARNED_FROM, QK_K, rows), &learn, 1, &mut vec![0f32; LEARNED_FROM * rows]).unwrap();
        let columns = &head.judged.get().unwrap().columns;
        let (mut r, mut few) = (numbers(31), readings()[0]);
        for turn in 0..300 {
            let mut lhs = vec![0f32; QK_K];
            columns.iter().for_each(|&c| lhs[c] = r());
            let want = whole(&head, 1, QK_K, rows, &lhs);
            let mut got = vec![0f32; rows];
            head.likeliest((1, QK_K, rows), &lhs, 3, &mut got).unwrap();
            let mut order: Vec<usize> = (0..rows).collect();
            order.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
            for &w in &order[..3] {
                assert_eq!(got[w].to_bits(), want[w].to_bits(), "turn {turn}, word {w}");
            }
            assert!(order[3..].iter().all(|&w| got[w] <= want[order[2]]), "turn {turn}");
        }
        few = readings()[0] - few;
        assert!(few > 200, "{few} of 300 from the first reading");
    }

    /// Words that all score alike cannot be told apart from their top bits: the whole head is read.
    #[test]
    fn words_too_close_to_tell_apart_are_read_whole() {
        let (rows, kb) = (4096, 1);
        let (plain, head, _) = heads(rows, kb, 7);
        let learn = activations(&plain, kb, LEARNED_FROM, 2);
        head.likeliest((LEARNED_FROM, QK_K, rows), &learn, 1, &mut vec![0f32; LEARNED_FROM * rows]).unwrap();
        let mut r = numbers(4);
        let lhs: Vec<f32> = (0..QK_K).map(|_| r() * 0.01).collect();
        let mut got = vec![0f32; rows];
        let before = readings()[2];
        head.likeliest((1, QK_K, rows), &lhs, 60, &mut got).unwrap();
        assert!(readings()[2] > before);
        assert_eq!(got, whole(&head, 1, QK_K, rows, &lhs));
        // The next is passed over; the one after is tried again, fails and passes two over.
        let mut tried = vec![head.pass_over.load(Ordering::Relaxed)];
        for _ in 0..4 {
            head.likeliest((1, QK_K, rows), &lhs, 60, &mut got).unwrap();
            tried.push(head.pass_over.load(Ordering::Relaxed));
        }
        assert_eq!(tried, [1, 0, 2, 1, 0]);
        // One that tells them apart is tried every time from then on.
        let apart = activations(&plain, kb, 1, 9);
        for _ in 0..2 {
            let first = readings()[0];
            head.likeliest((1, QK_K, rows), &apart, 1, &mut got).unwrap();
            assert!(readings()[0] > first);
            assert_eq!(head.pass_over.load(Ordering::Relaxed), 0);
        }
        // And a row that is not finite tells it in every score, as the whole product does.
        let lhs = vec![f32::NAN; QK_K];
        head.likeliest((1, QK_K, rows), &lhs, 1, &mut got).unwrap();
        let want = whole(&head, 1, QK_K, rows, &lhs);
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
