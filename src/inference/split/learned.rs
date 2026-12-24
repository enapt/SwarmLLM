//! A guesser with no file and no training: a regression from the model's own final states, fitted while it writes (FUTURE_WORK #751).
//!
//! It answers one question: the model's final state here was `h` and the word after it is `y`; what is its final state AT `y`? The model's own
//! output head turns the answer into the word after `y`, and the answer fed back guesses the word after that. Every checked row is an exact
//! example, the REFUSED guesses' rows included: the model computed what its state would have been there. So it learns this conversation from
//! the prompt on, for any family that has a final norm and an output head.
//!
//! Prior art: Hammal, Zweigenbaum and Corro, "Just-in-Time Speculative Decoding" (arXiv 2612.35758, 2026-12-21): the regression (a kernel ridge,
//! linear plus Gaussian), the pairs of refused guesses and the two queues are theirs, reported at 3.4-4.8 words a check on Qwen3-8B with no
//! trained part. Written from the paper, none of its code read. What a split changes: the last segment has all of it the moment a check is
//! walked (the states, the head), so the guesses cross the link with the answer, and the fit runs while the next check is on its way.
//! `stand_in::RunStandIn` is the same regression's linear half, for layers skipped rather than for the next state.
//!
//! The fit is the dual one, `W = Kinv T` over the pairs held: `Kinv` (`f64`, pairs × pairs, in the machine's memory: in `f32` it loses its
//! positive definiteness after some thousand updates) kept exact by block updates; the pairs' rows stay where the model's final norm runs.

use std::collections::VecDeque;

use candle_core::{DType, Device, Tensor};

use super::model::SplitModel;
use super::token_embedding::TokenEmbedding;
use crate::error::SwarmError;

fn err(what: &str) -> impl Fn(candle_core::Error) -> SwarmError + '_ {
    move |e| SwarmError::Internal(format!("learned guesser: {what}: {e}"))
}

/// The inverse of `K + ridge·I` over the pairs held, a pair to a slot; an empty slot's row and column are zero.
struct SlotInverse {
    cap: usize,
    /// No pair sits past this slot.
    used: usize,
    /// `cap × cap`, symmetric, row after row.
    a: Vec<f64>,
}

/// `dst (m × n) += scale · l (m × k) · r (k × n)`; each matrix by its pointer's slice and its (row, column) steps.
#[allow(clippy::too_many_arguments)]
fn add_product(
    (m, n, k): (usize, usize, usize),
    dst: &mut [f64],
    dst_steps: (usize, usize),
    l: &[f64],
    l_steps: (usize, usize),
    r: &[f64],
    r_steps: (usize, usize),
    scale: f64,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let last = |rows: usize, cols: usize, s: (usize, usize)| (rows - 1) * s.0 + (cols - 1) * s.1;
    assert!(last(m, n, dst_steps) < dst.len());
    assert!(last(m, k, l_steps) < l.len() && last(k, n, r_steps) < r.len());
    let threads = if m * n * k < 1 << 16 {
        gemm::Parallelism::None
    } else {
        gemm::Parallelism::Rayon(0)
    };
    // SAFETY: every element read or written lies inside its slice (the asserts above bound the farthest), `dst` is borrowed alone, and the
    // steps are strides of non-overlapping rows and columns of `dst`.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            dst_steps.1 as isize,
            dst_steps.0 as isize,
            true,
            l.as_ptr(),
            l_steps.1 as isize,
            l_steps.0 as isize,
            r.as_ptr(),
            r_steps.1 as isize,
            r_steps.0 as isize,
            1.0,
            scale,
            false,
            false,
            false,
            threads,
        );
    }
}

/// The inverse of a small symmetric positive definite `n × n` matrix (a round's pairs), by Cholesky. `None` where it is not one.
fn small_inverse(m: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = m[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if !(s.is_finite() && s > 0.0) {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // L⁻¹, then (L Lᵀ)⁻¹ = L⁻ᵀ L⁻¹.
    let mut inv = vec![0.0f64; n * n];
    for c in 0..n {
        for i in c..n {
            let unit = if i == c { 1.0 } else { 0.0 };
            let s: f64 = (c..i).map(|k| l[i * n + k] * inv[k * n + c]).sum();
            inv[i * n + c] = (unit - s) / l[i * n + i];
        }
    }
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (i..n).map(|k| inv[k * n + i] * inv[k * n + j]).sum();
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
    Some(out)
}

impl SlotInverse {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            used: 0,
            a: vec![0.0; cap * cap],
        }
    }

    /// `inverse · k`, `k` being `used × n` (a row a slot).
    fn times(&self, k: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.used * n];
        add_product(
            (self.used, n, self.used),
            &mut out,
            (n, 1),
            &self.a,
            (self.cap, 1),
            k,
            (n, 1),
            1.0,
        );
        out
    }

    /// Leave the pairs in `slots` out: `P - G·P_rr⁻¹·Gᵀ`, `G` the inverse's columns there. False where the inverse has drifted.
    fn forget(&mut self, slots: &[usize]) -> bool {
        let (n, r, cap) = (self.used, slots.len(), self.cap);
        if r == 0 {
            return true;
        }
        let mut g = vec![0.0; n * r];
        for i in 0..n {
            for (c, &s) in slots.iter().enumerate() {
                g[i * r + c] = self.a[i * cap + s];
            }
        }
        let corner: Vec<f64> = slots
            .iter()
            .flat_map(|&s| g[s * r..(s + 1) * r].to_vec())
            .collect();
        let Some(inverse) = small_inverse(&corner, r) else {
            return false;
        };
        let mut gi = vec![0.0; n * r];
        add_product(
            (n, r, r),
            &mut gi,
            (r, 1),
            &g,
            (r, 1),
            &inverse,
            (r, 1),
            1.0,
        );
        add_product(
            (n, n, r),
            &mut self.a,
            (cap, 1),
            &gi,
            (r, 1),
            &g,
            (1, r),
            -1.0,
        );
        for &s in slots {
            for i in 0..n {
                self.a[i * cap + s] = 0.0;
                self.a[s * cap + i] = 0.0;
            }
        }
        true
    }

    /// Take the pairs in `slots` (empty until now) in: `across` is their kernel with every pair held (`used × slots`), `among` with each
    /// other, the ridge on neither. False where the inverse has drifted.
    fn add(&mut self, slots: &[usize], across: &[f64], among: &[f64], ridge: f64) -> bool {
        let (k, before, cap) = (slots.len(), self.used, self.cap);
        if k == 0 {
            return true;
        }
        let w = self.times(across, k);
        // The new pairs' own block, less what the pairs held already explain of it.
        let mut m = among.to_vec();
        for i in 0..k {
            m[i * k + i] += ridge;
        }
        add_product(
            (k, k, before),
            &mut m,
            (k, 1),
            across,
            (1, k),
            &w,
            (k, 1),
            -1.0,
        );
        let Some(inverse) = small_inverse(&m, k) else {
            return false;
        };
        self.used = before.max(slots.iter().max().map_or(0, |&s| s + 1));
        let n = self.used;
        let mut u = w;
        u.resize(n * k, 0.0);
        for (c, &s) in slots.iter().enumerate() {
            u[s * k + c] = -1.0;
        }
        let mut ui = vec![0.0; n * k];
        add_product(
            (n, k, k),
            &mut ui,
            (k, 1),
            &u,
            (k, 1),
            &inverse,
            (k, 1),
            1.0,
        );
        add_product(
            (n, n, k),
            &mut self.a,
            (cap, 1),
            &ui,
            (k, 1),
            &u,
            (1, k),
            1.0,
        );
        true
    }
}

/// What the kernel is scaled by, read off the prompt once.
#[derive(Clone, Copy, Debug)]
struct Figures {
    /// A word's row is multiplied by this, so it weighs as much as a state.
    word_scale: f64,
    /// The Gaussian's height: the mean squared length of an input.
    amplitude: f64,
    /// Twice its width squared: the inputs' mean squared distance from their mean.
    two_widths: f64,
    ridge: f64,
}

/// How a [`LearnedGuesser`] is sized.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LearnedShape {
    /// Pairs held, at most: half of them may be the reply's own positions.
    pub pairs: usize,
    /// The ridge, as a share of an input's mean squared length.
    pub ridge: f64,
}

impl LearnedShape {
    /// Fewer pairs than this say nothing of a reply.
    pub(crate) const FEWEST: usize = 256;

    /// The most pairs whose rows fit in `room` bytes beside the layers: `most`, or half as many as often as it takes. `None` where not even
    /// [`Self::FEWEST`] do.
    pub(crate) fn within(room: u64, hidden: usize, most: usize) -> Option<Self> {
        let bytes = |pairs: usize| (pairs * hidden * 3 * DType::F32.size_in_bytes()) as u64;
        std::iter::successors(Some(most), |p| Some(p / 2))
            .take_while(|&p| p >= Self::FEWEST)
            .find(|&p| bytes(p) <= room)
            .map(|pairs| Self { pairs, ridge: 0.01 })
    }
}

/// One reply's regression from (the model's final state, the word after it) to its final state at that word.
pub(crate) struct LearnedGuesser {
    shape: LearnedShape,
    figures: Figures,
    /// The pairs' rows, `[pairs, hidden]` each, a slot to a pair: the state before, the word's row (scaled), the state at the word.
    before: Tensor,
    word: Tensor,
    at: Tensor,
    /// Each input's squared length.
    lengths: Vec<f64>,
    inverse: SlotInverse,
    /// On a card, what [`Self::expect`] asks there: made at the first ask after pairs were learned.
    on_card: std::cell::RefCell<Option<OnCard>>,
    /// Slots of the reply's own positions and of guesses it refused, oldest first; those free.
    kept: VecDeque<usize>,
    refused: VecDeque<usize>,
    free: Vec<usize>,
}

/// The stretches of `slots` (ascending) that follow one another without a gap, as ranges of its places.
fn runs_of(slots: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, &slot) in slots.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if slots[i - 1] + 1 == slot => run.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs
}

/// What a card is asked with, all `f32`: the inverse, `[pairs, pairs]`, and the inputs' squared lengths. The inverse is kept in `f64` on the host;
/// only this copy of it is rounded, so no error grows from one update to the next.
struct OnCard {
    inverse: Tensor,
    lengths: Tensor,
}

/// Pairs taken in at once, at most: a prompt's thousand go in parts, each part's own block inverted by itself.
const TAKEN_AT_ONCE: usize = 64;

impl LearnedGuesser {
    /// A guesser scaled to a prompt: its final states `states` (`[n, hidden]`, normed) and `words`, the rows of the words at those positions
    /// (`[n, hidden]`, unscaled). It holds no pair yet.
    pub(crate) fn scaled_to(
        states: &Tensor,
        words: &Tensor,
        shape: LearnedShape,
    ) -> Result<Self, SwarmError> {
        let (_, hidden) = states.dims2().map_err(err("the prompt's rows"))?;
        let mean_square = |t: &Tensor| -> candle_core::Result<f64> {
            Ok(f64::from(
                t.to_dtype(DType::F32)?
                    .sqr()?
                    .sum(1)?
                    .mean(0)?
                    .to_scalar::<f32>()?,
            ))
        };
        // One row has no spread of its own: its size says as much as can be said.
        let off_the_mean = |t: &Tensor| -> candle_core::Result<f64> {
            let t = t.to_dtype(DType::F32)?;
            if t.dim(0)? < 2 {
                return mean_square(&t);
            }
            mean_square(&t.broadcast_sub(&t.mean_keepdim(0)?)?)
        };
        let of = |t: candle_core::Result<f64>| {
            t.map_err(err("the prompt's scale")).and_then(|v| {
                if v.is_finite() && v > 0.0 {
                    Ok(v)
                } else {
                    Err(SwarmError::Internal(format!(
                        "learned guesser: the prompt's rows scale to {v}"
                    )))
                }
            })
        };
        let state = of(mean_square(states))?;
        let word = of(mean_square(words))?;
        let word_scale = (state / word).sqrt();
        let amplitude = 2.0 * state;
        let spread = of(off_the_mean(states))? + word_scale * word_scale * of(off_the_mean(words))?;
        let device = states.device();
        let empty = || {
            Tensor::zeros((shape.pairs, hidden), DType::F32, device).map_err(err("room for pairs"))
        };
        Ok(Self {
            figures: Figures {
                word_scale,
                amplitude,
                two_widths: 2.0 * spread,
                ridge: shape.ridge * amplitude,
            },
            before: empty()?,
            word: empty()?,
            at: empty()?,
            lengths: vec![0.0; shape.pairs],
            inverse: SlotInverse::new(shape.pairs),
            on_card: Default::default(),
            kept: VecDeque::new(),
            refused: VecDeque::new(),
            free: (0..shape.pairs).rev().collect(),
            shape,
        })
    }

    pub(crate) fn pairs(&self) -> usize {
        self.kept.len() + self.refused.len()
    }

    /// Each row's squared length, and the products of every row with the pairs held then with each other: `[used, n]` and `[n, n]`.
    fn products(
        &self,
        before: &Tensor,
        word: &Tensor,
        among: bool,
    ) -> Result<[Vec<f64>; 3], SwarmError> {
        let used = self.inverse.used;
        let read = || -> candle_core::Result<_> {
            let lengths = (before.sqr()?.sum(1)? + word.sqr()?.sum(1)?)?;
            let (b, w) = (before.t()?.contiguous()?, word.t()?.contiguous()?);
            let mut parts = vec![lengths];
            if used > 0 {
                let across = (self.before.narrow(0, 0, used)?.matmul(&b)?
                    + self.word.narrow(0, 0, used)?.matmul(&w)?)?;
                parts.push(across.flatten_all()?);
            }
            if among {
                parts.push((before.matmul(&b)? + word.matmul(&w)?)?.flatten_all()?);
            }
            Tensor::cat(&parts, 0)?.to_vec1::<f32>()
        };
        let all = read().map_err(err("products"))?;
        let n = all.len().min(before.dim(0).map_err(err("products"))?);
        let wide = |s: &[f32]| s.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let (lengths, rest) = all.split_at(n);
        let (across, within) = rest.split_at(used * n);
        Ok([wide(lengths), wide(across), wide(within)])
    }

    /// A linear and a Gaussian kernel, from two inputs' product and squared lengths.
    fn kernel(&self, product: f64, a: f64, b: f64) -> f64 {
        let apart = (a + b - 2.0 * product).max(0.0);
        product + self.figures.amplitude * (-apart / self.figures.two_widths).exp()
    }

    fn across(&self, products: &[f64], lengths: &[f64]) -> Vec<f64> {
        let n = lengths.len();
        products
            .iter()
            .enumerate()
            .map(|(i, &p)| self.kernel(p, self.lengths[i / n], lengths[i % n]))
            .collect()
    }

    /// Learn from checked rows: for each, the state before it, its word's row (unscaled) and the state at it (`[n, hidden]` each), and whether
    /// the reply kept it. The oldest pairs past the quotas are forgotten: a refused guess teaches about where the reply stands, a kept one
    /// about the whole conversation, so each kind leaves only for its own.
    pub(crate) fn learn(
        &mut self,
        before: &Tensor,
        words: &Tensor,
        at: &Tensor,
        kept: &[bool],
    ) -> Result<(), SwarmError> {
        let n = kept.len();
        let mut from = 0;
        while from < n {
            let take = (n - from).min(TAKEN_AT_ONCE);
            let part = |t: &Tensor| {
                t.narrow(0, from, take)
                    .and_then(|t| t.to_dtype(DType::F32))
                    .and_then(|t| t.contiguous())
                    .map_err(err("new rows"))
            };
            self.learn_part(
                &part(before)?,
                &part(words)?,
                &part(at)?,
                &kept[from..from + take],
            )?;
            from += take;
        }
        Ok(())
    }

    fn learn_part(
        &mut self,
        before: &Tensor,
        words: &Tensor,
        at: &Tensor,
        kept: &[bool],
    ) -> Result<(), SwarmError> {
        self.on_card.take();
        let most_kept = self.shape.pairs / 2;
        let new_kept = kept.iter().filter(|&&k| k).count();
        let new_refused = kept.len() - new_kept;
        let mut leaving = Vec::new();
        while self.kept.len() + new_kept > most_kept {
            match self.kept.pop_front() {
                Some(s) => leaving.push(s),
                None => break,
            }
        }
        while self.kept.len() + new_kept + self.refused.len() + new_refused > self.shape.pairs {
            match self.refused.pop_front().or_else(|| self.kept.pop_front()) {
                Some(s) => leaving.push(s),
                None => break,
            }
        }
        let drifted = || SwarmError::Internal("learned guesser: its inverse drifted".into());
        if !self.inverse.forget(&leaving) {
            return Err(drifted());
        }
        self.free.extend(leaving);
        let words = (words * self.figures.word_scale).map_err(err("words"))?;
        let [lengths, across, among] = self.products(before, &words, true)?;
        let across = self.across(&across, &lengths);
        let n = kept.len();
        let among: Vec<f64> = among
            .iter()
            .enumerate()
            .map(|(i, &p)| self.kernel(p, lengths[i / n], lengths[i % n]))
            .collect();
        if self.free.len() < n {
            return Err(SwarmError::Internal(
                "learned guesser: no room for a pair".into(),
            ));
        }
        // The lowest first, so rows that come together stay together and go to the card in a few copies.
        self.free.sort_unstable_by(|a, b| b.cmp(a));
        let slots = self.free.split_off(self.free.len() - n);
        let slots: Vec<usize> = slots.into_iter().rev().collect();
        if !self
            .inverse
            .add(&slots, &across, &among, self.figures.ridge)
        {
            return Err(drifted());
        }
        for run in runs_of(&slots) {
            let put = |to: &Tensor, rows: &Tensor| -> candle_core::Result<()> {
                to.slice_set(
                    &rows.narrow(0, run.start, run.len())?.copy()?,
                    0,
                    slots[run.start],
                )
            };
            put(&self.before, before)
                .and_then(|()| put(&self.word, &words))
                .and_then(|()| put(&self.at, at))
                .map_err(err("keeping pairs"))?;
        }
        for (i, &slot) in slots.iter().enumerate() {
            self.lengths[slot] = lengths[i];
            if kept[i] {
                self.kept.push_back(slot);
            } else {
                self.refused.push_back(slot);
            }
        }
        Ok(())
    }

    /// The final states expected at words whose rows are `words` (unscaled), each after a state of `before`: `[n, hidden]` in and out.
    pub(crate) fn expect(&self, before: &Tensor, words: &Tensor) -> Result<Tensor, SwarmError> {
        let used = self.inverse.used;
        if used == 0 {
            return Err(SwarmError::Internal("learned guesser: no pair yet".into()));
        }
        let words = (words * self.figures.word_scale).map_err(err("words"))?;
        if before.device().is_cuda() {
            return self.expect_on_card(before, &words).map_err(err("a guess"));
        }
        let [lengths, products, _] = self.products(before, &words, false)?;
        let n = lengths.len();
        let weights = self.inverse.times(&self.across(&products, &lengths), n);
        let weights: Vec<f32> = weights.iter().map(|&w| w as f32).collect();
        Tensor::from_vec(weights, (used, n), before.device())
            .and_then(|w| w.t()?.contiguous()?.matmul(&self.at.narrow(0, 0, used)?))
            .map_err(err("a guess"))
    }

    /// [`Self::expect`] with nothing read back from the card: a tree asks four or five times, and each read waits for all the card has queued.
    /// `words` scaled.
    fn expect_on_card(&self, before: &Tensor, words: &Tensor) -> candle_core::Result<Tensor> {
        let used = self.inverse.used;
        let mut held = self.on_card.borrow_mut();
        let fit = match &mut *held {
            Some(fit) => fit,
            none => {
                let cap = self.inverse.cap;
                let inverse: Vec<f32> = (0..used)
                    .flat_map(|i| &self.inverse.a[i * cap..i * cap + used])
                    .map(|&v| v as f32)
                    .collect();
                let lengths: Vec<f32> = self.lengths[..used].iter().map(|&v| v as f32).collect();
                none.insert(OnCard {
                    inverse: Tensor::from_vec(inverse, (used, used), before.device())?,
                    lengths: Tensor::from_vec(lengths, (1, used), before.device())?,
                })
            }
        };
        let with = |new: &Tensor, held: &Tensor| {
            new.contiguous()?
                .matmul(&held.narrow(0, 0, used)?.t()?.contiguous()?)
        };
        let products = (with(before, &self.before)? + with(words, &self.word)?)?;
        let lengths = (before.sqr()?.sum_keepdim(1)? + words.sqr()?.sum_keepdim(1)?)?;
        let apart =
            (lengths.broadcast_add(&fit.lengths)? - (&products * 2.0)?)?.clamp(0f32, f32::MAX)?;
        let near = ((apart / -self.figures.two_widths)?.exp()? * self.figures.amplitude)?;
        (products + near)?
            .matmul(&fit.inverse)?
            .matmul(&self.at.narrow(0, 0, used)?)
    }
}

impl SplitModel {
    /// A row for each word, for a guesser beside this range: the token table's where it holds one, else, on a split's last segment, the output
    /// head's. In a tied model (every Gemma 4) the head IS the table (`loader`: read from `token_embd.weight`); in another it tells words
    /// apart as well, which is all the learned guesser asks of it. Looked up by [`Self::rows_of_words`] alone, which widens what it reads.
    pub(crate) fn word_rows(&self) -> Option<TokenEmbedding> {
        if self.tok_embeddings.is_some() {
            return self.tok_embeddings.clone();
        }
        let head = self.output.as_ref()?.quantized_weight()?;
        TokenEmbedding::try_quantized(head, &head.device())
    }

    /// `words`' rows from [`Self::word_rows`]' table, `[n, hidden]` in `f32` where the final norm runs.
    pub(crate) fn rows_of_words(
        &self,
        table: &TokenEmbedding,
        words: &[u32],
        device: &Device,
    ) -> Result<Tensor, SwarmError> {
        // A guess is a number another computer may have chosen, and a table on a card does not check it.
        if let Some(w) = words.iter().find(|&&w| w as usize >= table.rows()) {
            return Err(SwarmError::Internal(format!(
                "learned guesser: word {w} is not in the model's table"
            )));
        }
        Tensor::new(words, &table.device())
            .and_then(|ids| table.forward(&ids))
            .and_then(|t| t.to_device(device))
            .and_then(|t| t.to_dtype(DType::F32))
            .map_err(err("the words' rows"))
    }

    /// A tree of the words `guesser` expects after `next_token`, which stands at `at`; `hidden` is the model's normed final state before it,
    /// `[1, 1, hidden]`, `table` [`Self::word_rows`]. `reply`: [`super::row_tree::grown_by_rows`].
    pub(crate) fn learned_tree(
        &self,
        (guesser, table): (&LearnedGuesser, &TokenEmbedding),
        next_token: u32,
        hidden: &Tensor,
        at: usize,
        shape: super::row_tree::RowTree,
        reply: (
            &crate::types::SamplingParams,
            &[u32],
            Option<&crate::inference::coupled_noise::CoupledNoise>,
        ),
    ) -> Result<crate::inference::draft_tree::GrownTree, SwarmError> {
        super::row_tree::grown_by_rows(next_token, hidden, at, shape, reply, &mut |words, from| {
            let from = from.squeeze(0).map_err(err("a guess's row"))?;
            let rows = self.rows_of_words(table, words, from.device())?;
            let next = guesser
                .expect(&from, &rows)?
                .unsqueeze(0)
                .map_err(err("a guess's row"))?;
            let scores = self
                .logits_from(&next)?
                .squeeze(0)
                .map_err(err("a guess's scores"))?;
            Ok((scores, next))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(rows: usize, cols: usize, seed: u64) -> Tensor {
        let mut s = seed;
        let v: Vec<f32> = (0..rows * cols)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();
        Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap()
    }

    /// The inverse kept by adding and forgetting pairs is the inverse of the kernel of the pairs held.
    #[test]
    fn the_inverse_kept_is_the_inverse_of_the_pairs_held() {
        let (states, words, after) = (random(200, 16, 1), random(200, 16, 2), random(200, 16, 3));
        let shape = LearnedShape {
            pairs: 48,
            ridge: 0.01,
        };
        let mut g = LearnedGuesser::scaled_to(&states, &words, shape).unwrap();
        for (i, kept) in (0..200)
            .step_by(10)
            .zip([[true; 10], [false; 10]].iter().cycle())
        {
            let part = |t: &Tensor| t.narrow(0, i, 10).unwrap();
            g.learn(&part(&states), &part(&words), &part(&after), kept)
                .unwrap();
        }
        assert_eq!(
            (g.kept.len(), g.pairs()),
            (24, 48),
            "half for the reply's own"
        );
        let used = g.inverse.used;
        let [_, _, among] = g
            .products(
                &g.before.narrow(0, 0, used).unwrap(),
                &g.word.narrow(0, 0, used).unwrap(),
                true,
            )
            .unwrap();
        for i in 0..used {
            for j in 0..used {
                let s: f64 = (0..used)
                    .map(|k| {
                        let ridge = if i == k { g.figures.ridge } else { 0.0 };
                        (g.kernel(among[i * used + k], g.lengths[i], g.lengths[k]) + ridge)
                            * g.inverse.a[k * 48 + j]
                    })
                    .sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-5, "({i}, {j}) = {s}");
            }
        }
    }

    #[test]
    fn slots_that_follow_one_another_are_one_copy() {
        assert_eq!(runs_of(&[3, 4, 5, 9, 11, 12]), [0..3, 3..4, 4..6]);
        assert!(runs_of(&[]).is_empty());
    }

    /// A card with little room left gets a smaller guesser, a full one none.
    #[test]
    fn a_guesser_is_cut_to_the_room_beside_the_layers() {
        let whole = 2048 * 4096 * 12;
        let pairs = |room| LearnedShape::within(room, 4096, 2048).map(|s| s.pairs);
        assert_eq!(pairs(whole), Some(2048));
        assert_eq!(pairs(whole - 1), Some(1024));
        assert_eq!(pairs(whole / 8), Some(256));
        assert_eq!(pairs(whole / 8 - 1), None);
    }

    /// It learns a rule its pairs follow and says what follows a pair it never saw.
    #[test]
    fn what_the_pairs_show_is_what_it_expects() {
        let (states, words) = (random(400, 8, 5), random(400, 8, 6));
        let turn = random(16, 8, 7);
        let after = Tensor::cat(&[&states, &words], 1)
            .unwrap()
            .matmul(&turn)
            .unwrap();
        let shape = LearnedShape {
            pairs: 700,
            ridge: 1e-5,
        };
        let mut g = LearnedGuesser::scaled_to(&states, &words, shape).unwrap();
        let of = |t: &Tensor, a: usize, n: usize| t.narrow(0, a, n).unwrap();
        g.learn(
            &of(&states, 0, 350),
            &of(&words, 0, 350),
            &of(&after, 0, 350),
            &[true; 350],
        )
        .unwrap();
        let said = g
            .expect(&of(&states, 350, 50), &of(&words, 350, 50))
            .unwrap();
        let off = (said - of(&after, 350, 50))
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap();
        let size = of(&after, 350, 50).sqr().unwrap().mean_all().unwrap();
        let (off, size) = (
            off.to_scalar::<f32>().unwrap(),
            size.to_scalar::<f32>().unwrap(),
        );
        assert!(off < 0.01 * size, "off by {off} of {size}");
    }
}
