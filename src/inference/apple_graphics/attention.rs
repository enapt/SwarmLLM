//! A prompt chunk's attention on an Apple chip's graphics: which calls go there, and whether what comes back is right.
//!
//! Prior art: llama.cpp's `kernel_flash_attn_ext` (`ggml-metal`) for the loop, MLX's steel attention for a tile's size.
//! Neither checks an answer. A softmax has no random-vector check as a product has (`super::Checked`), so some rows of
//! every answer are worked out again by the processor, other ones at every call, and every number is looked at
//! ([`Attention::checked_copy`]).

use super::{is_right, lock, Fault, Seen, Times, GRAPHICS};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::inference::attn_rows;
use crate::inference::decode_attn::{KvPlanes, Planes};
use rayon::prelude::*;

/// The fewest query rows ever sent there: a threadgroup of them.
const FEWEST_ROWS: usize = 32;

/// One layer's question: `heads` query heads of `rows` rows, `d` wide, over an 8-bit cache's keys and values.
#[derive(Clone, Copy)]
pub(crate) struct Asked<'a> {
    pub(crate) heads: usize,
    /// Query heads that share a head of keys.
    pub(crate) a_group: usize,
    pub(crate) rows: usize,
    pub(crate) d: usize,
    pub(crate) keys: usize,
    /// From the first key of the first head on, and the bytes from one head to the next.
    pub(crate) k: &'a [u8],
    pub(crate) v: &'a [u8],
    pub(crate) k_head: usize,
    pub(crate) v_head: usize,
    /// `[heads, rows, d]`, not scaled.
    pub(crate) q: &'a [f32],
    /// The keys a row sees; all of them between the first and the last.
    pub(crate) seen: &'a [Range<usize>],
    pub(crate) scale: f32,
    pub(crate) cap: Option<f32>,
    pub(crate) sinks: Option<&'a [f32]>,
}

impl<'a> Asked<'a> {
    /// The question a call of `prefill_attn::gqa_prefill_attention_cpu` is, where a chip could be asked it: one
    /// conversation's rows over an 8-bit cache, each seeing all the keys between its first and its last (`mask_of` a
    /// row's additive mask, where there is one).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn of<'m>(
        q: &'a [f32],
        [heads, kv_heads, rows, keys, d]: [usize; 5],
        k: &KvPlanes<'a>,
        v: &KvPlanes<'a>,
        seen: &'a [Range<usize>],
        mask_of: impl Fn(usize) -> Option<&'m [f32]> + Sync,
        scale: f32,
        cap: Option<f32>,
        sinks: Option<&'a [f32]>,
    ) -> Option<Self> {
        let (KvPlanes::Q8(k), KvPlanes::Q8(v)) = (k, v) else {
            return None;
        };
        if rows < FEWEST_ROWS || q.len() != heads * rows * d || seen.len() != rows {
            return None;
        }
        let from = |p: &Planes<'a, u8>| p.data.get(p.offset..);
        let asked = Self {
            heads,
            a_group: heads / kv_heads.max(1),
            rows,
            d,
            keys,
            k: from(k)?,
            v: from(v)?,
            k_head: k.strides[1],
            v_head: v.strides[1],
            q,
            seen,
            scale,
            cap,
            sinks,
        };
        let whole = |(i, s): (usize, &Range<usize>)| {
            mask_of(i).is_none_or(|m| m[s.clone()].iter().all(|&x| x == 0.0))
        };
        (asked.holds_together() && seen.par_iter().enumerate().all(whole)).then_some(asked)
    }

    /// Key-query pairs scored, which is what the time follows.
    fn pairs(&self) -> usize {
        let seen: usize = self.seen.iter().map(ExactSizeIterator::len).sum();
        seen.saturating_mul(self.heads)
    }

    /// A score and a value's share of the answer, each a head's width.
    fn multiplications(&self) -> usize {
        self.pairs().saturating_mul(2 * self.d)
    }

    /// Is every number the chip would read in the slices? Its kernel does not ask.
    fn holds_together(&self) -> bool {
        let row = attn_rows::q8_row_len(self.d);
        let groups = self.heads / self.a_group.max(1);
        let ends = |head: usize| {
            let last = groups.checked_sub(1)?.checked_mul(head)?;
            last.checked_add(self.keys.checked_mul(row)?)
        };
        self.a_group > 0
            && groups * self.a_group == self.heads
            && self.d.is_multiple_of(attn_rows::Q8_BLOCK)
            && self.q.len() == self.heads * self.rows * self.d
            && self.seen.len() == self.rows
            && self.seen.iter().all(|s| s.end <= self.keys)
            && self.sinks.is_none_or(|s| s.len() == self.heads)
            && ends(self.k_head).is_some_and(|e| e <= self.k.len())
            && ends(self.v_head).is_some_and(|e| e <= self.v.len())
    }

    /// Row `row` of head `head` by the processor, over the values the cache holds, and the size of one such value: the
    /// root of the mean square over some of those the row reads.
    pub(super) fn by_the_processor(&self, head: usize, row: usize) -> (Vec<f32>, f64) {
        let len = self.keys * attn_rows::q8_row_len(self.d);
        let group = head / self.a_group;
        let q = &self.q[(head * self.rows + row) * self.d..][..self.d];
        let mut out = vec![0f32; self.d];
        attn_rows::one_row_over_q8_values(
            q,
            self.seen[row].clone(),
            &self.k[group * self.k_head..][..len],
            &self.v[group * self.v_head..][..len],
            self.scale,
            self.cap,
            self.sinks.map(|s| s[head]),
            &mut out,
        );
        const SOME: usize = 64;
        let seen = self.seen[row].clone();
        let bytes = attn_rows::q8_row_len(self.d);
        let (mut squared, mut read) = (0f64, 0u32);
        let mut value = vec![0f32; self.d];
        for key in seen.clone().step_by(seen.len().div_ceil(SOME).max(1)) {
            let at = group * self.v_head + key * bytes;
            attn_rows::q8_row_values(&self.v[at..at + bytes], &mut value);
            squared += value.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            read += 1;
        }
        (out, (squared / f64::from(read.max(1))).sqrt())
    }
}

/// A chip that answers attention. `metal::Metal`, and in tests ones that fail.
pub(crate) trait Attends: Send {
    /// Is there a kernel for heads this wide?
    fn attends(&self, d: usize) -> bool;

    /// Each head's `[rows, d]`, in the chip's own memory until its next answer; one number of every row was none before
    /// the command went, so a row nobody wrote shows. After an error it is not asked again.
    fn attend(&mut self, asked: &Asked<'_>, limit: Duration) -> Result<Vec<&[f32]>, Fault>;
}

/// Calls that cost alike: rows and keys to within a factor of two, and the heads.
type AKind = (u32, u32, usize, usize, usize);

/// Both sides' times, for attention alone: the products beside it have their own.
#[derive(Default)]
pub(crate) struct Attention {
    times: Mutex<HashMap<AKind, Times>>,
    /// Which rows the next answer is checked by.
    turn: AtomicUsize,
    pub(super) seen: Seen,
}

impl Attention {
    /// The answer to `asked` where the chip gives it, and whether both sides are known by it. `None` where the processor
    /// should, whose time the caller then says ([`Self::note`]); an error where the chip failed and is to be asked nothing
    /// more. `mark` is held around the command alone, not where the turn is the processor's.
    pub(crate) fn there<C: Attends>(
        &self,
        chip: &Mutex<C>,
        mark: Option<&super::mark::Mark>,
        asked: &Asked<'_>,
    ) -> Result<Option<(Vec<f32>, bool)>, Fault> {
        if asked.rows < FEWEST_ROWS || !lock(chip).attends(asked.d) {
            return Ok(None);
        }
        let (turn, first) = {
            let mut times = lock(&self.times);
            let t = times.entry(kind(asked)).or_default();
            t.forget_what_is_old(Instant::now());
            (t.graphics_next(), t.tried[GRAPHICS] == 0)
        };
        if !turn {
            return Ok(None);
        }
        let began = Instant::now();
        let out = {
            let mut chip = lock(chip);
            let inside = mark.map(super::mark::Mark::inside);
            let answer = chip.attend(asked, limit(asked));
            if let Some(inside) = inside {
                inside.over(answer.as_ref().err());
            }
            let answer = answer?;
            self.seen.command(began.elapsed());
            // A kind's first answer is worked out again whole.
            let checked = if first { asked.rows } else { CHECKED };
            self.checked_copy(asked, &answer, checked)?
        };
        let Some(out) = out else { return Ok(None) };
        let known = self.note(asked, GRAPHICS, began.elapsed());
        Ok(Some((out, known)))
    }

    #[cfg(test)]
    pub(crate) fn chips_turn(&self, asked: &Asked<'_>) -> bool {
        lock(&self.times)[&kind(asked)].graphics_next()
    }

    /// `side` answered `asked` in `took`: `true` where both sides are known by it.
    pub(super) fn note(&self, asked: &Asked<'_>, side: usize, took: Duration) -> bool {
        let pairs = asked.pairs().max(1);
        // Only a kind the chip was offered is there to be noted.
        let known = lock(&self.times)
            .get_mut(&kind(asked))
            .and_then(|t| t.note(side, took, pairs).then(|| t.of(pairs)));
        let Some([graphics_ms, processor_ms]) = known else {
            return false;
        };
        tracing::info!(
            rows = asked.rows,
            keys = asked.keys,
            heads = asked.heads,
            wide = asked.d,
            graphics_ms,
            processor_ms,
            "A prompt's attention, timed on this Mac's graphics and its processor"
        );
        self.seen.timed(
            asked.rows,
            asked.multiplications(),
            [graphics_ms, processor_ms],
            // Attention goes to one side whole.
            0.0,
        );
        true
    }

    /// `answer` copied out of the chip's memory: every number of it finite, and of each head `checked` rows the
    /// processor's own, others at every call. `None` where the row that asks is no number, or the processor's own answer
    /// is none: that is the model's doing, and says nothing of the graphics. Both are looked at: the processor rounds a
    /// query to 8 bits, and makes a number of what was none.
    ///
    /// A row nobody wrote still has its mark, so what the second half looks for is a wrong computation: keys read from
    /// another place, a tile taken for the next. That is wrong in every row, or in all of a threadgroup's.
    fn checked_copy(
        &self,
        asked: &Asked<'_>,
        answer: &[&[f32]],
        checked: usize,
    ) -> Result<Option<Vec<f32>>, Fault> {
        let Asked { heads, rows, d, .. } = *asked;
        if answer.len() != heads || answer.iter().any(|a| a.len() != rows * d) {
            return Err(Fault::Refused(format!("not {heads} heads of {rows} x {d}")));
        }
        let turn = self.turn.fetch_add(1, Ordering::Relaxed) as u64;
        let mut out = vec![0f32; heads * rows * d];
        let wrong = out
            .par_chunks_mut(rows * d)
            .zip(answer)
            .enumerate()
            .find_map_any(|(head, (out, there))| {
                out.copy_from_slice(there);
                let finite = |row: &[f32]| row.iter().all(|v| v.is_finite());
                let asks = |row: usize| finite(&asked.q[(head * rows + row) * d..][..d]);
                if let Some(at) = out.iter().position(|v| !v.is_finite()) {
                    let row = at / d;
                    let theirs = asks(row) && finite(&asked.by_the_processor(head, row).0);
                    return Some((row, theirs));
                }
                // No pattern of layers and chunks keeps some rows from their turn.
                let any = (turn << 16 | head as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                let first = any as usize % rows;
                (0..checked)
                    .map(|i| (first + i * rows / checked) % rows)
                    .find_map(|row| {
                        let (here, value) = asked.by_the_processor(head, row);
                        if !asks(row) || !finite(&here) {
                            return Some((row, false));
                        }
                        let share = apart(&out[row * d..][..d], &here, value);
                        self.seen.error(share);
                        (!is_right(share)).then_some((row, true))
                    })
            });
        match wrong {
            Some((row, true)) => Err(Fault::Wrong { row, rows }),
            Some((_, false)) => Ok(None),
            None => Ok(Some(out)),
        }
    }
}

/// Rows of each head's answer worked out again. At 8,192 keys two of 512 are a few hundredths of the chip's own time.
const CHECKED: usize = 2;

fn kind(asked: &Asked<'_>) -> AKind {
    let size = |n: usize| n.max(1).ilog2();
    (
        size(asked.rows),
        size(asked.pairs() / (asked.rows * asked.heads).max(1)),
        asked.heads,
        asked.a_group,
        asked.d,
    )
}

/// How far `there` is from `here`, the row the processor made of values of the size `value`: a share of the line, past
/// which it is another row.
///
/// Both read the same 8-bit keys and values. Between them are the order of the sums and the halves the chip holds a value
/// in: 2e-4 of a value at most on GitHub's Macs, a fifth of the line. It is drawn by the values as well as by the answer,
/// since values that cancel leave a small answer with the rounding of large ones.
pub(super) fn apart(there: &[f32], here: &[f32], value: f64) -> f64 {
    const LINE: f64 = 1e-3;
    let (mut off, mut size) = (0f64, 0f64);
    for (a, b) in there.iter().zip(here) {
        off += (*a as f64 - *b as f64).powi(2);
        size += (*b as f64).powi(2);
    }
    // A row that saw no key is zeroes on both sides.
    off.sqrt() / (LINE * (size.sqrt() + value) + 1e-9)
}

/// As `super::limit`: five seconds for somebody else's work, then a tenth of a nanosecond a multiplication.
fn limit(asked: &Asked<'_>) -> Duration {
    Duration::from_secs(5) + Duration::from_nanos(asked.multiplications() as u64 / 10)
}
