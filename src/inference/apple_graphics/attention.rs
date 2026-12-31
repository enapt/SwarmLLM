//! A prompt chunk's attention on an Apple chip's graphics: which calls go there, and whether what comes back is right.
//!
//! Prior art: llama.cpp's `kernel_flash_attn_ext` (`ggml-metal`) for the loop, MLX's steel attention for a tile's size.
//! Neither checks an answer. A softmax has no random-vector check as a product has (`super::Checked`), so some rows of
//! every answer are worked out again by the processor, other ones at every call, and every number is looked at
//! ([`Attention::checked_copy`]).

use super::{lock, Fault, Times, GRAPHICS, PROCESSOR};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

    /// Row `row` of head `head` by the processor, over the values the cache holds.
    fn by_the_processor(&self, head: usize, row: usize) -> Vec<f32> {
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
        out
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

/// Both sides' times and whether the chip may still be asked, for attention alone: the products beside it have their own.
#[derive(Default)]
pub(crate) struct Attention {
    off: AtomicBool,
    times: Mutex<HashMap<AKind, Times>>,
    /// Which rows the next answer is checked by.
    turn: AtomicUsize,
}

impl Attention {
    /// The answer to `asked` where the chip gives it, `None` where the processor should: `here` is then run and timed by
    /// the caller through [`Self::by_the_processor`].
    pub(crate) fn there<C: Attends>(&self, chip: &Mutex<C>, asked: &Asked<'_>) -> Option<Vec<f32>> {
        if self.off.load(Ordering::Relaxed) || !self.takes(chip, asked) {
            return None;
        }
        if !lock(&self.times)
            .entry(kind(asked))
            .or_default()
            .graphics_next()
        {
            return None;
        }
        let began = Instant::now();
        let answered = {
            let mut chip = lock(chip);
            chip.attend(asked, limit(asked))
                .and_then(|answer| self.checked_copy(asked, &answer))
        };
        match answered {
            Ok(out) => {
                self.note(asked, GRAPHICS, began.elapsed());
                Some(out)
            }
            Err(fault) => {
                if !self.off.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        %fault,
                        "This Mac's graphics did not answer a prompt's attention right — the processor does it from here on"
                    );
                }
                None
            }
        }
    }

    /// The processor answered `asked` in `took`.
    pub(crate) fn by_the_processor(&self, asked: &Asked<'_>, took: Duration) {
        if !self.off.load(Ordering::Relaxed) {
            self.note(asked, PROCESSOR, took);
        }
    }

    fn note(&self, asked: &Asked<'_>, side: usize, took: Duration) {
        // Only a kind the chip was offered is there to be noted.
        if let Some(t) = lock(&self.times).get_mut(&kind(asked)) {
            t.note(side, took, asked.pairs().max(1));
        }
    }

    fn takes<C: Attends>(&self, chip: &Mutex<C>, asked: &Asked<'_>) -> bool {
        asked.rows >= FEWEST_ROWS && lock(chip).attends(asked.d)
    }

    /// `answer` copied out of the chip's memory: every number of it finite, and one row in each threadgroup's
    /// [`FEWEST_ROWS`] the processor's own, another one at every call. A threadgroup left out, or one that read other
    /// keys, is wrong in all of its rows; a single wrong row is met within as many calls as a threadgroup has rows.
    fn checked_copy(&self, asked: &Asked<'_>, answer: &[&[f32]]) -> Result<Vec<f32>, Fault> {
        let Asked { heads, rows, d, .. } = *asked;
        if answer.len() != heads || answer.iter().any(|a| a.len() != rows * d) {
            return Err(Fault::Refused(format!("not {heads} heads of {rows} x {d}")));
        }
        let turn = self.turn.fetch_add(1, Ordering::Relaxed);
        let mut out = vec![0f32; heads * rows * d];
        let groups: Vec<(usize, usize, &mut [f32])> = out
            .chunks_mut(rows * d)
            .enumerate()
            .flat_map(|(head, out)| {
                out.chunks_mut(FEWEST_ROWS * d)
                    .enumerate()
                    .map(move |(group, out)| (head, group * FEWEST_ROWS, out))
            })
            .collect();
        let wrong = groups.into_par_iter().find_map_any(|(head, first, out)| {
            out.copy_from_slice(&answer[head][first * d..][..out.len()]);
            if let Some(at) = out.iter().position(|v| !v.is_finite()) {
                return Some(first + at / d);
            }
            let row = (turn + 5 * head + 11 * (first / FEWEST_ROWS)) % (out.len() / d);
            let here = asked.by_the_processor(head, first + row);
            (!near(&out[row * d..][..d], &here)).then_some(first + row)
        });
        match wrong {
            Some(row) => Err(Fault::Wrong { row, rows }),
            None => Ok(out),
        }
    }
}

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

/// Is `there` the row the processor made? Both read the same 8-bit keys and values, so what is left between them is the
/// order of the sums and the chip's half floats: the line is some ten times the most seen on GitHub's Macs.
fn near(there: &[f32], here: &[f32]) -> bool {
    const LINE: f64 = 1e-3;
    let (mut off, mut size) = (0f64, 0f64);
    for (a, b) in there.iter().zip(here) {
        off += (*a as f64 - *b as f64).powi(2);
        size += (*b as f64).powi(2);
    }
    // A row that saw no key is zeroes on both sides.
    off.is_finite() && off.sqrt() <= LINE * size.sqrt() + 1e-9
}

/// As `super::limit`: five seconds for somebody else's work, then a nanosecond a multiplication.
fn limit(asked: &Asked<'_>) -> Duration {
    let products = asked.pairs().saturating_mul(2 * asked.d);
    Duration::from_secs(5) + Duration::from_nanos(products as u64)
}
