//! Qwen4's sparse index: which earlier positions an attention layer reads once
//! a conversation is longer than its budget (FUTURE_WORK #788).
//!
//! Every position leaves a short key of its own (`indexer.k_proj`, 128 wide),
//! and every `block` positions (4) make one block, whose key is
//!
//! ```text
//! key(b)      = rope(rms_norm(mean of its positions' keys) × w_key, at its first position)
//! query(p, h) = rope(rms_norm(q_proj · x) × w_query, at p)        (4 heads)
//! score(p, b) = Σ_h max(0, query(p, h) · key(b))
//! ```
//!
//! A position reads the best `top_k ÷ block` of the blocks that are whole by
//! then (512), and the positions after the last whole block, its own among them.
//! While there are no more blocks than that it reads everything, so up to
//! `top_k` positions the layer is an ordinary one. The ordinary attention over
//! the positions chosen is unchanged: their keys were turned as they were
//! written.
//!
//! Prior art: llama.cpp master `src/models/qwen4exp.cpp` (`build_qsa_sel`),
//! taken as it is but for two things. It masks the rest of the cache away and
//! multiplies all of it; here a row's keys are gathered first, so a word's
//! attention stops growing with the conversation. And it writes a block's key
//! when the block is whole; here EVERY position leaves the key of the block that
//! would end there, so a position's own row never changes later: a rewind, a
//! saved prompt and a check taken back need no rule of their own.
//!
//! **The index lives in the layer's key cache, as key heads past the real ones**
//! ([`IndexShape::kept_heads`]): a position's own key, then its block's. On the
//! real file that is one head of 256 beside two. What appends, cuts, saves,
//! moves and prices the cache carries it unasked (as DeepSeek-2's cache does
//! keys and values of two widths). Whoever attends takes the real heads alone.

use candle_core::quantized::gguf_file::{Content, Value};
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Module;
use rayon::prelude::*;

use super::QMatMul;
use crate::inference::attn_rows::{self, Plane, CHUNK};
use crate::inference::decode_attn::{dot, kv_planes, q8_cache_of};
use crate::inference::residual_norm::RmsNorm;
use crate::inference::split::kv_cache::{KvStorage, LayerKv};
use crate::inference::split::kv_write::values_of;

/// Rows of a prompt a card reads at once: their keys are gathered together.
const ROWS_ON_A_CARD: usize = 32;

/// A layer's index as its file describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IndexShape {
    /// Query heads, each `width` wide; one key of that width a position.
    pub(crate) heads: usize,
    pub(crate) width: usize,
    /// Positions in a block, and the most blocks a position reads.
    pub(crate) block: usize,
    pub(crate) most_blocks: usize,
}

impl IndexShape {
    /// `None` for a layer without one, which reads everything; `Err` for one the
    /// file does not describe, or describes as no file met so far.
    pub(crate) fn read(ct: &Content, layer: usize) -> std::result::Result<Option<Self>, String> {
        if !ct
            .tensor_infos
            .contains_key(&format!("blk.{layer}.indexer.k_proj.weight"))
        {
            return Ok(None);
        }
        let arch = crate::inference::split::gguf_arch_str(ct);
        let value = |key: &str| ct.metadata.get(&format!("{arch}.attention.{key}"));
        let whole = |v: &Value| match *v {
            Value::I32(n) => usize::try_from(n).ok(),
            ref other => other.to_u32().ok().map(|n| n as usize),
        };
        let number = |key: &str| value(key).and_then(whole);
        let block = value("compress_ratios").and_then(|v| match v {
            Value::Array(per_layer) => per_layer.get(layer).and_then(whole),
            one => whole(one),
        });
        let described = (|| {
            let (heads, width) = (number("indexer.head_count")?, number("indexer.key_length")?);
            let (block, budget) = (block?, number("indexer.top_k")?);
            // The file's own numbers size the cache and every score.
            let sound = (1..=64).contains(&heads)
                && (1..=4096).contains(&width)
                && (2..=1024).contains(&block)
                && budget >= block;
            sound.then_some(Self {
                heads,
                width,
                block,
                most_blocks: budget / block,
            })
        })();
        described
            .map(Some)
            .ok_or_else(|| format!("blk.{layer}.indexer: a sparse index of another shape"))
    }

    /// Key heads of `head_dim` values the cache keeps for it past the layer's own.
    pub(crate) fn kept_heads(&self, head_dim: usize) -> usize {
        (2 * self.width).div_ceil(head_dim.max(1))
    }

    /// Does the row at `position` read everything before it?
    fn reads_everything(&self, position: usize) -> bool {
        (position + 1) / self.block <= self.most_blocks
    }

    /// The positions the row at `position` reads, ascending, `scores` those of
    /// the blocks whole by then (none are looked at while it reads everything).
    fn positions_read(&self, position: usize, scores: &[f32]) -> Vec<u32> {
        let whole = (position + 1) / self.block;
        let at = |position: usize| position as u32;
        if whole <= self.most_blocks {
            return (0..at(position + 1)).collect();
        }
        let mut blocks: Vec<u32> = (0..at(whole)).collect();
        // Best first; of two alike the older, so a row reads the same positions
        // whichever forward it is in.
        let best = |a: &u32, b: &u32| {
            scores[*b as usize]
                .total_cmp(&scores[*a as usize])
                .then(a.cmp(b))
        };
        blocks.select_nth_unstable_by(self.most_blocks - 1, best);
        blocks.truncate(self.most_blocks);
        blocks.sort_unstable();
        let block = at(self.block);
        blocks
            .iter()
            .flat_map(|b| b * block..(b + 1) * block)
            .chain(at(whole * self.block)..at(position + 1))
            .collect()
    }
}

/// One attention layer's index.
#[derive(Debug, Clone)]
pub(crate) struct KeyIndex {
    pub(crate) shape: IndexShape,
    pub(crate) q_proj: QMatMul,
    pub(crate) k_proj: QMatMul,
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
}

/// What a forward's rows ask the index and leave in it: queries `[b, seq, heads,
/// width]`, normed and not yet turned, and keys `[b, seq, width]` as projected.
pub(super) struct IndexRows {
    queries: Tensor,
    keys: Tensor,
}

impl IndexRows {
    /// One request's share of a stack ([`super::RequestInStack`]).
    pub(super) fn of_request(&self, rows: &std::ops::Range<usize>) -> Result<Self> {
        Ok(Self {
            queries: super::rows_of(&self.queries, rows)?,
            keys: super::rows_of(&self.keys, rows)?.contiguous()?,
        })
    }

    /// The queries as attention reads them, `[b, heads, seq, width]`.
    pub(super) fn queries_by_head(&self) -> Result<Tensor> {
        self.queries.transpose(1, 2)?.contiguous()
    }
}

/// The layer's RoPE table, which turns the index too.
pub(super) struct Turns<'a> {
    pub(super) cos: &'a Tensor,
    pub(super) sin: &'a Tensor,
    pub(super) rope_dim: usize,
}

/// A layer's real keys and values, and the shape its attention takes them in.
pub(super) struct Attended<'a> {
    pub(super) q: &'a Tensor,
    pub(super) k: &'a Tensor,
    pub(super) v: &'a Tensor,
    pub(super) n_head: usize,
    pub(super) n_kv_head: usize,
    pub(super) head_dim: usize,
}

impl KeyIndex {
    pub(crate) fn projections_mut(&mut self) -> [&mut QMatMul; 2] {
        [&mut self.q_proj, &mut self.k_proj]
    }

    /// `x` `[b, seq, hidden]`: what the attention reads too.
    pub(super) fn rows(&self, x: &Tensor) -> Result<IndexRows> {
        let (b, seq, _) = x.dims3()?;
        let IndexShape { heads, width, .. } = self.shape;
        let queries = self.q_proj.forward(x)?.reshape((b, seq, heads, width))?;
        Ok(IndexRows {
            queries: self.q_norm.forward(&queries)?,
            keys: self.k_proj.forward(x)?,
        })
    }

    /// `k` `[1, kv heads, seq, head_dim]` with the index's own heads after it, as
    /// the cache keeps them: at each position its key, then the key of the block
    /// that would end there. `held` is the layer's cache up to `at`, kept as
    /// `storage` says.
    pub(super) fn beside_the_keys(
        &self,
        k: &Tensor,
        rows: &IndexRows,
        held: Option<&LayerKv>,
        storage: KvStorage,
        at: usize,
        turns: &Turns<'_>,
    ) -> Result<Tensor> {
        let (_, kv_heads, seq, head_dim) = k.dims4()?;
        let IndexShape { width, block, .. } = self.shape;
        let (device, own) = (k.device(), &rows.keys);
        // The keys of the block's other positions, where the text began that far
        // back; a block that would begin before it is read by nobody.
        let before = (block - 1).min(at);
        let short = block - 1 - before;
        let mut parts = Vec::with_capacity(3);
        if short > 0 {
            parts.push(Tensor::zeros((1, short, width), own.dtype(), device)?);
        }
        if before > 0 {
            let held = held.filter(|c| c.current_seq_len() == at && c.held_from() == 0);
            let Some(kept) = held
                .map(|c| c.k_cache().current_data())
                .transpose()?
                .flatten()
            else {
                candle_core::bail!("the index of {at} positions is not in the cache")
            };
            let heads = self.shape.kept_heads(head_dim);
            let last = kept
                .narrow(1, kv_heads, heads)?
                .narrow(2, at - before, before)?;
            let last = values_of(&last.contiguous()?, own.dtype())?.to_device(device)?;
            let last = last.transpose(1, 2)?.contiguous()?;
            let last = last.reshape((1, before, heads * head_dim))?;
            parts.push(last.narrow(2, 0, width)?.contiguous()?);
        }
        // As the cache keeps them, like the ones before: a block's key is the same
        // however its positions were cut into forwards.
        parts.push(as_kept(own, storage)?);
        let all = Tensor::cat(&parts, 1)?;
        let mut sum = all.narrow(1, 0, seq)?.contiguous()?;
        for i in 1..block {
            sum = (sum + all.narrow(1, i, seq)?.contiguous()?)?;
        }
        let blocks = self.k_norm.forward(&(sum / block as f64)?)?;
        // Turned at the block's first position.
        let rows_of = |table: &Tensor| {
            if short == 0 {
                return table.narrow(0, at - before, seq);
            }
            let first = (at..at + seq).map(|p| p.saturating_sub(block - 1) as u32);
            table.index_select(&Tensor::new(first.collect::<Vec<_>>(), device)?, 0)
        };
        let blocks = super::rope_over_heads(
            &blocks.unsqueeze(1)?,
            &rows_of(turns.cos)?,
            &rows_of(turns.sin)?,
            turns.rope_dim,
            true,
        )?
        .squeeze(1)?;
        let heads = self.shape.kept_heads(head_dim);
        let mut kept = vec![own.clone(), blocks];
        let past = heads * head_dim - 2 * width;
        if past > 0 {
            kept.push(Tensor::zeros((1, seq, past), own.dtype(), device)?);
        }
        let kept = Tensor::cat(&kept, D::Minus1)?
            .reshape((1, seq, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        Tensor::cat(&[k, &kept], 1)?.contiguous()
    }

    /// Does a row of a forward that ends at `position` read less than everything?
    pub(super) fn chooses(&self, position: usize) -> bool {
        !self.shape.reads_everything(position)
    }

    /// The attention of rows `at..` over the positions the index gives each,
    /// `[1, seq, heads · head_dim]`: `queries` turned, `kept` the cache's heads
    /// past the real ones, up to the last row.
    pub(super) fn attend(
        &self,
        queries: &Tensor,
        kept: &Tensor,
        over: &Attended<'_>,
        at: usize,
    ) -> Result<Tensor> {
        if over.q.device().is_cpu() {
            self.attend_here(queries, kept, over, at)
        } else {
            self.attend_on_a_card(queries, kept, over, at)
        }
    }

    fn attend_here(
        &self,
        queries: &Tensor,
        kept: &Tensor,
        over: &Attended<'_>,
        at: usize,
    ) -> Result<Tensor> {
        let IndexShape {
            heads,
            width,
            block,
            ..
        } = self.shape;
        let (n_head, groups, d) = (over.n_head, over.n_kv_head, over.head_dim);
        let seq = over.q.dim(2)?;
        let whole = (at + seq) / block;
        let keys = self.block_keys_here(kept, whole, d)?;
        // Heads side by side at each position.
        let by_row = |t: &Tensor| {
            t.transpose(1, 2)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let (asked, q) = (by_row(queries)?, by_row(over.q)?);
        let read: Vec<Vec<u32>> = asked
            .par_chunks(heads * width)
            .enumerate()
            .map(|(row, asked)| {
                let position = at + row;
                if self.shape.reads_everything(position) {
                    return self.shape.positions_read(position, &[]);
                }
                let scores: Vec<f32> = keys[..(position + 1) / block * width]
                    .par_chunks_exact(width)
                    .with_min_len(512)
                    .map(|key| {
                        let of_head = |q: &[f32]| dot(q, key).max(0.0);
                        asked.chunks_exact(width).map(of_head).sum()
                    })
                    .collect();
                self.shape.positions_read(position, &scores)
            })
            .collect();

        let (k_storage, k_layout) = over.k.storage_and_layout();
        let (v_storage, v_layout) = over.v.storage_and_layout();
        let (Some(k), Some(v)) = (
            kv_planes(&k_storage, k_layout),
            kv_planes(&v_storage, v_layout),
        ) else {
            candle_core::bail!("a key cache whose positions are not side by side")
        };
        let positions = over.k.dim(2)?;
        let n_rep = n_head / groups;
        let scale = crate::inference::attn_softmax::scale_from_head_dim(d) as f32;
        let partial = attn_rows::partial_len(d);
        let mut out = vec![0f32; seq * n_head * d];
        out.par_chunks_mut(n_rep * d)
            .enumerate()
            .for_each(|(task, out)| {
                let (row, group) = (task / groups, task % groups);
                let q = &q[(row * n_head + group * n_rep) * d..][..n_rep * d];
                let planes = (
                    k.group(0, group, positions, d),
                    v.group(0, group, positions, d),
                );
                // The chunks and their order are an ordinary row's
                // (`attn_rows`), over the positions it reads alone.
                let parts: Vec<Vec<f32>> = read[row]
                    .par_chunks(CHUNK)
                    .map(|read| chunk_of(q, read, planes, n_rep, d, scale))
                    .collect();
                let mut acc = vec![0f32; partial];
                for (rep, out) in out.chunks_exact_mut(d).enumerate() {
                    attn_rows::empty_partial(&mut acc);
                    for part in &parts {
                        attn_rows::merge_into(&mut acc, &part[rep * partial..][..partial]);
                    }
                    attn_rows::finish_row(&acc, out);
                }
            });
        Tensor::from_vec(out, (1, seq, n_head * d), &Device::Cpu)
    }

    /// The keys of the first `whole` blocks as values, `width` each.
    fn block_keys_here(&self, kept: &Tensor, whole: usize, d: usize) -> Result<Vec<f32>> {
        let IndexShape { width, block, .. } = self.shape;
        let (_, heads, positions, _) = kept.dims4()?;
        let (storage, layout) = kept.storage_and_layout();
        let Some(planes) = kv_planes(&storage, layout) else {
            candle_core::bail!("an index whose positions are not side by side")
        };
        let mut keys = vec![0f32; whole * width];
        keys.par_chunks_mut(width)
            .enumerate()
            .with_min_len(64)
            .for_each_init(
                || vec![0f32; heads * d],
                |row, (b, key)| {
                    for (head, row) in row.chunks_exact_mut(d).enumerate() {
                        // Not a head that holds positions' own keys alone.
                        if (head + 1) * d > width {
                            let plane = planes.group(0, head, positions, d);
                            row_values(plane, b * block + block - 1, row);
                        }
                    }
                    key.copy_from_slice(&row[width..2 * width]);
                },
            );
        Ok(keys)
    }

    fn attend_on_a_card(
        &self,
        queries: &Tensor,
        kept: &Tensor,
        over: &Attended<'_>,
        at: usize,
    ) -> Result<Tensor> {
        let IndexShape {
            heads,
            width,
            block,
            ..
        } = self.shape;
        let (device, seq) = (over.q.device(), over.q.dim(2)?);
        let (n_head, d) = (over.n_head, over.head_dim);
        let whole = (at + seq) / block;
        // Every block's last position: one row in `block` of each head.
        let row = kept.dim(3)?;
        let mut keys = Vec::new();
        for head in (0..kept.dim(1)?).filter(|head| (head + 1) * d > width) {
            let head = kept.narrow(1, head, 1)?.narrow(2, 0, whole * block)?;
            let last = head
                .reshape((whole, block * row))?
                .narrow(1, (block - 1) * row, row)?;
            keys.push(values_of(&last.contiguous()?, DType::F32)?);
        }
        let keys = Tensor::cat(&keys, 1)?.narrow(1, width % d, width)?;
        let keys = keys.contiguous()?.t()?.contiguous()?;

        let mut out = Vec::with_capacity(seq.div_ceil(ROWS_ON_A_CARD));
        for first in (0..seq).step_by(ROWS_ON_A_CARD) {
            let rows = ROWS_ON_A_CARD.min(seq - first);
            let asked = queries.narrow(2, first, rows)?.contiguous()?;
            let scores = asked
                .reshape((heads * rows, width))?
                .matmul(&keys)?
                .relu()?
                .reshape((heads, rows, whole))?
                .sum(0)?
                .to_vec2::<f32>()?;
            let read: Vec<Vec<u32>> = scores
                .par_iter()
                .enumerate()
                .map(|(row, scores)| self.shape.positions_read(at + first + row, scores))
                .collect();
            // The positions any of them reads, and which of them each does.
            let mut any: Vec<u32> = read.concat();
            any.sort_unstable();
            any.dedup();
            let mask = (rows > 1)
                .then(|| {
                    let mut mask = vec![f32::NEG_INFINITY; rows * any.len()];
                    mask.par_chunks_mut(any.len())
                        .zip(&read)
                        .for_each(|(mask, read)| {
                            let mut column = 0;
                            for position in read {
                                while any[column] < *position {
                                    column += 1;
                                }
                                mask[column] = 0.0;
                            }
                        });
                    Tensor::from_vec(mask, (rows, any.len()), device)
                })
                .transpose()?;
            let ids = Tensor::new(any, device)?;
            let gathered = |cache: &Tensor| -> Result<Tensor> {
                // A cache's view is no row of positions to a gather; each head's is.
                let heads: Vec<Tensor> = (0..cache.dim(1)?)
                    .map(|head| cache.narrow(1, head, 1)?.index_select(&ids, 2))
                    .collect::<Result<_>>()?;
                Tensor::cat(&heads, 1)
            };
            let q = over.q.narrow(2, first, rows)?.contiguous()?;
            let y = super::standard_attention(
                &q,
                &gathered(over.k)?,
                &gathered(over.v)?,
                mask.as_ref(),
                d,
                n_head,
                over.n_kv_head,
                None,
                0,
                None,
            )?;
            out.push(
                y.transpose(1, 2)?
                    .contiguous()?
                    .reshape((1, rows, n_head * d))?,
            );
        }
        Tensor::cat(&out, 1)
    }
}

/// `keys` `[1, seq, width]` as a cache of `storage` answers them.
fn as_kept(keys: &Tensor, storage: KvStorage) -> Result<Tensor> {
    match storage {
        KvStorage::F32 | KvStorage::F32Mirrored => keys.contiguous(),
        KvStorage::F16 => keys.to_dtype(DType::F16)?.to_dtype(keys.dtype()),
        KvStorage::Q8 => match q8_cache_of(&keys.unsqueeze(1)?.contiguous()?)? {
            Some(rows) => values_of(&rows, keys.dtype())?.squeeze(1),
            None => candle_core::bail!("an index's key does not fit the 8-bit cache's blocks"),
        },
    }
}

/// The values of a plane's `row`.
fn row_values(plane: Plane<'_>, row: usize, out: &mut [f32]) {
    use half::slice::HalfFloatSliceExt;
    let d = out.len();
    match plane {
        Plane::F32(p) => out.copy_from_slice(&p[row * d..][..d]),
        Plane::F16(p) => p[row * d..][..d].convert_to_f32_slice(out),
        Plane::Q8(p) => {
            let bytes = attn_rows::q8_row_len(d);
            attn_rows::q8_row_values(&p[row * bytes..][..bytes], out);
        }
    }
}

/// `n_rep` query rows against the keys at `read`, at most a [`CHUNK`] of them,
/// side by side in this thread's scratch: `attn_rows`' chunk of a cache that
/// holds nothing else.
fn chunk_of(
    q: &[f32],
    read: &[u32],
    (k, v): (Plane<'_>, Plane<'_>),
    n_rep: usize,
    d: usize,
    scale: f32,
) -> Vec<f32> {
    #[derive(Default)]
    struct Scratch(Vec<f32>, Vec<half::f16>, Vec<u8>);
    thread_local! {
        /// The keys', the values'.
        static SCRATCH: std::cell::RefCell<[Scratch; 2]> = std::cell::RefCell::default();
    }
    fn gather<'a, T: Copy>(from: &[T], row: usize, read: &[u32], to: &'a mut Vec<T>) -> &'a [T] {
        to.clear();
        for position in read {
            to.extend_from_slice(&from[*position as usize * row..][..row]);
        }
        to
    }
    fn side_by_side<'a>(
        plane: Plane<'_>,
        d: usize,
        read: &[u32],
        Scratch(values, halves, bytes): &'a mut Scratch,
    ) -> Plane<'a> {
        match plane {
            Plane::F32(p) => Plane::F32(gather(p, d, read, values)),
            Plane::F16(p) => Plane::F16(gather(p, d, read, halves)),
            Plane::Q8(p) => Plane::Q8(gather(p, attn_rows::q8_row_len(d), read, bytes)),
        }
    }
    let mut part = vec![0f32; n_rep * attn_rows::partial_len(d)];
    let mut scores = vec![0f32; n_rep * CHUNK];
    let seen = vec![0..read.len(); n_rep];
    SCRATCH.with_borrow_mut(|[of_k, of_v]| {
        let (k, v) = (
            side_by_side(k, d, read, of_k),
            side_by_side(v, d, read, of_v),
        );
        let no_mask = |_| None;
        attn_rows::chunk_partials_of(
            q,
            &seen,
            k,
            v,
            d,
            0,
            0,
            &no_mask,
            scale,
            None,
            &mut scores,
            &mut part,
        );
    });
    part
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: IndexShape = IndexShape {
        heads: 2,
        width: 32,
        block: 4,
        most_blocks: 2,
    };

    #[test]
    fn a_row_reads_the_best_blocks_and_what_came_after_the_last() {
        // Two whole blocks, and all there is.
        assert_eq!(SHAPE.positions_read(10, &[]), (0..11).collect::<Vec<_>>());
        assert!(SHAPE.reads_everything(10) && !SHAPE.reads_everything(11));
        // Three: the first and the last, in the text's order, then the tail.
        let read = SHAPE.positions_read(13, &[2.0, 0.5, 3.0]);
        assert_eq!(read, [0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);
        // Its own block whole, and not among the best: a row may not read itself.
        assert_eq!(
            SHAPE.positions_read(11, &[2.0, 3.0, 0.0]),
            (0..8).collect::<Vec<_>>()
        );
        // Of blocks alike, the oldest.
        assert_eq!(
            SHAPE.positions_read(15, &[0.0, 1.0, 0.0, 0.0]),
            (0..8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_index_takes_the_key_heads_it_needs() {
        let real = IndexShape {
            heads: 4,
            width: 128,
            block: 4,
            most_blocks: 512,
        };
        assert_eq!(
            [256, 128, 64, 100].map(|d| real.kept_heads(d)),
            [1, 2, 4, 3]
        );
    }
}
