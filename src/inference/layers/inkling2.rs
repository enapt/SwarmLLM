//! Inkling 2's layers (`inkling2`, and `inkling2_loop`: Inkling-2-Mini),
//! written against llama.cpp's `src/models/inkling2.cpp` and
//! `inkling2-loop.cpp` and a numpy model of both checked against llama.cpp on
//! the same files (FUTURE_WORK #390).
//!
//! What no other family here does:
//!
//! - **Residual blocks.** Every `attn_res.block_size` layers a new residual
//!   stream begins and the old one is kept. What a layer reads is a mix of them
//!   all, weighted by how each one's row answers a learned query ([`mix`]).
//! - **No rotation.** A row's scores take a learned bias by how far back a
//!   word lies, asked with a query of the row's own (`attn_rel`), and a sink the
//!   row makes itself ([`Weights::attend`]).
//! - **Short convolutions** behind the keys, the values, the attention's output
//!   and the experts' ([`convolve`]): each run keeps its last few inputs beside
//!   its cache, in the state a recurrent layer keeps ([`SsmState`]), so a
//!   guess taken back and a saved prompt work as they do there.
//! - **The loop.** The middle layers run several times over the same input, each
//!   later pass reading MESSAGES from the one before ([`Control`]). One [`Run`]
//!   is one pass of one layer: a looped layer has a run a pass, sharing its
//!   weights, each with its own cache.
//!
//! On the processor the glue between the products runs over plain rows, on a
//! card as kernels of its own ([`card`]); `the_processors_rows_are_the_composed_ops`
//! and `the_cards_kernels_are_the_composed_ops` hold both to candle's ops.

use std::ops::Range;
use std::sync::Arc;

use candle_core::{CpuStorage, DType, Device, Result, Storage, Tensor, D};
use candle_nn::Module;
use rayon::prelude::*;

use super::{
    append_to_cache, kv_storage, FfnVariant, KvAttention, QMatMul, SsmRows, SsmSlot, SsmState,
};
use crate::inference::attn_rows;
use crate::inference::decode_attn::{axpy, dot, kv_planes};
use crate::inference::fast_math::{exp_inplace, tanh_inplace};
use crate::inference::residual_norm::RmsNorm;
use crate::inference::split::kv_cache::{window_kept, CacheLayout, LayerKv};

#[cfg(feature = "candle-cuda")]
pub(crate) mod card;

/// What the norm of a residual stream adds under its root, in [`mix`] and
/// [`Control`] (llama.cpp's `1e-6f` there, whatever the file's epsilon is).
const STREAM_EPS: f32 = 1e-6;

/// The figures every run of a model shares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Figures {
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Values in a row's question about distance, a head
    /// (`attention.relative_length`).
    pub(crate) relative: usize,
    /// Rows a convolution reads: its own and the ones before it
    /// (`shortconv.l_cache`).
    pub(crate) taps: usize,
    /// The longest a head's query or key may be, and its distance question.
    pub(crate) qk_clip: f32,
    pub(crate) relative_clip: f32,
    /// A layer that reads the whole conversation sharpens its scores by
    /// `1 + alpha · ln(position / floor)` past `floor` positions.
    pub(crate) log_floor: f32,
    pub(crate) log_alpha: f32,
    pub(crate) eps: f32,
}

/// Where a run stands in the model's pass, and so what it does besides its
/// layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    /// The layer of the file it runs.
    pub(crate) layer: usize,
    /// The residual stream ends here and a new one begins.
    pub(crate) starts_a_block: bool,
    /// The loop's first run: every later pass begins from what it reads.
    pub(crate) enters_the_loop: bool,
    /// The first run of a later pass.
    pub(crate) starts_a_pass: bool,
    /// A run of a later pass: it reads the pass before.
    pub(crate) reads_messages: bool,
    pub(crate) ends_the_model: bool,
}

/// The layers that run several times: `[start, end)`, `count` passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Loop {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) count: usize,
}

/// Every run of a model of `layers` layers, in the order they run.
pub(crate) fn schedule(layers: usize, block: usize, round: Option<Loop>) -> Vec<Place> {
    let place = |layer: usize| Place {
        layer,
        starts_a_block: layer.is_multiple_of(block.max(1)),
        enters_the_loop: false,
        starts_a_pass: false,
        reads_messages: false,
        ends_the_model: layer + 1 == layers,
    };
    let Some(Loop { start, end, count }) = round else {
        return (0..layers).map(place).collect();
    };
    let passes = (0..count).flat_map(|pass| {
        (start..end).map(move |layer| Place {
            enters_the_loop: pass == 0 && layer == start,
            starts_a_pass: pass > 0 && layer == start,
            reads_messages: pass > 0,
            ..place(layer)
        })
    });
    (0..start)
        .map(place)
        .chain(passes)
        .chain((end..layers).map(place))
        .collect()
}

/// What runs hand on beside the hidden state, within one forward.
#[derive(Default)]
pub(crate) struct Carried {
    /// The residual streams that ended, oldest first.
    blocks: Vec<Tensor>,
    /// What every pass of the loop begins from: the state, and the streams.
    entered: Option<(Tensor, usize)>,
    /// The pass before's own streams and its output, which the messages mix.
    bank: Option<(Vec<Tensor>, Tensor)>,
}

impl Carried {
    /// Everything handed on, on the device the next run works on: a model laid
    /// across a card and the processor crosses with all of it.
    fn follow(&mut self, device: &Device) -> Result<()> {
        let entered = self.entered.iter_mut().map(|(state, _)| state);
        let bank = (self.bank.iter_mut()).flat_map(|(own, last)| own.iter_mut().chain([last]));
        for held in self.blocks.iter_mut().chain(entered).chain(bank) {
            if !held.device().same_device(device) {
                *held = held.to_device(device)?;
            }
        }
        Ok(())
    }

    /// What the run at `place` reads, given what the one before it wrote.
    fn begin(&mut self, place: &Place, now: &Tensor) -> Result<Tensor> {
        if place.enters_the_loop {
            self.entered = Some((now.clone(), self.blocks.len()));
        }
        if !place.starts_a_pass {
            return Ok(now.clone());
        }
        let Some((entered, held)) = &self.entered else {
            candle_core::bail!("a later pass of a loop nothing entered");
        };
        // The pass's first stream is what it began from, alike in every pass.
        let own = self.blocks.split_off((held + 1).min(self.blocks.len()));
        self.blocks.truncate(*held);
        self.bank = Some((own, now.clone()));
        Ok(entered.clone())
    }
}

/// A weight of one value a channel and lag, by lag: lag 0 is the row itself.
#[derive(Debug, Clone)]
pub(crate) struct Taps {
    host: Vec<f32>,
    /// `[taps, channels]`.
    device: Tensor,
}

impl Taps {
    /// From the file's `[channels, taps]`, whose LAST tap reads the row itself.
    pub(crate) fn new(weight: &Tensor) -> Result<Self> {
        let (channels, taps) = weight.dims2()?;
        let file = weight.flatten_all()?.to_vec1::<f32>()?;
        let host: Vec<f32> = (0..taps)
            .flat_map(|lag| (0..channels).map(move |c| (c, taps - 1 - lag)))
            .map(|(c, tap)| file[c * taps + tap])
            .collect();
        Ok(Self {
            device: Tensor::from_vec(host.clone(), (taps, channels), weight.device())?,
            host,
        })
    }
}

/// What a row's score gains by how far back a key lies: one row a distance.
#[derive(Debug, Clone)]
pub(crate) struct Distances {
    /// The FARTHEST first, so that the keys of a window, oldest first, meet
    /// their rows in order.
    host: Vec<f32>,
    /// `[reach + 1, relative]`, nearest first, the last row zero: every key
    /// farther back reads it.
    device: Tensor,
    reach: usize,
}

impl Distances {
    /// From the file's `[reach, relative]`, nearest first.
    pub(crate) fn new(weight: &Tensor) -> Result<Self> {
        let (reach, relative) = weight.dims2()?;
        let file = weight.flatten_all()?.to_vec1::<f32>()?;
        let host = file.chunks_exact(relative).rev().flatten().copied();
        let none = Tensor::zeros((1, relative), DType::F32, weight.device())?;
        Ok(Self {
            host: host.collect(),
            device: Tensor::cat(&[weight, &none], 0)?,
            reach,
        })
    }
}

/// How a later pass folds a message of the one before into what a layer reads:
/// part of the state is forgotten and part of the message taken, by a gate that
/// reads both.
#[derive(Debug, Clone)]
pub(crate) struct Control {
    pub(crate) down: QMatMul,
    pub(crate) forget: QMatMul,
    pub(crate) gain: QMatMul,
}

impl Control {
    fn fold_in(&self, now: &Tensor, message: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "candle-cuda")]
        if card::takes(now) {
            let read = self.down.forward(&card::pair(now, message)?)?;
            let (forget, gain) = (self.forget.forward(&read)?, self.gain.forward(&read)?);
            return card::fold(now, message, &forget, &gain);
        }
        let width = now.dim(D::Minus1)?;
        let both = [
            unit_rms(now, width, STREAM_EPS)?,
            unit_rms(message, width, STREAM_EPS)?,
        ];
        let read = self.down.forward(&Tensor::cat(&both, D::Minus1)?)?;
        let (forget, gain) = (self.forget.forward(&read)?, self.gain.forward(&read)?);
        if !on_the_processor(now) {
            let kept = (now - (forget.tanh()? * now)?)?;
            return kept + (gain.tanh()? * message)?;
        }
        let (now_rows, message) = (Host::of(now)?, Host::of(message)?);
        let (forget, gain) = (Host::of(&forget)?, Host::of(&gain)?);
        let mut out = vec![0f32; now_rows.len()];
        each_row(&mut out, width, 8 * width, |row, out| {
            let at = row * width..(row + 1) * width;
            let mut f = forget[at.clone()].to_vec();
            let mut g = gain[at.clone()].to_vec();
            tanh_inplace(&mut f);
            tanh_inplace(&mut g);
            let (x, m) = (&now_rows[at.clone()], &message[at]);
            for (i, out) in out.iter_mut().enumerate() {
                *out = x[i] - f[i] * x[i] + g[i] * m[i];
            }
        });
        Tensor::from_vec(out, now.shape(), &Device::Cpu)
    }
}

/// A looped layer's own weights for the messages it reads.
#[derive(Debug, Clone)]
pub(crate) struct Messages {
    /// `[4, width]`: for the queries, the keys, the values and the experts.
    pub(crate) asks: Tensor,
    pub(crate) controls: [Control; 4],
}

/// The norms before the three projections: one for all, or one each.
#[derive(Debug, Clone)]
pub(crate) enum InputNorms {
    Shared(RmsNorm),
    Each([RmsNorm; 3]),
}

/// One layer's weights, but for its experts.
#[derive(Debug, Clone)]
pub(crate) struct Weights {
    pub(crate) figures: Figures,
    /// The layer reads only this many positions, its own included; `None`
    /// reads the whole conversation.
    pub(crate) window: Option<usize>,
    /// The questions the attention's inputs mix the streams by, `[1 or 3,
    /// width]`: one for Q, K and V, or one each. `None` in the first layer.
    pub(crate) attn_asks: Option<Tensor>,
    pub(crate) attn_norms: InputNorms,
    pub(crate) q: QMatMul,
    pub(crate) k: QMatMul,
    pub(crate) v: QMatMul,
    pub(crate) gate: QMatMul,
    pub(crate) output: QMatMul,
    /// Each row's question about distance, and its sink a head.
    pub(crate) relative: QMatMul,
    pub(crate) sinks: QMatMul,
    /// `[heads · head_dim]` and `[heads · relative]`: what a query is
    /// multiplied by before its length is clipped.
    pub(crate) q_clip: Tensor,
    pub(crate) relative_clip: Tensor,
    pub(crate) distances: Distances,
    pub(crate) k_conv: Taps,
    pub(crate) v_conv: Taps,
    /// A layer that reads everything makes part of these two by the row.
    pub(crate) k_conv_by_row: Option<QMatMul>,
    pub(crate) v_conv_by_row: Option<QMatMul>,
    pub(crate) output_conv: Taps,
    pub(crate) ffn_asks: Tensor,
    pub(crate) ffn_norm: RmsNorm,
    pub(crate) ffn_conv: Taps,
    pub(crate) messages: Option<Box<Messages>>,
}

/// One pass of one layer.
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub(crate) place: Place,
    /// Shared by every pass of a looped layer.
    pub(crate) weights: Arc<Weights>,
    pub(crate) ffn: FfnVariant,
    /// The model's last question, asked of the streams behind the last run.
    pub(crate) output_asks: Option<Tensor>,
}

/// What a run needs of the forward it is in.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    pub(crate) index_pos: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) kv_reserve: usize,
}

impl Run {
    /// See [`Weights::cache_layout_on`].
    pub(crate) fn cache_layout_on(&self, device: &Device) -> CacheLayout {
        self.weights.cache_layout_on(device)
    }

    /// Rows this run's convolutions keep, side by side.
    fn kept_channels(&self, width: usize) -> usize {
        let f = &self.weights.figures;
        2 * f.n_kv_head * f.head_dim + 2 * width
    }

    pub(crate) fn forward(
        &self,
        now: &Tensor,
        carried: &mut Carried,
        cache: &mut Option<LayerKv>,
        state: &mut Option<SsmState>,
        step: Step,
    ) -> Result<Tensor> {
        let w = &*self.weights;
        let (batch, rows, width) = now.dims3()?;
        if batch != 1 {
            candle_core::bail!("{batch} conversations in one pass of an Inkling layer");
        }
        if super::flow_walk_now().is_some() || super::tree_scope_now().is_some() {
            candle_core::bail!("a tree of guesses through an Inkling layer");
        }
        let mut past = Past::begin(
            state,
            step.index_pos,
            rows,
            (self.kept_channels(width), w.figures.taps),
            now.device(),
        )?;
        carried.follow(now.device())?;
        let now = carried.begin(&self.place, now)?.contiguous()?;
        let messages = match (&w.messages, &carried.bank) {
            _ if !self.place.reads_messages => None,
            (Some(own), Some((bank, last))) => Some((own, mix(bank, last, &own.asks)?)),
            _ => candle_core::bail!("a later pass of a layer with no messages to read"),
        };
        let fold_in = |x: Tensor, which: usize| match &messages {
            None => Ok(x),
            Some((own, said)) => own.controls[which].fold_in(&x, &said[which]),
        };

        // What the attention reads.
        let mixed = match &w.attn_asks {
            None => vec![now.clone()],
            Some(asks) => mix(&carried.blocks, &now, asks)?,
        };
        let read = |which: usize| -> Result<Tensor> {
            let x = fold_in(mixed[which.min(mixed.len() - 1)].clone(), which)?;
            match &w.attn_norms {
                InputNorms::Shared(norm) => norm.forward(&x),
                InputNorms::Each(norms) => norms[which].forward(&x),
            }
        };
        let q_in = read(0)?;
        let one_input = messages.is_none() && matches!(w.attn_norms, InputNorms::Shared(_));
        let (k_in, v_in) = if one_input {
            (q_in.clone(), q_in.clone())
        } else {
            (read(1)?, read(2)?)
        };
        let out = w.attention([&q_in, &k_in, &v_in], &mut past, cache, step)?;

        let now = if self.place.starts_a_block {
            carried.blocks.push(now);
            out
        } else {
            (now + out)?
        };

        // The experts.
        let x = mix(&carried.blocks, &now, &w.ffn_asks)?.swap_remove(0);
        let x = w.ffn_norm.forward(&fold_in(x, 3)?)?;
        let y = self.ffn.forward(&x, &x, None)?;
        let y = past.convolve(&y, &w.ffn_conv, None)?;
        past.end(rows)?;
        let now = (now + y)?;
        match &self.output_asks {
            Some(asks) if self.place.ends_the_model => {
                Ok(mix(&carried.blocks, &now, asks)?.swap_remove(0))
            }
            _ => Ok(now),
        }
    }
}

impl Weights {
    /// How this layer's cache is kept on `device` (`LayerWeights::cache_layout_on`).
    fn cache_layout_on(&self, device: &Device) -> CacheLayout {
        let f = &self.figures;
        let storage = kv_storage(
            !device.is_cpu(),
            KvAttention::Standard,
            f.n_head,
            f.n_kv_head,
            f.head_dim,
        );
        CacheLayout {
            storage,
            window: window_kept(self.window, storage),
        }
    }

    fn attention(
        &self,
        [q_in, k_in, v_in]: [&Tensor; 3],
        past: &mut Past<'_>,
        cache: &mut Option<LayerKv>,
        step: Step,
    ) -> Result<Tensor> {
        use crate::inference::prof::{timed, Stage};
        let f = &self.figures;
        let (_, rows, _) = q_in.dims3()?;
        let (q, gate, relative, sinks, k, v) = timed!(Stage::QkvProj, {
            let mut of_q =
                QMatMul::forward_shared(q_in, &[&self.q, &self.gate, &self.relative])?.into_iter();
            let mut next = || {
                of_q.next()
                    .ok_or_else(|| candle_core::Error::Msg("a product is missing".into()))
            };
            let by_row = |own: &Option<QMatMul>, x: &Tensor| {
                own.as_ref().map(|own| own.forward(x)).transpose()
            };
            let k = past.convolve(
                &self.k.forward(k_in)?,
                &self.k_conv,
                by_row(&self.k_conv_by_row, k_in)?.as_ref(),
            )?;
            let v = past.convolve(
                &self.v.forward(v_in)?,
                &self.v_conv,
                by_row(&self.v_conv_by_row, v_in)?.as_ref(),
            )?;
            (next()?, next()?, next()?, self.sinks.forward(q_in)?, k, v)
        });
        let (q, relative, k, v) = timed!(Stage::AttnShape, {
            // Past `log_floor` positions a layer that reads them all sharpens
            // its scores and its distances alike.
            let sharper: Vec<f32> = (0..rows)
                .map(|row| (step.index_pos + row + 1) as f32 / f.log_floor)
                .map(|past_floor| 1.0 + f.log_alpha * past_floor.max(1.0).ln())
                .collect();
            let sharper = (self.window.is_none()).then_some(&sharper[..]);
            #[cfg(feature = "candle-cuda")]
            let sized = if card::takes(&q) {
                Some(self.sized_on_the_card([&q, &relative, &k, &v], step.index_pos)?)
            } else {
                None
            };
            #[cfg(not(feature = "candle-cuda"))]
            let sized: Option<(Tensor, Tensor, Tensor, Tensor)> = None;
            let heads_first = |x: Tensor| {
                x.reshape((1, rows, f.n_kv_head, f.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            match sized {
                Some(sized) => sized,
                None => (
                    clip(&q, f.head_dim, f.qk_clip, Some(&self.q_clip), sharper)?,
                    clip(
                        &relative,
                        f.relative,
                        f.relative_clip,
                        Some(&self.relative_clip),
                        sharper,
                    )?,
                    heads_first(clip(&k, f.head_dim, f.qk_clip, None, None)?)?,
                    heads_first(unit_rms(&v, f.head_dim, f.eps)?)?,
                ),
            }
        });
        let storage = self.cache_layout_on(k.device()).storage;
        let (k, v) = timed!(
            Stage::KvCache,
            append_to_cache(
                cache,
                &k,
                &v,
                step.index_pos,
                storage,
                step.max_seq_len,
                step.kv_reserve,
                self.window,
            )?
        );
        let y = timed!(
            Stage::AttnCore,
            self.attend(&q, (&k, &v), &relative, &sinks, &gate, step.index_pos)?
        );
        timed!(Stage::AttnOut, {
            let y = self.output.forward(&y)?;
            past.convolve(&y, &self.output_conv, None)
        })
    }

    /// The queries, the distance questions, the keys and the values brought to
    /// size on a card, a launch each: as [`Self::attention`] composes them.
    #[cfg(feature = "candle-cuda")]
    fn sized_on_the_card(
        &self,
        [q, relative, k, v]: [&Tensor; 4],
        index_pos: usize,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        use card::{heads, Size};
        let f = &self.figures;
        let sharper = (self.window.is_none() && f.log_alpha != 0.0).then_some((
            index_pos,
            f.log_floor,
            f.log_alpha,
        ));
        let clipped = |most, weight| Size::Clipped(most, Some(weight), sharper);
        Ok((
            heads(q, f.head_dim, clipped(f.qk_clip, &self.q_clip), false)?,
            heads(
                relative,
                f.relative,
                clipped(f.relative_clip, &self.relative_clip),
                false,
            )?,
            heads(k, f.head_dim, Size::Clipped(f.qk_clip, None, None), true)?,
            heads(v, f.head_dim, Size::Unit(f.eps), true)?,
        ))
    }

    /// Each row's attention over the keys held, gated: `q` and `gate` `[1,
    /// rows, heads · head_dim]`, `k` and `v` `[1, kv heads, held, head_dim]` as
    /// the cache keeps them, ending at the last row's position.
    fn attend(
        &self,
        q: &Tensor,
        (k, v): (&Tensor, &Tensor),
        relative: &Tensor,
        sinks: &Tensor,
        gate: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        let held = k.dim(2)?;
        let Some(held_from) = (index_pos + q.dim(1)?).checked_sub(held) else {
            candle_core::bail!("{held} keys held at position {index_pos}");
        };
        let needed = self.window.map_or(0, |w| (index_pos + 1).saturating_sub(w));
        if held_from > needed {
            candle_core::bail!(
                "this layer reads from position {needed}, before the {held_from} its cache \
                 still holds"
            );
        }
        #[cfg(feature = "candle-cuda")]
        if card::takes(q) {
            let asked = card::Asked {
                q,
                relative,
                sinks,
                gate,
                distances: &self.distances.device,
                window: self.window,
                index_pos,
            };
            if let Some(y) = card::attend(&asked, (k, v), self.figures.n_head)? {
                return Ok(y);
            }
        }
        let y = if on_the_processor(q) {
            self.attend_by_rows(q, (k, v), relative, sinks, index_pos, held_from)?
        } else {
            self.attend_composed(q, (k, v), relative, sinks, index_pos, held_from)?
        };
        gated(&y, gate)
    }

    /// [`Self::attend`] on the processor: the one arithmetic every attention
    /// there runs (`attn_rows`), its additive row the distances' and its sink
    /// the row's own.
    fn attend_by_rows(
        &self,
        q: &Tensor,
        (k, v): (&Tensor, &Tensor),
        relative: &Tensor,
        sinks: &Tensor,
        index_pos: usize,
        held_from: usize,
    ) -> Result<Tensor> {
        /// Positions a task answers for, each once a query head of its group.
        const POSITIONS: usize = 16;
        let f = &self.figures;
        let (d, r) = (f.head_dim, f.relative);
        let (_, rows, _) = q.dims3()?;
        let held = k.dim(2)?;
        let repeats = f.n_head / f.n_kv_head;
        let scale = 1.0 / (d as f32).sqrt();
        let (q, relative, sinks) = (Host::of(q)?, Host::of(relative)?, Host::of(sinks)?);
        let (k_storage, k_layout) = k.storage_and_layout();
        let (v_storage, v_layout) = v.storage_and_layout();
        let (Some(k), Some(v)) = (
            kv_planes(&k_storage, k_layout),
            kv_planes(&v_storage, v_layout),
        ) else {
            candle_core::bail!("a cache this layer's attention cannot read");
        };

        struct Task {
            group: usize,
            /// The positions it answers for, as rows of this step.
            rows: Range<usize>,
            chunks: Range<usize>,
        }
        // The keys row `row` reads, as indices into the cache.
        let seen = |row: usize| {
            let position = index_pos + row;
            let from = self.window.map_or(0, |w| (position + 1).saturating_sub(w));
            from.max(held_from) - held_from..position + 1 - held_from
        };
        let tasks: Vec<Task> = (0..f.n_kv_head)
            .flat_map(|group| {
                (0..rows)
                    .step_by(POSITIONS)
                    .map(move |from| (group, from..(from + POSITIONS).min(rows)))
            })
            .map(|(group, rows)| {
                let (first, last) = (seen(rows.start), seen(rows.end - 1));
                Task {
                    group,
                    chunks: attn_rows::chunks_spanned(
                        held_from + first.start,
                        last.end - first.start,
                    ),
                    rows,
                }
            })
            .collect();
        let partial = attn_rows::partial_len(d);

        // One task's rows over one chunk of keys: `[repeats · positions]`.
        let over_a_chunk = |task: &Task, chunk: usize, part: &mut [f32]| {
            let here = attn_rows::chunk_keys(held_from, held, chunk);
            let count = here.len();
            let n = repeats * task.rows.len();
            let mut queries = Vec::with_capacity(n * d);
            let mut reads = Vec::with_capacity(n);
            let mut added = vec![0f32; n * count];
            let mut scores = vec![0f32; n * attn_rows::CHUNK];
            for repeat in 0..repeats {
                let head = task.group * repeats + repeat;
                for row in task.rows.clone() {
                    let at = (row * f.n_head + head) * d;
                    queries.extend_from_slice(&q[at..at + d]);
                    let keys = seen(row);
                    let (from, to) = (keys.start.max(here.start), keys.end.min(here.end));
                    // A task's later rows reach into chunks its first ones end
                    // before.
                    if from >= to {
                        reads.push(0..0);
                        continue;
                    }
                    let keys = from - here.start..to - here.start;
                    let ask = &relative[(row * f.n_head + head) * r..][..r];
                    let added = &mut added[reads.len() * count..][..count];
                    self.distances.score(
                        ask,
                        index_pos + row - (held_from + here.start),
                        keys.clone(),
                        added,
                    );
                    reads.push(keys);
                }
            }
            attn_rows::chunk_partials_of(
                &queries,
                &reads,
                k.group(0, task.group, held, d).rows(here.clone(), d),
                v.group(0, task.group, held, d).rows(here.clone(), d),
                d,
                held_from + here.start,
                chunk,
                &|row| Some(&added[row * count..(row + 1) * count]),
                scale,
                None,
                &mut scores,
                part,
            );
        };
        let finish = |task: &Task, sums: &mut [f32]| -> Vec<f32> {
            let mut out = vec![0f32; repeats * task.rows.len() * d];
            let each = (0..repeats).flat_map(|repeat| task.rows.clone().map(move |r| (repeat, r)));
            for (((repeat, row), sum), out) in each
                .zip(sums.chunks_exact_mut(partial))
                .zip(out.chunks_exact_mut(d))
            {
                let head = task.group * repeats + repeat;
                attn_rows::fold_sink(sum, sinks[row * f.n_head + head]);
                attn_rows::finish_row(sum, out);
            }
            out
        };
        let empty = |task: &Task| {
            let mut sums = vec![0f32; repeats * task.rows.len() * partial];
            sums.chunks_exact_mut(partial)
                .for_each(attn_rows::empty_partial);
            sums
        };
        let merge = |sums: &mut [f32], part: &[f32]| {
            for (sum, part) in sums
                .chunks_exact_mut(partial)
                .zip(part.chunks_exact(partial))
            {
                attn_rows::merge_into(sum, part);
            }
        };
        // Few tasks over many keys — a word being written — are cut by their
        // chunks too, folded in the order one thread would have.
        let answers: Vec<Vec<f32>> = if tasks.len() < 2 * rayon::current_num_threads() {
            let pieces: Vec<(usize, usize)> = tasks
                .iter()
                .enumerate()
                .flat_map(|(at, task)| task.chunks.clone().map(move |chunk| (at, chunk)))
                .collect();
            let parts: Vec<Vec<f32>> = pieces
                .par_iter()
                .map(|&(at, chunk)| {
                    let mut part = empty(&tasks[at]);
                    over_a_chunk(&tasks[at], chunk, &mut part);
                    part
                })
                .collect();
            let mut sums: Vec<Vec<f32>> = tasks.iter().map(empty).collect();
            for ((at, _), part) in pieces.iter().zip(&parts) {
                merge(&mut sums[*at], part);
            }
            tasks
                .iter()
                .zip(&mut sums)
                .map(|(task, sums)| finish(task, sums))
                .collect()
        } else {
            tasks
                .par_iter()
                .map(|task| {
                    let (mut sums, mut part) = (empty(task), empty(task));
                    for chunk in task.chunks.clone() {
                        over_a_chunk(task, chunk, &mut part);
                        merge(&mut sums, &part);
                    }
                    finish(task, &mut sums)
                })
                .collect()
        };
        let mut out = vec![0f32; rows * f.n_head * d];
        for (task, answer) in tasks.iter().zip(&answers) {
            let each = (0..repeats).flat_map(|repeat| task.rows.clone().map(move |r| (repeat, r)));
            for ((repeat, row), answer) in each.zip(answer.chunks_exact(d)) {
                let at = (row * f.n_head + task.group * repeats + repeat) * d;
                out[at..at + d].copy_from_slice(answer);
            }
        }
        Tensor::from_vec(out, (1, rows, f.n_head * d), &Device::Cpu)
    }

    /// [`Self::attend`] as candle's ops: a card's, and what the processor's
    /// rows are tested against.
    fn attend_composed(
        &self,
        q: &Tensor,
        (k, v): (&Tensor, &Tensor),
        relative: &Tensor,
        sinks: &Tensor,
        index_pos: usize,
        held_from: usize,
    ) -> Result<Tensor> {
        let f = &self.figures;
        let device = q.device();
        let (_, rows, _) = q.dims3()?;
        let held = k.dim(2)?;
        let repeats = f.n_head / f.n_kv_head;
        let heads_first = |x: &Tensor, width: usize| {
            x.reshape((rows, f.n_head, width))?
                .transpose(0, 1)?
                .contiguous()
        };
        let widened = |x: &Tensor| -> Result<Tensor> {
            let x = crate::inference::split::kv_write::values_of(x, DType::F32)?;
            candle_transformers::utils::repeat_kv(x.contiguous()?, repeats)?.squeeze(0)
        };
        let (k, v) = (widened(k)?, widened(v)?);
        let scale = 1.0 / (f.head_dim as f64).sqrt();
        let scores = (heads_first(q, f.head_dim)?.matmul(&k.t()?.contiguous()?)? * scale)?;
        // By distance: the table's last row, zero, for a key farther back than
        // it reaches (or one no row reads).
        let reach = self.distances.reach;
        let (mut far, mut hidden) = (Vec::new(), Vec::new());
        for row in 0..rows {
            for key in 0..held {
                let back = (index_pos + row).checked_sub(held_from + key);
                let read = back.filter(|&back| self.window.is_none_or(|w| back < w));
                far.push(back.map_or(reach, |back| back.min(reach)) as u32);
                hidden.push(if read.is_some() {
                    0f32
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let far = Tensor::from_vec(far, (1, rows, held), device)?
            .broadcast_as((f.n_head, rows, held))?
            .contiguous()?;
        let hidden = Tensor::from_vec(hidden, (1, rows, held), device)?;
        let by_distance = heads_first(relative, f.relative)?
            .broadcast_matmul(&self.distances.device.t()?.contiguous()?)?
            .gather(&far, 2)?;
        let scores = (scores + by_distance)?.broadcast_add(&hidden)?;
        let with_sinks = Tensor::cat(&[&scores, &heads_first(sinks, 1)?], 2)?;
        let share = candle_nn::ops::softmax_last_dim(&with_sinks)?.narrow(2, 0, held)?;
        share
            .contiguous()?
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((1, rows, f.n_head * f.head_dim))
    }
}

impl Distances {
    /// Adds to `out` what `ask` answers for each of `keys`: key 0 lies `back`
    /// positions behind the row. A key farther back than the table reaches
    /// gains nothing.
    fn score(&self, ask: &[f32], back: usize, keys: Range<usize>, out: &mut [f32]) {
        let relative = ask.len();
        // The first key the table reaches: `back - key < reach`.
        let from = keys.start.max((back + 1).saturating_sub(self.reach));
        if from >= keys.end {
            return;
        }
        let first = self.reach + from - 1 - back;
        let table = &self.host[first * relative..][..(keys.end - from) * relative];
        for (out, row) in out[from..keys.end]
            .iter_mut()
            .zip(table.chunks_exact(relative))
        {
            *out = dot(ask, row);
        }
    }
}

/// A run's convolutions' windows: read from the conversation's state as the run
/// begins, written back as it ends.
struct Past<'a> {
    state: &'a mut Option<SsmState>,
    /// `[1, channels, taps − 1]`, the oldest first.
    window: Tensor,
    /// What each convolution so far read.
    inputs: Vec<Tensor>,
    /// The next convolution's first channel.
    channel: usize,
    index_pos: usize,
    /// Where a card's kernel leaves the next window and these inputs itself.
    #[cfg(feature = "candle-cuda")]
    left: Option<card::Left>,
}

impl<'a> Past<'a> {
    /// The state must describe the position the step starts at, as a recurrent
    /// layer's must (`qwen35`): a step from 0 starts over.
    fn begin(
        state: &'a mut Option<SsmState>,
        index_pos: usize,
        rows: usize,
        (channels, taps): (usize, usize),
        device: &Device,
    ) -> Result<Self> {
        if let Some(held) = state.as_mut() {
            held.follow(device)?;
        }
        match state.as_ref().map(|s| (s.positions(), s.is_branched())) {
            Some((at, false)) if at == index_pos => {}
            _ if index_pos == 0 => {
                let slot = candle_core::long_lived::allocating_long_lived(|| {
                    Ok::<_, candle_core::Error>(SsmSlot {
                        conv_state: Tensor::zeros((1, channels, taps - 1), DType::F32, device)?,
                        recurrent_state: Tensor::zeros(1, DType::F32, device)?,
                    })
                })?;
                *state = Some(SsmState::new(slot, 0));
            }
            at => candle_core::bail!(
                "an Inkling layer's state describes {:?} positions, the step starts at {index_pos}",
                at.map(|(at, _)| at)
            ),
        }
        let held = state.as_ref().expect("set above");
        let window = held.current().conv_state.contiguous()?;
        #[cfg(feature = "candle-cuda")]
        let left = card::takes(&window)
            .then(|| card::Left::after(&window, rows, Self::keeps(rows)))
            .transpose()?;
        #[cfg(not(feature = "candle-cuda"))]
        let _ = rows;
        Ok(Self {
            #[cfg(feature = "candle-cuda")]
            left,
            window,
            state,
            inputs: Vec::with_capacity(4),
            channel: 0,
            index_pos,
        })
    }

    /// Does a step of `rows` keep its inputs for a rewind into it
    /// (`SsmState::keep_rows`, which one row has no use for)?
    fn keeps(rows: usize) -> bool {
        (2..=SsmState::MOST_ROWS_KEPT).contains(&rows)
    }

    /// `x` through the next convolution, over its own part of the window.
    fn convolve(&mut self, x: &Tensor, taps: &Taps, by_row: Option<&Tensor>) -> Result<Tensor> {
        let channels = x.dim(D::Minus1)?;
        #[cfg(feature = "candle-cuda")]
        if let Some(left) = &self.left {
            let first = self.channel;
            self.channel += channels;
            return card::convolve(&x.contiguous()?, (&self.window, first), taps, by_row, left);
        }
        let window = self
            .window
            .narrow(1, self.channel, channels)?
            .contiguous()?;
        self.channel += channels;
        self.inputs.push(x.clone());
        convolve(x, &window, taps, by_row)
    }

    fn end(self, rows: usize) -> Result<()> {
        let (_, channels, kept) = self.window.dims3()?;
        if channels != self.channel {
            candle_core::bail!("{} of {channels} channels read", self.channel);
        }
        #[cfg(feature = "candle-cuda")]
        let left = self.left.map(|left| (left.window, left.inputs));
        #[cfg(not(feature = "candle-cuda"))]
        let left: Option<(Tensor, Option<Tensor>)> = None;
        let (conv_state, mixed) = match left {
            Some(left) => left,
            None => {
                // A step a rewind may go back into keeps every row, a prompt's
                // last ones suffice.
                let whole = rows <= SsmState::MOST_ROWS_KEPT;
                let from = if whole { 0 } else { rows.saturating_sub(kept) };
                let last: Vec<Tensor> = self
                    .inputs
                    .iter()
                    .map(|x| x.narrow(1, from, rows - from))
                    .collect::<Result<_>>()?;
                let mixed = Tensor::cat(&last, 2)?.contiguous()?; // [1, rows, channels]
                let held = mixed.dim(1)?;
                let next = Tensor::cat(&[&self.window, &mixed.transpose(1, 2)?.contiguous()?], 2)?
                    .narrow(2, held, kept)?
                    .contiguous()?;
                (next, Self::keeps(rows).then_some(mixed))
            }
        };
        let state = self.state.as_mut().expect("made as the run began");
        let recurrent_state = state.current().recurrent_state.clone();
        // Never into the buffers the step before read: nothing here is
        // recorded, so no address has to stay.
        state.take_spare();
        if let Some(mixed) = mixed {
            let none = mixed.narrow(2, 0, 1)?.contiguous()?;
            let rows = SsmRows {
                mixed,
                qk: none.clone(),
                v: none.clone(),
                g: none.clone(),
                beta: none,
            };
            state.keep_rows(rows, false)?;
        }
        state.advance(
            SsmSlot {
                conv_state,
                recurrent_state,
            },
            self.index_pos + rows,
        );
        Ok(())
    }
}

/// `x` `[1, rows, channels]`, each row with the ones before it by `taps` —
/// `window` `[1, channels, taps − 1]` holds those before the first — kept at
/// the scale it came in. `by_row` `[1, rows, heads · taps]`: taps the row makes
/// itself, one a head and lag, beside the weight's.
fn convolve(x: &Tensor, window: &Tensor, taps: &Taps, by_row: Option<&Tensor>) -> Result<Tensor> {
    let (lags, channels) = taps.device.dims2()?;
    let (_, rows, _) = x.dims3()?;
    let sources = if by_row.is_some() { 2 * lags } else { lags };
    let scale = 1.0 / ((sources + 1) as f32).sqrt();
    let heads = by_row
        .map(|t| Ok::<_, candle_core::Error>(t.dim(2)? / lags))
        .transpose()?;
    if !on_the_processor(x) {
        let line = Tensor::cat(&[&window.transpose(1, 2)?.contiguous()?, x], 1)?;
        let mut out = x.clone();
        for lag in 0..lags {
            let from = line.narrow(1, lags - 1 - lag, rows)?;
            out = (out + from.broadcast_mul(&taps.device.narrow(0, lag, 1)?)?)?;
            if let (Some(by_row), Some(heads)) = (by_row, heads) {
                let own = by_row
                    .reshape((rows, heads, lags))?
                    .narrow(2, lag, 1)?
                    .contiguous()?;
                let from = from.reshape((rows, heads, channels / heads))?;
                out = (out + from.broadcast_mul(&own)?.reshape((1, rows, channels))?)?;
            }
        }
        return out * f64::from(scale);
    }
    let (x_rows, window) = (Host::of(x)?, Host::of(window)?);
    let by_row = by_row.map(Host::of).transpose()?;
    // The window's rows as rows: the oldest first.
    let before: Vec<f32> = (0..lags - 1)
        .flat_map(|t| (0..channels).map(move |c| c * (lags - 1) + t))
        .map(|at| window[at])
        .collect();
    let mut out = vec![0f32; rows * channels];
    each_row(&mut out, channels, 2 * lags * channels, |row, out| {
        out.copy_from_slice(&x_rows[row * channels..][..channels]);
        for lag in 0..lags {
            let from = match row.checked_sub(lag) {
                Some(at) => &x_rows[at * channels..][..channels],
                None => &before[(lags - 1 + row - lag) * channels..][..channels],
            };
            let weight = &taps.host[lag * channels..][..channels];
            match (&by_row, heads) {
                (Some(by_row), Some(heads)) => {
                    let each = channels / heads;
                    for (head, out) in out.chunks_exact_mut(each).enumerate() {
                        let own = by_row[(row * heads + head) * lags + lag];
                        let at = head * each..(head + 1) * each;
                        for ((out, x), w) in out.iter_mut().zip(&from[at.clone()]).zip(&weight[at])
                        {
                            *out += x * (w + own);
                        }
                    }
                }
                _ => {
                    for ((out, x), w) in out.iter_mut().zip(from).zip(weight) {
                        *out += x * w;
                    }
                }
            }
        }
        out.iter_mut().for_each(|x| *x *= scale);
    });
    Tensor::from_vec(out, x.shape(), &Device::Cpu)
}

/// The residual streams — those that ended and `now`, each `[1, rows, width]` —
/// mixed for each of `asks` `[questions, width]`: a stream's row, brought to
/// one size, weighs in by the softmax of its answers.
fn mix(ended: &[Tensor], now: &Tensor, asks: &Tensor) -> Result<Vec<Tensor>> {
    let (questions, width) = asks.dims2()?;
    let (_, rows, _) = now.dims3()?;
    let count = ended.len() + 1;
    let scale = 1.0 / (width as f32).sqrt();
    #[cfg(feature = "candle-cuda")]
    if card::takes(now) {
        if let Some(mixed) = card::mix(ended, now, asks)? {
            return Ok(mixed);
        }
    }
    if !on_the_processor(now) {
        let streams: Vec<&Tensor> = ended.iter().chain([now]).collect();
        let streams = Tensor::stack(&streams, 2)?;
        let streams = unit_rms(&streams, width, STREAM_EPS)?.reshape((rows, count, width))?;
        let answers = streams.broadcast_matmul(&asks.t()?.contiguous()?)?;
        let answers = (answers.transpose(1, 2)?.contiguous()? * f64::from(scale))?;
        let out = candle_nn::ops::softmax_last_dim(&answers)?.matmul(&streams)?;
        return (0..questions)
            .map(|q| out.narrow(1, q, 1)?.contiguous()?.reshape((1, rows, width)))
            .collect();
    }
    let streams: Vec<Host<'_>> = ended
        .iter()
        .chain([now])
        .map(Host::of)
        .collect::<Result<_>>()?;
    let asks = Host::of(asks)?;
    // What each stream's own values are multiplied by, a question and stream.
    let mut shares = vec![0f32; rows * questions * count];
    let work = count * (questions + 1) * width;
    each_row(&mut shares, questions * count, work, |row, shares| {
        let mut unit = vec![0f32; count];
        for (i, stream) in streams.iter().enumerate() {
            let x = &stream[row * width..][..width];
            unit[i] = 1.0 / (dot(x, x) / width as f32 + STREAM_EPS).sqrt();
            for (q, ask) in asks.chunks_exact(width).enumerate() {
                shares[q * count + i] = dot(x, ask) * unit[i] * scale;
            }
        }
        for shares in shares.chunks_exact_mut(count) {
            let most = shares.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            shares.iter_mut().for_each(|x| *x = (*x - most).exp());
            let sum: f32 = shares.iter().sum();
            for (share, unit) in shares.iter_mut().zip(&unit) {
                *share *= unit / sum;
            }
        }
    });
    (0..questions)
        .map(|q| {
            let mut out = vec![0f32; rows * width];
            each_row(&mut out, width, count * width, |row, out| {
                let shares = &shares[(row * questions + q) * count..][..count];
                for (stream, &share) in streams.iter().zip(shares) {
                    axpy(share, &stream[row * width..][..width], out);
                }
            });
            Tensor::from_vec(out, now.shape(), &Device::Cpu)
        })
        .collect()
}

/// Every run of `width` values at a root mean square of one.
fn unit_rms(x: &Tensor, width: usize, eps: f32) -> Result<Tensor> {
    if !on_the_processor(x) {
        let flat = x.reshape(((), width))?;
        let size = (flat.sqr()?.mean_keepdim(1)? + f64::from(eps))?.sqrt()?;
        return flat.broadcast_div(&size)?.reshape(x.shape());
    }
    by_part(x, width, |_, x, out| {
        let unit = 1.0 / (dot(x, x) / width as f32 + eps).sqrt();
        out.iter_mut().zip(x).for_each(|(out, x)| *out = x * unit);
    })
}

/// Every head's values times `weight`'s, shortened to a length of `most` where
/// they are longer, times the row's own `scale`.
fn clip(
    x: &Tensor,
    width: usize,
    most: f32,
    weight: Option<&Tensor>,
    scale: Option<&[f32]>,
) -> Result<Tensor> {
    let (_, rows, all) = x.dims3()?;
    if !on_the_processor(x) {
        let x = match weight {
            Some(weight) => x.broadcast_mul(weight)?,
            None => x.clone(),
        };
        let parts = x.reshape(((), width))?;
        let length = parts
            .sqr()?
            .sum_keepdim(1)?
            .sqrt()?
            .clamp(1e-30, f64::MAX)?;
        let most = Tensor::full(most, length.shape(), x.device())?;
        let shorter = most.div(&length)?.clamp(0.0, 1.0)?;
        let x = parts.broadcast_mul(&shorter)?.reshape((1, rows, all))?;
        return match scale {
            Some(scale) => x.broadcast_mul(&Tensor::from_slice(scale, (1, rows, 1), x.device())?),
            None => Ok(x),
        };
    }
    let weight = weight.map(Host::of).transpose()?;
    let heads = all / width;
    by_part(x, width, |part, x, out| {
        match &weight {
            Some(weight) => {
                let weight = &weight[part % heads * width..][..width];
                out.iter_mut()
                    .zip(x.iter().zip(weight))
                    .for_each(|(out, (x, w))| *out = x * w);
            }
            None => out.copy_from_slice(x),
        }
        let length = dot(out, out).sqrt().max(1e-30);
        let by = (most / length).min(1.0) * scale.map_or(1.0, |s| s[part / heads]);
        out.iter_mut().for_each(|x| *x *= by);
    })
}

/// `y · sigmoid(gate)`.
fn gated(y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    if !on_the_processor(y) {
        return y * candle_nn::ops::sigmoid(gate)?;
    }
    let gate = Host::of(gate)?;
    let width = y.dim(D::Minus1)?;
    by_part(y, width, |part, y, out| {
        let gate = &gate[part * width..][..width];
        out.iter_mut().zip(gate).for_each(|(out, g)| *out = -g);
        exp_inplace(out);
        out.iter_mut()
            .zip(y)
            .for_each(|(out, y)| *out = y / (1.0 + *out));
    })
}

fn on_the_processor(t: &Tensor) -> bool {
    t.device().is_cpu() && !composed_only()
}

/// The tests' second arm: candle's ops, on the processor and on a card.
fn composed_only() -> bool {
    #[cfg(test)]
    return tests::COMPOSED.with(std::cell::Cell::get);
    #[cfg(not(test))]
    false
}

/// `f(part, its values, its answer)` for every run of `width` values of `x`.
fn by_part(
    x: &Tensor,
    width: usize,
    f: impl Fn(usize, &[f32], &mut [f32]) + Sync,
) -> Result<Tensor> {
    let rows = Host::of(x)?;
    let mut out = vec![0f32; rows.len()];
    each_row(&mut out, width, 4 * width, |part, out| {
        f(part, &rows[part * width..][..width], out);
    });
    Tensor::from_vec(out, x.shape(), &Device::Cpu)
}

/// `f(row, its slice)` for every `width` values of `out`, on every thread once
/// the rows' `work` — products a row — is worth waking them.
fn each_row(out: &mut [f32], width: usize, work: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    /// ~20 µs of products on one thread.
    const WORTH_SHARING: usize = 256 * 1024;
    let width = width.max(1);
    let rows = out.len() / width;
    if rows < 2 || rows * work < WORTH_SHARING {
        out.chunks_mut(width)
            .enumerate()
            .for_each(|(row, out)| f(row, out));
        return;
    }
    let at_once = (WORTH_SHARING / 8 / work.max(1)).max(1);
    out.par_chunks_mut(at_once * width)
        .enumerate()
        .for_each(|(at, rows)| {
            for (i, out) in rows.chunks_mut(width).enumerate() {
                f(at * at_once + i, out);
            }
        });
}

/// The values of an f32 tensor in the machine's memory, in one piece.
struct Host<'a> {
    storage: std::sync::RwLockReadGuard<'a, Storage>,
    at: Range<usize>,
}

impl<'a> Host<'a> {
    fn of(t: &'a Tensor) -> Result<Self> {
        let (storage, layout) = t.storage_and_layout();
        let Some((from, to)) = layout.contiguous_offsets() else {
            candle_core::bail!("rows of {:?} that do not lie together", t.dims());
        };
        if !matches!(&*storage, Storage::Cpu(CpuStorage::F32(_))) {
            candle_core::bail!("rows of {:?} in {:?}", t.dtype(), t.device());
        }
        Ok(Self {
            storage,
            at: from..to,
        })
    }
}

impl std::ops::Deref for Host<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match &*self.storage {
            Storage::Cpu(CpuStorage::F32(values)) => &values[self.at.clone()],
            _ => unreachable!("checked as it was made"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::layers::Mlp;
    use crate::inference::model_arch::Activation;
    use std::cell::Cell;

    thread_local! {
        pub(super) static COMPOSED: Cell<bool> = const { Cell::new(false) };
    }

    const WIDTH: usize = 48;
    const TAPS: usize = 4;

    /// Heads of 32 keep 8-bit cache rows on the processor, the narrower ones
    /// halves (`kv_storage`); and how far apart two answers over that cache may
    /// lie, as a share of their size. Two ways to the same key part in its last
    /// bit, and one that lies on the edge between two halves is then kept as
    /// either: 2.5e-4 at worst here, under 5e-5 with nothing rounded
    /// (`SWARMLLM_KV_F16_PROCESSOR=0`, 2027-01-01). Over 8-bit rows a query is
    /// rounded too, by the one path and not by the other.
    const KEPT: [(usize, f32); 2] = [(24, 1e-3), (32, 2e-3)];

    fn figures(head_dim: usize) -> Figures {
        Figures {
            n_head: 6,
            n_kv_head: 2,
            head_dim,
            relative: 8,
            taps: TAPS,
            qk_clip: 9.0,
            relative_clip: 2.0,
            log_floor: 20.0,
            log_alpha: 0.1,
            eps: 1e-6,
        }
    }

    /// Values with no pattern a wrong index could hide behind.
    struct Made(u64, Device);

    impl Made {
        fn values(&mut self, count: usize, size: f32) -> Vec<f32> {
            (0..count)
                .map(|_| {
                    self.0 = self
                        .0
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(11);
                    ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * size
                })
                .collect()
        }

        fn tensor<S: Into<candle_core::Shape>>(&mut self, shape: S, size: f32) -> Tensor {
            let shape = shape.into();
            let values = self.values(shape.elem_count(), size);
            Tensor::from_vec(values, shape, &self.1).unwrap()
        }

        fn matrix(&mut self, from: usize, to: usize) -> QMatMul {
            QMatMul::from_dense(self.tensor((to, from), 1.7 / (from as f32).sqrt()))
        }

        fn norm(&mut self) -> RmsNorm {
            let around_one = (self.tensor(WIDTH, 0.2) + 1.0).unwrap();
            RmsNorm::new(around_one, 1e-6)
        }

        fn taps(&mut self, channels: usize) -> Taps {
            Taps::new(&self.tensor((channels, TAPS), 0.6)).unwrap()
        }

        fn control(&mut self) -> Control {
            Control {
                down: self.matrix(2 * WIDTH, 8),
                forget: self.matrix(8, WIDTH),
                gain: self.matrix(8, WIDTH),
            }
        }

        /// Layer `layer`: every third reads the whole conversation.
        fn layer(&mut self, f: Figures, layer: usize, looped: bool) -> (Arc<Weights>, FfnVariant) {
            let kept = f.n_kv_head * f.head_dim;
            let window = (layer % 3 != 2).then_some(9);
            let questions = if window.is_some() { 1 } else { 3 };
            let by_row = |own: &mut Self| {
                window
                    .is_none()
                    .then(|| own.matrix(WIDTH, f.n_kv_head * f.taps))
            };
            let weights = Weights {
                figures: f,
                window,
                attn_asks: (layer > 0).then(|| self.tensor((questions, WIDTH), 1.0)),
                attn_norms: if window.is_some() {
                    InputNorms::Shared(self.norm())
                } else {
                    InputNorms::Each([self.norm(), self.norm(), self.norm()])
                },
                q: self.matrix(WIDTH, f.n_head * f.head_dim),
                k: self.matrix(WIDTH, kept),
                v: self.matrix(WIDTH, kept),
                gate: self.matrix(WIDTH, f.n_head * f.head_dim),
                output: self.matrix(f.n_head * f.head_dim, WIDTH),
                relative: self.matrix(WIDTH, f.n_head * f.relative),
                sinks: self.matrix(WIDTH, f.n_head),
                q_clip: self.tensor(f.n_head * f.head_dim, 2.0),
                relative_clip: self.tensor(f.n_head * f.relative, 2.0),
                // Nearer than the prompt is long: a key past it gains nothing.
                distances: Distances::new(&self.tensor((window.unwrap_or(14), f.relative), 1.0))
                    .unwrap(),
                k_conv: self.taps(kept),
                v_conv: self.taps(kept),
                k_conv_by_row: by_row(self),
                v_conv_by_row: by_row(self),
                output_conv: self.taps(WIDTH),
                ffn_asks: self.tensor((1, WIDTH), 1.0),
                ffn_norm: self.norm(),
                ffn_conv: self.taps(WIDTH),
                messages: looped.then(|| {
                    Box::new(Messages {
                        asks: self.tensor((4, WIDTH), 1.0),
                        controls: std::array::from_fn(|_| self.control()),
                    })
                }),
            };
            let ffn = FfnVariant::Dense(Mlp {
                ffn_gate: Some(self.matrix(WIDTH, 40)),
                ffn_up: self.matrix(WIDTH, 40),
                ffn_down: self.matrix(40, WIDTH),
                activation: Activation::Situ,
            });
            (Arc::new(weights), ffn)
        }
    }

    /// Eight layers in blocks of two, the middle four run three times.
    fn model(head_dim: usize) -> Vec<Run> {
        model_on(head_dim, &Device::Cpu)
    }

    fn model_on(head_dim: usize, device: &Device) -> Vec<Run> {
        let round = Loop {
            start: 2,
            end: 6,
            count: 3,
        };
        let mut made = Made(41, device.clone());
        let layers: Vec<_> = (0..8)
            .map(|layer| made.layer(figures(head_dim), layer, (2..6).contains(&layer)))
            .collect();
        let output_asks = made.tensor((1, WIDTH), 1.0);
        schedule(8, 2, Some(round))
            .into_iter()
            .map(|place| Run {
                place,
                weights: Arc::clone(&layers[place.layer].0),
                ffn: layers[place.layer].1.clone(),
                output_asks: place.ends_the_model.then(|| output_asks.clone()),
            })
            .collect()
    }

    /// A conversation: what each run keeps between forwards.
    struct Kept {
        caches: Vec<Option<LayerKv>>,
        states: Vec<Option<SsmState>>,
    }

    impl Kept {
        fn new(runs: usize) -> Self {
            Self {
                caches: (0..runs).map(|_| None).collect(),
                states: vec![None; runs],
            }
        }

        /// Run `at` over `read`, a step from position `index_pos`.
        fn run(&mut self, model: &[Run], at: usize, read: &mut Read, index_pos: usize) -> Tensor {
            let step = Step {
                index_pos,
                max_seq_len: 512,
                kv_reserve: 0,
            };
            let (cache, state) = (&mut self.caches[at], &mut self.states[at]);
            let Read { now, carried } = read;
            model[at].forward(now, carried, cache, state, step).unwrap()
        }
    }

    /// What one run reads: the state, and what the runs before it handed on.
    struct Read {
        now: Tensor,
        carried: Carried,
    }

    impl Read {
        /// Rows `from..to` of it.
        fn part(&self, from: usize, to: usize) -> Self {
            let cut = |x: &Tensor| x.narrow(1, from, to - from).unwrap();
            let all = |x: &Vec<Tensor>| x.iter().map(cut).collect::<Vec<_>>();
            let Carried {
                blocks,
                entered,
                bank,
            } = &self.carried;
            Self {
                now: cut(&self.now),
                carried: Carried {
                    blocks: all(blocks),
                    entered: entered.as_ref().map(|(x, held)| (cut(x), *held)),
                    bank: bank.as_ref().map(|(own, last)| (all(own), cut(last))),
                },
            }
        }
    }

    /// What every run reads and answers, the whole of `x` in one forward.
    ///
    /// The tests below hold each run to its answer on ONE input: a run of
    /// random weights hands on several times the rounding it was given, so
    /// sixteen in a row say how much the net gains (2e-6 grew to 0.004), not
    /// whether the arithmetic agrees.
    fn whole(model: &[Run], x: &Tensor) -> Vec<(Read, Tensor)> {
        let rows = x.dim(1).unwrap();
        let mut kept = Kept::new(model.len());
        let mut read = Read {
            now: x.clone(),
            carried: Carried::default(),
        };
        (0..model.len())
            .map(|at| {
                let before = read.part(0, rows);
                let answer = kept.run(model, at, &mut read, 0);
                read.now = answer.clone();
                (before, answer)
            })
            .collect()
    }

    fn values(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let size = (dot(b, b) / b.len() as f32).sqrt();
        let most = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        most.fold(0f32, f32::max) / size
    }

    /// **What the processor computes over plain rows is what candle's ops
    /// compose** — the card's path, checked against llama.cpp once and held to
    /// it here: a prompt longer than the windows and the distance table reach,
    /// a word at a time after it, a check of several, through a loop of three
    /// passes, on either cache a processor keeps.
    #[test]
    fn the_processors_rows_are_the_composed_ops() {
        for (head_dim, most) in KEPT {
            let apart = composed_ops_apart(&model(head_dim), &Device::Cpu, &A_CONVERSATION);
            assert!(apart < most, "heads of {head_dim}: {apart} apart");
        }
    }

    /// **A card's kernels are the composed ops too**, for the same prompt,
    /// words and check, and a rewind into a check finds the rows they kept. Then
    /// past a kernel's block of 256 threads: more keys held than that, wider
    /// keys, and a conversation past what the cache holds, whose oldest keys
    /// are gone.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn the_cards_kernels_are_the_composed_ops() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        for (head_dim, most) in KEPT.into_iter().chain([(160, 2e-3)]) {
            let model = model_on(head_dim, &card);
            let apart = composed_ops_apart(&model, &card, &A_CONVERSATION);
            let long = [0, 330, 331, 505, 506, 511, 517, 518, 560];
            let long = composed_ops_apart(&model, &card, &long);
            let pieces = pieces_apart_from_the_whole(&model, &card);
            eprintln!("heads of {head_dim}: {apart:e}, {long:e} apart, {pieces:e} in pieces");
            assert!(apart < most, "heads of {head_dim}: {apart} apart");
            assert!(long < most, "heads of {head_dim}: {long} apart, long");
            assert!(pieces < most, "heads of {head_dim}: {pieces} in pieces");
        }
    }

    /// Where a prompt, a few words, a check and the rest of it begin and end.
    const A_CONVERSATION: [usize; 6] = [0, 40, 41, 42, 47, 61];

    fn composed_ops_apart(model: &[Run], device: &Device, cuts: &[usize]) -> f32 {
        let rows = cuts[cuts.len() - 1];
        let x = Made(7, device.clone()).tensor((1, rows, WIDTH), 1.0);
        let whole = whole(model, &x);
        let mut kept = [Kept::new(model.len()), Kept::new(model.len())];
        let mut most = 0f32;
        for (at, (read, _)) in whole.iter().enumerate() {
            for cut in cuts.windows(2) {
                let [by_rows, composed] = &mut kept;
                let by_rows = by_rows.run(model, at, &mut read.part(cut[0], cut[1]), cut[0]);
                COMPOSED.with(|c| c.set(true));
                let composed = composed.run(model, at, &mut read.part(cut[0], cut[1]), cut[0]);
                COMPOSED.with(|c| c.set(false));
                most = most.max(worst(&values(&by_rows), &values(&composed)));
            }
        }
        most
    }

    /// **A row's answer does not depend on the forward it is in**: a prompt
    /// read whole, in pieces and a word at a time, and a check taken back into
    /// its middle, say what the whole pass says.
    #[test]
    fn a_row_answers_alike_whatever_forward_it_is_in() {
        for (head_dim, most) in KEPT {
            let apart = pieces_apart_from_the_whole(&model(head_dim), &Device::Cpu);
            assert!(apart < most, "heads of {head_dim}: {apart} apart");
        }
    }

    fn pieces_apart_from_the_whole(model: &[Run], device: &Device) -> f32 {
        let rows = 33;
        let x = Made(9, device.clone()).tensor((1, rows, WIDTH), 1.0);
        let whole = whole(model, &x);
        let mut kept = Kept::new(model.len());
        let mut most = 0f32;
        for (at, (read, answer)) in whole.iter().enumerate() {
            let mut piece = |from: usize, to: usize| {
                values(&kept.run(model, at, &mut read.part(from, to), from))
            };
            let mut answers = piece(0, 20);
            for row in 20..24 {
                answers.extend(piece(row, row + 1));
            }
            // Six rows, of which the reply keeps two.
            answers.extend(&piece(24, 30)[..2 * WIDTH]);
            let (cache, state) = (&mut kept.caches[at], &mut kept.states[at]);
            let (cache, state) = (cache.as_mut().unwrap(), state.as_mut().unwrap());
            assert!(cache.can_truncate_to(26) && state.can_rewind_to(26));
            cache.truncate(26);
            assert!(state.rewind_to(26).unwrap());
            let last = kept.run(model, at, &mut read.part(26, rows), 26);
            answers.extend(values(&last));
            most = most.max(worst(&answers, &values(answer)));
        }
        most
    }

    /// A step over position 256, where a chunk of keys ends inside a task: its
    /// first rows read none of the chunk its last ones reach into.
    #[test]
    fn a_step_across_a_chunk_of_keys_answers_as_the_whole_does() {
        let (head_dim, most) = KEPT[0];
        let model = model(head_dim);
        let (from, rows) = (attn_rows::CHUNK - 11, attn_rows::CHUNK + 9);
        let x = Made(11, Device::Cpu).tensor((1, rows, WIDTH), 1.0);
        let mut kept = Kept::new(model.len());
        for (at, (read, answer)) in whole(&model, &x).iter().enumerate() {
            kept.run(&model, at, &mut read.part(0, from), 0);
            let step = kept.run(&model, at, &mut read.part(from, rows), from);
            let want = values(answer).split_off(from * WIDTH);
            let apart = worst(&values(&step), &want);
            assert!(apart < most, "run {at}: {apart} apart");
        }
    }

    /// The order llama.cpp's loop graph runs the real file in
    /// (`inkling2-loop.cpp`): 6 layers, then 12 three times, then 6.
    #[test]
    fn the_loop_runs_its_layers_pass_by_pass() {
        let round = Loop {
            start: 6,
            end: 18,
            count: 3,
        };
        let runs = schedule(24, 6, Some(round));
        assert_eq!(runs.len(), 48);
        let layers: Vec<usize> = runs.iter().map(|r| r.layer).collect();
        let expected: Vec<usize> = (0..18).chain(6..18).chain(6..24).collect();
        assert_eq!(layers, expected);
        let at =
            |f: fn(&Place) -> bool| -> Vec<usize> { (0..48).filter(|&i| f(&runs[i])).collect() };
        assert_eq!(at(|r| r.enters_the_loop), [6]);
        assert_eq!(at(|r| r.starts_a_pass), [18, 30]);
        assert_eq!(at(|r| r.reads_messages), (18..42).collect::<Vec<_>>());
        assert_eq!(at(|r| r.starts_a_block), [0, 6, 12, 18, 24, 30, 36, 42]);
        assert_eq!(at(|r| r.ends_the_model), [47]);
        assert_eq!(schedule(3, 6, None).len(), 3);
    }
}
