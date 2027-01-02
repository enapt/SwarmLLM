//! Liquid AI's LFM2 and LFM3: a layer that reads the last words through a short gated
//! convolution in place of attention — three layers in four of it.
//!
//! `[b | c | x] = in_proj · row`, then `out_proj · (c ∘ z)`, `z` being `b ∘ x` through a
//! causal convolution of 3 taps a channel, LFM3's of 7 (llama.cpp `src/models/lfm-base.cpp`
//! `build_shortconv_block`; no activation, no bias). What a conversation keeps of it is the
//! last rows of `b ∘ x`, one fewer than the taps, 16 KB a layer in the 24B — held as a recurrent layer's state
//! is ([`SsmState`], its delta rule's half empty), so the rewind into a check, the saved
//! prompts and the move between devices are the ones every recurrent layer has.
//! FUTURE_WORK #390.

use super::{qwen35, FfnVariant, QMatMul, RmsNorm, SsmRows, SsmSlot, SsmState};
use candle_core::{DType, Result, Tensor};

/// An LFM2 or LFM3 layer without attention.
#[derive(Debug, Clone)]
pub(crate) struct ShortConv {
    /// `shortconv.in_proj`: a row → its three parts, one after the other.
    pub(crate) in_proj: QMatMul,
    /// `shortconv.conv` `[channels, taps]`: the LAST tap reads the row itself.
    pub(crate) taps: Tensor,
    pub(crate) out_proj: QMatMul,
    pub(crate) attention_norm: RmsNorm,
    pub(crate) ffn_norm: RmsNorm,
    pub(crate) ffn: FfnVariant,
    /// LFM3's: what the convolution gives, and what the feed-forward gives, normed before it is
    /// added (`post_attention_norm`, `post_ffw_norm`).
    pub(crate) after: Option<[RmsNorm; 2]>,
}

impl ShortConv {
    /// The convolution's share of the normed rows `x` `[1, rows, hidden]`, the first at
    /// position `index_pos`. `state` has to describe that position, as a recurrent layer's
    /// does; a step from 0 starts over.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        state: &mut Option<SsmState>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let (requests, rows, hidden) = x.dims3()?;
        if requests != 1 {
            candle_core::bail!("{requests} conversations in one pass of a short convolution");
        }
        if super::flow_walk_now().is_some() || super::tree_scope_now().is_some() {
            candle_core::bail!("a short convolution reads the words in order, not a tree");
        }
        let window = self.window_at(state, index_pos, hidden, x)?;
        let parts = self.in_proj.forward(x)?;
        let part = |n: usize| parts.narrow(2, n * hidden, hidden);
        let gated = (part(0)? * part(2)?)?;
        let (mixed, window) = qwen35::causal_conv(&gated, &window, &self.taps)?;
        let out = self.out_proj.forward(&(part(1)? * mixed)?)?;
        Self::keep(state, window, gated, index_pos + rows)?;
        Ok(out)
    }

    /// `[1, hidden, taps − 1]`: what the convolution read of the words before the step.
    fn window_at(
        &self,
        state: &mut Option<SsmState>,
        index_pos: usize,
        hidden: usize,
        x: &Tensor,
    ) -> Result<Tensor> {
        if let Some(held) = state.as_mut() {
            held.follow(x.device())?;
        }
        match state.as_ref().map(|s| (s.positions(), s.is_branched())) {
            Some((at, false)) if at == index_pos => {}
            _ if index_pos == 0 => {
                let kept = (1, hidden, self.taps.dim(1)? - 1);
                let slot = candle_core::long_lived::allocating_long_lived(|| {
                    Ok::<_, candle_core::Error>(SsmSlot {
                        conv_state: Tensor::zeros(kept, DType::F32, x.device())?,
                        recurrent_state: Tensor::zeros(1, DType::F32, x.device())?,
                    })
                })?;
                *state = Some(SsmState::new(slot, 0));
            }
            at => candle_core::bail!(
                "a short convolution's state describes {:?} positions, the step starts at \
                 {index_pos}",
                at.map(|(at, _)| at)
            ),
        }
        let held = state.as_ref().expect("set above");
        Ok(held.current().conv_state.clone())
    }

    /// The state after the step, and its own rows where a rewind may go back into it
    /// (`SsmState::keep_rows`; one row is taken back whole).
    ///
    /// On a card both are written into buffers the conversation keeps, never the ones this
    /// step read: a step captured as a CUDA graph then reads and writes two fixed pairs of
    /// addresses, as a DeltaNet layer's does (`SsmState::holds_a_step_to`).
    fn keep(
        state: &mut Option<SsmState>,
        window: Tensor,
        gated: Tensor,
        positions: usize,
    ) -> Result<()> {
        let state = state.as_mut().expect("made as the step began");
        let in_place = window.device().is_cuda();
        let spare = state.take_spare();
        let read = state.current();
        let slot = if in_place {
            let fits = |s: &SsmSlot| s.conv_state.dims() == read.conv_state.dims();
            let into = match spare.filter(fits) {
                Some(spare) => spare,
                None => candle_core::long_lived::allocating_long_lived(|| {
                    Ok::<_, candle_core::Error>(SsmSlot {
                        conv_state: read.conv_state.zeros_like()?,
                        recurrent_state: read.recurrent_state.clone(),
                    })
                })?,
            };
            into.conv_state.slice_set(&window, 0, 0)?;
            into
        } else {
            SsmSlot {
                conv_state: window,
                recurrent_state: read.recurrent_state.clone(),
            }
        };
        if (2..=SsmState::MOST_ROWS_KEPT).contains(&gated.dim(1)?) {
            let none = gated.narrow(2, 0, 1)?.contiguous()?;
            let rows = SsmRows {
                mixed: gated,
                qk: none.clone(),
                v: none.clone(),
                g: none.clone(),
                beta: none,
            };
            state.keep_rows(rows, in_place)?;
        }
        state.advance(slot, positions);
        Ok(())
    }
}
