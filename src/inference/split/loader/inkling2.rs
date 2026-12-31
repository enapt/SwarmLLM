//! Inkling 2's layers, read off the file (`layers::inkling2`, FUTURE_WORK
//! #390): the names and shapes are llama.cpp's `inkling2.cpp` and
//! `inkling2-loop.cpp` (`load_arch_tensors`), checked against a real header.

use std::io::{Read, Seek};
use std::sync::Arc;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};

use super::super::gguf_meta::{attention_shapes, looped_layers};
use super::super::hybrid::LayerPlacement;
use super::super::{gguf_arch_str, SlidingWindow};
use super::{load_moe_ffn, MoeRoutingConfig};
use crate::error::SwarmError;
use crate::inference::layers::inkling2::{
    schedule, Control, Distances, Figures, InputNorms, Messages, Run, Taps, Weights,
};
use crate::inference::layers::{FfnVariant, LayerVariant, QMatMul};
use crate::inference::model_arch::Activation;
use crate::inference::residual_norm::RmsNorm;

/// Reads the tensors of one layer, or the few beside the layers.
struct Tensors<'a, R> {
    ct: &'a gguf_file::Content,
    file: &'a mut R,
    device: &'a Device,
}

impl<R: Read + Seek> Tensors<'_, R> {
    fn matrix(&mut self, name: &str) -> Result<QMatMul, SwarmError> {
        self.ct
            .tensor(self.file, name, self.device)
            .and_then(QMatMul::from_qtensor)
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    }

    fn matrix_if_named(&mut self, name: &str) -> Result<Option<QMatMul>, SwarmError> {
        let named = self.ct.tensor_infos.contains_key(name);
        named.then(|| self.matrix(name)).transpose()
    }

    /// As its values, of `shape`: a shape the file does not have is an error
    /// that names the tensor.
    fn values<S: Into<candle_core::Shape>>(
        &mut self,
        name: &str,
        shape: S,
    ) -> Result<Tensor, SwarmError> {
        self.ct
            .tensor(self.file, name, self.device)
            .and_then(|t| t.dequantize(self.device))
            .and_then(|t| {
                let shape = shape.into();
                if t.elem_count() != shape.elem_count() {
                    candle_core::bail!("{:?} where {shape:?} was expected", t.shape());
                }
                t.reshape(shape)
            })
            .map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    }

    fn norm(&mut self, name: &str, width: usize, eps: f64) -> Result<RmsNorm, SwarmError> {
        Ok(RmsNorm::new(self.values(name, width)?, eps))
    }

    fn taps(&mut self, name: &str, channels: usize, taps: usize) -> Result<Taps, SwarmError> {
        let weight = self.values(name, (channels, taps))?;
        Taps::new(&weight).map_err(|e| SwarmError::Internal(format!("{name}: {e}")))
    }
}

/// The norm every token's row goes through before the first layer.
pub(super) fn embedding_norm<R: Read + Seek>(
    ct: &gguf_file::Content,
    file: &mut R,
    device: &Device,
    width: usize,
    eps: f64,
) -> Result<RmsNorm, SwarmError> {
    Tensors { ct, file, device }.norm("token_embd_norm.weight", width, eps)
}

/// The tokens past the model's vocabulary: its table and head are padded, and a
/// padded row's logit means nothing (llama.cpp cuts them off its answer,
/// `vocab_size_unpadded`). `0..0` for every other family.
pub(super) fn padded_tokens(ct: &gguf_file::Content, vocab: usize) -> std::ops::Range<usize> {
    let key = format!("{}.vocab_size_unpadded", gguf_arch_str(ct));
    match ct.metadata.get(&key).and_then(|v| v.to_u32().ok()) {
        Some(real) if real > 0 => (real as usize).min(vocab)..vocab,
        _ => 0..0,
    }
}

/// Every run of the whole model, in the order they run: a looped layer's passes
/// share the weights read once here.
pub(super) fn read_runs<R: Read + Seek>(
    ct: &gguf_file::Content,
    file: &mut R,
    placement: &LayerPlacement,
    (experts_used, routing): (usize, MoeRoutingConfig),
) -> Result<Vec<LayerVariant>, SwarmError> {
    let arch = gguf_arch_str(ct);
    let missing = |key: &str| SwarmError::Internal(format!("Missing GGUF metadata: {arch}.{key}"));
    let value = |key: &str| ct.metadata.get(&format!("{arch}.{key}"));
    let count = |key: &str| {
        value(key)
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .ok_or_else(|| missing(key))
    };
    let number = |key: &str| {
        value(key)
            .and_then(|v| v.to_f32().ok())
            .ok_or_else(|| missing(key))
    };
    let shapes = attention_shapes(ct)?;
    let n_head = super::super::gguf_meta::head_count_of(ct)
        .ok_or_else(|| missing("attention.head_count"))?;
    let width = count("embedding_length")?;
    let window = SlidingWindow::from_file(ct).ok_or_else(|| missing("attention.sliding_window"))?;
    let eps = number("attention.layer_norm_rms_epsilon")?;
    let runs = schedule(
        shapes.len(),
        count("attn_res.block_size")?,
        looped_layers(ct),
    );

    // Each layer of the file once, whatever runs it.
    let mut read: Vec<(Arc<Weights>, FfnVariant)> = Vec::with_capacity(shapes.len());
    for (layer, shape) in shapes.iter().enumerate() {
        let device = placement.device_for(layer);
        let prefix = format!("blk.{layer}");
        let name = |what: &str| format!("{prefix}.{what}.weight");
        let mut from = Tensors {
            ct,
            file: &mut *file,
            device: &device,
        };
        let figures = Figures {
            n_head,
            n_kv_head: shape.n_kv_head,
            head_dim: shape.head_dim,
            relative: count("attention.relative_length")?,
            taps: count("shortconv.l_cache")?,
            qk_clip: number("attention.qk_clip")?,
            relative_clip: number("attention.relative_clip")?,
            log_floor: count("attention.log_scale_floor")?.max(1) as f32,
            log_alpha: number("attention.log_scale_alpha")?,
            eps,
        };
        // Not a clip: the card's kernel reads none as "leave them as they are".
        if !(figures.qk_clip > 0.0 && figures.relative_clip > 0.0) {
            return Err(SwarmError::Internal(format!(
                "inkling2: clips of {} and {}",
                figures.qk_clip, figures.relative_clip
            )));
        }
        if shape.n_kv_head == 0 || !n_head.is_multiple_of(shape.n_kv_head) {
            return Err(SwarmError::Internal(format!(
                "{prefix}: {n_head} query heads over {} of keys and values",
                shape.n_kv_head
            )));
        }
        let windowed = window.for_layer(layer);
        let reach = match windowed {
            Some(window) => window,
            None => count("attention.relative_extent")?,
        };
        let kept = shape.kv_width();
        let taps = figures.taps;
        // A layer asks once for its three projections, or once each.
        let asked = |name: &str| {
            let of = ct.tensor_infos.get(name)?;
            Some(of.shape.elem_count() / width.max(1))
        };
        let attn_asks = match asked(&name("attn_res_query")) {
            Some(questions @ (1 | 3)) => {
                Some(from.values(&name("attn_res_query"), (questions, width))?)
            }
            None if layer == 0 => None,
            other => {
                return Err(SwarmError::Internal(format!(
                    "{prefix}.attn_res_query: {other:?} questions"
                )))
            }
        };
        let attn_norms = if windowed.is_some() {
            InputNorms::Shared(from.norm(&name("attn_norm"), width, eps.into())?)
        } else {
            InputNorms::Each([
                from.norm(&name("attn_q_inp_norm"), width, eps.into())?,
                from.norm(&name("attn_k_inp_norm"), width, eps.into())?,
                from.norm(&name("attn_v_inp_norm"), width, eps.into())?,
            ])
        };
        let messages = if ct.tensor_infos.contains_key(&name("loop_msg_query")) {
            let mut control = |of: &str| -> Result<Control, SwarmError> {
                let mut part = |what: &str| from.matrix(&name(&format!("loop_{of}_ctrl_{what}")));
                Ok(Control {
                    down: part("down")?,
                    forget: part("forget")?,
                    gain: part("gain")?,
                })
            };
            let controls = [control("q")?, control("k")?, control("v")?, control("ffn")?];
            Some(Box::new(Messages {
                asks: from.values(&name("loop_msg_query"), (4, width))?,
                controls,
            }))
        } else {
            None
        };
        let distances = from.values(&name("attn_rel_bias"), (reach, figures.relative))?;
        let weights = Weights {
            window: windowed,
            attn_asks,
            attn_norms,
            q: from.matrix(&name("attn_q"))?,
            k: from.matrix(&name("attn_k"))?,
            v: from.matrix(&name("attn_v"))?,
            gate: from.matrix(&name("attn_gate"))?,
            output: from.matrix(&name("attn_output"))?,
            relative: from.matrix(&name("attn_rel"))?,
            sinks: from.matrix(&name("attn_sink_proj"))?,
            q_clip: from.values(&name("attn_q_clip"), n_head * shape.head_dim)?,
            relative_clip: from.values(&name("attn_rel_clip"), n_head * figures.relative)?,
            distances: Distances::new(&distances).map_err(SwarmError::internal)?,
            k_conv: from.taps(&name("attn_k_conv"), kept, taps)?,
            v_conv: from.taps(&name("attn_v_conv"), kept, taps)?,
            k_conv_by_row: from.matrix_if_named(&name("attn_k_conv_proj"))?,
            v_conv_by_row: from.matrix_if_named(&name("attn_v_conv_proj"))?,
            output_conv: from.taps(&name("attn_post_conv"), width, taps)?,
            ffn_asks: from.values(&name("ffn_res_query"), (1, width))?,
            ffn_norm: from.norm(&name("ffn_norm"), width, eps.into())?,
            ffn_conv: from.taps(&name("ffn_post_conv"), width, taps)?,
            messages,
            figures,
        };
        let experts = load_moe_ffn(
            ct,
            &mut *file,
            &prefix,
            placement,
            layer,
            experts_used,
            routing,
            Activation::Situ,
        )?;
        read.push((Arc::new(weights), FfnVariant::MoE(experts)));
    }

    let last = placement.device_for(shapes.len().saturating_sub(1));
    let output_asks = Tensors {
        ct,
        file,
        device: &last,
    }
    .values("output_res_query.weight", (1, width))?;
    runs.into_iter()
        .map(|place| {
            let (weights, ffn) = &read[place.layer];
            if place.reads_messages && weights.messages.is_none() {
                return Err(SwarmError::Internal(format!(
                    "blk.{}: a looped layer with no loop_msg_query",
                    place.layer
                )));
            }
            Ok(LayerVariant::Inkling2(Box::new(Run {
                place,
                weights: Arc::clone(weights),
                ffn: ffn.clone(),
                output_asks: place.ends_the_model.then(|| output_asks.clone()),
            })))
        })
        .collect()
}
