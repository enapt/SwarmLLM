//! Loading an LFM2 layer that reads the words before it through a short convolution
//! (`layers::short_conv`, FUTURE_WORK #390). Its other layers are the standard loops'.

use super::{load_standard_ffn, StandardFfn};
use crate::error::SwarmError;
use crate::inference::layers::short_conv::ShortConv;
use crate::inference::layers::{LayerVariant, QMatMul};
use crate::inference::residual_norm::RmsNorm;
use candle_core::quantized::{gguf_file, QTensor};

/// `token_embd_norm`: what LFM2's files call the norm behind the LAST layer (llama.cpp
/// `LLM_TENSOR_OUTPUT_NORM_LFM2`, "fix for wrong tensor name").
pub(super) const OUTPUT_NORM: &str = "token_embd_norm.weight";

/// Layer `layer_idx`, where it is one without attention.
pub(super) fn read_layer<R: std::io::Read + std::io::Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    placement: &super::super::hybrid::LayerPlacement,
    layer_idx: usize,
    how: StandardFfn,
) -> Result<LayerVariant, SwarmError> {
    let device = placement.device_for(layer_idx);
    let prefix = format!("blk.{layer_idx}");
    let ffn = load_standard_ffn(ct, reader, &prefix, placement, layer_idx, how)?;
    let mut read = |what: &str| -> Result<QTensor, SwarmError> {
        ct.tensor(reader, &format!("{prefix}.{what}.weight"), &device)
            .map_err(|e| SwarmError::Internal(format!("{prefix}.{what}: {e}")))
    };
    let matrix = |t| QMatMul::from_qtensor(t).map_err(SwarmError::internal);
    let norm = |t| RmsNorm::from_qtensor(t, how.rms_norm_eps).map_err(SwarmError::internal);
    let taps = read("shortconv.conv")?;
    // The layer keeps the rows before the last tap; the header said as much, and a
    // file chosen by a stranger may hold another.
    if !matches!(taps.shape().dims(), [_, 2..=64]) {
        return Err(SwarmError::Inference(format!(
            "{prefix}.shortconv.conv: {:?} is no short convolution",
            taps.shape()
        )));
    }
    Ok(LayerVariant::ShortConv(Box::new(ShortConv {
        in_proj: matrix(read("shortconv.in_proj")?)?,
        taps: taps.dequantize(&device).map_err(SwarmError::internal)?,
        out_proj: matrix(read("shortconv.out_proj")?)?,
        attention_norm: norm(read("attn_norm")?)?,
        ffn_norm: norm(read("ffn_norm")?)?,
        ffn,
    })))
}
