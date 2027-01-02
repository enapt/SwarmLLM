//! Transformer layer weight structures and forward pass implementations.
//!
//! Includes Qwen 3.5 hybrid SSM+attention (Gated Delta Networks) layer types.

use crate::inference::prof::Stage as P;
use candle_core::quantized::QTensor;
// `DType` is used ONLY inside the `#[cfg(feature = "flash-attn")]` arm of
// `run_attention`, so a default-feature build reports it unused — and removing
// it on that advice breaks every GPU build while every local check stays green.
// That is exactly what happened on 2026-08-07 (gotcha #264). Keep the import;
// the `cfg` on the attribute is what tells the compiler the truth.
use crate::inference::residual_norm::RmsNorm;
use crate::inference::residual_streams::LayerInput;
use crate::inference::split::kv_cache::{CacheLayout, KvStorage, LayerKv};
#[cfg_attr(not(feature = "flash-attn"), allow(unused_imports))]
use candle_core::DType;
use candle_core::{Device, Result as CandleResult, Tensor};
use candle_nn::Module;

use super::model_arch::Activation;
use crate::model::lora::LoraAdapter;

// ── Quantized MatMul wrapper ──

/// `ws`' products with one activation, where the weights are — on a Mac that was
/// asked to, a prompt's rows on its graphics (`inference::apple_graphics`).
fn multiplied(xs: &Tensor, ws: &[&candle_core::quantized::QMatMul]) -> CandleResult<Vec<Tensor>> {
    let here = |xs: &Tensor| candle_core::quantized::QMatMul::forward_shared(xs, ws);
    #[cfg(target_os = "macos")]
    return crate::inference::apple_graphics::products(xs, ws, here);
    #[cfg(not(target_os = "macos"))]
    here(xs)
}

/// [`multiplied`] for one weight.
fn multiplied_alone(xs: &Tensor, w: &candle_core::quantized::QMatMul) -> CandleResult<Tensor> {
    #[cfg(target_os = "macos")]
    return Ok(multiplied(xs, &[w])?.remove(0));
    #[cfg(not(target_os = "macos"))]
    w.forward(xs)
}

/// `SWARMLLM_SHARE_PROJECTIONS=0` makes [`QMatMul::forward_shared`] run a plain
/// loop, so the sharing can be A/B'd inside ONE binary — the discipline in
/// `.claude/rules/diagnosis.md` § 4, and the only way to attribute a decode
/// change on a box whose tok/s spreads 10-18% between runs.
///
/// Read once and cached: this is consulted twice per layer.
fn share_projection_work() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SHARE_PROJECTIONS").as_deref() != Ok("0"))
}

#[derive(Debug, Clone)]
pub(crate) struct QMatMul {
    pub(crate) inner: QMatMulInner,
    /// The card a processor-held projection multiplies a prompt on: a forward
    /// of at least [`PROMPT_ON_CARD_MIN_TOKENS`] tokens copies this weight
    /// there for the call, as llama.cpp's op offload does (#138 (1b)). Given
    /// once, by the loader ([`let_processor_layers_read_prompts_on`]).
    pub(crate) prompt_card: Option<Device>,
    /// Set by [`Self::accumulate_in_f32`] whatever device holds the weight, so
    /// a copy made for the card keeps the f32 accumulator the card's own copy
    /// of this projection would (#147).
    card_accumulates_f32: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum QMatMulInner {
    /// Standard single-weight matmul
    Standard(candle_core::quantized::QMatMul),
    /// Fused weight with output slicing — keeps original quantization quality.
    /// Computes full matmul then extracts [offset..offset+len] from the output's last dim.
    /// Used for fused QKV/FFN (Phi-3) where re-quantization of split weights degrades quality.
    FusedSlice {
        fused: std::sync::Arc<candle_core::quantized::QMatMul>,
        offset: usize,
        len: usize,
    },
}

impl QMatMul {
    pub(crate) fn from_qtensor(qtensor: QTensor) -> CandleResult<Self> {
        let inner = candle_core::quantized::QMatMul::from_qtensor(qtensor)?;
        Ok(Self::wrap(QMatMulInner::Standard(inner)))
    }

    /// Build over a tensor someone else also holds.
    ///
    /// Exists for weight tying: a tied model's LM head IS `token_embd.weight`,
    /// and the first segment already holds that tensor for its embedding
    /// lookup. Sharing the `Arc` keeps one copy where there were two.
    pub(crate) fn from_arc(qtensor: std::sync::Arc<QTensor>) -> CandleResult<Self> {
        let inner = candle_core::quantized::QMatMul::from_arc(qtensor)?;
        Ok(Self::wrap(QMatMulInner::Standard(inner)))
    }

    /// Keep this projection's products in f32 where a card's prompt pass
    /// accumulates in f16 ([`accumulate_output_projections_in_f32`]). `false`
    /// when the weight is shared and could not be marked.
    pub(crate) fn accumulate_in_f32(&mut self) -> bool {
        let marked = match &mut self.inner {
            QMatMulInner::Standard(q) => q.accumulate_in_f32(),
            QMatMulInner::FusedSlice { fused, .. } => {
                std::sync::Arc::get_mut(fused).is_some_and(|q| q.accumulate_in_f32())
            }
        };
        self.card_accumulates_f32 = marked;
        marked
    }

    /// Whether the weight is stored turned (`candle_core::quantized::turn`).
    fn is_stored_turned(&self) -> bool {
        use candle_core::quantized::QMatMul as Q;
        let weight = match &self.inner {
            QMatMulInner::Standard(m) => m,
            QMatMulInner::FusedSlice { fused, .. } => fused,
        };
        matches!(weight, Q::QTensor(q) if q.turn().is_some())
    }

    /// Bytes this projection's weight takes where it is held: of a weight it
    /// shares with others, its own rows'.
    pub(crate) fn weight_bytes(&self) -> u64 {
        use candle_core::quantized::QMatMul as Q;
        let whole = |m: &Q| match m {
            Q::QTensor(q) => (q.storage_size_in_bytes() as u64, q.shape().dims()[0]),
            Q::Tensor(t) | Q::TensorF16(t) => (
                (t.elem_count() * t.dtype().size_in_bytes()) as u64,
                t.dims()[0],
            ),
        };
        match &self.inner {
            QMatMulInner::Standard(m) => whole(m).0,
            QMatMulInner::FusedSlice { fused, len, .. } => {
                let (bytes, rows) = whole(fused);
                bytes / rows.max(1) as u64 * *len as u64
            }
        }
    }

    /// This projection's weight copied onto `device`, and the bytes the copy
    /// takes there. The file's own rows (`QTensor::rows_bytes`: a processor
    /// weight repacked four rows at a time, #559, is copied out in the file's
    /// layout), so the copy scores what this weight scores. For a weight a
    /// GUESSER reads (`split::mtp`, #481 (3c)). Of a weight joined to others
    /// (a head's gate and up, which the loader reads as one) its own rows are
    /// copied, a weight by themselves. A weight whose products a card sums in f32
    /// ([`Self::accumulate_in_f32`]) is summed so in the copy too.
    pub(crate) fn copy_on(&self, device: &Device) -> CandleResult<(Self, u64)> {
        use candle_core::quantized::QMatMul as Q;
        let (weight, own) = match &self.inner {
            QMatMulInner::Standard(m) => (m, None),
            QMatMulInner::FusedSlice { fused, offset, len } => {
                (fused.as_ref(), Some(*offset..*offset + *len))
            }
        };
        // `to_device` on a view copies the whole of what it is a view of.
        let plain = |t: &Tensor| match &own {
            None => t.to_device(device),
            Some(own) => t
                .narrow(0, own.start, own.len())?
                .force_contiguous()?
                .to_device(device),
        };
        let mut copy = match weight {
            Q::QTensor(q) => {
                let (all, _) = q.shape().dims2()?;
                let rows: Vec<usize> = own.unwrap_or(0..all).collect();
                Self::from_qtensor(q.rows_on(&rows, device)?)?
            }
            Q::Tensor(t) => Self::wrap(QMatMulInner::Standard(Q::Tensor(plain(t)?))),
            Q::TensorF16(t) => Self::wrap(QMatMulInner::Standard(Q::TensorF16(plain(t)?))),
        };
        if self.card_accumulates_f32 {
            copy.accumulate_in_f32();
        }
        let takes = copy.weight_bytes();
        Ok((copy, takes))
    }

    /// Is the weight held in host memory — a processor layer's?
    pub(crate) fn weight_is_on_the_processor(&self) -> bool {
        use candle_core::quantized::QMatMul as Q;
        let m = match &self.inner {
            QMatMulInner::Standard(m) => m,
            QMatMulInner::FusedSlice { fused, .. } => fused.as_ref(),
        };
        match m {
            Q::QTensor(q) => q.device().is_cpu(),
            Q::Tensor(t) | Q::TensorF16(t) => t.device().is_cpu(),
        }
    }

    /// The device the weight a slice reads lives on; `None` for a plain weight
    /// or a dequantized one.
    fn joined_weight_device(&self) -> Option<Device> {
        match &self.inner {
            QMatMulInner::FusedSlice { fused, .. } => match fused.as_ref() {
                candle_core::quantized::QMatMul::QTensor(q) => Some(q.device()),
                _ => None,
            },
            QMatMulInner::Standard(_) => None,
        }
    }

    /// Whether this and `other` are row slices of ONE weight — a pair the
    /// loader read as one (`split::loader::read_as_one`, #367 (d)).
    pub(crate) fn one_weight_with(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (
                QMatMulInner::FusedSlice { fused: a, .. },
                QMatMulInner::FusedSlice { fused: b, .. },
            ) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Where a weight not yet joined to another is held, if it is quantized.
    fn quantized_weight_device(&self) -> Option<Device> {
        match &self.inner {
            QMatMulInner::Standard(candle_core::quantized::QMatMul::QTensor(q)) => Some(q.device()),
            _ => None,
        }
    }

    fn wrap(inner: QMatMulInner) -> Self {
        Self {
            inner,
            prompt_card: None,
            card_accumulates_f32: false,
        }
    }

    /// Over a plain (already dequantized) weight matrix, `[out, in]`.
    #[cfg(test)]
    pub(crate) fn from_dense(weight: Tensor) -> Self {
        Self::wrap(QMatMulInner::Standard(
            candle_core::quantized::QMatMul::Tensor(weight),
        ))
    }

    /// The quantized weight behind a plain projection; `None` for a
    /// dequantized weight or a slice of a fused one.
    pub(crate) fn quantized_weight(&self) -> Option<&std::sync::Arc<QTensor>> {
        match &self.inner {
            QMatMulInner::Standard(candle_core::quantized::QMatMul::QTensor(q)) => Some(q),
            _ => None,
        }
    }

    /// The plain f32 weight `[out, in]` behind a projection the file kept in
    /// f32 (candle never quantizes one); `None` for any other. What a card's
    /// one-launch kernels read a small f32 weight from (`qwen35::cuda::gates`).
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn dense_f32_weight(&self) -> Option<&Tensor> {
        match &self.inner {
            QMatMulInner::Standard(candle_core::quantized::QMatMul::Tensor(t))
                if t.dtype() == candle_core::DType::F32 =>
            {
                Some(t)
            }
            _ => None,
        }
    }

    /// How many outputs this projection produces — the weight's dim 0.
    pub(crate) fn out_features(&self) -> CandleResult<usize> {
        match &self.inner {
            QMatMulInner::Standard(candle_core::quantized::QMatMul::QTensor(q)) => {
                Ok(q.shape().dims()[0])
            }
            QMatMulInner::Standard(
                candle_core::quantized::QMatMul::Tensor(t)
                | candle_core::quantized::QMatMul::TensorF16(t),
            ) => t.dim(0),
            QMatMulInner::FusedSlice { len, .. } => Ok(*len),
        }
    }

    /// Elements of one token's input and output rows through this projection
    /// — what each token of a prompt chunk costs it in activations (#138 (1e),
    /// [`prompt_bytes_per_token`]). A slice of a fused weight is charged its
    /// own output (the slice copied out) and the input; the fused weight's
    /// whole output, which ONE call computes for every slice
    /// ([`Self::forward_shared`]), is charged once, to the slice at offset 0.
    pub(crate) fn row_elems(&self) -> usize {
        use candle_core::quantized::QMatMul as Q;
        let dims_of = |m: &Q| match m {
            Q::QTensor(q) => q.shape().dims().to_vec(),
            Q::Tensor(t) | Q::TensorF16(t) => t.dims().to_vec(),
        };
        match &self.inner {
            QMatMulInner::Standard(m) => dims_of(m).iter().take(2).sum(),
            QMatMulInner::FusedSlice { fused, offset, len } => {
                let dims = dims_of(fused);
                let (out, input) = (
                    dims.first().copied().unwrap_or(0),
                    dims.get(1).copied().unwrap_or(0),
                );
                input + len + if *offset == 0 { out } else { 0 }
            }
        }
    }

    /// `parts` — projections that read ONE activation — as slices of one
    /// weight holding all their rows, in order ([`QTensor::rows_joined`]), or
    /// `None` where they cannot be joined: fewer than two, a part that is not
    /// a plain quantized weight (a dequantized one, or already a slice), parts
    /// of different types, widths or devices, a part marked for an f32
    /// accumulator, or one weight held twice (Gemma 4's V that IS its K —
    /// joining would keep it twice). Each slice keeps its part's prompt card.
    /// The products are the parts' own: each output row is its weight row's
    /// dot product with the same quantized activation.
    pub(crate) fn joined(parts: &[&Self]) -> CandleResult<Option<Vec<Self>>> {
        if parts.len() < 2 {
            return Ok(None);
        }
        let mut weights = Vec::with_capacity(parts.len());
        for p in parts {
            match p.quantized_weight() {
                Some(w) if !p.card_accumulates_f32 => weights.push(w),
                _ => return Ok(None),
            }
        }
        if weights
            .iter()
            .enumerate()
            .any(|(i, a)| weights[..i].iter().any(|b| std::sync::Arc::ptr_eq(a, b)))
        {
            return Ok(None);
        }
        let first = weights[0];
        let Ok((_, cols)) = first.shape().dims2() else {
            return Ok(None);
        };
        let device = first.device();
        let alike = weights.iter().all(|w| {
            w.dtype() == first.dtype()
                && w.shape().dims2().is_ok_and(|(_, c)| c == cols)
                && w.device().same_device(&device)
        });
        if !alike {
            return Ok(None);
        }
        let refs: Vec<&QTensor> = weights.iter().map(|w| w.as_ref()).collect();
        let fused = Self::make_fused(QTensor::rows_joined(&refs)?)?;
        let mut offset = 0;
        let mut slices = Vec::with_capacity(parts.len());
        for (p, w) in parts.iter().zip(&weights) {
            let rows = w.shape().dims()[0];
            let mut slice = Self::from_fused_slice(fused.clone(), offset, rows);
            slice.prompt_card = p.prompt_card.clone();
            slices.push(slice);
            offset += rows;
        }
        Ok(Some(slices))
    }

    /// Create a shared fused QMatMul that can be used by multiple FusedSlice variants.
    pub(crate) fn make_fused(
        qtensor: QTensor,
    ) -> CandleResult<std::sync::Arc<candle_core::quantized::QMatMul>> {
        let fused = candle_core::quantized::QMatMul::from_qtensor(qtensor)?;
        Ok(std::sync::Arc::new(fused))
    }

    /// Create a QMatMul that slices the output of a shared fused matmul.
    /// Preserves the original quantization quality (no re-quantization).
    pub(crate) fn from_fused_slice(
        fused: std::sync::Arc<candle_core::quantized::QMatMul>,
        offset: usize,
        len: usize,
    ) -> Self {
        Self::wrap(QMatMulInner::FusedSlice { fused, offset, len })
    }

    /// Narrow the weight matrix for tensor parallelism.
    ///
    /// - `dim`: 0 = row-parallel (split input dim), 1 = column-parallel (split output dim)
    /// - `offset`: starting index in the split dimension
    /// - `len`: number of elements in the split dimension
    ///
    /// Dequantizes the quantized weight to f32, narrows, and wraps in a new QMatMul.
    /// The dequantized slice uses more memory per element but the total is smaller
    /// (1/tp_size of the original).
    pub(crate) fn narrow_tp(
        &self,
        dim: usize,
        offset: usize,
        len: usize,
        device: &Device,
    ) -> CandleResult<Self> {
        match &self.inner {
            QMatMulInner::Standard(m) => {
                // Dequantize the weight, narrow, store as f32 Tensor.
                // Weight layout: matmul computes x @ W^T, so W is [out_dim, in_dim].
                // column-parallel (dim=1): split out_dim → narrow dim 0
                // row-parallel (dim=0): split in_dim → narrow dim 1
                let weight_dim = if dim == 1 { 0 } else { 1 };
                let dequant = match m {
                    candle_core::quantized::QMatMul::QTensor(qt) => qt.dequantize(device)?,
                    candle_core::quantized::QMatMul::Tensor(t)
                    | candle_core::quantized::QMatMul::TensorF16(t) => t.clone(),
                };
                let sliced = dequant.narrow(weight_dim, offset, len)?.contiguous()?;
                Ok(Self::wrap(QMatMulInner::Standard(
                    candle_core::quantized::QMatMul::Tensor(sliced),
                )))
            }
            QMatMulInner::FusedSlice {
                fused,
                offset: slice_offset,
                len: slice_len,
            } => {
                let weight_dim = if dim == 1 { 0 } else { 1 };
                let dequant = match fused.as_ref() {
                    candle_core::quantized::QMatMul::QTensor(qt) => qt.dequantize(device)?,
                    candle_core::quantized::QMatMul::Tensor(t)
                    | candle_core::quantized::QMatMul::TensorF16(t) => t.clone(),
                };
                // This slice's own rows first: the caller's offset is into
                // THIS projection, never the fused weight (vLLM's
                // `QKVParallelLinear` shards each of q, k, v within its own
                // range the same way). Cut from the fused weight's first rows,
                // Phi-3's K and V took Q's rows and its up-half the gate's.
                let sliced = dequant
                    .narrow(0, *slice_offset, *slice_len)?
                    .narrow(weight_dim, offset, len)?
                    .contiguous()?;
                Ok(Self::wrap(QMatMulInner::Standard(
                    candle_core::quantized::QMatMul::Tensor(sliced),
                )))
            }
        }
    }

    pub(crate) fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        if let Some(card) = prompt_card_for(self.prompt_card.as_ref(), xs) {
            match Self::on_the_card(card, xs, &[self]) {
                Ok(mut out) => return Ok(out.remove(0)),
                Err(e) => note_projection_stayed_on_the_processor(&e),
            }
        }
        match Self::brought_to_the_processor(xs, &[self])? {
            Some(down) => self.forward_here(&down)?.to_device(xs.device()),
            None => self.forward_here(xs),
        }
    }

    /// [`Self::forward`] for a caller that reads each row's `best` highest
    /// scores alone (`SplitModel::reading_the_best`): those are the same bits,
    /// every other word is told a score below them. The whole product anywhere
    /// but on the processor.
    pub(crate) fn forward_likeliest(&self, xs: &Tensor, best: usize) -> CandleResult<Tensor> {
        match &self.inner {
            QMatMulInner::Standard(weight)
                if xs.device().is_cpu()
                    && self.weight_is_on_the_processor()
                    && prompt_card_for(self.prompt_card.as_ref(), xs).is_none() =>
            {
                weight.forward_likeliest(xs, best)
            }
            _ => self.forward(xs),
        }
    }

    /// `xs` brought down to the processor, where `ws` hold their weights and
    /// `xs` is on a card — a processor layer run on the card for a prompt
    /// ([`LayerOnTheCard`]) whose projection could not follow it there (out
    /// of card memory, or a block under [`PROMPT_ON_CARD_MIN_TOKENS`]).
    /// `None` when `xs` is already where the weights are.
    fn brought_to_the_processor(xs: &Tensor, ws: &[&Self]) -> CandleResult<Option<Tensor>> {
        if xs.device().is_cpu() || !ws.iter().all(|w| w.weight_is_on_the_processor()) {
            return Ok(None);
        }
        xs.to_device(&Device::Cpu).map(Some)
    }

    /// The product on the device that holds the weight — reading the Q8_1
    /// rows the norm that made `xs` wrote, where it did
    /// (`residual_norm::q8_rows`).
    fn forward_here(&self, xs: &Tensor) -> CandleResult<Tensor> {
        crate::inference::residual_norm::q8_rows::with_rows_made_for(xs, || match &self.inner {
            QMatMulInner::Standard(m) => multiplied_alone(xs, m),
            QMatMulInner::FusedSlice { fused, offset, len } => {
                let full = multiplied_alone(xs, fused)?;
                full.narrow(candle_core::D::Minus1, *offset, *len)?
                    .contiguous()
            }
        })
    }

    /// Run several weight matrices against ONE activation, doing the work that
    /// is common to them exactly once.
    ///
    /// Q/K/V share the post-attention-norm hidden state and the FFN's gate/up
    /// share the post-FFN-norm one. Calling `forward` per projection made each
    /// redo that shared work, in two different ways depending on the model:
    ///
    /// - **`Standard`** (llama, qwen, gemma, mistral…): each matmul quantized
    ///   the activation to Q8_1 for itself, so a layer issued **7
    ///   `quantize_q8_1` launches for 7 matmuls when only 4 inputs were
    ///   distinct** — measured 7.05 per layer against 7.04 matmuls. On a
    ///   machine where a decoded token is bound by how often the CPU talks to
    ///   the driver, that is ~11% of its launches. Delegated to candle's
    ///   `forward_shared`, which quantizes once.
    /// - **`FusedSlice`** (Phi-3/3.5/4, whose GGUF ships one fused QKV tensor):
    ///   every projection ran the **whole fused matmul** and then narrowed its
    ///   own slice out, so Q, K and V each computed all three. Here the fused
    ///   matmul runs once and each output is narrowed from it — a third of the
    ///   matmul work these models were doing on that projection.
    ///
    /// Falls back to a plain loop for a mixed or single-weight group, so it is
    /// always correct to call. Returns one tensor per weight, in order — on a
    /// card, a fused weight's outputs as VIEWS of its one product (rows at a
    /// stride, `fast_math::RowView`), which every reader there takes in place
    /// or through candle's own ops; never hand one to an op that needs a
    /// contiguous input without `.contiguous()`.
    pub(crate) fn forward_shared(xs: &Tensor, ws: &[&Self]) -> CandleResult<Vec<Tensor>> {
        Self::forward_shared_as(xs, ws, false)
    }

    /// [`Self::forward_shared`] whose fused weight's shares stay VIEWS of its
    /// one product on the processor too — for a caller whose every reader
    /// takes rows at a stride: `fast_math::silu_mul` (where
    /// `fast_math::processor_rows_in_place` holds) or candle's own ops. A
    /// 512-token prompt's gate|up product is 37 MB on a 1.5B (512 × 17,920
    /// floats) that copying the two shares out read and wrote again, once a
    /// layer, as llama.cpp never does (`ggml_swiglu_split` reads the fused
    /// product's halves by their row stride). A/B `SWARMLLM_FFN_SHARES=copy`.
    pub(crate) fn forward_shared_rows(xs: &Tensor, ws: &[&Self]) -> CandleResult<Vec<Tensor>> {
        static COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let copy =
            *COPY.get_or_init(|| std::env::var("SWARMLLM_FFN_SHARES").as_deref() == Ok("copy"));
        Self::forward_shared_as(xs, ws, !copy)
    }

    fn forward_shared_as(
        xs: &Tensor,
        ws: &[&Self],
        views_on_processor: bool,
    ) -> CandleResult<Vec<Tensor>> {
        let given = ws
            .iter()
            .map(|w| w.prompt_card.as_ref())
            .collect::<Option<Vec<_>>>();
        if let Some(card) = given.and_then(|cards| prompt_card_for(cards.first().copied(), xs)) {
            match Self::on_the_card(card, xs, ws) {
                Ok(out) => return Ok(out),
                Err(e) => note_projection_stayed_on_the_processor(&e),
            }
        }
        match Self::brought_to_the_processor(xs, ws)? {
            // Going back to the card: `to_device` of a view copies its whole
            // storage, so these leave contiguous.
            Some(down) => Self::forward_shared_here(&down, ws, false)?
                .into_iter()
                .map(|t| t.to_device(xs.device()))
                .collect(),
            None => Self::forward_shared_here(xs, ws, views_on_processor),
        }
    }

    /// [`Self::forward_shared`] on the device that holds the weights, reading
    /// the Q8_1 rows the norm that made `xs` wrote, where it did
    /// (`residual_norm::q8_rows`).
    fn forward_shared_here(
        xs: &Tensor,
        ws: &[&Self],
        views_on_processor: bool,
    ) -> CandleResult<Vec<Tensor>> {
        crate::inference::residual_norm::q8_rows::with_rows_made_for(xs, || {
            Self::forward_shared_each(xs, ws, views_on_processor)
        })
    }

    fn forward_shared_each(
        xs: &Tensor,
        ws: &[&Self],
        views_on_processor: bool,
    ) -> CandleResult<Vec<Tensor>> {
        if ws.len() > 1 && share_projection_work() {
            // All slices of the SAME fused weight: compute it once.
            if let QMatMulInner::FusedSlice { fused: first, .. } = &ws[0].inner {
                let all_same = ws.iter().all(|w| match &w.inner {
                    QMatMulInner::FusedSlice { fused, .. } => std::sync::Arc::ptr_eq(fused, first),
                    _ => false,
                });
                if all_same {
                    let full = multiplied_alone(xs, first)?;
                    // On a card each share stays a view of the one product:
                    // its readers take rows at a stride (`fast_math::RowView`
                    // — `heads_first`, `silu_mul`) or are candle's own ops,
                    // which read any layout, so copying each share out
                    // (`ucopy_f32`, 3.5 a layer on a 7B prompt) is saved, as
                    // llama.cpp's `ggml_view_*` of a fused product is read in
                    // place. A one-row share is contiguous either way.
                    // On the processor a share narrower than a `silu_mul` chunk
                    // leaves contiguous: read in place it would be chunked
                    // differently (`fast_math::processor_rows_in_place`).
                    let in_place = |len: usize| {
                        full.device().is_cuda()
                            || (views_on_processor
                                && len >= crate::inference::fast_math::SILU_MUL_CHUNK)
                    };
                    return ws
                        .iter()
                        .map(|w| match &w.inner {
                            QMatMulInner::FusedSlice { offset, len, .. } => {
                                let share = full.narrow(candle_core::D::Minus1, *offset, *len)?;
                                if in_place(*len) {
                                    Ok(share)
                                } else {
                                    share.contiguous()
                                }
                            }
                            // Unreachable: `all_same` established every variant.
                            _ => w.forward_here(xs),
                        })
                        .collect();
                }
            }
            // All standard: let candle quantize the activation once.
            let inners: Option<Vec<&candle_core::quantized::QMatMul>> = ws
                .iter()
                .map(|w| match &w.inner {
                    QMatMulInner::Standard(m) => Some(m),
                    _ => None,
                })
                .collect();
            if let Some(inners) = inners {
                return multiplied(xs, &inners);
            }
        }
        ws.iter().map(|w| w.forward_here(xs)).collect()
    }

    /// The products of `ws` against `xs`, multiplied on `card`: each weight
    /// copied there for this call (a fused weight once, however many slices
    /// read it), `xs` copied once, the products brought back to `xs`'s device.
    /// llama.cpp's op offload of a RAM-held weight (#138 (1b)); its pinned
    /// host memory buys nothing on a card whose link a pageable copy already
    /// fills (`~/swarmllm-138b/bench.sh`, 6.5 of 6.7 GB/s).
    pub(crate) fn on_the_card(
        card: &Device,
        xs: &Tensor,
        ws: &[&Self],
    ) -> CandleResult<Vec<Tensor>> {
        let (copies, x) =
            crate::inference::prof::timed!(P::WeightsToCard, Self::copied_to(card, xs, ws))?;
        let refs: Vec<&Self> = copies.iter().collect();
        // A share of one product is copied out first: `to_device` of a view
        // copies its whole storage.
        Self::forward_shared_here(&x, &refs, false)?
            .into_iter()
            .map(|t| t.contiguous()?.to_device(xs.device()))
            .collect()
    }

    /// The copies [`Self::on_the_card`] multiplies: each of `ws` on `card` (a
    /// fused weight once), and `xs` there.
    fn copied_to(card: &Device, xs: &Tensor, ws: &[&Self]) -> CandleResult<(Vec<Self>, Tensor)> {
        Ok((Self::weights_copied_to(card, ws)?, sent_to_card(xs, card)?))
    }

    /// Each of `ws` copied to `card` for a prompt chunk, a fused weight once
    /// however many of its slices are in `ws`.
    fn weights_copied_to(card: &Device, ws: &[&Self]) -> CandleResult<Vec<Self>> {
        type Fused = std::sync::Arc<candle_core::quantized::QMatMul>;
        let mut fused_copies: Vec<(*const candle_core::quantized::QMatMul, Fused)> = Vec::new();
        let mut copies = Vec::with_capacity(ws.len());
        for w in ws {
            let inner = match &w.inner {
                QMatMulInner::Standard(m) => QMatMulInner::Standard(w.weight_on(card, m)?),
                QMatMulInner::FusedSlice { fused, offset, len } => {
                    let key = std::sync::Arc::as_ptr(fused);
                    let on_card = match fused_copies.iter().find(|(k, _)| *k == key) {
                        Some((_, c)) => c.clone(),
                        None => {
                            let c = std::sync::Arc::new(w.weight_on(card, fused)?);
                            fused_copies.push((key, c.clone()));
                            c
                        }
                    };
                    QMatMulInner::FusedSlice {
                        fused: on_card,
                        offset: *offset,
                        len: *len,
                    }
                }
            };
            copies.push(Self::wrap(inner));
        }
        Ok(copies)
    }

    /// `m` copied to `card`, keeping the f32 accumulator this projection was
    /// marked for.
    fn weight_on(
        &self,
        card: &Device,
        m: &candle_core::quantized::QMatMul,
    ) -> CandleResult<candle_core::quantized::QMatMul> {
        use candle_core::quantized::QMatMul as Q;
        let mut copy = match m {
            Q::QTensor(q) => {
                note_how_prompt_copies_run(card);
                PROMPT_WEIGHT_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Q::QTensor(std::sync::Arc::new(
                    q.copied_to(card, prompt_copies_run_beside())?,
                ))
            }
            Q::Tensor(t) => Q::Tensor(sent_to_card(t, card)?),
            Q::TensorF16(t) => Q::TensorF16(sent_to_card(t, card)?),
        };
        if self.card_accumulates_f32 {
            copy.accumulate_in_f32();
        }
        Ok(copy)
    }
}

// ── MLP / FFN ──

#[derive(Debug, Clone)]
pub(crate) struct Mlp {
    /// Gate projection (optional — absent in Starcoder2 which uses a 2-layer MLP).
    /// When present: output = act(gate(x)) * up(x) → down (GLU-style).
    /// When absent: output = act(up(x)) → down (simple MLP).
    pub(crate) ffn_gate: Option<QMatMul>,
    pub(crate) ffn_down: QMatMul,
    pub(crate) ffn_up: QMatMul,
    pub(crate) activation: Activation,
}

/// Peak MLP intermediate elements to keep live at once, matching
/// [`ATTN_SCORE_BUDGET_ELEMS`]. 16 Mi elements = 64 MiB per temporary.
///
/// The feed-forward block holds `up` and `gate` — each
/// `[tokens, intermediate]` — plus their product, all live at the same moment.
/// At 5021 tokens and Gemma 2's 9216-wide intermediate that is ~185 MiB each,
/// so roughly 700 MiB peak on top of a resident model. Reported live
/// 2026-08-02 on a 6 GB card: the model loaded at 2829 MiB and the first long
/// prompt died in `mlp:`.
const MLP_INTERMEDIATE_BUDGET_ELEMS: usize = 16 * 1024 * 1024;

/// Token count below which blocking is skipped entirely.
///
/// A decoded token and a short prefill already fit — both take exactly the path
/// they always did.
const MLP_MIN_TOKENS_TO_BLOCK: usize = 512;

/// Most tokens a card's stacked experts always run through `moe_gemm_gguf`'s
/// one-row kernel: a decoded token or a speculative check a graph may carry.
/// Wider forwards take [`expert_kernel`]'s choice.
pub(crate) const MOE_CARD_ONE_ROW_MAX_TOKENS: usize = 8;

/// (token, expert) pairs the processor's experts run per region
/// (`MoeFfn::experts_in_one_region`), in whole tokens: 512 tokens of a top-8
/// model. It bounds the region's temporaries — ~120 MB on Qwen3-30B-A3B —
/// while every chosen expert still meets ~32 tokens per weight read.
const MOE_PAIRS_PER_REGION: usize = 4096;

/// Fewest (token, expert) pairs whose host-side work (activation, transposes,
/// the sum) is split across threads; a decoded token's 8 are not worth a fork.
const MOE_PAIRS_TO_SPLIT_HOST_WORK: usize = 64;

impl Mlp {
    /// Feed-forward block.
    ///
    /// Long inputs are processed in blocks of tokens to bound peak memory — see
    /// [`MLP_INTERMEDIATE_BUDGET_ELEMS`]. **Each token receives exactly the same
    /// computation, not an approximation of it**: every operation here is
    /// pointwise across tokens (two projections, an activation, a product, a
    /// third projection), so row `i` of the output depends only on row `i` of
    /// the input. Splitting the token axis merely materialises fewer rows at
    /// once. No online rescaling is involved.
    ///
    /// On CPU that is bit-for-bit identical, asserted at 0.0 max abs diff in
    /// `blocked_mlp_tests`. **On GPU it is not guaranteed to be bit-identical**:
    /// cuBLAS selects a kernel from the problem shape, so changing the row count
    /// can change the order the inner dimension is accumulated in. Measured at
    /// 2.3e-4 relative on an RTX 3070 (`cuda_mlp_memory_probe`) — float
    /// reassociation, orders of magnitude below the error the model's own
    /// quantisation already carries. Do not "fix" this by forcing one kernel;
    /// the arithmetic per token is already correct.
    ///
    /// Chunked prefill does NOT make this redundant. It bounds tokens only on
    /// the local generate path; a node serving a pipeline segment goes through
    /// `handle_forward`, which has no chunking — and a single machine holding a
    /// whole model is served as a one-segment pipeline, which is why this was
    /// reachable without any second machine involved.
    pub(crate) fn forward(
        &self,
        xs: &Tensor,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        self.forward_with_budget(xs, lora, MLP_INTERMEDIATE_BUDGET_ELEMS)
    }

    /// [`Mlp::forward`] with the memory budget injected, so a test can force the
    /// blocked path without allocating the hundreds of megabytes the real
    /// budget would require to exceed.
    fn forward_with_budget(
        &self,
        xs: &Tensor,
        lora: Option<(&LoraAdapter, usize)>,
        budget_elems: usize,
    ) -> CandleResult<Tensor> {
        // Token axis is the second-to-last dim for both [b, seq, hidden] and
        // [seq, hidden] inputs.
        let rank = xs.rank();
        if rank < 2 {
            return self.forward_block(xs, lora);
        }
        let token_dim = rank - 2;
        let tokens = xs.dim(token_dim)?;
        // The card this feed-forward's weights are copied to for `xs` — a
        // prompt chunk of 32 tokens or more on a processor-held layer read on
        // the card — and whether its blocks are cut small (#209 step 2).
        let card = self.card_copying_for(xs, lora.is_some());
        let small = card.is_some() && copied_ffn_blocks_small();
        let block = if tokens < MLP_MIN_TOKENS_TO_BLOCK {
            tokens
        } else {
            self.token_block(tokens, budget_elems, small)?
        };
        // Cut small, a copied feed-forward reads ANY chunk — one block or a
        // short one — on its one copy, so every forward the chunk sizer
        // measures holds gate|up and down at once, as the forwards predicted
        // from it do: copied for each projection's own product alone they never
        // met, ~58 MB less on the 14B. Under the A/B only a cut chunk shares
        // a copy (step 1 alone).
        let copied = card
            .filter(|_| small || block < tokens)
            .and_then(|card| self.copied_for_blocks(card));
        let mlp = copied.as_ref().unwrap_or(self);
        if block >= tokens {
            return mlp.forward_block(xs, lora);
        }

        let mut parts: Vec<Tensor> = Vec::with_capacity(tokens.div_ceil(block));
        let mut start = 0usize;
        while start < tokens {
            let len = block.min(tokens - start);
            // Narrowing yields a strided view; the projections' matmul rejects
            // those on some backends, and a block is only a few MiB.
            let slice = xs.narrow(token_dim, start, len)?.contiguous()?;
            parts.push(mlp.forward_block(&slice, lora)?);
            start += len;
        }
        Tensor::cat(&parts, token_dim)
    }

    /// The tokens one block of a `tokens`-long chunk holds: the budget's
    /// block, cut to [`Self::copied_block_tokens`] where the weights are
    /// copied and blocks are cut `small` — its blocks then read ONE copy, so a
    /// block costs only its launches and the chunk's further tokens cost the
    /// card only their narrow rows (#209 step 2).
    fn token_block(&self, tokens: usize, budget_elems: usize, small: bool) -> CandleResult<usize> {
        // Read the intermediate width off the weight instead of assuming an
        // expansion ratio — it varies from ~2.7x to ~8x of hidden across
        // architectures, and a guess would either under-bound (defeating the
        // fix) or over-block (needless launches). It was measured with a
        // one-token projection until 2026-10-13: on a split's processor layer
        // that one row stays on the processor (under the 32 the card takes), a
        // product per layer per long chunk — 0.26 s of a 14B's 2.8 s forward.
        let intermediate = self.ffn_up.out_features()?;
        let block = budget_elems
            .checked_div(intermediate)
            .map_or(tokens, |b| b.clamp(1, tokens));
        Ok(
            match small.then(|| Self::copied_block_tokens(intermediate, budget_elems)) {
                Some(Some(cut)) => block.min(cut),
                _ => block,
            },
        )
    }

    /// The card this feed-forward's weights are copied to for `xs`: every
    /// projection processor-held and given the card `xs` is already on — a
    /// processor-held layer read on the card ([`LayerOnTheCard`]). `None` where
    /// they are held on the card, `xs` is on the processor, or an adapter reads
    /// them.
    fn card_copying_for<'a>(&'a self, xs: &Tensor, adapter: bool) -> Option<&'a Device> {
        if adapter || xs.device().is_cpu() {
            return None;
        }
        let card = prompt_card_for(self.ffn_up.prompt_card.as_ref(), xs)?;
        let all_copied_here = self.projections().iter().all(|w| {
            w.weight_is_on_the_processor()
                && w.prompt_card.as_ref().is_some_and(|c| c.same_device(card))
        });
        all_copied_here.then_some(card)
    }

    /// Gate (where there is one), up and down, in that order.
    fn projections(&self) -> Vec<&QMatMul> {
        self.ffn_gate
            .iter()
            .chain([&self.ffn_up, &self.ffn_down])
            .collect()
    }

    /// The token block a feed-forward `intermediate` wide is read in when its
    /// weights are copied to the card for a prompt chunk and its blocks share
    /// that copy (#209 step 2): [`COPIED_FFN_BLOCK_TOKENS`], or the budget's
    /// block where that is smaller. `None` where blocks are not cut small (the
    /// A/B, or one copy a block). The ONE answer for the forward
    /// ([`Self::forward_with_budget`]) and the chunk slope
    /// ([`prompt_bytes_per_token`]), so the bytes a chunk is sized by are the
    /// rows its blocks hold.
    fn copied_block_tokens(intermediate: usize, budget_elems: usize) -> Option<usize> {
        if !copied_ffn_blocks_small() {
            return None;
        }
        Some(
            budget_elems
                .checked_div(intermediate)
                .map_or(COPIED_FFN_BLOCK_TOKENS, |b| {
                    b.clamp(1, COPIED_FFN_BLOCK_TOKENS)
                }),
        )
    }

    /// [`Self::copied_block_tokens`] for this feed-forward where the loader
    /// gave every projection a card to copy its weight to
    /// ([`let_processor_layers_read_prompts_on`]), at the forward's own budget —
    /// what the chunk slope reads ([`prompt_bytes_per_token`]).
    fn copied_block(&self) -> Option<usize> {
        let given = self
            .projections()
            .iter()
            .all(|w| w.weight_is_on_the_processor() && w.prompt_card.is_some());
        if !given {
            return None;
        }
        Self::copied_block_tokens(
            self.ffn_up.out_features().ok()?,
            MLP_INTERMEDIATE_BUDGET_ELEMS,
        )
    }

    /// This feed-forward with its weights copied ONCE to `card`
    /// ([`Self::card_copying_for`]), for a prompt chunk of at least
    /// `MLP_MIN_TOKENS_TO_BLOCK` tokens, read in one or more token blocks.
    /// `None` under `SWARMLLM_FFN_BLOCK_COPIES=each` or when the copy fails
    /// (each block then copies, or stays, as before).
    /// Each block's projections copied their weights again before (#209): the
    /// 14B's 1,806-token forward moved its gate|up and down twice, ~3 GB.
    /// Prior art: llama.cpp copies a RAM-held weight once per ubatch, and a
    /// ubatch is never cut again inside the op (`ggml_backend_sched`, read at
    /// `4b1a27f`); a block here is that cut, so it must share the copy.
    fn copied_for_blocks(&self, card: &Device) -> Option<Self> {
        let one_copy = ffn_blocks_share_one_copy();
        note_how_ffn_blocks_copy(one_copy);
        if !one_copy {
            return None;
        }
        let ws = self.projections();
        let copies =
            crate::inference::prof::timed!(P::WeightsToCard, QMatMul::weights_copied_to(card, &ws));
        let mut copies = match copies {
            Ok(c) => c.into_iter(),
            // Not a fallback to the processor: each projection then copies its
            // own weight for its product, one weight on the card at a time, and
            // only a refusal THERE counts (`note_projection_stayed_on_the_processor`,
            // which keeps chunks at 512 for a while, `prompt_card_hold`).
            Err(e) => {
                note_ffn_copy_refused(&e);
                return None;
            }
        };
        let mut on_card = self.clone();
        if on_card.ffn_gate.is_some() {
            on_card.ffn_gate = copies.next();
        }
        on_card.ffn_up = copies.next()?;
        on_card.ffn_down = copies.next()?;
        Some(on_card)
    }

    /// One block's worth of the feed-forward computation — the whole thing when
    /// the input is short enough not to need splitting.
    fn forward_block(
        &self,
        xs: &Tensor,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        // `up` and `gate` are two matmuls against the SAME `xs`, so they are
        // issued together and the activation is quantized once instead of
        // twice — one fewer GPU launch per layer on the quantized CUDA path.
        // LoRA is applied afterwards, per projection, exactly as before; it
        // must stay OUTSIDE the shared call, because its own matmuls do not
        // share this activation.
        let (mut up, mut pre_gate) = crate::inference::prof::timed!(P::FfnUpGate, {
            match self.ffn_gate {
                Some(ref ffn_gate) => {
                    // SiLU's and GELU's readers take the shares in place; gpt-oss's
                    // and an adapter's are handed them contiguous, as before.
                    let mut out = if matches!(self.activation, Activation::SiLU | Activation::Gelu)
                        && lora.is_none()
                    {
                        QMatMul::forward_shared_rows(xs, &[&self.ffn_up, ffn_gate])?
                    } else {
                        QMatMul::forward_shared(xs, &[&self.ffn_up, ffn_gate])?
                    };
                    let gate = out.pop().expect("forward_shared returns one per weight");
                    let up = out.pop().expect("forward_shared returns one per weight");
                    CandleResult::Ok((up, Some(gate)))
                }
                None => CandleResult::Ok((self.ffn_up.forward(xs)?, None)),
            }
        })?;

        if let Some((adapter, abs_layer)) = lora {
            let key_up = format!("blk.{abs_layer}.ffn_up");
            if let Some(lw) = adapter.weights.get(&key_up) {
                up = crate::model::lora::apply_lora(
                    &up,
                    xs,
                    lw,
                    adapter.metadata.alpha,
                    adapter.metadata.rank,
                )
                .map_err(|e| candle_core::Error::Msg(format!("LoRA ffn_up: {e}")))?;
            }
        }

        // GLU-style (gate present): act(gate(x)) * up(x)
        // Simple MLP (no gate): act(up(x))
        let combined = if let Some(mut gate) = pre_gate.take() {
            if let Some((adapter, abs_layer)) = lora {
                let key_gate = format!("blk.{abs_layer}.ffn_gate");
                if let Some(lw) = adapter.weights.get(&key_gate) {
                    gate = crate::model::lora::apply_lora(
                        &gate,
                        xs,
                        lw,
                        adapter.metadata.alpha,
                        adapter.metadata.rank,
                    )
                    .map_err(|e| candle_core::Error::Msg(format!("LoRA ffn_gate: {e}")))?;
                }
            }
            let __act_t = std::time::Instant::now();
            // SiLU × up as one fused, vectorised pass on the CPU (see
            // `fast_math::silu_mul`); two candle ops and two temporaries before.
            let __prod = match self.activation {
                Activation::SiLU => crate::inference::fast_math::silu_mul(&gate, &up)?,
                Activation::Gelu => crate::inference::fast_math::gelu_mul(&gate, &up)?,
                Activation::SwigluOai => crate::inference::fast_math::swiglu_oai_mul(&gate, &up)?,
                Activation::Situ => crate::inference::fast_math::situ_mul(&gate, &up)?,
            };
            crate::inference::prof::add(P::FfnAct, __act_t.elapsed().as_nanos() as u64);
            __prod
        } else {
            // No gate — simple activation on up projection
            match self.activation {
                Activation::SiLU => candle_nn::ops::silu(&up)?,
                Activation::Gelu => up.gelu()?,
                // llama.cpp aborts here too (`LLM_FFN_SWIGLU_OAI_MOE` with no
                // gate): the activation is defined on a gate and an `up`.
                Activation::SwigluOai | Activation::Situ => candle_core::bail!(
                    "{:?} needs a gate projection, and this layer has none",
                    self.activation
                ),
            }
        };

        let mut down =
            crate::inference::prof::timed!(P::FfnDown, self.ffn_down.forward(&combined))?;
        if let Some((adapter, abs_layer)) = lora {
            let key_down = format!("blk.{abs_layer}.ffn_down");
            if let Some(lw) = adapter.weights.get(&key_down) {
                down = crate::model::lora::apply_lora(
                    &down,
                    &combined,
                    lw,
                    adapter.metadata.alpha,
                    adapter.metadata.rank,
                )
                .map_err(|e| candle_core::Error::Msg(format!("LoRA ffn_down: {e}")))?;
            }
        }
        Ok(down)
    }
}

// ── MLA (Multi-head Latent Attention) for DeepSeek-V2/V3 ──

/// MLA (Multi-head Latent Attention) weights for DeepSeek-V2/V3.
///
/// Q path: x → q_a → q_a_norm → q_b → reshape → split(q_nope, q_rope) → RoPE(q_rope)
/// KV path: x → kv_a → split(c_kv, k_rope_raw) → RoPE(k_rope_raw);
///          c_kv → kv_a_norm → kv_b → reshape → split(k_nope, v)
///          k = concat(k_nope, k_rope) expanded per head
/// Attention: standard matmul with full K,V stored in KV cache
#[derive(Debug, Clone)]
pub(crate) struct MlaWeights {
    // Q path
    pub(crate) q_a: QMatMul, // hidden → q_lora_rank
    pub(crate) q_a_norm: RmsNorm,
    pub(crate) q_b: QMatMul, // q_lora_rank → n_head * key_length
    // KV path
    pub(crate) kv_a: QMatMul, // hidden → kv_lora_rank + rope_dim
    pub(crate) kv_a_norm: RmsNorm,
    pub(crate) kv_b: QMatMul, // kv_lora_rank → n_head * (key_length - rope_dim + value_length)
    pub(crate) output: QMatMul, // n_head * value_length → hidden
    // Dimensions
    pub(crate) n_head: usize,
    pub(crate) key_length: usize, // per-head total key dim (nope + rope)
    pub(crate) value_length: usize, // per-head value dim
    pub(crate) kv_lora_rank: usize,
    pub(crate) rope_dim: usize, // how many dims of key_length are rotary
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
}

impl MlaWeights {
    /// Apply INTERLEAVED RoPE to a tensor in BHSD layout.
    ///
    /// MLA is DeepSeek-2's attention, and llama.cpp rotates its `q_pe`/`k_pe`
    /// with `LLAMA_ROPE_TYPE_NORM` — interleaved pairs, which is what HF's
    /// DeepSeek-V2 computes too (it reshapes `q_pe` to pairs before
    /// `rotate_half`). This called the contiguous NeoX kernel, bypassing
    /// `ModelArch::use_rope_contiguous` entirely (FUTURE_WORK #96). ⚠ Matched
    /// to the reference, not run here: no DeepSeek-2 model is on the fleet.
    fn apply_rope(&self, x: &Tensor, index_pos: usize) -> CandleResult<Tensor> {
        let (_b_sz, _n_head, seq_len, _dim) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope_i(&x.contiguous()?, &cos, &sin)
    }

    /// MLA forward pass.
    ///
    /// Decompresses Q and KV via low-rank projections, applies RoPE to the
    /// rotary portions, stores full K/V in the KV cache, runs standard
    /// attention, and projects the output.
    pub(crate) fn forward_mla(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        kv_cache: &mut Option<LayerKv>,
        max_seq_len: usize,
        kv_reserve: usize,
    ) -> CandleResult<Tensor> {
        let (b_sz, seq_len, _hidden) = x.dims3()?;
        let nope_dim = self.key_length - self.rope_dim;

        // ── Q path ──
        let q_compressed = self.q_a.forward(x)?; // [b, s, q_lora_rank]
        let q_compressed = self.q_a_norm.forward(&q_compressed)?;
        let q_full = self.q_b.forward(&q_compressed)?; // [b, s, n_head * key_length]
        let q_full = q_full.reshape((b_sz, seq_len, self.n_head, self.key_length))?;
        // Split into nope and rope parts
        let q_nope = q_full.narrow(3, 0, nope_dim)?; // [b, s, n_head, nope_dim]
        let q_rope = q_full.narrow(3, nope_dim, self.rope_dim)?; // [b, s, n_head, rope_dim]
                                                                 // Apply RoPE to q_rope (needs BHSD)
        let q_rope = q_rope.transpose(1, 2)?.contiguous()?;
        let q_rope = self.apply_rope(&q_rope, index_pos)?;
        let q_rope = q_rope.transpose(1, 2)?; // back to [b, s, n_head, rope_dim]
        let q_nope = q_nope.contiguous()?;
        let q_rope = q_rope.contiguous()?;
        // Concat: q = [q_nope, q_rope]
        let q = Tensor::cat(&[&q_nope, &q_rope], 3)?; // [b, s, n_head, key_length]
        let q = q.transpose(1, 2)?.contiguous()?; // BHSD [b, n_head, s, key_length]

        // ── KV path ──
        let kv_compressed = self.kv_a.forward(x)?; // [b, s, kv_lora_rank + rope_dim]
                                                   // Split into c_kv latent and k_rope_raw (narrow produces non-contiguous views)
        let c_kv = kv_compressed
            .narrow(2, 0, self.kv_lora_rank)?
            .contiguous()?;
        let k_rope_raw = kv_compressed
            .narrow(2, self.kv_lora_rank, self.rope_dim)?
            .contiguous()?;
        // Apply RoPE to k_rope_raw: reshape to [b, s, 1, rope_dim] → BHSD → rope → back
        let k_rope = k_rope_raw
            .reshape((b_sz, seq_len, 1, self.rope_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k_rope = self.apply_rope(&k_rope, index_pos)?; // [b, 1, s, rope_dim]
                                                           // Expand k_rope to all heads: [b, n_head, s, rope_dim]
        let k_rope = k_rope
            .broadcast_as((b_sz, self.n_head, seq_len, self.rope_dim))?
            .contiguous()?;

        // Decompress KV latent
        let c_kv_normed = self.kv_a_norm.forward(&c_kv)?;
        let kv_decompressed = self.kv_b.forward(&c_kv_normed)?;
        // kv_decompressed: [b, s, n_head * (nope_dim + value_length)]
        let kv_per_head = nope_dim + self.value_length;
        let kv_full = kv_decompressed.reshape((b_sz, seq_len, self.n_head, kv_per_head))?;
        let k_nope = kv_full.narrow(3, 0, nope_dim)?;
        let v = kv_full.narrow(3, nope_dim, self.value_length)?;

        // k = concat(k_nope, k_rope) per head → BHSD
        let k_nope = k_nope.transpose(1, 2)?.contiguous()?; // [b, n_head, s, nope_dim]
        let k = Tensor::cat(&[&k_nope, &k_rope], 3)?; // [b, n_head, s, key_length]

        let v = v.transpose(1, 2)?.contiguous()?; // [b, n_head, s, value_length]

        // ── KV cache ──
        let __kv_t = std::time::Instant::now();
        // MLA reconstructs K per head, with K and V of different widths, so
        // its attention is the matmul path over an f32 cache — never the half
        // cache, never a mirror.
        let (k, v) = append_to_cache(
            kv_cache,
            &k,
            &v,
            index_pos,
            kv_storage(
                x.device().is_cuda(),
                KvAttention::Mla,
                self.n_head,
                self.n_head,
                self.key_length,
            ),
            max_seq_len,
            kv_reserve,
            None,
        )?;
        crate::inference::prof::add(P::KvCache, __kv_t.elapsed().as_nanos() as u64);

        // ── Attention ──
        // MLA has asymmetric K/V dimensions (key_length != value_length), so
        // CPU flash attention (which assumes uniform head_dim) cannot be used.
        // Use standard matmul attention which handles this correctly.
        let y = standard_attention(
            &q,
            &k,
            &v,
            mask,
            self.key_length,
            self.n_head,
            self.n_head, // MLA: n_kv_head == n_head (full K/V per head)
            None,        // no softcap for DeepSeek
            0,           // no window: the keys start at position 0
            None,        // no sinks for DeepSeek
        )?;

        // y: [b, n_head, s, key_length] but we need [b, n_head, s, value_length]
        // run_attention returns [b, n_head, s, head_dim_of_v] which is value_length
        // Reshape: [b, n_head, s, value_length] → [b, s, n_head * value_length]
        let y = y
            .transpose(1, 2)?
            .reshape(&[b_sz, seq_len, self.n_head * self.value_length])?;
        self.output.forward(&y)
    }
}

// ── MoE FFN for DeepSeek-V2/V3 ──

/// Gating function applied to raw router logits before top-k selection.
///
/// - `Softmax` — softmax over all experts (Mixtral, Qwen3-MoE, DeepSeek-V2
///   default, Llama 4). This is the historical default.
/// - `Sigmoid` — element-wise sigmoid (DeepSeek-V3 routed-experts gate).
///   Scores are independent per expert; no `Σ = 1` constraint pre-topk.
///
/// Maps from GGUF `{arch}.expert_gating_func` (uint, 1 = softmax, 2 =
/// sigmoid; matches llama.cpp's enum). Missing key → `Softmax`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum MoeGatingFunc {
    #[default]
    Softmax,
    Sigmoid,
}

/// R132: MoE router policy. Combines the gating function with whether the
/// top-k weights are renormalized to sum to 1. Default = Softmax + renorm
/// (Mixtral / Qwen3-MoE with `norm_topk_prob=true` / DeepSeek-V3 default).
///
/// Non-default combinations:
/// - `Softmax + renormalize=false`: DeepSeek-V2 strict spec — top-k weights
///   sum to less than 1.
/// - `Sigmoid + renormalize=true`: DeepSeek-V3 with weights normalization
///   on (the GGUF metadata key controls this independently of the gating
///   function).
/// - `Sigmoid + renormalize=false`: rare; sigmoid scores used directly.
///
/// Sourced from GGUF metadata: `{arch}.expert_gating_func` (uint) +
/// `{arch}.expert_weights_norm` (bool) + `{arch}.expert_weights_scale`; what a
/// missing key means is per family (`split::loader`'s `moe_gating_by_default`,
/// `moe_renormalizes_by_default`, `moe_weights_scale`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeRoutingConfig {
    pub(crate) gating_func: MoeGatingFunc,
    pub(crate) renormalize_weights: bool,
    /// Scale each routed expert's INPUT by its weight instead of its output —
    /// Llama 4, llama.cpp `build_moe_ffn`'s `weight_before_ffn`. An expert is
    /// nonlinear, so `f(w·x)` and `w·f(x)` are two different models.
    pub(crate) weight_before_ffn: bool,
    /// What every routed expert's weight is multiplied by once chosen and
    /// renormalised — HF's `routed_scaling_factor`, the GGUF's
    /// `{arch}.expert_weights_scale` (GLM-4.5: 2.5; DeepSeek-V3: 2.5). The
    /// loader folds it into the layer's per-expert output scale
    /// ([`MoeFfn::expert_scales`]), the one figure every routing path
    /// multiplies its picked weights by; 1.0 is none.
    pub(crate) weights_scale: f32,
}

impl Default for MoeRoutingConfig {
    fn default() -> Self {
        Self {
            gating_func: MoeGatingFunc::Softmax,
            renormalize_weights: true,
            weight_before_ffn: false,
            weights_scale: 1.0,
        }
    }
}

/// One routed expert's gated feed-forward ([`MoeFfn::activation`]), held as the
/// model stores it.
///
/// **Quantized, never dequantized at load.** The experts ARE a mixture-of-
/// experts model's size: Qwen3-30B-A3B is ~29B parameters of experts against
/// ~1B of everything else, so the old stacked f32 tensors made a 11 GB Q2_K file
/// need ~116 GB to load — every MoE family here was unloadable at any real size,
/// and the capacity planner, which sizes by bytes on disk, could not see it.
/// Each expert is its own slice of the GGUF's stacked tensor
/// (`split::loader::load_routed_experts`), multiplied by `QMatMul` as a dense
/// layer is — which is also how llama.cpp runs them (`mul_mat_id`).
#[derive(Debug, Clone)]
pub(crate) struct ExpertFfn {
    pub(crate) gate: QMatMul, // [intermediate, hidden]
    pub(crate) up: QMatMul,   // [intermediate, hidden]
    pub(crate) down: QMatMul, // [hidden, intermediate]
}

impl ExpertFfn {
    /// Every expert of three stacked `[n_experts, out, in]` tensors, as plain
    /// matrices. For tests and for any producer already holding f32 weights;
    /// the loader slices the quantized bytes instead.
    #[cfg(test)]
    pub(crate) fn from_stacked(
        gate: &Tensor,
        up: &Tensor,
        down: &Tensor,
    ) -> CandleResult<Vec<Self>> {
        (0..gate.dim(0)?)
            .map(|e| {
                Ok(Self {
                    gate: QMatMul::from_dense(gate.get(e)?),
                    up: QMatMul::from_dense(up.get(e)?),
                    down: QMatMul::from_dense(down.get(e)?),
                })
            })
            .collect()
    }
}

/// Mixture-of-Experts FFN (DeepSeek-V2/V3, Llama 4, Qwen2/Qwen3-MoE, Qwen 3.5,
/// Gemma 4).
///
/// Router selects top-k experts per token, runs its gated FFN for each,
/// and sums the weighted outputs. Shared experts (always active) are added.
#[derive(Debug, Clone)]
pub(crate) struct MoeFfn {
    pub(crate) gate: Tensor, // router weights: [n_experts, hidden] (dequantized)
    /// The routed experts, in router order — `experts[i]` answers router row `i`.
    /// Empty when the layer holds them [`Self::stacked`] instead.
    pub(crate) experts: Vec<ExpertFfn>,
    /// The routed experts as the file stacks them, on a card — set instead of
    /// [`Self::experts`] where [`StackedExperts::fit`] says so.
    pub(crate) stacked: Option<StackedExperts>,
    /// The card a processor-held layer sends a prompt's experts to — the card
    /// its model's other layers run on, set after load by
    /// [`let_processor_layers_read_prompts_on`]. `None` on a card layer, on a
    /// model with no card, and where the card kernel cannot read the experts.
    pub(crate) prompt_card: Option<Device>,
    /// A card layer whose experts stay in system memory, with the ones it used
    /// lately in slots on the card ([`moe_bank::ExpertBank`], #366 (5)): a
    /// short forward reads every expert from the card through it, and
    /// [`Self::experts`] — views of the same pinned memory — answer the rest.
    pub(crate) bank: Option<std::sync::Arc<moe_bank::ExpertBank>>,
    // Shared experts (always active, optional)
    pub(crate) shared_gate: Option<QMatMul>,
    pub(crate) shared_down: Option<QMatMul>,
    pub(crate) shared_up: Option<QMatMul>,
    /// A per-token gate on the shared expert's output, `[hidden]`: the shared
    /// expert is scaled by `sigmoid(x · w)` before it is added (Qwen2-MoE's
    /// `ffn_gate_inp_shexp`, llama.cpp `qwen2moe.cpp`). `None` adds it ungated,
    /// as Llama 4 and DeepSeek do.
    pub(crate) shared_gate_inp: Option<Tensor>,
    pub(crate) n_experts_used: usize, // top-k
    /// R132: per-architecture routing policy (gating function + weight
    /// normalization). Defaults to softmax + renormalize — the historical
    /// behaviour that matches Mixtral / Qwen3-MoE / Llama 4 / DeepSeek-V3
    /// default. Differentiates DeepSeek-V2 strict (no renorm) and
    /// DeepSeek-V3 sigmoid gating.
    pub(crate) routing: MoeRoutingConfig,
    /// The routed experts' gated activation: SiLU everywhere but Gemma 4,
    /// whose experts are GELU-gated as its dense layers are (llama.cpp
    /// `gemma4.cpp`, `LLM_FFN_GELU`). A shared expert stays SiLU.
    pub(crate) activation: Activation,
    /// Each expert's output scale (`ffn_down_exps.scale`, Gemma 4), folded
    /// into a token's routing weight for that expert — llama.cpp multiplies
    /// the expert's down projection by it before the routing weight
    /// (`build_moe_ffn`'s `down_exps_s`), the same product. `None`: unscaled.
    pub(crate) expert_scales: Option<ExpertScales>,
    /// Each expert's scale on its gate AND up outputs, before the activation
    /// (Inkling 2's `ffn_gate_up_exps.scale`; llama.cpp `build_moe_ffn`'s
    /// `up_exps_s` on a fused stack). Unlike [`Self::expert_scales`] no later
    /// figure can carry it: every path multiplies by it where it would add
    /// [`Self::expert_biases`]. `None`: unscaled.
    pub(crate) gate_up_scales: Option<Box<ExpertScales>>,
    /// A per-expert bias added to each expert's GATED score to CHOOSE the
    /// experts, never to weigh them — DeepSeek-V3's and GLM-4.5's
    /// `exp_probs_b` (llama.cpp `build_moe_ffn`: "leave probs unbiased as it's
    /// later used to get expert weights"). One figure per expert on the host
    /// and on the layer's device, carried as [`Self::expert_scales`] is.
    /// `None`: the gated score alone chooses.
    pub(crate) selection_bias: Option<ExpertScales>,
    /// The router's bias, `[n_experts]` on the router's device, added to its
    /// logits before anything reads them — gpt-oss's `ffn_gate_inp.bias`
    /// (llama.cpp `build_moe_ffn`: `logits = ggml_add(logits, gate_inp_b)`), so
    /// it chooses AND weighs, unlike [`Self::selection_bias`]. Read only
    /// through [`Self::router_scores`]. `None`: unbiased.
    pub(crate) router_bias: Option<Tensor>,
    /// Each expert's biases ([`ExpertBiases`]), added by every path: the
    /// processor's, [`expert_ffn`] and, beside the stacked card kernel,
    /// [`Self::stacked_products`]. `None`: unbiased.
    pub(crate) expert_biases: Option<Box<ExpertBiases>>,
    /// A dense feed-forward run beside the experts, each branch normed on its
    /// own (Gemma 4's MoE layer). `None` for every other family.
    pub(crate) beside: Option<Box<DenseBeside>>,
}

/// [`MoeFfn::expert_scales`]: one factor per expert, on the host for routing
/// on the processor and on the layer's device for routing there.
#[derive(Debug, Clone)]
pub(crate) struct ExpertScales {
    pub(crate) host: Vec<f32>,
    pub(crate) device: Tensor, // [n_experts] f32
}

impl ExpertScales {
    /// `host` as a tensor on `device`.
    pub(crate) fn new(host: Vec<f32>, device: &Device) -> CandleResult<Self> {
        let n = host.len();
        Ok(Self {
            device: Tensor::from_vec(host.clone(), (n,), device)?,
            host,
        })
    }
}

/// A layer's attention sinks — gpt-oss's `attn_sinks.weight`, one logit per
/// query head: one more score in each row's softmax, with no value, so a row
/// can give part of its weight to nothing (llama.cpp's `soft_max` with sinks:
/// `max' = max(max, s)`, `Σ' = Σ e^(x − max') + e^(s − max')`). It meets the
/// SCALED scores. On the host for the processor's kernels
/// (`attn_rows::fold_sink`) and on the layer's device for the matmul path
/// (`attn_softmax::scaled_masked_softmax`'s sink column) and the card's decode
/// kernel (its combine folds them in, `decode_attn_combine_f32`). Flash
/// attention and the card's tree kernel read none, so a layer with sinks
/// takes neither ([`standard_attention`], `run_attention_windowed`).
#[derive(Debug, Clone)]
pub(crate) struct AttentionSinks {
    pub(crate) host: Vec<f32>,
    pub(crate) device: Tensor, // [n_head] f32
}

impl AttentionSinks {
    /// `host`, one per query head, with its copy on `device`.
    pub(crate) fn new(host: Vec<f32>, device: &Device) -> CandleResult<Self> {
        Ok(Self {
            device: Tensor::from_vec(host.clone(), (host.len(),), device)?,
            host,
        })
    }

    /// Heads `start..start + len` — a tensor-parallel rank's share.
    fn heads(&self, start: usize, len: usize) -> CandleResult<Self> {
        match self.host.get(start..start + len) {
            Some(h) => Self::new(h.to_vec(), self.device.device()),
            None => candle_core::bail!(
                "attention sinks for heads {start}..{} of {}",
                start + len,
                self.host.len()
            ),
        }
    }
}

/// [`MoeFfn::expert_biases`]: each expert's bias on its gate, up and down
/// projections — gpt-oss's `ffn_{gate,up,down}_exps.bias`, added where
/// llama.cpp's `build_moe_ffn` adds them (`ggml_add_id`: gate and up before the
/// activation, down before the routing weight). A projection the file leaves
/// unbiased holds zeros.
#[derive(Debug, Clone)]
pub(crate) struct ExpertBiases {
    pub(crate) gate: ExpertRows,
    pub(crate) up: ExpertRows,
    pub(crate) down: ExpertRows,
}

impl ExpertBiases {
    /// [`ExpertRows::with_a_card_copy`], all three.
    pub(crate) fn with_card_copies(self, card: &Device) -> CandleResult<Self> {
        Ok(Self {
            gate: self.gate.with_a_card_copy(card)?,
            up: self.up.with_a_card_copy(card)?,
            down: self.down.with_a_card_copy(card)?,
        })
    }

    /// Gate's, up's and down's rows on `device`, where they lie there already:
    /// what the card's one-launch products read them from (`moe_card`).
    pub(crate) fn on(&self, device: &Device) -> Option<[&Tensor; 3]> {
        Some([
            self.gate.on(device)?,
            self.up.on(device)?,
            self.down.on(device)?,
        ])
    }

    /// Expert `e`'s gate, up and down rows on the experts' device, for
    /// [`expert_ffn`].
    fn rows_of(&self, e: usize) -> CandleResult<[Tensor; 3]> {
        Ok([
            self.gate.device.get(e)?,
            self.up.device.get(e)?,
            self.down.device.get(e)?,
        ])
    }
}

/// One projection's bias for every expert: expert `e`'s row at
/// `host[e * width..(e + 1) * width]` for the processor's one-region path
/// ([`MoeFfn::experts_in_one_region`]), and `device` `[n_experts, width]` on
/// the experts' device for the others. `beside_the_bank`: the same on the card
/// whose bank those experts are read through ([`Self::with_a_card_copy`]).
#[derive(Debug, Clone)]
pub(crate) struct ExpertRows {
    pub(crate) host: Vec<f32>,
    pub(crate) width: usize,
    pub(crate) device: Tensor,
    beside_the_bank: Option<Tensor>,
}

impl ExpertRows {
    /// `host` as `n_experts` rows, with its copy on `device`.
    pub(crate) fn new(host: Vec<f32>, n_experts: usize, device: &Device) -> CandleResult<Self> {
        if n_experts == 0 || !host.len().is_multiple_of(n_experts) {
            candle_core::bail!("{} bias figures for {n_experts} experts", host.len());
        }
        let width = host.len() / n_experts;
        Ok(Self {
            device: Tensor::from_vec(host.clone(), (n_experts, width), device)?,
            host,
            width,
            beside_the_bank: None,
        })
    }

    /// With a copy on `card`, for a layer whose experts lie in the machine's
    /// memory and are read through a bank there (#366 (5)): inside a captured
    /// step nothing may cross for them.
    fn with_a_card_copy(mut self, card: &Device) -> CandleResult<Self> {
        self.beside_the_bank = Some(self.device.to_device(card)?);
        Ok(self)
    }

    /// The rows on `device`, where they lie there already.
    fn on(&self, device: &Device) -> Option<&Tensor> {
        std::iter::once(&self.device)
            .chain(&self.beside_the_bank)
            .find(|t| t.device().same_device(device))
    }

    /// Expert `e`'s row on the host.
    fn row(&self, e: usize) -> CandleResult<&[f32]> {
        self.host
            .get(e * self.width..(e + 1) * self.width)
            .ok_or_else(|| candle_core::Error::Msg(format!("no bias row for expert {e}")))
    }
}

/// `bias[j]` added to every value of column `j` of `block`, an expert's
/// outputs held column-major for `m` tokens (column `j` at `j * m..(j + 1) * m`,
/// [`MoeFfn::experts_for_tokens`]'s layout) — the f32 sums `broadcast_add`
/// makes on [`expert_ffn`]'s row-major outputs.
fn add_column_bias(block: &mut [f32], m: usize, bias: &[f32]) {
    for (col, &b) in block.chunks_exact_mut(m.max(1)).zip(bias) {
        for v in col {
            *v += b;
        }
    }
}

/// Each pair's bias row — at row r that of the expert pick `ids[r]` of `source`
/// names, on `ids`' device — for [`MoeFfn::stacked_products`]. A processor layer's prompt read on the
/// card holds its biases in RAM: they cross for the call ([`ExpertRows`] is
/// a few hundred KB), never inside a capture, which reads card layers only.
fn expert_bias_rows(
    rows: &ExpertRows,
    source: ExpertSource<'_>,
    ids: &Tensor,
) -> CandleResult<Tensor> {
    let experts = experts_named(source, ids)?;
    match rows.on(ids.device()) {
        Some(rows) => rows.index_select(&experts, 0),
        None => (rows.device.to_device(ids.device())?).index_select(&experts, 0),
    }
}

/// The layer's experts that the picks `ids` of `source` name.
fn experts_named(source: ExpertSource<'_>, ids: &Tensor) -> CandleResult<Tensor> {
    match source {
        ExpertSource::Picked(_, experts) => experts.index_select(ids, 0),
        _ => Ok(ids.clone()),
    }
}

/// Each pair's `scales` figure ([`MoeFfn::gate_up_scales`]), `[pairs, 1]`, as
/// [`expert_bias_rows`] finds a pair's bias.
fn expert_scale_rows(
    scales: &ExpertScales,
    source: ExpertSource<'_>,
    ids: &Tensor,
) -> CandleResult<Tensor> {
    (scales.device.to_device(ids.device())?)
        .index_select(&experts_named(source, ids)?, 0)?
        .unsqueeze(1)
}

/// Gemma 4's MoE layer (llama.cpp `gemma4.cpp`, read 2026-10-16): with `h`
/// the residual stream after attention, its feed-forward is
///
/// `post_ffw_norm_1(mlp(ffn_norm(h))) + post_ffw_norm_2(experts(pre_ffw_norm_2(h)))`
///
/// where the experts are routed on `rms_norm(h) · ffn_gate_inp.scale / √n_embd`
/// rather than on their own input. The layer's `post_ffw_norm` then norms the
/// sum, as on a dense layer. [`FfnVariant::forward`] is the one place this is
/// put together.
#[derive(Debug, Clone)]
pub(crate) struct DenseBeside {
    /// The dense branch (`ffn_gate`/`ffn_up`/`ffn_down`), reading the layer's
    /// `ffn_norm` of `h` as a dense layer does.
    pub(crate) mlp: Mlp,
    /// `post_ffw_norm_1`, on the dense branch's output.
    pub(crate) mlp_post_norm: RmsNorm,
    /// `pre_ffw_norm_2`: the experts' input.
    pub(crate) experts_norm: RmsNorm,
    /// `post_ffw_norm_2`, on the experts' weighted sum.
    pub(crate) experts_post_norm: RmsNorm,
    /// The router's input: `ffn_gate_inp.scale / √n_embd` as an RMS norm's
    /// weight.
    pub(crate) router_norm: RmsNorm,
}

impl DenseBeside {
    /// This layer's norms sent to `card` ([`MoeFfn::routed_on`]); the dense
    /// branch's projections copy their own weights for the call.
    fn norms_on(&self, card: &Device) -> CandleResult<Self> {
        Ok(Self {
            mlp: self.mlp.clone(),
            mlp_post_norm: self.mlp_post_norm.sent_to_card(card)?,
            experts_norm: self.experts_norm.sent_to_card(card)?,
            experts_post_norm: self.experts_post_norm.sent_to_card(card)?,
            router_norm: self.router_norm.sent_to_card(card)?,
        })
    }
}

/// A layer's routed experts kept as the file stacks them — `[n_experts, rows,
/// cols]` per projection — on a card, so that one launch runs every chosen
/// expert of a projection for every token (`moe_card::moe_gemm_gguf`,
/// llama.cpp's `mul_mat_vec_q` with ids). Routing stays on the card too.
///
/// One quantized matrix per expert cost ~1.6 ms of host work per layer on a
/// card for one decoded token — a copy of the router scores to the host, ~80
/// launches and ~16 host→device copies — against ~30 µs of reading weights
/// (Qwen3-30B-A3B, FUTURE_WORK #138).
#[derive(Debug, Clone)]
pub(crate) struct StackedExperts {
    pub(crate) gate: std::sync::Arc<QTensor>, // [n_experts, intermediate, hidden]
    pub(crate) up: std::sync::Arc<QTensor>,   // [n_experts, intermediate, hidden]
    pub(crate) down: std::sync::Arc<QTensor>, // [n_experts, hidden, intermediate]
}

impl StackedExperts {
    /// May a layer keep its experts stacked? On a card, when the kernel reads
    /// every stack's type ([`moe_card::kernel_type`]: Q8_0, Q2_K-Q6_K, the
    /// 32-block Q4_0-Q5_1, #292, and MXFP4, #390), each product's input width is a
    /// multiple of 8 (the kernel asserts it), and each expert's weight applies
    /// to its OUTPUT — the kernel scales outputs; Llama 4 scales inputs
    /// (`weight_before_ffn`) and keeps one matrix per expert.
    /// `SWARMLLM_MOE_CARD=per-expert` keeps one matrix per expert everywhere
    /// (A/B switch). A layer whose experts carry biases (gpt-oss —
    /// [`MoeFfn::expert_biases`]) stacks too: [`MoeFfn::stacked_products`]
    /// adds each pair's bias rows beside the kernel (#390 step 7).
    pub(crate) fn fit(
        on_a_card: bool,
        dtypes: [candle_core::quantized::GgmlDType; 3],
        input_widths: [usize; 2],
        routing: MoeRoutingConfig,
    ) -> bool {
        static PER_EXPERT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let per_expert = *PER_EXPERT
            .get_or_init(|| std::env::var("SWARMLLM_MOE_CARD").as_deref() == Ok("per-expert"));
        on_a_card
            && !per_expert
            && !routing.weight_before_ffn
            && dtypes.iter().all(|&t| moe_card::kernel_type(t).is_some())
            && input_widths.iter().all(|w| w % 8 == 0)
    }
}

/// Where a card computes a layer's routed experts from: the file's stacks on
/// the card, a processor-held layer's picks still crossing to it
/// ([`ArrivingExperts`]), or an expert bank — every expert at the address its
/// `where` table names (#366 (5)). `Picked`: a stack of a prompt's picked
/// experts alone, its picks numbered by ENTRY, and the expert each entry holds
/// (`[entries]` u32 on the card).
#[derive(Debug, Clone, Copy)]
enum ExpertSource<'a> {
    Stack(&'a StackedExperts),
    Picked(&'a StackedExperts, &'a Tensor),
    Arriving(&'a ArrivingExperts<'a>),
    Bank(&'a moe_bank::ExpertBank),
}

impl ExpertSource<'_> {
    /// Projection `p` (0 gate, 1 up, 2 down) as `moe_gemm_gguf` reads it.
    /// Its bytes may still be crossing: [`Self::ready`] before a product.
    fn weights(&self, p: usize) -> moe_card::ExpertWeights<'_> {
        match *self {
            Self::Stack(s) | Self::Picked(s, _) => {
                moe_card::ExpertWeights::Stack([&s.gate, &s.up, &s.down][p])
            }
            Self::Arriving(a) => {
                let s = &a.stacked;
                moe_card::ExpertWeights::Stack([&s.gate, &s.up, &s.down][p])
            }
            Self::Bank(b) => {
                let (dtype, dims) = b.projection(p);
                moe_card::ExpertWeights::At {
                    where_address: b.where_address(p),
                    dtype,
                    dims,
                }
            }
        }
    }

    /// Projection `p`'s weights in place for the next product queued on the
    /// card's stream — a crossing stack's bytes sent now, beside the products
    /// already queued; a no-op for every other source.
    fn ready(&self, p: usize) -> CandleResult<()> {
        match *self {
            Self::Arriving(a) => a.ready(p),
            Self::Stack(_) | Self::Picked(..) | Self::Bank(_) => Ok(()),
        }
    }

    /// Are this source's picks the experts' own numbers? What a table of one
    /// row an expert is read by; else [`expert_bias_rows`] finds the expert.
    fn picks_name_experts(&self) -> bool {
        !matches!(self, Self::Picked(..))
    }
}

/// A processor-held layer's picked experts for one prompt call, stacked on the
/// card (`QTensor::zeroed_stack`) with each projection's bytes sent on the
/// card's copy stream only when its product is next (`ready`): the host
/// stages up's experts while the card multiplies gate's, and down's while it
/// multiplies up's — where [`QTensor::stack_some`] held the host on all three
/// before the first product (#138 (1i)). A/B `SWARMLLM_EXPERT_COPY_BESIDE=0`.
struct ArrivingExperts<'a> {
    stacked: StackedExperts,
    /// Each projection's picked experts, by slot.
    parts: [Vec<(usize, &'a QTensor)>; 3],
    /// The card's stream right after the stacks were made: every copy waits
    /// for this point and no later one — a mark taken at `ready` would hold
    /// each copy behind the product queued just before it.
    made: candle_core::quantized::CardMark,
    sent: [std::cell::Cell<bool>; 3],
}

impl std::fmt::Debug for ArrivingExperts<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrivingExperts")
            .field("stacked", &self.stacked)
            .field("sent", &self.sent)
            .finish_non_exhaustive()
    }
}

impl<'a> ArrivingExperts<'a> {
    /// Does a processor-held layer's prompt send its experts beside the
    /// card's work? `SWARMLLM_EXPERT_COPY_BESIDE=0`: all three before the
    /// first product, on the card's stream, as before.
    fn chosen() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("SWARMLLM_EXPERT_COPY_BESIDE").as_deref() != Ok("0"))
    }

    /// Zeroed `[n_experts, ..]` stacks on `card` for `parts` (gate, up,
    /// down), nothing sent yet.
    fn new(
        card: &Device,
        n_experts: usize,
        parts: [Vec<(usize, &'a QTensor)>; 3],
    ) -> CandleResult<Self> {
        let stack = |p: usize| -> CandleResult<std::sync::Arc<QTensor>> {
            let Some((_, first)) = parts[p].first() else {
                candle_core::bail!("no expert picked")
            };
            let (rows, cols) = first.shape().dims2()?;
            Ok(std::sync::Arc::new(QTensor::zeroed_stack(
                card,
                first.dtype(),
                n_experts,
                rows,
                cols,
            )?))
        };
        let stacked = StackedExperts {
            gate: stack(0)?,
            up: stack(1)?,
            down: stack(2)?,
        };
        let made = stacked.down.mark_made()?;
        Ok(Self {
            stacked,
            parts,
            made,
            sent: Default::default(),
        })
    }

    /// Projection `p`'s experts sent (once) on the copy stream, and the card's
    /// stream told to wait for them before what is queued next.
    fn ready(&self, p: usize) -> CandleResult<()> {
        if self.sent[p].replace(true) {
            return Ok(());
        }
        let stack = [&self.stacked.gate, &self.stacked.up, &self.stacked.down][p];
        if let Some(mut arrival) = stack.fill_entries_beside(&self.parts[p], &self.made)? {
            arrival.wait()?;
        }
        Ok(())
    }
}

/// The kernel a card multiplies `tokens` rows by their picked experts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertKernel {
    /// `moe_gemm_gguf`'s one-row kernel: a warp per output row of each
    /// (token, pick), so an expert's weights are read once for every row.
    OneRow,
    /// llama.cpp's MMQ, the pairs grouped by expert (`moe_card::MmqPairs`).
    Mmq,
    /// candle's f16 tensor-core kernel, the pairs sorted by expert — with the
    /// barrier the vendored copy adds, without which a fast warp overwrote the
    /// tile a slower one was reading (`moe_wmma_gguf.cu`, 2026-10-11).
    F16,
}

/// Most tokens the one-row kernel takes where MMQ takes none: an expert's
/// weights read again for every row still cost less than the f16 kernel's
/// making them f16 (RTX 3070 Laptop, 64 rows: gpt-oss-20b 9.8 ms a layer
/// against 33.8, Qwen3-30B-A3B Q2_K 4.6 against 22.2). A 681-token prompt was
/// the f16 kernel's, 1.55 s against 5.56 (2026-10-11).
const ONE_ROW_WITHOUT_MMQ_MAX_TOKENS: usize = 128;

#[cfg(test)]
thread_local! {
    /// The kernel every width takes on this thread, for a timing probe's arms.
    pub(crate) static EXPERT_KERNEL_ARM: std::cell::Cell<Option<ExpertKernel>> =
        const { std::cell::Cell::new(None) };
}

/// Which kernel a card's stacked experts read `tokens` rows with, `mmq` saying
/// whether MMQ would take them (`moe_card::mmq_may_take`).
///
/// MMQ from the ninth row, where a dense product goes to it too
/// (`mmq_few_rows_line`): until 2026-12-26 it began at
/// [`PROMPT_ON_CARD_MIN_TOKENS`], a rule about copies over the bus, and a
/// check of 9-31 rows ran on the f16 kernel — 18.5 ms a gpt-oss-20b layer at 9
/// rows where the one-row kernel takes 1.5 and MMQ 1.4, so a split's check of 9
/// guesses cost each half ~180 ms and one of 8 ~30 (#771).
///
/// `SWARMLLM_MOE_CARD_PROMPT=wmma` is the f16 kernel from the ninth row, as
/// 9-31 rows had it; `rows` the one-row kernel at every width.
///
/// Prior art: llama.cpp's `ggml_cuda_mul_mat_id` (0bc838c7) — MMVQ to 5-8 rows
/// by type, MMQ for every wider forward, and no third kernel between them.
fn expert_kernel(tokens: usize, mmq: bool) -> ExpertKernel {
    #[cfg(test)]
    if let Some(arm) = EXPERT_KERNEL_ARM.get() {
        return arm;
    }
    match moe_card::prompt_kernel_asked() {
        _ if tokens <= MOE_CARD_ONE_ROW_MAX_TOKENS => ExpertKernel::OneRow,
        Some(asked) => asked,
        None if mmq => ExpertKernel::Mmq,
        None if tokens <= ONE_ROW_WITHOUT_MMQ_MAX_TOKENS => ExpertKernel::OneRow,
        None => ExpertKernel::F16,
    }
}

#[cfg(test)]
mod expert_kernel_tests {
    use super::{expert_kernel, ExpertKernel};

    /// No width a check can have falls between two kernels to the f16 one: 9
    /// to 31 rows did, at ten times the cost of either (#771).
    #[test]
    fn a_checks_experts_never_reach_the_f16_kernel() {
        for rows in 1..=64 {
            let few = rows <= super::MOE_CARD_ONE_ROW_MAX_TOKENS;
            let with_mmq = if few {
                ExpertKernel::OneRow
            } else {
                ExpertKernel::Mmq
            };
            assert_eq!(expert_kernel(rows, true), with_mmq, "{rows} rows");
            assert_eq!(
                expert_kernel(rows, false),
                ExpertKernel::OneRow,
                "{rows} rows"
            );
        }
        // A prompt: MMQ, and without it the kernel that reads a weight once.
        assert_eq!(expert_kernel(512, true), ExpertKernel::Mmq);
        assert_eq!(expert_kernel(512, false), ExpertKernel::F16);
    }
}

/// The fewest tokens for which a processor-held layer sends a prompt's work to
/// the card: llama.cpp's `GGML_OP_OFFLOAD_MIN_BATCH` (32), read at `4b1a27f`
/// (`ggml_backend_cuda_device_offload_op`). Well above
/// `cuda_graph::MAX_POSITIONS`, so the copies never run inside a captured step.
pub(crate) const PROMPT_ON_CARD_MIN_TOKENS: usize = 32;

/// The card a forward of `x` sends a processor-held weight's work to: the one
/// it was given (`prompt_card`), when `x` holds at least
/// [`PROMPT_ON_CARD_MIN_TOKENS`] tokens and is on the processor — or already on
/// that card, where a processor layer runs whole for a prompt chunk
/// ([`LayerOnTheCard`]). The ONE rule, for a projection ([`QMatMul`]) and for a
/// layer's experts ([`MoeFfn`]) alike.
fn prompt_card_for<'a>(prompt_card: Option<&'a Device>, x: &Tensor) -> Option<&'a Device> {
    let tokens = x.dims().iter().rev().skip(1).product::<usize>();
    prompt_card.filter(|card| {
        tokens >= PROMPT_ON_CARD_MIN_TOKENS && (x.device().is_cpu() || x.device().same_device(card))
    })
}

/// What [`let_processor_layers_read_prompts_on`] gave a card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PromptCardGiven {
    /// Layers whose projections (attention, a dense feed-forward, a shared
    /// expert) multiply a prompt on the card.
    pub(crate) projection_layers: usize,
    /// Mixture-of-experts layers whose chosen experts run a prompt there.
    pub(crate) expert_layers: usize,
}

/// Give every processor-held layer the card its model's other layers run on,
/// so that a prompt chunk of at least [`PROMPT_ON_CARD_MIN_TOKENS`] tokens is
/// multiplied there, each weight copied over for the call — llama.cpp's op
/// offload, which hands the card ANY op reading a RAM-held weight at that
/// batch (`ggml_backend_sched` "1.off", read at `4b1a27f`). Projections
/// (FUTURE_WORK #138 (1b)) unless `projections` is false; a mixture-of-experts
/// layer's chosen experts (#138 (1)) unless `experts` is false, and never where
/// the card kernel cannot read them ([`StackedExperts::fit`]). Asked ONCE, by
/// the loader, after every layer is built, so no load path can miss it.
pub(crate) fn let_processor_layers_read_prompts_on(
    layers: &mut [LayerVariant],
    card: &Device,
    projections: bool,
    experts: bool,
) -> PromptCardGiven {
    let mut given = PromptCardGiven::default();
    for layer in layers {
        let held = layer.projections_mut();
        if projections && held.iter().all(|p| p.weight_is_on_the_processor()) {
            for p in held {
                p.prompt_card = Some(card.clone());
            }
            given.projection_layers += 1;
        }
        if let FfnVariant::MoE(moe) = layer.ffn_mut() {
            if experts && moe.experts_could_stack_on_a_card() {
                moe.prompt_card = Some(card.clone());
                given.expert_layers += 1;
            }
        }
    }
    given
}

/// What a prompt chunk's tokens cost the card in the largest processor-held
/// layers that read their prompt on it — the slope `SplitModel::prompt_reader`
/// sizes a chunk by (#138 (1e), #209 step 2). All zero when none does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PromptActivationBytes {
    /// Bytes every token of a chunk costs: each projection's input and output
    /// rows at f32 — of a copied feed-forward cut small, only its narrow ones
    /// (its input, its blocks' outputs and their join).
    pub(crate) per_token: u64,
    /// Bytes each of a chunk's first [`Self::block_tokens`] tokens costs on
    /// top: a copied feed-forward's wide rows, which its blocks hold for at
    /// most that many tokens at once ([`Mlp::copied_block_tokens`]).
    pub(crate) per_block_token: u64,
    /// That feed-forward's token block; 0 where none is cut small.
    pub(crate) block_tokens: usize,
    /// Where those rows are a mixture's picks, read in even pieces
    /// ([`even_piece`]: a chunk past the block then held fewer of them than a
    /// block's): the most tokens whose picks the experts' kernel takes at once
    /// ([`MoeFfn::most_picks_at_once`]). 0: they are none.
    pub(crate) most_picks_at_once: usize,
}

/// The widest of the even pieces a chunk of `tokens` is read in, none past
/// `most`: 1,025 tokens in blocks of 1,024 are 513 and 512, not 1,024 and 1.
pub(crate) fn even_piece(tokens: usize, most: usize) -> usize {
    match tokens.div_ceil(most.max(1)) {
        0 => 0,
        pieces => tokens.div_ceil(pieces),
    }
}

impl PromptActivationBytes {
    /// The bytes a chunk of `tokens` costs.
    pub(crate) fn of(&self, tokens: usize) -> u64 {
        self.per_token * tokens as u64 + self.per_block_token * tokens.min(self.block_tokens) as u64
    }

    /// The bytes a chunk of `tokens` that was READ held at its most, for a
    /// forward predicted from it: [`Self::of`], but for the pieces its picks
    /// went in. Taken for a whole block's, 1,025 tokens measured left 511
    /// tokens' picks out of the next forward's price, 58 MB of a 30B mixture's.
    pub(crate) fn held_by(&self, tokens: usize) -> u64 {
        if self.most_picks_at_once == 0 || self.block_tokens == 0 {
            return self.of(tokens);
        }
        self.per_token * tokens as u64
            + self.per_block_token * even_piece(tokens, self.block_tokens) as u64
    }

    /// These, for a forward holding the picks of `tokens` at once
    /// ([`hold_picks_of`]); as they are for 0, and where no picks are held.
    pub(crate) fn holding(self, tokens: usize) -> Self {
        if tokens == 0 || self.most_picks_at_once == 0 {
            return self;
        }
        Self {
            block_tokens: tokens,
            ..self
        }
    }

    /// What one token costs while the chunk is within a block: every
    /// projection's rows, the figure the slope was before #209 step 2.
    pub(crate) fn within_a_block(&self) -> u64 {
        self.of(1)
    }

    /// No layer copies its weights for a prompt: nothing is measured or sized.
    pub(crate) fn is_nothing(&self) -> bool {
        self.within_a_block() == 0
    }
}

/// [`PromptActivationBytes`] of the processor-held layers that read their
/// prompt on the card ([`LayerVariant::reads_its_prompt_on_a_card`]): each
/// projection's input and output rows at f32, a mixture-of-experts layer's
/// router, its input and its answer; its picks' rows only up to the block they
/// are read in ([`copied_experts_block`], [`MoeFfn::bytes_a_tokens_picks_hold`],
/// #829), and a copied dense feed-forward's wide rows up to its own
/// ([`Mlp::copied_block`]). Each figure is the largest any layer has.
/// Measured against the 14B's card pool (`~/swarmllm-138c/ab1e.sh`): 0.36 MB
/// a token here against 0.22-0.28 the pool grew by (its KV aside) — the
/// figure errs high, which is the side a card that spills silently (gotcha
/// #826) needs it on. Takes `&mut` only because
/// [`LayerVariant::projections_mut`] does.
pub(crate) fn prompt_bytes_per_token(layers: &mut [LayerVariant]) -> PromptActivationBytes {
    let mut most = PromptActivationBytes::default();
    for layer in layers {
        if !layer.reads_its_prompt_on_a_card() {
            continue;
        }
        let mut elems: usize = layer.projections_mut().iter().map(|p| p.row_elems()).sum();
        let (mut blocked, mut block) = (0usize, 0usize);
        let mut picks_rows = 0usize;
        match layer.ffn_mut() {
            FfnVariant::MoE(moe) => {
                let router: usize = moe.gate.dims().iter().take(2).sum();
                match (copied_experts_block(), moe.experts.first()) {
                    (_, None) => elems += router,
                    (Some(tokens), Some(_)) => {
                        picks_rows = moe.bytes_a_tokens_picks_hold();
                        let at_once = moe.most_picks_at_once();
                        most.most_picks_at_once = match most.most_picks_at_once {
                            0 => at_once,
                            others => others.min(at_once),
                        };
                        block = tokens;
                        let hidden = router - moe.experts.len();
                        let own =
                            experts_own_row_elems(moe.experts.len(), hidden, moe.beside.is_some());
                        elems = rows_beside_a_stack(elems, own, moe.prompt_stack_bytes());
                    }
                    (None, Some(e)) => {
                        elems += router
                            + moe.n_experts_used
                                * (e.gate.row_elems() + e.up.row_elems() + e.down.row_elems());
                    }
                }
            }
            FfnVariant::Dense(mlp) => {
                if let (Some(b), Ok(hidden)) = (mlp.copied_block(), mlp.ffn_down.out_features()) {
                    let ffn: usize = mlp.projections().iter().map(|p| p.row_elems()).sum();
                    blocked = ffn.saturating_sub(3 * hidden);
                    block = b;
                }
            }
        }
        most.per_token = most.per_token.max(4 * elems.saturating_sub(blocked) as u64);
        most.per_block_token = most.per_block_token.max((4 * blocked + picks_rows) as u64);
        most.block_tokens = most.block_tokens.max(block);
    }
    most
}

/// Card bytes a prompt's expert stacks hold for the largest processor-held
/// layer copying its experts — one stack a projection, a slot for every expert
/// (`MoeFfn::processor_experts_on_the_card`) — or 0 when none does. What a forward takes before its first token's activations, so the
/// pool can be primed for it before anything is measured (`cuda_pool::prime`).
pub(crate) fn prompt_stack_bytes(layers: &[LayerVariant]) -> u64 {
    layers
        .iter()
        .filter_map(|l| match l.ffn() {
            FfnVariant::MoE(moe) if moe.prompt_card.is_some() => Some(moe.prompt_stack_bytes()),
            _ => None,
        })
        .max()
        .unwrap_or(0) as u64
}

/// Do these layers copy nothing for a prompt but stacks of banked experts, card
/// to card and out of pinned memory? A forward's take is then known before one
/// was measured ([`prompt_stack_bytes`] and its rows): no copy ring, no weight
/// turned to halves (#829).
pub(crate) fn prompts_copy_banked_experts_alone(layers: &mut [LayerVariant]) -> bool {
    let mut any = false;
    for layer in layers.iter_mut() {
        if !layer.reads_its_prompt_on_a_card() {
            continue;
        }
        any = true;
        let banked = matches!(layer.ffn(), FfnVariant::MoE(moe) if moe.bank.is_some());
        if !banked
            || layer
                .projections_mut()
                .iter()
                .any(|p| p.prompt_card.is_some())
        {
            return false;
        }
    }
    any && moe_bank::prompts_stack_from_the_bank()
}

/// f32 rows a token of a prompt holds beside its layer's copied experts,
/// whatever block its picks are read in: the residual, the layer's normed
/// input, the router's own row and scores, the blocks' answers and their join.
/// Measured on Qwen3-30B-A3B at 512, 2,048 and 4,096 tokens a forward: 43-48 KB
/// a token, 49 by this (2026-12-30). A layer with a dense branch `beside` its
/// experts ([`DenseBeside`], Gemma 4) holds three rows more while they run: that
/// branch's answer, and a norm of the residual each for the experts and the
/// router, where another layer's both read the one it has ([`FfnVariant::forward`]).
pub(crate) fn experts_own_row_elems(experts: usize, hidden: usize, beside: bool) -> usize {
    experts + if beside { 9 } else { 6 } * hidden
}

/// f32 row elements a token is charged beside a layer's stack of experts of
/// `stack` bytes: the projections' rows are gone before the experts are copied,
/// so only the experts' `own` count, unless the widest chunk's `projections`
/// hold more than the stack and those together.
pub(crate) fn rows_beside_a_stack(projections: usize, own: usize, stack: usize) -> usize {
    let widest = 4 * crate::inference::prefill_pacer::COPIED_CHUNK_MAX_TOKENS;
    if projections * widest <= stack + own * widest {
        own
    } else {
        projections + own
    }
}

/// The most card bytes ONE token's `picks` hold while a prompt's products run
/// on a stack ([`MoeFfn::experts_through_mmq`]): its input quantized once a
/// pick, beside either gate's and up's outputs and what the activation (or a
/// bias) makes of them, or the activation, its quantized rows and `downs` times
/// down's outputs (with a bias, its rows and their sum too). 114 KB on
/// Qwen3-30B-A3B, as measured between blocks of 512 and 1,024.
pub(crate) fn picks_rows_bytes(picks: usize, hidden: usize, mid: usize, downs: usize) -> usize {
    // Q8_1: a byte an element and 4 for each 32 of them.
    let q8 = |elems: usize| elems + elems / 8;
    let gate_up = 4 * 4 * mid;
    let down = 4 * mid + q8(mid) + 4 * downs * hidden;
    picks * (q8(hidden) + gate_up.max(down))
}

/// `SWARMLLM_PROMPT_CARD_LAYERS=0` keeps a processor layer's prompt work to its
/// projections (#138 (1b)) instead of running the whole layer on the card —
/// the A/B arm of [`LayerOnTheCard`]. Read once.
fn whole_layers_read_prompts_on_the_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_CARD_LAYERS").as_deref() != Ok("0"))
}

/// `SWARMLLM_PROMPT_CARD_COPY_STREAM=0` sends a processor layer's prompt copies
/// on the card's own stream, each waiting for the work queued there — the A/B
/// arm of [`sent_to_card`] (#138 (1d)). Read once.
fn prompt_copies_run_beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_PROMPT_CARD_COPY_STREAM").as_deref() != Ok("0"))
}

/// `t` on `card` for a processor-held layer's prompt chunk, copied on the
/// card's copy stream (`Tensor::to_device_beside`) so the copy runs while the
/// card works through what is already queued — a copy from pageable memory on
/// the card's own stream first waits for all of it (#138 (1d)). Every copy the
/// prompt-card path makes goes through here or [`QMatMul::weight_on`].
pub(crate) fn sent_to_card(t: &Tensor, card: &Device) -> CandleResult<Tensor> {
    note_how_prompt_copies_run(card);
    if prompt_copies_run_beside() {
        t.to_device_beside(card)
    } else {
        t.to_device(card)
    }
}

#[cfg(test)]
mod narrow_tp_tests {
    use super::*;
    use candle_core::quantized::QMatMul as Q;

    fn weight_of(m: &QMatMul) -> Vec<Vec<f32>> {
        match &m.inner {
            QMatMulInner::Standard(Q::Tensor(t)) => t.to_vec2::<f32>().unwrap(),
            other => panic!("a tensor-parallel cut is a plain f32 weight, got {other:?}"),
        }
    }

    /// A slice of a fused weight (Phi-3's `attn_qkv`, its gate|up `ffn_up`)
    /// is cut for tensor parallel from ITS OWN rows, exactly as the same
    /// projection held alone would be — column-parallel (outputs) and
    /// row-parallel (inputs) alike.
    #[test]
    fn a_fused_slice_is_cut_for_tensor_parallel_from_its_own_rows() {
        let dev = Device::Cpu;
        // Q 4 outputs, K 2, V 2, by 3 inputs; every element distinct.
        let whole = Tensor::arange(0f32, 24.0, &dev)
            .unwrap()
            .reshape((8usize, 3))
            .unwrap();
        let fused = std::sync::Arc::new(Q::Tensor(whole.clone()));
        for (slice_offset, slice_len) in [(0, 4), (4, 2), (6, 2)] {
            let slice =
                QMatMul::from_fused_slice(std::sync::Arc::clone(&fused), slice_offset, slice_len);
            let alone = QMatMul::wrap(QMatMulInner::Standard(Q::Tensor(
                whole.narrow(0, slice_offset, slice_len).unwrap(),
            )));
            for (dim, offset, len) in [(1, 1, 1), (1, 0, 2), (0, 1, 2)] {
                assert_eq!(
                    weight_of(&slice.narrow_tp(dim, offset, len, &dev).unwrap()),
                    weight_of(&alone.narrow_tp(dim, offset, len, &dev).unwrap()),
                    "slice at {slice_offset}, cut dim {dim} at {offset} for {len}"
                );
            }
        }
    }
}

#[cfg(test)]
mod processor_product_tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QMatMul as Q};

    /// Every weight type a processor multiplies with its own kernel gives the
    /// product of the dequantized weight, up to the activation's own 8-bit
    /// rounding (the weight's rounding is in both sides, so it cancels). On an
    /// Apple Silicon build the kernels take one `SDOT` per 16 products
    /// (`vendor/candle/candle-core/src/quantized/neon.rs`, 2026-11-29), which
    /// CI's macOS job runs; a miswired instruction misses by ~100%, not ~1%.
    #[test]
    fn every_processor_quantized_product_matches_its_dequantized_weight() {
        let dev = Device::Cpu;
        let (n, k, rows) = (64usize, 512usize, 3usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
        let x = Tensor::randn(0f32, 1.0, (rows, k), &dev).unwrap();
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let q = std::sync::Arc::new(QTensor::quantize(&w, dtype).unwrap());
            let reference = x
                .matmul(&q.dequantize(&dev).unwrap().t().unwrap())
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            for one_row in [false, true] {
                let input = if one_row {
                    x.narrow(0, 0, 1).unwrap()
                } else {
                    x.clone()
                };
                let got = candle_core::Module::forward(&Q::QTensor(q.clone()), &input)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap();
                let want = &reference[..got.len()];
                let rms = (want.iter().flatten().map(|v| v * v).sum::<f32>()
                    / (want.len() * n) as f32)
                    .sqrt();
                let worst = got
                    .iter()
                    .flatten()
                    .zip(want.iter().flatten())
                    .map(|(g, r)| (g - r).abs())
                    .fold(0f32, f32::max);
                // The activation's rounding puts a 512-term dot ~0.7% of a
                // typical output off (σ); 5% is ~7σ for the worst of 192.
                assert!(
                    worst <= 0.05 * rms,
                    "{dtype:?}, {} row(s): off by {worst} against a typical {rms}",
                    got.len()
                );
            }
        }
    }
}

#[cfg(all(test, feature = "candle-cuda"))]
mod copies_beside_tests {
    use super::*;

    /// #138 (1d), gotcha #836: 48 layers each copying a 16 MB weight beside the
    /// card's stream — three times round the copy ring — and multiplying by it
    /// for far longer than the copy takes, so the copies run ahead of the
    /// products as a split's prompt does. Every copy must arrive intact (a ring
    /// region written again before the card's stream read it would hand a layer
    /// a later layer's weight), and the card's pool must grow by the ring and a
    /// few weights, never a weight a layer: copies the copy stream allocated
    /// itself took fresh memory every time (768 MB for these 48).
    #[test]
    fn a_splits_prompt_copies_arrive_intact_and_hold_a_bounded_share_of_the_card() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            return;
        };
        let Device::Cuda(dev) = &card else {
            unreachable!()
        };
        if !dev.copies_beside() {
            return;
        }
        crate::inference::cuda_pool::keep_freed_memory(&card);
        const N: usize = 2048;
        const LAYERS: usize = 48;
        const WEIGHT: u64 = (N * N * 4) as u64;
        let x = Tensor::ones((N, N), DType::F32, &card).unwrap();
        card.synchronize().unwrap();
        let before = crate::inference::cuda_pool::usage(&card).unwrap().reserved;
        let mut arrived = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let weight = Tensor::full(layer as f32, (N, N), &Device::Cpu).unwrap();
            let w = sent_to_card(&weight, &card).unwrap();
            let mut y = x.clone();
            for _ in 0..8 {
                y = y.matmul(&w).unwrap();
            }
            let flat = w.flatten_all().unwrap();
            arrived.push(Tensor::stack(&[flat.min(0).unwrap(), flat.max(0).unwrap()], 0).unwrap());
        }
        card.synchronize().unwrap();
        let grew = crate::inference::cuda_pool::usage(&card).unwrap().reserved - before;
        let ring = dev.copy_ring_bytes();
        eprintln!(
            "card pool grew {} MB for {LAYERS} copies of {} MB (copy ring {} MB)",
            grew >> 20,
            WEIGHT >> 20,
            ring >> 20
        );
        for (layer, range) in arrived.iter().enumerate() {
            assert_eq!(
                range.to_vec1::<f32>().unwrap(),
                vec![layer as f32; 2],
                "layer {layer}'s weight arrived as another layer's (min, max)"
            );
        }
        assert!(ring > 0, "the copies did not go through the copy ring");
        assert!(
            grew <= ring + 6 * WEIGHT,
            "{LAYERS} copies of 16 MB grew the card's pool {} MB (bound: the {} MB ring + 6 weights)",
            grew >> 20,
            ring >> 20
        );
    }
}

/// Quantized weights copied to a card for a prompt chunk in this process
/// ([`QMatMul::weight_on`]): how a test sees how many times a weight crossed.
static PROMPT_WEIGHT_COPIES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// [`PROMPT_WEIGHT_COPIES`] now — read by the card tests only.
#[cfg(all(test, feature = "candle-cuda"))]
pub(crate) fn prompt_weight_copies() -> usize {
    PROMPT_WEIGHT_COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a processor-held feed-forward read in token blocks on the card
/// copies its weights once for all the blocks ([`Mlp::copied_for_blocks`]).
/// `SWARMLLM_FFN_BLOCK_COPIES=each` copies them again for every block, the A/B.
fn ffn_blocks_share_one_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FFN_BLOCK_COPIES").as_deref() != Ok("each"))
}

/// Logged once per process: a copied feed-forward's one copy of its weights
/// for a chunk was refused (out of the card's memory, most likely), so each
/// projection copied its own weight for its product instead (#209).
fn note_ffn_copy_refused(e: &candle_core::Error) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            error = %e,
            "DIAG: a feed-forward's one copy for a prompt chunk was refused; each projection copied its own"
        )
    });
}

/// A copied feed-forward's token block (#209 step 2,
/// [`Mlp::copied_block_tokens`]): with ONE copy of its weights for the chunk a
/// block costs only its launches, so it is small, and a chunk's further
/// tokens cost the card only their narrow rows ([`prompt_bytes_per_token`]).
/// 512 rows keep the tensor-core tiles whole (≥ 512, a multiple of 256).
/// Prior art: Mini-Sequence Transformer (Luo et al. 2024, arXiv 2407.15892)
/// runs an MLP over mini-sequences to cut its intermediates, exactly (rows
/// are independent); FlexGen (Sheng et al. 2023) reuses a loaded layer's
/// weights across many rows before moving on — FUTURE_WORK #209.
const COPIED_FFN_BLOCK_TOKENS: usize = 512;

/// Whether a copied feed-forward is read in [`COPIED_FFN_BLOCK_TOKENS`]
/// blocks and the chunk slope charges its wide rows up to one block only
/// (#209 step 2). Only with one copy for all the blocks
/// ([`ffn_blocks_share_one_copy`]), or every small block would copy the
/// weights again. `SWARMLLM_COPIED_FFN_BLOCK=budget` blocks it by the memory
/// budget as any feed-forward, the A/B.
fn copied_ffn_blocks_small() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ffn_blocks_share_one_copy()
        && *ON.get_or_init(|| std::env::var("SWARMLLM_COPIED_FFN_BLOCK").as_deref() != Ok("budget"))
}

/// The most (token, pick) pairs [`MoeFfn::stacked_chunk`] takes: candle's
/// arg-sort holds a row in 48 KB of shared memory.
const STACKED_IDS_PER_CALL: usize = 4096;

/// The most tokens whose picked experts' rows a prompt chunk holds on the card
/// at once, where the layer's experts were copied there for it (#829): the
/// blocks share the one stack, so a chunk grows by its tokens' own rows alone
/// and one copy of the weights serves four times the tokens in the same room.
/// Held for a whole call of 2,048 tokens, they cut a full card's chunks to 512:
/// a question of 7,479 tokens copied Qwen3-30B-A3B's experts 15 times.
/// `None`, `SWARMLLM_COPIED_EXPERTS_BLOCK=whole`: blocked by the kernel's own
/// limit only and priced row by row, as before; a number sets the tokens.
/// Prior art: vLLM's `FusedMoEModularKernel` sizes its workspaces by a block of
/// tokens (`VLLM_FUSED_MOE_CHUNK_SIZE`) and only its answer by all of them;
/// FlexGen's block schedule loads a layer once for several batches. llama.cpp
/// ties both to `-ub`.
pub(crate) fn copied_experts_block() -> Option<usize> {
    static BLOCK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(
        || match std::env::var("SWARMLLM_COPIED_EXPERTS_BLOCK").as_deref() {
            Ok("whole") => None,
            asked => Some(
                asked
                    .ok()
                    .and_then(|n| n.trim().parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(COPIED_EXPERTS_BLOCK_TOKENS),
            ),
        },
    )
}

/// [`copied_experts_block`]'s default: 8,192 pairs at top-8.
const COPIED_EXPERTS_BLOCK_TOKENS: usize = 1024;

/// May a prompt forward hold more tokens' picks at once than [`copied_experts_block`],
/// where the card has the room (`SplitModel::picks_a_forward_holds`)? Not where
/// the A/B asked for a block of its own.
pub(crate) fn picks_follow_the_room() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SWARMLLM_COPIED_EXPERTS_BLOCK").is_none())
}

thread_local! {
    /// How many tokens' picks the prompt forward running on this thread holds at
    /// once, where that is more than the block's; else 0 ([`hold_picks_of`]).
    static PICKS_AT_ONCE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The most tokens whose picks it really held so far ([`note_picks_held`]).
    static PICKS_HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The forward about to run on this thread may hold the picks' rows of `tokens`
/// at once: its pool was primed for them (`SplitModel::begin_prompt_measure`,
/// whose measure takes the word back as it ends or is dropped).
pub(crate) fn hold_picks_of(tokens: usize) {
    PICKS_AT_ONCE.set(tokens);
    PICKS_HELD.set(0);
}

/// What [`hold_picks_of`] last said on this thread.
pub(crate) fn picks_allowed_at_once() -> usize {
    PICKS_AT_ONCE.get()
}

/// A copied layer's experts were computed for `tokens` tokens at once: a piece
/// the wide kernel refuses goes to one that takes fewer, whatever was allowed.
pub(crate) fn note_picks_held(tokens: usize) {
    PICKS_HELD.set(PICKS_HELD.get().max(tokens));
}

/// The most [`note_picks_held`] was told since [`hold_picks_of`].
pub(crate) fn picks_held() -> usize {
    PICKS_HELD.get()
}

/// Logged once per process, at the first processor-held feed-forward a prompt
/// chunk of 512 tokens or more reads on the card: whether its blocks share one
/// copy of its weights
/// (#209) — `one_copy = false` under `SWARMLLM_FFN_BLOCK_COPIES=each`.
fn note_how_ffn_blocks_copy(one_copy: bool) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            one_copy,
            "DIAG: how a processor-held feed-forward's token blocks copy its weights"
        )
    });
}

/// Logged once per process: whether a split's prompt copies run beside the
/// card's work (#138 (1d)) — `beside = false` when switched off, on the legacy
/// stream, or when the card could not make a copy stream.
fn note_how_prompt_copies_run(card: &Device) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let Device::Cuda(dev) = card else {
        return;
    };
    ONCE.call_once(|| {
        tracing::info!(
            beside = prompt_copies_run_beside() && dev.copies_beside(),
            "DIAG: how a split's prompt copies reach the card"
        )
    });
}

/// A processor-held dense layer readied to read ONE prompt chunk wholly on the
/// card (#138 (1c)): its norms, biases and the RoPE rows the chunk reads are
/// copied over; its projections stay where they are and still copy their
/// weights for the call ([`QMatMul::prompt_card`]), now against an activation
/// already on the card; its KV cache stays on the processor
/// ([`LayerWeights::attend`]).
///
/// (1b) sent only the projections, so the activation crossed the link around
/// every one of them — about ten crossings a layer — and attention, RoPE, the
/// norms and the activation function ran on the processor: 1.2 s of a 3.6 s
/// 512-token forward on a 14B split, where llama.cpp takes ~1.3 s in all.
/// llama.cpp's scheduler runs the ops between an offloaded layer's matmuls on
/// the card too ("expand gpu down/up", `ggml_backend_sched_split_graph`, read
/// at `4b1a27f`), so the hidden state crosses once each way per run of
/// processor layers and only the cache's history comes up per layer.
pub(crate) struct LayerOnTheCard {
    pub(crate) weights: LayerWeights,
    /// Where the layer's own weights and cache live — the processor.
    cache_home: Device,
}

impl LayerOnTheCard {
    /// The card a chunk of `tokens` takes `layer` to: the one its projections
    /// were given ([`let_processor_layers_read_prompts_on`]), for at least
    /// [`PROMPT_ON_CARD_MIN_TOKENS`] tokens, when its feed-forward can follow
    /// — a dense one (its projections were given the card with the rest), or
    /// experts that may stack there ([`MoeFfn::prompt_card`]). Never with an
    /// adapter, whose weights stay where they were loaded.
    pub(crate) fn card_for(layer: &LayerWeights, tokens: usize, adapter: bool) -> Option<&Device> {
        card_for_a_whole_layer(&layer.attention_wq, &layer.ffn, tokens, adapter)
    }

    /// `layer` readied on `card` for a chunk of `seq_len` positions from
    /// `index_pos`. `force_contiguous` before each upload: a view's upload
    /// carries its whole buffer, and the RoPE table is the model's whole
    /// context.
    pub(crate) fn of(
        layer: &LayerWeights,
        card: &Device,
        index_pos: usize,
        seq_len: usize,
    ) -> CandleResult<Self> {
        let norm = |n: &RmsNorm| n.sent_to_card(card);
        let some_norm = |n: &Option<RmsNorm>| n.as_ref().map(norm).transpose();
        let some = |t: &Option<Tensor>| t.as_ref().map(|t| sent_to_card(t, card)).transpose();
        let rows = |t: &Tensor| rope_rows_on(t, index_pos + seq_len, card);
        let ffn = layer.ffn.readied_on(card)?;
        Ok(Self {
            weights: LayerWeights {
                attention_bq: some(&layer.attention_bq)?,
                attention_bk: some(&layer.attention_bk)?,
                attention_bv: some(&layer.attention_bv)?,
                attention_bo: some(&layer.attention_bo)?,
                attn_sinks: layer
                    .attn_sinks
                    .as_ref()
                    .map(|s| {
                        CandleResult::Ok(AttentionSinks {
                            host: s.host.clone(),
                            device: sent_to_card(&s.device, card)?,
                        })
                    })
                    .transpose()?,
                attention_norm: norm(&layer.attention_norm)?,
                attn_q_norm: some_norm(&layer.attn_q_norm)?,
                attn_k_norm: some_norm(&layer.attn_k_norm)?,
                ffn,
                ffn_norm: norm(&layer.ffn_norm)?,
                post_attention_norm: some_norm(&layer.post_attention_norm)?,
                post_ffw_norm: some_norm(&layer.post_ffw_norm)?,
                cos: rows(&layer.cos)?,
                sin: rows(&layer.sin)?,
                per_layer_embedding: layer
                    .per_layer_embedding
                    .as_ref()
                    .map(|e| e.sent_to_card(card).map(Box::new))
                    .transpose()?,
                ..layer.clone()
            },
            cache_home: Device::Cpu,
        })
    }

    /// The layer's attention on the card, its cache written and read where it
    /// lives.
    pub(crate) fn forward_attn(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        kv_cache: &mut Option<LayerKv>,
        max_seq_len: usize,
        kv_reserve: usize,
    ) -> CandleResult<Tensor> {
        self.weights.attend(
            x,
            mask,
            index_pos,
            kv_cache,
            Some(&self.cache_home),
            max_seq_len,
            kv_reserve,
            None,
        )
    }
}

/// [`LayerOnTheCard::card_for`]'s rule, for a layer of any kind whose first
/// projection is `first`.
fn card_for_a_whole_layer<'a>(
    first: &'a QMatMul,
    ffn: &FfnVariant,
    tokens: usize,
    adapter: bool,
) -> Option<&'a Device> {
    let card = first.prompt_card.as_ref()?;
    let ffn_follows = match ffn {
        FfnVariant::Dense(_) => true,
        FfnVariant::MoE(moe) => moe.prompt_card.is_some(),
    };
    (whole_layers_read_prompts_on_the_card()
        && !adapter
        && ffn_follows
        && tokens >= PROMPT_ON_CARD_MIN_TOKENS)
        .then_some(card)
}

/// The first `positions` rows of a RoPE table on `card`: what a chunk ending
/// there reads.
fn rope_rows_on(table: &Tensor, positions: usize, card: &Device) -> CandleResult<Tensor> {
    sent_to_card(&table.narrow(0, 0, positions)?.force_contiguous()?, card)
}

/// A cache's history `t`, kept on the processor, on the card (or the processor
/// standing in for one) that reads it for a prompt chunk. No card kernel reads
/// 8-bit rows (#606): the cache stays as it is kept, priced and decoded as
/// such, and what goes up is the half values its rows hold. A processor
/// standing in reads the rows themselves, as `history_beside_queries` leaves
/// them: a half cannot hold every 8-bit value times its scale, and the answer
/// would move.
fn history_sent_up(t: &Tensor, device: &Device) -> CandleResult<Tensor> {
    if t.dtype() == DType::U8 && !device.is_cpu() {
        let half = crate::inference::split::kv_write::values_of(t, DType::F16)?;
        return sent_to_card(&half, device);
    }
    sent_to_card(&t.force_contiguous()?, device)
}

impl FfnVariant {
    /// This feed-forward for one prompt chunk on `card`: a dense one's
    /// projections copy their own weights for the call, a mixture's routing
    /// goes there now.
    fn readied_on(&self, card: &Device) -> CandleResult<Self> {
        Ok(match self {
            FfnVariant::Dense(mlp) => FfnVariant::Dense(mlp.clone()),
            FfnVariant::MoE(moe) => FfnVariant::MoE(moe.routed_on(card)?),
        })
    }
}

impl LayerVariant {
    /// The card a prompt chunk of `tokens` takes this processor-held layer to,
    /// whole ([`LayerOnTheCard::card_for`] for a dense one). Qwen 3.5's two
    /// kinds go too (2027-01-01): theirs went projection by projection, three
    /// round trips a layer with the delta rule on the processor between them,
    /// and six of a 27B's 64 layers took as long as the 58 the card held.
    ///
    /// Not a layer that mixes streams, reads the table of word groups or
    /// chooses the positions it reads (Qwen4's), nor a tree's rows, whose
    /// state is kept as a flow keeps it.
    pub(crate) fn card_for_a_prompt(&self, tokens: usize, adapter: bool) -> Option<&Device> {
        let (first, ffn, plain) = match self {
            Self::Dense(w) => return LayerOnTheCard::card_for(w, tokens, adapter),
            Self::DeepSeek { .. } | Self::Inkling2(_) | Self::ShortConv(_) => return None,
            Self::Qwen35Attn { weights, ffn, .. } => {
                (&weights.wq_gate, ffn, weights.index.is_none())
            }
            Self::Qwen35Ssm {
                weights,
                words,
                ffn,
                ..
            } => (&weights.wqkv, ffn, words.is_none()),
        };
        card_for_a_whole_layer(first, ffn, tokens, adapter)
            .filter(|_| plain && !self.mixes_streams() && !tree_visibility_in_scope())
    }

    /// This Qwen 3.5 layer readied on `card` for a prompt chunk ending at
    /// `positions` — what [`LayerOnTheCard::of`] is to a dense one: the small
    /// tensors copied over, the projections left to copy their own.
    pub(crate) fn readied_on(&self, card: &Device, positions: usize) -> CandleResult<Self> {
        let up = |t: &Tensor| sent_to_card(t, card);
        let input = |n: &LayerInput| match n.as_norm() {
            Some(norm) => norm.sent_to_card(card).map(LayerInput::from),
            None => candle_core::bail!("a layer that mixes streams stays where it is"),
        };
        match self {
            Self::Qwen35Attn {
                weights,
                ffn,
                attention_norm,
                post_attention_norm,
            } => Ok(Self::Qwen35Attn {
                weights: Qwen35AttnWeights {
                    q_norm: weights.q_norm.sent_to_card(card)?,
                    k_norm: weights.k_norm.sent_to_card(card)?,
                    cos: rope_rows_on(&weights.cos, positions, card)?,
                    sin: rope_rows_on(&weights.sin, positions, card)?,
                    ..weights.clone()
                },
                ffn: ffn.readied_on(card)?,
                attention_norm: input(attention_norm)?,
                post_attention_norm: input(post_attention_norm)?,
            }),
            Self::Qwen35Ssm {
                weights,
                words: None,
                ffn,
                attention_norm,
                post_attention_norm,
            } => Ok(Self::Qwen35Ssm {
                weights: DeltaNetWeights {
                    dt_bias: up(&weights.dt_bias)?,
                    a: up(&weights.a)?,
                    conv1d: up(&weights.conv1d)?,
                    ssm_norm: weights.ssm_norm.sent_to_card(card)?,
                    ..weights.clone()
                },
                words: None,
                ffn: ffn.readied_on(card)?,
                attention_norm: input(attention_norm)?,
                post_attention_norm: input(post_attention_norm)?,
            }),
            _ => candle_core::bail!("a layer of another kind"),
        }
    }
}

/// Logged where it begins a hold (`prompt_card_hold`): a prompt's
/// processor-held projection could not run on the card (out of its memory,
/// most likely) and ran on the processor.
fn note_projection_stayed_on_the_processor(e: &candle_core::Error) {
    if let Some(narrow_for_min) = prompt_card_hold::note_prompt_card_fallback() {
        tracing::warn!(
            error = %e,
            narrow_for_min,
            "DIAG: a prompt's processor-held projection could not run on the card; the processor ran it"
        );
    }
}

/// Logged where it begins a hold (`prompt_card_hold`): a prompt's processor
/// experts could not run on the card (out of its memory, most likely) and ran
/// on the processor instead.
fn note_experts_stayed_on_the_processor(e: &candle_core::Error) {
    if let Some(narrow_for_min) = prompt_card_hold::note_prompt_card_fallback() {
        tracing::warn!(
            error = %e,
            narrow_for_min,
            "DIAG: a prompt's processor-held experts could not run on the card; the processor ran them"
        );
    }
}

/// `t` as a tensor whose data starts at the first element of its own storage
/// and runs in order — copied only when it does not. `moe_gemm_gguf` hands the
/// kernel each operand's STORAGE pointer and never reads the layout, so a view
/// (a later token chunk of the layer's input, a contiguous narrow) would be
/// read from the start of the buffer it shares.
pub(crate) fn own_storage(t: Tensor) -> CandleResult<Tensor> {
    if t.is_contiguous() && t.layout().start_offset() == 0 {
        Ok(t)
    } else {
        t.force_contiguous() // `copy` keeps the view's offset
    }
}

/// Each row's `k` highest `scores` as indices, highest first — what a layer on
/// the card routes by. One warp a row on a card (`moe_card::top_k_ids`, the
/// vendored `moe_route.cu`; a row sorted whole cost a 128-expert layer ~11 µs
/// of a decode step), candle's sort of the row elsewhere and under
/// `SWARMLLM_MOE_ROUTE_KERNELS=0`.
fn first_k_by_score(scores: &Tensor, k: usize) -> CandleResult<Tensor> {
    if let Some(ids) = moe_card::top_k_ids(scores, k)? {
        return Ok(ids);
    }
    scores
        .arg_sort_last_dim(false)?
        .narrow(candle_core::D::Minus1, 0, k)?
        .contiguous()
}

/// Each token's `k` chosen experts and their final weights, on the device the
/// scores are on: `(ids [tokens, k] u32, weights [tokens, k] f32)`, best
/// first. The device form of [`topk_host`], policy for policy — the default
/// softmax over the `k` raw picks, the full softmax at the picks without
/// renormalising, or the sigmoid at the picks with or without, and a
/// selection bias as [`topk_host`] reads one — so nothing crosses to the host.
///
/// `selection_bias` (`[n_experts]`, on the scores' device) is REQUIRED, `None`
/// where the layer has none: a router that cannot be handed one is a router
/// that chooses the wrong experts for DeepSeek-V3 and GLM-4.5 without a word.
pub(crate) fn topk_on_device(
    scores: &Tensor,
    k: usize,
    config: MoeRoutingConfig,
    selection_bias: Option<&Tensor>,
) -> CandleResult<(Tensor, Tensor)> {
    use candle_core::D;
    let scores = scores.to_dtype(candle_core::DType::F32)?.contiguous()?;
    let k = k.min(scores.dim(D::Minus1)?);
    if let Some(bias) = selection_bias {
        // llama.cpp `build_moe_ffn`: the gated scores over EVERY expert, the
        // bias added to choose, the unbiased scores at the picks to weigh.
        let probs = match config.gating_func {
            MoeGatingFunc::Softmax => candle_nn::ops::softmax_last_dim(&scores)?,
            MoeGatingFunc::Sigmoid => candle_nn::ops::sigmoid(&scores)?,
        };
        let ids = first_k_by_score(&probs.broadcast_add(bias)?, k)?;
        let w = probs.gather(&ids, D::Minus1)?;
        let w = if config.renormalize_weights {
            w.broadcast_div(&w.sum_keepdim(D::Minus1)?)?
        } else {
            w
        };
        return Ok((ids, w));
    }
    // Softmax + renormalise (Qwen 3 MoE, Mixtral): the pick and its weights
    // in ONE launch on a card, candle's bits (`moe_card::top_k_softmax`).
    if matches!(
        (config.gating_func, config.renormalize_weights),
        (MoeGatingFunc::Softmax, true)
    ) {
        if let Some(picked) = moe_card::top_k_softmax(&scores, k)? {
            return Ok(picked);
        }
    }
    // Both gates are monotonic in the raw score, so the raw order is the pick.
    let ids = first_k_by_score(&scores, k)?;
    let weights = match (config.gating_func, config.renormalize_weights) {
        (MoeGatingFunc::Softmax, true) => {
            candle_nn::ops::softmax_last_dim(&scores.gather(&ids, D::Minus1)?)?
        }
        (MoeGatingFunc::Softmax, false) => {
            candle_nn::ops::softmax_last_dim(&scores)?.gather(&ids, D::Minus1)?
        }
        (MoeGatingFunc::Sigmoid, renorm) => {
            let w = candle_nn::ops::sigmoid(&scores.gather(&ids, D::Minus1)?)?;
            if renorm {
                w.broadcast_div(&w.sum_keepdim(D::Minus1)?)?
            } else {
                w
            }
        }
    };
    Ok((ids, weights))
}

/// Select top-k indices and weights from a RAW router-logit vector on CPU,
/// applying the gating function + optional renormalization specified by
/// `config`.
///
/// **Softmax + renormalize** (default; Mixtral / Qwen3-MoE
/// `norm_topk_prob=true` / DeepSeek-V3 default / Llama 4) takes the fast
/// path that exploits the algebraic identity
/// `softmax(raw[topk]) ≡ softmax(raw)[topk] / Σ_{j∈topk} softmax(raw)[j]`
/// — same numerical result, but `O(k)` work instead of
/// `O(n_experts)` softmax + `O(k)` renormalize. Picking is monotonic
/// in `raw` because softmax is monotonic, so sorting raw scores directly
/// yields the same top-k as sorting softmax probabilities.
///
/// **Softmax + no renormalize** (DeepSeek-V2 strict, Qwen3-MoE with
/// `norm_topk_prob=false`) computes the full softmax once, then takes
/// the top-k probabilities directly. Output weights sum to less than 1.
///
/// **Sigmoid + renormalize** (DeepSeek-V3 with weights_norm=true) applies
/// sigmoid element-wise (no `Σ = 1` constraint), picks top-k by score,
/// then renormalizes so weights sum to 1.
///
/// **Sigmoid + no renormalize** picks top-k sigmoid scores directly.
///
/// References: llama.cpp `build_moe_ffn`
/// (`llama_expert_gating_func_type` + `norm_topk_prob`),
/// `transformers` `modeling_deepseek_v3.py::topk_weights`, Mixtral
/// `modeling_mixtral.py::sparse_mixtral_block`.
///
/// Test-only since 2026-09-25: the forward routes a whole layer from one host
/// copy through [`topk_host`]; this tensor-in, tensor-out form is what the
/// routing-policy tests were written against.
#[cfg(test)]
pub(crate) fn topk_cpu(
    scores: &Tensor,
    k: usize,
    config: MoeRoutingConfig,
) -> CandleResult<(Tensor, Tensor)> {
    let device = scores.device();
    let scores_vec: Vec<f32> = scores.to_vec1()?;
    let (indices, weights) = topk_host(&scores_vec, k, config, None);
    let k = indices.len();
    let idx_i64: Vec<i64> = indices.iter().map(|&i| i as i64).collect();
    Ok((
        Tensor::from_vec(idx_i64, (k,), device)?,
        Tensor::from_vec(weights, (k,), device)?,
    ))
}

/// `topk_cpu`'s routing on a host slice of one token's raw router logits: the
/// chosen experts, best first, and their FINAL weights.
///
/// Host-side because the choice is data-dependent control flow, and
/// [`MoeFfn::forward`] copies a whole layer's router scores off the device ONCE
/// and routes every token here — it used to call `topk_cpu` per token, which
/// is a device→host copy, two host→device copies and a softmax launch per
/// token per layer.
///
/// `SWARMLLM_TRACE_EXPERTS=<file>`: every one-token routing call on the
/// processor (`MoeFfn::route`) appends the experts it chose as one line, so a
/// decode step writes one line per mixture-of-experts layer, in the order the
/// forward runs them. How often consecutive tokens reuse experts, and what a
/// card holding experts by use rather than by layer would hit, are read off
/// such a trace (`docs/DIAGNOSTICS.md` § "Which experts a reply uses"). Read
/// once; unset, a routing call pays one load of a `OnceLock`.
fn trace_experts(ids: &[usize]) {
    use std::io::Write;
    static SINK: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let sink = SINK.get_or_init(|| {
        let path = std::env::var_os("SWARMLLM_TRACE_EXPERTS")?;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(std::sync::Mutex::new)
    });
    if let Some(file) = sink {
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        let line: Vec<String> = sorted.iter().map(usize::to_string).collect();
        if let Ok(mut f) = file.lock() {
            let _ = writeln!(f, "{}", line.join(" "));
        }
    }
}

/// The softmax-over-k of the default policy is computed here the way
/// `candle_nn::ops::softmax` computes it (max, `exp(x - max)` in order, an
/// in-order sum, divide), so on the processor the weights are the bits the
/// candle op produced.
///
/// `selection_bias` (one figure per expert) is REQUIRED, `None` where the layer
/// has none — see [`topk_host_biased`].
pub(crate) fn topk_host(
    scores_vec: &[f32],
    k: usize,
    config: MoeRoutingConfig,
    selection_bias: Option<&[f32]>,
) -> (Vec<usize>, Vec<f32>) {
    if let Some(bias) = selection_bias {
        return topk_host_biased(scores_vec, k, config, bias);
    }
    let n = scores_vec.len();
    let k = k.min(n);

    // Apply the gating function to ALL scores. Sigmoid we always need to
    // realize element-wise (top-k by sigmoid score = top-k by raw, since
    // sigmoid is monotonic — but the WEIGHTS need the sigmoid value).
    // Softmax has the fast-path identity that skips the all-experts
    // softmax when renormalizing.
    let gated_all: Option<Vec<f32>> = match (config.gating_func, config.renormalize_weights) {
        (MoeGatingFunc::Softmax, true) => None,
        (MoeGatingFunc::Softmax, false) => {
            // Need the full softmax so we can take the (un-renormalized)
            // probabilities at the top-k positions directly.
            let max = scores_vec.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = scores_vec.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            if sum > 0.0 {
                for v in exps.iter_mut() {
                    *v /= sum;
                }
            }
            Some(exps)
        }
        (MoeGatingFunc::Sigmoid, _) => Some(
            scores_vec
                .iter()
                .map(|s| 1.0 / (1.0 + (-s).exp()))
                .collect(),
        ),
    };

    // Pick top-k by the (raw or sigmoid) score — sort is the same in
    // either case because both are monotonic in `raw`.
    let mut indices: Vec<usize> = (0..n).collect();
    let sort_key: &[f32] = gated_all.as_deref().unwrap_or(scores_vec);
    indices.sort_by(|&a, &b| {
        sort_key[b]
            .partial_cmp(&sort_key[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    indices.truncate(k);

    // Build the weights vector — semantics depend on gating + renorm.
    let weights: Vec<f32> = match (config.gating_func, config.renormalize_weights) {
        (MoeGatingFunc::Softmax, true) => {
            // Fast path: softmax(raw[topk]) ≡ renorm(softmax(raw)[topk])
            // Apply softmax-over-k at the end via candle.
            indices.iter().map(|&i| scores_vec[i]).collect()
        }
        (MoeGatingFunc::Softmax, false) => {
            // Take probabilities at top-k positions directly.
            let probs = gated_all
                .as_ref()
                .expect("gated_all set for softmax+no_norm");
            indices.iter().map(|&i| probs[i]).collect()
        }
        (MoeGatingFunc::Sigmoid, renorm) => {
            let probs = gated_all.as_ref().expect("gated_all set for sigmoid");
            let topk_probs: Vec<f32> = indices.iter().map(|&i| probs[i]).collect();
            if renorm {
                let sum: f32 = topk_probs.iter().sum();
                if sum > 0.0 {
                    topk_probs.iter().map(|w| w / sum).collect()
                } else {
                    topk_probs
                }
            } else {
                topk_probs
            }
        }
    };

    // Only the Softmax+renorm fast path still needs its softmax over the k
    // picks — the others already produced final weights.
    let weights = if matches!(
        (config.gating_func, config.renormalize_weights),
        (MoeGatingFunc::Softmax, true)
    ) {
        softmax_like_candle(&weights)
    } else {
        weights
    };
    (indices, weights)
}

/// [`topk_host`] for a layer with a selection bias (DeepSeek-V3, GLM-4.5's
/// `exp_probs_b`), llama.cpp `build_moe_ffn` op for op: every expert's GATED
/// score (the softmax over ALL of them, or the sigmoid) plus its bias chooses
/// the `k`; the weights are the UNBIASED gated scores at the picks,
/// renormalised over them where the config says. The bias moves which experts
/// run, never how much each counts — and with it the raw score's order is no
/// longer the pick, so none of the unbiased fast paths applies.
fn topk_host_biased(
    scores: &[f32],
    k: usize,
    config: MoeRoutingConfig,
    bias: &[f32],
) -> (Vec<usize>, Vec<f32>) {
    let n = scores.len();
    let k = k.min(n);
    let probs: Vec<f32> = match config.gating_func {
        MoeGatingFunc::Softmax => softmax_like_candle(scores),
        MoeGatingFunc::Sigmoid => scores.iter().map(|s| 1.0 / (1.0 + (-s).exp())).collect(),
    };
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| {
        (probs[b] + bias[b])
            .partial_cmp(&(probs[a] + bias[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    indices.truncate(k);
    let picked: Vec<f32> = indices.iter().map(|&i| probs[i]).collect();
    let weights = if config.renormalize_weights {
        let sum: f32 = picked.iter().sum();
        if sum > 0.0 {
            picked.iter().map(|w| w / sum).collect()
        } else {
            picked
        }
    } else {
        picked
    };
    (indices, weights)
}

/// `candle_nn::ops::softmax` over a short host vector, in its order of
/// operations: max, `exp(x - max)`, an in-order sum, divide.
fn softmax_like_candle(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let num: Vec<f32> = xs.iter().map(|&x| (x - max).exp()).collect();
    let mut den = 0f32;
    for &v in &num {
        den += v;
    }
    num.iter().map(|&v| v / den).collect()
}

/// `act(gate) * up` for a mixture-of-experts layer's [`MoeFfn::activation`] —
/// the products [`Mlp::forward`] takes for a gated dense layer, op for op.
fn gated(activation: Activation, gate: &Tensor, up: &Tensor) -> CandleResult<Tensor> {
    match activation {
        Activation::SiLU => crate::inference::fast_math::silu_mul(gate, up),
        Activation::Gelu => crate::inference::fast_math::gelu_mul(gate, up),
        Activation::SwigluOai => crate::inference::fast_math::swiglu_oai_mul(gate, up),
        Activation::Situ => crate::inference::fast_math::situ_mul(gate, up),
    }
}

/// One expert's gated feed-forward over the tokens routed to it, blocked on the
/// token axis exactly as [`Mlp::forward`] is.
///
/// Routing means each expert usually sees a fraction of the tokens, which is
/// why this was not the path that OOM'd first — but a fraction is not a bound.
/// A router that sends most tokens to one expert reproduces the dense shape:
/// `gate_out`, `up_out`, their activation and their product are all
/// `[tokens, intermediate]` and live at the same moment, which is what exhausted
/// a 6 GB card on the dense path.
///
/// Exact for the same reason: every step here treats each token independently,
/// so splitting rows changes only how many are materialised at once.
///
/// `bias`: the expert's gate, up and down rows ([`ExpertBiases::rows_of`]),
/// added where llama.cpp adds them — gate and up before the activation, down
/// on its output (the caller weighs it after). `scale`: its
/// [`MoeFfn::gate_up_scales`] figure, on gate and up before their biases.
fn expert_ffn(
    batch_input: &Tensor,
    expert: &ExpertFfn,
    activation: Activation,
    scale: Option<f32>,
    bias: Option<&[Tensor; 3]>,
) -> CandleResult<Tensor> {
    let tokens = batch_input.dim(0)?;
    // The gate is [intermediate, hidden]; the projection widens to its dim 0.
    let intermediate = expert.gate.out_features()?;
    let block = if tokens < MLP_MIN_TOKENS_TO_BLOCK || intermediate == 0 {
        tokens
    } else {
        (MLP_INTERMEDIATE_BUDGET_ELEMS / intermediate).clamp(1, tokens)
    };

    let run = |input: &Tensor| -> CandleResult<Tensor> {
        // Gate and up read the same activation: quantize it once, as the
        // dense `Mlp` does (`QMatMul::forward_shared`).
        let mut gate_up = QMatMul::forward_shared(input, &[&expert.gate, &expert.up])?;
        if let Some(scale) = scale {
            for out in &mut gate_up {
                *out = (&*out * f64::from(scale))?;
            }
        }
        let combined = match bias {
            Some([g, u, _]) => gated(
                activation,
                &gate_up[0].broadcast_add(g)?,
                &gate_up[1].broadcast_add(u)?,
            )?,
            None => gated(activation, &gate_up[0], &gate_up[1])?,
        };
        let down = expert.down.forward(&combined)?;
        match bias {
            Some([_, _, d]) => down.broadcast_add(d),
            None => Ok(down),
        }
    };

    if block >= tokens {
        return run(batch_input);
    }

    let mut parts: Vec<Tensor> = Vec::with_capacity(tokens.div_ceil(block));
    let mut start = 0usize;
    while start < tokens {
        let len = block.min(tokens - start);
        let slice = batch_input.narrow(0, start, len)?.contiguous()?;
        parts.push(run(&slice)?);
        start += len;
    }
    Tensor::cat(&parts, 0)
}

impl MoeFfn {
    /// MoE forward pass with batched expert dispatch.
    ///
    /// 1. Router: x.matmul(gate.t()) → softmax scores → topk per token
    /// 2. Group tokens by assigned expert
    /// 3. For each expert: batched gated FFN on all assigned tokens at once
    /// 4. Scatter weighted results back to token positions
    /// 5. Add shared expert output (if present)
    ///
    /// A layer with a dense branch beside its experts ([`Self::beside`]) is
    /// refused: it reads the residual stream as well, which only
    /// [`FfnVariant::forward`] is handed.
    pub(crate) fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        if self.beside.is_some() {
            candle_core::bail!(
                "a mixture-of-experts layer with a dense branch beside it reads the \
                 residual stream too: FfnVariant::forward runs it"
            );
        }
        self.forward_routed_by(x, None)
    }

    /// The routed experts (and any shared expert) over `x`, routed on
    /// `router_x` where it is given — Gemma 4 routes on its own norm of the
    /// residual stream ([`DenseBeside::router_norm`]) — and on `x` otherwise.
    fn forward_routed_by(&self, x: &Tensor, router_x: Option<&Tensor>) -> CandleResult<Tensor> {
        // Named by where the EXPERTS run, wherever the activation is: a
        // card-held layer whose experts stay in RAM (#138 (3)) is processor
        // time for a decode step.
        let tokens = x.elem_count() / x.dim(candle_core::D::Minus1)?.max(1);
        let stage = if self.card_for_prompt(x).is_some() {
            P::MoeSentToCard
        } else if self.bank_serves(tokens, x) {
            P::MoeCard
        } else if self.experts_on_the_processor() {
            P::MoeCpu
        } else {
            P::MoeCard
        };
        crate::inference::prof::timed!(stage, self.forward_untimed(x, router_x))
    }

    /// Does a forward of `tokens` tokens of `x` read this layer's experts from
    /// the card through its expert bank (#366 (5))?
    pub(crate) fn bank_serves(&self, tokens: usize, x: &Tensor) -> bool {
        self.bank.as_deref().is_some_and(|b| b.serves(tokens, x))
    }

    /// Are this layer's routed experts held in the machine's memory — a
    /// processor-held layer's, or a card-held layer's kept in RAM (#138 (3))?
    /// True of a layer with an expert bank too: what its bank serves is asked
    /// of [`Self::bank_serves`].
    pub(crate) fn experts_on_the_processor(&self) -> bool {
        self.stacked.is_none()
            && self
                .experts
                .first()
                .is_some_and(|e| e.gate.weight_is_on_the_processor())
    }

    fn forward_untimed(&self, x: &Tensor, router_x: Option<&Tensor>) -> CandleResult<Tensor> {
        let (b_sz, seq_len, hidden) = x.dims3()?;
        let num_tokens = b_sz * seq_len;
        let x_flat = x.reshape((num_tokens, hidden))?;
        let router_flat = router_x
            .map(|r| r.reshape((num_tokens, hidden)))
            .transpose()?;
        if let Some(stacked) = &self.stacked {
            let routed = self.experts_on_the_card(
                &x_flat,
                router_flat.as_ref(),
                ExpertSource::Stack(stacked),
            )?;
            return self
                .add_shared_expert(&x_flat, routed)?
                .reshape((b_sz, seq_len, hidden));
        }
        // A short forward of a layer with an expert bank reads every expert
        // from the card, the missing ones copied in first (#366 (5)); a longer
        // one leaves the bank as it is and stacks its picks on the card from
        // where the bank holds them (`card_for_prompt`), or with no card
        // offered goes the processor's way below.
        if let Some(bank) = self
            .bank
            .as_deref()
            .filter(|b| b.serves(num_tokens, &x_flat))
        {
            let routed =
                self.experts_on_the_card(&x_flat, router_flat.as_ref(), ExpertSource::Bank(bank))?;
            return self
                .add_shared_expert(&x_flat, routed)?
                .reshape((b_sz, seq_len, hidden));
        }
        let expert_batches = self.route(router_flat.as_ref().unwrap_or(&x_flat))?;
        if let Some(card) = self.card_for_prompt(x) {
            match self.processor_experts_on_the_card(card, &x_flat, &expert_batches) {
                Ok(routed) => {
                    return self
                        .add_shared_expert(&x_flat, routed)?
                        .reshape((b_sz, seq_len, hidden));
                }
                // Out of card memory, most likely: the processor answers this
                // call exactly as it did before the card was offered.
                Err(e) => note_experts_stayed_on_the_processor(&e),
            }
        }
        // The processor runs them: an activation on the card — a processor
        // layer run whole there for a prompt (`LayerOnTheCard`), or a card
        // layer keeping its experts in RAM (#138 (3), llama.cpp's
        // `--n-cpu-moe`: the router's scores come down in `route`) — comes
        // down once for them, and their answer goes back.
        let experts_here = self.experts_on_the_processor();
        let x_here = if experts_here && !x_flat.device().is_cpu() {
            x_flat.to_device(&Device::Cpu)?
        } else {
            x_flat.clone()
        };
        let products = || {
            if self.experts_fit_one_region(&x_here, &expert_batches) {
                self.experts_in_one_region(&x_here, &expert_batches, num_tokens, hidden)
            } else {
                self.experts_one_at_a_time(&x_here, &expert_batches, num_tokens, hidden)
            }
        };
        let routed = if experts_here {
            crate::inference::prof::timed!(P::MoeCpuProducts, products()?)
        } else {
            products()?
        };
        self.add_shared_expert(&x_flat, routed.to_device(x_flat.device())?)?
            .reshape((b_sz, seq_len, hidden))
    }

    /// This layer with its router and its shared expert's gate copied to
    /// `card`, for a processor layer run whole there for a prompt chunk
    /// ([`LayerOnTheCard`]): routing reads the activation where it lies, and
    /// the experts and shared expert still copy their weights for the call.
    fn routed_on(&self, card: &Device) -> CandleResult<Self> {
        Ok(Self {
            gate: sent_to_card(&self.gate, card)?,
            shared_gate_inp: self
                .shared_gate_inp
                .as_ref()
                .map(|w| sent_to_card(w, card))
                .transpose()?,
            expert_scales: self
                .expert_scales
                .as_ref()
                .map(|s| {
                    CandleResult::Ok(ExpertScales {
                        host: s.host.clone(),
                        device: sent_to_card(&s.device, card)?,
                    })
                })
                .transpose()?,
            selection_bias: self
                .selection_bias
                .as_ref()
                .map(|s| {
                    CandleResult::Ok(ExpertScales {
                        host: s.host.clone(),
                        device: sent_to_card(&s.device, card)?,
                    })
                })
                .transpose()?,
            // The experts stay on the processor, and their biases with them.
            router_bias: self
                .router_bias
                .as_ref()
                .map(|b| sent_to_card(b, card))
                .transpose()?,
            beside: self
                .beside
                .as_ref()
                .map(|b| b.norms_on(card).map(Box::new))
                .transpose()?,
            ..self.clone()
        })
    }

    /// Could this layer's per-expert weights be stacked for the card kernel?
    /// Every expert quantized on the processor, one type and shape per
    /// projection, and types the kernel reads ([`StackedExperts::fit`]).
    pub(crate) fn experts_could_stack_on_a_card(&self) -> bool {
        let Some(first) = self.experts.first() else {
            return false;
        };
        let quantized = |w: &QMatMul| {
            w.quantized_weight()
                .filter(|q| q.device().is_cpu())
                .cloned()
        };
        let projections =
            |e: &ExpertFfn| [quantized(&e.gate), quantized(&e.up), quantized(&e.down)];
        let [Some(gate), Some(up), Some(down)] = projections(first) else {
            return false;
        };
        let same = |a: &QTensor, b: &QTensor| a.dtype() == b.dtype() && a.shape() == b.shape();
        let uniform = self.experts.iter().all(|e| match projections(e) {
            [Some(g), Some(u), Some(d)] => same(&g, &gate) && same(&u, &up) && same(&d, &down),
            _ => false,
        });
        let width = |q: &QTensor| q.shape().dims().last().copied().unwrap_or(0);
        uniform
            && self.experts.len() == self.gate.dim(0).unwrap_or(0)
            && StackedExperts::fit(
                true,
                [gate.dtype(), up.dtype(), down.dtype()],
                [width(&gate), width(&down)],
                self.routing,
            )
    }

    /// The card this call's experts go to: a processor-held layer given one
    /// ([`Self::prompt_card`]), on a prompt of at least
    /// [`PROMPT_ON_CARD_MIN_TOKENS`] tokens ([`prompt_card_for`]).
    fn card_for_prompt(&self, x: &Tensor) -> Option<&Device> {
        match self.bank.as_deref() {
            Some(bank) => {
                let tokens = x.dims().iter().rev().skip(1).product::<usize>();
                bank.card_for(self.prompt_card.as_ref(), tokens, x)
                    .or_else(|| prompt_card_for(self.prompt_card.as_ref(), x))
            }
            None => prompt_card_for(self.prompt_card.as_ref(), x),
        }
    }

    /// Card bytes a prompt's stack of this layer's experts holds, a slot for
    /// every one of them.
    fn prompt_stack_bytes(&self) -> usize {
        let Some(e) = self.experts.first() else {
            return 0;
        };
        let bytes = |w: &QMatMul| {
            w.quantized_weight()
                .map_or(0, |q| q.storage_size_in_bytes())
        };
        self.experts.len() * (bytes(&e.gate) + bytes(&e.up) + bytes(&e.down))
    }

    /// [`picks_rows_bytes`] of this layer.
    pub(crate) fn bytes_a_tokens_picks_hold(&self) -> usize {
        let Some(e) = self.experts.first() else {
            return 0;
        };
        let (Ok(hidden), Ok(mid)) = (e.down.out_features(), e.up.out_features()) else {
            return 0;
        };
        let downs = if self.expert_biases.is_some() { 3 } else { 1 };
        picks_rows_bytes(self.n_experts_used, hidden, mid, downs)
    }

    /// The most tokens whose picks one call of the kernel reading this layer's
    /// copied experts takes ([`Self::stacked_products`]). A forward priced for
    /// more than it held leaves the next one's price short by them.
    fn most_picks_at_once(&self) -> usize {
        let format = |w: &QMatMul| w.quantized_weight().map(|q| q.dtype());
        let formats = self
            .experts
            .first()
            .and_then(|e| Some([format(&e.gate)?, format(&e.up)?, format(&e.down)?]));
        let mmq = match (&self.prompt_card, formats) {
            (Some(card), Some(f)) => moe_card::mmq_may_take_stacks_of(f, card),
            _ => false,
        };
        let pairs = if mmq {
            moe_card::MMQ_PAIRS_PER_CALL
        } else {
            STACKED_IDS_PER_CALL
        };
        (pairs / self.n_experts_used.max(1)).max(1)
    }

    /// A processor-held layer's routed experts for a prompt, run on `card`:
    /// routed on the processor as ever, each projection's CHOSEN experts copied
    /// to a stack on the card ([`QTensor::stack_some`] — llama.cpp copies only
    /// the used experts too; a banked layer's from where its bank holds them,
    /// [`moe_bank::ExpertBank::stack_for_prompt`]), then [`Self::stacked_products`] as a card layer
    /// runs them; the answer comes back to the processor. The stacks live for
    /// this call only, from the card's memory pool — which the forward primed
    /// for them (`SplitModel::prime_pool_for_prompt`, #292).
    fn processor_experts_on_the_card(
        &self,
        card: &Device,
        x_flat: &Tensor,
        batches: &[Vec<(usize, f32)>],
    ) -> CandleResult<Tensor> {
        let num_tokens = x_flat.dim(0)?;
        let n_experts = self.experts.len();
        let k = self.n_experts_used.clamp(1, n_experts);
        // Each token's picks, from the routing grouped by expert.
        let (mut ids, mut weights) = (vec![0u32; num_tokens * k], vec![0f32; num_tokens * k]);
        let mut picked = vec![0usize; num_tokens];
        for (e, batch) in batches.iter().enumerate() {
            for &(t, w) in batch {
                let slot = picked[t];
                if slot >= k {
                    candle_core::bail!("token {t} routed to more than {k} experts");
                }
                (ids[t * k + slot], weights[t * k + slot]) = (e as u32, w);
                picked[t] += 1;
            }
        }
        if picked.iter().any(|&n| n != k) {
            candle_core::bail!("a token routed to fewer than {k} experts");
        }
        let used: Vec<usize> = (0..n_experts).filter(|&e| !batches[e].is_empty()).collect();
        // Each projection's picked experts, by slot.
        let parts = |w: fn(&ExpertFfn) -> &QMatMul| -> CandleResult<Vec<(usize, &QTensor)>> {
            used.iter()
                .map(|&e| match w(&self.experts[e]).quantized_weight() {
                    Some(q) => Ok((e, q.as_ref())),
                    None => candle_core::bail!("expert {e} is not quantized"),
                })
                .collect()
        };
        let stack = |w: fn(&ExpertFfn) -> &QMatMul| -> CandleResult<std::sync::Arc<QTensor>> {
            Ok(std::sync::Arc::new(QTensor::stack_some(
                card,
                n_experts,
                &parts(w)?,
            )?))
        };
        // A banked layer's picks come from where its bank holds them — the
        // ones in a slot card to card — never all of them over the bus, in a
        // stack of the picked experts alone, its picks numbered by entry
        // (#366 (5)).
        let bank = self
            .bank
            .as_deref()
            .filter(|b| b.on(card) && moe_bank::prompts_stack_from_the_bank());
        let arriving = match bank {
            None if card.is_cuda() && ArrivingExperts::chosen() => Some(ArrivingExperts::new(
                card,
                n_experts,
                [parts(|e| &e.gate)?, parts(|e| &e.up)?, parts(|e| &e.down)?],
            )?),
            _ => None,
        };
        let mut picks_by_expert = Vec::new();
        let stacked = crate::inference::prof::timed!(
            P::ExpertsToCard,
            match (bank, &arriving) {
                (_, Some(arriving)) => arriving.stacked.clone(),
                (Some(bank), None) => {
                    let mut entry = vec![0u32; n_experts];
                    for (j, &e) in used.iter().enumerate() {
                        entry[e] = j as u32;
                    }
                    picks_by_expert.clone_from(&ids);
                    for id in &mut ids {
                        *id = entry[*id as usize];
                    }
                    let [gate, up, down] = bank.stack_for_prompt(&used)?;
                    StackedExperts { gate, up, down }
                }
                (None, None) => StackedExperts {
                    gate: stack(|e| &e.gate)?,
                    up: stack(|e| &e.up)?,
                    down: stack(|e| &e.down)?,
                },
            }
        );
        let x = x_flat.to_device(card)?;
        let ids = Tensor::from_vec(ids, (num_tokens, k), card)?;
        let weights = Tensor::from_vec(weights, (num_tokens, k), card)?;
        let entries = match bank {
            Some(_) => {
                let experts: Vec<u32> = used.iter().map(|&e| e as u32).collect();
                Some(Tensor::from_vec(experts, used.len(), card)?)
            }
            None => None,
        };
        let source = match (&arriving, &entries) {
            (Some(arriving), _) => ExpertSource::Arriving(arriving),
            (None, Some(experts)) => ExpertSource::Picked(&stacked, experts),
            (None, None) => ExpertSource::Stack(&stacked),
        };
        let block = copied_experts_block().map_or(num_tokens, |b| b.max(picks_allowed_at_once()));
        let (routed, widest) = self.stacked_products(&x, source, k, block, |_, start, len| {
            Ok((ids.narrow(0, start, len)?, weights.narrow(0, start, len)?))
        })?;
        note_picks_held(widest);
        if let Some(bank) = bank.filter(|_| moe_bank::a_prompt_leaves_its_experts()) {
            let stacks = [&*stacked.gate, &*stacked.up, &*stacked.down];
            bank.keep_from_a_prompt(&used, stacks, &picks_by_expert, k)?;
        }
        routed.to_device(x_flat.device())
    }

    /// Every token's chosen experts and weights, grouped by expert: entry `e`
    /// lists `(token, weight)` for each token routed to expert `e`.
    pub(crate) fn route(&self, x_flat: &Tensor) -> CandleResult<Vec<Vec<(usize, f32)>>> {
        // Router scores: [num_tokens, n_experts]
        let router_scores = self.router_scores(x_flat)?;
        let n_experts = self.gate.dim(0)?;

        // Phase 1: route every token from ONE host copy of the layer's scores.
        // Per token this was a device→host copy, two host→device copies and a
        // softmax launch — a long prompt on a card paid each of them per token
        // per layer (FUTURE_WORK #114d). llama.cpp keeps routing on the device
        // (`argsort_top_k` + `mul_mat_id`); one copy per layer is the step that
        // needs no new kernel.
        let scores_host: Vec<f32> = router_scores
            .to_dtype(candle_core::DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let mut expert_batches: Vec<Vec<(usize, f32)>> = vec![vec![]; n_experts];
        let scale = self.expert_scales.as_ref().map(|s| &s.host[..]);
        if scale.is_some_and(|s| s.len() != n_experts) {
            candle_core::bail!(
                "{} expert scales for {n_experts} experts",
                scale.map_or(0, <[f32]>::len)
            );
        }
        let bias = self.selection_bias.as_ref().map(|b| &b.host[..]);
        if bias.is_some_and(|b| b.len() != n_experts) {
            candle_core::bail!(
                "{} expert selection biases for {n_experts} experts",
                bias.map_or(0, <[f32]>::len)
            );
        }
        let one_token = scores_host.len() == n_experts;
        for (pos, token_scores) in scores_host.chunks_exact(n_experts).enumerate() {
            let (indices, weights) =
                topk_host(token_scores, self.n_experts_used, self.routing, bias);
            if one_token {
                trace_experts(&indices);
            }
            for (expert_idx, w) in indices.into_iter().zip(weights) {
                let w = scale.map_or(w, |s| w * s[expert_idx]);
                expert_batches[expert_idx].push((pos, w));
            }
        }
        Ok(expert_batches)
    }

    /// The router's logits for `x` `[tokens, hidden]`: `[tokens, n_experts]`,
    /// plus the router's bias where the layer has one ([`Self::router_bias`]).
    /// The ONE place a router is read — [`Self::route`] on the host and
    /// [`Self::experts_on_the_card`] on a card.
    fn router_scores(&self, x: &Tensor) -> CandleResult<Tensor> {
        biased(x.matmul(&self.gate.t()?)?, self.router_bias.as_ref())
    }

    /// May [`Self::experts_in_one_region`] answer this call? f32 on the
    /// processor against quantized experts, unless `SWARMLLM_MOE_CPU=per-expert`
    /// asks for the old path (A/B switch).
    pub(crate) fn experts_fit_one_region(&self, x: &Tensor, batches: &[Vec<(usize, f32)>]) -> bool {
        static PER_EXPERT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let per_expert = *PER_EXPERT
            .get_or_init(|| std::env::var("SWARMLLM_MOE_CPU").as_deref() == Ok("per-expert"));
        !per_expert
            && x.device().is_cpu()
            && x.dtype() == candle_core::DType::F32
            && batches.iter().zip(&self.experts).all(|(batch, e)| {
                batch.is_empty()
                    || [&e.gate, &e.up, &e.down]
                        .iter()
                        .all(|w| w.quantized_weight().is_some_and(|q| q.device().is_cpu()))
            })
    }

    /// The routed experts on the processor, as llama.cpp's `mul_mat_id` runs
    /// them: every chosen expert's gate and up in ONE parallel region, then
    /// every down in another (`candle_core::quantized::matmul_many`), each
    /// task applying 64 rows of one expert's weight to all of that expert's
    /// tokens. The input is quantized once per activation type. The
    /// per-expert path ran ~24 parallel regions and ~80 tensor ops per layer
    /// for one decoded token, and for a 681-token prompt 384 regions of ~12
    /// tasks each (FUTURE_WORK #138). A long prompt runs
    /// [`MOE_PAIRS_PER_REGION`] pairs at a time.
    ///
    /// Bit-identical to [`Self::experts_one_at_a_time`]: each output is the
    /// same `vec_dot` over the same quantized operands (`vec_dot_rows`, which
    /// `k_quants::matmul` also uses, is bit-identical to it by contract),
    /// `silu_mul_into` is the kernel `silu_mul` runs (every element on its
    /// vector lanes while the intermediate width is a multiple of 8, as every
    /// real model's is), and the pairs are summed in the order `index_add`
    /// sums them — expert order, from zero. Pinned by
    /// `one_region_experts_are_bit_identical_to_one_at_a_time`.
    pub(crate) fn experts_in_one_region(
        &self,
        x_flat: &Tensor,
        batches: &[Vec<(usize, f32)>],
        num_tokens: usize,
        hidden: usize,
    ) -> CandleResult<Tensor> {
        self.experts_in_regions_of(x_flat, batches, num_tokens, hidden, MOE_PAIRS_PER_REGION)
    }

    /// [`Self::experts_in_one_region`], `pairs` (token, expert) pairs per
    /// region, in whole tokens.
    pub(crate) fn experts_in_regions_of(
        &self,
        x_flat: &Tensor,
        batches: &[Vec<(usize, f32)>],
        num_tokens: usize,
        hidden: usize,
        pairs: usize,
    ) -> CandleResult<Tensor> {
        let mut out = vec![0f32; num_tokens * hidden];
        if !out.is_empty() {
            let xs: Vec<f32> = x_flat.flatten_all()?.to_vec1()?;
            let tokens_per_region = (pairs / self.n_experts_used.max(1)).max(1);
            for (i, rows) in out.chunks_mut(tokens_per_region * hidden).enumerate() {
                let start = i * tokens_per_region;
                let tokens = start..start + rows.len() / hidden;
                let xs = &xs[tokens.start * hidden..tokens.end * hidden];
                self.experts_for_tokens(xs, batches, tokens, hidden, rows)?;
            }
        }
        Tensor::from_vec(out, (num_tokens, hidden), x_flat.device())
    }

    /// One region of [`Self::experts_in_regions_of`]: `xs` holds the rows of
    /// `tokens` (indices among the call's), `out` receives theirs, zeroed.
    fn experts_for_tokens(
        &self,
        xs: &[f32],
        batches: &[Vec<(usize, f32)>],
        tokens: std::ops::Range<usize>,
        hidden: usize,
        out: &mut [f32],
    ) -> CandleResult<()> {
        use candle_core::quantized::{matmul_many, MatMulJob, QuantizedRows};
        use rayon::prelude::*;
        let qtensor = |w: &QMatMul| -> CandleResult<std::sync::Arc<QTensor>> {
            match w.quantized_weight() {
                Some(t) => Ok(t.clone()),
                None => candle_core::bail!("experts_in_one_region: a dequantized expert"),
            }
        };
        // `xs` quantized for `w`'s activation type — once per type, not per weight.
        let quantized_for = |cache: &mut Vec<QuantizedRows>, w: &QTensor, xs: &[f32]| {
            if let Some(at) = cache.iter().position(|q| q.fits(w)) {
                return CandleResult::Ok(at);
            }
            cache.push(w.quantize_rows(xs)?);
            Ok(cache.len() - 1)
        };
        // Every chosen expert, in expert order — the order `index_add` sums
        // them — with its pairs: (token row in this region, weight).
        type Chosen = ([std::sync::Arc<QTensor>; 3], Vec<(usize, f32)>);
        let mut chosen: Vec<Chosen> = Vec::new();
        let mut chosen_experts: Vec<usize> = Vec::new();
        for (e, batch) in batches.iter().enumerate() {
            let pairs: Vec<(usize, f32)> = batch
                .iter()
                .filter(|(pos, _)| tokens.contains(pos))
                .map(|&(pos, w)| (pos - tokens.start, w))
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let expert = self.experts.get(e).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "router chose expert {e} of a layer holding {}",
                    self.experts.len()
                ))
            })?;
            let weights = [
                qtensor(&expert.gate)?,
                qtensor(&expert.up)?,
                qtensor(&expert.down)?,
            ];
            chosen.push((weights, pairs));
            chosen_experts.push(e);
        }
        let intermediate = match chosen.first() {
            Some(([gate, ..], _)) => gate.shape().dims2()?.0,
            None => return Ok(()),
        };
        let biases = self.expert_biases.as_ref();
        if biases.is_some_and(|b| {
            b.gate.width != intermediate || b.up.width != intermediate || b.down.width != hidden
        }) {
            candle_core::bail!("expert biases of the wrong width for this layer");
        }
        let n_pairs: usize = chosen.iter().map(|(_, pairs)| pairs.len()).sum();
        let split = n_pairs >= MOE_PAIRS_TO_SPLIT_HOST_WORK;

        // Gate and up read each pair's token row: the region's rows quantized
        // once per activation type, each expert's copied out of them. On
        // Llama 4 (`weight_before_ffn`) a pair reads its row scaled by its
        // weight first, as `broadcast_mul` scales it.
        let scaled: Vec<f32>;
        let (source, source_rows): (&[f32], Vec<Vec<usize>>) = if self.routing.weight_before_ffn {
            scaled = chosen
                .iter()
                .flat_map(|(_, pairs)| pairs)
                .flat_map(|&(t, w)| xs[t * hidden..(t + 1) * hidden].iter().map(move |v| v * w))
                .collect();
            let mut next = 0;
            let rows = chosen
                .iter()
                .map(|(_, pairs)| {
                    next += pairs.len();
                    (next - pairs.len()..next).collect()
                })
                .collect();
            (&scaled, rows)
        } else {
            let rows = chosen
                .iter()
                .map(|(_, pairs)| pairs.iter().map(|&(t, _)| t).collect())
                .collect();
            (xs, rows)
        };
        let mut whole: Vec<QuantizedRows> = Vec::new();
        let mut inputs: Vec<QuantizedRows> = Vec::new();
        let mut gate_up_input: Vec<[usize; 2]> = Vec::with_capacity(chosen.len());
        for ((weights, _), rows) in chosen.iter().zip(&source_rows) {
            let g = quantized_for(&mut whole, &weights[0], source)?;
            let u = quantized_for(&mut whole, &weights[1], source)?;
            inputs.push(whole[g].gather(rows)?);
            let gi = inputs.len() - 1;
            let ui = if u == g {
                gi
            } else {
                inputs.push(whole[u].gather(rows)?);
                inputs.len() - 1
            };
            gate_up_input.push([gi, ui]);
        }
        drop(whole);

        // Every output column-major per expert: weight row j of its token r
        // at `j * tokens + r`.
        let mut gate_out = vec![0f32; n_pairs * intermediate];
        let mut up_out = vec![0f32; n_pairs * intermediate];
        let mut jobs = Vec::with_capacity(2 * chosen.len());
        let (mut gate_rest, mut up_rest) = (&mut gate_out[..], &mut up_out[..]);
        for ((weights, pairs), [gi, ui]) in chosen.iter().zip(&gate_up_input) {
            let len = pairs.len() * intermediate;
            let (g, rest) = std::mem::take(&mut gate_rest).split_at_mut(len);
            gate_rest = rest;
            let (u, rest) = std::mem::take(&mut up_rest).split_at_mut(len);
            up_rest = rest;
            for (weight, lhs, dst) in [(&weights[0], gi, g), (&weights[1], ui, u)] {
                jobs.push(MatMulJob {
                    weight,
                    lhs: &inputs[*lhs],
                    lhs_rows: 0..pairs.len(),
                    dst,
                });
            }
        }
        matmul_many(jobs)?;
        drop(inputs);
        // Inkling 2's scale on both, an expert at a time.
        if let Some(scales) = &self.gate_up_scales {
            let mut first = 0;
            for (&e, (_, pairs)) in chosen_experts.iter().zip(&chosen) {
                let block = first * intermediate..(first + pairs.len()) * intermediate;
                for v in [&mut gate_out[block.clone()], &mut up_out[block]] {
                    v.iter_mut().for_each(|v| *v *= scales.host[e]);
                }
                first += pairs.len();
            }
        }
        // gpt-oss's gate and up biases, before the activation.
        if let Some(b) = biases {
            let mut first = 0;
            for (&e, (_, pairs)) in chosen_experts.iter().zip(&chosen) {
                let block = first * intermediate..(first + pairs.len()) * intermediate;
                add_column_bias(&mut gate_out[block.clone()], pairs.len(), b.gate.row(e)?);
                add_column_bias(&mut up_out[block], pairs.len(), b.up.row(e)?);
                first += pairs.len();
            }
        }

        // act(gate) * up elementwise ([`gated`]'s kernels on host slices),
        // then each expert's rows made row-major for the down projection's
        // quantization.
        let mut act_cols = vec![0f32; n_pairs * intermediate];
        const ACT_CHUNK: usize = 8 * 1024; // a multiple of the 8 vector lanes
        let activation = self.activation;
        let act_mul = |((a, g), u): ((&mut [f32], &[f32]), &[f32])| match activation {
            Activation::SiLU => crate::inference::fast_math::silu_mul_into(g, u, a),
            Activation::Gelu => crate::inference::fast_math::gelu_mul_into(g, u, a),
            Activation::SwigluOai => crate::inference::fast_math::swiglu_oai_mul_into(g, u, a),
            Activation::Situ => crate::inference::fast_math::situ_mul_into(g, u, a),
        };
        if split {
            act_cols
                .par_chunks_mut(ACT_CHUNK)
                .zip(gate_out.par_chunks(ACT_CHUNK))
                .zip(up_out.par_chunks(ACT_CHUNK))
                .for_each(act_mul);
        } else {
            act_mul(((&mut act_cols[..], &gate_out[..]), &up_out[..]));
        }
        drop((gate_out, up_out));
        let mut act = vec![0f32; n_pairs * intermediate];
        let mut blocks = Vec::with_capacity(chosen.len());
        let (mut cols_rest, mut act_rest) = (&act_cols[..], &mut act[..]);
        for (_, pairs) in &chosen {
            let len = pairs.len() * intermediate;
            let (c, rest) = cols_rest.split_at(len);
            cols_rest = rest;
            let (a, rest) = std::mem::take(&mut act_rest).split_at_mut(len);
            act_rest = rest;
            blocks.push((c, a, pairs.len()));
        }
        let transpose = |(cols, rows, m): (&[f32], &mut [f32], usize)| {
            for (j, col) in cols.chunks_exact(m).enumerate() {
                for (r, &v) in col.iter().enumerate() {
                    rows[r * intermediate + j] = v;
                }
            }
        };
        if split {
            blocks.into_par_iter().for_each(transpose);
        } else {
            blocks.into_iter().for_each(transpose);
        }
        drop(act_cols);

        let mut whole_act: Vec<QuantizedRows> = Vec::new();
        let mut down_input = Vec::with_capacity(chosen.len());
        for (weights, _) in &chosen {
            down_input.push(quantized_for(&mut whole_act, &weights[2], &act)?);
        }
        let mut down_out = vec![0f32; n_pairs * hidden];
        let mut jobs = Vec::with_capacity(chosen.len());
        let (mut down_rest, mut first) = (&mut down_out[..], 0);
        for ((weights, pairs), &at) in chosen.iter().zip(&down_input) {
            let (dst, rest) = std::mem::take(&mut down_rest).split_at_mut(pairs.len() * hidden);
            down_rest = rest;
            jobs.push(MatMulJob {
                weight: &weights[2],
                lhs: &whole_act[at],
                lhs_rows: first..first + pairs.len(),
                dst,
            });
            first += pairs.len();
        }
        matmul_many(jobs)?;
        drop(whole_act);
        // gpt-oss's down bias, before the routing weight.
        if let Some(b) = biases {
            let mut first = 0;
            for (&e, (_, pairs)) in chosen_experts.iter().zip(&chosen) {
                let block = first * hidden..(first + pairs.len()) * hidden;
                add_column_bias(&mut down_out[block], pairs.len(), b.down.row(e)?);
                first += pairs.len();
            }
        }

        // Each token's pairs summed in expert order from zero, as `index_add`
        // sums them — column by column, so columns split across threads; the
        // sum is built column-major and turned into rows at the end.
        let n_tok = tokens.len();
        const SUM_COLUMNS: usize = 64;
        let before = self.routing.weight_before_ffn;
        let sum = |(block, cols): (usize, &mut [f32])| {
            let mut first = 0;
            for (_, pairs) in &chosen {
                let m = pairs.len();
                let y = &down_out[first * hidden..(first + m) * hidden];
                for (j, col) in cols.chunks_mut(n_tok).enumerate() {
                    let c = block * SUM_COLUMNS + j;
                    for (&(t, w), &v) in pairs.iter().zip(&y[c * m..(c + 1) * m]) {
                        col[t] += if before { v } else { v * w };
                    }
                }
                first += m;
            }
        };
        if n_tok == 1 {
            sum((0, &mut out[..hidden]));
            return Ok(());
        }
        let mut out_cols = vec![0f32; hidden * n_tok];
        if split {
            out_cols
                .par_chunks_mut(SUM_COLUMNS * n_tok)
                .enumerate()
                .for_each(sum);
        } else {
            out_cols
                .chunks_mut(SUM_COLUMNS * n_tok)
                .enumerate()
                .for_each(sum);
        }
        let row = |(t, row): (usize, &mut [f32])| {
            for (c, o) in row.iter_mut().enumerate() {
                *o = out_cols[c * n_tok + t];
            }
        };
        if split {
            out.par_chunks_mut(hidden).enumerate().for_each(row);
        } else {
            out.chunks_mut(hidden).enumerate().for_each(row);
        }
        Ok(())
    }

    /// The routed experts of a layer holding them [`StackedExperts`]: routed on
    /// the device ([`topk_on_device`]) and run as ONE launch per projection for
    /// every token, by the kernel [`expert_kernel`] names for the width, the
    /// down projection scaled by each pick's weight and the picks summed per
    /// token. No host copy, so the card
    /// never waits for the processor between layers.
    ///
    /// The ids are grouped by candle's arg-sort, which holds a row in 48 KB of
    /// shared memory — 8,192 ids — so a long prompt runs in token chunks of
    /// `STACKED_IDS_PER_CALL / k`.
    ///
    /// Routed on `router_flat` where it is given ([`Self::forward_routed_by`]),
    /// each pick's weight times its expert's scale ([`Self::expert_scales`]) as
    /// [`Self::route`] folds it.
    fn experts_on_the_card(
        &self,
        x_flat: &Tensor,
        router_flat: Option<&Tensor>,
        source: ExpertSource<'_>,
    ) -> CandleResult<Tensor> {
        let k = self.n_experts_used.clamp(1, self.gate.dim(0)?);
        let all = x_flat.dim(0)?;
        let (rows, _) = self.stacked_products(x_flat, source, k, all, |x, start, len| {
            let scores = match router_flat {
                Some(r) => self
                    .router_scores(&r.narrow(0, start, len)?.to_dtype(candle_core::DType::F32)?)?,
                None => self.router_scores(x)?,
            };
            let (ids, weights) = topk_on_device(
                &scores,
                k,
                self.routing,
                self.selection_bias.as_ref().map(|b| &b.device),
            )?;
            let weights = match &self.expert_scales {
                Some(s) => {
                    (weights
                        * s.device
                            .index_select(&ids.flatten_all()?, 0)?
                            .reshape(ids.dims())?)?
                }
                None => weights,
            };
            Ok((ids, weights))
        })?;
        Ok(rows)
    }

    /// [`Self::experts_on_the_card`]'s products, for whichever routing `pick`
    /// answers: `pick(x, start, len)` gives tokens `start..start + len`'s
    /// `(ids [len, k] u32, weights [len, k] f32)` on `x`'s device — routed on
    /// the card for a card layer, the processor's routing copied over for a
    /// processor layer's prompt ([`Self::processor_experts_on_the_card`]).
    /// `block`: the most tokens whose picks' rows are held at once. Answers the
    /// rows and how many tokens' the widest piece held.
    fn stacked_products(
        &self,
        x_flat: &Tensor,
        source: ExpertSource<'_>,
        k: usize,
        block: usize,
        pick: impl Fn(&Tensor, usize, usize) -> CandleResult<(Tensor, Tensor)>,
    ) -> CandleResult<(Tensor, usize)> {
        let num_tokens = x_flat.dim(0)?;
        let chunk = (STACKED_IDS_PER_CALL / k).clamp(1, block.max(1));
        // More than a graph's rows go to llama.cpp's MMQ ([`expert_kernel`];
        // ~3x the forward of candle's f16 kernel on a 30B-A3B prompt), which
        // needs no sort and so takes up to `MMQ_PAIRS_PER_CALL` pairs at once —
        // the more pairs each expert has, the fuller its tiles. A piece it
        // does not take goes to the other two.
        let mmq = num_tokens > MOE_CARD_ONE_ROW_MAX_TOKENS
            && moe_card::mmq_may_take(
                [source.weights(0), source.weights(1), source.weights(2)],
                x_flat.device(),
            );
        let mmq_chunk = (moe_card::MMQ_PAIRS_PER_CALL / k).clamp(1, block.max(1));
        let mut parts = Vec::with_capacity(num_tokens.div_ceil(chunk));
        let (mut start, mut widest) = (0, 0);
        while start < num_tokens {
            let rest = num_tokens - start;
            if expert_kernel(rest, mmq) == ExpertKernel::Mmq {
                // Even pieces: a few rows left over would go to the older kernels.
                let len = even_piece(rest, mmq_chunk);
                if let Some(part) =
                    self.experts_through_mmq(x_flat, source, k, &pick, start, len)?
                {
                    parts.push(part);
                    start += len;
                    widest = widest.max(len);
                    continue;
                }
            }
            let len = chunk.min(rest);
            parts.push(self.stacked_chunk(x_flat, source, k, &pick, start, len)?);
            start += len;
            widest = widest.max(len);
        }
        let routed = if parts.len() == 1 {
            parts.swap_remove(0)
        } else {
            Tensor::cat(&parts, 0)?
        };
        Ok((routed.to_dtype(x_flat.dtype())?, widest))
    }

    /// The pairs' gate and up outputs, each times its expert's figure where the
    /// layer scales them ([`Self::gate_up_scales`]).
    fn scaled(
        &self,
        gate_up: [Tensor; 2],
        source: ExpertSource<'_>,
        ids: &Tensor,
    ) -> CandleResult<[Tensor; 2]> {
        let Some(scales) = &self.gate_up_scales else {
            return Ok(gate_up);
        };
        let rows = expert_scale_rows(scales, source, ids)?;
        let [gate, up] = gate_up;
        Ok([gate.broadcast_mul(&rows)?, up.broadcast_mul(&rows)?])
    }

    /// Tokens `start..start + len` of a prompt through llama.cpp's MMQ, the
    /// picks grouped by expert on the card (`moe_card::MmqPairs`): `None`
    /// where it takes no part of them (no room, a refusal) — the caller runs
    /// them the older way. A stack only; never a bank.
    fn experts_through_mmq(
        &self,
        x_flat: &Tensor,
        source: ExpertSource<'_>,
        k: usize,
        pick: &impl Fn(&Tensor, usize, usize) -> CandleResult<(Tensor, Tensor)>,
        start: usize,
        len: usize,
    ) -> CandleResult<Option<Tensor>> {
        use moe_card::PairRows;
        let biases = self.expert_biases.as_deref();
        let hidden = x_flat.dim(1)?;
        let x = own_storage(
            x_flat
                .narrow(0, start, len)?
                .to_dtype(candle_core::DType::F32)?,
        )?;
        let (ids, weights) = pick(&x, start, len)?;
        // Pair r = token r / k's pick r % k: each product writes pair r's row at r.
        let ids = own_storage(ids)?.flatten_all()?;
        let Some(mmq) = moe_card::MmqPairs::new(
            [source.weights(0), source.weights(1), source.weights(2)],
            &ids,
            len,
            k,
        )?
        else {
            return Ok(None);
        };
        // gpt-oss: each pair's expert's bias row, where llama.cpp's
        // `build_moe_ffn` adds it (`ggml_add_id`) — gate and up before the
        // activation, down before the routing weight.
        let with_bias = |out: Tensor, rows: Option<&ExpertRows>| match rows {
            Some(rows) => out + expert_bias_rows(rows, source, &ids)?,
            None => Ok(out),
        };
        // A crossing stack sends each projection as its product is next.
        source.ready(0)?;
        let Some(gate) = mmq.product(&x, PairRows::Token, source.weights(0))? else {
            return Ok(None);
        };
        source.ready(1)?;
        let Some(up) = mmq.product(&x, PairRows::Token, source.weights(1))? else {
            return Ok(None);
        };
        let [gate, up] = self.scaled([gate, up], source, &ids)?;
        let gate = with_bias(gate, biases.map(|b| &b.gate))?; // [len * k, intermediate]
        let up = with_bias(up, biases.map(|b| &b.up))?;
        let act = own_storage(gated(self.activation, &gate, &up)?)?;
        drop((gate, up));
        source.ready(2)?;
        let Some(down) = mmq.product(&act, PairRows::Pair, source.weights(2))? else {
            return Ok(None);
        };
        drop(act);
        let weights = own_storage(weights.flatten_all()?)?;
        let down = with_bias(down, biases.map(|b| &b.down))?;
        // Each token's picks weighed and added into its row in one launch
        // (`moe_card::sum_over_picks`: the bits of the multiply, then the sum).
        Ok(Some(
            match moe_card::sum_over_picks(&down, Some(&weights), len, k)? {
                Some(sum) => sum,
                None => down
                    .broadcast_mul(&weights.reshape((len * k, 1))?)?
                    .reshape((len, k, hidden))?
                    .sum(1)?,
            },
        ))
    }

    /// Tokens `start..start + len` through candle-kernels' grouped kernels:
    /// the one-row kernel, or for a prompt MMQ does not take the f16
    /// tensor-core one (its pairs sorted by expert, at most 4,096 a call).
    fn stacked_chunk(
        &self,
        x_flat: &Tensor,
        source: ExpertSource<'_>,
        k: usize,
        pick: &impl Fn(&Tensor, usize, usize) -> CandleResult<(Tensor, Tensor)>,
        start: usize,
        len: usize,
    ) -> CandleResult<Tensor> {
        let biases = self.expert_biases.as_deref();
        let hidden = x_flat.dim(1)?;
        let x = own_storage(
            x_flat
                .narrow(0, start, len)?
                .to_dtype(candle_core::DType::F32)?,
        )?;
        let (ids, weights) = pick(&x, start, len)?;
        // Pair r = token r / k's pick r % k, in this order: each kernel
        // writes pair r's row at r, sorted by expert only for the reading.
        let ids = own_storage(ids)?.flatten_all()?;
        // A bank first gives every pick a slot (or leaves it where it
        // lies), on the card's stream ahead of the products that read it; a
        // crossing stack is sent whole before them. Where the processor answers
        // for the experts a bank misses, the step does not wait for a copy
        // ([`bank_answers`]).
        if let ExpertSource::Bank(bank) = source {
            #[cfg(feature = "candle-cuda")]
            if moe_card::route_kernels() && expert_kernel(len, false) != ExpertKernel::F16 {
                let weights = own_storage(weights.flatten_all()?)?;
                if let Some(step) = bank.ask(&ids, &weights, &x, len, k)? {
                    return self.answered_chunk(bank, source, &x, &weights, &step, len, k);
                }
            }
            bank.place(&ids)?;
        }
        for p in 0..3 {
            source.ready(p)?;
        }
        let prompt = expert_kernel(len, false) == ExpertKernel::F16;
        // The prompt kernel reads the pairs grouped by expert; the one-row
        // kernel reads each pair on its own, so it takes the picks as they
        // are — the same bits without a sort (3.7 µs a layer of a 30B-A3B
        // step on an RTX 3070 Laptop). `SWARMLLM_MOE_ROUTE_KERNELS=0` sorts.
        let (expert_ids, token_ids) = if prompt || !moe_card::route_kernels() {
            let (expert_ids, token_ids) = ids.sort_last_dim(true)?;
            (own_storage(expert_ids)?, Some(own_storage(token_ids)?))
        } else {
            (ids.clone(), None)
        };
        // `topk` 1 reads input row r for pair r (`token_id / topk`): an
        // unweighted down product over the pairs' own activations.
        let gemm = |input: &Tensor, p: usize, scale: Option<Tensor>, topk: usize| {
            moe_card::moe_gemm_gguf(
                input,
                source.weights(p),
                &scale,
                token_ids.as_ref(),
                &expert_ids,
                topk,
                prompt,
            )
        };
        // gpt-oss: each pair's expert's bias row, where llama.cpp's
        // `build_moe_ffn` adds it (`ggml_add_id`) — gate and up before the
        // activation, down before the routing weight.
        let with_bias = |out: Tensor, rows: Option<&ExpertRows>| match rows {
            Some(rows) => out + expert_bias_rows(rows, source, &ids)?,
            None => Ok(out),
        };
        // A decode step's gate and up are ONE launch, and its down product and
        // sum over the picks another, where the pairs are in their own order
        // and their biases, if any, lie on the card (`moe_card::gate_and_up`,
        // `down_and_sum`, the launches' bits apart).
        let one_launch = !prompt && token_ids.is_none();
        let on_card = biases.map(|b| b.on(x.device()).filter(|_| source.picks_name_experts()));
        let bias = |p: usize| on_card.map(|b| b.map(|rows| rows[p]));
        let fused = match (bias(0), bias(1)) {
            _ if self.gate_up_scales.is_some() => None,
            (None, None) if one_launch => Some(None),
            (Some(Some(g)), Some(Some(u))) if one_launch => Some(Some((g, u))),
            _ => None,
        };
        let fused = match fused {
            Some(biases) => moe_card::gate_and_up(
                &x,
                (source.weights(0), source.weights(1)),
                &expert_ids,
                k,
                self.activation,
                biases,
            )?,
            None => None,
        };
        let act = match fused {
            Some(act) => act,
            None => {
                let made = [gemm(&x, 0, None, k)?, gemm(&x, 1, None, k)?];
                let [gate, up] = self.scaled(made, source, &ids)?; // [len * k, intermediate]
                let gate = with_bias(gate, biases.map(|b| &b.gate))?;
                let up = with_bias(up, biases.map(|b| &b.up))?;
                own_storage(gated(self.activation, &gate, &up)?)?
            }
        };
        let weights = own_storage(weights.flatten_all()?)?;
        let summed = match bias(2) {
            Some(None) => None,
            down_bias if one_launch => moe_card::down_and_sum(
                &act,
                source.weights(2),
                &weights,
                &expert_ids,
                len,
                k,
                down_bias.flatten(),
                None,
            )?,
            _ => None,
        };
        Ok(match summed {
            Some(sum) => sum,
            None => {
                let down = match biases {
                    // [len * k, hidden], weighted inside the kernel.
                    None => gemm(&act, 2, Some(weights), k)?,
                    Some(b) => with_bias(gemm(&act, 2, None, 1)?, Some(&b.down))?
                        .broadcast_mul(&weights.reshape((len * k, 1))?)?,
                };
                // Each token's picks added into its row: one thread an
                // output on the card, the same bits as candle's sum
                // (`moe_card::sum_over_picks`).
                match moe_card::sum_over_picks(&down, None, len, k)? {
                    Some(sum) => sum,
                    None => down.reshape((len, k, hidden))?.sum(1)?,
                }
            }
        })
    }

    /// [`Self::stacked_chunk`] of a bank whose missing experts the processor
    /// was asked for (`step`): the card's own picks summed, the processor's rows
    /// added, then the picks of an answer that came late — none, nearly always:
    /// those two launches then find every pick passed by.
    #[cfg(feature = "candle-cuda")]
    #[allow(clippy::too_many_arguments)]
    fn answered_chunk(
        &self,
        bank: &moe_bank::ExpertBank,
        source: ExpertSource<'_>,
        x: &Tensor,
        weights: &Tensor,
        step: &moe_bank::AskedStep,
        len: usize,
        k: usize,
    ) -> CandleResult<Tensor> {
        // On the card, or the bank would not have asked (`may_be_answered`).
        let biases = self.expert_biases.as_ref().and_then(|b| b.on(x.device()));
        let products = |ids: &Tensor, into: Option<&Tensor>| -> CandleResult<Tensor> {
            let fused = moe_card::gate_and_up(
                x,
                (source.weights(0), source.weights(1)),
                ids,
                k,
                self.activation,
                biases.map(|b| (b[0], b[1])),
            )?;
            let act = match fused {
                Some(act) => act,
                None if biases.is_some() => {
                    candle_core::bail!("a bank asked for a layer whose biases it cannot add")
                }
                None => {
                    let gemm = |p| {
                        moe_card::moe_gemm_gguf(x, source.weights(p), &None, None, ids, k, false)
                    };
                    own_storage(gated(self.activation, &gemm(0)?, &gemm(1)?)?)?
                }
            };
            let down_bias = biases.map(|b| b[2]);
            moe_card::down_and_sum(
                &act,
                source.weights(2),
                weights,
                ids,
                len,
                k,
                down_bias,
                into,
            )?
            .ok_or_else(|| candle_core::Error::Msg("a bank asked for a layer it cannot sum".into()))
        };
        let sum = products(&step.card_ids, None)?;
        bank.answer(step, &sum)?;
        products(&step.late_ids, Some(&sum))
    }

    /// The routed experts one at a time, each over all of its tokens at once.
    pub(crate) fn experts_one_at_a_time(
        &self,
        x_flat: &Tensor,
        expert_batches: &[Vec<(usize, f32)>],
        num_tokens: usize,
        hidden: usize,
    ) -> CandleResult<Tensor> {
        let device = x_flat.device();
        let dtype = x_flat.dtype();
        // Every expert's weighted rows, gathered in EXPERT order, are
        // added into their tokens' rows by ONE `index_add` — never row by row,
        // and not once per expert either: candle's `index_add` copies the whole
        // accumulator before adding, so one call per expert copied it up to
        // once per expert hit (128 on Qwen3-30B-A3B; review of #114d). Both
        // backends add a repeated index in the order the indices are listed
        // (the CUDA kernel walks them serially per output column), so each
        // token still sums its experts in index order from zero — `0 + x == x`
        // exactly — the same sum the row-by-row form computed with two launches
        // per token per chosen expert and a cat over every token.
        let output = Tensor::zeros((num_tokens, hidden), dtype, device)?;
        let mut routed_rows: Vec<i64> = Vec::with_capacity(num_tokens * self.n_experts_used);
        let mut weighted_parts: Vec<Tensor> = Vec::new();

        for (eidx, batch) in expert_batches.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }

            // Gather all tokens assigned to this expert via index_select
            let idx_vec: Vec<i64> = batch.iter().map(|&(pos, _)| pos as i64).collect();
            let idx_tensor = Tensor::from_vec(idx_vec, (batch.len(),), device)?;
            let batch_input = x_flat.index_select(&idx_tensor, 0)?; // [batch_tokens, hidden]

            // Batched gated FFN: act(x @ gate.t) * (x @ up.t) @ down.t
            let expert = self.experts.get(eidx).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "router chose expert {eidx} of a layer holding {}",
                    self.experts.len()
                ))
            })?;
            // Per-token weights: on the expert's output, or — Llama 4 — on its
            // input (`MoeRoutingConfig::weight_before_ffn`).
            let weight_vec: Vec<f32> = batch.iter().map(|&(_, w)| w).collect();
            let weight_tensor =
                Tensor::from_vec(weight_vec, (batch.len(), 1), device)?.to_dtype(dtype)?;
            let act = self.activation;
            let bias = self
                .expert_biases
                .as_ref()
                .map(|b| b.rows_of(eidx))
                .transpose()?;
            let bias = bias.as_ref();
            let scale = self.gate_up_scales.as_ref().map(|s| s.host[eidx]);
            let weighted = if self.routing.weight_before_ffn {
                expert_ffn(
                    &batch_input.broadcast_mul(&weight_tensor)?,
                    expert,
                    act,
                    scale,
                    bias,
                )?
            } else {
                expert_ffn(&batch_input, expert, act, scale, bias)?.broadcast_mul(&weight_tensor)?
            }; // [batch_tokens, hidden]
            weighted_parts.push(weighted);
            routed_rows.extend(batch.iter().map(|&(pos, _)| pos as i64));
        }
        if weighted_parts.is_empty() {
            Ok(output)
        } else {
            let rows = routed_rows.len();
            output.index_add(
                &Tensor::from_vec(routed_rows, (rows,), device)?,
                &Tensor::cat(&weighted_parts, 0)?,
                0,
            )
        }
    }

    /// `output` plus the shared expert's, if the layer has one.
    fn add_shared_expert(&self, x_flat: &Tensor, output: Tensor) -> CandleResult<Tensor> {
        let mut output = output;
        let hidden = x_flat.dim(1)?;
        if let (Some(ref sg), Some(ref sd), Some(ref su)) =
            (&self.shared_gate, &self.shared_down, &self.shared_up)
        {
            let shared_gate_out = sg.forward(x_flat)?;
            let shared_up_out = su.forward(x_flat)?;
            let shared_combined =
                crate::inference::fast_math::silu_mul(&shared_gate_out, &shared_up_out)?;
            let shared_out = sd.forward(&shared_combined)?;
            let shared_out = match &self.shared_gate_inp {
                // sigmoid(x · w) per token, as llama.cpp's qwen2moe does it.
                Some(w) => {
                    let logit = x_flat.matmul(&w.reshape((hidden, 1))?)?; // [tokens, 1]
                    shared_out.broadcast_mul(&candle_nn::ops::sigmoid(&logit)?)?
                }
                None => shared_out,
            };
            output = (output + shared_out)?;
        }
        Ok(output)
    }
}

impl LayerVariant {
    /// May flash attention answer this layer's prompt passes, so a forward can
    /// leave the causal mask out (`SplitModel::mask_is_read`)? A dense layer
    /// with no sinks and Qwen 3.5's layers. A layer with attention sinks
    /// (gpt-oss) takes the matmul path, which reads the mask.
    #[cfg(any(feature = "flash-attn", test))]
    pub(crate) fn flash_may_attend(&self) -> bool {
        match self {
            LayerVariant::Dense(lw) => lw.attn_sinks.is_none(),
            LayerVariant::Qwen35Attn { .. } | LayerVariant::Qwen35Ssm { .. } => true,
            // Attends nothing, so it reads no mask.
            LayerVariant::ShortConv(_) => true,
            _ => false,
        }
    }
}

// ── Layer variant enum for supporting DeepSeek alongside dense architectures ──

/// A transformer layer that is either a standard dense layer or a DeepSeek MLA+MoE layer.
#[derive(Debug, Clone)]
pub(crate) enum LayerVariant {
    /// Standard dense transformer layer (Llama, Qwen2, Gemma, etc.)
    Dense(LayerWeights),
    /// DeepSeek-V2/V3 layer with MLA attention + MoE or dense FFN
    DeepSeek {
        attention: MlaWeights,
        ffn: FfnVariant,
        attention_norm: RmsNorm,
        ffn_norm: RmsNorm,
    },
    /// Qwen 3.5 full-attention layer (every 4th layer)
    Qwen35Attn {
        weights: Qwen35AttnWeights,
        ffn: FfnVariant,
        attention_norm: LayerInput,
        post_attention_norm: LayerInput,
    },
    /// Qwen 3.5 linear-attention (Gated Delta Network / SSM) layer
    Qwen35Ssm {
        weights: DeltaNetWeights,
        /// What joins the streams before the layer reads them, in the one Qwen4
        /// layer that reads its file's table of word groups.
        words: Option<Box<crate::inference::split::WordGroups>>,
        ffn: FfnVariant,
        attention_norm: LayerInput,
        post_attention_norm: LayerInput,
    },
    /// One pass of one Inkling 2 layer: a layer the model runs three times over
    /// stands here three times ([`inkling2::schedule`]), sharing its weights.
    Inkling2(Box<inkling2::Run>),
    /// An LFM2 layer that reads the last words through a short convolution in
    /// place of attention.
    ShortConv(Box<short_conv::ShortConv>),
}

impl LayerVariant {
    /// The layer's feed-forward, whichever kind of layer holds it.
    pub(crate) fn ffn(&self) -> &FfnVariant {
        match self {
            LayerVariant::Inkling2(run) => &run.ffn,
            LayerVariant::ShortConv(w) => &w.ffn,
            LayerVariant::Dense(w) => &w.ffn,
            LayerVariant::DeepSeek { ffn, .. }
            | LayerVariant::Qwen35Attn { ffn, .. }
            | LayerVariant::Qwen35Ssm { ffn, .. } => ffn,
        }
    }

    /// Does this layer read a mix of several residual streams (Qwen4)?
    pub(crate) fn mixes_streams(&self) -> bool {
        match self {
            LayerVariant::Qwen35Attn { attention_norm, .. }
            | LayerVariant::Qwen35Ssm { attention_norm, .. } => attention_norm.as_norm().is_none(),
            // Its streams are the forward's own, never a row between layers.
            LayerVariant::Dense(_)
            | LayerVariant::DeepSeek { .. }
            | LayerVariant::Inkling2(_)
            | LayerVariant::ShortConv(_) => false,
        }
    }

    /// Does this layer keep more of a conversation than its attention cache — a
    /// recurrent state, or its convolutions' last inputs — which is taken back
    /// only into the last check (`SsmState::rewind_to`)?
    pub(crate) fn keeps_state_beside_its_cache(&self) -> bool {
        matches!(
            self,
            LayerVariant::Qwen35Ssm { .. } | LayerVariant::Inkling2(_) | LayerVariant::ShortConv(_)
        )
    }

    /// The layer of the file this one runs, where that is not its own place
    /// among the layers: a looped model's.
    pub(crate) fn file_layer(&self) -> Option<usize> {
        match self {
            LayerVariant::Inkling2(run) => Some(run.place.layer),
            _ => None,
        }
    }

    /// Does this layer read the table of word groups, and so the TOKENS of the
    /// positions it is run over?
    pub(crate) fn reads_word_groups(&self) -> bool {
        matches!(self, LayerVariant::Qwen35Ssm { words: Some(_), .. })
    }

    pub(crate) fn ffn_mut(&mut self) -> &mut FfnVariant {
        match self {
            LayerVariant::Inkling2(run) => &mut run.ffn,
            LayerVariant::ShortConv(w) => &mut w.ffn,
            LayerVariant::Dense(w) => &mut w.ffn,
            LayerVariant::DeepSeek { ffn, .. }
            | LayerVariant::Qwen35Attn { ffn, .. }
            | LayerVariant::Qwen35Ssm { ffn, .. } => ffn,
        }
    }

    /// Every weight projection of this layer that goes through [`QMatMul`]:
    /// attention, a dense feed-forward, a mixture-of-experts layer's shared
    /// expert and its dense branch ([`MoeFfn::beside`]) — not its routed experts
    /// (`MoeFfn::prompt_card`) or router.
    pub(crate) fn projections_mut(&mut self) -> Vec<&mut QMatMul> {
        let (mut out, ffn): (Vec<&mut QMatMul>, &mut FfnVariant) = match self {
            LayerVariant::Dense(w) => {
                let mut held = vec![&mut w.attention_wq];
                held.extend(w.attention_wk.as_mut());
                held.extend(w.attention_wv.as_mut());
                held.push(&mut w.attention_wo);
                held.extend(w.attn_gate.as_mut());
                if let Some(e) = w.per_layer_embedding.as_mut() {
                    held.push(&mut e.inp_gate);
                    held.push(&mut e.proj);
                }
                (held, &mut w.ffn)
            }
            LayerVariant::DeepSeek {
                attention: a, ffn, ..
            } => (
                vec![
                    &mut a.q_a,
                    &mut a.q_b,
                    &mut a.kv_a,
                    &mut a.kv_b,
                    &mut a.output,
                ],
                ffn,
            ),
            LayerVariant::Qwen35Attn {
                weights: w,
                ffn,
                attention_norm,
                post_attention_norm,
            } => {
                let mut held = vec![&mut w.wq_gate, &mut w.wk, &mut w.wv, &mut w.wo];
                held.extend(w.index.iter_mut().flat_map(|index| index.projections_mut()));
                held.extend(attention_norm.projections_mut());
                held.extend(post_attention_norm.projections_mut());
                (held, ffn)
            }
            // Shared by every pass of a looped layer, so never handed out to
            // be changed: such a model runs on one device.
            LayerVariant::Inkling2(run) => (Vec::new(), &mut run.ffn),
            LayerVariant::ShortConv(w) => (vec![&mut w.in_proj, &mut w.out_proj], &mut w.ffn),
            LayerVariant::Qwen35Ssm {
                weights: w,
                words,
                ffn,
                attention_norm,
                post_attention_norm,
            } => {
                let mut held = vec![
                    &mut w.wqkv,
                    &mut w.wz,
                    &mut w.w_beta,
                    &mut w.w_alpha,
                    &mut w.ssm_out,
                ];
                held.extend(words.iter_mut().flat_map(|words| words.projections_mut()));
                held.extend(attention_norm.projections_mut());
                held.extend(post_attention_norm.projections_mut());
                (held, ffn)
            }
        };
        match ffn {
            FfnVariant::Dense(m) => {
                out.extend(m.ffn_gate.as_mut());
                out.push(&mut m.ffn_up);
                out.push(&mut m.ffn_down);
            }
            FfnVariant::MoE(m) => {
                out.extend(m.shared_gate.as_mut());
                out.extend(m.shared_up.as_mut());
                out.extend(m.shared_down.as_mut());
                if let Some(b) = m.beside.as_deref_mut() {
                    out.extend(b.mlp.ffn_gate.as_mut());
                    out.push(&mut b.mlp.ffn_up);
                    out.push(&mut b.mlp.ffn_down);
                }
            }
        }
        out
    }

    /// Does this layer read the heavy part of a prompt on a card — a
    /// mixture-of-experts layer its experts (#138 (1)), any other its
    /// projections (#138 (1b))? What `SplitModel::reads_prompts_on_card` asks
    /// of each processor layer. The loader gives a layer's projections all at
    /// once, so the first stands for the rest.
    pub(crate) fn reads_its_prompt_on_a_card(&self) -> bool {
        match self.ffn() {
            FfnVariant::MoE(m) => m.prompt_card.is_some(),
            FfnVariant::Dense(_) => self.first_projection().prompt_card.is_some(),
        }
    }

    /// Are this layer's weights stored turned (`candle_core::quantized::turn`)? A file
    /// turns all of them or none, so the first stands for the rest.
    pub(crate) fn multiplies_turned_weights(&self) -> bool {
        self.first_projection().is_stored_turned()
    }

    fn first_projection(&self) -> &QMatMul {
        match self {
            LayerVariant::Dense(w) => &w.attention_wq,
            LayerVariant::DeepSeek { attention, .. } => &attention.q_a,
            LayerVariant::Qwen35Attn { weights, .. } => &weights.wq_gate,
            LayerVariant::Qwen35Ssm { weights, .. } => &weights.wqkv,
            LayerVariant::Inkling2(run) => &run.weights.q,
            LayerVariant::ShortConv(w) => &w.in_proj,
        }
    }

    /// Does this layer keep its routed experts in the machine's memory
    /// ([`MoeFfn::experts_on_the_processor`])? A card-held layer that does
    /// (#138 (3)) works on the processor every decode step — unless it has an
    /// expert bank, whose decode steps read every expert on the card (#366 (5)).
    pub(crate) fn experts_on_the_processor(&self) -> bool {
        matches!(self.ffn(), FfnVariant::MoE(m) if m.experts_on_the_processor() && m.bank.is_none())
    }
}

/// Qwen 3.5 full-attention layer weights (llama.cpp `qwen35.cpp`
/// `build_layer_attn`; tensor names are the GGUF's, not llama.cpp's members).
#[derive(Debug, Clone)]
pub(crate) struct Qwen35AttnWeights {
    /// `attn_q`: hidden → per head `[q | gate]`, head by head (2·head_dim each).
    pub(crate) wq_gate: QMatMul,
    /// `attn_k`, `attn_v`, `attn_output`.
    pub(crate) wk: QMatMul,
    pub(crate) wv: QMatMul,
    pub(crate) wo: QMatMul,
    /// `attn_q_norm` / `attn_k_norm`: per-head RMSNorm, BEFORE RoPE.
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    /// Partial RoPE: only the first `rope_dim` of `head_dim` rotate.
    pub(crate) rope_dim: usize,
    /// Qwen4: which positions a long conversation's rows read; `None` reads all.
    pub(crate) index: Option<KeyIndex>,
}

/// Qwen 3.5 Gated DeltaNet ("linear attention") layer weights (llama.cpp
/// `build_layer_attn_linear`; `docs/plans/qwen35_support.md`).
#[derive(Debug, Clone)]
pub(crate) struct DeltaNetWeights {
    /// `attn_qkv`: hidden → q (k_heads·k_dim) | k (same) | v (v_heads·v_dim),
    /// the causal convolution's input.
    pub(crate) wqkv: QMatMul,
    /// `attn_gate`: hidden → z (v_heads·v_dim), the output gate.
    pub(crate) wz: QMatMul,
    /// `ssm_beta`: hidden → v_heads; sigmoid → each head's write strength.
    pub(crate) w_beta: QMatMul,
    /// `ssm_alpha`: hidden → v_heads; with `dt_bias` and `a`, the log-decay.
    pub(crate) w_alpha: QMatMul,
    /// `ssm_dt.bias` `[v_heads]`.
    pub(crate) dt_bias: Tensor,
    /// `ssm_a` `[v_heads]` — already `-exp(A_log)`.
    pub(crate) a: Tensor,
    /// `ssm_conv1d` `[channels, kernel]`, one filter per channel.
    pub(crate) conv1d: Tensor,
    /// `ssm_norm` `[v_dim]`, applied per value head and gated by silu(z).
    pub(crate) ssm_norm: RmsNorm,
    /// `ssm_out`: v_heads·v_dim → hidden.
    pub(crate) ssm_out: QMatMul,
    /// `ssm.group_count` / `ssm.time_step_rank` heads; both head dims are
    /// `ssm.state_size`.
    pub(crate) n_k_heads: usize,
    pub(crate) k_head_dim: usize,
    pub(crate) n_v_heads: usize,
    pub(crate) v_head_dim: usize,
    /// `ssm.conv_kernel`.
    pub(crate) conv_kernel: usize,
    /// The model's RMS epsilon — also the L2 norm's (`build_gdn_l2_norm`).
    pub(crate) eps: f64,
    /// The order `ssm_out` reads the value heads in; every other per-head
    /// weight is in the kernels' order ([`ValueHeadOrder`], #390).
    pub(crate) out_heads: ValueHeadOrder,
    /// What the output gate `z` passes before it weighs the normed output.
    pub(crate) out_gate: OutputGate,
}

/// The function on a recurrent layer's output gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputGate {
    /// Qwen 3.5 and Qwen3-Next.
    Silu,
    /// Qwen4 (llama.cpp `qwen4exp.cpp`, `build_norm_gated`).
    Sigmoid,
}

/// Per-request SSM (delta net) state for Qwen 3.5 hybrid models — the
/// DeltaNet layer's counterpart of a KV cache: its convolution window and its
/// recurrent state, after [`Self::positions`] tokens.
///
/// **A second pair is kept** — the one holding the state before the last
/// step — so the state a step read survives it and the step can be taken back
/// with [`Self::rewind_to`]:
///
/// - a refused CUDA graph capture takes the step back and runs it again:
///   groups launched before a refusal HAVE run (`cuda_graph::DecodeGraph::capture`),
///   and a state updated in place would take that step twice. The swap is host
///   bookkeeping a refusal must undo (gotcha #761);
/// - a rejected guess takes the cache back INTO the check that carried it, to
///   the last token it accepted (#228 (5)).
///
/// **A rewind into a step of several positions replays its first rows**
/// ([`SsmRows`]). Such a step keeps what its convolution and delta rule read
/// for each position — the convolution's inputs, the normalised q and k, v, g
/// and β — and a rewind to a position inside it runs only those two over the
/// rows it keeps, from the state the step read: no projection, no attention,
/// nothing sent again, so a split's peers take a check back as a lone node
/// does. The delta rule runs each position's update as the step did, so the
/// state lands bit for bit where the check's own run passed (`layers::qwen35`
/// `replay_rows`). llama.cpp master keeps a STATE per position of the check
/// instead (`ggml_gated_delta_net(…, K)` writes K slots; read at `4b1a27f`) —
/// on Qwen3.5-4B 2 MB a slot per layer against a row's 32 KB of inputs; Dao AI
/// Lab's ReplaySSM (2026) measured that shape at 4.85× a decode step at six
/// guesses and caches each step's inputs, as here.
///
/// On a card a step writes the new state INTO that pair and the two swap
/// (`layers::qwen35`, #228 (4)), so the state lives at two addresses that never
/// change, which a captured step needs — memory allocated inside a capture
/// belongs to the graph. llama.cpp keeps its recurrent states in fixed cache
/// tensors written with `ggml_cpy` for the same reason; the rows live in fixed
/// buffers too, made before any capture ([`Self::holds_a_step_to`]). On the
/// processor the delta rule makes a fresh state anyway, so keeping the one it
/// read costs no copy — only the pair's memory, a few MB a conversation — and
/// the rows are the step's own tensors.
#[derive(Debug, Clone)]
pub(crate) struct SsmState {
    current: SsmSlot,
    /// Positions `current` describes.
    at: usize,
    /// The pair the last step read: what [`Self::rewind_to`] puts back, and on
    /// a card the buffers the next step writes into.
    previous: Option<SsmSlot>,
    /// Positions `previous` holds the state for, while it holds one: the
    /// position the last step started from. `None` once rewound, when its
    /// contents are a step that may never have run.
    previous_at: Option<usize>,
    /// The inputs of the last step, row 0 at `previous_at` — written by a step
    /// of several positions.
    rows: Option<SsmRows>,
    /// Rows of `rows` the last step wrote: 0 after a step of one position, or
    /// once the next step has begun.
    rows_held: usize,
    /// The last step was a TREE of guesses (#437): `current` is its last row's
    /// state, which describes no history the reply can have — the check's
    /// verdict takes the state back into it ([`Self::rewind_to`]) before any
    /// step reads on. Set by [`Self::mark_branched`]; a rewind into the check
    /// clears it, and nothing else may read `current` while it is set.
    branched: bool,
    /// A tree that FLOWS through this layer (`qwen35::FlowRows`,
    /// `docs/plans/recurrent_flow.md`): while it is set the layer reads only
    /// flowing forwards, `current` is the state at the tree's start, `at` the
    /// cache's length past it, and `branched` is set — the one take-back is to
    /// the tree's start ([`Self::rewind_to`]).
    flow: Option<qwen35::FlowRows>,
    /// Where the last flowing forward began ([`Self::flow_from`]): the cache's
    /// length then and the flow as it stood (`None`: the forward started it).
    /// A forward that fails part-way after this layer kept its rows is put
    /// back there (`executor::put_back_where_the_step_began`, a card's rerun
    /// after a refusal) — without it the conversation was dropped. Kept until
    /// the next flowing forward begins or the flow ends.
    flow_begun: Option<FlowBegun>,
    /// The state as it stood where a caller comes back to however many steps
    /// later ([`Self::keep_to_come_back`]), and the positions it describes: a
    /// model that guesses keeps it before each run of guesses, none of which
    /// the reply may hold.
    kept: Option<(usize, SsmSlot)>,
}

/// States of one recurrent layer a flowing tree may hold at once: the tree's
/// start, the walk's anchor and the state before it, and the rollback copy's
/// pair ([`SsmState::flow_begun`]) — what a part of a recurrent model reserves
/// at load for the flows it will serve ([`flow_room_reserved`]). The copy taken
/// after the walk ([`SsmState::advance_walk`]) shares the pair as a forward
/// begins; it holds one of its own only where the walk stands on one of the
/// forward's own rows (the advance after them), and a rebase keeps a second
/// start — so five still bounds a layer.
pub(crate) const FLOW_STATES_RESERVED: u64 = 5;

/// Rows of a flowing tree's inputs a part reserves room for: the least a
/// coordinator cuts a flow's live rows to (`dsd_flow::LIVE_LEAST`) and a
/// forward's rows beside them, in the store those make
/// (`qwen35::store_capacity_for`).
pub(crate) const FLOW_ROWS_RESERVED: usize = 64;

/// What a flowing tree may hold on one recurrent layer whose state is
/// `state_bytes` and whose row is `row_bytes`
/// (`gguf_meta::recurrent_state_and_row_bytes`): reserved at load by a PART of
/// a recurrent model, through the price every placement reads
/// (`kv_budget::KvPrice::flow_room`). Claimed per forward instead, it met a card
/// the weights had already filled: the 27B's far end in Australia refused the
/// flow at 128, 64 and 32 live rows alike (#530, 12-01). Prior art: llama.cpp
/// allocates a recurrent model's state cells, the rollback copies included, up
/// front (`llama-memory-recurrent.cpp`, `mem_size * (1 + n_rs_seq)`), and vLLM
/// sizes a hybrid model's state per request in its cache pages (`MambaSpec`),
/// with extra blocks for speculation — neither grows it per step.
pub(crate) fn flow_room_reserved(state_bytes: u64, row_bytes: u64) -> u64 {
    FLOW_STATES_RESERVED
        .saturating_mul(state_bytes)
        .saturating_add(
            (qwen35::store_capacity_for(FLOW_ROWS_RESERVED) as u64).saturating_mul(row_bytes),
        )
}

/// Does a part of a recurrent model reserve its flow's room at load
/// ([`flow_room_reserved`])? `SWARMLLM_FLOW_ROOM_AT_LOAD=0` is the A/B arm
/// that does not: each forward claims it as it goes, as before.
pub(crate) fn flow_room_at_load() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FLOW_ROOM_AT_LOAD").as_deref() != Ok("0"))
}

/// [`SsmState::flow_begun`].
#[derive(Debug, Clone)]
struct FlowBegun {
    at: usize,
    flow: Option<Box<qwen35::FlowRows>>,
}

/// What a step of several positions gave its convolution and delta rule, one
/// row a position, `[batch, rows, …]`. On a card the buffers outlive the step
/// and may hold more rows than it wrote; on the processor they are its tensors.
#[derive(Debug, Clone)]
pub(crate) struct SsmRows {
    /// `[b, rows, channels]`: the convolution's inputs — the window after row
    /// r is the last `kernel − 1` of the state read and rows 0..r.
    pub mixed: Tensor,
    /// `[b, rows, 2·k_heads, k_dim]`: q then k, L2-normalised.
    pub qk: Tensor,
    /// `[b, rows, v_heads, v_dim]`.
    pub v: Tensor,
    /// `[b, rows, v_heads]`: the log-decay and the write strength.
    pub g: Tensor,
    pub beta: Tensor,
}

impl SsmRows {
    fn tensors(&self) -> [&Tensor; 5] {
        [&self.mixed, &self.qk, &self.v, &self.g, &self.beta]
    }

    /// These rows where `once` copies to ([`SsmState::follow`]).
    fn moved(&self, once: &mut MoveOnce<'_>) -> CandleResult<Self> {
        Ok(Self {
            mixed: once.tensor(&self.mixed)?,
            qk: once.tensor(&self.qk)?,
            v: once.tensor(&self.v)?,
            g: once.tensor(&self.g)?,
            beta: once.tensor(&self.beta)?,
        })
    }

    /// Rows the buffers hold.
    fn capacity(&self) -> usize {
        self.mixed.dims().get(1).copied().unwrap_or(0)
    }

    /// Whether these buffers take a step whose rows are `like`'s, `rows` of them.
    fn fits(&self, like: &SsmRows, rows: usize) -> bool {
        self.capacity() >= rows
            && self
                .tensors()
                .iter()
                .zip(like.tensors())
                .all(|(have, want)| {
                    let (have, want) = (have.dims(), want.dims());
                    have.len() == want.len()
                        && have
                            .iter()
                            .zip(want)
                            .enumerate()
                            .all(|(i, (h, w))| i == 1 || h == w)
                })
    }
}

/// One copy of a DeltaNet layer's state.
#[derive(Debug, Clone)]
pub(crate) struct SsmSlot {
    /// The last `kernel − 1` convolution inputs: `[batch, channels, kernel − 1]`.
    pub conv_state: Tensor,
    /// Per value head `S` `[batch, v_heads, v_dim, k_dim]` — the delta rule's
    /// running memory.
    pub recurrent_state: Tensor,
}

impl SsmSlot {
    /// Copies `from`'s contents into these buffers, whose shapes are its.
    fn write(&self, from: &SsmSlot) -> CandleResult<()> {
        self.conv_state
            .slice_set(&from.conv_state.contiguous()?, 0, 0)?;
        self.recurrent_state
            .slice_set(&from.recurrent_state.contiguous()?, 0, 0)
    }

    /// This state where `once` copies to ([`SsmState::follow`]).
    pub(crate) fn moved(&self, once: &mut MoveOnce<'_>) -> CandleResult<Self> {
        Ok(Self {
            conv_state: once.tensor(&self.conv_state)?,
            recurrent_state: once.tensor(&self.recurrent_state)?,
        })
    }
}

/// Copies each DISTINCT tensor once and hands the same copy to every holder
/// of it (2026-11-29). A flowing state's holders share their tensors — its
/// start, anchor and the state before the anchor are clones of one state,
/// and the rollback copy shares what it did not replace ([`SsmState::tensors`]
/// says why it charges each once) — so a move that copied per holder put up
/// to nine copies of one state on the new device, against a budget sized for
/// one (114 MB a state on the 27B's far card, 441 MB budget). Keyed by
/// `Tensor::id`, which a clone keeps; a view over the same storage under
/// another id is copied separately, as before. Prior art: PyTorch's
/// `Module.to()` keeps tied parameters tied, and `copy.deepcopy` keeps a memo
/// keyed by `id()` — each distinct object copied once.
pub(crate) struct MoveOnce<'a> {
    copy: Copier<'a>,
    moved: std::collections::HashMap<candle_core::TensorId, Tensor>,
}

/// How [`MoveOnce`] copies one tensor (to a device, or in a test, anywhere new).
type Copier<'a> = Box<dyn FnMut(&Tensor) -> CandleResult<Tensor> + 'a>;

impl<'a> MoveOnce<'a> {
    /// Copies by `copy`, once a tensor.
    pub(crate) fn new(copy: impl FnMut(&Tensor) -> CandleResult<Tensor> + 'a) -> Self {
        Self {
            copy: Box::new(copy),
            moved: std::collections::HashMap::new(),
        }
    }

    /// Copies to `device`, once a tensor.
    pub(crate) fn to(device: &'a Device) -> Self {
        Self::new(move |t: &Tensor| t.to_device(device))
    }

    /// `t`'s copy: made now, or the one an earlier holder of `t` got.
    pub(crate) fn tensor(&mut self, t: &Tensor) -> CandleResult<Tensor> {
        if let Some(done) = self.moved.get(&t.id()) {
            return Ok(done.clone());
        }
        let done = (self.copy)(t)?;
        self.moved.insert(t.id(), done.clone());
        Ok(done)
    }
}

impl SsmState {
    /// The widest step whose rows are kept: the most positions a check reads
    /// (`network::protocol::MAX_SPEC_LOGITS_POSITIONS` — an honest chain is at
    /// most `config::MAX_GUESSES_PER_CHECK` + 1; a TREE is held to it, #437). A wider step is a prompt pass, never rewound into: its
    /// rows would be 128 MB a layer at 4,096 tokens of Qwen3.5-4B. The worker's
    /// own checks are held to it (`model_worker::LocalSpec`).
    pub(crate) const MOST_ROWS_KEPT: usize = crate::network::protocol::MAX_SPEC_LOGITS_POSITIONS;

    /// A state after `positions` tokens, with no second pair yet.
    pub(crate) fn new(current: SsmSlot, positions: usize) -> Self {
        Self {
            current,
            at: positions,
            previous: None,
            previous_at: None,
            rows: None,
            rows_held: 0,
            branched: false,
            flow: None,
            flow_begun: None,
            kept: None,
        }
    }

    pub(crate) fn current(&self) -> &SsmSlot {
        &self.current
    }

    /// What one step of a prompt chunk reads of this state, on `card`: a
    /// processor-held layer's, whose chunk runs there
    /// ([`LayerVariant::card_for_a_prompt`]). This one is not touched, so a
    /// step the card refuses is run again from it; [`Self::bring_home`] takes
    /// what the step left.
    pub(crate) fn lent_to(&self, card: &Device) -> CandleResult<Self> {
        if self.flow.is_some() || self.branched {
            candle_core::bail!("a recurrent state with a tree's rows in it stays where it is");
        }
        let mut once = MoveOnce::new(|t: &Tensor| sent_to_card(&own_storage(t.clone())?, card));
        Ok(Self::new(self.current.moved(&mut once)?, self.at))
    }

    /// Puts what a step from position `from` made of the state lent to it
    /// ([`Self::lent_to`]; a step from 0 starts its own) in `slot`, on `home`.
    /// The state the step read is there already, and is what a rewind of the
    /// step comes back to. Every copy is made before `slot` changes.
    pub(crate) fn bring_home(
        slot: &mut Option<Self>,
        stepped: Self,
        from: usize,
        home: &Device,
    ) -> CandleResult<()> {
        let mut once = MoveOnce::to(home);
        let current = stepped.current.moved(&mut once)?;
        let rows = stepped.rows.as_ref().map(|r| r.moved(&mut once));
        let rows = rows.transpose()?;
        let (previous, kept) = match slot.as_ref().filter(|_| from > 0) {
            Some(read) => (Some(read.current.clone()), read.kept.clone()),
            None => {
                let read = stepped.previous.as_ref().map(|s| s.moved(&mut once));
                (read.transpose()?, None)
            }
        };
        *slot = Some(Self {
            current,
            previous,
            rows,
            kept,
            ..stepped
        });
        Ok(())
    }

    /// Keeps the state as it stands, so [`Self::rewind_to`] can come back to
    /// it after any number of steps — where a rewind otherwise reaches no
    /// further than the last one. Nothing while a tree's rows stand in it,
    /// whose starts the flow keeps itself. On a card a copy, into buffers made
    /// once: steps write into the pair's own, whose addresses a captured step
    /// needs. On the processor a step makes a fresh state, so this one is
    /// shared.
    pub(crate) fn keep_to_come_back(&mut self) -> CandleResult<()> {
        let in_place = !self.current.recurrent_state.device().is_cpu();
        self.keep_as(in_place)
    }

    /// [`Self::keep_to_come_back`] as a device keeps it: `in_place` copied into
    /// buffers of its own (a card), else shared.
    fn keep_as(&mut self, in_place: bool) -> CandleResult<()> {
        if self.flow.is_some() || self.branched {
            self.kept = None;
            return Ok(());
        }
        let now = &self.current;
        let slot = if !in_place {
            now.clone()
        } else {
            let alike = |a: &Tensor, b: &Tensor| {
                a.dims() == b.dims() && a.dtype() == b.dtype() && a.device().same_device(b.device())
            };
            let into = match self.kept.take() {
                Some((_, s))
                    if alike(&s.conv_state, &now.conv_state)
                        && alike(&s.recurrent_state, &now.recurrent_state) =>
                {
                    s
                }
                _ => {
                    let room = |t: &Tensor| {
                        candle_core::long_lived::allocating_long_lived(|| {
                            Tensor::zeros(t.dims(), t.dtype(), t.device())
                        })
                    };
                    SsmSlot {
                        conv_state: room(&now.conv_state)?,
                        recurrent_state: room(&now.recurrent_state)?,
                    }
                }
            };
            into.write(now)?;
            into
        };
        self.kept = Some((self.at, slot));
        Ok(())
    }

    /// Puts the state [`Self::keep_to_come_back`] kept at `positions` back;
    /// `Ok(false)`, nothing changed, where it kept none there. It stays kept.
    /// `in_place`: written into the current pair's buffers, as a card needs.
    fn come_back_to(&mut self, positions: usize, in_place: bool) -> CandleResult<bool> {
        let Some((_, kept)) = self.kept.as_ref().filter(|(at, _)| *at == positions) else {
            return Ok(false);
        };
        if in_place {
            self.current.write(kept)?;
        } else {
            self.current = kept.clone();
        }
        self.previous_at = None;
        self.rows_held = 0;
        self.at = positions;
        self.branched = false;
        Ok(true)
    }

    /// Moves the whole state to `device`, where its layer now computes — the
    /// pair a step reads, the pair it can be taken back to, the last step's
    /// rows and a flowing tree's; `false` where it is there already
    /// (FUTURE_WORK #514). A conversation's state outlives the placement it
    /// was written under, as its attention cache does (#513,
    /// `LayerKv::conform_to`): a range served as a view over a copy placed
    /// otherwise keeps the same cache key, and a prefix snapshot is restored
    /// to the device it was taken on. Every DeltaNet step calls this first
    /// (`qwen35::DeltaNetWeights::forward_deltanet_into`), before anything
    /// reads the state; a take-back ([`Self::rewind_to`]) needs no weights, so
    /// it runs wherever the state is. Never inside a capture: a new copy or
    /// view keeps decode graphs of its own, and a conversation's first step on
    /// one is never captured (`DecodeGraph::follows_previous_step`).
    ///
    /// Prior art: llama.cpp allocates each layer's recurrent state on that
    /// layer's device (`llama-memory-recurrent.cpp:85-96`, `model.dev_layer(i)`)
    /// and never moves a layer, so the two cannot part there; ours can be
    /// re-placed under a standing conversation. PyTorch's `nn.Module.to()`
    /// moves a module's registered buffers with its parameters, and Hugging
    /// Face accelerate's `AlignDevicesHook` moves what a layer reads to its
    /// execution device in `pre_forward`. Taken: move at the layer's entry,
    /// the whole state at once.
    pub(crate) fn follow(&mut self, device: &Device) -> CandleResult<bool> {
        let held_on = self.current.recurrent_state.device().clone();
        if held_on.same_device(device) || crate::inference::split::kv_cache::held_state_stays() {
            return Ok(false);
        }
        // A copy between devices inside a CUDA graph capture is silent garbage
        // (`arch-inference.md`). A conversation's first step on a placement is
        // never captured (`DecodeGraph::follows_previous_step`), so this never
        // fires — and if it ever did, a refused capture beats wrong state.
        if qwen35::capturing(device) || qwen35::capturing(&held_on) {
            candle_core::bail!(
                "a recurrent state would move between devices inside a graph capture"
            )
        }
        // Everything is copied before anything is replaced: a failed copy
        // leaves the state as it was. ONE copier for every holder
        // ([`MoveOnce`]): what the holders shared before the move — a flow's
        // start, anchor and the state before it, the rollback copy and the
        // flow's row store — they share after it, copied once.
        let mut once = MoveOnce::to(device);
        let current = self.current.moved(&mut once)?;
        let previous = self
            .previous
            .as_ref()
            .map(|s| s.moved(&mut once))
            .transpose()?;
        let rows = self.rows.as_ref().map(|r| r.moved(&mut once)).transpose()?;
        let flow = self.flow.as_ref().map(|f| f.moved(&mut once)).transpose()?;
        let flow_begun = match &self.flow_begun {
            Some(begun) => Some(FlowBegun {
                at: begun.at,
                flow: begun
                    .flow
                    .as_ref()
                    .map(|f| f.moved(&mut once).map(Box::new))
                    .transpose()?,
            }),
            None => None,
        };
        let kept = match &self.kept {
            Some((at, slot)) => Some((*at, slot.moved(&mut once)?)),
            None => None,
        };
        self.kept = kept;
        self.current = current;
        self.previous = previous;
        self.rows = rows;
        self.flow = flow;
        self.flow_begun = flow_begun;
        if crate::inference::split::kv_cache::KV_CACHES_MOVED
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            tracing::info!(
                target: "swarmllm::inference::layers",
                from = ?held_on,
                to = ?device,
                positions = self.at,
                "DIAG: a held recurrent state followed its layer to another device \
                 (first in this process; kv_caches_moved counts the rest)"
            );
        }
        Ok(true)
    }

    /// Positions the state describes.
    pub(crate) fn positions(&self) -> usize {
        self.at
    }

    /// Whether a step from here to `positions` finds every buffer it writes —
    /// the next pair, and for a step of several positions rows enough to keep
    /// its inputs — since a captured step must allocate nothing
    /// (`KvCacheStore::every_cache_holds`). An ordinary step makes what is
    /// missing.
    /// Why [`Self::holds_a_step_to`] says no, in words (a DIAG line's).
    pub(crate) fn why_no_step_to(&self, positions: usize) -> String {
        let rows = positions.saturating_sub(self.at);
        match &self.flow {
            Some(flow) => format!("flowing: {}", flow.why_no_level_of(rows)),
            None if self.previous.is_none() => "no second state pair".into(),
            None => format!("no rows kept for a step of {rows}"),
        }
    }

    pub(crate) fn holds_a_step_to(&self, positions: usize) -> bool {
        let rows = positions.saturating_sub(self.at);
        // A flowing level: its store made; room in it and the rest are made
        // before the capture (`stage_flowing_level`).
        if let Some(flow) = &self.flow {
            return flow.holds_a_level();
        }
        self.previous.is_some()
            && (rows < 2 || self.rows.as_ref().is_some_and(|r| r.capacity() >= rows))
    }

    /// Readies a flowing forward of `rows` new rows (`parents`, the first at
    /// tree row `before`, the tree from `base`) at cache position `index_pos`
    /// to be CAPTURED, before the capture: the flow begun as the forward
    /// begins it ([`Self::flow_from`] — its rollback copy then holds what is
    /// made here), the anchor moved to the walk's row with the replay that
    /// takes, and the rest `qwen35::FlowRows::stage_level` makes. Inside the
    /// capture the forward finds each done. False (nothing captured) where
    /// no flow is under way or the forward would still make something.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_flowing_level(
        &mut self,
        base: usize,
        index_pos: usize,
        walk: usize,
        before: usize,
        parents: &[Option<usize>],
        rows: usize,
        device: &Device,
        shared_scratch: &mut Option<SsmSlot>,
    ) -> CandleResult<bool> {
        if self.flow.is_none() {
            tracing::debug!(
                index_pos,
                "DIAG: a flowing level runs uncaptured: its flow has not begun"
            );
            return Ok(false);
        }
        self.flow_from(base, index_pos)?;
        self.flow
            .as_ref()
            .expect("kept by flow_from")
            .check_walk(walk, before, parents)?;
        self.advance_walk(walk)?;
        let flow = self.flow.as_mut().expect("kept by flow_from");
        flow.stage_level(walk, before, parents, rows, device, shared_scratch)
    }

    /// The scratch pair a captured level of this layer's flow writes, if made.
    pub(crate) fn flow_scratch(&self) -> Option<&SsmSlot> {
        self.flow.as_ref().and_then(|flow| flow.scratch())
    }

    /// Takes the buffers the next step writes into, if kept. The step about to
    /// run overwrites the last one's rows.
    pub(crate) fn take_spare(&mut self) -> Option<SsmSlot> {
        self.previous_at = None;
        self.rows_held = 0;
        self.previous.take()
    }

    /// Keeps a step's inputs (`step`, each `[b, positions, …]`, contiguous) for
    /// a rewind into it — on a card copied into the buffers kept for them
    /// (`in_place`: made here when missing or too few, never inside a capture,
    /// which asks [`Self::holds_a_step_to`] first), on the processor as they
    /// are. A step of one position keeps none: every rewind it allows is to its
    /// start or its end. Called by the step, before [`Self::advance`].
    pub(crate) fn keep_rows(&mut self, step: SsmRows, in_place: bool) -> CandleResult<()> {
        let positions = step.capacity();
        self.rows_held = 0;
        if !(2..=Self::MOST_ROWS_KEPT).contains(&positions) {
            return Ok(());
        }
        if !in_place {
            self.rows = Some(step);
            self.rows_held = positions;
            return Ok(());
        }
        let buffers = match self.rows.take() {
            Some(kept) if kept.fits(&step, positions) => kept,
            _ => {
                // Room for any check a captured step carries, so a capture
                // never finds too few.
                let rows = positions.max(crate::inference::cuda_graph::MAX_POSITIONS);
                // Kept for the conversation: the caches' own pool on a card
                // (#367 (d)).
                let room = |t: &Tensor| {
                    let mut dims = t.dims().to_vec();
                    dims[1] = rows;
                    candle_core::long_lived::allocating_long_lived(|| {
                        Tensor::zeros(dims, t.dtype(), t.device())
                    })
                };
                SsmRows {
                    mixed: room(&step.mixed)?,
                    qk: room(&step.qk)?,
                    v: room(&step.v)?,
                    g: room(&step.g)?,
                    beta: room(&step.beta)?,
                }
            }
        };
        for (into, from) in buffers.tensors().iter().zip(step.tensors()) {
            into.slice_set(from, 1, 0)?;
        }
        self.rows = Some(buffers);
        self.rows_held = positions;
        Ok(())
    }

    /// The state after a step from [`Self::positions`] to `positions`, written
    /// into `next`. The state read is kept: the step can be taken back, and on
    /// a card it is the next step's buffers.
    pub(crate) fn advance(&mut self, next: SsmSlot, positions: usize) {
        let read = std::mem::replace(&mut self.current, next);
        self.previous = Some(read);
        self.previous_at = Some(self.at);
        self.at = positions;
        self.branched = false;
    }

    /// Readies the flow a forward of a tree that flows from `base` reads on, at
    /// cache position `index_pos`: the one under way, renumbered where a
    /// rebase made the walk's row the tree's first (`qwen35::FlowRows`), or a
    /// new one from this state where the tree starts here. Anything else is a
    /// conversation this layer does not hold, refused.
    ///
    /// Inside a capture, a forward staged before it ([`Self::stage_flowing_level`])
    /// has begun here already, and its copy — the state before the staging,
    /// the one a refusal takes back — stays. Replaced, that copy was the last
    /// holder of the buffers the staging replaced (the anchor `advance_to`
    /// moved, a store `make_room` gathered anew, a start a rebase let go), and
    /// dropping them inside the capture asked the driver to free memory made
    /// outside it, which it refuses (`cuMemFreeAsync` of an address no
    /// allocation node returned): the error surfaced at the layer's next
    /// driver call as `q35_deltanet: CUDA_ERROR_INVALID_VALUE`, and the memory
    /// leaked — the drafter's pool 0.8 → 2.5-2.9 GB within seconds (TH↔AU,
    /// 2026-11-23). PyTorch's `CUDAMallocAsyncAllocator` defers such frees
    /// to the capture's end for the same reason.
    pub(crate) fn flow_from(&mut self, base: usize, index_pos: usize) -> CandleResult<()> {
        let staged = self.flow_begun.as_ref().is_some_and(|b| b.at == index_pos)
            && qwen35::capturing(self.current.conv_state.device());
        // The slots the forward may write its rows into are the ones its
        // rollback copy, taken now, holds no row in (`FlowRows::note_begun`).
        if !staged {
            if let Some(flow) = self.flow.as_mut() {
                flow.note_begun();
            }
        }
        let begun = (!staged).then(|| FlowBegun {
            at: index_pos,
            flow: self.flow.clone().map(Box::new),
        });
        match &mut self.flow {
            Some(flow) => {
                let fits = (if base > flow.base() {
                    flow.rebase_onto(base)
                } else {
                    Ok(())
                })
                .and_then(|()| {
                    if base != flow.base() || flow.positions() != index_pos {
                        candle_core::bail!(
                            "a flowing tree from {base} at {index_pos}, where this layer's flows from {} and holds {}",
                            flow.base(),
                            flow.positions()
                        );
                    }
                    Ok(())
                });
                // A forward refused here leaves the flow as it found it: a
                // rebase onto its start is undone, so a later forward of the
                // same conversation reads on (security review 2026-11-22).
                if let Err(refused) = fits {
                    // Staged, the refusal's rewind takes the staged copy back.
                    if let Some(begun) = begun {
                        self.flow = begun.flow.map(|flow| *flow);
                    }
                    return Err(refused);
                }
            }
            None => {
                if self.branched || self.at != index_pos || base != index_pos {
                    candle_core::bail!(
                        "a flowing tree from {base} at {index_pos} on a DeltaNet state of {} positions{}",
                        self.at,
                        if self.branched { ", a tree check's" } else { "" }
                    );
                }
                self.flow = Some(qwen35::FlowRows::new(base, self.current.clone()));
                self.previous = None;
                self.previous_at = None;
                self.rows_held = 0;
            }
        }
        if let Some(begun) = begun {
            self.flow_begun = Some(begun);
        }
        // `current` is read again only where a flow's FIRST forward is put
        // back (its rollback copy holds no flow; the state is the one the flow
        // began from) or by a cut, which assigns it (`rewind_to`). Past the
        // flow's second rebase no start shares it, and it held a whole state
        // no cut reaches (`FlowRows::state_at` reads the starts and the state
        // before the anchor): one a recurrent layer, 114 MB over the 27B's far
        // card (2026-11-27). It points at the oldest start kept instead. The
        // rollback copy still holds what it held, so nothing is freed here —
        // it goes when the next forward's copy replaces this one — and never
        // inside a capture (gotcha #1165).
        if !qwen35::capturing(self.current.conv_state.device()) {
            if let Some(start) = self
                .flow
                .as_ref()
                .and_then(|flow| flow.oldest_start_unless_holding(&self.current))
            {
                self.current = start;
            }
        }
        Ok(())
    }

    /// What a flowing forward of `rows` new rows may newly hold on this layer's
    /// device, at most: the rows of inputs its store may newly allocate
    /// (`qwen35::FlowRows::rows_a_forward_may_allocate` — none where the store
    /// has room, the rows it grows by where it is full), and the two states the walk's
    /// checkpoint moves to, less what the forward lets go as it begins, before
    /// it makes them ([`Self::bytes_a_flow_lets_go_as_it_begins`]: the last
    /// rollback copy's own pair, counted in use until then — staging drops it
    /// outside a capture too, gotcha #1165). A row is its convolution's inputs
    /// and outputs (`channels` each) and its gates (two a value head) — on a
    /// 27B-class layer ~80 KB, far past its attention cache. An upper bound
    /// still: a full store's old tensors are let go during the forward, and a
    /// walk that does not move makes no pair. The forward's head-room claim
    /// adds it (`executor`, security review 2026-11-22: unclaimed, a tree of
    /// 512 rows grew a segment's card memory past its budget).
    pub(crate) fn bytes_a_flowing_forward_may_add(&self, rows: usize, walk: WalkAt) -> u64 {
        let slot = &self.current;
        let bytes = |t: &Tensor| t.elem_count() as u64 * t.dtype().size_in_bytes() as u64;
        let channels = slot.conv_state.dims().get(1).copied().unwrap_or(0);
        let heads = slot.recurrent_state.dims().get(1).copied().unwrap_or(0);
        let row =
            (2 * channels + 2 * heads) as u64 * slot.conv_state.dtype().size_in_bytes() as u64;
        let allocated = qwen35::FlowRows::rows_a_forward_may_allocate(self.flow.as_ref(), rows);
        let pair = 2 * (bytes(&slot.conv_state) + bytes(&slot.recurrent_state));
        // The copy taken after the walk ([`Self::advance_walk`]): the walk's
        // advances, exactly — the one as the forward begins makes each state
        // into memory an old one gave back, where nothing else held it. Not
        // inside a capture — the staging, outside it, is where a captured
        // forward's walk moves.
        let walk_adds = match &self.flow {
            Some(flow) if qwen35::rollback_after_the_walk() => {
                let mut held: std::collections::HashSet<_> =
                    [&self.current.conv_state, &self.current.recurrent_state]
                        .into_iter()
                        .map(Tensor::id)
                        .collect();
                if let Some(rows) = &self.rows {
                    held.extend(rows.tensors().into_iter().map(Tensor::id));
                }
                flow.bytes_the_walk_adds(walk.row, walk.base, &held)
            }
            _ => pair,
        };
        allocated as u64 * row + walk_adds.saturating_sub(self.bytes_a_flow_lets_go_as_it_begins())
    }

    /// What a flowing forward lets go as it BEGINS, before it makes anything:
    /// the tensors only the last forward's rollback copy holds — the pair its
    /// walk replaced, counted in [`Self::tensors`] — dropped when this
    /// forward's copy replaces it ([`Self::flow_from`], or staging a captured
    /// level before it, [`Self::stage_flowing_level`]), and on a flow's first
    /// forward the `previous` pair it drops. The walk's new pair is made after
    /// (the replay in `FlowRows::advance_to`), into the memory just given
    /// back. Claimed whole, the pair counted twice what a flow holds: on the
    /// 27B's far card (11-27, US [18, 64), 35 recurrent layers) 259 MB in use
    /// — the rollback pair among it — and 224 MB more claimed for each
    /// forward, against 441 MB, refused every flow whatever the tree's width.
    /// A tensor anything left holds — the state, the kept rows, the flow, its
    /// starts — is never counted, so what this credits is what is freed.
    ///
    /// Prior art: llama.cpp's recurrent memory allocates every state cell up
    /// front, the copies a rollback needs included (`llama-memory-recurrent.cpp`,
    /// `n_rows = mem_size * (1 + n_rs_seq)`), so a checkpoint that moves never
    /// grows its memory and nothing is claimed per step. Ours makes the pair
    /// per forward into the memory the last copy gave back; crediting it keeps
    /// the claim to what is new, as fixed cells would.
    fn bytes_a_flow_lets_go_as_it_begins(&self) -> u64 {
        let begun = self.flow_begun.as_ref().and_then(|b| b.flow.as_deref());
        let first = self.flow.is_none();
        if begun.is_none() && !(first && self.previous.is_some()) {
            return 0;
        }
        let mut kept: std::collections::HashSet<_> =
            [&self.current.conv_state, &self.current.recurrent_state]
                .into_iter()
                .map(Tensor::id)
                .collect();
        if let Some(rows) = &self.rows {
            kept.extend(rows.tensors().into_iter().map(Tensor::id));
        }
        if let Some(flow) = &self.flow {
            kept.extend(flow.tensors().into_iter().map(Tensor::id));
        }
        let mut let_go: Vec<&Tensor> = begun.map(|b| b.tensors()).unwrap_or_default();
        if first {
            if let Some(p) = &self.previous {
                let_go.extend([&p.conv_state, &p.recurrent_state]);
            }
        }
        let mut counted = std::collections::HashSet::new();
        let_go
            .into_iter()
            .filter(|t| !kept.contains(&t.id()) && counted.insert(t.id()))
            .map(|t| t.elem_count() as u64 * t.dtype().size_in_bytes() as u64)
            .sum()
    }

    /// The memory this layer's state lives in.
    pub(crate) fn home(&self) -> crate::inference::split::KvHome {
        crate::inference::split::KvHome::of(self.current.recurrent_state.device())
    }

    /// Moves the flow's anchor to the walk's row as a forward begins
    /// (`qwen35::FlowRows::advance_to`), after [`Self::flow_from`]. Where the
    /// copy is taken after the walk (`qwen35::rollback_after_the_walk`) and
    /// no capture is under way, the forward's rollback copy is let go first,
    /// the advance frees the pair it replaces as it makes the new one, and the
    /// copy is taken again after it — of the flow advanced, which a put-back
    /// restores and a rerun reads on from (its advance then moves nothing).
    /// Inside a capture nothing is freed (gotcha #1165): the copy the staging
    /// took stays, as it did. A walk that moves nothing touches nothing.
    pub(crate) fn advance_walk(&mut self, walk: usize) -> CandleResult<()> {
        let Some(flow) = self.flow.as_mut() else {
            candle_core::bail!("a flowing forward's walk on a DeltaNet layer with no flow");
        };
        if !flow.walk_moves(walk) {
            return Ok(());
        }
        let capturing = qwen35::capturing(self.current.conv_state.device());
        let begun = self
            .flow_begun
            .as_mut()
            .filter(|b| b.flow.is_some() && !capturing && qwen35::rollback_after_the_walk());
        let Some(begun) = begun else {
            return flow.advance_to(walk, qwen35::Freeing::Never);
        };
        drop(begun.flow.take());
        let moved = flow.advance_to(walk, qwen35::Freeing::AsItGoes);
        // The rows the walk left are no row of the copy taken next: this
        // forward's rows may go where they were (`FlowRows::note_begun`).
        flow.note_begun();
        // Taken again whether or not the advance finished: one that failed
        // part-way left an anchor on the walk's line (`FlowRows::advance_to`).
        begun.flow = Some(Box::new(flow.clone()));
        moved
    }

    /// The flow under way ([`Self::flow_from`]).
    pub(crate) fn flow_mut(&mut self) -> Option<&mut qwen35::FlowRows> {
        self.flow.as_mut()
    }

    /// A flowing forward was read: the cache holds the flow's rows, and no
    /// step reads on from `current` until a cut back to a start.
    pub(crate) fn note_flow_read(&mut self) {
        if let Some(flow) = &self.flow {
            self.at = flow.positions();
            self.branched = true;
        }
    }

    /// The step just taken ([`Self::advance`]) read a tree whose rows branch:
    /// only a rewind into it gives a state the reply can read on from.
    pub(crate) fn mark_branched(&mut self) {
        self.branched = true;
    }

    /// Whether the state is a branching tree's, awaiting its verdict
    /// ([`Self::mark_branched`]).
    pub(crate) fn is_branched(&self) -> bool {
        self.branched
    }

    /// Whether [`Self::rewind_to`] would succeed: the state is there already,
    /// the last step started there, or it is inside the last step and that
    /// step kept its rows up to it.
    pub(crate) fn can_rewind_to(&self, positions: usize) -> bool {
        if let Some(flow) = &self.flow {
            return flow.positions() == positions
                || self.flow_begun.as_ref().is_some_and(|b| b.at == positions)
                || flow.state_at(positions).is_some();
        }
        (self.at == positions && !self.branched)
            || self.previous_at == Some(positions)
            || self.rows_to_replay(positions).is_some()
            || self.kept.as_ref().is_some_and(|(at, _)| *at == positions)
    }

    /// Whether [`Self::keep_the_path`] would succeed.
    pub(crate) fn can_keep(&self, at: usize, path: &[usize]) -> bool {
        self.flow.is_none()
            && self.previous_at == Some(at)
            && self.previous.is_some()
            && self.rows.is_some()
            && !path.is_empty()
            && path.iter().all(|&row| row < self.rows_held)
    }

    /// After a step that read a tree of guesses from position `at`: the state after the rows of
    /// `path`, the way down the tree the reply took, each read after the one before it. They are
    /// the reply's next positions ([`crate::inference::split::KvCacheStore::keep_the_path`]).
    /// As [`Self::rewind_to`] does for a step's first rows, from the same kept inputs.
    pub(crate) fn keep_the_path(&mut self, at: usize, path: &[usize]) -> CandleResult<()> {
        let (true, Some(read), Some(kept)) = (self.can_keep(at, path), &self.previous, &self.rows)
        else {
            candle_core::bail!("the last step did not keep the rows {path:?} from {at}")
        };
        let in_place = !self.current.recurrent_state.device().is_cpu();
        let rows = qwen35::rows_picked(kept, path)?;
        let into = in_place.then_some(&self.current);
        self.current = qwen35::replay_rows(read, &rows, path.len(), into)?;
        self.at = at + path.len();
        self.branched = false;
        self.kept.take_if(|(kept_at, _)| *kept_at > at);
        // A rewind further back replays the step's first rows, which are the reply's only as far
        // as the path ran along them.
        self.rows_held = (path.iter().enumerate())
            .take_while(|&(i, &row)| i == row)
            .count();
        Ok(())
    }

    /// The rows a rewind to `positions` replays: inside the last step (after
    /// its start, before where the state is now) and within the rows it kept.
    fn rows_to_replay(&self, positions: usize) -> Option<usize> {
        let from = self.previous_at?;
        let rows = positions.checked_sub(from)?;
        (rows > 0 && positions < self.at && rows <= self.rows_held && self.rows.is_some())
            .then_some(rows)
    }

    /// Puts the state back to `positions` — see [`Self::can_rewind_to`];
    /// `Ok(false)` (and nothing changed) otherwise. Never past the last step's
    /// start: a recurrent state cannot give back tokens it has summarised
    /// (#117). Into the last step, its first rows are replayed from the state
    /// it read, into the current pair's buffers on a card; the state it read is
    /// kept, so a later rewind to a position before this one still works.
    pub(crate) fn rewind_to(&mut self, positions: usize) -> CandleResult<bool> {
        // A state kept past here describes words the reply no longer holds;
        // other words may reach its position next. (llama.cpp's server erases
        // a sequence's checkpoints past the kept prefix for the same reason.)
        if self.can_rewind_to(positions) {
            self.kept.take_if(|(at, _)| *at > positions);
        }
        // A flowing tree's rows sit in the cache in the order SENT, never the
        // reply's (`pipeline::dsd_flow`): the one cut a flow asks for is back
        // to a tree's start — a rebase, or a failed flow's rounds — and the
        // flow kept the state there (`qwen35::FlowRows::state_at`).
        //
        // A forward that failed part-way is put back where it began: the flow
        // as it stood then (this layer kept its rows before a later layer
        // failed), or as it is (this layer kept nothing).
        if let Some(flow) = &self.flow {
            if let Some(begun) = self.flow_begun.take_if(|b| b.at == positions) {
                self.at = positions;
                match begun.flow {
                    Some(flow) => self.flow = Some(*flow),
                    None => {
                        self.flow = None;
                        self.branched = false;
                    }
                }
                return Ok(true);
            }
            if flow.positions() == positions {
                return Ok(true);
            }
            let Some(state) = flow.state_at(positions) else {
                return Ok(false);
            };
            self.current = state.clone();
            self.flow = None;
            self.flow_begun = None;
            self.at = positions;
            self.branched = false;
            self.previous = None;
            self.previous_at = None;
            self.rows_held = 0;
            return Ok(true);
        }
        if self.at == positions {
            // A branching tree's end is no position the reply holds.
            return Ok(!self.branched);
        }
        if let Some(rows) = self.rows_to_replay(positions) {
            let (Some(read), Some(kept)) = (&self.previous, &self.rows) else {
                return Ok(false);
            };
            let in_place = !self.current.recurrent_state.device().is_cpu();
            self.current =
                qwen35::replay_rows(read, kept, rows, in_place.then_some(&self.current))?;
            self.at = positions;
            self.branched = false;
            return Ok(true);
        }
        if self.previous_at != Some(positions) {
            let in_place = !self.current.recurrent_state.device().is_cpu();
            return self.come_back_to(positions, in_place);
        }
        let Some(read) = self.previous.take() else {
            return Ok(false);
        };
        // The newer pair becomes the buffers the re-run writes into; what it
        // holds may never have run, so it describes no position.
        self.previous = Some(std::mem::replace(&mut self.current, read));
        self.previous_at = None;
        self.rows_held = 0;
        self.at = positions;
        self.branched = false;
        Ok(true)
    }

    /// Every buffer the state holds, for the memory it is charged — EACH ONCE.
    /// A flow's holders share their tensors: `FlowRows::new` makes its start,
    /// anchor and the state before the anchor clones of `current`, a rebase
    /// keeps a clone of the state before the anchor, and the rollback copy
    /// (`flow_begun`) shares all it did not replace. The store's occupancy
    /// sums this list (`KvCacheEntry::occupancy`), so listed once per
    /// holder one state was charged four times from a flow's first forward:
    /// on the 27B's far card (11-27, US [18, 64), 35 recurrent layers) each
    /// state is 114 MB against a 441 MB budget.
    pub(crate) fn tensors(&self) -> Vec<&Tensor> {
        let mut out = vec![&self.current.conv_state, &self.current.recurrent_state];
        if let Some(p) = &self.previous {
            out.extend([&p.conv_state, &p.recurrent_state]);
        }
        if let Some((_, kept)) = &self.kept {
            out.extend([&kept.conv_state, &kept.recurrent_state]);
        }
        if let Some(rows) = &self.rows {
            out.extend(rows.tensors());
        }
        if let Some(flow) = &self.flow {
            out.extend(flow.tensors());
        }
        // A step's start holds only what the step replaced.
        if let Some(begun) = self.flow_begun.as_ref().and_then(|b| b.flow.as_deref()) {
            out.extend(begun.tensors());
        }
        let mut seen = std::collections::HashSet::with_capacity(out.len());
        out.retain(|t| seen.insert(t.id()));
        out
    }
}

/// A layer's feed-forward — either dense or MoE.
// A card build's variants differ in size (its `Mlp` is 368 bytes), which only
// a card build's clippy reports: the enum is held once a layer in the model's
// `Vec` and never moved on a forward, so the size costs nothing, where a `Box`
// on either variant would add a pointer read to every layer's feed-forward.
#[cfg_attr(feature = "candle-cuda", allow(clippy::large_enum_variant))]
#[derive(Debug, Clone)]
pub(crate) enum FfnVariant {
    Dense(Mlp),
    MoE(MoeFfn),
}

impl FfnVariant {
    /// The feed-forward of one layer. `normed` is the layer's `ffn_norm` of
    /// `attn_out`, the residual stream after attention; every family reads
    /// `normed`, and Gemma 4's MoE layer reads `attn_out` as well
    /// ([`DenseBeside`]). Every executor path runs a layer's feed-forward
    /// through here, so none can drop that layer's dense branch.
    pub(crate) fn forward(
        &self,
        normed: &Tensor,
        attn_out: &Tensor,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        match self {
            FfnVariant::Dense(mlp) => mlp.forward(normed, lora),
            FfnVariant::MoE(moe) => match &moe.beside {
                None => moe.forward(normed),
                Some(b) => {
                    let dense = b.mlp_post_norm.forward(&b.mlp.forward(normed, lora)?)?;
                    let experts = moe.forward_routed_by(
                        &b.experts_norm.forward(attn_out)?,
                        Some(&b.router_norm.forward(attn_out)?),
                    )?;
                    dense + b.experts_post_norm.forward(&experts)?
                }
            },
        }
    }
}

/// Mark every dense layer's attention output and feed-forward down
/// projection to accumulate in f32 on a card, for an architecture that asks
/// (`ModelArch::accumulates_outputs_in_f32`). Asked ONCE, by the loader, after
/// every layer is built — the projections are made at ten sites across the
/// architectures' branches, and a mark at each would be the one a new branch
/// forgets. Answers (marked, could not be marked).
pub(crate) fn accumulate_output_projections_in_f32(layers: &mut [LayerVariant]) -> (usize, usize) {
    let (mut marked, mut missed) = (0, 0);
    for layer in layers {
        if let LayerVariant::Dense(w) = layer {
            let mut projections = vec![&mut w.attention_wo];
            if let FfnVariant::Dense(mlp) = &mut w.ffn {
                projections.push(&mut mlp.ffn_down);
            }
            for p in projections {
                if p.accumulate_in_f32() {
                    marked += 1;
                } else {
                    missed += 1;
                }
            }
        }
    }
    (marked, missed)
}

/// Whether the loader joins the projections that read one activation into one
/// weight ([`merge_projections_sharing_an_input`]). `SWARMLLM_MERGE_PROJECTIONS=0`
/// keeps them apart, the A/B.
pub(crate) fn merges_projections() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_MERGE_PROJECTIONS").as_deref() != Ok("0"))
}

/// Whether a feed-forward held on the PROCESSOR joins its gate and up too
/// (`SWARMLLM_MERGE_FFN_ON_PROCESSOR=0` keeps them apart, the A/B; a card
/// always joins). Joined by default since 2026-11-30: three arms in one binary,
/// ABBA, 4 threads (`~/swarmllm-gate/deep/merge1129/cpuwidth_1129.sh`), decode
/// best-of joined vs apart — Llama 3.2 3B Q4_K_M 19.7-20.1 vs 19.2-19.3 tok/s,
/// Qwen2.5-Coder-7B 9.5-9.8 vs 9.3-9.5, Qwen2.5-1.5B Q8_0 25.3-26.5 vs
/// 24.9-25.1 — and 2-8 row checks and prompts level within the runs' spread.
/// A first sitting (11-29) read the 1.5B's 4-row check ~3% slower joined; it
/// did not reproduce (57.5-60.2 apart, 58.1-60.1 joined).
/// Prior art: llama.cpp keeps gate and up as two weights on every backend
/// unless the file ships one `ffn_gate_up` (`llama-model.cpp`); vLLM joins them
/// (`MergedColumnParallelLinear`).
pub(crate) fn ffn_joins_on_the_processor() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_MERGE_FFN_ON_PROCESSOR").as_deref() != Ok("0"))
}

/// How many groups [`merge_projections_sharing_an_input`] joined.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProjectionsJoined {
    /// Layers whose Q, K and V became one weight.
    pub(crate) attention: usize,
    /// Dense gated feed-forwards whose gate and up became one weight — a
    /// mixture-of-experts layer's dense branch too (Gemma 4).
    pub(crate) feed_forward: usize,
    /// Groups the device refused to join (kept apart).
    pub(crate) refused: usize,
    /// Q|K|V already one weight, read so from the file
    /// (`split::loader::read_as_one`; a file's own `attn_qkv` too): not joined
    /// here, and not counted in [`Self::attention`].
    pub(crate) attention_read_as_one: usize,
    /// Gate|up pairs already one weight, read so from the file
    /// (`split::loader::read_as_one`; Phi-3's own `ffn_up` too): not joined
    /// here, and not counted in [`Self::feed_forward`].
    pub(crate) feed_forward_read_as_one: usize,
}

/// Join the projections that read ONE activation into one weight each
/// ([`QMatMul::joined`]): Q|K|V of a dense layer that keeps its own cache, and
/// the gate|up of every dense gated feed-forward, whatever kind of layer holds
/// it — the dense branch beside Gemma 4's experts included. A decoded token's step is bound by how many kernels it launches (#147,
/// `docs/invariants/inference.md` § "A decode token is bound by GPU submission
/// COUNT"): [`QMatMul::forward_shared`] already quantized the activation once
/// for the group, and one product now replaces three (attention) and two
/// (feed-forward) — 3 fewer launches a layer. A decoded row's slices are
/// views of the one product, copied nowhere (one row is contiguous); a
/// several-row forward copies each slice out. Run once by the loader, after
/// every layer is built and before anything else marks or copies a weight. A
/// layer whose parts cannot be joined (types differ — a Q4_K_M file's Q6_K V —,
/// V is K, a dequantized weight) keeps them apart. Each joined layer on a
/// card gives its parts' memory back to the driver before the next is joined
/// (`cuda_pool::trim`), so a load holds at most one layer's join beyond the
/// model: under WSL an allocation past the card is lent host memory instead
/// of refused, and a weight there would stay slow.
///
/// Prior art: vLLM loads Q, K, V into one `QKVParallelLinear` and gate, up
/// into one `MergedColumnParallelLinear`; llama.cpp fuses the gate/up GEMV
/// with its GLU instead (ggml-org/llama.cpp#16715) and discusses QKV weights
/// stored together (#16813). Taken: vLLM's load-time join, which needs no new
/// kernel; the GLU fusion would also drop the activation's launch.
/// Not joined yet: Qwen 3.5's attention (its forward multiplies each
/// projection on its own) and a mixture-of-experts layer's shared expert.
///
/// `ffn_on_the_processor`: whether a gate|up held on the processor is joined
/// too — [`ffn_joins_on_the_processor`] for a load (its A/B), REQUIRED so no
/// caller decides it on its own.
pub(crate) fn merge_projections_sharing_an_input(
    layers: &mut [LayerVariant],
    ffn_on_the_processor: bool,
) -> ProjectionsJoined {
    let mut joined = ProjectionsJoined::default();
    // A join the device refuses (no room for it) keeps that group apart: the
    // load that worked without joining still works.
    let mut join = |parts: &[&QMatMul], what: &str| match QMatMul::joined(parts) {
        Ok(slices) => slices,
        Err(e) => {
            joined.refused += 1;
            tracing::warn!(error = %e, what, "projections kept apart: the join was refused");
            None
        }
    };
    let mut attention = 0;
    let mut feed_forward = 0;
    let (mut attention_read_as_one, mut feed_forward_read_as_one) = (0, 0);
    for layer in layers.iter_mut() {
        let mut card = None;
        if let LayerVariant::Dense(w) = &mut *layer {
            if w.attention_wk
                .as_ref()
                .is_some_and(|k| w.attention_wq.one_weight_with(k))
            {
                attention_read_as_one += 1;
            }
            if let (None, Some(k), Some(v)) = (w.kv_source, &w.attention_wk, &w.attention_wv) {
                let parts = [&w.attention_wq, k, v];
                if let Some(Ok([q, k, v])) = join(&parts, "Q|K|V").map(<[QMatMul; 3]>::try_from) {
                    card = q.joined_weight_device().filter(Device::is_cuda);
                    (w.attention_wq, w.attention_wk, w.attention_wv) = (q, Some(k), Some(v));
                    attention += 1;
                }
            }
        }
        // Gemma 4's MoE layer runs a dense gated feed-forward beside its experts
        // (`MoeFfn::beside`), read by the dense loader (`load_dense_mlp`), so it
        // is read as one, or joined here, like any other. Prior art:
        // vLLM's `MergedColumnParallelLinear` holds every gated MLP's gate|up as
        // one, the dense MLP of its Gemma 4 MoE block included.
        let dense = match layer.ffn_mut() {
            FfnVariant::Dense(m) => Some(m),
            FfnVariant::MoE(moe) => moe.beside.as_deref_mut().map(|b| &mut b.mlp),
        };
        if let Some(m) = dense {
            if m.ffn_gate
                .as_ref()
                .is_some_and(|g| g.one_weight_with(&m.ffn_up))
            {
                feed_forward_read_as_one += 1;
            }
            let pair = m
                .ffn_gate
                .as_ref()
                .filter(|gate| {
                    gate.quantized_weight_device()
                        .is_some_and(|on| on.is_cuda() || ffn_on_the_processor)
                })
                .and_then(|gate| join(&[gate, &m.ffn_up], "gate|up"));
            if let Some(Ok([g, u])) = pair.map(<[QMatMul; 2]>::try_from) {
                card = card.or_else(|| g.joined_weight_device().filter(Device::is_cuda));
                (m.ffn_gate, m.ffn_up) = (Some(g), u);
                feed_forward += 1;
            }
        }
        if let Some(card) = card {
            crate::inference::cuda_pool::trim(&card);
        }
    }
    joined.attention = attention;
    joined.feed_forward = feed_forward;
    joined.attention_read_as_one = attention_read_as_one;
    joined.feed_forward_read_as_one = feed_forward_read_as_one;
    joined
}

/// Extra metadata for DeepSeek-V2/V3 MoE+MLA models.
#[derive(Clone, Debug)]
pub(crate) struct DeepSeekMeta {
    pub(crate) n_experts: usize,
    pub(crate) n_experts_used: usize,
    pub(crate) n_shared_experts: usize,
    pub(crate) kv_lora_rank: usize,
    pub(crate) q_lora_rank: usize,
    pub(crate) key_length: usize,
    pub(crate) value_length: usize,
    pub(crate) rope_dim: usize,
}

// ── Per-layer weights ──

#[derive(Debug, Clone)]
pub(crate) struct LayerWeights {
    pub(crate) attention_wq: QMatMul,
    /// K and V: `None` only on a layer that reads another's cache
    /// ([`Self::kv_source`]), which never multiplies by them — not loaded, and
    /// a file may leave them out (#588: Gemma 4's shared layers, llama.cpp's
    /// `TENSOR_NOT_REQUIRED`).
    pub(crate) attention_wk: Option<QMatMul>,
    pub(crate) attention_wv: Option<QMatMul>,
    pub(crate) attention_wo: QMatMul,
    /// Qwen2 has QKV biases; for architectures without biases these are None.
    pub(crate) attention_bq: Option<Tensor>,
    pub(crate) attention_bk: Option<Tensor>,
    pub(crate) attention_bv: Option<Tensor>,
    /// The attention output projection's bias (`attn_output.bias`: gpt-oss),
    /// added after it and after any adapter's delta, as llama.cpp's
    /// `build_attn` adds `wo_b` — in [`Self::output_projection`], the one place
    /// both attention paths project. `None` for most families.
    pub(crate) attention_bo: Option<Tensor>,
    /// `blk.N.attn_gate`: read off the layer's normed INPUT, its sigmoid
    /// multiplies the attention's output before [`Self::attention_wo`] — a
    /// number a channel in Muse Glimmer (llama.cpp `muse-glimmer.cpp`, as
    /// `afmoe.cpp`), one a head in LFM3 (`lfm3.cpp`). Applied in
    /// [`Self::output_projection`]. `None` for every other family here.
    pub(crate) attn_gate: Option<QMatMul>,
    /// The layer's attention sinks ([`AttentionSinks`]: gpt-oss), handed to
    /// every attention call the layer makes. `None` for most families.
    pub(crate) attn_sinks: Option<AttentionSinks>,
    pub(crate) attention_norm: RmsNorm,
    /// Qwen3 applies RmsNorm to Q per-head after projection (before RoPE).
    pub(crate) attn_q_norm: Option<RmsNorm>,
    /// Qwen3 applies RmsNorm to K per-head after projection (before RoPE).
    pub(crate) attn_k_norm: Option<RmsNorm>,
    pub(crate) ffn: FfnVariant,
    pub(crate) ffn_norm: RmsNorm,
    /// Gemma 2 post-attention RmsNorm (applied after attention, before residual add).
    pub(crate) post_attention_norm: Option<RmsNorm>,
    /// Gemma 2 post-FFN RmsNorm (applied after FFN, before residual add).
    pub(crate) post_ffw_norm: Option<RmsNorm>,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    /// If true, use contiguous RoPE (rope); if false, use interleaved (rope_i).
    pub(crate) use_rope_contiguous: bool,
    /// Gemma 2 attention logit soft-capping: `tanh(logits / cap) * cap` before softmax.
    pub(crate) attn_logit_softcap: Option<f32>,
    /// Number of head dimensions that receive RoPE. When < head_dim, only the first
    /// `rope_dim` dimensions are rotated and the rest pass through unchanged (partial RoPE,
    /// used by GLM-4). When == head_dim, standard full RoPE is applied.
    pub(crate) rope_dim: usize,
    /// If true, skip RoPE entirely for this layer (Llama 4 NoPE layers).
    pub(crate) skip_rope: bool,
    /// Q and K are normalised over each head AFTER RoPE ([`AfterRope`]); `None` where
    /// `attn_q_norm`/`attn_k_norm`, if any, run BEFORE it (Qwen 3, Gemma 3).
    pub(crate) qk_rms_norm_after_rope: Option<AfterRope>,
    /// A sliding-window layer: a query at position `p` attends only the keys
    /// at `p - window < k <= p` (llama.cpp `LLAMA_SWA_TYPE_STANDARD`). Gemma 2
    /// windows every other layer at 4,096 positions; `None` attends the whole
    /// cache. Set from `split::SlidingWindow`, the one reading of the model's
    /// window; applied by [`Self::window_start_for`].
    pub(crate) sliding_window: Option<usize>,
    /// Multiplies the queries after RoPE, for a family whose attention scale
    /// is not `1/sqrt(head_dim)`: the attention's own `1/sqrt(head_dim)` then
    /// leaves the family's. Gemma 2's 27B scales by `1/sqrt(n_embd / n_head)`
    /// — llama.cpp's `ggml_scale(Qcur, f_attention_scale)`, after RoPE as
    /// there. Set from `split::queries_scaled`; `None` for every other model.
    pub(crate) query_scale: Option<QueryScale>,
    /// Normalise V over each head by its RMS, with NO weight and this
    /// epsilon, before it is cached — Gemma 4 (`ggml_rms_norm(Vcur)`,
    /// `models/gemma4.cpp`), whose queries and keys are normalised with
    /// weights (`attn_q_norm`/`attn_k_norm`). `None` for every other family.
    pub(crate) v_rms_norm: Option<f64>,
    /// Multiplies the layer's whole output, residual included — Gemma 4's
    /// `layer_output_scale` (llama.cpp's `out_scale`). Applied where the
    /// layer's output is assembled (`split::executor::dense_layer` and the
    /// batched loop); `None` for every other family.
    pub(crate) output_scale: Option<f64>,
    /// Gemma 4 E2B/E4B's per-layer embedding ([`PerLayerEmbedding`]), added
    /// where the layer's output is assembled; `None` for every other layer.
    /// Boxed: every other layer carries only the pointer.
    pub(crate) per_layer_embedding: Option<Box<PerLayerEmbedding>>,
    /// A layer that keeps no KV cache and attends another layer's instead —
    /// the SEGMENT-LOCAL index of that layer (`split::kv_sources`, the E2B/E4B's
    /// shared layers). Its K and V weights are never read ([`Self::unbiased_projections`]);
    /// the executor hands its attention the source's slot ([`Self::kv_slot`]),
    /// which the source filled earlier in the same forward ([`shared_history`]).
    /// `None` for every layer that keeps its own.
    pub(crate) kv_source: Option<usize>,
}

/// Gemma 4 E2B/E4B's per-layer embedding (llama.cpp `models/gemma4.cpp`,
/// "per-layer embedding"; HF `Gemma4TextDecoderLayer`): after the layer's
/// feed-forward residual, `x + post_norm(proj(gelu(inp_gate(x)) * input))`,
/// `input` this layer's slice of what the embedding step builds from the
/// prompt's tokens (`split::PerLayerInputs`). Applied in ONE place,
/// `split::executor::scaled_output`, which every layer path assembles its
/// output through — before the layer's output scale, as llama.cpp does.
#[derive(Debug, Clone)]
pub(crate) struct PerLayerEmbedding {
    /// `blk.N.inp_gate`: `n_embd → n_embd_per_layer`.
    pub(crate) inp_gate: QMatMul,
    /// `blk.N.proj`: `n_embd_per_layer → n_embd`.
    pub(crate) proj: QMatMul,
    /// `blk.N.post_norm`.
    pub(crate) post_norm: RmsNorm,
}

impl PerLayerEmbedding {
    /// `x` (`[b, seq, n_embd]`, the layer's output with its residual) with the
    /// layer's embedding added; `input` is `[b, seq, n_embd_per_layer]`. GELU
    /// is the tanh form (`ggml_gelu`, HF `gelu_pytorch_tanh`), as the
    /// family's feed-forward.
    pub(crate) fn forward(&self, x: &Tensor, input: &Tensor) -> CandleResult<Tensor> {
        // The processor's one GELU product (`fast_math::gelu_mul`); a card's is candle's.
        let gated = crate::inference::fast_math::gelu_mul(&self.inp_gate.forward(x)?, input)?;
        x + self.post_norm.forward(&self.proj.forward(&gated)?)?
    }

    /// For a processor layer readied on the card ([`LayerOnTheCard`]): the
    /// norm copied over; the projections copy their weights per call
    /// ([`LayerVariant::projections_mut`] lists them).
    fn sent_to_card(&self, card: &Device) -> CandleResult<Self> {
        Ok(Self {
            post_norm: self.post_norm.sent_to_card(card)?,
            ..self.clone()
        })
    }
}

/// Where a sliding window of `window` positions starts for queries at
/// `index_pos..index_pos + seq_len`: the first key the FIRST of them may see
/// (`p - window < k`, llama.cpp's `is_masked_swa`), so every query's window
/// lies inside `start..`. `None` while the LAST query still sees position 0 —
/// the window keeps nothing out, and the layer reads its cache exactly as a
/// layer with no window does, the same path and the same numbers.
pub(crate) fn window_start(window: usize, index_pos: usize, seq_len: usize) -> Option<usize> {
    let last = index_pos + seq_len.max(1) - 1;
    (window > 0 && last >= window).then(|| (index_pos + 1).saturating_sub(window))
}

/// `t` from position `start` of its sequence dimension `dim` to the end: a
/// view, no copy.
fn from_position(t: &Tensor, dim: usize, start: usize) -> CandleResult<Tensor> {
    let len = t.dim(dim)?;
    t.narrow(dim, start, len.saturating_sub(start))
}

impl LayerWeights {
    /// Where this layer's sliding window starts for queries at
    /// `index_pos..index_pos + seq_len` ([`window_start`]), when it keeps any
    /// key out: `None` for a layer with no window and for one whose window
    /// still covers the whole cache.
    pub(crate) fn window_start_for(&self, index_pos: usize, seq_len: usize) -> Option<usize> {
        self.sliding_window
            .and_then(|w| window_start(w, index_pos, seq_len))
    }

    /// `v` (`[b, seq, heads, head_dim]`) normalised per head by
    /// [`Self::v_rms_norm`] — the ONE place it is applied, for both attention
    /// entry points; untouched for a model without one.
    fn normed_values(&self, v: Tensor) -> CandleResult<Tensor> {
        match self.v_rms_norm {
            Some(eps) => rms_over_last_dim(&v, eps),
            None => Ok(v),
        }
    }

    /// `q` times [`Self::query_scale`], untouched (no op, no launch) for a
    /// model without one.
    ///
    /// Scaled by place, the rows of one step are multiplied together, as views: a forward
    /// crosses from one step to the next once in thousands of positions, and nothing is
    /// uploaded for it, so a captured step may do it.
    fn scaled_queries(&self, q: Tensor, index_pos: usize, rows: usize) -> CandleResult<Tensor> {
        let (by, every) = match self.query_scale {
            None => return Ok(q),
            Some(QueryScale::Even(scale)) => return q * scale,
            Some(QueryScale::ByPlace { by, every }) => (by, every),
        };
        let step_of = |place: usize| place / every.max(1);
        let steps: Vec<usize> = ROW_POSITIONS.with(|p| match p.borrow().as_ref() {
            Some(tree) => tree
                .positions
                .iter()
                .map(|&p| step_of(p as usize))
                .collect(),
            None => (index_pos..index_pos + rows).map(step_of).collect(),
        });
        if steps.len() != rows {
            candle_core::bail!("{rows} queries of {} places", steps.len());
        }
        if steps.iter().all(|&step| step == 0) {
            return Ok(q);
        }
        let mut from = 0;
        let mut pieces = Vec::new();
        for alike in steps.chunk_by(|a, b| a == b) {
            let scale = 1.0 + by * ((alike[0] + 1) as f64).ln();
            pieces.push((q.narrow(2, from, alike.len())? * scale)?);
            from += alike.len();
        }
        match pieces.as_slice() {
            [all] => Ok(all.clone()),
            pieces => Tensor::cat(pieces, 2),
        }
    }

    /// The keys this layer's queries may see, cut to its window where it
    /// binds — the ONE place a sliding window is applied to the cache, for
    /// every request's attention ([`Self::attended`]). Answers the flash kernel's left window
    /// beside: every other path reads the window from the mask the forward
    /// built for it (`ForwardMasks`), over the same keys. The queries are the
    /// cache's LAST `seq_len` positions — the reading the forward's masks are
    /// built on (its `kv_offset`), so the two cannot disagree about where the
    /// window starts.
    ///
    /// `k`/`v` hold the history from position `held_from` (`LayerKv::held_from`):
    /// 0, or where a windowed layer's slid cache now starts (FUTURE_WORK #281).
    /// The window is found in POSITIONS and cut in the buffer, so a slid cache
    /// hands the kernels the very keys a whole one would — and a window
    /// reaching before what is held is an error, never a shorter window.
    #[allow(clippy::type_complexity)]
    fn keys_in_window(
        &self,
        seq_len: usize,
        k: Tensor,
        v: Tensor,
        mirror: Option<(Tensor, Tensor)>,
        held_from: usize,
    ) -> CandleResult<(
        Tensor,
        Tensor,
        Option<(Tensor, Tensor)>,
        Option<usize>,
        usize,
    )> {
        let reach = held_from + k.dim(2)?;
        // A tree's rows are cut by their POSITIONS, which are not where they
        // lie in the cache (#753).
        let start = match self.sliding_window {
            None => None,
            Some(_) => match tree_window_start(seq_len, reach)? {
                Some(of_the_tree) => of_the_tree,
                None => self.window_start_for(reach.saturating_sub(seq_len), seq_len),
            },
        };
        let (Some(start), Some(window)) = (start, self.sliding_window) else {
            if held_from > 0 {
                candle_core::bail!(
                    "a cache holding positions from {held_from} on reached a layer that reads \
                     its whole history (FUTURE_WORK #281)"
                );
            }
            return Ok((k, v, mirror, None, 0));
        };
        if start < held_from {
            candle_core::bail!(
                "this layer's window starts at position {start}, before the {held_from} its \
                 cache still holds (FUTURE_WORK #281)"
            );
        }
        // Absolute, as `held_from` is: the position the handed-over keys start at.
        let key_origin = start;
        let start = start - held_from;
        // BHSD: positions on dim 2; the f16 mirror is BSHD, positions on dim 1.
        let mirror = match mirror {
            Some((mk, mv)) => Some((from_position(&mk, 1, start)?, from_position(&mv, 1, start)?)),
            None => None,
        };
        Ok((
            from_position(&k, 2, start)?,
            from_position(&v, 2, start)?,
            mirror,
            Some(window - 1),
            key_origin,
        ))
    }

    /// Pre-split weights for tensor parallelism, reducing VRAM per rank.
    ///
    /// Follows the Megatron-LM TP strategy:
    /// - Column-parallel (Q/K/V/gate/up): split output dim across heads/columns
    /// - Row-parallel (output/down): split input dim to match column-parallel output
    ///
    /// Quantized weights are dequantized to f32 during splitting. The per-rank
    /// slice is smaller (1/tp_size), so total VRAM per rank decreases despite
    /// the f32 format.
    pub(crate) fn pre_split_for_tp(
        &mut self,
        tp_rank: usize,
        tp_size: usize,
        device: &Device,
    ) -> CandleResult<()> {
        if tp_size <= 1 {
            return Ok(());
        }

        let heads_per_rank = self.n_head / tp_size;
        let kv_heads_per_rank = self.n_kv_head.div_ceil(tp_size);
        let head_offset = tp_rank * heads_per_rank * self.head_dim;
        let head_len = heads_per_rank * self.head_dim;
        let kv_offset = tp_rank * kv_heads_per_rank * self.head_dim;
        let kv_len = kv_heads_per_rank * self.head_dim;

        // Column-parallel: Q, K, V (split output dim = dim 1)
        self.attention_wq = self
            .attention_wq
            .narrow_tp(1, head_offset, head_len, device)?;
        for kv in [&mut self.attention_wk, &mut self.attention_wv] {
            if let Some(w) = kv.as_ref() {
                *kv = Some(w.narrow_tp(1, kv_offset, kv_len, device)?);
            }
        }

        // Column-parallel too: the gate has one value for each channel of the
        // output (one a head, LFM3's, never comes here: the scheduler cuts no
        // model in width that keeps a state beside its caches).
        if let Some(gate) = &self.attn_gate {
            self.attn_gate = Some(gate.narrow_tp(1, head_offset, head_len, device)?);
        }

        // Row-parallel: output projection (split input dim = dim 0)
        self.attention_wo = self
            .attention_wo
            .narrow_tp(0, head_offset, head_len, device)?;

        // Split biases if present
        if let Some(ref bq) = self.attention_bq {
            self.attention_bq = Some(bq.narrow(0, head_offset, head_len)?.contiguous()?);
        }
        if let Some(ref bk) = self.attention_bk {
            self.attention_bk = Some(bk.narrow(0, kv_offset, kv_len)?.contiguous()?);
        }
        if let Some(ref bv) = self.attention_bv {
            self.attention_bv = Some(bv.narrow(0, kv_offset, kv_len)?.contiguous()?);
        }
        // Row-parallel: each rank's output is a partial sum, so the output
        // bias is added once, by rank 0 — as Megatron-LM adds a row-parallel
        // layer's bias after the reduction.
        if tp_rank != 0 {
            self.attention_bo = None;
        }
        // Column-parallel heads: each rank keeps its own heads' sinks.
        if let Some(s) = &self.attn_sinks {
            self.attn_sinks = Some(s.heads(tp_rank * heads_per_rank, heads_per_rank)?);
        }

        // Split FFN weights
        if let FfnVariant::Dense(ref mut mlp) = self.ffn {
            // Get intermediate dim from ffn_down weight shape.
            // ffn_down weight is [hidden, intermediate] (row-parallel target).
            // Dequantize dim 1 to find intermediate size.
            let inter_dim = match &mlp.ffn_down.inner {
                QMatMulInner::Standard(m) => match m {
                    candle_core::quantized::QMatMul::QTensor(qt) => {
                        qt.shape().dims().get(1).copied().unwrap_or(0)
                    }
                    candle_core::quantized::QMatMul::Tensor(t)
                    | candle_core::quantized::QMatMul::TensorF16(t) => {
                        t.dims().get(1).copied().unwrap_or(0)
                    }
                },
                QMatMulInner::FusedSlice { fused, .. } => match fused.as_ref() {
                    candle_core::quantized::QMatMul::QTensor(qt) => {
                        qt.shape().dims().get(1).copied().unwrap_or(0)
                    }
                    candle_core::quantized::QMatMul::Tensor(t)
                    | candle_core::quantized::QMatMul::TensorF16(t) => {
                        t.dims().get(1).copied().unwrap_or(0)
                    }
                },
            };
            if inter_dim == 0 {
                return Err(candle_core::Error::Msg(
                    "Cannot determine FFN intermediate dim for TP split".into(),
                ));
            }
            let inter_per_rank = inter_dim / tp_size;
            let inter_offset = tp_rank * inter_per_rank;

            // Column-parallel: gate, up (split output dim)
            if let Some(ref gate) = mlp.ffn_gate {
                mlp.ffn_gate = Some(gate.narrow_tp(1, inter_offset, inter_per_rank, device)?);
            }
            mlp.ffn_up = mlp
                .ffn_up
                .narrow_tp(1, inter_offset, inter_per_rank, device)?;

            // Row-parallel: down (split input dim)
            mlp.ffn_down = mlp
                .ffn_down
                .narrow_tp(0, inter_offset, inter_per_rank, device)?;
        }

        // Update head counts to reflect the split
        self.n_head = heads_per_rank;
        self.n_kv_head = kv_heads_per_rank;

        Ok(())
    }
}

/// How many sequence positions a KV cache reserves at a time.
///
/// **This is a growth quantum, not a limit.** candle's `Cache::append`
/// allocates a buffer of `max_seq_len` positions on the FIRST append and, when
/// that fills, grows by `grow_by` — and `Cache::new(dim, n)` sets *both* to
/// `n`. Since 2026-09-12 the first allocation is the request's RESERVATION
/// (its admitted prompt plus reply reserve, `SeqCache::with_capacity`) and
/// this quantum is only how a cache grows PAST it — see FUTURE_WORK #32 for
/// what growing a whole prompt a quantum at a time cost. Passing the model's whole context length therefore reserved the entire
/// context window from the very first token: measured on llama-3.2-3b Q4_K_M,
/// one 904-token request held **940 MB allocated for 207 MB of real tokens,
/// 22% utilisation**, and a twenty-token chat would have held the same 940 MB.
/// The conversation's real ceiling is enforced separately, by the
/// `total_seq > max_seq_len` guard in `forward_inner_impl`, so shrinking this
/// value does not shorten any conversation.
///
/// llama.cpp has the same defect for the same reason — it pre-allocates
/// `n_ctx` at startup — and its proposed fix is a paged KV cache with a block
/// table (ggml-org/llama.cpp#21961), which candle's `grow_by` lets us skip.
///
/// **Why 512 rather than something smaller.** Growth is a `Tensor::cat`, so it
/// copies. The copy is per layer and per K/V separately, not over the whole
/// cache, so the transient is ~2x ONE layer's single buffer (about 34 MB on
/// this model) rather than 2x the 940 MB total. Reaching 4096 positions costs
/// seven grows totalling ~3.3 GB of copying spread across the whole
/// conversation — around 110 ms against the minutes such a conversation spends
/// decoding. 512 keeps that negligible while cutting the reservation for a
/// typical chat by 8x.
pub(crate) const KV_CACHE_GROWTH_TOKENS: usize = 512;

thread_local! {
    /// The positions of the rows of the forward running on this thread, when
    /// they are not consecutive: a tree of guesses, whose rows sit at
    /// `base + depth` (`inference::draft_tree`). Set only by [`RowPositions`].
    static ROW_POSITIONS: std::cell::RefCell<Option<TreeRows>> =
        const { std::cell::RefCell::new(None) };
}

/// A tree's row positions, and what the forward has already made of them.
///
/// Each layer ropes its queries and its keys at the same positions, from a
/// table every layer on a device shares (`LayerPlacement::rope_for` hands out
/// clones of one tensor). Uploading the positions and gathering the table's
/// rows in every call was two host-to-card copies a layer — 48 a step of a
/// 24-layer drafter's tree, each a pageable copy that waits for the card to
/// drain — and four gathers a layer: a tree's forward cost the 0.5B drafter
/// 14.9 ms at 8 rows where the same rows as a chain cost 8.5, and a 7B head
/// 34.0 ms at 52 rows against 24.4 (`prefill_bench`, RTX 3070 Laptop,
/// 2026-10-22). llama.cpp builds its positions once per graph (`inp_pos`) and
/// every layer's rope reads it; so here, once per forward per device, and a
/// table's rows once per forward ([`tree_rope_rows`]). The upload is a
/// pageable copy, which a CUDA graph capture would replay from the host
/// address (gotcha #758): a captured tree level makes its index, visibility
/// and rope rows before the capture ([`stage_tree_forward`]). `SWARMLLM_TREE_ROPE=per-call`
/// uploads and gathers in every call, as before.
///
/// The keys each row reads go the same way: on a card a tree's attention
/// reads them as bits (`decode_attn::gqa_tree_attention_cuda`), uploaded once
/// per forward per device ([`tree_visibility_on`]).
struct TreeRows {
    positions: Vec<u32>,
    /// Which keys each row reads; `None` in a scope that sets positions only.
    visibility: Option<std::sync::Arc<crate::inference::draft_tree::RowVisibility>>,
    /// [`TreeScope::in_window`].
    in_window: Option<std::sync::Arc<crate::inference::draft_tree::RowsInWindow>>,
    /// The positions as an index, on each device a forward has asked for.
    index_on: Vec<(candle_core::DeviceLocation, Tensor)>,
    /// A table's rows at those positions: (cos's id, sin's id, cos rows, sin rows).
    gathered: Vec<(candle_core::TensorId, candle_core::TensorId, Tensor, Tensor)>,
    /// The visibility's words as `[rows, words_a_row]` u32, on each device a
    /// forward has asked for: the plain layers', and the windowed ones' (`true`).
    visibility_on: Vec<(candle_core::DeviceLocation, bool, Tensor)>,
    /// [`TreeScope::flow_walk`].
    flow_walk: Option<u32>,
}

impl TreeRows {
    fn new(scope: TreeScope) -> Self {
        Self {
            flow_walk: scope.flow_walk,
            positions: scope.positions,
            visibility: scope.visibility,
            in_window: scope.in_window,
            index_on: Vec::new(),
            gathered: Vec::new(),
            visibility_on: Vec::new(),
        }
    }

    /// Which keys each row reads: the plain layers', or those of the layers
    /// whose sliding window keeps keys out.
    fn seen(&self, windowed: bool) -> Option<&crate::inference::draft_tree::RowVisibility> {
        if windowed {
            self.in_window.as_ref().map(|w| &w.seen)
        } else {
            self.visibility.as_deref()
        }
    }
}

/// Where a flowing forward's walk stands, as the forward names it: its row in
/// the forward's tree and where that tree's first row sits in the cache
/// (`DraftTree::base`) — what the walk's advances make depends on both
/// ([`SsmState::bytes_a_flowing_forward_may_add`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WalkAt {
    pub(crate) row: usize,
    pub(crate) base: usize,
}

/// What a tree's forward sets on the thread that runs its layers, and what a
/// pool job is handed of it ([`RowPositions::carried`]): each row's position
/// and which keys it reads. What a thread has made of them on its devices is
/// never carried — the job makes its own.
#[derive(Clone, Debug)]
pub(crate) struct TreeScope {
    pub(crate) positions: Vec<u32>,
    pub(crate) visibility: Option<std::sync::Arc<crate::inference::draft_tree::RowVisibility>>,
    /// What the layers with a sliding window read instead, where it keeps any
    /// key out (`DraftTree::rows_in_window`, #753); `None` where every row
    /// still reads the whole context, or no layer has a window.
    pub(crate) in_window: Option<std::sync::Arc<crate::inference::draft_tree::RowsInWindow>>,
    /// On a forward of a tree that FLOWS (`pipeline::dsd_flow`), the tree row
    /// the walk stood on when it was sent: every row before it on its path is
    /// the reply's, and only rows following it may still be. A recurrent layer
    /// keeps its state after that row and the inputs of the rows after it
    /// (`qwen35::FlowRows`, `docs/plans/recurrent_flow.md`). `None` on every
    /// other forward.
    pub(crate) flow_walk: Option<u32>,
}

/// While alive, every RoPE on this thread rotates row `i` by `positions[i]`
/// rather than `index_pos + i` (`SplitModel::with_draft_tree`, the one place
/// that makes one). Set on the thread that runs the layers, as
/// `attn_kernel::ForceStandardAttnGuard` is.
pub(crate) struct RowPositions {
    before: Option<TreeRows>,
}

impl RowPositions {
    /// Positions alone — a test's scope; a forward sets [`Self::for_tree`].
    #[cfg(test)]
    pub(crate) fn new(positions: Vec<u32>) -> Self {
        Self::carried(Some(TreeScope {
            positions,
            visibility: None,
            in_window: None,
            flow_walk: None,
        }))
    }

    /// A tree's forward: each row at its position, reading the keys
    /// `visibility` says (`DraftTree::rows_for`). The tests' shorthand for
    /// [`Self::for_tree_walked`] with no walk; a forward builds its scope there.
    #[cfg(test)]
    pub(crate) fn for_tree(
        positions: Vec<u32>,
        visibility: crate::inference::draft_tree::RowVisibility,
    ) -> Self {
        Self::for_tree_walked(positions, visibility, None, None)
    }

    /// A tree's forward: each row at its position, reading the keys
    /// `visibility` says (`DraftTree::rows_for`) — the layers with a sliding
    /// window the keys `in_window` says, REQUIRED of every caller so that none
    /// forgets it — with the row the walk stood on where the tree FLOWS
    /// ([`TreeScope::flow_walk`], `SplitModel::with_draft_tree`'s `walk`).
    pub(crate) fn for_tree_walked(
        positions: Vec<u32>,
        visibility: crate::inference::draft_tree::RowVisibility,
        in_window: Option<crate::inference::draft_tree::RowsInWindow>,
        walk: Option<u32>,
    ) -> Self {
        Self::carried(Some(TreeScope {
            positions,
            visibility: Some(std::sync::Arc::new(visibility)),
            in_window: in_window.map(std::sync::Arc::new),
            flow_walk: walk,
        }))
    }

    /// Set this thread's positions to what another thread had
    /// ([`row_positions_now`]) — `None` included, which a forward a pool runs
    /// must set too: a pool thread waiting inside one forward's parallel work
    /// may run another forward meanwhile (rayon steals any job it holds), and
    /// that forward would otherwise read the first one's tree
    /// (`cpu_pools::in_phase_pool`, gotcha #919). What the other thread made of
    /// them is not carried — this thread makes its own — and the waiting
    /// forward's comes back with its positions when this is dropped.
    pub(crate) fn carried(scope: Option<TreeScope>) -> Self {
        Self {
            before: ROW_POSITIONS.with(|p| p.replace(scope.map(TreeRows::new))),
        }
    }
}

/// What [`RowPositions`] has set on this thread, if anything.
pub(crate) fn tree_scope_now() -> Option<TreeScope> {
    ROW_POSITIONS.with(|p| {
        p.borrow().as_ref().map(|t| TreeScope {
            positions: t.positions.clone(),
            visibility: t.visibility.clone(),
            in_window: t.in_window.clone(),
            flow_walk: t.flow_walk,
        })
    })
}

/// [`TreeScope::flow_walk`] of what [`RowPositions`] has set on this thread:
/// whether this forward's tree flows, without copying the scope.
pub(crate) fn flow_walk_now() -> Option<u32> {
    ROW_POSITIONS.with(|p| p.borrow().as_ref().and_then(|t| t.flow_walk))
}

/// Readies a flowing forward of `rows` rows at `index_pos` to be CAPTURED, its
/// tree's scope set on this thread ([`RowPositions::for_tree_walked`]): every
/// recurrent layer's state ([`SsmState::stage_flowing_level`]) — the row
/// tables uploaded, the walk's replay run and the scratch made BEFORE the
/// capture, where an upload is replayed from the host address (gotcha #758)
/// and memory made inside is a later step's remap (#295). False where any
/// layer would still make something inside it: the forward then runs the
/// ordinary way, and makes what it needs itself.
///
/// Prior art: vLLM and SGLang capture a speculative verify step only with
/// its inputs in buffers set up before the capture (positions, block tables,
/// the tree's mask), copied into the same addresses each step.
pub(crate) fn stage_flowing_states(
    states: &mut [Option<SsmState>],
    index_pos: usize,
    rows: usize,
    device: &Device,
) -> CandleResult<bool> {
    let Some(walk) = flow_walk_now() else {
        return Ok(false);
    };
    let Some(seen) = tree_scope_now().and_then(|scope| scope.visibility) else {
        return Ok(false);
    };
    let Ok((before, parents)) = seen.parents_across_forwards() else {
        return Ok(false);
    };
    if parents.len() != rows || seen.base + before != index_pos {
        tracing::debug!(
            rows,
            parents = parents.len(),
            base = seen.base,
            before,
            index_pos,
            "DIAG: a flowing level runs uncaptured: its tree is not the forward's"
        );
        return Ok(false);
    }
    // One scratch pair for every layer (`FlowRows::stage_level`): the one a
    // layer already writes, else made by the first that needs one.
    let mut scratch = states
        .iter()
        .flatten()
        .find_map(|state| state.flow_scratch().cloned());
    for state in states.iter_mut().flatten() {
        if !state.stage_flowing_level(
            seen.base,
            index_pos,
            walk as usize,
            before,
            &parents,
            rows,
            device,
            &mut scratch,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The positions [`RowPositions`] has set on this thread, if any.
#[cfg(test)]
pub(crate) fn row_positions_now() -> Option<Vec<u32>> {
    tree_scope_now().map(|s| s.positions)
}

/// Make, before a CUDA graph's capture, what a tree's forward would make
/// inside it: the rows' visibility on `device` and each of `tables`' rows at
/// the tree's positions (every layer's `(cos, sin)`; one table, shared, on a
/// model held on one device). False outside a tree, or when a tree's rows are
/// uploaded per call (`SWARMLLM_TREE_ROPE=per-call`) — then nothing may be
/// captured.
pub(crate) fn stage_tree_forward(
    device: &Device,
    tables: &[(&Tensor, &Tensor)],
) -> CandleResult<bool> {
    let shape = ROW_POSITIONS.with(|p| {
        p.borrow()
            .as_ref()
            .and_then(|t| t.visibility.as_ref().map(|v| (t.positions.len(), v.kv_len)))
    });
    let Some((rows, kv_len)) = shape else {
        return Ok(false);
    };
    if tree_rope_per_call() || tree_visibility_on(device, rows, kv_len, false)?.is_none() {
        return Ok(false);
    }
    // What the layers with a sliding window read, where it keeps keys out.
    let kept = ROW_POSITIONS.with(|p| {
        p.borrow()
            .as_ref()
            .and_then(|t| t.in_window.as_ref().map(|w| w.seen.kv_len))
    });
    if let Some(kept) = kept {
        tree_visibility_on(device, rows, kept, true)?;
    }
    for (cos, sin) in tables {
        tree_rope_rows(rows, cos, sin)?;
    }
    Ok(true)
}

/// [`stage_tree_forward`]'s part for a model with recurrent layers and a tree that does not flow:
/// what each of them reads of the tree's shape ([`qwen35::stage_a_check`]).
pub(crate) fn stage_a_tree_check(rows: usize, device: &Device) -> CandleResult<()> {
    qwen35::stage_a_check(rows, device)
}

/// Is this thread inside a tree's forward that carries its visibility? Every
/// attention call there is one of the tree's.
fn tree_visibility_in_scope() -> bool {
    ROW_POSITIONS.with(|p| p.borrow().as_ref().is_some_and(|t| t.visibility.is_some()))
}

/// Does a tree's scope describe an attention call of `q_len` rows over
/// `kv_len` keys — one its visibility answers, with or without a mask? Read
/// only by the flash build's routing (`run_attention`).
#[cfg(feature = "flash-attn")]
fn tree_rows_in_scope(q_len: usize, kv_len: usize, windowed: bool) -> bool {
    ROW_POSITIONS.with(|p| {
        p.borrow()
            .as_ref()
            .and_then(|t| t.seen(windowed))
            .is_some_and(|v| v.rows() == q_len && v.kv_len == kv_len)
    })
}

/// Rows of a flowing or growing tree that earlier forwards wrote after its
/// base, when this thread's forward is one of a tree's ([`RowPositions`]); 0
/// otherwise. A cache that slides keeps them beside its window
/// ([`LayerKv::keep_behind_a_tree`]).
fn tree_rows_before() -> usize {
    ROW_POSITIONS.with(|p| {
        p.borrow()
            .as_ref()
            .and_then(|t| t.visibility.as_ref())
            .map_or(0, |v| v.kv_len.saturating_sub(v.base + v.rows()))
    })
}

/// Where a windowed layer's keys start for a tree's forward of `rows` rows
/// reaching `kv_len` positions: outside a tree's scope `None`; inside, the cut
/// `DraftTree::rows_in_window` made, or `Some(None)` while no row's window
/// keeps a key out. A forward the scope does not describe is refused: read by
/// where its rows LIE, a window would be short by the tree's width.
fn tree_window_start(rows: usize, kv_len: usize) -> CandleResult<Option<Option<usize>>> {
    ROW_POSITIONS.with(|p| {
        let p = p.borrow();
        let Some(tree) = p.as_ref() else {
            return Ok(None);
        };
        let Some(seen) = tree.visibility.as_ref() else {
            return Ok(None);
        };
        if seen.rows() != rows || seen.kv_len != kv_len {
            candle_core::bail!(
                "a windowed layer's forward of {rows} rows reaching {kv_len} positions inside a \
                 tree's of {} rows reaching {}",
                seen.rows(),
                seen.kv_len
            );
        }
        Ok(Some(tree.in_window.as_ref().map(|w| w.start)))
    })
}

/// A tree's visibility on `device` for an attention call of `q_len` query
/// rows over `kv_len` keys, and the tree's base — uploaded once per forward
/// and device ([`TreeRows`]); `None` outside a tree, or for a call the tree
/// does not describe (the caller then reads the mask). `windowed`: the call is
/// one of a layer whose sliding window keeps keys out, over the keys its
/// window left ([`TreeScope::in_window`]).
fn tree_visibility_on(
    device: &Device,
    q_len: usize,
    kv_len: usize,
    windowed: bool,
) -> CandleResult<Option<(Tensor, usize)>> {
    ROW_POSITIONS.with(|p| {
        let mut p = p.borrow_mut();
        let Some(tree) = p.as_mut() else {
            return Ok(None);
        };
        let Some(seen) = tree.seen(windowed) else {
            return Ok(None);
        };
        if seen.rows() != q_len || seen.kv_len != kv_len {
            return Ok(None);
        }
        let at = device.location();
        if let Some((_, _, words)) = tree
            .visibility_on
            .iter()
            .find(|(on, of, _)| *on == at && *of == windowed)
        {
            return Ok(Some((words.clone(), seen.base)));
        }
        let words = Tensor::from_slice(&seen.words, (q_len, seen.words_a_row), device)?;
        let base = seen.base;
        tree.visibility_on.push((at, windowed, words.clone()));
        Ok(Some((words, base)))
    })
}

impl Drop for RowPositions {
    fn drop(&mut self) {
        let before = self.before.take();
        ROW_POSITIONS.with(|p| *p.borrow_mut() = before);
    }
}

/// Does every RoPE call of a tree upload its positions and gather its rows
/// itself? `SWARMLLM_TREE_ROPE=per-call`, for an A/B inside one binary.
fn tree_rope_per_call() -> bool {
    static PER_CALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PER_CALL.get_or_init(|| std::env::var("SWARMLLM_TREE_ROPE").as_deref() == Ok("per-call"))
}

/// The rows of the RoPE tables `cos` and `sin` for a forward of `seq_len`
/// rows while [`RowPositions`] is set — each row's own position, made once per
/// forward ([`TreeRows`]); `None` outside a tree, where the caller reads the
/// tables' consecutive rows from `index_pos`. A forward of any other length
/// inside the scope is refused — rotating it by a tree's positions would be
/// wrong with nothing failing.
fn tree_rope_rows(
    seq_len: usize,
    cos: &Tensor,
    sin: &Tensor,
) -> CandleResult<Option<(Tensor, Tensor)>> {
    ROW_POSITIONS.with(|p| {
        let mut p = p.borrow_mut();
        let Some(tree) = p.as_mut() else {
            return Ok(None);
        };
        if tree.positions.len() != seq_len {
            candle_core::bail!(
                "a forward of {seq_len} rows inside a tree of {} positions",
                tree.positions.len()
            );
        }
        if tree_rope_per_call() {
            let index = Tensor::new(tree.positions.as_slice(), cos.device())?;
            return Ok(Some((
                cos.index_select(&index, 0)?,
                sin.index_select(&index, 0)?,
            )));
        }
        if let Some((_, _, c, s)) = tree
            .gathered
            .iter()
            .find(|(c, s, _, _)| *c == cos.id() && *s == sin.id())
        {
            return Ok(Some((c.clone(), s.clone())));
        }
        let at = cos.device().location();
        let index = match tree.index_on.iter().find(|(on, _)| *on == at) {
            Some((_, index)) => index.clone(),
            None => {
                let index = Tensor::new(tree.positions.as_slice(), cos.device())?;
                tree.index_on.push((at, index.clone()));
                index
            }
        };
        let rows = (cos.index_select(&index, 0)?, sin.index_select(&index, 0)?);
        tree.gathered
            .push((cos.id(), sin.id(), rows.0.clone(), rows.1.clone()));
        Ok(Some(rows))
    })
}

/// RoPE over a tensor of heads, `[b, n_head, seq, head_dim]`, with the
/// rotary tables already narrowed to this call's positions.
///
/// **The single implementation of partial RoPE.** A model whose rotary width
/// is narrower than its head dimension — Phi-4-mini (head_dim 128, rope_dim
/// 96), GLM-4, Qwen 3.5 — rotates the leading `rope_dim` of each head and
/// passes the rest through untouched.
///
/// The result is contiguous, and that is the whole reason this is one
/// function. Two copies of the partial branch existed and both left the
/// pass-through half as a `narrow` view over the input. `Tensor::cat` answers
/// with a TRANSPOSED VIEW when any argument is non-contiguous rather than a
/// fresh buffer, and the KV cache writes K with `slice_set`, which refuses a
/// non-contiguous source — so every request on such a model died at its first
/// layer with `slice-set only supports contiguous tensors`. Making the
/// pass-through contiguous first is what keeps that cheap: `cat` then writes
/// both halves straight into one new buffer instead of copying the whole head
/// twice.
///
/// On a card the partial branch is ONE launch (`inference::partial_rope`,
/// bit-identical to [`partial_rope_composed`]) — the composition is five per
/// tensor, and a card's decode step is bound by its launch count.
pub(crate) fn rope_over_heads(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rope_dim: usize,
    use_rope_contiguous: bool,
) -> CandleResult<Tensor> {
    if rope_dim >= x.dim(3)? {
        return rotate_whole(&x.contiguous()?, cos, sin, use_rope_contiguous);
    }
    #[cfg(feature = "candle-cuda")]
    if let Some(roped) =
        crate::inference::partial_rope::on_the_card(x, cos, sin, rope_dim, use_rope_contiguous)?
    {
        return Ok(roped);
    }
    partial_rope_composed(x, cos, sin, rope_dim, use_rope_contiguous)
}

/// candle's rope over every channel of a contiguous `t`: halves (NEOX) or
/// interleaved pairs (NORM).
fn rotate_whole(
    t: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    use_rope_contiguous: bool,
) -> CandleResult<Tensor> {
    if use_rope_contiguous {
        candle_nn::rotary_emb::rope(t, cos, sin)
    } else {
        candle_nn::rotary_emb::rope_i(t, cos, sin)
    }
}

/// Partial RoPE composed from candle ops — on every device but a card, and the
/// reference the card's one-launch kernel is held to bit for bit.
pub(crate) fn partial_rope_composed(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rope_dim: usize,
    use_rope_contiguous: bool,
) -> CandleResult<Tensor> {
    let head_dim = x.dim(3)?;
    let x_rot = rotate_whole(
        &x.narrow(3, 0, rope_dim)?.contiguous()?,
        cos,
        sin,
        use_rope_contiguous,
    )?;
    let x_pass = x.narrow(3, rope_dim, head_dim - rope_dim)?.contiguous()?;
    Tensor::cat(&[&x_rot, &x_pass], 3)?.contiguous()
}

/// The quantum a cache built for this context window actually grows by —
/// [`KV_CACHE_GROWTH_TOKENS`], or the whole window when that is smaller. The
/// head-room guard rounds its claims by this, so it charges what
/// [`new_kv_cache`] will allocate rather than a constant the cache never used.
pub(crate) fn kv_growth_quantum(max_seq_len: usize) -> usize {
    KV_CACHE_GROWTH_TOKENS.min(max_seq_len.max(1))
}

/// Build the KV cache for one layer, reserving space incrementally.
///
/// **Every KV cache must be created here.** Calling `KvCache::new` with a
/// model's `max_seq_len` directly is the bug this exists to prevent, and it
/// looks completely reasonable at the call site — the parameter is even named
/// `max_seq_len`, so passing it reads as correct.
///
/// `reserve_positions` is what the first allocation covers — the admitted
/// prompt plus its reply reserve, from `KvCacheStore::reserved_positions` —
/// clamped to the context window; 0 means one quantum, the ordinary start.
/// A prompt of known length is held in ONE allocation per layer instead of
/// being grown into a quantum at a time (FUTURE_WORK #32; see `split::kv_cache::SeqCache`).
///
/// `storage` is how the layer keeps it — [`kv_storage`]'s answer for the device
/// the layer runs on.
///
/// `sliding_window` is the layer's window, when it has one: its cache keeps the
/// window and one growth quantum past it rather than the whole prompt
/// (`LayerKv::slide_beyond`, FUTURE_WORK #281) — llama.cpp's `n_swa + n_ubatch`.
pub(crate) fn new_kv_cache(
    max_seq_len: usize,
    storage: KvStorage,
    reserve_positions: usize,
    sliding_window: Option<usize>,
) -> LayerKv {
    let context = max_seq_len.max(1);
    let growth = kv_growth_quantum(context);
    let initial = reserve_positions.clamp(growth, context);
    let mut cache = LayerKv::with_storage(2, initial, growth, storage);
    cache.slide_beyond(sliding_window);
    cache
}

/// Is `device`'s stream being captured into a CUDA graph right now — for code
/// outside this module that must not copy between devices inside one (a held
/// cache following its layer, `LayerKv::conform_to`). False off a card.
pub(crate) fn device_is_capturing(device: &Device) -> bool {
    qwen35::capturing(device)
}

/// Append a step's K and V to a layer's cache — creating it on the first step,
/// starting it over at position 0 — and return the whole history as the cache
/// holds it, in its stored dtype (f16 for [`KvStorage::F16`]).
///
/// **The one way a forward writes its KV.** `forward_attn`, the batched path,
/// MLA and Qwen 3.5's attention layers each carried their own copy of these
/// lines, and each had to remember to correct a cache that arrived from
/// prefix-cache hydration — which builds it from a snapshot and cannot know
/// how this layer stores its cache (the snapshot carries `n_kv_head` but not
/// `n_head`, nor the device's choice). [`LayerKv::conform_to`] does that here,
/// once, for all of them — moving a held history to the device of the rows
/// being written, where the layer's placement changed under its conversation —
/// and [`LayerKv::slide_beyond`] tells it the layer's sliding window, which a
/// snapshot cannot carry either.
///
/// The history comes back from [`LayerKv::held_from`] on: the whole of it,
/// unless a windowed layer's cache has slid (FUTURE_WORK #281).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_to_cache(
    slot: &mut Option<LayerKv>,
    k: &Tensor,
    v: &Tensor,
    index_pos: usize,
    storage: KvStorage,
    max_seq_len: usize,
    reserve_positions: usize,
    sliding_window: Option<usize>,
) -> CandleResult<(Tensor, Tensor)> {
    appending_to(
        slot,
        index_pos,
        storage,
        (max_seq_len, reserve_positions, sliding_window),
        k.device(),
        |cache| cache.append(k, v),
    )
}

/// [`append_to_cache`] for K and V a card writes straight into its half cache
/// in one launch (`heads_first::write_into_the_cache`, #366 (5)) — the same
/// slot handling, the positions made in the buffer rather than copied in —
/// and, with `queries`, Q made in that launch, answered beside the history.
#[cfg(feature = "candle-cuda")]
pub(crate) fn write_into_cache(
    slot: &mut Option<LayerKv>,
    kv: &crate::inference::heads_first::KeysAndValues<'_>,
    queries: Option<&crate::inference::heads_first::Queries<'_>>,
    index_pos: usize,
    storage: KvStorage,
    (max_seq_len, reserve_positions, sliding_window): (usize, usize, Option<usize>),
) -> CandleResult<((Tensor, Tensor), Option<Tensor>)> {
    let (k_dims, v_dims) = kv.as_the_cache_keeps_them()?;
    let mut q_made = None;
    let history = appending_to(
        slot,
        index_pos,
        storage,
        (max_seq_len, reserve_positions, sliding_window),
        kv.k.device(),
        |cache| {
            cache.append_written_by((&k_dims, &v_dims), kv.k.device(), |k, v| {
                q_made = crate::inference::heads_first::write_into_the_cache(kv, queries, k, v)?;
                Ok(())
            })
        },
    )?;
    Ok((history, q_made))
}

/// The ONE handling of a layer's cache slot before an append — a new cache
/// for an empty slot (kept only once the append succeeded), or the held one
/// started over at position 0, moved to `device` and told the layer's window
/// — then `append` on it.
fn appending_to<T>(
    slot: &mut Option<LayerKv>,
    index_pos: usize,
    storage: KvStorage,
    (max_seq_len, reserve_positions, sliding_window): (usize, usize, Option<usize>),
    device: &Device,
    append: impl FnOnce(&mut LayerKv) -> CandleResult<T>,
) -> CandleResult<T> {
    match slot {
        None => {
            let mut cache = new_kv_cache(max_seq_len, storage, reserve_positions, sliding_window);
            let out = append(&mut cache)?;
            *slot = Some(cache);
            Ok(out)
        }
        Some(cache) => {
            if index_pos == 0 {
                cache.reset();
            }
            // The rows' device is where the layer computes NOW: a held cache
            // written under an earlier placement follows it there.
            cache.conform_to(storage, device)?;
            cache.slide_beyond(sliding_window);
            cache.keep_behind_a_tree(tree_rows_before());
            append(cache)
        }
    }
}

/// What a layer that keeps no cache attends ([`LayerWeights::kv_source`]): the
/// whole history its source layer's cache holds, as [`append_to_cache`] answers
/// it — the positions this forward added included, since the source runs
/// earlier in the same forward and so must reach exactly `index_pos + seq_len`.
/// Anything else — no cache, one behind (a source a draft skipped) or ahead (a
/// slot that is not the source's) — is refused, never attended: queries over
/// the wrong keys answer plausibly and wrongly.
pub(crate) fn shared_history(
    slot: &Option<LayerKv>,
    index_pos: usize,
    seq_len: usize,
) -> CandleResult<(Tensor, Tensor)> {
    let Some(cache) = slot.as_ref() else {
        candle_core::bail!("a layer reading another layer's cache found it empty");
    };
    let reach = cache.current_seq_len();
    if reach != index_pos + seq_len {
        candle_core::bail!(
            "a layer reading another layer's cache found it at {reach} positions, not the {} \
             this forward reaches",
            index_pos + seq_len
        );
    }
    match (cache.k()?, cache.v()?) {
        (Some(k), Some(v)) => Ok((k, v)),
        _ => candle_core::bail!("a layer reading another layer's cache found no keys in it"),
    }
}

/// A layer's history, cut to its window, where its queries are. A card /
/// processor split can leave a shared layer and its source ([`shared_history`])
/// on different devices — a processor-held layer of the card-first tail
/// reading a cache on the card (a model whose layers share caches never gets
/// a middle processor run: `hybrid::card_may_guess`): that history crosses each
/// forward — as llama.cpp's scheduler copies an input held by another backend
/// — and arrives as the source stores it: the processor's kernels read the half
/// cache in place as they read an f32 one (#174, [`kv_storage`]).
/// A view is copied out first (`to_device` on a view moves its whole buffer);
/// the source's f16 mirror stays on the source's device. History already
/// beside its queries — every layer's own — is handed back as it is.
#[allow(clippy::type_complexity)]
fn history_beside_queries(
    (k, v, mirror): (Tensor, Tensor, Option<(Tensor, Tensor)>),
    queries: &Device,
) -> CandleResult<(Tensor, Tensor, Option<(Tensor, Tensor)>)> {
    if k.device().same_device(queries) {
        return Ok((k, v, mirror));
    }
    // No card kernel reads 8-bit rows (#606): they cross as the half values
    // they hold.
    let moved = |t: &Tensor| -> CandleResult<Tensor> {
        if t.dtype() == DType::U8 && !queries.is_cpu() {
            return crate::inference::split::kv_write::values_of(t, DType::F16)?.to_device(queries);
        }
        t.force_contiguous()?.to_device(queries)
    };
    Ok((moved(&k)?, moved(&v)?, None))
}

/// Does a processor cache keep the half cache (#174, [`kv_storage`])? Both
/// processor kernels must read it in place — with either forced to the matmul
/// path (`SWARMLLM_DECODE_ATTN=standard`, `SWARMLLM_PREFILL_ATTN=standard`)
/// every call would widen the whole history — and
/// `SWARMLLM_KV_F16_PROCESSOR=0` keeps f32, for A/B inside one binary.
pub(crate) fn kv_half_on_processor_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::inference::decode_attn::decode_kernel_enabled()
        && crate::inference::prefill_attn::prefill_kernel_enabled()
        && *ENABLED.get_or_init(|| {
            widens_half_in_hardware()
                && !matches!(
                    std::env::var("SWARMLLM_KV_F16_PROCESSOR").as_deref(),
                    Ok("0") | Ok("off") | Ok("false")
                )
        })
}

/// Does a processor cache keep 8-bit rows (#606, [`kv_storage`])? Where the
/// half cache would be kept — both processor kernels on, a processor that
/// widens the rows' f16 scales in hardware — and by default in a build whose
/// kernels read the rows with AVX2, or on 64-bit ARM ([`Q8_CACHE_BY_DEFAULT`]).
/// `SWARMLLM_KV_Q8_PROCESSOR=0` keeps halves, `=1` keeps 8-bit rows on any
/// processor that would keep halves. A test never reads either: it asks on
/// its own thread (`cache_kept_8bit`, test builds only), so a suite run with
/// the variable set prices every fixture as before.
pub(crate) fn kv_q8_on_processor_enabled() -> bool {
    #[cfg(test)]
    {
        kv_half_on_processor_enabled() && KEPT_8BIT.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        kv_half_on_processor_enabled()
            && *ENABLED.get_or_init(
                || match std::env::var("SWARMLLM_KV_Q8_PROCESSOR").as_deref() {
                    Ok("1") | Ok("on") | Ok("true") => true,
                    Ok("0") | Ok("off") | Ok("false") => false,
                    _ => Q8_CACHE_BY_DEFAULT,
                },
            )
    }
}

/// Whether a processor keeps 8-bit rows unless told otherwise
/// ([`kv_q8_on_processor_enabled`]): an x86-64 build whose kernels read them
/// with AVX2, FMA and F16C — every x86 release but `-baseline` — and every
/// 64-bit ARM build. On x86, in Llama 3.2 3B on a Ryzen 7 5800H, decode at
/// ~12,000 positions took 17% less time and the cache half the bytes, the
/// prompt read level; replies 5,000 to 8,800 tokens deep matched llama.cpp's
/// first choice at 272 of 276 tokens (the half cache's: 303 of 304), the
/// other four its second within 0.31 logits, inside the scorer's bar for a
/// correct path (97% and 0.35), and found a code hidden anywhere in the
/// prompt every time, as the half cache did (Llama 3.2 3B and Qwen2.5 Coder
/// 7B, 2026-12-15). On ARM the scores are dotted in integers (`attn_rows`'
/// `qk_rows_q8i`, the default there), four exact lanes a block as llama.cpp's
/// NEON q8_0 dot: against halves, decode at 2-16K positions took 0.91-0.99x
/// the time on two Apple M1s and 0.93-0.94x on a Neoverse, a 512-row prompt
/// chunk at 8K 0.89-0.91x and 1.03x; replies in integers matched values'
/// rank for rank but one token (the same kernels' bits on x86, 2026-12-15).
/// Values arithmetic on ARM had been 1.22-1.25x slower on the M1.
/// `docs/invariants/inference.md` § "The processor's KV cache as 8-bit rows".
#[cfg(not(test))]
const Q8_CACHE_BY_DEFAULT: bool = cfg!(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c"
    ),
    target_arch = "aarch64"
));

#[cfg(test)]
thread_local! {
    static KEPT_8BIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Until it drops, this thread's [`kv_storage`] keeps a processor cache as
/// 8-bit rows where the switch would ([`kv_q8_on_processor_enabled`]) — a
/// test's `SWARMLLM_KV_Q8_PROCESSOR=1`, on its own thread only (as
/// [`cache_kept_as_without_flash`]).
#[cfg(test)]
pub(crate) fn cache_kept_8bit() -> Kept8Bit {
    Kept8Bit(KEPT_8BIT.with(|k| k.replace(true)))
}

/// Puts this thread's choice back as it was ([`cache_kept_8bit`]).
#[cfg(test)]
pub(crate) struct Kept8Bit(bool);

#[cfg(test)]
impl Drop for Kept8Bit {
    fn drop(&mut self) {
        let was = self.0;
        KEPT_8BIT.with(|k| k.set(was));
    }
}

/// Does this processor widen f16 to f32 in hardware — F16C on x86-64, FP16 on
/// 64-bit ARM, the instructions the `half` crate's slice conversion uses
/// (`attn_rows::chunk_partials_half`)? Without them it widens element by
/// element in software, and a half cache would cost more to read than the
/// bytes it saves: an x86 processor from before 2013 (the `-baseline` build's
/// audience) keeps f32.
fn widens_half_in_hardware() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("fp16")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Bytes one cached element costs a processor cache in this process: 2 with
/// the half cache (#174), 4 under `SWARMLLM_KV_F16_PROCESSOR=0` — what a test
/// pricing one states instead of a literal.
#[cfg(test)]
pub(crate) fn processor_kv_element_bytes() -> u64 {
    kv_storage(false, KvAttention::Standard, 1, 1, 128).bytes_of(1)
}

/// Is the half KV cache on for this binary and process — a card build with
/// the flash kernel, and not turned off by `SWARMLLM_KV_F16=0`?
///
/// What a peer is told (`features::KV_HALF_ON_CARD`, advertised from the health
/// monitor), so a coordinator prices this node's cache as the node will hold it.
///
/// The decode kernel's own switch counts too (`SWARMLLM_DECODE_ATTN=standard`):
/// without the kernel no model keeps the half cache here ([`kv_storage`]), and a
/// node must not tell its peers it does.
pub(crate) fn kv_half_on_card_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(feature = "flash-attn")
        && crate::inference::decode_attn::decode_kernel_enabled()
        && *ENABLED.get_or_init(|| {
            !matches!(
                std::env::var("SWARMLLM_KV_F16").as_deref(),
                Ok("0") | Ok("off") | Ok("false")
            )
        })
}

/// Which attention a layer's KV cache serves — the one fact about a MODEL the
/// storage rule needs beyond its head counts, and a required argument of it
/// ([`kv_storage`], [`kv_storage_as_advertised`]) so no estimate can forget it.
/// Admission and a coordinator's bound on a peer each priced DeepSeek-2's cache
/// as the half cache while the loader and the layer kept it f32 — the rule was
/// asked without the architecture (review of #194, 2026-10-09).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvAttention {
    /// Multi-head or grouped-query attention: K and V of one width.
    Standard,
    /// DeepSeek-2's multi-head latent attention: K and V of different widths,
    /// read by the matmul path, so its cache is always f32.
    Mla,
}

impl KvAttention {
    /// The attention `arch`'s layers run.
    pub(crate) fn of(arch: &crate::inference::model_arch::ModelArch) -> Self {
        if matches!(arch, crate::inference::model_arch::ModelArch::DeepSeek2) {
            Self::Mla
        } else {
            Self::Standard
        }
    }
}

/// How a layer with these head counts keeps its KV cache on a card
/// (`on_card`) or on the processor — **the single answer**, asked by the cache
/// as it is built ([`append_to_cache`]) and by every estimate of what it will
/// cost: the loader's KV budget (`split::loader`), the card/processor split
/// planner (`process_pool`), admission (`auto_manage::vram`) and the bound a
/// coordinator holds a peer to (`scheduler`). A second copy of the rule is a
/// budget that disagrees with the cache it budgets for (FUTURE_WORK #194).
///
/// - **Processor: the half cache too** (#174, 2026-12-03), where its kernels
///   read it in place (`decode_attn`, `prefill_attn` widen a chunk at a time,
///   `attn_rows::chunk_partials_half`): attention over an f32 cache was 19-25%
///   of a decode step at 4-8K positions, read at the box's bandwidth, and a
///   conversation held twice llama.cpp's memory, whose processor cache is f16
///   by default. f32 under `SWARMLLM_KV_F16_PROCESSOR=0`, with either kernel
///   switched off, or on a processor that cannot widen f16 in hardware
///   ([`kv_half_on_processor_enabled`]); MLA keeps f32. **8-bit rows** where
///   `SWARMLLM_KV_Q8_PROCESSOR=1` and the head width is whole blocks of 32
///   ([`kv_q8_on_processor_enabled`], #606) — read in place by the same
///   kernels, widened through `kv_write::values_of` by anything else.
/// - **Card, the half cache: f16 only** — where the flash kernel is built in
///   and the card's decode kernel covers the geometry
///   (`decode_attn::card_kernel_covers`), which together are every attention
///   a card runs by default: one position goes to the decode kernel, several
///   to flash, and both read f16 in place. A third of the memory of the f32
///   cache plus its mirror, and what llama.cpp stores by default.
/// - **Card, otherwise: f32, plus the f16 flash mirror for a grouped-query
///   model** — the layout before the half cache, kept where a decode step
///   would fall to the matmul path (which reads f32) and for the A/B
///   (`SWARMLLM_KV_F16=0`, inside one binary).
///
/// - **MLA (DeepSeek-2): f32**, everywhere — its K and V differ in width and
///   the decode kernel never takes it ([`KvAttention::Mla`]).
pub(crate) fn kv_storage(
    on_card: bool,
    attention: KvAttention,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> KvStorage {
    if attention == KvAttention::Mla {
        return KvStorage::F32;
    }
    if !on_card {
        return if kv_q8_on_processor_enabled() && rows_8bit_fit(head_dim) {
            KvStorage::Q8
        } else if kv_half_on_processor_enabled() {
            KvStorage::F16
        } else {
            KvStorage::F32
        };
    }
    if !flash_layout_built() {
        return KvStorage::F32;
    }
    if kv_half_on_card_enabled()
        && crate::inference::decode_attn::card_kernel_covers(n_head, n_kv_head, head_dim)
    {
        return KvStorage::F16;
    }
    if f32_cache_wants_mirror(n_head, n_kv_head) {
        KvStorage::F32Mirrored
    } else {
        KvStorage::F32
    }
}

/// Whether a card's cache is kept for the flash kernel here ([`kv_storage`]):
/// the build's `flash-attn` feature — but on a test's thread holding
/// `cache_kept_as_without_flash`, never.
fn flash_layout_built() -> bool {
    #[cfg(test)]
    if PRICED_WITHOUT_FLASH.with(std::cell::Cell::get) {
        return false;
    }
    cfg!(feature = "flash-attn")
}

#[cfg(test)]
thread_local! {
    static PRICED_WITHOUT_FLASH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Until it drops, this thread's [`kv_storage`] keeps a card's cache as a
/// build WITHOUT the flash kernel does — f32, no mirror — for a test whose
/// figures were sized on the default build (FUTURE_WORK #500): a card build's
/// `cuda` feature brings `flash-attn`, which prices the card's cache as the
/// half cache, and a fixture's card then held what it was sized not to. Only
/// its own thread: the half cache's own tests and every card load run beside
/// it unchanged. Prior art: tokio's `time::pause` (tokio 1.54
/// `src/time/clock.rs`), a test input scoped to the test's own
/// `current_thread` runtime, never the process.
#[cfg(test)]
pub(crate) fn cache_kept_as_without_flash() -> WithoutFlashLayout {
    WithoutFlashLayout(PRICED_WITHOUT_FLASH.with(|p| p.replace(true)))
}

/// Puts this thread's layout back as it was ([`cache_kept_as_without_flash`]).
#[cfg(test)]
pub(crate) struct WithoutFlashLayout(bool);

#[cfg(test)]
impl Drop for WithoutFlashLayout {
    fn drop(&mut self) {
        let was = self.0;
        PRICED_WITHOUT_FLASH.with(|p| p.set(was));
    }
}

/// Whether a head `head_dim` wide can be kept as 8-bit rows (#606): whole
/// blocks of `attn_rows::Q8_BLOCK`. The one answer for this node's cache
/// ([`kv_storage`]) and a peer's price ([`kv_storage_as_advertised`]), so a
/// coordinator never charges 8-bit rows a peer keeps as halves.
fn rows_8bit_fit(head_dim: usize) -> bool {
    head_dim.is_multiple_of(crate::inference::attn_rows::Q8_BLOCK)
}

/// [`kv_storage`] for ANOTHER node, from what it advertises: whether its
/// models run on its card (`NodeCapability::models_run_on_card`) and whether
/// it keeps the half cache there (`features::KV_HALF_ON_CARD`, or
/// `features::KV_HALF_ON_PROCESSOR` off a card, #174), or 8-bit rows on its
/// processor (`features::KV_Q8_ON_PROCESSOR`, #606). What a
/// coordinator charges a peer for a prompt's cache (`scheduler`), so a peer is
/// planned the conversation its own budget will admit — the half cache's
/// third where it keeps one, the f32 cache and its mirror where it does not
/// (every build before the half cache).
pub(crate) fn kv_storage_as_advertised(
    on_card: bool,
    keeps_half: bool,
    keeps_8bit: bool,
    attention: KvAttention,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> KvStorage {
    if attention == KvAttention::Mla {
        return KvStorage::F32;
    }
    if !on_card {
        return if keeps_half && keeps_8bit && rows_8bit_fit(head_dim) {
            KvStorage::Q8
        } else if keeps_half {
            KvStorage::F16
        } else {
            KvStorage::F32
        };
    }
    if keeps_half
        && crate::inference::decode_attn::card_kernel_geometry(n_head, n_kv_head, head_dim)
    {
        return KvStorage::F16;
    }
    if f32_cache_wants_mirror(n_head, n_kv_head) {
        KvStorage::F32Mirrored
    } else {
        KvStorage::F32
    }
}

/// Where the half cache does not apply ([`kv_storage`]): whether an f32 cache
/// on a card should maintain the f16 BSHD mirror for the flash kernel.
///
/// **GQA only — but no longer for the reason it was written.** The original
/// rationale was that GQA is where DECODE uses the flash kernel, and MHA decode
/// takes `standard_attention`, so a mirror there would be built every token and
/// never read (measured on phi-3.5 MHA at 2064 KV: 39.0-39.8 -> 40.2-43.1
/// ms/token, 3-8%, plus 50% more KV memory for nothing).
///
/// On 2026-08-23 GQA decode moved to `standard_attention` too, which retired
/// that rationale entirely — the mirror now has NO decode consumer on either
/// geometry. The predicate is unchanged because it turned out to still be
/// right, for a different reason, and it was re-measured rather than assumed:
/// the remaining reader is the WARM-PREFIX flash path — prompt chunks after the
/// first, which `flash_handles_offset_causal` sends to flash. Without a mirror
/// each chunk re-converts the whole history to f16, which is O(history) per
/// chunk and therefore O(n^2) over a prompt.
///
/// Re-measured on an RTX 3070, llama-3.2-3b, one 128-token chunk on a warm
/// prefix, `SWARMLLM_KV_MIRROR` A/B inside one binary:
///
/// ```text
///   prefix    mirror on    mirror off
///     ~960      77-78 ms      80-82 ms     ~4%
///     ~2048      82.6 ms       90.1 ms      9%
///     ~4096      87.1 ms      104.6 ms     20%
/// ```
///
/// The gap WIDENS with context, which is the signature of the quadratic it
/// removes, and long prompts are exactly the agentic workload. Decode showed no
/// resolvable difference either way (21.1/21.7 against 20.5/21.6 ms/token — the
/// arms overlap), so the 50% extra KV memory now buys prefill rather than
/// decode. That memory is a hard constraint (`kv_bytes_per_token` charges it and
/// admission refuses on it), so if a future change removes the chunked-prefill
/// reader as well, this should go to `false` rather than being left standing.
///
/// **Re-examine this whenever the decode routing changes.** The predicate is a
/// stand-in for "does decode read the mirror", and on 2026-08-23 GQA decode
/// moved to `standard_attention` as well — so the mirror's decode consumer went
/// away on both geometries and its remaining reader is the warm-prefix flash
/// path, i.e. prompt chunks after the first. That makes it a genuine trade
/// rather than free: a chunk keeps an O(history) f16 conversion it would
/// otherwise repeat. Decoded tokens no longer pay for it (2026-09-29): a
/// one-position append leaves the mirror behind and the next chunk catches it
/// up (`kv_cache::LayerKv::append`), which cut four launches per layer.
/// `SWARMLLM_KV_MIRROR=0`/`=1` forces it off/on for an A/B inside one binary.
fn f32_cache_wants_mirror(n_head: usize, n_kv_head: usize) -> bool {
    match std::env::var("SWARMLLM_KV_MIRROR").as_deref() {
        Ok("0") => return false,
        Ok("1") => return true,
        _ => {}
    }
    n_head != n_kv_head
}

/// Reservation for a cache that must hold `positions` tokens the moment it is
/// created — a prefix-cache snapshot being hydrated, rather than a
/// conversation growing a token at a time.
///
/// Rounds up to whole [`KV_CACHE_GROWTH_TOKENS`] quanta so the result is one
/// allocation followed by the same growth behaviour as any other cache.
pub(crate) fn kv_cache_reservation(positions: usize) -> usize {
    positions.max(1).div_ceil(KV_CACHE_GROWTH_TOKENS) * KV_CACHE_GROWTH_TOKENS
}

/// Target size, in f32 elements, of ONE attention-score temporary.
///
/// The score matrix is `[batch, n_head, q_len, k_len]`, so it grows with the
/// PRODUCT of the query and key lengths — quadratically on a prefill, where
/// both are the prompt length. At 4600 prompt tokens and 8 heads that single
/// temporary is 646 MB, and the softcap/mask/softmax steps each produce
/// another of the same size. That is what exhausted a 6 GB card on a model
/// whose weights are 1.6 GB (reported 2026-08-01): the load succeeded and
/// reported 2883 MB resident, then the first long prompt died inside
/// attention.
///
/// 16 Mi elements = 64 MiB per temporary, so even several live at once stay
/// well inside the headroom a modest card has after the model is resident.
const ATTN_SCORE_BUDGET_ELEMS: usize = 16 * 1024 * 1024;

/// How many query positions to process at once so one score temporary stays
/// near [`ATTN_SCORE_BUDGET_ELEMS`].
///
/// Returns `q_len` (i.e. "do it in one pass") whenever the whole thing already
/// fits, so decode and short prefills take exactly the path they always did.
fn attention_query_block(q_len: usize, k_len: usize, heads: usize) -> usize {
    let per_query = heads.max(1).saturating_mul(k_len.max(1));
    if per_query == 0 {
        return q_len;
    }
    let budgeted = ATTN_SCORE_BUDGET_ELEMS / per_query;
    budgeted.clamp(1, q_len.max(1))
}

/// Should this attention call read the KV cache at its stored width rather than
/// expanding it with `repeat_kv`?
///
/// Yes whenever the score matrix fits in one pass — see the call site in
/// [`standard_attention`]. Blocked calls keep the expanded path because the
/// blocking loop slices the query axis, and under grouping that axis carries
/// repeats and positions interleaved, so a block boundary would cut a query
/// position's rows across two passes.
fn grouping_applies(q_len: usize, k_len: usize, n_head: usize) -> bool {
    if q_len == 1 {
        return true;
    }
    if matches!(
        std::env::var("SWARMLLM_GROUPED_GQA_DECODE_ONLY").as_deref(),
        Ok("1")
    ) {
        return false;
    }
    attention_query_block(q_len, k_len, n_head) >= q_len
}

/// Standard O(n^2) matmul attention with optional causal mask.
/// Input/output layout: BHSD `(b, n_head, seq, head_dim)`.
/// Supports optional Gemma 2 attention logit soft-capping.
///
/// `mask` is ADDITIVE and f32 — `0.0` where a query may attend, `-inf` where
/// it may not — which is the representation `run_flash_attn_cpu` already
/// wanted and the one every other engine uses. It used to be a `u8` predicate
/// fed to `masked_fill`, which cost more per layer than both matmuls and the
/// softmax combined: `where_cond` against a stride-0 scalar fill took 15.9 ms
/// where adding the same information took 4.5 (measured with
/// `examples/attn_bench.rs`). See [`crate::inference::attn_softmax`], which
/// now folds the scale, the cap and the mask into the softmax's own pass.
///
/// Long prompts are processed in blocks of query positions to bound peak
/// memory — see [`ATTN_SCORE_BUDGET_ELEMS`]. **This is exact, not an
/// approximation**: the softmax runs over the KEY axis, so output row `i`
/// depends only on query row `i` and the full key/value tensors. Splitting the
/// query axis therefore computes the identical arithmetic on each row, in the
/// same order, and merely materialises fewer of them at a time. No online
/// rescaling is involved, unlike a true flash-attention tiling over keys.
///
/// For a layer that attends every key before its queries;
/// [`standard_attention_over`] is told where a sliding window kept some out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn standard_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    attn_logit_softcap: Option<f32>,
    key_origin: usize,
    sinks: Option<&AttentionSinks>,
) -> CandleResult<Tensor> {
    standard_attention_over(
        q,
        k,
        v,
        mask,
        head_dim,
        n_head,
        n_kv_head,
        attn_logit_softcap,
        key_origin,
        sinks,
        false,
    )
}

/// [`standard_attention`], told whether `k` and `v` are what a sliding window
/// left (`windowed`, `LayerWeights::keys_in_window`): a tree's rows then read
/// the keys their own windows hold ([`TreeScope::in_window`]), which nothing in
/// the keys' shape says — a window may bind for the deepest row and still start
/// at the conversation's first position for the first.
#[allow(clippy::too_many_arguments)]
fn standard_attention_over(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    attn_logit_softcap: Option<f32>,
    key_origin: usize,
    sinks: Option<&AttentionSinks>,
    windowed: bool,
) -> CandleResult<Tensor> {
    // A layer's sinks (gpt-oss) reach the processor's kernels, the matmul
    // path and the card's decode kernel; the card's tree kernel reads none and
    // is passed by.
    //
    // GQA decode: group the query heads instead of expanding the KV heads.
    //
    // `repeat_kv` materialises K and V at `n_head` instead of `n_kv_head`, and
    // it does it again for every token and every layer. On llama-3.2-3b (24
    // heads over 8 KV heads) at ~900 context that is ~23 MB of copies per
    // layer, ~640 MB per decoded token across 28 layers — for data that is
    // bit-for-bit three copies of what is already in the cache.
    //
    // It is avoidable because every query head in a group attends to the SAME
    // K and V. Reshaping `[b, n_head, 1, d]` to `[b, n_kv_head, n_rep, d]`
    // turns those heads into extra query ROWS against the unexpanded cache, so
    // the two matmuls compute the identical arithmetic with no copy. The
    // reshape is valid because `repeat_kv` numbers heads group-major — query
    // head `h` belongs to group `h / n_rep` — which is the layout a contiguous
    // reshape produces.
    //
    // It was restricted to `q_len == 1` on the grounds that decode is where
    // nearly all of the win is. That is true of the win, and it left a hole:
    // EVERY `q_len == 1` fast path is gated on the same predicate, so a
    // two-token forward loses this grouping, the single-position decode kernel
    // AND the narrow thread pool at once, and falls into the prefill-shaped
    // path all together. Measured 2026-08-23 on llama-3.2-3b at ~912 KV, a
    // 2-token forward cost 7.8x a 1-token one — for one extra token — with
    // attention alone going 8.5 ms -> 241 ms. That is the shape a speculative
    // verify has, and the shape the last chunk of a prompt has whenever its
    // length is not a multiple of the chunk size, so it is not hypothetical.
    //
    // The gate is now "whenever the score matrix would not have been blocked
    // anyway", which covers decode, speculative widths and ordinary prefill
    // chunks. It allocates no more than the unblocked path it replaces: the
    // grouped score tensor `[b, n_kv_head, n_rep * q_len, kv_len]` holds
    // exactly the elements `[b, n_head, q_len, kv_len]` does. Longer query
    // blocks still take the blocked `repeat_kv` path below, which is unchanged.
    //
    // `SWARMLLM_GROUPED_GQA_DECODE_ONLY=1` restores the old gate for A/B inside
    // one binary.
    //
    // (That grouping now lives in `matmul_attention`, which runs once the
    // processor kernels below have declined — on a card, always.)
    //
    // Single-position decode on the CPU: a purpose-built kernel over the cache
    // in its stored layout. The two batched matmuls below cost 1.3 ms per
    // layer at ~920 KV for ~11 MFLOP (26% of a decode step on llama-3.2-3b) —
    // GEMM packing and dispatch, not arithmetic. The kernel returns `None` for
    // anything outside its scope (non-CPU, non-f32, q_len > 1, a mask it cannot
    // reduce to one row) and this function carries on as before.
    // `SWARMLLM_DECODE_ATTN=standard` forces the matmul path for A/B.
    //
    // Its twin on a card: one launch (two past 64 positions) in place of two
    // cuBLAS matmuls around a softmax, which cost ~0.1 ms per layer at 512
    // positions on an RTX 3070 — ~3 ms of a 28-layer token for a few MB of
    // cache. Same switch, same fallback.
    //
    // The card kernel reads the half cache as it is stored (FUTURE_WORK #194).
    //
    // A tree of guesses on a card (#134) goes through the same kernel, each
    // row reading the keys its visibility bits say — the tree's own mask, made
    // once a forward ([`tree_visibility_on`]). The matmul path below sized two
    // cuBLAS products and the `[rows, kv_len]` mask by the tree and the cache,
    // and widened a half cache whole on every call. `SWARMLLM_TREE_ATTN=standard`
    // keeps it for an A/B.
    if q.device().is_cuda() {
        if let Some((seen, base)) = tree_visibility_on(q.device(), q.dim(2)?, k.dim(2)?, windowed)?
            .filter(|_| sinks.is_none())
        {
            if let Some(out) = crate::inference::decode_attn::gqa_tree_attention_cuda(
                q,
                k,
                v,
                &seen,
                base,
                crate::inference::attn_softmax::scale_from_head_dim(head_dim) as f32,
                attn_logit_softcap,
            )? {
                return Ok(out);
            }
        }
        // A captured tree's forward builds no mask (`RecordedStep::tree_staged`):
        // a call its kernel declined — or one the scope does not describe, of
        // ANY row count — would read every row unmasked, siblings included. An
        // ordinary tree forward always carries its mask, so in a tree's scope
        // no mask means the kernel had to take it.
        if mask.is_none() && tree_visibility_in_scope() {
            candle_core::bail!(
                "a tree's attention over {} rows has no mask and the card's tree kernel \
                 declined it",
                q.dim(2)?
            );
        }
    }
    if q.dim(2)? == 1 && q.device().is_cuda() {
        if let Some(out) = crate::inference::decode_attn::gqa_decode_attention_cuda(
            q,
            k,
            v,
            mask,
            crate::inference::attn_softmax::scale_from_head_dim(head_dim) as f32,
            attn_logit_softcap,
            sinks.map(|s| &s.device),
        )? {
            return Ok(out);
        }
    }
    // The processor's kernels read an f32 cache or the half one (#174) in
    // place, a chunk widened at a time.
    if q.dim(2)? == 1 && q.device().is_cpu() {
        if let Some(out) = crate::inference::decode_attn::gqa_decode_attention_cpu(
            q,
            k,
            v,
            mask,
            crate::inference::attn_softmax::scale_from_head_dim(head_dim) as f32,
            attn_logit_softcap,
            key_origin,
            sinks.map(|s| &s.host[..]),
        )? {
            return Ok(out);
        }
    }
    // Several query positions on the CPU — a prompt chunk, a speculative
    // verify: tiled over the keys so the score matrix is never written out
    // (#119). Declines what it cannot read (a per-head mask, a non-f32 cache)
    // and the matmul paths below carry on. `SWARMLLM_PREFILL_ATTN=standard`
    // forces them for A/B.
    if q.dim(2)? > 1 && q.device().is_cpu() {
        if let Some(out) = crate::inference::prefill_attn::gqa_prefill_attention_cpu(
            q,
            k,
            v,
            mask,
            crate::inference::attn_softmax::scale_from_head_dim(head_dim) as f32,
            attn_logit_softcap,
            key_origin,
            sinks.map(|s| &s.host[..]),
        )? {
            return Ok(out);
        }
    }
    // The matmul paths read an f32 cache. A half cache reaches them only
    // where the kernels did not take the call — forced-standard attention
    // (SWIFT, `SWARMLLM_FORCE_STANDARD_ATTN`), a card's decode step with a
    // mask, a processor call the kernels' scope does not describe — and is
    // widened here: the whole history, on every such call. `kv_storage` keeps
    // the half cache to geometries the kernels cover, so the default paths
    // never come here with one.
    // An 8-bit cache (#606) too, as the values its rows hold
    // (`kv_write::values_of`): its bytes read as numbers would be plausible,
    // wrong attention.
    let (k_wide, v_wide);
    let (k, v) = if k.dtype() == DType::F32 && v.dtype() == DType::F32 {
        (k, v)
    } else {
        k_wide = crate::inference::split::kv_write::values_of(k, DType::F32)?;
        v_wide = crate::inference::split::kv_write::values_of(v, DType::F32)?;
        (&k_wide, &v_wide)
    };
    matmul_attention(
        q,
        k,
        v,
        mask,
        head_dim,
        n_head,
        n_kv_head,
        attn_logit_softcap,
        sinks.map(|s| &s.device),
    )
}

/// Attention as batched matmuls around a score matrix — what runs on a card,
/// and on the processor whenever the kernels above decline (a per-head mask, a
/// non-f32 cache). Grouped when the scores fit one pass, blocked over query
/// positions when they do not.
///
/// Separate from [`standard_attention`] so the properties of THIS path — that
/// blocking is exact, that a grouped call never expands K and V, that the value
/// cache is read in place — can be tested on it directly: on the processor,
/// `standard_attention` now answers those calls from `prefill_attn` first, and a
/// test through it would pass without ever reaching the code it names.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    attn_logit_softcap: Option<f32>,
    sinks: Option<&Tensor>,
) -> CandleResult<Tensor> {
    let n_rep = n_head / n_kv_head;
    if n_rep > 1 && grouping_applies(q.dim(2)?, k.dim(2)?, n_head) {
        return grouped_gqa_attention(
            q,
            k,
            v,
            mask,
            head_dim,
            n_head,
            n_kv_head,
            attn_logit_softcap,
            sinks,
        );
    }
    // The sinks as a column, one per query head, every row of a head alike.
    let sink_column = sinks.map(|s| s.reshape((1, n_head, 1, 1))).transpose()?;

    // A GQA call too big for one pass: block over query POSITIONS, and group
    // each block. It used to expand K and V to `n_head` instead, because the
    // loop below slices the query axis and a slice of the GROUPED axis would
    // cut one position's repeats across two passes — but slicing positions
    // BEFORE grouping has no such boundary, and a grouped block holds exactly
    // as many score elements as an ungrouped one, so the budget is unchanged.
    //
    // The cost it removes is a cliff, not a trend. A 128-token prompt chunk
    // crosses the budget once its cache passes 16Mi / (heads x 128) — 5,461
    // positions for a 24-head model — and from there EVERY chunk copied its
    // layer's whole K and V three times over. Measured on llama-3.2-3b (5800H,
    // 16 threads): attention per 1K cached positions 231 ms at a 5,376-long
    // cache, 469 ms at 5,504, and it stayed doubled for the rest of the prompt
    // (FUTURE_WORK #119). Agent prompts run 4,100-14,400 tokens.
    //
    // Both A/B switches hold: `SWARMLLM_GROUPED_GQA_DECODE_ONLY=1` (never group
    // a prompt) and `SWARMLLM_GROUPED_GQA_BLOCKED=0` (only this one).
    if n_rep > 1 && grouped_blocking_applies(mask) {
        let q_len = q.dim(2)?;
        let block = attention_query_block(q_len, k.dim(2)?, n_head);
        // Settled once for every block, as the expanded loop below does.
        let v = value_for_matmul(v)?;
        let mut parts: Vec<Tensor> = Vec::with_capacity(q_len.div_ceil(block));
        let mut start = 0usize;
        while start < q_len {
            let len = block.min(q_len - start);
            parts.push(grouped_gqa_attention(
                &q.narrow(2, start, len)?,
                k,
                &v,
                mask_rows(mask, start, len)?.as_ref(),
                head_dim,
                n_head,
                n_kv_head,
                attn_logit_softcap,
                sinks,
            )?);
            start += len;
        }
        return Tensor::cat(&parts, 2);
    }

    #[cfg(test)]
    KV_EXPANSIONS.with(|c| c.set(c.get() + 1));
    let k = candle_transformers::utils::repeat_kv(k.clone(), n_head / n_kv_head)?;
    let v = candle_transformers::utils::repeat_kv(v.clone(), n_head / n_kv_head)?;
    // `v` is used once per block; settle its layout here rather than inside
    // the loop so a blocked run does not repeat any copy per block. With one
    // query head per KV head (`repeat_kv` then returns the cache view itself)
    // this is the decode path, and the view is read where it lies — see
    // `value_for_matmul`.
    let v = value_for_matmul(&v)?;
    let kt = k.t()?;

    let q_len = q.dim(2)?;
    let k_len = k.dim(2)?;
    let block = attention_query_block(q_len, k_len, n_head);

    if block >= q_len {
        return attention_scores_block(
            q,
            &kt,
            &v,
            mask,
            head_dim,
            attn_logit_softcap,
            sink_column.as_ref(),
        );
    }

    let mut parts: Vec<Tensor> = Vec::with_capacity(q_len.div_ceil(block));
    let mut start = 0usize;
    while start < q_len {
        let len = block.min(q_len - start);
        // `q` reaches here via reshape/transpose and may not be contiguous;
        // narrowing it produces a strided view that candle's matmul rejects on
        // some backends. The block is [b, heads, len, head_dim] — a few MB —
        // so making it contiguous is cheap insurance against a device-specific
        // failure that would not show up on the CPU path used in tests.
        let q_blk = q.narrow(2, start, len)?.contiguous()?;
        let mask_blk = mask_rows(mask, start, len)?;
        parts.push(attention_scores_block(
            &q_blk,
            &kt,
            &v,
            mask_blk.as_ref(),
            head_dim,
            attn_logit_softcap,
            sink_column.as_ref(),
        )?);
        start += len;
    }
    Tensor::cat(&parts, 2)
}

/// The mask rows for query positions `start..start + len`.
///
/// The mask is `[q_len, k_len]` (2D, broadcast over batch/head) or already 4D;
/// either way the query axis is the second-from-last.
///
/// `.contiguous()` is not cosmetic. A narrowed view keeps the parent's row
/// pitch, and every consumer downstream is slower on one: the fused kernel
/// declines strided operands outright, and `broadcast_add` measured 9.7 ms
/// against 4.5 for the same data contiguous. The copy is one block of mask —
/// kilobytes — against a score tensor of megabytes.
fn mask_rows(mask: Option<&Tensor>, start: usize, len: usize) -> CandleResult<Option<Tensor>> {
    mask.map(|m| {
        match m.rank() {
            2 => m.narrow(0, start, len),
            r => m.narrow(r - 2, start, len),
        }
        .and_then(|t| t.contiguous())
    })
    .transpose()
}

/// May a GQA call that is too big for one pass be grouped block by block?
///
/// Only with a mask [`grouped_gqa_attention`] tiles itself — none, or the
/// ordinary 2D `[q_len, k_len]` — and not when either A/B switch asks for the
/// expanded path.
fn grouped_blocking_applies(mask: Option<&Tensor>) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| {
        std::env::var("SWARMLLM_GROUPED_GQA_BLOCKED").as_deref() == Ok("0")
            || std::env::var("SWARMLLM_GROUPED_GQA_DECODE_ONLY").as_deref() == Ok("1")
    });
    !off && mask.is_none_or(|m| m.rank() == 2)
}

#[cfg(test)]
thread_local! {
    /// How many times `standard_attention` expanded K and V with `repeat_kv`
    /// on this thread — so a test can assert the grouped paths never do.
    static KV_EXPANSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// GQA attention that reads the KV cache at its stored width, for any query
/// length.
///
/// See the comment at the call site in [`standard_attention`] for why this
/// exists. The arithmetic is the same as the expanded path — same operands in
/// the same order, only arranged so the shared K/V are visited once per group
/// instead of once per query head.
///
/// **The row ordering is the whole correctness argument.** `q` is
/// `[b, n_head, q_len, d]` contiguous, and `repeat_kv` numbers heads
/// group-major, so query head `h` belongs to group `h / n_rep`. Reshaping to
/// `[b, n_kv_head, n_rep * q_len, d]` therefore puts the row for
/// (repeat `r`, position `t`) at index `r * q_len + t`. Get that mapping
/// backwards and every head reads another group's cache while still producing
/// plausible logits, which is why `grouping_query_heads_matches_expanding_kv_heads`
/// compares against the expanded path rather than asserting shapes.
///
/// The mask is tiled to match: row `r * q_len + t` must see mask row `t`, so a
/// `[q_len, kv_len]` mask broadcasts to `[n_rep, q_len, kv_len]` and flattens.
/// For `q_len == 1` that reduces to the single-row broadcast this function did
/// when it only served decode. Handing the fused softmax a mask block whose
/// shape lines up keeps it on its fast path — it declines one that does not and
/// falls back to the unfused composition, which is what this avoids paying.
#[allow(clippy::too_many_arguments)]
fn grouped_gqa_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    attn_logit_softcap: Option<f32>,
    sinks: Option<&Tensor>,
) -> CandleResult<Tensor> {
    let (b, _, q_len, d) = q.dims4()?;
    let n_rep = n_head / n_kv_head;
    // Group g's row `rep * q_len + t` is query head `g * n_rep + rep`: its
    // sink, repeated over the group's positions.
    let sink_column = sinks
        .map(|s| {
            s.reshape((n_kv_head, n_rep, 1))?
                .broadcast_as((n_kv_head, n_rep, q_len))?
                .contiguous()?
                .reshape((1, n_kv_head, n_rep * q_len, 1))
        })
        .transpose()?;

    // `q` arrives via reshape/transpose and is generally strided; the regroup
    // is a reinterpretation of the head axis, so it has to be contiguous first.
    let qg = q.contiguous()?.reshape((b, n_kv_head, n_rep * q_len, d))?;
    let kt = k.t()?;
    // Read where it lies when the matmul can — see `value_for_matmul`.
    let v = value_for_matmul(v)?;

    let mask_g = match mask {
        None => None,
        Some(m) => {
            let kv_len = k.dim(2)?;
            // A 2D `[q_len, kv_len]` mask broadcasts over the repeat axis and
            // flattens to `[n_rep * q_len, kv_len]`, matching the row order
            // above. A mask that is already 4D is left to broadcast on its own.
            match m.rank() {
                2 => Some(
                    m.broadcast_as((n_rep, q_len, kv_len))?
                        .reshape((n_rep * q_len, kv_len))?
                        .contiguous()?,
                ),
                _ => Some(m.contiguous()?),
            }
        }
    };

    let out = attention_scores_block(
        &qg,
        &kt,
        &v,
        mask_g.as_ref(),
        head_dim,
        attn_logit_softcap,
        sink_column.as_ref(),
    )?;
    out.reshape((b, n_head, q_len, d))
}

/// `v` as the attention's second matmul will read it: the tensor itself when
/// that matmul can take its layout where it lies, a contiguous copy otherwise.
///
/// **The value cache reaches attention as a VIEW, strided on every decode
/// step.** `SeqCache` narrows a buffer reserved for the whole reply along the
/// sequence axis, and an unconditional `.contiguous()` here copied the layer's
/// ENTIRE V cache on every token of every layer: a `ucopy` launch, a
/// host→device copy of its dims and strides, an allocation and a free — 22 of
/// the 24 host→device copies a TinyLlama token made, plus traffic that grows
/// with the context. Measured 2026-09-24 with the `htod` rows of
/// `SWARMLLM_COUNT_KERNELS=1`. The copy came from upstream candle's model code
/// (`att.matmul(&v.contiguous()?)`), written when its matmul took no strided
/// operand at all; the one it has now does.
///
/// A narrow along the sequence axis leaves the rows contiguous and the batch
/// axes collapsible — the one condition both matmuls this build can run share
/// (CUDA's `gemm_config` and the CPU backend's `ab_skip`; Metal and Accelerate
/// are not enabled). [`matmul_reads_rhs_in_place`] is that condition, and
/// anything it declines is copied exactly as before, so a layout it does not
/// recognise costs the old copy, never an error.
///
/// `SWARMLLM_CONTIGUOUS_V=1` restores the unconditional copy, for an A/B
/// inside one binary.
fn value_for_matmul(v: &Tensor) -> CandleResult<Tensor> {
    static FORCE_COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let force_copy =
        *FORCE_COPY.get_or_init(|| std::env::var("SWARMLLM_CONTIGUOUS_V").as_deref() == Ok("1"));
    if !force_copy && matmul_reads_rhs_in_place(v.dims(), v.stride()) {
        Ok(v.clone())
    } else {
        v.contiguous()
    }
}

/// Can a batched matmul read a right-hand operand of this layout without a
/// copy, on every backend this build runs?
///
/// Mirrors the backends' own tests, clause for clause: rows of the matrix
/// contiguous (`stride[-1] == 1` and `stride[-2] == cols`, each excused when
/// its axis has one element — CUDA's `CUBLAS_OP_N` arm), and the batch axes
/// either absent, single, or collapsible into one (`s0 == s1 * d1`, or one of
/// the two of size 1 — `gemm_config`'s `stride_a` and the CPU `ab_skip`). A
/// transposed operand CUDA could also take is answered `false` deliberately:
/// the CPU backend's rule differs there, and a copy is the safe side.
pub(crate) fn matmul_reads_rhs_in_place(dims: &[usize], stride: &[usize]) -> bool {
    let r = dims.len();
    if r < 2 || stride.len() != r {
        return false;
    }
    let (rows, cols) = (dims[r - 2], dims[r - 1]);
    let rows_contiguous = (stride[r - 1] == 1 || cols == 1) && (stride[r - 2] == cols || rows == 1);
    let batch_collapsible = match (&dims[..r - 2], &stride[..r - 2]) {
        ([], []) | ([_], [_]) => true,
        ([d0, d1], [s0, s1]) => *s0 == *s1 * *d1 || *d0 == 1 || *d1 == 1,
        _ => false,
    };
    rows_contiguous && batch_collapsible
}

/// One block of [`standard_attention`] — the original body, over whatever
/// slice of query positions it is handed.
fn attention_scores_block(
    q: &Tensor,
    kt: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    attn_logit_softcap: Option<f32>,
    sink_column: Option<&Tensor>,
) -> CandleResult<Tensor> {
    // Scale, soft-cap, mask and softmax are one pass over the score tensor
    // rather than four. Each of them used to materialise its own
    // `[batch, heads, q_len, kv_len]` temporary — 11 MB at a llama-3.2-3b
    // prompt chunk — so the tail of attention cost more in memory traffic than
    // the two matmuls around it. See `crate::inference::attn_softmax`.
    let att = q.matmul(kt)?;
    let att = crate::inference::attn_softmax::scaled_masked_softmax(
        &att,
        mask,
        crate::inference::attn_softmax::scale_from_head_dim(head_dim),
        attn_logit_softcap,
        sink_column,
    )?;
    att.matmul(v)
}

// Compiled only where it is reachable: the CUDA dispatch (which needs
// `flash-attn`) and the tests that pin the rule. Without a gate this is dead
// code in every CPU build, and `#[allow(dead_code)]` would just hide that the
// policy has no consumer if the dispatch ever stops calling it.
#[cfg(any(feature = "flash-attn", test))]
/// Should a CUDA attention call take `standard_attention` rather than flash,
/// on grounds of shape alone?
///
/// **MHA decode takes standard; GQA decode takes flash at every context
/// length.**
///
/// # The reason this rule was written no longer exists
///
/// It was: `standard_attention` rebuilds the `repeat_kv` expansion every token,
/// free when `n_head == n_kv_head` and growing with context when it is not.
/// `grouped_gqa_decode_attention` (c4cc3b16, 2026-08-16) removed that copy, and
/// it is gated on shape alone — `n_rep > 1 && q_len == 1`, no device check — so
/// CUDA GQA decode stopped paying it too. **The premise is dead; the rule is
/// kept only because the re-measurement could not resolve the answer.**
///
/// Re-measured 2026-08-17 (llama-3.2-3b, RTX 3070, one binary, arms selected by
/// `SWARMLLM_FORCE_STANDARD_ATTN`, min-of-4 decode over 64 tokens):
///
///     kv ~1056    flash 39.50   standard 40.70   1.03x to standard
///     kv ~3104    flash 34.79   standard 40.00   1.15x
///     kv ~3104    flash 36.49   standard 38.78   1.06x   (repeat)
///     kv ~3104    flash 35.50   standard 38.93   1.10x   (repeat)
///
/// So the direction has **flipped** — standard is ahead in every pair, and the
/// gap grows with context, which is what removing an O(context) copy predicts.
/// But 6-15% is inside this box's noise for a GPU change (gotcha #267: it
/// cannot resolve below ~25%), and the three repeats disagree with each other
/// by nearly as much as they differ from flash. That is not a result, and
/// flipping a kernel on it would repeat the mistake of the 1024-token crossover
/// below. **Needs a machine that can resolve it**; see `docs/FUTURE_WORK.md`.
///
/// Control that the arms really differ: prefill, which both arms route
/// differently, separated cleanly and reproducibly in flash's favour (1809 vs
/// 865 tok/s at 3072 tokens). The decode null is a genuine null, not a switch
/// that failed to take effect.
///
/// # The earlier correction, which still stands
///
/// This replaced a 1024-token crossover below which GQA decode also took
/// standard. That threshold came from timing the attention call in ISOLATION,
/// where it looked right — and it was wrong end to end at every length
/// measured (llama-3.2-3b, RTX 3070, min of 2, A/B in one binary):
///
///     kv ~272   32.59 -> 36.82 tok/s   1.13x
///     kv ~528   33.65 -> 47.76 tok/s   1.42x
///     kv ~912   25.62 -> 41.13 tok/s   1.61x
///
/// Isolated, `repeat_kv`'s allocation and bandwidth cost is amortised against
/// warm buffers and no competing traffic; inside a real forward it competes
/// with everything else. **This is the third time a per-call measurement has
/// mispredicted the right attention kernel (gotcha #255) — measure the
/// forward, not the call.** Those figures predate the grouped path, so they
/// price flash against standard-WITH-`repeat_kv` and no longer describe either
/// arm of today's choice.
///
/// Controls: at 2048 KV both arms were identical (31.09 vs 30.95 tok/s, both
/// already flash), and MHA was identical to the decimal (38.90 both), so the
/// change touches only what it claims to.
///
/// Only answers the decode question; prefill (`q_len > 1`) always prefers
/// flash, and the caller separately handles the SWIFT/spec force-standard
/// override. It used to handle an offset-causal-mask fallback too — see
/// `flash_handles_offset_causal` for why there is no longer one.
///
/// Only the `flash-attn` dispatch and the tests call this, so a default lib
/// build reports it unused — that is about ONE configuration, not about the
/// symbol being dead (gotcha #264).
#[cfg_attr(not(feature = "flash-attn"), allow(dead_code))]
pub(crate) fn cuda_decode_prefers_standard(q_len: usize, n_head: usize, n_kv_head: usize) -> bool {
    if q_len != 1 {
        // Prefill, and any query block landing on a warm prefix, still prefer
        // flash — 2.4x-5.0x in the table above, and unchanged by any of this.
        return false;
    }
    // GQA used to be excluded here. See the note below for why it no longer is;
    // `SWARMLLM_GQA_DECODE_FLASH=1` restores the old rule so the two can be
    // A/B'd inside ONE binary.
    if n_head != n_kv_head && gqa_decode_keeps_flash() {
        return false;
    }
    true
}

/// Escape hatch restoring the pre-2026-08-23 rule, where GQA decode took flash.
///
/// **Why the rule changed.** The GQA half of the table above was measured on
/// 2026-08-07, when `standard_attention` rebuilt the `repeat_kv` expansion of
/// the whole history on every decoded token — so standard cost 2.501 ms at
/// kv=1024 and 9.416 ms at kv=8192, and flash beat it above ~1k. That premise
/// expired on 2026-08-16, when `grouped_gqa_decode_attention` (c4cc3b16) taught
/// the standard path to reshape query heads into matmul rows against the
/// UNEXPANDED cache. `repeat_kv` is gone from GQA decode, and the rule that
/// existed to route around its cost outlived it by a week.
///
/// Re-measured 2026-08-23 on the same RTX 3070, same benchmark, min of 20:
///
/// ```text
///   llama-3.2-3b GQA 24/8 d128    standard    flash   flash is
///     decode q=1  kv=512             0.107    0.270     2.5x slower
///     decode q=1  kv=1024            0.108    0.385     3.6x slower
///     decode q=1  kv=2048            0.129    2.234    17.3x slower
///     decode q=1  kv=3072            0.160    3.335    20.9x slower
///     decode q=1  kv=4096            0.194    2.588    13.3x slower
///     decode q=1  kv=8192            0.319    4.450    14.0x slower
/// ```
///
/// There is no crossover left to find: standard wins at every length measured,
/// and the gap WIDENS with context — the opposite of the shape that justified
/// the old rule. The mechanism is the same one that makes flash lose on MHA
/// decode: candle-flash-attn ships no split-KV kernel, so one query row launches
/// a grid of `(1 x n_head x batch)` blocks and leaves the card idle, while
/// standard decode is two efficient GEMVs. Expanding the cache was the only
/// thing that had ever made that trade worth taking.
///
/// **This says nothing about prefill**, which is a different shape and still
/// prefers flash by 2.4x-5.0x; `cuda_decode_prefers_standard` returns early for
/// `q_len != 1` so that path is untouched.
#[cfg_attr(not(feature = "flash-attn"), allow(dead_code))]
fn gqa_decode_keeps_flash() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        matches!(
            std::env::var("SWARMLLM_GQA_DECODE_FLASH").as_deref(),
            Ok("1")
        )
    })
}

/// Can the flash kernel express a causal mask when the query block is SHORTER
/// than the KV it attends over — a chunk landing on a warm prefix?
///
/// Yes, and this is not a judgement call: it is what the kernel we vendor
/// computes. `vendor/candle-flash-attn/kernels/mask.h` builds the causal limit
/// as
///
/// ```text
/// col_idx_limit_right = min(max_seqlen_k, row_idx + 1 + max_seqlen_k - max_seqlen_q + window_size_right)
/// ```
///
/// and `causal = true` reaches it as `window_size_right = 0`. So query row `i`
/// of the block attends to keys `j < i + 1 + (k_len - q_len)` — the mask is
/// aligned to the BOTTOM-RIGHT of the score matrix, which is exactly where a
/// continuation block belongs. `SplitExecutor::causal_mask` independently
/// builds `j > (kv_len - query_len) + i => -inf`, i.e. the same predicate. The
/// explicit mask and the kernel's own mask agree element for element, so
/// handing this shape to flash and dropping the mask changes nothing.
///
/// **Why it is worth a named function.** The opposite was asserted in three
/// places — the dispatch, its comment, and an `assert!` inside
/// `flash_vs_standard_attention_on_cuda` — and the consequence was not
/// theoretical. `inference.prefill_chunk_tokens` is a CEILING that always
/// applies, so a prompt is processed in 128-token chunks: chunk 0 has
/// `k_len == q_len` and got flash, and EVERY later chunk satisfied
/// `k_len > q_len && q_len > 1` and fell back to standard — which on a GQA
/// model rebuilds the `repeat_kv` expansion of the whole history, the case
/// measured at 3.5x slower in the table above. A benchmark that prefills a
/// prompt in one call never sees it, which is why it survived: the shape that
/// regressed is the one only production produces.
///
/// `SWARMLLM_FLASH_OFFSET_CAUSAL=0` restores the fallback, so the two kernels
/// can be A/B'd inside ONE binary — the same discipline as
/// `SWARMLLM_FORCE_STANDARD_ATTN` and `SWARMLLM_DECODE_ATTN`.
/// Only the `flash-attn` dispatch calls this; a default build compiles that arm
/// out, and an unused-warning there is about ONE configuration, not about the
/// symbol being dead (gotcha #264).
#[cfg_attr(not(feature = "flash-attn"), allow(dead_code))]
pub(crate) fn flash_handles_offset_causal() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_FLASH_OFFSET_CAUSAL").as_deref(),
            Ok("0")
        )
    })
}

/// The most rows of a plain check whose attention the card's tree kernel reads
/// ([`chain_visibility_on`]): 16, the widest check captured (#523), where
/// `cuda_graph::wide_checks_requested`, else its per-row kernel's limit, 8
/// (#521). Past 8 rows only the tiled kernel over the half cache takes it
/// (`decode_attn::tree_tiles`); over another cache that call keeps flash.
#[cfg(feature = "flash-attn")]
fn chain_rows_on_tree_kernel() -> usize {
    if crate::inference::cuda_graph::wide_checks_requested() {
        CHAIN_TABLE_ROWS
    } else {
        crate::inference::decode_attn::TREE_KERNEL_MOST_ROWS
    }
}

/// The rows of the card's one chain table ([`chain_visibility_on`]).
#[cfg(feature = "flash-attn")]
const CHAIN_TABLE_ROWS: usize = crate::inference::cuda_graph::MAX_TREE_POSITIONS;

// A chain's visibility sits in each row's first word.
#[cfg(feature = "flash-attn")]
const _: () = assert!(CHAIN_TABLE_ROWS <= 32);

/// Does a plain check of 2-16 rows read its attention on the card's tree kernel
/// (#521, 9-16 since #523: [`chain_rows_on_tree_kernel`])?
/// `SWARMLLM_CHAIN_ATTN=flash` keeps flash, for an A/B inside one binary.
#[cfg(feature = "flash-attn")]
fn chain_on_tree_kernel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_CHAIN_ATTN").as_deref() != Ok("flash"))
}

/// Plain checks whose attention the tree kernel read — what a test asserts on,
/// so an A/B whose arms measure alike can prove the kernel ran.
#[cfg(feature = "flash-attn")]
static CHAIN_CHECKS_ON_TREE_KERNEL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A plain check's rows as the card's tree kernel reads them (#521): row `i`
/// reads the context and rows `0..=i`, the visibility a chain of guesses has
/// (`draft_tree::RowVisibility`'s layout, `[rows, VISIBILITY_WORDS]`). A
/// check of 2-8 rows on flash ran one block a head with no split over the
/// cache; the tree kernel splits it (flash-decoding's answer to a few-row
/// query), as a tree check of the same rows already does — on an RTX 3070 a
/// 0.5B's 2-row check took 3.4 ms through flash against 2.8 for a tree's.
///
/// One `[16, VISIBILITY_WORDS]` table a CARD, read by every device on it. Each
/// range a worker loads opens the card as a device of its own, with its own
/// stream (`loader::load_device`, gotcha #1118), and they share the card's
/// primary context, so a buffer of one is a valid address on all. The table is
/// written once and never again: it is synchronized after its upload, before
/// any device reads it, and kept for the process, as a captured graph holds its
/// address. `gqa_tree_attention_cuda` takes a visibility on any device of the
/// card for that reason. (As first built, the tree kernel asked for the same
/// DEVICE, so every range after the first kept flash, silently; keeping a table
/// a device instead pinned each load's cuBLAS, kernels and streams for the
/// worker's life — gotcha #1206, 2026-11-30.) Made at the first call on the
/// card outside a capture — a capture would record an upload from a host
/// address that is gone by its replay (gotcha #758) — and narrowed per call.
/// A request's first forward on a card is an uncaptured prompt pass, and the
/// idle recording of check widths starts with one, so the table is there
/// before any check is captured. Should a capture ever come first, `None`:
/// that call keeps flash. Called on EVERY card attention call, so a decode-only
/// shape still makes the table ahead of the first check.
#[cfg(feature = "flash-attn")]
fn chain_visibility_on(device: &Device, rows: usize) -> CandleResult<Option<Tensor>> {
    use crate::inference::draft_tree::VISIBILITY_WORDS;
    static MADE: std::sync::Mutex<Vec<(candle_core::DeviceLocation, Tensor)>> =
        std::sync::Mutex::new(Vec::new());
    if !chain_on_tree_kernel() {
        return Ok(None);
    }
    let at = device.location();
    let table = {
        let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
        match made.iter().find(|(on, _)| *on == at) {
            Some((_, table)) => table.clone(),
            None => {
                if qwen35::capturing(device) {
                    return Ok(None);
                }
                let mut words = vec![0u32; CHAIN_TABLE_ROWS * VISIBILITY_WORDS];
                for row in 0..CHAIN_TABLE_ROWS {
                    words[row * VISIBILITY_WORDS] = (1u32 << (row + 1)) - 1;
                }
                let table = Tensor::from_vec(words, (CHAIN_TABLE_ROWS, VISIBILITY_WORDS), device)?;
                // Landed before any other device's stream can read it: the
                // upload is on this device's stream, and nothing orders the
                // others after it.
                device.synchronize()?;
                made.push((at, table.clone()));
                table
            }
        }
    };
    if !(2..=chain_rows_on_tree_kernel()).contains(&rows) {
        return Ok(None);
    }
    Ok(Some(table.narrow(0, 0, rows)?))
}

/// Pre-converted f16 BSHD (K, V) for the CUDA flash kernel, when the caller has
/// a [`LayerKv`] mirror to hand.
///
/// `None` keeps the original behaviour — convert the whole f32 cache here — so
/// every path without a mirror (CPU, tests, direct calls) is unaffected.
pub(crate) type FlashKv<'a> = Option<(&'a Tensor, &'a Tensor)>;

/// Does the flash path copy its output into BHSD order, as it did before
/// 2026-11-28 (`SWARMLLM_FLASH_OUT=copied`)? The A/B for [`run_attention`]'s
/// view of it; read once.
#[cfg(feature = "flash-attn")]
fn flash_out_copied() -> bool {
    static COPIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COPIED.get_or_init(|| std::env::var("SWARMLLM_FLASH_OUT").as_deref() == Ok("copied"))
}

/// Unified attention dispatch: selects the best backend for the device.
///
/// - **CPU**: Uses `candle_nn::cpu_flash_attention::run_flash_attn_cpu::<f32>()` which
///   handles GQA natively (no `repeat_kv` needed) and uses O(1) memory via tiled online softmax.
/// - **GPU with `flash-attn` feature**: Uses `candle_flash_attn::flash_attn()` with F16 —
///   fused CUDA kernel, GQA native, O(1) memory. Requires SM80+ (RTX 3070 SM86 compatible).
/// - **GPU without `flash-attn` / fallback**: Standard matmul path with `repeat_kv`.
///
/// All paths produce output in BHSD shape `(b, n_head, seq, head_dim)` — the
/// flash path's a strided view of its BSHD result, which a caller's transpose
/// back to BSHD makes contiguous without a copy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    attn_logit_softcap: Option<f32>,
    flash_kv: FlashKv<'_>,
) -> CandleResult<Tensor> {
    run_attention_windowed(
        q,
        k,
        v,
        mask,
        n_head,
        n_kv_head,
        head_dim,
        attn_logit_softcap,
        flash_kv,
        None,
        0,
        None,
    )
}

/// [`run_attention`] for a layer whose sliding window binds: `k` and `v`
/// already start where the FIRST query's window does
/// (`LayerWeights::keys_in_window`), and `window_left` (the window less one)
/// bounds each later query's for the flash kernel, which reads no mask. Every
/// other path reads it from `mask`, built over the same keys. `key_origin` is
/// the absolute position of `k`'s first key (`keys_in_window`'s cut; 0 without
/// one): the processor kernels split keys at fixed ABSOLUTE positions, so a row
/// reads the same chunks however far back its forward's window starts (#179).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attention_windowed(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    attn_logit_softcap: Option<f32>,
    flash_kv: FlashKv<'_>,
    window_left: Option<usize>,
    key_origin: usize,
    sinks: Option<&AttentionSinks>,
) -> CandleResult<Tensor> {
    let _ = &flash_kv; // consumed only by the CUDA flash arm below
    let force_standard = crate::inference::attn_kernel::is_force_standard_attn();
    match q.device() {
        Device::Cpu => {
            let seq_len = q.dim(2)?;

            // Decode (seq_len=1) routing — measured crossover, see
            // `cpu_decode_bench::decode_seq1_fused_vs_standard`:
            //
            // * MHA (n_head == n_kv_head): standard_attention is 7-20×
            //   faster than fused flash at every KV length — repeat_kv is
            //   a no-op so fused's BHSD→BSHD transposes are pure overhead.
            // * GQA (n_head != n_kv_head): fused, at EVERY KV length. This
            //   replaces a ~2048 crossover that made decode collapse on long
            //   contexts. Profiled 2026-08-06 on llama-3.2-3b Q4_K_M (24/8 GQA),
            //   ms per generated token, standard -> fused:
            //       kv ~82     141.2 -> 129.2   (attention  16.8 ->  14.7)
            //       kv ~1150  1368.1 -> 249.2   (attention 1242  -> 136 )  5.5x
            //   At ~1150 KV attention was 91% of decode under standard: repeat_kv
            //   materializes the cache expanded to n_head EVERY token EVERY layer,
            //   so cost grows with context and swamps everything else. Generating
            //   after a long prompt was ~10x slower per token than after a short
            //   one, which is the normal case in a chat.
            //
            //   The old crossover was measured on Qwen2.5-7B (28/4) and a 32/8
            //   model, not re-measured here. Those have HIGHER expansion ratios
            //   than 24/8, and repeat_kv's cost scales with the ratio, so fused
            //   should win at least as early for them — 3:1 is the least
            //   favourable GQA case for fused and it already wins at kv=82.
            //
            // SWIFT / spec sessions force standard regardless so prefill +
            // draft + verify share identical numerics (tiny softmax drift
            // breaks accept rate even at skip_ratio=0).
            // GQA no longer excluded — see `grouped_gqa_decode_attention`. The
            // exclusion existed because `standard_attention` expanded the KV
            // cache with `repeat_kv` every token, which is what made it collapse
            // on long contexts. It does not do that any more, and the same
            // benchmark that produced the old rule now reports the opposite at
            // every length. Measured here, ms per attention call, standard
            // WITHOUT grouping -> WITH, on this box:
            //     28/4 GQA   kv 1024    7.94 -> 1.81   (fused 5.27)
            //                kv 2048   36.62 -> 2.51   (fused 5.82)
            //                kv 8192  229.20 -> 4.61   (fused 43.57)
            //     32/8 GQA   kv 2048   66.66 -> 2.76   (fused 9.07)
            //                kv 8192  263.68 -> 6.62   (fused 95.42)
            // The control run is the load-bearing part: reverted to the
            // committed code the bench reproduces the OLD verdict (fused wins
            // from kv>=1024), so the flip is attributable to the grouping and
            // not to the machine or the harness.
            let use_standard_for_decode = seq_len == 1;
            // PREFILL also takes the standard path — measured 2026-08-06, and the
            // opposite of what the decode routing above might suggest.
            //
            // `run_flash_attn_cpu` parallelizes over KV TILES OF 16 inside a
            // per-query-row loop and heap-allocates a scratch vec per tile, so a
            // 128-token chunk against 384 KV issues ~2M allocations across 28
            // layers at a parallel granularity far too fine to pay for itself. It
            // also runs on its own rayon pool sized to every logical core, ignoring
            // `inference_cpu_threads`. Standard attention batches the same work
            // into two real matmuls per head.
            //
            // Stage profile, seq_len=128 against kv_len=384, llama-3.2-3b Q4_K_M:
            //   attention core   4571 ms (45.5% of the chunk) -> 640 ms (10.4%)  7.1x
            // End to end, prompt processing:
            //    412 tokens  15.3 -> 20.7 tok/s   (1.35x)
            //   1537 tokens   7.0 -> 14.5 tok/s   (2.07x)
            // The gain grows with context because the flash kernel's overhead
            // scales with kv_len. Measured up to ~1550 KV; beyond that the
            // crossover is unmeasured, but `standard_attention` blocks its score
            // matrix (ATTN_SCORE_BUDGET_ELEMS) so memory stays bounded either way.
            let use_standard_for_prefill = seq_len > 1;
            // No flash kernel reads a sink (gpt-oss).
            if use_standard_for_decode
                || use_standard_for_prefill
                || force_standard
                || sinks.is_some()
            {
                return standard_attention_over(
                    q,
                    k,
                    v,
                    mask,
                    head_dim,
                    n_head,
                    n_kv_head,
                    attn_logit_softcap,
                    key_origin,
                    sinks,
                    window_left.is_some(),
                );
            }

            // CPU flash attention: input BSHD, output BHSD
            // Transpose Q/K/V from BHSD (b,h,s,d) to BSHD (b,s,h,d)
            let q_bshd = q.transpose(1, 2)?.contiguous()?;
            let k_bshd = k.transpose(1, 2)?.contiguous()?;
            let v_bshd = v.transpose(1, 2)?.contiguous()?;

            let softmax_scale = 1.0 / (head_dim as f32).sqrt();

            // The mask is already the additive f32 form this kernel takes.
            // It used to be built here by converting a u8 predicate, which was
            // the second mask representation in the codebase and the reason the
            // standard path could not share one; there is one now.
            //
            // Reached only for GQA decode, where `seq_len == 1` and the caller
            // passes `None` — but pass it through rather than dropping it, so
            // a future caller that does supply one gets it applied instead of
            // silently ignored.
            let out = candle_nn::cpu_flash_attention::run_flash_attn_cpu::<f32>(
                &q_bshd,
                &k_bshd,
                &v_bshd,
                mask,
                softmax_scale,
                None, // no ALiBi
                attn_logit_softcap,
            )?;
            Ok(out)
        }
        #[cfg(feature = "flash-attn")]
        Device::Cuda(_) => {
            let q_len = q.dim(2)?;
            let k_len = k.dim(2)?;
            // Asked on every call so the table is made before any capture.
            let chain = chain_visibility_on(q.device(), q_len)?;

            // Taken when SWIFT/spec sessions force standard attention so baseline +
            // draft + verify share identical numerics, and when the decode routing
            // below prefers standard.
            //
            // It used to be taken for a THIRD case — a query block landing on a
            // warm prefix (`k_len > q_len && q_len > 1`) — on the stated grounds
            // that "the offset causal mask can't be expressed via flash_attn's
            // boolean causal flag". That is not true of the kernel we ship, and
            // believing it sent the common production shape to the slower kernel.
            // See `flash_handles_offset_causal`.
            //
            // DECODE ROUTING — measured 2026-08-07 on an RTX 3070 (sm_86) with
            // `flash_vs_standard_attention_on_cuda` at the bottom of this file.
            // This is the same lesson as the CPU crossover above (gotcha #255):
            // the right kernel is OPPOSITE for prefill and decode, and it turns
            // on GQA. Shipping flash for everything, which is what the plain
            // `q_len > 1` causal flag invites, makes generation far slower.
            //
            // ms per call, standard -> flash (min of 20, idle GPU):
            //
            //   phi-3.5  MHA 32/32 d96      llama-3.2  GQA 24/8 d128
            //   kv  512  0.121 ->  0.511    kv  512  0.217 -> 0.326   0.66x
            //   kv 1024  0.162 ->  3.012    kv 1024  2.501 -> 0.715   3.50x
            //   kv 2048  0.235 ->  4.802    kv 2048  4.145 -> 2.935   1.41x
            //   kv 4096  0.397 ->  9.622    kv 4096  5.895 -> 2.833   2.08x
            //   kv 8192  0.702 -> 12.461    kv 8192  9.416 -> 4.791   1.97x
            //
            // * MHA: flash is 4x-25x SLOWER at every KV length, and the gap
            //   widens with context. candle-flash-attn ships no split-KV
            //   kernels, so a single query row launches a grid of only
            //   (1 x n_head x batch) blocks and leaves most of the card idle,
            //   while standard decode is two efficient GEMVs with `repeat_kv`
            //   a no-op (n_head == n_kv_head).
            // * GQA: the reverse above ~1k of context, because `repeat_kv` is
            //   NOT a no-op there — standard materializes the cache expanded to
            //   n_head every token, and its cost climbs with KV (0.217 -> 9.416)
            //   while flash's stays roughly flat. Same mechanism as #255.
            //
            // 1024 was the measured crossover: at 512 flash still lost (0.66x),
            // at 1024 it won. That GQA rule ended 2026-08-23, when standard
            // decode stopped expanding the cache — every one-position decode
            // now prefers standard (`cuda_decode_prefers_standard` says why).
            // Prefill is unconditional — flash won every prefill shape
            // measured, 2.4x-7.8x.
            let decode_prefers_standard = cuda_decode_prefers_standard(q_len, n_head, n_kv_head);
            let offset_causal = k_len > q_len && q_len > 1;
            if (offset_causal && !flash_handles_offset_causal())
                || decode_prefers_standard
                || force_standard
                || sinks.is_some()
            {
                // Several positions without a mask would be attention with no
                // causality — every position seeing the ones after it, a wrong
                // answer with no error. The executor leaves the mask out only
                // when flash will take the call (`SplitModel::mask_is_read`);
                // reaching here without one means those two disagree.
                // A tree's rows carry their own visibility, which the card's
                // tree attention reads in place of a mask.
                if q_len > 1
                    && mask.is_none()
                    && !tree_rows_in_scope(q_len, k_len, window_left.is_some())
                {
                    candle_core::bail!(
                        "standard attention over {q_len} positions without a causal mask — \
                         the executor expected flash to take this call"
                    );
                }
                return standard_attention_over(
                    q,
                    k,
                    v,
                    mask,
                    head_dim,
                    n_head,
                    n_kv_head,
                    attn_logit_softcap,
                    key_origin,
                    sinks,
                    window_left.is_some(),
                );
            }

            // A plain check of 2-16 rows past a context (#521, #523): every call that
            // reaches here goes to flash as plain causal (flash reads no
            // mask), and a chain's visibility on the tree kernel is that same
            // causality, read with the cache split across blocks.
            if let Some(chain) =
                chain.filter(|_| offset_causal && window_left.is_none() && q.dim(0).ok() == Some(1))
            {
                if let Some(out) = crate::inference::decode_attn::gqa_tree_attention_cuda(
                    q,
                    k,
                    v,
                    &chain,
                    k_len - q_len,
                    crate::inference::attn_softmax::scale_from_head_dim(head_dim) as f32,
                    attn_logit_softcap,
                )? {
                    CHAIN_CHECKS_ON_TREE_KERNEL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok(out);
                }
            }

            // GPU flash attention: input BSHD, output BSHD -> transpose to BHSD.
            //
            // The cache is BHSD f32 and flash wants BSHD f16, so this reshapes
            // and converts the WHOLE cache every token — O(history) work to add
            // one position, and the dominant term in long-context decode.
            //
            // **candle's strided cast, `transpose().to_dtype()`, was measured
            // against the two calls and REJECTED.** It is numerically exact and
            // one pass instead of two, and `examples/gpu_decode_bench.rs` prices
            // it 2.9 ms/token cheaper at 912 KV — but in the forward pass it is
            // not faster. Four alternations at 528 KV, min of 3 each, one binary:
            //
            //   separate  39.55  33.52  35.83  41.61   (mean 37.6)
            //   fused     32.81  35.22  34.95  37.67   (mean 35.2)
            //
            // The spread WITHIN each arm (24%) dwarfs the gap between them, so
            // there is nothing to prefer. See `docs/FUTURE_WORK.md` — the cost
            // only goes away by storing the cache as f16, not by reordering
            // these two calls. That cast still divides its index four times an
            // element; `fast_math::bshd_half` reads a row per block and is
            // ~4x quicker than the pair (2026-11-30).
            //
            // Flash attention requires F16, BSHD: `fast_math::bshd_half` is the
            // one conversion, a single launch on the card.
            //
            // Q is one step's worth and is converted here regardless. K and V
            // are the whole history, so they come from the [`LayerKv`] f16 BSHD
            // mirror when the caller has one — that is the O(history) cost this
            // avoids. Converting here is the fallback for every path without a
            // mirror, and is what the numbers above were measured against.
            let q_f16 = crate::inference::fast_math::bshd_half(q)?;
            let (k_f16, v_f16) = match flash_kv {
                Some((k_mirror, v_mirror)) => (k_mirror.clone(), v_mirror.clone()),
                // The half cache (FUTURE_WORK #194), read where it lies: a
                // BHSD buffer seen as BSHD by a transpose, no copy. The kernel
                // takes any row, head and batch stride as long as each row is
                // dense (`vendor/candle-flash-attn/src/lib.rs`), and one head's
                // positions sit together, which is the run it loads a tile of.
                None if k.dtype() == DType::F16 && v.dtype() == DType::F16 => {
                    (k.transpose(1, 2)?, v.transpose(1, 2)?)
                }
                None => (
                    crate::inference::fast_math::bshd_half(k)?,
                    crate::inference::fast_math::bshd_half(v)?,
                ),
            };

            let softmax_scale = 1.0 / (head_dim as f32).sqrt();

            // flash_attn handles GQA and causal masking natively.
            //
            // Softcap must be threaded through explicitly: the plain
            // `flash_attn` entry point hardcodes `softcap: None`, so a model
            // that softcaps its attention logits — Gemma-2 caps at 50.0 —
            // would get a DIFFERENT, silently wrong distribution here than on
            // the CPU and standard paths, which both honour it. No error, no
            // warning, just worse answers on one device. The windowed entry
            // point takes it; `window_size_right = Some(0)` with
            // `window_size_left = None` is exactly how `flash_attn` itself
            // expresses `causal`, so the two arms differ only in the cap.
            let causal_right = if q_len > 1 { Some(0) } else { None };
            // A sliding window bounds each query on the left too: query `i`,
            // aligned bottom-right, sees `window_left` keys before its own.
            let out = match (attn_logit_softcap, window_left) {
                (Some(cap), _) => candle_flash_attn::flash_attn_alibi_windowed_softcap(
                    &q_f16,
                    &k_f16,
                    &v_f16,
                    None, // no ALiBi — RoPE models only
                    softmax_scale,
                    window_left, // unlimited left context without a window
                    causal_right,
                    cap,
                )?,
                (None, Some(left)) => candle_flash_attn::flash_attn_windowed(
                    &q_f16,
                    &k_f16,
                    &v_f16,
                    softmax_scale,
                    Some(left),
                    Some(0),
                )?,
                (None, None) => {
                    candle_flash_attn::flash_attn(&q_f16, &k_f16, &v_f16, softmax_scale, q_len > 1)?
                }
            };

            // Output is BSHD — cast back to F32 and SEEN as BHSD, not copied:
            // every caller turns it back to BSHD to project it (`transpose(1,
            // 2).reshape`), which on this view is contiguous and so a view as
            // well. Copying here made two copies a layer that undid each other
            // — of a 512-token prompt chunk on a 7B, 7 MB each (FUTURE_WORK
            // #147); llama.cpp reads its flash output in token order likewise.
            // `SWARMLLM_FLASH_OUT=copied` makes the copy again, the A/B.
            let out = out.to_dtype(DType::F32)?.transpose(1, 2)?;
            if flash_out_copied() {
                out.contiguous()
            } else {
                Ok(out)
            }
        }
        _ => {
            // Fallback: standard matmul attention with optional soft-capping
            standard_attention_over(
                q,
                k,
                v,
                mask,
                head_dim,
                n_head,
                n_kv_head,
                attn_logit_softcap,
                key_origin,
                sinks,
                window_left.is_some(),
            )
        }
    }
}

/// `x / sqrt(mean(x²) + eps)` over the last dimension, with no weight —
/// `ggml_rms_norm` (llama.cpp), which Llama 4 applies to Q and K per head.
fn rms_over_last_dim(x: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let mean_sq = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    x.broadcast_div(&(mean_sq + eps)?.sqrt()?)
}

/// `t` plus `bias`, broadcast over its rows (Qwen 2's q/k/v biases); `t`
/// itself without one.
fn biased(t: Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
    match bias {
        Some(b) => t.broadcast_add(b),
        None => Ok(t),
    }
}

/// What [`LayerWeights::query_scale`] multiplies a query by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum QueryScale {
    /// Every one by the same.
    Even(f64),
    /// By its place in the text, a step up for every `every` positions behind it:
    /// `1 + by * ln(place / every + 1)`, the division whole, so nothing in the first of them
    /// (Mistral 3; llama.cpp `llm_graph_input_attn_temp::set_input`).
    ByPlace { by: f64, every: usize },
}

/// What normalises Q and K over each head once they are rotated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum AfterRope {
    /// By their RMS with no weight and this epsilon: Llama 4's `Llama4TextL2Norm` on its RoPE
    /// layers (llama.cpp `use_kq_norm`; off for the 128-expert Maverick).
    Plain(f64),
    /// By `attn_q_norm` / `attn_k_norm`: Hunyuan (llama.cpp `hunyuan-vl.cpp`). A head's RMS is the
    /// same before and after a rotation; its weights, one a number, are not.
    Weighted,
}

/// How [`LayerWeights::heads_first`] normalises each head.
enum HeadNorm<'a> {
    None,
    /// `attn_q_norm` / `attn_k_norm`, before RoPE (Qwen 3, Gemma 3).
    Weighted(&'a RmsNorm),
    /// The same, after it ([`AfterRope::Weighted`]).
    WeightedLast(&'a RmsNorm),
    /// [`LayerWeights::normed_values`] (Gemma 4's V).
    Values,
}

/// Rotated heads, by the norm that comes last, if it does.
fn normed_last(heads: Tensor, norm: HeadNorm<'_>) -> CandleResult<Tensor> {
    match norm {
        HeadNorm::WeightedLast(n) => n.forward(&heads),
        _ => Ok(heads),
    }
}

impl LayerWeights {
    /// How this layer keeps its KV cache on `device` — [`kv_storage`], asked
    /// with this layer's head geometry.
    fn kv_storage_on(&self, device: &Device) -> KvStorage {
        // Standard attention by construction: MLA layers run `forward_mla`.
        kv_storage(
            device.is_cuda(),
            KvAttention::Standard,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
        )
    }

    /// How this layer's cache is kept on `device`: its storage and the window
    /// it keeps (`kv_cache::window_kept`) — what [`append_to_cache`] builds it
    /// as.
    pub(crate) fn cache_layout_on(&self, device: &Device) -> CacheLayout {
        let storage = self.kv_storage_on(device);
        CacheLayout {
            storage,
            window: crate::inference::split::kv_cache::window_kept(self.sliding_window, storage),
        }
    }

    pub(crate) fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> CandleResult<Tensor> {
        // Llama 4 NoPE layers: skip RoPE entirely
        if self.skip_rope {
            return Ok(x.clone());
        }

        let (_b_sz, _n_head, seq_len, _head_dim) = x.dims4()?;
        let (cos, sin) = self.rope_tables(seq_len, index_pos)?;
        let roped = rope_over_heads(x, &cos, &sin, self.rope_dim, self.use_rope_contiguous)?;
        self.after_rope(roped)
    }

    /// The rows of the RoPE tables for `seq_len` positions from `index_pos` —
    /// or a tree's own rows ([`tree_rope_rows`]): `[seq_len, rope_dim / 2]`.
    fn rope_tables(&self, seq_len: usize, index_pos: usize) -> CandleResult<(Tensor, Tensor)> {
        match tree_rope_rows(seq_len, &self.cos, &self.sin)? {
            Some(rows) => Ok(rows),
            None => Ok((
                self.cos.narrow(0, index_pos, seq_len)?,
                self.sin.narrow(0, index_pos, seq_len)?,
            )),
        }
    }

    /// What follows the rotation of Q and K — here, not in the attention
    /// paths, so every path that ropes them (prefill, decode, batched, the
    /// card's one launch) also normalises them.
    fn after_rope(&self, roped: Tensor) -> CandleResult<Tensor> {
        match self.qk_rms_norm_after_rope {
            Some(AfterRope::Plain(eps)) => rms_over_last_dim(&roped, eps),
            // With a weight for Q and one for K: where each is laid out ([`Self::heads_first`]).
            Some(AfterRope::Weighted) | None => Ok(roped),
        }
    }

    /// Q's or K's own `norm`, where this layer's family has it.
    fn head_norm<'a>(&self, norm: Option<&'a RmsNorm>) -> HeadNorm<'a> {
        match (norm, self.qk_rms_norm_after_rope) {
            (None, _) => HeadNorm::None,
            (Some(norm), Some(AfterRope::Weighted)) => HeadNorm::WeightedLast(norm),
            (Some(norm), _) => HeadNorm::Weighted(norm),
        }
    }

    /// The layer's Q, K and V projections of `x`, with any adapter's deltas,
    /// before their biases: [`Self::attended`] adds those in
    /// [`Self::heads_first`], where a card adds them inside the one launch that
    /// also lays the heads out and rotates them. K and V only for a layer that
    /// keeps its own cache: one that reads another's ([`Self::kv_source`])
    /// never reads its K and V weights, as llama.cpp skips them
    /// (`hparams.has_kv(il)`, `models/gemma4.cpp`).
    ///
    /// Q, K and V are three matmuls against the SAME `x`, so the activation is
    /// quantized once for all three rather than once each — 2 fewer GPU
    /// launches per layer on the quantized CUDA path. Identical results and a
    /// plain loop everywhere else.
    #[allow(clippy::type_complexity)]
    fn unbiased_projections(
        &self,
        x: &Tensor,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<(Tensor, Option<(Tensor, Tensor)>)> {
        let (mut q, mut kv) = crate::inference::prof::timed!(P::QkvProj, {
            if self.kv_source.is_some() {
                CandleResult::Ok((self.attention_wq.forward(x)?, None))
            } else {
                let (Some(wk), Some(wv)) = (&self.attention_wk, &self.attention_wv) else {
                    candle_core::bail!("a layer that keeps its own cache was loaded without K or V")
                };
                let mut out = QMatMul::forward_shared(x, &[&self.attention_wq, wk, wv])?;
                let v = out.pop().expect("forward_shared returns one per weight");
                let k = out.pop().expect("forward_shared returns one per weight");
                let q = out.pop().expect("forward_shared returns one per weight");
                CandleResult::Ok((q, Some((k, v))))
            }
        })?;

        // Apply LoRA deltas to Q/K/V projections if adapter is active
        if let Some((adapter, abs_layer)) = lora {
            let delta = |name: &str, t: &Tensor| -> CandleResult<Option<Tensor>> {
                adapter
                    .weights
                    .get(&format!("blk.{abs_layer}.{name}"))
                    .map(|lw| {
                        crate::model::lora::apply_lora(
                            t,
                            x,
                            lw,
                            adapter.metadata.alpha,
                            adapter.metadata.rank,
                        )
                        .map_err(|e| candle_core::Error::Msg(format!("LoRA {name}: {e}")))
                    })
                    .transpose()
            };
            if let Some(t) = delta("attn_q", &q)? {
                q = t;
            }
            if let Some((k, v)) = kv.as_mut() {
                if let Some(t) = delta("attn_k", k)? {
                    *k = t;
                }
                if let Some(t) = delta("attn_v", v)? {
                    *v = t;
                }
            }
        }

        Ok((q, kv))
    }

    /// A projection's output (`[b, seq, heads * head_dim]`, before its bias)
    /// as attention reads it: `[b, heads, seq, head_dim]`, contiguous, with
    /// `bias` added, normalised per head by `norm` (before RoPE), and — where
    /// `rope_at` gives the first position — rotated as
    /// [`Self::apply_rotary_emb`] rotates. The ONE preparation of
    /// [`Self::attend`]'s Q, K and V. On a card ONE launch, a head norm
    /// before RoPE folded in (`inference::heads_first`, bit-identical:
    /// TensorRT-LLM's `addFusedQKVBiasTranspose` and `fusedQKNormRopeKernel`;
    /// A/B `SWARMLLM_HEADS_FIRST=compose`, `SWARMLLM_HEADS_FIRST_NORM=compose`);
    /// otherwise, and as its reference, the composition — the bias, the
    /// reshape, the norm, `transpose(1, 2)`, `contiguous`, the rotation.
    #[allow(clippy::too_many_arguments)]
    fn heads_first(
        &self,
        lin: Tensor,
        bias: Option<&Tensor>,
        heads: usize,
        norm: HeadNorm<'_>,
        rope_at: Option<usize>,
        b_sz: usize,
        seq_len: usize,
    ) -> CandleResult<Tensor> {
        // A head norm before RoPE (Qwen 3, Gemma 3) is folded in too, where
        // its weight is f32 and the composition norms a head with one warp
        // (`heads_first::fusable`); Gemma 4's V norm composes.
        #[cfg(feature = "candle-cuda")]
        if let Some(head_norm) = match norm {
            HeadNorm::None | HeadNorm::WeightedLast(_) => Some(None),
            HeadNorm::Weighted(n) => Some(Some(n.as_head_norm())),
            HeadNorm::Values => None,
        } {
            let tables = match rope_at {
                Some(at) if !self.skip_rope => Some(self.rope_tables(seq_len, at)?),
                _ => None,
            };
            let rotation =
                tables
                    .as_ref()
                    .map(|(cos, sin)| crate::inference::heads_first::Rotation {
                        cos,
                        sin,
                        rope_dim: self.rope_dim.min(self.head_dim),
                        contiguous_halves: self.use_rope_contiguous,
                    });
            if let Some(t) = crate::inference::heads_first::on_the_card(
                &lin,
                bias,
                head_norm,
                rotation,
                heads,
                self.head_dim,
            )? {
                let t = match tables {
                    Some(_) => self.after_rope(t)?,
                    None => t,
                };
                return normed_last(t, norm);
            }
        }
        let t = biased(lin, bias)?.reshape((b_sz, seq_len, heads, self.head_dim))?;
        let t = match norm {
            HeadNorm::None | HeadNorm::WeightedLast(_) => t,
            HeadNorm::Weighted(n) => n.forward(&t)?,
            HeadNorm::Values => self.normed_values(t)?,
        };
        let t = t.transpose(1, 2)?.contiguous()?;
        let t = match rope_at {
            Some(at) => self.apply_rotary_emb(&t, at)?,
            None => t,
        };
        normed_last(t, norm)
    }

    /// K and V straight into this layer's half cache on the card in ONE launch
    /// (`heads_first::write_into_the_cache`, #366 (5)), answering the history
    /// the cache then holds as [`append_to_cache`] does — or `None` where that
    /// launch does not apply and the layer prepares each and copies them in: a
    /// cache kept in f32, Gemma 4's V norm, a norm after RoPE, a shape the
    /// kernel does not take, or `SWARMLLM_KV_HEADS_FIRST=apart`. Q (the
    /// projection `q`, as [`Self::heads_first`] would prepare it) is made in
    /// the same launch where the kernel takes it too, and answered beside —
    /// `None` there means the caller prepares Q itself (`SWARMLLM_Q_WITH_KV=apart`).
    #[cfg(feature = "candle-cuda")]
    #[allow(clippy::type_complexity)]
    fn keys_and_values_into_the_cache(
        &self,
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        (index_pos, seq_len): (usize, usize),
        kv_cache: &mut Option<LayerKv>,
        device: &Device,
        (max_seq_len, kv_reserve): (usize, usize),
    ) -> CandleResult<Option<((Tensor, Tensor), Option<Tensor>)>> {
        use crate::inference::heads_first::{KeysAndValues, Queries, Rotation};
        let storage = self.kv_storage_on(device);
        if storage != KvStorage::F16
            || self.v_rms_norm.is_some()
            || self.qk_rms_norm_after_rope.is_some()
        {
            return Ok(None);
        }
        let tables = match self.skip_rope {
            true => None,
            false => Some(self.rope_tables(seq_len, index_pos)?),
        };
        let kv = KeysAndValues {
            k,
            k_bias: self.attention_bk.as_ref(),
            k_norm: self.attn_k_norm.as_ref().map(|n| n.as_head_norm()),
            rotation: tables.as_ref().map(|(cos, sin)| Rotation {
                cos,
                sin,
                rope_dim: self.rope_dim.min(self.head_dim),
                contiguous_halves: self.use_rope_contiguous,
            }),
            v,
            v_bias: self.attention_bv.as_ref(),
            heads: self.n_kv_head,
            k_dim: self.head_dim,
            v_dim: self.head_dim,
        };
        if !kv.go_into_the_cache_in_one_launch() {
            return Ok(None);
        }
        let queries = Queries {
            q,
            bias: self.attention_bq.as_ref(),
            norm: self.attn_q_norm.as_ref().map(|n| n.as_head_norm()),
            heads: self.n_head,
        };
        write_into_cache(
            kv_cache,
            &kv,
            queries.go_with(&kv).then_some(&queries),
            index_pos,
            storage,
            (max_seq_len, kv_reserve, self.sliding_window),
        )
        .map(Some)
    }

    /// Where this layer's attention reads and writes its cache, among a
    /// forward's per-layer slots: its own (`layer_idx`, segment-local) or, for
    /// a layer that keeps none, its source's ([`Self::kv_source`]). The ONE
    /// answer for every executor path that hands a layer its slot.
    pub(crate) fn kv_slot(&self, layer_idx: usize) -> usize {
        self.kv_source.unwrap_or(layer_idx)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_attn(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        kv_cache: &mut Option<LayerKv>,
        max_seq_len: usize,
        kv_reserve: usize,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        self.attend(
            x,
            mask,
            index_pos,
            kv_cache,
            None,
            max_seq_len,
            kv_reserve,
            lora,
        )
    }

    /// [`Self::forward_attn`], with the layer's cache kept on `cache_home`
    /// whatever device `x` is on ([`LayerOnTheCard`]). Taken even when the two
    /// are the same device, so a test with no card runs this branch too.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        kv_cache: &mut Option<LayerKv>,
        cache_home: Option<&Device>,
        max_seq_len: usize,
        kv_reserve: usize,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        let projections = self.unbiased_projections(x, lora)?;
        let y = self.attended(
            projections,
            x.device(),
            mask,
            index_pos,
            kv_cache,
            cache_home,
            max_seq_len,
            kv_reserve,
        )?;
        self.output_projection(x, y, lora)
    }

    /// The part of the attention that is one request's own: its heads laid out
    /// and turned to its position, written to its cache and attended, from its
    /// rows of [`Self::unbiased_projections`]' outputs, on `device`. Answers
    /// `[b, seq, n_head * head_dim]` for [`Self::output_projection`]. The ONE
    /// way there for a lone request ([`Self::attend`]) and for each of a stack
    /// of them ([`Self::forward_attn_of_requests`]).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn attended(
        &self,
        (q, kv): (Tensor, Option<(Tensor, Tensor)>),
        device: &Device,
        mask: Option<&Tensor>,
        index_pos: usize,
        kv_cache: &mut Option<LayerKv>,
        cache_home: Option<&Device>,
        max_seq_len: usize,
        kv_reserve: usize,
    ) -> CandleResult<Tensor> {
        let (b_sz, seq_len, _) = q.dims3()?;

        let __shape_t = std::time::Instant::now();
        // K and V straight into a half cache on the card where one launch can,
        // Q made in it too where the kernel takes Q (#366 (5)); otherwise each
        // is prepared here and K and V copied in below.
        #[cfg(feature = "candle-cuda")]
        let (written, q_made) = match (&kv, cache_home) {
            (Some((k, v)), None) => match self.keys_and_values_into_the_cache(
                (&q, k, v),
                (index_pos, seq_len),
                kv_cache,
                device,
                (max_seq_len, kv_reserve),
            )? {
                Some((history, q_made)) => (Some(history), q_made),
                None => (None, None),
            },
            _ => (None, None),
        };
        #[cfg(not(feature = "candle-cuda"))]
        let (written, q_made): (Option<(Tensor, Tensor)>, Option<Tensor>) = (None, None);
        // Qwen 3 and Gemma 3 normalise Q and K per head before RoPE; Gemma 4
        // normalises V. Q made in the cache launch was made as this makes it
        // (bit for bit); a norm after RoPE never takes that launch.
        let q = match q_made {
            Some(q) => q,
            None => self.heads_first(
                q,
                self.attention_bq.as_ref(),
                self.n_head,
                self.head_norm(self.attn_q_norm.as_ref()),
                Some(index_pos),
                b_sz,
                seq_len,
            )?,
        };
        let q = self.scaled_queries(q, index_pos, seq_len)?;
        let kv = kv
            .filter(|_| written.is_none())
            .map(|(k, v)| {
                CandleResult::Ok((
                    self.heads_first(
                        k,
                        self.attention_bk.as_ref(),
                        self.n_kv_head,
                        self.head_norm(self.attn_k_norm.as_ref()),
                        Some(index_pos),
                        b_sz,
                        seq_len,
                    )?,
                    self.heads_first(
                        v,
                        self.attention_bv.as_ref(),
                        self.n_kv_head,
                        if self.v_rms_norm.is_some() {
                            HeadNorm::Values
                        } else {
                            HeadNorm::None
                        },
                        None,
                        b_sz,
                        seq_len,
                    )?,
                ))
            })
            .transpose()?;
        crate::inference::prof::add(P::AttnShape, __shape_t.elapsed().as_nanos() as u64);

        // KV-cache: use pre-allocated KvCache buffers (avoids Tensor::cat per
        // step), cut to the layer's sliding window where it binds. A layer that
        // keeps no cache reads its source's ([`Self::kv_source`]), whose slot
        // the executor handed over as `kv_cache`.
        let (k, v, mirror, window_left, key_origin) = match cache_home {
            None => {
                let (k, v) = match (written, kv) {
                    (Some(history), _) => history,
                    (None, Some((k, v))) => append_to_cache(
                        kv_cache,
                        &k,
                        &v,
                        index_pos,
                        self.kv_storage_on(device),
                        max_seq_len,
                        kv_reserve,
                        self.sliding_window,
                    )?,
                    (None, None) => shared_history(kv_cache, index_pos, seq_len)?,
                };
                // The f16 BSHD mirror, if this cache is maintaining one — lets
                // the CUDA flash arm skip converting the whole history every
                // token. A half cache has none: flash reads it where it lies
                // (`run_attention`).
                let mirror = kv_cache.as_ref().and_then(|c| c.flash_operands());
                let held_from = kv_cache.as_ref().map_or(0, LayerKv::held_from);
                let (k, v, mirror, window_left, key_origin) =
                    self.keys_in_window(seq_len, k, v, mirror, held_from)?;
                let (k, v, mirror) = history_beside_queries((k, v, mirror), device)?;
                (k, v, mirror, window_left, key_origin)
            }
            // The cache stays on its layer's own device: the new rows go down
            // to it, and the history it then holds comes up for the attention.
            // llama.cpp's scheduler does the same for a processor layer it
            // offloads — its K/V write is pinned to the host cache and the
            // cache views are copied to the card (`ggml_backend_sched` pass 5,
            // read at `4b1a27f`). `force_contiguous` copies only the positions
            // written: a view's upload carries its whole buffer. The window is
            // cut BEFORE the copy, so only the positions the layer reads come
            // up. No mirror: the history was just copied.
            Some(home) => {
                let (k, v) = match kv {
                    Some((k, v)) => append_to_cache(
                        kv_cache,
                        &k.to_device(home)?,
                        &v.to_device(home)?,
                        index_pos,
                        self.kv_storage_on(home),
                        max_seq_len,
                        kv_reserve,
                        self.sliding_window,
                    )?,
                    None => shared_history(kv_cache, index_pos, seq_len)?,
                };
                let held_from = kv_cache.as_ref().map_or(0, LayerKv::held_from);
                let (k, v, _, window_left, key_origin) =
                    self.keys_in_window(seq_len, k, v, None, held_from)?;
                let (k, v) = (history_sent_up(&k, device)?, history_sent_up(&v, device)?);
                (k, v, None, window_left, key_origin)
            }
        };

        // Unified attention dispatch: flash (CPU/GPU) or standard matmul fallback.
        // All backends return BHSD (b, n_head, seq, head_dim).
        let y = crate::inference::prof::timed!(
            P::AttnCore,
            run_attention_windowed(
                &q,
                &k,
                &v,
                mask,
                self.n_head,
                self.n_kv_head,
                self.head_dim,
                self.attn_logit_softcap,
                mirror.as_ref().map(|(k, v)| (k, v)),
                window_left,
                key_origin,
                self.attn_sinks.as_ref(),
            )
        )?;

        let attn_out_dim = self.n_head * self.head_dim;
        crate::inference::prof::timed!(
            P::AttnShape,
            y.transpose(1, 2)?.reshape(&[b_sz, seq_len, attn_out_dim])
        )
    }

    /// The attention's output `y`, as far as its gate is `open`: a number for each channel
    /// (Muse Glimmer) or one for each head (LFM3).
    fn opened(&self, y: Tensor, open: Tensor) -> CandleResult<Tensor> {
        if self.head_dim == 1 || open.dim(2)? != self.n_head {
            return y * open;
        }
        let (requests, rows, width) = y.dims3()?;
        y.reshape((requests, rows, self.n_head, self.head_dim))?
            .broadcast_mul(&open.unsqueeze(3)?)?
            .reshape((requests, rows, width))
    }

    /// The attention's output projection of `y` `[b, seq, n_head * head_dim]`:
    /// the gate `x`, the attention's own input, opens ([`Self::attn_gate`]),
    /// `attention_wo`, any adapter's delta, then the output bias
    /// ([`Self::attention_bo`]) — the ONE place both attention paths
    /// ([`Self::attend`], [`Self::forward_attn_of_requests`]) project, so neither
    /// can drop the gate or the bias.
    fn output_projection(
        &self,
        x: &Tensor,
        y: Tensor,
        lora: Option<(&LoraAdapter, usize)>,
    ) -> CandleResult<Tensor> {
        let y = match &self.attn_gate {
            Some(gate) => crate::inference::prof::timed!(P::AttnOut, {
                gate.forward(x)
                    .and_then(|g| candle_nn::ops::sigmoid(&g))
                    .and_then(|open| self.opened(y, open))
            })?,
            None => y,
        };
        let y = &y;
        let mut wo_out = crate::inference::prof::timed!(P::AttnOut, self.attention_wo.forward(y))?;
        if let Some((adapter, abs_layer)) = lora {
            if let Some(lw) = adapter.weights.get(&format!("blk.{abs_layer}.attn_output")) {
                wo_out = crate::model::lora::apply_lora(
                    &wo_out,
                    y,
                    lw,
                    adapter.metadata.alpha,
                    adapter.metadata.rank,
                )
                .map_err(|e| candle_core::Error::Msg(format!("LoRA attn_output: {e}")))?;
            }
        }
        biased(wo_out, self.attention_bo.as_ref())
    }

    /// The attention of several requests whose rows lie end to end in `x`,
    /// `[1, every request's rows, hidden]`: the projections, which read the
    /// layer's weights, once for the stack; each request's own part
    /// ([`Self::attended`]) over its own rows, however many it has and wherever
    /// it stands in its conversation (#790).
    ///
    /// Prior art: vLLM and SGLang hand attention every request's rows end to
    /// end with a table of where each begins; llama.cpp's `llama_batch` is one
    /// list of tokens, each with its sequence and position. Stacked `[requests,
    /// rows, hidden]`, as this was until 2026-12-28, requests had to have as
    /// many rows each, so a check of guesses never shared a pass.
    pub(crate) fn forward_attn_of_requests(
        &self,
        x: &Tensor,
        requests: Vec<RequestInStack<'_, Option<LayerKv>>>,
        max_seq_len: usize,
    ) -> CandleResult<Tensor> {
        fills_the_stack(x, requests.iter().map(|r| &r.rows))?;
        let (q, kv) = self.unbiased_projections(x, None)?;
        let mut each = Vec::with_capacity(requests.len());
        for r in requests {
            let kv = kv
                .as_ref()
                .map(|(k, v)| CandleResult::Ok((rows_of(k, &r.rows)?, rows_of(v, &r.rows)?)))
                .transpose()?;
            each.push(self.attended(
                (rows_of(&q, &r.rows)?, kv),
                x.device(),
                r.mask,
                r.index_pos,
                r.own,
                None,
                max_seq_len,
                r.kv_reserve,
            )?);
        }
        self.output_projection(x, Tensor::cat(&each, 1)?, None)
    }
}

/// One request's place in a stack that holds several requests' rows end to
/// end, `[1, every request's rows, …]`, and what a layer reads and writes for
/// it alone: `own` is its KV cache, or its recurrent state (#790).
pub(crate) struct RequestInStack<'a, Own> {
    pub(crate) rows: std::ops::Range<usize>,
    pub(crate) index_pos: usize,
    pub(crate) own: &'a mut Own,
    /// For its rows alone; `None` where no kernel reads one
    /// (`SplitModel::mask_is_read`) and for a single row.
    pub(crate) mask: Option<&'a Tensor>,
    pub(crate) kv_reserve: usize,
}

/// The rows `rows` of a stack: a view, contiguous where the stack is.
pub(crate) fn rows_of(stack: &Tensor, rows: &std::ops::Range<usize>) -> CandleResult<Tensor> {
    stack.narrow(1, rows.start, rows.len())
}

/// Refuses a stack its requests do not fill one after another: a row nobody
/// owns, or one read as another conversation's, is a caller's mistake.
fn fills_the_stack<'a>(
    x: &Tensor,
    rows: impl Iterator<Item = &'a std::ops::Range<usize>>,
) -> CandleResult<()> {
    let (one, stacked, _) = x.dims3()?;
    let mut at = 0;
    for r in rows {
        if r.start != at || r.is_empty() {
            candle_core::bail!("a request's rows {r:?} in a stack filled to {at}");
        }
        at = r.end;
    }
    if one != 1 || at != stacked {
        candle_core::bail!("requests of {at} rows in a stack of {one} x {stacked}");
    }
    Ok(())
}

#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // run by the card build only
mod answer_team;
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // run by the card build only
pub(crate) mod bank_answers;
pub(crate) mod inkling2;
mod key_index;
pub(crate) mod moe_bank;
pub(crate) mod moe_card;
pub(crate) mod prompt_card_hold;
mod qwen35;
pub(crate) mod short_conv;
pub(crate) use key_index::{IndexShape, KeyIndex};
#[cfg(all(test, feature = "candle-cuda"))]
pub(crate) use qwen35::DELTA_RULE_PTX;
pub(crate) use qwen35::{
    rows_in_order, GroupedValueHeads, InputProjections, KernelOrder, ValueHeadOrder,
};

/// Flow stores grown this process, a layer each (`qwen35::FlowRows::make_room`):
/// the pace probe's evidence that a store's freed slots were written again.
#[cfg(all(test, feature = "candle-cuda"))]
pub(crate) fn flow_store_growths() -> u64 {
    qwen35::flow_store_growths()
}

#[cfg(test)]
mod batched_attention_tests {
    //! `forward_attn_of_requests` must be numerically identical to looping
    //! `forward_attn`, or a node serving several users quietly answers them
    //! differently from a node serving one.

    use super::*;
    use candle_core::quantized::GgmlDType;

    /// How far a batched attention output may sit from the same rows run one
    /// at a time: 1e-5, plus two half-precision steps of the output's scale.
    /// The processor keeps its cache in half precision (`kv_storage`), and a
    /// batched projection may differ from a one-row one in its last f32 bit —
    /// on ARM, `gemm` multiplies one row and several with different kernels
    /// (`docs/invariants/inference.md` § "A test across forward widths is
    /// exact only where every matmul is") — which can round a cached key or
    /// value to the next half step. CI's macOS job read 1.3e-5 where outputs
    /// peak near 0.04, against 0 to 5e-9 on x86 (2026-12-12): a half step,
    /// never an f32 rounding. llama.cpp's backend tests loosen their bound for
    /// a case holding halves the same way (`test-backend-ops.cpp`
    /// `max_nmse_err`, PR 22976). A wrong mask, position or row is off by the
    /// output itself.
    fn through_the_half_cache(want: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        1e-5 + scale / 512.0
    }

    fn qmm(in_d: usize, out_d: usize, dev: &Device) -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), dev).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::F32).unwrap()).unwrap()
    }

    fn rms(dim: usize, dev: &Device) -> RmsNorm {
        let w = Tensor::ones((dim,), DType::F32, dev).unwrap();
        RmsNorm::from_qtensor(QTensor::quantize(&w, GgmlDType::F32).unwrap(), 1e-6).unwrap()
    }

    /// Minimal dense layer, enough to exercise attention on both paths.
    fn test_layer_weights(
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        dev: &Device,
    ) -> LayerWeights {
        test_layer_weights_rope(n_head, n_kv_head, head_dim, head_dim, dev)
    }

    /// The same layer with an explicit rotary width. `rope_dim < head_dim` is
    /// partial RoPE — Phi-4-mini (head_dim 128, rope_dim 96), GLM-4, Qwen 3.5.
    fn test_layer_weights_rope(
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        rope_dim: usize,
        dev: &Device,
    ) -> LayerWeights {
        let hidden = n_head * head_dim;
        let kv_dim = n_kv_head * head_dim;
        // Real RoPE tables are not needed for an equivalence test — both paths
        // consume the same ones. Shapes must be right: `apply_rotary_emb`
        // narrows dim 0 by index_pos and candle's rope wants (seq, rope_dim/2).
        let cos = Tensor::ones((128usize, rope_dim / 2), DType::F32, dev).unwrap();
        let sin = Tensor::zeros((128usize, rope_dim / 2), DType::F32, dev).unwrap();
        LayerWeights {
            attention_wq: qmm(hidden, hidden, dev),
            attention_wk: Some(qmm(hidden, kv_dim, dev)),
            attention_wv: Some(qmm(hidden, kv_dim, dev)),
            attention_wo: qmm(hidden, hidden, dev),
            attention_bq: None,
            attention_bk: None,
            attention_bv: None,
            attention_bo: None,
            attn_gate: None,
            attn_sinks: None,
            attention_norm: rms(hidden, dev),
            attn_q_norm: None,
            attn_k_norm: None,
            ffn: FfnVariant::Dense(Mlp {
                ffn_gate: Some(qmm(hidden, hidden * 2, dev)),
                ffn_down: qmm(hidden * 2, hidden, dev),
                ffn_up: qmm(hidden, hidden * 2, dev),
                activation: Activation::SiLU,
            }),
            ffn_norm: rms(hidden, dev),
            post_attention_norm: None,
            post_ffw_norm: None,
            n_head,
            n_kv_head,
            head_dim,
            cos,
            sin,
            use_rope_contiguous: true,
            attn_logit_softcap: None,
            rope_dim,
            skip_rope: false,
            qk_rms_norm_after_rope: None,
            sliding_window: None,
            query_scale: None,
            v_rms_norm: None,
            output_scale: None,
            per_layer_embedding: None,
            kv_source: None,
        }
    }

    /// Both output projections of every dense layer are marked for an f32
    /// accumulator, and a quantized weight someone else also holds is counted
    /// as missed — never silently left on f16 (FUTURE_WORK #147).
    #[test]
    fn every_dense_layers_output_projections_are_marked_for_an_f32_accumulator() {
        let dev = Device::Cpu;
        let mut layers = vec![
            LayerVariant::Dense(test_layer_weights(2, 1, 32, &dev)),
            LayerVariant::Dense(test_layer_weights(2, 1, 32, &dev)),
        ];
        assert_eq!(accumulate_output_projections_in_f32(&mut layers), (4, 0));

        let w = Tensor::randn(0f32, 0.02, (64, 64), &dev).unwrap();
        let shared = std::sync::Arc::new(QTensor::quantize(&w, GgmlDType::Q8_0).unwrap());
        let mut layer = test_layer_weights(2, 1, 32, &dev);
        layer.attention_wo = QMatMul::from_arc(shared.clone()).unwrap();
        let mut layers = vec![LayerVariant::Dense(layer)];
        assert_eq!(accumulate_output_projections_in_f32(&mut layers), (1, 1));
    }

    /// Hunyuan turns a head by its position and THEN norms and weighs it, where Qwen 3 norms and
    /// weighs it first: queries and keys, for one conversation and for a batch.
    #[test]
    fn a_head_normed_after_it_is_turned_is_weighted_where_it_then_stands() {
        let dev = Device::Cpu;
        let (rows, width) = (5, 32);
        let mut last = test_layer_weights(2, 1, width, &dev);
        let angle = |at: usize, pair: usize| at as f32 / 50f32.powf(2.0 * pair as f32 / 32.0);
        let angles = (0..128).flat_map(|at| (0..width / 2).map(move |pair| angle(at, pair)));
        let angles = Tensor::from_iter(angles, &dev).unwrap();
        let angles = angles.reshape((128, width / 2)).unwrap();
        (last.cos, last.sin) = (angles.cos().unwrap(), angles.sin().unwrap());
        let weights = Tensor::randn(1f32, 0.4, (width,), &dev).unwrap();
        let norm = |w: &Tensor| {
            let w = QTensor::quantize(w, GgmlDType::F32).unwrap();
            RmsNorm::from_qtensor(w, 1e-5).unwrap()
        };
        last.attn_q_norm = Some(norm(&weights));
        last.attn_k_norm = Some(norm(&weights));
        last.qk_rms_norm_after_rope = Some(AfterRope::Weighted);
        let mut first = last.clone();
        first.qk_rms_norm_after_rope = None;
        let furthest = |got: &Tensor, want: &Tensor| {
            let off = (got - want).unwrap().abs().unwrap().max_all().unwrap();
            off.to_scalar::<f32>().unwrap()
        };

        let lin = Tensor::randn(0f32, 2.0, (1, rows, 2 * width), &dev).unwrap();
        let heads = |lw: &LayerWeights| {
            let norm = lw.head_norm(lw.attn_q_norm.as_ref());
            lw.heads_first(lin.clone(), None, 2, norm, Some(3), 1, rows)
                .unwrap()
        };
        let split = lin.reshape((1, rows, 2, width)).unwrap();
        let split = split.transpose(1, 2).unwrap().contiguous().unwrap();
        let turned = last.apply_rotary_emb(&split, 3).unwrap();
        let want = norm(&weights).forward(&turned).unwrap();
        assert!(furthest(&heads(&last), &want) < 1e-5);
        assert!(
            furthest(&heads(&first), &want) > 0.05,
            "the order is no matter"
        );

        // The same rows beside each other answer as the one conversation does.
        let x = Tensor::randn(0f32, 1.0, (1, 1, 2 * width), &dev).unwrap();
        let alone = |lw: &LayerWeights| {
            lw.forward_attn(&x, None, 0, &mut None, 64, 0, None)
                .unwrap()
        };
        let both = Tensor::cat(&[&x, &x], 0).unwrap();
        let both = in_one_stack(&last, &both, &[0, 0], &mut [None, None], 64).unwrap();
        assert!(furthest(&both.narrow(0, 1, 1).unwrap(), &alone(&last)) < 1e-5);
    }

    /// gpt-oss's `attn_output.bias` is added after the output projection on
    /// BOTH attention paths ([`LayerWeights::output_projection`]): each output
    /// is the unbiased one plus the bias, bit for bit.
    #[test]
    fn an_attention_output_bias_is_added_on_both_paths() {
        let dev = Device::Cpu;
        let plain = test_layer_weights(2, 1, 32, &dev);
        let bo = Tensor::randn(0f32, 1.0, (64,), &dev).unwrap();
        let mut with = plain.clone();
        with.attention_bo = Some(bo.clone());
        let plus_bias = |t: &Tensor| t.broadcast_add(&bo).unwrap().to_vec3::<f32>().unwrap();

        let x = Tensor::randn(0f32, 1.0, (1, 3, 64), &dev).unwrap();
        let single = |lw: &LayerWeights| {
            let mut cache = None;
            lw.forward_attn(&x, None, 0, &mut cache, 64, 0, None)
                .unwrap()
        };
        let got = single(&with).to_vec3::<f32>().unwrap();
        assert_eq!(got, plus_bias(&single(&plain)), "one request");

        let xb = Tensor::randn(0f32, 1.0, (2, 1, 64), &dev).unwrap();
        let batched =
            |lw: &LayerWeights| in_one_stack(lw, &xb, &[0, 0], &mut [None, None], 64).unwrap();
        let got = batched(&with).to_vec3::<f32>().unwrap();
        assert_eq!(got, plus_bias(&batched(&plain)), "a batch");
    }

    /// Muse Glimmer's gate: the sigmoid of a projection of the layer's INPUT
    /// multiplies the attention's output before `attention_wo`, for one
    /// conversation and for a batch — and it is one of the projections a
    /// processor-held layer takes to a card.
    #[test]
    fn a_gate_opens_the_attentions_output_before_its_projection() {
        let dev = Device::Cpu;
        // `attention_wo` the identity, so an ungated layer's output is what
        // the gate multiplies.
        let mut open = test_layer_weights(2, 1, 32, &dev);
        let eye = Tensor::eye(64, DType::F32, &dev).unwrap();
        open.attention_wo =
            QMatMul::from_qtensor(QTensor::quantize(&eye, GgmlDType::F32).unwrap()).unwrap();
        let mut gated = open.clone();
        gated.attn_gate = Some(qmm(64, 64, &dev));
        let gate = |x: &Tensor| {
            candle_nn::ops::sigmoid(
                &(gated.attn_gate.as_ref().unwrap().forward(x).unwrap() * 1.0).unwrap(),
            )
            .unwrap()
        };
        let close = |got: &Tensor, want: &Tensor| {
            let off = (got - want).unwrap().abs().unwrap().max_all().unwrap();
            assert!(off.to_scalar::<f32>().unwrap() < 1e-6, "{off}");
        };
        let x = Tensor::randn(0f32, 1.0, (1, 5, 64), &dev).unwrap();
        let one = |lw: &LayerWeights| {
            lw.forward_attn(&x, None, 0, &mut None, 64, 0, None)
                .unwrap()
        };
        close(&one(&gated), &(one(&open) * gate(&x)).unwrap());

        let xb = Tensor::randn(0f32, 1.0, (2, 1, 64), &dev).unwrap();
        let batch =
            |lw: &LayerWeights| in_one_stack(lw, &xb, &[0, 0], &mut [None, None], 64).unwrap();
        close(&batch(&gated), &(batch(&open) * gate(&xb)).unwrap());

        // One number a head (LFM3) opens all of that head's channels.
        let mut by_head = open.clone();
        by_head.attn_gate = Some(qmm(64, 2, &dev));
        let opened = by_head.attn_gate.as_ref().unwrap().forward(&x).unwrap();
        let opened = candle_nn::ops::sigmoid(&opened).unwrap();
        let of_head = |h: usize| opened.narrow(2, h, 1).unwrap().repeat((1, 1, 32)).unwrap();
        let opened = Tensor::cat(&[of_head(0), of_head(1)], 2).unwrap();
        close(&one(&by_head), &(one(&open) * opened).unwrap());

        let count = |lw: LayerWeights| LayerVariant::Dense(lw).projections_mut().len();
        assert_eq!(count(gated.clone()), count(open.clone()) + 1);
    }

    /// A layer with attention sinks (gpt-oss) is never flash's, so a forward
    /// builds its mask (`SplitModel::mask_is_read`).
    #[test]
    fn a_layer_with_sinks_is_never_flashs() {
        let dev = Device::Cpu;
        let mut lw = test_layer_weights(2, 1, 32, &dev);
        assert!(LayerVariant::Dense(lw.clone()).flash_may_attend());
        lw.attn_sinks = Some(AttentionSinks::new(vec![0.0; lw.n_head], &dev).unwrap());
        assert!(!LayerVariant::Dense(lw).flash_may_attend());
    }

    /// A model whose rotary width is narrower than its head dimension must
    /// still be able to write K into its KV cache.
    ///
    /// Phi-4-mini is the reported case — head_dim 128, rope_dim 96, so every
    /// request died at the first layer with `slice-set only supports
    /// contiguous tensors`. Phi-3.5, which serves fine, is head_dim 96 /
    /// rope_dim 96 and never takes this branch; that pair is the whole
    /// difference, not the GQA the two models also differ in.
    ///
    /// Asserted on `forward_attn` rather than on the helper alone because the
    /// cache write is what actually failed, and on the batched path too — it
    /// ropes AFTER narrowing a row out when the rows sit at different
    /// positions, which is the same defect reached by another route.
    #[test]
    fn partial_rope_answers_with_a_k_the_cache_can_write() {
        let dev = Device::Cpu;
        let (n_head, n_kv_head, head_dim, rope_dim) = (4usize, 2, 8, 6);
        let hidden = n_head * head_dim;
        let lw = test_layer_weights_rope(n_head, n_kv_head, head_dim, rope_dim, &dev);

        // The invariant itself: what RoPE answers with is writable.
        let heads = Tensor::randn(0f32, 1., (1usize, n_kv_head, 3usize, head_dim), &dev).unwrap();
        let roped = lw.apply_rotary_emb(&heads, 0).unwrap();
        assert_eq!(roped.dims(), heads.dims());
        assert!(
            roped.is_contiguous(),
            "partial RoPE answered with a view the KV cache cannot slice_set"
        );

        // Prompt then decode, through the cache, on the single-request path.
        let mut cache: Option<LayerKv> = None;
        let x = Tensor::randn(0f32, 1., (1usize, 3usize, hidden), &dev).unwrap();
        lw.forward_attn(&x, None, 0, &mut cache, 64, 0, None)
            .expect("partial-RoPE prefill must reach the KV cache");
        let x1 = Tensor::randn(0f32, 1., (1usize, 1usize, hidden), &dev).unwrap();
        lw.forward_attn(&x1, None, 3, &mut cache, 64, 0, None)
            .expect("partial-RoPE decode must reach the KV cache");

        // The batched path ropes per row when the rows disagree on position.
        let xb = Tensor::randn(0f32, 1., (2usize, 1usize, hidden), &dev).unwrap();
        in_one_stack(&lw, &xb, &[0, 5], &mut [None, None], 64)
            .expect("partial-RoPE batched decode at mixed positions");
    }

    /// The 8-bit cache (#606) is a processor's only where its switch is on —
    /// and only at a head width of whole 32-value blocks; MLA and a card never
    /// keep it.
    #[test]
    fn only_a_processor_under_its_switch_keeps_the_8bit_cache() {
        let std = KvAttention::Standard;
        assert_ne!(
            kv_storage(false, std, 32, 8, 128),
            KvStorage::Q8,
            "off unless asked"
        );
        let _on = cache_kept_8bit();
        let want = if kv_half_on_processor_enabled() {
            KvStorage::Q8
        } else {
            KvStorage::F32
        };
        assert_eq!(kv_storage(false, std, 32, 8, 128), want);
        assert_eq!(kv_storage(false, std, 32, 8, 64), want);
        assert_ne!(
            kv_storage(false, std, 32, 8, 80),
            KvStorage::Q8,
            "80 is no whole number of blocks"
        );
        assert_eq!(
            kv_storage(false, KvAttention::Mla, 32, 8, 128),
            KvStorage::F32
        );
        assert_ne!(kv_storage(true, std, 32, 8, 128), KvStorage::Q8);
    }

    /// A kernel's decline — here a mask that differs by head — reaches the
    /// matmul path, which reads an 8-bit cache as the values its rows hold
    /// (#606, `kv_write::values_of`): the answer it gives handed those values,
    /// never its bytes read as numbers.
    #[test]
    fn the_matmul_path_reads_an_8bit_cache_as_its_values() {
        use crate::inference::split::kv_write::values_of;
        let dev = Device::Cpu;
        // As many KV heads as query heads: the matmul path groups none, so a
        // mask of its own per head applies there, and the kernels decline it.
        let (n_head, n_kv_head, d, s, q_len) = (2usize, 2usize, 64usize, 40usize, 3usize);
        let q = Tensor::randn(0f32, 1., (1, n_head, q_len, d), &dev).unwrap();
        let rows = |_| {
            let t = Tensor::randn(0f32, 1., (1, n_kv_head, s, d), &dev).unwrap();
            crate::inference::decode_attn::q8_cache_of(&t)
                .unwrap()
                .unwrap()
        };
        let (k8, v8) = (rows(0), rows(1));
        let mask = Tensor::zeros((1, n_head, q_len, s), DType::F32, &dev).unwrap();
        let read = |k: &Tensor, v: &Tensor| {
            standard_attention(&q, k, v, Some(&mask), d, n_head, n_kv_head, None, 0, None)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (kv, vv) = (
            values_of(&k8, DType::F32).unwrap(),
            values_of(&v8, DType::F32).unwrap(),
        );
        assert_eq!(read(&k8, &v8), read(&kv, &vv));
    }

    /// A layer's prompt and its decode steps under the switch keep an 8-bit
    /// cache and the processor kernels read it in place (#606) — the answer
    /// within the 8-bit cache's rounding of the half cache's.
    #[test]
    fn a_layer_under_the_switch_attends_its_8bit_cache_in_place() {
        if !kv_half_on_processor_enabled() {
            return; // no half cache here, so no 8-bit cache either
        }
        let dev = Device::Cpu;
        let (n_head, n_kv_head, head_dim) = (4usize, 2, 64);
        let hidden = n_head * head_dim;
        let lw = test_layer_weights(n_head, n_kv_head, head_dim, &dev);
        let prompt = Tensor::randn(0f32, 1., (1usize, 6usize, hidden), &dev).unwrap();
        let steps: Vec<Tensor> = (0..3)
            .map(|_| Tensor::randn(0f32, 1., (1usize, 1usize, hidden), &dev).unwrap())
            .collect();
        let run = |eight_bit: bool| {
            let _on = eight_bit.then(cache_kept_8bit);
            let mut cache: Option<LayerKv> = None;
            let mut out = vec![lw
                .forward_attn(&prompt, None, 0, &mut cache, 64, 0, None)
                .unwrap()];
            for (i, x) in steps.iter().enumerate() {
                out.push(
                    lw.forward_attn(x, None, 6 + i, &mut cache, 64, 0, None)
                        .unwrap(),
                );
            }
            let held = cache.unwrap().k().unwrap().unwrap().dtype();
            (Tensor::cat(&out, 1).unwrap(), held)
        };
        let read_before = crate::inference::decode_attn::q8_planes_read();
        let (eight, held) = run(true);
        assert_eq!(held, DType::U8, "the cache keeps 8-bit rows");
        assert!(
            crate::inference::decode_attn::q8_planes_read() >= read_before + 8,
            "the kernels read the 8-bit planes: a prompt and three steps, K and V"
        );
        let (half, held) = run(false);
        assert_eq!(held, DType::F16);
        let gap = (eight - &half).unwrap().abs().unwrap().max_all().unwrap();
        let scale = half.abs().unwrap().max_all().unwrap();
        let (gap, scale) = (
            gap.to_scalar::<f32>().unwrap(),
            scale.to_scalar::<f32>().unwrap(),
        );
        assert!(
            gap > 0.0,
            "precondition: 8-bit rows round differently from halves"
        );
        assert!(gap < scale * 0.05, "{gap} against outputs up to {scale}");
    }

    /// `x` `[requests, rows, hidden]` through `lw` as one stack, each request
    /// at its own position over its own cache; answered as `x` is laid out.
    fn in_one_stack(
        lw: &LayerWeights,
        x: &Tensor,
        positions: &[usize],
        caches: &mut [Option<LayerKv>],
        max_seq_len: usize,
    ) -> CandleResult<Tensor> {
        let (requests, rows, hidden) = x.dims3()?;
        let own = caches
            .iter_mut()
            .zip(positions)
            .enumerate()
            .map(|(i, (own, &index_pos))| RequestInStack {
                rows: i * rows..(i + 1) * rows,
                index_pos,
                own,
                mask: None,
                kv_reserve: 0,
            })
            .collect();
        lw.forward_attn_of_requests(&x.reshape((1, requests * rows, hidden))?, own, max_seq_len)?
            .reshape((requests, rows, hidden))
    }

    /// Batching the weight-shared projections must change speed and nothing
    /// else. Compares a 3-request batch against three separate calls, with
    /// each side given its own fresh caches.
    #[test]
    fn batched_attention_matches_per_request() {
        let dev = Device::Cpu;
        let (n_head, n_kv_head, head_dim) = (4usize, 2, 8);
        let hidden = n_head * head_dim;
        let lw = test_layer_weights(n_head, n_kv_head, head_dim, &dev);

        for (batch, seq_len, index_pos) in [(3usize, 1usize, 0usize), (2, 1, 5), (3, 4, 0)] {
            let x = Tensor::randn(0f32, 1., (batch, seq_len, hidden), &dev).unwrap();
            let max_seq = 64;

            // Batched.
            let mut owned: Vec<Option<LayerKv>> = (0..batch).map(|_| None).collect();
            let got = in_one_stack(&lw, &x, &vec![index_pos; batch], &mut owned, max_seq)
                .expect("batched attention");

            // One request at a time, each with its own cache.
            let mut rows = Vec::with_capacity(batch);
            for i in 0..batch {
                let xi = x.narrow(0, i, 1).unwrap().contiguous().unwrap();
                let mut c: Option<LayerKv> = None;
                rows.push(
                    lw.forward_attn(&xi, None, index_pos, &mut c, max_seq, 0, None)
                        .expect("per-request attention"),
                );
            }
            let want = Tensor::cat(&rows, 0).unwrap();

            assert_eq!(got.dims(), want.dims(), "batch={batch} seq={seq_len}");
            let a = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let b = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < through_the_half_cache(&b),
                "batch={batch} seq={seq_len} pos={index_pos}: max abs diff {worst} between \
                 batched and per-request attention"
            );
        }
    }

    /// **The case that makes batching reachable at all.** Concurrent chats sit
    /// at different positions in their own conversations, and requiring a
    /// common position meant the batched path was essentially never taken —
    /// measured on a real node as 0 batched forwards against 156 sequential.
    ///
    /// With mixed positions, RoPE is applied per row while everything else
    /// stays batched. The result must still equal running each request on its
    /// own, or concurrent users get different answers from solitary ones.
    #[test]
    fn batched_attention_matches_per_request_at_mixed_positions() {
        let dev = Device::Cpu;
        let (n_head, n_kv_head, head_dim) = (4usize, 2, 8);
        let hidden = n_head * head_dim;
        let lw = test_layer_weights(n_head, n_kv_head, head_dim, &dev);
        let positions = vec![0usize, 7, 23, 4];
        let batch = positions.len();
        let x = Tensor::randn(0f32, 1., (batch, 1usize, hidden), &dev).unwrap();
        let max_seq = 64;

        let mut owned: Vec<Option<LayerKv>> = (0..batch).map(|_| None).collect();
        let got = in_one_stack(&lw, &x, &positions, &mut owned, max_seq)
            .expect("mixed-position batched attention");

        let mut rows = Vec::with_capacity(batch);
        for (i, pos) in positions.iter().enumerate() {
            let xi = x.narrow(0, i, 1).unwrap().contiguous().unwrap();
            let mut c: Option<LayerKv> = None;
            rows.push(
                lw.forward_attn(&xi, None, *pos, &mut c, max_seq, 0, None)
                    .expect("per-request attention"),
            );
        }
        let want = Tensor::cat(&rows, 0).unwrap();

        let a = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < through_the_half_cache(&b),
            "mixed positions {positions:?}: max abs diff {worst} between batched and \
             per-request attention — concurrent users would get different answers"
        );
    }

    /// **The shape production actually has, and the one the tests above miss.**
    ///
    /// Every other batched test starts each slot from an empty cache, so all
    /// of them share a KV length of 0 — which is the one thing concurrent
    /// conversations never do. Four people mid-chat have four different
    /// histories, and `forward_batch` gates on exactly that (`kv_offset_
    /// homogeneous`). That gate was the binding one: relaxing the position
    /// gate alone changed nothing measurable, because every concurrent decode
    /// still fell out here.
    ///
    /// So this fills each slot to a DIFFERENT length first, then takes one
    /// batched decode step. Attention has no mask at `seq_len == 1` and each
    /// slot attends to its own cache, which is why differing lengths are safe
    /// — this asserts that rather than assuming it.
    #[test]
    fn batched_decode_matches_per_request_with_different_history_lengths() {
        let dev = Device::Cpu;
        let (n_head, n_kv_head, head_dim) = (4usize, 2, 8);
        let hidden = n_head * head_dim;
        let lw = test_layer_weights(n_head, n_kv_head, head_dim, &dev);
        // Four conversations of genuinely different lengths.
        let histories = [3usize, 11, 1, 19];
        let batch = histories.len();
        let max_seq = 64;

        // Warm each slot to its own length, one token at a time, exactly as a
        // real conversation arrives. Both sides are fed the SAME draw at each
        // step, so the only difference under test is batched-vs-sequential.
        let mut batched_caches: Vec<Option<LayerKv>> = (0..batch).map(|_| None).collect();
        let mut solo_caches: Vec<Option<LayerKv>> = (0..batch).map(|_| None).collect();
        for (i, &len) in histories.iter().enumerate() {
            for pos in 0..len {
                let t = Tensor::randn(0f32, 1., (1usize, 1usize, hidden), &dev).unwrap();
                lw.forward_attn(&t, None, pos, &mut batched_caches[i], max_seq, 0, None)
                    .expect("warm batched side");
                lw.forward_attn(&t, None, pos, &mut solo_caches[i], max_seq, 0, None)
                    .expect("warm solo side");
            }
        }

        // Sanity: the caches really are at different lengths, or this test is
        // silently re-testing the homogeneous case.
        let lens: Vec<usize> = batched_caches
            .iter()
            .map(|c| c.as_ref().map(|c| c.current_seq_len()).unwrap_or(0))
            .collect();
        assert_eq!(
            lens,
            histories.to_vec(),
            "cache lengths must actually differ"
        );

        // One decode step: each slot at its own next position.
        let positions: Vec<usize> = histories.to_vec();
        let x = Tensor::randn(0f32, 1., (batch, 1usize, hidden), &dev).unwrap();

        let got = in_one_stack(&lw, &x, &positions, &mut batched_caches, max_seq)
            .expect("batched decode over unequal histories");

        let mut rows = Vec::with_capacity(batch);
        for (i, pos) in positions.iter().enumerate() {
            let xi = x.narrow(0, i, 1).unwrap().contiguous().unwrap();
            rows.push(
                lw.forward_attn(&xi, None, *pos, &mut solo_caches[i], max_seq, 0, None)
                    .expect("solo decode"),
            );
        }
        let want = Tensor::cat(&rows, 0).unwrap();

        let a = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < through_the_half_cache(&b),
            "histories {histories:?}: max abs diff {worst} — batching people with \
             different conversation lengths changed their answers"
        );
    }

    /// A stack its requests do not fill one after another is refused: a row
    /// would be nobody's, or be written to another conversation's cache.
    #[test]
    fn a_stack_its_requests_do_not_fill_is_refused() {
        let dev = Device::Cpu;
        let lw = test_layer_weights(4, 2, 8, &dev);
        let x = Tensor::randn(0f32, 1., (1usize, 3usize, 32usize), &dev).unwrap();
        let attend = |rows: &[std::ops::Range<usize>]| {
            let mut owned: Vec<Option<LayerKv>> = rows.iter().map(|_| None).collect();
            let requests = owned
                .iter_mut()
                .zip(rows)
                .map(|(own, rows)| RequestInStack {
                    rows: rows.clone(),
                    index_pos: 0,
                    own,
                    mask: None,
                    kv_reserve: 0,
                })
                .collect();
            lw.forward_attn_of_requests(&x, requests, 64)
        };
        assert!(attend(&[0..1, 1..3]).is_ok());
        for wrong in [
            &[0..1, 1..2][..],
            &[0..2, 1..3],
            &[0..1, 1..1, 1..3],
            &[0..1, 1..4],
        ] {
            assert!(attend(wrong).is_err(), "{wrong:?}");
        }
    }

    /// A projection of `dtype` from `in_d` to `out_d`: a real quantized weight
    /// (an F32 one is kept dequantized, and is never joined).
    fn quantized(in_d: usize, out_d: usize, dtype: GgmlDType, dev: &Device) -> QMatMul {
        let w = Tensor::randn(0f32, 0.05, (out_d, in_d), dev).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, dtype).unwrap()).unwrap()
    }

    /// [`test_layer_weights`] with Q8_0 Q, K, V, gate and up.
    fn quantized_layer(dev: &Device) -> LayerWeights {
        let (n_head, n_kv_head, head_dim) = (4, 2, 32);
        let (hidden, kv_dim) = (n_head * head_dim, n_kv_head * head_dim);
        let mut lw = test_layer_weights(n_head, n_kv_head, head_dim, dev);
        lw.attention_wq = quantized(hidden, hidden, GgmlDType::Q8_0, dev);
        lw.attention_wk = Some(quantized(hidden, kv_dim, GgmlDType::Q8_0, dev));
        lw.attention_wv = Some(quantized(hidden, kv_dim, GgmlDType::Q8_0, dev));
        lw.ffn = FfnVariant::Dense(Mlp {
            ffn_gate: Some(quantized(hidden, hidden * 2, GgmlDType::Q8_0, dev)),
            ffn_down: qmm(hidden * 2, hidden, dev),
            ffn_up: quantized(hidden, hidden * 2, GgmlDType::Q8_0, dev),
            activation: Activation::SiLU,
        });
        lw
    }

    /// Joining Q|K|V and gate|up changes no layer's output, bit for bit: a
    /// prompt of several rows (each slice copied out) and a decoded row after
    /// it (each slice a view of the one product), through attention with its
    /// cache and through the feed-forward. And the join really happened.
    #[test]
    fn joining_the_projections_that_read_one_activation_keeps_every_output_bit_for_bit() {
        let dev = Device::Cpu;
        let apart = quantized_layer(&dev);
        let mut layers = vec![LayerVariant::Dense(apart.clone())];
        let joined = merge_projections_sharing_an_input(&mut layers, true);
        assert_eq!(
            joined,
            ProjectionsJoined {
                attention: 1,
                feed_forward: 1,
                refused: 0,
                attention_read_as_one: 0,
                feed_forward_read_as_one: 0
            }
        );
        let LayerVariant::Dense(together) = layers.remove(0) else {
            unreachable!("a dense layer stays dense")
        };
        assert!(
            matches!(
                together.attention_wk.as_ref().expect("K is kept").inner,
                QMatMulInner::FusedSlice {
                    offset: 128,
                    len: 64,
                    ..
                }
            ),
            "K is the joined weight's rows after Q's"
        );

        let prompt = Tensor::randn(0f32, 1.0, (1, 5, 128), &dev).unwrap();
        let step = Tensor::randn(0f32, 1.0, (1, 1, 128), &dev).unwrap();
        let run = |lw: &LayerWeights| {
            let mut cache = None;
            let a = lw
                .forward_attn(&prompt, None, 0, &mut cache, 64, 0, None)
                .unwrap();
            let b = lw
                .forward_attn(&step, None, 5, &mut cache, 64, 0, None)
                .unwrap();
            let f = lw.ffn.forward(&prompt, &prompt, None).unwrap();
            let g = lw.ffn.forward(&step, &step, None).unwrap();
            [a, b, f, g].map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
        };
        assert_eq!(run(&together), run(&apart));
    }

    /// [`joining_the_projections_that_read_one_activation_keeps_every_output_bit_for_bit`]
    /// on a card, where each share of the joined product stays a VIEW read in
    /// place (`fast_math::RowView`: `heads_first` for Q and K, its copy for a
    /// V with neither bias nor rotation, the strided `silu_mul`): a decoded
    /// row, a tree-sized forward and a prompt the tensor-core kernels take.
    ///
    /// ⚠ Needs a card: `cargo test --features candle-cuda --lib
    /// joined_layer_on_the_card -- --nocapture`, and no SKIPPED line.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_joined_layer_on_the_card_reads_its_shares_in_place_bit_for_bit() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED joined layer on the card: no CUDA device ({e})");
                return;
            }
        };
        let apart = quantized_layer(&dev);
        let mut layers = vec![LayerVariant::Dense(apart.clone())];
        let joined = merge_projections_sharing_an_input(&mut layers, true);
        assert_eq!(
            (joined.attention, joined.feed_forward, joined.refused),
            (1, 1, 0)
        );
        let LayerVariant::Dense(together) = layers.remove(0) else {
            unreachable!("a dense layer stays dense")
        };
        for rows in [1usize, 5, 24] {
            let prompt = Tensor::randn(0f32, 1.0, (1, rows, 128), &dev).unwrap();
            let step = Tensor::randn(0f32, 1.0, (1, 1, 128), &dev).unwrap();
            let run = |lw: &LayerWeights| {
                let mut cache = None;
                let a = lw
                    .forward_attn(&prompt, None, 0, &mut cache, 64, 0, None)
                    .unwrap();
                let b = lw
                    .forward_attn(&step, None, rows, &mut cache, 64, 0, None)
                    .unwrap();
                let f = lw.ffn.forward(&prompt, &prompt, None).unwrap();
                let g = lw.ffn.forward(&step, &step, None).unwrap();
                [a, b, f, g].map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            };
            let (got, want) = (run(&together), run(&apart));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let differ = g
                    .iter()
                    .zip(w)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "{rows} rows, output {i}: {differ} of {} differ",
                    g.len()
                );
            }
        }
    }

    /// What cannot be one weight stays apart: a V that IS the layer's K
    /// (Gemma 4's global layers — joined, the weight would be held twice), Q,
    /// K and V of different types (a Q4_K_M file's Q6_K V), a layer reading
    /// another's cache (it multiplies Q alone), a dequantized weight.
    #[test]
    fn projections_that_cannot_be_one_weight_are_kept_apart() {
        let dev = Device::Cpu;
        let mut value_is_key = quantized_layer(&dev);
        value_is_key.attention_wv = value_is_key.attention_wk.clone();
        let mut mixed = quantized_layer(&dev);
        mixed.attention_wv = Some(quantized(128, 64, GgmlDType::Q4_0, &dev));
        let mut shared_cache = quantized_layer(&dev);
        shared_cache.kv_source = Some(0);
        let mut dense_gate = quantized_layer(&dev);
        if let FfnVariant::Dense(m) = &mut dense_gate.ffn {
            m.ffn_gate = Some(qmm(128, 256, &dev));
        }
        for (what, lw, want) in [
            ("V is K", value_is_key, (0, 1)),
            ("mixed types", mixed, (0, 1)),
            ("another's cache", shared_cache, (0, 1)),
            ("a dequantized gate", dense_gate, (1, 0)),
        ] {
            let mut layers = vec![LayerVariant::Dense(lw)];
            let j = merge_projections_sharing_an_input(&mut layers, true);
            assert_eq!((j.attention, j.feed_forward), want, "{what}");
        }
    }

    /// On the processor a feed-forward joins gate and up only when its switch
    /// says so (`ffn_joins_on_the_processor`, the A/B); its Q|K|V joins either way.
    #[test]
    fn a_processor_joins_gate_and_up_only_when_its_switch_says() {
        let dev = Device::Cpu;
        for (ffn_on_the_processor, want) in [(false, (1, 0)), (true, (1, 1))] {
            let mut layers = vec![LayerVariant::Dense(quantized_layer(&dev))];
            let j = merge_projections_sharing_an_input(&mut layers, ffn_on_the_processor);
            assert_eq!(
                (j.attention, j.feed_forward),
                want,
                "asked: {ffn_on_the_processor}"
            );
        }
    }

    /// A joined group's prompt activations are charged as the forward makes
    /// them: the input per slice, each slice's own output, and the one
    /// product's whole output ONCE — never once per slice, which would shrink
    /// a split's prompt chunks for memory it never uses (#138 (1e)).
    #[test]
    fn a_joined_groups_whole_product_is_charged_once() {
        let dev = Device::Cpu;
        let mut layers = vec![LayerVariant::Dense(quantized_layer(&dev))];
        merge_projections_sharing_an_input(&mut layers, true);
        let LayerVariant::Dense(w) = &layers[0] else {
            unreachable!("a dense layer stays dense")
        };
        let charged: usize = [
            &w.attention_wq,
            w.attention_wk.as_ref().expect("K is kept"),
            w.attention_wv.as_ref().expect("V is kept"),
        ]
        .iter()
        .map(|p| p.row_elems())
        .sum();
        // 3 inputs of 128, slices 128 + 64 + 64, the product's 256 once.
        assert_eq!(charged, 3 * 128 + 256 + 256);
    }
}

#[cfg(test)]
mod cpu_decode_bench {
    //! Benchmark: fused CPU flash attention vs standard matmul on decode
    //! (`seq_len = 1`) across varied KV cache lengths. Answers whether the
    //! deliberate skip in `run_attention` at the top of this file is still
    //! the right call.
    //!
    //! Run with:
    //!   cargo test --release --no-default-features --features dev,claude-subscription \
    //!       --lib -- --ignored --nocapture inference::layers::cpu_decode_bench
    //!
    //! The test is `#[ignore]` so normal `cargo test` doesn't pay the time.

    use candle_core::{Device, Tensor};

    fn bench_one(
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        kv_len: usize,
        iters: usize,
    ) -> (f64, f64) {
        let device = Device::Cpu;
        let b = 1;
        let q_len = 1;

        // BHSD tensors (b, h, s, d) — matching run_attention's input layout.
        let q = Tensor::randn(0f32, 1.0, (b, n_head, q_len, head_dim), &device).expect("q alloc");
        let k =
            Tensor::randn(0f32, 1.0, (b, n_kv_head, kv_len, head_dim), &device).expect("k alloc");
        let v =
            Tensor::randn(0f32, 1.0, (b, n_kv_head, kv_len, head_dim), &device).expect("v alloc");

        // --- warm up standard path ---
        for _ in 0..3 {
            let _ = super::standard_attention(
                &q, &k, &v, None, head_dim, n_head, n_kv_head, None, 0, None,
            )
            .expect("std warm");
        }

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = super::standard_attention(
                &q, &k, &v, None, head_dim, n_head, n_kv_head, None, 0, None,
            )
            .expect("std iter");
        }
        let std_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // --- warm up fused path ---
        // The fused path ALWAYS includes BHSD→BSHD transposes + contiguous
        // copies; we time that as part of the cost because the real code
        // pays it on every call.
        let softmax_scale = 1.0 / (head_dim as f32).sqrt();
        for _ in 0..3 {
            let q_bshd = q.transpose(1, 2).unwrap().contiguous().unwrap();
            let k_bshd = k.transpose(1, 2).unwrap().contiguous().unwrap();
            let v_bshd = v.transpose(1, 2).unwrap().contiguous().unwrap();
            let _ = candle_nn::cpu_flash_attention::run_flash_attn_cpu::<f32>(
                &q_bshd,
                &k_bshd,
                &v_bshd,
                None,
                softmax_scale,
                None,
                None,
            )
            .expect("fused warm");
        }

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let q_bshd = q.transpose(1, 2).unwrap().contiguous().unwrap();
            let k_bshd = k.transpose(1, 2).unwrap().contiguous().unwrap();
            let v_bshd = v.transpose(1, 2).unwrap().contiguous().unwrap();
            let _ = candle_nn::cpu_flash_attention::run_flash_attn_cpu::<f32>(
                &q_bshd,
                &k_bshd,
                &v_bshd,
                None,
                softmax_scale,
                None,
                None,
            )
            .expect("fused iter");
        }
        let fused_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        (std_ms, fused_ms)
    }

    fn report(
        label: &str,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        kv_lens: &[usize],
        iters: usize,
    ) {
        println!("\n=== {label}  heads={n_head}  kv_heads={n_kv_head}  head_dim={head_dim} ===",);
        println!(
            "{:>6}  {:>10}  {:>10}  {:>8}",
            "kv_len", "std_ms", "fused_ms", "ratio"
        );
        for &kv in kv_lens {
            let (s, f) = bench_one(n_head, n_kv_head, head_dim, kv, iters);
            let ratio = f / s;
            let winner = if ratio < 0.95 {
                "fused WIN"
            } else if ratio > 1.05 {
                "std WIN"
            } else {
                "~tie"
            };
            println!(
                "{:>6}  {:>10.3}  {:>10.3}  {:>8.2}x  {}",
                kv, s, f, ratio, winner
            );
        }
    }

    #[test]
    #[ignore]
    fn decode_seq1_fused_vs_standard() {
        let kv_lens: &[usize] = &[128, 512, 1024, 2048, 4096, 8192];
        let iters = 50;

        // TinyLlama (MHA: n_head = n_kv = 32, head_dim = 64)
        report("TinyLlama-style MHA", 32, 32, 64, kv_lens, iters);
        // Llama-2-7B / -3-8B style (MHA: 32/32, head_dim=128)
        report("Llama-7B-style MHA", 32, 32, 128, kv_lens, iters);
        // Qwen2.5-7B (GQA: 28 heads / 4 kv_heads, head_dim=128)
        report("Qwen2.5-7B-style GQA", 28, 4, 128, kv_lens, iters);
        // Llama-3-70B / Mistral-7B style (GQA: 32/8, head_dim=128)
        report("Llama-70B-style GQA", 32, 8, 128, kv_lens, iters);
    }
}

#[cfg(test)]
mod blocked_attention_tests {
    use super::*;
    use candle_core::{Device, Tensor};

    /// Run `standard_attention` with the query-blocking threshold forced to a
    /// given block size, by choosing shapes that straddle it.
    fn run(
        q_len: usize,
        k_len: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        softcap: Option<f32>,
    ) -> Tensor {
        let dev = Device::Cpu;
        // Deterministic, non-trivial values — a constant tensor would hide any
        // row/column mix-up that blocking could introduce.
        let mk = |b: usize, h: usize, s: usize, d: usize, seed: f32| {
            let n = b * h * s * d;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (b, h, s, d), &dev).unwrap()
        };
        let q = mk(1, n_head, q_len, head_dim, 0.0);
        let k = mk(1, n_kv_head, k_len, head_dim, 1.3);
        let v = mk(1, n_kv_head, k_len, head_dim, 2.9);
        // Causal mask over the query block, offset so the last query attends to
        // everything — the shape a prefill actually uses.
        let offset = k_len - q_len;
        let m: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..k_len).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(m, (q_len, k_len), &dev).unwrap();
        matmul_attention(
            &q,
            &k,
            &v,
            Some(&mask),
            head_dim,
            n_head,
            n_kv_head,
            softcap,
            None,
        )
        .unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            a.len(),
            b.len(),
            "shape mismatch between blocked and unblocked"
        );
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// Grouping the query heads must compute what expanding the KV heads
    /// computed. The load-bearing assumption is the head ORDER: `repeat_kv`
    /// numbers heads group-major, so query head `h` belongs to group
    /// `h / n_rep`. Get that backwards and every head reads another group's
    /// cache — which still produces plausible-looking logits, so only a
    /// comparison against the expanded path catches it.
    ///
    /// `n_head` and `n_kv_head` are deliberately not multiples that would make
    /// a transposed grouping accidentally agree.
    #[test]
    fn grouping_query_heads_matches_expanding_kv_heads() {
        let dev = Device::Cpu;
        let mk = |b: usize, h: usize, s: usize, d: usize, seed: f32| {
            let n = b * h * s * d;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (b, h, s, d), &dev).unwrap()
        };
        for (n_head, n_kv_head) in [(24usize, 8usize), (8, 2), (12, 4)] {
            // 1 is decode; 2/4/8 are speculative-verify widths; 33 is a short
            // prompt chunk and is deliberately not a multiple of anything.
            for q_len in [1usize, 2, 4, 8, 33] {
                let head_dim = 16;
                let k_len = 37 + q_len;
                let q = mk(1, n_head, q_len, head_dim, 0.0);
                let k = mk(1, n_kv_head, k_len, head_dim, 1.3);
                let v = mk(1, n_kv_head, k_len, head_dim, 2.9);

                // A REAL offset-causal mask, not a permissive one. With every
                // entry visible, a mask tiled in the wrong order — repeats and
                // positions transposed — computes the same answer and the test
                // passes while the kernel is wrong. The mask is the only thing
                // that distinguishes row `r * q_len + t` from row `t * n_rep + r`,
                // so it has to actually mask something.
                let offset = k_len - q_len;
                let mdata: Vec<f32> = (0..q_len)
                    .flat_map(|i| {
                        (0..k_len).map(move |j| {
                            if j > offset + i {
                                f32::NEG_INFINITY
                            } else {
                                0.0
                            }
                        })
                    })
                    .collect();
                let m = Tensor::from_vec(mdata, (q_len, k_len), &dev).unwrap();

                // Grouped path — what `standard_attention` takes whenever the
                // score matrix fits in one pass.
                let grouped = matmul_attention(
                    &q,
                    &k,
                    &v,
                    Some(&m),
                    head_dim,
                    n_head,
                    n_kv_head,
                    None,
                    None,
                )
                .unwrap();

                // Expanded path, written out explicitly — the previous behaviour.
                let n_rep = n_head / n_kv_head;
                let ke = candle_transformers::utils::repeat_kv(k.clone(), n_rep).unwrap();
                let ve = candle_transformers::utils::repeat_kv(v.clone(), n_rep)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let expanded = attention_scores_block(
                    &q,
                    &ke.t().unwrap(),
                    &ve,
                    Some(&m),
                    head_dim,
                    None,
                    None,
                )
                .unwrap();

                assert_eq!(
                    grouped.dims(),
                    expanded.dims(),
                    "shape ({n_head},{n_kv_head}) q_len={q_len}"
                );
                let a = grouped.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let b = expanded.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let worst = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-5,
                    "grouped GQA diverges from expanded at ({n_head},{n_kv_head}) \
                     q_len={q_len}: worst {worst}"
                );
            }
        }
    }

    /// A KV cache as attention receives it: the first `len` positions of a
    /// buffer reserved for `cap`, i.e. a view narrowed along the sequence axis
    /// and so strided whenever `len < cap` — the shape `SeqCache` hands out on
    /// every decode step.
    fn reserved_cache_view(
        b: usize,
        h: usize,
        cap: usize,
        len: usize,
        d: usize,
        seed: f32,
    ) -> Tensor {
        let n = b * h * cap * d;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.37 + seed).cos()) * 0.5)
            .collect();
        Tensor::from_vec(data, (b, h, cap, d), &Device::Cpu)
            .unwrap()
            .narrow(2, 0, len)
            .unwrap()
    }

    /// The value cache is read WHERE IT LIES, not copied first — the mechanism
    /// `value_for_matmul` exists for. Asserted on the returned tensor's layout:
    /// a copy is contiguous and a view of a reserved cache is not, so this fails
    /// the moment the helper copies again.
    #[test]
    fn a_reserved_value_cache_reaches_the_matmul_without_a_copy() {
        for b in [1usize, 2] {
            let v = reserved_cache_view(b, 4, 64, 23, 16, 0.4);
            assert!(
                !v.is_contiguous(),
                "premise: a reserved cache view is strided"
            );
            let read = value_for_matmul(&v).unwrap();
            assert!(
                !read.is_contiguous(),
                "b={b}: the value cache was copied before the matmul"
            );
            assert_eq!(read.stride(), v.stride(), "b={b}: not the same view");
        }
    }

    /// The layouts the backends take in place, and the ones that must still be
    /// copied. Each `false` row is a layout a backend REJECTS — reading it in
    /// place would be a `MatMulNonContiguous` error, not a slower matmul.
    #[test]
    fn which_value_layouts_a_matmul_reads_in_place() {
        let cases: &[(&str, &[usize], &[usize], bool)] = &[
            (
                "contiguous",
                &[1, 4, 23, 16],
                &[4 * 23 * 16, 23 * 16, 16, 1],
                true,
            ),
            // Narrowed along the sequence axis of a [b, 4, 64, 16] buffer.
            (
                "reserved cache, b=1",
                &[1, 4, 23, 16],
                &[4 * 64 * 16, 64 * 16, 16, 1],
                true,
            ),
            (
                "reserved cache, b=2",
                &[2, 4, 23, 16],
                &[4 * 64 * 16, 64 * 16, 16, 1],
                true,
            ),
            ("rank 3", &[4, 23, 16], &[64 * 16, 16, 1], true),
            // Narrowed along the HEAD axis with b > 1: the batch axes no longer
            // collapse into one stride.
            (
                "head-narrowed, b=2",
                &[2, 2, 23, 16],
                &[4 * 23 * 16, 23 * 16, 16, 1],
                false,
            ),
            // Transposed rows (`k.t()`): declined on purpose, see the helper.
            (
                "transposed",
                &[1, 4, 16, 23],
                &[4 * 23 * 16, 23 * 16, 1, 16],
                false,
            ),
            (
                "padded rows",
                &[1, 4, 23, 16],
                &[4 * 23 * 32, 23 * 32, 32, 1],
                false,
            ),
            (
                "rank 5",
                &[1, 1, 4, 23, 16],
                &[4 * 23 * 16, 4 * 23 * 16, 23 * 16, 16, 1],
                false,
            ),
        ];
        for (name, dims, stride, want) in cases {
            assert_eq!(
                matmul_reads_rhs_in_place(dims, stride),
                *want,
                "{name}: dims {dims:?} stride {stride:?}"
            );
        }
    }

    /// Reading the cache in place must not change a single bit of attention's
    /// output, on the grouped path (GQA prompt chunks and speculative widths)
    /// and on the plain one (MHA, where `repeat_kv` hands back the view
    /// itself). It is the same arithmetic over the same operands in the same
    /// order — only the batch stride differs — so anything short of
    /// bit-identical is a bug. It also proves the CPU matmul ACCEPTS the view:
    /// a layout it rejects would fail here rather than in a user's reply.
    #[test]
    fn attention_over_a_reserved_cache_view_is_bit_identical_to_a_copy() {
        let dev = Device::Cpu;
        // (n_head, n_kv_head): grouped GQA, then MHA.
        for (n_head, n_kv_head) in [(8usize, 2usize), (4, 4)] {
            for q_len in [2usize, 5] {
                for b in [1usize, 2] {
                    let head_dim = 16;
                    let len = 23;
                    let n = b * n_head * q_len * head_dim;
                    let qd: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.91).sin()) * 0.5).collect();
                    let q = Tensor::from_vec(qd, (b, n_head, q_len, head_dim), &dev).unwrap();
                    let k = reserved_cache_view(b, n_kv_head, 64, len, head_dim, 1.1);
                    let v = reserved_cache_view(b, n_kv_head, 64, len, head_dim, 2.3);
                    let viewed =
                        matmul_attention(&q, &k, &v, None, head_dim, n_head, n_kv_head, None, None)
                            .unwrap();
                    let copied = matmul_attention(
                        &q,
                        &k.contiguous().unwrap(),
                        &v.contiguous().unwrap(),
                        None,
                        head_dim,
                        n_head,
                        n_kv_head,
                        None,
                        None,
                    )
                    .unwrap();
                    assert_eq!(
                        viewed.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                        copied.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                        "({n_head},{n_kv_head}) q_len={q_len} b={b}"
                    );
                }
            }
        }
    }

    /// MHA (`n_head == n_kv_head`) must not take the grouped path — there is no
    /// expansion to avoid, and the reshape would be a no-op that only adds a
    /// contiguous copy. Since the decode kernel (`inference::decode_attn`) sits
    /// in front of both paths for `q_len == 1`, MHA decode is now served by it
    /// and agrees with the plain matmul path to fp32 summation-order noise
    /// rather than byte for byte (the kernel's own test bounds that at 1e-5).
    #[test]
    fn mha_decode_matches_the_plain_path() {
        let dev = Device::Cpu;
        let mk = |h: usize, s: usize, d: usize, seed: f32| {
            let n = h * s * d;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (1, h, s, d), &dev).unwrap()
        };
        let (h, d, k_len) = (8usize, 16usize, 21usize);
        let q = mk(h, 1, d, 0.0);
        let k = mk(h, k_len, d, 1.3);
        let v = mk(h, k_len, d, 2.9);
        let got = standard_attention(&q, &k, &v, None, d, h, h, None, 0, None).unwrap();
        let want = attention_scores_block(
            &q,
            &k.t().unwrap(),
            &v.contiguous().unwrap(),
            None,
            d,
            None,
            None,
        )
        .unwrap();
        let a = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-5,
            "MHA decode diverges from the plain path: worst {worst}"
        );
    }

    /// The blocking claim is that it is EXACT, not approximate. Softmax runs
    /// over the key axis, so output row i depends only on query row i — the
    /// same arithmetic in the same order, just fewer rows materialised at once.
    ///
    /// Verified by forcing a block split through the real entry point: the
    /// budget is 16Mi elements, so heads x k_len chosen to make the block
    /// smaller than q_len.
    #[test]
    fn blocking_the_query_axis_is_bit_for_bit_identical() {
        // per_query = heads * k_len. Pick k_len large enough that the computed
        // block is < q_len, forcing the blocked path.
        let heads = 8;
        let k_len = 4096;
        let q_len = 4096;
        assert!(
            attention_query_block(q_len, k_len, heads) < q_len,
            "test must actually exercise the blocked path"
        );

        let blocked = run(q_len, k_len, heads, heads, 16, None);

        // Same computation with the block forced to cover everything: call the
        // single-block helper directly with identical inputs.
        let dev = Device::Cpu;
        let mk = |b: usize, h: usize, s: usize, d: usize, seed: f32| {
            let n = b * h * s * d;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (b, h, s, d), &dev).unwrap()
        };
        let q = mk(1, heads, q_len, 16, 0.0);
        let k = mk(1, heads, k_len, 16, 1.3);
        let v = mk(1, heads, k_len, 16, 2.9).contiguous().unwrap();
        let offset = k_len - q_len;
        let m: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..k_len).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(m, (q_len, k_len), &dev).unwrap();
        let unblocked =
            attention_scores_block(&q, &k.t().unwrap(), &v, Some(&mask), 16, None, None).unwrap();

        let d = max_abs_diff(&blocked, &unblocked);
        assert_eq!(d, 0.0, "query blocking must be exact, max abs diff = {d}");
    }

    /// Gemma 2's softcap adds three more full-size temporaries, so it is the
    /// model that benefits most — and the one whose numerics must not drift.
    #[test]
    fn blocking_is_exact_with_gemma_style_softcap() {
        let heads = 8;
        let k_len = 4096;
        let q_len = 4096;
        let blocked = run(q_len, k_len, heads, heads, 16, Some(50.0));

        let dev = Device::Cpu;
        let mk = |b: usize, h: usize, s: usize, d: usize, seed: f32| {
            let n = b * h * s * d;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (b, h, s, d), &dev).unwrap()
        };
        let q = mk(1, heads, q_len, 16, 0.0);
        let k = mk(1, heads, k_len, 16, 1.3);
        let v = mk(1, heads, k_len, 16, 2.9).contiguous().unwrap();
        let offset = k_len - q_len;
        let m: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..k_len).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(m, (q_len, k_len), &dev).unwrap();
        let unblocked =
            attention_scores_block(&q, &k.t().unwrap(), &v, Some(&mask), 16, Some(50.0), None)
                .unwrap();

        assert_eq!(max_abs_diff(&blocked, &unblocked), 0.0);
    }

    /// GQA must keep working through the blocked path.
    #[test]
    fn grouped_query_attention_still_matches() {
        let out = run(2048, 2048, 8, 4, 16, None);
        assert_eq!(out.dims(), &[1, 8, 2048, 16]);
    }

    /// A GQA call too big for one pass is grouped block by block: it equals the
    /// expanded, unblocked computation, and it never expands K and V — the copy
    /// that doubled attention's cost for every prompt chunk past a 5,461-long
    /// cache on a 24-head model (FUTURE_WORK #119). The expansion count is what
    /// fails without the fix; the values would match either way.
    #[test]
    fn a_blocked_gqa_call_is_grouped_not_expanded() {
        let (n_head, n_kv_head, q_len, k_len, d) = (8usize, 2usize, 512usize, 4608usize, 16usize);
        assert!(
            attention_query_block(q_len, k_len, n_head) < q_len,
            "test must actually exercise the blocked path"
        );
        let before = KV_EXPANSIONS.with(|c| c.get());
        let got = run(q_len, k_len, n_head, n_kv_head, d, None);
        assert_eq!(
            KV_EXPANSIONS.with(|c| c.get()),
            before,
            "a blocked GQA call must read the cache at its stored width"
        );

        // The reference: K and V expanded, every query in one pass.
        let dev = Device::Cpu;
        let mk = |h: usize, s: usize, seed: f32| {
            let data: Vec<f32> = (0..h * s * d)
                .map(|i| ((i as f32 * 0.7 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (1, h, s, d), &dev).unwrap()
        };
        let q = mk(n_head, q_len, 0.0);
        let n_rep = n_head / n_kv_head;
        let ke = candle_transformers::utils::repeat_kv(mk(n_kv_head, k_len, 1.3), n_rep).unwrap();
        let ve = candle_transformers::utils::repeat_kv(mk(n_kv_head, k_len, 2.9), n_rep)
            .unwrap()
            .contiguous()
            .unwrap();
        let offset = k_len - q_len;
        let m: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..k_len).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(m, (q_len, k_len), &dev).unwrap();
        let want =
            attention_scores_block(&q, &ke.t().unwrap(), &ve, Some(&mask), d, None, None).unwrap();
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-5,
            "grouped blocks diverge from the expanded pass: {diff}"
        );
    }

    /// Decode and short prefills must take the original single-pass path, so
    /// the common case pays nothing for this.
    #[test]
    fn short_sequences_are_not_blocked() {
        // Decode: one query position.
        assert_eq!(attention_query_block(1, 4096, 8), 1);
        // A 128-token chunk against a long cache still fits in one pass.
        assert_eq!(attention_query_block(128, 4600, 8), 128);
    }

    /// The whole point: peak score memory must stop growing with the square of
    /// the prompt.
    #[test]
    fn the_block_bounds_peak_score_memory() {
        let heads = 8;
        for q_len in [2048usize, 4600, 8192, 16384] {
            let blk = attention_query_block(q_len, q_len, heads);
            let elems = blk * q_len * heads;
            assert!(
                elems <= ATTN_SCORE_BUDGET_ELEMS,
                "q_len={q_len}: block {blk} gives {elems} elems, over budget"
            );
        }
        // Unblocked, 4600 tokens x 8 heads would have been 646 MB per temporary.
        let unbounded = 4600usize * 4600 * heads;
        assert!(unbounded > 10 * ATTN_SCORE_BUDGET_ELEMS);
    }
}

/// CUDA-only probe for the memory behaviour blocking exists to fix.
///
/// Ignored by default — needs a real GPU. Run with:
/// ```text
/// CUDA_COMPUTE_CAP=86 cargo test --release --features candle-cuda \
///   attention_survives -- --ignored --nocapture
/// ```
///
/// The geometry is a pipeline segment's prefill: `handle_forward` hands the
/// WHOLE prompt to one forward (unlike local generation, which chunked prefill
/// already bounds to 128 positions), so `q_len` is the full prompt length.
///
/// **Verified on an RTX 3070 Laptop (8 GB), 2026-08-01.** Raising
/// `ATTN_SCORE_BUDGET_ELEMS` so blocking never triggers makes this exact test
/// fail with `DriverError(CUDA_ERROR_OUT_OF_MEMORY)` — the error a tester
/// reported from the field. With blocking it completes. Same binary, same
/// inputs, one constant changed: that is the causal evidence for this fix, and
/// re-running that A/B is the way to re-establish it if the code moves.
///
/// Note this cannot be reproduced through a normal local request: those take
/// `route=local`, where chunked prefill already caps `q_len` at 128. Measuring
/// peak VRAM on a local request showed no difference (7956 MB vs 7882 MB)
/// precisely because that path was never the vulnerable one.
#[cfg(test)]
mod cuda_attention_memory_probe {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    #[ignore]
    fn attention_survives_a_prefill_that_would_otherwise_exhaust_the_card() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("no CUDA device ({e}) — skipping");
                return;
            }
        };
        // phi-3.5-mini's shape, at a prompt length a coding agent really sends.
        let (heads, head_dim, n) = (32usize, 96usize, 8192usize);
        let unblocked_bytes = heads * n * n * 4;
        eprintln!(
            "q_len={n} heads={heads}: one UNBLOCKED score temporary would be {:.2} GB; \
             blocking targets {:.0} MB",
            unblocked_bytes as f64 / 1e9,
            (ATTN_SCORE_BUDGET_ELEMS * 4) as f64 / 1e6
        );
        eprintln!(
            "chosen query block = {}",
            attention_query_block(n, n, heads)
        );

        let mk = |s: usize, seed: f32| {
            let cnt = heads * s * head_dim;
            let data: Vec<f32> = (0..cnt)
                .map(|i| ((i as f32 * 0.001 + seed).sin()) * 0.2)
                .collect();
            Tensor::from_vec(data, (1, heads, s, head_dim), &dev).unwrap()
        };
        let q = mk(n, 0.0);
        let k = mk(n, 1.0);
        let v = mk(n, 2.0);

        let out = standard_attention(&q, &k, &v, None, head_dim, heads, heads, None, 0, None)
            .expect("attention must complete without exhausting device memory");
        assert_eq!(out.dims(), &[1, heads, n, head_dim]);
        // Force the result to be realised before we claim success.
        let probe = out.narrow(2, 0, 1).unwrap().flatten_all().unwrap();
        let v0 = probe.to_vec1::<f32>().unwrap()[0];
        assert!(v0.is_finite(), "output must be finite, got {v0}");
        eprintln!("OK — completed, first output element {v0:.6}");
    }
}

#[cfg(test)]
mod blocked_expert_ffn_tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    fn w(o: usize, i: usize, seed: f32) -> Tensor {
        let data: Vec<f32> = (0..o * i).map(|k| (k as f32 * seed).sin() * 0.05).collect();
        Tensor::from_vec(data, (o, i), &Device::Cpu).unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.flatten_all().unwrap().to_dtype(DType::F32).unwrap();
        let b = b.flatten_all().unwrap().to_dtype(DType::F32).unwrap();
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// A lopsided router sends most tokens to one expert, which reproduces the
    /// dense shape that exhausted a 6 GB card. Blocking must be exact.
    #[test]
    fn blocking_one_expert_is_bit_for_bit_identical() {
        let (hidden, intermediate, tokens) = (48, 160, 700);
        let (g, u, d) = (
            w(intermediate, hidden, 0.017),
            w(intermediate, hidden, 0.023),
            w(hidden, intermediate, 0.031),
        );
        let input = Tensor::from_vec(
            (0..tokens * hidden)
                .map(|k| (k as f32 * 0.011).cos() * 0.4)
                .collect::<Vec<f32>>(),
            (tokens, hidden),
            &Device::Cpu,
        )
        .unwrap();

        // The real budget leaves this unblocked; compare against an explicit
        // single-shot run of the same arithmetic.
        let expert = ExpertFfn {
            gate: QMatMul::from_dense(g.clone()),
            up: QMatMul::from_dense(u.clone()),
            down: QMatMul::from_dense(d.clone()),
        };
        let blocked = expert_ffn(&input, &expert, Activation::SiLU, None, None).unwrap();
        let whole = {
            let gate_out = input.matmul(&g.t().unwrap()).unwrap();
            let up_out = input.matmul(&u.t().unwrap()).unwrap();
            // The same fused SiLU×up the function uses, so this pins BLOCKING
            // (which must be exact) and not the activation kernel (which is
            // tolerance-tested in `fast_math`).
            let combined = crate::inference::fast_math::silu_mul(&gate_out, &up_out).unwrap();
            combined.matmul(&d.t().unwrap()).unwrap()
        };

        assert_eq!(blocked.dims(), whole.dims());
        assert_eq!(max_abs_diff(&blocked, &whole), 0.0);
    }

    /// An expert given only a handful of tokens takes the unblocked path, so
    /// routing that spreads tokens thinly pays nothing for this.
    #[test]
    fn a_lightly_loaded_expert_is_not_blocked() {
        let (hidden, intermediate, tokens) = (32, 128, 8);
        let (g, u, d) = (
            w(intermediate, hidden, 0.013),
            w(intermediate, hidden, 0.019),
            w(hidden, intermediate, 0.029),
        );
        let input = Tensor::from_vec(
            (0..tokens * hidden)
                .map(|k| k as f32 * 0.001)
                .collect::<Vec<f32>>(),
            (tokens, hidden),
            &Device::Cpu,
        )
        .unwrap();

        let expert = ExpertFfn {
            gate: QMatMul::from_dense(g),
            up: QMatMul::from_dense(u),
            down: QMatMul::from_dense(d),
        };
        let out = expert_ffn(&input, &expert, Activation::SiLU, None, None).unwrap();
        assert_eq!(out.dims(), &[tokens, hidden]);
    }
}

#[cfg(test)]
mod blocked_mlp_tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    /// Build an `Mlp` from plain f32 tensors — `QMatMul::Tensor` skips
    /// quantisation so the comparison isolates the blocking, not rounding.
    fn mlp(hidden: usize, intermediate: usize, gated: bool, act: Activation) -> Mlp {
        let dev = Device::Cpu;
        let w = |o: usize, i: usize, seed: f32| {
            let n = o * i;
            let data: Vec<f32> = (0..n).map(|k| (k as f32 * seed).sin() * 0.05).collect();
            let t = Tensor::from_vec(data, (o, i), &dev).unwrap();
            QMatMul::wrap(QMatMulInner::Standard(
                candle_core::quantized::QMatMul::Tensor(t),
            ))
        };
        Mlp {
            ffn_gate: gated.then(|| w(intermediate, hidden, 0.31)),
            ffn_up: w(intermediate, hidden, 0.17),
            ffn_down: w(hidden, intermediate, 0.23),
            activation: act,
        }
    }

    fn input(batch: usize, tokens: usize, hidden: usize) -> Tensor {
        let n = batch * tokens * hidden;
        let data: Vec<f32> = (0..n).map(|k| (k as f32 * 0.013).cos() * 0.5).collect();
        Tensor::from_vec(data, (batch, tokens, hidden), &Device::Cpu).unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.flatten_all().unwrap().to_dtype(DType::F32).unwrap();
        let b = b.flatten_all().unwrap().to_dtype(DType::F32).unwrap();
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn blocking_the_token_axis_is_bit_for_bit_identical() {
        let (hidden, intermediate, tokens) = (64, 176, 600);
        let m = mlp(hidden, intermediate, true, Activation::SiLU);
        let xs = input(1, tokens, hidden);

        let whole = m.forward_with_budget(&xs, None, usize::MAX).unwrap();
        // 176-wide intermediate under a 8800-element budget => 50-token blocks.
        let budget = 8_800;
        assert!(
            budget / intermediate < tokens,
            "test must actually exercise the blocked path"
        );
        let blocked = m.forward_with_budget(&xs, None, budget).unwrap();

        assert_eq!(whole.dims(), blocked.dims());
        assert_eq!(
            max_abs_diff(&whole, &blocked),
            0.0,
            "token blocking must be exact — every op in the MLP is pointwise across tokens"
        );
    }

    #[test]
    fn blocking_is_exact_for_a_gateless_gelu_mlp() {
        // Starcoder2-style: no gate, so the activation runs on `up` directly.
        let (hidden, intermediate, tokens) = (48, 160, 550);
        let m = mlp(hidden, intermediate, false, Activation::Gelu);
        let xs = input(1, tokens, hidden);

        let whole = m.forward_with_budget(&xs, None, usize::MAX).unwrap();
        let blocked = m.forward_with_budget(&xs, None, 6_400).unwrap();

        assert_eq!(max_abs_diff(&whole, &blocked), 0.0);
    }

    #[test]
    fn blocking_is_exact_with_a_batch_dimension() {
        // The token axis is dim rank-2, so a batch must not be split or folded.
        let (hidden, intermediate, tokens) = (32, 128, 520);
        let m = mlp(hidden, intermediate, true, Activation::SiLU);
        let xs = input(3, tokens, hidden);

        let whole = m.forward_with_budget(&xs, None, usize::MAX).unwrap();
        let blocked = m.forward_with_budget(&xs, None, 5_120).unwrap();

        assert_eq!(whole.dims(), blocked.dims());
        assert_eq!(max_abs_diff(&whole, &blocked), 0.0);
    }

    #[test]
    fn a_decode_step_is_never_blocked_or_probed() {
        // Decode passes one token and is latency-critical: it must take the
        // unblocked path even with an absurdly small budget.
        let m = mlp(32, 128, true, Activation::SiLU);
        let xs = input(1, 1, 32);

        let out = m.forward_with_budget(&xs, None, 1).unwrap();
        let reference = m.forward_block(&xs, None).unwrap();

        assert_eq!(max_abs_diff(&out, &reference), 0.0);
    }

    #[test]
    fn a_short_prefill_takes_the_unblocked_path() {
        let tokens = MLP_MIN_TOKENS_TO_BLOCK - 1;
        let m = mlp(32, 128, true, Activation::SiLU);
        let xs = input(1, tokens, 32);

        let out = m.forward_with_budget(&xs, None, 1).unwrap();
        let reference = m.forward_block(&xs, None).unwrap();

        assert_eq!(max_abs_diff(&out, &reference), 0.0);
    }
}

/// GPU-only causal check for the feed-forward memory fix, mirroring
/// [`cuda_attention_memory_probe`].
///
/// Run with `cargo test --release --no-default-features
/// --features candle-cuda -- --ignored cuda_mlp`.
///
/// The A/B that makes it evidence rather than a smoke test: with blocking on it
/// completes; raising `MLP_INTERMEDIATE_BUDGET_ELEMS` so no split happens brings
/// back `CUDA_ERROR_OUT_OF_MEMORY`. One constant apart. Re-run both halves if
/// this code moves.
#[cfg(test)]
mod cuda_mlp_memory_probe {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    #[ignore]
    fn feed_forward_survives_a_prefill_that_would_otherwise_exhaust_the_card() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("no CUDA device ({e}) — skipping");
                return;
            }
        };
        // Gemma-2-2b's shape at the prompt length the tester actually sent
        // (~5000 tokens from a coding agent's system prompt).
        let (hidden, intermediate, tokens) = (2304usize, 9216usize, 5021usize);
        let one_temporary = tokens * intermediate * 4;
        eprintln!(
            "tokens={tokens} intermediate={intermediate}: ONE unblocked temporary is {:.0} MB, \
             and up/gate/product are live together; blocking targets {:.0} MB",
            one_temporary as f64 / 1e6,
            (MLP_INTERMEDIATE_BUDGET_ELEMS * 4) as f64 / 1e6
        );
        eprintln!(
            "chosen token block = {}",
            (MLP_INTERMEDIATE_BUDGET_ELEMS / intermediate).clamp(1, tokens)
        );

        let w = |o: usize, i: usize, seed: f32| {
            let data: Vec<f32> = (0..o * i).map(|k| (k as f32 * seed).sin() * 0.02).collect();
            let t = Tensor::from_vec(data, (o, i), &dev).unwrap();
            QMatMul::wrap(QMatMulInner::Standard(
                candle_core::quantized::QMatMul::Tensor(t),
            ))
        };
        let mlp = Mlp {
            ffn_gate: Some(w(intermediate, hidden, 0.0007)),
            ffn_up: w(intermediate, hidden, 0.0011),
            ffn_down: w(hidden, intermediate, 0.0013),
            activation: Activation::Gelu,
        };

        let xs = Tensor::from_vec(
            (0..tokens * hidden)
                .map(|k| (k as f32 * 0.0003).cos() * 0.5)
                .collect::<Vec<f32>>(),
            (1, tokens, hidden),
            &dev,
        )
        .unwrap();

        // Blocked vs unblocked IN THE SAME PROCESS. On CPU these are bit-for-bit
        // identical (see `blocked_mlp_tests`). On GPU they need not be: cuBLAS
        // selects a kernel from the problem shape, and changing the row count
        // changes that choice, which changes the order the K dimension is
        // accumulated in. The arithmetic each row receives is the same; the
        // rounding of it is not guaranteed to be. Measure the gap rather than
        // assuming either way.
        let unblocked = mlp
            .forward_with_budget(&xs, None, usize::MAX)
            .expect("unblocked reference must run");
        let out = mlp
            .forward(&xs, None)
            .expect("feed-forward must complete without exhausting device memory");
        let diff = (&out - &unblocked)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let scale = unblocked
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        eprintln!(
            "blocked vs unblocked on GPU: max abs diff {diff:.3e} against max |value| {scale:.3e}              (relative {:.3e})",
            diff / scale.max(f32::MIN_POSITIVE)
        );
        assert!(
            diff / scale.max(f32::MIN_POSITIVE) < 1e-3,
            "blocking must not change the result beyond float reassociation, got {diff:.3e}"
        );
        assert_eq!(out.dims(), &[1, tokens, hidden]);
        // Force realisation before claiming success.
        let probe = out.narrow(1, 0, 1).unwrap().flatten_all().unwrap();
        let v0 = probe.to_vec1::<f32>().unwrap()[0];
        assert!(v0.is_finite(), "output must be finite, got {v0}");
        eprintln!("OK — completed, first output element {v0:.6}");
    }
}

/// The CUDA attention routing rule, pinned. Runs anywhere — no GPU needed.
#[cfg(test)]
mod cuda_attention_routing {
    use super::*;

    // phi-3.5-mini: MHA, 32 query heads and 32 KV heads.
    const MHA: (usize, usize) = (32, 32);
    // llama-3.2-3b: GQA, 24 query heads over 8 KV heads.
    const GQA: (usize, usize) = (24, 8);

    #[test]
    fn mha_decode_always_takes_standard() {
        // Measured 4x-25x faster than flash at EVERY KV length, because
        // candle-flash-attn has no split-KV kernel and one query row cannot
        // fill the card. There is no crossover to look for here.
        for kv in [128usize, 512, 1024, 2048, 4096, 8192, 32768] {
            let _ = kv; // context length is not part of the rule
            assert!(
                cuda_decode_prefers_standard(1, MHA.0, MHA.1),
                "MHA decode must take standard"
            );
        }
    }

    /// **GQA decode takes STANDARD at every length — and there is still no
    /// crossover, it just points the other way now.**
    ///
    /// This test asserted the opposite until 2026-08-23, and both versions were
    /// right about the machine they were measured on. Flash won when
    /// `standard_attention` rebuilt the `repeat_kv` expansion of the whole
    /// history every token; `grouped_gqa_decode_attention` (c4cc3b16,
    /// 2026-08-16) deleted that work, and the rule that existed to route around
    /// it outlived its own premise by a week.
    ///
    /// Re-measured on the same RTX 3070: standard wins at every length, and the
    /// margin GROWS with context (2.5x at kv=512 to 14x at kv=8192 on the
    /// isolated call). End to end through `examples/prefill_bench` the win is
    /// ~6% at 4120 KV and unresolvable at ~900 — because production hands flash
    /// an f16 KV mirror that the isolated benchmark deliberately withholds. Both
    /// numbers are true; the second is the one that describes a user's reply.
    ///
    /// If this is ever flipped back, re-measure the FORWARD, not the call —
    /// that mistake has now been made three times (gotcha #255) and the
    /// isolated table is what made it tempting each time.
    #[test]
    fn gqa_decode_takes_standard_now_that_repeat_kv_is_gone() {
        for kv in [1usize, 128, 512, 1023, 1024, 2048, 32768] {
            let _ = kv; // context length is not part of the rule
            assert!(
                cuda_decode_prefers_standard(1, GQA.0, GQA.1),
                "GQA decode must take standard at every context length"
            );
        }
    }

    #[test]
    fn prefill_is_never_routed_to_standard_by_this_rule() {
        // Flash won every prefill shape measured, 2.4x-7.8x, for both
        // attention layouts — including, since `flash_handles_offset_causal`,
        // the chunk-on-a-warm-prefix shape that used to be diverted to standard
        // by the caller.
        for (n_head, n_kv_head) in [MHA, GQA] {
            for q in [2usize, 128, 512, 1536, 4096] {
                assert!(
                    !cuda_decode_prefers_standard(q, n_head, n_kv_head),
                    "prefill q={q} must not be sent to standard by shape"
                );
            }
        }
    }

    #[test]
    fn the_rule_no_longer_turns_on_gqa_at_all() {
        // It used to: MHA took standard and GQA took flash, because repeat_kv
        // materialisation existed for one and not the other. With that work
        // gone from the decode path, head geometry stops being a reason to pick
        // a different kernel and every decode shape takes standard.
        assert!(cuda_decode_prefers_standard(1, 32, 32), "MHA");
        assert!(cuda_decode_prefers_standard(1, 32, 8), "GQA 4:1");
        assert!(cuda_decode_prefers_standard(1, 32, 1), "MQA 32:1");
        // Prefill is a different shape and is still flash's, whatever the heads.
        assert!(!cuda_decode_prefers_standard(2, 32, 8), "GQA prefill");
        assert!(!cuda_decode_prefers_standard(2, 32, 32), "MHA prefill");
    }

    /// The half cache (FUTURE_WORK #194) is a card's only where both of the
    /// card's attention kernels read it: a build with the flash kernel, a
    /// geometry the decode kernel covers. Everywhere else the layout before
    /// it. A processor's is half wherever its kernels are on (#174).
    #[test]
    fn only_a_card_with_both_kernels_keeps_the_half_cache() {
        for (n_head, n_kv_head) in [MHA, GQA] {
            assert_eq!(
                kv_storage(false, KvAttention::Standard, n_head, n_kv_head, 128),
                if kv_half_on_processor_enabled() {
                    KvStorage::F16
                } else {
                    KvStorage::F32
                },
                "the processor keeps the half cache unless switched off"
            );
        }
        let half = cfg!(feature = "flash-attn")
            && kv_half_on_card_enabled()
            && crate::inference::decode_attn::decode_kernel_enabled();
        assert_eq!(
            kv_storage(true, KvAttention::Standard, GQA.0, GQA.1, 128) == KvStorage::F16,
            half
        );
        assert_eq!(
            kv_storage(true, KvAttention::Standard, MHA.0, MHA.1, 96) == KvStorage::F16,
            half
        );
        // Geometries the decode kernel does not cover keep the f32 layout —
        // a head wider than it holds, more query heads per KV head than a
        // block takes — or every decode step would widen the whole history.
        assert_ne!(
            kv_storage(true, KvAttention::Standard, 16, 8, 320),
            KvStorage::F16
        );
        assert_ne!(
            kv_storage(true, KvAttention::Standard, 128, 4, 128),
            KvStorage::F16
        );
        assert_ne!(
            kv_storage(true, KvAttention::Standard, 24, 8, 80),
            KvStorage::F16
        );
        // A peer is priced by what it SAYS, never by this build's own switches.
        assert_eq!(
            kv_storage_as_advertised(true, true, false, KvAttention::Standard, GQA.0, GQA.1, 128),
            KvStorage::F16
        );
        assert_eq!(
            kv_storage_as_advertised(false, true, false, KvAttention::Standard, GQA.0, GQA.1, 128),
            KvStorage::F16,
            "a processor that advertises the half cache keeps it (#174)"
        );
        assert_eq!(
            kv_storage_as_advertised(
                false,
                false,
                false,
                KvAttention::Standard,
                GQA.0,
                GQA.1,
                128
            ),
            KvStorage::F32,
            "a processor that does not, keeps f32"
        );
        assert_ne!(
            kv_storage_as_advertised(true, false, false, KvAttention::Standard, GQA.0, GQA.1, 128),
            KvStorage::F16,
            "a peer that does not advertise the half cache keeps the f32 one"
        );
        // 8-bit rows (#606) where a processor says so and its heads are whole
        // blocks of 32 — the rule its own cache follows — and never on a card.
        let advertised_8bit = |on_card, head_dim| {
            kv_storage_as_advertised(
                on_card,
                true,
                true,
                KvAttention::Standard,
                GQA.0,
                GQA.1,
                head_dim,
            )
        };
        assert_eq!(advertised_8bit(false, 128), KvStorage::Q8);
        assert_eq!(
            advertised_8bit(false, 80),
            KvStorage::F16,
            "a head that is not whole blocks of 32 stays half"
        );
        assert_eq!(advertised_8bit(true, 128), KvStorage::F16);
        assert_eq!(
            kv_storage_as_advertised(false, false, true, KvAttention::Standard, GQA.0, GQA.1, 128),
            KvStorage::F32,
            "8-bit rows are kept only where the half cache would be"
        );
        assert_eq!(
            kv_storage_as_advertised(false, true, true, KvAttention::Mla, 16, 16, 192),
            KvStorage::F32
        );
        // MLA keeps f32 wherever it runs, whatever the node advertises — a
        // DeepSeek-V2-Lite-shaped model (16 heads, key width 192) would pass the
        // decode kernel's geometry, which is exactly why the rule must be told.
        assert_eq!(
            kv_storage(true, KvAttention::Mla, 16, 16, 192),
            KvStorage::F32
        );
        assert_eq!(
            kv_storage_as_advertised(true, true, false, KvAttention::Mla, 16, 16, 192),
            KvStorage::F32
        );
        assert_eq!(
            kv_storage_as_advertised(false, true, false, KvAttention::Mla, 16, 16, 192),
            KvStorage::F32
        );
    }
}

/// CUDA-only A/B of the two attention kernels, used to price flash-attention-2.
///
/// Ignored by default — needs a real GPU and the `flash-attn` feature. Run with:
/// ```text
/// CUDA_COMPUTE_CAP=86 cargo test --release \
///   --no-default-features --features dev,claude-subscription,flash-attn \
///   flash_vs_standard -- --ignored --nocapture
/// ```
///
/// **Why a microbenchmark and not an end-to-end run.** Two separately-built
/// binaries differ in more than the kernel, so an end-to-end delta between them
/// is not attributable to attention (diagnosis rule 4: prove the mechanism
/// fired). Here the same process runs both branches over identical tensors, and
/// the only difference is `ForceStandardAttnGuard` — which is exactly the switch
/// `SWARMLLM_FORCE_STANDARD_ATTN=1` exposes for whole-daemon measurement.
///
/// It also keeps the measurement off the user's desktop-driving GPU at any real
/// scale: these shapes allocate tens of MB, not gigabytes (gotcha #251).
///
/// `Device::synchronize` around each timed region is not optional. CUDA launches
/// are asynchronous, so timing without it measures how fast the queue accepts
/// work — which would show any kernel as instantaneous.
#[cfg(all(test, feature = "flash-attn"))]
mod flash_vs_standard {
    use super::*;
    use crate::inference::attn_kernel::ForceStandardAttnGuard;
    use candle_core::{Device, Tensor};

    /// Flash over the half cache read where it lies — a BHSD f16 buffer seen as
    /// BSHD through a transpose, narrowed to the positions held — gives the
    /// answer it gave over the contiguous f16 mirror, bit for bit: the same
    /// values (both rounded once from f32) through the same kernel, which
    /// takes any row and head stride (FUTURE_WORK #194). If a stride were
    /// misread, rows would come from the wrong head or position and this fails.
    #[test]
    fn flash_reads_the_half_cache_in_place_as_it_read_the_mirror() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(dev) = Device::new_cuda(0) else {
            eprintln!("no CUDA device — skipping");
            return;
        };
        let (n_head, n_kv_head, head_dim) = (24usize, 8usize, 128usize);
        // (query block, positions held, positions allocated). A check of 2-16 rows reads the tree
        // kernel, not flash (#521, #523; `a_plain_checks_attention_runs_on_the_tree_kernel_and_answers_causally`
        // covers both caches there), so the few-row shapes sit just past it. Until 2026-11-30 they were 4
        // and 2 rows, and passed only while the tree kernel's table was kept for another device.
        let few = CHAIN_TABLE_ROWS + 1;
        for (q_len, held, allocated) in [
            (128usize, 384usize, 512usize),
            (few, 912, 1024),
            (few + 3, 64, 64),
        ] {
            let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, head_dim), &dev).unwrap();
            let kbuf = Tensor::randn(0f32, 1.0, (1, n_kv_head, allocated, head_dim), &dev).unwrap();
            let vbuf = Tensor::randn(0f32, 1.0, (1, n_kv_head, allocated, head_dim), &dev).unwrap();
            let (k, v) = (
                kbuf.narrow(2, 0, held).unwrap(),
                vbuf.narrow(2, 0, held).unwrap(),
            );
            let mirror = |t: &Tensor| {
                t.transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap()
            };
            let (km, vm) = (mirror(&k), mirror(&v));
            let from_mirror = run_attention(
                &q,
                &k,
                &v,
                None,
                n_head,
                n_kv_head,
                head_dim,
                None,
                Some((&km, &vm)),
            )
            .unwrap();
            let (k16, v16) = (
                kbuf.to_dtype(DType::F16)
                    .unwrap()
                    .narrow(2, 0, held)
                    .unwrap(),
                vbuf.to_dtype(DType::F16)
                    .unwrap()
                    .narrow(2, 0, held)
                    .unwrap(),
            );
            let in_place = run_attention(
                &q, &k16, &v16, None, n_head, n_kv_head, head_dim, None, None,
            )
            .unwrap();
            let a = from_mirror.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let b = in_place.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "q_len={q_len} held={held} allocated={allocated}: flash over the half cache differs from flash over the mirror"
            );
        }
    }

    /// A query block landing on a warm prefix must get the same answer from
    /// flash as from standard-with-an-explicit-mask.
    ///
    /// This is the shape `flash_handles_offset_causal` unlocked, and it is the
    /// one production generates constantly: `prefill_chunk_tokens` splits every
    /// prompt into 128-token chunks, so chunk 0 attends over `k_len == q_len`
    /// and every chunk after it attends over a longer history than its own
    /// length. It is also the shape a speculative verify has.
    ///
    /// The two arms differ ONLY in which kernel runs — same tensors, same mask,
    /// one process. Standard applies the mask it is handed; flash ignores it and
    /// applies its own from the `causal` flag. So this asserts the claim the
    /// change rests on: that those two masks are the same function. If flash
    /// were top-left aligned rather than bottom-right, every row would attend to
    /// the wrong span and this fails loudly rather than shipping quiet garbage.
    #[test]
    fn flash_matches_standard_on_a_warm_prefix() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(dev) = Device::new_cuda(0) else {
            eprintln!("no CUDA device — skipping");
            return;
        };
        // Stating the precondition rather than assuming it: with the escape
        // hatch set both arms would be standard and the test would pass while
        // comparing standard against itself (diagnosis rule 5).
        assert!(
            flash_handles_offset_causal(),
            "SWARMLLM_FLASH_OFFSET_CAUSAL=0 makes this test vacuous"
        );

        let (n_head, n_kv_head, head_dim) = (24usize, 8usize, 128usize);
        // GQA, so `cuda_decode_prefers_standard` is false and the dispatch is
        // free to choose flash for these shapes.
        assert!(!cuda_decode_prefers_standard(8, n_head, n_kv_head));

        // (query block, total KV) — a first chunk, later chunks, and the two
        // speculative-verify widths.
        for (q_len, k_len) in [
            (128usize, 128usize),
            (128, 384),
            (128, 1024),
            (4, 912),
            (2, 513),
        ] {
            let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, head_dim), &dev).unwrap();
            let k = Tensor::randn(0f32, 1.0, (1, n_kv_head, k_len, head_dim), &dev).unwrap();
            let v = Tensor::randn(0f32, 1.0, (1, n_kv_head, k_len, head_dim), &dev).unwrap();
            let m = causal_mask(q_len, k_len, &dev);
            let mask = Some(&m);

            let std_out = {
                let _g = ForceStandardAttnGuard::new(true);
                run_attention(&q, &k, &v, mask, n_head, n_kv_head, head_dim, None, None).unwrap()
            };
            let flash_out =
                run_attention(&q, &k, &v, mask, n_head, n_kv_head, head_dim, None, None).unwrap();
            assert_eq!(std_out.dims(), flash_out.dims(), "layout must match");

            let diff = (&std_out - &flash_out)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let scale = std_out
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let rel = diff / scale.max(f32::MIN_POSITIVE);
            println!("q_len={q_len} k_len={k_len}: relative diff {rel:.3e}");
            // Same tolerance as the sibling check below: flash casts to F16,
            // standard stays F32, so this is bounded by F16 rounding and not by
            // whether the masks agree — a mask disagreement moves entire rows
            // and lands orders of magnitude above it.
            assert!(
                rel < 5e-2,
                "q_len={q_len} k_len={k_len}: flash and standard disagree by {rel:.3e}. \
                 If this is large, the kernel's causal alignment is not the \
                 bottom-right one `flash_handles_offset_causal` documents."
            );
        }
    }

    /// Flash must launch on the DEVICE's stream, whatever stream that is.
    ///
    /// v0.3.199-alpha moved candle off the legacy NULL stream and every model
    /// emitted garbage on GPU, because the vendored `flash_api.cu` hardcoded
    /// `cudaStream_t stream = 0`. cudarc's `new_stream()` is
    /// `CU_STREAM_NON_BLOCKING`, which does not synchronise with stream 0, so
    /// flash read its inputs before candle had written them and candle read
    /// its output before flash had. A device on the legacy stream cannot show
    /// this — everything shares stream 0 there — which is why every other test
    /// here, all built on `Device::new_cuda`, passed while it was broken.
    ///
    /// So this one takes `new_cuda_with_stream`, and WIDENS the race on
    /// purpose: Q is produced behind a large matmul, so when flash is launched
    /// the kernel that writes its input has not even started. On the device's
    /// own stream that ordering is guaranteed; on stream 0 flash reads
    /// whatever the buffer held. Standard attention on the same tensors is the
    /// reference — it never leaves candle, so it is ordered either way.
    ///
    /// ⚠ **Verified to FAIL with the fix removed** (2026-09-23, `--features
    /// cuda`): both Rust call sites passing `std::ptr::null_mut()` instead of
    /// `stream.cu_stream()`, i.e. exactly the old launch. Round 0 happened to
    /// pass; round 1 read `inf` — a race does not lose every time, which is
    /// why this runs three rounds. With the fix every round reads 4.6e-4. See
    /// `docs/invariants/inference.md` § "Why .199 broke". A race test that
    /// has never been seen red proves nothing.
    #[test]
    fn flash_launches_on_the_devices_own_stream() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda_with_stream(0) {
            Ok(d) => d,
            Err(e) => {
                // Say so: this skip fires on a missing LD_LIBRARY_PATH as
                // readily as on a missing card (the vacuous-pass trap the
                // silu×up bit-identity test documents).
                eprintln!("SKIPPED flash own-stream test: no CUDA device ({e})");
                return;
            }
        };
        let (n_head, n_kv_head, head_dim, q_len) = (24usize, 8usize, 128usize, 256usize);
        assert!(!cuda_decode_prefers_standard(q_len, n_head, n_kv_head));

        let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, head_dim), &dev).unwrap();
        let k = Tensor::randn(0f32, 1.0, (1, n_kv_head, q_len, head_dim), &dev).unwrap();
        let v = Tensor::randn(0f32, 1.0, (1, n_kv_head, q_len, head_dim), &dev).unwrap();
        let m = causal_mask(q_len, q_len, &dev);
        let std_out = {
            let _g = ForceStandardAttnGuard::new(true);
            run_attention(
                &q,
                &k,
                &v,
                Some(&m),
                n_head,
                n_kv_head,
                head_dim,
                None,
                None,
            )
            .unwrap()
        };
        dev.synchronize().unwrap();

        for round in 0..3 {
            // `q + 0`, where the zero is only available after a ~4096³
            // matmul: bit-identical to Q, but written late on the stream.
            let big = Tensor::randn(0f32, 1.0, (4096, 4096), &dev).unwrap();
            let zero = big
                .matmul(&big)
                .unwrap()
                .flatten_all()
                .unwrap()
                .narrow(0, 0, q.elem_count())
                .unwrap()
                .reshape(q.dims())
                .unwrap()
                .affine(0.0, 0.0)
                .unwrap();
            let q_late = (&q + &zero).unwrap();
            let flash_out = run_attention(
                &q_late,
                &k,
                &v,
                Some(&m),
                n_head,
                n_kv_head,
                head_dim,
                None,
                None,
            )
            .unwrap();
            let rel = ((&std_out - &flash_out)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap())
                / std_out
                    .abs()
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .max(0)
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
                    .max(f32::MIN_POSITIVE);
            println!("round {round}: flash on an own-stream device vs standard: {rel:.3e}");
            // Same F16 tolerance as the warm-prefix check above. A race does
            // not land near it: it reads unwritten memory.
            assert!(
                rel < 5e-2,
                "round {round}: flash disagrees with standard by {rel:.3e} on a device \
                 with its own stream — it is launching on a different stream than \
                 the kernels that produced its inputs (see flash_api.cu's patch)."
            );
        }
    }

    /// Bottom-right aligned causal mask, `[q_len, k_len]`, additive f32
    /// (`0.0` visible, `-inf` masked — the representation
    /// `scaled_masked_softmax` documents).
    ///
    /// **Not optional, and getting it wrong invalidates everything.** The flash
    /// branch passes `causal = q_len > 1` to the kernel, which applies the mask
    /// internally; `standard_attention` applies only the mask it is handed. Run
    /// the comparison with `mask: None` and the two sides compute *different
    /// functions* — flash does causal attention, standard does full attention —
    /// so the timings compare unequal work and the outputs disagree entirely.
    /// The first version of this benchmark did exactly that; the numerics
    /// assertion at the end is what caught it (relative diff 3.1, against an
    /// F16 rounding budget of 0.05).
    ///
    /// Query row `i` attends to keys `j <= (k_len - q_len) + i`, which for
    /// `q_len == k_len` is the familiar `j <= i`. This mirrors
    /// `SplitExecutor::causal_mask` deliberately: production builds exactly this
    /// tensor, and the whole claim behind `flash_handles_offset_causal` is that
    /// it equals what the kernel applies from its `causal` flag. A helper that
    /// could only express the square case is what let that go unchecked.
    fn causal_mask(q_len: usize, k_len: usize, dev: &Device) -> Tensor {
        assert!(
            k_len >= q_len,
            "kv ({k_len}) cannot be shorter than the query block ({q_len})"
        );
        let offset = k_len - q_len;
        let data: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..k_len).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        Tensor::from_vec(data, (q_len, k_len), dev).unwrap()
    }

    /// #521: a plain check of 2-8 rows past a context reads its attention on
    /// the card's tree kernel, through a chain's visibility, and answers what
    /// standard attention under the causal mask answers — over an f32 and a
    /// half cache, GQA and MHA, with a soft cap (Gemma 2's) and without. And
    /// 9-16 rows (#523) over the half cache, where only the tiled kernel takes
    /// them; over an f32 cache those keep flash, and answer causally too.
    /// Fails under `SWARMLLM_CHAIN_ATTN=flash` (the switch off): the kernel did
    /// not run; the wide rows fail under `SWARMLLM_CHECK_GRAPH_WIDE=0`.
    #[test]
    fn a_plain_checks_attention_runs_on_the_tree_kernel_and_answers_causally() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED plain check on the tree kernel: no CUDA device ({e})");
                return;
            }
        };
        // (n_head, n_kv_head, head_dim, context, rows, softcap)
        for (n_head, n_kv_head, d, context, rows, softcap) in [
            (14usize, 2usize, 64usize, 37usize, 2usize, None),
            (14, 2, 64, 512, 4, None),
            (28, 4, 128, 600, 8, None),
            (32, 32, 96, 300, 3, None),
            (8, 4, 256, 100, 5, Some(50.0f32)),
            (32, 8, 128, 2000, 8, None),
            (14, 2, 64, 700, 12, None),
            (28, 4, 128, 37, 16, None),
            (32, 8, 128, 2000, 16, None),
            (8, 4, 256, 100, 9, Some(50.0f32)),
        ] {
            for cache in [DType::F32, DType::F16] {
                let on_the_kernel = rows <= crate::inference::decode_attn::TREE_KERNEL_MOST_ROWS
                    || cache == DType::F16;
                let k_len = context + rows;
                let q = Tensor::randn(0f32, 1.0, (1, n_head, rows, d), &dev).unwrap();
                let k = Tensor::randn(0f32, 1.0, (1, n_kv_head, k_len, d), &dev)
                    .unwrap()
                    .to_dtype(cache)
                    .unwrap();
                let v = Tensor::randn(0f32, 1.0, (1, n_kv_head, k_len, d), &dev)
                    .unwrap()
                    .to_dtype(cache)
                    .unwrap();
                let mask = causal_mask(rows, k_len, &dev);
                let reference = {
                    let _g = ForceStandardAttnGuard::new(true);
                    run_attention(&q, &k, &v, Some(&mask), n_head, n_kv_head, d, softcap, None)
                        .unwrap()
                };
                let before = CHAIN_CHECKS_ON_TREE_KERNEL.load(std::sync::atomic::Ordering::Relaxed);
                let out =
                    run_attention(&q, &k, &v, None, n_head, n_kv_head, d, softcap, None).unwrap();
                let after = CHAIN_CHECKS_ON_TREE_KERNEL.load(std::sync::atomic::Ordering::Relaxed);
                assert_eq!(
                    after > before,
                    on_the_kernel,
                    "{rows} rows over {context} ({cache:?} cache): on the tree kernel {}",
                    after > before
                );
                let diff = (out.to_dtype(DType::F32).unwrap()
                    - reference.to_dtype(DType::F32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
                assert!(
                    diff < 2e-2,
                    "{n_head}/{n_kv_head} d{d}, {rows} rows over {context} ({cache:?} cache): \
                     differs from causal attention by {diff}"
                );
            }
        }
    }

    /// Fastest of `iters` runs, after `warmup` untimed runs.
    ///
    /// **Min, not median or mean** — the project's standing rule for this
    /// machine (CLAUDE.md: "use min-of-N on an idle machine"). Every source of
    /// error here is additive: a scheduler preemption, the desktop compositor
    /// taking the GPU, a first-touch allocation. None of them can make a kernel
    /// run faster than it can run, so the minimum is the least contaminated
    /// estimate of the thing being compared.
    ///
    /// A median at 9 samples was NOT enough: the same llama prefill shape
    /// measured 3.08 ms and 191 ms in two consecutive runs of this benchmark,
    /// which would have been reported as a 62x difference in the kernel rather
    /// than as the sampling artefact it was.
    fn time_ms(warmup: usize, iters: usize, dev: &Device, mut f: impl FnMut()) -> f64 {
        for _ in 0..warmup {
            f();
        }
        dev.synchronize().unwrap();
        let mut best = f64::INFINITY;
        for _ in 0..iters {
            let t = std::time::Instant::now();
            f();
            dev.synchronize().unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1000.0);
        }
        best
    }

    #[test]
    #[ignore]
    fn flash_vs_standard_attention_on_cuda() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("no CUDA device ({e}) — skipping");
                return;
            }
        };

        // (label, n_head, n_kv_head, head_dim) — the two models the README
        // benchmarks quote. Phi-3.5 is MHA, Llama-3.2 is 3:1 GQA, and the
        // repeat_kv cost that dominates the CPU side only exists for GQA, so
        // both shapes are needed before generalising.
        let models: &[(&str, usize, usize, usize)] = &[
            ("phi-3.5-mini  MHA 32/32 d96", 32, 32, 96),
            ("llama-3.2-3b  GQA 24/8  d128", 24, 8, 128),
        ];
        // (label, q_len, kv_len). Prefill sends the whole prompt in one
        // forward on a pipeline segment; decode is one query against a cache
        // that grows with the conversation.
        let shapes: &[(&str, usize, usize)] = &[
            ("prefill  q=512  kv=512", 512, 512),
            ("prefill  q=1536 kv=1536", 1536, 1536),
            ("decode   q=1    kv=512", 1, 512),
            ("decode   q=1    kv=1024", 1, 1024),
            ("decode   q=1    kv=2048", 1, 2048),
            ("decode   q=1    kv=3072", 1, 3072),
            ("decode   q=1    kv=4096", 1, 4096),
            ("decode   q=1    kv=8192", 1, 8192),
        ];

        // The right column is the SHIPPED dispatch, not "flash": since the
        // routing rule landed, `run_attention` sends MHA decode and short-KV
        // GQA decode to standard on purpose. A row at ~1.00x therefore means
        // the router chose standard there, which is the intended outcome, not
        // a null result. To re-derive the crossover itself, widen
        // the decode routing rule temporarily so flash is taken everywhere.
        println!(
            "\n{:<30} {:<24} {:>10} {:>10} {:>9}",
            "model", "shape", "standard", "dispatch", "speedup"
        );
        println!("{}", "-".repeat(88));

        let mut violations: Vec<String> = Vec::new();
        for (mlabel, n_head, n_kv_head, head_dim) in models {
            for (slabel, q_len, kv_len) in shapes {
                let q = Tensor::randn(0f32, 1.0, (1, *n_head, *q_len, *head_dim), &dev).unwrap();
                let k =
                    Tensor::randn(0f32, 1.0, (1, *n_kv_head, *kv_len, *head_dim), &dev).unwrap();
                let v =
                    Tensor::randn(0f32, 1.0, (1, *n_kv_head, *kv_len, *head_dim), &dev).unwrap();

                // Shapes where BOTH arms would land on standard measure standard
                // against itself and report a meaningless 1.0x. Since
                // `flash_handles_offset_causal`, a warm-prefix block
                // (q_len < kv_len, q_len > 1) is no longer one of them — it is
                // now the most interesting row here, because it is the shape
                // production actually generates.
                assert!(
                    *q_len == 1 || !cuda_decode_prefers_standard(*q_len, *n_head, *n_kv_head),
                    "{slabel} would fall back to standard on both sides"
                );

                // Decode (q_len == 1) needs no mask and flash is told
                // `causal = false`, so both sides already agree there.
                let mask = (*q_len > 1).then(|| causal_mask(*q_len, *kv_len, &dev));
                let run = |force_standard: bool| {
                    let _g = ForceStandardAttnGuard::new(force_standard);
                    let out = run_attention(
                        &q,
                        &k,
                        &v,
                        mask.as_ref(),
                        *n_head,
                        *n_kv_head,
                        *head_dim,
                        None,
                        // No mirror: this benchmark builds its K/V directly
                        // rather than through a cache, and it is comparing
                        // KERNELS — handing one arm pre-converted operands
                        // would measure the mirror instead.
                        //
                        // **So do not read a production cost off this table.**
                        // A real GQA decode reads the half cache in place,
                        // or the f16 mirror where that does not apply
                        // (`kv_storage`), so it never pays the
                        // f32->f16 conversion of the whole history that the
                        // flash arm is charged here. The ratios below are
                        // therefore an upper bound on flash's penalty, not an
                        // estimate of it: the same rows that read 13x-21x at
                        // long context were worth ~6% end-to-end when measured
                        // through `examples/prefill_bench` at 4120 KV
                        // (2026-08-23). Use this table to pick which kernel,
                        // and the forward to size the win — #266.
                        None,
                    )
                    .unwrap();
                    // Force realisation — candle is lazy enough that dropping
                    // an unread result can skip work.
                    out.narrow(2, 0, 1).unwrap().sum_all().unwrap();
                };

                let std_ms = time_ms(5, 20, &dev, || run(true));
                let dispatch_ms = time_ms(5, 20, &dev, || run(false));

                println!(
                    "{mlabel:<30} {slabel:<24} {std_ms:>9.3}ms {dispatch_ms:>9.3}ms {:>8.2}x",
                    std_ms / dispatch_ms
                );

                // The routing rule, checked against the machine rather than
                // against the comment describing it. Whatever the dispatch
                // picks must not be materially worse than simply always using
                // standard — otherwise the kernel choice is costing time, which
                // is exactly the regression that shipping flash unconditionally
                // would have caused (25x on MHA decode).
                //
                // 1.35x of headroom: these are sub-millisecond calls at the
                // small shapes, where fixed launch overhead is a large fraction
                // and run-to-run spread is real even at min-of-20.
                //
                // COLLECTED, not asserted per row. This is a table whose value
                // is the whole curve — the crossover it exists to locate can
                // only be read off a complete one. Failing at the first bad row
                // hides every row after it, which is exactly what happened when
                // the GQA decode rule needed re-measuring: the run aborted at
                // kv=512 and printed nothing about where the crossover had
                // actually moved to.
                if dispatch_ms >= std_ms * 1.35 {
                    violations.push(format!(
                        "{mlabel} / {slabel}: dispatch chose a kernel {:.2}x SLOWER than \
                         standard ({dispatch_ms:.3} ms vs {std_ms:.3} ms)",
                        dispatch_ms / std_ms
                    ));
                }
            }
        }

        assert!(
            violations.is_empty(),
            "the dispatch chose a materially slower kernel on {} shape(s). Check \
             `cuda_decode_prefers_standard` against the table above — the measured \
             crossover moves when either kernel changes.\n  {}",
            violations.len(),
            violations.join("\n  ")
        );

        // Numerics, not just speed: flash runs in F16 while standard runs in
        // F32, so the two must be checked to agree before any speed figure
        // means anything. A fast wrong answer is not an optimisation.
        let (n_head, n_kv_head, head_dim, q_len) = (24usize, 8usize, 128usize, 256usize);
        let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, head_dim), &dev).unwrap();
        let k = Tensor::randn(0f32, 1.0, (1, n_kv_head, q_len, head_dim), &dev).unwrap();
        let v = Tensor::randn(0f32, 1.0, (1, n_kv_head, q_len, head_dim), &dev).unwrap();
        // Causal on BOTH sides — see `causal_mask`. Flash applies it from the
        // `causal` flag, standard only from this tensor.
        let m = causal_mask(q_len, q_len, &dev);
        let mask = Some(&m);
        let std_out = {
            let _g = ForceStandardAttnGuard::new(true);
            run_attention(&q, &k, &v, mask, n_head, n_kv_head, head_dim, None, None).unwrap()
        };
        let flash_out =
            run_attention(&q, &k, &v, mask, n_head, n_kv_head, head_dim, None, None).unwrap();
        assert_eq!(std_out.dims(), flash_out.dims(), "layout must match");

        let diff = (&std_out - &flash_out)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let scale = std_out
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let rel = diff / scale.max(f32::MIN_POSITIVE);
        println!(
            "\nnumerics: max abs diff {diff:.3e} vs max |value| {scale:.3e} (relative {rel:.3e})"
        );
        // F16 carries ~3 decimal digits, and the flash path casts to it, so
        // this cannot be tightened to the 1e-6 an F32-vs-F32 check would use.
        assert!(
            rel < 5e-2,
            "flash and standard attention disagree by {rel:.3e} — beyond F16 rounding"
        );

        // Gemma-2 softcaps its attention logits at 50.0. `candle_flash_attn`'s
        // plain entry point silently drops the cap, so before this was routed
        // to the windowed+softcap entry point the GPU produced a different
        // distribution from the CPU for that model — no error, just worse
        // answers on one device. A cap small enough to bite (2.0) is used here
        // so that dropping it would visibly change the result: at Gemma's own
        // 50.0 most logits are already below the cap and the bug hides.
        let softcap = 2.0f32;
        let capped_std = {
            let _g = ForceStandardAttnGuard::new(true);
            run_attention(
                &q,
                &k,
                &v,
                mask,
                n_head,
                n_kv_head,
                head_dim,
                Some(softcap),
                None,
            )
            .unwrap()
        };
        let capped_flash = run_attention(
            &q,
            &k,
            &v,
            mask,
            n_head,
            n_kv_head,
            head_dim,
            Some(softcap),
            None,
        )
        .unwrap();
        let cap_diff = (&capped_std - &capped_flash)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let cap_scale = capped_std
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let cap_rel = cap_diff / cap_scale.max(f32::MIN_POSITIVE);
        println!("softcap={softcap}: relative diff {cap_rel:.3e}");
        assert!(
            cap_rel < 5e-2,
            "flash ignores attn_logit_softcap — relative diff {cap_rel:.3e}. This is the \
             Gemma-2 correctness bug: flash_attn() hardcodes softcap: None, so the cap must \
             go through flash_attn_alibi_windowed_softcap instead."
        );

        // And the guard against a vacuous check: the cap must actually change
        // the standard-path result at this magnitude, or the assertion above
        // would pass whether or not flash honoured it (diagnosis rule 5).
        //
        // Compared ELEMENT-WISE against the uncapped output, not by max
        // |value|. The first version of this guard used the latter and fired
        // with an effect of exactly 0: attention output is a convex
        // combination of V rows (softmax weights sum to 1), so its magnitude
        // is bounded by max |V| whether or not the logits were capped. The cap
        // changes which rows get weight, not how big the answer can be.
        let cap_effect = (&capped_std - &std_out)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
            / cap_scale.max(f32::MIN_POSITIVE);
        assert!(
            cap_effect > 1e-2,
            "softcap={softcap} barely changed the standard result ({cap_effect:.3e}), so the \
             check above proves nothing — raise the logit magnitude or lower the cap"
        );
        println!("softcap changed the standard result by {cap_effect:.3e} (guard: check is live)");
    }
}

/// llama.cpp's int8 tensor-core MMQ, which a card runs for every quantized
/// product of more than eight rows (vendored candle `quantized/cuda.rs`,
/// `mul_mat_via_mmq_mma`; FUTURE_WORK #325). ⚠ Gated, so no default build runs
/// it: `cargo test --release --features cuda --lib card_quantized_products`,
/// with nothing else on the card, and look for SKIPPED before believing a pass.
#[cfg(all(test, feature = "candle-cuda"))]
mod card_quantized_products {
    use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
    use candle_core::{Device, Module, Tensor};

    /// One card test at a time: [`a_product_that_finds_no_room_leaves_mmq_on`]
    /// arms a process-wide fault the next product takes, whichever test runs it.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn values(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// A processor-held feed-forward read in token blocks on the card copies
    /// each weight ONCE for the chunk (#209): before, every block's projections
    /// copied theirs again, the 14B's gate|up and down twice in a 1,806-token
    /// forward. The blocked product is the whole one's (rows are independent).
    #[test]
    fn a_blocked_feed_forward_copies_each_processor_weight_to_the_card_once() {
        use super::{Activation, Mlp, QMatMul as Projection};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let (hidden, inter, tokens) = (256usize, 512usize, 512usize);
        let mut held = |out: usize, inp: usize| {
            let w =
                Tensor::from_vec(values(&mut seed, out * inp), (out, inp), &Device::Cpu).unwrap();
            let mut p =
                Projection::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap();
            p.prompt_card = Some(card.clone());
            p
        };
        let mlp = Mlp {
            ffn_gate: Some(held(inter, hidden)),
            ffn_up: held(inter, hidden),
            ffn_down: held(hidden, inter),
            activation: Activation::SiLU,
        };
        let x =
            Tensor::from_vec(values(&mut seed, tokens * hidden), (tokens, hidden), &card).unwrap();
        let run = |budget: usize| {
            let before = super::prompt_weight_copies();
            let out = mlp.forward_with_budget(&x, None, budget).unwrap();
            (
                out.to_vec2::<f32>().unwrap(),
                super::prompt_weight_copies() - before,
            )
        };
        let (whole, copied_whole) = run(usize::MAX);
        let (blocked, copied_blocked) = run(128 * inter);
        assert_eq!(
            copied_whole, 3,
            "the whole chunk did not copy gate, up and down once each"
        );
        assert_eq!(
            copied_blocked, 3,
            "four blocks copied the feed-forward's weights again"
        );
        let scale = whole.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let worst = whole
            .iter()
            .flatten()
            .zip(blocked.iter().flatten())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst / scale < 1e-2,
            "blocked off whole by {} of the largest",
            worst / scale
        );
    }

    /// **A written word's row is answered alike alone and beside another**, to
    /// the bit, whatever rows of the weight share a block of its kernel: four of
    /// three bits and less (`rows_a_block`), one of any other, two for two
    /// columns. 67 and 201 rows leave a last block short of its four.
    #[test]
    fn a_row_alone_is_answered_as_beside_another() {
        use GgmlDType as G;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x5851_f42d_4c95_7f2d;
        let k = 1280;
        for dtype in [
            G::Q2K,
            G::Q2_0,
            G::Pq2_0,
            G::Ptq1_0,
            G::Iq1S,
            G::Iq1M,
            G::Iq2Xxs,
            G::Iq2Xs,
            G::Iq2S,
            G::Iq3Xxs,
            G::Iq3S,
            G::Q3K,
            G::Q4K,
            G::Iq4Xs,
        ] {
            for n in [67usize, 201, 256] {
                let w = Tensor::from_vec(values(&mut seed, n * k), (n, k), &card).unwrap();
                let q = QTensor::quantize(&w, dtype).unwrap();
                let exact = q.dequantize(&Device::Cpu).unwrap();
                let mm = QMatMul::from_qtensor(q).unwrap();
                let two = Tensor::from_vec(values(&mut seed, 2 * k), (2, k), &card).unwrap();
                let one = two.narrow(0, 0, 1).unwrap();
                // Alone first: a row its kernel left out would read what the
                // allocator's last user left there, and after `beside` that is
                // the right answer.
                let alone = mm.forward(&one).unwrap().to_vec2::<f32>().unwrap();
                let beside = mm.forward(&two).unwrap().to_vec2::<f32>().unwrap();
                assert_eq!(alone[0], beside[0], "{dtype:?}, {n} rows");
                let one = one.to_device(&Device::Cpu).unwrap();
                let want = one.matmul(&exact.t().unwrap()).unwrap();
                let want = want.to_vec2::<f32>().unwrap();
                let largest = want[0].iter().fold(0f32, |m, v| m.max(v.abs()));
                for (row, (a, b)) in alone[0].iter().zip(&want[0]).enumerate() {
                    let apart = (a - b).abs() / largest;
                    assert!(apart < 0.02, "{dtype:?}, row {row} of {n}: {apart} off");
                }
            }
        }
    }

    /// A product MMQ found no room for falls to the older kernels, and at 64
    /// rows or more that is the f16 cuBLAS product — which asked for the WHOLE
    /// weight dequantized to f16 at the moment the card had just refused
    /// MMQ's far smaller buffers (a 27B's merged gate|up: 356 MB, FUTURE_WORK
    /// #434). A weight past the block is dequantized a block of rows at a time
    /// (`f16_weight_rows_per_block`), each block's rows written in place: the
    /// product is the whole weight's, and no dequantization is larger than a
    /// block. Prior art: llama.cpp's matmul op takes a `[row_low, row_high)`
    /// range of the weight, so its f16 conversion is bounded by the range.
    #[test]
    fn a_fallback_product_dequantizes_a_large_weight_a_block_of_rows_at_a_time() {
        use candle_core::quantized::cuda as qc;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        // The rule, at the shapes it is for: the 14B's merged gate|up (283 MB
        // of f16 whole) in 64 MB blocks of 6,400 rows; its down projection in
        // 2,304; a weight that fits, or a block of 0, whole; never under 256
        // rows, never more than the weight has.
        const MB: usize = 1 << 20;
        assert_eq!(qc::f16_weight_rows_per_block(27_648, 5_120, 64 * MB), 6_400);
        assert_eq!(qc::f16_weight_rows_per_block(5_120, 13_824, 64 * MB), 2_304);
        assert_eq!(qc::f16_weight_rows_per_block(5_120, 5_120, 64 * MB), 5_120);
        assert_eq!(qc::f16_weight_rows_per_block(27_648, 5_120, 0), 27_648);
        assert_eq!(qc::f16_weight_rows_per_block(4_096, 1 << 20, 64 * MB), 256);
        assert_eq!(qc::f16_weight_rows_per_block(100, 1 << 20, 64 * MB), 100);

        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let (k, rows) = (512usize, 96usize);
        let x = Tensor::from_vec(values(&mut seed, rows * k), (rows, k), &card).unwrap();
        // Whole tiles of 256 rows; a last block of 232 (1,000 = 3 × 256 + 232),
        // its rows written at 768; and a weight that accumulates in f32, which
        // writes the result straight, with no f16 result to widen.
        for (n, in_f32) in [(1_024usize, false), (1_000, false), (1_000, true)] {
            let w = Tensor::from_vec(values(&mut seed, n * k), (n, k), &card).unwrap();
            let mut mm =
                QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap();
            if in_f32 {
                assert!(mm.accumulate_in_f32(), "the weight could not be marked");
            }
            // The fallback, its weight dequantized whole (a block of 0) and in
            // blocks of 256 rows (a block of 384 rows' bytes, cut to whole tiles).
            let fallback = |block_bytes: usize| {
                let no_room = qc::mmq_mma_no_room();
                qc::take_most_f16_dequantized_on_this_thread();
                qc::fail_the_next_mmq_allocation();
                let product = qc::with_f16_weight_block_bytes(block_bytes, || {
                    mm.forward(&x).unwrap().to_vec2::<f32>().unwrap()
                });
                assert!(
                    qc::mmq_mma_no_room() > no_room,
                    "the injected no-room was never taken"
                );
                (product, qc::take_most_f16_dequantized_on_this_thread())
            };
            let (whole, most_whole) = fallback(0);
            let (blocked, most_blocked) = fallback(384 * k * 2);
            assert_eq!(
                most_whole,
                n * k,
                "{n} rows: the fallback did not dequantize the weight to f16 — not the cuBLAS route, nothing below means anything"
            );
            assert_eq!(
                most_blocked,
                256 * k,
                "{n} rows: a dequantization larger than one block of rows"
            );
            let scale = whole.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            let worst = whole
                .iter()
                .flatten()
                .zip(blocked.iter().flatten())
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            // cuBLAS may pick another kernel for 256 rows than for 1,024, and
            // an f16 accumulate rounds differently in each; a row written to
            // the wrong place is off by the order of the values themselves.
            assert!(
                worst / scale < 1e-2,
                "{n} rows (f32 accumulate: {in_f32}): the blocked product is off the whole one by {} of the largest",
                worst / scale
            );
        }
    }

    /// A copied feed-forward reads a long chunk in blocks of 512 tokens on one
    /// copy (#209 step 2) — the block the chunk slope prices — where its own
    /// budget alone would read these 1,100 tokens whole; with an adapter, or
    /// the input on the processor, its weights are not copied for the layer
    /// and the budget's block stands. The blocked product is the whole one's
    /// (rows are independent). Red under `SWARMLLM_COPIED_FFN_BLOCK=budget`
    /// and `SWARMLLM_FFN_BLOCK_COPIES=each`.
    #[test]
    fn a_copied_feed_forward_reads_a_long_chunk_in_small_blocks_on_one_copy() {
        use super::{Activation, Mlp, QMatMul as Projection, MLP_INTERMEDIATE_BUDGET_ELEMS};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let (hidden, inter, tokens) = (256usize, 512usize, 1100usize);
        let mut held = |out: usize, inp: usize| {
            let w =
                Tensor::from_vec(values(&mut seed, out * inp), (out, inp), &Device::Cpu).unwrap();
            let mut p =
                Projection::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap();
            p.prompt_card = Some(card.clone());
            p
        };
        let mlp = Mlp {
            ffn_gate: Some(held(inter, hidden)),
            ffn_up: held(inter, hidden),
            ffn_down: held(hidden, inter),
            activation: Activation::SiLU,
        };
        let x =
            Tensor::from_vec(values(&mut seed, tokens * hidden), (tokens, hidden), &card).unwrap();
        let budget = MLP_INTERMEDIATE_BUDGET_ELEMS;
        assert!(
            mlp.card_copying_for(&x, false)
                .is_some_and(|c| c.same_device(&card)),
            "the weights are copied for an input on their card"
        );
        assert_eq!(
            mlp.token_block(tokens, budget, super::copied_ffn_blocks_small())
                .unwrap(),
            512,
            "the copied feed-forward's block"
        );
        assert!(
            mlp.card_copying_for(&x, true).is_none(),
            "an adapter reads the weights where they are"
        );
        let on_the_processor = x.to_device(&Device::Cpu).unwrap();
        assert!(
            mlp.card_copying_for(&on_the_processor, false).is_none(),
            "an input on the processor sends each product, not the layer"
        );
        assert_eq!(
            mlp.token_block(tokens, budget, false).unwrap(),
            tokens,
            "not copied, the budget's block: here the whole chunk"
        );
        let before = super::prompt_weight_copies();
        let blocked = mlp.forward(&x, None).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(
            super::prompt_weight_copies() - before,
            3,
            "three blocks did not share one copy of gate, up and down"
        );
        let whole = mlp
            .forward_block(&x, None)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let scale = whole.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let worst = whole
            .iter()
            .flatten()
            .zip(blocked.iter().flatten())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst / scale < 1e-2,
            "blocked off whole by {} of the largest",
            worst / scale
        );
    }

    /// A prompt chunk's picked experts are multiplied in even blocks of tokens
    /// on the one stack its weights were copied to (#829), so the chunk grows
    /// without its picks' rows growing with it. The blocks answer as the whole
    /// chunk does (rows are independent), and no short piece is left over for
    /// the older kernels: every product of both runs is MMQ's.
    #[test]
    fn a_prompts_picked_experts_are_read_in_even_blocks_on_one_stack() {
        use super::{Activation, ExpertFfn, ExpertSource, MoeFfn, QMatMul as Projection};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let (hidden, inter, n_experts, k) = (256usize, 512usize, 8usize, 2usize);
        let tokens = 1_030usize;
        let mut held = |out: usize, inp: usize| {
            let w =
                Tensor::from_vec(values(&mut seed, out * inp), (out, inp), &Device::Cpu).unwrap();
            Projection::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap()
        };
        let experts: Vec<ExpertFfn> = (0..n_experts)
            .map(|_| ExpertFfn {
                gate: held(inter, hidden),
                up: held(inter, hidden),
                down: held(hidden, inter),
            })
            .collect();
        let stack = |w: fn(&ExpertFfn) -> &Projection| {
            let parts: Vec<(usize, &QTensor)> = experts
                .iter()
                .enumerate()
                .map(|(e, x)| (e, w(x).quantized_weight().unwrap().as_ref()))
                .collect();
            std::sync::Arc::new(QTensor::stack_some(&card, n_experts, &parts).unwrap())
        };
        let stacked = super::StackedExperts {
            gate: stack(|e| &e.gate),
            up: stack(|e| &e.up),
            down: stack(|e| &e.down),
        };
        let moe = MoeFfn {
            gate: Tensor::zeros((n_experts, hidden), candle_core::DType::F32, &Device::Cpu)
                .unwrap(),
            experts,
            stacked: None,
            prompt_card: None,
            bank: None,
            shared_gate: None,
            shared_down: None,
            shared_up: None,
            shared_gate_inp: None,
            n_experts_used: k,
            routing: Default::default(),
            activation: Activation::SiLU,
            expert_scales: None,
            selection_bias: None,
            router_bias: None,
            expert_biases: None,
            gate_up_scales: None,
            beside: None,
        };
        let x =
            Tensor::from_vec(values(&mut seed, tokens * hidden), (tokens, hidden), &card).unwrap();
        let ids: Vec<u32> = (0..tokens)
            .flat_map(|t| [(t % n_experts) as u32, ((t * 5 + 3) % n_experts) as u32])
            .collect();
        let ids = Tensor::from_vec(ids, (tokens, k), &card).unwrap();
        let weights = Tensor::full(0.5f32, (tokens, k), &card)
            .unwrap()
            .contiguous()
            .unwrap();
        let read = |block: usize| {
            let before = candle_core::quantized::cuda::expert_mmq_products();
            let out = moe
                .stacked_products(&x, ExpertSource::Stack(&stacked), k, block, |_, at, len| {
                    Ok((ids.narrow(0, at, len)?, weights.narrow(0, at, len)?))
                })
                .unwrap()
                .0
                .to_vec2::<f32>()
                .unwrap();
            let products = candle_core::quantized::cuda::expert_mmq_products() - before;
            (out, products)
        };
        let (whole, one) = read(tokens);
        if one == 0 {
            eprintln!("SKIPPED: this card's products are not MMQ's");
            return;
        }
        assert_eq!(one, 3, "a chunk within the block is read whole");
        // 1,024 and a piece of 6 before the pieces were made even.
        let (blocked, two) = read(1_024);
        assert_eq!(two, 6, "two even blocks, three products each, all MMQ's");
        let scale = whole.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let worst = whole
            .iter()
            .flatten()
            .zip(blocked.iter().flatten())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst / scale < 1e-3,
            "blocked off whole by {} of the largest",
            worst / scale
        );

        // The processor-held layer's own prompt: blocks, and one piece where the
        // forward said the card has the room (#829: 1,800 tokens of a 30B read
        // in two pieces took 7% longer to the first word).
        let on_host = x.to_device(&Device::Cpu).unwrap();
        let mut batches = vec![Vec::new(); n_experts];
        for t in 0..tokens {
            batches[t % n_experts].push((t, 0.5f32));
            batches[(t * 5 + 3) % n_experts].push((t, 0.5f32));
        }
        let products = |held: usize| {
            super::hold_picks_of(held);
            let before = candle_core::quantized::cuda::expert_mmq_products();
            moe.processor_experts_on_the_card(&card, &on_host, &batches)
                .unwrap();
            let held = super::picks_held();
            super::hold_picks_of(0);
            let products = candle_core::quantized::cuda::expert_mmq_products() - before;
            (products, held)
        };
        assert_eq!(
            products(0),
            (6, 515),
            "a block of 1,024 tokens where nothing was said"
        );
        assert_eq!(
            products(tokens),
            (3, tokens),
            "one piece where the room was there"
        );
        assert_eq!(products(64), (6, 515), "never fewer than a block's");
    }

    /// A product that finds no card memory for MMQ's buffers goes to the older
    /// kernels for ITSELF, and the next product runs MMQ again. Before the
    /// v0.3.247 pre-release review any failure — a transient allocation on a
    /// card full of a split's layers included — turned MMQ off for the
    /// process's life, and every later check ran 2-3x slower.
    #[test]
    fn a_product_that_finds_no_room_leaves_mmq_on() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let (n, k, rows) = (256usize, 512usize, 16usize);
        let w = Tensor::from_vec(values(&mut seed, n * k), (n, k), &card).unwrap();
        let mm = QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap();
        let x = Tensor::from_vec(values(&mut seed, rows * k), (rows, k), &card).unwrap();
        let first = candle_core::quantized::cuda::mmq_mma_products();
        let want = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
        assert!(
            candle_core::quantized::cuda::mmq_mma_products() > first,
            "the first product did not go through MMQ — nothing below means anything"
        );
        let no_room = candle_core::quantized::cuda::mmq_mma_no_room();
        candle_core::quantized::cuda::fail_the_next_mmq_allocation();
        let fell_back = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
        assert!(
            candle_core::quantized::cuda::mmq_mma_no_room() > no_room,
            "the injected failure was never taken"
        );
        let scale = want.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let worst = want
            .iter()
            .flatten()
            .zip(fell_back.iter().flatten())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst / scale < 0.02,
            "the older kernels answered off by {} of the largest product",
            worst / scale
        );
        let before = candle_core::quantized::cuda::mmq_mma_products();
        mm.forward(&x).unwrap();
        assert!(
            candle_core::quantized::cuda::mmq_mma_products() > before,
            "MMQ stayed off after one product found no room for its buffers"
        );
    }

    /// Every type it covers, both tile paths (rows of the weight a multiple of
    /// 128, and not) and the widths a speculative check, a drafter's tree step
    /// (≤ 8 rows), a tree check and a prompt chunk send, against the f32
    /// product of the SAME quantized weight. The activation is quantized to 8
    /// bits on the way in, so the bound is relative to the largest product; a
    /// layout or stride mistake is off by far more. Each product must have gone
    /// through the kernel the rule names (the MMQ counter moved, or did not):
    /// 9+ rows always MMQ; ≤ 8 rows MMQ only from its type's fewest rows on a
    /// weight of at least its fewest bytes (`mmq_few_rows_line`) — the small
    /// weights here take the vector kernel, a 16,384-row one of every type
    /// takes it below its type's line and MMQ from it (inside a CUDA graph
    /// capture too: `a_few_rows_product_takes_mmq_inside_a_capture`) — except
    /// 2-8 rows of a Q8_0 weight and 4-24 of a Q4_K or Q5_K one of 4,096+ rows
    /// (Q6_K 2,048+) whose columns are a multiple of 256, which go to the tensor-core row
    /// kernels ahead of both (`rows_tc_takes`, pinned in
    /// `a_few_rows_q8_0_product_on_the_tensor_cores_is_each_rows_own` and
    /// `a_few_rows_k_quant_product_on_the_tensor_cores_is_each_rows_own`).
    #[test]
    fn many_rows_on_the_card_match_the_f32_product_of_the_same_weight() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
                })
                .collect()
        };
        let k = 512;
        let types = [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            // gpt-oss's experts (#390 step 7): MMVQ, llama.cpp's MMQ, and the
            // card-dequantized cuBLAS product below either.
            GgmlDType::Mxfp4,
            // Inkling 2's: blocks of 64 weights, a scale each 16 of them.
            GgmlDType::Nvfp4,
            // The same three for IQ4 (#404).
            GgmlDType::Iq4Nl,
            GgmlDType::Iq4Xs,
            // And the formats of three bits and less; IQ1_M has no MMQ.
            GgmlDType::Iq2Xxs,
            GgmlDType::Iq2Xs,
            GgmlDType::Iq2S,
            GgmlDType::Iq3Xxs,
            GgmlDType::Iq3S,
            GgmlDType::Iq1S,
            GgmlDType::Iq1M,
            GgmlDType::Q2_0,
            GgmlDType::Pq2_0,
            GgmlDType::Ptq1_0,
        ];
        for dtype in types {
            let every_width: &[usize] = &[5, 8, 9, 16, 33, 64, 300];
            let (fewest, least_bytes) = candle_core::quantized::cuda::mmq_few_rows_line(dtype);
            let few: &[usize] = &[2, 3, 4, 6, 7, 8];
            // IQ1_S keeps 16,384 rows of 512 in 1.6 MB, under the size line.
            let large = if least_bytes > 16_384 * k * dtype.type_size() / dtype.block_size() {
                32_768
            } else {
                16_384
            };
            for (n, widths) in [(256usize, every_width), (200, every_width), (large, few)] {
                // The large weight's rows come round again after a prime number of them: to
                // quantize every row of these took four minutes of the suite.
                let own = n.min(1021);
                let w = Tensor::from_vec(values(own * k), (own, k), &Device::Cpu).unwrap();
                let q = QTensor::quantize(&w, dtype).unwrap();
                let row = q.storage_size_in_bytes() / own;
                let its = q.data().unwrap().into_owned();
                let all: Vec<u8> = its.into_iter().cycle().take(n * row).collect();
                let all = QStorage::from_data(all.into(), &card, dtype).unwrap();
                let q = QTensor::new(all, (n, k)).unwrap();
                let bytes = q.storage_size_in_bytes();
                assert!(
                    widths != few || bytes >= least_bytes,
                    "{dtype:?}: the large weight ({bytes} bytes) is under the few-rows size line \
                     ({least_bytes}) — its widths would test nothing"
                );
                let wq = q
                    .dequantize(&Device::Cpu)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap();
                let mm = QMatMul::from_qtensor(q).unwrap();
                for &rows in widths {
                    let a = values(rows * k);
                    let x = Tensor::from_vec(a.clone(), (rows, k), &card).unwrap();
                    let before = candle_core::quantized::cuda::mmq_mma_products();
                    let tc_before = candle_core::quantized::cuda::rows_tc_products();
                    let got = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
                    let fired = candle_core::quantized::cuda::mmq_mma_products() > before;
                    let tc_fired = candle_core::quantized::cuda::rows_tc_products() > tc_before;
                    // 2-8 rows of a Q8_0 weight and 4-24 of a large k-quant one
                    // go to the tensor-core row kernels first.
                    let tc_wanted = candle_core::quantized::cuda::rows_tc_takes(dtype, rows, n, k);
                    let mmq_wanted = !tc_wanted
                        && dtype != GgmlDType::Iq1M
                        && (rows > 8 || (rows >= fewest.max(2) && bytes >= least_bytes));
                    assert_eq!(
                        (fired, tc_fired),
                        (mmq_wanted, tc_wanted),
                        "{dtype:?} n={n} ({bytes} bytes) rows={rows}, its line {fewest} rows / \
                         {least_bytes} bytes: (MMQ, row kernel) ran = ({fired}, {tc_fired}) \
                         (SWARMLLM_QMATMUL_MMQ* / _ROWS_TC set, or no int8 tensor cores?)"
                    );
                    let mut scale = 0f64;
                    let mut worst = 0f64;
                    for r in 0..rows {
                        for (o, wrow) in wq.iter().enumerate() {
                            let want: f64 = (0..k)
                                .map(|i| f64::from(a[r * k + i]) * f64::from(wrow[i]))
                                .sum();
                            scale = scale.max(want.abs());
                            worst = worst.max((f64::from(got[r][o]) - want).abs());
                        }
                    }
                    let err = worst / scale;
                    assert!(
                        err < 0.02,
                        "{dtype:?} n={n} rows={rows}: off by {err:.4} of the largest product"
                    );
                }
            }
        }
    }

    /// The card reads every weight type this fork added as the processor does,
    /// bit for bit, in f32 and rounded to f16 (#404): every product test here
    /// takes the card's own dequantized weight as the truth, so a nibble, a
    /// table entry or a run's scale read wrongly in BOTH would pass them. The
    /// processor's are llama.cpp's bits (`inference::{iq4,nvfp4,grid}_tests`). Each block has
    /// its own size, so that a neighbour's scale shows.
    #[test]
    fn the_card_dequantizes_iq4_and_fp4_as_the_processor_does() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let (n, k) = (45usize, 256usize);
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                v * (1 + (i / 32) % 11) as f32
            })
            .collect();
        for dtype in [
            GgmlDType::Iq4Nl,
            GgmlDType::Iq4Xs,
            GgmlDType::Mxfp4,
            GgmlDType::Nvfp4,
            GgmlDType::Iq2Xxs,
            GgmlDType::Iq2Xs,
            GgmlDType::Iq2S,
            GgmlDType::Iq3Xxs,
            GgmlDType::Iq3S,
            GgmlDType::Iq1S,
            GgmlDType::Iq1M,
            GgmlDType::Q2_0,
            GgmlDType::Pq2_0,
            GgmlDType::Ptq1_0,
        ] {
            let on = |device: &Device| {
                let w = Tensor::from_vec(w.clone(), (n, k), device).unwrap();
                QTensor::quantize(&w, dtype).unwrap()
            };
            let (here, there) = (on(&Device::Cpu), on(&card));
            assert_eq!(here.data().unwrap(), there.data().unwrap(), "{dtype:?}");
            let bits = |t: Tensor| -> Vec<u32> {
                let t = t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap();
                let t = t
                    .to_dtype(candle_core::DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                t.into_iter().map(f32::to_bits).collect()
            };
            assert_eq!(
                bits(there.dequantize(&card).unwrap()),
                bits(here.dequantize(&Device::Cpu).unwrap()),
                "{dtype:?} in f32"
            );
            assert_eq!(
                bits(there.dequantize_f16(&card).unwrap()),
                bits(here.dequantize_f16(&Device::Cpu).unwrap()),
                "{dtype:?} in f16"
            );
        }
    }

    /// A product of a few rows — its type's fewest (`mmq_few_rows_line`) and
    /// 8 — against a weight past the line's size takes MMQ INSIDE a CUDA graph
    /// capture once MMQ has answered for its weight type outside one, and the
    /// graph's answer is the uncaptured product's, bit for bit (and the f64
    /// product's, to the 8-bit activation); a Q8_0 and a k-quant weight, since
    /// the kernel is made ready per type. A drafter's tree level of 8 rows is
    /// captured; until 2026-10-22 every product in it went to the vector
    /// kernel, which at 8 rows reads the weights at about a quarter of the
    /// card's bandwidth (vendored candle `mmq_takes_few_rows`).
    #[test]
    fn a_few_rows_product_takes_mmq_inside_a_capture() {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        use candle_core::quantized::cuda::mmq_mma_products;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let Device::Cuda(dev) = &card else {
            unreachable!("new_cuda made a card device")
        };
        let mut seed: u64 = 0x1234_5678_9abc_def1;
        // A Q8_0 weight of a Qwen2.5-0.5B feed-forward's 4,864 rows (38 tiles
        // of 128, 4.8 MB) and a k-quant weight (2.3 MB): both past the size
        // below which a few rows stay on the vector kernel, and neither the row
        // kernels'. Since 2026-11-30 Q8_0's row kernel takes 2-8 rows at any
        // width a multiple of 64 (`q8_0_rows_tc_copy_bytes`), so the 0.5B's
        // own 896 is no longer MMQ's: 928 is 29 blocks of 32, a row of 986
        // bytes no copy width fits, and not a multiple of MMQ's 256 k-tile
        // either (its padding is read, gotcha #1207). The Q4_K has fewer
        // weight rows than its line.
        for (dtype, n, k) in [
            (GgmlDType::Q8_0, 4864usize, 928usize),
            (GgmlDType::Q4K, 2040, 2048),
        ] {
            let (fewest, least_bytes) = candle_core::quantized::cuda::mmq_few_rows_line(dtype);
            let w = Tensor::from_vec(values(&mut seed, n * k), (n, k), &card).unwrap();
            let q = QTensor::quantize(&w, dtype).unwrap();
            assert!(
                q.storage_size_in_bytes() >= least_bytes && fewest <= 8,
                "{dtype:?}: the weight is under SWARMLLM_QMATMUL_MMQ_FEW_ROWS_BYTES, or \
             SWARMLLM_QMATMUL_MMQ_MIN_ROWS is past 8: nothing below means anything"
            );
            let wq = q
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let mm = QMatMul::from_qtensor(q).unwrap();
            let mut widths = vec![fewest.max(2), 8];
            widths.dedup();
            for rows in widths {
                assert!(
                    !candle_core::quantized::cuda::rows_tc_takes(dtype, rows, n, k),
                    "{dtype:?} {n} x {k} rows={rows} is a row kernel's: pick a weight it is not"
                );
                let a = values(&mut seed, rows * k);
                let x = Tensor::from_vec(a.clone(), (rows, k), &card).unwrap();
                let before = mmq_mma_products();
                let want = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
                assert!(
                mmq_mma_products() > before,
                "{dtype:?} rows={rows}: the uncaptured product did not take MMQ — nothing below means anything"
            );
                // The tile width these rows take (8), against the f64 product of the
                // same quantized weight; the activation is rounded to 8 bits.
                let (mut scale, mut worst) = (0f64, 0f64);
                for (r, got_row) in want.iter().enumerate() {
                    for (o, wrow) in wq.iter().enumerate() {
                        let exact: f64 = (0..k)
                            .map(|i| f64::from(a[r * k + i]) * f64::from(wrow[i]))
                            .sum();
                        scale = scale.max(exact.abs());
                        // `f64::max` drops a NaN, so a NaN output passed this check
                        // until it was asked for by name (2026-11-30: output 4,863
                        // read the weight's unzeroed padding).
                        assert!(
                            got_row[o].is_finite(),
                            "{dtype:?} rows={rows}: output {o} of row {r} is {}",
                            got_row[o]
                        );
                        worst = worst.max((f64::from(got_row[o]) - exact).abs());
                    }
                }
                assert!(
                    worst / scale < 0.02,
                    "{dtype:?} rows={rows}: off by {:.4} of the largest product",
                    worst / scale
                );
                let stream = dev.cuda_stream();
                stream.context().bind_to_thread().unwrap();
                // SAFETY: a live stream of this device, captured THREAD_LOCAL as
                // `cuda_graph` captures a step.
                unsafe {
                    result::stream::begin_capture(
                        stream.cu_stream(),
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )
                }
                .unwrap();
                let before = mmq_mma_products();
                let out = mm.forward(&x);
                let in_capture = mmq_mma_products() - before;
                // SAFETY: the stream this thread began capturing.
                let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }.unwrap();
                let out = out.unwrap();
                assert!(
                    !graph.is_null(),
                    "{dtype:?} rows={rows}: the capture was invalidated"
                );
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                // SAFETY: a complete captured graph, flags 0, launched on the
                // stream it was captured from; both destroyed after the read back.
                unsafe {
                    sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                        .result()
                        .unwrap();
                    result::graph::launch(exec, stream.cu_stream()).unwrap();
                }
                let got = out.to_vec2::<f32>().unwrap();
                // SAFETY: both handles are live; the read back above waited for the launch.
                unsafe {
                    result::graph::exec_destroy(exec).unwrap();
                    result::graph::destroy(graph).unwrap();
                }
                assert!(
                in_capture > 0,
                "{dtype:?} rows={rows}: the captured product did not take MMQ — the vector kernel ran"
            );
                assert_eq!(
                    got, want,
                    "{dtype:?} rows={rows}: the graph's answer is not the uncaptured product's"
                );
            }
        }
    }

    /// 2-8 rows of a Q8_0 weight on the tensor-core row kernel (vendored candle
    /// `mul_mat_via_rows_tc`): each row's outputs are that row's alone, bit for
    /// bit — the same whether 2 or 8 rows ride together — a captured product is
    /// the uncaptured one's bits, two weights sharing one quantized activation
    /// (`QMatMul::forward_shared`) are their own products' bits, and every
    /// answer is the f64 product of the same quantized weight to the 8-bit
    /// activation. Shapes: a partial group of 16 rows split over two warps
    /// (200 × 512), three warps on a narrow long weight (1,024 × 3,584, an FFN
    /// down), and one warp a group (2,048 × 1,024); and rows that are not
    /// 16-byte aligned (#525), each with a short last stage — 8-byte copies at
    /// 200 × 896 (a Qwen2.5-0.5B's width) and 1,024 × 1,152 (three warps over
    /// five stages), 4-byte at 300 × 2,880 and 64 × 576 (one stage a warp, the
    /// last warp's the short one). Each weight row and each
    /// activation row is scaled by its own power of three, so a scale paired
    /// with the wrong row (a weight row's for its neighbour's, one activation
    /// row's for the other's) is off by far more than the bound. Fails on the
    /// kernels before it: MMQ answers 7-8 rows and the vector kernel 2, in
    /// different orders. The rule's other side is pinned too: one row, nine,
    /// an odd number of k-blocks, a Q6_K weight and a Q4_K or Q5_K one
    /// outside their own line keep the kernels before it.
    #[test]
    fn a_few_rows_q8_0_product_on_the_tensor_cores_is_each_rows_own() {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        use candle_core::quantized::cuda::{rows_tc_products, rows_tc_takes};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let Device::Cuda(dev) = &card else {
            unreachable!("new_cuda made a card device")
        };
        assert!(
            rows_tc_takes(GgmlDType::Q8_0, 8, 200, 512),
            "SWARMLLM_QMATMUL_ROWS_TC is set: nothing below means anything"
        );
        assert!(
            rows_tc_takes(GgmlDType::Q8_0, 2, 200, 256),
            "two rows of 256"
        );
        // The copy a weight's rows allow: 16 bytes at K % 256 == 0, 8 at a
        // Qwen2.5-0.5B's 896, 4 at gpt-oss's 2,880, none at an odd number of
        // k-blocks (#525).
        use candle_core::quantized::cuda::q8_0_rows_tc_copy_bytes;
        assert_eq!(
            [512, 896, 1152, 2880, 576, 288, 864, 100].map(q8_0_rows_tc_copy_bytes),
            [
                Some(16),
                Some(8),
                Some(8),
                Some(4),
                Some(4),
                None,
                None,
                None
            ],
            "SWARMLLM_QMATMUL_ROWS_TC_UNALIGNED=0 is set, or the rule moved"
        );
        for (dtype, rows, n, k) in [
            (GgmlDType::Q8_0, 1, 200, 512),
            (GgmlDType::Q8_0, 9, 200, 512),
            (GgmlDType::Q8_0, 8, 200, 864),
            (GgmlDType::Q8_0, 8, 200, 288),
            (GgmlDType::Q4K, 8, 2047, 512),
            (GgmlDType::Q4K, 1, 4096, 512),
            (GgmlDType::Q4K, 25, 4096, 512),
            (GgmlDType::Q4K, 8, 4096, 640),
            (GgmlDType::Q5K, 8, 4095, 512),
            (GgmlDType::Q5K, 1, 4096, 512),
            (GgmlDType::Q5K, 25, 4096, 512),
            (GgmlDType::Q6K, 8, 2047, 512),
            (GgmlDType::Q6K, 1, 4096, 512),
            (GgmlDType::Q6K, 25, 4096, 512),
            (GgmlDType::Q6K, 8, 4096, 640),
            (GgmlDType::Q3K, 8, 4096, 1024),
        ] {
            assert!(
                !rows_tc_takes(dtype, rows, n, k),
                "{dtype:?} rows={rows} {n} x {k} is not a row kernel's"
            );
        }
        // Row r of a matrix times 3^(r % 5): neighbours' scales differ by 3x.
        let scaled = |mut v: Vec<f32>, width: usize| -> Vec<f32> {
            for (r, row) in v.chunks_mut(width).enumerate() {
                let f = 3f32.powi((r % 5) as i32);
                row.iter_mut().for_each(|x| *x *= f);
            }
            v
        };
        let mut seed: u64 = 0x5851_f42d_4c95_7f2d;
        for (n, k) in [
            (200usize, 512usize),
            (1024, 3584),
            (2048, 1024),
            (200, 896),
            (1024, 1152),
            (300, 2880),
            (64, 576),
        ] {
            let w = Tensor::from_vec(scaled(values(&mut seed, n * k), k), (n, k), &card).unwrap();
            let q = QTensor::quantize(&w, GgmlDType::Q8_0).unwrap();
            let wq = q
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let mm = QMatMul::from_qtensor(q).unwrap();
            let other = QMatMul::from_qtensor(
                QTensor::quantize(
                    &Tensor::from_vec(values(&mut seed, n * k), (n, k), &card).unwrap(),
                    GgmlDType::Q8_0,
                )
                .unwrap(),
            )
            .unwrap();
            let a = scaled(values(&mut seed, 8 * k), k);
            let x8 = Tensor::from_vec(a.clone(), (8, k), &card).unwrap();
            let before = rows_tc_products();
            let all = mm.forward(&x8).unwrap().to_vec2::<f32>().unwrap();
            assert!(
                rows_tc_products() > before,
                "{n} x {k}: 8 rows did not take the row kernel"
            );
            // Each output against the size of ITS terms (the row pair's
            // scales differ by up to 81 x 81), so a swapped scale shows.
            let mut worst = 0f64;
            for (r, got_row) in all.iter().enumerate() {
                for (o, wrow) in wq.iter().enumerate() {
                    let (mut exact, mut size) = (0f64, 0f64);
                    for i in 0..k {
                        let t = f64::from(a[r * k + i]) * f64::from(wrow[i]);
                        exact += t;
                        size += t * t;
                    }
                    let off = (f64::from(got_row[o]) - exact).abs() / size.sqrt();
                    worst = worst.max(off);
                }
            }
            assert!(
                worst < 0.05,
                "{n} x {k}: off by {worst:.4} of an output's own terms"
            );
            // Each width's rows are the 8-row product's rows, bit for bit.
            for rows in 2..8 {
                let x = Tensor::from_vec(a[..rows * k].to_vec(), (rows, k), &card).unwrap();
                let got = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
                assert_eq!(
                    got[..],
                    all[..rows],
                    "{n} x {k}: {rows} rows are not the 8-row product's first {rows}"
                );
            }
            // Two weights sharing one quantized activation are their own products.
            let both = QMatMul::forward_shared(&x8, &[&mm, &other]).unwrap();
            let alone = other.forward(&x8).unwrap().to_vec2::<f32>().unwrap();
            assert_eq!(
                both[0].to_vec2::<f32>().unwrap(),
                all,
                "{n} x {k}: shared, first"
            );
            assert_eq!(
                both[1].to_vec2::<f32>().unwrap(),
                alone,
                "{n} x {k}: shared, second"
            );
            // Captured: the uncaptured product's bits.
            let stream = dev.cuda_stream();
            stream.context().bind_to_thread().unwrap();
            // SAFETY: a live stream of this device, captured THREAD_LOCAL as
            // `cuda_graph` captures a step.
            unsafe {
                result::stream::begin_capture(
                    stream.cu_stream(),
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            }
            .unwrap();
            let before = rows_tc_products();
            let out = mm.forward(&x8);
            let in_capture = rows_tc_products() - before;
            // SAFETY: the stream this thread began capturing.
            let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }.unwrap();
            let out = out.unwrap();
            assert!(!graph.is_null(), "{n} x {k}: the capture was invalidated");
            let mut exec: sys::CUgraphExec = std::ptr::null_mut();
            // SAFETY: a complete captured graph, flags 0, launched on the
            // stream it was captured from; both destroyed after the read back.
            unsafe {
                sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                    .result()
                    .unwrap();
                result::graph::launch(exec, stream.cu_stream()).unwrap();
            }
            let got = out.to_vec2::<f32>().unwrap();
            // SAFETY: both handles are live; the read back above waited for the launch.
            unsafe {
                result::graph::exec_destroy(exec).unwrap();
                result::graph::destroy(graph).unwrap();
            }
            assert!(
                in_capture > 0,
                "{n} x {k}: the captured product took another kernel"
            );
            assert_eq!(
                got, all,
                "{n} x {k}: the graph's answer is not the uncaptured product's"
            );
        }
    }
    /// 2-24 rows of a Q4_K or Q5_K weight of 4,096+ rows, or a Q6_K one of
    /// 2,048+, on the tensor-core row kernels (vendored candle
    /// `mul_mat_via_rows_tc`, `mul_mat_q{4,5,6}_k_rows_tc_{8,16,24}`):
    /// each row's outputs are that row's alone, bit for bit — the same whichever
    /// of the three widths carries it (2-8 rows ride the 8-row kernel, 9-16 the
    /// 16, 17-24 the 24) — a captured product is the uncaptured one's bits, a
    /// group sharing one activation (`QMatMul::forward_shared`) across the row
    /// kernel of TWO types and MMQ (a 1,024-row key) gives each its own
    /// product's bits — a Qwen 3.5's Q4_K gate and Q5_K QKV read one input, a
    /// Q4_K_M file's Q4_K keys and Q6_K values — and every answer is the f64
    /// product of the same quantized weight to the 8-bit activation. Shapes:
    /// 4,096 × 512 (two superblocks a row) and 4,136 × 1,024, whose last block of
    /// 64 rows holds 40; Q6_K adds 2,088 × 768, just past its line, whose
    /// 630-byte rows start at every even offset of a 16-byte window (the last
    /// row's window reaches 14 bytes past the weight, into its padding). Each
    /// weight row and each activation row is scaled by its own power of three,
    /// so a scale, minimum or sum paired with the wrong row is off by far more
    /// than the bound. Fails on the kernels before it: MMQ answers every width
    /// here, in another order. The 24-row kernels stage two steps where the 8-
    /// and 16-row ones stage three (Q6_K two at every width), so the widths'
    /// equality is also the check that the staging leaves the bits alone.
    #[test]
    fn a_few_rows_k_quant_product_on_the_tensor_cores_is_each_rows_own() {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        use candle_core::quantized::cuda::{rows_tc_products, rows_tc_takes};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let Ok(card) = Device::new_cuda(0) else {
            eprintln!("SKIPPED: no card");
            return;
        };
        let Device::Cuda(dev) = &card else {
            unreachable!("new_cuda made a card device")
        };
        assert!(
            [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K]
                .iter()
                .all(|&t| rows_tc_takes(t, 24, 4096, 512) && rows_tc_takes(t, 2, 4096, 512))
                && rows_tc_takes(GgmlDType::Q6K, 8, 2048, 512),
            "SWARMLLM_QMATMUL_ROWS_TC(_K, _K_FROM) is set: nothing below means anything"
        );
        // Row r of a matrix times 3^(r % 5): neighbours' scales differ by 3x.
        let scaled = |mut v: Vec<f32>, width: usize| -> Vec<f32> {
            for (r, row) in v.chunks_mut(width).enumerate() {
                let f = 3f32.powi((r % 5) as i32);
                row.iter_mut().for_each(|x| *x *= f);
            }
            v
        };
        let quantized = |seed: &mut u64, dtype: GgmlDType, n: usize, k: usize, scale: bool| {
            let v = values(seed, n * k);
            let v = if scale { scaled(v, k) } else { v };
            QTensor::quantize(&Tensor::from_vec(v, (n, k), &card).unwrap(), dtype).unwrap()
        };
        let mut seed: u64 = 0x2f8a_61c3_9d04_b7e5;
        let cases = [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K]
            .into_iter()
            .flat_map(|t| [(t, 4096usize, 512usize), (t, 4136, 1024)])
            .chain([(GgmlDType::Q6K, 2088, 768)]);
        for (dtype, n, k) in cases {
            // The twin reads the same activation: the next type round.
            let other = match dtype {
                GgmlDType::Q4K => GgmlDType::Q5K,
                GgmlDType::Q5K => GgmlDType::Q6K,
                _ => GgmlDType::Q4K,
            };
            let q = quantized(&mut seed, dtype, n, k, true);
            let wq = q
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let mm = QMatMul::from_qtensor(q).unwrap();
            let twin = QMatMul::from_qtensor(quantized(&mut seed, other, n, k, false)).unwrap();
            let key = QMatMul::from_qtensor(quantized(&mut seed, dtype, 1024, k, false)).unwrap();
            let a = scaled(values(&mut seed, 24 * k), k);
            let x24 = Tensor::from_vec(a.clone(), (24, k), &card).unwrap();
            let before = rows_tc_products();
            let all = mm.forward(&x24).unwrap().to_vec2::<f32>().unwrap();
            assert!(
                rows_tc_products() > before,
                "{dtype:?} {n} x {k}: 24 rows did not take the row kernel"
            );
            // Each output against the size of ITS terms; every third weight
            // row, and the last block's.
            let mut worst = 0f64;
            for (r, got_row) in all.iter().enumerate() {
                for (o, wrow) in wq.iter().enumerate() {
                    if o % 3 != 0 && o < n / 64 * 64 {
                        continue;
                    }
                    let (mut exact, mut size) = (0f64, 0f64);
                    for i in 0..k {
                        let t = f64::from(a[r * k + i]) * f64::from(wrow[i]);
                        exact += t;
                        size += t * t;
                    }
                    let off = (f64::from(got_row[o]) - exact).abs() / size.sqrt();
                    worst = worst.max(off);
                }
            }
            assert!(
                worst < 0.05,
                "{dtype:?} {n} x {k}: off by {worst:.4} of an output's own terms"
            );
            // Each width's rows are the 24-row product's rows, bit for bit —
            // from 2 rows, the fewest a k-quant takes (2026-11-30).
            for rows in 2..24 {
                let x = Tensor::from_vec(a[..rows * k].to_vec(), (rows, k), &card).unwrap();
                let before = rows_tc_products();
                let got = mm.forward(&x).unwrap().to_vec2::<f32>().unwrap();
                assert!(
                    rows_tc_products() > before,
                    "{dtype:?} {n} x {k}: {rows} rows took another kernel"
                );
                assert_eq!(
                    got[..],
                    all[..rows],
                    "{dtype:?} {n} x {k}: {rows} rows are not the 24-row product's first {rows}"
                );
            }
            // One group across both kernels: the row kernel, MMQ, the other
            // type's row kernel (reading the activation the first one quantized).
            let group = QMatMul::forward_shared(&x24, &[&mm, &key, &twin]).unwrap();
            let key_alone = key.forward(&x24).unwrap().to_vec2::<f32>().unwrap();
            let twin_alone = twin.forward(&x24).unwrap().to_vec2::<f32>().unwrap();
            assert_eq!(
                group[0].to_vec2::<f32>().unwrap(),
                all,
                "{dtype:?} {n} x {k}: shared, row kernel"
            );
            assert_eq!(
                group[1].to_vec2::<f32>().unwrap(),
                key_alone,
                "{dtype:?} {n} x {k}: shared, MMQ"
            );
            assert_eq!(
                group[2].to_vec2::<f32>().unwrap(),
                twin_alone,
                "{dtype:?} {n} x {k}: shared, twin"
            );
            // Captured: the uncaptured product's bits.
            let stream = dev.cuda_stream();
            stream.context().bind_to_thread().unwrap();
            // SAFETY: a live stream of this device, captured THREAD_LOCAL as
            // `cuda_graph` captures a step.
            unsafe {
                result::stream::begin_capture(
                    stream.cu_stream(),
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            }
            .unwrap();
            let before = rows_tc_products();
            let out = mm.forward(&x24);
            let in_capture = rows_tc_products() - before;
            // SAFETY: the stream this thread began capturing.
            let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }.unwrap();
            let out = out.unwrap();
            assert!(
                !graph.is_null(),
                "{dtype:?} {n} x {k}: the capture was invalidated"
            );
            let mut exec: sys::CUgraphExec = std::ptr::null_mut();
            // SAFETY: a complete captured graph, flags 0, launched on the
            // stream it was captured from; both destroyed after the read back.
            unsafe {
                sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                    .result()
                    .unwrap();
                result::graph::launch(exec, stream.cu_stream()).unwrap();
            }
            let got = out.to_vec2::<f32>().unwrap();
            // SAFETY: both handles are live; the read back above waited for the launch.
            unsafe {
                result::graph::exec_destroy(exec).unwrap();
                result::graph::destroy(graph).unwrap();
            }
            assert!(
                in_capture > 0,
                "{dtype:?} {n} x {k}: the captured product took another kernel"
            );
            assert_eq!(
                got, all,
                "{dtype:?} {n} x {k}: the graph's answer is not the uncaptured product's"
            );
        }
    }
}

#[cfg(test)]
mod tree_rope_rows_tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn table(rows: usize, width: usize, offset: f32) -> Tensor {
        let data: Vec<f32> = (0..rows * width).map(|i| i as f32 + offset).collect();
        Tensor::from_vec(data, (rows, width), &Device::Cpu).unwrap()
    }

    /// A tree's positions are made into an index once per forward and a
    /// table's rows gathered once, however many layers rope at them: every
    /// call after the first is handed the same rows, at the right positions.
    /// A second table (Gemma 3's windowed layers) gets rows of its own, and a
    /// job a pool thread runs inside the forward (gotcha #919) starts from
    /// nothing and leaves the forward's rows as they were.
    #[test]
    fn a_trees_rope_rows_are_made_once_per_forward() {
        let (cos, sin) = (table(16, 4, 0.0), table(16, 4, 1000.0));
        assert!(
            tree_rope_rows(3, &cos, &sin).unwrap().is_none(),
            "no tree, no rows"
        );
        let positions = vec![5u32, 6, 6];
        let _tree = RowPositions::new(positions.clone());
        let (c1, s1) = tree_rope_rows(3, &cos, &sin)
            .unwrap()
            .expect("a tree's rows");
        let index = Tensor::new(positions.as_slice(), &Device::Cpu).unwrap();
        let want = cos
            .index_select(&index, 0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(c1.to_vec2::<f32>().unwrap(), want);
        assert_eq!(
            s1.to_vec2::<f32>().unwrap(),
            sin.index_select(&index, 0)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap()
        );
        // The same tables again — the next rope, the next layer: the same rows.
        let (c2, s2) = tree_rope_rows(3, &cos.clone(), &sin.clone())
            .unwrap()
            .unwrap();
        assert_eq!(
            (c2.id(), s2.id()),
            (c1.id(), s1.id()),
            "gathered once per forward"
        );
        // Another table is gathered for itself, at the same positions.
        let (other_cos, other_sin) = (table(16, 4, 50.0), table(16, 4, 60.0));
        let (c3, _) = tree_rope_rows(3, &other_cos, &other_sin).unwrap().unwrap();
        assert_ne!(c3.id(), c1.id());
        assert_eq!(
            c3.to_vec2::<f32>().unwrap(),
            other_cos
                .index_select(&index, 0)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap()
        );
        {
            // A stolen job with a tree of its own: its own rows, not these.
            let _job = RowPositions::carried(Some(TreeScope {
                positions: vec![1, 2, 3],
                visibility: None,
                in_window: None,
                flow_walk: None,
            }));
            let (cj, _) = tree_rope_rows(3, &cos, &sin).unwrap().unwrap();
            assert_ne!(cj.id(), c1.id());
            assert_eq!(
                cj.to_vec2::<f32>().unwrap()[0],
                cos.to_vec2::<f32>().unwrap()[1]
            );
        }
        let (c4, _) = tree_rope_rows(3, &cos, &sin).unwrap().unwrap();
        assert_eq!(
            c4.id(),
            c1.id(),
            "the forward's rows outlive the job it ran"
        );
        assert!(
            tree_rope_rows(2, &cos, &sin).is_err(),
            "a forward of another length inside the tree is refused"
        );
    }
}

#[cfg(test)]
mod attention_sink_tests {
    use super::*;

    /// One row's attention with a sink, in f64: `softmax([scores, sink]) · [V; 0]`.
    fn reference(q: &[f32], keys: &[&[f32]], values: &[&[f32]], scale: f64, sink: f64) -> Vec<f64> {
        let scores: Vec<f64> = keys
            .iter()
            .map(|k| {
                q.iter()
                    .zip(*k)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = scores.iter().copied().fold(sink, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let den = weights.iter().sum::<f64>() + (sink - m).exp();
        let mut out = vec![0f64; values[0].len()];
        for (w, v) in weights.iter().zip(values) {
            for (o, x) in out.iter_mut().zip(*v) {
                *o += w * f64::from(*x) / den;
            }
        }
        out
    }

    fn values_of(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// gpt-oss's attention sinks (#390 item 2, step 5) take their share of each
    /// row's softmax on every path a layer's attention can take on the
    /// processor — the decode kernel, the prompt kernel, the grouped and the
    /// ungrouped matmul paths, and `standard_attention`'s dispatch to them —
    /// each against llama.cpp's expression in f64. A sink of `-inf` is no sink,
    /// bit for bit, in both kernels.
    #[test]
    fn sinks_take_their_share_on_every_processor_path() {
        let dev = Device::Cpu;
        let (n_head, n_kv, d, kv_len) = (4usize, 2usize, 16usize, 20usize);
        let n_rep = n_head / n_kv;
        let scale = crate::inference::attn_softmax::scale_from_head_dim(d);
        // Large enough against the scaled scores to matter, both ways.
        let sinks = vec![0.5f32, -1.0, 2.0, 0.0];
        let sink_tensor = Tensor::from_vec(sinks.clone(), (n_head,), &dev).unwrap();
        let held = AttentionSinks::new(sinks.clone(), &dev).unwrap();
        let k = Tensor::randn(0f32, 1.0, (1, n_kv, kv_len, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1.0, (1, n_kv, kv_len, d), &dev).unwrap();
        let kv = (values_of(&k), values_of(&v));

        for q_len in [1usize, 5] {
            let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, d), &dev).unwrap();
            let qv = values_of(&q);
            // Causal over the cache's last `q_len` positions.
            let offset = kv_len - q_len;
            let mask_data: Vec<f32> = (0..q_len)
                .flat_map(|i| {
                    (0..kv_len).map(move |j| {
                        if j > offset + i {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let mask = Tensor::from_vec(mask_data, (q_len, kv_len), &dev).unwrap();
            let mask = (q_len > 1).then_some(&mask);

            let mut want = Vec::new();
            for h in 0..n_head {
                let g = h / n_rep;
                for i in 0..q_len {
                    let row = &qv[(h * q_len + i) * d..][..d];
                    let seen = offset + i + 1;
                    let keys: Vec<&[f32]> = (0..seen)
                        .map(|j| &kv.0[(g * kv_len + j) * d..][..d])
                        .collect();
                    let vals: Vec<&[f32]> = (0..seen)
                        .map(|j| &kv.1[(g * kv_len + j) * d..][..d])
                        .collect();
                    want.extend(reference(row, &keys, &vals, scale, f64::from(sinks[h])));
                }
            }
            let check = |name: &str, got: &Tensor| {
                let got = values_of(got);
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (f64::from(*g) - w).abs())
                    .fold(0f64, f64::max);
                assert!(
                    worst < 1e-5,
                    "{q_len} positions, {name}: {worst} off llama.cpp's expression"
                );
            };

            let kernel = if q_len == 1 {
                crate::inference::decode_attn::gqa_decode_attention_cpu(
                    &q,
                    &k,
                    &v,
                    mask,
                    scale as f32,
                    None,
                    0,
                    Some(&sinks),
                )
            } else {
                crate::inference::prefill_attn::gqa_prefill_attention_cpu(
                    &q,
                    &k,
                    &v,
                    mask,
                    scale as f32,
                    None,
                    0,
                    Some(&sinks),
                )
            }
            .unwrap()
            .expect("the processor kernel takes this call");
            check("the processor kernel", &kernel);
            check(
                "standard_attention",
                &standard_attention(&q, &k, &v, mask, d, n_head, n_kv, None, 0, Some(&held))
                    .unwrap(),
            );
            check(
                "the grouped matmul path",
                &matmul_attention(&q, &k, &v, mask, d, n_head, n_kv, None, Some(&sink_tensor))
                    .unwrap(),
            );
            // Every query head on its own key/value head: the ungrouped path.
            let (ke, ve) = (
                candle_transformers::utils::repeat_kv(k.clone(), n_rep).unwrap(),
                candle_transformers::utils::repeat_kv(v.clone(), n_rep).unwrap(),
            );
            check(
                "the ungrouped matmul path",
                &matmul_attention(
                    &q,
                    &ke,
                    &ve,
                    mask,
                    d,
                    n_head,
                    n_head,
                    None,
                    Some(&sink_tensor),
                )
                .unwrap(),
            );

            // A sink of -inf is no sink, bit for bit.
            let none = vec![f32::NEG_INFINITY; n_head];
            let run = |s: Option<&[f32]>| {
                values_of(
                    &if q_len == 1 {
                        crate::inference::decode_attn::gqa_decode_attention_cpu(
                            &q,
                            &k,
                            &v,
                            mask,
                            scale as f32,
                            None,
                            0,
                            s,
                        )
                    } else {
                        crate::inference::prefill_attn::gqa_prefill_attention_cpu(
                            &q,
                            &k,
                            &v,
                            mask,
                            scale as f32,
                            None,
                            0,
                            s,
                        )
                    }
                    .unwrap()
                    .unwrap(),
                )
            };
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(run(Some(&none))), bits(run(None)), "{q_len} positions");
        }
    }

    /// A sink layer's prompt pass on a card takes the matmul path (flash
    /// reads no sink), and its weights leave the sink softmax as a view one
    /// column narrower than its rows — which the card's matmul refuses, where
    /// the processor's takes it. gpt-oss-20b's first card prompt failed so
    /// (2026-11-02, `[1, 8, 888, 111]` with a row stride of 112). Each path,
    /// over an f32 cache and a half one (a card keeps f16), against llama.cpp's
    /// expression in f64.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn sinks_take_their_share_on_the_cards_matmul_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED card attention sinks: no CUDA device ({e})");
                return;
            }
        };
        let cpu = Device::Cpu;
        // The unit test's shape, and gpt-oss-20b's heads over a fresh prompt.
        for (n_head, n_kv, d, q_len, kv_len) in [
            (4usize, 2usize, 16usize, 5usize, 20usize),
            (64, 8, 64, 37, 37),
        ] {
            let n_rep = n_head / n_kv;
            let scale = crate::inference::attn_softmax::scale_from_head_dim(d);
            let sinks: Vec<f32> = (0..n_head)
                .map(|h| [0.5f32, -1.0, 2.0, 0.0][h % 4])
                .collect();
            let q = Tensor::randn(0f32, 1.0, (1, n_head, q_len, d), &cpu).unwrap();
            let k = Tensor::randn(0f32, 1.0, (1, n_kv, kv_len, d), &cpu).unwrap();
            let v = Tensor::randn(0f32, 1.0, (1, n_kv, kv_len, d), &cpu).unwrap();
            let offset = kv_len - q_len;
            let mask_data: Vec<f32> = (0..q_len)
                .flat_map(|i| {
                    (0..kv_len).map(move |j| {
                        if j > offset + i {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            let mask = Tensor::from_vec(mask_data, (q_len, kv_len), &card).unwrap();
            for half in [false, true] {
                // The reference reads the cache as the card holds it.
                let (k, v) = if half {
                    let round = |t: &Tensor| {
                        t.to_dtype(DType::F16)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap()
                    };
                    (round(&k), round(&v))
                } else {
                    (k.clone(), v.clone())
                };
                let (qv, kv, vv) = (values_of(&q), values_of(&k), values_of(&v));
                let mut want = Vec::new();
                for h in 0..n_head {
                    let g = h / n_rep;
                    for i in 0..q_len {
                        let row = &qv[(h * q_len + i) * d..][..d];
                        let seen = offset + i + 1;
                        let keys: Vec<&[f32]> = (0..seen)
                            .map(|j| &kv[(g * kv_len + j) * d..][..d])
                            .collect();
                        let vals: Vec<&[f32]> = (0..seen)
                            .map(|j| &vv[(g * kv_len + j) * d..][..d])
                            .collect();
                        want.extend(reference(row, &keys, &vals, scale, f64::from(sinks[h])));
                    }
                }
                let cache_dtype = if half { DType::F16 } else { DType::F32 };
                let on_card =
                    |t: &Tensor| t.to_dtype(cache_dtype).unwrap().to_device(&card).unwrap();
                let (qc, kc, vc) = (q.to_device(&card).unwrap(), on_card(&k), on_card(&v));
                let sink_tensor = Tensor::from_vec(sinks.clone(), (n_head,), &card).unwrap();
                let held = AttentionSinks::new(sinks.clone(), &card).unwrap();
                let check = |name: &str, got: candle_core::Result<Tensor>| {
                    let got = values_of(
                        &got.unwrap_or_else(|e| panic!("{name}, {n_head} heads, half {half}: {e}"))
                            .to_device(&cpu)
                            .unwrap(),
                    );
                    let worst = got
                        .iter()
                        .zip(&want)
                        .map(|(g, w)| (f64::from(*g) - w).abs())
                        .fold(0f64, f64::max);
                    assert!(
                        worst < 1e-4,
                        "{name}, {n_head} heads, half {half}: {worst} off llama.cpp's expression"
                    );
                };
                check(
                    "standard_attention",
                    standard_attention(
                        &qc,
                        &kc,
                        &vc,
                        Some(&mask),
                        d,
                        n_head,
                        n_kv,
                        None,
                        0,
                        Some(&held),
                    ),
                );
                // The matmul path reads f32: `standard_attention` widens a half
                // cache before it, as these direct calls must.
                let (kw, vw) = (
                    kc.to_dtype(DType::F32).unwrap(),
                    vc.to_dtype(DType::F32).unwrap(),
                );
                check(
                    "the grouped matmul path",
                    matmul_attention(
                        &qc,
                        &kw,
                        &vw,
                        Some(&mask),
                        d,
                        n_head,
                        n_kv,
                        None,
                        Some(&sink_tensor),
                    ),
                );
                let (ke, ve) = (
                    candle_transformers::utils::repeat_kv(kw, n_rep).unwrap(),
                    candle_transformers::utils::repeat_kv(vw, n_rep).unwrap(),
                );
                check(
                    "the ungrouped matmul path",
                    matmul_attention(
                        &qc,
                        &ke,
                        &ve,
                        Some(&mask),
                        d,
                        n_head,
                        n_head,
                        None,
                        Some(&sink_tensor),
                    ),
                );
            }
        }
    }
}
