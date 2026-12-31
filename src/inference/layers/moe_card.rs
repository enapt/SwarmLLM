//! The card's grouped mixture-of-experts products: every chosen (token, expert)
//! pair of one projection in ONE launch of the vendored candle-kernels
//! `moe_gemm_gguf` (one row per pair, a decode step) or `moe_gemm_gguf_prefill`
//! (tensor cores, a prompt) — `MoeFfn::stacked_products` is the caller.
//!
//! This is candle-nn 0.10.1's `moe::moe_gemm_gguf`, read 2026-10-16, with the
//! quant types of the vendored kernels: theirs stop at Q8_0 and Q2_K-Q6_K, and
//! ours add the 32-block types (Q4_0, Q4_1, Q5_0, Q5_1) and MXFP4 (gpt-oss's
//! experts, FUTURE_WORK #390 step 7: llama.cpp's `vec_dot_mxfp4_q8_1` and
//! `dequantize_mxfp4`, the activation still Q8_1), IQ4_NL and IQ4_XS, and NVFP4
//! (#404). A row whose width is not
//! a multiple of 256 cannot hold a K-quant, so llama.cpp's quantizer stores it in
//! one of these (`tensor_type_fallback` in `llama-quant.cpp`): every Gemma 4
//! 26B-A4B upload's down experts (704 wide) — before, each such layer ran one
//! expert at a time on a card, and its RAM-held experts read a prompt on the
//! processor (FUTURE_WORK #292). [`kernel_type`] is the one list of what the
//! kernels read; `StackedExperts::fit` asks it.

use super::Activation;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Result, Tensor};

/// The vendored kernels' id for `dtype` (`quant_type` / `gguf_type` in
/// `candle-kernels/src/moe/moe_gguf.cu` and `moe_wmma_gguf.cu`), or `None` for a
/// type they do not read.
pub(crate) fn kernel_type(dtype: GgmlDType) -> Option<i32> {
    match dtype {
        GgmlDType::Q8_0 => Some(0),
        GgmlDType::Q4K => Some(1),
        GgmlDType::Q2K => Some(2),
        GgmlDType::Q3K => Some(3),
        GgmlDType::Q5K => Some(4),
        GgmlDType::Q6K => Some(5),
        GgmlDType::Q4_0 => Some(15),
        GgmlDType::Q4_1 => Some(16),
        GgmlDType::Q5_0 => Some(17),
        GgmlDType::Q5_1 => Some(18),
        GgmlDType::Mxfp4 => Some(19),
        GgmlDType::Iq4Nl => Some(20),
        GgmlDType::Iq4Xs => Some(21),
        GgmlDType::Nvfp4 => Some(22),
        GgmlDType::Iq2Xxs => Some(23),
        GgmlDType::Iq2Xs => Some(24),
        GgmlDType::Iq2S => Some(25),
        GgmlDType::Iq3Xxs => Some(26),
        GgmlDType::Iq3S => Some(27),
        GgmlDType::Iq1S => Some(28),
        GgmlDType::Iq1M => Some(29),
        GgmlDType::Q2_0 => Some(30),
        _ => None,
    }
}

/// Where a projection's experts are for [`moe_gemm_gguf`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
pub(crate) enum ExpertWeights<'a> {
    /// The file's stack `[n_experts, n, k]` on the card: expert `e` at
    /// `e × stride`.
    Stack(&'a QTensor),
    /// Each expert at its own address — an expert bank's `where` row
    /// (`moe_bank::ExpertBank::where_address`): a slot on the card, or its
    /// place in mapped host memory (#366 (5)).
    At {
        where_address: u64,
        dtype: GgmlDType,
        dims: (usize, usize, usize),
    },
}

#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))] // read by the card build only
impl ExpertWeights<'_> {
    fn dtype(&self) -> GgmlDType {
        match self {
            Self::Stack(w) => w.dtype(),
            Self::At { dtype, .. } => *dtype,
        }
    }
}

/// `input` [m, k] f32 on a card through `weights` [n_experts, n, k], each row of
/// `sorted_token_ids` (the (token, pick) pairs sorted by expert, `expert_ids`
/// beside them) through its expert: [m · topk, n] f32, each row scaled by its
/// pick's weight in `topk_weights` when given. `prompt` sends it to the
/// tensor-core kernel, its input in f16, which needs the pairs sorted; the
/// one-row kernel takes `None` — pair r is row r, `expert_ids` the picks in
/// their own order.
#[cfg(feature = "candle-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gemm_gguf(
    input: &Tensor,
    weights: ExpertWeights<'_>,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: Option<&Tensor>,
    experts_ids: &Tensor,
    topk: usize,
    prompt: bool,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Storage};
    use core::ffi::c_void;

    if input.dtype() != DType::F32 {
        candle_core::bail!("moe_gemm_gguf only accepts f32 inputs");
    }
    let (mut size_m, size_k) = input.dims2()?;
    if topk_weights.is_none() {
        size_m *= topk;
    }
    let (num_experts, size_n, size_k1) = match weights {
        ExpertWeights::Stack(w) => w.shape().dims3()?,
        ExpertWeights::At { dims, .. } => dims,
    };
    if size_k != size_k1 {
        candle_core::bail!("moe_gemm_gguf: input width {size_k} against weight {size_k1}");
    }
    if size_k % 8 != 0 {
        candle_core::bail!("moe_gemm_gguf: input width {size_k} is not a multiple of 8");
    }
    let Some(gguf_dtype) = kernel_type(weights.dtype()) else {
        candle_core::bail!("moe_gemm_gguf does not read {:?} weights", weights.dtype());
    };
    let dev = input.device().as_cuda_device()?;
    let (weight_ptr, where_ptr) = match weights {
        ExpertWeights::Stack(w) => (w.device_ptr()?, std::ptr::null()),
        ExpertWeights::At { where_address, .. } => {
            if prompt {
                candle_core::bail!(
                    "moe_gemm_gguf reads a prompt from a stack, never an expert bank"
                )
            }
            (std::ptr::null(), where_address as *const u64)
        }
    };

    let topk_weights = topk_weights.as_ref().map(|w| w.storage_and_layout());
    let topk_weights_ptr = match &topk_weights {
        Some((storage, _)) => match &**storage {
            Storage::Cuda(c) => {
                let w = c.as_cuda_slice::<f32>()?;
                w.device_ptr(w.stream()).0 as *const f32
            }
            _ => candle_core::bail!("topk_weights must be a cuda tensor"),
        },
        None => std::ptr::null(),
    };
    if prompt && sorted_token_ids.is_none() {
        candle_core::bail!("moe_gemm_gguf reads a prompt's pairs sorted by expert");
    }
    let sorted_token_ids = sorted_token_ids.map(|t| t.storage_and_layout());
    let sorted_token_ids = match &sorted_token_ids {
        Some((storage, _)) => match &**storage {
            Storage::Cuda(c) => Some(c.as_cuda_slice::<u32>()?),
            _ => candle_core::bail!("sorted_token_ids must be a cuda tensor"),
        },
        None => None,
    };
    let (experts_ids, _) = experts_ids.storage_and_layout();
    let experts_ids = match &*experts_ids {
        Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => candle_core::bail!("experts_ids must be a cuda tensor"),
    };

    // Every (pair, output column) is assigned by either kernel — no zero-fill,
    // as candle-nn allocates it.
    let output = unsafe { dev.alloc::<f32>(size_m * size_n) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    // Null: pair r is row r (`moe_gguf.cu`), the picks in their own order.
    let token_ids_ptr = match sorted_token_ids {
        Some(t) => t.device_ptr(t.stream()).0 as *const i32,
        None => std::ptr::null(),
    };
    let expert_ids_ptr = experts_ids.device_ptr(experts_ids.stream()).0 as *const i32;
    let output_ptr = output.device_ptr(output.stream()).0 as *mut c_void;
    unsafe {
        if prompt {
            let input = input.to_dtype(DType::F16)?;
            let (input, _) = input.storage_and_layout();
            let input_ptr = match &*input {
                Storage::Cuda(c) => {
                    let c = c.as_cuda_slice::<half::f16>()?;
                    c.device_ptr(c.stream()).0 as *const c_void
                }
                _ => candle_core::bail!("input must be a cuda tensor"),
            };
            ffi::moe_gemm_gguf_prefill(
                input_ptr,
                weight_ptr,
                token_ids_ptr,
                expert_ids_ptr,
                topk_weights_ptr,
                output_ptr,
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                0, // f16 input
                gguf_dtype,
                stream,
            );
        } else {
            let (input, _) = input.storage_and_layout();
            let input = match &*input {
                Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle_core::bail!("input must be a cuda tensor"),
            };
            ffi::moe_gemm_gguf_where(
                input.device_ptr(input.stream()).0 as *const f32,
                weight_ptr as *const c_void,
                where_ptr,
                token_ids_ptr,
                expert_ids_ptr,
                topk_weights_ptr,
                output_ptr,
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                gguf_dtype,
                stream,
            );
        }
    }
    let output = candle_core::CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Tensor::from_storage(
        Storage::Cuda(output),
        (size_m, size_n),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(not(feature = "candle-cuda"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gemm_gguf(
    _input: &Tensor,
    _weights: ExpertWeights<'_>,
    _topk_weights: &Option<Tensor>,
    _sorted_token_ids: Option<&Tensor>,
    _experts_ids: &Tensor,
    _topk: usize,
    _prompt: bool,
) -> Result<Tensor> {
    candle_core::bail!("moe_gemm_gguf runs on a card only")
}

/// The kernel `SWARMLLM_MOE_CARD_PROMPT` asks for past the one-row kernel's
/// widths, `None` where [`super::expert_kernel`] chooses: `wmma` candle's f16
/// tensor-core kernel (`moe_gemm_gguf` with `prompt`), `rows` its one-row one —
/// the A/B inside one binary. Read once.
pub(crate) fn prompt_kernel_asked() -> Option<super::ExpertKernel> {
    static ASKED: std::sync::OnceLock<Option<super::ExpertKernel>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(
        || match std::env::var("SWARMLLM_MOE_CARD_PROMPT").as_deref() {
            Ok("wmma") => Some(super::ExpertKernel::F16),
            Ok("rows") => Some(super::ExpertKernel::OneRow),
            _ => None,
        },
    )
}

/// Which input row a pair reads in [`MmqPairs::product`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairRows {
    /// Its token's row of the layer's input: gate and up.
    Token,
    /// Its own row of the activation gate and up made: down.
    Pair,
}

/// A prompt chunk's (token, pick) pairs, grouped by expert, set up for
/// llama.cpp's int8 tensor-core MMQ — its MUL_MAT_ID, every expert's pairs in
/// one launch (vendored candle `quantized::cuda::ExpertPairs`). candle's f16
/// kernel multiplied a Qwen3-30B-A3B prompt's experts at ~1.2 TFLOPS on an
/// RTX 3070 Laptop: 81-83 ms a layer for 1,276 tokens, 4.7 s of the chunk's
/// 4.9 s (2026-12-18, `SWARMLLM_PROFILE=1 SWARMLLM_PROFILE_SYNC=1`). Each
/// pair's row is quantized to Q8_1, as llama.cpp's own prompt pass does on
/// such a card (`ggml_cuda_should_use_mmq`); the products are bit-for-bit
/// repeatable (each expert's pairs in pair order, no atomics: a stream-k tile
/// is finished by a fixup kernel). It needs no sort, so a chunk is not held to
/// the 4,096 pairs candle's arg-sort takes ([`MMQ_PAIRS_PER_CALL`]).
/// Prior art: llama.cpp `ggml_cuda_mul_mat_q` with `ids` (4b1a27fa0eb8).
#[cfg(feature = "candle-cuda")]
pub(crate) struct MmqPairs {
    pairs: candle_core::quantized::cuda::ExpertPairs,
    pair_count: usize,
    /// The layer's input as gate read it, kept for up where its weight reads
    /// the same scale layout. A chunk's `Token` rows are always its input.
    tokens: std::cell::RefCell<Option<candle_core::quantized::cuda::QuantizedPairs>>,
}

/// The most (token, pick) pairs one [`MmqPairs`] takes: 2,048 tokens of eight
/// picks. Its buffers are a few hundred MB at most (down's output, a row of
/// the model's width a pair, in f32), and a split's prompt chunk is sized from
/// what its last forward measured (`SplitModel::prompt_reader`).
pub(crate) const MMQ_PAIRS_PER_CALL: usize = 16_384;

/// Whether [`MmqPairs`] would take a prompt chunk of these experts on
/// `device` — asked before the chunk is routed, so a bank never is.
#[cfg(feature = "candle-cuda")]
pub(crate) fn mmq_may_take(weights: [ExpertWeights<'_>; 3], device: &candle_core::Device) -> bool {
    use candle_core::quantized::cuda::ExpertPairs;
    let Ok(dev) = device.as_cuda_device() else {
        return false;
    };
    prompt_kernel_asked().is_none()
        && weights.iter().all(|w| match w {
            ExpertWeights::Stack(q) => ExpertPairs::takes(dev, q.dtype()),
            ExpertWeights::At { .. } => false,
        })
}

/// Would [`mmq_may_take`] say yes to a stack of experts of these formats on
/// `device` — asked by the loader, before any stack is made?
#[cfg(feature = "candle-cuda")]
pub(crate) fn mmq_may_take_stacks_of(
    formats: [candle_core::quantized::GgmlDType; 3],
    device: &candle_core::Device,
) -> bool {
    use candle_core::quantized::cuda::ExpertPairs;
    device.as_cuda_device().is_ok_and(|dev| {
        prompt_kernel_asked().is_none() && formats.iter().all(|&f| ExpertPairs::takes(dev, f))
    })
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn mmq_may_take_stacks_of(
    _formats: [candle_core::quantized::GgmlDType; 3],
    _device: &candle_core::Device,
) -> bool {
    false
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn mmq_may_take(
    _weights: [ExpertWeights<'_>; 3],
    _device: &candle_core::Device,
) -> bool {
    false
}

#[cfg(feature = "candle-cuda")]
impl MmqPairs {
    /// `None` where MMQ does not take this chunk: switched off, a weight it
    /// does not read or one in an expert bank, no card memory for the ids.
    /// `ids` are the chunk's picks as the router made them: `[tokens * topk]`
    /// u32, pair r token r / topk's pick r % topk, starting its own storage.
    pub(crate) fn new(
        weights: [ExpertWeights<'_>; 3],
        ids: &Tensor,
        tokens: usize,
        topk: usize,
    ) -> Result<Option<Self>> {
        use candle_core::quantized::cuda::ExpertPairs;
        use candle_core::Storage;
        if !mmq_may_take(weights, ids.device()) {
            return Ok(None);
        }
        let dev = ids.device().as_cuda_device()?;
        let mut n_experts = None;
        for w in weights {
            let ExpertWeights::Stack(q) = w else {
                return Ok(None);
            };
            let (e, _, _) = q.shape().dims3()?;
            if n_experts.is_some_and(|n| n != e) {
                return Ok(None);
            }
            n_experts = Some(e);
        }
        let Some(n_experts) = n_experts else {
            return Ok(None);
        };
        let (storage, layout) = ids.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            candle_core::bail!("MmqPairs: the picks must be on the card")
        };
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("MmqPairs: the picks must start their own storage")
        }
        let made = ExpertPairs::new(dev, c.as_cuda_slice::<u32>()?, tokens, topk, n_experts)?;
        Ok(made.map(|pairs| Self {
            pairs,
            pair_count: tokens * topk,
            tokens: std::cell::RefCell::new(None),
        }))
    }

    /// Every pair's row of `input` (one a token, or one a pair, as `rows`
    /// says; f32, starting its own storage) through its expert of `weights`:
    /// `[pairs, n]` f32, row r pair r's. `None`: refused or no room — the
    /// caller's older kernel takes this projection.
    pub(crate) fn product(
        &self,
        input: &Tensor,
        rows: PairRows,
        weights: ExpertWeights<'_>,
    ) -> Result<Option<Tensor>> {
        use candle_core::op::BackpropOp;
        use candle_core::quantized::cuda::PairInput;
        use candle_core::Storage;
        let ExpertWeights::Stack(w) = weights else {
            return Ok(None);
        };
        let (_, n, k) = w.shape().dims3()?;
        let (storage, layout) = input.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            candle_core::bail!("MmqPairs::product: the input must be on the card")
        };
        if !layout.is_contiguous() || layout.start_offset() != 0 || input.dims2()?.1 != k {
            candle_core::bail!(
                "MmqPairs::product: input {:?} against weights {:?}",
                input.shape(),
                w.shape()
            )
        }
        let slice = c.as_cuda_slice::<f32>()?;
        let out = match rows {
            PairRows::Token => {
                let mut kept = self.tokens.borrow_mut();
                if !kept.as_ref().is_some_and(|q| q.serves(w.dtype())) {
                    *kept = self.pairs.quantize(slice, k, PairInput::Token, w.dtype())?;
                }
                match kept.as_ref() {
                    Some(q) => self.pairs.matmul(q, w)?,
                    None => None,
                }
            }
            PairRows::Pair => match self.pairs.quantize(slice, k, PairInput::Pair, w.dtype())? {
                Some(q) => self.pairs.matmul(&q, w)?,
                None => None,
            },
        };
        Ok(out.map(|s| {
            Tensor::from_storage(
                Storage::Cuda(s),
                (self.pair_count, n),
                BackpropOp::none(),
                false,
            )
        }))
    }
}

/// The processor build's [`MmqPairs`]: it never takes a chunk.
#[cfg(not(feature = "candle-cuda"))]
pub(crate) enum MmqPairs {}

#[cfg(not(feature = "candle-cuda"))]
impl MmqPairs {
    pub(crate) fn new(
        _weights: [ExpertWeights<'_>; 3],
        _ids: &Tensor,
        _tokens: usize,
        _topk: usize,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    pub(crate) fn product(
        &self,
        _input: &Tensor,
        _rows: PairRows,
        _weights: ExpertWeights<'_>,
    ) -> Result<Option<Tensor>> {
        match *self {}
    }
}

/// `SWARMLLM_MOE_GATE_UP=apart` gives a decode step's gate and up products
/// back their own launches and the SiLU its own (`moe_gemm_gguf` twice, then
/// `fast_math::silu_mul`) — the A/B for [`gate_and_up`] inside one binary.
/// Read once.
#[cfg(feature = "candle-cuda")]
pub(crate) fn gate_up_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_MOE_GATE_UP").as_deref() != Ok("apart")
            // The staged read is kept for its own A/B, of the one-row kernel.
            && std::env::var("SWARMLLM_MOE_ROW_READ").as_deref() != Ok("staged")
    })
}

/// A decode step's `silu(x · gate) * (x · up)` for every pair — pair r token
/// r / `topk`'s pick r % `topk`, `expert_ids` the picks in their own order —
/// in ONE launch (vendored `moe_gguf.cu`, `moe_gemm_gguf_silu_kernel`) where
/// [`moe_gemm_gguf`] twice and `fast_math::silu_mul` made three, each product
/// after its own quantize of `input`: the same bits (`input` is quantized
/// once, as each of the two did; each warp sums both rows as the one-row
/// kernel sums one; the product is `silu_mul_f32`'s expression).
/// `[input rows · topk, n]` f32. `None` where it does not apply — gate and up
/// of different types or shapes, a type the kernels do not read, an activation
/// they do not write (GELU), biases that are not on the card, or
/// `SWARMLLM_MOE_GATE_UP=apart` — and the caller makes the three.
///
/// `activation`: SiLU, or gpt-oss's clamped SwiGLU, `fast_math::swiglu_oai_mul`'s
/// expression. `biases`: each expert's own on its gate and up outputs
/// (`[experts, n]` f32), added before the activation — five launches more, apart.
#[cfg(feature = "candle-cuda")]
pub(crate) fn gate_and_up(
    input: &Tensor,
    (gate, up): (ExpertWeights<'_>, ExpertWeights<'_>),
    expert_ids: &Tensor,
    topk: usize,
    activation: Activation,
    biases: Option<(&Tensor, &Tensor)>,
) -> Result<Option<Tensor>> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Storage};
    use core::ffi::c_void;

    if !gate_up_fused() || input.dtype() != DType::F32 || !input.device().is_cuda() {
        return Ok(None);
    }
    let dims = |w: ExpertWeights<'_>| -> Result<(usize, usize, usize)> {
        match w {
            ExpertWeights::Stack(t) => t.shape().dims3(),
            ExpertWeights::At { dims, .. } => Ok(dims),
        }
    };
    let (num_experts, size_n, size_k1) = dims(gate)?;
    if dims(up)? != (num_experts, size_n, size_k1) || gate.dtype() != up.dtype() {
        return Ok(None);
    }
    let Some(gguf_dtype) = kernel_type(gate.dtype()) else {
        return Ok(None);
    };
    let (rows, size_k) = input.dims2()?;
    if size_k != size_k1 || size_k % 8 != 0 || topk == 0 || !input.is_contiguous() {
        return Ok(None);
    }
    let size_m = rows * topk;
    if expert_ids.elem_count() != size_m || expert_ids.dtype() != DType::U32 {
        return Ok(None);
    }
    let oai_limit = match activation {
        Activation::SiLU => 0.0,
        Activation::SwigluOai => crate::inference::fast_math::SWIGLU_OAI_LIMIT,
        Activation::Gelu | Activation::Situ => return Ok(None),
    };
    let (gate_bias, up_bias) = match biases {
        None => (0, 0),
        Some((g, u)) => {
            let at = |t| bias_address(t, (num_experts, size_n), input);
            let (Some(g), Some(u)) = (at(g)?, at(u)?) else {
                return Ok(None);
            };
            (g, u)
        }
    };
    let pointers = |w: ExpertWeights<'_>| -> Result<(*const c_void, *const u64)> {
        Ok(match w {
            ExpertWeights::Stack(t) => (t.device_ptr()? as *const c_void, std::ptr::null()),
            ExpertWeights::At { where_address, .. } => {
                (std::ptr::null(), where_address as *const u64)
            }
        })
    };
    let (gate_ptr, gate_where) = pointers(gate)?;
    let (up_ptr, up_where) = pointers(up)?;
    let dev = input.device().as_cuda_device()?;
    // Every (pair, output column) is assigned — no zero-fill.
    let output = unsafe { dev.alloc::<f32>(size_m * size_n) }?;
    {
        let (input_storage, input_layout) = input.storage_and_layout();
        let Storage::Cuda(input_c) = &*input_storage else {
            return Ok(None);
        };
        let input_s = input_c.as_cuda_slice::<f32>()?;
        let input_at =
            input_s.device_ptr(input_s.stream()).0 + (input_layout.start_offset() * 4) as u64;
        let (ids_storage, ids_layout) = expert_ids.storage_and_layout();
        let Storage::Cuda(ids_c) = &*ids_storage else {
            return Ok(None);
        };
        if !ids_layout.is_contiguous() {
            return Ok(None);
        }
        let ids_s = ids_c.as_cuda_slice::<u32>()?;
        let ids_at = ids_s.device_ptr(ids_s.stream()).0 + (ids_layout.start_offset() * 4) as u64;
        let output_at = output.device_ptr(output.stream()).0;
        let stream = dev.cuda_stream().cu_stream() as i64;
        // SAFETY: `input` is `rows * size_k` contiguous f32 from `input_at`,
        // `expert_ids` `size_m` u32 from `ids_at`, `output` holds
        // `size_m * size_n`; gate and up are the layer's weights of one type
        // and shape — a stack alive on the card, or a bank's `where` table
        // naming every expert — and the biases, where there are, `num_experts *
        // size_n` f32 each (`bias_address`), all read on the device's one stream.
        unsafe {
            ffi::moe_gemm_gguf_silu_where(
                input_at as *const f32,
                gate_ptr,
                gate_where,
                up_ptr,
                up_where,
                ids_at as *const i32,
                output_at as *mut f32,
                gate_bias as *const f32,
                up_bias as *const f32,
                oai_limit,
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                gguf_dtype,
                stream,
            );
        }
    }
    let output = candle_core::CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(output),
        (size_m, size_n),
        BackpropOp::none(),
        false,
    )))
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn gate_and_up(
    _input: &Tensor,
    _gate_up: (ExpertWeights<'_>, ExpertWeights<'_>),
    _expert_ids: &Tensor,
    _topk: usize,
    _activation: Activation,
    _biases: Option<(&Tensor, &Tensor)>,
) -> Result<Option<Tensor>> {
    Ok(None)
}

/// Where a product's kernel reads each expert's bias (`[experts, n]`, `dims`):
/// `None` unless `bias` is that, contiguous f32, on `beside`'s card.
#[cfg(feature = "candle-cuda")]
fn bias_address(bias: &Tensor, dims: (usize, usize), beside: &Tensor) -> Result<Option<u64>> {
    if bias.dims() != [dims.0, dims.1]
        || bias.dtype() != candle_core::DType::F32
        || !bias.is_contiguous()
        || !bias.device().same_device(beside.device())
    {
        return Ok(None);
    }
    super::moe_bank::card_address(bias).map(Some)
}

/// `SWARMLLM_MOE_DOWN_SUM=apart` gives a decode step's down product back its
/// own launch and the sum over the picks its own ([`moe_gemm_gguf`], then
/// [`sum_over_picks`]) — the A/B for [`down_and_sum`] inside one binary.
/// Read once.
#[cfg(feature = "candle-cuda")]
fn down_sum_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWARMLLM_MOE_DOWN_SUM").as_deref() != Ok("apart")
            // The staged read is kept for its own A/B, of the one-row kernel.
            && std::env::var("SWARMLLM_MOE_ROW_READ").as_deref() != Ok("staged")
    })
}

/// Does [`down_and_sum`] make a decode step's down product of `down` weights
/// (`[experts, n, k]`) for `topk` picks a token? What a bank asks before it
/// leaves picks out of the step (`ExpertBank::may_be_answered`): the launches
/// apart have no way to pass one by.
#[cfg(feature = "candle-cuda")]
pub(crate) fn down_sums_for_a_step(
    down: GgmlDType,
    dims: (usize, usize, usize),
    topk: usize,
) -> bool {
    down_sum_fused()
        && route_kernels()
        && (1..=SUM_MOST_PICKS).contains(&topk)
        && kernel_type(down).is_some()
        && dims.2 % 8 == 0
}

/// A decode step's down product and each token's sum over its `topk` picks
/// in ONE launch (vendored `moe_gguf.cu`, `moe_gemm_gguf_sum_kernel`):
/// `[tokens, n]` f32, row t = the sum over j of `weights[t·topk + j]` ×
/// (`act` row t·topk + j through expert `expert_ids[t·topk + j]`'s down
/// rows) — what [`moe_gemm_gguf`] weighted by the picks and
/// [`sum_over_picks`] after it make, bit for bit (each pick's row is summed
/// as the one-row kernel sums it and weighed by one rounded multiply; the k
/// values are added in `moe_sum_picks`' tree). `None` where it does not apply
/// — more than [`SUM_MOST_PICKS`] picks, a type the kernels do not read,
/// [`route_kernels`] off (candle sums) or `SWARMLLM_MOE_DOWN_SUM=apart` —
/// and the caller makes the two.
///
/// `bias`: each expert's own on its down outputs (`[experts, n]` f32, gpt-oss),
/// added before the weight; `None` where it is not on the card.
///
/// `into`: added to that sum of the same tokens instead of making one — the
/// picks a late answer leaves to the card (`moe_bank::ExpertBank::answer`).
#[cfg(feature = "candle-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn down_and_sum(
    act: &Tensor,
    down: ExpertWeights<'_>,
    weights: &Tensor,
    expert_ids: &Tensor,
    tokens: usize,
    topk: usize,
    bias: Option<&Tensor>,
    into: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Storage};
    use core::ffi::c_void;

    if !down_sum_fused()
        || !route_kernels()
        || topk == 0
        || topk > SUM_MOST_PICKS
        || tokens == 0
        || act.dtype() != DType::F32
        || !act.device().is_cuda()
    {
        return Ok(None);
    }
    let (num_experts, size_n, size_k1) = match down {
        ExpertWeights::Stack(t) => t.shape().dims3()?,
        ExpertWeights::At { dims, .. } => dims,
    };
    let Some(gguf_dtype) = kernel_type(down.dtype()) else {
        return Ok(None);
    };
    let (pairs, size_k) = act.dims2()?;
    let pair_count = tokens * topk;
    if pairs != pair_count
        || size_k != size_k1
        || size_k % 8 != 0
        || !act.is_contiguous()
        || weights.elem_count() != pair_count
        || weights.dtype() != DType::F32
        || expert_ids.elem_count() != pair_count
        || expert_ids.dtype() != DType::U32
        || tokens > 65_535
    {
        return Ok(None);
    }
    let bias_at = match bias {
        None => 0,
        Some(b) => match bias_address(b, (num_experts, size_n), act)? {
            Some(at) => at,
            None => return Ok(None),
        },
    };
    let (weight_ptr, where_ptr) = match down {
        ExpertWeights::Stack(t) => (t.device_ptr()? as *const c_void, std::ptr::null()),
        ExpertWeights::At { where_address, .. } => (std::ptr::null(), where_address as *const u64),
    };
    let dev = act.device().as_cuda_device()?;
    // Every (token, output column) is assigned — no zero-fill.
    let output = match into {
        None => Some(unsafe { dev.alloc::<f32>(tokens * size_n) }?),
        Some(sum) if sum.dims() == [tokens, size_n] && sum.dtype() == DType::F32 => None,
        Some(sum) => candle_core::bail!("{:?} is not a step's sum", sum.shape()),
    };
    {
        // A contiguous card tensor's first element, or `None`.
        macro_rules! first {
            ($t:expr, $ty:ty) => {{
                let (storage, layout) = $t.storage_and_layout();
                match &*storage {
                    Storage::Cuda(c) if layout.is_contiguous() => {
                        let s = c.as_cuda_slice::<$ty>()?;
                        let at = s.device_ptr(s.stream()).0
                            + (layout.start_offset() * std::mem::size_of::<$ty>()) as u64;
                        Some(at)
                    }
                    _ => None,
                }
            }};
        }
        let (Some(act_at), Some(weights_at), Some(ids_at)) = (
            first!(act, f32),
            first!(weights, f32),
            first!(expert_ids, u32),
        ) else {
            return Ok(None);
        };
        let output_at = match (&output, into) {
            (Some(o), _) => o.device_ptr(o.stream()).0,
            (None, Some(sum)) => super::moe_bank::card_address(sum)?,
            (None, None) => return Ok(None),
        };
        let stream = dev.cuda_stream().cu_stream() as i64;
        // SAFETY: `act` is `tokens * topk * size_k` contiguous f32 from
        // `act_at`, `weights` and `expert_ids` `tokens * topk` each, `output`
        // holds `tokens * size_n`; the down weights are a stack alive on the
        // card or a bank's `where` table naming every expert, the bias, where
        // there is one, `num_experts * size_n` f32; topk <= 16, as
        // the kernel's shared slots; all on the device's one stream.
        unsafe {
            ffi::moe_gemm_gguf_sum_where(
                act_at as *const f32,
                weight_ptr,
                where_ptr,
                ids_at as *const i32,
                weights_at as *const f32,
                output_at as *mut f32,
                bias_at as *const f32,
                num_experts as i32,
                topk as i32,
                tokens as i32,
                size_n as i32,
                size_k as i32,
                gguf_dtype,
                i32::from(into.is_some()),
                stream,
            );
        }
    }
    let Some(output) = output else {
        return Ok(into.cloned());
    };
    let output = candle_core::CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(output),
        (tokens, size_n),
        BackpropOp::none(),
        false,
    )))
}

#[cfg(not(feature = "candle-cuda"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn down_and_sum(
    _act: &Tensor,
    _down: ExpertWeights<'_>,
    _weights: &Tensor,
    _expert_ids: &Tensor,
    _tokens: usize,
    _topk: usize,
    _bias: Option<&Tensor>,
    _into: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    Ok(None)
}

/// Whether a card layer picks its experts and sums its picks with the vendored
/// `moe_route.cu` kernels ([`top_k_ids`], [`sum_over_picks`]) — or with
/// candle's whole-row sort and its one-block-per-output sum, as before:
/// `SWARMLLM_MOE_ROUTE_KERNELS=0`. Prior art: llama.cpp picks a layer's
/// experts in one warp a row (`ggml-cuda/topk-moe.cu`) rather than sorting.
pub(crate) fn route_kernels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_MOE_ROUTE_KERNELS").as_deref() != Ok("0"))
}

/// The most experts a row [`top_k_ids`] picks from (32 lanes × 16).
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
const TOP_K_MOST_EXPERTS: usize = 512;

/// The most picks [`sum_over_picks`] adds.
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
const SUM_MOST_PICKS: usize = 16;

/// `SWARMLLM_MOE_ROUTE_WEIGHTS=compose` leaves the picks' softmax weights to
/// candle's `gather` and `softmax_last_dim` (two launches a layer) — the A/B
/// for [`top_k_softmax`] inside one binary. Read once.
#[cfg(feature = "candle-cuda")]
fn route_weights_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_MOE_ROUTE_WEIGHTS").as_deref() != Ok("compose"))
}

/// The most picks [`top_k_softmax`] weighs: one a lane of one warp.
#[cfg_attr(not(feature = "candle-cuda"), allow(dead_code))]
const SOFTMAX_MOST_PICKS: usize = 32;

/// Each row's `k` highest `scores` (f32, last dimension the experts) as u32
/// indices, highest first — `arg_sort_last_dim(false)` then the first `k`,
/// without sorting the row: one warp a row (vendored `moe_route.cu`). Equal
/// scores go to the lower index, NaN ranks as -inf. `None` where the kernel
/// does not take it — off a card, a row over [`TOP_K_MOST_EXPERTS`], or with
/// [`route_kernels`] off — and the caller sorts.
#[cfg(feature = "candle-cuda")]
pub(crate) fn top_k_ids(scores: &Tensor, k: usize) -> Result<Option<Tensor>> {
    Ok(top_k_launch(scores, k, false)?.map(|(ids, _)| ids))
}

/// [`top_k_ids`] and, in the same launch, the picks' routing weights as
/// softmax + renormalise reads them (Qwen 3 MoE, Mixtral):
/// `softmax_last_dim(scores.gather(ids))`, bit for bit candle's — lane j
/// holds pick j as candle's softmax kernel holds column j. Two launches a
/// layer fewer (`gather_u32_f32`, `softmax_f32`). `None` where
/// [`top_k_ids`] would decline, with more than [`SOFTMAX_MOST_PICKS`] picks,
/// or under `SWARMLLM_MOE_ROUTE_WEIGHTS=compose` — the caller composes.
#[cfg(feature = "candle-cuda")]
pub(crate) fn top_k_softmax(scores: &Tensor, k: usize) -> Result<Option<(Tensor, Tensor)>> {
    if !route_weights_fused() || k > SOFTMAX_MOST_PICKS {
        return Ok(None);
    }
    Ok(top_k_launch(scores, k, true)?.and_then(|(ids, w)| w.map(|w| (ids, w))))
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn top_k_softmax(_scores: &Tensor, _k: usize) -> Result<Option<(Tensor, Tensor)>> {
    Ok(None)
}

/// One `moe_topk_rows` launch: the ids, and the weights where `weigh`.
#[cfg(feature = "candle-cuda")]
fn top_k_launch(
    scores: &Tensor,
    k: usize,
    weigh: bool,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Storage, D};
    if !route_kernels() || !scores.device().is_cuda() || scores.dtype() != DType::F32 {
        return Ok(None);
    }
    let n = scores.dim(D::Minus1)?;
    if n == 0 || n > TOP_K_MOST_EXPERTS || k == 0 || k > n || !scores.is_contiguous() {
        return Ok(None);
    }
    if weigh && k > SOFTMAX_MOST_PICKS {
        return Ok(None);
    }
    let rows = scores.elem_count() / n;
    let dev = scores.device().as_cuda_device()?;
    // Every one of the `rows * k` ids (and weights) is written — no zero-fill.
    let ids = unsafe { dev.alloc::<u32>(rows * k) }?;
    let weights = if weigh {
        Some(unsafe { dev.alloc::<f32>(rows * k) }?)
    } else {
        None
    };
    {
        let (storage, layout) = scores.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Ok(None);
        };
        let s = c.as_cuda_slice::<f32>()?;
        let at = s.device_ptr(s.stream()).0 + (layout.start_offset() * 4) as u64;
        let ids_at = ids.device_ptr(ids.stream()).0;
        let weights_at = weights.as_ref().map_or(0, |w| w.device_ptr(w.stream()).0);
        let stream = dev.cuda_stream().cu_stream() as i64;
        // SAFETY: `scores` is `rows * n` contiguous f32 from `at`, alive for
        // the call; `ids` holds `rows * k`, `weights` (where given) `rows * k`
        // with k <= 32; all on the device's one stream.
        unsafe {
            ffi::moe_topk_rows(
                at as *const f32,
                ids_at as *mut u32,
                weights_at as *mut f32,
                rows as i32,
                n as i32,
                k as i32,
                stream,
            );
        }
    }
    let mut dims = scores.dims().to_vec();
    if let Some(last) = dims.last_mut() {
        *last = k;
    }
    let wrap = |storage: candle_core::CudaStorage| {
        Tensor::from_storage(
            Storage::Cuda(storage),
            dims.clone(),
            BackpropOp::none(),
            false,
        )
    };
    let ids = wrap(candle_core::CudaStorage::wrap_cuda_slice(ids, dev.clone()));
    let weights = weights.map(|w| wrap(candle_core::CudaStorage::wrap_cuda_slice(w, dev.clone())));
    Ok(Some((ids, weights)))
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn top_k_ids(_scores: &Tensor, _k: usize) -> Result<Option<Tensor>> {
    Ok(None)
}

/// `x` (f32 `[tokens * k, hidden]`, token `t`'s pick `j` at row `t * k + j`)
/// summed over each token's picks into `[tokens, hidden]` — the same bits as
/// `x.reshape((tokens, k, hidden)).sum(1)`: the vendored `moe_route.cu` adds
/// them in candle's `fast_sum` order, one thread an output where candle took a
/// block (8 rows of 8 picks: 34 → 4.6 µs on an RTX 3070 Laptop, 2026-12-11).
/// Given `weights` (f32 `[tokens, k]`), each pick is multiplied by its weight
/// first — the bits of `x.broadcast_mul(weights.reshape((tokens * k, 1)))`
/// summed, without that `[tokens * k, hidden]` copy (a prompt's MMQ piece:
/// 134 MB at 16,384 pairs of a 2,048-wide model).
/// `None` where it does not take it (off a card, more than
/// [`SUM_MOST_PICKS`] picks, [`route_kernels`] off) — the caller sums.
#[cfg(feature = "candle-cuda")]
pub(crate) fn sum_over_picks(
    x: &Tensor,
    weights: Option<&Tensor>,
    tokens: usize,
    k: usize,
) -> Result<Option<Tensor>> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::cuda_backend::kernels::ffi;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Storage};
    if !route_kernels() || !x.device().is_cuda() || x.dtype() != DType::F32 {
        return Ok(None);
    }
    let (rows, hidden) = x.dims2()?;
    if k == 0 || k > SUM_MOST_PICKS || rows != tokens * k || !x.is_contiguous() {
        return Ok(None);
    }
    if let Some(w) = weights {
        if w.dtype() != DType::F32
            || w.elem_count() != tokens * k
            || !w.is_contiguous()
            || !w.device().same_device(x.device())
        {
            return Ok(None);
        }
    }
    let dev = x.device().as_cuda_device()?;
    // Every output is written — no zero-fill.
    let out = unsafe { dev.alloc::<f32>(tokens * hidden) }?;
    {
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            return Ok(None);
        };
        let s = c.as_cuda_slice::<f32>()?;
        let at = s.device_ptr(s.stream()).0 + (layout.start_offset() * 4) as u64;
        let weights = weights.map(|w| w.storage_and_layout());
        let weights_at = match &weights {
            Some((storage, layout)) => {
                let Storage::Cuda(c) = &**storage else {
                    return Ok(None);
                };
                let s = c.as_cuda_slice::<f32>()?;
                s.device_ptr(s.stream()).0 + (layout.start_offset() * 4) as u64
            }
            None => 0,
        };
        let out_at = out.device_ptr(out.stream()).0;
        let stream = dev.cuda_stream().cu_stream() as i64;
        // SAFETY: `x` is `tokens * k * hidden` contiguous f32 from `at`, and
        // `weights` (null when 0) `tokens * k` from `weights_at`, both alive
        // for the call; `out` holds `tokens * hidden`; one stream.
        unsafe {
            ffi::moe_sum_picks(
                at as *const f32,
                weights_at as *const f32,
                out_at as *mut f32,
                tokens as i32,
                k as i32,
                hidden as i32,
                stream,
            );
        }
    }
    let out = candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone());
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(out),
        (tokens, hidden),
        BackpropOp::none(),
        false,
    )))
}

#[cfg(not(feature = "candle-cuda"))]
pub(crate) fn sum_over_picks(
    _x: &Tensor,
    _weights: Option<&Tensor>,
    _tokens: usize,
    _k: usize,
) -> Result<Option<Tensor>> {
    Ok(None)
}
