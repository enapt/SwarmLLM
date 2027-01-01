//! The residual stream between two norm points, and the ONE place "add it up,
//! then RMS-norm it" is computed.
//!
//! Every dense transformer layer passes its residual stream through the same
//! shape twice:
//!
//! ```text
//! h = h + attn(norm_1(h))        ← add, then norm_2 of the sum
//! h = h + ffn(norm_2(h))         ← add, then the NEXT layer's norm_1 (or the final norm)
//! ```
//!
//! On CUDA candle composes each "add, then norm" as `badd_f32` + `rmsnorm_f32`:
//! two launches plus an allocation and a free for the sum. Decode there is
//! bound by how many times the CPU thread talks to the driver, not by
//! arithmetic (`docs/invariants/inference.md` § "A decode token is bound by
//! GPU submission COUNT, not bandwidth"), so each pair is worth fusing:
//! **−1 launch, −1 allocation, −1 free per site, two sites per layer.**
//!
//! # Why a type and not a helper at each site
//!
//! The second site straddles the layer boundary — the add ends layer `i` and
//! the norm begins layer `i + 1` (or is the final norm). Fusing it means NOT
//! doing the add where the layer ends, and there are eight hand-written copies
//! of that pattern across `SplitModel`'s single-request and batched loops (four
//! layer variants each). [`Residual`] carries the not-yet-taken sum across the
//! boundary, and [`Residual::add_norm`] is the single place it is resolved — so
//! a new layer variant gets the fusion by construction rather than by
//! remembering (`.claude/rules/architecture.md` § "One invariant, N paths").
//!
//! # What must hold
//!
//! * **Bit-identity.** The fused kernel reproduces candle's `rmsnorm` statement
//!   for statement (`kernels/fused_decode.cu`), so a reply must not move by a
//!   single bit when the switch is flipped. That is what lets the A/B measure
//!   the submission count and nothing else; `examples/kernel_count_ab.sh` checks
//!   both halves in one run.
//! * **Wherever a real tensor is required, the sum is materialised** — before a
//!   device transition, for a captured layer, and as the output of a segment
//!   that is not the last. [`Residual::into_tensor`] is that, and it is exactly
//!   the add the loop used to do.
//! * **Off CUDA nothing changes.** The composed path is the old code, in the old
//!   order.
//!
//! `SWARMLLM_FUSE_ADD_RMSNORM=0` restores the composed path on CUDA for a
//! one-binary A/B, the same discipline as `SWARMLLM_FUSE_SILU_MUL`.

use candle_core::quantized::QTensor;
use candle_core::{Device, Module, Result, Tensor};

/// An RMS norm whose weight and epsilon the fused kernel can read.
///
/// Same construction and the same `forward` as
/// `candle_transformers::quantized_nn::RmsNorm`, which keeps both fields
/// private — the only reason this type exists. `forward` calls
/// `candle_nn::ops::rms_norm`, exactly as that one does, so every norm that is
/// NOT fused computes what it always did.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    /// Dequantize a GGUF norm weight onto its own device, as
    /// `quantized_nn::RmsNorm::from_qtensor` does.
    pub fn from_qtensor(weight: QTensor, eps: f64) -> Result<Self> {
        let weight = weight.dequantize(&weight.device())?;
        Ok(Self { weight, eps })
    }

    /// A norm over a weight already built — Gemma 4's router norm, whose
    /// weight is the file's `ffn_gate_inp.scale` folded with `1/√n_embd`.
    pub(crate) fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    /// This norm with its weight sent to `card` as a processor-held layer's
    /// prompt copies are (`layers::sent_to_card`) — that layer run on the card
    /// for one prompt chunk (`layers::LayerOnTheCard`).
    pub(crate) fn sent_to_card(&self, card: &Device) -> Result<Self> {
        Ok(Self {
            weight: crate::inference::layers::sent_to_card(&self.weight, card)?,
            eps: self.eps,
        })
    }

    /// The weight and epsilon as a kernel folding this norm in reads them
    /// (`heads_first::HeadRmsNorm`): the epsilon as `forward` hands it to
    /// candle, an f32.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn as_head_norm(&self) -> crate::inference::heads_first::HeadRmsNorm<'_> {
        crate::inference::heads_first::HeadRmsNorm {
            weight: &self.weight,
            eps: self.eps as f32,
        }
    }

    /// This norm on `device` — the same weight where it is there already. A
    /// whole model's output norm read by its guess head beside a run cut from
    /// it (`SplitModel::view_of`), wherever that head runs.
    pub(crate) fn on_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.to_device(device)?,
            eps: self.eps,
        })
    }
}

impl Module for RmsNorm {
    /// `candle_nn::ops::rms_norm`, but on a card a row of 512-1023 columns is
    /// normed by candle's own kernel with 1024 threads (`norm_block`) — the
    /// geometry the fused add-norm uses, so the two paths stay bit-identical.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "candle-cuda")]
        if wide_on_cuda(x, self) {
            return x.apply_op2_no_bwd(
                &self.weight,
                &cuda::WideRmsNorm {
                    eps: self.eps as f32,
                },
            );
        }
        candle_nn::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}

/// The threads a row of `ncols` is normed with on a card: 1024 from
/// `SWARMLLM_NORM_WIDE_FROM` columns (default 512; at most candle's 1024), 32
/// below — candle's and llama.cpp's rule is 1024 from 1024 columns. Both
/// kernels (candle's `rmsnorm`, `add_rmsnorm_f32`) take exactly one of the
/// two: their second stage sums all 32 shared slots, one a warp, so a block is
/// one warp or 32. At 32 threads a row of 896 (Qwen2.5-0.5B, the drafter of a
/// Qwen split) is 28 dependent loads a thread, twice: 14.8-15.6 µs a norm,
/// ~49 a forward, ~0.7 ms of a drafter's 8-row tree level of ~6.9 (nsys with
/// graph nodes traced, RTX 3070 Laptop, 2026-10-22).
/// `SWARMLLM_NORM_WIDE_FROM=1024` is candle's line — the A/B in one binary.
#[cfg(feature = "candle-cuda")]
pub(crate) fn norm_block(ncols: usize) -> u32 {
    static FROM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("SWARMLLM_NORM_WIDE_FROM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512)
    });
    if ncols >= from.min(1024) {
        1024
    } else {
        32
    }
}

/// Whether [`RmsNorm::forward`] takes candle's kernel with [`norm_block`]'s
/// geometry rather than `candle_nn`'s: on a card, f32, contiguous, and only
/// where the two geometries differ — everywhere else `candle_nn` launches the
/// same kernel the same way, so nothing changes there.
#[cfg(feature = "candle-cuda")]
fn wide_on_cuda(x: &Tensor, norm: &RmsNorm) -> bool {
    use candle_core::DType;
    let Some(&ncols) = x.dims().last() else {
        return false;
    };
    matches!(x.device(), Device::Cuda(_))
        && x.elem_count() > 0
        && ncols < 1024
        && norm_block(ncols) == 1024
        && x.dtype() == DType::F32
        && norm.weight.dtype() == DType::F32
        && norm.weight.dims() == [ncols]
        && x.is_contiguous()
        && norm.weight.is_contiguous()
        && norm.weight.device().same_device(x.device())
}

/// The hidden state between two norm points: a tensor, or a sum not yet taken.
///
/// `Pending { delta, base }` means `delta + base`, in that operand order —
/// which is the order every site in `SplitModel` wrote it (`attn + residual`,
/// `x + residual`), so the composed path adds exactly as before.
///
/// `Clone` shares the tensors: a layer the card could not finish is run again
/// from the same input on the processor (`executor::dense_layer_on_the_card`).
#[derive(Clone)]
pub(crate) enum Residual {
    Ready(Tensor),
    Pending { delta: Tensor, base: Tensor },
}

impl Residual {
    /// The sum `delta + base`, left untaken until something needs it.
    pub(crate) fn pending(delta: Tensor, base: Tensor) -> Self {
        Self::Pending { delta, base }
    }

    /// The device the (eventual) tensor lives on.
    pub(crate) fn device(&self) -> &Device {
        match self {
            Self::Ready(t) => t.device(),
            Self::Pending { base, .. } => base.device(),
        }
    }

    /// Resolve this residual and normalise it: `(residual, norm(residual))`.
    ///
    /// The residual is what the NEXT residual add consumes; the normed value is
    /// what the projections consume. A pending sum goes through
    /// [`add_rms_norm`], which fuses the add into the norm on CUDA.
    pub(crate) fn add_norm(self, norm: &RmsNorm) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Ready(x) => {
                let normed = rms_norm_holding_q8(&x, norm)?;
                Ok((x, normed))
            }
            Self::Pending { delta, base } => add_rms_norm(&delta, &base, norm),
        }
    }

    /// This residual written into `dest`, a tensor of its shape made outside
    /// a graph capture (`cuda_graph::DecodeGraph::boundaries`): a pending sum
    /// is added straight into it on a card — one `add_into_f32` launch where
    /// the sum and its copy were two — anything else taken, then copied.
    /// A/B `SWARMLLM_ADD_INTO=apart`.
    pub(crate) fn write_into(self, dest: &Tensor) -> Result<()> {
        #[cfg(feature = "candle-cuda")]
        if let Self::Pending { delta, base } = &self {
            if add_into_on_cuda(delta, base, dest) {
                return dest.inplace_op3(delta, base, &cuda::AddInto);
            }
        }
        let value = self.into_tensor()?;
        dest.slice_set(&value, 0, 0)
    }

    /// The residual as a plain tensor — the add the loop used to do at the end
    /// of every layer, taken only where something needs the value itself.
    pub(crate) fn into_tensor(self) -> Result<Tensor> {
        match self {
            Self::Ready(x) => Ok(x),
            Self::Pending { delta, base } => delta + base,
        }
    }
}

/// `SWARMLLM_FUSE_ADD_RMSNORM=0` puts candle's two-kernel composition back on
/// the CUDA path, so the fusion can be A/B'd inside ONE binary. Read once and
/// cached: this sits on the per-layer decode path twice.
#[cfg(feature = "candle-cuda")]
fn fuse_add_rms_norm_on_cuda() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FUSE_ADD_RMSNORM").as_deref() != Ok("0"))
}

/// `(a + b, rms_norm(a + b))` — one kernel on CUDA, candle's two ops elsewhere.
///
/// Returns `(sum, normed)`. On the fused path both are zero-copy views of one
/// 2N allocation: the normed half at offset 0 (it feeds every projection, so it
/// gets the plain layout) and the sum at offset N (it only ever feeds the next
/// residual add, which slices by layout). `Tensor::reshape` of a contiguous
/// `narrow` shares storage — checked in candle's source, since one hidden
/// `copy_strided_src` would hand the whole saving back.
pub(crate) fn add_rms_norm(a: &Tensor, b: &Tensor, norm: &RmsNorm) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "candle-cuda")]
    if fusable_on_cuda(a, b, norm) {
        let op = cuda::AddRmsNorm {
            eps: norm.eps as f32,
            q8: q8_rows_wanted(a).then(std::sync::Mutex::default),
        };
        let both = a.apply_op3_no_bwd(b, &norm.weight, &op)?;
        let normed = both.narrow(0, 0, 1)?.reshape(a.shape())?;
        let sum = both.narrow(0, 1, 1)?.reshape(a.shape())?;
        if let Some(rows) = op.q8.and_then(|made| made.into_inner().ok().flatten()) {
            q8_rows::hold(&normed, rows);
        }
        return Ok((sum, normed));
    }
    let sum = (a + b)?;
    let normed = norm.forward(&sum)?;
    Ok((sum, normed))
}

/// Every precondition the fused kernel relies on, checked rather than assumed:
/// the kernel indexes rows of `ncols` contiguous f32s and reads `alpha` by
/// column. Anything else takes the composed path, which handles it.
#[cfg(feature = "candle-cuda")]
fn fusable_on_cuda(a: &Tensor, b: &Tensor, norm: &RmsNorm) -> bool {
    use candle_core::DType;
    if !matches!(a.device(), Device::Cuda(_)) || !fuse_add_rms_norm_on_cuda() {
        return false;
    }
    let Some(&ncols) = a.dims().last() else {
        return false;
    };
    a.dtype() == DType::F32
        && b.dtype() == DType::F32
        && norm.weight.dtype() == DType::F32
        && a.dims() == b.dims()
        && ncols > 0
        && a.elem_count() > 0
        && a.is_contiguous()
        && b.is_contiguous()
        && norm.weight.is_contiguous()
        && norm.weight.dims() == [ncols]
        && b.device().same_device(a.device())
        && norm.weight.device().same_device(a.device())
}

/// Whether the fused norm also writes its rows as Q8_1 for the products that
/// read them (`add_rmsnorm_q8_f32`, FUTURE_WORK #366 (5)): only for the rows a
/// decode step or a small check multiplies on candle's vector kernels (at most
/// 8 — more go to MMQ, which reads another layout and quantizes its own).
/// `SWARMLLM_NORM_Q8=apart` keeps the norm and the quantize as two launches —
/// the A/B in one binary.
#[cfg(feature = "candle-cuda")]
fn q8_rows_wanted(a: &Tensor) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SWARMLLM_NORM_Q8").as_deref() != Ok("apart"));
    let ncols = a.dims().last().copied().unwrap_or(0);
    on && ncols > 0 && (1..=8).contains(&(a.elem_count() / ncols)) && !q8_rows::nobody_reads_them()
}

/// `norm` of a residual that is already one tensor — on a card, where
/// `q8_rows_wanted`, through `rmsnorm_q8_f32`, which also writes the rows as
/// Q8_1 for its products ([`q8_rows`]); bit-identical to [`RmsNorm::forward`]
/// (the same kernel at the same `norm_block` geometry).
fn rms_norm_holding_q8(x: &Tensor, norm: &RmsNorm) -> Result<Tensor> {
    #[cfg(feature = "candle-cuda")]
    if norm_q8_on_cuda(x, norm) {
        let op = cuda::RmsNormQ8 {
            eps: norm.eps as f32,
            q8: std::sync::Mutex::default(),
        };
        let normed = x.apply_op2_no_bwd(&norm.weight, &op)?;
        if let Some(rows) = op.q8.into_inner().ok().flatten() {
            q8_rows::hold(&normed, rows);
        }
        return Ok(normed);
    }
    norm.forward(x)
}

/// [`rms_norm_holding_q8`]'s preconditions: what `rmsnorm_q8_f32` indexes.
#[cfg(feature = "candle-cuda")]
fn norm_q8_on_cuda(x: &Tensor, norm: &RmsNorm) -> bool {
    use candle_core::DType;
    let Some(&ncols) = x.dims().last() else {
        return false;
    };
    matches!(x.device(), Device::Cuda(_))
        && q8_rows_wanted(x)
        && x.dtype() == DType::F32
        && norm.weight.dtype() == DType::F32
        && norm.weight.dims() == [ncols]
        && x.is_contiguous()
        && norm.weight.is_contiguous()
        && norm.weight.device().same_device(x.device())
}

/// [`Residual::write_into`]'s preconditions: two contiguous f32 operands of
/// `dest`'s shape, all on one card. `SWARMLLM_ADD_INTO=apart` adds, then copies.
#[cfg(feature = "candle-cuda")]
fn add_into_on_cuda(a: &Tensor, b: &Tensor, dest: &Tensor) -> bool {
    use candle_core::DType;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SWARMLLM_ADD_INTO").as_deref() != Ok("apart"));
    on && matches!(dest.device(), Device::Cuda(_))
        && [a, b, dest].iter().all(|t| {
            t.dtype() == DType::F32
                && t.is_contiguous()
                && t.dims() == dest.dims()
                && t.device().same_device(dest.device())
        })
        && dest.elem_count() > 0
}

/// The Q8_1 rows the fused norm made, held for the products of its output.
///
/// **Held by the activation's identity, never its address**: the entry keeps
/// the normed tensor itself, so its memory cannot be freed and reused while
/// held, and a product takes the rows only for that very tensor — the same
/// storage, offset, width and size ([`q8_rows::with_rows_made_for`]). It is TAKEN by
/// the first group of products that matches (the merged Q|K|V or gate|up, or
/// candle's shared group), and dropped by the next norm, at a graph group's
/// cut and at the end of a capture ([`q8_rows::forget`]) — memory a captured group made
/// never outlives that group (`cuda_graph::Cutter::cut`).
pub(crate) mod q8_rows {
    use candle_core::Tensor;

    #[cfg(feature = "candle-cuda")]
    std::thread_local! {
        static HELD: std::cell::RefCell<Option<(Tensor, candle_core::quantized::cuda::Q8Rows)>> =
            const { std::cell::RefCell::new(None) };
    }

    std::thread_local! {
        static UNREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// For as long as the value returned lives, and `unread`, no kernel on this thread
    /// writes these rows: the forward under way multiplies weights stored turned
    /// (`candle_core::quantized::turn`), whose input is turned first and made eight-bit
    /// then. Written all the same they were 1.5 of the 25.7 ms a step of Ternary Bonsai
    /// 2.5 27B takes (RTX 3070 Laptop, nsys, 2027-01-02).
    pub(crate) fn unread_while(unread: bool) -> Unread {
        Unread(UNREAD.replace(unread))
    }

    pub(crate) struct Unread(bool);

    impl Drop for Unread {
        fn drop(&mut self) {
            UNREAD.set(self.0);
        }
    }

    #[cfg(feature = "candle-cuda")]
    pub(crate) fn nobody_reads_them() -> bool {
        UNREAD.get()
    }

    #[cfg(feature = "candle-cuda")]
    pub(crate) fn hold(normed: &Tensor, rows: candle_core::quantized::cuda::Q8Rows) {
        HELD.with(|h| *h.borrow_mut() = Some((normed.clone(), rows)));
    }

    /// What is held, taken — for a test to read the rows a kernel made.
    #[cfg(all(test, feature = "candle-cuda"))]
    pub(crate) fn taken_for_a_test() -> Option<(Tensor, candle_core::quantized::cuda::Q8Rows)> {
        HELD.with(|h| h.borrow_mut().take())
    }

    /// Drop what is held, unread.
    pub(crate) fn forget() {
        #[cfg(feature = "candle-cuda")]
        HELD.with(|h| *h.borrow_mut() = None);
    }

    /// Run `f` — the products of `xs` — with the rows made for `xs`, if any.
    pub(crate) fn with_rows_made_for<T>(xs: &Tensor, f: impl FnOnce() -> T) -> T {
        #[cfg(feature = "candle-cuda")]
        {
            let held = HELD.with(|h| {
                let mut h = h.borrow_mut();
                let same = h.as_ref().is_some_and(|(made, _)| {
                    made.same_storage(xs)
                        && made.is_contiguous()
                        && xs.is_contiguous()
                        && made.layout().start_offset() == xs.layout().start_offset()
                        && made.elem_count() == xs.elem_count()
                        && made.dims().last() == xs.dims().last()
                });
                if same {
                    h.take()
                } else {
                    None
                }
            });
            if let Some((_made, rows)) = held {
                return candle_core::quantized::cuda::with_quantized_activation(&rows, f);
            }
        }
        #[cfg(not(feature = "candle-cuda"))]
        let _ = xs;
        f()
    }
}

#[cfg(feature = "candle-cuda")]
mod cuda {
    use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape};

    pub(super) struct AddRmsNorm {
        pub(super) eps: f32,
        /// `Some` when the launch also writes the normed rows as Q8_1
        /// (`add_rmsnorm_q8_f32`), which it leaves here for the caller.
        pub(super) q8: Option<std::sync::Mutex<Option<candle_core::quantized::cuda::Q8Rows>>>,
    }

    impl CustomOp3 for AddRmsNorm {
        fn name(&self) -> &'static str {
            "add-rms-norm"
        }

        /// Never reached: [`super::add_rms_norm`] sends every non-CUDA tensor
        /// to candle's composed ops, which ARE the CPU implementation. A second
        /// CPU implementation here could only ever disagree with them.
        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!(
                "add-rms-norm is CUDA-only; add_rms_norm routes other devices to the composed ops"
            )
        }

        /// One `add_rmsnorm_f32` launch in place of `badd_f32` + `rmsnorm_f32`.
        ///
        /// Output is ONE buffer of `2 * numel`: `[normed | sum]`, shaped
        /// `(2, ..dims)` so the caller splits it with `narrow` on dim 0. From
        /// `alloc_fully_overwritten`, because both of the kernel's loops assign
        /// every column of their row. One block per row of [`super::norm_block`]'s
        /// threads — the geometry [`super::RmsNorm::forward`] launches candle's
        /// `rmsnorm` with, which the kernel's reduction depends on for
        /// bit-identity.
        fn cuda_fwd(
            &self,
            s1: &candle_core::CudaStorage,
            l1: &Layout,
            s2: &candle_core::CudaStorage,
            l2: &Layout,
            s3: &candle_core::CudaStorage,
            l3: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::WrapErr;

            let dev = s1.device.clone();
            let (Some((ao, ae)), Some((bo, be)), Some((wo, we))) = (
                l1.contiguous_offsets(),
                l2.contiguous_offsets(),
                l3.contiguous_offsets(),
            ) else {
                candle_core::bail!("add-rms-norm: inputs must be contiguous");
            };
            let dims = l1.shape().dims();
            let numel = ae - ao;
            let ncols = *dims.last().unwrap_or(&0);
            if numel == 0 || ncols == 0 || numel % ncols != 0 {
                candle_core::bail!("add-rms-norm: bad shape {dims:?}");
            }
            if be - bo != numel || we - wo != ncols {
                candle_core::bail!(
                    "add-rms-norm: shape mismatch a={numel} b={} alpha={} ncols={ncols}",
                    be - bo,
                    we - wo
                );
            }
            let nrows = numel / ncols;

            let a = s1.as_cuda_slice::<f32>()?.slice(ao..ae);
            let b = s2.as_cuda_slice::<f32>()?.slice(bo..be);
            let alpha = s3.as_cuda_slice::<f32>()?.slice(wo..we);

            let mut out = dev.alloc_fully_overwritten::<f32>(2 * numel)?;
            let block_size = super::norm_block(ncols);
            let cfg = LaunchConfig {
                grid_dim: (nrows as u32, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let ncols_i = ncols as i32;
            let block_i = block_size as i32;
            if let Some(made) = &self.q8 {
                use candle_core::quantized::cuda::Q8Rows;
                // Every byte assigned: the kernel's second loop covers each
                // row's padded columns (`add_rmsnorm_q8_f32`'s LAYOUT note).
                let mut q8 = dev.alloc_fully_overwritten::<u8>(Q8Rows::bytes_for(ncols, nrows))?;
                let padded_i = Q8Rows::padded_cols(ncols) as i32;
                let func = dev.get_or_load_custom_func(
                    "add_rmsnorm_q8_f32",
                    "swarmllm_fused_decode",
                    crate::inference::fast_math::FUSED_DECODE_PTX,
                )?;
                {
                    let (mut normed, mut sum) = out.split_at_mut(numel);
                    let mut builder = func.builder();
                    builder.arg(&a);
                    builder.arg(&b);
                    builder.arg(&alpha);
                    builder.arg(&mut normed);
                    builder.arg(&mut sum);
                    builder.arg(&mut q8);
                    builder.arg(&ncols_i);
                    builder.arg(&padded_i);
                    builder.arg(&block_i);
                    builder.arg(&self.eps);
                    // SAFETY: ffi. As below, plus `q8` sized by
                    // `Q8Rows::bytes_for(ncols, nrows)`: `nrows` rows of
                    // `padded_cols(ncols) / 32` blocks, every one written.
                    unsafe { builder.launch(cfg) }.w()?;
                }
                let rows = Q8Rows::new(q8, ncols, nrows)?;
                if let Ok(mut slot) = made.lock() {
                    *slot = Some(rows);
                }
                let mut out_dims = Vec::with_capacity(dims.len() + 1);
                out_dims.push(2);
                out_dims.extend_from_slice(dims);
                return Ok((
                    candle_core::CudaStorage::wrap_cuda_slice(out, dev),
                    Shape::from_dims(&out_dims),
                ));
            }
            let func = dev.get_or_load_custom_func(
                "add_rmsnorm_f32",
                "swarmllm_fused_decode",
                crate::inference::fast_math::FUSED_DECODE_PTX,
            )?;
            {
                // `&mut`: cudarc implements `PushKernelArg` for a
                // `CudaViewMut` only by mutable reference (0.19.9, launch.rs).
                let (mut normed, mut sum) = out.split_at_mut(numel);
                let mut builder = func.builder();
                builder.arg(&a);
                builder.arg(&b);
                builder.arg(&alpha);
                builder.arg(&mut normed);
                builder.arg(&mut sum);
                builder.arg(&ncols_i);
                builder.arg(&block_i);
                builder.arg(&self.eps);
                // SAFETY: ffi. Contiguity and every length are checked above;
                // the kernel reads `nrows * ncols` of `a` and `b` and `ncols` of
                // `alpha`, and writes `nrows * ncols` into each half of `out`.
                unsafe { builder.launch(cfg) }.w()?;
            }

            let mut out_dims = Vec::with_capacity(dims.len() + 1);
            out_dims.push(2);
            out_dims.extend_from_slice(dims);
            Ok((
                candle_core::CudaStorage::wrap_cuda_slice(out, dev),
                Shape::from_dims(&out_dims),
            ))
        }
    }

    /// `rmsnorm_q8_f32`: the norm of a tensor, its rows also written as Q8_1,
    /// left in `q8` for the caller ([`super::rms_norm_holding_q8`]).
    pub(super) struct RmsNormQ8 {
        pub(super) eps: f32,
        pub(super) q8: std::sync::Mutex<Option<candle_core::quantized::cuda::Q8Rows>>,
    }

    impl candle_core::CustomOp2 for RmsNormQ8 {
        fn name(&self) -> &'static str {
            "rms-norm-q8"
        }

        /// Never reached: [`super::rms_norm_holding_q8`] sends every other
        /// device to [`super::RmsNorm::forward`].
        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("rms-norm-q8 is CUDA-only")
        }

        /// One block per row of [`super::norm_block`]'s threads, as
        /// [`super::RmsNorm::forward`] launches candle's `rmsnorm` — the
        /// geometry the reduction's bits depend on.
        fn cuda_fwd(
            &self,
            s1: &candle_core::CudaStorage,
            l1: &Layout,
            s2: &candle_core::CudaStorage,
            l2: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::WrapErr;
            use candle_core::quantized::cuda::Q8Rows;

            let dev = s1.device.clone();
            let (Some((xo, xe)), Some((wo, we))) =
                (l1.contiguous_offsets(), l2.contiguous_offsets())
            else {
                candle_core::bail!("rms-norm-q8: inputs must be contiguous");
            };
            let dims = l1.shape().dims();
            let numel = xe - xo;
            let ncols = *dims.last().unwrap_or(&0);
            if numel == 0 || ncols == 0 || numel % ncols != 0 || we - wo != ncols {
                candle_core::bail!("rms-norm-q8: bad shape {dims:?} alpha={}", we - wo);
            }
            let nrows = numel / ncols;
            let x = s1.as_cuda_slice::<f32>()?.slice(xo..xe);
            let alpha = s2.as_cuda_slice::<f32>()?.slice(wo..we);
            let mut normed = dev.alloc_fully_overwritten::<f32>(numel)?;
            let mut q8 = dev.alloc_fully_overwritten::<u8>(Q8Rows::bytes_for(ncols, nrows))?;
            let block_size = super::norm_block(ncols);
            let cfg = LaunchConfig {
                grid_dim: (nrows as u32, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_custom_func(
                "rmsnorm_q8_f32",
                "swarmllm_fused_decode",
                crate::inference::fast_math::FUSED_DECODE_PTX,
            )?;
            let ncols_i = ncols as i32;
            let padded_i = Q8Rows::padded_cols(ncols) as i32;
            let block_i = block_size as i32;
            let mut builder = func.builder();
            builder.arg(&x);
            builder.arg(&alpha);
            builder.arg(&mut normed);
            builder.arg(&mut q8);
            builder.arg(&ncols_i);
            builder.arg(&padded_i);
            builder.arg(&block_i);
            builder.arg(&self.eps);
            // SAFETY: ffi. Contiguity and lengths checked above; the kernel
            // reads `nrows * ncols` of `x` and `ncols` of `alpha`, writes
            // `nrows * ncols` of `normed` and every byte of `q8`
            // (`Q8Rows::bytes_for`).
            unsafe { builder.launch(cfg) }.w()?;
            let rows = Q8Rows::new(q8, ncols, nrows)?;
            if let Ok(mut slot) = self.q8.lock() {
                *slot = Some(rows);
            }
            Ok((
                candle_core::CudaStorage::wrap_cuda_slice(normed, dev),
                l1.shape().clone(),
            ))
        }
    }

    /// `add_into_f32`: `dest = a + b` in place ([`super::Residual::write_into`]).
    pub(super) struct AddInto;

    impl candle_core::InplaceOp3 for AddInto {
        fn name(&self) -> &'static str {
            "add-into"
        }

        /// Never reached: [`super::Residual::write_into`] adds, then copies,
        /// off a card.
        fn cpu_fwd(
            &self,
            _: &mut CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<()> {
            candle_core::bail!("add-into is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s1: &mut candle_core::CudaStorage,
            l1: &Layout,
            s2: &candle_core::CudaStorage,
            l2: &Layout,
            s3: &candle_core::CudaStorage,
            l3: &Layout,
        ) -> Result<()> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::WrapErr;

            let (Some((oo, oe)), Some((ao, ae)), Some((bo, be))) = (
                l1.contiguous_offsets(),
                l2.contiguous_offsets(),
                l3.contiguous_offsets(),
            ) else {
                candle_core::bail!("add-into: operands must be contiguous");
            };
            let numel = oe - oo;
            if ae - ao != numel || be - bo != numel || numel == 0 {
                candle_core::bail!("add-into: sizes {} {} {}", numel, ae - ao, be - bo);
            }
            let dev = s1.device.clone();
            let a = s2.as_cuda_slice::<f32>()?.slice(ao..ae);
            let b = s3.as_cuda_slice::<f32>()?.slice(bo..be);
            let mut out = s1.as_cuda_slice_mut::<f32>()?.slice_mut(oo..oe);
            let func = dev.get_or_load_custom_func(
                "add_into_f32",
                "swarmllm_fused_decode",
                crate::inference::fast_math::FUSED_DECODE_PTX,
            )?;
            let mut builder = func.builder();
            builder.arg(&numel);
            builder.arg(&a);
            builder.arg(&b);
            builder.arg(&mut out);
            // SAFETY: ffi. Three contiguous ranges of `numel` f32s, checked above.
            unsafe { builder.launch(LaunchConfig::for_num_elems(numel as u32)) }.w()?;
            Ok(())
        }
    }

    /// candle's own `rmsnorm_f32` (`candle-kernels/src/reduce.cu`), launched as
    /// `candle_nn::ops::rms_norm` launches it but with [`super::norm_block`]'s
    /// threads — only for the rows where that differs from candle's 32.
    pub(super) struct WideRmsNorm {
        pub(super) eps: f32,
    }

    impl candle_core::CustomOp2 for WideRmsNorm {
        fn name(&self) -> &'static str {
            "wide-rms-norm"
        }

        /// Never reached: [`super::RmsNorm::forward`] sends every tensor off a
        /// card to `candle_nn`, which IS the CPU implementation.
        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!(
                "wide-rms-norm is CUDA-only; RmsNorm::forward routes other devices to candle_nn"
            )
        }

        fn cuda_fwd(
            &self,
            s1: &candle_core::CudaStorage,
            l1: &Layout,
            s2: &candle_core::CudaStorage,
            l2: &Layout,
        ) -> Result<(candle_core::CudaStorage, Shape)> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::{kernels, WrapErr};

            let dev = s1.device.clone();
            let (Some((xo, xe)), Some((wo, we))) =
                (l1.contiguous_offsets(), l2.contiguous_offsets())
            else {
                candle_core::bail!("wide-rms-norm: inputs must be contiguous");
            };
            let dims = l1.shape().dims();
            let numel = xe - xo;
            let ncols = *dims.last().unwrap_or(&0);
            if numel == 0 || ncols == 0 || numel % ncols != 0 || we - wo != ncols {
                candle_core::bail!("wide-rms-norm: bad shape {dims:?} (alpha {})", we - wo);
            }
            let x = s1.as_cuda_slice::<f32>()?.slice(xo..xe);
            let alpha = s2.as_cuda_slice::<f32>()?.slice(wo..we);
            // Every element is assigned: one block a row, its loop over every column.
            let mut dst = dev.alloc_fully_overwritten::<f32>(numel)?;
            let block_size = super::norm_block(ncols);
            let cfg = LaunchConfig {
                grid_dim: ((numel / ncols) as u32, 1, 1),
                block_dim: (block_size, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_func("rmsnorm_f32", &kernels::REDUCE)?;
            let (ncols_i, block_i) = (ncols as i32, block_size as i32);
            let mut builder = func.builder();
            builder.arg(&x);
            builder.arg(&mut dst);
            builder.arg(&alpha);
            builder.arg(&ncols_i);
            builder.arg(&block_i);
            builder.arg(&self.eps);
            // SAFETY: ffi. Contiguity and every length are checked above; the
            // kernel reads `numel` of `x` and `ncols` of `alpha` and writes
            // `numel` into `dst`.
            unsafe { builder.launch(cfg) }.w()?;
            Ok((
                candle_core::CudaStorage::wrap_cuda_slice(dst, dev),
                l1.shape().clone(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;

    fn norm(dim: usize, dev: &Device) -> RmsNorm {
        let w = (Tensor::rand(0.5f32, 1.5, dim, &Device::Cpu).unwrap())
            .to_device(dev)
            .unwrap();
        RmsNorm::from_qtensor(QTensor::quantize(&w, GgmlDType::F32).unwrap(), 1e-5).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Off CUDA the pending residual resolves through exactly the ops the loop
    /// used to write — `delta + base`, then `rms_norm` — so a CPU node's replies
    /// cannot move with this change.
    #[test]
    fn a_pending_residual_resolves_to_the_composed_ops_on_the_cpu() {
        let dev = Device::Cpu;
        let n = norm(96, &dev);
        let delta = Tensor::randn(0f32, 1.0, (2, 3, 96), &dev).unwrap();
        let base = Tensor::randn(0f32, 1.0, (2, 3, 96), &dev).unwrap();

        let want_sum = (&delta + &base).unwrap();
        let want_normed = n.forward(&want_sum).unwrap();
        let (sum, normed) = Residual::pending(delta.clone(), base.clone())
            .add_norm(&n)
            .unwrap();
        assert_eq!(bits(&sum), bits(&want_sum));
        assert_eq!(bits(&normed), bits(&want_normed));

        let materialised = Residual::pending(delta, base).into_tensor().unwrap();
        assert_eq!(bits(&materialised), bits(&want_sum));

        // A Ready residual is normalised as-is.
        let (same, normed2) = Residual::Ready(want_sum.clone()).add_norm(&n).unwrap();
        assert_eq!(bits(&same), bits(&want_sum));
        assert_eq!(bits(&normed2), bits(&want_normed));
    }

    /// Our `RmsNorm` must compute what `quantized_nn::RmsNorm` did — every norm
    /// in the model moved to it, fused or not.
    #[test]
    fn our_rms_norm_matches_the_one_it_replaced() {
        let dev = Device::Cpu;
        let w = Tensor::rand(0.5f32, 1.5, 64, &dev).unwrap();
        let theirs = candle_transformers::quantized_nn::RmsNorm::from_qtensor(
            QTensor::quantize(&w, GgmlDType::F32).unwrap(),
            1e-6,
        )
        .unwrap();
        let ours =
            RmsNorm::from_qtensor(QTensor::quantize(&w, GgmlDType::F32).unwrap(), 1e-6).unwrap();
        let x = Tensor::randn(0f32, 2.0, (3, 5, 64), &dev).unwrap();
        assert_eq!(
            bits(&ours.forward(&x).unwrap()),
            bits(&theirs.forward(&x).unwrap())
        );
    }

    /// The CUDA fusion must agree with `badd_f32` + `rmsnorm_f32` EXACTLY, and
    /// its two outputs must be views of one allocation, not copies.
    ///
    /// Bit-identity is the bar for the reason `fast_math`'s silu×up test gives:
    /// the change is worth a few submissions per layer, far below what a clock
    /// resolves here, so it ships on the count — and a count A/B means nothing
    /// unless both arms compute the same thing.
    ///
    /// The widths cover both of candle's launch geometries (32 threads below
    /// 1024 columns, 1024 at or above), a width that is not a multiple of
    /// either, a prefill-sized block and a batch.
    ///
    /// ⚠ Gated, so no default build compiles it — run
    /// `cargo test --features candle-cuda --lib residual_norm -- --nocapture`
    /// and look for the SKIPPED line before believing a pass.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_add_rms_norm_is_bit_identical_to_the_composed_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED add_rms_norm bit-identity: no CUDA device ({e})");
                return;
            }
        };
        assert!(
            fuse_add_rms_norm_on_cuda(),
            "SWARMLLM_FUSE_ADD_RMSNORM=0 makes this test compare the composed path with itself"
        );
        for shape in [
            vec![1usize, 1, 2048],
            vec![1, 1, 896],
            vec![1, 1, 1000],
            vec![1, 1, 3072],
            vec![1, 128, 3072],
            vec![4, 1, 4096],
        ] {
            let ncols = *shape.last().unwrap();
            let n = norm(ncols, &dev);
            let a = Tensor::randn(0f32, 1.0, shape.as_slice(), &dev).unwrap();
            let b = Tensor::randn(0f32, 3.0, shape.as_slice(), &dev).unwrap();
            assert!(
                fusable_on_cuda(&a, &b, &n),
                "{shape:?} should take the fused path"
            );

            let want_sum = (&a + &b).unwrap();
            let want_normed = n.forward(&want_sum).unwrap();
            let (sum, normed) = add_rms_norm(&a, &b, &n).unwrap();

            assert_eq!(sum.dims(), shape.as_slice());
            assert_eq!(normed.dims(), shape.as_slice());
            // Zero-copy: one storage, normed at offset 0, sum right after it.
            assert_eq!(normed.layout().start_offset(), 0, "{shape:?}: normed moved");
            assert_eq!(
                sum.layout().start_offset(),
                a.elem_count(),
                "{shape:?}: sum was copied"
            );
            assert!(normed.is_contiguous() && sum.is_contiguous());

            for (label, got, want) in [("sum", &sum, &want_sum), ("normed", &normed, &want_normed)]
            {
                let (g, w) = (bits(got), bits(want));
                assert_eq!(g.len(), w.len());
                if let Some(i) = g.iter().zip(&w).position(|(x, y)| x != y) {
                    panic!(
                        "{shape:?} {label}: element {i} differs: fused {} vs composed {}",
                        f32::from_bits(g[i]),
                        f32::from_bits(w[i])
                    );
                }
            }
        }
    }

    /// The fused norm's Q8_1 rows are `quantize_q8_1`'s of its normed output,
    /// byte for byte — at a width that pads (2304), one normed by 32 threads
    /// (384) and by 1024, one row and several — and a product of that output
    /// READS them: it takes the held rows, answers as the product that
    /// quantizes for itself, bit for bit, and answers otherwise when the rows
    /// held for it are another tensor's (so it is not ignoring them).
    ///
    /// ⚠ Gated: `cargo test --features candle-cuda --lib residual_norm -- --nocapture`.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_the_norms_q8_rows_are_quantize_q8_1s() {
        use candle_core::quantized::cuda::Q8Rows;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED norm q8 rows: no CUDA device ({e})");
                return;
            }
        };
        let Device::Cuda(card) = &dev else {
            unreachable!("new_cuda made a card device")
        };
        let held = q8_rows::taken_for_a_test;
        for shape in [
            vec![1usize, 1, 3584],
            vec![1, 1, 2304],
            vec![3, 1, 2048],
            vec![2, 1, 384],
            vec![8, 1, 896],
        ] {
            let ncols = *shape.last().unwrap();
            let n = norm(ncols, &dev);
            let a = Tensor::randn(0f32, 1.0, shape.as_slice(), &dev).unwrap();
            let b = Tensor::randn(0f32, 3.0, shape.as_slice(), &dev).unwrap();
            q8_rows::forget();
            let (_, normed) = add_rms_norm(&a, &b, &n).unwrap();
            let (made, rows) = held().unwrap_or_else(|| panic!("{shape:?}: no rows held"));
            assert!(
                made.same_storage(&normed),
                "{shape:?}: held for another tensor"
            );
            let got = rows.to_host(card).unwrap();
            let want = Q8Rows::quantize(&normed).unwrap().to_host(card).unwrap();
            assert_eq!(got.len(), want.len(), "{shape:?}");
            if let Some(i) = got.iter().zip(&want).position(|(g, w)| g != w) {
                panic!(
                    "{shape:?}: byte {i} (block {}) differs: norm {} vs quantize_q8_1 {}",
                    i / 36,
                    got[i],
                    want[i]
                );
            }

            let w = Tensor::randn(0f32, 0.05, (64, ncols), &dev).unwrap();
            let proj = crate::inference::layers::QMatMul::from_qtensor(
                QTensor::quantize(&w, GgmlDType::Q4_0).unwrap(),
            )
            .unwrap();
            let (_, normed) = add_rms_norm(&a, &b, &n).unwrap();
            let read = proj.forward(&normed).unwrap();
            assert!(
                held().is_none(),
                "{shape:?}: the product left the rows held"
            );
            let own = proj.forward(&normed.copy().unwrap()).unwrap();
            assert_eq!(
                bits(&read),
                bits(&own),
                "{shape:?}: the held rows changed the product"
            );

            // A residual that is already one tensor (after a graph group
            // boundary): `rmsnorm_q8_f32`, the plain norm's bits, its rows.
            let x = Tensor::randn(0f32, 2.0, shape.as_slice(), &dev).unwrap();
            let (_, normed) = Residual::Ready(x.clone()).add_norm(&n).unwrap();
            assert_eq!(
                bits(&normed),
                bits(&n.forward(&x).unwrap()),
                "{shape:?}: the ready norm moved"
            );
            let (made, rows) =
                held().unwrap_or_else(|| panic!("{shape:?}: no rows held for the ready norm"));
            assert!(made.same_storage(&normed));
            assert_eq!(
                rows.to_host(card).unwrap(),
                Q8Rows::quantize(&normed).unwrap().to_host(card).unwrap(),
                "{shape:?}: the ready norm's rows"
            );

            // A forward whose weights turn their input first writes none, to the same values.
            {
                let _unread = q8_rows::unread_while(true);
                let (_, plain) = add_rms_norm(&a, &b, &n).unwrap();
                assert!(held().is_none(), "{shape:?}: rows nobody reads");
                assert_eq!(bits(&plain), bits(&add_rms_norm(&a, &b, &n).unwrap().1));
                let (_, plain) = Residual::Ready(x).add_norm(&n).unwrap();
                assert!(held().is_none(), "{shape:?}: rows nobody reads");
                assert_eq!(bits(&plain), bits(&normed));
            }

            // Rows of another tensor, held for this one: the product follows them.
            let (_, normed) = add_rms_norm(&a, &b, &n).unwrap();
            let other = Tensor::randn(0f32, 1.0, shape.as_slice(), &dev).unwrap();
            q8_rows::hold(&normed, Q8Rows::quantize(&other).unwrap());
            let planted = proj.forward(&normed).unwrap();
            assert_ne!(
                bits(&planted),
                bits(&own),
                "{shape:?}: the product never read the rows"
            );
        }
        q8_rows::forget();
    }

    /// A group boundary's pending sum added straight into the parked state is
    /// the sum taken and copied there, bit for bit; a ready residual is copied.
    ///
    /// ⚠ Gated: `cargo test --features candle-cuda --lib residual_norm -- --nocapture`.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_a_pending_sum_written_into_place_is_the_sum_copied() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED write_into: no CUDA device ({e})");
                return;
            }
        };
        for shape in [vec![1usize, 1, 3584], vec![1, 5, 2304]] {
            let a = Tensor::randn(0f32, 1.0, shape.as_slice(), &dev).unwrap();
            let b = Tensor::randn(0f32, 3.0, shape.as_slice(), &dev).unwrap();
            let parked = Tensor::zeros(shape.as_slice(), candle_core::DType::F32, &dev).unwrap();
            assert!(
                add_into_on_cuda(&a, &b, &parked),
                "{shape:?} should add in place"
            );
            Residual::pending(a.clone(), b.clone())
                .write_into(&parked)
                .unwrap();
            assert_eq!(
                bits(&parked),
                bits(&(&a + &b).unwrap()),
                "{shape:?}: the parked sum"
            );
            Residual::Ready(a.clone()).write_into(&parked).unwrap();
            assert_eq!(bits(&parked), bits(&a), "{shape:?}: the parked copy");
        }
    }

    /// A card norms a row of 512-1023 columns with 1024 threads, not candle's
    /// 32 — and the answer is candle's to rounding: within 1e-5 of
    /// `candle_nn`'s 32-thread kernel and of an f64 norm of the same row.
    /// Each width is checked to take the wide launch at all, so the
    /// comparison is not of candle with itself.
    ///
    /// ⚠ Gated: `cargo test --features candle-cuda --lib residual_norm -- --nocapture`.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_narrow_row_normed_with_1024_threads_is_candles_norm() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED wide norm: no CUDA device ({e})");
                return;
            }
        };
        for (rows, ncols) in [
            (1usize, 896usize),
            (8, 896),
            (300, 896),
            (3, 576),
            (2, 1000),
        ] {
            assert_eq!(
                norm_block(ncols),
                1024,
                "{ncols}: SWARMLLM_NORM_WIDE_FROM is set"
            );
            let n = norm(ncols, &dev);
            let x = Tensor::randn(0f32, 2.0, (rows, ncols), &dev).unwrap();
            assert!(
                wide_on_cuda(&x, &n),
                "{rows}x{ncols} should take the wide launch"
            );
            let ours = n.forward(&x).unwrap().to_vec2::<f32>().unwrap();
            let candles = candle_nn::ops::rms_norm(&x, &n.weight, n.eps as f32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let xs = x.to_vec2::<f32>().unwrap();
            let w = n.weight.to_vec1::<f32>().unwrap();
            for r in 0..rows {
                let mean = xs[r].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / ncols as f64;
                let scale = 1.0 / (mean + n.eps).sqrt();
                for c in 0..ncols {
                    let want = f64::from(xs[r][c]) * scale * f64::from(w[c]);
                    let tol = 1e-5 * want.abs().max(1.0);
                    assert!(
                        (f64::from(ours[r][c]) - want).abs() <= tol,
                        "{rows}x{ncols} [{r},{c}]: {} against f64 {want}",
                        ours[r][c]
                    );
                    assert!(
                        (ours[r][c] - candles[r][c]).abs() as f64 <= tol,
                        "{rows}x{ncols} [{r},{c}]: {} against candle's {}",
                        ours[r][c],
                        candles[r][c]
                    );
                }
            }
        }
    }
}
