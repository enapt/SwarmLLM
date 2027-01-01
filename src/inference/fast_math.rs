//! Vectorised `expf` for the CPU inference path, and the fused SiLU×gate op
//! built on it.
//!
//! Every `exp` on the CPU forward pass was a scalar libm call: the fused
//! attention softmax (one per score — ~540 M for an 896-token llama-3.2-3b
//! prompt), SiLU in the FFN (one per gate element — ~205 M for the same
//! prompt), and the decode attention kernel's softmax. At ~20 ns each that is
//! several seconds of a 35 s prompt, and the profiler filed it under
//! "attention" and "activation * gate" where it looked like tensor work.
//!
//! `exp_inplace` evaluates eight lanes at a time with the Cephes polynomial
//! (the `exp_ps` of sse_mathfun / llama.cpp's `ggml_v_expf` lineage): range
//! reduction by `ln 2` split in two, a degree-5 polynomial on the remainder,
//! and the power of two assembled into the exponent bits. Maximum relative
//! error against libm is ~2 ulp (pinned by `vectorised_exp_tracks_libm`);
//! inputs below about −87.3 underflow to 0 where libm would return a
//! denormal, and inputs above 88.37 saturate — both fine for softmax (shifted
//! inputs are ≤ 0) and SiLU (where `exp(-x)` → 0 or ∞ gives the right limit).
//! A processor with 512-bit registers runs the same operations on sixteen, the
//! same bits (`wide_registers`).
//! ARM runs llama.cpp's NEON kernel four at a time (`inference::neon_exp`);
//! an x86 build without AVX2 falls back to `f32::exp`.
//!
//! Not bit-identical to libm; the consumers are tolerance-tested against the
//! composed reference (`fused_matches_composed_reference` at 1e-6,
//! `fused_silu_gate_matches_candle`), which is the same bar the fused softmax
//! itself was held to when it replaced four candle ops.

use candle_core::{CpuStorage, CustomOp2, DType, Device, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

/// `xs[i] = exp(xs[i])` for every element.
#[inline]
pub fn exp_inplace(xs: &mut [f32]) {
    #[cfg(target_feature = "avx2")]
    {
        if wide_registers() {
            // SAFETY: the processor has AVX-512F.
            return unsafe { avx512::exp_inplace(xs) };
        }
        // SAFETY: compiled only when the target has AVX2 (+FMA comes with the
        // x86-64-v3 / native targets this project builds for).
        unsafe { exp_inplace_avx2(xs) }
    }
    #[cfg(target_arch = "aarch64")]
    if super::neon_exp::wanted() {
        return super::neon_exp::exp_inplace(xs);
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        for x in xs.iter_mut() {
            *x = x.exp();
        }
    }
}

/// `xs[i] = tanh(xs[i])` on [`exp_inplace`]'s lanes, as Cephes's `tanhf` has it:
/// a polynomial below 0.625, where `1 − 2 / (e^(2|x|) + 1)` would cancel, that
/// past it. Within 2e-7 of the exact function (`tanh_tracks_the_exact_function`).
#[inline]
pub fn tanh_inplace(xs: &mut [f32]) {
    const AT_ONCE: usize = 64;
    let mut powers = [0f32; AT_ONCE];
    for xs in xs.chunks_mut(AT_ONCE) {
        let powers = &mut powers[..xs.len()];
        for (p, x) in powers.iter_mut().zip(&*xs) {
            *p = 2.0 * x.abs();
        }
        exp_inplace(powers);
        for (x, p) in xs.iter_mut().zip(&*powers) {
            let z = *x * *x;
            let bend = (((-5.704_988_7e-3 * z + 2.063_909e-2) * z - 5.373_971_6e-2) * z
                + 1.333_144_2e-1)
                * z
                - 3.333_328e-1;
            let near = *x + *x * z * bend;
            let far = (1.0 - 2.0 / (p + 1.0)).copysign(*x);
            *x = if x.abs() < 0.625 { near } else { far };
        }
    }
}

/// Inkling 2's `beta` for the gate and for `up` in [`situ_mul_into`] (llama.cpp
/// `LLM_FFN_SITU_MOE`, `inkling2.activation.situ_beta` and `situ_linear_beta`;
/// a file naming others is refused, `layers::inkling2::Described::read`).
pub const SITU_BETA: f32 = 4.0;
/// See [`SITU_BETA`].
pub const SITU_LINEAR_BETA: f32 = 25.0;

/// `out[i] = β·tanh(gate[i] / β) · sigmoid(gate[i]) · λ·tanh(up[i] / λ)` —
/// Inkling 2's activation: a SiLU and an `up` that level off, at
/// [`SITU_BETA`] and [`SITU_LINEAR_BETA`].
#[inline]
pub fn situ_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    const AT_ONCE: usize = 64;
    let (mut bent, mut shut) = ([0f32; AT_ONCE], [0f32; AT_ONCE]);
    for ((gate, up), out) in gate
        .chunks(AT_ONCE)
        .zip(up.chunks(AT_ONCE))
        .zip(out.chunks_mut(AT_ONCE))
    {
        let (bent, shut) = (&mut bent[..gate.len()], &mut shut[..gate.len()]);
        for ((b, s), g) in bent.iter_mut().zip(&mut *shut).zip(gate) {
            (*b, *s) = (g / SITU_BETA, -g);
        }
        tanh_inplace(bent);
        exp_inplace(shut);
        for (o, u) in out.iter_mut().zip(up) {
            *o = u / SITU_LINEAR_BETA;
        }
        tanh_inplace(out);
        for ((o, b), s) in out.iter_mut().zip(&*bent).zip(&*shut) {
            *o *= SITU_LINEAR_BETA * SITU_BETA * b / (1.0 + s);
        }
    }
}

/// [`situ_mul_into`] over two tensors of one shape: one pass on the processor,
/// candle's composition on a card.
pub fn situ_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let on_the_processor = gate.device().is_cpu()
        && up.device().is_cpu()
        && gate.dims() == up.dims()
        && gate.dtype() == DType::F32
        && up.dtype() == DType::F32;
    if !on_the_processor {
        let (beta, linear) = (f64::from(SITU_BETA), f64::from(SITU_LINEAR_BETA));
        let bent = ((gate / beta)?.tanh()? * (beta * linear))?;
        let opened = (bent * candle_nn::ops::sigmoid(gate)?)?;
        return opened * (up / linear)?.tanh()?;
    }
    let (g, u) = (gate.contiguous()?, up.contiguous()?);
    let ((g_store, g_at), (u_store, u_at)) = (g.storage_and_layout(), u.storage_and_layout());
    let (
        candle_core::Storage::Cpu(CpuStorage::F32(g_all)),
        candle_core::Storage::Cpu(CpuStorage::F32(u_all)),
    ) = (&*g_store, &*u_store)
    else {
        candle_core::bail!("situ-mul: f32 only");
    };
    let count = gate.elem_count();
    let g = &g_all[g_at.start_offset()..][..count];
    let u = &u_all[u_at.start_offset()..][..count];
    let mut out = vec![0f32; count];
    out.par_chunks_mut(1024)
        .zip(g.par_chunks(1024))
        .zip(u.par_chunks(1024))
        .for_each(|((o, g), u)| situ_mul_into(g, u, o));
    Tensor::from_vec(out, gate.shape(), gate.device())
}

/// `out[i] = gate[i] / (1 + exp(-gate[i])) * up[i]` — SiLU(gate) × up in one pass.
#[inline]
pub fn silu_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    #[cfg(target_feature = "avx2")]
    {
        if wide_registers() {
            // SAFETY: the processor has AVX-512F.
            return unsafe { avx512::silu_mul(gate, up, out) };
        }
        unsafe { silu_mul_avx2(gate, up, out) }
    }
    #[cfg(target_arch = "aarch64")]
    if super::neon_exp::wanted() {
        return super::neon_exp::silu_mul(gate, up, out);
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        for ((g, u), o) in gate.iter().zip(up).zip(out.iter_mut()) {
            *o = g / (1.0 + (-g).exp()) * u;
        }
    }
}

/// `out[i] = gelu(gate[i]) * up[i]`, GELU in its tanh form (llama.cpp
/// `ggml_gelu`, HF `gelu_pytorch_tanh`) written as what it equals exactly,
/// `0.5·v·(1 + tanh u) = v / (1 + e^(−2u))`, `u = √(2/π)·v·(1 + 0.044715·v²)`:
/// on x86 eight at a time on [`silu_mul_into`]'s vector `exp`, on ARM four,
/// else libm's `expf` — never `tanhf`, which held a Gemma prompt's activation at a third of
/// its time (2026-12-10). The form has no cancellation where candle's has one
/// (`1 + tanh u` for negative `v`), and each element is computed alone, a
/// short tail padded into the vector, so the bits do not depend on where a
/// slice is cut. Within ~2e-6 of the exact function (`gelu_tracks_the_exact_tanh_form`);
/// llama.cpp's processor reads GELU off an f16 table. Gemma's feed-forward and
/// Gemma 4's experts.
#[inline]
pub fn gelu_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    #[cfg(target_feature = "avx2")]
    {
        if wide_registers() {
            // SAFETY: the processor has AVX-512F.
            return unsafe { avx512::gelu_mul(gate, up, out) };
        }
        unsafe { avx2::gelu_mul_avx2(gate, up, out) }
    }
    #[cfg(target_arch = "aarch64")]
    if super::neon_exp::wanted() {
        return super::neon_exp::gelu_mul(gate, up, out, GELU_SQRT_TWO_OVER_PI, GELU_COEF);
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        for ((&v, &u), o) in gate.iter().zip(up).zip(out.iter_mut()) {
            let x = GELU_SQRT_TWO_OVER_PI * v * (1.0 + GELU_COEF * v * v);
            *o = v / (1.0 + (-2.0 * x).exp()) * u;
        }
    }
}

/// √(2/π), GELU's tanh form's scale (candle's and llama.cpp's constant).
const GELU_SQRT_TWO_OVER_PI: f32 = 0.797_884_6;
/// GELU's tanh form's cubic coefficient.
const GELU_COEF: f32 = 0.044_715;

/// gpt-oss's `alpha` in [`swiglu_oai_mul_into`] (llama.cpp
/// `LLM_FFN_SWIGLU_OAI_MOE`, `llama-graph.cpp`; HF's `GptOssExperts.alpha`).
pub const SWIGLU_OAI_ALPHA: f32 = 1.702;
/// gpt-oss's clamp in [`swiglu_oai_mul_into`] (HF's `swiglu_limit`).
pub const SWIGLU_OAI_LIMIT: f32 = 7.0;

/// `out[i] = swiglu_oai(gate[i], up[i])` — gpt-oss's activation, llama.cpp's
/// `ggml_compute_forward_swiglu_oai_f32` expression for expression: the gate
/// clamped from ABOVE only (`std::min`), `up` both ways (`std::clamp`), a
/// sigmoid sharpened by [`SWIGLU_OAI_ALPHA`] through libm's `expf`, and `up`
/// lifted by one. Scalar on purpose, as llama.cpp's is: `f32::exp` is the
/// same libm call, so a product here holds llama.cpp's bits. A NaN gate stays
/// NaN, as `std::min(NaN, limit)` does.
#[inline]
pub fn swiglu_oai_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    const LIMIT: f32 = SWIGLU_OAI_LIMIT;
    for ((&g, &u), o) in gate.iter().zip(up).zip(out.iter_mut()) {
        let x = if LIMIT < g { LIMIT } else { g };
        // `std::clamp` and `f32::clamp` agree on every input, NaN and -0 too.
        let y = u.clamp(-LIMIT, LIMIT);
        let out_glu = x / (1.0 + (SWIGLU_OAI_ALPHA * (-x)).exp());
        *o = out_glu * (y + 1.0);
    }
}

/// [`swiglu_oai_mul_into`] over two tensors of one shape: one pass on the
/// processor, ONE launch on a card (`swiglu_oai_mul_f32`, llama.cpp's CUDA
/// expression; a card's `exp` is not libm's, so a card's product is judged
/// against llama.cpp's, never by its bits), candle's composition elsewhere.
/// The composition's scalar `minimum` / `clamp` copy their scalars from the
/// host, which a captured decode step cannot hold (#390 step 7).
pub fn swiglu_oai_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let fusable = gate.dtype() == DType::F32
        && up.dtype() == DType::F32
        && gate.is_contiguous()
        && up.is_contiguous()
        && gate.dims() == up.dims()
        && up.device().same_device(gate.device());
    if fusable {
        match gate.device() {
            Device::Cpu => return gate.apply_op2_no_bwd(up, &SwigluOaiMul),
            #[cfg(feature = "candle-cuda")]
            Device::Cuda(_) => return gate.apply_op2_no_bwd(up, &SwigluOaiMul),
            _ => {}
        }
    }
    swiglu_oai_composed(gate, up)
}

/// [`swiglu_oai_mul`] as candle ops. On the processor each op is llama.cpp's
/// (candle's f32 `exp` is libm's too), so it holds [`swiglu_oai_mul_into`]'s
/// bits there — pinned by `swiglu_oai_is_llama_cpps_expression`.
fn swiglu_oai_composed(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let x = gate.minimum(SWIGLU_OAI_LIMIT)?;
    let y = up.clamp(-SWIGLU_OAI_LIMIT, SWIGLU_OAI_LIMIT)?;
    let sigmoid_den = x
        .affine(-f64::from(SWIGLU_OAI_ALPHA), 0.0)?
        .exp()?
        .affine(1.0, 1.0)?;
    (x / sigmoid_den)? * y.affine(1.0, 1.0)?
}

#[derive(Debug, Clone)]
struct SwigluOaiMul;

impl CustomOp2 for SwigluOaiMul {
    fn name(&self) -> &'static str {
        "swiglu-oai-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(g), CpuStorage::F32(u)) = (s1, s2) else {
            candle_core::bail!("swiglu-oai-mul: f32 only");
        };
        let (Some((go, ge)), Some((uo, ue))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            candle_core::bail!("swiglu-oai-mul: inputs must be contiguous");
        };
        let g = &g[go..ge];
        let u = &u[uo..ue];
        if g.len() != u.len() {
            candle_core::bail!("swiglu-oai-mul: shape mismatch {} vs {}", g.len(), u.len());
        }
        let mut out = vec![0f32; g.len()];
        let chunk = l1.dims().last().copied().unwrap_or(g.len()).max(1024);
        out.par_chunks_mut(chunk)
            .zip(g.par_chunks(chunk))
            .zip(u.par_chunks(chunk))
            .for_each(|((o, g), u)| swiglu_oai_mul_into(g, u, o));
        Ok((CpuStorage::F32(out), Shape::from_dims(l1.shape().dims())))
    }

    /// One `swiglu_oai_mul_f32` launch (`kernels/fused_decode.cu`), its output
    /// from `alloc_fully_overwritten` as [`SiluMul`]'s is.
    #[cfg(feature = "candle-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;

        let dev = s1.device.clone();
        let g = s1.as_cuda_slice::<f32>()?;
        let u = s2.as_cuda_slice::<f32>()?;
        let (Some((go, ge)), Some((uo, ue))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
        else {
            candle_core::bail!("swiglu-oai-mul: inputs must be contiguous");
        };
        let numel = ge - go;
        if numel != ue - uo {
            candle_core::bail!("swiglu-oai-mul: shape mismatch {numel} vs {}", ue - uo);
        }
        let g = g.slice(go..ge);
        let u = u.slice(uo..ue);
        let out = dev.alloc_fully_overwritten::<f32>(numel)?;
        let func = dev.get_or_load_custom_func(
            "swiglu_oai_mul_f32",
            "swarmllm_fused_decode",
            FUSED_DECODE_PTX,
        )?;
        let cfg = LaunchConfig::for_num_elems(numel as u32);
        let (alpha, limit) = (SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT);
        let mut builder = func.builder();
        builder.arg(&numel);
        builder.arg(&alpha);
        builder.arg(&limit);
        builder.arg(&g);
        builder.arg(&u);
        builder.arg(&out);
        // SAFETY: ffi. Shapes and contiguity are checked above; the kernel
        // reads `numel` elements of each input and writes `numel` of the
        // output, all three allocated at that length.
        unsafe { builder.launch(cfg) }.w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from_dims(l1.shape().dims()),
        ))
    }
}

#[cfg(target_feature = "avx2")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Eight `expf` at once. Cephes coefficients; see the module doc.
    #[inline(always)]
    pub(super) unsafe fn exp256_ps(x: __m256) -> __m256 {
        let x = _mm256_min_ps(x, _mm256_set1_ps(88.376_26));
        let x = _mm256_max_ps(x, _mm256_set1_ps(-88.376_26));
        // n = floor(x * log2(e) + 0.5)
        let fx = _mm256_fmadd_ps(
            x,
            _mm256_set1_ps(std::f32::consts::LOG2_E),
            _mm256_set1_ps(0.5),
        );
        let fx = _mm256_floor_ps(fx);
        // r = x - n*ln2, with ln2 split so the product is exact
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut y = _mm256_set1_ps(1.987_569_2e-4);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.398_2e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.333_452e-3));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.166_579_6e-2));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.666_666_5e-1));
        // Cephes p5 = 5.0000001201e-1, which is 0.5 exactly in f32.
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5));
        let r2 = _mm256_mul_ps(r, r);
        y = _mm256_fmadd_ps(y, r2, r);
        y = _mm256_add_ps(y, _mm256_set1_ps(1.0));
        // 2^n via the exponent field
        let n = _mm256_cvttps_epi32(fx);
        let n = _mm256_add_epi32(n, _mm256_set1_epi32(0x7f));
        let n = _mm256_slli_epi32(n, 23);
        _mm256_mul_ps(y, _mm256_castsi256_ps(n))
    }

    #[inline(always)]
    pub(super) unsafe fn exp_inplace_avx2(xs: &mut [f32]) {
        let (chunks, rest) = xs.as_chunks_mut::<8>();
        for c in chunks.iter_mut() {
            let v = _mm256_loadu_ps(c.as_ptr());
            _mm256_storeu_ps(c.as_mut_ptr(), exp256_ps(v));
        }
        for x in rest {
            *x = x.exp();
        }
    }

    /// [`super::gelu_mul_into`] eight at a time; a tail of fewer than eight
    /// goes through the same vector, padded, so every element's bits are the
    /// same wherever a slice is cut.
    #[inline(always)]
    pub(super) unsafe fn gelu_mul_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let eight = |g: __m256, u: __m256| {
            let k = _mm256_set1_ps(super::GELU_SQRT_TWO_OVER_PI);
            let one = _mm256_set1_ps(1.0);
            let cubic = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(super::GELU_COEF), g), g, one);
            let x = _mm256_mul_ps(_mm256_mul_ps(k, g), cubic);
            let e = exp256_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0), x));
            _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u)
        };
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let mut i = 0;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gate.as_ptr().add(i));
            let u = _mm256_loadu_ps(up.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), eight(g, u));
            i += 8;
        }
        if i < n {
            let (mut g, mut u, mut o) = ([0f32; 8], [0f32; 8], [0f32; 8]);
            g[..n - i].copy_from_slice(&gate[i..n]);
            u[..n - i].copy_from_slice(&up[i..n]);
            _mm256_storeu_ps(
                o.as_mut_ptr(),
                eight(_mm256_loadu_ps(g.as_ptr()), _mm256_loadu_ps(u.as_ptr())),
            );
            out[i..n].copy_from_slice(&o[..n - i]);
        }
    }

    #[inline(always)]
    pub(super) unsafe fn silu_mul_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gate.as_ptr().add(i));
            let u = _mm256_loadu_ps(up.as_ptr().add(i));
            let e = exp256_ps(_mm256_sub_ps(zero, g));
            let s = _mm256_div_ps(g, _mm256_add_ps(one, e));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(s, u));
            i += 8;
        }
        while i < n {
            out[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            i += 1;
        }
    }
}
#[cfg(target_feature = "avx2")]
use avx2::{exp_inplace_avx2, silu_mul_avx2};

/// Does this processor run the 512-bit float kernels: this file's and
/// attention's (`attn_rows::avx512`)? The rule of the matrix products
/// (`repack::avx512::here`): VNNI and VBMI beside AVX-512F, which leaves out
/// Skylake-X and Cascade Lake, whose clock drops under 512-bit multiplies. The
/// build stays x86-64-v3: asked once. A/B `SWARMLLM_FLOAT_AVX512=0`.
#[cfg(target_feature = "avx2")]
pub(crate) fn wide_registers() -> bool {
    static HERE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HERE.get_or_init(|| {
        std::env::var("SWARMLLM_FLOAT_AVX512").map_or(true, |v| v != "0")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vbmi")
    })
}

/// [`avx2`]'s kernels sixteen at a time: each element goes through the same
/// operations, so its bits are the same, and what is left past the last
/// sixteen is [`avx2`]'s own.
#[cfg(target_feature = "avx2")]
mod avx512 {
    use std::arch::x86_64::*;

    /// [`super::avx2::exp256_ps`]'s operations, one for one.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn exp512_ps(x: __m512) -> __m512 {
        let x = _mm512_min_ps(x, _mm512_set1_ps(88.376_26));
        let x = _mm512_max_ps(x, _mm512_set1_ps(-88.376_26));
        let fx = _mm512_fmadd_ps(
            x,
            _mm512_set1_ps(std::f32::consts::LOG2_E),
            _mm512_set1_ps(0.5),
        );
        let fx = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(fx);
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693_359_4), x);
        let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.121_944_4e-4), r);
        let mut y = _mm512_set1_ps(1.987_569_2e-4);
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.398_2e-3));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.333_452e-3));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.166_579_6e-2));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.666_666_5e-1));
        y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.5));
        let r2 = _mm512_mul_ps(r, r);
        y = _mm512_fmadd_ps(y, r2, r);
        y = _mm512_add_ps(y, _mm512_set1_ps(1.0));
        let n = _mm512_cvttps_epi32(fx);
        let n = _mm512_add_epi32(n, _mm512_set1_epi32(0x7f));
        let n = _mm512_slli_epi32(n, 23);
        _mm512_mul_ps(y, _mm512_castsi512_ps(n))
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn exp_inplace(xs: &mut [f32]) {
        let (chunks, rest) = xs.as_chunks_mut::<16>();
        for c in chunks.iter_mut() {
            _mm512_storeu_ps(c.as_mut_ptr(), exp512_ps(_mm512_loadu_ps(c.as_ptr())));
        }
        super::exp_inplace_avx2(rest);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let wide = n - n % 16;
        for i in (0..wide).step_by(16) {
            let g = _mm512_loadu_ps(gate.as_ptr().add(i));
            let u = _mm512_loadu_ps(up.as_ptr().add(i));
            let e = exp512_ps(_mm512_sub_ps(_mm512_setzero_ps(), g));
            let s = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0), e));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(s, u));
        }
        super::silu_mul_avx2(&gate[wide..n], &up[wide..n], &mut out[wide..n]);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
        // A safe caller handing unequal slices gets the shortest, never a read past one.
        let n = gate.len().min(up.len()).min(out.len());
        let wide = n - n % 16;
        let k = _mm512_set1_ps(super::GELU_SQRT_TWO_OVER_PI);
        let one = _mm512_set1_ps(1.0);
        for i in (0..wide).step_by(16) {
            let g = _mm512_loadu_ps(gate.as_ptr().add(i));
            let u = _mm512_loadu_ps(up.as_ptr().add(i));
            let cubic = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(super::GELU_COEF), g), g, one);
            let x = _mm512_mul_ps(_mm512_mul_ps(k, g), cubic);
            let e = exp512_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0), x));
            let o = _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, e)), u);
            _mm512_storeu_ps(out.as_mut_ptr().add(i), o);
        }
        super::avx2::gelu_mul_avx2(&gate[wide..n], &up[wide..n], &mut out[wide..n]);
    }
}

/// PTX for the fused decode kernels, compiled from `kernels/fused_decode.cu`
/// by `build.rs` and loaded through candle's `get_or_load_custom_func`.
#[cfg(feature = "candle-cuda")]
pub(crate) const FUSED_DECODE_PTX: &str =
    include_str!(concat!(env!("OUT_DIR"), "/fused_decode.ptx"));

/// `SWARMLLM_FUSE_SILU_MUL=0` puts the two-kernel candle composition back on
/// the CUDA path, so the fusion can be A/B'd inside ONE binary — which is how
/// every other submission-count change here was attributed
/// (`.claude/rules/diagnosis.md` § 4). Read once and cached: this sits on the
/// per-layer decode path.
#[cfg(feature = "candle-cuda")]
fn fuse_silu_mul_on_cuda() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_FUSE_SILU_MUL").as_deref() != Ok("0"))
}

/// Whether [`silu_mul`] on a card also writes its rows as Q8_1 for the down
/// projection (`silu_mul_rows_q8_f32`, `residual_norm::q8_rows`): for the rows
/// candle's vector kernels multiply (at most 8), as the norm's
/// (`residual_norm::q8_rows_wanted`). `SWARMLLM_SILU_Q8=apart` keeps the
/// quantize a launch of its own — the A/B in one binary.
#[cfg(feature = "candle-cuda")]
fn silu_q8_wanted(gate: &Tensor) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SWARMLLM_SILU_Q8").as_deref() != Ok("apart"));
    let width = gate.dims().last().copied().unwrap_or(0);
    on && width > 0
        && (1..=8).contains(&(gate.elem_count() / width))
        && !crate::inference::residual_norm::q8_rows::nobody_reads_them()
}

/// `SWARMLLM_SILU_ROWS=divided` launches the first `silu_mul_rows` kernel back, the one that
/// found each element's row by dividing its index, so the grid-indexed one can be A/B'd inside
/// one binary. The two evaluate one expression and are bit-identical:
/// `cuda_silu_mul_is_bit_identical_to_the_composed_path` checked the divided one until 2026-11-30
/// and checks the grid-indexed one since. Read once and cached.
#[cfg(feature = "candle-cuda")]
fn silu_rows_divided() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_SILU_ROWS").as_deref() == Ok("divided"))
}

/// The launch of `silu_mul_rows_f32`: a grid row per tensor row (the kernel strides
/// past the grid's 65,535) and 256 columns a block across, so no index is divided
/// (`kernels/fused_decode.cu`).
#[cfg(feature = "candle-cuda")]
fn rows_grid(rows: usize, width: usize) -> candle_core::cuda_backend::cudarc::driver::LaunchConfig {
    const BLOCK: u32 = 256;
    let across = width.div_ceil(BLOCK as usize).clamp(1, u32::MAX as usize) as u32;
    let down = rows.clamp(1, 65_535) as u32;
    candle_core::cuda_backend::cudarc::driver::LaunchConfig {
        grid_dim: (across, down, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The launch of a kernel that gives each `(batch, position, head)` row a block: head across the
/// grid's x, position down its y, batch along its z, each clamped to what a grid holds (the
/// kernels stride past it), and `width` threads across the row, rounded up to whole warps, at most
/// 256. No index is divided (`heads_first_f32`, `bhsd_to_bshd_f16` in `kernels/fused_decode.cu`).
#[cfg(feature = "candle-cuda")]
pub(crate) fn row_blocks(
    b: usize,
    seq: usize,
    heads: usize,
    width: usize,
) -> candle_core::cuda_backend::cudarc::driver::LaunchConfig {
    let threads = width.next_multiple_of(32).clamp(32, 256) as u32;
    candle_core::cuda_backend::cudarc::driver::LaunchConfig {
        grid_dim: (
            heads.clamp(1, i32::MAX as usize) as u32,
            seq.clamp(1, 65_535) as u32,
            b.clamp(1, 65_535) as u32,
        ),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `SWARMLLM_BSHD_HALF=compose` puts candle's composition back under [`bshd_half`], so the
/// one-pass kernel can be A/B'd inside one binary. Read once and cached.
#[cfg(feature = "candle-cuda")]
fn bshd_half_composed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_BSHD_HALF").as_deref() == Ok("compose"))
}

/// Heads-first `[b, heads, seq, head_dim]` f32 as flash attention's `[b, seq, heads, head_dim]`
/// f16: the one answer for every tensor flash attention is handed that way (a prompt pass's
/// queries, and keys and values kept as f32).
///
/// On a card, from a contiguous f32 tensor, it is ONE launch (`bhsd_to_bshd_f16`) where candle's
/// `transpose(1, 2).contiguous().to_dtype(F16)` is two (`ucopy_f32`, then `cast_f32_f16`), with
/// the f32 written once and read back between them. Bit-identical to that composition, which runs
/// everywhere else. On the 7B's 512-row prompt chunk it is 40 µs against 167 µs a layer.
/// → `docs/invariants/inference.md` § "Q|K|V and gate|up are ONE weight".
pub(crate) fn bshd_half(t: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "candle-cuda")]
    if t.device().is_cuda()
        && t.dtype() == DType::F32
        && t.rank() == 4
        && t.is_contiguous()
        && t.elem_count() < u32::MAX as usize
        && !bshd_half_composed()
    {
        return t.apply_op1_no_bwd(&BshdHalf);
    }
    t.transpose(1, 2)?.contiguous()?.to_dtype(DType::F16)
}

/// The card's one-pass [`bshd_half`]; reached only through it.
#[cfg(feature = "candle-cuda")]
struct BshdHalf;

#[cfg(feature = "candle-cuda")]
impl candle_core::CustomOp1 for BshdHalf {
    fn name(&self) -> &'static str {
        "bshd-half"
    }

    /// Never reached: [`bshd_half`] hands only card tensors to this op and composes elsewhere.
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("bshd-half is card-only; `bshd_half` composes elsewhere")
    }

    /// One `bhsd_to_bshd_f16` launch. The output comes from `alloc_fully_overwritten`: the kernel
    /// assigns every element of every row.
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
        use candle_core::cuda_backend::WrapErr;

        let dev = s1.device.clone();
        let &[b, heads, seq, head_dim] = l1.shape().dims() else {
            candle_core::bail!(
                "bshd-half: {:?} is not [b, heads, seq, head_dim]",
                l1.shape()
            );
        };
        let Some((o, e)) = l1.contiguous_offsets() else {
            candle_core::bail!("bshd-half: the input must be contiguous");
        };
        let numel = e - o;
        if numel != b * heads * seq * head_dim || numel >= u32::MAX as usize {
            candle_core::bail!("bshd-half: {numel} elements for {:?}", l1.shape());
        }
        let src = s1.as_cuda_slice::<f32>()?.slice(o..e);
        let out = dev.alloc_fully_overwritten::<half::f16>(numel)?;
        let func = dev.get_or_load_custom_func(
            "bhsd_to_bshd_f16",
            "swarmllm_fused_decode",
            FUSED_DECODE_PTX,
        )?;
        let (b_u, heads_u, seq_u, head_u) = (b as u32, heads as u32, seq as u32, head_dim as u32);
        let mut builder = func.builder();
        builder.arg(&src);
        builder.arg(&out);
        builder.arg(&b_u);
        builder.arg(&heads_u);
        builder.arg(&seq_u);
        builder.arg(&head_u);
        // SAFETY: ffi. The input is contiguous and exactly `b * heads * seq * head_dim` long
        // (checked above), all of which the kernel reads; it writes `numel` of `out`, allocated at
        // that length.
        unsafe { builder.launch(row_blocks(b, seq, heads, head_dim)) }.w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from_dims(&[b, seq, heads, head_dim]),
        ))
    }
}

/// `silu(gate) * up` as one fused pass where possible; the candle composition
/// (two ops, two temporaries) everywhere else.
///
/// Fused on the CPU since the AVX2 work, and on CUDA since the decode budget
/// showed `usilu_f32` and `bmul_f32` running once each per layer — two
/// launches, two allocations and two frees for an elementwise pass over a few
/// KB. → `docs/invariants/inference.md` § "A decode token is bound by GPU
/// submission COUNT, not bandwidth".
///
/// On a card the two may be views of rows (`RowView`, card builds) — the gate and up of
/// ONE product, joined at load (`layers::merge_projections_sharing_an_input`)
/// — and are read in place.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let shapes_fusable =
        gate.dtype() == DType::F32 && up.dtype() == DType::F32 && gate.dims() == up.dims();

    if shapes_fusable {
        match gate.device() {
            Device::Cpu if gate.is_contiguous() && up.is_contiguous() => {
                return gate.apply_op2_no_bwd(up, &SiluMul)
            }
            Device::Cpu if processor_rows_in_place(gate.layout(), up.layout()) => {
                return gate.apply_op2_no_bwd(up, &SiluMul)
            }
            #[cfg(feature = "candle-cuda")]
            Device::Cuda(_)
                if up.device().same_device(gate.device())
                    && fuse_silu_mul_on_cuda()
                    && gate.elem_count() < u32::MAX as usize
                    && RowView::of(gate.layout()).is_some()
                    && RowView::of(up.layout()).is_some() =>
            {
                if silu_q8_wanted(gate) {
                    let op = SiluMulQ8::default();
                    let out = gate.apply_op2_no_bwd(up, &op)?;
                    if let Some(rows) = op.q8.into_inner().ok().flatten() {
                        crate::inference::residual_norm::q8_rows::hold(&out, rows);
                    }
                    return Ok(out);
                }
                return gate.apply_op2_no_bwd(up, &SiluMul);
            }
            _ => {}
        }
    }
    candle_nn::ops::silu(gate)? * up
}

/// A tensor read as rows: `rows` of `width` adjacent elements from `start`,
/// each row `row_stride` after the last — a contiguous tensor (`row_stride ==
/// width`) or one narrowed in its last dimension out of a wider contiguous one
/// (`row_stride` its full width), such as one projection's share of a product
/// of projections joined at load (`layers::merge_projections_sharing_an_input`).
/// `None` for every other layout. A card kernel handed one reads the view in
/// place, as llama.cpp's kernels read a `ggml_view_2d` by its `nb[1]`; so does
/// the processor's [`silu_mul`] where its rows are [`SILU_MUL_CHUNK`] wide or more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowView {
    pub(crate) start: usize,
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) row_stride: usize,
}

impl RowView {
    pub(crate) fn of(layout: &Layout) -> Option<Self> {
        let (&width, lead) = layout.dims().split_last()?;
        let (&last_stride, lead_strides) = layout.stride().split_last()?;
        if width == 0 || (width > 1 && last_stride != 1) {
            return None;
        }
        // Innermost first, every leading dimension longer than one must step
        // by the rows inside it: the first sets the row stride, which may not
        // overlap a row.
        let mut row_stride = None;
        let mut inside = 1usize;
        for (&d, &stride) in lead.iter().zip(lead_strides).rev() {
            if d == 1 {
                continue;
            }
            match row_stride {
                None if stride >= width => row_stride = Some(stride),
                Some(rs) if stride == rs.checked_mul(inside)? => {}
                _ => return None,
            }
            inside = inside.checked_mul(d)?;
        }
        Some(Self {
            start: layout.start_offset(),
            rows: lead.iter().product(),
            width,
            row_stride: row_stride.unwrap_or(width),
        })
    }

    /// The elements from `start` to the end of the last row.
    #[cfg(feature = "candle-cuda")]
    pub(crate) fn extent(&self) -> usize {
        match self.rows {
            0 => 0,
            rows => (rows - 1) * self.row_stride + self.width,
        }
    }

    #[cfg(feature = "candle-cuda")]
    pub(crate) fn is_packed(&self) -> bool {
        self.row_stride == self.width
    }
}

/// The fewest elements the processor's [`silu_mul`] takes a parallel chunk:
/// a row at least this wide is a chunk of its own.
pub(crate) const SILU_MUL_CHUNK: usize = 1024;

/// May the processor's [`silu_mul`] read `gate` and `up` in place as rows at a
/// stride? Where both are [`RowView`]s of one shape whose rows are at least
/// [`SILU_MUL_CHUNK`] wide: each row is then the chunk the contiguous path
/// takes, so the bits are the same as copying them out first.
pub(crate) fn processor_rows_in_place(gate: &Layout, up: &Layout) -> bool {
    match (RowView::of(gate), RowView::of(up)) {
        (Some(g), Some(u)) => {
            g.rows == u.rows
                && g.width == u.width
                && g.width >= SILU_MUL_CHUNK
                && gate.dims() == up.dims()
        }
        _ => false,
    }
}

/// `out = act(gate) · up` on the processor, `act` applied by `each` to one
/// chunk at a time, in parallel: a contiguous pair in chunks of a row (or
/// [`SILU_MUL_CHUNK`] elements, where rows are narrower), or gate's and up's
/// shares of one product read in place as rows at a stride
/// (`QMatMul::forward_shared_rows`), a row a chunk — the same chunks at those
/// widths, so the same bits. llama.cpp's `ggml_compute_forward_geglu_f32`
/// splits rows over every thread and reads the halves by their row stride.
///
/// `elementwise`: `each` treats every element alone (no vector body with a
/// scalar tail), so ANY chunking gives the same bits — a contiguous pair is
/// then cut at [`SILU_MUL_CHUNK`] whatever its row, and a decode step's one
/// row runs on every thread too.
fn gated_on_the_processor(
    name: &str,
    s1: &CpuStorage,
    l1: &Layout,
    s2: &CpuStorage,
    l2: &Layout,
    each: fn(&[f32], &[f32], &mut [f32]),
    elementwise: bool,
) -> Result<(CpuStorage, Shape)> {
    let (CpuStorage::F32(g), CpuStorage::F32(u)) = (s1, s2) else {
        candle_core::bail!("{name}: f32 only");
    };
    let (Some((go, ge)), Some((uo, ue))) = (l1.contiguous_offsets(), l2.contiguous_offsets())
    else {
        let (Some(gv), Some(uv)) = (RowView::of(l1), RowView::of(l2)) else {
            candle_core::bail!("{name}: inputs must be contiguous or rows at a stride");
        };
        if !processor_rows_in_place(l1, l2) || gv.rows != uv.rows {
            candle_core::bail!("{name}: rows {gv:?} and {uv:?} do not match");
        }
        let (g, u) = (g.as_slice(), u.as_slice());
        // Rows only move forward, so the last one inside means all are.
        if let Some(last) = gv.rows.checked_sub(1) {
            for (v, data) in [(&gv, g), (&uv, u)] {
                if v.start + last * v.row_stride + v.width > data.len() {
                    candle_core::bail!("{name}: {v:?} reaches past {} elements", data.len());
                }
            }
        }
        let mut out = vec![0f32; gv.rows * gv.width];
        out.par_chunks_mut(gv.width).enumerate().for_each(|(r, o)| {
            let at_g = gv.start + r * gv.row_stride;
            let at_u = uv.start + r * uv.row_stride;
            each(&g[at_g..at_g + gv.width], &u[at_u..at_u + uv.width], o)
        });
        return Ok((CpuStorage::F32(out), Shape::from_dims(l1.shape().dims())));
    };
    let g = &g[go..ge];
    let u = &u[uo..ue];
    if g.len() != u.len() {
        candle_core::bail!("{name}: shape mismatch {} vs {}", g.len(), u.len());
    }
    let mut out = vec![0f32; g.len()];
    // Row-sized chunks keep the parallel split coarse enough to matter
    // and aligned to rows for the usual [tokens, ffn] shape.
    let chunk = if elementwise {
        SILU_MUL_CHUNK
    } else {
        l1.dims()
            .last()
            .copied()
            .unwrap_or(g.len())
            .max(SILU_MUL_CHUNK)
    };
    out.par_chunks_mut(chunk)
        .zip(g.par_chunks(chunk))
        .zip(u.par_chunks(chunk))
        .for_each(|((o, g), u)| each(g, u, o));
    Ok((CpuStorage::F32(out), Shape::from_dims(l1.shape().dims())))
}

/// `gelu(gate) · up` on the processor ([`gelu_mul_into`]) in one parallel
/// pass over rows that may be read in place, where candle's composition
/// walked the product on ONE thread twice with a temporary between — 1,860 ms
/// of a 512-token prompt's 5,840 on Gemma-2-2B, as long as its gate|up product
/// (2026-12-10). Every processor GELU product comes here (another layout is
/// made contiguous first), so the processor has one GELU. A card keeps
/// candle's composition. A/B `SWARMLLM_GELU_MUL=composed` (candle's tanh form
/// on one thread).
pub fn gelu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    static COMPOSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let composed =
        *COMPOSED.get_or_init(|| std::env::var("SWARMLLM_GELU_MUL").as_deref() == Ok("composed"));
    let fusable = !composed
        && matches!(gate.device(), Device::Cpu)
        && gate.dtype() == DType::F32
        && up.dtype() == DType::F32
        && gate.dims() == up.dims()
        && ((gate.is_contiguous() && up.is_contiguous())
            || processor_rows_in_place(gate.layout(), up.layout()));
    if fusable {
        return gate.apply_op2_no_bwd(up, &GeluMul);
    }
    if !composed
        && matches!(gate.device(), Device::Cpu)
        && gate.dtype() == DType::F32
        && up.dtype() == DType::F32
        && gate.dims() == up.dims()
    {
        return gate
            .contiguous()?
            .apply_op2_no_bwd(&up.contiguous()?, &GeluMul);
    }
    gate.gelu()? * up
}

#[derive(Debug, Clone)]
struct GeluMul;

/// A final logit soft cap, `tanh(logits / cap) · cap` (Gemma 2 and 4; llama.cpp
/// `gemma2.cpp`'s `ggml_scale` → `ggml_tanh` → `ggml_scale`): the bits candle's
/// `affine(1 / cap, 0) → tanh → affine(cap, 0)` gives — each affine is
/// `v · mul + 0` in f32, the `+ 0` kept because it turns −0 into +0 — on the
/// processor in chunks on every thread. Candle's three passes, and llama.cpp's,
/// run a row on ONE thread: a decode step's 256,000 logits through libm's
/// `tanhf`, ~4 ms of Gemma-2-2B's 56 ms token (2026-12-10). A card keeps the
/// composition. A/B `SWARMLLM_SOFTCAP=composed`.
pub fn softcap(logits: &Tensor, cap: f32) -> Result<Tensor> {
    static COMPOSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let composed =
        *COMPOSED.get_or_init(|| std::env::var("SWARMLLM_SOFTCAP").as_deref() == Ok("composed"));
    let (down, up) = (1.0 / cap as f64, cap as f64);
    if composed
        || !matches!(logits.device(), Device::Cpu)
        || logits.dtype() != DType::F32
        || !logits.is_contiguous()
    {
        return logits.affine(down, 0.0)?.tanh()?.affine(up, 0.0);
    }
    let (storage, layout) = logits.storage_and_layout();
    let candle_core::Storage::Cpu(CpuStorage::F32(data)) = &*storage else {
        candle_core::bail!("softcap: f32 on the processor only");
    };
    let n = logits.elem_count();
    let src = &data[layout.start_offset()..layout.start_offset() + n];
    let (down, up) = (down as f32, up as f32);
    let mut out = vec![0f32; n];
    out.par_chunks_mut(SOFTCAP_CHUNK)
        .zip(src.par_chunks(SOFTCAP_CHUNK))
        .for_each(|(o, s)| {
            for (o, &v) in o.iter_mut().zip(s) {
                *o = (v * down + 0.0).tanh() * up + 0.0;
            }
        });
    drop(storage);
    Tensor::from_vec(out, logits.shape(), &Device::Cpu)
}

/// [`softcap`]'s chunk: a 256,000-logit row in ~60 tasks.
const SOFTCAP_CHUNK: usize = 4096;

impl CustomOp2 for GeluMul {
    fn name(&self) -> &'static str {
        "gelu-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        gated_on_the_processor("gelu-mul", s1, l1, s2, l2, gelu_mul_into, true)
    }
}

#[derive(Debug, Clone)]
struct SiluMul;

/// [`SiluMul`] on a card whose rows are also written as Q8_1
/// (`silu_mul_rows_q8_f32`), left in `q8` for [`silu_mul`].
#[cfg(feature = "candle-cuda")]
#[derive(Default)]
struct SiluMulQ8 {
    q8: std::sync::Mutex<Option<candle_core::quantized::cuda::Q8Rows>>,
}

#[cfg(feature = "candle-cuda")]
impl CustomOp2 for SiluMulQ8 {
    fn name(&self) -> &'static str {
        "silu-mul-q8"
    }

    /// Never reached: [`silu_mul`] asks for it on a card only.
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("silu-mul-q8 is CUDA-only")
    }

    /// `silu_mul_rows_f32`'s launch over the padded width, every value its
    /// expression, every row also written as Q8_1.
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::quantized::cuda::Q8Rows;

        let dev = s1.device.clone();
        let (Some(gv), Some(uv)) = (RowView::of(l1), RowView::of(l2)) else {
            candle_core::bail!("silu-mul-q8: inputs must be rows");
        };
        if (gv.rows, gv.width) != (uv.rows, uv.width) {
            candle_core::bail!("silu-mul-q8: shape mismatch {gv:?} vs {uv:?}");
        }
        let g = s1
            .as_cuda_slice::<f32>()?
            .slice(gv.start..gv.start + gv.extent());
        let u = s2
            .as_cuda_slice::<f32>()?
            .slice(uv.start..uv.start + uv.extent());
        let (rows, width, gs, us) = (gv.rows, gv.width, gv.row_stride, uv.row_stride);
        let padded = Q8Rows::padded_cols(width);
        let mut out = dev.alloc_fully_overwritten::<f32>(rows * width)?;
        let mut q8 = dev.alloc_fully_overwritten::<u8>(Q8Rows::bytes_for(width, rows))?;
        let func = dev.get_or_load_custom_func(
            "silu_mul_rows_q8_f32",
            "swarmllm_fused_decode",
            FUSED_DECODE_PTX,
        )?;
        let mut builder = func.builder();
        builder.arg(&rows);
        builder.arg(&width);
        builder.arg(&padded);
        builder.arg(&g);
        builder.arg(&gs);
        builder.arg(&u);
        builder.arg(&us);
        builder.arg(&mut out);
        builder.arg(&mut q8);
        // SAFETY: ffi. Each input slice is its view's `extent`; the kernel
        // writes `rows * width` of `out` and every byte of `q8`
        // (`Q8Rows::bytes_for(width, rows)`: `rows` rows of `padded / 32` blocks).
        unsafe { builder.launch(rows_grid(rows, padded)) }.w()?;
        let made = Q8Rows::new(q8, width, rows)?;
        if let Ok(mut slot) = self.q8.lock() {
            *slot = Some(made);
        }
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from_dims(l1.shape().dims()),
        ))
    }
}

impl CustomOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "silu-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        gated_on_the_processor("silu-mul", s1, l1, s2, l2, silu_mul_into, false)
    }

    /// One `silu_mul_f32` launch in place of candle's `usilu_f32` + `bmul_f32`.
    ///
    /// Removes a launch, an allocation and a free per layer. The output comes
    /// from `alloc_fully_overwritten` because the kernel's grid-stride loop
    /// assigns every element it owns — the precondition that accessor
    /// documents.
    ///
    /// ⚠ **Bit-identical to the composed path**, not merely close: the kernel
    /// evaluates candle's own `silu_fwd` expression and then candle's `bmul`,
    /// in that order. `cuda_silu_mul_is_bit_identical_to_the_composed_path`
    /// pins it, so an A/B of this switch moves the submission count and
    /// nothing else.
    #[cfg(feature = "candle-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;

        let dev = s1.device.clone();
        let g = s1.as_cuda_slice::<f32>()?;
        let u = s2.as_cuda_slice::<f32>()?;
        let (Some(gv), Some(uv)) = (RowView::of(l1), RowView::of(l2)) else {
            candle_core::bail!("silu-mul: inputs must be rows");
        };
        if (gv.rows, gv.width) != (uv.rows, uv.width) {
            candle_core::bail!("silu-mul: shape mismatch {gv:?} vs {uv:?}");
        }
        let numel = gv.rows * gv.width;
        let g = g.slice(gv.start..gv.start + gv.extent());
        let u = u.slice(uv.start..uv.start + uv.extent());

        let out = dev.alloc_fully_overwritten::<f32>(numel)?;
        let cfg = LaunchConfig::for_num_elems(numel as u32);
        if gv.is_packed() && uv.is_packed() {
            let func = dev.get_or_load_custom_func(
                "silu_mul_f32",
                "swarmllm_fused_decode",
                FUSED_DECODE_PTX,
            )?;
            let mut builder = func.builder();
            builder.arg(&numel);
            builder.arg(&g);
            builder.arg(&u);
            builder.arg(&out);
            // SAFETY: ffi. Shapes and layouts are checked above; the kernel
            // reads `numel` elements of each input and writes `numel` of the
            // output, all three at least that long.
            unsafe { builder.launch(cfg) }.w()?;
        } else {
            let divided = silu_rows_divided();
            let func = dev.get_or_load_custom_func(
                if divided {
                    "silu_mul_rows_divided_f32"
                } else {
                    "silu_mul_rows_f32"
                },
                "swarmllm_fused_decode",
                FUSED_DECODE_PTX,
            )?;
            let (rows, width, gs, us) = (gv.rows, gv.width, gv.row_stride, uv.row_stride);
            let mut builder = func.builder();
            builder.arg(&rows);
            builder.arg(&width);
            builder.arg(&g);
            builder.arg(&gs);
            builder.arg(&u);
            builder.arg(&us);
            builder.arg(&out);
            let shape = if divided { cfg } else { rows_grid(rows, width) };
            // SAFETY: ffi. Each input slice is its view's `extent`, which is
            // exactly where row `rows - 1`, element `width - 1` lands at its
            // stride; the kernel writes `rows * width` of the output.
            unsafe { builder.launch(shape) }.w()?;
        }

        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from_dims(l1.shape().dims()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectorised_exp_tracks_libm() {
        // Dense sweep of the range the consumers use: softmax inputs are
        // shifted to ≤ 0, SiLU sees ±|gate| (a few tens at most), and both
        // ends are checked up to where libm itself leaves normal numbers.
        let mut xs: Vec<f32> = (-80_000..=80_000).map(|i| i as f32 / 1000.0).collect();
        let want: Vec<f32> = xs.iter().map(|x| x.exp()).collect();
        exp_inplace(&mut xs);
        let mut worst = 0f32;
        for (got, want) in xs.iter().zip(&want) {
            let rel = (got - want).abs() / want;
            if rel > worst {
                worst = rel;
            }
        }
        assert!(worst < 3e-7, "max relative error vs libm: {worst}");
        // Underflow and the masked value behave as softmax needs them to.
        let mut tail = vec![-200.0f32, f32::NEG_INFINITY, 0.0, -0.0];
        exp_inplace(&mut tail);
        assert_eq!(tail[0], 0.0);
        assert_eq!(tail[1], 0.0);
        assert_eq!(tail[2], 1.0);
        assert_eq!(tail[3], 1.0);
    }

    #[test]
    fn the_512_bit_float_kernels_are_the_256_bit_ones_bit_for_bit() {
        #[cfg(target_feature = "avx2")]
        if super::wide_registers() {
            let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            // Every length past a whole sixteen, over what softmax and SiLU hand it, the ends included.
            for n in 0..=67usize {
                let mut g: Vec<f32> = (0..n)
                    .map(|i| (i as f32 - 33.0) * 3.1 + 0.017 * n as f32)
                    .collect();
                if n > 20 {
                    (g[3], g[17], g[n - 1]) = (f32::NEG_INFINITY, 95.0, -0.0);
                }
                let u: Vec<f32> = (0..n).map(|i| 0.7 - i as f32 * 0.31).collect();
                let (mut a, mut b) = (g.clone(), g.clone());
                // SAFETY: the processor has AVX-512F, and the build AVX2 + FMA.
                unsafe {
                    super::avx512::exp_inplace(&mut a);
                    super::exp_inplace_avx2(&mut b);
                    assert_eq!(bits(&a), bits(&b), "exp of {n}");
                    super::avx512::silu_mul(&g, &u, &mut a);
                    super::silu_mul_avx2(&g, &u, &mut b);
                    assert_eq!(bits(&a), bits(&b), "silu of {n}");
                    super::avx512::gelu_mul(&g, &u, &mut a);
                    super::avx2::gelu_mul_avx2(&g, &u, &mut b);
                    assert_eq!(bits(&a), bits(&b), "gelu of {n}");
                }
            }
        }
    }

    #[test]
    fn fused_silu_gate_matches_candle() {
        let dev = Device::Cpu;
        for (rows, cols) in [(1usize, 8usize), (3, 1000), (7, 8192), (1, 13)] {
            let gate = Tensor::randn(0f32, 3.0, (rows, cols), &dev).unwrap();
            let up = Tensor::randn(0f32, 1.0, (rows, cols), &dev).unwrap();
            let want = (candle_nn::ops::silu(&gate).unwrap() * &up)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got = silu_mul(&gate, &up)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-6))
                .fold(0f32, f32::max);
            assert!(worst < 2e-6, "{rows}x{cols}: worst rel diff {worst}");
        }
    }

    /// The processor reads gate's and up's shares of one product in place
    /// (`QMatMul::forward_shared_rows`) and gives the bits it gives them
    /// copied out — a row a chunk either way at these widths — and a share
    /// narrower than a chunk is not read in place.
    #[test]
    fn the_processor_reads_a_products_shares_in_place_with_the_same_bits() {
        let dev = Device::Cpu;
        for (rows, width) in [(1usize, 1024usize), (5, 1024), (7, 4864), (3, 8960)] {
            let full = Tensor::randn(0f32, 3.0, (rows, 2 * width), &dev).unwrap();
            let up = full.narrow(1, 0, width).unwrap();
            let gate = full.narrow(1, width, width).unwrap();
            if rows > 1 {
                assert!(
                    !gate.is_contiguous() && !up.is_contiguous(),
                    "{rows}x{width}: not views"
                );
            }
            assert!(
                processor_rows_in_place(gate.layout(), up.layout()),
                "{rows}x{width}"
            );
            let bits = |t: Tensor| -> Vec<u32> {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            let copied =
                bits(silu_mul(&gate.contiguous().unwrap(), &up.contiguous().unwrap()).unwrap());
            assert_eq!(
                bits(silu_mul(&gate, &up).unwrap()),
                copied,
                "{rows}x{width}"
            );
        }
        let full = Tensor::randn(0f32, 3.0, (4usize, 2 * 1000), &dev).unwrap();
        let (up, gate) = (
            full.narrow(1, 0, 1000).unwrap(),
            full.narrow(1, 1000, 1000).unwrap(),
        );
        assert!(!processor_rows_in_place(gate.layout(), up.layout()));
    }

    /// The vector `tanh` against f64's across its whole range, its two halves'
    /// meeting point and its limits, wherever a slice is cut; and Inkling's
    /// activation on it against its definition, on slices and as candle's ops.
    #[test]
    fn tanh_tracks_the_exact_function() {
        let mut xs: Vec<f32> = (0..40_001).map(|i| -20.0 + i as f32 * 0.001).collect();
        xs.extend([
            0.0,
            1e-20,
            -1e-7,
            0.625,
            -0.625,
            0.624_999_9,
            60.0,
            -1e6,
            1e30,
        ]);
        for cut in [xs.len(), 64, 7] {
            let mut out = xs.clone();
            out.chunks_mut(cut).for_each(tanh_inplace);
            for (&x, &got) in xs.iter().zip(&out) {
                let want = f64::from(x).tanh();
                assert!(
                    (f64::from(got) - want).abs() <= 2e-7 * want.abs().max(1e-3),
                    "tanh({x}) = {got} against {want}, cut every {cut}"
                );
            }
        }
        let up: Vec<f32> = xs
            .iter()
            .rev()
            .map(|x| x.clamp(-90.0, 90.0) * 3.0)
            .collect();
        let exact = |g: f32, u: f32| {
            let (g, u) = (f64::from(g), f64::from(u));
            4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * 25.0 * (u / 25.0).tanh()
        };
        let shape = (xs.len(),);
        let (g, u) = (
            Tensor::from_slice(&xs, shape, &Device::Cpu).unwrap(),
            Tensor::from_slice(&up, shape, &Device::Cpu).unwrap(),
        );
        let got = situ_mul(&g, &u).unwrap().to_vec1::<f32>().unwrap();
        for ((&g, &u), &got) in xs.iter().zip(&up).zip(&got) {
            let want = exact(g, u);
            assert!(
                (f64::from(got) - want).abs() <= 1e-6 * want.abs() + 1e-6,
                "situ({g}, {u}) = {got} against {want}"
            );
        }
    }

    /// The processor's GELU product tracks the exact tanh form (f64) to ~2e-6
    /// of its size across the range a feed-forward sees and far past it, gives
    /// one element the same bits wherever its slice is cut, and is the same
    /// read in place as contiguous.
    #[test]
    fn gelu_tracks_the_exact_tanh_form() {
        let exact = |v: f32| -> f64 {
            let v = v as f64;
            let u = (2.0 / std::f64::consts::PI).sqrt() * v * (1.0 + 0.044715 * v * v);
            // 0.5·v·(1 + tanh u), in the form that does not cancel even in f64.
            v / (1.0 + (-2.0 * u).exp())
        };
        let mut gate: Vec<f32> = (0..20_001).map(|i| -60.0 + i as f32 * 0.006).collect();
        gate.extend([0.0, -0.0, 1e-30, -1e-30, 1e6, -1e6, 87.0, -87.0]);
        let up: Vec<f32> = (0..gate.len())
            .map(|i| 1.0 + (i % 7) as f32 * 0.25)
            .collect();
        let mut out = vec![0f32; gate.len()];
        gelu_mul_into(&gate, &up, &mut out);
        for ((&v, &u), &o) in gate.iter().zip(&up).zip(&out) {
            let want = exact(v) * u as f64;
            let err = (o as f64 - want).abs();
            assert!(
                // Past v ≈ −5 the value is under 1e-9 and its relative error
                // is the f32 rounding of the exponent's argument, any form's.
                err <= 2.5e-6 * want.abs() + 1e-9,
                "gelu({v}) · {u}: {o} against {want} (error {err:e})"
            );
        }
        // Cut anywhere, the same bits.
        for cut in [1usize, 3, 7, 8, 9, 13, 1000] {
            let mut pieces = vec![0f32; gate.len()];
            for ((g, u), o) in gate
                .chunks(cut)
                .zip(up.chunks(cut))
                .zip(pieces.chunks_mut(cut))
            {
                gelu_mul_into(g, u, o);
            }
            assert!(
                pieces
                    .iter()
                    .zip(&out)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "cut every {cut}"
            );
        }
        // In place against contiguous, and a layout it cannot read in place.
        let dev = Device::Cpu;
        let bits = |t: Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        for (rows, width) in [(1usize, 8usize), (3, 1000), (5, 1024), (7, 9216), (1, 9216)] {
            let g = (Tensor::randn(0f32, 3.0, (rows, width), &dev).unwrap() * 2.0).unwrap();
            let u = Tensor::randn(0f32, 1.0, (rows, width), &dev).unwrap();
            let want = bits(gelu_mul(&g, &u).unwrap());
            let full = Tensor::cat(&[&g, &u], 1).unwrap();
            let (gv, uv) = (
                full.narrow(1, 0, width).unwrap(),
                full.narrow(1, width, width).unwrap(),
            );
            assert_eq!(
                bits(gelu_mul(&gv, &uv).unwrap()),
                want,
                "{rows}x{width} as views"
            );
            if width >= SILU_MUL_CHUNK {
                assert!(processor_rows_in_place(gv.layout(), uv.layout()));
            }
        }
    }

    /// The processor's soft cap gives candle's `affine → tanh → affine` bits —
    /// a signed zero, a cap's saturation and every chunk boundary included.
    #[test]
    fn the_processors_softcap_is_candles_composition_bit_for_bit() {
        let dev = Device::Cpu;
        for (rows, width) in [(1usize, 1usize), (1, 4095), (1, 256_000), (3, 5000)] {
            let mut v = (Tensor::randn(0f32, 40.0, (rows, width), &dev).unwrap())
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            v[0] = -0.0;
            if v.len() > 2 {
                v[1] = 0.0;
                v[2] = 1e9;
            }
            let logits = Tensor::from_vec(v, (rows, width), &dev).unwrap();
            for cap in [30.0f32, 50.0] {
                let want = logits
                    .affine(1.0 / cap as f64, 0.0)
                    .unwrap()
                    .tanh()
                    .unwrap()
                    .affine(cap as f64, 0.0)
                    .unwrap();
                let got = softcap(&logits, cap).unwrap();
                let bits = |t: &Tensor| -> Vec<u32> {
                    t.flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                };
                assert_eq!(got.dims(), want.dims());
                assert_eq!(bits(&got), bits(&want), "{rows}x{width}, cap {cap}");
            }
        }
    }

    /// gpt-oss's activation is llama.cpp's `ggml_compute_forward_swiglu_oai_f32`
    /// bit for bit — over inputs either side of both clamps, the clamps
    /// themselves, the sigmoid's saturation and a NaN gate — and so is the
    /// candle composition a card runs. The figure is llama.cpp's own op's
    /// (`examples/swiglu_oai_reference.c`); the C expression transcribed below
    /// says which element parts, should one.
    #[test]
    fn swiglu_oai_is_llama_cpps_expression() {
        // ops.cpp, verbatim: x = std::min(g, limit); y = std::clamp(u, -limit,
        // limit); out_glu = x / (1.f + expf(alpha * (-x))); out_glu * (y + 1.f).
        fn llama_cpp(g: f32, u: f32) -> f32 {
            let (alpha, limit) = (1.702f32, 7.0f32);
            let x = if limit < g { limit } else { g };
            let y = u.clamp(-limit, limit); // std::clamp
            let out_glu = x / (1.0 + (alpha * (-x)).exp());
            out_glu * (y + 1.0)
        }
        let mut gate: Vec<f32> = vec![
            -90.0, -7.5, -7.0, -1.0, -0.0, 0.0, 0.3, 6.99, 7.0, 7.01, 50.0,
        ];
        let mut up: Vec<f32> = vec![
            -50.0, -7.01, -7.0, -1.0, 0.0, -0.0, 0.7, 6.99, 7.0, 7.01, 90.0,
        ];
        // And a spread wide enough that most values sit past a clamp.
        let mut s = 0x9e37_79b9u32;
        for _ in 0..4093 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            gate.push((s % 40_001) as f32 / 2_000.0 - 10.0);
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            up.push((s % 40_001) as f32 / 2_000.0 - 10.0);
        }
        let want: Vec<u32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| llama_cpp(g, u).to_bits())
            .collect();
        assert!(gate.iter().any(|&g| g > SWIGLU_OAI_LIMIT));
        assert!(up.iter().any(|&u| u < -SWIGLU_OAI_LIMIT));

        // llama.cpp's own op on these inputs (`examples/swiglu_oai_reference.c`,
        // 2026-11-02, master 4b1a27f): the FNV-1a hash of its output's bytes.
        // The figure is glibc's `expf`: Apple's libm rounds a few of these
        // exponentials differently (CI's macos-15 job, 2026-11-02), as
        // llama.cpp built there would. Elsewhere the transcription stands, on
        // that platform's own `expf`, and the kernels below are held to it.
        let fnv = want
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
        if cfg!(all(target_os = "linux", target_env = "gnu")) {
            assert_eq!(fnv, 0xa594_237e_1c52_159c, "llama.cpp's output");
        }

        let mut out = vec![0f32; gate.len()];
        swiglu_oai_mul_into(&gate, &up, &mut out);
        let got: Vec<u32> = out.iter().map(|o| o.to_bits()).collect();
        assert_eq!(got, want, "the slice kernel");

        let n = gate.len();
        let (g, u) = (
            Tensor::from_vec(gate.clone(), (n / 8, 8), &Device::Cpu).unwrap(),
            Tensor::from_vec(up.clone(), (n / 8, 8), &Device::Cpu).unwrap(),
        );
        for (name, t) in [
            ("the processor op", swiglu_oai_mul(&g, &u).unwrap()),
            ("the composition", swiglu_oai_composed(&g, &u).unwrap()),
        ] {
            let got: Vec<u32> = t
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|o| o.to_bits())
                .collect();
            assert_eq!(got, want, "{name}");
        }

        // A NaN gate stays NaN (`std::min(NaN, limit)` is the NaN).
        let mut nan = [0f32];
        swiglu_oai_mul_into(&[f32::NAN], &[1.0], &mut nan);
        assert!(nan[0].is_nan());
    }

    /// The CUDA fusion must agree with the two kernels it replaces EXACTLY,
    /// not to a tolerance.
    ///
    /// That is the whole point of the bar: the fused kernel exists to cut a
    /// launch, an allocation and a free per layer, so an A/B between it and
    /// the composed path has to isolate the submission count. Any arithmetic
    /// difference at all would mean replies change with the switch, and then
    /// "did this help" and "is this still correct" stop being separable
    /// questions. `kernels/fused_decode.cu` evaluates candle's own `silu_fwd`
    /// and `bmul` expressions in that order to make it reachable.
    ///
    /// ⚠ Gated, so no default build compiles it — run
    /// `cargo test --features candle-cuda --all-targets` after touching
    /// either side (`arch-inference.md` § "Cross-feature compile checks").
    /// The card's one-launch `swiglu_oai_mul_f32` against the processor's
    /// llama.cpp expression: a card's `expf` is not libm's, so within a few
    /// units in the last place, never by bits — and the gate past the limit,
    /// `up` past both ends, are exercised (σ 6 reaches ±7 often).
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_swiglu_oai_matches_the_processors_expression() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED cuda_swiglu_oai: no CUDA device ({e})");
                return;
            }
        };
        for (rows, cols) in [(1usize, 2880usize), (8, 2880), (3, 1001)] {
            let gate = Tensor::randn(0f32, 6.0, (rows, cols), &Device::Cpu).unwrap();
            let up = Tensor::randn(0f32, 6.0, (rows, cols), &Device::Cpu).unwrap();
            let want = swiglu_oai_mul(&gate, &up)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got = swiglu_oai_mul(&gate.to_device(&dev).unwrap(), &up.to_device(&dev).unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                    "{rows}x{cols}: element {i}: card {g} vs processor {w}"
                );
            }
        }
    }

    /// The card's one-pass `bhsd_to_bshd_f16` against candle's `transpose(1, 2).contiguous()` and
    /// `to_dtype(F16)`, bit for bit: a 7B's prompt chunk and decode row, two batches, head widths of
    /// 64, 80, 128 and 256, and more positions than a grid has (65,535). The op is called directly,
    /// so a pass means the kernel ran. ⚠ Needs a card: run with `--nocapture`, no SKIPPED line.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_bshd_half_is_bit_identical_to_the_composed_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED bshd-half bit-identity: no CUDA device ({e})");
                return;
            }
        };
        for (b, heads, seq, head_dim) in [
            (1usize, 28usize, 512usize, 128usize),
            (1, 28, 1, 128),
            (2, 4, 37, 64),
            (1, 3, 5, 80),
            (1, 2, 9, 256),
            (1, 1, 70_000, 64),
        ] {
            // Ordinary values, values past f16's largest (65,504) and values below its smallest
            // normal one (6.1e-5), where rounding differs most.
            for spread in [1.0f32, 2.0e4, 1.0e-6] {
                let t = Tensor::randn(0f32, spread, (b, heads, seq, head_dim), &dev).unwrap();
                let got = t.apply_op1_no_bwd(&BshdHalf).unwrap();
                let want = t
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap();
                assert_eq!(got.dims(), want.dims());
                assert_eq!(got.dtype(), DType::F16);
                let bits = |x: &Tensor| -> Vec<u16> {
                    x.flatten_all()
                        .unwrap()
                        .to_vec1::<half::f16>()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                };
                let (g, w) = (bits(&got), bits(&want));
                let differ = g.iter().zip(&w).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differ, 0,
                    "{b}x{heads}x{seq}x{head_dim}: {differ} values differ"
                );
            }
        }
        // The helper takes the kernel for a contiguous card tensor and composes for a view.
        let t = Tensor::randn(0f32, 1.0, (1, 4, 6, 64), &dev).unwrap();
        let view = t.transpose(2, 3).unwrap();
        assert!(!view.is_contiguous());
        let composed = bshd_half(&view).unwrap();
        assert_eq!(composed.dims(), &[1, 64, 4, 6]);
    }

    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_silu_mul_is_bit_identical_to_the_composed_path() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                // No card on this machine: the compile is the check here.
                //
                // ⚠ **Say so out loud.** A test that skips silently passes
                // identically whether it ran or not — the vacuous-test trap of
                // `.claude/rules/diagnosis.md` § 5, and the same shape gotcha
                // #259 fixed by asserting the condition it depended on really
                // held. This skip fires on a missing `LD_LIBRARY_PATH` just as
                // readily as on a missing GPU, so it is reachable on the one
                // box that CAN check this. Run with `--nocapture` and look for
                // this line before believing a pass.
                eprintln!("SKIPPED cuda_silu_mul bit-identity: no CUDA device ({e})");
                return;
            }
        };
        // Shapes a real FFN produces: one decode row against several
        // intermediate widths, plus a prefill-sized block and a width that is
        // not a multiple of the block size.
        // `apart`: the gate and up are shares of ONE product (joined at load),
        // views of rows read in place by `silu_mul_rows_f32`.
        for (rows, cols, apart) in [
            (1usize, 5632usize, false),
            (1, 8960, false),
            (128, 5632, false),
            (3, 1001, false),
            (1, 8960, true),
            (5, 1001, true),
            (128, 5632, true),
            // More rows than a grid has (65,535): the kernel strides past them.
            (70_000, 3, true),
        ] {
            let (gate, up) = if apart {
                let both = Tensor::randn(0f32, 3.0, (1, rows, 2 * cols + 7), &dev).unwrap();
                let up = both.narrow(2, 0, cols).unwrap();
                let gate = both.narrow(2, cols + 7, cols).unwrap();
                assert_eq!(gate.is_contiguous(), rows == 1);
                (gate, up)
            } else {
                (
                    Tensor::randn(0f32, 3.0, (rows, cols), &dev).unwrap(),
                    Tensor::randn(0f32, 1.0, (rows, cols), &dev).unwrap(),
                )
            };

            let want = (candle_nn::ops::silu(&gate).unwrap() * &up)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got = gate
                .apply_op2_no_bwd(&up, &SiluMul)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            assert_eq!(got.len(), want.len(), "{rows}x{cols}: length");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{rows}x{cols}: element {i} differs: fused {g} vs composed {w}"
                );
            }
        }
    }

    /// SiLU·up on a card for a decode's rows also writes them as Q8_1 for the
    /// down projection: the values are the composed path's bit for bit, the
    /// rows `quantize_q8_1`'s byte for byte (a width that pads, 8960; shares
    /// of one product read in place), and a product of the output takes them.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn cuda_silu_mul_writes_quantize_q8_1s_rows() {
        use candle_core::quantized::cuda::Q8Rows;
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED silu q8 rows: no CUDA device ({e})");
                return;
            }
        };
        let Device::Cuda(card) = &dev else {
            unreachable!("new_cuda made a card device")
        };
        let held = || crate::inference::residual_norm::q8_rows::taken_for_a_test();
        for (rows, cols, apart) in [
            (1usize, 18944usize, false),
            (1, 8960, true),
            (3, 4864, true),
            (8, 1024, false),
        ] {
            let (gate, up) = if apart {
                let both = Tensor::randn(0f32, 3.0, (1, rows, 2 * cols), &dev).unwrap();
                (
                    both.narrow(2, 0, cols).unwrap(),
                    both.narrow(2, cols, cols).unwrap(),
                )
            } else {
                (
                    Tensor::randn(0f32, 3.0, (1, rows, cols), &dev).unwrap(),
                    Tensor::randn(0f32, 1.0, (1, rows, cols), &dev).unwrap(),
                )
            };
            crate::inference::residual_norm::q8_rows::forget();
            let out = silu_mul(&gate, &up).unwrap();
            let want = (candle_nn::ops::silu(&gate).unwrap() * &up).unwrap();
            let bits = |t: &Tensor| -> Vec<u32> {
                t.flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(
                bits(&out),
                bits(&want),
                "{rows}x{cols}: values differ from the composed path"
            );
            let (made, q8) = held().unwrap_or_else(|| panic!("{rows}x{cols}: no rows held"));
            assert!(
                made.same_storage(&out),
                "{rows}x{cols}: held for another tensor"
            );
            let got = q8.to_host(card).unwrap();
            let want = Q8Rows::quantize(&out).unwrap().to_host(card).unwrap();
            assert_eq!(got.len(), want.len());
            if let Some(i) = got.iter().zip(&want).position(|(g, w)| g != w) {
                panic!(
                    "{rows}x{cols}: byte {i} differs: silu {} vs quantize_q8_1 {}",
                    got[i], want[i]
                );
            }
            let w = Tensor::randn(0f32, 0.05, (64, cols), &dev).unwrap();
            let down = crate::inference::layers::QMatMul::from_qtensor(
                candle_core::quantized::QTensor::quantize(
                    &w,
                    candle_core::quantized::GgmlDType::Q4_0,
                )
                .unwrap(),
            )
            .unwrap();
            let out = silu_mul(&gate, &up).unwrap();
            let read = down.forward(&out).unwrap();
            assert!(
                held().is_none(),
                "{rows}x{cols}: the product left the rows held"
            );
            let own = down.forward(&out.copy().unwrap()).unwrap();
            assert_eq!(
                bits(&read),
                bits(&own),
                "{rows}x{cols}: the held rows changed the product"
            );
            // A forward whose weights turn their input first writes none, to the same values.
            let unread = crate::inference::residual_norm::q8_rows::unread_while(true);
            assert_eq!(bits(&silu_mul(&gate, &up).unwrap()), bits(&out));
            assert!(held().is_none(), "{rows}x{cols}: rows nobody reads");
            drop(unread);
            silu_mul(&gate, &up).unwrap();
            assert!(
                held().is_some(),
                "{rows}x{cols}: the next forward's are read"
            );
        }
        crate::inference::residual_norm::q8_rows::forget();
    }

    /// What a card kernel may read in place: a contiguous tensor, or one
    /// narrowed in its last dimension out of a contiguous one — and no other
    /// layout (a transpose, a narrowed middle dimension, overlapping rows).
    #[test]
    fn a_row_view_is_a_contiguous_tensor_or_its_last_dimension_narrowed() {
        let t = Tensor::zeros((2usize, 3, 10), DType::F32, &Device::Cpu).unwrap();
        let view = |t: &Tensor| RowView::of(t.layout());
        let rows = |start, rows, width, row_stride| {
            Some(RowView {
                start,
                rows,
                width,
                row_stride,
            })
        };
        assert_eq!(view(&t), rows(0, 6, 10, 10));
        assert_eq!(view(&t.narrow(2, 3, 4).unwrap()), rows(3, 6, 4, 10));
        // One position of one batch: contiguous, packed.
        let one = t.narrow(0, 1, 1).unwrap().narrow(1, 2, 1).unwrap();
        assert_eq!(view(&one.narrow(2, 6, 4).unwrap()), rows(56, 1, 4, 4));
        // A batch of single positions steps by the batch's stride.
        let batch = t.narrow(1, 0, 1).unwrap().narrow(2, 0, 4).unwrap();
        assert_eq!(view(&batch), rows(0, 2, 4, 30));
        assert_eq!(
            view(&t.narrow(1, 1, 2).unwrap()),
            None,
            "rows not evenly spaced"
        );
        assert_eq!(view(&t.transpose(1, 2).unwrap()), None, "a transpose");
        let repeated = Tensor::zeros((1usize, 4), DType::F32, &Device::Cpu)
            .unwrap()
            .broadcast_as((3usize, 4))
            .unwrap();
        assert_eq!(view(&repeated), None, "overlapping rows");
    }
}
