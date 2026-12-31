use super::utils::{
    get_scale_min_k4, group_for_dequantization, group_for_quantization, make_q3_quants,
    make_qkx1_quants, make_qx_quants, nearest_int,
};
use super::GgmlDType;
use crate::quantized::utils::{make_qkx3_quants, make_qp_quants};
use crate::Result;
use byteorder::{ByteOrder, LittleEndian};
use half::{bf16, f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

// Default to QK_K 256 rather than 64.
pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;

pub const QK4_0: usize = 32;
pub const QK4_1: usize = 32;
pub const QK5_0: usize = 32;
pub const QK5_1: usize = 32;
pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;
/// SwarmLLM patch: MXFP4's block (llama.cpp `QK_MXFP4`).
pub const QK_MXFP4: usize = 32;
/// SwarmLLM patch: NVFP4's block and the run one of its scales covers
/// (llama.cpp `QK_NVFP4`, `QK_NVFP4_SUB`).
pub const QK_NVFP4: usize = 64;
pub const QK_NVFP4_SUB: usize = 16;
/// SwarmLLM patch: IQ4_NL's block (llama.cpp `QK4_NL`).
pub const QK4_NL: usize = 32;

/// SwarmLLM patch: llama.cpp's `kvalues_iq4nl` (`ggml-common.h`) — the sixteen
/// non-linear levels IQ4_NL and IQ4_XS share; a value is
/// `IQ4NL_VALUES[nibble] × scale`.
pub(crate) const IQ4NL_VALUES: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// SwarmLLM patch: llama.cpp's `kvalues_mxfp4` (`ggml-common.h`) — the sixteen
/// E2M1 values DOUBLED, so every one is an integer. The block's scale is halved
/// to match ([`e8m0_to_f32_half`]); a value is `MXFP4_VALUES[nibble] × half scale`.
pub(crate) const MXFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// SwarmLLM patch: the bits of half the scale an E8M0 byte stores — llama.cpp's
/// `ggml_e8m0_to_fp32_half` (`ggml-impl.h`): `2^(e - 128)`, below the normal
/// range for `e < 2`.
#[inline(always)]
pub(crate) fn e8m0_half_bits(e: u8) -> u32 {
    if e < 2 {
        0x0020_0000u32 << e
    } else {
        (e as u32 - 1) << 23
    }
}

/// SwarmLLM patch: half the scale an E8M0 byte stores, exactly.
#[inline(always)]
pub(crate) fn e8m0_to_f32_half(e: u8) -> f32 {
    f32::from_bits(e8m0_half_bits(e))
}

/// SwarmLLM patch: half the scale a UE4M3 byte stores — llama.cpp's
/// `ggml_ue4m3_to_fp32` (`ggml-impl.h`), halved there because the E2M1 table is
/// doubled ([`MXFP4_VALUES`]): four exponent bits biased by 7, three of mantissa,
/// no sign; 0 and the NaN pattern read as nothing. A table, so a product's inner
/// loop reads it with one load.
pub(crate) const UE4M3_HALF: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut x = 1usize;
    while x < 256 {
        let (exp, man) = ((x >> 3) & 0xF, x & 7);
        // 2^(exp − 8), as bits; below exponent 1 the mantissa counts in 2^−10.
        t[x] = if x == 0x7F {
            0.0
        } else if exp == 0 {
            man as f32 / 1024.0
        } else {
            f32::from_bits(((exp as u32 + 119) << 23) | ((man as u32) << 20))
        };
        x += 1;
    }
    t
};

/// llama.cpp's `ggml_fp32_to_ue4m3` (`ggml-impl.h`), its roundings included.
fn f32_to_ue4m3(x: f32) -> u8 {
    // `!(x > 0)`: a NaN is nothing too.
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = x.min(448.0);
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    if exp <= 0 {
        return ((x * 512.0 + 0.5) as i32).min(7) as u8;
    }
    if exp >= 15 {
        return 0x7E;
    }
    let man = ((bits >> 20) & 7) as i32 + ((bits >> 19) & 1) as i32;
    let (exp, man) = if man > 7 { (exp + 1, 0) } else { (exp, man) };
    if exp >= 15 {
        return 0x7E;
    }
    ((exp << 3) | man) as u8
}

pub trait GgmlType: Sized + Clone + Send + Sync {
    const DTYPE: GgmlDType;
    const BLCK_SIZE: usize;
    const DIRECT_COPY: bool = false;
    type VecDotType: GgmlType;

    // This is only safe for types that include immediate values such as float/int/...
    fn zeros() -> Self {
        unsafe { std::mem::MaybeUninit::zeroed().assume_init() }
    }
    fn to_float(xs: &[Self], ys: &mut [f32]);
    fn from_float(xs: &[f32], ys: &mut [Self]);
    fn from_float_imatrix(
        _xs: &[f32],
        _ys: &mut [Self],
        _imatrix_weights: &[f32],
        _n_per_row: usize,
    ) {
        panic!(
            "`from_float_imatrix` is unimplemented for {:?}",
            Self::DTYPE
        );
    }

    fn direct_copy(_xs: &[f32], _ys: &mut [Self]) {}

    /// Dot product used as a building block for quantized mat-mul.
    /// n is the number of elements to be considered.
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32;

    /// Generic implementation of the dot product without simd optimizations.
    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32;

    /// SwarmLLM patch: ONE weight column against `rows` activation rows at
    /// once — `out[r] = vec_dot(n, xs, row r)`, where `ys` holds the rows
    /// contiguously (`rows` times the activation blocks that hold `n` elements). The default is that loop; a
    /// SIMD type overrides it with a kernel that unpacks the column once and
    /// applies it to every row. Overrides MUST stay bit-identical to the loop:
    /// every row keeps its own accumulators and sees the same operations in the
    /// same order, only the column-side work is shared. `examples/qmatmul_bench`
    /// asserts exact equality against the per-row reference.
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    /// SwarmLLM patch: TWO weight columns against the same `rows` activation
    /// rows — `vec_dot_rows` for `xs0` into `out0` and for `xs1` into `out1`,
    /// which is the default. A type whose kernel can load each activation
    /// block once for both columns overrides it, under the same rule: every
    /// output bit-identical to `vec_dot_rows` on its own column.
    #[allow(clippy::too_many_arguments)]
    fn vec_dot_rows2(
        n: usize,
        xs0: &[Self],
        xs1: &[Self],
        ys: &[Self::VecDotType],
        rows: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        Self::vec_dot_rows(n, xs0, ys, rows, out0);
        Self::vec_dot_rows(n, xs1, ys, rows, out1);
    }
}

/// The per-row loop `vec_dot_rows` falls back to (and what every override is
/// checked against).
#[inline(always)]
pub(crate) fn vec_dot_rows_generic<T: GgmlType>(
    n: usize,
    xs: &[T],
    ys: &[T::VecDotType],
    rows: usize,
    out: &mut [f32],
) {
    // Counted by the ACTIVATION's blocks: NVFP4's weight blocks hold two of them.
    let kb = n.div_ceil(T::VecDotType::BLCK_SIZE);
    for (r, o) in out.iter_mut().enumerate().take(rows) {
        *o = T::vec_dot(n, xs, &ys[r * kb..(r + 1) * kb]);
    }
}

/// SwarmLLM patch: the one call a matmul makes for several activation rows
/// (`matmul` here, `matmul_rows` in `quantized/mod.rs`).
/// `SWARMLLM_QMATMUL_ROWS=per-row` sends it through the per-row loop instead
/// of a type's own several-row kernel — the A/B that prices those kernels
/// inside one binary; the outputs are the same bits either way. Read once.
#[inline]
pub(crate) fn vec_dot_rows_chosen<T: GgmlType>(
    n: usize,
    xs: &[T],
    ys: &[T::VecDotType],
    rows: usize,
    out: &mut [f32],
) {
    static PER_ROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let per_row = *PER_ROW.get_or_init(|| {
        std::env::var("SWARMLLM_QMATMUL_ROWS").is_ok_and(|v| v == "per-row")
    });
    if per_row {
        vec_dot_rows_generic::<T>(n, xs, ys, rows, out)
    } else {
        T::vec_dot_rows(n, xs, ys, rows, out)
    }
}

/// SwarmLLM patch: [`vec_dot_rows_chosen`] for two columns at once — the type's
/// `vec_dot_rows2`, or one column at a time under `SWARMLLM_QMATMUL_COLS=1`
/// (the A/B of the two-column kernels inside one binary) and under
/// `SWARMLLM_QMATMUL_ROWS=per-row`. The outputs are the same bits every way.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn vec_dot_rows2_chosen<T: GgmlType>(
    n: usize,
    xs0: &[T],
    xs1: &[T],
    ys: &[T::VecDotType],
    rows: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    static ONE_COLUMN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let one_column = *ONE_COLUMN.get_or_init(|| {
        std::env::var("SWARMLLM_QMATMUL_COLS").is_ok_and(|v| v == "1")
            || std::env::var("SWARMLLM_QMATMUL_ROWS").is_ok_and(|v| v == "per-row")
    });
    if one_column {
        vec_dot_rows_chosen::<T>(n, xs0, ys, rows, out0);
        vec_dot_rows_chosen::<T>(n, xs1, ys, rows, out1);
    } else {
        T::vec_dot_rows2(n, xs0, xs1, ys, rows, out0, out1)
    }
}

/// SwarmLLM patch: the most activation rows one `vec_dot_rows` call of a
/// tiled matmul is handed ([`row_block_for`]'s ceiling).
pub const MOST_ROWS_A_BLOCK: usize = 128;

/// SwarmLLM patch (2026-11-28): how many quantized activation rows a tiled
/// matmul multiplies against each weight column before moving to the next
/// block of rows — as many as fit in `SWARMLLM_QMATMUL_ROW_KB` (192) KB, a
/// multiple of 8 (the Q4_K kernel's pass), from 16 to [`MOST_ROWS_A_BLOCK`].
///
/// It was a fixed 128 rows. That kept a 2,048-wide row block (Q8_0: 278 KB)
/// in a core's L2, but an FFN down's 8,192-wide one is 1.1 MB, so every one of
/// its 2,048 columns streamed it from L3: 34 bytes per block product against
/// the weight column's 34 / 128. Sizing by bytes keeps the block in L2 at
/// every width and re-reads each weight column once per block instead (17.8 MB
/// for that matrix at 16 rows a block — L3 for most of it, and ~2 bytes a
/// product). Prior art: llama.cpp's `ggml_compute_forward_mul_mat_one_chunk`
/// tiles 16 x 16 for the same reason; BLIS sizes its `mc` by the L2.
///
/// `SWARMLLM_QMATMUL_ROW_BLOCK=<rows>` fixes the count (128 = before), the
/// A/B inside one binary. Every output is one `vec_dot_rows` result either
/// way, so the block's size never changes a bit. Read once.
pub fn row_block_for<T: GgmlType>(act_blocks: usize) -> usize {
    row_block_within::<T>(act_blocks, 192)
}

/// SwarmLLM patch (2026-12-31): [`row_block_for`] within `kb` KB, where
/// `SWARMLLM_QMATMUL_ROW_KB` names no other.
pub fn row_block_within<T: GgmlType>(act_blocks: usize, kb: usize) -> usize {
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        std::env::var("SWARMLLM_QMATMUL_ROW_BLOCK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|rows| rows.clamp(1, MOST_ROWS_A_BLOCK))
    });
    if let Some(rows) = fixed {
        return rows;
    }
    let asked = *ASKED.get_or_init(|| {
        std::env::var("SWARMLLM_QMATMUL_ROW_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&kb| kb > 0)
    });
    let budget = asked.unwrap_or(kb) * 1024;
    let row_bytes = (act_blocks * std::mem::size_of::<T::VecDotType>()).max(1);
    (budget / row_bytes / 8 * 8).clamp(16, MOST_ROWS_A_BLOCK)
}

/// SwarmLLM patch (2026-11-28): `SWARMLLM_QMATMUL_OUT=transposed` sends a
/// several-row matmul back through the zeroed column-major buffer and
/// transpose it had before `matmul` wrote its outputs in place — the A/B;
/// the same bits either way. Read once.
fn writes_through_a_transpose() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("SWARMLLM_QMATMUL_OUT").is_ok_and(|v| v == "transposed"))
}

/// `matmul`'s output, written by several tasks at once — each only at the
/// columns it owns (see the call site).
struct RowMajorOut(*mut f32);

// SAFETY: the pointer is only written through `write`, whose callers each
// write disjoint indices; nothing reads it while the tasks run.
unsafe impl Send for RowMajorOut {}
unsafe impl Sync for RowMajorOut {}

impl RowMajorOut {
    /// Copies `run` to the output from index `at` on.
    ///
    /// # Safety
    /// `at..at + run.len()` is inside the output, and no other thread writes
    /// any of it.
    #[inline(always)]
    unsafe fn write_run(&self, at: usize, run: &[f32]) {
        std::ptr::copy_nonoverlapping(run.as_ptr(), self.0.add(at), run.len())
    }
}

/// SwarmLLM patch (#404): the magnitude a Q8_K block's largest activation is
/// written at — llama.cpp's 127, or the 128 candle had (`SWARMLLM_Q8K_SCALE=128`,
/// for A/B inside one binary). See `BlockQ8K::from_float`.
pub(crate) fn q8k_scale() -> f32 {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OLD.get_or_init(|| std::env::var("SWARMLLM_Q8K_SCALE").is_ok_and(|v| v == "128")) {
        128.0
    } else {
        127.0
    }
}

/// SwarmLLM patch (#559 residual 5): `SWARMLLM_Q8K_QUANTIZE=scalar` sends
/// `BlockQ8K::from_float` back through its portable loop on AVX2 and NEON — the
/// A/B that prices the vector quantizers inside one binary. Both write the same
/// bits. Read once.
#[cfg(any(target_feature = "avx2", target_feature = "neon"))]
#[inline(always)]
fn vector_q8k_quantize() -> bool {
    static SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*SCALAR.get_or_init(|| std::env::var("SWARMLLM_Q8K_QUANTIZE").is_ok_and(|v| v == "scalar"))
}

/// SwarmLLM patch (#559 residual 5): `SWARMLLM_Q8_0_QUANTIZE=scalar` sends
/// `BlockQ8_0::from_float` back through its portable loop on AVX2 and NEON —
/// the A/B that prices the vector quantizers inside one binary. Both write the
/// same bits. Read once.
#[cfg(any(target_feature = "avx2", target_feature = "neon"))]
#[inline(always)]
fn vector_q8_0_quantize() -> bool {
    static SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*SCALAR.get_or_init(|| std::env::var("SWARMLLM_Q8_0_QUANTIZE").is_ok_and(|v| v == "scalar"))
}

/// SwarmLLM patch: `SWARMLLM_QDOT_32=scalar` sends Q5_0, Q4_1 and Q5_1 — one
/// row and several — back through the scalar loop upstream ran on x86 and ARM,
/// the A/B that prices their AVX2 kernels (and, since 2026-11-30, their NEON
/// ones) inside one binary. The two answers differ by summation order only.
/// Read once.
#[cfg(any(target_feature = "avx2", target_feature = "neon"))]
#[inline(always)]
fn simd_32_value_dots() -> bool {
    static SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*SCALAR.get_or_init(|| std::env::var("SWARMLLM_QDOT_32").is_ok_and(|v| v == "scalar"))
}

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ4_0 {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK4_0 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ4_1 {
    pub(crate) d: f16,
    pub(crate) m: f16,
    pub(crate) qs: [u8; QK4_1 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockQ4_1>() == 20);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ5_0 {
    pub(crate) d: f16,
    pub(crate) qh: [u8; 4],
    pub(crate) qs: [u8; QK5_0 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockQ5_0>() == 22);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ5_1 {
    pub(crate) d: f16,
    pub(crate) m: f16,
    pub(crate) qh: [u8; 4],
    pub(crate) qs: [u8; QK5_1 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockQ5_1>() == 24);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ8_0 {
    pub(crate) d: f16,
    pub(crate) qs: [i8; QK8_0],
}
const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ8_1 {
    pub(crate) d: f16,
    pub(crate) s: f16,
    pub(crate) qs: [i8; QK8_1],
}
const _: () = assert!(std::mem::size_of::<BlockQ8_1>() == 36);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ2K {
    pub(crate) scales: [u8; QK_K / 16],
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) d: f16,
    pub(crate) dmin: f16,
}
const _: () = assert!(QK_K / 16 + QK_K / 4 + 2 * 2 == std::mem::size_of::<BlockQ2K>());

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ3K {
    pub(crate) hmask: [u8; QK_K / 8],
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) scales: [u8; 12],
    pub(crate) d: f16,
}
const _: () = assert!(QK_K / 8 + QK_K / 4 + 12 + 2 == std::mem::size_of::<BlockQ3K>());

#[derive(Debug, Clone, PartialEq)]
// https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/k_quants.h#L82
#[repr(C)]
pub struct BlockQ4K {
    pub(crate) d: f16,
    pub(crate) dmin: f16,
    pub(crate) scales: [u8; K_SCALE_SIZE],
    pub(crate) qs: [u8; QK_K / 2],
}
const _: () = assert!(QK_K / 2 + K_SCALE_SIZE + 2 * 2 == std::mem::size_of::<BlockQ4K>());

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ5K {
    pub(crate) d: f16,
    pub(crate) dmin: f16,
    pub(crate) scales: [u8; K_SCALE_SIZE],
    pub(crate) qh: [u8; QK_K / 8],
    pub(crate) qs: [u8; QK_K / 2],
}
const _: () =
    assert!(QK_K / 8 + QK_K / 2 + 2 * 2 + K_SCALE_SIZE == std::mem::size_of::<BlockQ5K>());

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ6K {
    pub(crate) ql: [u8; QK_K / 2],
    pub(crate) qh: [u8; QK_K / 4],
    pub(crate) scales: [i8; QK_K / 16],
    pub(crate) d: f16,
}
const _: () = assert!(3 * QK_K / 4 + QK_K / 16 + 2 == std::mem::size_of::<BlockQ6K>());

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ8K {
    pub(crate) d: f32,
    pub(crate) qs: [i8; QK_K],
    pub(crate) bsums: [i16; QK_K / 16],
}
const _: () = assert!(4 + QK_K + QK_K / 16 * 2 == std::mem::size_of::<BlockQ8K>());

impl BlockQ8K {
    /// `from_float`'s portable loop: what a target with neither AVX2 nor NEON
    /// runs, what `SWARMLLM_Q8K_QUANTIZE=scalar` sends both back to, and the
    /// answer their vector quantizers (`avx::quantize_row_q8k`,
    /// `neon::quantize_row_q8k`) must give bit for bit.
    pub fn from_float_unopt(xs: &[f32], ys: &mut [Self]) {
        Self::from_float_unopt_at(xs, ys, q8k_scale())
    }

    /// `from_float_unopt` with a block's largest value written at `scale`: 127,
    /// or the 128 `SWARMLLM_Q8K_SCALE=128` asks for — the argument the vector
    /// quantizers take, so both scales can be checked against them.
    pub fn from_float_unopt_at(xs: &[f32], ys: &mut [Self], scale: f32) {
        let k = xs.len();
        debug_assert!(
            k.is_multiple_of(QK_K),
            "quantize_row_q8k: {k} is not divisible by {QK_K}"
        );
        for (i, y) in ys.iter_mut().enumerate() {
            let mut max = 0f32;
            let mut amax = 0f32;
            let xs = &xs[i * QK_K..(i + 1) * QK_K];
            for &x in xs.iter() {
                if amax < x.abs() {
                    amax = x.abs();
                    max = x;
                }
            }
            if amax == 0f32 {
                y.d = 0f32;
                y.qs.fill(0)
            } else {
                // SwarmLLM patch (#404): llama.cpp's scale, -127/max
                // (`quantize_row_q8_K_ref`: "We need this change for IQ2_XXS,
                // else the AVX implementation becomes very awkward"). The IQ
                // kernels multiply through `_mm256_sign_epi8`, which cannot
                // negate -128, and -128/max wrote -128 for a row's largest
                // activation: an IQ4_XS product beside a negative weight came
                // out 30% off. Candle kept the older -128; llama.cpp's K-quant
                // products read this quantizer too. A/B `SWARMLLM_Q8K_SCALE=128`.
                let iscale = -scale / max;
                for (j, q) in y.qs.iter_mut().enumerate() {
                    // ggml uses nearest_int with bit magic here, maybe we want the same
                    // but we would have to test and benchmark it.
                    let v = (iscale * xs[j]).round();
                    *q = v.min(127.) as i8
                }
                for j in 0..QK_K / 16 {
                    let mut sum = 0i32;
                    for ii in 0..16 {
                        sum += y.qs[j * 16 + ii] as i32
                    }
                    y.bsums[j] = sum as i16
                }
                y.d = 1.0 / iscale
            }
        }
    }
}

/// SwarmLLM patch: MXFP4, the OCP microscaling format gpt-oss's experts are
/// stored in (GGML type 39, llama.cpp `block_mxfp4`): 32 four-bit E2M1 values
/// sharing one power-of-two scale kept as an E8M0 exponent. The low nibble of
/// `qs[j]` is element `j`, the high nibble element `j + 16`, as in Q4_0.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockMxfp4 {
    pub(crate) e: u8,
    pub(crate) qs: [u8; QK_MXFP4 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockMxfp4>() == 17);

/// SwarmLLM patch: NVFP4 (GGML type 40, llama.cpp `block_nvfp4`): 64 four-bit
/// E2M1 values in four runs of 16, each run scaled by its own UE4M3 byte. In a
/// run the low nibble of byte `j` is value `j`, the high one value `j + 8`. What
/// Inkling 2 Mini's experts are trained and stored in.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockNvfp4 {
    pub(crate) d: [u8; QK_NVFP4 / QK_NVFP4_SUB],
    pub(crate) qs: [u8; QK_NVFP4 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockNvfp4>() == 36);

/// SwarmLLM patch: IQ4_NL (GGML type 20, llama.cpp `block_iq4_nl`): 32 values,
/// each a nibble indexing [`IQ4NL_VALUES`], times one f16 scale. The low nibble
/// of `qs[j]` is element `j`, the high nibble element `j + 16`, as in Q4_0.
/// llama.cpp writes it wherever a row is too narrow for the K-quant a Q2_K,
/// Q3_K or IQ4_XS file asks for (`llama-quant.cpp`, `convert_incompatible_tensor`).
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq4Nl {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK4_NL / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIq4Nl>() == 18);

/// SwarmLLM patch: IQ4_XS (GGML type 23, llama.cpp `block_iq4_xs`): 256 values
/// in eight runs of 32, each run scaled by `d × (its six-bit scale − 32)` — the
/// low four bits in `scales_l`, the high two in `scales_h` — and each value a
/// nibble indexing [`IQ4NL_VALUES`], laid out per run as IQ4_NL's.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq4Xs {
    pub(crate) d: f16,
    pub(crate) scales_h: u16,
    pub(crate) scales_l: [u8; QK_K / 64],
    pub(crate) qs: [u8; QK_K / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIq4Xs>() == 136);

impl GgmlType for BlockQ4_0 {
    const DTYPE: GgmlDType = GgmlDType::Q4_0;
    const BLCK_SIZE: usize = QK4_0;
    type VecDotType = BlockQ8_0;

    // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1525
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        let qk = Self::BLCK_SIZE;
        debug_assert!(
            k.is_multiple_of(qk),
            "dequantize_row_q4_0: {k} is not divisible by {qk}"
        );

        let nb = k / qk;
        for i in 0..nb {
            let d = xs[i].d.to_f32();

            for j in 0..(qk / 2) {
                let x0 = (xs[i].qs[j] & 0x0F) as i16 - 8;
                let x1 = (xs[i].qs[j] >> 4) as i16 - 8;

                ys[i * qk + j] = (x0 as f32) * d;
                ys[i * qk + j + qk / 2] = (x1 as f32) * d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q4_0
        let qk = Self::BLCK_SIZE;
        let k = xs.len();
        debug_assert!(k.is_multiple_of(qk), "{k} is not divisible by {qk}");
        debug_assert_eq!(
            ys.len(),
            k / qk,
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            qk,
        );
        for (i, ys) in ys.iter_mut().enumerate() {
            let mut amax = 0f32;
            let mut max = 0f32;

            let xs = &xs[i * qk..(i + 1) * qk];
            for &x in xs.iter() {
                if amax < x.abs() {
                    amax = x.abs();
                    max = x;
                }
            }
            let d = max / -8.0;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);

            for (j, q) in ys.qs.iter_mut().enumerate() {
                let x0 = xs[j] * id;
                let x1 = xs[qk / 2 + j] * id;
                let xi0 = u8::min(15, (x0 + 8.5) as u8);
                let xi1 = u8::min(15, (x1 + 8.5) as u8);
                *q = xi0 | (xi1 << 4)
            }
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/b5ffb2849d23afe73647f68eec7b68187af09be6/ggml.c#L2361C10-L2361C122
    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q4_0_q8_0(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q4_0_q8_0(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q4_0_q8_0(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::rows_of_a_32_value_format`).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q4_0_q8_0(n, xs, ys, rows, out);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_q4_0_q8_0(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK8_0),
            "vec_dot_q4_0_q8_0: {n} is not divisible by {QK8_0}"
        );
        // Generic implementation.
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let mut sum_i = 0;
            for j in 0..QK8_0 / 2 {
                let v0 = (xs.qs[j] & 0x0F) as i32 - 8;
                let v1 = (xs.qs[j] >> 4) as i32 - 8;
                sum_i += v0 * ys.qs[j] as i32 + v1 * ys.qs[j + QK8_0 / 2] as i32
            }
            sumf += sum_i as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
        }
        sumf
    }
}

/// SwarmLLM patch: one MXFP4 block against one Q8_0 block, llama.cpp's scalar
/// rule (`ggml_vec_dot_mxfp4_q8_0_generic`): the integer sums of each half,
/// times the product of the two scales. The AVX2 kernel's odd last block is
/// this too.
#[inline(always)]
pub(crate) fn mxfp4_block_dot(x: &BlockMxfp4, y: &BlockQ8_0) -> f32 {
    let d = f16::to_f32(y.d) * e8m0_to_f32_half(x.e);
    let (mut sumi1, mut sumi2) = (0i32, 0i32);
    for j in 0..QK_MXFP4 / 2 {
        sumi1 += y.qs[j] as i32 * MXFP4_VALUES[(x.qs[j] & 0x0F) as usize] as i32;
        sumi2 += y.qs[j + QK_MXFP4 / 2] as i32 * MXFP4_VALUES[(x.qs[j] >> 4) as usize] as i32;
    }
    d * (sumi1 + sumi2) as f32
}

/// llama.cpp's `best_index_mxfp4`: the table entry nearest `x` at this scale,
/// the first of equals.
fn mxfp4_best_index(x: f32, d: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = (MXFP4_VALUES[0] as f32 * d - x).abs();
    for (i, &v) in MXFP4_VALUES.iter().enumerate().skip(1) {
        let err = (v as f32 * d - x).abs();
        if err < best_err {
            best = i as u8;
            best_err = err;
        }
    }
    best
}

impl GgmlType for BlockMxfp4 {
    const DTYPE: GgmlDType = GgmlDType::Mxfp4;
    const BLCK_SIZE: usize = QK_MXFP4;
    type VecDotType = BlockQ8_0;

    // llama.cpp `dequantize_row_mxfp4` (ggml-quants.c).
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        let qk = Self::BLCK_SIZE;
        debug_assert!(
            k.is_multiple_of(qk),
            "dequantize_row_mxfp4: {k} is not divisible by {qk}"
        );
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(qk)) {
            let d = e8m0_to_f32_half(x.e);
            for (j, &q) in x.qs.iter().enumerate() {
                ys[j] = MXFP4_VALUES[(q & 0x0F) as usize] as f32 * d;
                ys[j + qk / 2] = MXFP4_VALUES[(q >> 4) as usize] as f32 * d;
            }
        }
    }

    // llama.cpp `quantize_row_mxfp4_ref` (ggml-quants.c): the exponent from the
    // block's largest magnitude, each value the nearest table entry.
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        let qk = Self::BLCK_SIZE;
        let k = xs.len();
        debug_assert!(k.is_multiple_of(qk), "{k} is not divisible by {qk}");
        debug_assert_eq!(ys.len(), k / qk, "size mismatch {} {} {}", xs.len(), ys.len(), qk);
        for (xs, y) in xs.chunks_exact(qk).zip(ys.iter_mut()) {
            let mut amax = 0f32;
            for &v in xs {
                if amax < v.abs() {
                    amax = v.abs();
                }
            }
            let e = if amax > 0.0 {
                (amax.log2().floor() - 2.0 + 127.0) as u8
            } else {
                0
            };
            let d = e8m0_to_f32_half(e);
            y.e = e;
            for (j, q) in y.qs.iter_mut().enumerate() {
                *q = mxfp4_best_index(xs[j], d) | (mxfp4_best_index(xs[qk / 2 + j], d) << 4);
            }
        }
    }

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_mxfp4_q8_0(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_mxfp4_q8_0(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: NEON's several-row pass (`neon::dot_32_value_rows`,
    // 2026-11-30); x86 keeps the per-row loop over its one-row kernel.
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_mxfp4_q8_0(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // llama.cpp `ggml_vec_dot_mxfp4_q8_0_generic` (ggml-cpu/quants.c).
    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_MXFP4),
            "vec_dot_mxfp4_q8_0: {n} is not divisible by {QK_MXFP4}"
        );
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()) {
            sumf += mxfp4_block_dot(x, y);
        }
        sumf
    }
}

/// SwarmLLM patch: one NVFP4 block against its two Q8_0 blocks, llama.cpp's
/// scalar rule (`ggml_vec_dot_nvfp4_q8_0_generic`): each run's integer sum times
/// its scale and its activation block's.
#[inline(always)]
pub(crate) fn nvfp4_block_dot(x: &BlockNvfp4, ys: &[BlockQ8_0]) -> f32 {
    const HALF: usize = QK_NVFP4_SUB / 2;
    let mut sumf = 0f32;
    for (s, &d) in x.d.iter().enumerate() {
        let y = &ys[s / 2];
        let q8 = &y.qs[(s % 2) * QK_NVFP4_SUB..][..QK_NVFP4_SUB];
        let mut sumi = 0i32;
        for (j, &q) in x.qs[s * HALF..][..HALF].iter().enumerate() {
            sumi += q8[j] as i32 * MXFP4_VALUES[(q & 0x0F) as usize] as i32;
            sumi += q8[j + HALF] as i32 * MXFP4_VALUES[(q >> 4) as usize] as i32;
        }
        sumf += f16::to_f32(y.d) * UE4M3_HALF[d as usize] * sumi as f32;
    }
    sumf
}

impl GgmlType for BlockNvfp4 {
    const DTYPE: GgmlDType = GgmlDType::Nvfp4;
    const BLCK_SIZE: usize = QK_NVFP4;
    type VecDotType = BlockQ8_0;

    // llama.cpp `dequantize_row_nvfp4` (ggml-quants.c).
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        const HALF: usize = QK_NVFP4_SUB / 2;
        debug_assert!(ys.len().is_multiple_of(QK_NVFP4), "{} is not divisible by {QK_NVFP4}", ys.len());
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_NVFP4)) {
            for (s, ys) in ys.chunks_exact_mut(QK_NVFP4_SUB).enumerate() {
                let d = UE4M3_HALF[x.d[s] as usize];
                for (j, &q) in x.qs[s * HALF..][..HALF].iter().enumerate() {
                    ys[j] = MXFP4_VALUES[(q & 0x0F) as usize] as f32 * d;
                    ys[j + HALF] = MXFP4_VALUES[(q >> 4) as usize] as f32 * d;
                }
            }
        }
    }

    // llama.cpp `quantize_row_nvfp4_ref` (ggml-quants.c): a run's scale maps its
    // largest magnitude to the largest E2M1 value, each value the nearest entry.
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        const HALF: usize = QK_NVFP4_SUB / 2;
        debug_assert_eq!(ys.len(), xs.len() / QK_NVFP4, "size mismatch {} {}", xs.len(), ys.len());
        for (xs, y) in xs.chunks_exact(QK_NVFP4).zip(ys.iter_mut()) {
            for (s, xs) in xs.chunks_exact(QK_NVFP4_SUB).enumerate() {
                let amax = xs.iter().fold(0f32, |m, v| if m < v.abs() { v.abs() } else { m });
                y.d[s] = f32_to_ue4m3(amax / 6.0);
                let d = UE4M3_HALF[y.d[s] as usize];
                for (j, q) in y.qs[s * HALF..][..HALF].iter_mut().enumerate() {
                    *q = mxfp4_best_index(xs[j], d) | (mxfp4_best_index(xs[HALF + j], d) << 4);
                }
            }
        }
    }

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_nvfp4_q8_0(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_nvfp4_q8_0(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // The runs' levels are read once for all rows; a row's operations are the
    // one-row kernel's in its order, so each answer is the same bits.
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_nvfp4_q8_0(n, xs, ys, rows, out);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_nvfp4_q8_0(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK_NVFP4), "{n} is not divisible by {QK_NVFP4}");
        let mut sumf = 0f32;
        for (x, ys) in xs.iter().zip(ys.chunks_exact(2)) {
            sumf += nvfp4_block_dot(x, ys);
        }
        sumf
    }
}

/// SwarmLLM patch: one IQ4_NL block against one Q8_0 block, llama.cpp's scalar
/// rule (`ggml_vec_dot_iq4_nl_q8_0_generic`): the integer sums of each half,
/// times the product of the two scales. The AVX2 kernel's odd last block is
/// this too.
#[inline(always)]
pub(crate) fn iq4_nl_block_dot(x: &BlockIq4Nl, y: &BlockQ8_0) -> f32 {
    let d = f16::to_f32(y.d) * f16::to_f32(x.d);
    let (mut sumi1, mut sumi2) = (0i32, 0i32);
    for j in 0..QK4_NL / 2 {
        sumi1 += y.qs[j] as i32 * IQ4NL_VALUES[(x.qs[j] & 0x0F) as usize] as i32;
        sumi2 += y.qs[j + QK4_NL / 2] as i32 * IQ4NL_VALUES[(x.qs[j] >> 4) as usize] as i32;
    }
    d * (sumi1 + sumi2) as f32
}

/// An IQ4_XS block's scale for run `ib` (0..8), less 32 — llama.cpp's
/// `dequantize_row_iq4_xs`.
#[inline(always)]
pub(crate) fn iq4_xs_run_scale(x: &BlockIq4Xs, ib: usize) -> i32 {
    let low = (x.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
    let high = ((x.scales_h >> (2 * ib)) & 3) as u8;
    (low | (high << 4)) as i32 - 32
}

/// llama.cpp's `nearest_int` (`ggml-quants.c`): round half to EVEN, by the
/// float's own rounding — candle's `utils::nearest_int` rounds half away from
/// zero, which would move an IQ4_XS scale that lands on a half.
#[inline(always)]
fn nearest_int_as_ggml(v: f32) -> i32 {
    let val = v + 12_582_912.0;
    (val.to_bits() as i32 & 0x007F_FFFF) - 0x0040_0000
}

/// llama.cpp's `best_index_int8`: the index of the level nearest `x`, a tie to
/// the lower.
fn iq4_best_index(x: f32) -> u8 {
    let val = &IQ4NL_VALUES;
    if x <= val[0] as f32 {
        return 0;
    }
    if x >= val[15] as f32 {
        return 15;
    }
    let (mut ml, mut mu) = (0usize, 15usize);
    while mu - ml > 1 {
        let mav = (ml + mu) / 2;
        if x < val[mav] as f32 {
            mu = mav;
        } else {
            ml = mav;
        }
    }
    if x - (val[mu - 1] as f32) < (val[mu] as f32) - x {
        (mu - 1) as u8
    } else {
        mu as u8
    }
}

/// What [`quantize_iq4_impl`] writes one block of 32 or 256 values into.
struct Iq4Out<'a> {
    d: &'a mut f16,
    qs: &'a mut [u8],
    scales_h: &'a mut u16,
    scales_l: &'a mut [u8],
}

/// llama.cpp's `quantize_row_iq4_nl_impl` (`ggml-quants.c`) with no importance
/// weights, step for step: each run of 32 gets the scale that best fits its
/// values to the levels — tried at `ntry` nudges either side of the largest
/// value's, none where `ntry` is below 1 — and a block of several runs then
/// stores each run's scale in six bits of one shared `d`. `l` carries the
/// levels between calls, as llama.cpp's caller's stack array does: a run of
/// zeros under `ntry < 1` keeps the levels before it (its scale is 0, so its
/// values read 0 either way).
fn quantize_iq4_impl(super_block: usize, x: &[f32], out: Iq4Out<'_>, l: &mut [u8], ntry: i32) {
    const BLOCK: usize = 32;
    const GROUP_MAX_EPS: f32 = 1e-15;
    let values = &IQ4NL_VALUES;
    let runs = super_block / BLOCK;
    let mut scales = [0f32; QK_K / BLOCK];
    let mut weight = [0f32; BLOCK];
    out.qs[..super_block / 2].fill(0);
    *out.d = f16::from_f32(0.0);
    let (mut max_scale, mut amax_scale) = (0f32, 0f32);
    for ib in 0..runs {
        let xb = &x[ib * BLOCK..(ib + 1) * BLOCK];
        let lb = &mut l[ib * BLOCK..(ib + 1) * BLOCK];
        for (w, &v) in weight.iter_mut().zip(xb) {
            *w = v * v;
        }
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            continue;
        }
        let v0 = values[0] as f32;
        let mut d = if ntry > 0 { -max / v0 } else { max / v0 };
        let mut id = 1.0 / d;
        let (mut sumqx, mut sumq2) = (0f32, 0f32);
        for j in 0..BLOCK {
            let level = iq4_best_index(id * xb[j]);
            lb[j] = level;
            let q = values[level as usize] as f32;
            let w = weight[j];
            sumqx += w * q * xb[j];
            sumq2 += w * q * q;
        }
        d = if sumq2 > 0.0 { sumqx / sumq2 } else { 0.0 };
        let mut best = d * sumqx;
        for itry in -ntry..=ntry {
            id = (itry + values[0] as i32) as f32 / max;
            sumqx = 0.0;
            sumq2 = 0.0;
            for j in 0..BLOCK {
                let q = values[iq4_best_index(id * xb[j]) as usize] as f32;
                let w = weight[j];
                sumqx += w * q * xb[j];
                sumq2 += w * q * q;
            }
            if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                d = sumqx / sumq2;
                best = d * sumqx;
            }
        }
        scales[ib] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }
    if runs > 1 {
        *out.scales_h = 0;
        let d = -max_scale / 32.0;
        *out.d = f16::from_f32(d);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for ib in 0..runs {
            let ls = nearest_int_as_ggml(id * scales[ib]).clamp(-32, 31);
            let dl = d * ls as f32;
            let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..BLOCK {
                l[ib * BLOCK + j] = iq4_best_index(idl * x[ib * BLOCK + j]);
            }
            let ls = (ls + 32) as u8;
            if ib % 2 == 0 {
                out.scales_l[ib / 2] = ls & 0x0F;
            } else {
                out.scales_l[ib / 2] |= (ls & 0x0F) << 4;
            }
            *out.scales_h |= ((ls >> 4) as u16) << (2 * (ib % 8));
        }
    } else {
        *out.d = f16::from_f32(scales[0]);
        if ntry > 0 {
            let id = if scales[0] != 0.0 { 1.0 / scales[0] } else { 0.0 };
            for j in 0..super_block {
                l[j] = iq4_best_index(id * x[j]);
            }
        }
    }
    for i in 0..super_block / 32 {
        for j in 0..16 {
            out.qs[16 * i + j] = l[32 * i + j] | (l[32 * i + 16 + j] << 4);
        }
    }
}

impl GgmlType for BlockIq4Nl {
    const DTYPE: GgmlDType = GgmlDType::Iq4Nl;
    const BLCK_SIZE: usize = QK4_NL;
    type VecDotType = BlockQ8_0;

    // llama.cpp `dequantize_row_iq4_nl` (ggml-quants.c).
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        let qk = Self::BLCK_SIZE;
        debug_assert!(
            k.is_multiple_of(qk),
            "dequantize_row_iq4_nl: {k} is not divisible by {qk}"
        );
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(qk)) {
            let d = x.d.to_f32();
            for (j, &q) in x.qs.iter().enumerate() {
                ys[j] = d * IQ4NL_VALUES[(q & 0x0F) as usize] as f32;
                ys[j + qk / 2] = d * IQ4NL_VALUES[(q >> 4) as usize] as f32;
            }
        }
    }

    // llama.cpp `quantize_row_iq4_nl_ref` (ggml-quants.c): no nudged scales
    // (`ntry` −1), the levels array carried from block to block.
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        let qk = Self::BLCK_SIZE;
        let k = xs.len();
        debug_assert!(k.is_multiple_of(qk), "{k} is not divisible by {qk}");
        debug_assert_eq!(ys.len(), k / qk, "size mismatch {} {} {}", xs.len(), ys.len(), qk);
        let mut l = [0u8; QK4_NL];
        let mut unused_h = 0u16;
        for (xs, y) in xs.chunks_exact(qk).zip(ys.iter_mut()) {
            let out = Iq4Out {
                d: &mut y.d,
                qs: &mut y.qs,
                scales_h: &mut unused_h,
                scales_l: &mut [],
            };
            quantize_iq4_impl(QK4_NL, xs, out, &mut l, -1);
        }
    }

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_iq4_nl_q8_0(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_iq4_nl_q8_0(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: NEON's several-row pass (`neon::dot_32_value_rows`,
    // 2026-11-30); x86 keeps the per-row loop over its one-row kernel.
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_iq4_nl_q8_0(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // llama.cpp `ggml_vec_dot_iq4_nl_q8_0_generic` (ggml-cpu/quants.c).
    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK4_NL),
            "vec_dot_iq4_nl_q8_0: {n} is not divisible by {QK4_NL}"
        );
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()) {
            sumf += iq4_nl_block_dot(x, y);
        }
        sumf
    }
}

impl GgmlType for BlockIq4Xs {
    const DTYPE: GgmlDType = GgmlDType::Iq4Xs;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    // llama.cpp `dequantize_row_iq4_xs` (ggml-quants.c).
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK_K),
            "dequantize_row_iq4_xs: {k} is not divisible by {QK_K}"
        );
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_K)) {
            let d = x.d.to_f32();
            for (ib, (qs, ys)) in x.qs.chunks_exact(16).zip(ys.chunks_exact_mut(32)).enumerate() {
                let dl = d * iq4_xs_run_scale(x, ib) as f32;
                for (j, &q) in qs.iter().enumerate() {
                    ys[j] = dl * IQ4NL_VALUES[(q & 0x0F) as usize] as f32;
                    ys[j + 16] = dl * IQ4NL_VALUES[(q >> 4) as usize] as f32;
                }
            }
        }
    }

    // llama.cpp `quantize_row_iq4_xs_ref` (ggml-quants.c), which quantizes as
    // a file is quantized: scales nudged 7 levels either side.
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        let k = xs.len();
        debug_assert!(k.is_multiple_of(QK_K), "{k} is not divisible by {QK_K}");
        debug_assert_eq!(ys.len(), k / QK_K, "size mismatch {} {} {}", xs.len(), ys.len(), QK_K);
        let mut l = [0u8; QK_K];
        for (xs, y) in xs.chunks_exact(QK_K).zip(ys.iter_mut()) {
            let out = Iq4Out {
                d: &mut y.d,
                qs: &mut y.qs,
                scales_h: &mut y.scales_h,
                scales_l: &mut y.scales_l,
            };
            quantize_iq4_impl(QK_K, xs, out, &mut l, 7);
        }
    }

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_iq4_xs_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_iq4_xs_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: NEON's several-row kernel (`neon::vec_dot_rows_iq4_xs_q8k`,
    // 2026-11-30); x86 keeps the per-row loop over its one-row kernel.
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_iq4_xs_q8k(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // llama.cpp `ggml_vec_dot_iq4_xs_q8_K_generic` (ggml-cpu/quants.c): runs
    // taken in pairs, each run's integer sums times `d × d8 × (scale − 32)`.
    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_iq4_xs_q8_K: {n} is not divisible by {QK_K}"
        );
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d4d8 = x.d.to_f32() * y.d;
            let mut h = x.scales_h;
            let mut qs = &x.qs[..];
            let mut q8 = &y.qs[..];
            for ib in (0..QK_K / 32).step_by(2) {
                let ls1 = (x.scales_l[ib / 2] & 0x0F) | ((h << 4) & 0x30) as u8;
                let ls2 = (x.scales_l[ib / 2] >> 4) | ((h << 2) & 0x30) as u8;
                h >>= 4;
                let d1 = d4d8 * (ls1 as i32 - 32) as f32;
                let d2 = d4d8 * (ls2 as i32 - 32) as f32;
                for d in [d1, d2] {
                    let (mut sumi1, mut sumi2) = (0i32, 0i32);
                    for j in 0..16 {
                        sumi1 += q8[j] as i32 * IQ4NL_VALUES[(qs[j] & 0x0F) as usize] as i32;
                        sumi2 += q8[j + 16] as i32 * IQ4NL_VALUES[(qs[j] >> 4) as usize] as i32;
                    }
                    sumf += d * (sumi1 + sumi2) as f32;
                    qs = &qs[16..];
                    q8 = &q8[32..];
                }
            }
        }
        sumf
    }
}

impl GgmlType for BlockQ4_1 {
    const DTYPE: GgmlDType = GgmlDType::Q4_1;
    const BLCK_SIZE: usize = QK4_1;
    type VecDotType = BlockQ8_1;

    // SwarmLLM patch: AVX2 (upstream ran the scalar loop on every x86 build).
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_q4_1_q8_1(n, xs, ys);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_q4_1_q8_1(n, xs, ys);
        }

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::rows_of_a_32_value_format`).
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_rows_q4_1_q8_1(n, xs, ys, rows, out);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_rows_q4_1_q8_1(n, xs, ys, rows, out);
        }

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        // ggml_vec_dot_q4_1_q8_1
        let qk = QK8_1;
        debug_assert!(
            n.is_multiple_of(qk),
            "vec_dot_q4_1_q8_1: {n} is not divisible by {qk}"
        );
        debug_assert!(
            (n / qk).is_multiple_of(2),
            "vec_dot_q4_1_q8_1: {n}, nb is not divisible by 2"
        );

        // Generic implementation.
        let mut sumf = 0f32;

        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let mut sumi = 0i32;

            for j in 0..qk / 2 {
                let v0 = xs.qs[j] as i32 & 0x0F;
                let v1 = xs.qs[j] as i32 >> 4;
                sumi += (v0 * ys.qs[j] as i32) + (v1 * ys.qs[j + qk / 2] as i32);
            }

            sumf += sumi as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
                + f16::to_f32(xs.m) * f16::to_f32(ys.s)
        }
        sumf
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q4_1
        let qk = Self::BLCK_SIZE;

        debug_assert_eq!(
            ys.len() * qk,
            xs.len(),
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            qk,
        );
        for (i, ys) in ys.iter_mut().enumerate() {
            let xs = &xs[i * qk..(i + 1) * qk];

            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &x in xs.iter() {
                min = f32::min(x, min);
                max = f32::max(x, max);
            }
            let d = (max - min) / ((1 << 4) - 1) as f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            ys.m = f16::from_f32(min);

            for (j, q) in ys.qs.iter_mut().take(qk / 2).enumerate() {
                let x0 = (xs[j] - min) * id;
                let x1 = (xs[qk / 2 + j] - min) * id;

                let xi0 = u8::min(15, (x0 + 0.5) as u8);
                let xi1 = u8::min(15, (x1 + 0.5) as u8);

                *q = xi0 | (xi1 << 4);
            }
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1545
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK4_1),
            "dequantize_row_q4_1: {k} is not divisible by {QK4_1}"
        );

        let nb = k / QK4_1;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let m = xs[i].m.to_f32();

            for j in 0..(QK4_1 / 2) {
                let x0 = xs[i].qs[j] & 0x0F;
                let x1 = xs[i].qs[j] >> 4;

                ys[i * QK4_1 + j] = (x0 as f32) * d + m;
                ys[i * QK4_1 + j + QK4_1 / 2] = (x1 as f32) * d + m;
            }
        }
    }
}

impl GgmlType for BlockQ5_0 {
    const DTYPE: GgmlDType = GgmlDType::Q5_0;
    const BLCK_SIZE: usize = QK5_0;
    type VecDotType = BlockQ8_0;

    // SwarmLLM patch: AVX2 (upstream ran the scalar loop on every x86 build).
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        let qk = Self::BLCK_SIZE;

        debug_assert!(
            n.is_multiple_of(qk),
            "vec_dot_q5_0_q8_0: {n} is not divisible by {qk}"
        );
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_q5_0_q8_0(n, xs, ys);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_q5_0_q8_0(n, xs, ys);
        }

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::rows_of_a_32_value_format`).
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_rows_q5_0_q8_0(n, xs, ys, rows, out);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_rows_q5_0_q8_0(n, xs, ys, rows, out);
        }

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(_n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        // Generic implementation.
        let mut sumf = 0f32;

        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let qh = LittleEndian::read_u32(&xs.qh);
            let mut sumi = 0i32;

            for j in 0..Self::BLCK_SIZE / 2 {
                let xh_0 = (((qh & (1u32 << j)) >> j) << 4) as u8;
                let xh_1 = ((qh & (1u32 << (j + 16))) >> (j + 12)) as u8;

                let x0 = ((xs.qs[j] & 0x0F) as i32 | xh_0 as i32) - 16;
                let x1 = ((xs.qs[j] >> 4) as i32 | xh_1 as i32) - 16;

                sumi += (x0 * ys.qs[j] as i32) + (x1 * ys.qs[j + Self::BLCK_SIZE / 2] as i32);
            }

            sumf += sumi as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
        }
        sumf
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q5_0
        debug_assert_eq!(
            ys.len() * Self::BLCK_SIZE,
            xs.len(),
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            Self::BLCK_SIZE,
        );
        for (i, ys) in ys.iter_mut().enumerate() {
            let xs = &xs[i * Self::BLCK_SIZE..(i + 1) * Self::BLCK_SIZE];

            let mut amax = 0f32;
            let mut max = 0f32;
            for &x in xs.iter() {
                if amax < x.abs() {
                    amax = x.abs();
                    max = x;
                }
            }
            let d = max / -16.;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            let mut qh = 0u32;
            for j in 0..Self::BLCK_SIZE / 2 {
                let x0 = xs[j] * id;
                let x1 = xs[j + Self::BLCK_SIZE / 2] * id;
                let xi0 = ((x0 + 16.5) as i8).min(31) as u8;
                let xi1 = ((x1 + 16.5) as i8).min(31) as u8;
                ys.qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
                qh |= ((xi0 as u32 & 0x10) >> 4) << j;
                qh |= ((xi1 as u32 & 0x10) >> 4) << (j + Self::BLCK_SIZE / 2);
            }
            LittleEndian::write_u32(&mut ys.qh, qh)
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1566
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK5_0),
            "dequantize_row_q5_0: {k} is not divisible by {QK5_0}"
        );
        let nb = k / QK5_0;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let qh: u32 = LittleEndian::read_u32(&xs[i].qh);

            for j in 0..(QK5_0 / 2) {
                let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;

                let x0 = ((xs[i].qs[j] & 0x0F) | xh_0) as i32 - 16;
                let x1 = ((xs[i].qs[j] >> 4) | xh_1) as i32 - 16;

                ys[i * QK5_0 + j] = (x0 as f32) * d;
                ys[i * QK5_0 + j + QK5_0 / 2] = (x1 as f32) * d;
            }
        }
    }
}

impl GgmlType for BlockQ5_1 {
    const DTYPE: GgmlDType = GgmlDType::Q5_1;
    const BLCK_SIZE: usize = QK5_1;
    type VecDotType = BlockQ8_1;

    // SwarmLLM patch: AVX2 (upstream ran the scalar loop on every x86 build).
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_q5_1_q8_1(n, xs, ys);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_q5_1_q8_1(n, xs, ys);
        }

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::rows_of_a_32_value_format`).
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        if simd_32_value_dots() {
            return super::avx::vec_dot_rows_q5_1_q8_1(n, xs, ys, rows, out);
        }
        #[cfg(target_feature = "neon")]
        if simd_32_value_dots() {
            return super::neon::vec_dot_rows_q5_1_q8_1(n, xs, ys, rows, out);
        }

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        let qk = Self::BLCK_SIZE;
        debug_assert!(
            n.is_multiple_of(qk),
            "vec_dot_q5_1_q8_1: {n} is not divisible by {qk}"
        );
        debug_assert!(
            (n / qk).is_multiple_of(2),
            "vec_dot_q5_1_q8_1: {n}, nb is not divisible by 2"
        );

        // Generic implementation.
        let mut sumf = 0f32;

        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let qh = LittleEndian::read_u32(&xs.qh);
            let mut sumi = 0i32;

            for j in 0..Self::BLCK_SIZE / 2 {
                let xh_0 = ((qh >> j) << 4) & 0x10;
                let xh_1 = (qh >> (j + 12)) & 0x10;

                let x0 = (xs.qs[j] as i32 & 0xF) | xh_0 as i32;
                let x1 = (xs.qs[j] as i32 >> 4) | xh_1 as i32;

                sumi += (x0 * ys.qs[j] as i32) + (x1 * ys.qs[j + Self::BLCK_SIZE / 2] as i32);
            }

            sumf += sumi as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
                + f16::to_f32(xs.m) * f16::to_f32(ys.s)
        }
        sumf
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q5_1
        let qk = Self::BLCK_SIZE;
        debug_assert_eq!(
            ys.len() * qk,
            xs.len(),
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            qk,
        );
        for (i, ys) in ys.iter_mut().enumerate() {
            let xs = &xs[i * qk..(i + 1) * qk];

            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &x in xs.iter() {
                min = f32::min(x, min);
                max = f32::max(x, max);
            }
            let d = (max - min) / ((1 << 5) - 1) as f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            ys.m = f16::from_f32(min);

            let mut qh = 0u32;
            for (j, q) in ys.qs.iter_mut().take(qk / 2).enumerate() {
                let x0 = (xs[j] - min) * id;
                let x1 = (xs[qk / 2 + j] - min) * id;

                let xi0 = (x0 + 0.5) as u8;
                let xi1 = (x1 + 0.5) as u8;

                *q = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
                // get the 5-th bit and store it in qh at the right position
                qh |= ((xi0 as u32 & 0x10) >> 4) << j;
                qh |= ((xi1 as u32 & 0x10) >> 4) << (j + qk / 2);
            }
            LittleEndian::write_u32(&mut ys.qh, qh);
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1592
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK5_1),
            "dequantize_row_q5_1: {k} is not divisible by {QK5_1}"
        );

        let nb = k / QK5_1;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            let m = xs[i].m.to_f32();
            let qh: u32 = LittleEndian::read_u32(&xs[i].qh);

            for j in 0..(QK5_1 / 2) {
                let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;

                let x0 = (xs[i].qs[j] & 0x0F) | xh_0;
                let x1 = (xs[i].qs[j] >> 4) | xh_1;

                ys[i * QK5_1 + j] = (x0 as f32) * d + m;
                ys[i * QK5_1 + j + QK5_1 / 2] = (x1 as f32) * d + m;
            }
        }
    }
}

impl BlockQ8_0 {
    /// `from_float`'s portable loop: what a target with neither AVX2 nor NEON
    /// runs, what `SWARMLLM_Q8_0_QUANTIZE=scalar` sends both back to, what the
    /// vector quantizers run for a block holding a NaN or an infinity, and the
    /// answer they (`avx::quantize_row_q8_0`, `neon::quantize_row_q8_0`) must
    /// give bit for bit.
    pub fn from_float_unopt(xs: &[f32], ys: &mut [Self]) {
        for (i, ys) in ys.iter_mut().enumerate() {
            let mut amax = 0f32;
            let xs = &xs[i * Self::BLCK_SIZE..(i + 1) * Self::BLCK_SIZE];
            for &x in xs.iter() {
                amax = amax.max(x.abs())
            }
            let d = amax / ((1 << 7) - 1) as f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            for (y, &x) in ys.qs.iter_mut().zip(xs.iter()) {
                *y = f32::round(x * id) as i8
            }
        }
    }
}

impl GgmlType for BlockQ8_0 {
    const DTYPE: GgmlDType = GgmlDType::Q8_0;
    const BLCK_SIZE: usize = QK8_0;
    type VecDotType = BlockQ8_0;

    // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1619
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK8_0),
            "dequantize_row_q8_0: {k} is not divisible by {QK8_0}"
        );

        let nb = k / QK8_0;

        for i in 0..nb {
            let d = xs[i].d.to_f32();

            for j in 0..QK8_0 {
                ys[i * QK8_0 + j] = xs[i].qs[j] as f32 * d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q8_0
        let k = xs.len();
        debug_assert!(
            k.is_multiple_of(Self::BLCK_SIZE),
            "{k} is not divisible by {}",
            Self::BLCK_SIZE
        );
        debug_assert_eq!(
            ys.len(),
            k / Self::BLCK_SIZE,
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            Self::BLCK_SIZE
        );
        #[cfg(target_feature = "avx2")]
        if vector_q8_0_quantize() {
            return super::avx::quantize_row_q8_0(xs, ys);
        }
        #[cfg(target_feature = "neon")]
        if vector_q8_0_quantize() {
            return super::neon::quantize_row_q8_0(xs, ys);
        }
        Self::from_float_unopt(xs, ys)
    }

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q8_0_q8_0(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q8_0_q8_0(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q8_0_q8_0(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::rows_of_a_32_value_format`),
    // and NEON's (`neon::vec_dot_rows_q8_0_q8_0`, 2026-11-30).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q8_0_q8_0(n, xs, ys, rows, out);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_q8_0_q8_0(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // SwarmLLM patch: two columns a pass (see `avx::vec_dot_rows2_q8_0_q8_0`).
    #[allow(unreachable_code)]
    fn vec_dot_rows2(
        n: usize,
        xs0: &[Self],
        xs1: &[Self],
        ys: &[Self::VecDotType],
        rows: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows2_q8_0_q8_0(n, xs0, xs1, ys, rows, out0, out1);

        // SwarmLLM patch (2026-11-30): an ARM chip with `i8mm` (see
        // `neon::vec_dot_rows2_q8_0_q8_0`; it checks the chip itself).
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return super::neon::vec_dot_rows2_q8_0_q8_0(n, xs0, xs1, ys, rows, out0, out1);

        Self::vec_dot_rows(n, xs0, ys, rows, out0);
        Self::vec_dot_rows(n, xs1, ys, rows, out1);
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK8_0),
            "vec_dot_q8_0_q8_0: {n} is not divisible by {QK8_0}"
        );

        // Generic implementation.
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let sum_i = xs
                .qs
                .iter()
                .zip(ys.qs.iter())
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>();
            sumf += sum_i as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
        }
        sumf
    }
}

impl GgmlType for BlockQ8_1 {
    const DTYPE: GgmlDType = GgmlDType::Q8_1;
    const BLCK_SIZE: usize = QK8_1;
    type VecDotType = BlockQ8_1;

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK8_1),
            "vec_dot_q8_1_q8_1: {n} is not divisible by {QK8_1}"
        );

        // Generic implementation.
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let sum_i = xs
                .qs
                .iter()
                .zip(ys.qs.iter())
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>();
            sumf += sum_i as f32 * f16::to_f32(xs.d) * f16::to_f32(ys.d)
        }
        sumf
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        // quantize_row_q8_1
        debug_assert_eq!(
            ys.len() * Self::BLCK_SIZE,
            xs.len(),
            "size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            Self::BLCK_SIZE
        );
        for (i, ys) in ys.iter_mut().enumerate() {
            let mut amax = 0f32;
            let xs = &xs[i * Self::BLCK_SIZE..(i + 1) * Self::BLCK_SIZE];
            for &x in xs.iter() {
                amax = amax.max(x.abs())
            }
            let d = amax / ((1 << 7) - 1) as f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            ys.d = f16::from_f32(d);
            let mut sum = 0i32;
            for j in 0..Self::BLCK_SIZE / 2 {
                let v0 = xs[j] * id;
                let v1 = xs[j + Self::BLCK_SIZE / 2] * id;
                ys.qs[j] = f32::round(v0) as i8;
                ys.qs[j + Self::BLCK_SIZE / 2] = f32::round(v1) as i8;
                sum += ys.qs[j] as i32 + ys.qs[j + Self::BLCK_SIZE / 2] as i32;
            }
            ys.s = f16::from_f32(sum as f32) * ys.d;
        }
    }

    fn to_float(_xs: &[Self], _ys: &mut [f32]) {
        unimplemented!("no support for vec-dot on Q8_1")
    }
}

impl GgmlType for BlockQ2K {
    const DTYPE: GgmlDType = GgmlDType::Q2K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q2k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q2k_q8k(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q2k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::vec_dot_rows_q2k_q8k`).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q2k_q8k(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q2k_q8k: {n} is not divisible by {QK_K}"
        );

        let mut sumf = 0.0;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let mut q2: &[_] = &x.qs;
            let mut q8: &[_] = &y.qs;
            let sc = &x.scales;

            let mut summs = 0;
            for (bsum, scale) in y.bsums.iter().zip(sc) {
                summs += *bsum as i32 * ((scale >> 4) as i32);
            }

            let dall = y.d * x.d.to_f32();
            let dmin = y.d * x.dmin.to_f32();

            let mut isum = 0;
            let mut is = 0;
            for _ in 0..(QK_K / 128) {
                let mut shift = 0;
                for _ in 0..4 {
                    let d = (sc[is] & 0xF) as i32;
                    is += 1;
                    let mut isuml = 0;
                    for l in 0..16 {
                        isuml += q8[l] as i32 * (((q2[l] >> shift) & 3) as i32);
                    }
                    isum += d * isuml;
                    let d = (sc[is] & 0xF) as i32;
                    is += 1;
                    isuml = 0;
                    for l in 16..32 {
                        isuml += q8[l] as i32 * (((q2[l] >> shift) & 3) as i32);
                    }
                    isum += d * isuml;
                    shift += 2;
                    // adjust the indexing
                    q8 = &q8[32..];
                }
                // adjust the indexing
                q2 = &q2[32..];
            }
            sumf += dall * isum as f32 - dmin * summs as f32;
        }

        sumf
    }

    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L279
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        const Q4SCALE: f32 = 15.0;

        for (block, x) in group_for_quantization(xs, ys) {
            //calculate scales and mins
            let mut mins: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut scales: [f32; QK_K / 16] = [0.0; QK_K / 16];

            for (j, x_scale_slice) in x.chunks(16).enumerate() {
                (scales[j], mins[j]) = make_qkx1_quants(3, 5, x_scale_slice);
            }
            // get max scale and max min and ensure they are >= 0.0
            let max_scale = scales.iter().fold(0.0, |max, &val| val.max(max));
            let max_min = mins.iter().fold(0.0, |max, &val| val.max(max));

            if max_scale > 0.0 {
                let iscale = Q4SCALE / max_scale;
                for (j, scale) in scales.iter().enumerate().take(QK_K / 16) {
                    block.scales[j] = nearest_int(iscale * scale) as u8;
                }
                block.d = f16::from_f32(max_scale / Q4SCALE);
            } else {
                for j in 0..QK_K / 16 {
                    block.scales[j] = 0;
                }
                block.d = f16::from_f32(0.0);
            }

            if max_min > 0.0 {
                let iscale = Q4SCALE / max_min;
                for (j, scale) in block.scales.iter_mut().enumerate() {
                    let l = nearest_int(iscale * mins[j]) as u8;
                    *scale |= l << 4;
                }
                block.dmin = f16::from_f32(max_min / Q4SCALE);
            } else {
                block.dmin = f16::from_f32(0.0);
            }

            let mut big_l: [u8; QK_K] = [0; QK_K];

            for j in 0..QK_K / 16 {
                let d = block.d.to_f32() * (block.scales[j] & 0xF) as f32;
                if d == 0.0 {
                    continue;
                }
                let dm = block.dmin.to_f32() * (block.scales[j] >> 4) as f32;
                for ii in 0..16 {
                    let ll = nearest_int((x[16 * j + ii] + dm) / d).clamp(0, 3);
                    big_l[16 * j + ii] = ll as u8;
                }
            }

            for j in (0..QK_K).step_by(128) {
                for ll in 0..32 {
                    block.qs[j / 4 + ll] = big_l[j + ll]
                        | (big_l[j + ll + 32] << 2)
                        | (big_l[j + ll + 64] << 4)
                        | (big_l[j + ll + 96] << 6);
                }
            }
        }
    }

    fn from_float_imatrix(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        for (sblk_idx, (block, x)) in group_for_quantization(xs, ys).into_iter().enumerate() {
            let mut mins: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut scales: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut weights: [f32; 16] = [0.0; 16];
            let mut sw: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut ls: [u8; QK_K / 16] = [0; QK_K / 16];
            let mut lm: [u8; QK_K / 16] = [0; QK_K / 16];

            let sum_x2 = x.iter().map(|x| x * x).sum::<f32>();
            let sigma2 = sum_x2 / QK_K as f32;
            for (j, x_scale_slice) in x.chunks_exact(16).enumerate() {
                for (l, (w_elem, x_elem)) in weights.iter_mut().zip(x_scale_slice).enumerate() {
                    let imatrix_row = sblk_idx % (n_per_row / QK_K);
                    let imatrix_w = imatrix_weights[imatrix_row * QK_K + 16 * j + l];
                    *w_elem = imatrix_w * (sigma2 + x_elem * x_elem).sqrt();
                }
                let sumw = weights.iter().sum::<f32>();
                sw[j] = sumw;
                (scales[j], mins[j]) =
                    make_qkx3_quants(3, x_scale_slice, Some(&weights), -0.9, 0.05, 36, false);
            }

            let d_block = make_qp_quants(QK_K / 16, 15, &scales, &mut ls, &sw);
            let m_block = make_qp_quants(QK_K / 16, 15, &mins, &mut lm, &sw);

            block.d = f16::from_f32(d_block);
            block.dmin = f16::from_f32(m_block);

            for j in 0..QK_K / 16 {
                block.scales[j] = ls[j] | (lm[j] << 4);
            }

            let mut big_l: [u8; QK_K] = [0; QK_K];

            for j in 0..QK_K / 16 {
                let d = block.d.to_f32() * (block.scales[j] & 0xF) as f32;
                if d == 0.0 {
                    continue;
                }
                let dm = block.dmin.to_f32() * (block.scales[j] >> 4) as f32;
                for ii in 0..16 {
                    let ll = nearest_int((x[16 * j + ii] + dm) / d).clamp(0, 3);
                    big_l[16 * j + ii] = ll as u8;
                }
            }

            for j in (0..QK_K).step_by(128) {
                for ll in 0..32 {
                    block.qs[j / 4 + ll] = big_l[j + ll]
                        | (big_l[j + ll + 32] << 2)
                        | (big_l[j + ll + 64] << 4)
                        | (big_l[j + ll + 96] << 6);
                }
            }
        }
    }
    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L354
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, y) in group_for_dequantization(xs, ys) {
            let d = block.d.to_f32();
            let min = block.dmin.to_f32();

            let mut is = 0;

            for (y_block, qs) in y.chunks_exact_mut(128).zip(block.qs.chunks_exact(32)) {
                // Step by 32 over q.
                let mut shift = 0;
                let mut y_block_index = 0;
                for _j in 0..4 {
                    let sc = block.scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for q in &qs[..16] {
                        let y = dl * ((q >> shift) & 3) as f32 - ml;
                        y_block[y_block_index] = y;
                        y_block_index += 1;
                    }

                    let sc = block.scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for q in &qs[16..] {
                        let y = dl * ((q >> shift) & 3) as f32 - ml;
                        y_block[y_block_index] = y;
                        y_block_index += 1;
                    }

                    shift += 2;
                }
            }
        }
    }
}

impl GgmlType for BlockQ3K {
    const DTYPE: GgmlDType = GgmlDType::Q3K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q3k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q3k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 multi-row kernel (see `avx::vec_dot_rows_q3k_q8k`).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q3k_q8k(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q3k_q8k: {n} is not divisible by {QK_K}"
        );

        const KMASK1: u32 = 0x03030303;
        const KMASK2: u32 = 0x0f0f0f0f;

        let mut aux8: [i8; QK_K] = [0; QK_K];
        let mut aux16: [i16; 8] = [0; 8];
        let mut sums: [f32; 8] = [0.0; 8];
        let mut aux32: [i32; 8] = [0; 8];

        let mut auxs: [u32; 4] = [0; 4];

        for (x, y) in xs.iter().zip(ys.iter()) {
            let mut q3: &[u8] = &x.qs;
            let hmask: &[u8] = &x.hmask;
            let mut q8: &[i8] = &y.qs;

            aux32.fill(0);
            let mut a = &mut aux8[..];

            let mut m = 1;
            //Like the GGML original this is written this way to enable the compiler to vectorize it.
            for _ in 0..QK_K / 128 {
                a.iter_mut()
                    .take(32)
                    .zip(q3)
                    .for_each(|(a_val, q3_val)| *a_val = (q3_val & 3) as i8);
                a.iter_mut()
                    .take(32)
                    .zip(hmask)
                    .for_each(|(a_val, hmask_val)| {
                        *a_val -= if hmask_val & m != 0 { 0 } else { 4 }
                    });
                a = &mut a[32..];
                m <<= 1;

                a.iter_mut()
                    .take(32)
                    .zip(q3)
                    .for_each(|(a_val, q3_val)| *a_val = ((q3_val >> 2) & 3) as i8);
                a.iter_mut()
                    .take(32)
                    .zip(hmask)
                    .for_each(|(a_val, hmask_val)| {
                        *a_val -= if hmask_val & m != 0 { 0 } else { 4 }
                    });
                a = &mut a[32..];
                m <<= 1;

                a.iter_mut()
                    .take(32)
                    .zip(q3)
                    .for_each(|(a_val, q3_val)| *a_val = ((q3_val >> 4) & 3) as i8);
                a.iter_mut()
                    .take(32)
                    .zip(hmask)
                    .for_each(|(a_val, hmask_val)| {
                        *a_val -= if hmask_val & m != 0 { 0 } else { 4 }
                    });
                a = &mut a[32..];
                m <<= 1;

                a.iter_mut()
                    .take(32)
                    .zip(q3)
                    .for_each(|(a_val, q3_val)| *a_val = ((q3_val >> 6) & 3) as i8);
                a.iter_mut()
                    .take(32)
                    .zip(hmask)
                    .for_each(|(a_val, hmask_val)| {
                        *a_val -= if hmask_val & m != 0 { 0 } else { 4 }
                    });
                a = &mut a[32..];
                m <<= 1;
                q3 = &q3[32..];
            }

            a = &mut aux8[..];

            LittleEndian::read_u32_into(&x.scales, &mut auxs[0..3]);

            let tmp = auxs[2];
            auxs[2] = ((auxs[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            auxs[3] = ((auxs[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            auxs[0] = (auxs[0] & KMASK2) | (((tmp) & KMASK1) << 4);
            auxs[1] = (auxs[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

            for aux in auxs {
                for scale in aux.to_le_bytes() {
                    let scale = i8::from_be_bytes([scale]);
                    for l in 0..8 {
                        aux16[l] = q8[l] as i16 * a[l] as i16;
                    }
                    for l in 0..8 {
                        aux32[l] += (scale as i32 - 32) * aux16[l] as i32;
                    }
                    q8 = &q8[8..];
                    a = &mut a[8..];

                    for l in 0..8 {
                        aux16[l] = q8[l] as i16 * a[l] as i16;
                    }
                    for l in 0..8 {
                        aux32[l] += (scale as i32 - 32) * aux16[l] as i32;
                    }
                    q8 = &q8[8..];
                    a = &mut a[8..];
                }
            }
            let d = x.d.to_f32() * y.d;
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
        }

        sums.iter().sum()
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (block, x) in group_for_quantization(xs, ys) {
            let mut scales: [f32; QK_K / 16] = [0.0; QK_K / 16];
            for (j, x_scale_slice) in x.chunks_exact(16).enumerate() {
                scales[j] = make_q3_quants(x_scale_slice, 4, true);
            }

            // Get max scale by absolute value.
            let mut max_scale: f32 = 0.0;
            for &scale in scales.iter() {
                if scale.abs() > max_scale.abs() {
                    max_scale = scale;
                }
            }

            block.scales.fill(0);

            if max_scale != 0.0 {
                let iscale = -32.0 / max_scale;
                for (j, scale) in scales.iter().enumerate() {
                    let l_val = nearest_int(iscale * scale);
                    let l_val = l_val.clamp(-32, 31) + 32;
                    if j < 8 {
                        block.scales[j] = (l_val & 0xF) as u8;
                    } else {
                        block.scales[j - 8] |= ((l_val & 0xF) << 4) as u8;
                    }
                    let l_val = l_val >> 4;
                    block.scales[j % 4 + 8] |= (l_val << (2 * (j / 4))) as u8;
                }
                block.d = f16::from_f32(1.0 / iscale);
            } else {
                block.d = f16::from_f32(0.0);
            }

            let mut l: [i8; QK_K] = [0; QK_K];

            for j in 0..QK_K / 16 {
                let sc = if j < 8 {
                    block.scales[j] & 0xF
                } else {
                    block.scales[j - 8] >> 4
                };
                let sc = (sc | (((block.scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i8 - 32;
                let d = block.d.to_f32() * sc as f32;
                if d != 0.0 {
                    for ii in 0..16 {
                        let l_val = nearest_int(x[16 * j + ii] / d);
                        l[16 * j + ii] = (l_val.clamp(-4, 3) + 4) as i8;
                    }
                }
            }

            block.hmask.fill(0);
            let mut m = 0;
            let mut hm = 1;

            for ll in l.iter_mut() {
                if *ll > 3 {
                    block.hmask[m] |= hm;
                    *ll -= 4;
                }
                m += 1;
                if m == QK_K / 8 {
                    m = 0;
                    hm <<= 1;
                }
            }

            for j in (0..QK_K).step_by(128) {
                for l_val in 0..32 {
                    block.qs[j / 4 + l_val] = (l[j + l_val]
                        | (l[j + l_val + 32] << 2)
                        | (l[j + l_val + 64] << 4)
                        | (l[j + l_val + 96] << 6))
                        as u8;
                }
            }
        }
    }

    fn from_float_imatrix(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        for (sblk_idx, (block, x)) in group_for_quantization(xs, ys).into_iter().enumerate() {
            let mut scales: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut weights: [f32; 16] = [0.0; 16];
            let mut sw: [f32; QK_K / 16] = [0.0; QK_K / 16];
            let mut ls: [i8; QK_K / 16] = [0; QK_K / 16];
            let mut l: [i8; QK_K] = [0; QK_K];

            let sum_x2 = x.iter().map(|x| x * x).sum::<f32>();
            let sigma2 = 2. * sum_x2 / QK_K as f32;

            for (j, x_scale_slice) in x.chunks_exact(16).enumerate() {
                for (l_idx, (w_elem, x_elem)) in weights.iter_mut().zip(x_scale_slice).enumerate() {
                    let imatrix_row = sblk_idx % (n_per_row / QK_K);
                    let imatrix_w = imatrix_weights[imatrix_row * QK_K + 16 * j + l_idx];
                    *w_elem = imatrix_w * (sigma2 + x_elem * x_elem).sqrt();
                }
                let sumw = weights.iter().sum::<f32>();
                sw[j] = sumw;
                scales[j] = unsafe {
                    make_qx_quants(
                        16,
                        4,
                        x_scale_slice.as_ptr(),
                        l.as_mut_ptr().add(16 * j),
                        1,
                        weights.as_ptr(),
                    )
                };
            }

            block.scales.fill(0);
            let d_block = unsafe {
                make_qx_quants(
                    QK_K / 16,
                    32,
                    scales.as_ptr(),
                    ls.as_mut_ptr(),
                    1,
                    sw.as_ptr(),
                )
            };
            block.d = f16::from_f32(d_block);
            for (j, l_val) in ls.iter().enumerate().take(QK_K / 16) {
                if j < 8 {
                    block.scales[j] = (l_val & 0xF) as u8;
                } else {
                    block.scales[j - 8] |= ((l_val & 0xF) << 4) as u8;
                }
                let l_val = l_val >> 4;
                block.scales[j % 4 + 8] |= (l_val << (2 * (j / 4))) as u8;
            }

            for j in 0..QK_K / 16 {
                let sc = if j < 8 {
                    block.scales[j] & 0xF
                } else {
                    block.scales[j - 8] >> 4
                };
                let sc = (sc | (((block.scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i8 - 32;
                let d = block.d.to_f32() * sc as f32;
                if d != 0.0 {
                    for ii in 0..16 {
                        let l_val = nearest_int(x[16 * j + ii] / d);
                        l[16 * j + ii] = (l_val.clamp(-4, 3) + 4) as i8;
                    }
                }
            }

            block.hmask.fill(0);
            let mut m = 0;
            let mut hm = 1;

            for ll in l.iter_mut() {
                if *ll > 3 {
                    block.hmask[m] |= hm;
                    *ll -= 4;
                }
                m += 1;
                if m == QK_K / 8 {
                    m = 0;
                    hm <<= 1;
                }
            }

            for j in (0..QK_K).step_by(128) {
                for l_val in 0..32 {
                    block.qs[j / 4 + l_val] = (l[j + l_val]
                        | (l[j + l_val + 32] << 2)
                        | (l[j + l_val + 64] << 4)
                        | (l[j + l_val + 96] << 6))
                        as u8;
                }
            }
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L533
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        const KMASK1: u32 = 0x03030303;
        const KMASK2: u32 = 0x0f0f0f0f;

        for (block, y) in group_for_dequantization(xs, ys) {
            //Reconstruct the scales
            let mut aux = [0; 4];
            LittleEndian::read_u32_into(&block.scales, &mut aux[0..3]);

            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
            aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

            //Transfer the scales into an i8 array
            let scales: &mut [i8] =
                unsafe { std::slice::from_raw_parts_mut(aux.as_mut_ptr() as *mut i8, 16) };

            let d_all = block.d.to_f32();
            let mut m = 1;
            let mut is = 0;

            // Dequantize both 128 long blocks
            // 32 qs values per 128 long block
            // Each 16 elements get a scale
            for (y, qs) in y.chunks_exact_mut(128).zip(block.qs.chunks_exact(32)) {
                let mut shift = 0;
                for shift_scoped_y in y.chunks_exact_mut(32) {
                    for (scale_index, scale_scoped_y) in
                        shift_scoped_y.chunks_exact_mut(16).enumerate()
                    {
                        let dl = d_all * (scales[is] as f32 - 32.0);
                        for (i, inner_y) in scale_scoped_y.iter_mut().enumerate() {
                            let new_y = dl
                                * (((qs[i + 16 * scale_index] >> shift) & 3) as i8
                                    - if (block.hmask[i + 16 * scale_index] & m) == 0 {
                                        4
                                    } else {
                                        0
                                    }) as f32;
                            *inner_y = new_y;
                        }
                        // 16 block finished => advance scale index
                        is += 1;
                    }
                    // 32 block finished => increase shift and m
                    shift += 2;
                    m <<= 1;
                }
            }
        }
    }
}

impl GgmlType for BlockQ4K {
    const DTYPE: GgmlDType = GgmlDType::Q4K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q4k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q4k_q8k(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q4k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 and NEON multi-row kernels (see
    // `avx::vec_dot_rows_q4k_q8k`, `neon::vec_dot_rows_q4k_q8k`).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q4k_q8k(n, xs, ys, rows, out);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_q4k_q8k(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // SwarmLLM patch (2026-11-30): two columns a pass on an ARM chip with
    // `i8mm` (see `neon::vec_dot_rows2_q4k_q8k`; it checks the chip itself).
    #[allow(unreachable_code)]
    fn vec_dot_rows2(
        n: usize,
        xs0: &[Self],
        xs1: &[Self],
        ys: &[Self::VecDotType],
        rows: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return super::neon::vec_dot_rows2_q4k_q8k(n, xs0, xs1, ys, rows, out0, out1);

        Self::vec_dot_rows(n, xs0, ys, rows, out0);
        Self::vec_dot_rows(n, xs1, ys, rows, out1);
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q4k_q8k: {n} is not divisible by {QK_K}"
        );

        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        let mut utmp: [u32; 4] = [0; 4];
        let mut scales: [u8; 8] = [0; 8];
        let mut mins: [u8; 8] = [0; 8];

        let mut aux8: [i8; QK_K] = [0; QK_K];
        let mut aux16: [i16; 8] = [0; 8];
        let mut sums: [f32; 8] = [0.0; 8];
        let mut aux32: [i32; 8] = [0; 8];

        let mut sumf = 0.0;
        for (y, x) in ys.iter().zip(xs.iter()) {
            let q4 = &x.qs;
            let q8 = &y.qs;
            aux32.fill(0);

            let mut a = &mut aux8[..];
            let mut q4 = &q4[..];
            for _ in 0..QK_K / 64 {
                for l in 0..32 {
                    a[l] = (q4[l] & 0xF) as i8;
                }
                a = &mut a[32..];
                for l in 0..32 {
                    a[l] = (q4[l] >> 4) as i8;
                }
                a = &mut a[32..];
                q4 = &q4[32..];
            }

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            //extract scales and mins
            LittleEndian::write_u32_into(&utmp[0..2], &mut scales);
            LittleEndian::write_u32_into(&utmp[2..4], &mut mins);

            let mut sumi = 0;
            for j in 0..QK_K / 16 {
                sumi += y.bsums[j] as i32 * mins[j / 2] as i32;
            }

            let mut a = &mut aux8[..];
            let mut q8 = &q8[..];

            for scale in scales {
                let scale = scale as i32;
                for _ in 0..4 {
                    for l in 0..8 {
                        aux16[l] = q8[l] as i16 * a[l] as i16;
                    }
                    for l in 0..8 {
                        aux32[l] += scale * aux16[l] as i32;
                    }
                    q8 = &q8[8..];
                    a = &mut a[8..];
                }
            }
            let d = x.d.to_f32() * y.d;
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
            let dmin = x.dmin.to_f32() * y.d;
            sumf -= dmin * sumi as f32;
        }
        sumf + sums.iter().sum::<f32>()
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (block, x) in group_for_quantization(xs, ys) {
            let mut mins: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut scales: [f32; QK_K / 32] = [0.0; QK_K / 32];

            for (j, x_scale_slice) in x.chunks_exact(32).enumerate() {
                (scales[j], mins[j]) = make_qkx1_quants(15, 5, x_scale_slice);
            }

            // get max scale and max min and ensure they are >= 0.0
            let max_scale = scales.iter().fold(0.0, |max, &val| val.max(max));
            let max_min = mins.iter().fold(0.0, |max, &val| val.max(max));

            let inv_scale = if max_scale > 0.0 {
                63.0 / max_scale
            } else {
                0.0
            };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

            for j in 0..QK_K / 32 {
                let ls = nearest_int(inv_scale * scales[j]).min(63) as u8;
                let lm = nearest_int(inv_min * mins[j]).min(63) as u8;
                if j < 4 {
                    block.scales[j] = ls;
                    block.scales[j + 4] = lm;
                } else {
                    block.scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                    block.scales[j - 4] |= (ls >> 4) << 6;
                    block.scales[j] |= (lm >> 4) << 6;
                }
            }

            block.d = f16::from_f32(max_scale / 63.0);
            block.dmin = f16::from_f32(max_min / 63.0);

            let mut l: [u8; QK_K] = [0; QK_K];

            for j in 0..QK_K / 32 {
                let (sc, m) = get_scale_min_k4(j, &block.scales);
                let d = block.d.to_f32() * sc as f32;
                if d != 0.0 {
                    let dm = block.dmin.to_f32() * m as f32;
                    for ii in 0..32 {
                        let l_val = nearest_int((x[32 * j + ii] + dm) / d);
                        l[32 * j + ii] = l_val.clamp(0, 15) as u8;
                    }
                }
            }

            let q = &mut block.qs;
            for j in (0..QK_K).step_by(64) {
                for l_val in 0..32 {
                    let offset_index = (j / 64) * 32 + l_val;
                    q[offset_index] = l[j + l_val] | (l[j + l_val + 32] << 4);
                }
            }
        }
    }

    fn from_float_imatrix(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        for (sblk_idx, (block, x)) in group_for_quantization(xs, ys).into_iter().enumerate() {
            let mut mins: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut scales: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut weights: [f32; 32] = [0.0; 32];
            let mut sw: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut ls: [u8; QK_K / 32] = [0; QK_K / 32];
            let mut lm: [u8; QK_K / 32] = [0; QK_K / 32];

            let sum_x2 = x.iter().map(|x| x * x).sum::<f32>();
            let sigma2 = 2. * sum_x2 / QK_K as f32;

            for (j, x_scale_slice) in x.chunks_exact(32).enumerate() {
                for (l, (w_elem, x_elem)) in weights.iter_mut().zip(x_scale_slice).enumerate() {
                    let imatrix_row = sblk_idx % (n_per_row / QK_K);
                    let imatrix_w = imatrix_weights[imatrix_row * QK_K + 32 * j + l];
                    *w_elem = imatrix_w * (sigma2 + x_elem * x_elem).sqrt();
                }
                let sumw = weights.iter().sum::<f32>();
                sw[j] = sumw;
                (scales[j], mins[j]) =
                    make_qkx3_quants(15, x_scale_slice, Some(&weights), -0.9, 0.05, 36, false);
            }

            let d_block = make_qp_quants(QK_K / 32, 63, &scales, &mut ls, &sw);
            let m_block = make_qp_quants(QK_K / 32, 63, &mins, &mut lm, &sw);
            for j in 0..QK_K / 32 {
                let ls_val = ls[j];
                let lm_val = lm[j];
                if j < 4 {
                    block.scales[j] = ls_val;
                    block.scales[j + 4] = lm_val;
                } else {
                    block.scales[j + 4] = (ls_val & 0xF) | ((lm_val & 0xF) << 4);
                    block.scales[j - 4] |= (ls_val >> 4) << 6;
                    block.scales[j] |= (lm_val >> 4) << 6;
                }
            }

            block.d = f16::from_f32(d_block);
            block.dmin = f16::from_f32(m_block);

            let mut l: [u8; QK_K] = [0; QK_K];
            for j in 0..QK_K / 32 {
                let (sc, m) = get_scale_min_k4(j, &block.scales);
                let d = block.d.to_f32() * sc as f32;
                if d != 0.0 {
                    let dm = block.dmin.to_f32() * m as f32;
                    for ii in 0..32 {
                        let l_val = nearest_int((x[32 * j + ii] + dm) / d);
                        l[32 * j + ii] = l_val.clamp(0, 15) as u8;
                    }
                }
            }

            let q = &mut block.qs;
            for j in (0..QK_K).step_by(64) {
                for l_val in 0..32 {
                    let offset_index = (j / 64) * 32 + l_val;
                    q[offset_index] = l[j + l_val] | (l[j + l_val + 32] << 4);
                }
            }
        }
    }
    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L735
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, y) in group_for_dequantization(xs, ys) {
            let d = block.d.to_f32();
            let min = block.dmin.to_f32();
            let q = &block.qs;
            let mut is = 0;
            let mut ys_index = 0;

            for j in (0..QK_K).step_by(64) {
                let q = &q[j / 2..j / 2 + 32];
                let (sc, m) = get_scale_min_k4(is, &block.scales);
                let d1 = d * sc as f32;
                let m1 = min * m as f32;
                let (sc, m) = get_scale_min_k4(is + 1, &block.scales);
                let d2 = d * sc as f32;
                let m2 = min * m as f32;
                for q in q {
                    y[ys_index] = d1 * (q & 0xF) as f32 - m1;
                    ys_index += 1;
                }
                for q in q {
                    y[ys_index] = d2 * (q >> 4) as f32 - m2;
                    ys_index += 1;
                }
                is += 2;
            }
        }
    }
}

// https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L928
impl GgmlType for BlockQ5K {
    const DTYPE: GgmlDType = GgmlDType::Q5K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q5k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q5k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q5k_q8k: {n} is not divisible by {QK_K}"
        );

        const KMASK1: u32 = 0x3f3f3f3f;
        const KMASK2: u32 = 0x0f0f0f0f;
        const KMASK3: u32 = 0x03030303;

        let mut utmp: [u32; 4] = [0; 4];
        let mut scales: [u8; 8] = [0; 8];
        let mut mins: [u8; 8] = [0; 8];

        let mut aux8: [i8; QK_K] = [0; QK_K];
        let mut aux16: [i16; 8] = [0; 8];
        let mut sums: [f32; 8] = [0.0; 8];
        let mut aux32: [i32; 8] = [0; 8];

        let mut sumf = 0.0;
        for (y, x) in ys.iter().zip(xs.iter()) {
            let q5 = &x.qs;
            let hm = &x.qh;
            let q8 = &y.qs;
            aux32.fill(0);

            let mut a = &mut aux8[..];
            let mut q5 = &q5[..];
            let mut m = 1u8;

            for _ in 0..QK_K / 64 {
                for l in 0..32 {
                    a[l] = (q5[l] & 0xF) as i8;
                    a[l] += if hm[l] & m != 0 { 16 } else { 0 };
                }
                a = &mut a[32..];
                m <<= 1;
                for l in 0..32 {
                    a[l] = (q5[l] >> 4) as i8;
                    a[l] += if hm[l] & m != 0 { 16 } else { 0 };
                }
                a = &mut a[32..];
                m <<= 1;
                q5 = &q5[32..];
            }

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            //extract scales and mins
            LittleEndian::write_u32_into(&utmp[0..2], &mut scales);
            LittleEndian::write_u32_into(&utmp[2..4], &mut mins);

            let mut sumi = 0;
            for j in 0..QK_K / 16 {
                sumi += y.bsums[j] as i32 * mins[j / 2] as i32;
            }

            let mut a = &mut aux8[..];
            let mut q8 = &q8[..];

            for scale in scales {
                let scale = scale as i32;
                for _ in 0..4 {
                    for l in 0..8 {
                        aux16[l] = q8[l] as i16 * a[l] as i16;
                    }
                    for l in 0..8 {
                        aux32[l] += scale * aux16[l] as i32;
                    }
                    q8 = &q8[8..];
                    a = &mut a[8..];
                }
            }
            let d = x.d.to_f32() * y.d;
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
            let dmin = x.dmin.to_f32() * y.d;
            sumf -= dmin * sumi as f32;
        }
        sumf + sums.iter().sum::<f32>()
    }

    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L793
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (block, x) in group_for_quantization(xs, ys) {
            let mut mins: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut scales: [f32; QK_K / 32] = [0.0; QK_K / 32];

            for (j, x_scale_slice) in x.chunks_exact(32).enumerate() {
                (scales[j], mins[j]) = make_qkx1_quants(31, 5, x_scale_slice);
            }

            // get max scale and max min and ensure they are >= 0.0
            let max_scale = scales.iter().fold(0.0, |max, &val| val.max(max));
            let max_min = mins.iter().fold(0.0, |max, &val| val.max(max));

            let inv_scale = if max_scale > 0.0 {
                63.0 / max_scale
            } else {
                0.0
            };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
            for j in 0..QK_K / 32 {
                let ls = nearest_int(inv_scale * scales[j]).min(63) as u8;
                let lm = nearest_int(inv_min * mins[j]).min(63) as u8;
                if j < 4 {
                    block.scales[j] = ls;
                    block.scales[j + 4] = lm;
                } else {
                    block.scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                    block.scales[j - 4] |= (ls >> 4) << 6;
                    block.scales[j] |= (lm >> 4) << 6;
                }
            }
            block.d = f16::from_f32(max_scale / 63.0);
            block.dmin = f16::from_f32(max_min / 63.0);

            let mut l: [u8; QK_K] = [0; QK_K];
            for j in 0..QK_K / 32 {
                let (sc, m) = get_scale_min_k4(j, &block.scales);
                let d = block.d.to_f32() * sc as f32;
                if d == 0.0 {
                    continue;
                }
                let dm = block.dmin.to_f32() * m as f32;
                for ii in 0..32 {
                    let ll = nearest_int((x[32 * j + ii] + dm) / d);
                    l[32 * j + ii] = ll.clamp(0, 31) as u8;
                }
            }

            let qh = &mut block.qh;
            let ql = &mut block.qs;
            qh.fill(0);

            let mut m1 = 1;
            let mut m2 = 2;
            for n in (0..QK_K).step_by(64) {
                let offset = (n / 64) * 32;
                for j in 0..32 {
                    let mut l1 = l[n + j];
                    if l1 > 15 {
                        l1 -= 16;
                        qh[j] |= m1;
                    }
                    let mut l2 = l[n + j + 32];
                    if l2 > 15 {
                        l2 -= 16;
                        qh[j] |= m2;
                    }
                    ql[offset + j] = l1 | (l2 << 4);
                }
                m1 <<= 2;
                m2 <<= 2;
            }
        }
    }

    fn from_float_imatrix(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        for (sblk_idx, (block, x)) in group_for_quantization(xs, ys).into_iter().enumerate() {
            let mut mins: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut scales: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut weights: [f32; 32] = [0.0; 32];
            let mut sw: [f32; QK_K / 32] = [0.0; QK_K / 32];
            let mut ls: [u8; QK_K / 32] = [0; QK_K / 32];
            let mut lm: [u8; QK_K / 32] = [0; QK_K / 32];

            let sum_x2 = x.iter().map(|x| x * x).sum::<f32>();
            let sigma2 = 2. * sum_x2 / QK_K as f32;

            for (j, x_scale_slice) in x.chunks_exact(32).enumerate() {
                for (l, (w_elem, x_elem)) in weights.iter_mut().zip(x_scale_slice).enumerate() {
                    let imatrix_row = sblk_idx % (n_per_row / QK_K);
                    let imatrix_w = imatrix_weights[imatrix_row * QK_K + 32 * j + l];
                    *w_elem = imatrix_w * (sigma2 + x_elem * x_elem).sqrt();
                }
                let sumw = weights.iter().sum::<f32>();
                sw[j] = sumw;
                (scales[j], mins[j]) =
                    make_qkx3_quants(31, x_scale_slice, Some(&weights), -0.9, 0.05, 36, false);
            }

            let d_block = make_qp_quants(QK_K / 32, 63, &scales, &mut ls, &sw);
            let m_block = make_qp_quants(QK_K / 32, 63, &mins, &mut lm, &sw);
            for j in 0..QK_K / 32 {
                let ls_val = ls[j].min(63);
                let lm_val = lm[j].min(63);
                if j < 4 {
                    block.scales[j] = ls_val;
                    block.scales[j + 4] = lm_val;
                } else {
                    block.scales[j + 4] = (ls_val & 0xF) | ((lm_val & 0xF) << 4);
                    block.scales[j - 4] |= (ls_val >> 4) << 6;
                    block.scales[j] |= (lm_val >> 4) << 6;
                }
            }

            block.d = f16::from_f32(d_block);
            block.dmin = f16::from_f32(m_block);

            let mut l: [u8; QK_K] = [0; QK_K];
            for j in 0..QK_K / 32 {
                let (sc, m) = get_scale_min_k4(j, &block.scales);
                let d = block.d.to_f32() * sc as f32;
                if d != 0.0 {
                    let dm = block.dmin.to_f32() * m as f32;
                    for ii in 0..32 {
                        let l_val = nearest_int((x[32 * j + ii] + dm) / d);
                        l[32 * j + ii] = l_val.clamp(0, 31) as u8;
                    }
                }
            }

            let qh = &mut block.qh;
            let ql = &mut block.qs;
            qh.fill(0);

            let mut m1 = 1;
            let mut m2 = 2;
            for n in (0..QK_K).step_by(64) {
                let offset = (n / 64) * 32;
                for j in 0..32 {
                    let mut l1 = l[n + j];
                    if l1 > 15 {
                        l1 -= 16;
                        qh[j] |= m1;
                    }
                    let mut l2 = l[n + j + 32];
                    if l2 > 15 {
                        l2 -= 16;
                        qh[j] |= m2;
                    }
                    ql[offset + j] = l1 | (l2 << 4);
                }
                m1 <<= 2;
                m2 <<= 2;
            }
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L928
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, y) in group_for_dequantization(xs, ys) {
            let d = block.d.to_f32();
            let min = block.dmin.to_f32();
            let ql = &block.qs;
            let qh = &block.qh;
            let mut is = 0;
            let mut u1 = 1;
            let mut u2 = 2;
            let mut ys_index = 0;

            for j in (0..QK_K).step_by(64) {
                let ql = &ql[j / 2..j / 2 + 32];
                let (sc, m) = get_scale_min_k4(is, &block.scales);
                let d1 = d * sc as f32;
                let m1 = min * m as f32;
                let (sc, m) = get_scale_min_k4(is + 1, &block.scales);
                let d2 = d * sc as f32;
                let m2 = min * m as f32;
                for (ql, qh) in ql.iter().zip(qh) {
                    let to_add = if qh & u1 != 0 { 16f32 } else { 0f32 };
                    y[ys_index] = d1 * ((ql & 0xF) as f32 + to_add) - m1;
                    ys_index += 1;
                }
                for (ql, qh) in ql.iter().zip(qh) {
                    let to_add = if qh & u2 != 0 { 16f32 } else { 0f32 };
                    y[ys_index] = d2 * ((ql >> 4) as f32 + to_add) - m2;
                    ys_index += 1;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

impl GgmlType for BlockQ6K {
    const DTYPE: GgmlDType = GgmlDType::Q6K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q6k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q6k_q8k(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q6k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    // SwarmLLM patch: AVX2 and NEON multi-row kernels (see
    // `avx::vec_dot_rows_q6k_q8k`, `neon::vec_dot_rows_q6k_q8k`).
    #[allow(unreachable_code)]
    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[Self::VecDotType], rows: usize, out: &mut [f32]) {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_rows_q6k_q8k(n, xs, ys, rows, out);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_rows_q6k_q8k(n, xs, ys, rows, out);

        vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
    }

    // SwarmLLM patch (2026-11-30): two columns a pass on an ARM chip with
    // `i8mm` (see `neon::vec_dot_rows2_q6k_q8k`; it checks the chip itself).
    #[allow(unreachable_code)]
    fn vec_dot_rows2(
        n: usize,
        xs0: &[Self],
        xs1: &[Self],
        ys: &[Self::VecDotType],
        rows: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return super::neon::vec_dot_rows2_q6k_q8k(n, xs0, xs1, ys, rows, out0, out1);

        Self::vec_dot_rows(n, xs0, ys, rows, out0);
        Self::vec_dot_rows(n, xs1, ys, rows, out1);
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q6k_q8k: {n} is not divisible by {QK_K}"
        );

        let mut aux8 = [0i8; QK_K];
        let mut aux16 = [0i16; 8];
        let mut sums = [0f32; 8];
        let mut aux32 = [0f32; 8];

        for (x, y) in xs.iter().zip(ys.iter()) {
            let q4 = &x.ql;
            let qh = &x.qh;
            let q8 = &y.qs;
            aux32.fill(0f32);

            for j in (0..QK_K).step_by(128) {
                let aux8 = &mut aux8[j..];
                let q4 = &q4[j / 2..];
                let qh = &qh[j / 4..];
                for l in 0..32 {
                    aux8[l] = (((q4[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32) as i8;
                    aux8[l + 32] =
                        (((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as i8;
                    aux8[l + 64] = (((q4[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as i8;
                    aux8[l + 96] =
                        (((q4[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as i8;
                }
            }

            for (j, &scale) in x.scales.iter().enumerate() {
                let scale = scale as f32;
                let q8 = &q8[16 * j..];
                let aux8 = &aux8[16 * j..];
                for l in 0..8 {
                    aux16[l] = q8[l] as i16 * aux8[l] as i16;
                }
                for l in 0..8 {
                    aux32[l] += scale * aux16[l] as f32
                }
                let q8 = &q8[8..];
                let aux8 = &aux8[8..];
                for l in 0..8 {
                    aux16[l] = q8[l] as i16 * aux8[l] as i16;
                }
                for l in 0..8 {
                    aux32[l] += scale * aux16[l] as f32
                }
            }

            let d = x.d.to_f32() * y.d;
            for (sum, &a) in sums.iter_mut().zip(aux32.iter()) {
                *sum += a * d;
            }
        }
        sums.iter().sum()
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len() * Self::BLCK_SIZE,
            "quantize_row_q6k: size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            Self::BLCK_SIZE
        );
        let mut l = [0i8; QK_K];
        let mut scales = [0f32; QK_K / 16];
        let mut x = xs.as_ptr();
        let l = l.as_mut_ptr();
        unsafe {
            for y in ys.iter_mut() {
                let mut max_scale = 0f32;
                let mut max_abs_scale = 0f32;
                for (ib, scale_) in scales.iter_mut().enumerate() {
                    let scale =
                        make_qx_quants(16, 32, x.add(16 * ib), l.add(16 * ib), 1, std::ptr::null());
                    *scale_ = scale;
                    let abs_scale = scale.abs();
                    if abs_scale > max_abs_scale {
                        max_abs_scale = abs_scale;
                        max_scale = scale
                    }
                }

                let iscale = -128f32 / max_scale;
                y.d = f16::from_f32(1.0 / iscale);

                for (y_scale, scale) in y.scales.iter_mut().zip(scales.iter()) {
                    *y_scale = nearest_int(iscale * scale).min(127) as i8
                }

                for (j, &y_scale) in y.scales.iter().enumerate() {
                    let d = y.d.to_f32() * y_scale as f32;
                    if d == 0. {
                        continue;
                    }
                    for ii in 0..16 {
                        let ll = nearest_int(*x.add(16 * j + ii) / d).clamp(-32, 31);
                        *l.add(16 * j + ii) = (ll + 32) as i8
                    }
                }

                let mut ql = y.ql.as_mut_ptr();
                let mut qh = y.qh.as_mut_ptr();

                for j in (0..QK_K).step_by(128) {
                    for l_idx in 0..32 {
                        let q1 = *l.add(j + l_idx) & 0xF;
                        let q2 = *l.add(j + l_idx + 32) & 0xF;
                        let q3 = *l.add(j + l_idx + 64) & 0xF;
                        let q4 = *l.add(j + l_idx + 96) & 0xF;
                        *ql.add(l_idx) = (q1 | (q3 << 4)) as u8;
                        *ql.add(l_idx + 32) = (q2 | (q4 << 4)) as u8;
                        *qh.add(l_idx) = ((*l.add(j + l_idx) >> 4)
                            | ((*l.add(j + l_idx + 32) >> 4) << 2)
                            | ((*l.add(j + l_idx + 64) >> 4) << 4)
                            | ((*l.add(j + l_idx + 96) >> 4) << 6))
                            as u8;
                    }
                    ql = ql.add(64);
                    qh = qh.add(32);
                }

                x = x.add(QK_K)
            }
        }
    }

    fn from_float_imatrix(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        debug_assert_eq!(
            xs.len(),
            ys.len() * Self::BLCK_SIZE,
            "quantize_row_q6k imatrix: size mismatch {} {} {}",
            xs.len(),
            ys.len(),
            Self::BLCK_SIZE
        );
        let mut l = [0i8; QK_K];
        let mut scales = [0f32; QK_K / 16];
        let mut x = xs.as_ptr();
        let imatrix_weights = imatrix_weights.as_ptr();
        let l = l.as_mut_ptr();
        unsafe {
            for (sblk_idx, y) in ys.iter_mut().enumerate() {
                let mut max_scale = 0f32;
                let mut max_abs_scale = 0f32;
                for (ib, scale_) in scales.iter_mut().enumerate() {
                    let imatrix_row = sblk_idx % (n_per_row / QK_K);
                    let scale = make_qx_quants(
                        16,
                        32,
                        x.add(16 * ib),
                        l.add(16 * ib),
                        1,
                        imatrix_weights.add(QK_K * imatrix_row + 16 * ib),
                    );
                    *scale_ = scale;
                    let abs_scale = scale.abs();
                    if abs_scale > max_abs_scale {
                        max_abs_scale = abs_scale;
                        max_scale = scale
                    }
                }

                let iscale = -128f32 / max_scale;
                y.d = f16::from_f32(1.0 / iscale);

                for (y_scale, scale) in y.scales.iter_mut().zip(scales.iter()) {
                    *y_scale = nearest_int(iscale * scale).min(127) as i8
                }

                for (j, &y_scale) in y.scales.iter().enumerate() {
                    let d = y.d.to_f32() * y_scale as f32;
                    if d == 0. {
                        continue;
                    }
                    for ii in 0..16 {
                        let ll = nearest_int(*x.add(16 * j + ii) / d).clamp(-32, 31);
                        *l.add(16 * j + ii) = (ll + 32) as i8
                    }
                }

                let mut ql = y.ql.as_mut_ptr();
                let mut qh = y.qh.as_mut_ptr();

                for j in (0..QK_K).step_by(128) {
                    for l_idx in 0..32 {
                        let q1 = *l.add(j + l_idx) & 0xF;
                        let q2 = *l.add(j + l_idx + 32) & 0xF;
                        let q3 = *l.add(j + l_idx + 64) & 0xF;
                        let q4 = *l.add(j + l_idx + 96) & 0xF;
                        *ql.add(l_idx) = (q1 | (q3 << 4)) as u8;
                        *ql.add(l_idx + 32) = (q2 | (q4 << 4)) as u8;
                        *qh.add(l_idx) = ((*l.add(j + l_idx) >> 4)
                            | ((*l.add(j + l_idx + 32) >> 4) << 2)
                            | ((*l.add(j + l_idx + 64) >> 4) << 4)
                            | ((*l.add(j + l_idx + 96) >> 4) << 6))
                            as u8;
                    }
                    ql = ql.add(64);
                    qh = qh.add(32);
                }

                x = x.add(QK_K)
            }
        }
    }

    // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/k_quants.c#L1067
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK_K),
            "dequantize_row_q6k: {k} is not divisible by {QK_K}"
        );

        for (idx_x, x) in xs.iter().enumerate() {
            let d = x.d.to_f32();
            let ql = &x.ql;
            let qh = &x.qh;
            let sc = &x.scales;
            for n in (0..QK_K).step_by(128) {
                let idx = n / 128;
                let ys = &mut ys[idx_x * QK_K + n..];
                let sc = &sc[8 * idx..];
                let ql = &ql[64 * idx..];
                let qh = &qh[32 * idx..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    ys[l] = d * sc[is] as f32 * q1 as f32;
                    ys[l + 32] = d * sc[is + 2] as f32 * q2 as f32;
                    ys[l + 64] = d * sc[is + 4] as f32 * q3 as f32;
                    ys[l + 96] = d * sc[is + 6] as f32 * q4 as f32;
                }
            }
        }
    }
}

impl GgmlType for BlockQ8K {
    const DTYPE: GgmlDType = GgmlDType::Q8K;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    #[allow(unreachable_code)]
    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(target_feature = "avx2")]
        return super::avx::vec_dot_q8k_q8k(n, xs, ys);

        #[cfg(target_feature = "neon")]
        return super::neon::vec_dot_q8k_q8k(n, xs, ys);

        #[cfg(target_feature = "simd128")]
        return super::simd128::vec_dot_q8k_q8k(n, xs, ys);

        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_q8k_q8k: {n} is not divisible by {QK_K}"
        );
        // Generic implementation.
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let sum_i = xs
                .qs
                .iter()
                .zip(ys.qs.iter())
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>();
            sumf += sum_i as f32 * xs.d * ys.d
        }
        sumf
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        let k = xs.len();
        debug_assert!(
            k.is_multiple_of(QK_K),
            "quantize_row_q8k: {k} is not divisible by {QK_K}"
        );
        #[cfg(target_feature = "avx2")]
        if vector_q8k_quantize() {
            return super::avx::quantize_row_q8k(xs, ys, q8k_scale());
        }
        #[cfg(target_feature = "neon")]
        if vector_q8k_quantize() {
            return super::neon::quantize_row_q8k(xs, ys, q8k_scale());
        }
        Self::from_float_unopt(xs, ys)
    }

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(QK_K),
            "dequantize_row_q8k: {k} is not divisible by {QK_K}"
        );
        for (i, x) in xs.iter().enumerate() {
            for (j, &q) in x.qs.iter().enumerate() {
                ys[i * QK_K + j] = x.d * q as f32
            }
        }
    }
}

// https://github.com/ggml-org/llama.cpp/blob/aa3ee0eb0b80efca126cedf9bcb4fb5864b46ce3/ggml/src/ggml-cpu/ggml-cpu.c#L1205
pub fn matmul<T: GgmlType>(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    rhs_t: &[T],
    dst: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(
        m * k,
        lhs.len(),
        "unexpected lhs length {} ({m},{k},{n})",
        lhs.len()
    );
    // A row of the weight and one of the activation, each in its own type's
    // blocks (SwarmLLM patch: one count until NVFP4, whose block holds 64
    // weights against Q8_0's 32).
    let k_in_blocks = k.div_ceil(T::BLCK_SIZE);
    let act_blocks = k.div_ceil(T::VecDotType::BLCK_SIZE);

    // TODO: Pre-allocate this.
    let mut lhs_b = vec![T::VecDotType::zeros(); m * act_blocks];
    // f32, f16, and bf16 support direct copy
    if T::DIRECT_COPY {
        T::VecDotType::direct_copy(lhs, &mut lhs_b);
    } else if m == 1 {
        T::VecDotType::from_float(lhs, &mut lhs_b);
    } else {
        // SWARMLLM PATCH — quantizing the activations was a SEQUENTIAL loop over
        // batch rows. It costs nothing next to an untiled dot loop, but once the
        // dots are tiled (below) it is a serial fraction big enough to cap the
        // whole speedup by Amdahl. m == 1 stays on the direct call so decode
        // never pays rayon's fork/join.
        lhs_b
            .par_chunks_mut(act_blocks)
            .enumerate()
            .for_each(|(row_idx, lhs_b_mut)| {
                T::VecDotType::from_float(&lhs[row_idx * k..(row_idx + 1) * k], lhs_b_mut)
            });
    }

    // SWARMLLM PATCH — tiled batch dimension.
    //
    // Upstream makes the batch row the outer loop, so the entire weight matrix
    // is re-streamed for every row and batching amortizes nothing: measured
    // ms/row was FLAT from m=1 to m=128 (0.756 -> 0.815 on a 3072x3072 Q4_K).
    // That is what made continuous batching worth ~1.05x and prefill only 1.23x
    // per token over decode.
    //
    // Here the weight column is the outer loop instead: each one is read once
    // and applied to every row while it sits in L1. This is the shape llama.cpp
    // uses (`llamafile_sgemm`/tinyBLAS for batched cases, per-row dots only for
    // m == 1). Each task's results are produced column-major in a small tile
    // and written out a row at a time (see below).
    //
    // Verified bit-identical to the original ordering by `examples/qmatmul_bench.rs`,
    // which reimplements the upstream loop and asserts exact equality — every dst
    // element is one `vec_dot` over the same operands either way, so there is no
    // reduction reordering to change results.
    //
    // NOTE: the sibling `matmul_f16` still has the untiled shape. It is only
    // reachable through `QMatMul::TensorF16`, which requires the DEQUANTIZE_ALL_F16
    // thread-local that this project never sets, so it is currently dead here.
    // Anyone enabling that path should tile it the same way first.
    if m == 1 {
        let lhs_row = &lhs_b[..act_blocks];
        dst.into_par_iter()
            .enumerate()
            .with_min_len(128)
            .with_max_len(512)
            .for_each(|(col_idx, dst)| {
                let rhs_col = &rhs_t[col_idx * k_in_blocks..(col_idx + 1) * k_in_blocks];
                *dst = T::vec_dot(k, rhs_col, lhs_row);
            });
        return Ok(());
    }

    const COL_BLOCK: usize = 64;
    // SWARMLLM PATCH — row blocking. With the column as the outer loop, every
    // column's pass streams ALL the block's quantized activation rows; blocks
    // of `row_block_for` rows keep them in L2 (sized by the row's BYTES, see
    // there), and the weights are re-read once per row block instead.
    let row_block = row_block_for::<T>(act_blocks);
    if !writes_through_a_transpose() {
        // SWARMLLM PATCH (2026-11-28) — each task owns a run of COL_BLOCK
        // columns and writes its outputs into `dst` itself, row-major: no
        // `n * m` buffer zeroed for every call (4 MB for a 128-token chunk of
        // an 8,192-wide FFN — fresh pages each time) and no whole-matrix
        // transpose after it. Within a task the row blocks are the OUTER loop,
        // so one block of activations stays in L2 for all the task's columns
        // (and no rayon region is opened per row block). A row block's results
        // land column-major in the task's own tile (each column's rows in one
        // `vec_dot_rows` call, as before) and go out as one contiguous run per
        // row, as llama.cpp's `mul_mat_one_chunk` copies its `tmp` tile:
        // written a column at a time, a power-of-two `n` would put every row's
        // output in the same few L1 sets. Every output is still one
        // `vec_dot_rows` over the same operands, so the bits cannot change.
        if dst.len() != m * n {
            crate::bail!("matmul: {} outputs for {m} rows of {n}", dst.len())
        }
        let out = RowMajorOut(dst.as_mut_ptr());
        (0..n.div_ceil(COL_BLOCK)).into_par_iter().for_each(|blk| {
            let cols = blk * COL_BLOCK..((blk + 1) * COL_BLOCK).min(n);
            let width = cols.len();
            let mut tile = [0f32; MOST_ROWS_A_BLOCK * COL_BLOCK];
            let mut run = [0f32; COL_BLOCK];
            let mut row_base = 0;
            while row_base < m {
                let rows = row_block.min(m - row_base);
                let lhs_blk = &lhs_b[row_base * act_blocks..(row_base + rows) * act_blocks];
                // Two columns a call where the type has a kernel for them
                // (`GgmlType::vec_dot_rows2`), so each activation block is
                // loaded once for both; an odd last column alone.
                let col_of = |c: usize| &rhs_t[c * k_in_blocks..(c + 1) * k_in_blocks];
                let mut j = 0;
                while j + 1 < width {
                    let (first, second) = tile[j * rows..(j + 2) * rows].split_at_mut(rows);
                    let c = cols.start + j;
                    vec_dot_rows2_chosen::<T>(k, col_of(c), col_of(c + 1), lhs_blk, rows, first, second);
                    j += 2;
                }
                if j < width {
                    let c = cols.start + j;
                    vec_dot_rows_chosen::<T>(k, col_of(c), lhs_blk, rows, &mut tile[j * rows..(j + 1) * rows]);
                }
                for r in 0..rows {
                    for (j, v) in run[..width].iter_mut().enumerate() {
                        *v = tile[j * rows + r];
                    }
                    // SAFETY: the run is `dst[(row_base + r) * n + cols.start..][..width]`,
                    // inside `m * n == dst.len()` since `row_base + r < m` and
                    // `cols.end <= n`; those columns are this task's alone.
                    unsafe { out.write_run((row_base + r) * n + cols.start, &run[..width]) };
                }
                row_base += rows;
            }
        });
        return Ok(());
    }
    // `SWARMLLM_QMATMUL_OUT=transposed`: the column-major buffer and transpose
    // this matmul had before, for the A/B.
    let mut dst_t = vec![0f32; n * m];
    let mut row_base = 0;
    while row_base < m {
        let rows = row_block.min(m - row_base);
        let lhs_blk = &lhs_b[row_base * act_blocks..(row_base + rows) * act_blocks];
        dst_t
            .par_chunks_mut(m * COL_BLOCK)
            .enumerate()
            .for_each(|(blk, chunk)| {
                let col_base = blk * COL_BLOCK;
                for (j, slot) in chunk.chunks_mut(m).enumerate() {
                    let col_idx = col_base + j;
                    let rhs_col = &rhs_t[col_idx * k_in_blocks..(col_idx + 1) * k_in_blocks];
                    // SWARMLLM PATCH — all rows of this block through one call,
                    // so a SIMD type can unpack the column once for every row
                    // instead of once per (column, row) pair (`vec_dot_rows`;
                    // the Q4_K AVX2 kernel does 8 rows per pass, Q6_K, Q2_K and
                    // Q3_K 4, all bit-identical to the per-row loop that is the
                    // default).
                    vec_dot_rows_chosen::<T>(k, rhs_col, lhs_blk, rows, &mut slot[row_base..row_base + rows]);
                }
            });
        row_base += rows;
    }
    // Parallel over output rows. The reads from dst_t are strided either way;
    // splitting by row keeps each thread's writes contiguous and lets the
    // transpose scale with the cores already reserved for this matmul.
    dst.par_chunks_mut(n).enumerate().for_each(|(row_idx, row)| {
        for (col_idx, out) in row.iter_mut().enumerate() {
            *out = dst_t[col_idx * m + row_idx];
        }
    });
    Ok(())
}

pub fn matmul_f16<T: GgmlType>(
    mkn: (usize, usize, usize),
    lhs: &[f16],
    rhs_t: &[T],
    dst: &mut [f16],
) -> Result<()> {
    let (m, k, n) = mkn;
    if m * k != lhs.len() {
        crate::bail!("unexpected lhs length {} {mkn:?}", lhs.len());
    }

    let k_in_lhs_blocks = k.div_ceil(T::VecDotType::BLCK_SIZE);
    let k_in_rhs_blocks = k.div_ceil(T::BLCK_SIZE);
    let mut lhs_b = vec![T::VecDotType::zeros(); m * k_in_lhs_blocks];
    for row_idx in 0..m {
        let lhs_b = &mut lhs_b[row_idx * k_in_lhs_blocks..(row_idx + 1) * k_in_lhs_blocks];
        let lhs = &lhs[row_idx * k..(row_idx + 1) * k];
        let lhs_f32: Vec<_> = lhs.iter().map(|&x| x.to_f32()).collect();
        T::VecDotType::from_float(&lhs_f32, lhs_b);
    }
    let lhs_b = lhs_b.as_slice();

    for row_idx in 0..m {
        let lhs_row = &lhs_b[row_idx * k_in_lhs_blocks..(row_idx + 1) * k_in_lhs_blocks];
        let dst_row = &mut dst[row_idx * n..(row_idx + 1) * n];

        for (col_idx, dst) in dst_row.iter_mut().enumerate() {
            let rhs_col = &rhs_t[col_idx * k_in_rhs_blocks..(col_idx + 1) * k_in_rhs_blocks];
            let value = T::vec_dot(k, rhs_col, lhs_row);
            *dst = f16::from_f32(value);
        }
    }
    Ok(())
}

impl GgmlType for f32 {
    const DTYPE: GgmlDType = GgmlDType::F32;
    const BLCK_SIZE: usize = 1;
    const DIRECT_COPY: bool = true;
    type VecDotType = f32;

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(xs.len() >= n, "size mismatch xs {} < {n}", xs.len());
        debug_assert!(ys.len() >= n, "size mismatch ys {} < {n}", ys.len());
        let mut res = 0f32;
        unsafe { crate::cpu::vec_dot_f32(xs.as_ptr(), ys.as_ptr(), &mut res, n) };
        res
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        ys.copy_from_slice(xs);
    }

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        ys.copy_from_slice(xs);
    }

    fn direct_copy(xs: &[f32], ys: &mut [Self]) {
        Self::from_float(xs, ys)
    }
}

impl GgmlType for f16 {
    const DTYPE: GgmlDType = GgmlDType::F16;
    const BLCK_SIZE: usize = 1;
    const DIRECT_COPY: bool = true;
    type VecDotType = f16;

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(xs.len() >= n, "size mismatch xs {} < {n}", xs.len());
        debug_assert!(ys.len() >= n, "size mismatch ys {} < {n}", ys.len());
        let mut res = 0f32;
        unsafe { crate::cpu::vec_dot_f16(xs.as_ptr(), ys.as_ptr(), &mut res, n) };
        res
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        ys.convert_from_f32_slice(xs);
    }

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        xs.convert_to_f32_slice(ys);
    }

    fn direct_copy(xs: &[f32], ys: &mut [Self]) {
        Self::from_float(xs, ys)
    }
}

impl GgmlType for bf16 {
    const DTYPE: GgmlDType = GgmlDType::BF16;
    const BLCK_SIZE: usize = 1;
    const DIRECT_COPY: bool = true;
    type VecDotType = bf16;

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(xs.len() >= n, "size mismatch xs {} < {n}", xs.len());
        debug_assert!(ys.len() >= n, "size mismatch ys {} < {n}", ys.len());
        let mut res = 0f32;
        unsafe { crate::cpu::vec_dot_bf16(xs.as_ptr(), ys.as_ptr(), &mut res, n) };
        res
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        ys.convert_from_f32_slice(xs);
    }

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(
            xs.len(),
            ys.len(),
            "size mismatch xs {} != ys {}",
            xs.len(),
            ys.len()
        );
        xs.convert_to_f32_slice(ys);
    }

    fn direct_copy(xs: &[f32], ys: &mut [Self]) {
        Self::from_float(xs, ys)
    }
}

macro_rules! verify_block_size {
    ( $block_type:ident ) => {
        const _: () =
            assert!($block_type::BLCK_SIZE == <$block_type as GgmlType>::VecDotType::BLCK_SIZE);
    };
}

macro_rules! verify_block_sizes {
    ( $( $block_type:ident ),* ) => {
        $(
            verify_block_size!($block_type);
        )*
    };
}

verify_block_sizes!(
    BlockQ4_0, BlockQ4_1, BlockQ5_0, BlockQ5_1, BlockQ8_0, BlockQ8_1, BlockQ2K, BlockQ3K, BlockQ4K,
    BlockQ5K, BlockQ6K, BlockQ8K, f32, f16, bf16
);
