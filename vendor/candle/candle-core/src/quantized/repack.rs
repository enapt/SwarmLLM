//! SwarmLLM patch (FUTURE_WORK #559): processor Q4_K weights repacked four rows at a time.
//!
//! A plain Q4_K weight is multiplied one row against up to four activation rows a pass
//! (`avx::vec_dot_rows_q4k_q8k`), and every 32 products pay one `madd` to apply the row's
//! scale. Repacked so that the same 32-weight group of FOUR rows sits in one 256-bit load,
//! one `madd` applies four rows' scales, and one pass covers 4 weight rows × 1-8 activation
//! rows. Measured 2026-12-06 (`~/swarmllm-ref/r4bench`, Ryzen 7 5800H, 4 threads): 0.64-0.76×
//! the time from 2 to 512 activation rows, level at one row on a matrix too big for the
//! caches (memory-bound there) — a prompt's rows, a check's 2-8 rows and the expert products
//! gain, a dense decode does not.
//!
//! Prior art: ik_llama.cpp d6960b3 `-rtr` — `repack_q4_k` (`iqk_quantize.cpp:7293`), the
//! layout `block_q4_k_r4` (`ggml-common.h:391`), `mul_mat_q4_k_r4_q8_k` and
//! `process_min_r4_b32` (`iqk_gemm_kquants.cpp:1465-1561`, the non-VNNI branch, transcribed
//! here) and its ARM twin over the same bytes (`:3861`). Differences from ik, on purpose:
//! - ik's one-activation-row case folds the mins term in another order
//!   (`process_min_r4_b32`, `nrc_y == 1`); here every width runs the same operations for each
//!   output, so one row and several rows of one weight give the same bits — the contract
//!   `GgmlType::vec_dot_rows` keeps for plain weights.
//! - ik switches to an int8 GEMM from 32 activation rows; here every width runs this kernel.
//! - The activations stay our `BlockQ8K`; ik's Q8_K32 float sums per 32 are computed once per
//!   product from its sums per 16 ([`block_sums`]).
//!
//! Who sees the layout: only this storage. It reports dtype `Q4K`, sizes as the plain weight,
//! hands out PLAIN bytes through [`QuantizedType::bytes`] (every raw-byte reader — a join,
//! a re-upload, a row copy — goes through `QStorage::data`) and plain rows through
//! [`QuantizedType::rows_bytes`], and dequantizes through the plain layout. A weight is
//! repacked where it becomes a product's weight (`QMatMul::from_arc`) and only when this
//! process asked for it ([`set_cpu_repack`]) and solely owns it.
use super::k_quants::{BlockQ4K, BlockQ8K, GgmlType, QK_K};
use super::GgmlDType;
use super::{QuantizedBlocks, QuantizedType};
use crate::{CpuStorage, Result};
use half::f16;
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};

static REPACK: AtomicBool = AtomicBool::new(false);
static REPACKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many weights this process has repacked — the evidence a run's switch fired.
pub fn repacked_weights() -> usize {
    REPACKED.load(Ordering::Relaxed)
}

/// Whether this build has a repacked kernel for this machine — the same compile-time gate the
/// plain Q4_K kernels use (`k_quants`' `#[cfg(target_feature = "avx2")]`).
pub const KERNEL: bool = cfg!(any(
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"),
    all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")
));

/// Repack processor Q4_K weights from now on (where a kernel exists). A process that copies
/// processor weights to a card for its prompts must leave this off: each copy would pay an
/// un-interleave ([`QuantizedType::bytes`]).
pub fn set_cpu_repack(on: bool) {
    REPACK.store(on, Ordering::Relaxed);
}

/// Is this process repacking processor Q4_K weights?
pub fn cpu_repack() -> bool {
    KERNEL && REPACK.load(Ordering::Relaxed)
}

/// Four Q4_K rows' blocks of 256, interleaved (ik_llama.cpp `block_q4_k_r4`): `d[0..4]` the
/// rows' scales, `d[4..8]` their mins' scales; `scales_l[4 * ib + r]` the low 4 bits of row
/// `r`'s 6-bit scale (low nibble) and min (high nibble) for its 32-weight group `ib`, the top
/// 2 bits of each in `scales_h`; the quants of group `ib` in `qs[64 * ib..][..64]`, four bytes
/// of each row in turn, so one 256-bit load holds eight bytes of every row.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ4KR4 {
    d: [f16; 8],
    scales_h: [u8; 16],
    scales_l: [u8; 32],
    qs: [u8; 512],
}
const _: () = assert!(std::mem::size_of::<BlockQ4KR4>() == 4 * std::mem::size_of::<BlockQ4K>());

/// Row `j`'s 6-bit scale and min of a Q4_K block (llama.cpp `get_scale_min_k4`).
fn scale_min(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The inverse of [`scale_min`] over all eight groups: every bit of the 12 bytes is one of the
/// sixteen 6-bit values, so a block's scales round-trip exactly.
fn pack_scales(d: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (d[j] & 63) | ((d[j + 4] >> 4) << 6);
        q[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        q[j + 8] = (d[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4);
    }
    q
}

/// Four rows' block `[x0, x1, x2, x3]` interleaved (ik_llama.cpp `repack_q4_k`).
fn pack(x: [&BlockQ4K; 4]) -> BlockQ4KR4 {
    let mut y = BlockQ4KR4 { d: [f16::ZERO; 8], scales_h: [0; 16], scales_l: [0; 32], qs: [0; 512] };
    let mut l = [0u8; QK_K];
    for (k, b) in x.iter().enumerate() {
        y.d[k] = b.d;
        y.d[k + 4] = b.dmin;
        let (mut ld, mut lm) = ([0u8; 8], [0u8; 8]);
        for j in 0..8 {
            (ld[j], lm[j]) = scale_min(j, &b.scales);
        }
        for ib64 in 0..4 {
            for j in 0..32 {
                l[64 * ib64 + j] = b.qs[32 * ib64 + j] & 0xf;
                l[64 * ib64 + j + 32] = b.qs[32 * ib64 + j] >> 4;
            }
        }
        for ib in 0..8 {
            y.scales_l[4 * ib + k] = (ld[ib] & 0xf) | ((lm[ib] & 0xf) << 4);
            let h = (ld[ib] >> 4) | ((lm[ib] >> 4) << 2);
            y.scales_h[(4 * ib + k) % 16] |= h << (4 * ((4 * ib + k) / 16));
            for i in 0..4 {
                y.qs[64 * ib + 4 * k + i] = l[32 * ib + i] | (l[32 * ib + i + 8] << 4);
                y.qs[64 * ib + 4 * k + i + 16] = l[32 * ib + i + 16] | (l[32 * ib + i + 24] << 4);
                y.qs[64 * ib + 4 * k + i + 32] = l[32 * ib + i + 4] | (l[32 * ib + i + 12] << 4);
                y.qs[64 * ib + 4 * k + i + 48] = l[32 * ib + i + 20] | (l[32 * ib + i + 28] << 4);
            }
        }
    }
    y
}

/// Row `k` (0..4) of an interleaved block, as the plain Q4_K block it was — exactly.
fn unpack(y: &BlockQ4KR4, k: usize) -> BlockQ4K {
    let mut l = [0u8; QK_K];
    let (mut ld, mut lm) = ([0u8; 8], [0u8; 8]);
    for ib in 0..8 {
        let t = 4 * ib + k;
        let h = (y.scales_h[t % 16] >> (4 * (t / 16))) & 0xf;
        ld[ib] = (y.scales_l[t] & 0xf) | ((h & 3) << 4);
        lm[ib] = (y.scales_l[t] >> 4) | ((h >> 2) << 4);
        for i in 0..4 {
            let (b0, b16) = (y.qs[64 * ib + 4 * k + i], y.qs[64 * ib + 4 * k + i + 16]);
            let (b32, b48) = (y.qs[64 * ib + 4 * k + i + 32], y.qs[64 * ib + 4 * k + i + 48]);
            l[32 * ib + i] = b0 & 0xf;
            l[32 * ib + i + 8] = b0 >> 4;
            l[32 * ib + i + 16] = b16 & 0xf;
            l[32 * ib + i + 24] = b16 >> 4;
            l[32 * ib + i + 4] = b32 & 0xf;
            l[32 * ib + i + 12] = b32 >> 4;
            l[32 * ib + i + 20] = b48 & 0xf;
            l[32 * ib + i + 28] = b48 >> 4;
        }
    }
    let mut qs = [0u8; QK_K / 2];
    for ib64 in 0..4 {
        for j in 0..32 {
            qs[32 * ib64 + j] = l[64 * ib64 + j] | (l[64 * ib64 + j + 32] << 4);
        }
    }
    BlockQ4K { d: y.d[k], dmin: y.d[k + 4], scales: pack_scales(&ld, &lm), qs }
}

/// `n` values of all-zero bytes, in memory the allocator hands over already zero — a large
/// one fresh from the OS, its pages faulted by the parallel writers that fill them, never
/// first written whole on one thread (as `ggml_file::zeroed_blocks`).
///
/// SAFETY: `T` must be valid as all-zero bytes (plain numbers, as both block types are).
unsafe fn zeroed<T>(n: usize) -> Vec<T> {
    if n == 0 || std::mem::size_of::<T>() == 0 {
        return Vec::new();
    }
    let layout = std::alloc::Layout::array::<T>(n).expect("zeroed: a block count past the address space");
    let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    Vec::from_raw_parts(ptr, n, n)
}

/// `rows` plain rows of `kb` blocks each, repacked: group `g` (rows `4g..4g+4`) is
/// `out[g * kb..(g + 1) * kb]`. `rows` must be a multiple of 4.
pub fn repack_q4k(rows: usize, kb: usize, x: &[BlockQ4K]) -> Vec<BlockQ4KR4> {
    assert!(rows.is_multiple_of(4) && x.len() == rows * kb, "repack_q4k: {rows} rows of {kb} blocks, {} blocks", x.len());
    // SAFETY: f16 and byte fields — all-zero bytes are a block.
    let mut out = unsafe { zeroed::<BlockQ4KR4>(rows / 4 * kb) };
    out.par_chunks_mut(kb).enumerate().with_min_len(16).for_each(|(g, dst)| {
        let row = |k: usize| &x[(4 * g + k) * kb..(4 * g + k + 1) * kb];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        for (ibl, y) in dst.iter_mut().enumerate() {
            *y = pack([&r0[ibl], &r1[ibl], &r2[ibl], &r3[ibl]]);
        }
    });
    out
}

/// The plain rows back, exactly.
pub fn unrepack_q4k(kb: usize, y: &[BlockQ4KR4]) -> Vec<BlockQ4K> {
    let groups = y.len() / kb;
    // SAFETY: f16 and byte fields — all-zero bytes are a block.
    let mut out = unsafe { zeroed::<BlockQ4K>(groups * 4 * kb) };
    out.par_chunks_mut(4 * kb).enumerate().with_min_len(16).for_each(|(g, dst)| {
        for k in 0..4 {
            for ibl in 0..kb {
                dst[k * kb + ibl] = unpack(&y[g * kb + ibl], k);
            }
        }
    });
    out
}

/// Each activation block's sums per 32 weights times its scale — ik_llama.cpp's Q8_K32
/// `bsums` (`iqk_quantize_row_q8_K_T<1>`), from our sums per 16.
pub fn block_sums(ys: &[BlockQ8K]) -> Vec<[f32; 8]> {
    ys.iter()
        .map(|b| std::array::from_fn(|ib| b.d * (b.bsums[2 * ib] as i32 + b.bsums[2 * ib + 1] as i32) as f32))
        .collect()
}

/// One group's four weight rows (`x`, `kb` blocks) against `NY` activation rows:
/// `out[iy][k]` = row `k` · activation `iy`. Every output's operations are the same whatever
/// `NY` is — see the module doc.
#[inline(always)]
fn dot<const NY: usize>(x: &[BlockQ4KR4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    unsafe {
        avx2::dot::<NY>(x, ys, sums, out);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    unsafe {
        neon::dot::<NY>(x, ys, sums, out);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"),
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")
    )))]
    dot_scalar::<NY>(x, ys, sums, out);
}

/// The same products without SIMD: plain arithmetic over the interleaved block, for tests
/// and for a build with no kernel (never chosen there — [`cpu_repack`] is false).
pub fn dot_scalar<const NY: usize>(
    x: &[BlockQ4KR4],
    ys: [&[BlockQ8K]; NY],
    sums: [&[[f32; 8]]; NY],
    out: &mut [[f32; 4]; NY],
) {
    for iy in 0..NY {
        for k in 0..4 {
            let mut acc = 0f32;
            for (ibl, b) in x.iter().enumerate() {
                let p = unpack(b, k);
                let y = &ys[iy][ibl];
                let mut isum = 0i32;
                for ib in 0..8 {
                    let (sc, mn) = scale_min(ib, &p.scales);
                    let mut s = 0i32;
                    for i in 0..32 {
                        let w = 32 * ib + i;
                        let q = if (w % 64) < 32 { p.qs[(w / 64) * 32 + w % 32] & 0xf } else { p.qs[(w / 64) * 32 + w % 32] >> 4 };
                        s += q as i32 * y.qs[w] as i32;
                    }
                    isum += sc as i32 * s;
                    acc -= p.dmin.to_f32() * mn as f32 * sums[iy][ibl][ib];
                }
                acc += p.d.to_f32() * y.d * isum as f32;
            }
            out[iy][k] = acc;
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
mod avx2 {
    use super::{BlockQ4KR4, BlockQ8K};
    use std::arch::x86_64::*;

    /// ik_llama.cpp `mul_mat_q4_k_r4_q8_k<nrc_y>`, non-VNNI branch, with the mins folded the
    /// many-rows way for every `NY` (its `nrc_y == 1` order differs).
    #[inline(always)]
    pub(super) unsafe fn dot<const NY: usize>(
        x: &[BlockQ4KR4],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[f32; 4]; NY],
    ) {
        let mut acc = [_mm256_setzero_ps(); NY];
        for (ibl, b) in x.iter().enumerate() {
            block::<NY>(b, ibl, ys, sums, &mut acc);
        }
        finish::<NY>(&acc, out);
    }

    /// Block `ibl` of one group against `NY` activation rows, added into `acc`.
    #[inline(always)]
    unsafe fn block<const NY: usize>(
        b: &BlockQ4KR4,
        ibl: usize,
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        acc: &mut [__m256; NY],
    ) {
        let mf = _mm256_set1_epi8(0xf);
        let m3 = _mm256_set1_epi8(0x30);
        let mut isum = [_mm256_setzero_si256(); NY];
        let mut hd = [0u32; 8];
        let dl = _mm256_cvtph_ps(_mm_loadu_si128(b.d.as_ptr() as *const __m128i));
        let lo = _mm256_castps256_ps128(dl);
        let hi = _mm256_extractf128_ps(dl, 1);
        let d4 = _mm256_set_m128(lo, lo);
        let m4 = _mm256_mul_ps(_mm256_set1_ps(-1.0), _mm256_set_m128(hi, hi));
        let lbits = _mm256_loadu_si256(b.scales_l.as_ptr() as *const __m256i);
        let hbits128 = _mm_loadu_si128(b.scales_h.as_ptr() as *const __m128i);
        let hbits = _mm256_set_m128i(hbits128, _mm_slli_epi16(hbits128, 4));
        _mm256_storeu_si256(
            hd.as_mut_ptr() as *mut __m256i,
            _mm256_or_si256(_mm256_and_si256(lbits, mf), _mm256_and_si256(hbits, m3)),
        );
        let mins = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(lbits, 4), mf),
            _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m3),
        );
        // process_min_r4_b32: -dmin · min for (group pair, row), against the sums per 32.
        let mins_l = _mm256_castsi256_si128(mins);
        let mins_h = _mm256_extracti128_si256(mins, 1);
        let aux1 = _mm_unpacklo_epi32(mins_l, mins_h);
        let aux2 = _mm_unpackhi_epi32(mins_l, mins_h);
        let c1 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aux1)));
        let c2 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi32(aux1, 0xee))));
        let c3 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aux2)));
        let c4 = _mm256_mul_ps(m4, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi32(aux2, 0xee))));
        for iy in 0..NY {
            let s = _mm256_loadu_ps(sums[iy][ibl].as_ptr());
            acc[iy] = _mm256_fmadd_ps(c1, _mm256_shuffle_ps(s, s, 0x00), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c2, _mm256_shuffle_ps(s, s, 0x55), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c3, _mm256_shuffle_ps(s, s, 0xaa), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c4, _mm256_shuffle_ps(s, s, 0xff), acc[iy]);
        }
        let q = b.qs.as_ptr() as *const __m256i;
        for (ib, &h) in hd.iter().enumerate() {
            let aux = _mm_set1_epi32(h as i32);
            let aux = _mm_cvtepu8_epi16(_mm_unpacklo_epi8(aux, aux));
            let scales_d = _mm256_set_m128i(aux, aux);
            let bits1 = _mm256_loadu_si256(q.add(2 * ib));
            let bits2 = _mm256_loadu_si256(q.add(2 * ib + 1));
            let qx0 = _mm256_and_si256(bits1, mf);
            let qx1 = _mm256_and_si256(bits2, mf);
            let qx2 = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), mf);
            let qx3 = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), mf);
            for iy in 0..NY {
                let y = _mm256_loadu_si256((ys[iy][ibl].qs.as_ptr() as *const __m256i).add(ib));
                // Four products of quants 0..15 by -128..127 per 16-bit lane stay
                // inside ±15,360: no saturation.
                let s1 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(y, 0x00)),
                    _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(y, 0x55)),
                );
                let s2 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(y, 0xaa)),
                    _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(y, 0xff)),
                );
                isum[iy] = _mm256_add_epi32(isum[iy], _mm256_madd_epi16(scales_d, _mm256_add_epi16(s1, s2)));
            }
        }
        for iy in 0..NY {
            let d8 = _mm256_set1_ps(ys[iy][ibl].d);
            acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, d8), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
            isum[iy] = _mm256_setzero_si256();
        }
    }

    /// The two halves of each accumulator summed: row `k`'s product in lane `k`.
    #[inline(always)]
    unsafe fn finish<const NY: usize>(acc: &[__m256; NY], out: &mut [[f32; 4]; NY]) {
        for iy in 0..NY {
            let s = _mm_add_ps(_mm256_castps256_ps128(acc[iy]), _mm256_extractf128_ps(acc[iy], 1));
            _mm_storeu_ps(out[iy].as_mut_ptr(), s);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
mod neon {
    use super::{BlockQ4KR4, BlockQ8K};
    use std::arch::aarch64::*;

    /// `SDOT` by lane: each 4-byte lane of `a` (one weight row's four quants) dotted with
    /// bytes `4 * LANE..4 * LANE + 4` of `b`, added to `acc`. ARM `vdotq_laneq_s32`, written as
    /// `asm!` for the reason `neon::vdotq_s32` is (the intrinsic is stable only from Rust 1.98).
    #[inline(always)]
    unsafe fn sdot_lane<const LANE: i32>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[{lane}]",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            lane = const LANE,
            options(pure, nomem, nostack, preserves_flags),
        );
        acc
    }

    /// ik_llama.cpp `mul_mat_q4_k_r4_q8_k<nrc_y>` for ARM (`iqk_gemm_kquants.cpp:3861`, with
    /// `prepare_q4_k_quants` and `interleaved_dotq`), over the same interleaved bytes as the
    /// AVX2 kernel. It has no one-row special case, so every width gives the same bits.
    #[inline(always)]
    pub(super) unsafe fn dot<const NY: usize>(
        x: &[BlockQ4KR4],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[f32; 4]; NY],
    ) {
        let mf = vdupq_n_u8(0xf);
        let m3 = vdupq_n_u8(0x30);
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ibl, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let m4 = vmulq_f32(vld1q_f32(d.as_ptr().add(4)), vdupq_n_f32(-1.0));
            let sl0 = vld1q_u8(b.scales_l.as_ptr());
            let sl1 = vld1q_u8(b.scales_l.as_ptr().add(16));
            let sh = vld1q_u8(b.scales_h.as_ptr());
            // The mins: -dmin · min for (group, row), against the sums per 32.
            let mins = [
                vorrq_u8(vshrq_n_u8(sl0, 4), vandq_u8(vshlq_n_u8(sh, 2), m3)),
                vorrq_u8(vshrq_n_u8(sl1, 4), vandq_u8(vshrq_n_u8(sh, 2), m3)),
            ];
            for (is, &mn) in mins.iter().enumerate() {
                let m = vreinterpretq_s8_u8(mn);
                let lo = vmovl_s8(vget_low_s8(m));
                let hi = vmovl_s8(vget_high_s8(m));
                let f = [
                    vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))),
                    vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))),
                    vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))),
                    vmulq_f32(m4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))),
                ];
                for iy in 0..NY {
                    let m8 = vld1q_f32(sums[iy][ibl].as_ptr().add(4 * is));
                    acc[iy] = vfmaq_laneq_f32::<0>(acc[iy], f[0], m8);
                    acc[iy] = vfmaq_laneq_f32::<1>(acc[iy], f[1], m8);
                    acc[iy] = vfmaq_laneq_f32::<2>(acc[iy], f[2], m8);
                    acc[iy] = vfmaq_laneq_f32::<3>(acc[iy], f[3], m8);
                }
            }
            let scales = [
                vorrq_u8(vandq_u8(sl0, mf), vandq_u8(vshlq_n_u8(sh, 4), m3)),
                vorrq_u8(vandq_u8(sl1, mf), vandq_u8(sh, m3)),
            ];
            let mut isum = [vdupq_n_s32(0); NY];
            for (is, &sc) in scales.iter().enumerate() {
                let s = vreinterpretq_s8_u8(sc);
                let lo = vmovl_s8(vget_low_s8(s));
                let hi = vmovl_s8(vget_high_s8(s));
                let sc4 = [
                    vmovl_s16(vget_low_s16(lo)),
                    vmovl_s16(vget_high_s16(lo)),
                    vmovl_s16(vget_low_s16(hi)),
                    vmovl_s16(vget_high_s16(hi)),
                ];
                for (ib, &scale) in sc4.iter().enumerate() {
                    let q = b.qs.as_ptr().add(256 * is + 64 * ib);
                    let bits = [vld1q_u8(q), vld1q_u8(q.add(16)), vld1q_u8(q.add(32)), vld1q_u8(q.add(48))];
                    // prepare_q4_k_quants: weights 0-3, 16-19, 4-7, 20-23, 8-11, 24-27, 12-15,
                    // 28-31 of the group, four rows each.
                    let qx = [
                        vreinterpretq_s8_u8(vandq_u8(bits[0], mf)),
                        vreinterpretq_s8_u8(vandq_u8(bits[1], mf)),
                        vreinterpretq_s8_u8(vandq_u8(bits[2], mf)),
                        vreinterpretq_s8_u8(vandq_u8(bits[3], mf)),
                        vreinterpretq_s8_u8(vshrq_n_u8(bits[0], 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(bits[1], 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(bits[2], 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(bits[3], 4)),
                    ];
                    for iy in 0..NY {
                        let yq = ys[iy][ibl].qs.as_ptr().add(128 * is + 32 * ib);
                        let (y0, y1) = (vld1q_s8(yq), vld1q_s8(yq.add(16)));
                        // interleaved_dotq
                        let mut sumi = vdupq_n_s32(0);
                        sumi = sdot_lane::<0>(sumi, qx[0], y0);
                        sumi = sdot_lane::<0>(sumi, qx[1], y1);
                        sumi = sdot_lane::<1>(sumi, qx[2], y0);
                        sumi = sdot_lane::<1>(sumi, qx[3], y1);
                        sumi = sdot_lane::<2>(sumi, qx[4], y0);
                        sumi = sdot_lane::<2>(sumi, qx[5], y1);
                        sumi = sdot_lane::<3>(sumi, qx[6], y0);
                        sumi = sdot_lane::<3>(sumi, qx[7], y1);
                        isum[iy] = vmlaq_s32(isum[iy], scale, sumi);
                    }
                }
            }
            for iy in 0..NY {
                let d8 = vdupq_n_f32(ys[iy][ibl].d);
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, d8), vcvtq_f32_s32(isum[iy]));
            }
        }
        for iy in 0..NY {
            vst1q_f32(out[iy].as_mut_ptr(), acc[iy]);
        }
    }
}

/// Group `g` against activation rows `r0..r0 + c` (c ≤ 8) of `ys`/`sums` (rows of `kb`
/// blocks), each output handed to `put(row, weight row in the group, value)`.
#[inline(always)]
fn group_rows(
    w: &[BlockQ4KR4],
    ys: &[BlockQ8K],
    sums: &[[f32; 8]],
    kb: usize,
    r0: usize,
    c: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    fn run<const NY: usize>(
        w: &[BlockQ4KR4],
        ys: &[BlockQ8K],
        sums: &[[f32; 8]],
        kb: usize,
        r0: usize,
        put: &mut impl FnMut(usize, usize, f32),
    ) {
        let y: [&[BlockQ8K]; NY] = std::array::from_fn(|i| &ys[(r0 + i) * kb..(r0 + i + 1) * kb]);
        let s: [&[[f32; 8]]; NY] = std::array::from_fn(|i| &sums[(r0 + i) * kb..(r0 + i + 1) * kb]);
        let mut out = [[0f32; 4]; NY];
        dot::<NY>(w, y, s, &mut out);
        for (i, o) in out.iter().enumerate() {
            for (k, &v) in o.iter().enumerate() {
                put(r0 + i, k, v);
            }
        }
    }
    match c {
        8 => run::<8>(w, ys, sums, kb, r0, &mut put),
        7 => run::<7>(w, ys, sums, kb, r0, &mut put),
        6 => run::<6>(w, ys, sums, kb, r0, &mut put),
        5 => run::<5>(w, ys, sums, kb, r0, &mut put),
        4 => run::<4>(w, ys, sums, kb, r0, &mut put),
        3 => run::<3>(w, ys, sums, kb, r0, &mut put),
        2 => run::<2>(w, ys, sums, kb, r0, &mut put),
        1 => run::<1>(w, ys, sums, kb, r0, &mut put),
        _ => unreachable!("group_rows: {c} rows a pass"),
    }
}

/// Activation rows a kernel pass: ik_llama.cpp's most (`nrc_y` 1..8).
const ROWS_A_PASS: usize = 8;
/// Weight rows a task: `k_quants::matmul`'s `COL_BLOCK`.
const COLS_A_TASK: usize = 64;

/// A processor Q4_K weight, `rows × kb` blocks, repacked ([`repack_q4k`]).
pub struct RepackedQ4K {
    blocks: Vec<BlockQ4KR4>,
    rows: usize,
    kb: usize,
}

impl RepackedQ4K {
    /// `rows` plain rows of `kb` blocks, repacked.
    pub fn new(rows: usize, kb: usize, plain: &[BlockQ4K]) -> Self {
        Self { blocks: repack_q4k(rows, kb, plain), rows, kb }
    }

    /// `parts`' rows one after another, as one weight (`QTensor::rows_joined`): each part's
    /// rows are whole groups, so its blocks follow the last part's unchanged.
    pub fn joined(parts: &[&RepackedQ4K]) -> crate::Result<Self> {
        let Some(first) = parts.first() else {
            crate::bail!("joined: no parts")
        };
        if let Some(p) = parts.iter().find(|p| p.kb != first.kb) {
            crate::bail!("joined: rows of {} blocks beside rows of {}", p.kb, first.kb)
        }
        let mut blocks = Vec::with_capacity(parts.iter().map(|p| p.blocks.len()).sum());
        for p in parts {
            blocks.extend_from_slice(&p.blocks);
        }
        Ok(Self { blocks, rows: parts.iter().map(|p| p.rows).sum(), kb: first.kb })
    }

    fn group(&self, g: usize) -> &[BlockQ4KR4] {
        &self.blocks[g * self.kb..(g + 1) * self.kb]
    }

    /// Plain block `ibl` of row `row`.
    fn plain_block(&self, row: usize, ibl: usize) -> BlockQ4K {
        unpack(&self.blocks[(row / 4) * self.kb + ibl], row % 4)
    }

    /// Weight rows `first..first + width` (whole groups) against activation rows `ys` (`m`
    /// rows of `kb` blocks), outputs handed to `put(activation row, weight row - first, v)`,
    /// in blocks of `k_quants::row_block_for` activation rows (kept in L2).
    fn product(&self, ys: &[BlockQ8K], sums: &[[f32; 8]], m: usize, first: usize, width: usize, mut put: impl FnMut(usize, usize, f32)) {
        let kb = self.kb;
        let row_block = super::k_quants::row_block_for::<BlockQ4K>(kb).max(1);
        let mut base = 0;
        while base < m {
            let end = (base + row_block).min(m);
            for g in (first / 4)..((first + width) / 4) {
                let w = self.group(g);
                let mut r0 = base;
                while r0 < end {
                    let c = (end - r0).min(ROWS_A_PASS);
                    group_rows(w, ys, sums, kb, r0, c, |r, k, v| put(r, 4 * g + k - first, v));
                    r0 += c;
                }
            }
            base = end;
        }
    }
}

/// `q` as a product's weight (`QMatMul::from_arc`): repacked where [`cpu_repack`] is on, it
/// is a 2-D processor Q4_K weight of whole groups of four rows, and nothing else holds it. A
/// tensor shared with a reader of its rows — a tied output head shares the token table —
/// stays as it is.
pub(crate) fn for_products(q: std::sync::Arc<super::QTensor>) -> std::sync::Arc<super::QTensor> {
    if !cpu_repack() {
        return q;
    }
    let eligible = match (&q.storage, q.shape.dims()) {
        (super::QStorage::Cpu(s), &[rows, k]) => {
            s.dtype() == GgmlDType::Q4K && s.as_repacked().is_none() && rows > 0 && rows.is_multiple_of(4) && k.is_multiple_of(QK_K)
        }
        _ => false,
    };
    if !eligible {
        return q;
    }
    match std::sync::Arc::try_unwrap(q) {
        Ok(t) => {
            let (rows, k) = (t.shape.dims()[0], t.shape.dims()[1]);
            let repacked = match &t.storage {
                super::QStorage::Cpu(s) => RepackedQ4K::new(rows, k / QK_K, super::as_t_slice::<BlockQ4K>(&s.bytes())),
                _ => unreachable!("checked above"),
            };
            REPACKED.fetch_add(1, Ordering::Relaxed);
            std::sync::Arc::new(super::QTensor { storage: super::QStorage::Cpu(Box::new(repacked)), shape: t.shape })
        }
        Err(q) => q,
    }
}

/// Plain blocks as their bytes. SAFETY of the cast: `BlockQ4K` is `repr(C)` and its size is
/// the sum of its fields' (asserted beside it), so every byte is initialised.
fn plain_bytes(b: &[BlockQ4K]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b)) }
}

fn quantize_lhs(lhs: &[f32], k: usize, kb: usize) -> Vec<BlockQ8K> {
    let m = lhs.len() / k;
    let mut out = vec![BlockQ8K::zeros(); m * kb];
    if m == 1 {
        BlockQ8K::from_float(lhs, &mut out);
    } else {
        out.par_chunks_mut(kb).zip(lhs.par_chunks(k)).for_each(|(o, x)| BlockQ8K::from_float(x, o));
    }
    out
}

/// A row-major output shared by tasks that write disjoint columns of it.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl QuantizedType for RepackedQ4K {
    fn dtype(&self) -> GgmlDType {
        GgmlDType::Q4K
    }

    fn matmul_t(&self, (m, k, n): (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        let kb = self.kb;
        if k != kb * QK_K || n != self.rows || lhs.len() != m * k || dst.len() != m * n {
            crate::bail!("repacked matmul: ({m}, {k}, {n}) against {} rows of {} blocks", self.rows, kb)
        }
        let ys = quantize_lhs(lhs, k, kb);
        let sums = block_sums(&ys);
        if m == 1 {
            // One activation row (a decoded token) streams the weight once at the memory
            // wall: one group a pass, tasks of 128-512 outputs as `k_quants::matmul` splits
            // m == 1. Fixed 128-output tasks decoded 3-5% slower than the file's layout,
            // these 2-4%; two groups a pass (two weight streams a core) 7-9% (r4_ab*, 12-06).
            dst.par_chunks_mut(4).enumerate().with_min_len(32).with_max_len(128).for_each(|(g, four)| {
                group_rows(self.group(g), &ys, &sums, kb, 0, 1, |_, k, v| four[k] = v);
            });
            return Ok(());
        }
        let out = Out(dst.as_mut_ptr());
        // Tasks own disjoint weight rows (outputs `dst[r * n + col]` of their columns), 64
        // weight rows a task.
        let cols = COLS_A_TASK;
        (0..n.div_ceil(cols)).into_par_iter().for_each(|t| {
            let out = out;
            let first = t * cols;
            let width = cols.min(n - first);
            self.product(&ys, &sums, m, first, width, |r, j, v| {
                // SAFETY: r < m and first + j < n, so inside dst; column first + j is this
                // task's alone.
                unsafe { *out.0.add(r * n + first + j) = v }
            });
        });
        Ok(())
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        let lhs: Vec<f32> = lhs.iter().map(|v| v.to_f32()).collect();
        let mut out = vec![0f32; dst.len()];
        self.matmul_t(mkn, &lhs, &mut out)?;
        for (d, v) in dst.iter_mut().zip(out) {
            *d = f16::from_f32(v);
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        BlockQ4K::to_float(&unrepack_q4k(self.kb, &self.blocks), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockQ4KR4>()
    }

    /// The INTERLEAVED bytes. Nothing outside this storage may read them as Q4_K: raw
    /// bytes leave through [`QuantizedType::bytes`] (plain).
    fn as_ptr(&self) -> *const u8 {
        self.blocks.as_ptr() as *const u8
    }

    /// The plain Q4_K bytes, un-interleaved: a copy of the whole weight. A reader that
    /// wants a few rows takes [`QuantizedType::rows_bytes`] instead.
    fn bytes(&self) -> Cow<'_, [u8]> {
        // Straight into one byte buffer, group by group in parallel: no block copy between.
        let (kb, size) = (self.kb, std::mem::size_of::<BlockQ4K>());
        let mut out = vec![0u8; self.blocks.len() * 4 * size];
        out.par_chunks_mut(4 * kb * size).enumerate().with_min_len(16).for_each(|(g, dst)| {
            for k in 0..4 {
                for ibl in 0..kb {
                    let at = (k * kb + ibl) * size;
                    let b = unpack(&self.blocks[g * kb + ibl], k);
                    dst[at..at + size].copy_from_slice(plain_bytes(std::slice::from_ref(&b)));
                }
            }
        });
        Cow::Owned(out)
    }

    fn rows_bytes(&self, row_bytes: usize, rows: &mut dyn Iterator<Item = usize>) -> Result<Vec<u8>> {
        if row_bytes != self.kb * std::mem::size_of::<BlockQ4K>() {
            crate::bail!("rows_bytes: rows of {row_bytes} bytes from rows of {} blocks", self.kb)
        }
        let mut out = Vec::new();
        for row in rows {
            if row >= self.rows {
                crate::bail!("rows_bytes: row {row} of {}", self.rows)
            }
            for ibl in 0..self.kb {
                out.extend_from_slice(plain_bytes(std::slice::from_ref(&self.plain_block(row, ibl))));
            }
        }
        Ok(out)
    }

    fn as_repacked(&self) -> Option<&RepackedQ4K> {
        Some(self)
    }

    fn block_size(&self) -> usize {
        QK_K
    }

    fn from_float(&mut self, xs: &[f32]) {
        let mut plain = vec![BlockQ4K::zeros(); self.rows * self.kb];
        BlockQ4K::from_float(xs, &mut plain);
        self.blocks = repack_q4k(self.rows, self.kb, &plain);
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        let mut plain = vec![BlockQ4K::zeros(); self.rows * self.kb];
        BlockQ4K::from_float_imatrix(xs, &mut plain, imatrix_weights, n_per_row);
        self.blocks = repack_q4k(self.rows, self.kb, &plain);
    }

    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }

    fn vec_dot_dtype(&self) -> GgmlDType {
        GgmlDType::Q8K
    }

    fn quantize_rows(&self, xs: &[f32], k: usize) -> Box<dyn QuantizedBlocks> {
        Box::new(quantize_lhs(xs, k, k.div_ceil(QK_K)))
    }

    fn matmul_rows(
        &self,
        k: usize,
        lhs: &(dyn std::any::Any + Send + Sync),
        lhs_rows: std::ops::Range<usize>,
        first: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let Some(lhs) = lhs.downcast_ref::<Vec<BlockQ8K>>() else {
            crate::bail!("matmul_rows: the activation was not quantized for a Q4_K weight")
        };
        let kb = self.kb;
        let rows = lhs_rows.len();
        if k != kb * QK_K
            || rows == 0
            || lhs_rows.end * kb > lhs.len()
            || !dst.len().is_multiple_of(rows)
            || !first.is_multiple_of(4)
            || !(dst.len() / rows).is_multiple_of(4)
            || first + dst.len() / rows > self.rows
        {
            crate::bail!(
                "repacked matmul_rows: rows {lhs_rows:?} of {} blocks against weight rows {first}..{} of {} ({k} wide)",
                lhs.len(),
                first + dst.len() / rows.max(1),
                self.rows
            )
        }
        let ys = &lhs[lhs_rows.start * kb..lhs_rows.end * kb];
        let sums = block_sums(ys);
        let width = dst.len() / rows;
        // Column-major: weight row first + j, activation row r at dst[j * rows + r].
        self.product(ys, &sums, rows, first, width, |r, j, v| dst[j * rows + r] = v);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        }
    }

    fn weight(rows: usize, k: usize, seed: u64) -> (Vec<f32>, Vec<BlockQ4K>) {
        let mut r = xorshift(seed);
        let f: Vec<f32> = (0..rows * k).map(|_| r() * 0.05).collect();
        let mut q = vec![BlockQ4K::zeros(); rows * k / QK_K];
        for (o, i) in q.chunks_mut(k / QK_K).zip(f.chunks(k)) {
            BlockQ4K::from_float(i, o);
        }
        (f, q)
    }

    fn bytes_of(b: &[BlockQ4K]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b)) }
    }

    #[test]
    fn a_repacked_weight_gives_back_its_plain_bytes_exactly() {
        let (_, q) = weight(12, 512, 7);
        let r = RepackedQ4K::new(12, 2, &q);
        assert_eq!(bytes_of(&unrepack_q4k(2, &r.blocks)), bytes_of(&q));
        assert_eq!(r.bytes().as_ref(), bytes_of(&q));
        let rows = r.rows_bytes(2 * 144, &mut [5usize, 0, 11].into_iter()).unwrap();
        let want: Vec<u8> = [5usize, 0, 11].iter().flat_map(|&i| bytes_of(&q[i * 2..(i + 1) * 2]).to_vec()).collect();
        assert_eq!(rows, want);
        let CpuStorage::F32(d) = r.dequantize(12 * 512).unwrap() else { panic!() };
        let mut want = vec![0f32; 12 * 512];
        BlockQ4K::to_float(&q, &mut want);
        assert_eq!(d, want);
    }

    /// Repacked parts joined group by group (`QTensor::rows_joined`) are the plain parts'
    /// rows one after another, and multiply as a repack of those rows does.
    #[test]
    fn repacked_parts_join_as_their_plain_rows_do() {
        let k = 512;
        let (_, a) = weight(8, k, 21);
        let (_, b) = weight(12, k, 22);
        let (ra, rb) = (RepackedQ4K::new(8, 2, &a), RepackedQ4K::new(12, 2, &b));
        let j = RepackedQ4K::joined(&[&ra, &rb]).unwrap();
        let plain: Vec<BlockQ4K> = a.iter().chain(&b).cloned().collect();
        assert_eq!(j.bytes().as_ref(), bytes_of(&plain));
        let whole = RepackedQ4K::new(20, 2, &plain);
        let lhs: Vec<f32> = (0..3 * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let (mut got, mut want) = (vec![0f32; 3 * 20], vec![0f32; 3 * 20]);
        j.matmul_t((3, k, 20), &lhs, &mut got).unwrap();
        whole.matmul_t((3, k, 20), &lhs, &mut want).unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let rows_of_four = RepackedQ4K::new(4, 2, &a[..8]);
        assert!(RepackedQ4K::joined(&[&rows_of_four, &RepackedQ4K::new(4, 4, &weight(4, 1024, 3).1)]).is_err());
    }

    /// The kernel agrees with the plain one to rounding, and one activation row and several
    /// give the SAME bits for each output.
    #[test]
    fn a_repacked_product_matches_the_plain_one_and_is_the_same_bits_at_every_width() {
        // An even and an odd number of groups.
        for n in [24usize, 28] {
            same_bits_at_every_width(n);
        }
    }

    fn same_bits_at_every_width(n: usize) {
        let k = 1024;
        let (_, q) = weight(n, k, 11);
        let r = RepackedQ4K::new(n, k / QK_K, &q);
        let mut rnd = xorshift(3);
        for m in [1usize, 2, 3, 5, 8, 9, 17, 130] {
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let mut plain = vec![0f32; m * n];
            super::super::k_quants::matmul((m, k, n), &lhs, &q, &mut plain).unwrap();
            let mut got = vec![0f32; m * n];
            r.matmul_t((m, k, n), &lhs, &mut got).unwrap();
            let scale = plain.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (a, b) in plain.iter().zip(&got) {
                assert!((a - b).abs() <= 1e-5 * scale, "m={m}: plain {a} repacked {b}");
            }
            // Row by row, one activation row at a time: the same bits.
            for row in 0..m {
                let mut one = vec![0f32; n];
                r.matmul_t((1, k, n), &lhs[row * k..(row + 1) * k], &mut one).unwrap();
                assert_eq!(
                    one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    got[row * n..(row + 1) * n].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n={n} m={m} row {row}"
                );
            }
            // The scalar reference over the same layout and sums: the kernel's arithmetic.
            let ys = quantize_lhs(&lhs, k, k / QK_K);
            let sums = block_sums(&ys);
            let mut out = [[0f32; 4]; 1];
            dot_scalar::<1>(r.group(1), [&ys[..k / QK_K]], [&sums[..k / QK_K]], &mut out);
            for kk in 0..4 {
                assert!((out[0][kk] - got[4 + kk]).abs() <= 1e-5 * scale, "m={m}: scalar {} kernel {}", out[0][kk], got[4 + kk]);
            }
        }
    }

    /// `matmul_rows` (the experts' path) gives `matmul_t`'s bits, column-major.
    #[test]
    fn repacked_matmul_rows_is_matmul_t_column_major() {
        let (k, n, m) = (512, 16, 11);
        let (_, q) = weight(n, k, 5);
        let r = RepackedQ4K::new(n, k / QK_K, &q);
        let mut rnd = xorshift(9);
        let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let mut want = vec![0f32; m * n];
        r.matmul_t((m, k, n), &lhs, &mut want).unwrap();
        let qrows = r.quantize_rows(&lhs, k);
        let (first, width, rows) = (4usize, 8usize, 2..9usize);
        let mut dst = vec![0f32; width * rows.len()];
        r.matmul_rows(k, qrows.as_any(), rows.clone(), first, &mut dst).unwrap();
        for j in 0..width {
            for (i, row) in rows.clone().enumerate() {
                assert_eq!(dst[j * rows.len() + i].to_bits(), want[row * n + first + j].to_bits());
            }
        }
    }
}
