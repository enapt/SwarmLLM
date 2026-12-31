use super::k_quants::{
    e8m0_to_f32_half, BlockIq4Nl, BlockIq4Xs, BlockMxfp4, BlockNvfp4, BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0,
    BlockQ4_1, BlockQ5K, BlockQ5_0, BlockQ5_1, BlockQ6K, BlockQ8K, BlockQ8_0, BlockQ8_1,
    IQ4NL_VALUES, MXFP4_VALUES, QK8_0, QK_K, QK_NVFP4, UE4M3_HALF,
};
use byteorder::{ByteOrder, LittleEndian};

#[allow(unused_imports)]
#[cfg(target_arch = "arm")]
use core::arch::arm::*;

#[allow(unused_imports)]
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Sixteen int8 products, summed four to a lane.
///
/// SwarmLLM patch (2026-11-29): with `dotprod` this is ONE `SDOT` instruction
/// where upstream emulated it with five (two widening multiplies, two pairwise
/// widening adds and an add) on every chip. Every Apple Silicon chip has it and
/// the `aarch64-apple-darwin` target turns it on, so the macOS build takes it;
/// a target without it keeps the emulation below.
///
/// Prior art: llama.cpp's `ggml_vdotq_s32` (`ggml-cpu-impl.h`) is the
/// `vdotq_s32` intrinsic under `__ARM_FEATURE_DOTPROD` and this same emulation
/// otherwise. Written as `asm!` because the intrinsic is stable only from Rust
/// 1.98, past this project's minimum.
///
/// The two put a product in different LANES — SDOT sums bytes 4i..4i+3 into
/// lane i, the emulation bytes 2i, 2i+1, 8+2i and 9+2i — so they agree on the
/// SUM of the four lanes, not on each one. Every k-quant kernel below sums the
/// lanes to one integer (`vaddvq_s32`) before a scale touches them, so its
/// result is the same bits either way (`sdot_sums_its_lanes_as_the_emulation_does`).
/// `vec_dot_q4_0_q8_0` and `vec_dot_q8_0_q8_0` turn each lane to f32 and
/// accumulate the lanes apart, so theirs may differ in the last bits, as
/// llama.cpp's do between a chip with SDOT and one without.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
pub(crate) unsafe fn vdotq_s32(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = vdupq_n_s32(0);
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// [`vdotq_s32`] on a chip without `dotprod`: upstream's emulation.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "dotprod"))))]
#[inline(always)]
unsafe fn vdotq_s32_emulated(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
#[inline(always)]
pub(crate) unsafe fn vdotq_s32(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    vdotq_s32_emulated(a, b)
}

/// SwarmLLM patch (2026-11-30): Q4_0, Q5_0, Q4_1, Q5_1, IQ4_NL and MXFP4 — the
/// formats of 32 values a block — through ONE NEON pass ([`dot_32_value_rows`]),
/// one row and several. Q5_0, Q4_1, Q5_1, IQ4_NL and MXFP4 (gpt-oss's experts)
/// had no ARM kernel at all: a Mac multiplied them in candle's scalar loop, and llama.cpp writes them wherever a row is
/// too narrow for a k-quant (a length not a multiple of 256: Q4_K → Q5_0, Q5_K
/// → Q5_1), so a Q4_K_M 0.5B drafter is 44% Q5_0 by bytes. Q4_0 had a one-row
/// kernel and no several-row one; its one-row answer is the pass at one row,
/// the same operations in the same order as before, so the same bits.
///
/// Prior art: llama.cpp's `ggml_vec_dot_q5_0_q8_0` / `_q4_1_q8_1` /
/// `_q5_1_q8_1` / `_iq4_nl_q8_0` / `_mxfp4_q8_0` (`ggml-cpu/arch/arm/quants.c`):
/// nibbles split with a mask and a shift, the fifth bit added or the level
/// looked up (`vqtbl1q_s8`), two `vdotq_s32` a block, the sum scaled by d·d,
/// and `m · s` summed apart for a format with a minimum. Theirs takes the
/// fifth bits from a 256-entry table of eight bytes; here they come from
/// `vtstq_u8` against each lane's bit ([`fifth_bits`]), with no table to keep
/// in cache. Theirs runs two blocks in two accumulators; here a row keeps one,
/// so several rows are each the one-row kernel's operations in its order.
trait Block32 {
    /// The activation block it is multiplied by.
    type Act: Act32;
    /// Whether the format has a minimum (`m`), whose `m · s` a block adds.
    const HAS_MIN: bool;
    /// The 32 values as signed bytes: the first 16, then the last 16.
    ///
    /// # Safety
    /// NEON must be present (it is on every aarch64 target).
    unsafe fn values(&self) -> (int8x16_t, int8x16_t);
    /// The block's scale `d`.
    fn scale(&self) -> f32;
    /// `m · s` for a format with a minimum; never read for one without.
    fn min_times_sum(&self, _y: &Self::Act) -> f32 {
        0.0
    }
}

/// An activation block of 32 int8 values and its scale.
trait Act32 {
    fn values(&self) -> &[i8; 32];
    fn scale(&self) -> f32;
}

impl Act32 for BlockQ8_0 {
    #[inline(always)]
    fn values(&self) -> &[i8; 32] {
        &self.qs
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
}

impl Act32 for BlockQ8_1 {
    #[inline(always)]
    fn values(&self) -> &[i8; 32] {
        &self.qs
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
}

/// A block's 16 bytes of nibbles as its first 16 values (low nibbles) and its
/// last 16 (high nibbles), unsigned.
#[inline(always)]
unsafe fn nibbles(qs: &[u8; 16]) -> (uint8x16_t, uint8x16_t) {
    let v = vld1q_u8(qs.as_ptr());
    (vandq_u8(v, vdupq_n_u8(0x0F)), vshrq_n_u8(v, 4))
}

/// The fifth bit of each value as 16 (or 0): value j < 16 takes bit j of the
/// little-endian `qh`, value 16 + j takes bit 16 + j — the scalar loop's
/// `xh_0` and `xh_1`.
#[inline(always)]
unsafe fn fifth_bits(qh: &[u8; 4]) -> (uint8x16_t, uint8x16_t) {
    const LANE_BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit = vld1q_u8(LANE_BIT.as_ptr());
    let sixteen = vdupq_n_u8(0x10);
    let first = vcombine_u8(vdup_n_u8(qh[0]), vdup_n_u8(qh[1]));
    let last = vcombine_u8(vdup_n_u8(qh[2]), vdup_n_u8(qh[3]));
    (
        vandq_u8(vtstq_u8(first, bit), sixteen),
        vandq_u8(vtstq_u8(last, bit), sixteen),
    )
}

impl Block32 for BlockQ4_0 {
    type Act = BlockQ8_0;
    const HAS_MIN: bool = false;
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        let (l, h) = nibbles(&self.qs);
        let eight = vdupq_n_s8(8);
        (
            vsubq_s8(vreinterpretq_s8_u8(l), eight),
            vsubq_s8(vreinterpretq_s8_u8(h), eight),
        )
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
}

impl Block32 for BlockQ5_0 {
    type Act = BlockQ8_0;
    const HAS_MIN: bool = false;
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        let (l, h) = nibbles(&self.qs);
        let (bl, bh) = fifth_bits(&self.qh);
        let sixteen = vdupq_n_s8(16);
        (
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l, bl)), sixteen),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(h, bh)), sixteen),
        )
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
}

impl Block32 for BlockQ4_1 {
    type Act = BlockQ8_1;
    const HAS_MIN: bool = true;
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        let (l, h) = nibbles(&self.qs);
        (vreinterpretq_s8_u8(l), vreinterpretq_s8_u8(h))
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
    #[inline(always)]
    fn min_times_sum(&self, y: &BlockQ8_1) -> f32 {
        self.m.to_f32() * y.s.to_f32()
    }
}

impl Block32 for BlockQ5_1 {
    type Act = BlockQ8_1;
    const HAS_MIN: bool = true;
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        let (l, h) = nibbles(&self.qs);
        let (bl, bh) = fifth_bits(&self.qh);
        (
            vreinterpretq_s8_u8(vorrq_u8(l, bl)),
            vreinterpretq_s8_u8(vorrq_u8(h, bh)),
        )
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
    #[inline(always)]
    fn min_times_sum(&self, y: &BlockQ8_1) -> f32 {
        self.m.to_f32() * y.s.to_f32()
    }
}

/// A 4-bit block whose nibbles index a table of 16 levels: each half's levels
/// looked up in one `vqtbl1q_s8`.
#[inline(always)]
unsafe fn levels(qs: &[u8; 16], table: &[i8; 16]) -> (int8x16_t, int8x16_t) {
    let (l, h) = nibbles(qs);
    let t = vld1q_s8(table.as_ptr());
    (vqtbl1q_s8(t, l), vqtbl1q_s8(t, h))
}

impl Block32 for BlockIq4Nl {
    type Act = BlockQ8_0;
    const HAS_MIN: bool = false;
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        levels(&self.qs, &IQ4NL_VALUES)
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }
}

impl Block32 for BlockMxfp4 {
    type Act = BlockQ8_0;
    const HAS_MIN: bool = false;
    /// The doubled E2M1 levels; [`Block32::scale`] is half the block's scale
    /// to match, as in the scalar loop.
    #[inline(always)]
    unsafe fn values(&self) -> (int8x16_t, int8x16_t) {
        levels(&self.qs, &MXFP4_VALUES)
    }
    #[inline(always)]
    fn scale(&self) -> f32 {
        e8m0_to_f32_half(self.e)
    }
}

/// `R` activation rows against one column of 32-value blocks, the column's
/// values unpacked once a block. Each row keeps its own accumulator (and its
/// own `m · s` sum), and at `R` = 1 this IS the one-row kernel, so a row's
/// answer is the same bits in a pass of any width.
#[inline(always)]
unsafe fn dot_32_value_rows<B: Block32, const R: usize>(
    xs: &[B],
    ys: &[B::Act],
    kb: usize,
    out: &mut [f32],
) {
    let mut sumv = [vdupq_n_f32(0.0f32); R];
    let mut summs = [0.0f32; R];
    for (i, x) in xs.iter().enumerate() {
        let (x_l, x_h) = x.values();
        let x_d = x.scale();
        for (r, (sum, ms)) in sumv.iter_mut().zip(summs.iter_mut()).enumerate() {
            let y = &ys[r * kb + i];
            let q = y.values().as_ptr();
            let p_l = vdotq_s32(x_l, vld1q_s8(q));
            let p_h = vdotq_s32(x_h, vld1q_s8(q.add(16)));
            *sum = vmlaq_n_f32(*sum, vcvtq_f32_s32(vaddq_s32(p_l, p_h)), x_d * y.scale());
            if B::HAS_MIN {
                *ms += x.min_times_sum(y);
            }
        }
    }
    for ((o, sum), ms) in out.iter_mut().zip(sumv).zip(summs) {
        *o = if B::HAS_MIN {
            vaddvq_f32(sum) + ms
        } else {
            vaddvq_f32(sum)
        };
    }
}

/// One row of a 32-value format: [`dot_32_value_rows`] at one row.
#[inline(always)]
fn one_row_of_32_values<B: Block32>(n: usize, xs: &[B], ys: &[B::Act]) -> f32 {
    debug_assert!(n.is_multiple_of(QK8_0), "{n} is not divisible by {QK8_0}");
    let nb = n / QK8_0;
    let mut out = [0.0f32];
    unsafe { dot_32_value_rows::<B, 1>(&xs[..nb], &ys[..nb], nb, &mut out) };
    out[0]
}

/// `rows` rows of a 32-value format: four a pass, a tail of two or three in
/// one pass, a lone row through the one-row kernel.
#[inline(always)]
fn rows_of_32_values<B: Block32>(n: usize, xs: &[B], ys: &[B::Act], rows: usize, out: &mut [f32]) {
    let kb = xs.len();
    debug_assert!(n.is_multiple_of(QK8_0), "{n} is not divisible by {QK8_0}");
    debug_assert_eq!(kb, n / QK8_0, "blocks of a row");
    debug_assert_eq!(ys.len(), rows * kb, "rows × blocks");
    debug_assert!(out.len() >= rows);
    const R: usize = 4;
    let mut r0 = 0;
    while r0 + R <= rows {
        let (ys, out) = (&ys[r0 * kb..(r0 + R) * kb], &mut out[r0..r0 + R]);
        unsafe { dot_32_value_rows::<B, R>(xs, ys, kb, out) };
        r0 += R;
    }
    let (ys, out) = (&ys[r0 * kb..rows * kb], &mut out[r0..rows]);
    match rows - r0 {
        3 => unsafe { dot_32_value_rows::<B, 3>(xs, ys, kb, out) },
        2 => unsafe { dot_32_value_rows::<B, 2>(xs, ys, kb, out) },
        1 => out[0] = one_row_of_32_values(n, xs, ys),
        _ => {}
    }
}

#[inline(always)]
pub(crate) fn vec_dot_q4_0_q8_0(n: usize, xs: &[BlockQ4_0], ys: &[BlockQ8_0]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_q4_0_q8_0(
    n: usize,
    xs: &[BlockQ4_0],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

#[inline(always)]
pub(crate) fn vec_dot_q5_0_q8_0(n: usize, xs: &[BlockQ5_0], ys: &[BlockQ8_0]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_q5_0_q8_0(
    n: usize,
    xs: &[BlockQ5_0],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

#[inline(always)]
pub(crate) fn vec_dot_q4_1_q8_1(n: usize, xs: &[BlockQ4_1], ys: &[BlockQ8_1]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_q4_1_q8_1(
    n: usize,
    xs: &[BlockQ4_1],
    ys: &[BlockQ8_1],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

#[inline(always)]
pub(crate) fn vec_dot_iq4_nl_q8_0(n: usize, xs: &[BlockIq4Nl], ys: &[BlockQ8_0]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_iq4_nl_q8_0(
    n: usize,
    xs: &[BlockIq4Nl],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

#[inline(always)]
pub(crate) fn vec_dot_mxfp4_q8_0(n: usize, xs: &[BlockMxfp4], ys: &[BlockQ8_0]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_mxfp4_q8_0(
    n: usize,
    xs: &[BlockMxfp4],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

/// SwarmLLM patch: NVFP4 against Q8_0 on NEON. A block is four runs of 16, each
/// with its own scale, over two activation blocks; a run's low nibbles are its
/// values 0-7, its high ones 8-15 (llama.cpp's `ggml_vec_dot_nvfp4_q8_0`,
/// `ggml-cpu/arch/arm/quants.c`: the levels looked up, one dot product a run,
/// the run's sum by its two scales).
#[inline(always)]
pub(crate) fn vec_dot_nvfp4_q8_0(n: usize, xs: &[BlockNvfp4], ys: &[BlockQ8_0]) -> f32 {
    let mut out = [0f32];
    unsafe { nvfp4_rows::<1>(n, xs, ys, &mut out) };
    out[0]
}

/// [`vec_dot_nvfp4_q8_0`] of several rows, four a pass.
pub(crate) fn vec_dot_rows_nvfp4_q8_0(
    n: usize,
    xs: &[BlockNvfp4],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    let kb = n / QK8_0;
    let mut r = 0;
    while r + 4 <= rows {
        unsafe { nvfp4_rows::<4>(n, xs, &ys[r * kb..], &mut out[r..]) };
        r += 4;
    }
    while r < rows {
        unsafe { nvfp4_rows::<1>(n, xs, &ys[r * kb..], &mut out[r..]) };
        r += 1;
    }
}

#[inline(always)]
unsafe fn nvfp4_rows<const R: usize>(
    n: usize,
    xs: &[BlockNvfp4],
    ys: &[BlockQ8_0],
    out: &mut [f32],
) {
    let kb = n / QK8_0;
    assert!(
        n.is_multiple_of(QK_NVFP4) && xs.len() * 2 >= kb && ys.len() >= R * kb && out.len() >= R,
        "nvfp4: {n} values, {} blocks, {} activation blocks",
        xs.len(),
        ys.len()
    );
    let mut acc = [vdupq_n_f32(0.0); R];
    for (ib, x) in xs[..kb / 2].iter().enumerate() {
        for half in 0..2 {
            // Two runs: bytes 0-7 the first's, 8-15 the second's.
            let (low, high) = levels(&x.qs[16 * half..16 * half + 16], &MXFP4_VALUES);
            let first = vcombine_s8(vget_low_s8(low), vget_low_s8(high));
            let second = vcombine_s8(vget_high_s8(low), vget_high_s8(high));
            let d0 = UE4M3_HALF[x.d[2 * half] as usize];
            let d1 = UE4M3_HALF[x.d[2 * half + 1] as usize];
            for (r, acc) in acc.iter_mut().enumerate() {
                let y = ys.get_unchecked(r * kb + 2 * ib + half);
                let q = y.qs.as_ptr();
                let yd = y.d.to_f32();
                let p0 = vcvtq_f32_s32(vdotq_s32(first, vld1q_s8(q)));
                let p1 = vcvtq_f32_s32(vdotq_s32(second, vld1q_s8(q.add(16))));
                *acc = vmlaq_n_f32(*acc, p0, d0 * yd);
                *acc = vmlaq_n_f32(*acc, p1, d1 * yd);
            }
        }
    }
    for (o, acc) in out.iter_mut().zip(acc) {
        *o = vaddvq_f32(acc);
    }
}

/// SwarmLLM patch (2026-11-30): one IQ4_XS column against `rows` Q8_K rows. A
/// Mac multiplied IQ4_XS in candle's scalar loop. llama.cpp's
/// `ggml_vec_dot_iq4_xs_q8_K` (`ggml-cpu/arch/arm/quants.c`): each 32-value
/// run's levels looked up with `vqtbl1q_s8`, two `vdotq_s32`, the lanes summed
/// and times the run's 6-bit scale — all in integers until the block's one
/// `d · y.d · sum`. The block's levels and scales are read once for up to four
/// rows; a row's operations are the one-row kernel's (the pass at one row), in
/// its order, so several rows are each the same bits.
#[inline(always)]
unsafe fn dot_iq4_xs_q8k_rows<const R: usize>(
    xs: &[BlockIq4Xs],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    let table = vld1q_s8(IQ4NL_VALUES.as_ptr());
    let m4b = vdupq_n_u8(0x0F);
    let mut sumf = [0.0f32; R];
    for (i, x) in xs.iter().enumerate() {
        let mut scale = [0i32; QK_K / 32];
        let mut h = x.scales_h;
        for (ib, pair) in scale.chunks_exact_mut(2).enumerate() {
            let l = x.scales_l[ib];
            pair[0] = ((l & 0x0F) as i32 | ((h << 4) & 0x30) as i32) - 32;
            pair[1] = ((l >> 4) as i32 | ((h << 2) & 0x30) as i32) - 32;
            h >>= 4;
        }
        let mut level = [[vdupq_n_s8(0); 2]; QK_K / 32];
        for (run, v) in level.iter_mut().enumerate() {
            let q = vld1q_u8(x.qs.as_ptr().add(16 * run));
            *v = [
                vqtbl1q_s8(table, vandq_u8(q, m4b)),
                vqtbl1q_s8(table, vshrq_n_u8(q, 4)),
            ];
        }
        let x_d = x.d.to_f32();
        for (r, sum) in sumf.iter_mut().enumerate() {
            let y = &ys[r * kb + i];
            let q8 = y.qs.as_ptr();
            let mut sumi = 0i32;
            for (run, (v, ls)) in level.iter().zip(scale).enumerate() {
                let p = vaddq_s32(
                    vdotq_s32(v[0], vld1q_s8(q8.add(32 * run))),
                    vdotq_s32(v[1], vld1q_s8(q8.add(32 * run + 16))),
                );
                sumi += vaddvq_s32(p) * ls;
            }
            *sum += x_d * y.d * sumi as f32;
        }
    }
    out[..R].copy_from_slice(&sumf);
}

#[inline(always)]
pub(crate) fn vec_dot_iq4_xs_q8k(n: usize, xs: &[BlockIq4Xs], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(n.is_multiple_of(QK_K), "{n} is not divisible by {QK_K}");
    let nb = n / QK_K;
    let mut out = [0.0f32];
    unsafe { dot_iq4_xs_q8k_rows::<1>(&xs[..nb], &ys[..nb], nb, &mut out) };
    out[0]
}

#[inline(always)]
pub(crate) fn vec_dot_rows_iq4_xs_q8k(
    n: usize,
    xs: &[BlockIq4Xs],
    ys: &[BlockQ8K],
    rows: usize,
    out: &mut [f32],
) {
    let kb = xs.len();
    debug_assert!(n.is_multiple_of(QK_K), "{n} is not divisible by {QK_K}");
    debug_assert_eq!(kb, n / QK_K, "blocks of a row");
    debug_assert_eq!(ys.len(), rows * kb, "rows × blocks");
    debug_assert!(out.len() >= rows);
    const R: usize = 4;
    let mut r0 = 0;
    while r0 + R <= rows {
        let (ys, out) = (&ys[r0 * kb..(r0 + R) * kb], &mut out[r0..r0 + R]);
        unsafe { dot_iq4_xs_q8k_rows::<R>(xs, ys, kb, out) };
        r0 += R;
    }
    let (ys, out) = (&ys[r0 * kb..rows * kb], &mut out[r0..rows]);
    match rows - r0 {
        3 => unsafe { dot_iq4_xs_q8k_rows::<3>(xs, ys, kb, out) },
        2 => unsafe { dot_iq4_xs_q8k_rows::<2>(xs, ys, kb, out) },
        1 => out[0] = vec_dot_iq4_xs_q8k(n, xs, ys),
        _ => {}
    }
}

#[inline(always)]
pub(crate) fn vec_dot_q5_1_q8_1(n: usize, xs: &[BlockQ5_1], ys: &[BlockQ8_1]) -> f32 {
    one_row_of_32_values(n, xs, ys)
}

#[inline(always)]
pub(crate) fn vec_dot_rows_q5_1_q8_1(
    n: usize,
    xs: &[BlockQ5_1],
    ys: &[BlockQ8_1],
    rows: usize,
    out: &mut [f32],
) {
    rows_of_32_values(n, xs, ys, rows, out)
}

/// SwarmLLM patch (2026-11-30): each block's 32-value dot is taken WHOLE as an
/// int (exact: at most 32 · 127² < 2²⁴, so its float is exact too) and added
/// to one float sum, `sum += isum · (x.d · y.d)` a block in order — upstream
/// kept four float lanes of 8-value partial dots and summed them at the end.
/// That is the arithmetic an `SMMLA` tile gives each of its four outputs, so
/// the i8mm two-column kernel ([`vec_dot_rows2_q8_0_q8_0`]), the several-row
/// kernel ([`vec_dot_rows_q8_0_q8_0`]) and this one agree bit for bit — a
/// check's rows and a decode step's must, or a speculated reply differs from
/// one that is not. llama.cpp's i8mm branch of `ggml_vec_dot_q8_0_q8_0`
/// (`ggml-cpu/arch/arm/quants.c`) scales the same exact block ints. Kept in
/// lock-step with both: change one, change all three.
#[inline(always)]
pub(crate) fn vec_dot_q8_0_q8_0(n: usize, xs: &[BlockQ8_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    let nb = n / QK8_0;
    let mut sumf = 0f32;
    for (x, y) in xs[..nb].iter().zip(&ys[..nb]) {
        // SAFETY: each block holds 32 values; the loads read 16 at a time.
        let isum = unsafe {
            let p0 = vdotq_s32(vld1q_s8(x.qs.as_ptr()), vld1q_s8(y.qs.as_ptr()));
            let p1 = vdotq_s32(
                vld1q_s8(x.qs.as_ptr().add(16)),
                vld1q_s8(y.qs.as_ptr().add(16)),
            );
            vaddvq_s32(vaddq_s32(p0, p1))
        };
        sumf += isum as f32 * (x.d.to_f32() * y.d.to_f32());
    }
    sumf
}

/// SwarmLLM patch (2026-11-30): `rows` activation rows against one Q8_0
/// column — [`vec_dot_q8_0_q8_0`] for each, each weight block's 32 values and
/// its scale loaded ONCE a block and shared, as `avx::vec_dot_rows_q8_0_q8_0`
/// does on x86. A Mac multiplied a Q8_0 model's prompts, checks and a drafter's
/// tree levels through the one-row loop. Four rows a pass, a tail of two or
/// three in one pass, a lone row through the one-row kernel. Every row keeps
/// its own accumulator and sees the one-row kernel's operations in its order,
/// so each output is the same bits
/// (`multi_row_kernels_are_bit_identical_to_the_per_row_ordering`, run on CI's
/// Apple Silicon job; `SWARMLLM_QMATMUL_ROWS=per-row` is the A/B). Kept in
/// lock-step with [`vec_dot_q8_0_q8_0`]: change one, change both.
#[inline(always)]
pub(crate) fn vec_dot_rows_q8_0_q8_0(
    n: usize,
    xs: &[BlockQ8_0],
    ys: &[BlockQ8_0],
    rows: usize,
    out: &mut [f32],
) {
    let kb = xs.len();
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_rows_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    debug_assert_eq!(kb, n / QK8_0, "vec_dot_rows_q8_0_q8_0: blocks of a row");
    debug_assert_eq!(ys.len(), rows * kb, "vec_dot_rows_q8_0_q8_0: rows × blocks");
    debug_assert!(out.len() >= rows);
    const R: usize = 4;
    let mut r0 = 0;
    while r0 + R <= rows {
        let (ys, out) = (&ys[r0 * kb..(r0 + R) * kb], &mut out[r0..r0 + R]);
        unsafe { dot_q8_0_q8_0_rows::<R>(xs, ys, kb, out) };
        r0 += R;
    }
    let (ys, out) = (&ys[r0 * kb..rows * kb], &mut out[r0..rows]);
    match rows - r0 {
        3 => unsafe { dot_q8_0_q8_0_rows::<3>(xs, ys, kb, out) },
        2 => unsafe { dot_q8_0_q8_0_rows::<2>(xs, ys, kb, out) },
        1 => out[0] = vec_dot_q8_0_q8_0(n, xs, ys),
        _ => {}
    }
}

/// `R` rows of [`vec_dot_q8_0_q8_0`] sharing one pass over the column.
#[inline(always)]
unsafe fn dot_q8_0_q8_0_rows<const R: usize>(
    xs: &[BlockQ8_0],
    ys: &[BlockQ8_0],
    kb: usize,
    out: &mut [f32],
) {
    let mut sumf = [0f32; R];
    for (i, x) in xs.iter().enumerate() {
        let x_0 = vld1q_s8(x.qs.as_ptr());
        let x_1 = vld1q_s8(x.qs.as_ptr().add(16));
        let x_d = x.d.to_f32();
        for (r, sum) in sumf.iter_mut().enumerate() {
            let y = &ys[r * kb + i];
            let p0 = vdotq_s32(x_0, vld1q_s8(y.qs.as_ptr()));
            let p1 = vdotq_s32(x_1, vld1q_s8(y.qs.as_ptr().add(16)));
            *sum += vaddvq_s32(vaddq_s32(p0, p1)) as f32 * (x_d * y.d.to_f32());
        }
    }
    out[..R].copy_from_slice(&sumf);
}

#[inline(always)]
pub(crate) fn vec_dot_q8k_q8k(n: usize, xs: &[BlockQ8K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q8k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    for (xs, ys) in xs.iter().zip(ys.iter()) {
        unsafe {
            let mut sum_i = vdupq_n_s32(0);
            let scale = xs.d * ys.d;
            let xs = xs.qs.as_ptr();
            let ys = ys.qs.as_ptr();
            for i in (0..QK_K).step_by(16) {
                let xs = vld1q_s8(xs.add(i));
                let ys = vld1q_s8(ys.add(i));
                let xy = vdotq_s32(xs, ys);
                sum_i = vaddq_s32(sum_i, xy)
            }
            sumf += vaddvq_s32(sum_i) as f32 * scale
        }
    }
    sumf
}

/// SwarmLLM patch (#559 residual 5): `BlockQ8K::from_float` four values at a
/// time, the SAME bits as its portable loop — the twin of `avx::quantize_row_q8k`
/// (whose comment says what each step keeps). Here: the largest magnitude is
/// kept by the scalar's own test, `m < |x|` (`vcgtq_f32`, false for any NaN) —
/// `vmaxq_f32` would propagate a NaN, and `vmaxnmq_f32` turns a SIGNALLING NaN
/// into a quiet one that wipes the lane's maximum so far; `vcvtaq_s32_f32`
/// rounds half AWAY from zero, as `f32::round`; a NaN product (always quiet) is
/// held to 127 by `vminnmq_f32` (as `f32::min`) and every value to [-128, 127]
/// before the conversion, as `as i8` saturates.
#[inline(always)]
pub fn quantize_row_q8k(xs: &[f32], ys: &mut [BlockQ8K], scale: f32) {
    unsafe {
        let top = vdupq_n_f32(127.0);
        let bottom = vdupq_n_f32(-128.0);
        for (i, y) in ys.iter_mut().enumerate() {
            let xs = &xs[i * QK_K..(i + 1) * QK_K];
            let x = xs.as_ptr();
            let mut m = vdupq_n_f32(0.0);
            for c in 0..QK_K / 4 {
                let a = vabsq_f32(vld1q_f32(x.add(4 * c)));
                m = vbslq_f32(vcgtq_f32(a, m), a, m);
            }
            let amax = vmaxvq_f32(m);
            if amax == 0f32 {
                y.d = 0f32;
                y.qs.fill(0);
                continue;
            }
            let target = vdupq_n_f32(amax);
            let mut max = 0f32;
            for c in 0..QK_K / 4 {
                let hit = vceqq_f32(vabsq_f32(vld1q_f32(x.add(4 * c))), target);
                if vmaxvq_u32(hit) != 0 {
                    if let Some(&v) = xs[4 * c..4 * c + 4].iter().find(|v| v.abs() == amax) {
                        max = v;
                    }
                    break;
                }
            }
            let iscale = -scale / max;
            let vs = vdupq_n_f32(iscale);
            let q = |at: usize| {
                let v = vmulq_f32(vs, vld1q_f32(x.add(at)));
                vcvtaq_s32_f32(vmaxnmq_f32(vminnmq_f32(v, top), bottom))
            };
            let out = y.qs.as_mut_ptr();
            for g in 0..QK_K / 16 {
                let (a, b, c, d) = (q(16 * g), q(16 * g + 4), q(16 * g + 8), q(16 * g + 12));
                y.bsums[g] = vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d))) as i16;
                let lo = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
                let hi = vcombine_s16(vmovn_s32(c), vmovn_s32(d));
                vst1q_s8(out.add(16 * g), vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
            }
            y.d = 1.0 / iscale;
        }
    }
}

#[inline(always)]
pub(crate) fn vec_dot_q6k_q8k(n: usize, xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q6k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sum = 0f32;
    unsafe {
        let m4b = vdupq_n_u8(0xF);

        let mone = vdupq_n_u8(3);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d_all = x.d.to_f32();

            let mut q6 = x.ql.as_ptr();
            let mut qh = x.qh.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut scale = x.scales.as_ptr();

            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let scales = vld1q_s8(scale);
            let q6scales = int16x8x2_t(
                vmovl_s8(vget_low_s8(scales)),
                vmovl_s8(vget_high_s8(scales)),
            );

            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales.0)),
                    vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales.0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales.1)),
                    vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales.1)),
                ),
            );
            let isum_mins = vaddvq_s32(prod);

            let mut isum = 0i32;

            for _j in 0..QK_K / 128 {
                let qhbits = vld1q_u8_x2(qh);
                qh = qh.add(32);
                let q6bits = vld1q_u8_x4(q6);
                q6 = q6.add(64);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q6h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let shifted = vshrq_n_u8(qhbits.0, 2);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 2);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.0, m4b), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.1, m4b), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.2, m4b), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.3, m4b), q6h_3));

                let p0 = vdotq_s32(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);

                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let shifted = vshrq_n_u8(qhbits.0, 4);
                let q6h_0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.0, 6);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 6);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.0, 4), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.1, 4), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.2, 4), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.3, 4), q6h_3));

                let p0 = vdotq_s32(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);
            }
            sum += d_all * y.d * ((isum - 32 * isum_mins) as f32);
        }
    }
    sum
}

/// SwarmLLM patch (2026-11-29): `rows` activation rows against one Q6_K
/// column, the column's 256 six-bit values assembled ONCE a block and shared —
/// [`vec_dot_rows_q4k_q8k`]'s shape and contract for Q6_K (a Q4_K_M file's V
/// in half its layers, many FFN downs, the output head). Kept in lock-step
/// with [`vec_dot_q6k_q8k`]: change one, change both.
#[inline(always)]
pub(crate) fn vec_dot_rows_q6k_q8k(
    n: usize,
    xs: &[BlockQ6K],
    ys: &[BlockQ8K],
    rows: usize,
    out: &mut [f32],
) {
    let kb = xs.len();
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_rows_q6k_q8k: {n} is not divisible by {QK_K}"
    );
    debug_assert_eq!(ys.len(), rows * kb, "vec_dot_rows_q6k_q8k: rows × blocks");
    debug_assert!(out.len() >= rows);
    const R: usize = 4;
    let mut r0 = 0;
    while r0 + R <= rows {
        unsafe { dot_q6k_q8k_rows::<R>(xs, &ys[r0 * kb..(r0 + R) * kb], kb, &mut out[r0..r0 + R]) };
        r0 += R;
    }
    let (ys, out) = (&ys[r0 * kb..rows * kb], &mut out[r0..rows]);
    match rows - r0 {
        3 => unsafe { dot_q6k_q8k_rows::<3>(xs, ys, kb, out) },
        2 => unsafe { dot_q6k_q8k_rows::<2>(xs, ys, kb, out) },
        1 => out[0] = vec_dot_q6k_q8k(n, xs, ys),
        _ => {}
    }
}

/// A Q6_K block's 256 six-bit values as sixteen int8 vectors, in the order
/// [`vec_dot_q6k_q8k`] dots them: `vals[i]` meets activations `16i..16i + 16`
/// with scale `i`.
#[inline(always)]
unsafe fn q6k_values(x: &BlockQ6K) -> [int8x16_t; 16] {
    let m4b = vdupq_n_u8(0xF);
    let mone = vdupq_n_u8(3);
    // A value's two high bits, `shift` down in `qh`, moved up past its nibble.
    let high = |qh: uint8x16_t, shift: i32| -> uint8x16_t {
        let bits = match shift {
            0 => qh,
            2 => vshrq_n_u8(qh, 2),
            4 => vshrq_n_u8(qh, 4),
            _ => vshrq_n_u8(qh, 6),
        };
        vshlq_n_u8(vandq_u8(mone, bits), 4)
    };
    let mut vals = [vdupq_n_s8(0); 16];
    let (mut q6, mut qh) = (x.ql.as_ptr(), x.qh.as_ptr());
    for half in vals.chunks_exact_mut(8) {
        let qhbits = vld1q_u8_x2(qh);
        qh = qh.add(32);
        let q6bits = vld1q_u8_x4(q6);
        q6 = q6.add(64);
        let low = |b: uint8x16_t, h: uint8x16_t| vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b, m4b), h));
        let upper =
            |b: uint8x16_t, h: uint8x16_t| vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b, 4), h));
        half[0] = low(q6bits.0, high(qhbits.0, 0));
        half[1] = low(q6bits.1, high(qhbits.1, 0));
        half[2] = low(q6bits.2, high(qhbits.0, 2));
        half[3] = low(q6bits.3, high(qhbits.1, 2));
        half[4] = upper(q6bits.0, high(qhbits.0, 4));
        half[5] = upper(q6bits.1, high(qhbits.1, 4));
        half[6] = upper(q6bits.2, high(qhbits.0, 6));
        half[7] = upper(q6bits.3, high(qhbits.1, 6));
    }
    vals
}

/// `R` rows of [`vec_dot_q6k_q8k`] sharing one pass over the column.
#[inline(always)]
unsafe fn dot_q6k_q8k_rows<const R: usize>(
    xs: &[BlockQ6K],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    let mut sum = [0f32; R];
    for (i, x) in xs.iter().enumerate() {
        let d_all = x.d.to_f32();
        let scales = vld1q_s8(x.scales.as_ptr());
        let q6scales = int16x8x2_t(
            vmovl_s8(vget_low_s8(scales)),
            vmovl_s8(vget_high_s8(scales)),
        );
        let vals = q6k_values(x);
        // Each row's side, in the one-row kernel's order.
        for (r, sum) in sum.iter_mut().enumerate() {
            let y = &ys[r * kb + i];
            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales.0)),
                    vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales.0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales.1)),
                    vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales.1)),
                ),
            );
            let isum_mins = vaddvq_s32(prod);
            let mut isum = 0i32;
            let mut q8 = y.qs.as_ptr();
            for (g, v) in vals.chunks_exact(4).enumerate() {
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);
                let s = &x.scales[4 * g..4 * g + 4];
                let p0 = vdotq_s32(v[0], q8bytes.0);
                let p1 = vdotq_s32(v[1], q8bytes.1);
                isum += vaddvq_s32(p0) * s[0] as i32 + vaddvq_s32(p1) * s[1] as i32;
                let p2 = vdotq_s32(v[2], q8bytes.2);
                let p3 = vdotq_s32(v[3], q8bytes.3);
                isum += vaddvq_s32(p2) * s[2] as i32 + vaddvq_s32(p3) * s[3] as i32;
            }
            *sum += d_all * y.d * ((isum - 32 * isum_mins) as f32);
        }
    }
    out[..R].copy_from_slice(&sum);
}

#[inline(always)]
pub(crate) fn vec_dot_q5k_q8k(n: usize, xs: &[BlockQ5K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q5k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = y.d * x.dmin.to_f32();

            let q8sums = vpaddq_s16(
                vld1q_s16(y.bsums.as_ptr()),
                vld1q_s16(y.bsums.as_ptr().add(8)),
            );

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
            let mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            let sumi_mins = vaddvq_s32(prod);

            let mut scales = utmp.as_ptr() as *const u8;

            let mut q5 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(x.qh.as_ptr());

            let mut sumi = 0i32;

            for _j in 0..QK_K / 64 {
                let q5bits = vld1q_u8_x2(q5);
                q5 = q5.add(32);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q5h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q5h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let q5h_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.0), 3);
                let q5h_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.1), 3);
                qhbits.0 = vshrq_n_u8(qhbits.0, 2);
                qhbits.1 = vshrq_n_u8(qhbits.1, 2);

                let q5bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
                let q5bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
                let q5bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
                let q5bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

                let p0 = vdotq_s32(q5bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q5bytes_1, q8bytes.1);
                sumi += vaddvq_s32(vaddq_s32(p0, p1)) * *scales as i32;
                scales = scales.add(1);

                let p2 = vdotq_s32(q5bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q5bytes_3, q8bytes.3);
                sumi += vaddvq_s32(vaddq_s32(p2, p3)) * *scales as i32;
                scales = scales.add(1);
            }
            sumf += d * sumi as f32 - dmin * sumi_mins as f32;
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q4k_q8k(n: usize, xs: &[BlockQ4K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q4k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut scales = [0u8; 16];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = y.d * x.dmin.to_f32();

            let q8sums = vpaddq_s16(
                vld1q_s16(y.bsums.as_ptr()),
                vld1q_s16(y.bsums.as_ptr().add(8)),
            );

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            let mins8 = vld1_u32(
                [
                    utmp[1] & KMASK1,
                    ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
                ]
                .as_ptr(),
            );
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;

            let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            sumf -= dmin * vaddvq_s32(prod) as f32;

            LittleEndian::write_u32_into(&utmp, &mut scales);

            let mut q4 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;

            for j in 0..QK_K / 64 {
                let q4bits = vld1q_u8_x2(q4);
                q4 = q4.add(32);
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b)),
                    vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b)),
                );
                let p0 = vdotq_s32(q4bytes.0, q8bytes.0);
                let p1 = vdotq_s32(q4bytes.1, q8bytes.1);
                sumi1 += vaddvq_s32(vaddq_s32(p0, p1)) * scales[2 * j] as i32;

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4)),
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4)),
                );
                let p2 = vdotq_s32(q4bytes.0, q8bytes.0);
                let p3 = vdotq_s32(q4bytes.1, q8bytes.1);
                sumi2 += vaddvq_s32(vaddq_s32(p2, p3)) * scales[2 * j + 1] as i32;
            }
            sumf += d * (sumi1 + sumi2) as f32;
        }
    }
    sumf
}

/// SwarmLLM patch (2026-11-29): `rows` activation rows against one Q4_K
/// column — [`vec_dot_q4k_q8k`] for each, with the column's scales, mins and
/// nibbles unpacked ONCE a block and shared, as `avx::vec_dot_rows_q4k_q8k`
/// does on x86 (where the unpack was the larger half of the one-row kernel at
/// prompt sizes). A Mac read every prompt and checked every draft through the
/// one-row loop. Four rows a pass, a tail of two or three in one pass, a lone
/// row through the one-row kernel. Every row keeps its own accumulators and
/// sees the one-row kernel's operations in its order, so each output is the
/// same bits (`multi_row_kernels_are_bit_identical_to_the_per_row_ordering`,
/// run on CI's Apple Silicon job; `SWARMLLM_QMATMUL_ROWS=per-row` is the A/B).
/// Kept in lock-step with [`vec_dot_q4k_q8k`] and `vec_dot_rows2_q4k_q8k`:
/// change one, change all three.
#[inline(always)]
pub(crate) fn vec_dot_rows_q4k_q8k(
    n: usize,
    xs: &[BlockQ4K],
    ys: &[BlockQ8K],
    rows: usize,
    out: &mut [f32],
) {
    let kb = xs.len();
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_rows_q4k_q8k: {n} is not divisible by {QK_K}"
    );
    debug_assert_eq!(ys.len(), rows * kb, "vec_dot_rows_q4k_q8k: rows × blocks");
    debug_assert!(out.len() >= rows);
    const R: usize = 4;
    let mut r0 = 0;
    while r0 + R <= rows {
        unsafe { dot_q4k_q8k_rows::<R>(xs, &ys[r0 * kb..(r0 + R) * kb], kb, &mut out[r0..r0 + R]) };
        r0 += R;
    }
    let (ys, out) = (&ys[r0 * kb..rows * kb], &mut out[r0..rows]);
    match rows - r0 {
        3 => unsafe { dot_q4k_q8k_rows::<3>(xs, ys, kb, out) },
        2 => unsafe { dot_q4k_q8k_rows::<2>(xs, ys, kb, out) },
        1 => out[0] = vec_dot_q4k_q8k(n, xs, ys),
        _ => {}
    }
}

/// `R` rows of [`vec_dot_q4k_q8k`] sharing one pass over the column.
#[inline(always)]
unsafe fn dot_q4k_q8k_rows<const R: usize>(
    xs: &[BlockQ4K],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 4];
    let mut scales = [0u8; 16];
    let m4b = vdupq_n_u8(0xF);
    let mut sumf = [0f32; R];
    for (i, x) in xs.iter().enumerate() {
        // The column's side, once: its mins, its scales and its 256 values as
        // sixteen int8 vectors (each 64-value group's low nibbles, then high).
        LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);
        let mins8 = vld1_u32(
            [
                utmp[1] & KMASK1,
                ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
            ]
            .as_ptr(),
        );
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[0] &= KMASK1;
        let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        LittleEndian::write_u32_into(&utmp, &mut scales);
        let mut low = [[vdupq_n_s8(0); 2]; QK_K / 64];
        let mut high = [[vdupq_n_s8(0); 2]; QK_K / 64];
        let mut q4 = x.qs.as_ptr();
        for j in 0..QK_K / 64 {
            let q4bits = vld1q_u8_x2(q4);
            q4 = q4.add(32);
            low[j] = [
                vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b)),
                vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b)),
            ];
            high[j] = [
                vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4)),
            ];
        }
        let (x_d, x_dmin) = (x.d.to_f32(), x.dmin.to_f32());
        // Each row's side, in the one-row kernel's order.
        for (r, sumf) in sumf.iter_mut().enumerate() {
            let y = &ys[r * kb + i];
            let d = y.d * x_d;
            let dmin = y.d * x_dmin;
            let q8sums = vpaddq_s16(
                vld1q_s16(y.bsums.as_ptr()),
                vld1q_s16(y.bsums.as_ptr().add(8)),
            );
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            *sumf -= dmin * vaddvq_s32(prod) as f32;
            let mut q8 = y.qs.as_ptr();
            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;
            for j in 0..QK_K / 64 {
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let p0 = vdotq_s32(low[j][0], q8bytes.0);
                let p1 = vdotq_s32(low[j][1], q8bytes.1);
                sumi1 += vaddvq_s32(vaddq_s32(p0, p1)) * scales[2 * j] as i32;
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let p2 = vdotq_s32(high[j][0], q8bytes.0);
                let p3 = vdotq_s32(high[j][1], q8bytes.1);
                sumi2 += vaddvq_s32(vaddq_s32(p2, p3)) * scales[2 * j + 1] as i32;
            }
            *sumf += d * (sumi1 + sumi2) as f32;
        }
    }
    out[..R].copy_from_slice(&sumf);
}

/// SwarmLLM patch (2026-11-30): TWO Q4_K columns against `rows` activation
/// rows on a chip with `i8mm` (Apple M2 and later, the swarm's M4 Mac mini) —
/// one `SMMLA` multiplies 8 values of two weight columns by the same 8 of two
/// activation rows into all four sums at once, where the SDOT kernel above
/// needs two SDOTs and a lane sum (`ADDV`) for each column and row. A chip
/// without it (M1, CI's macos-15 runners, most ARM servers) takes
/// [`vec_dot_rows_q4k_q8k`] once per column, which is also the A/B inside one
/// binary: `SWARMLLM_QMATMUL_COLS=1`.
///
/// Every output is the same bits as [`vec_dot_q4k_q8k`] on its own column and
/// row (the `vec_dot_rows2` contract): a 32-value group's dot is one exact int
/// either way, its scale multiplies it as an int, the eight groups add as ints
/// (≤ 28 bits, nothing wraps), and each output's two float steps a superblock —
/// `sumf -= dmin · mins`, then `sumf += d · sumi` — run lane by lane in that
/// order, as a multiply and then a subtract or add, never fused.
///
/// Prior art: llama.cpp's `ggml_vec_dot_q4_K_q8_K` `nrc == 2` branch under
/// `__ARM_FEATURE_MATMUL_INT8` (`ggml-cpu/arch/arm/quants.c`): the weight and
/// activation pairs interleaved 8 bytes at a time with `vzip1q_s64` /
/// `vzip2q_s64`, `block_scale = {s0, s0, s1, s1}` on the int tile, the mins
/// from `bsums` outside it. Taken as is, except that llama.cpp interleaves the
/// weights again for every row pair and fuses its float steps (`vmlsq_f32`);
/// here a superblock's two columns are unpacked once for four row pairs, and
/// the float steps stay apart so the bits match the one-row kernel. It picks
/// i8mm at COMPILE time; the macOS build targets the M1, so here the chip is
/// asked at run time (`is_aarch64_feature_detected!`, cached by std).
/// `SMMLA` is `asm!` because `vmmlaq_s32` is still nightly-only.
/// Kept in lock-step with [`vec_dot_q4k_q8k`]: change one, change all three.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn vec_dot_rows2_q4k_q8k(
    n: usize,
    xs0: &[BlockQ4K],
    xs1: &[BlockQ4K],
    ys: &[BlockQ8K],
    rows: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    rows2_in_pairs(n, xs0, xs1, ys, rows, out0, out1)
}

/// SwarmLLM patch (2026-11-30): [`vec_dot_rows2_q4k_q8k`] for Q6_K — a Q4_K_M
/// file's output head, half its FFN downs and V. The same contract and the same
/// reason the bits hold: each 16-value group's dot is one exact int, scaled as
/// an int, the sixteen and the `32 · Σ bsums · scales` offset taken as ints
/// (≤ 28 bits), and each output's one float step a superblock —
/// `sum += (d · y.d) · isum` — runs lane by lane in that order. Prior art:
/// llama.cpp's `ggml_vec_dot_q6_K_q8_K` `nrc == 2` branch (`arch/arm/quants.c`):
/// two SMMLAs a 16-value group, `{s0, s0, s1, s1}` on the tile. Kept in
/// lock-step with [`vec_dot_q6k_q8k`]: change one, change all three.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn vec_dot_rows2_q6k_q8k(
    n: usize,
    xs0: &[BlockQ6K],
    xs1: &[BlockQ6K],
    ys: &[BlockQ8K],
    rows: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    rows2_in_pairs(n, xs0, xs1, ys, rows, out0, out1)
}

/// SwarmLLM patch (2026-11-30): [`vec_dot_rows2_q4k_q8k`] for Q8_0 — a Q8_0
/// file's every product, and the 0.5B drafters the swarm runs. Each block's
/// four `SMMLA`s give its exact 32-value dot for both columns and both rows
/// at once, scaled and added a block in order as [`vec_dot_q8_0_q8_0`] adds
/// its own, so every output is the same bits as that one-row kernel. Prior
/// art: llama.cpp's `ggml_vec_dot_q8_0_q8_0` `nrc == 2` branch under
/// `__ARM_FEATURE_MATMUL_INT8` (`ggml-cpu/arch/arm/quants.c`) — the pairs
/// interleaved with `vzip1q_s64` / `vzip2q_s64`, `{d00, d01, d10, d11}` on
/// the converted tile; here a block's two columns are interleaved once for four
/// row pairs.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn vec_dot_rows2_q8_0_q8_0(
    n: usize,
    xs0: &[BlockQ8_0],
    xs1: &[BlockQ8_0],
    ys: &[BlockQ8_0],
    rows: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    rows2_in_pairs(n, xs0, xs1, ys, rows, out0, out1)
}

/// A type with an i8mm two-column kernel — what [`rows2_in_pairs`] calls.
#[cfg(target_arch = "aarch64")]
trait PairTile: Sized {
    /// The activation block the type is multiplied with.
    type Act;
    /// Values a block.
    const BLOCK: usize;
    /// The type's SDOT kernel, one column against `rows` rows.
    fn rows(n: usize, xs: &[Self], ys: &[Self::Act], rows: usize, out: &mut [f32]);
    /// The type's one-row kernel.
    fn one_row(n: usize, xs: &[Self], ys: &[Self::Act]) -> f32;
    /// `P` row pairs against two columns: rows `2p` and `2p + 1` of `ys` into
    /// `out0[2p..2p + 2]` (column 0) and `out1[2p..2p + 2]` (column 1).
    ///
    /// # Safety
    /// The chip has `i8mm`.
    unsafe fn pairs<const P: usize>(
        xs0: &[Self],
        xs1: &[Self],
        ys: &[Self::Act],
        kb: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    );
}

#[cfg(target_arch = "aarch64")]
impl PairTile for BlockQ8_0 {
    type Act = BlockQ8_0;
    const BLOCK: usize = QK8_0;
    fn rows(n: usize, xs: &[Self], ys: &[BlockQ8_0], rows: usize, out: &mut [f32]) {
        vec_dot_rows_q8_0_q8_0(n, xs, ys, rows, out)
    }
    fn one_row(n: usize, xs: &[Self], ys: &[BlockQ8_0]) -> f32 {
        vec_dot_q8_0_q8_0(n, xs, ys)
    }
    #[inline(always)]
    unsafe fn pairs<const P: usize>(
        xs0: &[Self],
        xs1: &[Self],
        ys: &[BlockQ8_0],
        kb: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        dot_q8_0_pairs_i8mm::<P>(xs0, xs1, ys, kb, out0, out1)
    }
}

#[cfg(target_arch = "aarch64")]
impl PairTile for BlockQ4K {
    type Act = BlockQ8K;
    const BLOCK: usize = QK_K;
    fn rows(n: usize, xs: &[Self], ys: &[BlockQ8K], rows: usize, out: &mut [f32]) {
        vec_dot_rows_q4k_q8k(n, xs, ys, rows, out)
    }
    fn one_row(n: usize, xs: &[Self], ys: &[BlockQ8K]) -> f32 {
        vec_dot_q4k_q8k(n, xs, ys)
    }
    #[inline(always)]
    unsafe fn pairs<const P: usize>(
        xs0: &[Self],
        xs1: &[Self],
        ys: &[BlockQ8K],
        kb: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        dot_q4k_q8k_pairs_i8mm::<P>(xs0, xs1, ys, kb, out0, out1)
    }
}

#[cfg(target_arch = "aarch64")]
impl PairTile for BlockQ6K {
    type Act = BlockQ8K;
    const BLOCK: usize = QK_K;
    fn rows(n: usize, xs: &[Self], ys: &[BlockQ8K], rows: usize, out: &mut [f32]) {
        vec_dot_rows_q6k_q8k(n, xs, ys, rows, out)
    }
    fn one_row(n: usize, xs: &[Self], ys: &[BlockQ8K]) -> f32 {
        vec_dot_q6k_q8k(n, xs, ys)
    }
    #[inline(always)]
    unsafe fn pairs<const P: usize>(
        xs0: &[Self],
        xs1: &[Self],
        ys: &[BlockQ8K],
        kb: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        dot_q6k_q8k_pairs_i8mm::<P>(xs0, xs1, ys, kb, out0, out1)
    }
}

/// The two-column driver of the i8mm kernels: without i8mm the type's SDOT
/// kernel once per column; with it, four row pairs a pass (the columns'
/// unpacking shared by eight rows), a tail of one to three pairs, and an odd
/// last row through the one-row kernel for each column.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rows2_in_pairs<X: PairTile>(
    n: usize,
    xs0: &[X],
    xs1: &[X],
    ys: &[X::Act],
    rows: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        X::rows(n, xs0, ys, rows, out0);
        X::rows(n, xs1, ys, rows, out1);
        return;
    }
    let kb = xs0.len();
    debug_assert!(
        n.is_multiple_of(X::BLOCK),
        "rows2_in_pairs: {n} is not divisible by {}",
        X::BLOCK
    );
    debug_assert_eq!(xs1.len(), kb, "rows2_in_pairs: two columns of one length");
    debug_assert_eq!(ys.len(), rows * kb, "rows2_in_pairs: rows × blocks");
    debug_assert!(out0.len() >= rows && out1.len() >= rows);
    const P: usize = 4;
    let mut r0 = 0;
    while r0 + 2 * P <= rows {
        let (ys, o0, o1) = (
            &ys[r0 * kb..(r0 + 2 * P) * kb],
            &mut out0[r0..],
            &mut out1[r0..],
        );
        // SAFETY: the chip has i8mm (checked above).
        unsafe { X::pairs::<P>(xs0, xs1, ys, kb, o0, o1) };
        r0 += 2 * P;
    }
    let pairs = (rows - r0) / 2;
    let (pys, o0, o1) = (
        &ys[r0 * kb..(r0 + 2 * pairs) * kb],
        &mut out0[r0..],
        &mut out1[r0..],
    );
    // SAFETY: as above.
    match pairs {
        3 => unsafe { X::pairs::<3>(xs0, xs1, pys, kb, o0, o1) },
        2 => unsafe { X::pairs::<2>(xs0, xs1, pys, kb, o0, o1) },
        1 => unsafe { X::pairs::<1>(xs0, xs1, pys, kb, o0, o1) },
        _ => {}
    }
    r0 += 2 * pairs;
    if r0 < rows {
        let y = &ys[r0 * kb..(r0 + 1) * kb];
        out0[r0] = X::one_row(n, xs0, y);
        out1[r0] = X::one_row(n, xs1, y);
    }
}

/// One `SMMLA`: `acc += [a0·b0, a0·b1, a1·b0, a1·b1]`, where `a0`/`a1` are the
/// low and high 8 bytes of `a`, and `b0`/`b1` of `b`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
#[inline]
pub(super) unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    core::arch::asm!(
        "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// 32 values of two sources as four `SMMLA` operands: the first 8 of `a` then
/// of `b`, the next 8 of each, and so on.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn interleave_pairs(a: [int8x16_t; 2], b: [int8x16_t; 2]) -> [int8x16_t; 4] {
    let zip = |a: int8x16_t, b: int8x16_t| {
        let (a, b) = (vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b));
        (
            vreinterpretq_s8_s64(vzip1q_s64(a, b)),
            vreinterpretq_s8_s64(vzip2q_s64(a, b)),
        )
    };
    let (c0, c1) = zip(a[0], b[0]);
    let (c2, c3) = zip(a[1], b[1]);
    [c0, c1, c2, c3]
}

/// A Q4_K block's eight 6-bit scales and its eight mins as [`vec_dot_q4k_q8k`]
/// unpacks them.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q4k_scales_and_mins(x: &BlockQ4K) -> ([u8; 8], int16x8_t) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut utmp = [0u32; 3];
    LittleEndian::read_u32_into(&x.scales, &mut utmp);
    let mins8 = vld1_u32(
        [
            utmp[1] & KMASK1,
            ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
        ]
        .as_ptr(),
    );
    let mut scales = [0u8; 8];
    LittleEndian::write_u32_into(
        &[
            utmp[0] & KMASK1,
            (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4),
        ],
        &mut scales,
    );
    (
        scales,
        vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8))),
    )
}

/// `P` row pairs of [`vec_dot_rows2_q8_0_q8_0`]: rows `2p` and `2p + 1` of
/// `ys` into `out0[2p..2p + 2]` (column 0) and `out1[2p..2p + 2]` (column 1).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn dot_q8_0_pairs_i8mm<const P: usize>(
    xs0: &[BlockQ8_0],
    xs1: &[BlockQ8_0],
    ys: &[BlockQ8_0],
    kb: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    // Lanes: (column 0, row 2p), (column 0, row 2p + 1), (column 1, row 2p),
    // (column 1, row 2p + 1) — the order of SMMLA's sums.
    let mut sumf = [vdupq_n_f32(0.0); P];
    let halves = |b: &BlockQ8_0| [vld1q_s8(b.qs.as_ptr()), vld1q_s8(b.qs.as_ptr().add(16))];
    for (i, (x0, x1)) in xs0.iter().zip(xs1).enumerate() {
        // The columns' side, once: a block of both as four SMMLA operands.
        let w = interleave_pairs(halves(x0), halves(x1));
        let (d0, d1) = (x0.d.to_f32(), x1.d.to_f32());
        for (p, sumf) in sumf.iter_mut().enumerate() {
            let (y0, y1) = (&ys[2 * p * kb + i], &ys[(2 * p + 1) * kb + i]);
            let a = interleave_pairs(halves(y0), halves(y1));
            let mut tile = vdupq_n_s32(0);
            for (w, a) in w.iter().zip(&a) {
                tile = smmla(tile, *w, *a);
            }
            // Each lane's `x.d · y.d`, as the one-row kernel forms it, then
            // `sum += isum · d` — a multiply and an add, never fused.
            let (e0, e1) = (y0.d.to_f32(), y1.d.to_f32());
            let d = vld1q_f32([d0 * e0, d0 * e1, d1 * e0, d1 * e1].as_ptr());
            *sumf = vaddq_f32(*sumf, vmulq_f32(vcvtq_f32_s32(tile), d));
        }
    }
    for (p, sumf) in sumf.iter().enumerate() {
        let mut lanes = [0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), *sumf);
        out0[2 * p] = lanes[0];
        out0[2 * p + 1] = lanes[1];
        out1[2 * p] = lanes[2];
        out1[2 * p + 1] = lanes[3];
    }
}

/// `P` row pairs of [`vec_dot_rows2_q4k_q8k`]: rows `2p` and `2p + 1` of `ys`
/// into `out0[2p..2p + 2]` (column 0) and `out1[2p..2p + 2]` (column 1).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn dot_q4k_q8k_pairs_i8mm<const P: usize>(
    xs0: &[BlockQ4K],
    xs1: &[BlockQ4K],
    ys: &[BlockQ8K],
    kb: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let m4b = vdupq_n_u8(0xF);
    // Lanes, everywhere below: (column 0, row 2p), (column 0, row 2p + 1),
    // (column 1, row 2p), (column 1, row 2p + 1) — the order of SMMLA's sums.
    let mut sumf = [vdupq_n_f32(0.0); P];
    for (i, (x0, x1)) in xs0.iter().zip(xs1).enumerate() {
        // The columns' side, once: each 32-value group of both columns as four
        // SMMLA operands (group 2j = the low nibbles of bytes 32j..32j+32,
        // group 2j + 1 their high nibbles), and each group's scales as an int
        // per lane.
        let (scales0, mins0) = q4k_scales_and_mins(x0);
        let (scales1, mins1) = q4k_scales_and_mins(x1);
        let mut w = [[vdupq_n_s8(0); 4]; QK_K / 32];
        let (mut q0, mut q1) = (x0.qs.as_ptr(), x1.qs.as_ptr());
        for j in 0..QK_K / 64 {
            let (a, b) = (vld1q_u8_x2(q0), vld1q_u8_x2(q1));
            (q0, q1) = (q0.add(32), q1.add(32));
            let low = |v: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(v, m4b));
            let high = |v: uint8x16_t| vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
            w[2 * j] = interleave_pairs([low(a.0), low(a.1)], [low(b.0), low(b.1)]);
            w[2 * j + 1] = interleave_pairs([high(a.0), high(a.1)], [high(b.0), high(b.1)]);
        }
        let mut scale = [vdupq_n_s32(0); QK_K / 32];
        for (g, scale) in scale.iter_mut().enumerate() {
            let (s0, s1) = (scales0[g] as i32, scales1[g] as i32);
            *scale = vld1q_s32([s0, s0, s1, s1].as_ptr());
        }
        let x_d = {
            let (d0, d1) = (x0.d.to_f32(), x1.d.to_f32());
            vld1q_f32([d0, d0, d1, d1].as_ptr())
        };
        let x_dmin = {
            let (m0, m1) = (x0.dmin.to_f32(), x1.dmin.to_f32());
            vld1q_f32([m0, m0, m1, m1].as_ptr())
        };
        // Each row pair's side, in the one-row kernel's order per lane.
        for (p, sumf) in sumf.iter_mut().enumerate() {
            let (y0, y1) = (&ys[2 * p * kb + i], &ys[(2 * p + 1) * kb + i]);
            let y_d = vld1q_f32([y0.d, y1.d, y0.d, y1.d].as_ptr());
            let (d, dmin) = (vmulq_f32(y_d, x_d), vmulq_f32(y_d, x_dmin));
            let q8sums = |y: &BlockQ8K| {
                vpaddq_s16(
                    vld1q_s16(y.bsums.as_ptr()),
                    vld1q_s16(y.bsums.as_ptr().add(8)),
                )
            };
            let (sums0, sums1) = (q8sums(y0), q8sums(y1));
            let prod = |sums: int16x8_t, mins: int16x8_t| {
                vaddq_s32(
                    vmull_s16(vget_low_s16(sums), vget_low_s16(mins)),
                    vmull_s16(vget_high_s16(sums), vget_high_s16(mins)),
                )
            };
            // Each lane's whole `Σ bsums · mins` (`vaddvq_s32` in the one-row
            // kernel), the four reduced together.
            let mins = vpaddq_s32(
                vpaddq_s32(prod(sums0, mins0), prod(sums1, mins0)),
                vpaddq_s32(prod(sums0, mins1), prod(sums1, mins1)),
            );
            *sumf = vsubq_f32(*sumf, vmulq_f32(dmin, vcvtq_f32_s32(mins)));
            let (mut qa, mut qb) = (y0.qs.as_ptr(), y1.qs.as_ptr());
            let mut sumi = vdupq_n_s32(0);
            for (w, scale) in w.iter().zip(&scale) {
                let (a, b) = (vld1q_s8_x2(qa), vld1q_s8_x2(qb));
                (qa, qb) = (qa.add(32), qb.add(32));
                let y = interleave_pairs([a.0, a.1], [b.0, b.1]);
                let mut group = vdupq_n_s32(0);
                for (w, y) in w.iter().zip(&y) {
                    group = smmla(group, *w, *y);
                }
                sumi = vmlaq_s32(sumi, group, *scale);
            }
            *sumf = vaddq_f32(*sumf, vmulq_f32(d, vcvtq_f32_s32(sumi)));
        }
    }
    store_pair_lanes(&sumf, out0, out1);
}

/// Each row pair's four lanes — (column 0, row 2p), (column 0, row 2p + 1),
/// (column 1, row 2p), (column 1, row 2p + 1) — into the two columns' outputs.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_pair_lanes(sums: &[float32x4_t], out0: &mut [f32], out1: &mut [f32]) {
    for (p, sum) in sums.iter().enumerate() {
        let mut lanes = [0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), *sum);
        (out0[2 * p], out0[2 * p + 1]) = (lanes[0], lanes[1]);
        (out1[2 * p], out1[2 * p + 1]) = (lanes[2], lanes[3]);
    }
}

/// [`PairTile::pairs`] for Q6_K (see [`vec_dot_rows2_q6k_q8k`]); lanes as in
/// [`dot_q4k_q8k_pairs_i8mm`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn dot_q6k_q8k_pairs_i8mm<const P: usize>(
    xs0: &[BlockQ6K],
    xs1: &[BlockQ6K],
    ys: &[BlockQ8K],
    kb: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let mut sum = [vdupq_n_f32(0.0); P];
    for (i, (x0, x1)) in xs0.iter().zip(xs1).enumerate() {
        // The columns' side, once: each 16-value group of both columns as two
        // SMMLA operands, its scales as an int per lane, the scales widened
        // for the `bsums` offset.
        let (v0, v1) = (q6k_values(x0), q6k_values(x1));
        let mut w = [[vdupq_n_s8(0); 2]; QK_K / 16];
        let mut scale = [vdupq_n_s32(0); QK_K / 16];
        for (g, (w, scale)) in w.iter_mut().zip(scale.iter_mut()).enumerate() {
            let (a, b) = (vreinterpretq_s64_s8(v0[g]), vreinterpretq_s64_s8(v1[g]));
            *w = [
                vreinterpretq_s8_s64(vzip1q_s64(a, b)),
                vreinterpretq_s8_s64(vzip2q_s64(a, b)),
            ];
            let (s0, s1) = (x0.scales[g] as i32, x1.scales[g] as i32);
            *scale = vld1q_s32([s0, s0, s1, s1].as_ptr());
        }
        let widened = |x: &BlockQ6K| {
            let s = vld1q_s8(x.scales.as_ptr());
            int16x8x2_t(vmovl_s8(vget_low_s8(s)), vmovl_s8(vget_high_s8(s)))
        };
        let (sc0, sc1) = (widened(x0), widened(x1));
        let d_all = {
            let (d0, d1) = (x0.d.to_f32(), x1.d.to_f32());
            vld1q_f32([d0, d0, d1, d1].as_ptr())
        };
        // Each row pair's side, in the one-row kernel's order per lane.
        for (p, sum) in sum.iter_mut().enumerate() {
            let (y0, y1) = (&ys[2 * p * kb + i], &ys[(2 * p + 1) * kb + i]);
            let prod = |y: &BlockQ8K, sc: int16x8x2_t| {
                let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
                vaddq_s32(
                    vaddq_s32(
                        vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(sc.0)),
                        vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(sc.0)),
                    ),
                    vaddq_s32(
                        vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(sc.1)),
                        vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(sc.1)),
                    ),
                )
            };
            // Each lane's whole `isum_mins` (`vaddvq_s32` in the one-row
            // kernel), the four reduced together.
            let mins = vpaddq_s32(
                vpaddq_s32(prod(y0, sc0), prod(y1, sc0)),
                vpaddq_s32(prod(y0, sc1), prod(y1, sc1)),
            );
            let (mut qa, mut qb) = (y0.qs.as_ptr(), y1.qs.as_ptr());
            let mut isum = vdupq_n_s32(0);
            for (w, scale) in w.iter().zip(&scale) {
                let (a, b) = (
                    vreinterpretq_s64_s8(vld1q_s8(qa)),
                    vreinterpretq_s64_s8(vld1q_s8(qb)),
                );
                (qa, qb) = (qa.add(16), qb.add(16));
                let lo = vreinterpretq_s8_s64(vzip1q_s64(a, b));
                let hi = vreinterpretq_s8_s64(vzip2q_s64(a, b));
                let group = smmla(smmla(vdupq_n_s32(0), w[0], lo), w[1], hi);
                isum = vmlaq_s32(isum, group, *scale);
            }
            let y_d = vld1q_f32([y0.d, y1.d, y0.d, y1.d].as_ptr());
            let isum = vsubq_s32(isum, vmulq_n_s32(mins, 32));
            *sum = vaddq_f32(*sum, vmulq_f32(vmulq_f32(d_all, y_d), vcvtq_f32_s32(isum)));
        }
    }
    store_pair_lanes(&sum, out0, out1);
}

#[inline(always)]
pub(crate) fn vec_dot_q3k_q8k(n: usize, xs: &[BlockQ3K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q3k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut aux = [0u32; 3];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    unsafe {
        let m3b = vdupq_n_u8(0x3);
        let m0 = vdupq_n_u8(1);
        let m1 = vshlq_n_u8(m0, 1);
        let m2 = vshlq_n_u8(m0, 2);
        let m3 = vshlq_n_u8(m0, 3);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let mut q3 = x.qs.as_ptr();
            let qh = x.hmask.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(qh);

            let mut isum = 0i32;

            // Set up scales
            LittleEndian::read_u32_into(&x.scales, &mut aux);

            utmp[3] = ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4);
            utmp[2] = ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4);
            utmp[1] = (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4);
            utmp[0] = (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4);

            let mut scale = utmp.as_mut_ptr() as *mut i8;
            for j in 0..16 {
                *scale.add(j) -= 32i8
            }

            for j in 0..QK_K / 128 {
                let q3bits = vld1q_u8_x2(q3);
                q3 = q3.add(32);
                let q8bytes_1 = vld1q_s8_x4(q8);
                q8 = q8.add(64);
                let q8bytes_2 = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q3h_0 = vshlq_n_u8(vbicq_u8(m0, qhbits.0), 2);
                let q3h_1 = vshlq_n_u8(vbicq_u8(m0, qhbits.1), 2);
                let q3h_2 = vshlq_n_u8(vbicq_u8(m1, qhbits.0), 1);
                let q3h_3 = vshlq_n_u8(vbicq_u8(m1, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.0, m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.1, m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32(q3bytes_0, q8bytes_1.0);
                let p1 = vdotq_s32(q3bytes_1, q8bytes_1.1);
                let p2 = vdotq_s32(q3bytes_2, q8bytes_1.2);
                let p3 = vdotq_s32(q3bytes_3, q8bytes_1.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                let q3h_0 = vbicq_u8(m2, qhbits.0);
                let q3h_1 = vbicq_u8(m2, qhbits.1);
                let q3h_2 = vshrq_n_u8(vbicq_u8(m3, qhbits.0), 1);
                let q3h_3 = vshrq_n_u8(vbicq_u8(m3, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32(q3bytes_0, q8bytes_2.0);
                let p1 = vdotq_s32(q3bytes_1, q8bytes_2.1);
                let p2 = vdotq_s32(q3bytes_2, q8bytes_2.2);
                let p3 = vdotq_s32(q3bytes_3, q8bytes_2.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                if j == 0 {
                    qhbits.0 = vshrq_n_u8(qhbits.0, 4);
                    qhbits.1 = vshrq_n_u8(qhbits.1, 4);
                }
            }
            sumf += d * isum as f32;
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q2k_q8k(n: usize, xs: &[BlockQ2K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q2k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut aux = [0u8; 16];

    unsafe {
        let m3 = vdupq_n_u8(0x3);
        let m4 = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = -y.d * x.dmin.to_f32();

            let mut q2 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();
            let sc = x.scales.as_ptr();

            let mins_and_scales = vld1q_u8(sc);
            let scales = vandq_u8(mins_and_scales, m4);
            vst1q_u8(aux.as_mut_ptr(), scales);

            let mins = vshrq_n_u8(mins_and_scales, 4);
            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let mins16 = int16x8x2_t(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins))),
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins))),
            );
            let s0 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.0), vget_low_s16(q8sums.0)),
                vmull_s16(vget_high_s16(mins16.0), vget_high_s16(q8sums.0)),
            );
            let s1 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.1), vget_low_s16(q8sums.1)),
                vmull_s16(vget_high_s16(mins16.1), vget_high_s16(q8sums.1)),
            );
            sumf += dmin * vaddvq_s32(vaddq_s32(s0, s1)) as f32;

            let mut isum = 0i32;
            let mut is = 0usize;

            // TODO: dotprod
            for _j in 0..QK_K / 128 {
                let q2bits = vld1q_u8_x2(q2);
                q2 = q2.add(32);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let mut q2bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q2bits.0, m3)),
                    vreinterpretq_s8_u8(vandq_u8(q2bits.1, m3)),
                );
                isum += multiply_accum_with_scale(&aux, is, 0, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 2), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 2), m3));
                isum += multiply_accum_with_scale(&aux, is, 2, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 4), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 4), m3));
                isum += multiply_accum_with_scale(&aux, is, 4, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 6), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 6), m3));
                isum += multiply_accum_with_scale(&aux, is, 6, q2bytes, q8bytes);

                is += 8;
            }
            sumf += d * isum as f32;
        }
    }
    sumf
}

#[inline(always)]
unsafe fn multiply_accum_with_scale(
    aux: &[u8; 16],
    is: usize,
    index: usize,
    q2bytes: int8x16x2_t,
    q8bytes: int8x16x2_t,
) -> i32 {
    let p1 = vdotq_s32(q2bytes.0, q8bytes.0);
    let p2 = vdotq_s32(q2bytes.1, q8bytes.1);
    vaddvq_s32(p1) * aux[is + index] as i32 + vaddvq_s32(p2) * aux[is + 1 + index] as i32
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "dotprod"))]
mod tests {
    use super::*;

    /// The property every k-quant kernel here leans on: SDOT and the emulation
    /// put the products in different lanes but sum to the same integer — and
    /// each SDOT lane is its own four bytes, so the instruction is the one meant.
    #[test]
    fn sdot_sums_its_lanes_as_the_emulation_does() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut byte = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8 as i8
        };
        for case in 0..10_000 {
            let (mut a, mut b) = ([0i8; 16], [0i8; 16]);
            for i in 0..16 {
                (a[i], b[i]) = match case {
                    0 => (-128, -128),
                    1 => (127, -128),
                    2 => (127, 127),
                    _ => (byte(), byte()),
                };
            }
            let product = |j: usize| a[j] as i32 * b[j] as i32;
            unsafe {
                let (va, vb) = (vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr()));
                let want: i32 = (0..16).map(product).sum();
                assert_eq!(vaddvq_s32(vdotq_s32(va, vb)), want, "case {case}");
                assert_eq!(vaddvq_s32(vdotq_s32_emulated(va, vb)), want, "case {case}");
                let mut lanes = [0i32; 4];
                vst1q_s32(lanes.as_mut_ptr(), vdotq_s32(va, vb));
                for (i, lane) in lanes.iter().enumerate() {
                    assert_eq!(
                        *lane,
                        (4 * i..4 * i + 4).map(product).sum::<i32>(),
                        "case {case} lane {i}"
                    );
                }
            }
        }
    }
}

/// SwarmLLM patch (#559 residual 5): `BlockQ8_0::from_float` four values at a
/// time, the SAME bits as its portable loop (`from_float_unopt`) — Q8_0 models
/// and the Q8_0 drafters quantize each matmul's activation row through it.
///
/// A block holding a NaN or an infinity is handed to the portable loop whole:
/// `f32::max` is `fmaxnm` here, which turns a signalling NaN into a quiet one
/// that restarts the scalar's running maximum, and such activations come only
/// from a model that has failed. Every other block: the scalar's scale
/// (`d = amax / 127`, `id = 1 / d`), and `vcvtaq_s32_f32` is `f32::round` then
/// `as i32` in one instruction — half AWAY from zero, saturating, a NaN product
/// (0 · ∞ where `id` overflows) written 0 — narrowed with saturation as `as i8`.
///
/// Prior art: llama.cpp's NEON `quantize_row_q8_0` (`ggml-cpu/arch/arm/quants.c`)
/// — its max; it rounds with `vcvtnq_s32_f32` (half to EVEN), which candle's
/// scalar does not.
#[inline(always)]
pub fn quantize_row_q8_0(xs: &[f32], ys: &mut [BlockQ8_0]) {
    debug_assert_eq!(xs.len(), ys.len() * QK8_0);
    unsafe {
        let inf = vdupq_n_f32(f32::INFINITY);
        for (i, y) in ys.iter_mut().enumerate() {
            let block = &xs[i * QK8_0..(i + 1) * QK8_0];
            let x = block.as_ptr();
            let v: [float32x4_t; QK8_0 / 4] = core::array::from_fn(|c| vld1q_f32(x.add(4 * c)));
            let mut m = vdupq_n_f32(0.0);
            let mut finite = vdupq_n_u32(u32::MAX);
            for &vc in &v {
                let a = vabsq_f32(vc);
                // Below infinity: false for an infinity and for a NaN.
                finite = vandq_u32(finite, vcltq_f32(a, inf));
                m = vmaxq_f32(m, a);
            }
            if vminvq_u32(finite) == 0 {
                BlockQ8_0::from_float_unopt(block, std::slice::from_mut(y));
                continue;
            }
            let amax = vmaxvq_f32(m);
            let d = amax / ((1 << 7) - 1) as f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            y.d = half::f16::from_f32(d);
            let vid = vdupq_n_f32(id);
            let out = y.qs.as_mut_ptr();
            for g in 0..QK8_0 / 8 {
                let a = vcvtaq_s32_f32(vmulq_f32(v[2 * g], vid));
                let b = vcvtaq_s32_f32(vmulq_f32(v[2 * g + 1], vid));
                let h = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
                vst1_s8(out.add(8 * g), vqmovn_s16(h));
            }
        }
    }
}
