//! SwarmLLM patch: llama.cpp's low-bit formats (FUTURE_WORK #404) — IQ2_XXS,
//! IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M and Q2_0 — which most "2-bit" and
//! "3-bit" files of a large model are made of, whatever K-quant their names say.
//!
//! The seven `IQ*` ones store a super-block of 256 weights as indices into a
//! fixed table of eight-value (or four-value) rows, the values' signs, and a
//! small scale every 16 or 32 values under one f16. Said as **four rows, 32 sign
//! bits and two odd scales every 32 weights** ([`Run`]) they are all the same
//! thing, so there is one several-row product ([`dot_rows`]: AVX2, NEON and
//! plain) and each format is only the way it is taken apart. A run is taken apart
//! once for all the rows of a call; llama.cpp's own kernels do it once a row.
//!
//! **A run goes from the table into a register, never through memory.** The first
//! kernel wrote a super-block's values eight bytes at a time and read them back 32
//! at a time, which a processor cannot forward from its store buffer: 3.1-4.4 ns
//! a run where llama.cpp takes 1.8-3.1 (Ryzen 7 5800H, one thread, 2027-01-01).
//!
//! Prior art: llama.cpp `ggml/src/ggml-quants.c` (`dequantize_row_iq*`,
//! `dequantize_row_q2_0`) and `ggml-cpu/arch/x86/quants.c`
//! (`ggml_vec_dot_iq*_q8_K`). The products are its products: whole numbers up to
//! the super-block's one float multiply, in its eight lanes. `examples/
//! grid_reference.c` prints llama.cpp's figures, SwarmLLM's `grid_tests` assert
//! them.

use super::grid_tables::{IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, KSIGNS};
use super::k_quants::{BlockQ8K, BlockQ8_0, GgmlType, QK8_0, QK_K};
use super::GgmlDType;
use half::f16;

/// Weights a Q2_0 block holds (llama.cpp `QK2_0`): two activation blocks.
pub const QK2_0: usize = 64;

/// Weights a PQ2_0 and a PTQ1_0 block hold: four activation blocks.
pub const QK_TERNARY: usize = 128;

/// Groups of eight weights in a super-block.
const GROUPS: usize = QK_K / 8;
/// Weights that share one scale at least.
const RUN: usize = 16;
/// Weights taken apart at a time ([`Run`]), and how many such runs there are.
const WEIGHTS: usize = 32;
const RUNS: usize = QK_K / WEIGHTS;

/// IQ2_XXS (GGML type 16): 2.06 bits. A run of 32 is four 8-bit indices, then 28
/// bits of signs and a 4-bit scale.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq2Xxs {
    pub(crate) d: f16,
    pub(crate) qs: [u16; QK_K / 8],
}
const _: () = assert!(std::mem::size_of::<BlockIq2Xxs>() == 66);

/// IQ2_XS (type 17): 2.31 bits. A group of 8 is a 9-bit index and 7 signs.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq2Xs {
    pub(crate) d: f16,
    pub(crate) qs: [u16; QK_K / 8],
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIq2Xs>() == 74);

/// IQ2_S (type 22, also IQ2_M files): 2.56 bits. A 10-bit index — its low byte in
/// the first half of `qs`, two high bits in `qh` — and all 8 signs, the second.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq2S {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) qh: [u8; QK_K / 32],
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIq2S>() == 82);

/// IQ3_XXS (type 18): 3.06 bits. Two 8-bit indices a group, four values each;
/// then, a run of 32, 28 bits of signs and a 4-bit scale.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq3Xxs {
    pub(crate) d: f16,
    pub(crate) qs: [u8; 3 * QK_K / 8],
}
const _: () = assert!(std::mem::size_of::<BlockIq3Xxs>() == 98);

/// IQ3_S (type 21, also IQ3_M and Q3_K_XS files): 3.44 bits. Two 9-bit indices a
/// group, all 8 signs, a 4-bit scale every 32 values.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq3S {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) qh: [u8; QK_K / 32],
    pub(crate) signs: [u8; QK_K / 8],
    pub(crate) scales: [u8; QK_K / 64],
}
const _: () = assert!(std::mem::size_of::<BlockIq3S>() == 110);

/// IQ1_S (type 19): 1.56 bits. An 11-bit index a group into rows of -1, 0 and 1,
/// which a run of 32 shifts by an eighth, up or down, and scales by 3 bits.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq1S {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_K / 8],
    pub(crate) qh: [u16; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIq1S>() == 50);

/// IQ1_M (type 29): 1.75 bits. IQ1_S with a shift of its own every group and a
/// scale every 16 values; the super-block's f16 lies in the scales' spare bits.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq1M {
    pub(crate) qs: [u8; QK_K / 8],
    pub(crate) qh: [u8; QK_K / 16],
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIq1M>() == 56);

/// Q2_0 (type 42): 64 two-bit values, -1, 0, 1 or 2, times one f16.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ2_0 {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK2_0 / 4],
}
const _: () = assert!(std::mem::size_of::<BlockQ2_0>() == 18);

/// PQ2_0 (type 142, the Ternary Bonsai uploads' own): Q2_0 with one f16 for 128 values.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockPq2_0 {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_TERNARY / 4],
}
const _: () = assert!(std::mem::size_of::<BlockPq2_0>() == 34);

/// PTQ1_0 (type 143, likewise): 128 values, -1, 0 or 1, times one f16, 1.75 bits each. Five
/// values a byte as llama.cpp's TQ1_0 packs them: a byte times 3, 9, 27 and 81, and the top of
/// its product with 3 again is the value. `qs` holds value `16·n + m` in byte `m` of the first
/// sixteen and `80 + 8·n + m` in byte `m` of the next eight, `qh` four a byte, `120 + 2·n + m`.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockPtq1_0 {
    pub(crate) qs: [u8; 24],
    pub(crate) qh: [u8; 2],
    pub(crate) d: f16,
}
const _: () = assert!(std::mem::size_of::<BlockPtq1_0>() == 28);

/// 32 weights as every format here can be said: weight `i` is its row's byte,
/// negative (or, of an IQ1 row, `8·byte + 1` and `8·byte − 1`) where its flag is
/// set ([`Flags`]), times one of two scales, a half of `scales` each, in steps
/// of [`Grid::STEP`] times the block's own. A value is between -62 and 62 and never 0, a
/// scale odd and below 32, so a pair of products with an activation's bytes fits
/// 16 bits and a block's sum 32.
pub(crate) struct Run {
    rows: [u64; 4],
    flags: u64,
    scales: u32,
}

/// How a format stores the flags of a run's values.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flags {
    /// A bit a weight: it is negative.
    EachWeight,
    /// 28 bits, seven a group of eight: an even number of a group's are
    /// negative, so its eighth is not stored.
    Even,
    /// The same in the top seven bits of each of four 16-bit words.
    EvenInWords,
    /// A bit a group, whose row holds -1, 0 and 1 and moves down, not to the
    /// other side of 0.
    Shifts,
}

/// The numbers of a super-block's rows ([`Grid::rows`]).
type Rows = [u16; QK_K / 4];

impl Run {
    /// The seven bits stored of group `at`'s flags.
    #[inline(always)]
    fn seven<G: Grid>(&self, at: u32) -> usize {
        let from = match G::FLAGS {
            Flags::EvenInWords => 16 * at + 9,
            _ => 7 * at,
        };
        (self.flags >> from) as usize & 127
    }

    /// A bit a weight, however the format stores it.
    #[inline(always)]
    fn flags<G: Grid>(&self) -> u32 {
        let group = |at: u32| match G::FLAGS {
            Flags::EachWeight => (self.flags >> (8 * at)) as u8,
            Flags::Even | Flags::EvenInWords => KSIGNS[self.seven::<G>(at)],
            Flags::Shifts => (self.flags >> at & 1) as u8 * u8::MAX,
        };
        u32::from_le_bytes([group(0), group(1), group(2), group(3)])
    }

    #[inline(always)]
    fn values<G: Grid>(&self) -> [i8; WEIGHTS] {
        let flags = self.flags::<G>();
        std::array::from_fn(|i| {
            let byte = (self.rows[i / 8] >> (8 * (i % 8))) as i8;
            match (G::FLAGS, flags >> i & 1 == 1) {
                (Flags::Shifts, down) => 8 * byte + if down { -1 } else { 1 },
                (_, true) => -byte,
                (_, false) => byte,
            }
        })
    }

    /// Scale of the first or second 16 weights.
    #[inline(always)]
    fn scale(&self, half: usize) -> i32 {
        (self.scales >> (16 * half) & 0xFFFF) as i32
    }

    /// The run's values as `sign(q8, values)` wants them: their magnitudes, and a
    /// vector of their signs with no 0 in it.
    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    unsafe fn magnitudes_and_signs<G: Grid>(
        &self,
    ) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
        use std::arch::x86_64::*;
        let four = |[a, b, c, d]: [u64; 4]| {
            _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64)
        };
        let rows = four(self.rows);
        match G::FLAGS {
            Flags::EachWeight => {
                // Each byte its own group's of `flags`, then its own bit of that.
                const ALL: i64 = 0x0101_0101_0101_0101;
                let own_byte = _mm256_set_epi64x(ALL * 3, ALL * 2, ALL, 0);
                let own_bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
                let flags = _mm256_shuffle_epi8(_mm256_set1_epi32(self.flags as i32), own_byte);
                let set = _mm256_cmpeq_epi8(_mm256_and_si256(flags, own_bit), own_bit);
                (rows, _mm256_or_si256(set, _mm256_set1_epi8(1)))
            }
            Flags::Even | Flags::EvenInWords => {
                let signs = [0, 1, 2, 3].map(|at| EVEN_SIGNS[self.seven::<G>(at)]);
                (rows, four(signs))
            }
            Flags::Shifts => {
                let shifts = SHIFTS.0[self.flags as usize & 15].as_ptr();
                let steps = _mm256_sign_epi8(_mm256_set1_epi8(8), rows);
                let values = _mm256_add_epi8(steps, _mm256_load_si256(shifts.cast()));
                (_mm256_abs_epi8(values), values)
            }
        }
    }

    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    unsafe fn scales_16<G: Grid>(&self) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        if !G::TWO_SCALES {
            return _mm256_set1_epi16(self.scales as i16);
        }
        let both = _mm256_set1_epi32(self.scales as i32);
        let own_half = _mm256_setr_epi64x(
            0x0100_0100_0100_0100,
            0x0100_0100_0100_0100,
            0x0302_0302_0302_0302,
            0x0302_0302_0302_0302,
        );
        _mm256_shuffle_epi8(both, own_half)
    }

    /// The first or second 16 of the run's values.
    #[cfg(target_feature = "neon")]
    #[inline(always)]
    unsafe fn half<G: Grid>(&self, half: usize) -> std::arch::aarch64::int8x16_t {
        use std::arch::aarch64::*;
        let rows = [self.rows[2 * half], self.rows[2 * half + 1]];
        let rows = vcombine_s8(vcreate_s8(rows[0]), vcreate_s8(rows[1]));
        let flags = self.flags::<G>() >> (16 * half);
        let flags = [flags, flags >> 8].map(|group| vdup_n_u8(group as u8));
        let own_bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let set = vtstq_u8(vcombine_u8(flags[0], flags[1]), own_bit);
        let set = vreinterpretq_s8_u8(set);
        if G::FLAGS == Flags::Shifts {
            vaddq_s8(vshlq_n_s8::<3>(rows), vorrq_s8(set, vdupq_n_s8(1)))
        } else {
            vsubq_s8(veorq_s8(rows, set), set)
        }
    }
}

/// The signs of eight weights, 1 or -1, by the seven bits stored of them.
#[cfg(target_feature = "avx2")]
static EVEN_SIGNS: [u64; 128] = {
    let mut t = [0x0101_0101_0101_0101; 128];
    let mut at = 0;
    while at < 128 * 8 {
        if KSIGNS[at / 8] >> (at % 8) & 1 == 1 {
            t[at / 8] |= 0xFF << (8 * (at % 8));
        }
        at += 1;
    }
    t
};

/// 1 a weight, and -1 in the groups whose bit of the index is set.
#[cfg(target_feature = "avx2")]
#[repr(align(32))]
struct Shifts([[i8; WEIGHTS]; 16]);
#[cfg(target_feature = "avx2")]
static SHIFTS: Shifts = {
    let mut t = [[1i8; WEIGHTS]; 16];
    let mut at = 0;
    while at < 16 * WEIGHTS {
        if at / WEIGHTS >> (at % WEIGHTS / 8) & 1 == 1 {
            t[at / WEIGHTS][at % WEIGHTS] = -1;
        }
        at += 1;
    }
    Shifts(t)
};

/// The two scales a byte's halves stand for, as [`Run::scales`] holds them.
static TWO_SCALES: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut bits = 0;
    while bits < 256 {
        t[bits as usize] = odd(bits & 15) | odd(bits >> 4) << 16;
        bits += 1;
    }
    t
};

/// One scale for a run's 32 weights.
#[inline(always)]
fn one_scale(bits: u32) -> u32 {
    odd(bits) * 0x1_0001
}

/// Sixteen row numbers: a byte of `low` each, and above it the bits of `mask`
/// in the bytes `lanes` takes of its four groups' word of `high`, moved up by
/// `times`.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn sixteen_rows(
    out: &mut [u16],
    low: &[u8],
    high: [u16; 4],
    lanes: [i8; 32],
    times: [i64; 4],
    mask: i16,
) {
    use std::arch::x86_64::*;
    let (out, low) = (&mut out[..16], &low[..16]);
    let high = _mm_loadl_epi64(high.as_ptr().cast());
    let lanes = _mm256_loadu_si256(lanes.as_ptr().cast());
    let high = _mm256_shuffle_epi8(_mm256_cvtepu16_epi64(high), lanes);
    let times = times[0] | times[1] << 16 | times[2] << 32 | times[3] << 48;
    let high = _mm256_mullo_epi16(high, _mm256_set1_epi64x(times));
    let high = _mm256_and_si256(high, _mm256_set1_epi16(mask));
    let low = _mm256_cvtepu8_epi16(_mm_loadu_si128(low.as_ptr().cast()));
    _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_or_si256(low, high));
}

/// One of the `IQ*` formats below four bits.
pub(crate) trait Grid: GgmlType<VecDotType = BlockQ8K> {
    /// What one step of `value × scale` is worth, of the block's own scale.
    const STEP: f32;
    /// The magnitudes a row of the table holds at most, in those steps.
    const MOST: f32;
    const FLAGS: Flags;
    /// A run's halves have each a scale of their own.
    #[cfg_attr(not(target_feature = "avx2"), allow(dead_code))]
    const TWO_SCALES: bool;

    /// The super-block's own scale.
    fn scale(&self) -> f32;
    /// Where a row's number is more than a byte: all of them, worked out at once.
    fn rows(&self, _out: &mut Rows) {}
    /// Weights `32 · run` to `32 · run + 31`, whose rows `rows` numbered.
    fn run(&self, run: usize, rows: &Rows) -> Run;
    /// The nearest block to `xs` of a simple search ([`Asked`]).
    fn pack(xs: &[f32]) -> Self;
}

/// The odd scale four bits (or three) stand for.
#[inline(always)]
const fn odd(bits: u32) -> u32 {
    2 * bits + 1
}

/// Byte `at` of an IQ1 row as it is multiplied, in eighths: `8·g + 1` for each of
/// its -1, 0 and 1, and `8·g − 1` where the row is shifted down.
fn shifted(row: u64, down: usize) -> [i8; 8] {
    row.to_le_bytes().map(|g| 8 * g as i8 + 1 - 2 * down as i8)
}

impl Grid for BlockIq2Xxs {
    const STEP: f32 = 0.125;
    const MOST: f32 = 43.0;
    const FLAGS: Flags = Flags::Even;
    const TWO_SCALES: bool = false;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn run(&self, run: usize, _: &Rows) -> Run {
        let q = &self.qs[4 * run..4 * run + 4];
        let ([a, b], [c, d]) = (q[0].to_le_bytes(), q[1].to_le_bytes());
        let signs = u32::from(q[2]) | u32::from(q[3]) << 16;
        Run {
            rows: [a, b, c, d].map(|row| IQ2XXS[usize::from(row)]),
            flags: signs.into(),
            scales: one_scale(signs >> 28),
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, 32, Self::STEP * Self::MOST, 16);
        let mut out = Self::zeros();
        out.d = asked.d;
        for (run, q) in out.qs.chunks_exact_mut(4).enumerate() {
            let step = asked.step(run) * Self::STEP;
            let mut signs = asked.scales[run] << 28;
            let mut rows = [0u8; 4];
            for (l, row) in rows.iter_mut().enumerate() {
                let x = &xs[32 * run + 8 * l..][..8];
                *row = nearest(x, step, IQ2XXS.iter().map(|r| r.to_le_bytes())) as u8;
                signs |= u32::from(even_signs(x) & 127) << (7 * l);
            }
            let rows = u32::from_le_bytes(rows);
            q.copy_from_slice(&[
                rows as u16,
                (rows >> 16) as u16,
                signs as u16,
                (signs >> 16) as u16,
            ]);
        }
        out
    }
}

impl Grid for BlockIq2Xs {
    const STEP: f32 = 0.125;
    const MOST: f32 = 43.0;
    const FLAGS: Flags = Flags::EvenInWords;
    const TWO_SCALES: bool = true;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn rows(&self, out: &mut Rows) {
        for (out, q) in out.iter_mut().zip(self.qs) {
            *out = q & 511;
        }
    }

    #[inline(always)]
    fn run(&self, run: usize, rows: &Rows) -> Run {
        let q = &self.qs[4 * run..4 * run + 4];
        let two = |at: usize| u64::from(q[at]) | u64::from(q[at + 1]) << 16;
        Run {
            rows: std::array::from_fn(|at| IQ2XS[usize::from(rows[4 * run + at] & 511)]),
            flags: two(0) | two(2) << 32,
            scales: TWO_SCALES[usize::from(self.scales[run])],
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, RUN, Self::STEP * Self::MOST, 16);
        let mut out = Self::zeros();
        out.d = asked.d;
        for (at, (q, x)) in out.qs.iter_mut().zip(xs.chunks_exact(8)).enumerate() {
            let step = asked.step(at / 2) * Self::STEP;
            let row = nearest(x, step, IQ2XS.iter().map(|r| r.to_le_bytes()));
            *q = row as u16 | u16::from(even_signs(x) & 127) << 9;
        }
        out.scales = asked.packed_scales();
        out
    }
}

impl Grid for BlockIq2S {
    const STEP: f32 = 0.125;
    const MOST: f32 = 43.0;
    const FLAGS: Flags = Flags::EachWeight;
    const TWO_SCALES: bool = true;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn rows(&self, out: &mut Rows) {
        #[cfg(target_feature = "avx2")]
        for (half, (out, low)) in both_halves(out, &self.qs).enumerate() {
            let high: [u16; 4] = std::array::from_fn(|at| self.qh[4 * half + at].into());
            let lanes = four_words([[0, -1]; 4]);
            unsafe { sixteen_rows(out, low, high, lanes, [256, 64, 16, 4], 0x300) }
        }
        #[cfg(not(target_feature = "avx2"))]
        for (at, (out, &low)) in out.iter_mut().zip(&self.qs[..GROUPS]).enumerate() {
            *out = u16::from(low) | u16::from(self.qh[at / 4] >> (2 * (at % 4)) & 3) << 8;
        }
    }

    #[inline(always)]
    fn run(&self, run: usize, rows: &Rows) -> Run {
        Run {
            rows: std::array::from_fn(|at| IQ2S[usize::from(rows[4 * run + at] & 1023)]),
            flags: four_bytes(&self.qs, GROUPS + 4 * run).into(),
            scales: TWO_SCALES[usize::from(self.scales[run])],
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, RUN, Self::STEP * Self::MOST, 16);
        let mut out = Self::zeros();
        out.d = asked.d;
        for (at, x) in xs.chunks_exact(8).enumerate() {
            let step = asked.step(at / 2) * Self::STEP;
            let row = nearest(x, step, IQ2S.iter().map(|r| r.to_le_bytes()));
            out.qs[at] = row as u8;
            out.qs[GROUPS + at] = signs_of(x);
            out.qh[at / 4] |= ((row >> 8) as u8) << (2 * (at % 4));
        }
        out.scales = asked.packed_scales();
        out
    }
}

impl Grid for BlockIq3Xxs {
    const STEP: f32 = 0.25;
    const MOST: f32 = 62.0;
    const FLAGS: Flags = Flags::Even;
    const TWO_SCALES: bool = false;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn run(&self, run: usize, _: &Rows) -> Run {
        let signs = four_bytes(&self.qs, QK_K / 4 + 4 * run);
        let row = |at: usize| IQ3XXS[usize::from(self.qs[8 * run + at])];
        Run {
            rows: std::array::from_fn(|at| two_rows(row(2 * at), row(2 * at + 1))),
            flags: signs.into(),
            scales: one_scale(signs >> 28),
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, 32, Self::STEP * Self::MOST, 16);
        let mut out = Self::zeros();
        out.d = asked.d;
        let (rows, tail) = out.qs.split_at_mut(QK_K / 4);
        for (run, tail) in tail.chunks_exact_mut(4).enumerate() {
            let step = asked.step(run) * Self::STEP;
            let mut signs = asked.scales[run] << 28;
            for l in 0..4 {
                let x = &xs[32 * run + 8 * l..][..8];
                for (half, x) in x.chunks_exact(4).enumerate() {
                    let row = nearest(x, step, IQ3XXS.iter().map(|r| r.to_le_bytes()));
                    rows[8 * run + 2 * l + half] = row as u8;
                }
                signs |= u32::from(even_signs(x) & 127) << (7 * l);
            }
            tail.copy_from_slice(&signs.to_le_bytes());
        }
        out
    }
}

impl Grid for BlockIq3S {
    const STEP: f32 = 1.0;
    const MOST: f32 = 15.0;
    const FLAGS: Flags = Flags::EachWeight;
    const TWO_SCALES: bool = false;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn rows(&self, out: &mut Rows) {
        #[cfg(target_feature = "avx2")]
        for quarter in 0..4 {
            use std::arch::x86_64::*;
            let (out, low) = (&mut out[16 * quarter..][..16], &self.qs[16 * quarter..][..16]);
            let (first, second) = (self.qh[2 * quarter], self.qh[2 * quarter + 1]);
            // Each lane its own bit of its run's byte, moved up to bit 8.
            unsafe {
                let high = _mm256_set_m128i(
                    _mm_set1_epi16(second.into()),
                    _mm_set1_epi16(first.into()),
                );
                let times = _mm256_broadcastsi128_si256(_mm_set_epi16(2, 4, 8, 16, 32, 64, 128, 256));
                let high = _mm256_mullo_epi16(high, times);
                let high = _mm256_and_si256(high, _mm256_set1_epi16(256));
                let low = _mm256_cvtepu8_epi16(_mm_loadu_si128(low.as_ptr().cast()));
                _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_or_si256(low, high));
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        for (at, (out, &low)) in out.iter_mut().zip(&self.qs).enumerate() {
            *out = u16::from(low) | u16::from(self.qh[at / 8] >> (at % 8) & 1) << 8;
        }
    }

    #[inline(always)]
    fn run(&self, run: usize, rows: &Rows) -> Run {
        let row = |at: usize| IQ3S[usize::from(rows[8 * run + at] & 511)];
        let scale = self.scales[run / 2] >> (4 * (run % 2)) & 15;
        Run {
            rows: std::array::from_fn(|at| two_rows(row(2 * at), row(2 * at + 1))),
            flags: four_bytes(&self.signs, 4 * run).into(),
            scales: one_scale(scale.into()),
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, 32, Self::STEP * Self::MOST, 16);
        let mut out = Self::zeros();
        out.d = asked.d;
        for (at, x) in xs.chunks_exact(8).enumerate() {
            let step = asked.step(at / 4) * Self::STEP;
            for (half, x) in x.chunks_exact(4).enumerate() {
                let row = nearest(x, step, IQ3S.iter().map(|r| r.to_le_bytes()));
                out.qs[2 * at + half] = row as u8;
                out.qh[at / 4] |= ((row >> 8) as u8) << (2 * (at % 4) + half);
            }
            out.signs[at] = signs_of(x);
        }
        for (run, bits) in asked.scales.iter().enumerate() {
            out.scales[run / 2] |= (*bits as u8) << (4 * (run % 2));
        }
        out
    }
}

impl Grid for BlockIq1S {
    const STEP: f32 = 0.125;
    const MOST: f32 = 9.0;
    const FLAGS: Flags = Flags::Shifts;
    const TWO_SCALES: bool = false;

    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    #[inline(always)]
    fn rows(&self, out: &mut Rows) {
        #[cfg(target_feature = "avx2")]
        for (half, (out, low)) in both_halves(out, &self.qs).enumerate() {
            // The fourth group's bits start at its high byte's second.
            let lanes = four_words([[0, 1], [0, 1], [0, 1], [1, -1]]);
            let high: [u16; 4] = std::array::from_fn(|at| self.qh[4 * half + at]);
            unsafe { sixteen_rows(out, low, high, lanes, [256, 32, 4, 128], 0x700) }
        }
        #[cfg(not(target_feature = "avx2"))]
        for (at, (out, &low)) in out.iter_mut().zip(&self.qs).enumerate() {
            *out = u16::from(low) | (self.qh[at / 4] >> (3 * (at % 4)) & 7) << 8;
        }
    }

    #[inline(always)]
    fn run(&self, run: usize, rows: &Rows) -> Run {
        let high = u32::from(self.qh[run]);
        Run {
            rows: std::array::from_fn(|at| IQ1S[usize::from(rows[4 * run + at] & 2047)]),
            flags: u64::from(high >> 15) * 15,
            scales: one_scale(high >> 12 & 7),
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, 32, Self::STEP * Self::MOST, 8);
        let mut out = Self::zeros();
        out.d = asked.d;
        for (run, x) in xs.chunks_exact(32).enumerate() {
            let step = asked.step(run) * Self::STEP;
            let [up, down] = [0, 1].map(|down| {
                let mut far = 0.0;
                let rows = [0, 1, 2, 3].map(|l| {
                    let (row, apart) = nearest_shifted(&x[8 * l..8 * l + 8], step, down);
                    far += apart;
                    row
                });
                (far, rows, (down as u16) << 15)
            });
            let (_, rows, shift) = if down.0 < up.0 { down } else { up };
            out.qh[run] = shift | (asked.scales[run] as u16) << 12;
            for (l, row) in rows.into_iter().enumerate() {
                out.qs[4 * run + l] = row as u8;
                out.qh[run] |= ((row >> 8) as u16) << (3 * l);
            }
        }
        out
    }
}

impl BlockIq1M {
    fn packed_scale(&self, pair: usize) -> u16 {
        u16::from_le_bytes([self.scales[2 * pair], self.scales[2 * pair + 1]])
    }
}

impl Grid for BlockIq1M {
    const STEP: f32 = 0.125;
    const MOST: f32 = 9.0;
    const FLAGS: Flags = Flags::Shifts;
    const TWO_SCALES: bool = true;

    fn scale(&self) -> f32 {
        let bits = (0..4).map(|pair| (self.packed_scale(pair) >> 12) << (4 * pair));
        f16::from_bits(bits.fold(0, |all, bits| all | bits)).to_f32()
    }

    #[inline(always)]
    fn rows(&self, out: &mut Rows) {
        #[cfg(target_feature = "avx2")]
        for (half, (out, low)) in both_halves(out, &self.qs).enumerate() {
            let lanes = four_words([[0, -1], [0, -1], [1, -1], [1, -1]]);
            let high: [u16; 4] = std::array::from_fn(|at| {
                let at = 8 * half + 2 * at;
                u16::from_le_bytes([self.qh[at], self.qh[at + 1]])
            });
            unsafe { sixteen_rows(out, low, high, lanes, [256, 16, 256, 16], 0x700) }
        }
        #[cfg(not(target_feature = "avx2"))]
        for (at, (out, &low)) in out.iter_mut().zip(&self.qs).enumerate() {
            *out = u16::from(low) | u16::from(self.qh[at / 2] >> (4 * (at % 2)) & 7) << 8;
        }
    }

    #[inline(always)]
    fn run(&self, run: usize, rows: &Rows) -> Run {
        let high = &self.qh[2 * run..2 * run + 2];
        let high = u32::from(u16::from_le_bytes([high[0], high[1]]));
        // The top bit of each half byte, side by side.
        let down = ((high & 0x8888) >> 3) * 0x1248 >> 12 & 15;
        let scales = usize::from(self.packed_scale(run / 2) >> (6 * (run % 2)));
        Run {
            rows: std::array::from_fn(|at| IQ1S[usize::from(rows[4 * run + at] & 2047)]),
            flags: down.into(),
            scales: TWO_SCALES[scales & 7 | (scales & 56) << 1],
        }
    }

    fn pack(xs: &[f32]) -> Self {
        let asked = Asked::of(xs, RUN, Self::STEP * Self::MOST, 8);
        let mut out = Self::zeros();
        for (at, x) in xs.chunks_exact(8).enumerate() {
            let step = asked.step(at / 2) * Self::STEP;
            let (up, down) = (nearest_shifted(x, step, 0), nearest_shifted(x, step, 1));
            let (row, shift) = if down.1 < up.1 { (down.0, 8) } else { (up.0, 0) };
            out.qs[at] = row as u8;
            out.qh[at / 2] |= ((row >> 8) as u8 | shift) << (4 * (at % 2));
        }
        for (pair, out) in out.scales.chunks_exact_mut(2).enumerate() {
            let mut bits = (asked.d.to_bits() >> (4 * pair) & 15) << 12;
            for (at, scale) in asked.scales[4 * pair..4 * pair + 4].iter().enumerate() {
                bits |= (*scale as u16) << (3 * at);
            }
            out.copy_from_slice(&bits.to_le_bytes());
        }
        out
    }
}

/// The first and the last sixteen of a super-block's groups.
#[cfg(target_feature = "avx2")]
#[inline(always)]
fn both_halves<'a>(
    out: &'a mut Rows,
    low: &'a [u8],
) -> impl Iterator<Item = (&'a mut [u16], &'a [u8])> {
    out.chunks_exact_mut(16).zip(low.chunks_exact(16)).take(2)
}

/// A shuffle that hands each of a word's four groups `bytes` of it (-1: a 0),
/// for a word in every 64-bit lane.
#[cfg(target_feature = "avx2")]
const fn four_words(bytes: [[i8; 2]; 4]) -> [i8; 32] {
    let mut lanes = [-1i8; 32];
    let mut at = 0;
    while at < 32 {
        let byte = bytes[at % 8 / 2][at % 2];
        if byte >= 0 {
            lanes[at] = byte + (at % 16 / 8 * 8) as i8;
        }
        at += 1;
    }
    lanes
}

/// Bytes `at` to `at + 3` as one word.
#[inline(always)]
fn four_bytes(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Two rows of four values as one of eight.
#[inline(always)]
fn two_rows(first: u32, second: u32) -> u64 {
    u64::from(first) | u64::from(second) << 32
}

/// The scales a block of weights asks for: each run's the least whose largest
/// value reaches the run's largest weight.
///
/// This and the search beside it are not llama.cpp's quantizers, which weigh
/// each value by how often it matters (an importance matrix) and move scales
/// and rows together: nothing here writes a model file. They make blocks for
/// tests, and for the callers of `QTensor::quantize` that name any type.
struct Asked {
    d: f16,
    scales: Vec<u32>,
}

impl Asked {
    fn of(xs: &[f32], run: usize, most: f32, levels: u32) -> Self {
        let needs: Vec<f32> = xs
            .chunks_exact(run)
            .map(|x| x.iter().fold(0f32, |a, x| a.max(x.abs())) / most)
            .collect();
        let largest = needs.iter().copied().fold(0f32, f32::max);
        let d = f16::from_f32(largest / odd(levels - 1) as f32);
        let scales = needs
            .iter()
            .map(|need| match d.to_f32() {
                0.0 => 0,
                d => (((need / d - 1.0) / 2.0).ceil().max(0.0) as u32).min(levels - 1),
            })
            .collect();
        Self { d, scales }
    }

    /// What a whole step of run `run` is worth.
    fn step(&self, run: usize) -> f32 {
        self.d.to_f32() * odd(self.scales[run]) as f32
    }

    /// Sixteen 4-bit scales, two a byte.
    fn packed_scales(&self) -> [u8; QK_K / 32] {
        std::array::from_fn(|at| (self.scales[2 * at] | self.scales[2 * at + 1] << 4) as u8)
    }
}

/// The row whose magnitudes, times `step`, lie nearest `xs`'s.
fn nearest<const N: usize>(xs: &[f32], step: f32, rows: impl Iterator<Item = [u8; N]>) -> usize {
    let apart = |row: [u8; N]| -> f32 {
        let each = row.iter().zip(xs);
        each.map(|(&g, x)| (f32::from(g) * step - x.abs()).powi(2)).sum()
    };
    let best = rows.map(apart).enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
    best.map_or(0, |(at, _)| at)
}

/// The IQ1 row nearest `xs`, shifted up (0) or down (1), and how far it lies.
fn nearest_shifted(xs: &[f32], step: f32, down: usize) -> (usize, f32) {
    let apart = |&row: &u64| -> f32 {
        let each = shifted(row, down).into_iter().zip(xs);
        each.map(|(g, x)| (f32::from(g) * step - x).powi(2)).sum()
    };
    let rows = IQ1S.iter().map(apart).enumerate();
    rows.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0))
}

fn signs_of(xs: &[f32]) -> u8 {
    let each = xs.iter().enumerate();
    each.fold(0, |bits, (j, x)| bits | u8::from(*x < 0.0) << j)
}

/// The signs of eight weights where only an even number may be negative: the
/// smallest weight's gives way.
fn even_signs(xs: &[f32]) -> u8 {
    let signs = signs_of(xs);
    if signs.count_ones() % 2 == 0 {
        return signs;
    }
    let least = (0..8).min_by(|&a, &b| xs[a].abs().total_cmp(&xs[b].abs()));
    signs ^ 1 << least.unwrap_or(0)
}

fn to_float<G: Grid>(xs: &[G], ys: &mut [f32]) {
    debug_assert!(ys.len().is_multiple_of(QK_K), "{} weights", ys.len());
    let mut rows = [0; QK_K / 4];
    for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_K)) {
        let d = x.scale();
        x.rows(&mut rows);
        for (run, ys) in ys.chunks_exact_mut(WEIGHTS).enumerate() {
            let run = x.run(run, &rows);
            let steps = [0, 1].map(|half| d * run.scale(half) as f32 * G::STEP);
            for (i, (y, v)) in ys.iter_mut().zip(run.values::<G>()).enumerate() {
                *y = steps[i / RUN] * f32::from(v);
            }
        }
    }
}

/// The product with no SIMD: a block's whole-number sum, then its one float.
fn dot_plain<G: Grid>(n: usize, xs: &[G], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(n.is_multiple_of(QK_K), "{n} is not divisible by {QK_K}");
    let mut rows = [0; QK_K / 4];
    let mut sumf = 0f32;
    for (x, y) in xs.iter().zip(ys) {
        x.rows(&mut rows);
        let mut sum = 0i32;
        for (at, q8) in y.qs.chunks_exact(WEIGHTS).enumerate() {
            let run = x.run(at, &rows);
            let values = run.values::<G>();
            let halves = values.chunks_exact(RUN).zip(q8.chunks_exact(RUN));
            for (half, (values, q8)) in halves.enumerate() {
                let each = values.iter().zip(q8);
                let products: i32 = each.map(|(&v, &q)| i32::from(v) * i32::from(q)).sum();
                sum += products * run.scale(half);
            }
        }
        sumf += x.scale() * y.d * sum as f32;
    }
    G::STEP * sumf
}

/// One column against `R` rows, taken apart once: each row's sums and their order
/// are the one-row product's, so several rows are each the same bits.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn dot_some<G: Grid, const R: usize>(
    xs: &[G],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut rows = [0; QK_K / 4];
    let mut accum = [_mm256_setzero_ps(); R];
    for (i, x) in xs.iter().enumerate() {
        let d = x.scale();
        x.rows(&mut rows);
        let mut sums = [_mm256_setzero_si256(); R];
        for at in 0..RUNS {
            let run = x.run(at, &rows);
            let (magnitudes, signs) = run.magnitudes_and_signs::<G>();
            let scales = run.scales_16::<G>();
            for (r, sum) in sums.iter_mut().enumerate() {
                let q8 = ys[r * kb + i].qs.as_ptr().add(WEIGHTS * at);
                let q8 = _mm256_sign_epi8(_mm256_loadu_si256(q8.cast()), signs);
                let pairs = _mm256_maddubs_epi16(magnitudes, q8);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, scales));
            }
        }
        for (r, (accum, sum)) in accum.iter_mut().zip(sums).enumerate() {
            let d = _mm256_set1_ps(d * ys[r * kb + i].d);
            *accum = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), *accum);
        }
    }
    for (out, accum) in out.iter_mut().zip(accum) {
        *out = G::STEP * super::avx::hsum_float_8(accum);
    }
}

/// [`dot_some`] on ARM, as `neon::dot_iq4_xs_q8k_rows` is built.
#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn dot_some<G: Grid, const R: usize>(
    xs: &[G],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let mut rows = [0; QK_K / 4];
    let mut sumf = [0f32; R];
    for (i, x) in xs.iter().enumerate() {
        let d = x.scale();
        x.rows(&mut rows);
        let mut sums = [vdupq_n_s32(0); R];
        for at in 0..RUNS {
            let run = x.run(at, &rows);
            for half in 0..2 {
                let values = run.half::<G>(half);
                for (r, sum) in sums.iter_mut().enumerate() {
                    let q8 = vld1q_s8(ys[r * kb + i].qs.as_ptr().add(WEIGHTS * at + RUN * half));
                    let products = super::neon::vdotq_s32(values, q8);
                    *sum = vmlaq_n_s32(*sum, products, run.scale(half));
                }
            }
        }
        for (r, (sumf, sum)) in sumf.iter_mut().zip(sums).enumerate() {
            *sumf += d * ys[r * kb + i].d * vaddvq_s32(sum) as f32;
        }
    }
    for (out, sumf) in out.iter_mut().zip(sumf) {
        *out = G::STEP * sumf;
    }
}

#[cfg(not(any(target_feature = "avx2", target_feature = "neon")))]
unsafe fn dot_some<G: Grid, const R: usize>(
    xs: &[G],
    ys: &[BlockQ8K],
    kb: usize,
    out: &mut [f32],
) {
    for (r, out) in out.iter_mut().enumerate().take(R) {
        *out = dot_plain(kb * QK_K, xs, &ys[r * kb..(r + 1) * kb]);
    }
}

fn dot_rows<G: Grid>(n: usize, xs: &[G], ys: &[BlockQ8K], rows: usize, out: &mut [f32]) {
    debug_assert!(n.is_multiple_of(QK_K), "{n} is not divisible by {QK_K}");
    let kb = n / QK_K;
    // The kernels below read `kb` blocks of the column and of every row.
    assert!(xs.len() >= kb && ys.len() >= rows * kb && out.len() >= rows);
    let xs = &xs[..kb];
    let mut at = 0;
    while at < rows {
        let (ys, out) = (&ys[at * kb..], &mut out[at..rows]);
        at += match rows - at {
            1 => {
                unsafe { dot_some::<G, 1>(xs, ys, kb, out) };
                1
            }
            2..=3 => {
                unsafe { dot_some::<G, 2>(xs, ys, kb, out) };
                2
            }
            4..=7 => {
                unsafe { dot_some::<G, 4>(xs, ys, kb, out) };
                4
            }
            _ => {
                unsafe { dot_some::<G, 8>(xs, ys, kb, out) };
                8
            }
        };
    }
}

macro_rules! low_bit_formats {
    ($($block:ident: $dtype:ident),* $(,)?) => {$(
        impl GgmlType for $block {
            const DTYPE: GgmlDType = GgmlDType::$dtype;
            const BLCK_SIZE: usize = QK_K;
            type VecDotType = BlockQ8K;

            fn to_float(xs: &[Self], ys: &mut [f32]) {
                to_float(xs, ys)
            }

            fn from_float(xs: &[f32], ys: &mut [Self]) {
                debug_assert_eq!(xs.len(), ys.len() * QK_K);
                for (x, y) in xs.chunks_exact(QK_K).zip(ys) {
                    *y = Self::pack(x);
                }
            }

            fn vec_dot(n: usize, xs: &[Self], ys: &[BlockQ8K]) -> f32 {
                let mut out = [0f32];
                dot_rows(n, xs, ys, 1, &mut out);
                out[0]
            }

            fn vec_dot_rows(
                n: usize,
                xs: &[Self],
                ys: &[BlockQ8K],
                rows: usize,
                out: &mut [f32],
            ) {
                dot_rows(n, xs, ys, rows, out)
            }

            fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[BlockQ8K]) -> f32 {
                dot_plain(n, xs, ys)
            }
        }
    )*};
}
low_bit_formats! {
    BlockIq2Xxs: Iq2Xxs,
    BlockIq2Xs: Iq2Xs,
    BlockIq2S: Iq2S,
    BlockIq3Xxs: Iq3Xxs,
    BlockIq3S: Iq3S,
    BlockIq1S: Iq1S,
    BlockIq1M: Iq1M,
}

/// A block of small whole values, -1 to 2, under one scale, multiplied with Q8_0
/// rows: Q2_0 and PQ2_0. Each is only the way its values are taken apart,
/// once for all the rows of a call.
trait Small: GgmlType<VecDotType = BlockQ8_0> {
    /// Its activation blocks: runs of 32 values.
    const RUNS: usize = Self::BLCK_SIZE / QK8_0;
    fn scale(&self) -> f32;
    /// Value `i`, in steps of the scale.
    fn value(&self, i: usize) -> i8;
    /// The values, 32 a register, `RUNS` of them (the rest unspecified), and
    /// their magnitudes.
    #[cfg(target_feature = "avx2")]
    unsafe fn taken(&self) -> [[std::arch::x86_64::__m256i; 2]; 4];
    #[cfg(target_feature = "neon")]
    unsafe fn taken(&self) -> [std::arch::aarch64::int8x16x2_t; 4];
}

/// Two bits a value at `qs`, 32 of them, each less one.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn two_bits(qs: *const u8) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    // A nibble's low and high pair of bits, each less one.
    let low = _mm_setr_epi8(-1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2);
    let high = _mm_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2);
    let nibble = _mm_set1_epi8(0x0F);
    let q = _mm_loadl_epi64(qs.cast());
    let first = _mm_and_si128(q, nibble);
    let second = _mm_and_si128(_mm_srli_epi16(q, 4), nibble);
    let nibbles = _mm_unpacklo_epi8(first, second);
    let (a, b) = (_mm_shuffle_epi8(low, nibbles), _mm_shuffle_epi8(high, nibbles));
    let values = _mm256_set_m128i(_mm_unpackhi_epi8(a, b), _mm_unpacklo_epi8(a, b));
    [values, _mm256_abs_epi8(values)]
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn two_bits(qs: *const u8) -> std::arch::aarch64::int8x16x2_t {
    use std::arch::aarch64::*;
    let low: [i8; 16] = [-1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2];
    let high: [i8; 16] = [-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let (low, high) = (vld1q_s8(low.as_ptr()), vld1q_s8(high.as_ptr()));
    let q = vld1_u8(qs);
    let nibbles = vzip_u8(vand_u8(q, vdup_n_u8(0x0F)), vshr_n_u8::<4>(q));
    let nibbles = vcombine_u8(nibbles.0, nibbles.1);
    vzipq_s8(vqtbl1q_s8(low, nibbles), vqtbl1q_s8(high, nibbles))
}

macro_rules! two_bit_block {
    ($block:ty, $dtype:ident) => {
        impl Small for $block {
            fn scale(&self) -> f32 {
                self.d.to_f32()
            }

            #[inline(always)]
            fn value(&self, i: usize) -> i8 {
                (self.qs[i / 4] >> (2 * (i % 4)) & 3) as i8 - 1
            }

            #[cfg(target_feature = "avx2")]
            #[inline(always)]
            unsafe fn taken(&self) -> [[std::arch::x86_64::__m256i; 2]; 4] {
                let mut out = [[std::arch::x86_64::_mm256_setzero_si256(); 2]; 4];
                for (run, out) in out.iter_mut().take(Self::RUNS).enumerate() {
                    *out = two_bits(self.qs.as_ptr().add(8 * run));
                }
                out
            }

            #[cfg(target_feature = "neon")]
            #[inline(always)]
            unsafe fn taken(&self) -> [std::arch::aarch64::int8x16x2_t; 4] {
                use std::arch::aarch64::{int8x16x2_t, vdupq_n_s8};
                let mut out = [int8x16x2_t(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
                for (run, out) in out.iter_mut().take(Self::RUNS).enumerate() {
                    *out = two_bits(self.qs.as_ptr().add(8 * run));
                }
                out
            }
        }

        small_block!($block, GgmlDType::$dtype, |xs: &[f32], id: f32, y: &mut $block| {
            y.qs.fill(0);
            for (i, x) in xs.iter().enumerate() {
                let q = ((x * id).round() as i32 + 1).clamp(0, 3) as u8;
                y.qs[i / 4] |= q << (2 * (i % 4));
            }
        });
    };
}

/// [`GgmlType`] for a [`Small`] block: `$pack(values, steps a one, block)` stores
/// the values, which llama.cpp's `quantize_row_*_ref` of each scale by the largest
/// magnitude.
macro_rules! small_block {
    ($block:ty, $dtype:expr, $pack:expr) => {
        impl GgmlType for $block {
            const DTYPE: GgmlDType = $dtype;
            const BLCK_SIZE: usize = <$block>::HOLDS;
            type VecDotType = BlockQ8_0;

            fn to_float(xs: &[Self], ys: &mut [f32]) {
                for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(Self::BLCK_SIZE)) {
                    let d = x.scale();
                    for (i, y) in ys.iter_mut().enumerate() {
                        *y = f32::from(x.value(i)) * d;
                    }
                }
            }

            fn from_float(xs: &[f32], ys: &mut [Self]) {
                debug_assert_eq!(xs.len(), ys.len() * Self::BLCK_SIZE);
                for (xs, y) in xs.chunks_exact(Self::BLCK_SIZE).zip(ys) {
                    let d = xs.iter().fold(0f32, |most, x| most.max(x.abs()));
                    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                    y.d = f16::from_f32(d);
                    $pack(xs, id, y);
                }
            }

            #[allow(unreachable_code)]
            fn vec_dot(n: usize, xs: &[Self], ys: &[BlockQ8_0]) -> f32 {
                #[cfg(any(target_feature = "avx2", target_feature = "neon"))]
                {
                    let mut out = [0f32];
                    small_rows(n, xs, ys, 1, &mut out);
                    return out[0];
                }
                Self::vec_dot_unopt(n, xs, ys)
            }

            #[allow(unreachable_code)]
            fn vec_dot_rows(n: usize, xs: &[Self], ys: &[BlockQ8_0], rows: usize, out: &mut [f32]) {
                #[cfg(any(target_feature = "avx2", target_feature = "neon"))]
                return small_rows(n, xs, ys, rows, out);

                super::k_quants::vec_dot_rows_generic::<Self>(n, xs, ys, rows, out)
            }

            fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[BlockQ8_0]) -> f32 {
                debug_assert!(n.is_multiple_of(Self::BLCK_SIZE), "{n} is not whole blocks");
                let mut sumf = 0f32;
                for (x, ys) in xs.iter().zip(ys.chunks_exact(Self::RUNS)) {
                    let runs = ys.iter().enumerate().map(|(run, y)| {
                        let each = y.qs.iter().enumerate();
                        let sum: i32 = each
                            .map(|(i, &q)| i32::from(x.value(run * QK8_0 + i)) * i32::from(q))
                            .sum();
                        y.d.to_f32() * sum as f32
                    });
                    sumf += x.scale() * runs.sum::<f32>();
                }
                sumf
            }
        }
    };
}

impl BlockQ2_0 {
    const HOLDS: usize = QK2_0;
}
impl BlockPq2_0 {
    const HOLDS: usize = QK_TERNARY;
}
two_bit_block!(BlockQ2_0, Q2_0);
two_bit_block!(BlockPq2_0, Pq2_0);

const POWERS_OF_3: [u8; 5] = [1, 3, 9, 27, 81];

/// One column of a [`Small`] type against `rows` rows, each block's values taken
/// apart once for up to four of them.
#[cfg(any(target_feature = "avx2", target_feature = "neon"))]
fn small_rows<B: Small>(n: usize, xs: &[B], ys: &[BlockQ8_0], rows: usize, out: &mut [f32]) {
    debug_assert!(n.is_multiple_of(B::BLCK_SIZE), "{n} is not whole blocks of {}", B::BLCK_SIZE);
    let (nb, kb) = (n / B::BLCK_SIZE, n / QK8_0);
    // The kernels below read that many blocks of the column and of every row.
    assert!(xs.len() >= nb && ys.len() >= rows * kb && out.len() >= rows);
    let xs = &xs[..nb];
    let mut at = 0;
    while at < rows {
        let (ys, out) = (&ys[at * kb..], &mut out[at..rows]);
        at += match rows - at {
            1 => {
                unsafe { small_some::<B, 1>(xs, ys, kb, out) };
                1
            }
            2..=3 => {
                unsafe { small_some::<B, 2>(xs, ys, kb, out) };
                2
            }
            _ => {
                unsafe { small_some::<B, 4>(xs, ys, kb, out) };
                4
            }
        };
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn small_some<B: Small, const R: usize>(xs: &[B], ys: &[BlockQ8_0], kb: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut accum = [_mm256_setzero_ps(); R];
    for (i, x) in xs.iter().enumerate() {
        let d = x.scale();
        for (run, [values, magnitudes]) in x.taken().into_iter().take(B::RUNS).enumerate() {
            for (r, accum) in accum.iter_mut().enumerate() {
                let y = &ys[r * kb + B::RUNS * i + run];
                let q8 = _mm256_loadu_si256(y.qs.as_ptr().cast());
                let pairs = _mm256_maddubs_epi16(magnitudes, _mm256_sign_epi8(q8, values));
                let sum = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
                *accum = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d.to_f32()), sum, *accum);
            }
        }
    }
    for (out, accum) in out.iter_mut().zip(accum) {
        *out = super::avx::hsum_float_8(accum);
    }
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn small_some<B: Small, const R: usize>(xs: &[B], ys: &[BlockQ8_0], kb: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let mut accum = [vdupq_n_f32(0.0); R];
    for (i, x) in xs.iter().enumerate() {
        let d = x.scale();
        for (run, values) in x.taken().into_iter().take(B::RUNS).enumerate() {
            for (r, accum) in accum.iter_mut().enumerate() {
                let y = &ys[r * kb + B::RUNS * i + run];
                let sum = vaddq_s32(
                    super::neon::vdotq_s32(values.0, vld1q_s8(y.qs.as_ptr())),
                    super::neon::vdotq_s32(values.1, vld1q_s8(y.qs.as_ptr().add(16))),
                );
                *accum = vmlaq_n_f32(*accum, vcvtq_f32_s32(sum), d * y.d.to_f32());
            }
        }
    }
    for (out, accum) in out.iter_mut().zip(accum) {
        *out = vaddvq_f32(accum);
    }
}

/// The digits of base 3 a byte of PTQ1_0 holds.
const DIGITS: usize = 5;

/// Where value `i` of a PTQ1_0 block is read: which digit, of which byte of a register whose
/// halves hold the block's bytes 0-15 and 12-27 (`digit_registers`).
const fn digit_of(i: usize) -> (usize, usize) {
    match i {
        0..80 => (i / 16, i % 16),
        80..120 => ((i - 80) / 8, 20 + i % 8),
        _ => ((i - 120) / 2, 28 + i % 2),
    }
}

/// 128 activations at eight bits under one scale, in their order, and that scale.
fn rounded(xs: &[f32]) -> ([i8; QK_TERNARY], f32) {
    // Eight at a time, which the compiler makes one register of.
    let mut most = [0f32; 8];
    for xs in xs.chunks_exact(8) {
        for (most, x) in most.iter_mut().zip(xs) {
            let x = x.abs();
            *most = if x > *most { x } else { *most };
        }
    }
    let d = most.into_iter().fold(0f32, f32::max) / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut q = [0i8; QK_TERNARY];
    for (q, x) in q.iter_mut().zip(xs) {
        *q = (x * id).round_ties_even() as i32 as i8;
    }
    (q, d)
}

/// The same 128 as they are and their sum: what the repacked kernel reads (`repack::KindPtq`).
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockQ8Ternary {
    pub(super) qs: [i8; QK_TERNARY],
    pub(super) sum: i32,
    pub(super) d: f32,
}

impl GgmlType for BlockQ8Ternary {
    /// Never stored, as [`BlockQ8Digits`].
    const DTYPE: GgmlDType = GgmlDType::Q8_0;
    const BLCK_SIZE: usize = QK_TERNARY;
    type VecDotType = Self;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_TERNARY)) {
            for (y, &q) in ys.iter_mut().zip(&x.qs) {
                *y = f32::from(q) * x.d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(xs.len(), ys.len() * QK_TERNARY);
        for (xs, y) in xs.chunks_exact(QK_TERNARY).zip(ys) {
            (y.qs, y.d) = rounded(xs);
            y.sum = y.qs.iter().map(|&q| i32::from(q)).sum();
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self]) -> f32 {
        let block = |(x, y): (&Self, &Self)| {
            let sum: i32 = x.qs.iter().zip(&y.qs).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
            sum as f32 * x.d * y.d
        };
        xs.iter().zip(ys).take(n / QK_TERNARY).map(block).sum()
    }
}

/// 128 activations at eight bits under one scale, laid where a PTQ1_0 block's digits come out.
///
/// The bytes of a PTQ1_0 block are multiplied by 3 four times over and every byte gives a value
/// each time, so its values come out byte by byte and not in their order. Putting them in order
/// took a third of the product's time, for every block of every row of the weight; the activations
/// are put in THEIR order once. And a row past the first costs five multiplications and as many
/// additions, its bytes read where they lie.
///
/// Prior art: llama.cpp's TQ1_0 (`ggml_vec_dot_tq1_0_q8_K`, AVX2) is a format whose values are
/// stored so that they come out in the activations' order, and adds digits that are the weights
/// plus one; PTQ1_0 is not, and its makers' kernels sort its bytes in every block (PrismML's
/// llama.cpp, `ggml_vec_dot_ptq1_0_q8_0`). One scale every 128 values where Q8_0 has one every 32:
/// the activations of these models are turned (`super::turn`), which leaves no outliers in them.
#[derive(Debug, Clone, PartialEq)]
#[repr(C, align(32))]
pub struct BlockQ8Digits {
    qs: [[i8; 32]; DIGITS],
    /// Less the sum of the values, in the pairs AVX2 adds up: the digits are the weights plus one.
    less: [i16; 16],
    d: f32,
}

impl GgmlType for BlockQ8Digits {
    /// Never stored, so it has no number of its own: what its values are.
    const DTYPE: GgmlDType = GgmlDType::Q8_0;
    const BLCK_SIZE: usize = QK_TERNARY;
    type VecDotType = Self;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_TERNARY)) {
            for (i, y) in ys.iter_mut().enumerate() {
                let (digit, byte) = digit_of(i);
                *y = f32::from(x.qs[digit][byte]) * x.d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(xs.len(), ys.len() * QK_TERNARY);
        for (xs, y) in xs.chunks_exact(QK_TERNARY).zip(ys) {
            let q;
            (q, y.d) = rounded(xs);
            for (digit, laid) in y.qs.iter_mut().enumerate() {
                *laid = [0; 32];
                laid[..16].copy_from_slice(&q[16 * digit..][..16]);
                laid[20..28].copy_from_slice(&q[80 + 8 * digit..][..8]);
                if digit < 4 {
                    laid[28..30].copy_from_slice(&q[120 + 2 * digit..][..2]);
                }
            }
            for (pair, less) in y.less.iter_mut().enumerate() {
                let of = |laid: &[i8; 32]| i16::from(laid[2 * pair]) + i16::from(laid[2 * pair + 1]);
                *less = -y.qs.iter().map(of).sum::<i16>();
            }
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self]) -> f32 {
        let block = |(x, y): (&Self, &Self)| {
            let pairs = x.qs.as_flattened().iter().zip(y.qs.as_flattened());
            let sum: i32 = pairs.map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
            sum as f32 * x.d * y.d
        };
        xs.iter().zip(ys).take(n / QK_TERNARY).map(block).sum()
    }
}

impl BlockPtq1_0 {
    fn scale(&self) -> f32 {
        self.d.to_f32()
    }

    /// Value `i`, in steps of the scale.
    #[inline(always)]
    fn value(&self, i: usize) -> i8 {
        let (byte, n) = match i {
            0..80 => (self.qs[i % 16], i / 16),
            80..120 => (self.qs[16 + i % 8], (i - 80) / 8),
            _ => (self.qh[i % 2], (i - 120) / 2),
        };
        ((u16::from(byte.wrapping_mul(POWERS_OF_3[n])) * 3) >> 8) as i8 - 1
    }

    /// Its scale, and its values plus one in their order.
    pub(super) fn digits(&self) -> (f16, [u8; QK_TERNARY]) {
        let mut out = [0u8; QK_TERNARY];
        for (n, power) in POWERS_OF_3.into_iter().enumerate() {
            let take = |out: &mut [u8], bytes: &[u8]| {
                for (out, byte) in out.iter_mut().zip(bytes) {
                    *out = ((u16::from(byte.wrapping_mul(power)) * 3) >> 8) as u8;
                }
            };
            take(&mut out[16 * n..][..16], &self.qs[..16]);
            take(&mut out[80 + 8 * n..][..8], &self.qs[16..]);
            if n < 4 {
                take(&mut out[120 + 2 * n..][..2], &self.qh);
            }
        }
        (self.d, out)
    }

    /// The block whose value `i` is `digit(i)` less one. The first of a byte's digits is its
    /// highest, and the byte a fraction of 256 that rounds up (llama.cpp
    /// `quantize_row_tq1_0_ref`): one of four digits is one of five with none.
    #[inline(always)]
    pub(super) fn of(d: f16, digits: &[u8; QK_TERNARY]) -> Self {
        // Every digit's share, then `ceil(q * 256 / 243)`.
        let whole = |q: u8| q + ((u16::from(q) * 13 + 242) / 243) as u8;
        let share = [81u8, 27, 9, 3, 1];
        let (mut first, mut second, mut last) = ([0u8; 16], [0u8; 8], [0u8; 2]);
        for (n, share) in share.into_iter().enumerate() {
            for (m, q) in first.iter_mut().enumerate() {
                *q += digits[16 * n + m] * share;
            }
            for (m, q) in second.iter_mut().enumerate() {
                *q += digits[80 + 8 * n + m] * share;
            }
            if n < 4 {
                for (m, q) in last.iter_mut().enumerate() {
                    *q += digits[120 + 2 * n + m] * share;
                }
            }
        }
        let mut out = Self { qs: [0; 24], qh: last.map(whole), d };
        for (to, q) in out.qs.iter_mut().zip(first.iter().chain(&second)) {
            *to = whole(*q);
        }
        out
    }
}

impl GgmlType for BlockPtq1_0 {
    const DTYPE: GgmlDType = GgmlDType::Ptq1_0;
    const BLCK_SIZE: usize = QK_TERNARY;
    type VecDotType = BlockQ8Digits;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (x, ys) in xs.iter().zip(ys.chunks_exact_mut(QK_TERNARY)) {
            let d = x.scale();
            for (i, y) in ys.iter_mut().enumerate() {
                *y = f32::from(x.value(i)) * d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(xs.len(), ys.len() * QK_TERNARY);
        for (xs, y) in xs.chunks_exact(QK_TERNARY).zip(ys) {
            let d = xs.iter().fold(0f32, |most, x| most.max(x.abs()));
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let digits = std::array::from_fn(|i| ((xs[i] * id).round() as i32 + 1).clamp(0, 2) as u8);
            *y = Self::of(f16::from_f32(d), &digits);
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[BlockQ8Digits]) -> f32 {
        let mut out = [0f32];
        Self::vec_dot_rows(n, xs, ys, 1, &mut out);
        out[0]
    }

    fn vec_dot_rows(n: usize, xs: &[Self], ys: &[BlockQ8Digits], rows: usize, out: &mut [f32]) {
        debug_assert!(n.is_multiple_of(QK_TERNARY), "{n} is not whole blocks");
        let nb = n / QK_TERNARY;
        // The kernels below read that many blocks of the column and of every row.
        assert!(xs.len() >= nb && ys.len() >= rows * nb && out.len() >= rows);
        let (xs, mut at) = (&xs[..nb], 0);
        while at < rows {
            let (ys, out) = (&ys[at * nb..], &mut out[at..rows]);
            // SAFETY: as many blocks as they read (above), of a build for the instructions.
            at += unsafe {
                match rows - at {
                    1 => digit_rows::<1>(xs, ys, out),
                    2 => digit_rows::<2>(xs, ys, out),
                    3 => digit_rows::<3>(xs, ys, out),
                    _ => digit_rows::<4>(xs, ys, out),
                }
            };
        }
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[BlockQ8Digits]) -> f32 {
        let block = |(x, y): (&Self, &BlockQ8Digits)| {
            let product = |i: usize| {
                let (digit, byte) = digit_of(i);
                i32::from(x.value(i)) * i32::from(y.qs[digit][byte])
            };
            (0..QK_TERNARY).map(product).sum::<i32>() as f32 * (x.scale() * y.d)
        };
        xs.iter().zip(ys).take(n / QK_TERNARY).map(block).sum()
    }
}

/// Three times each byte, modulo 256: what is left of a PTQ1_0 byte once its first digit is out.
/// Written out, for the compiler makes a chain of these one multiplication by 3, 9, 27 and 81,
/// which this processor has no instruction for at eight bits (15 instructions in place of 8).
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn thrice(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    let out;
    std::arch::asm!(
        "vpaddb {out}, {v}, {v}",
        "vpaddb {out}, {out}, {v}",
        v = in(ymm_reg) v,
        out = out(ymm_reg) out,
        options(pure, nomem, nostack, preserves_flags),
    );
    out
}

/// One column against `R` rows of `xs.len()` blocks each, its digits taken out once for them
/// all; answers `R`.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn digit_rows<const R: usize>(xs: &[BlockPtq1_0], ys: &[BlockQ8Digits], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    // A byte's digit is 0 up to 85, 1 up to 170 and 2 past it: compared 128 further on, for the
    // instructions compare signed bytes (three times 128 is 128 further on again).
    let (none, two) = (_mm256_set1_epi8(-43), _mm256_set1_epi8(42));
    let (zero, ones) = (_mm256_setzero_si256(), _mm256_set1_epi16(1));
    let mut accum = [_mm256_setzero_ps(); R];
    for (i, x) in xs.iter().enumerate() {
        let bytes = (x as *const BlockPtq1_0).cast::<u8>();
        let halves = (_mm_loadu_si128(bytes.cast()), _mm_loadu_si128(bytes.add(12).cast()));
        let mut v = _mm256_xor_si256(_mm256_set_m128i(halves.1, halves.0), _mm256_set1_epi8(-128));
        let mut sums = [zero; R];
        for digit in 0..DIGITS {
            if digit > 0 {
                v = thrice(v);
            }
            let past_none = _mm256_cmpgt_epi8(v, none);
            let digits = _mm256_sub_epi8(_mm256_sub_epi8(zero, past_none), _mm256_cmpgt_epi8(v, two));
            for (r, sum) in sums.iter_mut().enumerate() {
                let y = ys.get_unchecked(r * xs.len() + i).qs.as_ptr().add(digit);
                // At most 2 * 2 * 127 a pair and a digit: 2,540 of the 32,767.
                *sum = _mm256_add_epi16(*sum, _mm256_maddubs_epi16(digits, _mm256_load_si256(y.cast())));
            }
        }
        let d = x.scale();
        for (r, (sum, accum)) in sums.into_iter().zip(&mut accum).enumerate() {
            let y = ys.get_unchecked(r * xs.len() + i);
            let sum = _mm256_add_epi16(sum, _mm256_load_si256(y.less.as_ptr().cast()));
            let sum = _mm256_cvtepi32_ps(_mm256_madd_epi16(sum, ones));
            *accum = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), sum, *accum);
        }
    }
    for (out, accum) in out.iter_mut().zip(accum) {
        *out = super::avx::hsum_float_8(accum);
    }
    R
}

#[cfg(target_feature = "neon")]
#[inline(always)]
unsafe fn digit_rows<const R: usize>(xs: &[BlockPtq1_0], ys: &[BlockQ8Digits], out: &mut [f32]) -> usize {
    use std::arch::aarch64::*;
    let (none, two) = (vdupq_n_u8(85), vdupq_n_u8(170));
    let mut accum = [vdupq_n_f32(0.0); R];
    for (i, x) in xs.iter().enumerate() {
        let bytes = (x as *const BlockPtq1_0).cast::<u8>();
        let halves = [vld1q_u8(bytes), vld1q_u8(bytes.add(12))];
        let mut sums = [vdupq_n_s32(0); R];
        for (digit, power) in POWERS_OF_3.into_iter().enumerate() {
            for (half, v) in halves.into_iter().enumerate() {
                let v = vmulq_u8(v, vdupq_n_u8(power));
                let (none, two) = (vcleq_u8(v, none), vcgtq_u8(v, two));
                let values = vsubq_s8(vreinterpretq_s8_u8(none), vreinterpretq_s8_u8(two));
                for (r, sum) in sums.iter_mut().enumerate() {
                    let y = ys.get_unchecked(r * xs.len() + i).qs.as_ptr().add(digit);
                    let y = vld1q_s8(y.cast::<i8>().add(16 * half));
                    *sum = vaddq_s32(*sum, super::neon::vdotq_s32(values, y));
                }
            }
        }
        let d = x.scale();
        for (r, (sum, accum)) in sums.into_iter().zip(&mut accum).enumerate() {
            let y = ys.get_unchecked(r * xs.len() + i);
            *accum = vmlaq_n_f32(*accum, vcvtq_f32_s32(sum), d * y.d);
        }
    }
    for (out, accum) in out.iter_mut().zip(accum) {
        *out = vaddvq_f32(accum);
    }
    R
}

/// A build without vectors: each row by itself.
#[cfg(not(any(target_feature = "avx2", target_feature = "neon")))]
unsafe fn digit_rows<const R: usize>(xs: &[BlockPtq1_0], ys: &[BlockQ8Digits], out: &mut [f32]) -> usize {
    for (out, ys) in out.iter_mut().zip(ys.chunks(xs.len().max(1))).take(R) {
        *out = BlockPtq1_0::vec_dot_unopt(xs.len() * QK_TERNARY, xs, ys);
    }
    R
}

/// Two bits a value as PTQ1_0, which is the same numbers in 18% to 22% fewer bytes and has the
/// kernels (`digit_rows`, a card's `swarm_ptq1_0_rows*`): `None` for any other format, and for a
/// weight that holds what PTQ1_0 cannot, a fourth state or two scales in 128 values.
///
/// The makers of the Ternary Bonsai models publish each in all three packings, and the one with a
/// guess head inside in PQ2_0 alone. Off: `SWARMLLM_THREE_STATES=file`.
pub(crate) fn in_three_states(dtype: GgmlDType, bytes: &[u8]) -> Option<Vec<BlockPtq1_0>> {
    use rayon::prelude::*;
    let size = three_states_from(dtype)?;
    let block = |bytes: &[u8]| -> Option<BlockPtq1_0> {
        let mut two_bits = [0u8; QK_TERNARY / 4];
        if dtype == GgmlDType::Pq2_0 {
            two_bits.copy_from_slice(&bytes[2..]);
        } else {
            let (one, other) = bytes.split_at(size / 2);
            if one[..2] != other[..2] {
                return None;
            }
            two_bits[..16].copy_from_slice(&one[2..]);
            two_bits[16..].copy_from_slice(&other[2..]);
        }
        if two_bits.iter().fold(0, |fourth, q| fourth | (q & (q >> 1))) & 0x55 != 0 {
            return None;
        }
        let digits = std::array::from_fn(|i| two_bits[i / 4] >> (2 * (i % 4)) & 3);
        Some(BlockPtq1_0::of(f16::from_le_bytes([bytes[0], bytes[1]]), &digits))
    };
    bytes.par_chunks_exact(size).with_min_len(1 << 12).map(block).collect()
}

/// The bytes 128 values take in a format [`in_three_states`] reads, where it is not turned off.
pub(crate) fn three_states_from(dtype: GgmlDType) -> Option<usize> {
    static AS_THE_FILE: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SWARMLLM_THREE_STATES").is_ok_and(|v| v == "file"));
    let size = match dtype {
        GgmlDType::Pq2_0 => std::mem::size_of::<BlockPq2_0>(),
        GgmlDType::Q2_0 => 2 * std::mem::size_of::<BlockQ2_0>(),
        _ => return None,
    };
    (!*AS_THE_FILE).then_some(size)
}
