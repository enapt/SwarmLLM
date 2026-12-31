//! One query row's attention on the processor: the ONE arithmetic both CPU
//! kernels compute it with, whichever forward the row is in (#179).
//!
//! A row's attention used to depend on the forward that carried it. The decode
//! kernel (`decode_attn`, one position) and the prompt kernel (`prefill_attn`,
//! several) summed in different orders, and the prompt kernel sized its key
//! tiles by the FORWARD, not by what the row can see, so the vectorised `exp`
//! split each row's scores differently with the prompt's length. Each result
//! was within ~1e-6 of the exact answer. None was reproducible across forwards.
//! A prompt-cache hit is exactly such a change: the cached prefix is skipped, so
//! the last prompt token runs alone, as a decode step. Llama-3.2-3B at
//! `temperature: 0` then gave one reply on a fresh node and another on every
//! repeat (FUTURE_WORK #179), and the same 55-token prompt gave different logits
//! at position 54 read in a 55- or a 56-token forward.
//!
//! The rule is Thinking Machines' "batch invariance" ("Defeating Nondeterminism
//! in LLM Inference", 2025): a token's reduction order must be identical whether
//! 0 or many tokens of its sequence are in the KV cache, so split the keys by a
//! fixed SIZE, never a fixed count. SGLang's deterministic mode does the same
//! with fixed split-KV sizes. Here that means:
//!
//! * **A row reads the keys from the first to the last its mask leaves
//!   visible** ([`visible_range`]). A causal prompt row at position `p` and a
//!   decode step at `p` both read `0..=p`; a windowed row reads its window
//!   whether the keys before it were cut off (a decode step) or masked (a
//!   prompt). Keys the mask hides at either end are not read at all, rather
//!   than read as `-inf`.
//! * **Keys go in fixed [`CHUNK`]s of ABSOLUTE position** — the caller says
//!   where its first key sits (`key_origin`), because a windowed layer hands
//!   attention its keys from the window's start, which moves with the forward
//!   (`LayerWeights::keys_in_window`). Per chunk:
//!   scores `dot(q, k) * scale` (then soft-cap, then mask), the chunk's max,
//!   `exp` over exactly the row's slice of the chunk, the sum, then `Σ p·v`
//!   ([`axpy`] in key order). A row's chunks are folded in chunk order
//!   ([`merge_into`], flash-attention's online merge), whether they were
//!   computed one after another or side by side.
//! * **One dot product and one [`axpy`] ARE the arithmetic; every loop here
//!   computes them, whatever its blocking.** A product is a fused multiply-add
//!   wherever the processor has one; a dot product runs eight lanes over the
//!   dimension and adds them as `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 +
//!   l7))`, the order the AVX2 kernel's horizontal adds take. The blocked loops
//!   change only how many rows and keys share a loaded vector
//!   (`the_vector_kernels_are_the_portable_arithmetic_exactly`), and
//!   `a_row_s_attention_does_not_depend_on_the_forward_it_is_in` pins the whole
//!   row bit for bit.
//!
//! The vector kernels are AVX2 + FMA, chosen at compile time as `fast_math`'s
//! are (gotcha #253: the x86-64-v3 and native builds have both), and NEON on
//! 64-bit ARM; every other build runs the portable twin. Each build is
//! invariant in itself; two builds need not agree with each other. Every kernel
//! reads f32, the half cache or the 8-bit cache ([`CacheElem`]), widening a
//! half, or an int8 times its block's scale, where it is loaded (#547, #606).
//!
//! What it does not cover: the matmul paths (`layers::matmul_attention`, where
//! a kernel declines, and every card) and the card's kernels. A card keeps
//! #179's behaviour; FUTURE_WORK #313.

use std::ops::Range;

/// Keys per chunk. Fixed, never derived from the thread count or the forward,
/// so every row splits its keys at the same places. 256 rows of K is 128 KB at
/// `d = 128`, inside L2.
pub(crate) const CHUNK: usize = 256;

/// One row's partial for one chunk: `[max, Σ exp, o[0..d]]`.
pub(crate) const fn partial_len(d: usize) -> usize {
    d + 2
}

/// The keys a row reads: from the first its mask leaves visible to one past
/// the last, or every key when there is no mask; empty when it sees none.
/// Masks here are additive with exact `-inf` for a hidden key
/// (`split::executor::causal_mask_with_spans`, `window_mask`), so a causal row
/// at position `p` reads `0..p + 1` whether the forward holds one position or
/// a whole prompt.
pub(crate) fn visible_range(mask_row: Option<&[f32]>, s_len: usize) -> Range<usize> {
    let Some(m) = mask_row else {
        return 0..s_len;
    };
    let m = &m[..s_len];
    match m.iter().position(|&x| x != f32::NEG_INFINITY) {
        None => 0..0,
        Some(first) => {
            first
                ..1 + m
                    .iter()
                    .rposition(|&x| x != f32::NEG_INFINITY)
                    .unwrap_or(first)
        }
    }
}

/// The absolute chunks keys `key_origin..key_origin + s_len` fall in.
pub(crate) fn chunks_spanned(key_origin: usize, s_len: usize) -> Range<usize> {
    if s_len == 0 {
        return 0..0;
    }
    key_origin / CHUNK..(key_origin + s_len - 1) / CHUNK + 1
}

/// The partials of `nr` query rows of one KV group against absolute chunk `ac`
/// (one of [`chunks_spanned`]).
///
/// `q`: the rows, `nr × d`, unscaled. `seen[r]`: row `r`'s [`visible_range`].
/// `k`, `v`: the group's planes, `s_len × d`, whose first key is at absolute
/// position `key_origin`. `mask(r)`: row `r`'s additive mask over all `s_len`
/// keys, if any. `scores`: scratch of at least `nr * CHUNK`. Writes `part`
/// (`nr × partial_len(d)`) whole; a row that sees no key of the chunk gets
/// max `-inf`, which [`merge_into`] skips.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_partials<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: &[f32],
    v: &[f32],
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    let s_len = k.len() / d;
    let keys = KeysFrom {
        k,
        v,
        first: 0,
        s_len,
        in_memory: true,
    };
    chunk_partials_at(
        q, seen, keys, d, key_origin, ac, mask, scale, softcap, scores, part,
    );
}

/// The keys `0..s_len` of a group as [`chunk_partials_at`] reads them: `k` and
/// `v` hold rows `first..` of them, at least to the chunk's last key. The two
/// planes are one storage, except where the 8-bit cache's keys are scored in
/// integers beside its values widened into scratch ([`chunk_partials_q8`]).
#[derive(Clone, Copy)]
pub(crate) struct KeysFrom<'a, K, V = K> {
    pub(crate) k: &'a [K],
    pub(crate) v: &'a [V],
    pub(crate) first: usize,
    pub(crate) s_len: usize,
    /// The planes are the cache itself, in memory — not a thread's widened
    /// scratch, already in its core's cache — so the chunk's values are
    /// fetched ahead while its scores are computed ([`prefetch_l2`]).
    pub(crate) in_memory: bool,
}

/// What a cache plane holds — f32, the half cache (#174) or the 8-bit cache
/// (#606) — as every kernel here reads it: as f32, a row of `d` values at a
/// time. Widening a half is exact, and so is an int8 times its block's f16
/// scale (8 + 11 significant bits), so a kernel reading either makes the very
/// products, in the very order, it makes from their widened copies (#547).
///
/// A row is addressed by where it STARTS, never by an element: an 8-bit row
/// keeps its scales after its values, so its rows are [`CacheElem::row_len`]
/// elements apart, not `d`.
pub(crate) trait CacheElem: Copy {
    /// Elements a row of `d` values is stored in.
    fn row_len(d: usize) -> usize;
    /// Value `x` of the row of `d` values at `row`.
    ///
    /// # Safety
    /// `row` must point at a whole row ([`CacheElem::row_len`]); `x < d`.
    unsafe fn value(row: *const Self, x: usize, d: usize) -> f32;
    /// Values `x..x + 8` of the row of `d` values at `row`, as eight f32 lanes.
    ///
    /// # Safety
    /// `row` must point at a whole row; `x` is a multiple of eight, `x + 8 <= d`.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe fn load8(row: *const Self, x: usize, d: usize) -> std::arch::x86_64::__m256;
    /// Values `x..x + 16` of the row of `d` values at `row`, as sixteen f32 lanes.
    ///
    /// # Safety
    /// `row` must point at a whole row; `x` is a multiple of sixteen, `x + 16 <= d`; the
    /// processor has AVX-512F.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    unsafe fn load16(row: *const Self, x: usize, d: usize) -> std::arch::x86_64::__m512;
    /// Values `x..x + 4` of the row of `d` values at `row`, as four f32 lanes.
    ///
    /// # Safety
    /// `row` must point at a whole row; `x` is a multiple of four, `x + 4 <= d`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn load4(row: *const Self, x: usize, d: usize) -> std::arch::aarch64::float32x4_t;
    /// The rows as the 8-bit cache's bytes, which only it has: what the
    /// integer scores read ([`QueryQ8`]).
    fn as_8bit_rows(_rows: &[Self]) -> Option<&[u8]> {
        None
    }
}

impl CacheElem for f32 {
    #[inline(always)]
    fn row_len(d: usize) -> usize {
        d
    }
    #[inline(always)]
    unsafe fn value(row: *const f32, x: usize, _d: usize) -> f32 {
        *row.add(x)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load8(row: *const f32, x: usize, _d: usize) -> std::arch::x86_64::__m256 {
        std::arch::x86_64::_mm256_loadu_ps(row.add(x))
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load16(row: *const f32, x: usize, _d: usize) -> std::arch::x86_64::__m512 {
        std::arch::x86_64::_mm512_loadu_ps(row.add(x))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(row: *const f32, x: usize, _d: usize) -> std::arch::aarch64::float32x4_t {
        std::arch::aarch64::vld1q_f32(row.add(x))
    }
}

impl CacheElem for half::f16 {
    #[inline(always)]
    fn row_len(d: usize) -> usize {
        d
    }
    #[inline(always)]
    unsafe fn value(row: *const half::f16, x: usize, _d: usize) -> f32 {
        (*row.add(x)).to_f32()
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load8(row: *const half::f16, x: usize, _d: usize) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        let p = row.add(x);
        // F16C's VCVTPH2PS: eight halves to eight singles, exact. Every
        // processor with AVX2 has it; a build that leaves it out widens one
        // element at a time to the same values (and `HALF_KERNELS` sends its
        // half cache through scratch instead).
        #[cfg(target_feature = "f16c")]
        {
            _mm256_cvtph_ps(_mm_loadu_si128(p.cast()))
        }
        #[cfg(not(target_feature = "f16c"))]
        {
            let w: [f32; 8] = std::array::from_fn(|i| (*p.add(i)).to_f32());
            _mm256_loadu_ps(w.as_ptr())
        }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load16(row: *const half::f16, x: usize, _d: usize) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        _mm512_cvtph_ps(_mm256_loadu_si256(row.add(x).cast()))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(row: *const half::f16, x: usize, _d: usize) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        let h = vld1_u16(row.add(x).cast::<u16>());
        let w: float32x4_t;
        // FCVTL: four halves to four singles, exact — base ARMv8 Advanced
        // SIMD, the instruction the `half` crate widens with
        // (`f16x4_to_f32x4_fp16`). Its intrinsic `vcvt_f32_f16` takes Rust's
        // unstable `f16` type.
        std::arch::asm!(
            "fcvtl {0:v}.4s, {1:v}.4h",
            out(vreg) w,
            in(vreg) h,
            options(pure, nomem, nostack)
        );
        w
    }
}

/// Values per scale in the 8-bit cache (#606): llama.cpp's `QK8_0`.
pub(crate) const Q8_BLOCK: usize = 32;

/// Bytes a row of `d` values takes in the 8-bit cache (#606): its `d` int8
/// values, then a little-endian f16 scale for each [`Q8_BLOCK`] of them — 136
/// at `d = 128`, against 256 as halves.
pub(crate) const fn q8_row_len(d: usize) -> usize {
    d + 2 * (d / Q8_BLOCK)
}

/// `x`, `d` values (`d` a multiple of [`Q8_BLOCK`]), as a row of the 8-bit
/// cache (#606). Per block: the scale `s = f16(amax / 127)`, at least f16's
/// smallest normal (2⁻¹⁴: no subnormal scale, so a row read back and written
/// again is the same row), and each value `clamp(round_ties_even(x / s),
/// ±127)` — by the f16 scale it is read back with. A block's largest value
/// lands on ±127 whichever way `s` rounded (within 2⁻¹¹ of `amax / 127`). A
/// NaN is written as 0.
///
/// Prior art: llama.cpp's `quantize_row_q8_0_ref` (`ggml-quants.c`): the same
/// block and scale, but its values rounded by `127 / amax`, before the scale
/// was rounded to f16.
pub(crate) fn quantize_q8_row(x: &[f32], out: &mut [u8]) {
    let d = x.len();
    assert!(d.is_multiple_of(Q8_BLOCK) && out.len() == q8_row_len(d));
    let (values, scales) = out.split_at_mut(d);
    let (blocks, _) = x.as_chunks::<Q8_BLOCK>();
    let (qs, _) = values.as_chunks_mut::<Q8_BLOCK>();
    for (b, (block, qb)) in blocks.iter().zip(qs.iter_mut()).enumerate() {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = half::f16::from_f32(amax / 127.0).max(half::f16::MIN_POSITIVE);
        let sf = s.to_f32();
        for (q, &v) in qb.iter_mut().zip(block) {
            *q = (v / sf).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
        scales[2 * b..2 * b + 2].copy_from_slice(&s.to_le_bytes());
    }
}

/// The values of a row of the 8-bit cache, `out.len()` of them — the
/// inverse of [`quantize_q8_row`], exact (an int8 times an f16 scale is an
/// f32). What a consumer that needs a cache's values rather than its kernels
/// reads (`kv_write::values_of`).
pub(crate) fn q8_row_values(row: &[u8], out: &mut [f32]) {
    let d = out.len();
    assert!(d.is_multiple_of(Q8_BLOCK) && row.len() == q8_row_len(d));
    let (values, scales) = row.split_at(d);
    let (qs, _) = values.as_chunks::<Q8_BLOCK>();
    let (outs, _) = out.as_chunks_mut::<Q8_BLOCK>();
    let (ss, _) = scales.as_chunks::<2>();
    for ((qb, ob), s) in qs.iter().zip(outs.iter_mut()).zip(ss) {
        let s = half::f16::from_le_bytes(*s).to_f32();
        for (o, &q) in ob.iter_mut().zip(qb) {
            *o = f32::from(q as i8) * s;
        }
    }
}

/// How many values a row of `row_len` bytes of the 8-bit cache holds — the
/// inverse of [`q8_row_len`]; `None` for a length no row has.
pub(crate) const fn q8_values_in(row_len: usize) -> Option<usize> {
    // A row is 34 bytes for every 32 values.
    if !row_len.is_multiple_of(Q8_BLOCK + 2) {
        return None;
    }
    Some(row_len / (Q8_BLOCK + 2) * Q8_BLOCK)
}

/// Value `x` of an 8-bit row of `d` values, worked out apart from every
/// kernel: what the tests hold the kernels to.
#[cfg(test)]
pub(crate) fn q8_value(row: &[u8], x: usize, d: usize) -> f32 {
    let s = d + 2 * (x / Q8_BLOCK);
    f32::from(row[x] as i8) * half::f16::from_le_bytes([row[s], row[s + 1]]).to_f32()
}

/// The f16 scale of value `x`'s block in the 8-bit row of `d` values at `row`.
///
/// # Safety
/// `row` must point at a whole row ([`q8_row_len`]); `x < d`.
#[inline(always)]
unsafe fn q8_scale(row: *const u8, x: usize, d: usize) -> half::f16 {
    half::f16::from_le_bytes(row.add(d + 2 * (x / Q8_BLOCK)).cast::<[u8; 2]>().read())
}

/// A byte of the 8-bit cache (#606): a row is `d` int8 values, then their
/// blocks' f16 scales ([`q8_row_len`], written by [`quantize_q8_row`]); value
/// `x` is its int8 times its block's scale, exactly. The kernels read the
/// bytes themselves, as they read halves (#547): widened into scratch first,
/// the half cache took 12.7 ms a step against a 7.2 ms read floor.
impl CacheElem for u8 {
    #[inline(always)]
    fn row_len(d: usize) -> usize {
        q8_row_len(d)
    }
    fn as_8bit_rows(rows: &[u8]) -> Option<&[u8]> {
        Some(rows)
    }
    #[inline(always)]
    unsafe fn value(row: *const u8, x: usize, d: usize) -> f32 {
        f32::from(*row.add(x) as i8) * q8_scale(row, x, d).to_f32()
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load8(row: *const u8, x: usize, d: usize) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // Eight bytes, sign-extended to eight int32 and made singles (exact),
        // times the block's scale (exact: 8 + 11 significant bits).
        let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(row.add(x).cast())));
        let s = q8_scale(row, x, d);
        #[cfg(target_feature = "f16c")]
        let s = _mm256_cvtph_ps(_mm_set1_epi16(s.to_bits() as i16));
        #[cfg(not(target_feature = "f16c"))]
        let s = _mm256_set1_ps(s.to_f32());
        _mm256_mul_ps(w, s)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    unsafe fn load16(row: *const u8, x: usize, d: usize) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // As `load8`: sixteen values share a block ([`Q8_BLOCK`]), so one scale.
        const { assert!(Q8_BLOCK.is_multiple_of(16)) };
        let w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(row.add(x).cast())));
        let s = _mm512_cvtph_ps(_mm256_set1_epi16(q8_scale(row, x, d).to_bits() as i16));
        _mm512_mul_ps(w, s)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(row: *const u8, x: usize, d: usize) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        // Four bytes, sign-extended twice (SXTL) and made singles (SCVTF),
        // times the block's scale widened by FCVTL in every lane.
        let q = vreinterpret_s8_u32(vdup_n_u32(row.add(x).cast::<u32>().read_unaligned()));
        let w = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(q))));
        let h = vdup_n_u16(q8_scale(row, x, d).to_bits());
        let s: float32x4_t;
        std::arch::asm!(
            "fcvtl {0:v}.4s, {1:v}.4h",
            out(vreg) s,
            in(vreg) h,
            options(pure, nomem, nostack)
        );
        vmulq_f32(w, s)
    }
}

/// The keys of chunk `ac` of a group of `s_len` keys whose first is at
/// absolute position `key_origin`, as indices into the group: `c0..c1`.
pub(crate) fn chunk_keys(key_origin: usize, s_len: usize, ac: usize) -> Range<usize> {
    let c0 = (ac * CHUNK).max(key_origin) - key_origin;
    let c1 = ((ac + 1) * CHUNK).min(key_origin + s_len) - key_origin;
    c0..c1
}

/// [`chunk_partials`] over a half cache (#174). The kernels read the halves
/// themselves and widen each vector in a register where it is used (#547),
/// so a chunk's loads interleave with its multiply-adds; before, the chunk was
/// widened into scratch in one burst and computed on after, and reading and
/// arithmetic never overlapped (Qwen2.5-3B's shape, 8 query rows a KV head:
/// 12.7 ms a step at 8,192 positions against a 7.2 ms read floor). Widening a
/// half is exact, so every product and sum is the one the scratch path makes,
/// in the same order — #179's bits hold, and a row reads the same values
/// whichever forward it is in. Q stays f32; llama.cpp rounds it to f16 for the
/// dot (`ggml-cpu/ops.cpp`, `q_to_vec_dot`).
///
/// That holds for a decode step's few rows. On 64-bit ARM a prompt task's
/// many rows widen the chunk into scratch first ([`half_widened_first`]):
/// their score tiles would widen each half again for every four rows. The
/// scratch path is also the whole answer in builds without the vector kernels.
///
/// Prior art: IPEX's paged attention (`PagedAttentionKrnl.cpp`, `_reduce_head`)
/// converts with `_mm512_cvtph_ps` straight into the FMA, and llama.cpp's
/// `kq_vec_dot` / `ggml_vec_mad_f16` convert each f16 row where it is used;
/// no shipped engine widens a chunk into scratch first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_partials_half<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: &[half::f16],
    v: &[half::f16],
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    let s_len = k.len() / d;
    assert!(v.len() >= s_len * d);
    if HALF_KERNELS && !half_widened_first(seen.len()) {
        let keys = KeysFrom {
            k,
            v,
            first: 0,
            s_len,
            in_memory: true,
        };
        chunk_partials_at(
            q, seen, keys, d, key_origin, ac, mask, scale, softcap, scores, part,
        );
    } else {
        chunk_partials_widened(
            q, seen, k, v, d, key_origin, ac, mask, scale, softcap, scores, part,
        );
    }
}

/// Whether this build's vector kernels read a half cache themselves (#547):
/// AVX2 + FMA + F16C (x86-64-v3 and every native build on a processor with
/// AVX2), and every 64-bit ARM (NEON's FCVTL). Every other build widens a
/// chunk into scratch first.
const HALF_KERNELS: bool = cfg!(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c"
    ),
    target_arch = "aarch64"
));

/// Whether a call of `rows` query rows widens a chunk of the half cache into
/// scratch before the f32 kernels read it, as before #547. On 64-bit ARM a
/// call of [`WIDEN_FIRST_ROWS`] rows or more does: its score tiles cover four
/// rows, so a prompt task's 128 would widen each half again 32 times, and on
/// CI's Apple M1 the prompt kernel over a half cache took 0.98-0.99 of the f32
/// kernel's time widened first against 1.09-1.12 read in registers (each arm
/// against the f32 run beside it, `attn_bench`, 2026-12-14). An x86 build
/// reads in registers: there Llama 3.2 3B read an 8K prompt at 83.8-84.0
/// tok/s against 82.9-83.6 widened first (`prefill_bench`, ABBA). A decode
/// step's few rows read in registers everywhere (#547). The same bits either
/// way (`a_half_chunk_read_in_registers_is_the_widened_chunk_exactly`).
/// `SWARMLLM_HALF_ATTN=widen` widens every call, `=registers` none — the A/B.
fn half_widened_first(rows: usize) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("SWARMLLM_HALF_ATTN").as_deref() {
        Ok("widen") => Some(true),
        Ok("registers") => Some(false),
        _ => None,
    });
    forced.unwrap_or(cfg!(target_arch = "aarch64") && rows >= WIDEN_FIRST_ROWS)
}

/// [`chunk_partials_half`] the way it ran before #547: the chunk's keys and
/// values widened to f32 in this thread's scratch (a chunk of keys and of
/// values, 256 KB at `d = 128`, which stays in the core's cache), then the f32
/// kernels.
#[allow(clippy::too_many_arguments)]
fn chunk_partials_widened<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: &[half::f16],
    v: &[half::f16],
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    use half::slice::HalfFloatSliceExt;
    let s_len = k.len() / d;
    let c = chunk_keys(key_origin, s_len, ac);
    let n = c.len() * d;
    WIDE.with(|wide| {
        let (k32, v32) = &mut *wide.borrow_mut();
        if k32.len() < n {
            k32.resize(n, 0.0);
            v32.resize(n, 0.0);
        }
        k[c.start * d..c.end * d].convert_to_f32_slice(&mut k32[..n]);
        v[c.start * d..c.end * d].convert_to_f32_slice(&mut v32[..n]);
        let keys = KeysFrom {
            k: &k32[..n],
            v: &v32[..n],
            first: c.start,
            s_len,
            in_memory: false,
        };
        chunk_partials_at(
            q, seen, keys, d, key_origin, ac, mask, scale, softcap, scores, part,
        );
    });
}

/// One group's keys or values as the cache stores them: f32, the half cache
/// (#174), or the 8-bit cache's rows (#606, [`q8_row_len`] bytes each).
#[derive(Clone, Copy)]
pub(crate) enum Plane<'a> {
    F32(&'a [f32]),
    F16(&'a [half::f16]),
    Q8(&'a [u8]),
}

impl Plane<'_> {
    /// Rows `keys` of these, `d` values each.
    pub(crate) fn rows(self, keys: Range<usize>, d: usize) -> Self {
        let wide = |row: usize| keys.start * row..keys.end * row;
        match self {
            Plane::F32(x) => Plane::F32(&x[wide(d)]),
            Plane::F16(x) => Plane::F16(&x[wide(d)]),
            Plane::Q8(x) => Plane::Q8(&x[wide(q8_row_len(d))]),
        }
    }
}

/// [`chunk_partials`], [`chunk_partials_half`] or the 8-bit cache's
/// [`chunk_partials_at`], as `k` and `v` are stored.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_partials_of<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: Plane<'_>,
    v: Plane<'_>,
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    match (k, v) {
        (Plane::F32(k), Plane::F32(v)) => chunk_partials(
            q, seen, k, v, d, key_origin, ac, mask, scale, softcap, scores, part,
        ),
        (Plane::F16(k), Plane::F16(v)) => chunk_partials_half(
            q, seen, k, v, d, key_origin, ac, mask, scale, softcap, scores, part,
        ),
        (Plane::Q8(k), Plane::Q8(v)) => chunk_partials_q8(
            q,
            seen,
            k,
            v,
            d,
            key_origin,
            ac,
            mask,
            scale,
            softcap,
            scores,
            part,
            q8_scores_in_integers(),
        ),
        _ => unreachable!("a layer's keys and values are kept in one storage"),
    }
}

/// [`chunk_partials_of`] over the 8-bit cache: its keys scored over the values
/// they hold, or in `integers` ([`QueryQ8`]); its values summed in registers,
/// or widened into scratch first for a call of many rows
/// ([`q8_widened_first`]) — the value sum is the same bits either way, so a
/// row's attention does not depend on the forward it is in (#179) in either
/// arithmetic.
#[allow(clippy::too_many_arguments)]
fn chunk_partials_q8<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: &[u8],
    v: &[u8],
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
    integers: bool,
) {
    let widened = q8_widened_first(seen.len());
    if !integers {
        if widened {
            return chunk_partials_q8_widened(
                q, seen, k, v, d, key_origin, ac, mask, scale, softcap, scores, part,
            );
        }
        let s_len = k.len() / q8_row_len(d);
        let keys = KeysFrom {
            k,
            v,
            first: 0,
            s_len,
            in_memory: true,
        };
        return chunk_partials_at(
            q, seen, keys, d, key_origin, ac, mask, scale, softcap, scores, part,
        );
    }
    let (nr, nb) = (seen.len(), d / Q8_BLOCK);
    let rs = q8_row_len(d);
    let s_len = k.len() / rs;
    QUERY_Q8.with(|cell| {
        let (qi, qs) = &mut *cell.borrow_mut();
        if qi.len() < nr * d {
            qi.resize(nr * d, 0);
        }
        if qs.len() < nr * nb {
            qs.resize(nr * nb, 0.0);
        }
        quantize_query_rows(&q[..nr * d], d, &mut qi[..nr * d], &mut qs[..nr * nb]);
        let query = QueryQ8 {
            qi: &qi[..nr * d],
            qs: &qs[..nr * nb],
        };
        if !widened {
            let keys = KeysFrom {
                k,
                v,
                first: 0,
                s_len,
                in_memory: true,
            };
            return chunk_partials_scored(
                q,
                Some(&query),
                seen,
                keys,
                d,
                key_origin,
                ac,
                mask,
                scale,
                softcap,
                scores,
                part,
            );
        }
        // A prompt task's many rows: the values widened once, as
        // `chunk_partials_q8_widened` does; the keys stay bytes, which the
        // integer scores read directly.
        let c = chunk_keys(key_origin, s_len, ac);
        let n = c.len() * d;
        WIDE.with(|wide| {
            let (_, v32) = &mut *wide.borrow_mut();
            if v32.len() < n {
                v32.resize(n, 0.0);
            }
            for (row, o) in v[c.start * rs..c.end * rs]
                .chunks_exact(rs)
                .zip(v32[..n].chunks_exact_mut(d))
            {
                q8_row_values(row, o);
            }
            let keys = KeysFrom {
                k: &k[c.start * rs..c.end * rs],
                v: &v32[..n],
                first: c.start,
                s_len,
                in_memory: false,
            };
            chunk_partials_scored(
                q,
                Some(&query),
                seen,
                keys,
                d,
                key_origin,
                ac,
                mask,
                scale,
                softcap,
                scores,
                part,
            );
        });
    });
}

/// Whether the 8-bit cache's scores are taken in integers ([`QueryQ8`],
/// #606 step 1b) rather than over the values its rows hold. On by default on
/// 64-bit ARM, where attention is bound by arithmetic, not memory: there the
/// 8-bit rows read as values (two sign-extensions, a conversion and a scale
/// per four) took 1.22-1.25× the half cache's time on CI's Apple M1 at 8,192
/// positions (2026-12-14). Off by default on x86, whose values arithmetic is
/// bound by memory (0.47-0.54× the half cache) and was scored against
/// llama.cpp as it is. `SWARMLLM_Q8_SCORES=integers` / `=values` force one —
/// the A/B. Process-wide, so a decode step and a prompt chunk read a row the
/// same way (#179). A test reads the values arithmetic unless it asks for
/// integers itself ([`chunk_partials_q8`]).
fn q8_scores_in_integers() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static INTEGERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *INTEGERS.get_or_init(|| {
            let integers = match std::env::var("SWARMLLM_Q8_SCORES").as_deref() {
                Ok("integers") => true,
                Ok("values") => false,
                _ => cfg!(target_arch = "aarch64"),
            };
            // Once a process, at its first read of an 8-bit cache: what an A/B
            // checks fired.
            tracing::info!(
                target: "swarmllm::inference::attn_rows",
                integers,
                "DIAG: the 8-bit cache's attention scores are taken {}",
                if integers { "in integers (#606 step 1b)" } else { "over its values" }
            );
            integers
        })
    }
}

/// A call's query rows quantised for the 8-bit cache's integer scores (#606
/// step 1b): row `r`'s values per [`Q8_BLOCK`] as int8 (`qi[r * d..]`) and
/// its blocks' f32 scales (`qs[r * d / Q8_BLOCK..]`), written by
/// [`quantize_query_rows`].
///
/// A score is then, per block `b`, four integer lanes — lane `l` the exact
/// sum of the eight products at `32b + 4l..+4` and `32b + 16 + 4l..+4`, both
/// halves of the block — each made f32 (exact: at most 8 · 127² in
/// magnitude) and multiply-added by the block's `s_q · s_k`, the four lanes
/// added `(l0 + l1) + (l2 + l3)`. Integer partial sums do not depend on their
/// order, so NEON's two `sdot`s chained (four products a lane each), their
/// stand-in without the dot-product extension, and AVX2's `maddubs` + `madd`
/// with its high half added to its low all give these lanes, and every kernel
/// is exactly [`portable::dot_q8i`]. One conversion and one multiply-add per
/// block and pair, not two: with eight lanes those were most of an ARM
/// kernel's work, and a 512-row prompt chunk scored in integers took 1.14× the
/// half cache's time on CI's Neoverse (2026-12-15).
///
/// Prior art: llama.cpp quantises the query to the cache's type for a q8_0 K
/// (`ggml-cpu/ops.cpp`, `q_to_vec_dot`) and takes the dot with
/// `ggml_vec_dot_q8_0_q8_0` (`vdotq_s32` on ARM; `mul_sum_i8_pairs_float` —
/// `sign`, `maddubs`, `madd` — on AVX2); ik_llama.cpp's processor flash
/// attention does the same over its Q8_KV cache (PR #172: q8_0 at 32K within
/// 8% of bf16). Its NEON dot adds a block's two `sdot`s in integers before
/// one conversion and one `vmlaq_n_f32` (`quants.c`) — the four lanes here.
/// We keep the query's scales in f32 (llama.cpp rounds them to f16) and a
/// fused multiply-add every kernel can produce exactly. Not taken:
/// ggml's value side, which dequantises each V row to scratch for a second
/// pass; the values here stay exact and are read where they are used.
pub(crate) struct QueryQ8<'a> {
    pub(crate) qi: &'a [i8],
    pub(crate) qs: &'a [f32],
}

/// `q`, rows of `d` values (`d` whole [`Q8_BLOCK`]s), as [`QueryQ8`]'s
/// int8 values and scales: per block the scale `amax / 127` in f32 and each
/// value `clamp(round_ties_even(x · (127 / amax)), ±127)`. A zero block is
/// zeros with scale 0; a block holding a NaN gets scale NaN, so its scores are
/// NaN, as the values arithmetic's would be. Never -128, so AVX2's `maddubs`
/// cannot saturate (2 · 127² < 2¹⁵).
pub(crate) fn quantize_query_rows(q: &[f32], d: usize, qi: &mut [i8], qs: &mut [f32]) {
    assert!(d.is_multiple_of(Q8_BLOCK) && q.len().is_multiple_of(d));
    assert!(qi.len() == q.len() && qs.len() == q.len() / Q8_BLOCK);
    let (blocks, _) = q.as_chunks::<Q8_BLOCK>();
    let (outs, _) = qi.as_chunks_mut::<Q8_BLOCK>();
    for ((block, out), s) in blocks.iter().zip(outs.iter_mut()).zip(qs.iter_mut()) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        if block.iter().any(|v| v.is_nan()) {
            out.fill(0);
            *s = f32::NAN;
            continue;
        }
        if amax == 0.0 {
            out.fill(0);
            *s = 0.0;
            continue;
        }
        let id = 127.0 / amax;
        for (o, &x) in out.iter_mut().zip(block) {
            *o = (x * id).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        *s = amax / 127.0;
    }
}

thread_local! {
    /// [`chunk_partials_q8`]'s quantised query rows, kept for the thread's
    /// next chunk.
    static QUERY_Q8: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Rows from which a chunk of the half or 8-bit cache is widened into scratch
/// once rather than read in registers ([`half_widened_first`],
/// [`q8_widened_first`]).
const WIDEN_FIRST_ROWS: usize = 16;

/// Whether a call of `rows` query rows reads a chunk of the 8-bit cache
/// (#606) widened into scratch first. A tile of the kernels covers a few rows,
/// so each 8-bit value is widened again for every tile — two sign-extensions,
/// a conversion and a scale where a half takes one `cvtph`: a decode step's
/// few rows gain from the smaller read, a prompt task's 128 pay it 16-32
/// times (Llama 3.2 3B read a 12K prompt at 61.8 tok/s against the half
/// cache's 71.7, 2026-12-14). Widened, a chunk costs its conversion once. The
/// same bits either way: the kernels over the rows ARE the f32 kernels over
/// their values (`an_8bit_chunk_is_the_chunk_over_its_values_exactly`), so
/// #179 does not see the choice. `SWARMLLM_Q8_ATTN=registers` / `=widen`
/// force one for the A/B.
fn q8_widened_first(rows: usize) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("SWARMLLM_Q8_ATTN").as_deref() {
        Ok("registers") => Some(false),
        Ok("widen") => Some(true),
        _ => None,
    });
    forced.unwrap_or(rows >= WIDEN_FIRST_ROWS)
}

/// [`chunk_partials_of`] over a chunk of the 8-bit cache widened first: its
/// keys' and values' rows made f32 in this thread's scratch
/// ([`q8_row_values`], exact), then the f32 kernels — as
/// [`chunk_partials_widened`] does for halves.
#[allow(clippy::too_many_arguments)]
fn chunk_partials_q8_widened<'m>(
    q: &[f32],
    seen: &[Range<usize>],
    k: &[u8],
    v: &[u8],
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    let rs = q8_row_len(d);
    let s_len = k.len() / rs;
    let c = chunk_keys(key_origin, s_len, ac);
    let n = c.len() * d;
    WIDE.with(|wide| {
        let (k32, v32) = &mut *wide.borrow_mut();
        if k32.len() < n {
            k32.resize(n, 0.0);
            v32.resize(n, 0.0);
        }
        let rows = |plane: &[u8], out: &mut [f32]| {
            for (row, o) in plane[c.start * rs..c.end * rs]
                .chunks_exact(rs)
                .zip(out.chunks_exact_mut(d))
            {
                q8_row_values(row, o);
            }
        };
        rows(k, &mut k32[..n]);
        rows(v, &mut v32[..n]);
        let keys = KeysFrom {
            k: &k32[..n],
            v: &v32[..n],
            first: c.start,
            s_len,
            in_memory: false,
        };
        chunk_partials_at(
            q, seen, keys, d, key_origin, ac, mask, scale, softcap, scores, part,
        );
    });
}

thread_local! {
    /// [`chunk_partials_half`]'s widened keys and values, kept for the thread's
    /// next chunk: grown once, never zeroed again.
    static WIDE: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// [`chunk_partials`] over keys held from `keys.first` on: f32, half or 8-bit
/// rows ([`CacheElem::row_len`] elements apart).
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_partials_at<'m, K: CacheElem, V: CacheElem>(
    q: &[f32],
    seen: &[Range<usize>],
    keys_from: KeysFrom<'_, K, V>,
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    chunk_partials_scored(
        q, None, seen, keys_from, d, key_origin, ac, mask, scale, softcap, scores, part,
    );
}

/// [`chunk_partials_at`], its keys scored in integers against `query` — the
/// rows of `q` quantised ([`QueryQ8`]) — where it is given, which needs the
/// keys to be the 8-bit cache's rows.
#[allow(clippy::too_many_arguments)]
fn chunk_partials_scored<'m, K: CacheElem, V: CacheElem>(
    q: &[f32],
    query: Option<&QueryQ8<'_>>,
    seen: &[Range<usize>],
    keys_from: KeysFrom<'_, K, V>,
    d: usize,
    key_origin: usize,
    ac: usize,
    mask: &dyn Fn(usize) -> Option<&'m [f32]>,
    scale: f32,
    softcap: Option<f32>,
    scores: &mut [f32],
    part: &mut [f32],
) {
    let KeysFrom {
        k,
        v,
        first,
        s_len,
        in_memory,
    } = keys_from;
    let nr = seen.len();
    let w = partial_len(d);
    // Elements from one key's (value's) row to the next: `d`, or an 8-bit
    // row's.
    let (rs, rv) = (K::row_len(d), V::row_len(d));
    // This chunk's keys, as indices into the group: `c0..c1`; `k` and `v`
    // hold them from `first`.
    let Range { start: c0, end: c1 } = chunk_keys(key_origin, s_len, ac);
    assert!(first <= c0 && q.len() >= nr * d);
    assert!(k.len() >= (c1 - first) * rs && v.len() >= (c1 - first) * rv);
    assert!(scores.len() >= nr * CHUNK && part.len() >= nr * w);
    // The integer scores read the keys' bytes and the rows' quantised copy.
    let integer = query.map(|qq| {
        let nb = d / Q8_BLOCK;
        assert!(qq.qi.len() >= nr * d && qq.qs.len() >= nr * nb);
        let bytes = K::as_8bit_rows(k).expect("integer scores read the 8-bit cache's keys");
        (qq, bytes, nb)
    });
    // The keys of this chunk row `r` reads, as indices into `k`; empty for a
    // row that sees none of them or (below) whose every one is masked.
    let mut keys: Vec<Range<usize>> = seen
        .iter()
        .map(|s| {
            let (a, b) = (s.start.max(c0), s.end.min(c1));
            if a < b {
                a..b
            } else {
                c0..c0
            }
        })
        .collect();
    for p in part[..nr * w].chunks_exact_mut(w) {
        empty_partial(p);
    }
    // Row `r`'s score for key `j` sits at `scores[r * CHUNK + j - c0]`.

    // 1. Raw scores: a tile of rows against a tile of keys, both held in L1,
    //    so a key row is read from L2 once per row tile — not once per four
    //    rows (#119's defect: the cache re-read per query head) — rows four or
    //    six at a time inside it ([`score_tile_rows`]).
    //    While a tile's scores are computed, its keys' VALUES are fetched
    //    into L2 for step 3 (#547): step 3 walks a sub-block's values sixteen
    //    lanes at a time across its keys, a stride the hardware prefetcher
    //    does not follow out of memory, so without this it waits on memory's
    //    latency — the half cache read in registers lost 20% on Llama-3.2-3B's
    //    shape to the scratch it replaced, which had streamed the chunk in.
    let fetch_ahead = in_memory && values_fetched_ahead();
    let score_rows = if integer.is_some() {
        4
    } else {
        score_tile_rows()
    };
    let mut fetched_to = c0;
    let mut r = 0;
    while r < nr {
        let rt = (nr - r).min(ROW_TILE);
        let tile = keys_read(&keys[r..r + rt], c0);
        let mut kt = tile.start;
        while kt < tile.end {
            let kn = (tile.end - kt).min(KEY_TILE);
            if fetch_ahead && kt + kn > fetched_to {
                let from = kt.max(fetched_to);
                prefetch_l2(&v[(from - first) * rv..(kt + kn - first) * rv]);
                fetched_to = kt + kn;
            }
            let mut rr = r;
            while rr < r + rt {
                let rb = (r + rt - rr).min(score_rows);
                let want = keys_read(&keys[rr..rr + rb], c0);
                let (from, to) = (want.start.max(kt), want.end.min(kt + kn));
                if from < to {
                    let out = &mut scores[rr * CHUNK + from - c0..];
                    match integer {
                        Some((qq, bytes, nb)) => qk_rows_q8i(
                            &qq.qi[rr * d..(rr + rb) * d],
                            &qq.qs[rr * nb..(rr + rb) * nb],
                            rb,
                            &bytes[(from - first) * rs..(to - first) * rs],
                            to - from,
                            d,
                            out,
                        ),
                        None => qk_rows::<K>(
                            &q[rr * d..(rr + rb) * d],
                            rb,
                            &k[(from - first) * rs..(to - first) * rs],
                            to - from,
                            d,
                            out,
                        ),
                    }
                }
                rr += rb;
            }
            kt += kn;
        }
        r += rt;
    }

    // 2. Per row: scale → soft-cap → mask, the max, exp, the sum — over
    //    exactly the row's keys, so the vectorised `exp` splits them the same
    //    way whichever forward the row is in.
    for (r, rk) in keys.iter_mut().enumerate() {
        if Range::is_empty(rk) {
            continue;
        }
        let sc = &mut scores[r * CHUNK + rk.start - c0..r * CHUNK + rk.end - c0];
        // One loop per case, so each vectorises; the operations on an
        // element are the same in every case: scale, soft-cap, mask.
        match (softcap, mask(r)) {
            (None, None) => sc.iter_mut().for_each(|x| *x *= scale),
            (None, Some(m)) => {
                for (x, &mj) in sc.iter_mut().zip(&m[rk.clone()]) {
                    *x = *x * scale + mj;
                }
            }
            (Some(cap), m) => {
                for (j, x) in rk.clone().zip(sc.iter_mut()) {
                    let mut y = cap * ((*x * scale) / cap).tanh();
                    if let Some(m) = m {
                        y += m[j];
                    }
                    *x = y;
                }
            }
        }
        let max = lane_max(sc);
        if max == f32::NEG_INFINITY {
            // Every key of the chunk masked for this row: it contributes nothing.
            *rk = c0..c0;
            continue;
        }
        sc.iter_mut().for_each(|x| *x -= max);
        crate::inference::fast_math::exp_inplace(sc);
        part[r * w] = max;
        part[r * w + 1] = lane_sum(sc);
    }

    // 3. o_r = Σ_j p_rj · v_j in key order.
    let span = keys_read(&keys, c0);
    if nr <= KEYS_OUTER_MAX_ROWS && decode_sums_key_by_key() {
        // The old decode loop, kept for the A/B: each value row read once, in
        // order, and added into every row that sees it in memory.
        for j in span {
            let vj = &v[(j - first) * rv..(j - first + 1) * rv];
            for (i, rk) in keys.iter().enumerate() {
                if rk.contains(&j) {
                    axpy(
                        scores[i * CHUNK + j - c0],
                        vj,
                        &mut part[i * w + 2..(i + 1) * w],
                    );
                }
            }
        }
        return;
    }
    // Every task's rows, a decode step's too (#546): keys in sub-blocks small
    // enough to stay in L1 while every row of the task is accumulated over
    // them, [`value_tile_rows`] rows at a time with their outputs held in
    // registers. A sub-block every row of the tile reads in full goes through
    // the blocked loop; one at a row's edge, row by row.
    let rows_at_once = value_tile_rows();
    let mut a = span.start;
    while a < span.end {
        let b = (a + KEY_SUB).min(span.end);
        let mut r = 0;
        while r < nr {
            let rb = (nr - r).min(rows_at_once);
            let block = &keys[r..r + rb];
            if block.iter().all(|k| k.start <= a && b <= k.end) {
                pv_rows::<V>(
                    &scores[r * CHUNK + a - c0..],
                    rb,
                    &v[(a - first) * rv..(b - first) * rv],
                    b - a,
                    d,
                    &mut part[r * w + 2..],
                    w,
                );
            } else {
                for (i, rk) in (r..r + rb).zip(block) {
                    let o = &mut part[i * w + 2..(i + 1) * w];
                    for j in a.max(rk.start)..b.min(rk.end) {
                        axpy(
                            scores[i * CHUNK + j - c0],
                            &v[(j - first) * rv..(j - first + 1) * rv],
                            o,
                        );
                    }
                }
            }
            r += rb;
        }
        a = b;
    }
}

/// Rows per score tile and keys per tile: 32 query rows (16 KB at `d = 128`)
/// beside 16 key rows (8 KB) fit a 32 KB L1.
const ROW_TILE: usize = 32;
const KEY_TILE: usize = 16;
/// Keys per sub-block of a prompt's `Σ p·v` loop: 32 value rows, 16 KB at
/// `d = 128`.
const KEY_SUB: usize = 32;
/// The most rows one [`qk_rows`] or [`pv_rows`] call holds in registers: six on
/// AVX2 (twelve accumulators beside two value vectors and a broadcast — the
/// shape of llama.cpp's f32 GEMM tile, `GEMM_RM × GEMM_RN = 6 × 2` in
/// `ggml-cpu/simd-gemm.h`), eight on 512-bit registers (`avx512`: sixteen
/// accumulators of thirty-two).
const TILE_MOST_ROWS: usize = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
)) {
    8
} else {
    6
};

/// Does this processor run the 512-bit tiles (`avx512`)?
fn wide_tiles() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    return avx512::here();
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    false
}

/// How many rows a score tile covers: six, eight on 512-bit registers, or four
/// under `SWARMLLM_QK_ROWS=4` — the A/B. Every score is `portable::dot`'s
/// lanes and tree either way, so a row's attention is the same bits (#179);
/// only how many rows share each loaded key vector changes. Six took 6.7% off
/// a 512-row chunk's attention at 8,192 keys on one Zen 3 thread (#609).
/// Integer scores ([`qk_rows_q8i`]) keep four.
fn score_tile_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| match std::env::var("SWARMLLM_QK_ROWS").as_deref() {
        Ok("4") => 4,
        _ if wide_tiles() => 8,
        _ => 6,
    })
}

/// How many rows a chunk's `Σ p·v` holds in registers at once: six
/// (eight on 512-bit registers), or four under `SWARMLLM_PV_ROWS=4` — the A/B.
/// Either way each output is the same fused multiply-adds over the keys in
/// order, so the rows' attention is the same bits (#179); only how many rows
/// share each loaded value vector changes. With [`score_tile_rows`]' six, an
/// 8,000-token prompt read 4% faster end to end (#609).
fn value_tile_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| match std::env::var("SWARMLLM_PV_ROWS").as_deref() {
        Ok("4") => 4,
        _ if wide_tiles() => 8,
        _ => 6,
    })
}

/// Up to this many rows a chunk's `Σ p·v` walks the keys in order instead —
/// only under `SWARMLLM_DECODE_PV=keys` ([`decode_sums_key_by_key`]).
const KEYS_OUTER_MAX_ROWS: usize = 8;

/// Whether a decode step's few rows sum their values one key at a time — an
/// [`axpy`] per key per row into the row's output in memory — instead of the
/// blocked loop a prompt's rows take ([`pv_rows`]: four or six rows' outputs held in
/// registers over 32-key sub-blocks). Off by default (#546).
///
/// The per-key loop loads and stores its accumulator on every multiply-add,
/// so it runs at most one store a cycle — half the multiply-add rate — and
/// left a processor's half-cache decode attention bound by its own arithmetic
/// (one core 17 GMAC/s; ten threads moving ~20 GB/s of a ~45 GB/s box at
/// 8,192 positions, `attn_bench`). Both loops add each value into each output
/// element by the same fused multiply-adds in the same key order, so a row
/// reads the same bits either way — #179's guards already hold the decode
/// and prompt forms of a row equal, and the prompt form IS the blocked loop.
///
/// Prior art: llama.cpp's processor decode adds values one key at a time
/// (`ggml_vec_mad_f16` in `ops.cpp`'s `_one_chunk`), the per-key shape;
/// FlashAttention-2's forward adds a block of keys' values with the output
/// accumulator held on chip (`O += P·V` per key block), the blocked shape.
fn decode_sums_key_by_key() -> bool {
    static KEYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEYS.get_or_init(|| std::env::var("SWARMLLM_DECODE_PV").as_deref() == Ok("keys"))
}

/// Whether a chunk's values are fetched into L2 while its scores are computed
/// (#547); `SWARMLLM_ATTN_PREFETCH=0` turns it off — the A/B.
///
/// Prior art: vLLM's CPU attention (v0.6.0, `cpu_attn.cpp`) prefetches the
/// next block's rows with `_MM_HINT_T1` while it computes on this one.
fn values_fetched_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SWARMLLM_ATTN_PREFETCH").as_deref() != Ok("0"))
}

/// Ask the processor to bring `x` into its L2 cache, one request a 64-byte
/// line. A prefetch never faults and changes no value — only when the bytes
/// arrive.
#[inline]
fn prefetch_l2<T>(x: &[T]) {
    let (p, n) = (x.as_ptr().cast::<u8>(), std::mem::size_of_val(x));
    let mut at = 0;
    while at < n {
        // SAFETY: the address is inside `x`; a prefetch reads nothing back
        // and cannot fault.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T1 }>(
                p.add(at).cast::<i8>(),
            );
            #[cfg(target_arch = "aarch64")]
            std::arch::asm!(
                "prfm pldl2keep, [{0}]",
                in(reg) p.add(at),
                options(nostack, preserves_flags, readonly)
            );
        }
        at += 64;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// The largest of `xs` (`-inf` for none) — exact whatever the order, so it
/// is taken eight lanes at a time.
fn lane_max(xs: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; 8];
    let (blocks, tail) = xs.as_chunks::<8>();
    for b in blocks {
        for (a, &x) in acc.iter_mut().zip(b) {
            if x > *a {
                *a = x;
            }
        }
    }
    let mut max = f32::NEG_INFINITY;
    for &x in acc.iter().chain(tail) {
        if x > max {
            max = x;
        }
    }
    max
}

/// `Σ xs` in ONE order: eight lanes over the slice in order, added as the
/// dot product's tree, then the elements past the last eight, in order. A
/// row's chunk sum is this in both kernels.
fn lane_sum(xs: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (blocks, tail) = xs.as_chunks::<8>();
    for b in blocks {
        for (a, &x) in acc.iter_mut().zip(b) {
            *a += x;
        }
    }
    let mut rest = 0f32;
    for &x in tail {
        rest += x;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rest
}

/// The keys any of these rows reads: from the first start to the last end, or
/// empty (at `c0`) when none reads any.
fn keys_read(block: &[Range<usize>], c0: usize) -> Range<usize> {
    let from = block
        .iter()
        .filter(|k| !k.is_empty())
        .map(|k| k.start)
        .min();
    let to = block.iter().map(|k| k.end).max().unwrap_or(c0);
    from.map_or(c0..c0, |from| from..to)
}

/// A partial that has seen no key: max `-inf`, nothing summed. A row's merge
/// starts here.
pub(crate) fn empty_partial(p: &mut [f32]) {
    p[0] = f32::NEG_INFINITY;
    p[1..].fill(0.0);
}

/// Fold one chunk's partial `p` into a row's merge `acc` (both
/// `[max, Σ exp, o]`) — flash-attention's online form of flash-decoding's
/// reduction: `m = max(m_acc, m_p)`, then `acc · e^(m_acc − m) + p · e^(m_p − m)`.
/// Both kernels fold a row's chunks in chunk order through this, so a row
/// merges the same way whether its chunks were computed one after another
/// (a prompt task) or side by side (a decode step).
pub(crate) fn merge_into(acc: &mut [f32], p: &[f32]) {
    if p[0] == f32::NEG_INFINITY {
        return;
    }
    let m = acc[0].max(p[0]);
    // An empty `acc` has max -inf: its weight is e^-inf = 0, and the fold
    // takes `p` exactly (0·0 + y·1).
    let (a, b) = ((acc[0] - m).exp(), (p[0] - m).exp());
    acc[0] = m;
    for (x, &y) in acc[1..].iter_mut().zip(&p[1..]) {
        *x = *x * a + y * b;
    }
}

/// Fold an attention sink into a row's merge `acc` (`[max, Σ exp, o]`): a
/// score with no value, which takes a share of the softmax's weight —
/// gpt-oss's `attn_sinks`, llama.cpp's `soft_max` with sinks. As
/// [`merge_into`] folds a partial `[sink, 1, 0…]`: `m = max(m_acc, sink)`,
/// `Σ · e^(m_acc − m) + e^(sink − m)`, `o · e^(m_acc − m)`. The sink is in the
/// scores' units — after the scale. A sink of `-inf` leaves `acc` as it was,
/// bit for bit.
pub(crate) fn fold_sink(acc: &mut [f32], sink: f32) {
    if sink == f32::NEG_INFINITY {
        return;
    }
    let m = acc[0].max(sink);
    let (a, b) = ((acc[0] - m).exp(), (sink - m).exp());
    acc[0] = m;
    acc[1] = acc[1] * a + b;
    for x in &mut acc[2..] {
        *x *= a;
    }
}

/// One row's attention over the values an 8-bit cache holds (never the integer scores), by the arithmetic of every
/// other row here: what a Mac's graphics are held to (`apple_graphics::attention`). `seen`: the keys it reads, all of them.
#[cfg(any(test, target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn one_row_over_q8_values(
    q: &[f32],
    seen: Range<usize>,
    k: &[u8],
    v: &[u8],
    scale: f32,
    softcap: Option<f32>,
    sink: Option<f32>,
    out: &mut [f32],
) {
    let d = q.len();
    let (mut acc, mut part) = (vec![0f32; partial_len(d)], vec![0f32; partial_len(d)]);
    let mut scores = [0f32; CHUNK];
    empty_partial(&mut acc);
    let chunks = match seen.is_empty() {
        true => 0..0,
        false => chunks_spanned(seen.start, seen.len()),
    };
    let seen = [seen];
    for c in chunks {
        chunk_partials_q8(
            q,
            &seen,
            k,
            v,
            d,
            0,
            c,
            &|_| None,
            scale,
            softcap,
            &mut scores,
            &mut part,
            false,
        );
        merge_into(&mut acc, &part);
    }
    if let Some(sink) = sink {
        fold_sink(&mut acc, sink);
    }
    finish_row(&acc, out);
}

/// The row's attention from its merge: `o / Σ`, or zeros for a row that saw
/// no key.
pub(crate) fn finish_row(acc: &[f32], o: &mut [f32]) {
    if acc[0] == f32::NEG_INFINITY || acc[1] <= 0.0 {
        o.fill(0.0);
        return;
    }
    let inv = 1.0 / acc[1];
    for (x, &y) in o.iter_mut().zip(&acc[2..]) {
        *x = y * inv;
    }
}

/// `y += a · x`, element by element, each a fused multiply-add where the
/// processor has one. THE value-sum step: every `Σ p·v` here is this, in key
/// order — over f32 values or the half cache's, widened as read.
pub(crate) fn axpy<T: CacheElem>(a: f32, x: &[T], y: &mut [f32]) {
    // `x` is one whole row of `y.len()` values.
    let n = y.len();
    assert!(x.len() >= T::row_len(n));
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // SAFETY: AVX2 + FMA are compiled in; both slices hold `n` elements.
    unsafe {
        avx::axpy(a, x.as_ptr(), y.as_mut_ptr(), n)
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: both slices hold `n` elements.
    unsafe {
        neon::axpy(a, x.as_ptr(), y.as_mut_ptr(), n)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    portable::axpy(a, x, y)
}

/// `out[r * CHUNK + j] = dot(q_r, k_j)` for `rb` rows (a tile's, [`score_tile_rows`]) and keys `0..keys`.
fn qk_rows<T: CacheElem>(q: &[f32], rb: usize, k: &[T], keys: usize, d: usize, out: &mut [f32]) {
    qk_rows_with(wide_tiles(), q, rb, k, keys, d, out);
}

/// [`qk_rows`] on the 512-bit tiles or not: the tests read both on one machine.
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )),
    allow(unused_variables)
)]
fn qk_rows_with<T: CacheElem>(
    wide: bool,
    q: &[f32],
    rb: usize,
    k: &[T],
    keys: usize,
    d: usize,
    out: &mut [f32],
) {
    let rs = T::row_len(d);
    assert!(q.len() >= rb * d && k.len() >= keys * rs);
    assert!(rb >= 1 && out.len() >= (rb - 1) * CHUNK + keys);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    if wide && (avx512::FEWEST_ROWS..=8).contains(&rb) && avx512::here() {
        // SAFETY: the processor has AVX-512F; the asserts above bound every
        // read and write the kernel makes.
        return unsafe {
            avx512::qk_rows::<T>(q.as_ptr(), rb, k.as_ptr(), keys, d, out.as_mut_ptr())
        };
    }
    // As many keys a call as keep the products in eight vector registers.
    macro_rules! rows {
        ($r:literal; $full:literal; $($c:literal),*) => {{
            let mut j = 0;
            while j + $full <= keys {
                qk::<T, $r, $full>(&q[..$r * d], &k[j * rs..], d, &mut out[j..]);
                j += $full;
            }
            match keys - j {
                $($c => qk::<T, $r, $c>(&q[..$r * d], &k[j * rs..], d, &mut out[j..]),)*
                _ => {}
            }
        }};
    }
    match rb {
        6 => rows!(6; 2; 1),
        5 => rows!(5; 2; 1),
        4 => rows!(4; 2; 1),
        3 => rows!(3; 2; 1),
        2 => rows!(2; 4; 3, 2, 1),
        1 => rows!(1; 8; 7, 6, 5, 4, 3, 2, 1),
        _ => unreachable!("qk_rows takes a tile's rows ([`score_tile_rows`]), not {rb}"),
    }
}

/// `R × C` scores (`R · C ≤ 12`): `out[r * CHUNK + c] = dot(q_r, k_c)`.
#[inline(always)]
fn qk<T: CacheElem, const R: usize, const C: usize>(q: &[f32], k: &[T], d: usize, out: &mut [f32]) {
    assert!(R * C <= 12 && q.len() >= R * d && k.len() >= C * T::row_len(d));
    assert!(out.len() >= (R - 1) * CHUNK + C);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // SAFETY: AVX2 + FMA are compiled in; the asserts above bound every read
    // and write the kernel makes.
    unsafe {
        avx::qk::<T, R, C>(q.as_ptr(), k.as_ptr(), d, out.as_mut_ptr())
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target; the asserts above bound
    // every read and write the kernel makes.
    unsafe {
        neon::qk::<T, R, C>(q.as_ptr(), k.as_ptr(), d, out.as_mut_ptr())
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    portable::qk::<T, R, C>(q, k, d, out)
}

/// `out[r * CHUNK + j]` = row `r`'s integer score against key `j` of the
/// 8-bit cache ([`QueryQ8`]) for `rb` rows (≤ 4) and keys `0..keys`: `qi`
/// and `qs` hold the rows' quantised values and scales; [`qk_rows`]'s tiles
/// on AVX2, wider on ARM ([`MOST_Q8I_PAIRS`]).
fn qk_rows_q8i(qi: &[i8], qs: &[f32], rb: usize, k: &[u8], keys: usize, d: usize, out: &mut [f32]) {
    let (rs, nb) = (q8_row_len(d), d / Q8_BLOCK);
    assert!(qi.len() >= rb * d && qs.len() >= rb * nb && k.len() >= keys * rs);
    assert!(rb >= 1 && out.len() >= (rb - 1) * CHUNK + keys);
    macro_rules! rows {
        ($r:literal; $full:literal; $($c:literal),*) => {{
            let mut j = 0;
            while j + $full <= keys {
                qk_q8i::<$r, $full>(qi, qs, &k[j * rs..], d, &mut out[j..]);
                j += $full;
            }
            match keys - j {
                $($c => qk_q8i::<$r, $c>(qi, qs, &k[j * rs..], d, &mut out[j..]),)*
                _ => {}
            }
        }};
    }
    // One accumulator a pair: ARM's 32 registers hold a 4 × 3 tile with its
    // keys and the row; AVX2's 16 keep 4 × 2.
    #[cfg(target_arch = "aarch64")]
    match rb {
        4 => rows!(4; 3; 2, 1),
        3 => rows!(3; 4; 3, 2, 1),
        2 => rows!(2; 6; 5, 4, 3, 2, 1),
        1 => rows!(1; 8; 7, 6, 5, 4, 3, 2, 1),
        _ => unreachable!("qk_rows_q8i takes 1-4 rows"),
    }
    #[cfg(not(target_arch = "aarch64"))]
    match rb {
        4 => rows!(4; 2; 1),
        3 => rows!(3; 2; 1),
        2 => rows!(2; 4; 3, 2, 1),
        1 => rows!(1; 8; 7, 6, 5, 4, 3, 2, 1),
        _ => unreachable!("qk_rows_q8i takes 1-4 rows"),
    }
}

/// The most pairs one integer-score tile takes ([`qk_q8i`]): one accumulator
/// a pair, so ARM's 32 vector registers hold twelve beside a tile's keys and
/// row; AVX2's sixteen hold eight.
#[cfg(target_arch = "aarch64")]
const MOST_Q8I_PAIRS: usize = 12;
#[cfg(not(target_arch = "aarch64"))]
const MOST_Q8I_PAIRS: usize = 8;

/// `R × C` integer scores (`R · C ≤` [`MOST_Q8I_PAIRS`]): `out[r * CHUNK + c]`.
#[inline(always)]
fn qk_q8i<const R: usize, const C: usize>(
    qi: &[i8],
    qs: &[f32],
    k: &[u8],
    d: usize,
    out: &mut [f32],
) {
    let nb = d / Q8_BLOCK;
    assert!(d.is_multiple_of(Q8_BLOCK) && R * C <= MOST_Q8I_PAIRS);
    assert!(qi.len() >= R * d && qs.len() >= R * nb && k.len() >= C * q8_row_len(d));
    assert!(out.len() >= (R - 1) * CHUNK + C);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    // SAFETY: AVX2 + FMA are compiled in; the asserts above bound every read
    // and write the kernel makes.
    unsafe {
        avx::qk_q8i::<R, C>(qi.as_ptr(), qs.as_ptr(), k.as_ptr(), d, out.as_mut_ptr())
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target, and the dot-product
    // extension is used only where it is compiled in or detected; the asserts
    // above bound every read and write the kernel makes.
    unsafe {
        neon::qk_q8i::<R, C>(qi.as_ptr(), qs.as_ptr(), k.as_ptr(), d, out.as_mut_ptr())
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    )))]
    portable::qk_q8i::<R, C>(qi, qs, k, d, out)
}

/// `o_r += Σ_{j < keys} p_rj · v_j` for `rb` rows (≤ [`TILE_MOST_ROWS`]),
/// in key order — [`axpy`] per key, rows sharing each loaded value vector. Row `r`'s probabilities are
/// `p[r * CHUNK..]`; its output is `o[r * o_stride..][..d]`.
fn pv_rows<T: CacheElem>(
    p: &[f32],
    rb: usize,
    v: &[T],
    keys: usize,
    d: usize,
    o: &mut [f32],
    o_stride: usize,
) {
    pv_rows_with(wide_tiles(), p, rb, v, keys, d, o, o_stride);
}

/// [`pv_rows`] on the 512-bit tiles or not: the tests read both on one machine.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )),
    allow(unused_variables)
)]
fn pv_rows_with<T: CacheElem>(
    wide: bool,
    p: &[f32],
    rb: usize,
    v: &[T],
    keys: usize,
    d: usize,
    o: &mut [f32],
    o_stride: usize,
) {
    if keys == 0 {
        return;
    }
    assert!((1..=TILE_MOST_ROWS).contains(&rb) && v.len() >= keys * T::row_len(d));
    assert!(p.len() >= (rb - 1) * CHUNK + keys && o.len() >= (rb - 1) * o_stride + d);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    if wide && rb >= avx512::FEWEST_ROWS && avx512::here() {
        // SAFETY: the processor has AVX-512F; the asserts above bound every
        // read and write the kernel makes.
        return unsafe {
            avx512::pv_rows::<T>(
                p.as_ptr(),
                rb,
                v.as_ptr(),
                keys,
                d,
                o.as_mut_ptr(),
                o_stride,
            )
        };
    }
    macro_rules! go {
        ($r:literal) => {{
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            // SAFETY: AVX2 + FMA are compiled in; the asserts above bound
            // every read and write.
            unsafe {
                avx::pv::<T, $r>(p.as_ptr(), v.as_ptr(), keys, d, o.as_mut_ptr(), o_stride)
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is part of every aarch64 target; the asserts
            // above bound every read and write.
            unsafe {
                neon::pv::<T, $r>(p.as_ptr(), v.as_ptr(), keys, d, o.as_mut_ptr(), o_stride)
            }
            #[cfg(not(any(
                all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "fma"
                ),
                target_arch = "aarch64"
            )))]
            portable::pv::<T, $r>(p, v, keys, d, o, o_stride)
        }};
    }
    match rb {
        6 => go!(6),
        5 => go!(5),
        4 => go!(4),
        3 => go!(3),
        2 => go!(2),
        1 => go!(1),
        _ => unreachable!("pv_rows takes a tile's rows ([`value_tile_rows`]), not {rb}"),
    }
}

/// The arithmetic in plain Rust: what every build without AVX2 + FMA or
/// 64-bit ARM runs, and what the vector kernels are checked against bit for
/// bit.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        target_arch = "aarch64"
    ))
))]
mod portable {
    use super::CacheElem;

    /// `a · b + c`, fused where the processor fuses (the x86-64 FMA targets
    /// and every aarch64), else a product then a sum — never a software
    /// `fma` call.
    #[inline(always)]
    fn madd(a: f32, b: f32, c: f32) -> f32 {
        #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
        {
            a.mul_add(b, c)
        }
        #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
        {
            a * b + c
        }
    }

    /// The module doc's dot product: lane `i` accumulates dimensions
    /// `i, i + 8, …` in order, the lanes are added as a tree, then the
    /// dimensions past the last eight, in order. 64-bit ARM runs `neon::qk`
    /// instead; tests compare the two.
    pub(super) fn dot<T: CacheElem>(q: &[f32], k: &[T]) -> f32 {
        // `k` is one whole row of `q.len()` values.
        let d = q.len();
        assert!(k.len() >= T::row_len(d));
        // SAFETY: `k` holds a whole row (asserted); every `x` read is `< d`.
        let at = |x: usize| unsafe { T::value(k.as_ptr(), x, d) };
        let lanes = d / 8;
        let mut acc = [0f32; 8];
        for b in 0..lanes {
            for (i, a) in acc.iter_mut().enumerate() {
                *a = madd(q[b * 8 + i], at(b * 8 + i), *a);
            }
        }
        let mut tail = 0f32;
        for (x, &qx) in q.iter().enumerate().skip(lanes * 8) {
            tail = madd(qx, at(x), tail);
        }
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail
    }

    /// 64-bit ARM runs `neon::axpy` instead; tests compare the two.
    pub(super) fn axpy<T: CacheElem>(a: f32, x: &[T], y: &mut [f32]) {
        // `x` is one whole row of `y.len()` values.
        let d = y.len();
        assert!(x.len() >= T::row_len(d));
        for (i, yi) in y.iter_mut().enumerate() {
            // SAFETY: `x` holds a whole row (asserted); `i < d`.
            *yi = madd(a, unsafe { T::value(x.as_ptr(), i, d) }, *yi);
        }
    }

    pub(super) fn qk<T: CacheElem, const R: usize, const C: usize>(
        q: &[f32],
        k: &[T],
        d: usize,
        out: &mut [f32],
    ) {
        let rs = T::row_len(d);
        for r in 0..R {
            for c in 0..C {
                out[r * super::CHUNK + c] = dot(&q[r * d..(r + 1) * d], &k[c * rs..(c + 1) * rs]);
            }
        }
    }

    /// [`super::QueryQ8`]'s score of one quantised row (`qi`, `qs`) against
    /// one 8-bit key row: per block, lane `l` the exact sum of the eight
    /// products at `32b + 4l..+4` and `32b + 16 + 4l..+4`, made f32 and
    /// multiply-added by `s_q · s_k`; the lanes added `(l0 + l1) + (l2 + l3)`.
    pub(super) fn dot_q8i(qi: &[i8], qs: &[f32], k: &[u8], d: usize) -> f32 {
        use super::{q8_row_len, Q8_BLOCK};
        let nb = d / Q8_BLOCK;
        assert!(d.is_multiple_of(Q8_BLOCK) && qi.len() >= d && qs.len() >= nb);
        assert!(k.len() >= q8_row_len(d));
        const { assert!(Q8_BLOCK == 32) };
        let mut acc = [0f32; 4];
        for (b, &sq) in qs[..nb].iter().enumerate() {
            // SAFETY: `k` holds a whole row (asserted); `b * Q8_BLOCK < d`.
            let sk = unsafe { super::q8_scale(k.as_ptr(), b * Q8_BLOCK, d) }.to_f32();
            let s = sq * sk;
            for (l, a) in acc.iter_mut().enumerate() {
                let x = b * Q8_BLOCK + 4 * l;
                let lane: i32 = (x..x + 4)
                    .chain(x + 16..x + 20)
                    .map(|i| i32::from(qi[i]) * i32::from(k[i] as i8))
                    .sum();
                *a = madd(lane as f32, s, *a);
            }
        }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    pub(super) fn qk_q8i<const R: usize, const C: usize>(
        qi: &[i8],
        qs: &[f32],
        k: &[u8],
        d: usize,
        out: &mut [f32],
    ) {
        let (rs, nb) = (super::q8_row_len(d), d / super::Q8_BLOCK);
        for r in 0..R {
            for c in 0..C {
                out[r * super::CHUNK + c] = dot_q8i(
                    &qi[r * d..(r + 1) * d],
                    &qs[r * nb..(r + 1) * nb],
                    &k[c * rs..(c + 1) * rs],
                    d,
                );
            }
        }
    }

    /// 64-bit ARM runs `neon::pv` instead; tests compare the two.
    pub(super) fn pv<T: CacheElem, const R: usize>(
        p: &[f32],
        v: &[T],
        keys: usize,
        d: usize,
        o: &mut [f32],
        o_stride: usize,
    ) {
        let rs = T::row_len(d);
        for j in 0..keys {
            for r in 0..R {
                let row = &mut o[r * o_stride..r * o_stride + d];
                axpy(p[r * super::CHUNK + j], &v[j * rs..(j + 1) * rs], row);
            }
        }
    }
}

/// The vector kernels — [`portable`]'s arithmetic, eight lanes at a time.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod avx {
    use super::{CacheElem, CHUNK};
    use std::arch::x86_64::*;

    /// Eight dot products' lane accumulators → their eight sums, each
    /// `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))` (`portable::dot`'s
    /// tree; a sum of two is the same either way round).
    #[inline(always)]
    unsafe fn lane_trees(v: [__m256; 8]) -> __m256 {
        let t0 = _mm256_hadd_ps(v[0], v[1]);
        let t1 = _mm256_hadd_ps(v[2], v[3]);
        let t2 = _mm256_hadd_ps(v[4], v[5]);
        let t3 = _mm256_hadd_ps(v[6], v[7]);
        let u0 = _mm256_hadd_ps(t0, t1);
        let u1 = _mm256_hadd_ps(t2, t3);
        _mm256_add_ps(
            _mm256_permute2f128_ps(u0, u1, 0x20),
            _mm256_permute2f128_ps(u0, u1, 0x31),
        )
    }

    /// Four dot products' lane accumulators → their four sums, each
    /// [`lane_trees`]' tree: two levels of pairs, then the halves added.
    #[inline(always)]
    unsafe fn lane_trees4(v: [__m256; 4]) -> __m128 {
        let t0 = _mm256_hadd_ps(v[0], v[1]);
        let t1 = _mm256_hadd_ps(v[2], v[3]);
        let u = _mm256_hadd_ps(t0, t1);
        _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1))
    }

    /// `R × C` scores, `R · C ≤ 12` (eight sums by [`lane_trees`], four more by
    /// [`lane_trees4`]). `q`: `R` rows of `d`; `k`: `C` rows of `d`;
    /// `out[r * CHUNK + c]`.
    #[inline(always)]
    pub(super) unsafe fn qk<T: CacheElem, const R: usize, const C: usize>(
        q: *const f32,
        k: *const T,
        d: usize,
        out: *mut f32,
    ) {
        let lanes = d / 8;
        let rs = T::row_len(d);
        let mut acc = [[_mm256_setzero_ps(); C]; R];
        for b in 0..lanes {
            let mut kv = [_mm256_setzero_ps(); C];
            for (c, kc) in kv.iter_mut().enumerate() {
                *kc = T::load8(k.add(c * rs), b * 8, d);
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let qv = _mm256_loadu_ps(q.add(r * d + b * 8));
                for (a, kc) in acc_r.iter_mut().zip(&kv) {
                    *a = _mm256_fmadd_ps(qv, *kc, *a);
                }
            }
        }
        let mut v = [_mm256_setzero_ps(); 12];
        for r in 0..R {
            for c in 0..C {
                v[r * C + c] = acc[r][c];
            }
        }
        let mut sums = [0f32; 12];
        _mm256_storeu_ps(
            sums.as_mut_ptr(),
            lane_trees([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
        );
        if R * C > 8 {
            _mm_storeu_ps(
                sums.as_mut_ptr().add(8),
                lane_trees4([v[8], v[9], v[10], v[11]]),
            );
        }
        for r in 0..R {
            for c in 0..C {
                let mut tail = 0f32;
                for x in lanes * 8..d {
                    tail = (*q.add(r * d + x)).mul_add(T::value(k.add(c * rs), x, d), tail);
                }
                *out.add(r * CHUNK + c) = sums[r * C + c] + tail;
            }
        }
    }

    /// `R × C` integer scores (`portable::dot_q8i`), `R · C ≤ 8`. A block of
    /// 32 bytes is one register; `sign` + `maddubs` + `madd` (llama.cpp's
    /// `mul_sum_i8_pairs_float`) leave lane `l` the sum of the products at
    /// `4l..4l + 4` — `maddubs` adds pairs of at most 127² each, so it never
    /// saturates while no byte is -128 ([`super::quantize_query_rows`],
    /// [`super::quantize_q8_row`]) — and the high half added to the low makes
    /// the four lanes of both halves.
    #[inline(always)]
    pub(super) unsafe fn qk_q8i<const R: usize, const C: usize>(
        qi: *const i8,
        qs: *const f32,
        k: *const u8,
        d: usize,
        out: *mut f32,
    ) {
        let (rs, nb) = (super::q8_row_len(d), d / super::Q8_BLOCK);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm_setzero_ps(); C]; R];
        for b in 0..nb {
            let mut kv = [_mm256_setzero_si256(); C];
            let mut sk = [0f32; C];
            for ((kc, s), c) in kv.iter_mut().zip(sk.iter_mut()).zip(0..C) {
                let row = k.add(c * rs);
                *kc = _mm256_loadu_si256(row.add(b * 32).cast());
                *s = super::q8_scale(row, b * 32, d).to_f32();
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let qv = _mm256_loadu_si256(qi.add(r * d + b * 32).cast());
                let ax = _mm256_sign_epi8(qv, qv);
                let sq = *qs.add(r * nb + b);
                for ((a, kc), s) in acc_r.iter_mut().zip(&kv).zip(&sk) {
                    let sy = _mm256_sign_epi8(*kc, qv);
                    let eight = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
                    let lanes = _mm_add_epi32(
                        _mm256_castsi256_si128(eight),
                        _mm256_extracti128_si256(eight, 1),
                    );
                    *a = _mm_fmadd_ps(_mm_cvtepi32_ps(lanes), _mm_set1_ps(sq * s), *a);
                }
            }
        }
        // `(l0 + l1) + (l2 + l3)` of four accumulators at once: `hadd` of
        // pairs, then of their sums.
        let mut sums = [0f32; 8];
        let mut flat = [_mm_setzero_ps(); 8];
        for r in 0..R {
            for c in 0..C {
                flat[r * C + c] = acc[r][c];
            }
        }
        for (four, out4) in flat
            .as_chunks::<4>()
            .0
            .iter()
            .zip(sums.as_chunks_mut::<4>().0)
        {
            let t = _mm_hadd_ps(_mm_hadd_ps(four[0], four[1]), _mm_hadd_ps(four[2], four[3]));
            _mm_storeu_ps(out4.as_mut_ptr(), t);
        }
        for r in 0..R {
            for c in 0..C {
                *out.add(r * CHUNK + c) = sums[r * C + c];
            }
        }
    }

    /// `R` rows of `o_r += p_rj · v_j` for `j` in key order, sixteen output
    /// lanes at a time held in registers across the keys.
    #[inline(always)]
    pub(super) unsafe fn pv<T: CacheElem, const R: usize>(
        p: *const f32,
        v: *const T,
        keys: usize,
        d: usize,
        o: *mut f32,
        o_stride: usize,
    ) {
        pv_from::<T, R>(0, p, v, keys, d, o, o_stride)
    }

    /// [`pv`] over the output lanes from `x` (a multiple of eight) on.
    #[inline(always)]
    pub(super) unsafe fn pv_from<T: CacheElem, const R: usize>(
        mut x: usize,
        p: *const f32,
        v: *const T,
        keys: usize,
        d: usize,
        o: *mut f32,
        o_stride: usize,
    ) {
        let rs = T::row_len(d);
        while x + 16 <= d {
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            for (r, a) in acc.iter_mut().enumerate() {
                a[0] = _mm256_loadu_ps(o.add(r * o_stride + x));
                a[1] = _mm256_loadu_ps(o.add(r * o_stride + x + 8));
            }
            for j in 0..keys {
                let v0 = T::load8(v.add(j * rs), x, d);
                let v1 = T::load8(v.add(j * rs), x + 8, d);
                for (r, a) in acc.iter_mut().enumerate() {
                    let pr = _mm256_broadcast_ss(&*p.add(r * CHUNK + j));
                    a[0] = _mm256_fmadd_ps(pr, v0, a[0]);
                    a[1] = _mm256_fmadd_ps(pr, v1, a[1]);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(o.add(r * o_stride + x), a[0]);
                _mm256_storeu_ps(o.add(r * o_stride + x + 8), a[1]);
            }
            x += 16;
        }
        if x + 8 <= d {
            let mut acc = [_mm256_setzero_ps(); R];
            for (r, a) in acc.iter_mut().enumerate() {
                *a = _mm256_loadu_ps(o.add(r * o_stride + x));
            }
            for j in 0..keys {
                let v0 = T::load8(v.add(j * rs), x, d);
                for (r, a) in acc.iter_mut().enumerate() {
                    let pr = _mm256_broadcast_ss(&*p.add(r * CHUNK + j));
                    *a = _mm256_fmadd_ps(pr, v0, *a);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(o.add(r * o_stride + x), *a);
            }
            x += 8;
        }
        for xx in x..d {
            for j in 0..keys {
                for r in 0..R {
                    let y = o.add(r * o_stride + xx);
                    *y = (*p.add(r * CHUNK + j)).mul_add(T::value(v.add(j * rs), xx, d), *y);
                }
            }
        }
    }

    /// `y += a · x` over `n` elements.
    #[inline(always)]
    pub(super) unsafe fn axpy<T: CacheElem>(a: f32, x: *const T, y: *mut f32, n: usize) {
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            let r = _mm256_fmadd_ps(av, T::load8(x, i, n), _mm256_loadu_ps(y.add(i)));
            _mm256_storeu_ps(y.add(i), r);
            i += 8;
        }
        while i < n {
            *y.add(i) = a.mul_add(T::value(x, i, n), *y.add(i));
            i += 1;
        }
    }
}

/// `portable::qk`'s and `portable::pv`'s arithmetic on 64-bit ARM, four
/// lanes at a time. The scores keep `portable::dot`'s eight lanes as two
/// vectors and add them as its tree with pairwise adds (#547: the half cache
/// widened by FCVTL where it is read). The value sum holds
/// the rows' outputs in registers across a sub-block's keys (#546) —
/// the blocking the x86 kernel has, so a decode step's `Σ p·v` on a Mac is
/// not bound by storing its accumulators. `vfmaq_f32(a, b, c)` is `a + b·c`
/// rounded once, `portable::madd`'s fused multiply-add on this architecture,
/// so each element takes the same operations in the same key order.
///
/// Prior art: llama.cpp's NEON value add (`ggml_vec_mad_f32`, `vec.h`) is
/// `vfmaq_f32` sixteen floats a step, loading and storing the accumulator for
/// every key — the per-key shape this replaces.
/// The tiles on 512-bit registers, the same arithmetic as [`portable`]'s: a
/// score keeps its eight lanes and their tree, so a register holds TWO rows'
/// lanes against one key; a value sum is element by element, so its registers
/// are simply twice as wide. Thirty-two registers hold a tile of eight rows.
///
/// The build stays x86-64-v3: the processor is asked once ([`avx512::here`]).
/// Prior art: llama.cpp's float tile (`ggml-cpu/simd-gemm.h`) is 4 x 4
/// registers on AVX-512, "untested" by its own comment, and sums a score along
/// the head width in another order; ours has to be the bits the other kernels
/// give, whichever processor reads the row (#179).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod avx512 {
    use super::{CacheElem, CHUNK};
    use std::arch::x86_64::*;

    /// Fewer rows than this keep the AVX2 tiles: one or two rows fill no
    /// second pair of rows, and a decode step waits for memory anyway.
    pub(super) const FEWEST_ROWS: usize = 3;

    /// Does this processor run them? A/B `SWARMLLM_FLOAT_AVX512=0`.
    pub(super) fn here() -> bool {
        crate::inference::fast_math::wide_registers()
    }

    /// `super::qk_rows` for `rb` rows (3-8), four keys at a time.
    ///
    /// # Safety
    /// The processor has AVX-512F; `q` holds `rb` rows of `d`, `k` `keys` rows,
    /// `out` `keys` scores at every [`CHUNK`]th place for each row.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn qk_rows<T: CacheElem>(
        q: *const f32,
        rb: usize,
        k: *const T,
        keys: usize,
        d: usize,
        out: *mut f32,
    ) {
        let rs = T::row_len(d);
        macro_rules! pairs {
            ($p:literal) => {{
                let mut j = 0;
                while j + 4 <= keys {
                    qk::<T, $p, 4>(q, rb, k.add(j * rs), d, out.add(j));
                    j += 4;
                }
                match keys - j {
                    3 => qk::<T, $p, 3>(q, rb, k.add(j * rs), d, out.add(j)),
                    2 => qk::<T, $p, 2>(q, rb, k.add(j * rs), d, out.add(j)),
                    1 => qk::<T, $p, 1>(q, rb, k.add(j * rs), d, out.add(j)),
                    _ => {}
                }
            }};
        }
        match rb.div_ceil(2) {
            4 => pairs!(4),
            3 => pairs!(3),
            2 => pairs!(2),
            _ => pairs!(1),
        }
    }

    /// Two dot products' lanes beside two others' → their pairs' sums:
    /// `[a0 + a1, a2 + a3, b0 + b1, b2 + b3]` in every quarter.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn pair_sums(a: __m512, b: __m512) -> __m512 {
        _mm512_add_ps(
            _mm512_shuffle_ps(a, b, 0b10_00_10_00),
            _mm512_shuffle_ps(a, b, 0b11_01_11_01),
        )
    }

    /// `rb` rows, `P` pairs of them (the last row of an odd count is read
    /// twice and written once), against `C` keys (≤ 4).
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn qk<T: CacheElem, const P: usize, const C: usize>(
        q: *const f32,
        rb: usize,
        k: *const T,
        d: usize,
        out: *mut f32,
    ) {
        let lanes = d / 8;
        let rs = T::row_len(d);
        let row = |r: usize| q.add(r.min(rb - 1) * d);
        let mut acc = [[_mm512_setzero_ps(); 4]; P];
        for b in 0..lanes {
            let mut kv = [_mm512_setzero_ps(); C];
            for (c, kc) in kv.iter_mut().enumerate() {
                let eight = T::load8(k.add(c * rs), b * 8, d);
                *kc = _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(eight)));
            }
            for (p, acc_p) in acc.iter_mut().enumerate() {
                let first = _mm256_castps_pd(_mm256_loadu_ps(row(2 * p).add(b * 8)));
                let second = _mm256_castps_pd(_mm256_loadu_ps(row(2 * p + 1).add(b * 8)));
                let qv =
                    _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castpd256_pd512(first), second, 1));
                for (a, kc) in acc_p.iter_mut().zip(&kv) {
                    *a = _mm512_fmadd_ps(qv, *kc, *a);
                }
            }
        }
        for (p, a) in acc.iter().enumerate() {
            // Quarters: the first row's lanes 0-3 of all four keys, its lanes
            // 4-7, then the second row's. Each row's two are added last.
            let u = pair_sums(pair_sums(a[0], a[1]), pair_sums(a[2], a[3]));
            let both = _mm512_castps512_ps256(_mm512_add_ps(
                _mm512_shuffle_f32x4(u, u, 0b10_00_10_00),
                _mm512_shuffle_f32x4(u, u, 0b11_01_11_01),
            ));
            let sums = [_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1)];
            for (r, four) in (2 * p..rb).zip(sums) {
                let to = out.add(r * CHUNK);
                if C == 4 && lanes * 8 == d {
                    // The empty tail is added as the other kernels add it: it
                    // makes a sum of -0.0 0.0.
                    _mm_storeu_ps(to, _mm_add_ps(four, _mm_setzero_ps()));
                    continue;
                }
                let mut each = [0f32; 4];
                _mm_storeu_ps(each.as_mut_ptr(), four);
                for (c, sum) in each.iter().enumerate().take(C) {
                    let mut tail = 0f32;
                    for x in lanes * 8..d {
                        tail = (*row(r).add(x)).mul_add(T::value(k.add(c * rs), x, d), tail);
                    }
                    *to.add(c) = sum + tail;
                }
            }
        }
    }

    /// `super::pv_rows` for `rb` rows (3-8).
    ///
    /// # Safety
    /// The processor has AVX-512F; `p` holds `keys` weights at every
    /// [`CHUNK`]th place for each row, `v` `keys` rows, `o` `d` sums at every
    /// `o_stride`th place for each row.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn pv_rows<T: CacheElem>(
        p: *const f32,
        rb: usize,
        v: *const T,
        keys: usize,
        d: usize,
        o: *mut f32,
        o_stride: usize,
    ) {
        match rb {
            8 => pv::<T, 8>(p, v, keys, d, o, o_stride),
            7 => pv::<T, 7>(p, v, keys, d, o, o_stride),
            6 => pv::<T, 6>(p, v, keys, d, o, o_stride),
            5 => pv::<T, 5>(p, v, keys, d, o, o_stride),
            4 => pv::<T, 4>(p, v, keys, d, o, o_stride),
            _ => pv::<T, 3>(p, v, keys, d, o, o_stride),
        }
    }

    /// `R` rows, thirty-two output lanes at a time held in registers across
    /// the keys, then sixteen; what is left is [`super::avx::pv`]'s.
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn pv<T: CacheElem, const R: usize>(
        p: *const f32,
        v: *const T,
        keys: usize,
        d: usize,
        o: *mut f32,
        o_stride: usize,
    ) {
        let rs = T::row_len(d);
        let mut x = 0;
        while x + 32 <= d {
            let mut acc = [[_mm512_setzero_ps(); 2]; R];
            for (r, a) in acc.iter_mut().enumerate() {
                a[0] = _mm512_loadu_ps(o.add(r * o_stride + x));
                a[1] = _mm512_loadu_ps(o.add(r * o_stride + x + 16));
            }
            for j in 0..keys {
                let v0 = T::load16(v.add(j * rs), x, d);
                let v1 = T::load16(v.add(j * rs), x + 16, d);
                for (r, a) in acc.iter_mut().enumerate() {
                    let pr = _mm512_set1_ps(*p.add(r * CHUNK + j));
                    a[0] = _mm512_fmadd_ps(pr, v0, a[0]);
                    a[1] = _mm512_fmadd_ps(pr, v1, a[1]);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(o.add(r * o_stride + x), a[0]);
                _mm512_storeu_ps(o.add(r * o_stride + x + 16), a[1]);
            }
            x += 32;
        }
        if x + 16 <= d {
            let mut acc = [_mm512_setzero_ps(); R];
            for (r, a) in acc.iter_mut().enumerate() {
                *a = _mm512_loadu_ps(o.add(r * o_stride + x));
            }
            for j in 0..keys {
                let v0 = T::load16(v.add(j * rs), x, d);
                for (r, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(_mm512_set1_ps(*p.add(r * CHUNK + j)), v0, *a);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(o.add(r * o_stride + x), *a);
            }
            x += 16;
        }
        if x < d {
            super::avx::pv_from::<T, R>(x, p, v, keys, d, o, o_stride);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{CacheElem, CHUNK};
    use std::arch::aarch64::*;

    /// `y += a · x` over `n` elements — `portable::axpy`'s fused
    /// multiply-add per element, four lanes at a time, a half widened by
    /// FCVTL as it is read. The value sum of a sub-block whose rows end
    /// inside it (a prompt's causal edge, a check's rows) comes here, so it
    /// does not fall back to one `half::f16::to_f32` call per element (#547).
    /// Prior art: llama.cpp's `ggml_vec_mad_f16` (`vec.h`), `vfmaq_f32` over
    /// halves widened as loaded.
    #[inline(always)]
    pub(super) unsafe fn axpy<T: CacheElem>(a: f32, x: *const T, y: *mut f32, n: usize) {
        let av = vdupq_n_f32(a);
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(
                y.add(i),
                vfmaq_f32(vld1q_f32(y.add(i)), av, T::load4(x, i, n)),
            );
            i += 4;
        }
        while i < n {
            *y.add(i) = a.mul_add(T::value(x, i, n), *y.add(i));
            i += 1;
        }
    }

    /// `R × C` scores, `R · C ≤ 12`: `out[r * CHUNK + c] = dot(q_r, k_c)`.
    /// Lanes 0-3 and 4-7 of `portable::dot` are two vectors; `FADDP` twice
    /// adds them as its tree, `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 +
    /// l7))`, then the tail.
    #[inline(always)]
    pub(super) unsafe fn qk<T: CacheElem, const R: usize, const C: usize>(
        q: *const f32,
        k: *const T,
        d: usize,
        out: *mut f32,
    ) {
        let lanes = d / 8;
        let rs = T::row_len(d);
        let mut acc = [[[vdupq_n_f32(0.0); 2]; C]; R];
        for b in 0..lanes {
            let mut kv = [[vdupq_n_f32(0.0); 2]; C];
            for (c, kc) in kv.iter_mut().enumerate() {
                let row = k.add(c * rs);
                *kc = [T::load4(row, b * 8, d), T::load4(row, b * 8 + 4, d)];
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let at = q.add(r * d + b * 8);
                let qv = [vld1q_f32(at), vld1q_f32(at.add(4))];
                for (a, kc) in acc_r.iter_mut().zip(&kv) {
                    a[0] = vfmaq_f32(a[0], qv[0], kc[0]);
                    a[1] = vfmaq_f32(a[1], qv[1], kc[1]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            for (c, a) in acc_r.iter().enumerate() {
                let pairs = vpaddq_f32(a[0], a[1]);
                let quads = vpaddq_f32(pairs, pairs);
                let tree = vgetq_lane_f32::<0>(quads) + vgetq_lane_f32::<1>(quads);
                let mut tail = 0f32;
                for x in lanes * 8..d {
                    tail = (*q.add(r * d + x)).mul_add(T::value(k.add(c * rs), x, d), tail);
                }
                *out.add(r * CHUNK + c) = tree + tail;
            }
        }
    }

    /// Four products into each lane of the integer scores
    /// (`portable::dot_q8i`): lane `i` of `dot4_into(acc, a, b)` is
    /// `acc[i] + Σ a[4i + t] · b[4i + t]` for `t < 4`, exact.
    pub(super) trait Dot4 {
        unsafe fn dot4_into(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t;
    }

    /// The dot-product extension's `SDOT`: every Apple processor, Armv8.4 on
    /// (and some Armv8.2 cores). Written as the instruction itself: its
    /// intrinsic `vdotq_s32` is stable only from Rust 1.98, past this crate's
    /// minimum (1.90). `.arch_extension` lets the assembler take it in any
    /// function; it runs only where compiled in or detected ([`qk_q8i`]).
    pub(super) struct SDot;
    impl Dot4 for SDot {
        #[inline(always)]
        unsafe fn dot4_into(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
            acc
        }
    }

    /// Without the extension (a Cortex-A72, say): the products widened to
    /// sixteen bits (`SMULL`, `SMULL2`), pairs added (`SADDLP`), pairs of
    /// pairs (`ADDP`) — the same lanes. Prior art: llama.cpp's
    /// `ggml_vdotq_s32` stand-in (`ggml-cpu/simd-mappings.h`) sums pairs
    /// across the two halves instead, which gives other lanes. Built where the
    /// extension is not compiled in, and for the tests that hold it to SDOT's.
    #[cfg(any(test, not(target_feature = "dotprod")))]
    pub(super) struct NoDot;
    #[cfg(any(test, not(target_feature = "dotprod")))]
    impl Dot4 for NoDot {
        #[inline(always)]
        unsafe fn dot4_into(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
            let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
            let hi = vmull_high_s8(a, b);
            vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)))
        }
    }

    /// `R × C` integer scores, `R · C ≤ MOST_Q8I_PAIRS`, by `SDOT` where it is
    /// compiled in (every Apple build) or detected, else by `NoDot`.
    #[inline(always)]
    pub(super) unsafe fn qk_q8i<const R: usize, const C: usize>(
        qi: *const i8,
        qs: *const f32,
        k: *const u8,
        d: usize,
        out: *mut f32,
    ) {
        #[cfg(target_feature = "dotprod")]
        {
            qk_q8i_with::<R, C, SDot>(qi, qs, k, d, out)
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                qk_q8i_sdot::<R, C>(qi, qs, k, d, out)
            } else {
                qk_q8i_with::<R, C, NoDot>(qi, qs, k, d, out)
            }
        }
    }

    #[cfg(not(target_feature = "dotprod"))]
    #[target_feature(enable = "dotprod")]
    unsafe fn qk_q8i_sdot<const R: usize, const C: usize>(
        qi: *const i8,
        qs: *const f32,
        k: *const u8,
        d: usize,
        out: *mut f32,
    ) {
        qk_q8i_with::<R, C, SDot>(qi, qs, k, d, out)
    }

    /// `portable::dot_q8i` for `R × C` pairs: a block's 32 bytes as two
    /// vectors, their `SDOT`s chained into one accumulator (the four lanes of
    /// both halves, exact), made f32 (`SCVTF`) once and multiply-added by the
    /// pair's `s_q · s_k`; the four lanes added `(l0 + l1) + (l2 + l3)` by a
    /// pairwise add. llama.cpp's NEON q8_0 dot sums the halves the same way
    /// (`quants.c`, `ggml_vec_dot_q8_0_q8_0`).
    #[inline(always)]
    pub(super) unsafe fn qk_q8i_with<const R: usize, const C: usize, D: Dot4>(
        qi: *const i8,
        qs: *const f32,
        k: *const u8,
        d: usize,
        out: *mut f32,
    ) {
        let (rs, nb) = (super::q8_row_len(d), d / super::Q8_BLOCK);
        let mut acc = [[vdupq_n_f32(0.0); C]; R];
        for b in 0..nb {
            let mut kv = [[vdupq_n_s8(0); 2]; C];
            // Each key's scale in every lane: `s_k · s_q` is then one
            // multiply by the row's scale (`s_q · s_k`, the same product).
            let mut sk = [vdupq_n_f32(0.0); C];
            for ((kc, s), c) in kv.iter_mut().zip(sk.iter_mut()).zip(0..C) {
                let row = k.add(c * rs);
                let at = row.add(b * 32).cast::<i8>();
                *kc = [vld1q_s8(at), vld1q_s8(at.add(16))];
                *s = vdupq_n_f32(super::q8_scale(row, b * 32, d).to_f32());
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let at = qi.add(r * d + b * 32);
                let qv = [vld1q_s8(at), vld1q_s8(at.add(16))];
                let sq = *qs.add(r * nb + b);
                for ((a, kc), s) in acc_r.iter_mut().zip(&kv).zip(&sk) {
                    let lanes =
                        D::dot4_into(D::dot4_into(vdupq_n_s32(0), qv[0], kc[0]), qv[1], kc[1]);
                    *a = vfmaq_f32(*a, vcvtq_f32_s32(lanes), vmulq_n_f32(*s, sq));
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            for (c, a) in acc_r.iter().enumerate() {
                let pairs = vpaddq_f32(*a, *a);
                *out.add(r * CHUNK + c) = vgetq_lane_f32::<0>(pairs) + vgetq_lane_f32::<1>(pairs);
            }
        }
    }

    /// `o[r] += Σ_j p[r][j] · v[j]` for `R` rows over `keys` keys.
    #[inline(always)]
    pub(super) unsafe fn pv<T: CacheElem, const R: usize>(
        p: *const f32,
        v: *const T,
        keys: usize,
        d: usize,
        o: *mut f32,
        o_stride: usize,
    ) {
        let rs = T::row_len(d);
        let mut x = 0;
        while x + 16 <= d {
            let mut acc = [[vdupq_n_f32(0.0); 4]; R];
            for (r, a) in acc.iter_mut().enumerate() {
                for (l, al) in a.iter_mut().enumerate() {
                    *al = vld1q_f32(o.add(r * o_stride + x + 4 * l));
                }
            }
            for j in 0..keys {
                let row = v.add(j * rs);
                let vj = [
                    T::load4(row, x, d),
                    T::load4(row, x + 4, d),
                    T::load4(row, x + 8, d),
                    T::load4(row, x + 12, d),
                ];
                for (r, a) in acc.iter_mut().enumerate() {
                    let pr = vdupq_n_f32(*p.add(r * CHUNK + j));
                    for (al, vl) in a.iter_mut().zip(&vj) {
                        *al = vfmaq_f32(*al, pr, *vl);
                    }
                }
            }
            for (r, a) in acc.iter().enumerate() {
                for (l, al) in a.iter().enumerate() {
                    vst1q_f32(o.add(r * o_stride + x + 4 * l), *al);
                }
            }
            x += 16;
        }
        while x + 4 <= d {
            let mut acc = [vdupq_n_f32(0.0); R];
            for (r, a) in acc.iter_mut().enumerate() {
                *a = vld1q_f32(o.add(r * o_stride + x));
            }
            for j in 0..keys {
                let vj = T::load4(v.add(j * rs), x, d);
                for (r, a) in acc.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, vdupq_n_f32(*p.add(r * CHUNK + j)), vj);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                vst1q_f32(o.add(r * o_stride + x), *a);
            }
            x += 4;
        }
        while x < d {
            for r in 0..R {
                let mut y = *o.add(r * o_stride + x);
                for j in 0..keys {
                    y = (*p.add(r * CHUNK + j)).mul_add(T::value(v.add(j * rs), x, d), y);
                }
                *o.add(r * o_stride + x) = y;
            }
            x += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiles this machine runs: AVX2's (NEON's, the portable ones') and,
    /// where the processor has them, the 512-bit ones, with each one's most rows.
    fn tiles() -> Vec<(bool, usize)> {
        let mut t = vec![(false, 6)];
        if wide_tiles() {
            t.push((true, 8));
        }
        t
    }

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// One row's scores against `keys` keys by the portable arithmetic.
    fn portable_scores(q: &[f32], k: &[f32], keys: usize, d: usize, out: &mut [f32]) {
        for c in 0..keys {
            portable::qk::<f32, 1, 1>(q, &k[c * d..], d, &mut out[c..]);
        }
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|f| f.to_bits()).collect()
    }

    /// Every blocked score and value-sum is the portable arithmetic bit for
    /// bit — at every block shape the dispatch uses, and at head
    /// widths with and without a tail. On an AVX2 + FMA build this checks the
    /// vector kernels against the portable arithmetic.
    #[test]
    fn the_vector_kernels_are_the_portable_arithmetic_exactly() {
        // 70: a head width with a tail past the last whole vector of four.
        for d in [64usize, 70, 80, 100, 128, 256] {
            let q = noise(TILE_MOST_ROWS * d, d as u32);
            let k = noise(8 * d, 7 + d as u32);
            let want = |r: usize, c: usize| {
                let mut one = [0f32; 1];
                portable::qk::<f32, 1, 1>(&q[r * d..], &k[c * d..], d, &mut one);
                one[0]
            };
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                for keys in 1..=8usize {
                    let mut out = vec![f32::NAN; TILE_MOST_ROWS * CHUNK];
                    qk_rows_with(wide, &q[..rb * d], rb, &k[..keys * d], keys, d, &mut out);
                    for r in 0..rb {
                        for c in 0..keys {
                            assert_eq!(
                                out[r * CHUNK + c].to_bits(),
                                want(r, c).to_bits(),
                                "d={d} rows={rb} keys={keys} at {r},{c}"
                            );
                        }
                    }
                }
            }

            let keys = 37;
            let p = noise(TILE_MOST_ROWS * CHUNK, 3 + d as u32);
            let v = noise(keys * d, 11 + d as u32);
            let w = partial_len(d);
            let start = noise(TILE_MOST_ROWS * w, 5);
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                let mut got = start.clone();
                pv_rows_with(wide, &p, rb, &v, keys, d, &mut got, w);
                let mut want = start.clone();
                for r in 0..rb {
                    portable::pv::<f32, 1>(&p[r * CHUNK..], &v, keys, d, &mut want[r * w..], w);
                }
                assert_eq!(bits(&got), bits(&want), "pv d={d} rows={rb}");
            }

            let mut got = start[..d].to_vec();
            axpy(0.37, &v[..d], &mut got);
            let mut want = start[..d].to_vec();
            portable::axpy(0.37, &v[..d], &mut want);
            assert_eq!(bits(&got), bits(&want), "axpy d={d}");
        }
    }

    fn halves(x: &[f32]) -> Vec<half::f16> {
        x.iter().map(|&f| half::f16::from_f32(f)).collect()
    }

    fn widened(x: &[half::f16]) -> Vec<f32> {
        x.iter().map(|h| h.to_f32()).collect()
    }

    /// The kernels reading a half cache themselves (#547) make exactly the
    /// products and sums the f32 kernels make from its widened copy — at every
    /// block shape the dispatch uses, with and without a tail.
    #[test]
    fn the_kernels_read_halves_as_their_widened_copies_exactly() {
        for d in [64usize, 70, 80, 100, 128, 256] {
            let q = noise(TILE_MOST_ROWS * d, d as u32);
            let k16 = halves(&noise(8 * d, 7 + d as u32));
            let k32 = widened(&k16);
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                for keys in 1..=8usize {
                    let mut got = vec![f32::NAN; TILE_MOST_ROWS * CHUNK];
                    qk_rows_with(wide, &q[..rb * d], rb, &k16[..keys * d], keys, d, &mut got);
                    let mut want = vec![f32::NAN; TILE_MOST_ROWS * CHUNK];
                    for r in 0..rb {
                        portable_scores(
                            &q[r * d..(r + 1) * d],
                            &k32,
                            keys,
                            d,
                            &mut want[r * CHUNK..],
                        );
                    }
                    assert_eq!(bits(&got), bits(&want), "qk d={d} rows={rb} keys={keys}");
                }
            }
            let keys = 37;
            let p = noise(TILE_MOST_ROWS * CHUNK, 3 + d as u32);
            let v16 = halves(&noise(keys * d, 11 + d as u32));
            let v32 = widened(&v16);
            let w = partial_len(d);
            let start = noise(TILE_MOST_ROWS * w, 5);
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                let mut got = start.clone();
                pv_rows_with(wide, &p, rb, &v16, keys, d, &mut got, w);
                let mut want = start.clone();
                for r in 0..rb {
                    portable::pv::<f32, 1>(&p[r * CHUNK..], &v32, keys, d, &mut want[r * w..], w);
                }
                assert_eq!(bits(&got), bits(&want), "pv d={d} rows={rb}");
            }
            let mut got = start[..d].to_vec();
            axpy(0.37, &v16[..d], &mut got);
            let mut want = start[..d].to_vec();
            axpy(0.37, &v32[..d], &mut want);
            assert_eq!(bits(&got), bits(&want), "axpy d={d}");
        }
    }

    /// A whole chunk over a half cache read in registers (#547) is the chunk
    /// the scratch path makes, bit for bit: rows seeing different spans of the
    /// chunk (a causal prompt's), a mask, a soft-cap, keys starting mid-chunk.
    #[test]
    fn a_half_chunk_read_in_registers_is_the_widened_chunk_exactly() {
        let (d, nr, s_len, key_origin) = (128usize, 6usize, 700usize, 100usize);
        let q = noise(nr * d, 1);
        let k = halves(&noise(s_len * d, 2));
        let v = halves(&noise(s_len * d, 3));
        let w = partial_len(d);
        // Row r sees keys 0..=s_len-1-(nr-1-r)*37: a prompt's causal rows, so
        // some chunks have rows ending mid-chunk.
        let seen: Vec<Range<usize>> = (0..nr).map(|r| 0..s_len - (nr - 1 - r) * 37).collect();
        let masks: Vec<Vec<f32>> = (0..nr)
            .map(|r| {
                (0..s_len)
                    .map(|j| {
                        if j >= seen[r].end {
                            f32::NEG_INFINITY
                        } else {
                            (j % 5) as f32 * -0.25
                        }
                    })
                    .collect()
            })
            .collect();
        for softcap in [None, Some(30.0f32)] {
            for masked in [false, true] {
                let mask = |r: usize| masked.then(|| masks[r].as_slice());
                for ac in chunks_spanned(key_origin, s_len) {
                    let mut scores = vec![0f32; nr * CHUNK];
                    let mut got = vec![f32::NAN; nr * w];
                    let keys = KeysFrom {
                        k: &k[..],
                        v: &v[..],
                        first: 0,
                        s_len,
                        in_memory: true,
                    };
                    chunk_partials_at(
                        &q,
                        &seen,
                        keys,
                        d,
                        key_origin,
                        ac,
                        &mask,
                        0.088,
                        softcap,
                        &mut scores,
                        &mut got,
                    );
                    let mut want = vec![f32::NAN; nr * w];
                    chunk_partials_widened(
                        &q,
                        &seen,
                        &k,
                        &v,
                        d,
                        key_origin,
                        ac,
                        &mask,
                        0.088,
                        softcap,
                        &mut scores,
                        &mut want,
                    );
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "chunk {ac} softcap={softcap:?} masked={masked}"
                    );
                }
            }
        }
    }

    fn q8_rows(x: &[f32], d: usize) -> Vec<u8> {
        let mut out = vec![0u8; x.len() / d * q8_row_len(d)];
        for (row, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(q8_row_len(d))) {
            quantize_q8_row(row, o);
        }
        out
    }

    fn q8_values(rows: &[u8], d: usize) -> Vec<f32> {
        rows.chunks_exact(q8_row_len(d))
            .flat_map(|row| (0..d).map(move |x| q8_value(row, x, d)))
            .collect()
    }

    /// The kernels reading an 8-bit cache themselves (#606) make exactly the
    /// products and sums the f32 kernels make from the values it holds — at
    /// every block shape the dispatch uses and at two, three, four and eight
    /// blocks a row.
    #[test]
    fn the_kernels_read_8bit_rows_as_their_values_exactly() {
        for d in [64usize, 96, 128, 256] {
            let rs = q8_row_len(d);
            let q = noise(TILE_MOST_ROWS * d, d as u32);
            let k8 = q8_rows(&noise(8 * d, 7 + d as u32), d);
            let k32 = q8_values(&k8, d);
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                for keys in 1..=8usize {
                    let mut got = vec![f32::NAN; TILE_MOST_ROWS * CHUNK];
                    qk_rows_with(wide, &q[..rb * d], rb, &k8[..keys * rs], keys, d, &mut got);
                    let mut want = vec![f32::NAN; TILE_MOST_ROWS * CHUNK];
                    for r in 0..rb {
                        portable_scores(
                            &q[r * d..(r + 1) * d],
                            &k32,
                            keys,
                            d,
                            &mut want[r * CHUNK..],
                        );
                    }
                    assert_eq!(bits(&got), bits(&want), "qk d={d} rows={rb} keys={keys}");
                }
            }
            let keys = 37;
            let p = noise(TILE_MOST_ROWS * CHUNK, 3 + d as u32);
            let v8 = q8_rows(&noise(keys * d, 11 + d as u32), d);
            let v32 = q8_values(&v8, d);
            let w = partial_len(d);
            let start = noise(TILE_MOST_ROWS * w, 5);
            for (wide, rb) in tiles()
                .into_iter()
                .flat_map(|(w, m)| (1..=m).map(move |r| (w, r)))
            {
                let mut got = start.clone();
                pv_rows_with(wide, &p, rb, &v8, keys, d, &mut got, w);
                let mut want = start.clone();
                for r in 0..rb {
                    portable::pv::<f32, 1>(&p[r * CHUNK..], &v32, keys, d, &mut want[r * w..], w);
                }
                assert_eq!(bits(&got), bits(&want), "pv d={d} rows={rb}");
                // And the portable arithmetic the vector kernels must equal.
                let mut plain = start.clone();
                match rb {
                    1 => portable::pv::<u8, 1>(&p, &v8, keys, d, &mut plain, w),
                    2 => portable::pv::<u8, 2>(&p, &v8, keys, d, &mut plain, w),
                    3 => portable::pv::<u8, 3>(&p, &v8, keys, d, &mut plain, w),
                    4 => portable::pv::<u8, 4>(&p, &v8, keys, d, &mut plain, w),
                    5 => portable::pv::<u8, 5>(&p, &v8, keys, d, &mut plain, w),
                    6 => portable::pv::<u8, 6>(&p, &v8, keys, d, &mut plain, w),
                    7 => portable::pv::<u8, 7>(&p, &v8, keys, d, &mut plain, w),
                    8 => portable::pv::<u8, 8>(&p, &v8, keys, d, &mut plain, w),
                    _ => unreachable!("a tile of {rb} rows"),
                }
                assert_eq!(bits(&got), bits(&plain), "portable pv d={d} rows={rb}");
            }
            let mut got = start[..d].to_vec();
            axpy(0.37, &v8[..rs], &mut got);
            let mut want = start[..d].to_vec();
            axpy(0.37, &v32[..d], &mut want);
            assert_eq!(bits(&got), bits(&want), "axpy d={d}");
            let mut one = [0f32; 1];
            portable::qk::<u8, 1, 1>(&q, &k8, d, &mut one);
            let mut vec_one = vec![f32::NAN; CHUNK];
            qk_rows(&q[..d], 1, &k8[..rs], 1, d, &mut vec_one);
            assert_eq!(one[0].to_bits(), vec_one[0].to_bits(), "portable qk d={d}");
        }
    }

    /// The 8-bit row (#606): each block's largest value lands on ±127, every
    /// value within half a step of what was written, a zero or a tiny block's
    /// scale is f16's smallest normal, and a row read back and written again
    /// is the same bytes.
    #[test]
    fn an_8bit_row_keeps_each_value_within_half_a_step_and_writes_back_the_same() {
        let d = 128;
        let mut x = noise(d, 9);
        x[32..64].iter_mut().for_each(|v| *v *= 1e-7); // a tiny block
        x[64..96].iter_mut().for_each(|v| *v = 0.0); // a zero block
        x[96] = 300.0; // an outlier owns its block's scale
        let mut row = vec![0u8; q8_row_len(d)];
        quantize_q8_row(&x, &mut row);
        assert_eq!(row.len(), 136);
        let back: Vec<f32> = (0..d).map(|i| q8_value(&row, i, d)).collect();
        for b in 0..d / Q8_BLOCK {
            let s = half::f16::from_le_bytes([row[d + 2 * b], row[d + 2 * b + 1]]);
            assert!(s >= half::f16::MIN_POSITIVE, "block {b}'s scale is normal");
            let block = b * Q8_BLOCK..(b + 1) * Q8_BLOCK;
            let qmax = row[block.clone()]
                .iter()
                .map(|&q| (q as i8).unsigned_abs())
                .max();
            if b == 0 || b == 3 {
                assert_eq!(qmax, Some(127), "block {b}'s largest value is ±127");
            }
            for i in block {
                assert!((x[i] - back[i]).abs() <= s.to_f32() / 2.0, "value {i}");
            }
        }
        assert!(back[64..96].iter().all(|&v| v == 0.0));
        let mut again = vec![0u8; q8_row_len(d)];
        quantize_q8_row(&back, &mut again);
        assert_eq!(again, row, "a row read back writes back the same");
    }

    /// A whole chunk over an 8-bit cache is the chunk over its values, bit for
    /// bit: rows seeing different spans of the chunk, a mask, a soft-cap, keys
    /// starting mid-chunk.
    #[test]
    fn an_8bit_chunk_is_the_chunk_over_its_values_exactly() {
        // A decode step's few rows read the rows in registers; a prompt task's
        // many widen the chunk first (`q8_widened_first`): the same bits.
        for nr in [6usize, WIDEN_FIRST_ROWS + 4] {
            an_8bit_chunk_of_rows_is_the_chunk_over_its_values(nr);
        }
    }

    fn an_8bit_chunk_of_rows_is_the_chunk_over_its_values(nr: usize) {
        let (d, s_len, key_origin) = (128usize, 900usize, 100usize);
        let q = noise(nr * d, 1);
        let k8 = q8_rows(&noise(s_len * d, 2), d);
        let v8 = q8_rows(&noise(s_len * d, 3), d);
        let (k32, v32) = (q8_values(&k8, d), q8_values(&v8, d));
        let w = partial_len(d);
        let seen: Vec<Range<usize>> = (0..nr).map(|r| 0..s_len - (nr - 1 - r) * 37).collect();
        let masks: Vec<Vec<f32>> = (0..nr)
            .map(|r| {
                (0..s_len)
                    .map(|j| {
                        if j >= seen[r].end {
                            f32::NEG_INFINITY
                        } else {
                            (j % 5) as f32 * -0.25
                        }
                    })
                    .collect()
            })
            .collect();
        for softcap in [None, Some(30.0f32)] {
            for masked in [false, true] {
                let mask = |r: usize| masked.then(|| masks[r].as_slice());
                for ac in chunks_spanned(key_origin, s_len) {
                    let mut scores = vec![0f32; nr * CHUNK];
                    let mut got = vec![f32::NAN; nr * w];
                    chunk_partials_of(
                        &q,
                        &seen,
                        Plane::Q8(&k8),
                        Plane::Q8(&v8),
                        d,
                        key_origin,
                        ac,
                        &mask,
                        0.088,
                        softcap,
                        &mut scores,
                        &mut got,
                    );
                    let mut want = vec![f32::NAN; nr * w];
                    chunk_partials(
                        &q,
                        &seen,
                        &k32,
                        &v32,
                        d,
                        key_origin,
                        ac,
                        &mask,
                        0.088,
                        softcap,
                        &mut scores,
                        &mut want,
                    );
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{nr} rows, chunk {ac} softcap={softcap:?} masked={masked}"
                    );
                }
            }
        }
    }

    fn query_q8(q: &[f32], d: usize) -> (Vec<i8>, Vec<f32>) {
        let mut qi = vec![0i8; q.len()];
        let mut qs = vec![0f32; q.len() / Q8_BLOCK];
        quantize_query_rows(q, d, &mut qi, &mut qs);
        (qi, qs)
    }

    /// The integer scores (#606 step 1b): every kernel — AVX2's
    /// `maddubs`, NEON's `sdot` and its stand-in without the extension — is
    /// `portable::dot_q8i` bit for bit, at every tile the dispatch uses and at
    /// one to eight blocks a row; a block of the query that is zero, tiny or
    /// owned by an outlier included.
    #[test]
    fn the_integer_score_kernels_are_the_portable_arithmetic_exactly() {
        for d in [32usize, 64, 96, 128, 256] {
            let rs = q8_row_len(d);
            let nb = d / Q8_BLOCK;
            let mut q = noise(4 * d, 31 + d as u32);
            q[..Q8_BLOCK].iter_mut().for_each(|v| *v = 0.0);
            if d >= 64 {
                q[d + Q8_BLOCK] = 40.0; // an outlier owns its block's scale
                q[2 * d..2 * d + Q8_BLOCK]
                    .iter_mut()
                    .for_each(|v| *v *= 1e-30);
            }
            let (qi, qs) = query_q8(&q, d);
            let k8 = q8_rows(&noise(8 * d, 37 + d as u32), d);
            let want = |r: usize, c: usize| {
                portable::dot_q8i(&qi[r * d..], &qs[r * nb..], &k8[c * rs..(c + 1) * rs], d)
            };
            // The portable tile is the pairs' dots, laid out as the kernels lay
            // theirs.
            let mut tile = vec![f32::NAN; 4 * CHUNK];
            portable::qk_q8i::<4, 2>(&qi, &qs, &k8, d, &mut tile);
            for (r, c) in (0..4).flat_map(|r| (0..2).map(move |c| (r, c))) {
                assert_eq!(
                    tile[r * CHUNK + c].to_bits(),
                    want(r, c).to_bits(),
                    "tile {r},{c}"
                );
            }
            for rb in 1..=4usize {
                for keys in 1..=8usize {
                    let mut out = vec![f32::NAN; 4 * CHUNK];
                    qk_rows_q8i(&qi, &qs, rb, &k8[..keys * rs], keys, d, &mut out);
                    for r in 0..rb {
                        for c in 0..keys {
                            assert_eq!(
                                out[r * CHUNK + c].to_bits(),
                                want(r, c).to_bits(),
                                "d={d} rows={rb} keys={keys} at {r},{c}"
                            );
                        }
                    }
                }
            }
            // Without the dot-product extension, the same lanes.
            #[cfg(target_arch = "aarch64")]
            for r in 0..4 {
                let mut out = vec![f32::NAN; CHUNK];
                // SAFETY: one row of `d` quantised values and its scales, one
                // whole key row, one score written.
                unsafe {
                    neon::qk_q8i_with::<1, 1, neon::NoDot>(
                        qi[r * d..].as_ptr(),
                        qs[r * nb..].as_ptr(),
                        k8.as_ptr(),
                        d,
                        out.as_mut_ptr(),
                    )
                };
                assert_eq!(
                    out[0].to_bits(),
                    want(r, 0).to_bits(),
                    "NoDot d={d} row {r}"
                );
            }
        }
    }

    /// An integer score is the score over the values within what quantising
    /// the query moved: each query value by at most half its block's step.
    #[test]
    fn an_integer_score_is_the_score_over_the_values_within_the_query_s_rounding() {
        let d = 128;
        let nb = d / Q8_BLOCK;
        let q = noise(d, 41);
        let (qi, qs) = query_q8(&q, d);
        let k8 = q8_rows(&noise(16 * d, 43), d);
        let k32 = q8_values(&k8, d);
        for c in 0..16 {
            let kc = &k32[c * d..(c + 1) * d];
            let exact: f64 = q
                .iter()
                .zip(kc)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let bound: f64 = (0..d)
                .map(|x| f64::from(qs[x / Q8_BLOCK]) / 2.0 * f64::from(kc[x].abs()))
                .sum();
            let got = f64::from(portable::dot_q8i(
                &qi,
                &qs,
                &k8[c * q8_row_len(d)..(c + 1) * q8_row_len(d)],
                d,
            ));
            assert!(
                (got - exact).abs() <= bound * 1.001 + 1e-5,
                "key {c}: {got} against {exact}, bound {bound} ({nb} blocks)"
            );
        }
    }

    /// The query's quantisation: a block's largest value lands on ±127, a zero
    /// block is zeros with scale 0, a NaN makes its block's scale NaN, and no
    /// value is -128 (AVX2's `maddubs` would saturate on it).
    #[test]
    fn a_query_row_quantises_to_int8_within_half_a_step() {
        let d = 128;
        let mut q = noise(d, 47);
        q[32..64].iter_mut().for_each(|v| *v = 0.0);
        q[64] = -9.0;
        q[100] = f32::NAN;
        let (qi, qs) = query_q8(&q, d);
        assert_eq!(qs[1], 0.0);
        assert!(qi[32..64].iter().all(|&v| v == 0));
        assert_eq!(qi[64], -127);
        assert!(qs[3].is_nan());
        assert!(qi.iter().all(|&v| v != i8::MIN));
        for x in (0..32).chain(64..96) {
            let s = qs[x / Q8_BLOCK];
            assert!(
                (q[x] - f32::from(qi[x]) * s).abs() <= s / 2.0 * 1.0001,
                "value {x}"
            );
        }
    }

    /// #179 in the integer arithmetic: a row's partial over a chunk is the
    /// same bits whether the row is scored alone (a decode step, values read
    /// in registers) or among many (a prompt task: values widened first) —
    /// rows seeing different spans, a mask, a soft-cap, keys from mid-chunk.
    #[test]
    fn an_8bit_chunk_scored_in_integers_reads_a_row_the_same_in_every_forward() {
        let (d, s_len, key_origin) = (128usize, 900usize, 100usize);
        let nr = WIDEN_FIRST_ROWS + 4;
        let q = noise(nr * d, 51);
        let k8 = q8_rows(&noise(s_len * d, 52), d);
        let v8 = q8_rows(&noise(s_len * d, 53), d);
        let w = partial_len(d);
        let seen: Vec<Range<usize>> = (0..nr).map(|r| 0..s_len - (nr - 1 - r) * 29).collect();
        let masks: Vec<Vec<f32>> = (0..nr)
            .map(|r| {
                (0..s_len)
                    .map(|j| {
                        if j >= seen[r].end {
                            f32::NEG_INFINITY
                        } else {
                            (j % 3) as f32 * -0.5
                        }
                    })
                    .collect()
            })
            .collect();
        for softcap in [None, Some(30.0f32)] {
            for masked in [false, true] {
                for ac in chunks_spanned(key_origin, s_len) {
                    let mask = |r: usize| masked.then(|| masks[r].as_slice());
                    let mut scores = vec![0f32; nr * CHUNK];
                    let mut many = vec![f32::NAN; nr * w];
                    chunk_partials_q8(
                        &q,
                        &seen,
                        &k8,
                        &v8,
                        d,
                        key_origin,
                        ac,
                        &mask,
                        0.088,
                        softcap,
                        &mut scores,
                        &mut many,
                        true,
                    );
                    for r in 0..nr {
                        let one = |_: usize| masked.then(|| masks[r].as_slice());
                        let mut alone = vec![f32::NAN; w];
                        chunk_partials_q8(
                            &q[r * d..(r + 1) * d],
                            &seen[r..r + 1],
                            &k8,
                            &v8,
                            d,
                            key_origin,
                            ac,
                            &one,
                            0.088,
                            softcap,
                            &mut scores,
                            &mut alone,
                            true,
                        );
                        assert_eq!(
                            bits(&alone),
                            bits(&many[r * w..(r + 1) * w]),
                            "row {r}, chunk {ac} softcap={softcap:?} masked={masked}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_row_reads_from_its_first_to_its_last_visible_key() {
        let inf = f32::NEG_INFINITY;
        assert_eq!(visible_range(None, 9), 0..9);
        assert_eq!(visible_range(Some(&[0.0, 0.0, inf, inf]), 4), 0..2);
        // Keys hidden at the start (a window) are not read either.
        assert_eq!(visible_range(Some(&[inf, 0.0, 0.0, inf]), 4), 1..3);
        // A hidden key between visible ones stays inside the row.
        assert_eq!(visible_range(Some(&[0.0, inf, 0.0]), 3), 0..3);
        assert_eq!(visible_range(Some(&[inf, inf]), 2), 0..0);
        assert_eq!(chunks_spanned(0, 1), 0..1);
        assert_eq!(chunks_spanned(0, CHUNK + 1), 0..2);
        assert_eq!(chunks_spanned(CHUNK - 1, 2), 0..2);
        assert_eq!(chunks_spanned(3 * CHUNK + 5, 10), 3..4);
    }
}
