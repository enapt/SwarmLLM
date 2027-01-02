//! SwarmLLM patch (FUTURE_WORK #559): processor Q4_K, Q5_K, Q6_K, Q2_K, Q3_K and Q8_0 weights repacked
//! four rows at a time.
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
//! Q6_K (a Q4_K_M file's output head, and its `ffn_down` and `attn_v` in about a third of the
//! layers): ik's `block_q6_k_r4` (`ggml-common.h:433`), `repack_q6_k` (`iqk_quantize.cpp:7406`)
//! and `mul_mat_q6_k_r4_q8_k` (`iqk_gemm_kquants.cpp:1638`, non-VNNI; ARM `:4008`), with the
//! scales applied the many-rows way at every width (ik's `nrc_y == 1` applies the activation's
//! scale first). The AVX2 kernel takes the quants as 0..63 and folds the 32 they are offset by
//! through the activation's sums per 16; the ARM one subtracts it from the quants.
//!
//! Q2_K (a Q2_K file's experts and most of its projections — the Qwen3-30B-A3B Q2_K a processor
//! reads a prompt of at 0.73× ik_llama.cpp's pace): ik's `block_q2_k_r4` (`ggml-common.h:353`),
//! `repack_q2_k` (`iqk_quantize.cpp:7763`) and `mul_mat_q2_k_r4_q8_k`
//! (`iqk_gemm_kquants.cpp:1201`; ARM `:3712`). The AVX2 kernel takes the arithmetic of ik's VNNI
//! branch — the sub-block scales applied as integers, one float multiply-add per block — over
//! `maddubs`, because its non-VNNI branch applies the activation's scale another way at one row
//! (`nrc_y == 1`); the mins come off through the activation's sums per 16, before the quants'
//! term, at every width. The ARM kernel is ik's as it is: it has no one-row case.
//!
//! Q3_K (the same file's `ffn_down` experts and `attn_output`): ik's `block_q3_k_r4`
//! (`ggml-common.h:372`), `repack_q3_k` (`iqk_quantize.cpp:7646`) and `mul_mat_q3_k_r4_q8_k`
//! (`iqk_gemm_kquants.cpp:1314`; ARM `:3794`). The quants go in as 0..7 (the low 2 bits and the
//! high bit), the 4 they are offset by and the 32 each 6-bit scale is offset by taken off as ik
//! does: on AVX2 through the activation's sums per 16, summed as integers with the quants' term
//! (its VNNI branch's arithmetic), one float multiply-add a block at every width; on ARM from the
//! quants themselves (ik's kernel as it is).
//!
//! Q5_K (a Q5_K_M file's projections beside its Q6_K ones): ik's `block_q5_k_r4` (`ggml-common.h:412`),
//! `repack_q5_k` (`iqk_quantize.cpp:7515`) and `mul_mat_q5_k_r4_q8_k` (`iqk_gemm_kquants.cpp:1565`) — Q4_K's
//! interleaved block ([`BlockQ5KR4::lo`]) plus each quant's fifth bit ([`BlockQ5KR4::qh`]), ORed in as 16 before
//! the products. The Q4_K kernels serve both ([`LowFour`]); eight products of 0..31 by -128..127 stay inside
//! ±31,744, so one 16-bit sum still holds a 32-weight group's four `maddubs`.
//!
//! Q8_0 (every projection of a Q8_0 file — the small models a drafter or a processor runs whole): ik's
//! `block_q8_0_r8` (`iqk_gemm_legacy_quants.cpp`: AVX2 `mul_mat_q8_0_r8_q8_2` `:2000`, ARM
//! `mul_mat_q8_0_r8_q8_0` `:4981`) at four rows a block, [`BlockQ8_0R4`]: the rows' quants four
//! at a time, the block's first 16 weights in the low half of each 32-byte line and its last 16
//! in the high half — so AVX2 takes the activation's four bytes by an in-lane shuffle and ARM
//! the same bytes by `SDOT` lane. The activation stays our `BlockQ8_0` (ik's Q8_2 carries a bf16
//! scale); a block's integer sums are exact and its scales are applied by one multiply and one
//! fused multiply-add, so x86, ARM and the scalar reference give the same bits. ik converts a
//! Q8_0 weight to its interleaved layout for every product of 64 rows or more even without
//! `-rtr` (`iqk_mul_mat.cpp:694`): Qwen2.5-1.5B Q8_0 read a 512-token prompt at 139-143 tok/s
//! there against 95 here plain (2026-12-09, 4 threads).
//!
//! PTQ1_0 (the Ternary Bonsai models: every weight -1, 0 or 1, five of them a byte): two bits a
//! weight, four rows interleaved ([`BlockPtq1_0R4`]), on ARM alone. Base 3 costs
//! 60 instructions there for every 128 weights, two bits 19, and a Mac's memory feeds its few fast
//! cores sooner than they take base 3 apart; an x86 laptop waits for its memory and keeps the
//! smaller file ([`Kind::PAYS_HERE`]). The one kind that takes MORE memory than its file, a fifth
//! more ([`bytes_held`]). Prior art: PrismML's llama.cpp (PR 449, `ggml_gemv_pq2_0_4x8_q8_K` in
//! `ggml-cpu/arch/arm/repack.cpp`), two bits a weight in four rows, its fields masked in place
//! and the code's offset taken off by the activation's sum: 2.2x a row on an M5 Pro, 2.6-4.4x a
//! prompt. Table lookups (RegLUT, arXiv 2612.08817; T-MAC) pay from four rows on, and one row is
//! what a reply is written with.
//!
//! Who sees the layout: only this storage. It reports the file's dtype, sizes as the plain weight,
//! hands out PLAIN bytes through [`QuantizedType::bytes`] (every raw-byte reader — a join,
//! a re-upload, a row copy — goes through `QStorage::data`) and plain rows through
//! [`QuantizedType::rows_bytes`], and dequantizes through the plain layout. A weight is
//! repacked where it becomes a product's weight (`QMatMul::from_arc`) and only when this
//! process asked for it ([`set_cpu_repack`]) and solely owns it.
use super::grid_quants::{BlockPtq1_0, BlockQ8Ternary, QK_TERNARY};
use super::k_quants::{BlockQ2K, BlockQ3K, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0, GgmlType, QK_K};
use super::GgmlDType;
use super::{QuantizedBlocks, QuantizedType};
use crate::{CpuStorage, Result};
use half::f16;
use rayon::prelude::*;
use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};

static REPACK: AtomicBool = AtomicBool::new(false);

/// Every repacked kind, once: the one list [`KINDS`], [`for_products`], [`joined`], the
/// switches and the counts are read from. A kind left out of it keeps the file's layout
/// without a word, so a new `Kind` is added HERE (FUTURE_WORK #559 residual 4).
macro_rules! every_kind {
    ($m:ident) => {
        $m!(KindQ4K, KindQ6K, KindQ2K, KindQ3K, KindQ5K, KindQ80, KindPtq)
    };
}

macro_rules! dtypes_of {
    ($($k:ty),*) => {
        [$(<$k as Kind>::DTYPE),*]
    };
}

/// The file types this module repacks, in `every_kind!`'s order.
pub const KINDS: &[GgmlDType] = &every_kind!(dtypes_of);

/// Something done for one [`Kind`], chosen by its file type ([`for_kind`]).
trait ForKind {
    type Out;
    fn run<K: Kind>(self) -> Self::Out;
}

/// `f` run for the kind that repacks `dtype` — `None` for a type none does.
fn for_kind<F: ForKind>(dtype: GgmlDType, f: F) -> Option<F::Out> {
    macro_rules! arms {
        ($($k:ty),*) => {
            $(if dtype == <$k as Kind>::DTYPE {
                return Some(f.run::<$k>());
            })*
        };
    }
    every_kind!(arms);
    None
}

/// What `bytes` of a file's weight of this type take in the memory of a process that repacks it:
/// as many, but for a kind whose block is not its four plain ones' size.
pub fn bytes_held(dtype: GgmlDType, bytes: u64) -> u64 {
    struct Held(u64);
    impl ForKind for Held {
        type Out = u64;
        fn run<K: Kind>(self) -> u64 {
            if !K::PAYS_HERE {
                return self.0;
            }
            let (plain, block) = (4 * std::mem::size_of::<K::Plain>(), std::mem::size_of::<K::Block>());
            self.0.saturating_mul(block as u64).div_ceil(plain as u64).max(self.0)
        }
    }
    for_kind(dtype, Held(bytes)).unwrap_or(bytes)
}

/// A kind's name as `SWARMLLM_CPU_REPACK` spells it: `q4k`, `q6k`, `q2k`, `q3k`, `q5k`, `q80`, `ptq`.
pub fn kind_token(dtype: GgmlDType) -> Option<&'static str> {
    struct Token;
    impl ForKind for Token {
        type Out = &'static str;
        fn run<K: Kind>(self) -> &'static str {
            K::TOKEN
        }
    }
    for_kind(dtype, Token)
}

/// Leave this kind in the file's layout while the others are repacked (its kernel's A/B), or
/// repack it again. Every kind is on by default.
pub fn set_repacked(dtype: GgmlDType, on: bool) {
    struct Set(bool);
    impl ForKind for Set {
        type Out = ();
        fn run<K: Kind>(self) {
            K::switch().store(self.0, Ordering::Relaxed)
        }
    }
    for_kind(dtype, Set(on));
}

/// How many weights of this type this process has repacked.
pub fn repacked_of(dtype: GgmlDType) -> usize {
    struct Count;
    impl ForKind for Count {
        type Out = usize;
        fn run<K: Kind>(self) -> usize {
            K::counter().load(Ordering::Relaxed)
        }
    }
    for_kind(dtype, Count).unwrap_or(0)
}

/// How many weights this process has repacked — the evidence a run's switch fired.
pub fn repacked_weights() -> usize {
    KINDS.iter().map(|&d| repacked_of(d)).sum()
}

/// [`repacked_weights`] and each kind's share, for a run's log: `216 (Q4K 168, Q6K 48, …)`.
pub fn repacked_summary() -> String {
    let each: Vec<String> = KINDS.iter().map(|&d| format!("{d:?} {}", repacked_of(d))).collect();
    format!("{} ({})", repacked_weights(), each.join(", "))
}

/// The kernel for this machine: AVX2 or NEON where the build has one ([`KERNEL`]), else the
/// scalar reference — one ladder for every kind.
macro_rules! simd_or_scalar {
    ($avx2:expr, $neon:expr, $scalar:expr) => {{
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
        // SAFETY: the build targets these features (the `cfg` above).
        unsafe {
            $avx2
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
        // SAFETY: as above.
        unsafe {
            $neon
        }
        #[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"), all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))))]
        $scalar;
    }};
}

// After the macro above, which it uses.
mod head;
pub use head::{readings, HeadInTwo};

/// Whether this build has a repacked kernel for this machine — the same compile-time gate the
/// plain Q4_K kernels use (`k_quants`' `#[cfg(target_feature = "avx2")]`).
pub const KERNEL: bool = cfg!(any(
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"),
    all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")
));

/// Repack processor Q4_K, Q5_K, Q6_K, Q2_K, Q3_K and Q8_0 weights from now on (where a kernel exists). A process that copies
/// processor weights to a card for its prompts must leave this off: each copy would pay an
/// un-interleave ([`QuantizedType::bytes`]).
pub fn set_cpu_repack(on: bool) {
    REPACK.store(on, Ordering::Relaxed);
}

/// Is this process repacking processor weights?
pub fn cpu_repack() -> bool {
    KERNEL && REPACK.load(Ordering::Relaxed)
}

thread_local! {
    static WEIGHT_PREFETCH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// This thread's products, every repacked kind at every width, ask for their weights `bytes`
/// ahead with a software prefetch from now on; 0, every thread's start, leaves the stream to the
/// hardware prefetcher. Per THREAD, so a pool's `start_handler` decides it for every product
/// the pool runs: on a Ryzen 7 5800H it pays at 2-4 decode threads and costs at all 8 cores
/// (#559), so the node sets it on decode pools of at most half the physical cores. Read by the
/// AVX2 kernels; elsewhere kept and read by nothing. Prior art: llama.cpp prefetches two blocks
/// ahead in `ggml_vec_dot_q4_0_q8_0` (SSSE3); its k-quant kernels and ik_llama.cpp's have none.
pub fn set_weight_prefetch(bytes: usize) {
    WEIGHT_PREFETCH.with(|c| c.set(bytes))
}

/// This thread's [`set_weight_prefetch`].
pub fn weight_prefetch() -> usize {
    WEIGHT_PREFETCH.with(|c| c.get())
}

/// No prefetch on this thread while it lives; the thread's distance comes back when it drops.
/// A product of more activation rows than one kernel pass takes reads each weight group again
/// for every further pass, from cache, so the weight is not streamed once and a prefetch only
/// queues beside the loads: a 64-token prompt read 1-1.3% slower on a prefetching pool where a
/// check of 2-8 rows read 2-9% faster (#559, `rowsab.sh`). Prior art: BLIS and OpenBLAS GEMM
/// prefetch the panel they will reuse, not the matrix-vector stream; llama.cpp's one prefetch is
/// in a one-row dot. Held only inside one task's product, which starts no other work.
struct PrefetchPaused(usize);

impl PrefetchPaused {
    fn pause() -> Self {
        let was = weight_prefetch();
        set_weight_prefetch(0);
        Self(was)
    }
}

impl Drop for PrefetchPaused {
    fn drop(&mut self) {
        set_weight_prefetch(self.0)
    }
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
pub fn repack_rows<K: Kind>(rows: usize, kb: usize, x: &[K::Plain]) -> Vec<K::Block> {
    assert!(rows.is_multiple_of(4) && x.len() == rows * kb, "repack_rows: {rows} rows of {kb} blocks, {} blocks", x.len());
    let n = rows / 4 * kb;
    let mut out = Vec::with_capacity(n);
    pack_groups::<K>(kb, x, &mut out.spare_capacity_mut()[..n]);
    // SAFETY: `pack_groups` wrote every one of them.
    unsafe { out.set_len(n) };
    out
}

/// The groups of four rows in `x`, each block of `out` written: in parallel, so that a fresh
/// `out` has its pages made by the writers that fill them, never whole on one thread.
fn pack_groups<K: Kind>(kb: usize, x: &[K::Plain], out: &mut [MaybeUninit<K::Block>]) {
    assert_eq!(x.len(), 4 * out.len(), "pack_groups: four plain blocks for each of ours");
    out.par_chunks_mut(kb).enumerate().with_min_len(16).for_each(|(g, dst)| {
        let row = |k: usize| &x[(4 * g + k) * kb..(4 * g + k + 1) * kb];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        for (ibl, y) in dst.iter_mut().enumerate() {
            y.write(K::pack([&r0[ibl], &r1[ibl], &r2[ibl], &r3[ibl]]));
        }
    });
}

/// Bytes of a weight read at a time ([`read_for_products`]): few enough to stay in the last
/// cache level until they are packed.
const READ_BYTES: usize = 4 << 20;

thread_local! {
    /// The two chunks a load reads into in turn, kept by its thread: fresh memory costs a page
    /// fault wherever it is first written (`ggml_file::qtensor_read`).
    static CHUNKS: std::cell::RefCell<[Vec<u64>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

/// A processor weight of `dims`, read off `reader` straight into the layout its products read —
/// the storage [`for_products`] makes of the whole plain weight, which is never held. `None`
/// where this process keeps the file's layout for it (nothing is read then).
///
/// A chunk is read while the last one is packed on the pool. Read whole, packed, and joined to
/// the weight beside it, each into fresh memory, an 8B spent 5 s of a 6.3 s load after its
/// files were read (2026-12-28).
///
/// Prior art: llama.cpp packs in its repack buffer's `set_tensor`, from the mapped file, and
/// holds no plain copy (`ggml-cpu/repack.cpp`); its loader reads and copies in turn.
pub(super) fn read_for_products<R: std::io::Read>(
    dtype: GgmlDType,
    reader: &mut R,
    dims: &[usize],
) -> Option<Result<super::QStorage>> {
    let &[rows, k] = dims else { return None };
    // Four rows wider than a chunk (a model's are far narrower) are a damaged file's word, and
    // the chunks are not refusable: read whole, as before.
    let four_rows = k.div_ceil(dtype.block_size()).checked_mul(4 * dtype.type_size());
    if !repacks_shape(dtype, dims) || four_rows.is_none_or(|bytes| bytes > READ_BYTES) {
        return None;
    }
    struct Read<'a, R> {
        reader: &'a mut R,
        rows: usize,
        kb: usize,
    }
    impl<R: std::io::Read> ForKind for Read<'_, R> {
        type Out = Result<Box<dyn QuantizedType>>;
        fn run<K: Kind>(self) -> Self::Out {
            let Read { reader, rows, kb } = self;
            let blocks = read_packed::<K, R>(reader, rows / 4, kb, READ_BYTES)?;
            K::counter().fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Repacked::<K> { beside: Beside::default(), blocks, rows, kb }))
        }
    }
    let kb = k / dtype.block_size();
    for_kind(dtype, Read { reader, rows, kb }).map(|r| r.map(super::QStorage::Cpu))
}

/// Is a processor output head of `dtype` and `dims` kept as [`HeadInTwo`] here ([`read_head`])? Not where
/// this process keeps the file's layout, for another type, or for a head of fewer words than are worth it.
pub(super) fn reads_a_head_in_two(dtype: GgmlDType, dims: &[usize]) -> bool {
    let &[rows, k] = dims else { return false };
    let four_rows = k.div_ceil(QK_K).checked_mul(4 * std::mem::size_of::<BlockQ6K>());
    dtype == GgmlDType::Q6K && repacks_shape(dtype, dims) && rows >= 4096 && four_rows.is_some_and(|bytes| bytes <= READ_BYTES)
}

/// Does this process keep a Q6_K output head as [`HeadInTwo`]?
pub fn keeps_a_head_in_two() -> bool {
    reads_a_head_in_two(GgmlDType::Q6K, &[4096, QK_K])
}

/// The head of `dims` read off `reader`, where [`reads_a_head_in_two`].
pub(super) fn read_head<R: std::io::Read>(reader: &mut R, dims: &[usize]) -> Result<super::QStorage> {
    let &[rows, k] = dims else { crate::bail!("an output head of {dims:?}") };
    let head = HeadInTwo::read(reader, rows, k / QK_K)?;
    KindQ6K::counter().fetch_add(1, Ordering::Relaxed);
    Ok(super::QStorage::Cpu(Box::new(head)))
}

/// Groups of four rows in a read of `read_bytes` ([`read_in_parts`]).
fn groups_a_read<K: Kind>(groups: usize, kb: usize, read_bytes: usize) -> usize {
    (read_bytes / (4 * kb * std::mem::size_of::<K::Plain>())).clamp(1, groups)
}

/// [`read_for_products`]' blocks, `read_bytes` read at a time.
fn read_packed<K: Kind, R: std::io::Read>(
    reader: &mut R,
    groups: usize,
    kb: usize,
    read_bytes: usize,
) -> Result<Vec<K::Block>> {
    let group_bytes = 4 * kb * std::mem::size_of::<K::Plain>();
    let mut out = Vec::new();
    // The count is a file's word (its tensor's shape): refused, never an abort.
    let n = groups.checked_mul(kb).filter(|&n| out.try_reserve_exact(n).is_ok());
    let Some(n) = n else {
        crate::bail!("a weight of {groups} x {group_bytes} bytes is more than this computer can hold")
    };
    let parts = out.spare_capacity_mut()[..n].chunks_mut(groups_a_read::<K>(groups, kb, read_bytes) * kb);
    read_in_parts::<K, R, _>(reader, groups, kb, read_bytes, parts, |plain, part| pack_groups::<K>(kb, plain, part))?;
    // SAFETY: every part of the first `n` was packed above, or an error returned.
    unsafe { out.set_len(n) };
    Ok(out)
}

/// `groups` groups of four plain rows read off `reader`, [`groups_a_read`] at a time, each handed to
/// `pack` with its place among `parts` while the next is read.
fn read_in_parts<K: Kind, R: std::io::Read, P: Send>(
    reader: &mut R,
    groups: usize,
    kb: usize,
    read_bytes: usize,
    parts: impl Iterator<Item = P>,
    pack: impl Fn(&[K::Plain], P) + Sync,
) -> Result<()> {
    let group_bytes = 4 * kb * std::mem::size_of::<K::Plain>();
    let a_read = groups_a_read::<K>(groups, kb, read_bytes);
    // Taken, not borrowed: a thread of the pool may take up another load while it waits.
    let mut chunks = CHUNKS.take();
    let read = (|| -> Result<()> {
        let [now, next] = &mut chunks;
        let words = (a_read * group_bytes).div_ceil(8);
        for chunk in [&mut *now, &mut *next] {
            if chunk.len() < words {
                chunk.resize(words, 0);
            }
        }
        let (mut this, mut left) = (a_read, groups - a_read);
        reader.read_exact(&mut bytes_of(now)[..a_read * group_bytes])?;
        for part in parts {
            let plain = &bytes_of(now)[..this * group_bytes];
            this = left.min(a_read);
            left -= this;
            let ahead = &mut bytes_of(next)[..this * group_bytes];
            let pack = &pack;
            rayon::in_place_scope(|s| {
                s.spawn(move |_| pack(super::as_t_slice(plain), part));
                reader.read_exact(ahead)
            })?;
            std::mem::swap(now, next);
        }
        Ok(())
    })();
    CHUNKS.set(chunks);
    read
}

/// A chunk's words as bytes: aligned for every plain block type (f32 at most).
fn bytes_of(words: &mut [u64]) -> &mut [u8] {
    // SAFETY: any bytes are a `u64`'s, and the length is the slice's own.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, std::mem::size_of_val(words)) }
}

/// Four Q6_K rows' blocks of 256, interleaved (ik_llama.cpp `block_q6_k_r4`): `d` the rows'
/// scales; `scales[8 * ib + r]` and `scales[8 * ib + 4 + r]` row `r`'s two 8-bit scales for
/// its 32-weight group `ib`; the low 4 bits of the group's quants in `ql[64 * ib..][..64]` and
/// the top 2 bits in `qh[32 * ib..][..32]`, four bytes of each row in turn (as `BlockQ4KR4`).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ6KR4 {
    d: [f16; 4],
    scales: [i8; 64],
    qh: [u8; 256],
    ql: [u8; 512],
}
const _: () = assert!(std::mem::size_of::<BlockQ6KR4>() == 4 * std::mem::size_of::<BlockQ6K>());

/// A Q6_K block's 256 quants, 0..63, in weight order (ik_llama.cpp `convert_q6_k`; ggml's
/// `dequantize_row_q6_K` subtracts 32 from each).
fn values_q6k(b: &BlockQ6K) -> [u8; QK_K] {
    let mut l = [0u8; QK_K];
    for h in 0..2 {
        let (ql, qh) = (&b.ql[64 * h..], &b.qh[32 * h..]);
        for i in 0..32 {
            l[128 * h + i] = (ql[i] & 0xf) | ((qh[i] & 3) << 4);
            l[128 * h + i + 32] = (ql[i + 32] & 0xf) | (((qh[i] >> 2) & 3) << 4);
            l[128 * h + i + 64] = (ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
            l[128 * h + i + 96] = (ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4);
        }
    }
    l
}

/// The inverse of [`values_q6k`]: every bit of `ql` and `qh` is one quant's, so a block
/// round-trips exactly.
fn block_q6k(l: &[u8; QK_K], scales: [i8; QK_K / 16], d: f16) -> BlockQ6K {
    let (mut ql, mut qh) = ([0u8; QK_K / 2], [0u8; QK_K / 4]);
    for h in 0..2 {
        for i in 0..32 {
            let v = [l[128 * h + i], l[128 * h + i + 32], l[128 * h + i + 64], l[128 * h + i + 96]];
            ql[64 * h + i] = (v[0] & 0xf) | ((v[2] & 0xf) << 4);
            ql[64 * h + i + 32] = (v[1] & 0xf) | ((v[3] & 0xf) << 4);
            qh[32 * h + i] = (v[0] >> 4) | ((v[1] >> 4) << 2) | ((v[2] >> 4) << 4) | ((v[3] >> 4) << 6);
        }
    }
    BlockQ6K { ql, qh, scales, d }
}

/// Four rows' Q6_K block interleaved (ik_llama.cpp `repack_q6_k`).
fn pack_q6k(x: [&BlockQ6K; 4]) -> BlockQ6KR4 {
    let mut y = BlockQ6KR4 { d: [f16::ZERO; 4], scales: [0; 64], qh: [0; 256], ql: [0; 512] };
    for (k, b) in x.iter().enumerate() {
        y.d[k] = b.d;
        let l = values_q6k(b);
        for ib in 0..8 {
            y.scales[8 * ib + k] = b.scales[2 * ib];
            y.scales[8 * ib + k + 4] = b.scales[2 * ib + 1];
            for i in 0..4 {
                let v = |j: usize| l[32 * ib + i + j];
                y.ql[64 * ib + 4 * k + i] = (v(0) & 0xf) | ((v(8) & 0xf) << 4);
                y.ql[64 * ib + 4 * k + i + 16] = (v(16) & 0xf) | ((v(24) & 0xf) << 4);
                y.ql[64 * ib + 4 * k + i + 32] = (v(4) & 0xf) | ((v(12) & 0xf) << 4);
                y.ql[64 * ib + 4 * k + i + 48] = (v(20) & 0xf) | ((v(28) & 0xf) << 4);
                y.qh[32 * ib + 4 * k + i] = (v(0) >> 4) | ((v(8) >> 4) << 2) | ((v(4) >> 4) << 4) | ((v(12) >> 4) << 6);
                y.qh[32 * ib + 4 * k + i + 16] =
                    (v(16) >> 4) | ((v(24) >> 4) << 2) | ((v(20) >> 4) << 4) | ((v(28) >> 4) << 6);
            }
        }
    }
    y
}

/// Row `k` (0..4) of an interleaved Q6_K block, as the plain block it was — exactly.
fn unpack_q6k(y: &BlockQ6KR4, k: usize) -> BlockQ6K {
    let mut l = [0u8; QK_K];
    let mut scales = [0i8; QK_K / 16];
    for ib in 0..8 {
        scales[2 * ib] = y.scales[8 * ib + k];
        scales[2 * ib + 1] = y.scales[8 * ib + k + 4];
        for i in 0..4 {
            let at = 64 * ib + 4 * k + i;
            let (b0, b16, b32, b48) = (y.ql[at], y.ql[at + 16], y.ql[at + 32], y.ql[at + 48]);
            let (h0, h1) = (y.qh[32 * ib + 4 * k + i], y.qh[32 * ib + 4 * k + i + 16]);
            let w = 32 * ib + i;
            l[w] = (b0 & 0xf) | ((h0 & 3) << 4);
            l[w + 8] = (b0 >> 4) | (((h0 >> 2) & 3) << 4);
            l[w + 4] = (b32 & 0xf) | (((h0 >> 4) & 3) << 4);
            l[w + 12] = (b32 >> 4) | ((h0 >> 6) << 4);
            l[w + 16] = (b16 & 0xf) | ((h1 & 3) << 4);
            l[w + 24] = (b16 >> 4) | (((h1 >> 2) & 3) << 4);
            l[w + 20] = (b48 & 0xf) | (((h1 >> 4) & 3) << 4);
            l[w + 28] = (b48 >> 4) | ((h1 >> 6) << 4);
        }
    }
    block_q6k(&l, scales, y.d[k])
}

/// Four Q2_K rows' blocks of 256, interleaved (ik_llama.cpp `block_q2_k_r4`): `d[0..4]` the
/// rows' scales, `d[4..8]` their mins' scales; `scales[4 * sb + r]` row `r`'s byte for its
/// 16-weight sub-block `sb` as the file has it (scale in the low nibble, min in the high); the
/// quants of 32-weight group `g` in `qs[32 * g..][..32]`, weights 0-15 in the first 16 bytes and
/// 16-31 in the next, four bytes of each row in turn: byte `4 * r + i` holds row `r`'s weights
/// `i`, `i + 4`, `i + 8`, `i + 12` (of that half) in bits 0-1, 2-3, 4-5, 6-7.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ2KR4 {
    d: [f16; 8],
    scales: [u8; 64],
    qs: [u8; 256],
}
const _: () = assert!(std::mem::size_of::<BlockQ2KR4>() == 4 * std::mem::size_of::<BlockQ2K>());

/// A Q2_K block's 256 quants, 0..3, in weight order (ik_llama.cpp `convert_q2_k`).
fn values_q2k(b: &BlockQ2K) -> [u8; QK_K] {
    let mut l = [0u8; QK_K];
    for h in 0..2 {
        for j in 0..32 {
            let q = b.qs[32 * h + j];
            for s in 0..4 {
                l[128 * h + 32 * s + j] = (q >> (2 * s)) & 3;
            }
        }
    }
    l
}

/// Four rows' Q2_K block interleaved (ik_llama.cpp `repack_q2_k`).
fn pack_q2k(x: [&BlockQ2K; 4]) -> BlockQ2KR4 {
    let mut y = BlockQ2KR4 { d: [f16::ZERO; 8], scales: [0; 64], qs: [0; 256] };
    for (k, b) in x.iter().enumerate() {
        y.d[k] = b.d;
        y.d[k + 4] = b.dmin;
        for sb in 0..QK_K / 16 {
            y.scales[4 * sb + k] = b.scales[sb];
        }
        let l = values_q2k(b);
        for g in 0..QK_K / 32 {
            for half in 0..2 {
                for i in 0..4 {
                    let w = 32 * g + 16 * half + i;
                    y.qs[32 * g + 16 * half + 4 * k + i] = l[w] | (l[w + 4] << 2) | (l[w + 8] << 4) | (l[w + 12] << 6);
                }
            }
        }
    }
    y
}

/// Row `k` (0..4) of an interleaved Q2_K block, as the plain block it was — exactly (every bit
/// of `qs` is one quant's).
fn unpack_q2k(y: &BlockQ2KR4, k: usize) -> BlockQ2K {
    let mut l = [0u8; QK_K];
    for g in 0..QK_K / 32 {
        for half in 0..2 {
            for i in 0..4 {
                let b = y.qs[32 * g + 16 * half + 4 * k + i];
                let w = 32 * g + 16 * half + i;
                for s in 0..4 {
                    l[w + 4 * s] = (b >> (2 * s)) & 3;
                }
            }
        }
    }
    let mut qs = [0u8; QK_K / 4];
    for h in 0..2 {
        for j in 0..32 {
            let v = |s: usize| l[128 * h + 32 * s + j];
            qs[32 * h + j] = v(0) | (v(1) << 2) | (v(2) << 4) | (v(3) << 6);
        }
    }
    let mut scales = [0u8; QK_K / 16];
    for (sb, s) in scales.iter_mut().enumerate() {
        *s = y.scales[4 * sb + k];
    }
    BlockQ2K { scales, qs, d: y.d[k], dmin: y.d[k + 4] }
}

/// Four Q3_K rows' blocks of 256, interleaved (ik_llama.cpp `block_q3_k_r4`): `d` the rows'
/// scales; the 6-bit scale of row `r`'s 16-weight sub-block `sb` at `is = 4 * sb + r`, its low 4
/// bits in nibble `is / 32` of `scales_l[is % 32]` and its top 2 in field `is / 16` of
/// `scales_h[is % 16]`; the low 2 bits of 32-weight group `g`'s quants in `qs[32 * g..][..32]` as
/// [`BlockQ2KR4`] holds them, and their high bits in `qh[16 * g + 4 * r + i]`: bits 0-3 row `r`'s
/// weights `i`, `i + 4`, `i + 8`, `i + 12` of the group, bits 4-7 the same of its last 16.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ3KR4 {
    d: [f16; 4],
    scales_h: [u8; 16],
    scales_l: [u8; 32],
    qh: [u8; 128],
    qs: [u8; 256],
}
const _: () = assert!(std::mem::size_of::<BlockQ3KR4>() == 4 * std::mem::size_of::<BlockQ3K>());

/// A Q3_K block's sixteen 6-bit scales, 0..63 (ggml `dequantize_row_q3_K`'s `kmask` unpacking;
/// the scale applied is this minus 32).
fn scales_q3k(s: &[u8; 12]) -> [u8; QK_K / 16] {
    std::array::from_fn(|j| {
        let low = if j < 8 { s[j] & 0xf } else { s[j - 8] >> 4 };
        low | (((s[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)
    })
}

/// The inverse of [`scales_q3k`] (ggml `quantize_row_q3_K_ref`'s packing): every bit of the 12
/// bytes is one scale's.
fn pack_scales_q3k(l: &[u8; QK_K / 16]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for (j, &v) in l.iter().enumerate() {
        if j < 8 {
            s[j] |= v & 0xf;
        } else {
            s[j - 8] |= (v & 0xf) << 4;
        }
        s[8 + j % 4] |= (v >> 4) << (2 * (j / 4));
    }
    s
}

/// A Q3_K block's 256 quants, 0..7, in weight order (ik_llama.cpp `convert_q3_k`; ggml's
/// `dequantize_row_q3_K` subtracts 4 from each).
fn values_q3k(b: &BlockQ3K) -> [u8; QK_K] {
    let mut l = [0u8; QK_K];
    for h in 0..2 {
        for j in 0..4 {
            for i in 0..32 {
                let low = (b.qs[32 * h + i] >> (2 * j)) & 3;
                let high = (b.hmask[i] >> (4 * h + j)) & 1;
                l[128 * h + 32 * j + i] = low | (high << 2);
            }
        }
    }
    l
}

/// The inverse of [`values_q3k`]: every bit of `qs` and `hmask` is one quant's.
fn block_q3k(l: &[u8; QK_K], ld: &[u8; QK_K / 16], d: f16) -> BlockQ3K {
    let (mut qs, mut hmask) = ([0u8; QK_K / 4], [0u8; QK_K / 8]);
    for h in 0..2 {
        for j in 0..4 {
            for i in 0..32 {
                let v = l[128 * h + 32 * j + i];
                qs[32 * h + i] |= (v & 3) << (2 * j);
                hmask[i] |= (v >> 2) << (4 * h + j);
            }
        }
    }
    BlockQ3K { hmask, qs, scales: pack_scales_q3k(ld), d }
}

/// Four rows' Q3_K block interleaved (ik_llama.cpp `repack_q3_k`).
fn pack_q3k(x: [&BlockQ3K; 4]) -> BlockQ3KR4 {
    let mut y = BlockQ3KR4 { d: [f16::ZERO; 4], scales_h: [0; 16], scales_l: [0; 32], qh: [0; 128], qs: [0; 256] };
    for (k, b) in x.iter().enumerate() {
        y.d[k] = b.d;
        let ld = scales_q3k(&b.scales);
        let l = values_q3k(b);
        for g in 0..QK_K / 32 {
            for half in 0..2 {
                let (s, is) = (ld[2 * g + half], 8 * g + 4 * half + k);
                y.scales_l[is % 32] |= (s & 0xf) << (4 * (is / 32));
                y.scales_h[is % 16] |= (s >> 4) << (2 * (is / 16));
            }
            for i in 0..4 {
                let v = |j: usize| l[32 * g + i + j];
                y.qs[32 * g + 4 * k + i] = (v(0) & 3) | ((v(4) & 3) << 2) | ((v(8) & 3) << 4) | ((v(12) & 3) << 6);
                y.qs[32 * g + 4 * k + i + 16] = (v(16) & 3) | ((v(20) & 3) << 2) | ((v(24) & 3) << 4) | ((v(28) & 3) << 6);
                y.qh[16 * g + 4 * k + i] = (0..8).fold(0u8, |a, s| a | ((v(4 * s) >> 2) << s));
            }
        }
    }
    y
}

/// Row `k` (0..4) of an interleaved Q3_K block, as the plain block it was — exactly.
fn unpack_q3k(y: &BlockQ3KR4, k: usize) -> BlockQ3K {
    let mut l = [0u8; QK_K];
    let mut ld = [0u8; QK_K / 16];
    for g in 0..QK_K / 32 {
        for half in 0..2 {
            let is = 8 * g + 4 * half + k;
            ld[2 * g + half] =
                ((y.scales_l[is % 32] >> (4 * (is / 32))) & 0xf) | (((y.scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4);
        }
        for i in 0..4 {
            let (a, b, h) = (y.qs[32 * g + 4 * k + i], y.qs[32 * g + 4 * k + i + 16], y.qh[16 * g + 4 * k + i]);
            for s in 0..4 {
                l[32 * g + i + 4 * s] = ((a >> (2 * s)) & 3) | (((h >> s) & 1) << 2);
                l[32 * g + 16 + i + 4 * s] = ((b >> (2 * s)) & 3) | (((h >> (4 + s)) & 1) << 2);
            }
        }
    }
    block_q3k(&l, &ld, y.d[k])
}

/// A Q4_K-shaped interleaved block: Q4_K's own, or Q5_K's low four bits with a fifth beside
/// them. One kernel per architecture reads both.
trait LowFour: Copy + Send + Sync {
    /// Whether the quants carry a fifth bit ([`LowFour::high`]).
    const HIGH: bool;
    /// The block's scales, mins and low four bits.
    fn low(&self) -> &BlockQ4KR4;
    /// The quants' fifth bits, laid out as [`BlockQ5KR4::qh`] (all zero for Q4_K).
    fn high(&self) -> &[u8; 128];
}

static NO_HIGH_BITS: [u8; 128] = [0; 128];

impl LowFour for BlockQ4KR4 {
    const HIGH: bool = false;
    #[inline(always)]
    fn low(&self) -> &BlockQ4KR4 {
        self
    }
    #[inline(always)]
    fn high(&self) -> &[u8; 128] {
        &NO_HIGH_BITS
    }
}

/// Four Q5_K rows' blocks of 256, interleaved (ik_llama.cpp `block_q5_k_r4`): `lo` is Q4_K's
/// interleaved block of their scales, mins and low four bits; `qh[16 * ib + 4 * r + i]` holds
/// the fifth bit of row `r`'s quants `i`, `i + 8`, `i + 4`, `i + 12`, `i + 16`, `i + 24`,
/// `i + 20`, `i + 28` of its 32-weight group `ib`, bits 0 to 7 ([`HIGH_BIT`]).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ5KR4 {
    lo: BlockQ4KR4,
    qh: [u8; 128],
}
const _: () = assert!(std::mem::size_of::<BlockQ5KR4>() == 4 * std::mem::size_of::<BlockQ5K>());

impl LowFour for BlockQ5KR4 {
    const HIGH: bool = true;
    #[inline(always)]
    fn low(&self) -> &BlockQ4KR4 {
        &self.lo
    }
    #[inline(always)]
    fn high(&self) -> &[u8; 128] {
        &self.qh
    }
}

/// The bit of a [`BlockQ5KR4::qh`] byte holding quant `i + 4 * o` of a group (`o` 0..8).
const HIGH_BIT: [u8; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

/// Row `k`'s quant `n` (0..256): its fifth bit in an interleaved block's `qh`.
#[inline(always)]
fn high_bit(qh: &[u8; 128], k: usize, n: usize) -> u8 {
    (qh[16 * (n / 32) + 4 * k + n % 4] >> HIGH_BIT[n % 32 / 4]) & 1
}

/// A Q5_K block's fifth bits, one per quant (ggml `dequantize_row_q5_K`: quant `64 j + l`'s is
/// bit `2 j` of `qh[l]`, quant `64 j + 32 + l`'s bit `2 j + 1`).
fn high_bits_q5k(b: &BlockQ5K) -> [u8; QK_K] {
    std::array::from_fn(|n| {
        let (j, l) = (n / 64, n % 64);
        if l < 32 {
            (b.qh[l] >> (2 * j)) & 1
        } else {
            (b.qh[l - 32] >> (2 * j + 1)) & 1
        }
    })
}

/// A Q5_K block's scales, mins and low four bits, as the Q4_K block they are laid out as.
fn low_four(b: &BlockQ5K) -> BlockQ4K {
    BlockQ4K { d: b.d, dmin: b.dmin, scales: b.scales, qs: b.qs }
}

fn pack_q5k(x: [&BlockQ5K; 4]) -> BlockQ5KR4 {
    let l = x.map(low_four);
    let mut y = BlockQ5KR4 { lo: pack([&l[0], &l[1], &l[2], &l[3]]), qh: [0; 128] };
    for (k, b) in x.iter().enumerate() {
        for (n, h) in high_bits_q5k(b).into_iter().enumerate() {
            y.qh[16 * (n / 32) + 4 * k + n % 4] |= h << HIGH_BIT[n % 32 / 4];
        }
    }
    y
}

fn unpack_q5k(y: &BlockQ5KR4, k: usize) -> BlockQ5K {
    let p = unpack(&y.lo, k);
    let mut qh = [0u8; QK_K / 8];
    for n in 0..QK_K {
        let (j, l) = (n / 64, n % 64);
        let h = high_bit(&y.qh, k, n);
        if l < 32 {
            qh[l] |= h << (2 * j);
        } else {
            qh[l - 32] |= h << (2 * j + 1);
        }
    }
    BlockQ5K { d: p.d, dmin: p.dmin, scales: p.scales, qh, qs: p.qs }
}

/// Four Q8_0 rows' blocks of 32, interleaved four weights at a time (ik_llama.cpp's
/// `block_q8_0_r8` at four rows): `d` the rows' scales; for `j` in 0..4,
/// `qs[32 * j + 4 * r..][..4]` row `r`'s weights `4 * j..4 * j + 4` and
/// `qs[32 * j + 16 + 4 * r..][..4]` its weights `16 + 4 * j..20 + 4 * j` ([`q80_at`]).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ8_0R4 {
    d: [f16; 4],
    qs: [i8; 128],
}
const _: () = assert!(std::mem::size_of::<BlockQ8_0R4>() == 4 * std::mem::size_of::<BlockQ8_0>());

/// Where row `r`'s weight `i` (0..32) sits in a [`BlockQ8_0R4`]'s `qs`.
#[inline(always)]
fn q80_at(r: usize, i: usize) -> usize {
    32 * (i % 16 / 4) + 16 * (i / 16) + 4 * r + i % 4
}

fn pack_q80(x: [&BlockQ8_0; 4]) -> BlockQ8_0R4 {
    let mut y = BlockQ8_0R4 { d: [f16::ZERO; 4], qs: [0; 128] };
    for (r, b) in x.iter().enumerate() {
        y.d[r] = b.d;
        for (i, &q) in b.qs.iter().enumerate() {
            y.qs[q80_at(r, i)] = q;
        }
    }
    y
}

fn unpack_q80(y: &BlockQ8_0R4, k: usize) -> BlockQ8_0 {
    BlockQ8_0 { d: y.d[k], qs: std::array::from_fn(|i| y.qs[q80_at(k, i)]) }
}

/// Four PTQ1_0 rows' blocks of 128 at two bits a weight: `d` the rows' scales, and in byte
/// `16 * c + 4 * r + i` of `qs` row `r`'s weights `16 * c + 4 * f + i`, each plus one, `f` in
/// bits `2 * f` and up: what 16 activations meet lies in one register, four of them a field.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockPtq1_0R4 {
    d: [f16; 4],
    qs: [u8; 128],
}
const _: () = assert!(std::mem::size_of::<BlockPtq1_0R4>() == 136 && std::mem::size_of::<BlockPtq1_0>() == 28);

fn pack_ptq(x: [&BlockPtq1_0; 4]) -> BlockPtq1_0R4 {
    let mut y = BlockPtq1_0R4 { d: [f16::ZERO; 4], qs: [0; 128] };
    for (r, b) in x.iter().enumerate() {
        let digits;
        (y.d[r], digits) = b.digits();
        for (sixteen, qs) in digits.chunks_exact(16).zip(y.qs.chunks_exact_mut(16)) {
            for i in 0..4 {
                qs[4 * r + i] = sixteen[i] | (sixteen[4 + i] << 2) | (sixteen[8 + i] << 4) | (sixteen[12 + i] << 6);
            }
        }
    }
    y
}

/// Row `k`'s values plus one, in their order.
fn digits_ptq(y: &BlockPtq1_0R4, k: usize) -> [u8; QK_TERNARY] {
    std::array::from_fn(|at| (y.qs[at / 16 * 16 + 4 * k + at % 4] >> (at % 16 / 4 * 2)) & 3)
}

/// The plain rows back, exactly.
pub fn unrepack_rows<K: Kind>(kb: usize, y: &[K::Block]) -> Vec<K::Plain> {
    let groups = y.len() / kb;
    // SAFETY: a `Kind`'s plain blocks are valid as all-zero bytes.
    let mut out = unsafe { zeroed::<K::Plain>(groups * 4 * kb) };
    out.par_chunks_mut(4 * kb).enumerate().with_min_len(16).for_each(|(g, dst)| {
        for k in 0..4 {
            for ibl in 0..kb {
                dst[k * kb + ibl] = K::unpack(&y[g * kb + ibl], k);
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

/// What a repacked weight holds: its plain block, its four-row block and the kernel over it.
/// A new kind is repacked only once it is added to `every_kind!`.
///
/// SAFETY: both block types are plain numbers with no padding — all-zero bytes are a block,
/// and every byte of one is initialised (`zeroed`, `plain_bytes`).
pub unsafe trait Kind: Send + Sync + Sized + 'static {
    /// The file's block.
    type Plain: GgmlType;
    /// Four rows' blocks, interleaved.
    type Block: Copy + Send + Sync;
    /// The activation's block it is multiplied against: Q8_K for a k-quant, Q8_0 for Q8_0.
    type Act: GgmlType + 'static;
    /// The type it reports — the file's.
    const DTYPE: GgmlDType;
    /// Its name in `SWARMLLM_CPU_REPACK` ([`kind_token`]).
    const TOKEN: &'static str;
    /// Whether this kind is worth it in this build; where not, no weight is repacked.
    const PAYS_HERE: bool = true;
    /// Whether this process repacks it ([`set_repacked`]): on by default.
    fn switch() -> &'static AtomicBool;
    /// How many weights of it this process has repacked ([`repacked_of`]).
    fn counter() -> &'static std::sync::atomic::AtomicUsize;
    /// What its kernel reads of the activation besides the blocks: [`block_sums`] for Q4_K
    /// and Q5_K, nothing for the rest.
    fn sums(ys: &[Self::Act]) -> Vec<[f32; 8]>;
    /// Four rows' block interleaved.
    fn pack(x: [&Self::Plain; 4]) -> Self::Block;
    /// Row `k` (0..4) of an interleaved block, exactly as it was.
    fn unpack(y: &Self::Block, k: usize) -> Self::Plain;
    /// Four weight rows against `NY` activation rows, the same operations for every output
    /// at every `NY` (the module doc).
    fn dot<const NY: usize>(x: &[Self::Block], ys: [&[Self::Act]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]);
    /// The same products without SIMD (tests).
    fn dot_scalar<const NY: usize>(x: &[Self::Block], ys: [&[Self::Act]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]);
    /// The activation in pairs of rows, where this processor multiplies two of them an
    /// instruction and `m` rows repay it ([`Paired`]).
    fn pair_up(_ys: &[Self::Act], _sums: &[[f32; 8]], _m: usize, _kb: usize, _row_block: usize) -> Option<Paired> {
        None
    }
    /// Four weight rows against rows `base..base + acc.len()` of `ys`, added to `acc` — the
    /// bits of a [`Kind::dot`] on each. Called only with what [`Kind::pair_up`] gave.
    fn dot_pairs(_x: &[Self::Block], _ys: &Paired, _base: usize, _acc: &mut [[f32; 4]]) {
        unreachable!("dot_pairs: {:?} pairs no rows", Self::DTYPE)
    }
    /// Whether `m` activation rows meet two groups a pass here ([`Kind::dot_pair`], `pairs`).
    fn two_groups_a_pass(_m: usize) -> bool {
        false
    }
    /// Activation rows a kernel pass, at most [`ROWS_A_PASS`].
    fn rows_a_pass() -> usize {
        ROWS_A_PASS
    }
    /// Two groups (eight weight rows) against `NY` activation rows — the bits of a [`Kind::dot`]
    /// on each; a kernel that overrides it shares each activation block's work between them.
    #[inline(always)]
    fn dot_pair<const NY: usize>(
        x: [&[Self::Block]; 2],
        ys: [&[Self::Act]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 2],
    ) {
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    /// Whether `m` activation rows meet FOUR groups a pass here ([`Kind::dot_four`]).
    fn four_groups_a_pass(_m: usize) -> bool {
        false
    }
    /// Four groups (sixteen weight rows) against `NY` activation rows — the bits of a [`Kind::dot`] on each.
    #[inline(always)]
    fn dot_four<const NY: usize>(
        x: [&[Self::Block]; 4],
        ys: [&[Self::Act]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 4],
    ) {
        for (x, out) in x.into_iter().zip(out) {
            Self::dot::<NY>(x, ys, sums, out);
        }
    }
    /// A repacked storage of this kind, where `r` is one.
    fn of(r: RepackedRef<'_>) -> Option<&Repacked<Self>>;
    /// This kind's storage as a [`RepackedRef`].
    fn to_ref(r: &Repacked<Self>) -> RepackedRef<'_>;
}

/// Q4_K repacked ([`BlockQ4KR4`]).
pub struct KindQ4K;
/// Q6_K repacked ([`BlockQ6KR4`]).
pub struct KindQ6K;
/// Q2_K repacked ([`BlockQ2KR4`]).
pub struct KindQ2K;
/// Q3_K repacked ([`BlockQ3KR4`]).
pub struct KindQ3K;
/// Q8_0 ([`BlockQ8_0R4`]).
pub struct KindQ80;
/// PTQ1_0 ([`BlockPtq1_0R4`]).
pub struct KindPtq;
/// Q5_K ([`BlockQ5KR4`]).
pub struct KindQ5K;

/// A kind's [`Kind::TOKEN`], its switch (on) and its counter — statics of its own.
macro_rules! kind_state {
    ($token:literal) => {
        const TOKEN: &'static str = $token;
        fn switch() -> &'static AtomicBool {
            static ON: AtomicBool = AtomicBool::new(true);
            &ON
        }
        fn counter() -> &'static std::sync::atomic::AtomicUsize {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            &N
        }
    };
}

// SAFETY: `BlockQ4K` and `BlockQ4KR4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ4K {
    type Plain = BlockQ4K;
    type Block = BlockQ4KR4;
    type Act = BlockQ8K;
    const DTYPE: GgmlDType = GgmlDType::Q4K;
    kind_state!("q4k");
    fn sums(ys: &[BlockQ8K]) -> Vec<[f32; 8]> {
        block_sums(ys)
    }
    fn pack(x: [&BlockQ4K; 4]) -> BlockQ4KR4 {
        pack(x)
    }
    fn unpack(y: &BlockQ4KR4, k: usize) -> BlockQ4K {
        unpack(y, k)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn pair_up(ys: &[BlockQ8K], sums: &[[f32; 8]], m: usize, kb: usize, row_block: usize) -> Option<Paired> {
        // Neoverse N2, one thread: Q4_K 1.22x at 8 rows, 1.57x at 512; Q5_K 1.12x, 1.73x.
        Paired::of(ys, sums, m, kb, row_block, 8)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn dot_pairs(x: &[Self::Block], ys: &Paired, base: usize, acc: &mut [[f32; 4]]) {
        // SAFETY: a `Paired` is made only where the processor has i8mm ([`Paired::of`]).
        unsafe { neon::dot_pairs_low_four(x, ys, base, acc) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn two_groups_a_pass(m: usize) -> bool {
        avx512::two_groups(m) || (m > ROWS_A_PASS && !avx512::here() && avx2::lanes_vnni())
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_pair<const NY: usize>(x: [&[BlockQ4KR4]; 2], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_low_four::<NY, BlockQ4KR4>(x, ys, sums, out) };
        }
        if avx2::lanes_vnni() {
            // SAFETY: the processor has AVX-VNNI; the rows are whole blocks.
            return unsafe { avx2::dot_pair_by_lanes::<NY, BlockQ4KR4>(x, ys, sums, out) };
        }
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn four_groups_a_pass(m: usize) -> bool {
        m > ROWS_A_PASS && avx512::here() && avx2::lanes()
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_four<const NY: usize>(x: [&[BlockQ4KR4]; 4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 4]) {
        // SAFETY: asked for only where [`Kind::four_groups_a_pass`] found the processor's features.
        unsafe { avx512::dot_four_by_lanes::<NY, BlockQ4KR4>(x, ys, sums, out) }
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ4KR4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot::<NY, BlockQ4KR4>(x, ys, sums, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ4KR4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar::<NY>(x, ys, sums, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ4K> {
        match r {
            RepackedRef::Q4K(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ4K) -> RepackedRef<'_> {
        RepackedRef::Q4K(r)
    }
}

// SAFETY: `BlockQ6K` and `BlockQ6KR4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ6K {
    type Plain = BlockQ6K;
    type Block = BlockQ6KR4;
    type Act = BlockQ8K;
    const DTYPE: GgmlDType = GgmlDType::Q6K;
    kind_state!("q6k");
    fn sums(_: &[BlockQ8K]) -> Vec<[f32; 8]> {
        Vec::new()
    }
    fn pack(x: [&BlockQ6K; 4]) -> BlockQ6KR4 {
        pack_q6k(x)
    }
    fn unpack(y: &BlockQ6KR4, k: usize) -> BlockQ6K {
        unpack_q6k(y, k)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn pair_up(ys: &[BlockQ8K], sums: &[[f32; 8]], m: usize, kb: usize, row_block: usize) -> Option<Paired> {
        // Neoverse N2, one thread: 0.95x at 8 rows, 1.25x at 16, 1.53x at 512.
        Paired::of(ys, sums, m, kb, row_block, 16)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn dot_pairs(x: &[Self::Block], ys: &Paired, base: usize, acc: &mut [[f32; 4]]) {
        // SAFETY: a `Paired` is made only where the processor has i8mm ([`Paired::of`]).
        unsafe { neon::dot_pairs_q6k(x, ys, base, acc) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn two_groups_a_pass(m: usize) -> bool {
        avx512::two_groups(m)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_pair<const NY: usize>(x: [&[BlockQ6KR4]; 2], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_q6k::<NY>(x, ys, out) };
        }
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_q6k::<NY>(x, ys, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_q6k::<NY>(x, ys, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ6K> {
        match r {
            RepackedRef::Q6K(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ6K) -> RepackedRef<'_> {
        RepackedRef::Q6K(r)
    }
}

// SAFETY: `BlockQ2K` and `BlockQ2KR4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ2K {
    type Plain = BlockQ2K;
    type Block = BlockQ2KR4;
    type Act = BlockQ8K;
    const DTYPE: GgmlDType = GgmlDType::Q2K;
    kind_state!("q2k");
    fn sums(_: &[BlockQ8K]) -> Vec<[f32; 8]> {
        Vec::new()
    }
    fn pack(x: [&BlockQ2K; 4]) -> BlockQ2KR4 {
        pack_q2k(x)
    }
    fn unpack(y: &BlockQ2KR4, k: usize) -> BlockQ2K {
        unpack_q2k(y, k)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn two_groups_a_pass(m: usize) -> bool {
        avx512::two_groups(m)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_pair<const NY: usize>(x: [&[BlockQ2KR4]; 2], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_low_two::<NY, BlockQ2KR4>(x, ys, out) };
        }
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_q2k::<NY>(x, ys, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_q2k::<NY>(x, ys, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ2K> {
        match r {
            RepackedRef::Q2K(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ2K) -> RepackedRef<'_> {
        RepackedRef::Q2K(r)
    }
}

// SAFETY: `BlockQ3K` and `BlockQ3KR4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ3K {
    type Plain = BlockQ3K;
    type Block = BlockQ3KR4;
    type Act = BlockQ8K;
    const DTYPE: GgmlDType = GgmlDType::Q3K;
    kind_state!("q3k");
    fn sums(_: &[BlockQ8K]) -> Vec<[f32; 8]> {
        Vec::new()
    }
    fn pack(x: [&BlockQ3K; 4]) -> BlockQ3KR4 {
        pack_q3k(x)
    }
    fn unpack(y: &BlockQ3KR4, k: usize) -> BlockQ3K {
        unpack_q3k(y, k)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn two_groups_a_pass(m: usize) -> bool {
        // Its third bit costs Zen 4 what the width brings: a prompt 0.91-0.96x.
        avx512::two_groups(m) && !avx512::halved()
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_pair<const NY: usize>(x: [&[BlockQ3KR4]; 2], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_low_two::<NY, BlockQ3KR4>(x, ys, out) };
        }
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_q3k::<NY>(x, ys, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_q3k::<NY>(x, ys, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ3K> {
        match r {
            RepackedRef::Q3K(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ3K) -> RepackedRef<'_> {
        RepackedRef::Q3K(r)
    }
}

// SAFETY: `BlockQ5K` and `BlockQ5KR4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ5K {
    type Plain = BlockQ5K;
    type Block = BlockQ5KR4;
    type Act = BlockQ8K;
    const DTYPE: GgmlDType = GgmlDType::Q5K;
    kind_state!("q5k");
    fn sums(ys: &[BlockQ8K]) -> Vec<[f32; 8]> {
        block_sums(ys)
    }
    fn pack(x: [&BlockQ5K; 4]) -> BlockQ5KR4 {
        pack_q5k(x)
    }
    fn unpack(y: &BlockQ5KR4, k: usize) -> BlockQ5K {
        unpack_q5k(y, k)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn pair_up(ys: &[BlockQ8K], sums: &[[f32; 8]], m: usize, kb: usize, row_block: usize) -> Option<Paired> {
        // Neoverse N2, one thread: Q4_K 1.22x at 8 rows, 1.57x at 512; Q5_K 1.12x, 1.73x.
        Paired::of(ys, sums, m, kb, row_block, 8)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    fn dot_pairs(x: &[Self::Block], ys: &Paired, base: usize, acc: &mut [[f32; 4]]) {
        // SAFETY: a `Paired` is made only where the processor has i8mm ([`Paired::of`]).
        unsafe { neon::dot_pairs_low_four(x, ys, base, acc) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn two_groups_a_pass(m: usize) -> bool {
        avx512::two_groups(m) || (m > ROWS_A_PASS && !avx512::here() && avx2::lanes_vnni())
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_pair<const NY: usize>(x: [&[BlockQ5KR4]; 2], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_low_four::<NY, BlockQ5KR4>(x, ys, sums, out) };
        }
        if avx2::lanes_vnni() {
            // SAFETY: the processor has AVX-VNNI; the rows are whole blocks.
            return unsafe { avx2::dot_pair_by_lanes::<NY, BlockQ5KR4>(x, ys, sums, out) };
        }
        Self::dot::<NY>(x[0], ys, sums, &mut out[0]);
        Self::dot::<NY>(x[1], ys, sums, &mut out[1]);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn four_groups_a_pass(m: usize) -> bool {
        m > ROWS_A_PASS && avx512::here() && avx2::lanes()
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[inline(always)]
    fn dot_four<const NY: usize>(x: [&[BlockQ5KR4]; 4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[[f32; 4]; NY]; 4]) {
        // SAFETY: asked for only where [`Kind::four_groups_a_pass`] found the processor's features.
        unsafe { avx512::dot_four_by_lanes::<NY, BlockQ5KR4>(x, ys, sums, out) }
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ5KR4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot::<NY, BlockQ5KR4>(x, ys, sums, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ5KR4], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_q5k::<NY>(x, ys, sums, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ5K> {
        match r {
            RepackedRef::Q5K(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ5K) -> RepackedRef<'_> {
        RepackedRef::Q5K(r)
    }
}

// SAFETY: `BlockPtq1_0` and `BlockPtq1_0R4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindPtq {
    type Plain = BlockPtq1_0;
    type Block = BlockPtq1_0R4;
    type Act = BlockQ8Ternary;
    const DTYPE: GgmlDType = GgmlDType::Ptq1_0;
    // Not in a build for a graphics card: a card holds the file's bytes, and one price a weight
    // ([`bytes_held`]) then serves both.
    const PAYS_HERE: bool = cfg!(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod",
        not(feature = "cuda")
    ));
    kind_state!("ptq");
    fn sums(_: &[BlockQ8Ternary]) -> Vec<[f32; 8]> {
        Vec::new()
    }
    fn pack(x: [&BlockPtq1_0; 4]) -> BlockPtq1_0R4 {
        pack_ptq(x)
    }
    /// The same values. The same bytes where the file's were [`BlockPtq1_0::of`]'s: a byte has
    /// 256 states for 243 of five digits.
    fn unpack(y: &BlockPtq1_0R4, k: usize) -> BlockPtq1_0 {
        BlockPtq1_0::of(y.d[k], &digits_ptq(y, k))
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockPtq1_0R4], ys: [&[BlockQ8Ternary]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
        // SAFETY: the build targets these features (the `cfg` above).
        unsafe {
            neon::dot_ptq::<NY>(x, ys, out)
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")))]
        dot_scalar_ptq::<NY>(x, ys, out)
    }
    fn dot_scalar<const NY: usize>(x: &[BlockPtq1_0R4], ys: [&[BlockQ8Ternary]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_ptq::<NY>(x, ys, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedPtq> {
        match r {
            RepackedRef::Ptq(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedPtq) -> RepackedRef<'_> {
        RepackedRef::Ptq(r)
    }
}

// SAFETY: `BlockQ8_0` and `BlockQ8_0R4` are f16s and bytes, sizes asserted beside them.
unsafe impl Kind for KindQ80 {
    type Plain = BlockQ8_0;
    type Block = BlockQ8_0R4;
    type Act = BlockQ8_0;
    const DTYPE: GgmlDType = GgmlDType::Q8_0;
    kind_state!("q80");
    fn sums(_: &[BlockQ8_0]) -> Vec<[f32; 8]> {
        Vec::new()
    }
    fn pack(x: [&BlockQ8_0; 4]) -> BlockQ8_0R4 {
        pack_q80(x)
    }
    fn unpack(y: &BlockQ8_0R4, k: usize) -> BlockQ8_0 {
        unpack_q80(y, k)
    }
    #[inline(always)]
    fn dot<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_q80::<NY>(x, ys, out)
    }
    fn two_groups_a_pass(_: usize) -> bool {
        cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    fn rows_a_pass() -> usize {
        // At 512 bits four rows a pass beat eight on Zen 4 and Zen 5 (61 against 57, 111 against
        // 97 G/s) and trail them by 4% on a third machine (12-28).
        if avx512::here() {
            4
        } else {
            ROWS_A_PASS
        }
    }
    #[inline(always)]
    fn dot_pair<const NY: usize>(
        x: [&[BlockQ8_0R4]; 2],
        ys: [&[BlockQ8_0]; NY],
        _: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 2],
    ) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
        if avx512::here() {
            // SAFETY: the processor has every feature the kernel is compiled for.
            return unsafe { avx512::dot_pair_q80::<NY>(x, ys, out) };
        }
        simd_or_scalar!(
            avx2::dot_pair_q80::<NY>(x, ys, out),
            {
                neon::dot_q80::<NY>(x[0], ys, &mut out[0]);
                neon::dot_q80::<NY>(x[1], ys, &mut out[1])
            },
            {
                dot_scalar_q80::<NY>(x[0], ys, &mut out[0]);
                dot_scalar_q80::<NY>(x[1], ys, &mut out[1])
            }
        );
    }
    fn dot_scalar<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], _: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
        dot_scalar_q80::<NY>(x, ys, out)
    }
    fn of(r: RepackedRef<'_>) -> Option<&RepackedQ80> {
        match r {
            RepackedRef::Q80(r) => Some(r),
            _ => None,
        }
    }
    fn to_ref(r: &RepackedQ80) -> RepackedRef<'_> {
        RepackedRef::Q80(r)
    }
}

/// What another reader of a repacked weight keeps with it and loses with it: an Apple chip's
/// buffer over its memory and the sums its products are checked by
/// (`inference::apple_graphics` in SwarmLLM).
pub type Beside = std::sync::OnceLock<std::sync::Arc<dyn std::any::Any + Send + Sync>>;

/// A repacked weight as its kernels read it, for a kernel elsewhere that reads the same layout
/// where it lies (`QTensor::four_rows`): `bytes` are `rows / 4` groups of `blocks_a_row`
/// interleaved blocks (`BlockQ4KR4` and its siblings).
pub struct FourRows<'a> {
    pub dtype: GgmlDType,
    pub rows: usize,
    pub blocks_a_row: usize,
    pub bytes: &'a [u8],
    pub beside: &'a Beside,
}

/// A repacked storage, whichever kind (`QuantizedType::as_repacked`).
#[derive(Clone, Copy)]
pub enum RepackedRef<'a> {
    Q4K(&'a RepackedQ4K),
    Q6K(&'a RepackedQ6K),
    Q2K(&'a RepackedQ2K),
    Q3K(&'a RepackedQ3K),
    Q80(&'a RepackedQ80),
    Ptq(&'a RepackedPtq),
    Q5K(&'a RepackedQ5K),
}

/// One group's four weight rows (`x`, `kb` blocks) against `NY` activation rows:
/// `out[iy][k]` = row `k` · activation `iy`. Every output's operations are the same whatever
/// `NY` is — see the module doc.
#[inline(always)]
fn dot<const NY: usize, B: LowFour>(x: &[B], ys: [&[BlockQ8K]; NY], sums: [&[[f32; 8]]; NY], out: &mut [[f32; 4]; NY]) {
    simd_or_scalar!(avx2::dot::<NY, B>(x, ys, sums, out), neon::dot::<NY, B>(x, ys, sums, out), scalar_low_four::<NY, B>(x, ys, sums, out));
}

/// The same products without SIMD: plain arithmetic over the interleaved block, for tests
/// and for a build with no kernel (never chosen there — [`cpu_repack`] is false).
pub fn dot_scalar<const NY: usize>(
    x: &[BlockQ4KR4],
    ys: [&[BlockQ8K]; NY],
    sums: [&[[f32; 8]]; NY],
    out: &mut [[f32; 4]; NY],
) {
    scalar_low_four::<NY, BlockQ4KR4>(x, ys, sums, out)
}

/// Q5_K's products without SIMD, as [`dot_scalar`] is Q4_K's.
pub fn dot_scalar_q5k<const NY: usize>(
    x: &[BlockQ5KR4],
    ys: [&[BlockQ8K]; NY],
    sums: [&[[f32; 8]]; NY],
    out: &mut [[f32; 4]; NY],
) {
    scalar_low_four::<NY, BlockQ5KR4>(x, ys, sums, out)
}

fn scalar_low_four<const NY: usize, B: LowFour>(
    x: &[B],
    ys: [&[BlockQ8K]; NY],
    sums: [&[[f32; 8]]; NY],
    out: &mut [[f32; 4]; NY],
) {
    for iy in 0..NY {
        for k in 0..4 {
            let mut acc = 0f32;
            for (ibl, b) in x.iter().enumerate() {
                let p = unpack(b.low(), k);
                let y = &ys[iy][ibl];
                let mut isum = 0i32;
                for ib in 0..8 {
                    let (sc, mn) = scale_min(ib, &p.scales);
                    let mut s = 0i32;
                    for i in 0..32 {
                        let w = 32 * ib + i;
                        let q = if (w % 64) < 32 { p.qs[(w / 64) * 32 + w % 32] & 0xf } else { p.qs[(w / 64) * 32 + w % 32] >> 4 };
                        let q = q | (high_bit(b.high(), k, w) << 4);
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

/// Q6_K's [`dot`]: four weight rows against `NY` activation rows (no sums needed: the AVX2
/// kernel reads the activation's own sums per 16, the ARM one subtracts the 32 in the quants).
#[inline(always)]
fn dot_q6k<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    simd_or_scalar!(avx2::dot_q6k::<NY>(x, ys, out), neon::dot_q6k::<NY>(x, ys, out), dot_scalar_q6k::<NY>(x, ys, out));
}

/// Q6_K's products without SIMD, as [`dot_scalar`] is Q4_K's.
pub fn dot_scalar_q6k<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    for iy in 0..NY {
        for k in 0..4 {
            let mut acc = 0f32;
            for (ibl, b) in x.iter().enumerate() {
                let p = unpack_q6k(b, k);
                let l = values_q6k(&p);
                let y = &ys[iy][ibl];
                let mut isum = 0i32;
                for j in 0..QK_K / 16 {
                    let s: i32 = (16 * j..16 * j + 16).map(|w| (l[w] as i32 - 32) * y.qs[w] as i32).sum();
                    isum += p.scales[j] as i32 * s;
                }
                acc += p.d.to_f32() * y.d * isum as f32;
            }
            out[iy][k] = acc;
        }
    }
}

/// Q2_K's [`dot`]: four weight rows against `NY` activation rows (the mins come off through the
/// activation's own sums per 16).
#[inline(always)]
fn dot_q2k<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    simd_or_scalar!(avx2::dot_q2k::<NY>(x, ys, out), neon::dot_q2k::<NY>(x, ys, out), dot_scalar_q2k::<NY>(x, ys, out));
}

/// Q2_K's products without SIMD, as [`dot_scalar`] is Q4_K's.
pub fn dot_scalar_q2k<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    for iy in 0..NY {
        for k in 0..4 {
            let mut acc = 0f32;
            for (ibl, b) in x.iter().enumerate() {
                let p = unpack_q2k(b, k);
                let l = values_q2k(&p);
                let y = &ys[iy][ibl];
                let (mut isum, mut mins) = (0i32, 0i32);
                for sb in 0..QK_K / 16 {
                    let s: i32 = (16 * sb..16 * sb + 16).map(|w| l[w] as i32 * y.qs[w] as i32).sum();
                    isum += (p.scales[sb] & 0xf) as i32 * s;
                    mins += (p.scales[sb] >> 4) as i32 * y.bsums[sb] as i32;
                }
                acc -= p.dmin.to_f32() * y.d * mins as f32;
                acc += p.d.to_f32() * y.d * isum as f32;
            }
            out[iy][k] = acc;
        }
    }
}

/// Q3_K's [`dot`]: four weight rows against `NY` activation rows.
#[inline(always)]
fn dot_q3k<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    simd_or_scalar!(avx2::dot_q3k::<NY>(x, ys, out), neon::dot_q3k::<NY>(x, ys, out), dot_scalar_q3k::<NY>(x, ys, out));
}

/// Q3_K's products without SIMD, as [`dot_scalar`] is Q4_K's.
pub fn dot_scalar_q3k<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
    for iy in 0..NY {
        for k in 0..4 {
            let mut acc = 0f32;
            for (ibl, b) in x.iter().enumerate() {
                let p = unpack_q3k(b, k);
                let (l, ld) = (values_q3k(&p), scales_q3k(&p.scales));
                let y = &ys[iy][ibl];
                let mut isum = 0i32;
                for sb in 0..QK_K / 16 {
                    let s: i32 = (16 * sb..16 * sb + 16).map(|w| (l[w] as i32 - 4) * y.qs[w] as i32).sum();
                    isum += (ld[sb] as i32 - 32) * s;
                }
                acc += p.d.to_f32() * y.d * isum as f32;
            }
            out[iy][k] = acc;
        }
    }
}

/// Q8_0's [`dot`]: four weight rows against `NY` activation rows, a block's integer sum exact
/// and its two scales applied by one multiply and one fused multiply-add, at every `NY`.
#[inline(always)]
fn dot_q80<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], out: &mut [[f32; 4]; NY]) {
    simd_or_scalar!(avx2::dot_q80::<NY>(x, ys, out), neon::dot_q80::<NY>(x, ys, out), dot_scalar_q80::<NY>(x, ys, out));
}

/// Q8_0's products without SIMD — the kernels' arithmetic exactly, so the same bits.
pub fn dot_scalar_q80<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], out: &mut [[f32; 4]; NY]) {
    for (iy, o) in out.iter_mut().enumerate() {
        let mut acc = [0f32; 4];
        for (ib, b) in x.iter().enumerate() {
            let y = &ys[iy][ib];
            for (r, a) in acc.iter_mut().enumerate() {
                let s: i32 = y.qs.iter().enumerate().map(|(i, &v)| b.qs[q80_at(r, i)] as i32 * v as i32).sum();
                *a = (b.d[r].to_f32() * y.d.to_f32()).mul_add(s as f32, *a);
            }
        }
        *o = acc;
    }
}

/// PTQ1_0's products without SIMD — the kernel's arithmetic exactly, so the same bits: a block's
/// integer sum, then one multiply and one fused multiply-add.
pub fn dot_scalar_ptq<const NY: usize>(x: &[BlockPtq1_0R4], ys: [&[BlockQ8Ternary]; NY], out: &mut [[f32; 4]; NY]) {
    for (iy, o) in out.iter_mut().enumerate() {
        let mut acc = [0f32; 4];
        for (b, y) in x.iter().zip(ys[iy]) {
            for (r, a) in acc.iter_mut().enumerate() {
                let s: i32 = digits_ptq(b, r).iter().zip(&y.qs).map(|(&w, &v)| i32::from(w) * i32::from(v)).sum();
                *a = (b.d[r].to_f32() * y.d).mul_add((s - y.sum) as f32, *a);
            }
        }
        *o = acc;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
mod avx2 {
    use super::{BlockQ2KR4, BlockQ3KR4, BlockQ4KR4, BlockQ6KR4, BlockQ8K, BlockQ8_0, BlockQ8_0R4, LowFour};
    use std::arch::x86_64::*;

    /// ik_llama.cpp `mul_mat_q4_k_r4_q8_k<nrc_y>`, non-VNNI branch, with the mins folded the
    /// many-rows way for every `NY` (its `nrc_y == 1` order differs).
    #[inline(always)]
    pub(super) unsafe fn dot<const NY: usize, B: LowFour>(
        x: &[B],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[f32; 4]; NY],
    ) {
        if NY == 1 && !B::HIGH && rolled_one_row() {
            dot_as::<NY, B, true>(x, ys, sums, out)
        } else {
            dot_as::<NY, B, false>(x, ys, sums, out)
        }
    }

    /// Does a one-row Q4_K product walk each block's eight groups as a LOOP — one set of load
    /// instructions, each striding one group, as ik_llama.cpp's kernel does — rather than
    /// unrolled, as LLVM makes a loop of a known eight? On a node (Ryzen 7 5800H, 4 threads,
    /// 2026-12-10) the loop decodes Qwen2.5-Coder-7B Q4_K_M in 108-109 ms a word-piece, the
    /// file layout's speed, where unrolled took 112-120; Llama 3.2 3B 51.1 against 53.5-55.1.
    /// Not wider: a 512-row prompt reads ~4% SLOWER rolled (39.3 against 41.1 tok/s); not Q5_K
    /// (2% slower rolled), nor Q6_K / Q2_K / Q3_K (no change either way). A/B
    /// `SWARMLLM_REPACK_ROLLED=0`. (#559 residual 1, `docs/invariants/inference.md`.)
    fn rolled_one_row() -> bool {
        static ROLLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ROLLED.get_or_init(|| std::env::var("SWARMLLM_REPACK_ROLLED").map_or(true, |v| v != "0"))
    }

    /// Ask for the whole block `ahead` bytes past `b`, a line at a time
    /// ([`super::set_weight_prefetch`]). A prefetch never faults: past the weight's end it
    /// asks for nothing useful.
    #[inline(always)]
    pub(super) unsafe fn prefetch_block<B>(b: &B, ahead: usize) {
        let p = (b as *const B as *const i8).wrapping_add(ahead);
        let mut at = 0;
        while at < std::mem::size_of::<B>() {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(at));
            at += 64;
        }
    }

    #[inline(always)]
    unsafe fn dot_as<const NY: usize, B: LowFour, const ROLLED: bool>(
        x: &[B],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[f32; 4]; NY],
    ) {
        let mut acc = [_mm256_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ibl, b) in x.iter().enumerate() {
            if ahead != 0 {
                prefetch_block(b, ahead);
            }
            block::<NY, B, ROLLED>(b, ibl, ys, sums, &mut acc);
        }
        finish::<NY>(&acc, out);
    }

    /// What a block of Q4_K or Q5_K brings to every activation row: `d` twice over, `-dmin · min`
    /// for each (group pair, weight row), and into `hd` its eight groups' scales, a byte a weight
    /// row.
    pub(super) struct Head {
        pub(super) d4: __m256,
        pub(super) mins: [__m256; 4],
    }

    #[inline(always)]
    pub(super) unsafe fn head(b: &BlockQ4KR4, hd: &mut [u32; 8]) -> Head {
        let mf = _mm256_set1_epi8(0xf);
        let m3 = _mm256_set1_epi8(0x30);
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
        Head { d4, mins: [c1, c2, c3, c4] }
    }

    /// Block `ibl` of one group against `NY` activation rows, added into `acc`; its eight
    /// groups a loop where `ROLLED` ([`rolled_one_row`]) — the same arithmetic in the same
    /// order either way.
    #[inline(always)]
    unsafe fn block<const NY: usize, B: LowFour, const ROLLED: bool>(
        bb: &B,
        ibl: usize,
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        acc: &mut [__m256; NY],
    ) {
        let b = bb.low();
        let mf = _mm256_set1_epi8(0xf);
        let mut isum = [_mm256_setzero_si256(); NY];
        let mut hd = [0u32; 8];
        let Head { d4, mins: [c1, c2, c3, c4] } = head(b, &mut hd);
        for iy in 0..NY {
            let s = _mm256_loadu_ps(sums[iy][ibl].as_ptr());
            acc[iy] = _mm256_fmadd_ps(c1, _mm256_shuffle_ps(s, s, 0x00), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c2, _mm256_shuffle_ps(s, s, 0x55), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c3, _mm256_shuffle_ps(s, s, 0xaa), acc[iy]);
            acc[iy] = _mm256_fmadd_ps(c4, _mm256_shuffle_ps(s, s, 0xff), acc[iy]);
        }
        let q = b.qs.as_ptr() as *const __m256i;
        // A count the compiler cannot see through keeps the loop a loop; it is `hd.len()`.
        let groups = if ROLLED { std::hint::black_box(hd.len()) } else { hd.len() };
        for ib in 0..groups {
            let h = *hd.get_unchecked(ib);
            let aux = _mm_set1_epi32(h as i32);
            let aux = _mm_cvtepu8_epi16(_mm_unpacklo_epi8(aux, aux));
            let scales_d = _mm256_set_m128i(aux, aux);
            let bits1 = _mm256_loadu_si256(q.add(2 * ib));
            let bits2 = _mm256_loadu_si256(q.add(2 * ib + 1));
            let mut qx0 = _mm256_and_si256(bits1, mf);
            let mut qx1 = _mm256_and_si256(bits2, mf);
            let mut qx2 = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), mf);
            let mut qx3 = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), mf);
            if B::HIGH {
                // mul_mat_q5_k_r4_q8_k: each quant's fifth bit, as 16.
                let m10 = _mm256_set1_epi8(0x10);
                let h128 = _mm_loadu_si128(bb.high().as_ptr().add(16 * ib) as *const __m128i);
                let h = _mm256_set_m128i(h128, _mm_slli_epi16(h128, 4));
                qx0 = _mm256_or_si256(qx0, _mm256_and_si256(m10, h));
                qx1 = _mm256_or_si256(qx1, _mm256_and_si256(m10, _mm256_srli_epi16(h, 2)));
                qx2 = _mm256_or_si256(qx2, _mm256_and_si256(m10, _mm256_srli_epi16(h, 1)));
                qx3 = _mm256_or_si256(qx3, _mm256_and_si256(m10, _mm256_srli_epi16(h, 3)));
            }
            for iy in 0..NY {
                let y = _mm256_loadu_si256((ys[iy][ibl].qs.as_ptr() as *const __m256i).add(ib));
                // Eight products of quants 0..15 (Q5_K: 0..31) by -128..127 per 16-bit lane stay
                // inside ±15,360 (±31,744): no saturation.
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

    /// Do several rows' products read weights BY LANES where the processor multiplies them in one instruction:
    /// [`dot_pair_by_lanes`], [`super::avx512::dot_four_by_lanes`]? A/B `SWARMLLM_REPACK_LANES=0`.
    pub(super) fn lanes() -> bool {
        static LANES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *LANES.get_or_init(|| std::env::var("SWARMLLM_REPACK_LANES").map_or(true, |v| v != "0"))
    }

    /// Does this processor run [`dot_pair_by_lanes`]: Intel from Alder Lake, whose laptops and desktops have no
    /// 512-bit registers, AMD from Zen 5?
    pub(super) fn lanes_vnni() -> bool {
        static VNNI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        lanes() && *VNNI.get_or_init(|| is_x86_feature_detected!("avxvnni"))
    }

    /// [`dot`] on two groups in one pass: a register holds the same four quants of EIGHT weight rows, so what
    /// they meet is an activation's four bytes broadcast from memory, which a load does, where [`block`]
    /// shuffles each activation row four times a group, and one `vpdpbusd` multiplies and sums them. The first
    /// sixteen quants of each 32 and the last are summed apart, as [`block`]'s two halves are, and every float
    /// operation is done in its order: the same bits. Without that instruction the same layout LOSES to
    /// [`block`] on a Zen 3, which therefore keeps it.
    #[target_feature(enable = "avxvnni")]
    pub(super) unsafe fn dot_pair_by_lanes<const NY: usize, B: LowFour>(
        x: [&[B]; 2],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 2],
    ) {
        let mf = _mm256_set1_epi8(0xf);
        let m10 = _mm256_set1_epi8(0x10);
        let mut acc = [[_mm256_setzero_ps(); 2]; NY];
        let ahead = super::weight_prefetch();
        for (ibl, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            if ahead != 0 {
                prefetch_block(a, ahead);
                prefetch_block(b, ahead);
            }
            let (mut ha, mut hb) = ([0u32; 8], [0u32; 8]);
            let Head { d4: da, mins: ma } = head(a.low(), &mut ha);
            let Head { d4: db, mins: mb } = head(b.low(), &mut hb);
            let d4 = _mm256_permute2f128_ps::<0x20>(da, db);
            for i in 0..4 {
                let first = _mm256_permute2f128_ps::<0x20>(ma[i], mb[i]);
                let last = _mm256_permute2f128_ps::<0x31>(ma[i], mb[i]);
                for iy in 0..NY {
                    let s = sums[iy].get_unchecked(ibl);
                    acc[iy][0] = _mm256_fmadd_ps(first, _mm256_broadcast_ss(&s[i]), acc[iy][0]);
                    acc[iy][1] = _mm256_fmadd_ps(last, _mm256_broadcast_ss(&s[i + 4]), acc[iy][1]);
                }
            }
            let mut isum = [[_mm256_setzero_si256(); 2]; NY];
            let (qa, qb) = (a.low().qs.as_ptr(), b.low().qs.as_ptr());
            let y: [*const i32; NY] = std::array::from_fn(|iy| ys[iy].get_unchecked(ibl).qs.as_ptr() as *const i32);
            for ib in 0..8 {
                let h = _mm_unpacklo_epi32(_mm_cvtsi32_si128(ha[ib] as i32), _mm_cvtsi32_si128(hb[ib] as i32));
                let scales = _mm256_cvtepu8_epi32(h);
                for half in 0..2 {
                    let mut t = [_mm256_setzero_si256(); NY];
                    for w in 0..2 {
                        let at = 64 * ib + 32 * w + 16 * half;
                        let bits = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(qa.add(at) as *const __m128i)),
                            _mm_loadu_si128(qb.add(at) as *const __m128i),
                        );
                        let mut q0 = _mm256_and_si256(bits, mf);
                        let mut q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), mf);
                        if B::HIGH {
                            // Each quant's fifth bit, as 16 ([`block`]).
                            let h = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(a.high().as_ptr().add(16 * ib) as *const __m128i)),
                                _mm_loadu_si128(b.high().as_ptr().add(16 * ib) as *const __m128i),
                            );
                            let h = if half == 0 { _mm256_slli_epi16::<4>(h) } else { h };
                            let h = if w == 0 { h } else { _mm256_srli_epi16::<2>(h) };
                            q0 = _mm256_or_si256(q0, _mm256_and_si256(m10, h));
                            q1 = _mm256_or_si256(q1, _mm256_and_si256(m10, _mm256_srli_epi16::<1>(h)));
                        }
                        let step = 8 * ib + 4 * half + w;
                        for iy in 0..NY {
                            let y0 = _mm256_set1_epi32(y[iy].add(step).read_unaligned());
                            let y1 = _mm256_set1_epi32(y[iy].add(step + 2).read_unaligned());
                            t[iy] = _mm256_dpbusd_avx_epi32(t[iy], q0, y0);
                            t[iy] = _mm256_dpbusd_avx_epi32(t[iy], q1, y1);
                        }
                    }
                    for iy in 0..NY {
                        isum[iy][half] = if B::HIGH {
                            // Sixteen products reach ±63,488.
                            _mm256_add_epi32(isum[iy][half], _mm256_mullo_epi32(t[iy], scales))
                        } else {
                            // Sixteen products of quants 0..15 stay inside ±30,720, a signed 16 bits.
                            _mm256_dpwssd_avx_epi32(isum[iy][half], t[iy], scales)
                        };
                    }
                }
            }
            for iy in 0..NY {
                let d = _mm256_mul_ps(d4, _mm256_set1_ps(ys[iy].get_unchecked(ibl).d));
                for half in 0..2 {
                    acc[iy][half] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(isum[iy][half]), acc[iy][half]);
                }
            }
        }
        for iy in 0..NY {
            let s = _mm256_add_ps(acc[iy][0], acc[iy][1]);
            _mm_storeu_ps(out[0][iy].as_mut_ptr(), _mm256_castps256_ps128(s));
            _mm_storeu_ps(out[1][iy].as_mut_ptr(), _mm256_extractf128_ps::<1>(s));
        }
    }

    /// Each row's two 8-bit scales of a 32-weight group side by side: `[r0 s0, r0 s1, r1 s0, ...]`.
    static Q6K_SCALES: [u8; 32] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];

    /// A Q6_K block's scales as [`dot_q6k`] meets them with the activation's sums per 16: groups
    /// 0 and 4, 1 and 5, 2 and 6, 3 and 7.
    #[inline(always)]
    pub(super) unsafe fn scales_by_sixteens(scales: &[i8; 64]) -> [__m256i; 4] {
        let shuff = _mm256_loadu_si256(Q6K_SCALES.as_ptr() as *const __m256i);
        let sp = scales.as_ptr() as *const __m128i;
        // Groups 0-3 and 4-7, each row's two scales side by side.
        let t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sp)), shuff);
        let t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sp.add(1))), shuff);
        let t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sp.add(2))), shuff);
        let t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sp.add(3))), shuff);
        let s1 = _mm256_set_m128i(_mm256_castsi256_si128(t3), _mm256_castsi256_si128(t1)); // groups 0, 4
        let s2 = _mm256_set_m128i(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)); // 1, 5
        let s3 = _mm256_set_m128i(_mm256_castsi256_si128(t4), _mm256_castsi256_si128(t2)); // 2, 6
        let s4 = _mm256_set_m128i(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)); // 3, 7
        [s1, s2, s3, s4]
    }

    /// ik_llama.cpp `mul_mat_q6_k_r4_q8_k<nrc_y>`, non-VNNI branch, with the activation's scale
    /// applied the many-rows way for every `NY` (its `nrc_y == 1` order differs). The quants
    /// go in as 0..63; the 32 they are offset by comes off through the sums per 16.
    #[inline(always)]
    pub(super) unsafe fn dot_q6k<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let m4 = _mm256_set1_epi8(0xf);
        let m3 = _mm256_set1_epi8(0x30);
        let m1 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ibl, b) in x.iter().enumerate() {
            if ahead != 0 {
                prefetch_block(b, ahead);
            }
            let dl = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
            let d4 = _mm256_set_m128(dl, dl);
            let min = _mm256_mul_ps(d4, _mm256_set1_ps(-32.0));
            let [s1, s2, s3, s4] = scales_by_sixteens(&b.scales);
            for iy in 0..NY {
                let bsums = _mm256_loadu_si256(ys[iy][ibl].bsums.as_ptr() as *const __m256i);
                let mut sumi = _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                let d8 = _mm256_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(min, d8), _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
            let ql = b.ql.as_ptr() as *const __m256i;
            let qh = b.qh.as_ptr() as *const __m256i;
            for ib in 0..8 {
                let iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64(b.scales.as_ptr().add(8 * ib) as *const __m128i));
                let scales = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));
                let lbits1 = _mm256_loadu_si256(ql.add(2 * ib));
                let lbits2 = _mm256_loadu_si256(ql.add(2 * ib + 1));
                let hbits = _mm256_loadu_si256(qh.add(ib));
                let qx0 = _mm256_or_si256(_mm256_and_si256(lbits1, m4), _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 4)));
                let qx1 = _mm256_or_si256(_mm256_and_si256(lbits2, m4), _mm256_and_si256(m3, hbits));
                let qx2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(lbits1, 4), m4),
                    _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 2)),
                );
                let qx3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(lbits2, 4), m4),
                    _mm256_and_si256(m3, _mm256_srli_epi16(hbits, 2)),
                );
                for iy in 0..NY {
                    let y = _mm256_loadu_si256((ys[iy][ibl].qs.as_ptr() as *const __m256i).add(ib));
                    // Two products of quants 0..63 by -128..127 per 16-bit lane, two such
                    // sums added: inside ±32,256, no saturation.
                    let s1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(y, 0x00)),
                        _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(y, 0x55)),
                    );
                    let s2 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(y, 0xaa)),
                        _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(y, 0xff)),
                    );
                    let sumi = _mm256_add_epi32(_mm256_madd_epi16(m1, s1), _mm256_madd_epi16(m1, s2));
                    let d8 = _mm256_set1_ps(ys[iy][ibl].d);
                    acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(scales, d8), _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }
        finish::<NY>(&acc, out);
    }

    /// What a block of Q2_K or Q3_K brings to every activation row: `d` twice over; `-dmin` twice
    /// over (Q2_K); what its sixteens' sums are multiplied by, sub-blocks 0 1 | 8 9 first; and into
    /// `scales` each 32-weight group's eight, the four rows' for its first sixteen and then its last.
    pub(super) struct HeadTwo {
        pub(super) d4: __m256,
        pub(super) minus: __m256,
        pub(super) by_sixteens: [__m256i; 4],
    }

    #[inline(always)]
    pub(super) unsafe fn head_q2k(b: &BlockQ2KR4, scales: &mut [i8; 64]) -> HeadTwo {
        let mf = _mm256_set1_epi8(0xf);
        let shuff = _mm256_loadu_si256(Q6K_SCALES.as_ptr() as *const __m256i);
        let dm = _mm256_cvtph_ps(_mm_loadu_si128(b.d.as_ptr() as *const __m128i));
        let d4 = _mm256_set_m128(_mm256_castps256_ps128(dm), _mm256_castps256_ps128(dm));
        let minus = _mm256_mul_ps(_mm256_set_m128(_mm256_extractf128_ps(dm, 1), _mm256_extractf128_ps(dm, 1)), _mm256_set1_ps(-1.0));
        let all1 = _mm256_loadu_si256(b.scales.as_ptr() as *const __m256i);
        let all2 = _mm256_loadu_si256((b.scales.as_ptr() as *const __m256i).add(1));
        let mins1 = _mm256_and_si256(_mm256_srli_epi16(all1, 4), mf);
        let mins2 = _mm256_and_si256(_mm256_srli_epi16(all2, 4), mf);
        // Sub-blocks 0-3, 4-7, 8-11, 12-15, each row's two side by side.
        let t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(mins1)), shuff);
        let t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(mins1, 1)), shuff);
        let t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(mins2)), shuff);
        let t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(mins2, 1)), shuff);
        let s1 = _mm256_set_m128i(_mm256_castsi256_si128(t3), _mm256_castsi256_si128(t1)); // 0, 1 | 8, 9
        let s2 = _mm256_set_m128i(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)); // 2, 3 | 10, 11
        let s3 = _mm256_set_m128i(_mm256_castsi256_si128(t4), _mm256_castsi256_si128(t2)); // 4, 5 | 12, 13
        let s4 = _mm256_set_m128i(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)); // 6, 7 | 14, 15
        _mm256_storeu_si256(scales.as_mut_ptr() as *mut __m256i, _mm256_and_si256(all1, mf));
        _mm256_storeu_si256((scales.as_mut_ptr() as *mut __m256i).add(1), _mm256_and_si256(all2, mf));
        HeadTwo { d4, minus, by_sixteens: [s1, s2, s3, s4] }
    }

    #[inline(always)]
    pub(super) unsafe fn head_q3k(b: &BlockQ3KR4, scales: &mut [i8; 64]) -> HeadTwo {
        let mf = _mm256_set1_epi8(0xf);
        let m30 = _mm256_set1_epi8(0x30);
        let m32 = _mm256_set1_epi8(32);
        let minus4 = _mm256_set1_epi16(-4);
        let shuff = _mm256_loadu_si256(Q6K_SCALES.as_ptr() as *const __m256i);
        let dl = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
        let d4 = _mm256_set_m128(dl, dl);
        // The 64 scales minus 32, `is` order: bytes 0-31 of `scales1`, 32-63 of `scales2`.
        let slb = _mm256_loadu_si256(b.scales_l.as_ptr() as *const __m256i);
        let shbits = _mm_loadu_si128(b.scales_h.as_ptr() as *const __m128i);
        let shb = _mm256_set_m128i(_mm_srli_epi16(shbits, 2), shbits);
        let scales1 =
            _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(slb, mf), _mm256_and_si256(_mm256_slli_epi16(shb, 4), m30)), m32);
        let scales2 = _mm256_sub_epi8(
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(slb, 4), mf), _mm256_and_si256(shb, m30)),
            m32,
        );
        _mm256_storeu_si256(scales.as_mut_ptr() as *mut __m256i, scales1);
        _mm256_storeu_si256((scales.as_mut_ptr() as *mut __m256i).add(1), scales2);
        // Sub-blocks 0-3, 4-7, 8-11, 12-15, each row's two side by side, times -4.
        let t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(scales1)), shuff);
        let t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales1, 1)), shuff);
        let t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(scales2)), shuff);
        let t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(scales2, 1)), shuff);
        let s1 = _mm256_mullo_epi16(_mm256_set_m128i(_mm256_castsi256_si128(t3), _mm256_castsi256_si128(t1)), minus4);
        let s2 =
            _mm256_mullo_epi16(_mm256_set_m128i(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1)), minus4);
        let s3 = _mm256_mullo_epi16(_mm256_set_m128i(_mm256_castsi256_si128(t4), _mm256_castsi256_si128(t2)), minus4);
        let s4 =
            _mm256_mullo_epi16(_mm256_set_m128i(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1)), minus4);
        HeadTwo { d4, minus: _mm256_setzero_ps(), by_sixteens: [s1, s2, s3, s4] }
    }

    /// ik_llama.cpp `mul_mat_q2_k_r4_q8_k<nrc_y>` with its VNNI branch's arithmetic over
    /// `maddubs`: per 256-weight block, the mins' term (integer, through the activation's sums
    /// per 16) and then the quants' (the sub-block scales applied as integers), one float
    /// multiply-add each, the same at every `NY`.
    #[inline(always)]
    pub(super) unsafe fn dot_q2k<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let m3 = _mm256_set1_epi8(0x03);
        let m1 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); NY];
        let mut isum = [_mm256_setzero_si256(); NY];
        let mut scales = [0i8; 64];
        let ahead = super::weight_prefetch();
        for (ibl, b) in x.iter().enumerate() {
            if ahead != 0 {
                prefetch_block(b, ahead);
            }
            let HeadTwo { d4, minus, by_sixteens: [s1, s2, s3, s4] } = head_q2k(b, &mut scales);
            for iy in 0..NY {
                let bsums = _mm256_loadu_si256(ys[iy][ibl].bsums.as_ptr() as *const __m256i);
                let mut sumi = _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                let d8 = _mm256_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(minus, d8), _mm256_cvtepi32_ps(sumi), acc[iy]);
            }
            let qs = b.qs.as_ptr() as *const __m256i;
            for g in 0..8 {
                // Lanes 0-3: the four rows' scales for the group's first 16 weights; 4-7: its last.
                let iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scales.as_ptr().add(8 * g) as *const __m128i));
                let lb = _mm256_loadu_si256(qs.add(g));
                let qx0 = _mm256_and_si256(lb, m3);
                let qx1 = _mm256_and_si256(_mm256_srli_epi16(lb, 2), m3);
                let qx2 = _mm256_and_si256(_mm256_srli_epi16(lb, 4), m3);
                let qx3 = _mm256_and_si256(_mm256_srli_epi16(lb, 6), m3);
                for iy in 0..NY {
                    let y = _mm256_loadu_si256((ys[iy][ibl].qs.as_ptr() as *const __m256i).add(g));
                    // Quants 0..3 by -128..127, eight products per 16-bit lane at most: inside
                    // ±3,072, no saturation.
                    let s1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(y, 0x00)),
                        _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(y, 0x55)),
                    );
                    let s2 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(y, 0xaa)),
                        _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(y, 0xff)),
                    );
                    let sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(s1, s2));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
                }
            }
            for iy in 0..NY {
                let d8 = _mm256_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, d8), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
                isum[iy] = _mm256_setzero_si256();
            }
        }
        finish::<NY>(&acc, out);
    }

    /// ik_llama.cpp `mul_mat_q3_k_r4_q8_k<nrc_y>` with its VNNI branch's arithmetic over
    /// `maddubs`: the quants as 0..7, the 4 they are offset by taken off through the activation's
    /// sums per 16 (times -4 and the sub-block's scale), the whole block summed as integers and
    /// multiplied into the accumulator once — the same at every `NY`.
    #[inline(always)]
    pub(super) unsafe fn dot_q3k<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let m3 = _mm256_set1_epi8(0x03);
        let m4 = _mm256_set1_epi8(0x04);
        let m1 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); NY];
        let mut isum = [_mm256_setzero_si256(); NY];
        let mut scales = [0i8; 64];
        let ahead = super::weight_prefetch();
        for (ibl, b) in x.iter().enumerate() {
            if ahead != 0 {
                prefetch_block(b, ahead);
            }
            let HeadTwo { d4, by_sixteens: [s1, s2, s3, s4], .. } = head_q3k(b, &mut scales);
            for iy in 0..NY {
                let bsums = _mm256_loadu_si256(ys[iy][ibl].bsums.as_ptr() as *const __m256i);
                let mut sumi = _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
                isum[iy] = sumi;
            }
            let qs = b.qs.as_ptr() as *const __m256i;
            let qh = b.qh.as_ptr() as *const __m128i;
            for g in 0..8 {
                let iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scales.as_ptr().add(8 * g) as *const __m128i));
                let lb = _mm256_loadu_si256(qs.add(g));
                let hbits = _mm_loadu_si128(qh.add(g));
                // Lane 0 the group's first 16 weights (high bits 0-3), lane 1 its last (4-7).
                let hb = _mm256_set_m128i(hbits, _mm_slli_epi16(hbits, 4));
                let qx0 = _mm256_or_si256(_mm256_and_si256(lb, m3), _mm256_and_si256(m4, _mm256_srli_epi16(hb, 2)));
                let qx1 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 2), m3), _mm256_and_si256(m4, _mm256_srli_epi16(hb, 3)));
                let qx2 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m3), _mm256_and_si256(m4, _mm256_srli_epi16(hb, 4)));
                let qx3 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 6), m3), _mm256_and_si256(m4, _mm256_srli_epi16(hb, 5)));
                for iy in 0..NY {
                    let y = _mm256_loadu_si256((ys[iy][ibl].qs.as_ptr() as *const __m256i).add(g));
                    // Quants 0..7 by -128..127, eight products per 16-bit lane at most: inside
                    // ±7,168, no saturation.
                    let s1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(y, 0x00)),
                        _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(y, 0x55)),
                    );
                    let s2 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(y, 0xaa)),
                        _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(y, 0xff)),
                    );
                    let sumi = _mm256_madd_epi16(m1, _mm256_add_epi16(s1, s2));
                    isum[iy] = _mm256_add_epi32(isum[iy], _mm256_mullo_epi32(iscales, sumi));
                }
            }
            for iy in 0..NY {
                let d8 = _mm256_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm256_fmadd_ps(_mm256_mul_ps(d4, d8), _mm256_cvtepi32_ps(isum[iy]), acc[iy]);
            }
        }
        finish::<NY>(&acc, out);
    }

    /// ik_llama.cpp `mul_mat_q8_0_r8_q8_2` (`iqk_gemm_legacy_quants.cpp:2000`, the AVX2 body) at
    /// four rows: |x| times y signed by x, `maddubs` then `madd` (|x| ≤ 128 and |y| ≤ 127, so no
    /// pair saturates), line `j` against the activation's bytes `4j..4j+4` in the low lane and
    /// `16+4j..20+4j` in the high one, both lanes summed as integers, then one multiply and one
    /// fused multiply-add a block — the same at every `NY`.
    #[inline(always)]
    pub(super) unsafe fn dot_q80<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], out: &mut [[f32; 4]; NY]) {
        let m1 = _mm256_set1_epi16(1);
        let mut acc = [_mm_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ib, b) in x.iter().enumerate() {
            if ahead != 0 {
                prefetch_block(b, ahead);
            }
            let dx = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
            let q = b.qs.as_ptr() as *const __m256i;
            let w = [_mm256_loadu_si256(q), _mm256_loadu_si256(q.add(1)), _mm256_loadu_si256(q.add(2)), _mm256_loadu_si256(q.add(3))];
            let ax = [
                _mm256_sign_epi8(w[0], w[0]),
                _mm256_sign_epi8(w[1], w[1]),
                _mm256_sign_epi8(w[2], w[2]),
                _mm256_sign_epi8(w[3], w[3]),
            ];
            for iy in 0..NY {
                let y = &ys[iy][ib];
                let yv = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
                let p0 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(ax[0], _mm256_sign_epi8(_mm256_shuffle_epi32(yv, 0x00), w[0])));
                let p1 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(ax[1], _mm256_sign_epi8(_mm256_shuffle_epi32(yv, 0x55), w[1])));
                let p2 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(ax[2], _mm256_sign_epi8(_mm256_shuffle_epi32(yv, 0xaa), w[2])));
                let p3 = _mm256_madd_epi16(m1, _mm256_maddubs_epi16(ax[3], _mm256_sign_epi8(_mm256_shuffle_epi32(yv, 0xff), w[3])));
                let s = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));
                let s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                let d = _mm_mul_ps(dx, _mm_set1_ps(y.d.to_f32()));
                acc[iy] = _mm_fmadd_ps(d, _mm_cvtepi32_ps(s4), acc[iy]);
            }
        }
        for iy in 0..NY {
            _mm_storeu_ps(out[iy].as_mut_ptr(), acc[iy]);
        }
    }

    /// [`dot_q80`] on two groups in one pass, the way ik_llama.cpp's `Q8_0_R8` kernel serves eight
    /// rows: each activation block is loaded, shuffled and scaled once for both, which a
    /// many-row product spends ~a quarter of its operations on with four rows. Every output
    /// gets [`dot_q80`]'s operations in its order — the same exact integer sums, `dx · dy`, one
    /// fused multiply-add a block — so the same bits; lanes 0-3 hold group 0's rows, 4-7 group 1's.
    #[inline(always)]
    pub(super) unsafe fn dot_pair_q80<const NY: usize>(
        x: [&[BlockQ8_0R4]; 2],
        ys: [&[BlockQ8_0]; NY],
        out: &mut [[[f32; 4]; NY]; 2],
    ) {
        let m1 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); NY];
        for (ib, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            let dx = _mm256_cvtph_ps(_mm_unpacklo_epi64(
                _mm_loadl_epi64(a.d.as_ptr() as *const __m128i),
                _mm_loadl_epi64(b.d.as_ptr() as *const __m128i),
            ));
            let (qa, qb) = (a.qs.as_ptr() as *const __m256i, b.qs.as_ptr() as *const __m256i);
            let wa: [__m256i; 4] = std::array::from_fn(|j| _mm256_loadu_si256(qa.add(j)));
            let wb: [__m256i; 4] = std::array::from_fn(|j| _mm256_loadu_si256(qb.add(j)));
            let aa = wa.map(|w| _mm256_sign_epi8(w, w));
            let ab = wb.map(|w| _mm256_sign_epi8(w, w));
            for iy in 0..NY {
                let y = &ys[iy][ib];
                let yv = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
                let yj = [
                    _mm256_shuffle_epi32(yv, 0x00),
                    _mm256_shuffle_epi32(yv, 0x55),
                    _mm256_shuffle_epi32(yv, 0xaa),
                    _mm256_shuffle_epi32(yv, 0xff),
                ];
                let p = |ax: &[__m256i; 4], w: &[__m256i; 4], j: usize| {
                    _mm256_madd_epi16(m1, _mm256_maddubs_epi16(ax[j], _mm256_sign_epi8(yj[j], w[j])))
                };
                let sa = _mm256_add_epi32(_mm256_add_epi32(p(&aa, &wa, 0), p(&aa, &wa, 1)), _mm256_add_epi32(p(&aa, &wa, 2), p(&aa, &wa, 3)));
                let sb = _mm256_add_epi32(_mm256_add_epi32(p(&ab, &wb, 0), p(&ab, &wb, 1)), _mm256_add_epi32(p(&ab, &wb, 2), p(&ab, &wb, 3)));
                // Each group's two halves summed, group 0's in the low lanes: [dot_q80]'s `s4`, twice.
                let s8 = _mm256_add_epi32(_mm256_permute2x128_si256(sa, sb, 0x20), _mm256_permute2x128_si256(sa, sb, 0x31));
                let d = _mm256_mul_ps(dx, _mm256_set1_ps(y.d.to_f32()));
                acc[iy] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s8), acc[iy]);
            }
        }
        for iy in 0..NY {
            _mm_storeu_ps(out[0][iy].as_mut_ptr(), _mm256_castps256_ps128(acc[iy]));
            _mm_storeu_ps(out[1][iy].as_mut_ptr(), _mm256_extractf128_ps(acc[iy], 1));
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

/// Two groups a pass on a processor with 512-bit registers: thirty-two of them hold both groups'
/// quants and eight rows' sums, where AVX2's sixteen do not (two groups a pass of Q4_K read a
/// prompt 8% slower there, 2026-12-10), and one instruction multiplies what took two. The integer
/// sums are [`avx2`]'s and its float operations are done in its order, so the bits are too.
/// On GitHub's machines (2026-12-28; one thread, a 4096 x 3584 weight against 512 rows): Zen 5
/// (EPYC 9V45) Q4_K 1.50-1.63x, Q5_K 1.56-1.78x, Q6_K 1.66-1.84x; Intel Ice Lake to Granite Rapids
/// 1.25-1.43x, 1.25-1.49x, 1.41-1.53x; Zen 4 (EPYC 9V74) 1.10-1.14x, 1.12-1.17x, 1.23-1.24x.
/// Prior art: ik_llama.cpp's `mul_mat_q6_k_r4_q8_k` under `HAVE_FANCY_SIMD` (one group, 512 bits)
/// and its `mul_mat_q4_k_r4_q8_k`, which stays at 256 bits on every processor.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
mod avx512 {
    use super::avx2::{head, head_q2k, head_q3k, prefetch_block, Head, HeadTwo};
    use super::{BlockQ2KR4, BlockQ3KR4, BlockQ6KR4, BlockQ8K, BlockQ8_0, BlockQ8_0R4, LowFour};
    use std::arch::x86_64::*;

    /// Does this processor run them? AVX-512 with VNNI and VBMI: Intel from Ice Lake, AMD from
    /// Zen 4. VBMI leaves out Skylake-X and Cascade Lake, whose clock drops under 512-bit
    /// multiplies. A/B `SWARMLLM_REPACK_AVX512=0`.
    pub(super) fn here() -> bool {
        static HERE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HERE.get_or_init(|| {
            std::env::var("SWARMLLM_REPACK_AVX512").map_or(true, |v| v != "0")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vbmi")
        })
    }

    /// Does this processor do a 512-bit multiply in two halves (Zen 4)? Of those with BF16 it alone
    /// has no AVX-VNNI: Zen 5 and Intel from Sapphire Rapids have both, Ice Lake neither.
    pub(super) fn halved() -> bool {
        static HALVED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HALVED.get_or_init(|| is_x86_feature_detected!("avx512bf16") && !is_x86_feature_detected!("avxvnni"))
    }

    /// Do `m` activation rows meet two groups a pass here? A prompt's do: its passes find the two
    /// groups in the cache, and the arithmetic is what they wait for. A guess check's few rows wait
    /// for the weight, and two streams of it a core read slower: 2-4 rows against 400 MB of weights,
    /// one thread, 0.66-0.90x on Zen 4 and 0.66-0.86x on Zen 5, whose 4-8 rows gain 1.06-1.39x where
    /// the thread fetches ahead ([`super::set_weight_prefetch`]).
    pub(super) fn two_groups(m: usize) -> bool {
        here() && (m > super::ROWS_A_PASS || (m >= 4 && !halved() && super::weight_prefetch() != 0))
    }

    /// `[a | b]`, `a` in the low half.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn both(a: __m256, b: __m256) -> __m512 {
        _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(_mm512_castps256_ps512(a)), _mm256_castps_pd(b)))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn both_i(a: __m256i, b: __m256i) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
    }

    /// Each argument's halves summed: `a`'s in the low half, `b`'s in the high one.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn folded(a: __m512i, b: __m512i) -> __m512i {
        _mm512_add_epi32(_mm512_shuffle_i64x2::<0x44>(a, b), _mm512_shuffle_i64x2::<0xee>(a, b))
    }

    /// Thirty-two of an activation row's values, from `y`, in both halves, as the quants meet them: the first
    /// four of each sixteen beside the low half and the next four beside the high one, then the
    /// third and the last.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn values(y: *const i8) -> (__m512i, __m512i) {
        const fn lanes(low: u8, high: u8) -> [u8; 64] {
            let mut c = [0; 64];
            let mut i = 0;
            while i < 64 {
                c[i] = 4 * (if i < 32 { low } else { high }) + (i % 4) as u8;
                i += 1;
            }
            c
        }
        static FIRST: [u8; 64] = lanes(0, 1);
        static LAST: [u8; 64] = lanes(2, 3);
        let y = _mm512_broadcast_i64x4(_mm256_loadu_si256(y as *const __m256i));
        (
            _mm512_shuffle_epi8(y, _mm512_loadu_si512(FIRST.as_ptr() as *const __m512i)),
            _mm512_shuffle_epi8(y, _mm512_loadu_si512(LAST.as_ptr() as *const __m512i)),
        )
    }

    /// Group `ib`'s quants, sixteen to a weight row in each of the two.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn quants_low_four<B: LowFour>(b: &B, ib: usize) -> (__m512i, __m512i) {
        let mf = _mm512_set1_epi8(0xf);
        let bits = _mm512_loadu_si512((b.low().qs.as_ptr() as *const __m512i).add(ib));
        let (q0, q1) = (_mm512_and_si512(bits, mf), _mm512_and_si512(_mm512_srli_epi16::<4>(bits), mf));
        if !B::HIGH {
            return (q0, q1);
        }
        // Each quant's fifth bit, as 16.
        let m10 = _mm512_set1_epi8(0x10);
        let h128 = _mm_loadu_si128(b.high().as_ptr().add(16 * ib) as *const __m128i);
        let h = _mm256_set_m128i(h128, _mm_slli_epi16::<4>(h128));
        let h = both_i(h, _mm256_srli_epi16::<2>(h));
        (
            _mm512_or_si512(q0, _mm512_and_si512(m10, h)),
            _mm512_or_si512(q1, _mm512_and_si512(m10, _mm512_srli_epi16::<1>(h))),
        )
    }

    /// Four weight rows' scales, each beside its row's two pair sums.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn scales_low_four(h: u32) -> __m512i {
        let h = _mm_set1_epi32(h as i32);
        _mm512_broadcast_i32x4(_mm_cvtepu8_epi16(_mm_unpacklo_epi8(h, h)))
    }

    /// [`super::avx2::dot`] on two groups in one pass.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_pair_low_four<const NY: usize, B: LowFour>(
        x: [&[B]; 2],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 2],
    ) {
        let mut acc = [_mm512_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ibl, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            if ahead != 0 {
                prefetch_block(a, ahead);
                prefetch_block(b, ahead);
            }
            let (mut ha, mut hb) = ([0u32; 8], [0u32; 8]);
            let Head { d4: da, mins: ma } = head(a.low(), &mut ha);
            let Head { d4: db, mins: mb } = head(b.low(), &mut hb);
            let mins: [__m512; 4] = [both(ma[0], mb[0]), both(ma[1], mb[1]), both(ma[2], mb[2]), both(ma[3], mb[3])];
            for iy in 0..NY {
                let s = _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(_mm256_loadu_ps(sums[iy][ibl].as_ptr()))));
                acc[iy] = _mm512_fmadd_ps(mins[0], _mm512_shuffle_ps::<0x00>(s, s), acc[iy]);
                acc[iy] = _mm512_fmadd_ps(mins[1], _mm512_shuffle_ps::<0x55>(s, s), acc[iy]);
                acc[iy] = _mm512_fmadd_ps(mins[2], _mm512_shuffle_ps::<0xaa>(s, s), acc[iy]);
                acc[iy] = _mm512_fmadd_ps(mins[3], _mm512_shuffle_ps::<0xff>(s, s), acc[iy]);
            }
            let mut ia = [_mm512_setzero_si512(); NY];
            let mut ib2 = [_mm512_setzero_si512(); NY];
            for ib in 0..8 {
                let (a0, a1) = quants_low_four(a, ib);
                let (b0, b1) = quants_low_four(b, ib);
                let (sa, sb) = (scales_low_four(ha[ib]), scales_low_four(hb[ib]));
                for iy in 0..NY {
                    let (y0, y1) = values(ys[iy][ibl].qs.as_ptr().add(32 * ib));
                    // Four products of quants 0..15 (Q5_K: 0..31) by -128..127 per 16-bit lane
                    // stay inside ±7,680 (±15,872): no saturation.
                    let pa = _mm512_add_epi16(_mm512_maddubs_epi16(a0, y0), _mm512_maddubs_epi16(a1, y1));
                    let pb = _mm512_add_epi16(_mm512_maddubs_epi16(b0, y0), _mm512_maddubs_epi16(b1, y1));
                    ia[iy] = _mm512_dpwssd_epi32(ia[iy], sa, pa);
                    ib2[iy] = _mm512_dpwssd_epi32(ib2[iy], sb, pb);
                }
            }
            let d4 = both(da, db);
            for iy in 0..NY {
                let d8 = _mm512_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, d8), _mm512_cvtepi32_ps(folded(ia[iy], ib2[iy])), acc[iy]);
            }
        }
        finish::<NY>(&acc, out);
    }

    /// Four 128-bit pieces side by side.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn four(p: [*const u8; 4]) -> __m512i {
        let v = _mm512_castsi128_si512(_mm_loadu_si128(p[0] as *const __m128i));
        let v = _mm512_inserti32x4::<1>(v, _mm_loadu_si128(p[1] as *const __m128i));
        let v = _mm512_inserti32x4::<2>(v, _mm_loadu_si128(p[2] as *const __m128i));
        _mm512_inserti32x4::<3>(v, _mm_loadu_si128(p[3] as *const __m128i))
    }

    /// The low halves of four side by side, or the high ones.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn halves<const HIGH: bool>(v: [__m256; 4]) -> __m512 {
        if HIGH {
            both(_mm256_permute2f128_ps::<0x31>(v[0], v[1]), _mm256_permute2f128_ps::<0x31>(v[2], v[3]))
        } else {
            both(_mm256_permute2f128_ps::<0x20>(v[0], v[1]), _mm256_permute2f128_ps::<0x20>(v[2], v[3]))
        }
    }

    /// [`super::avx2::dot_pair_by_lanes`] on FOUR groups: a register holds the same four quants of
    /// sixteen weight rows, and one `vpdpbusd` with the activation's four bytes broadcast from
    /// memory multiplies and sums them. 10 instructions a 32-weight step and activation row for
    /// sixteen weight rows, where [`dot_pair_low_four`] takes 10 for eight.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_four_by_lanes<const NY: usize, B: LowFour>(
        x: [&[B]; 4],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[[f32; 4]; NY]; 4],
    ) {
        let mf = _mm512_set1_epi8(0xf);
        let m10 = _mm512_set1_epi8(0x10);
        let mut acc = [[_mm512_setzero_ps(); 2]; NY];
        let ahead = super::weight_prefetch();
        for ibl in 0..x[0].len() {
            let b: [&B; 4] = std::array::from_fn(|g| x[g].get_unchecked(ibl));
            if ahead != 0 {
                b.iter().for_each(|b| prefetch_block(*b, ahead));
            }
            let mut hd = [[0u32; 8]; 4];
            let [h0, h1, h2, h3] = &mut hd;
            let heads = [head(b[0].low(), h0), head(b[1].low(), h1), head(b[2].low(), h2), head(b[3].low(), h3)];
            let d4 = halves::<false>([heads[0].d4, heads[1].d4, heads[2].d4, heads[3].d4]);
            for i in 0..4 {
                let m = [heads[0].mins[i], heads[1].mins[i], heads[2].mins[i], heads[3].mins[i]];
                let (first, last) = (halves::<false>(m), halves::<true>(m));
                for iy in 0..NY {
                    let s = sums[iy].get_unchecked(ibl);
                    acc[iy][0] = _mm512_fmadd_ps(first, _mm512_set1_ps(s[i]), acc[iy][0]);
                    acc[iy][1] = _mm512_fmadd_ps(last, _mm512_set1_ps(s[i + 4]), acc[iy][1]);
                }
            }
            let mut isum = [[_mm512_setzero_si512(); 2]; NY];
            let q: [*const u8; 4] = [b[0].low().qs.as_ptr(), b[1].low().qs.as_ptr(), b[2].low().qs.as_ptr(), b[3].low().qs.as_ptr()];
            let hq: [*const u8; 4] = [b[0].high().as_ptr(), b[1].high().as_ptr(), b[2].high().as_ptr(), b[3].high().as_ptr()];
            let y: [*const i32; NY] = std::array::from_fn(|iy| ys[iy].get_unchecked(ibl).qs.as_ptr() as *const i32);
            for ib in 0..8 {
                // A weight row's scale in the low half of its lane, 0 in the high one.
                let h = _mm_set_epi32(hd[3][ib] as i32, hd[2][ib] as i32, hd[1][ib] as i32, hd[0][ib] as i32);
                let scales = _mm512_cvtepu8_epi32(h);
                for half in 0..2 {
                    let mut t = [_mm512_setzero_si512(); NY];
                    for w in 0..2 {
                        let at = 64 * ib + 32 * w + 16 * half;
                        let bits = four([q[0].add(at), q[1].add(at), q[2].add(at), q[3].add(at)]);
                        let mut q0 = _mm512_and_si512(bits, mf);
                        let mut q1 = _mm512_and_si512(_mm512_srli_epi16::<4>(bits), mf);
                        if B::HIGH {
                            let at = 16 * ib;
                            let h = four([hq[0].add(at), hq[1].add(at), hq[2].add(at), hq[3].add(at)]);
                            let h = if half == 0 { _mm512_slli_epi16::<4>(h) } else { h };
                            let h = if w == 0 { h } else { _mm512_srli_epi16::<2>(h) };
                            q0 = _mm512_or_si512(q0, _mm512_and_si512(m10, h));
                            q1 = _mm512_or_si512(q1, _mm512_and_si512(m10, _mm512_srli_epi16::<1>(h)));
                        }
                        let step = 8 * ib + 4 * half + w;
                        for iy in 0..NY {
                            t[iy] = _mm512_dpbusd_epi32(t[iy], q0, _mm512_set1_epi32(y[iy].add(step).read_unaligned()));
                            t[iy] = _mm512_dpbusd_epi32(t[iy], q1, _mm512_set1_epi32(y[iy].add(step + 2).read_unaligned()));
                        }
                    }
                    for iy in 0..NY {
                        isum[iy][half] = if B::HIGH {
                            // Sixteen products reach ±63,488.
                            _mm512_add_epi32(isum[iy][half], _mm512_mullo_epi32(t[iy], scales))
                        } else {
                            // Sixteen products of quants 0..15 stay inside ±30,720, a signed 16 bits.
                            _mm512_dpwssd_epi32(isum[iy][half], t[iy], scales)
                        };
                    }
                }
            }
            for iy in 0..NY {
                let d = _mm512_mul_ps(d4, _mm512_set1_ps(ys[iy].get_unchecked(ibl).d));
                for half in 0..2 {
                    acc[iy][half] = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(isum[iy][half]), acc[iy][half]);
                }
            }
        }
        for iy in 0..NY {
            let s = _mm512_add_ps(acc[iy][0], acc[iy][1]);
            _mm_storeu_ps(out[0][iy].as_mut_ptr(), _mm512_extractf32x4_ps::<0>(s));
            _mm_storeu_ps(out[1][iy].as_mut_ptr(), _mm512_extractf32x4_ps::<1>(s));
            _mm_storeu_ps(out[2][iy].as_mut_ptr(), _mm512_extractf32x4_ps::<2>(s));
            _mm_storeu_ps(out[3][iy].as_mut_ptr(), _mm512_extractf32x4_ps::<3>(s));
        }
    }

    /// Q6_K's group `ib`: its quants (0..63), sixteen to a weight row in each of the two.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn quants_q6k(b: &BlockQ6KR4, ib: usize) -> (__m512i, __m512i) {
        let m4 = _mm512_set1_epi8(0xf);
        let m3 = _mm512_set1_epi8(0x30);
        let bits = _mm512_loadu_si512((b.ql.as_ptr() as *const __m512i).add(ib));
        let h = _mm256_loadu_si256((b.qh.as_ptr() as *const __m256i).add(ib));
        let h = both_i(_mm256_slli_epi16::<4>(h), h);
        (
            _mm512_or_si512(_mm512_and_si512(bits, m4), _mm512_and_si512(m3, h)),
            _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(bits), m4),
                _mm512_and_si512(m3, _mm512_srli_epi16::<2>(h)),
            ),
        )
    }

    /// [`super::avx2::dot_q6k`] on two groups in one pass.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_pair_q6k<const NY: usize>(x: [&[BlockQ6KR4]; 2], ys: [&[BlockQ8K]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        let mut acc = [_mm512_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ibl, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            if ahead != 0 {
                prefetch_block(a, ahead);
                prefetch_block(b, ahead);
            }
            let twice = |b: &BlockQ6KR4| {
                let dl = _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i));
                _mm256_set_m128(dl, dl)
            };
            let d4 = both(twice(a), twice(b));
            let min = _mm512_mul_ps(d4, _mm512_set1_ps(-32.0));
            let (sa, sb) = (super::avx2::scales_by_sixteens(&a.scales), super::avx2::scales_by_sixteens(&b.scales));
            let s = [both_i(sa[0], sb[0]), both_i(sa[1], sb[1]), both_i(sa[2], sb[2]), both_i(sa[3], sb[3])];
            for iy in 0..NY {
                let y = _mm512_broadcast_i64x4(_mm256_loadu_si256(ys[iy][ibl].bsums.as_ptr() as *const __m256i));
                let mut sumi = _mm512_madd_epi16(s[0], _mm512_shuffle_epi32::<0x00>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[1], _mm512_shuffle_epi32::<0x55>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[2], _mm512_shuffle_epi32::<0xaa>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[3], _mm512_shuffle_epi32::<0xff>(y));
                let d8 = _mm512_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(min, d8), _mm512_cvtepi32_ps(sumi), acc[iy]);
            }
            for ib in 0..8 {
                let eight = |b: &BlockQ6KR4| _mm256_cvtepi8_epi32(_mm_loadl_epi64(b.scales.as_ptr().add(8 * ib) as *const __m128i));
                let scales = _mm512_mul_ps(d4, _mm512_cvtepi32_ps(both_i(eight(a), eight(b))));
                let (a0, a1) = quants_q6k(a, ib);
                let (b0, b1) = quants_q6k(b, ib);
                for iy in 0..NY {
                    let (y0, y1) = values(ys[iy][ibl].qs.as_ptr().add(32 * ib));
                    let zero = _mm512_setzero_si512();
                    let ia = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, a0, y0), a1, y1);
                    let ib = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, b0, y0), b1, y1);
                    let d8 = _mm512_set1_ps(ys[iy][ibl].d);
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(scales, d8), _mm512_cvtepi32_ps(folded(ia, ib)), acc[iy]);
                }
            }
        }
        finish::<NY>(&acc, out);
    }

    /// A block whose quants keep two bits each in `qs`, four weights to a byte: Q2_K, and Q3_K with
    /// a third bit in `qh`.
    pub(super) trait LowTwo: Copy {
        /// Do the quants have a third bit, and does what the activation's sums come to join the
        /// quants' sum as an integer (Q3_K), or is it `-dmin` times theirs (Q2_K)?
        const THIRD_BIT: bool;
        /// SAFETY: AVX2 and F16C.
        unsafe fn head(&self, scales: &mut [i8; 64]) -> HeadTwo;
        fn qs(&self) -> &[u8; 256];
        fn qh(&self) -> &[u8; 128];
    }

    impl LowTwo for BlockQ2KR4 {
        const THIRD_BIT: bool = false;
        #[inline(always)]
        unsafe fn head(&self, scales: &mut [i8; 64]) -> HeadTwo {
            head_q2k(self, scales)
        }
        #[inline(always)]
        fn qs(&self) -> &[u8; 256] {
            &self.qs
        }
        #[inline(always)]
        fn qh(&self) -> &[u8; 128] {
            unreachable!("Q2_K has no third bit")
        }
    }

    impl LowTwo for BlockQ3KR4 {
        const THIRD_BIT: bool = true;
        #[inline(always)]
        unsafe fn head(&self, scales: &mut [i8; 64]) -> HeadTwo {
            head_q3k(self, scales)
        }
        #[inline(always)]
        fn qs(&self) -> &[u8; 256] {
            &self.qs
        }
        #[inline(always)]
        fn qh(&self) -> &[u8; 128] {
            &self.qh
        }
    }

    /// Group `g`'s quants, sixteen to a weight row in each of the two.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn quants_low_two<B: LowTwo>(b: &B, g: usize) -> (__m512i, __m512i) {
        let m3 = _mm512_set1_epi8(0x03);
        let bits = _mm256_loadu_si256((b.qs().as_ptr() as *const __m256i).add(g));
        let bits = both_i(bits, _mm256_srli_epi16::<2>(bits));
        let (q0, q1) = (_mm512_and_si512(bits, m3), _mm512_and_si512(_mm512_srli_epi16::<4>(bits), m3));
        if !B::THIRD_BIT {
            return (q0, q1);
        }
        let m4 = _mm512_set1_epi8(0x04);
        let h128 = _mm_loadu_si128((b.qh().as_ptr() as *const __m128i).add(g));
        let h = _mm256_set_m128i(h128, _mm_slli_epi16::<4>(h128));
        let h = both_i(_mm256_srli_epi16::<2>(h), _mm256_srli_epi16::<3>(h));
        (
            _mm512_or_si512(q0, _mm512_and_si512(m4, h)),
            _mm512_or_si512(q1, _mm512_and_si512(m4, _mm512_srli_epi16::<2>(h))),
        )
    }

    /// Group `g`'s eight scales, each beside its row's two pair sums.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn scales_low_two(scales: &[i8; 64], g: usize) -> __m512i {
        static TWICE: [u8; 32] =
            [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13, 0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13];
        let wide = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scales.as_ptr().add(8 * g) as *const __m128i));
        _mm512_broadcast_i64x4(_mm256_shuffle_epi8(wide, _mm256_loadu_si256(TWICE.as_ptr() as *const __m256i)))
    }

    /// [`super::avx2::dot_q2k`] and [`super::avx2::dot_q3k`] on two groups in one pass.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_pair_low_two<const NY: usize, B: LowTwo>(x: [&[B]; 2], ys: [&[BlockQ8K]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        let mut acc = [_mm512_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ibl, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            if ahead != 0 {
                prefetch_block(a, ahead);
                prefetch_block(b, ahead);
            }
            let (mut wa, mut wb) = ([0i8; 64], [0i8; 64]);
            let (ha, hb) = (a.head(&mut wa), b.head(&mut wb));
            let (sa, sb) = (&ha.by_sixteens, &hb.by_sixteens);
            let s = [both_i(sa[0], sb[0]), both_i(sa[1], sb[1]), both_i(sa[2], sb[2]), both_i(sa[3], sb[3])];
            let minus = both(ha.minus, hb.minus);
            // What the sums per 16 come to, where it joins the quants' sum (Q3_K).
            let mut first = [_mm512_setzero_si512(); NY];
            for iy in 0..NY {
                let y = _mm512_broadcast_i64x4(_mm256_loadu_si256(ys[iy][ibl].bsums.as_ptr() as *const __m256i));
                let mut sumi = _mm512_madd_epi16(s[0], _mm512_shuffle_epi32::<0x00>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[1], _mm512_shuffle_epi32::<0x55>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[2], _mm512_shuffle_epi32::<0xaa>(y));
                sumi = _mm512_dpwssd_epi32(sumi, s[3], _mm512_shuffle_epi32::<0xff>(y));
                if B::THIRD_BIT {
                    first[iy] = sumi;
                } else {
                    let d8 = _mm512_set1_ps(ys[iy][ibl].d);
                    acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(minus, d8), _mm512_cvtepi32_ps(sumi), acc[iy]);
                }
            }
            let mut ia = [_mm512_setzero_si512(); NY];
            let mut ib = [_mm512_setzero_si512(); NY];
            for g in 0..8 {
                let (a0, a1) = quants_low_two(a, g);
                let (b0, b1) = quants_low_two(b, g);
                let (sa, sb) = (scales_low_two(&wa, g), scales_low_two(&wb, g));
                for iy in 0..NY {
                    let (y0, y1) = values(ys[iy][ibl].qs.as_ptr().add(32 * g));
                    // Four products of quants 0..7 by -128..127 per 16-bit lane: inside ±3,584.
                    let pa = _mm512_add_epi16(_mm512_maddubs_epi16(a0, y0), _mm512_maddubs_epi16(a1, y1));
                    let pb = _mm512_add_epi16(_mm512_maddubs_epi16(b0, y0), _mm512_maddubs_epi16(b1, y1));
                    ia[iy] = _mm512_dpwssd_epi32(ia[iy], sa, pa);
                    ib[iy] = _mm512_dpwssd_epi32(ib[iy], sb, pb);
                }
            }
            let d4 = both(ha.d4, hb.d4);
            for iy in 0..NY {
                let mut sumi = folded(ia[iy], ib[iy]);
                if B::THIRD_BIT {
                    sumi = _mm512_add_epi32(sumi, first[iy]);
                }
                let d8 = _mm512_set1_ps(ys[iy][ibl].d);
                acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d4, d8), _mm512_cvtepi32_ps(sumi), acc[iy]);
            }
        }
        finish::<NY>(&acc, out);
    }

    /// [`super::avx2::dot_pair_q80`] at 512 bits. The instruction takes one side unsigned, so the
    /// weights go in 128 higher and 128 times the activation's sum comes off, once for both groups.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_pair_q80<const NY: usize>(x: [&[BlockQ8_0R4]; 2], ys: [&[BlockQ8_0]; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        let high = _mm512_set1_epi8(-128);
        let zero = _mm512_setzero_si512();
        let mut acc = [_mm256_setzero_ps(); NY];
        let ahead = super::weight_prefetch();
        for (ib, (a, b)) in x[0].iter().zip(x[1]).enumerate() {
            if ahead != 0 {
                prefetch_block(a, ahead);
                prefetch_block(b, ahead);
            }
            let dx = _mm256_cvtph_ps(_mm_unpacklo_epi64(
                _mm_loadl_epi64(a.d.as_ptr() as *const __m128i),
                _mm_loadl_epi64(b.d.as_ptr() as *const __m128i),
            ));
            let raised = |w: &BlockQ8_0R4, j: usize| _mm512_xor_si512(_mm512_loadu_si512((w.qs.as_ptr() as *const __m512i).add(j)), high);
            let (a0, a1, b0, b1) = (raised(a, 0), raised(a, 1), raised(b, 0), raised(b, 1));
            for iy in 0..NY {
                let y = &ys[iy][ib];
                let (y0, y1) = values(y.qs.as_ptr());
                let off = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, high, y0), high, y1));
                let sa = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(off, a0, y0), a1, y1);
                let sb = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(off, b0, y0), b1, y1);
                // Each group's four quarters summed, group 0's in the low lanes.
                let halves = folded(sa, sb);
                let s8 = _mm256_add_epi32(
                    _mm512_castsi512_si256(_mm512_shuffle_i64x2::<0x08>(halves, halves)),
                    _mm512_castsi512_si256(_mm512_shuffle_i64x2::<0x0d>(halves, halves)),
                );
                let d = _mm256_mul_ps(dx, _mm256_set1_ps(y.d.to_f32()));
                acc[iy] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s8), acc[iy]);
            }
        }
        for iy in 0..NY {
            _mm_storeu_ps(out[0][iy].as_mut_ptr(), _mm256_castps256_ps128(acc[iy]));
            _mm_storeu_ps(out[1][iy].as_mut_ptr(), _mm256_extractf128_ps(acc[iy], 1));
        }
    }

    /// Each group's accumulator folded as [`super::avx2`] folds its own.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn finish<const NY: usize>(acc: &[__m512; NY], out: &mut [[[f32; 4]; NY]; 2]) {
        for iy in 0..NY {
            let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(acc[iy])));
            for (group, v) in [_mm512_castps512_ps256(acc[iy]), high].into_iter().enumerate() {
                let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                _mm_storeu_ps(out[group][iy].as_mut_ptr(), s);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
mod neon {
    use super::super::neon::smmla;
    use super::{BlockPtq1_0R4, BlockQ2KR4, BlockQ3KR4, BlockQ4KR4, BlockQ6KR4, BlockQ8K, BlockQ8Ternary, BlockQ8_0, BlockQ8_0R4, LowFour, QK_K};
    use rayon::prelude::*;
    use std::arch::aarch64::*;

    /// `SDOT` by lane: each 4-byte lane of `a` (one weight row's four quants) dotted with
    /// bytes `4 * LANE..4 * LANE + 4` of `b`, added to `acc`. ARM `vdotq_laneq_s32`, written as
    /// `asm!` for the reason `neon::vdotq_s32` is (the intrinsic is stable only from Rust 1.98).
    #[inline(always)]
    pub(super) unsafe fn sdot_lane<const LANE: i32>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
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

    /// ik_llama.cpp `mul_mat_q8_0_r8_q8_0` (`iqk_gemm_legacy_quants.cpp:4981`) at four rows, over
    /// the AVX2 kernel's bytes: each 16-byte half-line by `SDOT` lane against the activation's
    /// first or last 16 bytes, the integer sum exact, then one multiply and one fused
    /// multiply-add a block — the same at every `NY`.
    #[inline(always)]
    pub(super) unsafe fn dot_q80<const NY: usize>(x: &[BlockQ8_0R4], ys: [&[BlockQ8_0]; NY], out: &mut [[f32; 4]; NY]) {
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ib, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let dx = vld1q_f32(d.as_ptr());
            let q = b.qs.as_ptr();
            let w: [int8x16_t; 8] = std::array::from_fn(|c| vld1q_s8(q.add(16 * c)));
            for iy in 0..NY {
                let y = &ys[iy][ib];
                let lo = vld1q_s8(y.qs.as_ptr());
                let hi = vld1q_s8(y.qs.as_ptr().add(16));
                let mut s = vdupq_n_s32(0);
                s = sdot_lane::<0>(s, w[0], lo);
                s = sdot_lane::<0>(s, w[1], hi);
                s = sdot_lane::<1>(s, w[2], lo);
                s = sdot_lane::<1>(s, w[3], hi);
                s = sdot_lane::<2>(s, w[4], lo);
                s = sdot_lane::<2>(s, w[5], hi);
                s = sdot_lane::<3>(s, w[6], lo);
                s = sdot_lane::<3>(s, w[7], hi);
                acc[iy] = vfmaq_f32(acc[iy], vmulq_n_f32(dx, y.d.to_f32()), vcvtq_f32_s32(s));
            }
        }
        for iy in 0..NY {
            vst1q_f32(out[iy].as_mut_ptr(), acc[iy]);
        }
    }

    /// Four rows of ternary weights at two bits (the module doc): 16 bytes hold what 16
    /// activations meet of each row, a field of two bits for every four of them.
    ///
    /// One row masks its fields where they lie, so that their products come out 4, 16 times too
    /// large in sums of their own, shifted once a block: three instructions in place of five for
    /// every 64 weights. Several rows share the fields, and one sum each leaves them registers.
    /// Whole numbers either way, so every `NY` gives the same bits.
    #[inline(always)]
    pub(super) unsafe fn dot_ptq<const NY: usize>(x: &[BlockPtq1_0R4], ys: [&[BlockQ8Ternary]; NY], out: &mut [[f32; 4]; NY]) {
        let (zero, low) = (vdupq_n_s32(0), vdupq_n_u8(0x03));
        let s8 = |v: uint8x16_t| vreinterpretq_s8_u8(v);
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ib, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let d = vld1q_f32(d.as_ptr());
            let sixteen = |c: usize| vld1q_u8(b.qs.as_ptr().add(16 * c));
            let mut s = [zero; NY];
            if NY == 1 {
                let (fours, sixteens) = (vdupq_n_u8(0x0C), vdupq_n_u8(0x30));
                let y = &ys[0][ib];
                let [mut ones, mut by_4, mut by_16] = [zero; 3];
                for c in 0..8 {
                    let (w, y) = (sixteen(c), vld1q_s8(y.qs.as_ptr().add(16 * c)));
                    ones = sdot_lane::<0>(ones, s8(vandq_u8(w, low)), y);
                    by_4 = sdot_lane::<1>(by_4, s8(vandq_u8(w, fours)), y);
                    by_16 = sdot_lane::<2>(by_16, s8(vandq_u8(w, sixteens)), y);
                    // The top field would read as a sign.
                    ones = sdot_lane::<3>(ones, s8(vshrq_n_u8::<6>(w)), y);
                }
                s[0] = vsraq_n_s32::<4>(vsraq_n_s32::<2>(ones, by_4), by_16);
            } else {
                for c in 0..8 {
                    let w = sixteen(c);
                    let w = [
                        s8(vandq_u8(w, low)),
                        s8(vandq_u8(vshrq_n_u8::<2>(w), low)),
                        s8(vandq_u8(vshrq_n_u8::<4>(w), low)),
                        s8(vshrq_n_u8::<6>(w)),
                    ];
                    for (s, ys) in s.iter_mut().zip(ys) {
                        let y = vld1q_s8(ys[ib].qs.as_ptr().add(16 * c));
                        *s = sdot_lane::<0>(*s, w[0], y);
                        *s = sdot_lane::<1>(*s, w[1], y);
                        *s = sdot_lane::<2>(*s, w[2], y);
                        *s = sdot_lane::<3>(*s, w[3], y);
                    }
                }
            }
            for iy in 0..NY {
                let y = &ys[iy][ib];
                // The fields are the weights plus one.
                let sum = vsubq_s32(s[iy], vdupq_n_s32(y.sum));
                acc[iy] = vfmaq_f32(acc[iy], vmulq_n_f32(d, y.d), vcvtq_f32_s32(sum));
            }
        }
        for iy in 0..NY {
            vst1q_f32(out[iy].as_mut_ptr(), acc[iy]);
        }
    }

    /// `-dmin · min` of the four rows (`m4` = `-dmin`) for groups `4 * is..4 * is + 4`.
    #[inline(always)]
    unsafe fn mins_low_four(b: &BlockQ4KR4, m4: float32x4_t, is: usize) -> [float32x4_t; 4] {
        let sl = vld1q_u8(b.scales_l.as_ptr().add(16 * is));
        let sh = vld1q_u8(b.scales_h.as_ptr());
        let top = if is == 0 { vshlq_n_u8(sh, 2) } else { vshrq_n_u8(sh, 2) };
        let m = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(sl, 4), vandq_u8(top, vdupq_n_u8(0x30))));
        widened(m).map(|v| vmulq_f32(m4, vcvtq_f32_s32(v)))
    }

    /// The four rows' 6-bit scales for groups `4 * is..4 * is + 4`.
    #[inline(always)]
    unsafe fn scales_low_four(b: &BlockQ4KR4, is: usize) -> [int32x4_t; 4] {
        let sl = vld1q_u8(b.scales_l.as_ptr().add(16 * is));
        let sh = vld1q_u8(b.scales_h.as_ptr());
        let top = if is == 0 { vshlq_n_u8(sh, 4) } else { sh };
        widened(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(sl, vdupq_n_u8(0xf)), vandq_u8(top, vdupq_n_u8(0x30)))))
    }

    /// Sixteen signed bytes as four vectors of 32-bit values.
    #[inline(always)]
    unsafe fn widened(v: int8x16_t) -> [int32x4_t; 4] {
        let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_s8(vget_high_s8(v)));
        [
            vmovl_s16(vget_low_s16(lo)),
            vmovl_s16(vget_high_s16(lo)),
            vmovl_s16(vget_low_s16(hi)),
            vmovl_s16(vget_high_s16(hi)),
        ]
    }

    /// Group `g`'s quants (ik_llama.cpp `prepare_q4_k_quants`): weights 0-3, 16-19, 4-7, 20-23,
    /// 8-11, 24-27, 12-15, 28-31, four rows each.
    #[inline(always)]
    unsafe fn quants_low_four<B: LowFour>(bb: &B, g: usize) -> [int8x16_t; 8] {
        let mf = vdupq_n_u8(0xf);
        let m10 = vdupq_n_u8(0x10);
        let q = bb.low().qs.as_ptr().add(64 * g);
        let bits = [vld1q_u8(q), vld1q_u8(q.add(16)), vld1q_u8(q.add(32)), vld1q_u8(q.add(48))];
        let mut ux = [
            vandq_u8(bits[0], mf),
            vandq_u8(bits[1], mf),
            vandq_u8(bits[2], mf),
            vandq_u8(bits[3], mf),
            vshrq_n_u8(bits[0], 4),
            vshrq_n_u8(bits[1], 4),
            vshrq_n_u8(bits[2], 4),
            vshrq_n_u8(bits[3], 4),
        ];
        if B::HIGH {
            // Each quant's fifth bit as 16: weights 0, 16, 4, 20, 8, 24, 12, 28 take
            // bits 0, 4, 2, 6, 1, 5, 3, 7 ([`super::HIGH_BIT`]).
            let h = vld1q_u8(bb.high().as_ptr().add(16 * g));
            ux[0] = vorrq_u8(ux[0], vandq_u8(vshlq_n_u8(h, 4), m10));
            ux[1] = vorrq_u8(ux[1], vandq_u8(h, m10));
            ux[2] = vorrq_u8(ux[2], vandq_u8(vshlq_n_u8(h, 2), m10));
            ux[3] = vorrq_u8(ux[3], vandq_u8(vshrq_n_u8(h, 2), m10));
            ux[4] = vorrq_u8(ux[4], vandq_u8(vshlq_n_u8(h, 3), m10));
            ux[5] = vorrq_u8(ux[5], vandq_u8(vshrq_n_u8(h, 1), m10));
            ux[6] = vorrq_u8(ux[6], vandq_u8(vshlq_n_u8(h, 1), m10));
            ux[7] = vorrq_u8(ux[7], vandq_u8(vshrq_n_u8(h, 3), m10));
        }
        ux.map(|v| vreinterpretq_s8_u8(v))
    }

    /// Two activation rows' block for `SMMLA`: their quants eight and eight in turn, both
    /// scales, and both rows' [`super::block_sums`] (zeros for a kind that reads none).
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    struct ActPair {
        qs: [i8; 2 * QK_K],
        d: [f32; 2],
        sums: [[f32; 8]; 2],
    }

    /// An activation in pairs of rows, for the kernels that multiply two rows an instruction
    /// (ARM's i8mm: Apple M2 and later, Neoverse V1 / N2, Snapdragon X). In [`super::Repacked`]'s
    /// blocks of rows, each block's pairs side by side: a weight block is unpacked once and
    /// meets every row of the block of rows, where [`dot`] unpacks it again every eight.
    pub struct Paired {
        blocks: Vec<ActPair>,
        kb: usize,
        row_block: usize,
    }

    impl Paired {
        /// The rows a block of rows holds, all but the last.
        pub(super) fn row_block(&self) -> usize {
            self.row_block
        }

        /// `ys` (`m` rows of `kb` blocks) in pairs, an odd last row left out; `None` where the
        /// processor has no i8mm, or below the `fewest` rows that repay the pairing. A/B `SWARMLLM_REPACK_I8MM=0`: SDOT, as
        /// before 2026-12-28 (the same bits either way).
        pub(super) fn of(ys: &[BlockQ8K], sums: &[[f32; 8]], m: usize, kb: usize, row_block: usize, fewest: usize) -> Option<Self> {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let on = *ON.get_or_init(|| {
                std::arch::is_aarch64_feature_detected!("i8mm")
                    && std::env::var("SWARMLLM_REPACK_I8MM").map_or(true, |v| v != "0")
            });
            if !on || m < fewest || !row_block.is_multiple_of(2) {
                return None;
            }
            let nothing = ActPair { qs: [0; 2 * QK_K], d: [0.0; 2], sums: [[0.0; 8]; 2] };
            let mut blocks = vec![nothing; m / 2 * kb];
            blocks.par_chunks_mut(row_block / 2 * kb).enumerate().for_each(|(i, chunk)| {
                let pairs = chunk.len() / kb;
                for (at, pair) in chunk.iter_mut().enumerate() {
                    let (ibl, p) = (at / pairs, at % pairs);
                    for half in 0..2 {
                        let from = (i * row_block + 2 * p + half) * kb + ibl;
                        for (to, eight) in pair.qs[8 * half..].chunks_mut(16).zip(ys[from].qs.chunks_exact(8)) {
                            to[..8].copy_from_slice(eight);
                        }
                        pair.d[half] = ys[from].d;
                        if let Some(sums) = sums.get(from) {
                            pair.sums[half] = *sums;
                        }
                    }
                }
            });
            Some(Self { blocks, kb, row_block })
        }

        /// The pairs of rows `base..base + rows`, one block of rows: `[ibl * pairs + p]`.
        fn rows(&self, base: usize, rows: usize) -> &[ActPair] {
            &self.blocks[base / 2 * self.kb..][..rows / 2 * self.kb]
        }
    }

    /// `[row 0's, row 1's]` eight weights, and rows 2 and 3's, of two four-weight vectors.
    #[inline(always)]
    unsafe fn eights(a: int8x16_t, b: int8x16_t) -> [int8x16_t; 2] {
        let (a, b) = (vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b));
        [vreinterpretq_s8_s32(vzip1q_s32(a, b)), vreinterpretq_s8_s32(vzip2q_s32(a, b))]
    }

    /// A pair's integer sums, `[row 0 · a, row 0 · b, row 1 · a, row 1 · b]` and rows 2 and 3's,
    /// scaled into its two rows' accumulators as [`dot`] does.
    #[inline(always)]
    unsafe fn add_pair(acc: &mut [float32x4_t; 2], sum: [int32x4_t; 2], d4: float32x4_t, y: &ActPair) {
        let of_a = vcvtq_f32_s32(vuzp1q_s32(sum[0], sum[1]));
        let of_b = vcvtq_f32_s32(vuzp2q_s32(sum[0], sum[1]));
        acc[0] = vfmaq_f32(acc[0], vmulq_f32(d4, vdupq_n_f32(y.d[0])), of_a);
        acc[1] = vfmaq_f32(acc[1], vmulq_f32(d4, vdupq_n_f32(y.d[1])), of_b);
    }

    /// [`dot`] on every row of `base..base + acc.len()`, two rows an instruction: the integer
    /// sums are the same numbers and the float operations the same in the same order, so the
    /// bits are [`dot`]'s. Prior art: llama.cpp's `ggml_gemm_q4_K_8x8_q8_K`
    /// (`arch/arm/repack.cpp`), over a layout of its own; here the four-row blocks are zipped
    /// as they are unpacked, once for a whole block of rows.
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn dot_pairs_low_four<B: LowFour>(x: &[B], ys: &Paired, base: usize, acc: &mut [[f32; 4]]) {
        let ys = ys.rows(base, acc.len());
        let pairs = acc.len() / 2;
        for (bb, ys) in x.iter().zip(ys.chunks_exact(pairs.max(1))) {
            let b = bb.low();
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let m4 = vmulq_f32(vld1q_f32(d.as_ptr().add(4)), vdupq_n_f32(-1.0));
            let mins = [mins_low_four(b, m4, 0), mins_low_four(b, m4, 1)];
            let scales = [scales_low_four(b, 0), scales_low_four(b, 1)];
            // A group's scale for (rows 0, 1) and (rows 2, 3), its quants eight weights at a
            // time for each of them.
            let groups: [([int32x4_t; 2], [[int8x16_t; 2]; 4]); 8] = std::array::from_fn(|g| {
                let sc = scales[g / 4][g % 4];
                let q = quants_low_four(bb, g);
                (
                    [vzip1q_s32(sc, sc), vzip2q_s32(sc, sc)],
                    [eights(q[0], q[2]), eights(q[4], q[6]), eights(q[1], q[3]), eights(q[5], q[7])],
                )
            });
            for (y, two) in ys.iter().zip(acc.chunks_exact_mut(2)) {
                let mut a = [vld1q_f32(two[0].as_ptr()), vld1q_f32(two[1].as_ptr())];
                for (a, sums) in a.iter_mut().zip(&y.sums) {
                    for (is, f) in mins.iter().enumerate() {
                        let m8 = vld1q_f32(sums.as_ptr().add(4 * is));
                        *a = vfmaq_laneq_f32::<0>(*a, f[0], m8);
                        *a = vfmaq_laneq_f32::<1>(*a, f[1], m8);
                        *a = vfmaq_laneq_f32::<2>(*a, f[2], m8);
                        *a = vfmaq_laneq_f32::<3>(*a, f[3], m8);
                    }
                }
                let mut sum = [vdupq_n_s32(0); 2];
                for (g, (scale, q)) in groups.iter().enumerate() {
                    let mut t = [vdupq_n_s32(0); 2];
                    for (e, q) in q.iter().enumerate() {
                        let y = vld1q_s8(y.qs.as_ptr().add(64 * g + 16 * e));
                        t[0] = smmla(t[0], q[0], y);
                        t[1] = smmla(t[1], q[1], y);
                    }
                    sum[0] = vmlaq_s32(sum[0], scale[0], t[0]);
                    sum[1] = vmlaq_s32(sum[1], scale[1], t[1]);
                }
                add_pair(&mut a, sum, d4, y);
                vst1q_f32(two[0].as_mut_ptr(), a[0]);
                vst1q_f32(two[1].as_mut_ptr(), a[1]);
            }
        }
    }

    /// ik_llama.cpp `mul_mat_q4_k_r4_q8_k<nrc_y>` for ARM (`iqk_gemm_kquants.cpp:3861`, with
    /// `prepare_q4_k_quants` and `interleaved_dotq`), over the same interleaved bytes as the
    /// AVX2 kernel. It has no one-row special case, so every width gives the same bits.
    #[inline(always)]
    pub(super) unsafe fn dot<const NY: usize, B: LowFour>(
        x: &[B],
        ys: [&[BlockQ8K]; NY],
        sums: [&[[f32; 8]]; NY],
        out: &mut [[f32; 4]; NY],
    ) {
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ibl, bb) in x.iter().enumerate() {
            let b = bb.low();
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let m4 = vmulq_f32(vld1q_f32(d.as_ptr().add(4)), vdupq_n_f32(-1.0));
            // The mins: -dmin · min for (group, row), against the sums per 32.
            for is in 0..2 {
                let f = mins_low_four(b, m4, is);
                for iy in 0..NY {
                    let m8 = vld1q_f32(sums[iy][ibl].as_ptr().add(4 * is));
                    acc[iy] = vfmaq_laneq_f32::<0>(acc[iy], f[0], m8);
                    acc[iy] = vfmaq_laneq_f32::<1>(acc[iy], f[1], m8);
                    acc[iy] = vfmaq_laneq_f32::<2>(acc[iy], f[2], m8);
                    acc[iy] = vfmaq_laneq_f32::<3>(acc[iy], f[3], m8);
                }
            }
            let mut isum = [vdupq_n_s32(0); NY];
            for is in 0..2 {
                for (ib, &scale) in scales_low_four(b, is).iter().enumerate() {
                    let qx = quants_low_four(bb, 4 * is + ib);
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

    /// Quants 0..63 less 32, as signed bytes.
    #[inline(always)]
    unsafe fn less_32(v: uint8x16_t) -> int8x16_t {
        vaddq_s8(vdupq_n_s8(-32), vreinterpretq_s8_u8(v))
    }

    /// Weights `16 * half..` of group `ib`: four rows' quants 0-3, 4-7, 8-11, 12-15.
    #[inline(always)]
    unsafe fn quants_q6k(b: &BlockQ6KR4, ib: usize, half: usize) -> [int8x16_t; 4] {
        let mf = vdupq_n_u8(0xf);
        let m3 = vdupq_n_u8(0x30);
        let l0 = vld1q_u8(b.ql.as_ptr().add(64 * ib + 16 * half));
        let l2 = vld1q_u8(b.ql.as_ptr().add(64 * ib + 32 + 16 * half));
        let hbits = vld1q_u8(b.qh.as_ptr().add(32 * ib + 16 * half));
        [
            less_32(vorrq_u8(vandq_u8(l0, mf), vandq_u8(m3, vshlq_n_u8(hbits, 4)))),
            less_32(vorrq_u8(vandq_u8(l2, mf), vandq_u8(m3, hbits))),
            less_32(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(m3, vshlq_n_u8(hbits, 2)))),
            less_32(vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(m3, vshrq_n_u8(hbits, 2)))),
        ]
    }

    /// [`dot_q6k`] on every row of `base..base + acc.len()`, two rows an instruction and the
    /// same bits, as [`dot_pairs_low_four`] is [`dot`].
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn dot_pairs_q6k(x: &[BlockQ6KR4], ys: &Paired, base: usize, acc: &mut [[f32; 4]]) {
        let ys = ys.rows(base, acc.len());
        let pairs = acc.len() / 2;
        for (b, ys) in x.iter().zip(ys.chunks_exact(pairs.max(1))) {
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            // Sixteen weights each: the scale and the quants, for (rows 0, 1) and (rows 2, 3).
            let halves: [([int32x4_t; 2], [[int8x16_t; 2]; 2]); 16] = std::array::from_fn(|h| {
                let sc = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8([b.scales[4 * h], b.scales[4 * h + 1], b.scales[4 * h + 2], b.scales[4 * h + 3], 0, 0, 0, 0].as_ptr()))));
                let q = quants_q6k(b, h / 2, h % 2);
                ([vzip1q_s32(sc, sc), vzip2q_s32(sc, sc)], [eights(q[0], q[1]), eights(q[2], q[3])])
            });
            for (y, two) in ys.iter().zip(acc.chunks_exact_mut(2)) {
                let mut sum = [vdupq_n_s32(0); 2];
                for (h, (scale, q)) in halves.iter().enumerate() {
                    let y0 = vld1q_s8(y.qs.as_ptr().add(32 * h));
                    let y1 = vld1q_s8(y.qs.as_ptr().add(32 * h + 16));
                    let zero = vdupq_n_s32(0);
                    sum[0] = vmlaq_s32(sum[0], scale[0], smmla(smmla(zero, q[0][0], y0), q[1][0], y1));
                    sum[1] = vmlaq_s32(sum[1], scale[1], smmla(smmla(zero, q[0][1], y0), q[1][1], y1));
                }
                let mut a = [vld1q_f32(two[0].as_ptr()), vld1q_f32(two[1].as_ptr())];
                add_pair(&mut a, sum, d4, y);
                vst1q_f32(two[0].as_mut_ptr(), a[0]);
                vst1q_f32(two[1].as_mut_ptr(), a[1]);
            }
        }
    }

    /// ik_llama.cpp `mul_mat_q6_k_r4_q8_k<nrc_y>` for ARM (`iqk_gemm_kquants.cpp:4008`, with
    /// `interleaved_dotq`), over the same interleaved bytes as the AVX2 kernel. It has no
    /// one-row special case, so every width gives the same bits.
    #[inline(always)]
    pub(super) unsafe fn dot_q6k<const NY: usize>(x: &[BlockQ6KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ibl, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let mut isum = [vdupq_n_s32(0); NY];
            for ib in 0..8 {
                let iscales = vmovl_s8(vld1_s8(b.scales.as_ptr().add(8 * ib)));
                for half in 0..2 {
                    // Weights 16 * half.. of the group: four rows' quants 0-3, 4-7, 8-11, 12-15.
                    let scale = if half == 0 {
                        vmovl_s16(vget_low_s16(iscales))
                    } else {
                        vmovl_s16(vget_high_s16(iscales))
                    };
                    let qx = quants_q6k(b, ib, half);
                    for iy in 0..NY {
                        let y = vld1q_s8(ys[iy][ibl].qs.as_ptr().add(32 * ib + 16 * half));
                        // interleaved_dotq
                        let mut sumi = vdupq_n_s32(0);
                        sumi = sdot_lane::<0>(sumi, qx[0], y);
                        sumi = sdot_lane::<1>(sumi, qx[1], y);
                        sumi = sdot_lane::<2>(sumi, qx[2], y);
                        sumi = sdot_lane::<3>(sumi, qx[3], y);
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

    /// ik_llama.cpp `mul_mat_q2_k_r4_q8_k<nrc_y>` for ARM (`iqk_gemm_kquants.cpp:3712`, with
    /// `interleaved_dotq`), over the same interleaved bytes as the AVX2 kernel. It has no
    /// one-row special case, so every width gives the same bits.
    #[inline(always)]
    pub(super) unsafe fn dot_q2k<const NY: usize>(x: &[BlockQ2KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let mf = vdupq_n_u8(0x0f);
        let m3 = vdupq_n_u8(0x03);
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ibl, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let m4 = vmulq_f32(vdupq_n_f32(-1.0), vld1q_f32(d.as_ptr().add(4)));
            let mut isum = [vdupq_n_s32(0); NY];
            for is in 0..2 {
                let sl = [vld1q_u8(b.scales.as_ptr().add(32 * is)), vld1q_u8(b.scales.as_ptr().add(32 * is + 16))];
                // The mins of sub-blocks 8 * is.. (each i16 vector: two sub-blocks' four rows).
                let m0 = vshrq_n_u8(sl[0], 4);
                let m1 = vshrq_n_u8(sl[1], 4);
                let mins = [
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(m0))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(m0))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(m1))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(m1))),
                ];
                for iy in 0..NY {
                    let bsums = vld1q_s16(ys[iy][ibl].bsums.as_ptr().add(8 * is));
                    let b8 = vget_low_s16(bsums);
                    let mut sumi = vdupq_n_s32(0);
                    sumi = vmlal_lane_s16::<0>(sumi, vget_low_s16(mins[0]), b8);
                    sumi = vmlal_lane_s16::<1>(sumi, vget_high_s16(mins[0]), b8);
                    sumi = vmlal_lane_s16::<2>(sumi, vget_low_s16(mins[1]), b8);
                    sumi = vmlal_lane_s16::<3>(sumi, vget_high_s16(mins[1]), b8);
                    let b8 = vget_high_s16(bsums);
                    sumi = vmlal_lane_s16::<0>(sumi, vget_low_s16(mins[2]), b8);
                    sumi = vmlal_lane_s16::<1>(sumi, vget_high_s16(mins[2]), b8);
                    sumi = vmlal_lane_s16::<2>(sumi, vget_low_s16(mins[3]), b8);
                    sumi = vmlal_lane_s16::<3>(sumi, vget_high_s16(mins[3]), b8);
                    acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(m4, vdupq_n_f32(ys[iy][ibl].d)), vcvtq_f32_s32(sumi));
                }
                let c0 = vandq_u8(sl[0], mf);
                let c1 = vandq_u8(sl[1], mf);
                let scales = [
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(c0))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(c0))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(c1))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(c1))),
                ];
                for ib in 0..4 {
                    let at = b.qs.as_ptr().add(128 * is + 32 * ib);
                    let bits = [vld1q_u8(at), vld1q_u8(at.add(16))];
                    for half in 0..2 {
                        let scale = if half == 0 {
                            vmovl_s16(vget_low_s16(scales[ib]))
                        } else {
                            vmovl_s16(vget_high_s16(scales[ib]))
                        };
                        let v = bits[half];
                        let qx = [
                            vreinterpretq_s8_u8(vandq_u8(v, m3)),
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 2), m3)),
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 4), m3)),
                            vreinterpretq_s8_u8(vshrq_n_u8(v, 6)),
                        ];
                        for iy in 0..NY {
                            let y = vld1q_s8(ys[iy][ibl].qs.as_ptr().add(128 * is + 32 * ib + 16 * half));
                            // interleaved_dotq
                            let mut sumi = vdupq_n_s32(0);
                            sumi = sdot_lane::<0>(sumi, qx[0], y);
                            sumi = sdot_lane::<1>(sumi, qx[1], y);
                            sumi = sdot_lane::<2>(sumi, qx[2], y);
                            sumi = sdot_lane::<3>(sumi, qx[3], y);
                            isum[iy] = vmlaq_s32(isum[iy], scale, sumi);
                        }
                    }
                }
            }
            for iy in 0..NY {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(ys[iy][ibl].d)), vcvtq_f32_s32(isum[iy]));
            }
        }
        for iy in 0..NY {
            vst1q_f32(out[iy].as_mut_ptr(), acc[iy]);
        }
    }

    /// ik_llama.cpp `mul_mat_q3_k_r4_q8_k<nrc_y>` for ARM (`iqk_gemm_kquants.cpp:3794`, with
    /// `interleaved_dotq`), over the same interleaved bytes as the AVX2 kernel: the quants as
    /// -4..3, the scales as -32..31, all in integers to the end of the block. No one-row case.
    #[inline(always)]
    pub(super) unsafe fn dot_q3k<const NY: usize>(x: &[BlockQ3KR4], ys: [&[BlockQ8K]; NY], out: &mut [[f32; 4]; NY]) {
        let mf = vdupq_n_u8(0x0f);
        let m30 = vdupq_n_u8(0x30);
        let m32 = vdupq_n_s8(-32);
        let m3 = vdupq_n_u8(0x03);
        let m4 = vdupq_n_u8(0x04);
        let mut acc = [vdupq_n_f32(0.0); NY];
        for (ibl, b) in x.iter().enumerate() {
            let d = b.d.map(|v| v.to_f32());
            let d4 = vld1q_f32(d.as_ptr());
            let mut isum = [vdupq_n_s32(0); NY];
            let sl = [vld1q_u8(b.scales_l.as_ptr()), vld1q_u8(b.scales_l.as_ptr().add(16))];
            let sh = vld1q_u8(b.scales_h.as_ptr());
            // The 64 scales minus 32, `is` order, 16 to a vector.
            let i8scales = [
                vaddq_s8(m32, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(sl[0], mf), vandq_u8(vshlq_n_u8(sh, 4), m30)))),
                vaddq_s8(m32, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(sl[1], mf), vandq_u8(vshlq_n_u8(sh, 2), m30)))),
                vaddq_s8(m32, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(sl[0], 4), vandq_u8(sh, m30)))),
                vaddq_s8(m32, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(sl[1], 4), vandq_u8(vshrq_n_u8(sh, 2), m30)))),
            ];
            for is in 0..2 {
                let i16scales = [
                    vmovl_s8(vget_low_s8(i8scales[2 * is])),
                    vmovl_s8(vget_high_s8(i8scales[2 * is])),
                    vmovl_s8(vget_low_s8(i8scales[2 * is + 1])),
                    vmovl_s8(vget_high_s8(i8scales[2 * is + 1])),
                ];
                for ib in 0..4 {
                    let at = b.qs.as_ptr().add(128 * is + 32 * ib);
                    let lbits = [vld1q_u8(at), vld1q_u8(at.add(16))];
                    // Inverted: a clear high bit takes 4 off.
                    let hbits = veorq_u8(vld1q_u8(b.qh.as_ptr().add(64 * is + 16 * ib)), vdupq_n_u8(0xff));
                    let less = |v: uint8x16_t, h: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m3)), vreinterpretq_s8_u8(vandq_u8(m4, h)));
                    for half in 0..2 {
                        let scale = if half == 0 {
                            vmovl_s16(vget_low_s16(i16scales[ib]))
                        } else {
                            vmovl_s16(vget_high_s16(i16scales[ib]))
                        };
                        let v = lbits[half];
                        let qx = if half == 0 {
                            [
                                less(v, vshlq_n_u8(hbits, 2)),
                                less(vshrq_n_u8(v, 2), vshlq_n_u8(hbits, 1)),
                                less(vshrq_n_u8(v, 4), hbits),
                                less(vshrq_n_u8(v, 6), vshrq_n_u8(hbits, 1)),
                            ]
                        } else {
                            [
                                less(v, vshrq_n_u8(hbits, 2)),
                                less(vshrq_n_u8(v, 2), vshrq_n_u8(hbits, 3)),
                                less(vshrq_n_u8(v, 4), vshrq_n_u8(hbits, 4)),
                                less(vshrq_n_u8(v, 6), vshrq_n_u8(hbits, 5)),
                            ]
                        };
                        for iy in 0..NY {
                            let y = vld1q_s8(ys[iy][ibl].qs.as_ptr().add(128 * is + 32 * ib + 16 * half));
                            // interleaved_dotq
                            let mut sumi = vdupq_n_s32(0);
                            sumi = sdot_lane::<0>(sumi, qx[0], y);
                            sumi = sdot_lane::<1>(sumi, qx[1], y);
                            sumi = sdot_lane::<2>(sumi, qx[2], y);
                            sumi = sdot_lane::<3>(sumi, qx[3], y);
                            isum[iy] = vmlaq_s32(isum[iy], scale, sumi);
                        }
                    }
                }
            }
            for iy in 0..NY {
                acc[iy] = vfmaq_f32(acc[iy], vmulq_f32(d4, vdupq_n_f32(ys[iy][ibl].d)), vcvtq_f32_s32(isum[iy]));
            }
        }
        for iy in 0..NY {
            vst1q_f32(out[iy].as_mut_ptr(), acc[iy]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
pub use neon::Paired;
/// Two activation rows an instruction: ARM's i8mm alone ([`Kind::pair_up`]).
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")))]
pub enum Paired {}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod")))]
impl Paired {
    fn row_block(&self) -> usize {
        match *self {}
    }
}

/// The activation a block of PAIRED rows may hold, in KB, where one row by row holds 192
/// (`k_quants::row_block_for`): a weight block is unpacked once a block of rows, so few rows a
/// block unpack it again and again. A feed-forward's last product (rows of 8,192: 9.1 KB) had
/// 16 rows and ran 27% behind the gate and up ones a multiply-add; at 192, 320, 512 and 1,024 KB
/// it took 891, 776, 740 and 774 ms a 512-token forward of Llama 3.2 3B, the whole prompt 81.2,
/// 85.5, 87.2 and 86.0 tokens a second (Neoverse N2, 1 MB of L2 a core, three machines,
/// 2026-12-31). Without i8mm the four were level.
const PAIRED_ROWS_KB: usize = 512;

/// Group `g` against activation rows `r0..r0 + c` (c ≤ 8) of `ys`/`sums` (rows of `kb`
/// blocks), each output handed to `put(row, weight row in the group, value)`.
#[inline(always)]
fn group_rows<K: Kind>(
    w: &[K::Block],
    ys: &[K::Act],
    sums: &[[f32; 8]],
    kb: usize,
    r0: usize,
    c: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    fn run<K: Kind, const NY: usize>(
        w: &[K::Block],
        ys: &[K::Act],
        sums: &[[f32; 8]],
        kb: usize,
        r0: usize,
        put: &mut impl FnMut(usize, usize, f32),
    ) {
        let y: [&[K::Act]; NY] = std::array::from_fn(|i| &ys[(r0 + i) * kb..(r0 + i + 1) * kb]);
        // A kind whose kernel reads no sums has none ([`Kind::sums`]).
        let s: [&[[f32; 8]]; NY] = std::array::from_fn(|i| sums.get((r0 + i) * kb..(r0 + i + 1) * kb).unwrap_or(&[]));
        let mut out = [[0f32; 4]; NY];
        K::dot::<NY>(w, y, s, &mut out);
        for (i, o) in out.iter().enumerate() {
            for (k, &v) in o.iter().enumerate() {
                put(r0 + i, k, v);
            }
        }
    }
    match c {
        8 => run::<K, 8>(w, ys, sums, kb, r0, &mut put),
        7 => run::<K, 7>(w, ys, sums, kb, r0, &mut put),
        6 => run::<K, 6>(w, ys, sums, kb, r0, &mut put),
        5 => run::<K, 5>(w, ys, sums, kb, r0, &mut put),
        4 => run::<K, 4>(w, ys, sums, kb, r0, &mut put),
        3 => run::<K, 3>(w, ys, sums, kb, r0, &mut put),
        2 => run::<K, 2>(w, ys, sums, kb, r0, &mut put),
        1 => run::<K, 1>(w, ys, sums, kb, r0, &mut put),
        _ => unreachable!("group_rows: {c} rows a pass"),
    }
}

/// [`group_rows`] for two groups in one pass ([`Kind::dot_pair`]): `put(row, k, value)` with `k`
/// 0..8, the second group's rows 4..8.
fn group_pair_rows<K: Kind>(
    w: [&[K::Block]; 2],
    ys: &[K::Act],
    sums: &[[f32; 8]],
    kb: usize,
    r0: usize,
    c: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    fn run<K: Kind, const NY: usize>(
        w: [&[K::Block]; 2],
        ys: &[K::Act],
        sums: &[[f32; 8]],
        kb: usize,
        r0: usize,
        put: &mut impl FnMut(usize, usize, f32),
    ) {
        let y: [&[K::Act]; NY] = std::array::from_fn(|i| &ys[(r0 + i) * kb..(r0 + i + 1) * kb]);
        let s: [&[[f32; 8]]; NY] = std::array::from_fn(|i| sums.get((r0 + i) * kb..(r0 + i + 1) * kb).unwrap_or(&[]));
        let mut out = [[[0f32; 4]; NY]; 2];
        K::dot_pair::<NY>(w, y, s, &mut out);
        for (half, rows) in out.iter().enumerate() {
            for (i, o) in rows.iter().enumerate() {
                for (k, &v) in o.iter().enumerate() {
                    put(r0 + i, 4 * half + k, v);
                }
            }
        }
    }
    match c {
        8 => run::<K, 8>(w, ys, sums, kb, r0, &mut put),
        7 => run::<K, 7>(w, ys, sums, kb, r0, &mut put),
        6 => run::<K, 6>(w, ys, sums, kb, r0, &mut put),
        5 => run::<K, 5>(w, ys, sums, kb, r0, &mut put),
        4 => run::<K, 4>(w, ys, sums, kb, r0, &mut put),
        3 => run::<K, 3>(w, ys, sums, kb, r0, &mut put),
        2 => run::<K, 2>(w, ys, sums, kb, r0, &mut put),
        1 => run::<K, 1>(w, ys, sums, kb, r0, &mut put),
        _ => unreachable!("group_pair_rows: {c} rows a pass"),
    }
}

/// [`group_rows`] for four groups in one pass ([`Kind::dot_four`]): `put(row, k, value)`, `k` 0..16.
fn group_four_rows<K: Kind>(
    w: [&[K::Block]; 4],
    ys: &[K::Act],
    sums: &[[f32; 8]],
    kb: usize,
    r0: usize,
    c: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    fn run<K: Kind, const NY: usize>(
        w: [&[K::Block]; 4],
        ys: &[K::Act],
        sums: &[[f32; 8]],
        kb: usize,
        r0: usize,
        put: &mut impl FnMut(usize, usize, f32),
    ) {
        let y: [&[K::Act]; NY] = std::array::from_fn(|i| &ys[(r0 + i) * kb..(r0 + i + 1) * kb]);
        let s: [&[[f32; 8]]; NY] = std::array::from_fn(|i| sums.get((r0 + i) * kb..(r0 + i + 1) * kb).unwrap_or(&[]));
        let mut out = [[[0f32; 4]; NY]; 4];
        K::dot_four::<NY>(w, y, s, &mut out);
        for (g, rows) in out.iter().enumerate() {
            for (i, o) in rows.iter().enumerate() {
                for (k, &v) in o.iter().enumerate() {
                    put(r0 + i, 4 * g + k, v);
                }
            }
        }
    }
    match c {
        8 => run::<K, 8>(w, ys, sums, kb, r0, &mut put),
        7 => run::<K, 7>(w, ys, sums, kb, r0, &mut put),
        6 => run::<K, 6>(w, ys, sums, kb, r0, &mut put),
        5 => run::<K, 5>(w, ys, sums, kb, r0, &mut put),
        4 => run::<K, 4>(w, ys, sums, kb, r0, &mut put),
        3 => run::<K, 3>(w, ys, sums, kb, r0, &mut put),
        2 => run::<K, 2>(w, ys, sums, kb, r0, &mut put),
        1 => run::<K, 1>(w, ys, sums, kb, r0, &mut put),
        _ => unreachable!("group_four_rows: {c} rows a pass"),
    }
}

/// Does a many-row product take two groups a pass where its kind can ([`Kind::two_groups_a_pass`])? A/B
/// `SWARMLLM_REPACK_PAIRS=0`: one group a pass, as before (the same bits either way).
fn pairs() -> bool {
    static PAIRS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PAIRS.get_or_init(|| std::env::var("SWARMLLM_REPACK_PAIRS").map_or(true, |v| v != "0"))
}

/// Activation rows a kernel pass: ik_llama.cpp's most (`nrc_y` 1..8).
const ROWS_A_PASS: usize = 8;
/// Weight rows a task: `k_quants::matmul`'s `COL_BLOCK`.
const COLS_A_TASK: usize = 64;

/// A processor weight, `rows × kb` blocks, repacked ([`repack_rows`]).
pub struct Repacked<K: Kind> {
    /// Before `blocks`, so that it goes before the memory it may point into.
    beside: Beside,
    blocks: Vec<K::Block>,
    rows: usize,
    kb: usize,
}

/// A processor Q4_K weight, repacked.
pub type RepackedQ4K = Repacked<KindQ4K>;
/// A processor Q6_K weight, repacked.
pub type RepackedQ6K = Repacked<KindQ6K>;
/// A processor Q2_K weight, repacked.
pub type RepackedQ2K = Repacked<KindQ2K>;
/// A processor Q3_K weight, repacked.
pub type RepackedQ3K = Repacked<KindQ3K>;
/// A processor Q8_0 weight, repacked.
pub type RepackedQ80 = Repacked<KindQ80>;
/// A processor PTQ1_0 weight, repacked.
pub type RepackedPtq = Repacked<KindPtq>;
/// A processor Q5_K weight, repacked.
pub type RepackedQ5K = Repacked<KindQ5K>;

impl<K: Kind> Repacked<K> {
    /// `rows` plain rows of `kb` blocks, repacked.
    pub fn new(rows: usize, kb: usize, plain: &[K::Plain]) -> Self {
        Self { beside: Beside::default(), blocks: repack_rows::<K>(rows, kb, plain), rows, kb }
    }

    /// `parts`' rows one after another, as one weight (`QTensor::rows_joined`): each part's
    /// rows are whole groups, so its blocks follow the last part's unchanged.
    pub fn joined(parts: &[&Repacked<K>]) -> crate::Result<Self> {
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
        Ok(Self { beside: Beside::default(), blocks, rows: parts.iter().map(|p| p.rows).sum(), kb: first.kb })
    }

    fn group(&self, g: usize) -> &[K::Block] {
        &self.blocks[g * self.kb..(g + 1) * self.kb]
    }

    /// Plain block `ibl` of row `row`.
    fn plain_block(&self, row: usize, ibl: usize) -> K::Plain {
        K::unpack(&self.blocks[(row / 4) * self.kb + ibl], row % 4)
    }

    /// Weight rows `first..first + width` (whole groups) against activation rows `ys` (`m`
    /// rows of `kb` blocks), outputs handed to `put(activation row, weight row - first, v)`,
    /// in blocks of `k_quants::row_block_for` activation rows (kept in L2), or of `paired`'s own.
    /// `paired` is all of `ys` in pairs of rows, where the kind has a kernel for them.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        ys: &[K::Act],
        sums: &[[f32; 8]],
        paired: Option<&Paired>,
        m: usize,
        first: usize,
        width: usize,
        put: impl FnMut(usize, usize, f32),
    ) {
        // One row waits for the weight's stream: two of those a core are slower (`matmul_t`).
        if m > 1 && K::two_groups_a_pass(m) && pairs() {
            self.product_of::<true>(ys, sums, paired, m, first, width, put)
        } else {
            self.product_of::<false>(ys, sums, paired, m, first, width, put)
        }
    }

    /// [`Self::product`], `TWO` groups a pass or one. Compiled apart: one loop that chose as it ran
    /// cost the types that meet one group 1-3% of the product (Ryzen 7 5800H, 2026-12-28).
    #[allow(clippy::too_many_arguments)]
    fn product_of<const TWO: bool>(
        &self,
        ys: &[K::Act],
        sums: &[[f32; 8]],
        paired: Option<&Paired>,
        m: usize,
        first: usize,
        width: usize,
        mut put: impl FnMut(usize, usize, f32),
    ) {
        let _streamed_once = (m > ROWS_A_PASS).then(PrefetchPaused::pause);
        let kb = self.kb;
        let row_block = match paired {
            Some(paired) => paired.row_block(),
            None => super::k_quants::row_block_for::<K::Plain>(kb).max(1),
        };
        let pass = if TWO { K::rows_a_pass() } else { ROWS_A_PASS };
        let four = TWO && K::four_groups_a_pass(m);
        let mut base = 0;
        while base < m {
            let end = (base + row_block).min(m);
            let (mut g, last) = (first / 4, (first + width) / 4);
            while g < last {
                let mut r0 = base;
                if four && g + 3 < last {
                    let w = [self.group(g), self.group(g + 1), self.group(g + 2), self.group(g + 3)];
                    while r0 < end {
                        let c = (end - r0).min(ROWS_A_PASS);
                        group_four_rows::<K>(w, ys, sums, kb, r0, c, |r, k, v| put(r, 4 * g + k - first, v));
                        r0 += c;
                    }
                    g += 4;
                    continue;
                }
                if TWO && g + 1 < last {
                    let w = [self.group(g), self.group(g + 1)];
                    while r0 < end {
                        let c = (end - r0).min(pass);
                        group_pair_rows::<K>(w, ys, sums, kb, r0, c, |r, k, v| put(r, 4 * g + k - first, v));
                        r0 += c;
                    }
                    g += 2;
                    continue;
                }
                let w = self.group(g);
                if let Some(paired) = paired {
                    // An odd last row goes on alone below.
                    let rows = (end - base) / 2 * 2;
                    let mut acc = [[0f32; 4]; super::k_quants::MOST_ROWS_A_BLOCK];
                    K::dot_pairs(w, paired, base, &mut acc[..rows]);
                    for (r, four) in acc[..rows].iter().enumerate() {
                        for (k, &v) in four.iter().enumerate() {
                            put(base + r, 4 * g + k - first, v);
                        }
                    }
                    r0 += rows;
                }
                while r0 < end {
                    let c = (end - r0).min(pass);
                    group_rows::<K>(w, ys, sums, kb, r0, c, |r, k, v| put(r, 4 * g + k - first, v));
                    r0 += c;
                }
                g += 1;
            }
            base = end;
        }
    }
}

/// Does this process repack this type? Each kind can be left out alone ([`set_repacked`]).
fn repacks(dtype: GgmlDType) -> bool {
    struct On;
    impl ForKind for On {
        type Out = bool;
        fn run<K: Kind>(self) -> bool {
            K::PAYS_HERE && K::switch().load(Ordering::Relaxed)
        }
    }
    for_kind(dtype, On).unwrap_or(false)
}

/// Does this process repack a processor weight of `dtype` and `dims`: [`cpu_repack`] is on, it
/// is 2-D, of a type in [`KINDS`] whose switch is on, and of whole groups of four rows?
fn repacks_shape(dtype: GgmlDType, dims: &[usize]) -> bool {
    let &[rows, k] = dims else { return false };
    cpu_repack()
        && repacks(dtype)
        && rows > 0
        && rows.is_multiple_of(4)
        && k > 0
        && k.is_multiple_of(dtype.block_size())
}

/// `q` as a product's weight (`QMatMul::from_arc`): repacked where this process does that
/// ([`repacks_shape`]) and nothing else holds it. A tensor shared with a reader of its rows stays
/// as it is; a tied output head, which shares the token table, is read repacked
/// (`gguf_file::Content::output_head`), and the lookup takes its rows from there (`rows_bytes`).
pub(crate) fn for_products(q: std::sync::Arc<super::QTensor>) -> std::sync::Arc<super::QTensor> {
    let eligible = match &q.storage {
        super::QStorage::Cpu(s) => {
            repacks_shape(s.dtype(), q.shape.dims()) && s.as_repacked().is_none() && !s.stays_as_it_is()
        }
        _ => false,
    };
    if !eligible {
        return q;
    }
    struct Repack<'a> {
        rows: usize,
        kb: usize,
        bytes: &'a [u8],
    }
    impl ForKind for Repack<'_> {
        type Out = Box<dyn QuantizedType>;
        fn run<K: Kind>(self) -> Box<dyn QuantizedType> {
            K::counter().fetch_add(1, Ordering::Relaxed);
            Box::new(Repacked::<K>::new(self.rows, self.kb, super::as_t_slice::<K::Plain>(self.bytes)))
        }
    }
    match std::sync::Arc::try_unwrap(q) {
        Ok(t) => {
            let (rows, kb) = (t.shape.dims()[0], t.shape.dims()[1] / t.dtype().block_size());
            let repacked = match &t.storage {
                super::QStorage::Cpu(s) => for_kind(s.dtype(), Repack { rows, kb, bytes: &s.bytes() }),
                _ => None,
            };
            match repacked {
                Some(r) => std::sync::Arc::new(super::QTensor { storage: super::QStorage::Cpu(r), ..t }),
                None => std::sync::Arc::new(t),
            }
        }
        Err(q) => q,
    }
}

/// Storages that are all repacked weights of one kind, joined group by group
/// (`QTensor::rows_joined`) — never copied out of their layout and repacked again. `None`
/// where one is not.
pub(crate) fn joined(parts: &[&dyn QuantizedType]) -> Option<Result<Box<dyn QuantizedType>>> {
    struct Join<'a, 'b>(&'b [&'a dyn QuantizedType]);
    impl ForKind for Join<'_, '_> {
        type Out = Option<Result<Box<dyn QuantizedType>>>;
        fn run<K: Kind>(self) -> Self::Out {
            let all: Option<Vec<&Repacked<K>>> = self.0.iter().map(|p| p.as_repacked().and_then(K::of)).collect();
            all.map(|r| Repacked::joined(&r).map(|j| Box::new(j) as Box<dyn QuantizedType>))
        }
    }
    for_kind(parts.first()?.dtype(), Join(parts)).flatten()
}

/// Plain blocks as their bytes. SAFETY of the cast: a `Kind`'s plain block has no padding, so
/// every byte is initialised.
fn plain_bytes<T>(b: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, std::mem::size_of_val(b)) }
}

fn quantize_lhs<A: GgmlType>(lhs: &[f32], k: usize, kb: usize) -> Vec<A> {
    let m = lhs.len() / k;
    let mut out = vec![A::zeros(); m * kb];
    if m == 1 {
        A::from_float(lhs, &mut out);
    } else {
        out.par_chunks_mut(kb).zip(lhs.par_chunks(k)).for_each(|(o, x)| A::from_float(x, o));
    }
    out
}

/// A row-major output shared by tasks that write disjoint columns of it.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl<K: Kind> QuantizedType for Repacked<K> {
    fn dtype(&self) -> GgmlDType {
        K::DTYPE
    }

    fn matmul_t(&self, (m, k, n): (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        let kb = self.kb;
        if k != kb * K::Plain::BLCK_SIZE || n != self.rows || lhs.len() != m * k || dst.len() != m * n {
            crate::bail!("repacked matmul: ({m}, {k}, {n}) against {} rows of {} blocks", self.rows, kb)
        }
        let ys = quantize_lhs::<K::Act>(lhs, k, kb);
        let sums = K::sums(&ys);
        if m == 1 {
            // One activation row (a decoded token) streams the weight once at the memory
            // wall: one group a pass, tasks of 128-512 outputs as `k_quants::matmul` splits
            // m == 1. Fixed 128-output tasks decoded 3-5% slower than the file's layout,
            // these 2-4%; two groups a pass (two weight streams a core) 7-9% (r4_ab*, 12-06).
            dst.par_chunks_mut(4).enumerate().with_min_len(32).with_max_len(128).for_each(|(g, four)| {
                group_rows::<K>(self.group(g), &ys, &sums, kb, 0, 1, |_, k, v| four[k] = v);
            });
            return Ok(());
        }
        let row_block = super::k_quants::row_block_within::<K::Plain>(kb, PAIRED_ROWS_KB).max(1);
        let paired = K::pair_up(&ys, &sums, m, kb, row_block);
        let out = Out(dst.as_mut_ptr());
        // Tasks own disjoint weight rows (outputs `dst[r * n + col]` of their columns), 64
        // weight rows a task.
        let cols = COLS_A_TASK;
        (0..n.div_ceil(cols)).into_par_iter().for_each(|t| {
            let out = out;
            let first = t * cols;
            let width = cols.min(n - first);
            self.product(&ys, &sums, paired.as_ref(), m, first, width, |r, j, v| {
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
        K::Plain::to_float(&unrepack_rows::<K>(self.kb, &self.blocks), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<K::Block>()
    }

    /// The INTERLEAVED bytes. Nothing outside this storage may read them as the file's
    /// type: raw bytes leave through [`QuantizedType::bytes`] (plain).
    fn as_ptr(&self) -> *const u8 {
        self.blocks.as_ptr() as *const u8
    }

    /// The plain bytes, un-interleaved: a copy of the whole weight. A reader that
    /// wants a few rows takes [`QuantizedType::rows_bytes`] instead.
    fn bytes(&self) -> Cow<'_, [u8]> {
        // Straight into one byte buffer, group by group in parallel: no block copy between.
        let (kb, size) = (self.kb, std::mem::size_of::<K::Plain>());
        let mut out = vec![0u8; self.blocks.len() * 4 * size];
        out.par_chunks_mut(4 * kb * size).enumerate().with_min_len(16).for_each(|(g, dst)| {
            for k in 0..4 {
                for ibl in 0..kb {
                    let at = (k * kb + ibl) * size;
                    let b = K::unpack(&self.blocks[g * kb + ibl], k);
                    dst[at..at + size].copy_from_slice(plain_bytes(std::slice::from_ref(&b)));
                }
            }
        });
        Cow::Owned(out)
    }

    fn rows_bytes(&self, row_bytes: usize, rows: &mut dyn Iterator<Item = usize>) -> Result<Vec<u8>> {
        if row_bytes != self.kb * std::mem::size_of::<K::Plain>() {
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

    fn as_repacked(&self) -> Option<RepackedRef<'_>> {
        Some(K::to_ref(self))
    }

    fn four_rows(&self) -> Option<FourRows<'_>> {
        // Its readers take the block for its four plain ones' bytes.
        if std::mem::size_of::<K::Block>() != 4 * std::mem::size_of::<K::Plain>() {
            return None;
        }
        Some(FourRows {
            dtype: K::DTYPE,
            rows: self.rows,
            blocks_a_row: self.kb,
            // SAFETY: an interleaved block is its four plain ones' bytes, no padding between
            // (the sizes are equal), so every byte is initialised.
            bytes: unsafe { std::slice::from_raw_parts(self.as_ptr(), self.storage_size_in_bytes()) },
            beside: &self.beside,
        })
    }

    fn rows_summed(&self, by: &[f32]) -> Option<Vec<f32>> {
        if by.len() != self.rows {
            return None;
        }
        let of_a_block = K::Plain::BLCK_SIZE;
        let k = self.kb * of_a_block;
        // Sixteen groups a task: a sum of its own each, added up in order, so that the
        // result does not depend on who ran what.
        let parts: Vec<Vec<f32>> = self
            .blocks
            .par_chunks(16 * self.kb)
            .zip(by.par_chunks(64))
            .map(|(groups, by)| {
                let (mut sum, mut one) = (vec![0f32; k], vec![0f32; of_a_block]);
                for (r, &by) in by.iter().enumerate() {
                    for (ibl, sum) in sum.chunks_exact_mut(of_a_block).enumerate() {
                        let plain = K::unpack(&groups[(r / 4) * self.kb + ibl], r % 4);
                        K::Plain::to_float(std::slice::from_ref(&plain), &mut one);
                        sum.iter_mut().zip(&one).for_each(|(s, w)| *s += by * w);
                    }
                }
                sum
            })
            .collect();
        let mut sum = vec![0f32; k];
        for part in parts {
            sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
        }
        Some(sum)
    }

    fn block_size(&self) -> usize {
        K::Plain::BLCK_SIZE
    }

    fn from_float(&mut self, xs: &[f32]) {
        let mut plain = vec![K::Plain::zeros(); self.rows * self.kb];
        K::Plain::from_float(xs, &mut plain);
        self.blocks = repack_rows::<K>(self.rows, self.kb, &plain);
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        let mut plain = vec![K::Plain::zeros(); self.rows * self.kb];
        K::Plain::from_float_imatrix(xs, &mut plain, imatrix_weights, n_per_row);
        self.blocks = repack_rows::<K>(self.rows, self.kb, &plain);
    }

    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }

    fn input_blocks(&self) -> super::InputBlocks {
        super::InputBlocks::of::<K::Act>()
    }

    fn quantize_rows(&self, xs: &[f32], k: usize) -> Box<dyn QuantizedBlocks> {
        Box::new(quantize_lhs::<K::Act>(xs, k, k.div_ceil(K::Plain::BLCK_SIZE)))
    }

    fn matmul_rows(
        &self,
        k: usize,
        lhs: &(dyn std::any::Any + Send + Sync),
        lhs_rows: std::ops::Range<usize>,
        first: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let Some(lhs) = lhs.downcast_ref::<Vec<K::Act>>() else {
            crate::bail!("matmul_rows: the activation was not quantized for a {:?} weight", K::DTYPE)
        };
        let kb = self.kb;
        let rows = lhs_rows.len();
        if k != kb * K::Plain::BLCK_SIZE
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
        let sums = K::sums(ys);
        let width = dst.len() / rows;
        // Column-major: weight row first + j, activation row r at dst[j * rows + r].
        self.product(ys, &sums, None, rows, first, width, |r, j, v| dst[j * rows + r] = v);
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

    fn random_bytes(seed: u64) -> impl FnMut() -> u8 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        }
    }

    /// `rows × k` weights quantized the file's way.
    fn weight<T: GgmlType>(rows: usize, k: usize, seed: u64) -> Vec<T> {
        let mut r = xorshift(seed);
        let f: Vec<f32> = (0..rows * k).map(|_| r() * 0.05).collect();
        let mut q = vec![T::zeros(); rows * k / T::BLCK_SIZE];
        for (o, i) in q.chunks_mut(k / T::BLCK_SIZE).zip(f.chunks(k)) {
            T::from_float(i, o);
        }
        q
    }

    /// Blocks of random bytes — every 6-bit scale and min, every quant — with sane scales.
    fn random_q4k(n: usize, seed: u64) -> Vec<BlockQ4K> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ4K::zeros();
                b.scales.iter_mut().for_each(|v| *v = r());
                b.qs.iter_mut().for_each(|v| *v = r());
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b.dmin = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    /// Blocks of random bytes — every 8-bit scale of either sign, every quant 0..63.
    fn random_q6k(n: usize, seed: u64) -> Vec<BlockQ6K> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ6K::zeros();
                b.ql.iter_mut().for_each(|v| *v = r());
                b.qh.iter_mut().for_each(|v| *v = r());
                b.scales.iter_mut().for_each(|v| *v = r() as i8);
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    /// Blocks of random bytes — every 4-bit scale and min, every quant 0..3.
    fn random_q2k(n: usize, seed: u64) -> Vec<BlockQ2K> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ2K::zeros();
                b.scales.iter_mut().for_each(|v| *v = r());
                b.qs.iter_mut().for_each(|v| *v = r());
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b.dmin = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    /// Blocks of random bytes — every 6-bit scale, every quant 0..7.
    fn random_q3k(n: usize, seed: u64) -> Vec<BlockQ3K> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ3K::zeros();
                b.hmask.iter_mut().for_each(|v| *v = r());
                b.qs.iter_mut().for_each(|v| *v = r());
                b.scales.iter_mut().for_each(|v| *v = r());
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    /// Blocks of random bytes — every quant, -128 included — with sane scales.
    fn random_q80(n: usize, seed: u64) -> Vec<BlockQ8_0> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ8_0::zeros();
                b.qs.iter_mut().for_each(|v| *v = r() as i8);
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    /// Q5_K blocks of random bytes, the fifth bits too.
    fn random_q5k(n: usize, seed: u64) -> Vec<BlockQ5K> {
        let mut r = random_bytes(seed);
        (0..n)
            .map(|_| {
                let mut b = BlockQ5K::zeros();
                b.scales.iter_mut().for_each(|v| *v = r());
                b.qh.iter_mut().for_each(|v| *v = r());
                b.qs.iter_mut().for_each(|v| *v = r());
                b.d = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b.dmin = f16::from_f32(1e-3 * (1.0 + r() as f32 / 64.0));
                b
            })
            .collect()
    }

    fn gives_back<K: Kind>(q: &[K::Plain], rows: usize, kb: usize) {
        let r = Repacked::<K>::new(rows, kb, q);
        assert_eq!(plain_bytes(&unrepack_rows::<K>(kb, &r.blocks)), plain_bytes(q));
        assert_eq!(r.bytes().as_ref(), plain_bytes(q));
        let pick = [5usize, 0, rows - 1];
        let got = r.rows_bytes(kb * std::mem::size_of::<K::Plain>(), &mut pick.into_iter()).unwrap();
        let want: Vec<u8> = pick.iter().flat_map(|&i| plain_bytes(&q[i * kb..(i + 1) * kb]).to_vec()).collect();
        assert_eq!(got, want);
        let n = rows * kb * K::Plain::BLCK_SIZE;
        let CpuStorage::F32(d) = r.dequantize(n).unwrap() else { panic!() };
        let mut want = vec![0f32; n];
        K::Plain::to_float(q, &mut want);
        assert_eq!(d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn a_repacked_weight_gives_back_its_plain_bytes_exactly() {
        gives_back::<KindQ4K>(&weight::<BlockQ4K>(12, 512, 7), 12, 2);
        gives_back::<KindQ4K>(&random_q4k(12 * 2, 8), 12, 2);
        gives_back::<KindQ6K>(&weight::<BlockQ6K>(12, 512, 7), 12, 2);
        gives_back::<KindQ6K>(&random_q6k(12 * 2, 8), 12, 2);
        gives_back::<KindQ2K>(&weight::<BlockQ2K>(12, 512, 7), 12, 2);
        gives_back::<KindQ2K>(&random_q2k(12 * 2, 8), 12, 2);
        gives_back::<KindQ3K>(&weight::<BlockQ3K>(12, 512, 7), 12, 2);
        gives_back::<KindQ3K>(&random_q3k(12 * 2, 8), 12, 2);
        gives_back::<KindQ5K>(&weight::<BlockQ5K>(12, 512, 7), 12, 2);
        gives_back::<KindQ5K>(&random_q5k(12 * 2, 8), 12, 2);
        gives_back::<KindQ80>(&weight::<BlockQ8_0>(12, 512, 7), 12, 16);
        gives_back::<KindQ80>(&random_q80(12 * 16, 8), 12, 16);
        gives_back::<KindPtq>(&weight::<BlockPtq1_0>(12, 512, 7), 12, 4);
    }

    /// A file that gives at most so many bytes a call.
    struct Trickle<'a>(&'a [u8], usize);
    impl std::io::Read for Trickle<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.1).min(self.0.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    /// Read a chunk at a time, each packed while the next is read, a weight is the one its
    /// whole plain rows repack to, however many groups a chunk holds; a file that ends early
    /// is an error, wherever it ends.
    fn read_as_repacked<K: Kind>() {
        let (rows, k) = (28usize, 512usize);
        let kb = k / K::Plain::BLCK_SIZE;
        let plain = weight::<K::Plain>(rows, k, 5);
        let want = Repacked::<K>::new(rows, kb, &plain);
        let file = plain_bytes(&plain);
        let group = file.len() / (rows / 4);
        let read = |file: &[u8], at_a_time: usize| {
            read_packed::<K, _>(&mut Trickle(file, 1000), rows / 4, kb, at_a_time)
        };
        for at_a_time in [1, group, 3 * group, 1 << 20] {
            let got = read(file, at_a_time).unwrap();
            assert_eq!(plain_bytes(&got), plain_bytes(&want.blocks), "{:?}, {at_a_time} bytes a read", K::DTYPE);
            for ends in [0, group / 2, 4 * group, file.len() - 1] {
                assert!(read(&file[..ends], at_a_time).is_err());
            }
        }
    }

    #[test]
    fn a_weight_read_for_its_products_is_its_whole_rows_repacked() {
        read_as_repacked::<KindQ4K>();
        read_as_repacked::<KindQ6K>();
        read_as_repacked::<KindQ2K>();
        read_as_repacked::<KindQ3K>();
        read_as_repacked::<KindQ5K>();
        read_as_repacked::<KindQ80>();
        read_as_repacked::<KindPtq>();
    }

    /// Repacked parts joined group by group (`QTensor::rows_joined`) are the plain parts'
    /// rows one after another, and multiply as a repack of those rows does.
    fn joins<K: Kind>() {
        let k = 512;
        let kb = k / K::Plain::BLCK_SIZE;
        let (a, b) = (weight::<K::Plain>(8, k, 21), weight::<K::Plain>(12, k, 22));
        let (ra, rb) = (Repacked::<K>::new(8, kb, &a), Repacked::<K>::new(12, kb, &b));
        let j = Repacked::joined(&[&ra, &rb]).unwrap();
        let plain: Vec<K::Plain> = a.iter().chain(&b).cloned().collect();
        assert_eq!(j.bytes().as_ref(), plain_bytes(&plain));
        let whole = Repacked::<K>::new(20, kb, &plain);
        let lhs: Vec<f32> = (0..3 * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let (mut got, mut want) = (vec![0f32; 3 * 20], vec![0f32; 3 * 20]);
        j.matmul_t((3, k, 20), &lhs, &mut got).unwrap();
        whole.matmul_t((3, k, 20), &lhs, &mut want).unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let rows_of_four = Repacked::<K>::new(4, kb, &a[..4 * kb]);
        assert!(Repacked::joined(&[&rows_of_four, &Repacked::<K>::new(4, 2 * kb, &weight::<K::Plain>(4, 2 * k, 3))]).is_err());
        // Through the storage-level join `rows_joined` calls: the same weight.
        let parts: [&dyn QuantizedType; 2] = [&ra, &rb];
        let joined = super::joined(&parts).unwrap().unwrap();
        assert_eq!(joined.dtype(), K::DTYPE);
        assert_eq!(joined.bytes().as_ref(), plain_bytes(&plain));
    }

    /// `rows_summed` is the plain rows' sum, for every kind, and the layout lent out is the
    /// whole weight.
    #[test]
    fn a_repacked_weights_rows_are_summed_as_its_plain_rows_are() {
        fn holds<K: Kind>(plain: Vec<K::Plain>, rows: usize, kb: usize) {
            let k = kb * K::Plain::BLCK_SIZE;
            let mut floats = vec![0f32; rows * k];
            K::Plain::to_float(&plain, &mut floats);
            let by: Vec<f32> = (0..rows).map(|r| ((r * 7) % 13) as f32 / 6.5 - 1.0).collect();
            let repacked = Repacked::<K>::new(rows, kb, &plain);
            let got = repacked.rows_summed(&by).unwrap();
            for (i, got) in got.iter().enumerate() {
                let each = (0..rows).map(|r| (by[r] * floats[r * k + i]) as f64);
                let (want, size) = each.fold((0f64, 0f64), |(w, s), v| (w + v, s + v.abs()));
                assert!((want - *got as f64).abs() <= 1e-6 * size, "{:?} column {i}: {got} for {want}", K::DTYPE);
            }
            assert!(repacked.rows_summed(&by[1..]).is_none());
            let lent = repacked.four_rows().unwrap();
            assert_eq!((lent.dtype, lent.rows, lent.blocks_a_row), (K::DTYPE, rows, kb));
            assert_eq!(lent.bytes.len(), rows * kb * std::mem::size_of::<K::Plain>());
        }
        holds::<KindQ4K>(random_q4k(140 * 3, 5), 140, 3);
        holds::<KindQ6K>(random_q6k(68 * 2, 6), 68, 2);
        holds::<KindQ80>(random_q80(4 * 9, 7), 4, 9);
    }

    #[test]
    fn repacked_parts_join_as_their_plain_rows_do() {
        joins::<KindQ4K>();
        joins::<KindQ6K>();
        joins::<KindQ2K>();
        joins::<KindQ3K>();
        joins::<KindQ5K>();
        joins::<KindQ80>();
        joins::<KindPtq>();
        // Parts of two kinds, or a plain part, are not joined here.
        let q4 = RepackedQ4K::new(4, 2, &weight::<BlockQ4K>(4, 512, 1));
        let q6 = RepackedQ6K::new(4, 2, &weight::<BlockQ6K>(4, 512, 1));
        let plain = weight::<BlockQ6K>(4, 512, 2);
        assert!(super::joined(&[&q4 as &dyn QuantizedType, &q6]).is_none());
        assert!(super::joined(&[&q6 as &dyn QuantizedType, &plain]).is_none());
    }

    /// The kernel agrees with the plain one to rounding, and one activation row and several
    /// give the SAME bits for each output.
    #[test]
    fn a_repacked_product_matches_the_plain_one_and_is_the_same_bits_at_every_width() {
        let k = 1024;
        // An even and an odd number of groups.
        for n in [24usize, 28] {
            same_bits_at_every_width::<KindQ4K>(&weight::<BlockQ4K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ6K>(&weight::<BlockQ6K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ2K>(&weight::<BlockQ2K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ3K>(&weight::<BlockQ3K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ5K>(&weight::<BlockQ5K>(n, k, 11), n, k);
            same_bits_at_every_width::<KindQ80>(&weight::<BlockQ8_0>(n, k, 11), n, k);
            same_bits_at_every_width::<KindPtq>(&weight::<BlockPtq1_0>(n, k, 11), n, k);
        }
        // Every scale, min and quant, out to the edges of the kernels' integer ranges.
        same_bits_at_every_width::<KindQ4K>(&random_q4k(24 * 4, 12), 24, k);
        same_bits_at_every_width::<KindQ6K>(&random_q6k(24 * 4, 12), 24, k);
        same_bits_at_every_width::<KindQ2K>(&random_q2k(24 * 4, 12), 24, k);
        same_bits_at_every_width::<KindQ3K>(&random_q3k(24 * 4, 12), 24, k);
        same_bits_at_every_width::<KindQ5K>(&random_q5k(24 * 4, 12), 24, k);
        same_bits_at_every_width::<KindQ80>(&random_q80(24 * 32, 12), 24, k);
        // A feed-forward's last product: rows too wide for one block of rows, whose size goes by
        // whether they are paired (`PAIRED_ROWS_KB`: 56 of them, else 16).
        same_bits_at_every_width::<KindQ4K>(&random_q4k(8 * 32, 12), 8, 8192);
        same_bits_at_every_width::<KindQ5K>(&random_q5k(8 * 32, 12), 8, 8192);
        same_bits_at_every_width::<KindQ6K>(&random_q6k(8 * 32, 12), 8, 8192);
    }

    /// Two rows an instruction are what the test above compared, where the processor has it.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod"))]
    #[test]
    fn a_prompts_rows_are_paired_where_the_processor_has_i8mm() {
        let on = std::arch::is_aarch64_feature_detected!("i8mm") && std::env::var("SWARMLLM_REPACK_I8MM").as_deref() != Ok("0");
        let ys = vec![BlockQ8K::zeros(); 16 * 4];
        assert_eq!(KindQ4K::pair_up(&ys, &[], 16, 4, 128).is_some(), on);
        assert_eq!(KindQ5K::pair_up(&ys, &[], 16, 4, 128).is_some(), on);
        assert_eq!(KindQ6K::pair_up(&ys, &[], 16, 4, 128).is_some(), on);
    }

    /// 512-bit registers are what the test above compared, where the processor has them, and rows by lanes
    /// where it multiplies them in one instruction, with those registers or without.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
    #[test]
    fn a_prompts_rows_take_512_bits_where_the_processor_has_them() {
        let on = is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vnni")
            && std::env::var("SWARMLLM_REPACK_AVX512").as_deref() != Ok("0");
        let lanes = std::env::var("SWARMLLM_REPACK_LANES").as_deref() != Ok("0");
        let two = on || (lanes && is_x86_feature_detected!("avxvnni"));
        assert_eq!(KindQ4K::two_groups_a_pass(9), two);
        assert_eq!(KindQ5K::two_groups_a_pass(9), two);
        for four_groups in [KindQ4K::four_groups_a_pass, KindQ5K::four_groups_a_pass] {
            assert_eq!((four_groups(8), four_groups(9)), (false, on && lanes));
        }
        assert!(!KindQ6K::four_groups_a_pass(9));
        assert_eq!(KindQ6K::two_groups_a_pass(9), on);
        assert_eq!(KindQ2K::two_groups_a_pass(9), on);
        assert_eq!(KindQ3K::two_groups_a_pass(9), on && !avx512::halved());
        assert_eq!(KindQ80::rows_a_pass() == 4, on);
        // A guess check's rows, on a thread that does not fetch ahead and on one that does.
        std::thread::spawn(move || {
            assert!(!KindQ4K::two_groups_a_pass(8));
            set_weight_prefetch(1408);
            assert_eq!(KindQ4K::two_groups_a_pass(4), on && !avx512::halved());
            assert!(!KindQ4K::two_groups_a_pass(3));
        })
        .join()
        .unwrap();
    }

    fn same_bits_at_every_width<K: Kind>(q: &[K::Plain], n: usize, k: usize) {
        let kb = k / K::Plain::BLCK_SIZE;
        let r = Repacked::<K>::new(n, kb, q);
        let mut rnd = xorshift(3);
        // Past eight, eight at a time and then every shorter pass there is.
        for m in [1usize, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 17, 129, 130] {
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let mut plain = vec![0f32; m * n];
            super::super::k_quants::matmul((m, k, n), &lhs, q, &mut plain).unwrap();
            let mut got = vec![0f32; m * n];
            r.matmul_t((m, k, n), &lhs, &mut got).unwrap();
            let scale = plain.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (a, b) in plain.iter().zip(&got) {
                assert!((a - b).abs() <= 1e-5 * scale, "{:?} m={m}: plain {a} repacked {b}", K::DTYPE);
            }
            // Row by row, one activation row at a time: the same bits.
            for row in 0..m {
                let mut one = vec![0f32; n];
                r.matmul_t((1, k, n), &lhs[row * k..(row + 1) * k], &mut one).unwrap();
                assert_eq!(
                    one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    got[row * n..(row + 1) * n].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{:?} n={n} m={m} row {row}",
                    K::DTYPE
                );
            }
            // The scalar reference over the same layout and sums: the kernel's arithmetic.
            let ys = quantize_lhs::<K::Act>(&lhs, k, kb);
            let sums = K::sums(&ys);
            let mut out = [[0f32; 4]; 1];
            K::dot_scalar::<1>(r.group(1), [&ys[..kb]], [sums.get(..kb).unwrap_or(&[])], &mut out);
            for kk in 0..4 {
                assert!(
                    (out[0][kk] - got[4 + kk]).abs() <= 1e-5 * scale,
                    "{:?} m={m}: scalar {} kernel {}",
                    K::DTYPE,
                    out[0][kk],
                    got[4 + kk]
                );
            }
        }
    }

    /// A product of every kind, one row, several, or more than a pass takes, on threads that prefetch
    /// ([`set_weight_prefetch`], as a node's narrower decode pools are built) gives the bits of
    /// threads that do not — the hint moves no arithmetic — and asking past a weight's last block
    /// is harmless. The distance is the pool's own: its threads read it, the thread that built the
    /// pool does not.
    #[test]
    fn a_product_on_prefetching_threads_is_the_same_bits() {
        fn one_row<K: Kind>(q: &[K::Plain], n: usize, k: usize) {
            for m in [1, 2, 5, 12] {
                rows::<K>(q, m, n, k);
            }
        }
        fn rows<K: Kind>(q: &[K::Plain], m: usize, n: usize, k: usize) {
            let r = Repacked::<K>::new(n, k / K::Plain::BLCK_SIZE, q);
            let mut rnd = xorshift(21);
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let run = |ahead: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .start_handler(move |_| set_weight_prefetch(ahead))
                    .build()
                    .unwrap();
                assert_eq!(pool.install(|| rayon::broadcast(|_| weight_prefetch())), vec![ahead; 2]);
                let mut out = vec![0f32; m * n];
                pool.install(|| r.matmul_t((m, k, n), &lhs, &mut out)).unwrap();
                // A product past one pass pauses the prefetch and gives it back.
                assert_eq!(pool.install(|| rayon::broadcast(|_| weight_prefetch())), vec![ahead; 2]);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let without = run(0);
            for ahead in [64, 1408, 1 << 20] {
                assert_eq!(run(ahead), without, "{:?} {m} rows {ahead} bytes ahead", K::DTYPE);
            }
        }
        assert_eq!(weight_prefetch(), 0, "a thread nobody set prefetches nothing");
        one_row::<KindQ4K>(&weight::<BlockQ4K>(24, 1024, 31), 24, 1024);
        one_row::<KindQ5K>(&weight::<BlockQ5K>(24, 1024, 31), 24, 1024);
        one_row::<KindQ6K>(&weight::<BlockQ6K>(24, 1024, 31), 24, 1024);
        one_row::<KindQ2K>(&weight::<BlockQ2K>(24, 1024, 31), 24, 1024);
        one_row::<KindQ3K>(&weight::<BlockQ3K>(24, 1024, 31), 24, 1024);
        one_row::<KindQ80>(&weight::<BlockQ8_0>(24, 1024, 31), 24, 1024);
        one_row::<KindPtq>(&weight::<BlockPtq1_0>(24, 1024, 31), 24, 1024);
    }

    /// `matmul_rows` (the experts' path) gives `matmul_t`'s bits, column-major.
    fn rows_column_major<K: Kind>() {
        let (k, n, m) = (512, 16, 11);
        let q = weight::<K::Plain>(n, k, 5);
        let r = Repacked::<K>::new(n, k / K::Plain::BLCK_SIZE, &q);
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

    #[test]
    fn repacked_matmul_rows_is_matmul_t_column_major() {
        rows_column_major::<KindQ4K>();
        rows_column_major::<KindQ6K>();
        rows_column_major::<KindQ2K>();
        rows_column_major::<KindQ3K>();
        rows_column_major::<KindQ5K>();
        rows_column_major::<KindQ80>();
        rows_column_major::<KindPtq>();
    }
}
