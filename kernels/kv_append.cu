// Write a step's K or V into a half-precision KV cache, converting as it goes.
//
// WHY THIS FILE EXISTS
// --------------------
// On a card the KV cache is stored as f16 (`layers::KvStorage::F16`, FUTURE_WORK
// #194): a third of the memory of the f32 cache plus the f16 flash mirror it
// replaced, and what llama.cpp stores by default. The projections that produce
// K and V are f32, so every append converts. Composed from candle ops that is a
// cast (a launch, an allocation, a free) and then `slice_set` (a launch) — two
// launches per tensor per layer per decoded token where the f32 cache took one,
// and a decode step on a card is bound by how many launches it makes
// (`docs/invariants/inference.md` § "A decode token is bound by GPU submission
// COUNT"). This is the cast and the copy as ONE launch, so the half cache costs
// the step no more submissions than the f32 cache did.
//
// The conversion is `__float2half` — round to nearest even — which is what
// candle's own cast does, so a cache written here holds bitwise the values the
// flash mirror used to hold (`LayerKv::to_bshd_f16`).
//
// LAYOUT
// ------
// `slice_set`'s view of the write: the destination is `rows` rows of
// `dst_row_stride` elements (every dim before the sequence axis collapsed into
// rows, the sequence axis and everything after it into one row), and the source
// fills `cols` elements of each row starting at `dst_offset`. Both are
// contiguous; the caller checks.
//
// Built WITHOUT `-use_fast_math`, like every kernel here (`build.rs`).

#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" __global__ void kv_write_f16(
    const float *__restrict__ src,
    __half *__restrict__ dst,
    const size_t rows,
    const size_t cols,
    const size_t dst_row_stride,
    const size_t dst_offset
) {
    const size_t total = rows * cols;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t r = i / cols;
        const size_t c = i - r * cols;
        dst[r * dst_row_stride + dst_offset + c] = __float2half(src[i]);
    }
}

// K AND V IN ONE LAUNCH (2026-12-12)
// ----------------------------------
// A decode step appends one position to a layer's K cache and to its V cache:
// two `kv_write_f16` launches a layer per token. This writes both: the grid
// walks K's elements and then V's, each half with its own layout, so K and V
// may differ in width (MLA's 192-wide keys beside 128-wide values). Each
// element is `__float2half` of the same f32, landing where `kv_write_f16`
// would put it — the same bits, one launch fewer a layer.
//
// Prior art: vLLM's `reshape_and_cache_flash` (csrc/cache_kernels.cu) writes
// a step's key and value into their two caches in one kernel; llama.cpp writes
// them with two SET_ROWS (fusing K's with its RoPE instead).

extern "C" __global__ void kv_write_pair_f16(
    const float *__restrict__ k_src,
    __half *__restrict__ k_dst,
    const size_t k_rows,
    const size_t k_cols,
    const size_t k_row_stride,
    const size_t k_offset,
    const float *__restrict__ v_src,
    __half *__restrict__ v_dst,
    const size_t v_rows,
    const size_t v_cols,
    const size_t v_row_stride,
    const size_t v_offset
) {
    const size_t k_total = k_rows * k_cols;
    const size_t total = k_total + v_rows * v_cols;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        if (i < k_total) {
            const size_t r = i / k_cols;
            const size_t c = i - r * k_cols;
            k_dst[r * k_row_stride + k_offset + c] = __float2half(k_src[i]);
        } else {
            const size_t j = i - k_total;
            const size_t r = j / v_cols;
            const size_t c = j - r * v_cols;
            v_dst[r * v_row_stride + v_offset + c] = __float2half(v_src[j]);
        }
    }
}
