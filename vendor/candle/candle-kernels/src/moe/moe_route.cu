// SwarmLLM patch: two small kernels a mixture-of-experts layer on the card
// runs around its products, in place of candle ops that took a launch (or a
// sort) each for a few hundred values.
//
//   moe_topk_rows   each row's k highest scores' indices, highest first — the
//                   pick a layer routes by, where candle sorted the whole row
//                   (`arg_sort_last_dim` + `narrow`): one warp a row, k rounds
//                   of a warp-wide argmax. llama.cpp fuses the same pick into
//                   its routing (`ggml-cuda/topk-moe.cu`, one warp a row).
//                   Equal scores go to the lower index; a row's order is
//                   otherwise the sort's.
//   moe_sum_picks   each token's k weighted expert outputs added into one row,
//                   in the order candle's `fast_sum` adds them when launched
//                   for a sum over the picks (one block of next_pow2(k)
//                   threads per output, a halving tree over zero-padded
//                   slots) — so the sum is bit for bit candle's — one thread
//                   an output instead of one block, which a step of 8 rows
//                   paid 34 us for against 4.6 (RTX 3070 Laptop, 2026-12-11).
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace swarm_route {

constexpr int WARP = 32;
// Scores a lane holds: a row of up to 32 * 16 = 512 experts.
constexpr int PER_LANE = 16;
// Picks a sum takes, at most.
constexpr int MOST_PICKS = 16;

__global__ void moe_topk_rows(const float* __restrict__ scores, uint32_t* __restrict__ ids,
                              int rows, int n, int k) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const float* s = scores + (size_t)row * n;
    float v[PER_LANE];
    bool taken[PER_LANE];
#pragma unroll
    for (int i = 0; i < PER_LANE; i++) {
        const int c = lane + WARP * i;
        v[i] = c < n ? s[c] : -CUDART_INF_F;
        taken[i] = c >= n;
    }
    for (int j = 0; j < k; j++) {
        // A lane's best untaken score, NaN read as -inf; equal scores go to
        // the lower index, so a row of -inf still yields k distinct picks.
        float best = -CUDART_INF_F;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER_LANE; i++) {
            const int c = lane + WARP * i;
            const float val = (v[i] == v[i]) ? v[i] : -CUDART_INF_F;
            if (!taken[i] && (val > best || (val == best && c < bi))) {
                best = val;
                bi = c;
            }
        }
#pragma unroll
        for (int off = WARP / 2; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        if (lane == 0) ids[(size_t)row * k + j] = (uint32_t)(bi == 0x7fffffff ? 0 : bi);
        if (bi != 0x7fffffff && (bi % WARP) == lane) {
#pragma unroll
            for (int i = 0; i < PER_LANE; i++)
                if (lane + WARP * i == bi) taken[i] = true;
        }
    }
}

__global__ void moe_sum_picks(const float* __restrict__ x, float* __restrict__ out, int tokens,
                              int k, int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * hidden) return;
    const int t = idx / hidden;
    const int h = idx - t * hidden;
    const float* base = x + (size_t)t * k * hidden + h;
    int p = 1;
    while (p < k) p <<= 1;
    float v[MOST_PICKS];
    // `shr[tid] = 0; shr[tid] += src` in candle's kernel: 0 + x, as there.
#pragma unroll
    for (int j = 0; j < MOST_PICKS; j++) v[j] = (j < k) ? 0.0f + base[(size_t)j * hidden] : 0.0f;
    for (int s = p / 2; s > 0; s >>= 1) {
#pragma unroll
        for (int j = 0; j < MOST_PICKS / 2; j++)
            if (j < s) v[j] += v[j + s];
    }
    out[idx] = v[0];
}

}  // namespace swarm_route

// `ids` [rows, k] u32: each row of `scores` [rows, n] f32's k highest, highest
// first. n <= 512, k <= n (the caller checks).
extern "C" void moe_topk_rows(const float* scores, uint32_t* ids, int rows, int n, int k,
                              cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    const dim3 block(swarm_route::WARP, 4, 1);
    const dim3 grid((rows + 3) / 4, 1, 1);
    swarm_route::moe_topk_rows<<<grid, block, 0, stream>>>(scores, ids, rows, n, k);
}

// `out` [tokens, hidden] = the sum over j of `x` [tokens, k, hidden]'s rows,
// added as candle's `fast_sum` adds them. k <= 16 (the caller checks).
extern "C" void moe_sum_picks(const float* x, float* out, int tokens, int k, int hidden,
                              cudaStream_t stream) {
    const int total = tokens * hidden;
    if (total <= 0) return;
    swarm_route::moe_sum_picks<<<(total + 255) / 256, 256, 0, stream>>>(x, out, tokens, k, hidden);
}
