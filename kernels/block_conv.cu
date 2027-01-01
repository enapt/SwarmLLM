// DFlash 2's dynamic convolution of a block's rows, in one launch.
//
// WHY THIS FILE EXISTS
// --------------------
// A DFlash 2 drafter convolves its block four times a layer
// (`split::block_drafter::convolve`, llama.cpp's `build_dflash2_conv`).
// Composed from candle's ops one convolution is ~14 launches of 16 rows each,
// ~300 a draft, and a launch costs the processor ~10 us whatever it computes:
// most of a draft's time on a card (2027-01-02).
//
// The sum runs in the composition's order but each term is fused (fma), so the
// two agree to rounding, not bit for bit
// (`cuda_the_cards_drafter_reads_as_the_composed_one`).
//
// Every operand is f32 and contiguous. Built WITHOUT `-use_fast_math`, like
// every kernel here (`build.rs`).

#include <cuda_runtime.h>

// out[p][c] = sum over taps t <= p of
//             (own[p][first + t * groups + c / group] + base[t][c]) * x[p - t][c]
// x, out: [rows, hidden]. own: [rows, width], a row's coefficients; `first`
// where this side's begin. base: [taps, hidden], this side's. Grid
// (ceil(hidden / 256), rows), a thread a channel.
extern "C" __global__ void block_conv_f32(const float* __restrict__ x,
                                          const float* __restrict__ own,
                                          const float* __restrict__ base,
                                          float* __restrict__ out, const int hidden,
                                          const int taps, const int group, const int width,
                                          const int first) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (c >= hidden) return;
    const int groups = hidden / group;
    const float* mine = own + (size_t)p * width + first + c / group;
    float sum = 0.f;
    for (int t = 0; t < taps && t <= p; ++t) {
        const float weight = mine[t * groups] + base[(size_t)t * hidden + c];
        sum += weight * x[(size_t)(p - t) * hidden + c];
    }
    out[(size_t)p * hidden + c] = sum;
}
