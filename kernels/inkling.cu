// Inkling 2's glue between its products on a card, a launch each.
//
// WHY THIS FILE EXISTS
// --------------------
// An Inkling layer mixes its residual streams three times, runs four short
// convolutions, clips three sets of heads and adds what a word's distance is
// worth to its attention (`layers::inkling2`). Composed from candle's ops one
// written word made ~10,000 launches, some 200 a layer, and a launch costs the
// processor ~11 us whatever it computes: 6.7 tok/s where llama.cpp, whose
// graph has a third of the nodes, wrote 15-17 on the same card (2027-01-01).
//
// The arithmetic is the processor's plain rows' (`layers::inkling2`: `mix`,
// `convolve`, `clip`, `unit_rms`, `Control::fold_in`, `attend_by_rows`), which
// a small file's scores hold to llama.cpp's. Sums run in another order, so the
// two agree to rounding, not bit for bit
// (`the_cards_kernels_are_the_composed_ops`).
//
// Every operand is f32 and contiguous but for the cache (half precision, read
// in place by its strides). Built WITHOUT `-use_fast_math`, like every kernel
// here (`build.rs`).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
// A row's block in the kernels that reduce over it.
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / WARP;
// `layers::inkling2::card` refuses more.
constexpr int MOST_STREAMS = 16;
constexpr int MOST_ASKS = 4;
constexpr int MOST_WIDE = 256;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

}  // namespace

struct Streams {
    const float* at[MOST_STREAMS];
};

// Residual streams [rows, width] mixed for each question [questions, width]: a
// stream's row brought to a root mean square of one weighs in by the softmax of
// its answers over sqrt(width). out [questions, rows, width]. Grid (rows).
extern "C" __global__ void ink_mix_f32(Streams streams, const float* __restrict__ asks,
                                       float* __restrict__ out, const int count,
                                       const int questions, const int rows, const int width,
                                       const float eps) {
    __shared__ float part[WARPS][MOST_STREAMS][1 + MOST_ASKS];
    __shared__ float unit[MOST_STREAMS];
    __shared__ float share[MOST_ASKS][MOST_STREAMS];
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const size_t at = (size_t)blockIdx.x * width;
    for (int s = 0; s < count; ++s) {
        const float* x = streams.at[s] + at;
        float sum[1 + MOST_ASKS] = {0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = tid; i < width; i += BLOCK) {
            const float v = x[i];
            sum[0] += v * v;
            for (int q = 0; q < questions; ++q) sum[1 + q] += v * asks[(size_t)q * width + i];
        }
        for (int k = 0; k <= questions; ++k) {
            const float all = warp_sum(sum[k]);
            if (lane == 0) part[warp][s][k] = all;
        }
    }
    __syncthreads();
    if (tid < count) {
        float sum = 0.f;
        for (int w = 0; w < WARPS; ++w) sum += part[w][tid][0];
        unit[tid] = 1.f / sqrtf(sum / (float)width + eps);
    }
    __syncthreads();
    if (tid < questions) {
        const float scale = 1.f / sqrtf((float)width);
        float answers[MOST_STREAMS], most = -INFINITY, sum = 0.f;
        for (int s = 0; s < count; ++s) {
            float dot = 0.f;
            for (int w = 0; w < WARPS; ++w) dot += part[w][s][1 + tid];
            answers[s] = dot * unit[s] * scale;
            most = fmaxf(most, answers[s]);
        }
        for (int s = 0; s < count; ++s) {
            answers[s] = expf(answers[s] - most);
            sum += answers[s];
        }
        for (int s = 0; s < count; ++s) share[tid][s] = answers[s] * unit[s] / sum;
    }
    __syncthreads();
    for (int i = tid; i < width; i += BLOCK) {
        float mixed[MOST_ASKS] = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < count; ++s) {
            const float v = streams.at[s][at + i];
            for (int q = 0; q < questions; ++q) mixed[q] += share[q][s] * v;
        }
        for (int q = 0; q < questions; ++q) {
            out[((size_t)q * rows) * width + at + i] = mixed[q];
        }
    }
}

// A row and its message side by side, each brought to a root mean square of
// one: out [rows, 2 * width]. Grid (2, rows).
extern "C" __global__ void ink_pair_f32(const float* __restrict__ now,
                                        const float* __restrict__ message, float* __restrict__ out,
                                        const int width, const float eps) {
    __shared__ float part[WARPS];
    const int tid = threadIdx.x;
    const float* x = (blockIdx.x == 0 ? now : message) + (size_t)blockIdx.y * width;
    float* to = out + ((size_t)blockIdx.y * 2 + blockIdx.x) * width;
    float sum = 0.f;
    for (int i = tid; i < width; i += BLOCK) sum += x[i] * x[i];
    sum = warp_sum(sum);
    if (tid % WARP == 0) part[tid / WARP] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < WARPS; ++w) sum += part[w];
    const float unit = 1.f / sqrtf(sum / (float)width + eps);
    for (int i = tid; i < width; i += BLOCK) to[i] = x[i] * unit;
}

// x - tanh(forget) * x + tanh(gain) * message, a value a thread.
extern "C" __global__ void ink_fold_f32(const float* __restrict__ x,
                                        const float* __restrict__ message,
                                        const float* __restrict__ forget,
                                        const float* __restrict__ gain, float* __restrict__ out,
                                        const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] - tanhf(forget[i]) * x[i] + tanhf(gain[i]) * message[i];
}

// A short convolution over x [rows, channels]: each row with the `kept` before
// it, by taps [kept + 1, channels] (lag 0 first) and, with `by_row` [rows,
// heads, kept + 1], taps the row makes itself, one a head of `each` channels.
// `window` [all, kept] holds the rows before the first, oldest first, of every
// convolution of the layer: this one's channels start at `first`. Writes out
// [rows, channels], this convolution's part of the window after the step
// (`window_out`, another buffer) and, with `inputs` [rows, all], its x beside
// the others'. Grid (channels / 128, rows).
extern "C" __global__ void ink_convolve_f32(
    const float* __restrict__ x, const float* __restrict__ window, const float* __restrict__ taps,
    const float* by_row, float* __restrict__ out, float* __restrict__ window_out, float* inputs,
    const int rows, const int channels, const int first, const int all, const int kept,
    const int each, const float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (c >= channels) return;
    const float* before = window + (size_t)(first + c) * kept;
    const int lags = kept + 1;
    const float own = x[(size_t)row * channels + c];
    float sum = own;
    for (int lag = 0; lag < lags; ++lag) {
        const int at = row - lag;
        const float from = at >= 0 ? x[(size_t)at * channels + c] : before[kept + at];
        float tap = taps[(size_t)lag * channels + c];
        if (by_row) tap += by_row[((size_t)row * (channels / each) + c / each) * lags + lag];
        sum += from * tap;
    }
    out[(size_t)row * channels + c] = sum * scale;
    if (inputs) inputs[(size_t)row * all + first + c] = own;
    if (row == rows - 1) {
        for (int t = 0; t < kept; ++t) {
            const int at = rows - kept + t;
            window_out[(size_t)(first + c) * kept + t] =
                at >= 0 ? x[(size_t)at * channels + c] : before[kept + at];
        }
    }
}

// Heads of `width` values, x [rows, heads, width]. `most` > 0: each times
// `weight` [heads, width] where there is one, then shortened to a length of
// `most` where it is longer, then times 1 + log_alpha * ln(position /
// log_floor) past `log_floor` positions (log_alpha 0: not at all). `most` 0:
// brought to a root mean square of one. out keeps the order, or is [heads,
// rows, width] (`heads_first`). Grid (heads, rows).
extern "C" __global__ void ink_heads_f32(const float* __restrict__ x, const float* weight,
                                         float* __restrict__ out, const int rows, const int heads,
                                         const int width, const int heads_first, const float most,
                                         const float eps, const int index_pos,
                                         const float log_floor, const float log_alpha) {
    __shared__ float part[4];
    const int tid = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    const float* from = x + ((size_t)row * heads + head) * width;
    float* to = out + (heads_first ? (size_t)head * rows + row : (size_t)row * heads + head) * width;
    const float* by = weight ? weight + (size_t)head * width : nullptr;
    float sum = 0.f;
    for (int i = tid; i < width; i += 128) {
        const float v = by ? from[i] * by[i] : from[i];
        sum += v * v;
    }
    sum = warp_sum(sum);
    if (tid % WARP == 0) part[tid / WARP] = sum;
    __syncthreads();
    sum = part[0] + part[1] + part[2] + part[3];
    float times;
    if (most > 0.f) {
        times = fminf(most / fmaxf(sqrtf(sum), 1e-30f), 1.f);
        if (log_alpha != 0.f) {
            const float past = (float)(index_pos + row + 1) / log_floor;
            times *= 1.f + log_alpha * logf(fmaxf(past, 1.f));
        }
    } else {
        times = 1.f / sqrtf(sum / (float)width + eps);
    }
    for (int i = tid; i < width; i += 128) to[i] = (by ? from[i] * by[i] : from[i]) * times;
}

// One query head of one row over the keys held, gated: q [rows, heads, d], the
// half cache k and v (kv heads `k_head` / `v_head` halves apart, rows `d`),
// `relative` [rows, heads, r] against `distances` [reach, r] (nearest first; a
// key farther back gains nothing), `sinks` [rows, heads] in the softmax with no
// value, `gate` [rows, heads, d] through its sigmoid. `scratch` [rows, heads,
// held]. A warp takes a key, its lanes the key's values. out [rows, heads, d].
// Grid (heads, rows).
extern "C" __global__ void ink_attend_f16(
    const float* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ relative, const float* __restrict__ distances,
    const float* __restrict__ sinks, const float* __restrict__ gate, float* __restrict__ scratch,
    float* __restrict__ out, const long long k_head, const long long v_head, const int heads,
    const int repeats, const int d, const int r, const int held, const int held_from,
    const int index_pos, const int window, const int reach, const float scale) {
    __shared__ float part[WARPS];
    __shared__ float values[WARPS][MOST_WIDE];
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int head = blockIdx.x, row = blockIdx.y;
    const size_t mine = (size_t)row * heads + head;
    const float *ask = q + mine * d, *far = relative + mine * r;
    k += (long long)(head / repeats) * k_head;
    v += (long long)(head / repeats) * v_head;
    scratch += mine * held;
    // The keys this row may read: none after it, none before its window.
    const int last = index_pos + row - held_from;
    int from = window > 0 ? last - window + 1 : 0;
    if (from < 0) from = 0;
    const int to = last + 1 < held ? last + 1 : held;

    float most = -INFINITY;
    for (int key = from + warp; key < to; key += WARPS) {
        const __half* at = k + (long long)key * d;
        float sum = 0.f;
        for (int i = lane; i < d; i += WARP) sum += ask[i] * __half2float(at[i]);
        sum *= scale;
        const int back = last - key;
        if (back < reach) {
            const float* gain = distances + (size_t)back * r;
            for (int i = lane; i < r; i += WARP) sum += far[i] * gain[i];
        }
        sum = warp_sum(sum);
        most = fmaxf(most, sum);
        if (lane == 0) scratch[key] = sum;
    }
    if (lane == 0) part[warp] = most;
    __syncthreads();
    const float sink = sinks[mine];
    most = sink;
    for (int w = 0; w < WARPS; ++w) most = fmaxf(most, part[w]);
    __syncthreads();

    float acc[MOST_WIDE / WARP] = {0.f};
    float total = 0.f;
    for (int key = from + warp; key < to; key += WARPS) {
        const float share = expf(scratch[key] - most);
        total += share;
        const __half* at = v + (long long)key * d;
        for (int i = lane, n = 0; i < d; i += WARP, ++n) acc[n] += share * __half2float(at[i]);
    }
    if (lane == 0) part[warp] = total;
    for (int i = lane, n = 0; i < d; i += WARP, ++n) values[warp][i] = acc[n];
    __syncthreads();
    if (tid < d) {
        float all = expf(sink - most), sum = 0.f;
        for (int w = 0; w < WARPS; ++w) {
            all += part[w];
            sum += values[w][tid];
        }
        out[mine * d + tid] = sum / all / (1.f + expf(-gate[mine * d + tid]));
    }
}

// A prompt's scores [heads, rows, held], in place: times `scale`, what a key's
// distance is worth added (`near` [heads, rows, reach + 1], nearest first), then
// the share of it each key is given beside the row's sink [rows, heads], which
// has no value. A key the row may not read is given none. Grid (heads, rows).
extern "C" __global__ void ink_share_f32(float* __restrict__ scores,
                                         const float* __restrict__ near,
                                         const float* __restrict__ sinks, const int rows,
                                         const int heads, const int held, const int held_from,
                                         const int index_pos, const int window, const int reach,
                                         const float scale) {
    __shared__ float part[WARPS];
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int head = blockIdx.x, row = blockIdx.y;
    const size_t mine = (size_t)head * rows + row;
    float* score = scores + mine * held;
    near += mine * (reach + 1);
    const int last = index_pos + row - held_from;
    int from = window > 0 ? last - window + 1 : 0;
    if (from < 0) from = 0;
    const int to = last + 1 < held ? last + 1 : held;

    float most = -INFINITY;
    for (int key = tid; key < held; key += BLOCK) {
        if (key < from || key >= to) continue;
        float sum = score[key] * scale;
        const int back = last - key;
        if (back < reach) sum += near[back];
        score[key] = sum;
        most = fmaxf(most, sum);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, offset, WARP));
    }
    if (lane == 0) part[warp] = most;
    __syncthreads();
    const float sink = sinks[(size_t)row * heads + head];
    most = sink;
    for (int w = 0; w < WARPS; ++w) most = fmaxf(most, part[w]);
    __syncthreads();
    float total = 0.f;
    for (int key = tid; key < held; key += BLOCK) {
        if (key < from || key >= to) continue;
        const float share = expf(score[key] - most);
        score[key] = share;
        total += share;
    }
    total = warp_sum(total);
    if (lane == 0) part[warp] = total;
    __syncthreads();
    total = expf(sink - most);
    for (int w = 0; w < WARPS; ++w) total += part[w];
    for (int key = tid; key < held; key += BLOCK) {
        score[key] = key < from || key >= to ? 0.f : score[key] / total;
    }
}
