// SwarmLLM patch: a turned weight's input (`candle-core/src/quantized/turn.rs`): each
// run of `block` columns times its signs, then its Walsh-Hadamard transform; or, `back`,
// a stored row's transform and then the signs. One CUDA block a run, the run in shared
// memory. `swarm_turn_rows`'s sums are the processor's, pair for pair in the same order,
// and its one multiply is never fused with a sum: both give the same bits.
// `swarm_turn_planar`, which a product reads, takes the stages in another order.
#pragma once

// Where value `i` of the order the weight was turned in stands in the input:
// `repeats` runs of `groups` heads arrive, `groups` runs of `repeats` are read.
static __device__ __forceinline__ int turned_from(const int i, const int each, const int groups, const int repeats) {
    if (repeats == 1) {
        return i;
    }
    const int head = i / each;
    return ((head % repeats) * groups + head / repeats) * each + i % each;
}

// The transform of `block` values in shared memory, by every thread of the block.
static __device__ __forceinline__ void hadamard(float * v, const int block) {
    for (int half = 1; half < block; half *= 2) {
        __syncthreads();
        for (int pair = threadIdx.x; pair < block/2; pair += blockDim.x) {
            const int lo = ((pair & ~(half - 1)) << 1) | (pair & (half - 1));
            const float a = v[lo];
            const float b = v[lo + half];
            v[lo]        = a + b;
            v[lo + half] = a - b;
        }
    }
    __syncthreads();
}

extern "C" __global__ void swarm_turn_rows(
    const float * __restrict__ x, const float * __restrict__ scaled, float * __restrict__ y,
    const int width, const int block, const int each, const int groups, const int repeats, const int back) {
    extern __shared__ float swarm_turn_smem[];
    float * v = swarm_turn_smem;

    const int first = blockIdx.x*block;
    x += (int64_t) blockIdx.y*width;
    y += (int64_t) blockIdx.y*width;

    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        v[i] = back ? x[first + i] : __fmul_rn(x[turned_from(first + i, each, groups, repeats)], scaled[first + i]);
    }
    hadamard(v, block);
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        if (back) {
            y[turned_from(first + i, each, groups, repeats)] = __fmul_rn(v[i], scaled[first + i]);
        } else {
            y[first + i] = v[i];
        }
    }
}

// An input turned AND made eight-bit in one launch, in the planes `swarm_ptq1_0_rows`
// reads: of a row of `width` values in K = width/128 blocks, plane `t` (0 to 7) is the
// K runs of 16 bytes that are values 16*t to 16*t + 15 of their blocks, and the ninth
// the K fours of (scale, whole sum), one for each 32 values. As large as Q8_1's rows,
// with its scales. Prior art: PrismML's llama.cpp, `mmvq-ptq1_0.cuh`, whose point it is
// that a thread takes a block's 128 values in nine aligned loads and keeps them for
// several rows of the weight.
struct swarm_planar_scale {
    half  d;
    short sum;
};

// The transform's passes of 2^LOG values, `half` apart, by every thread of the block: a
// group of stages in registers, so 512 values take three waits for the others and not nine.
template <int LOG>
static __device__ __forceinline__ void hadamard_pass(float * v, const int block, const int half) {
    constexpr int N = 1 << LOG;
    for (int group = threadIdx.x; group < block/N; group += blockDim.x) {
        const int base = (group / half)*half*N + group % half;
        float r[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            r[i] = v[base + i*half];
        }
#pragma unroll
        for (int s = 1; s < N; s *= 2) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                if (!(i & s)) {
                    const float a = r[i];
                    const float b = r[i + s];
                    r[i]     = a + b;
                    r[i + s] = a - b;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            v[base + i*half] = r[i];
        }
    }
}

// Each run of `block` columns is done by block/part blocks of threads. Every one of them
// reads the whole run and folds it onto its own `part` outputs — the transform's stages
// from `part` up, for those outputs alone: a sum of block/part values — and then does the
// stages below on them. One block a run was the limit: 4,096 columns took 22 us, by parts
// of 256 they take 7 (RTX 3070 Laptop, one launch timed; 1,024 columns 6.5 and 4.4).
// The other order of the stages rounds a sum otherwise, in its last place.
extern "C" __global__ void swarm_turn_planar(
    const float * __restrict__ x, const float * __restrict__ scaled, char * __restrict__ y,
    const int width, const int block, const int part, const int each, const int groups, const int repeats) {
    extern __shared__ float swarm_turn_smem[];
    float * v = swarm_turn_smem;

    const int first = blockIdx.x*part;
    const int mine = first % block / part;
    const int begin = first - mine*part;
    const int plane = width/8; // K runs of 16 bytes
    x += (int64_t) blockIdx.y*width;
    y += (int64_t) blockIdx.y*(9*plane);

    for (int i = threadIdx.x; i < part; i += blockDim.x) {
        float sum = 0.0f;
        for (int s = 0; s < block/part; ++s) {
            const int at = begin + s*part + i;
            const float a = __fmul_rn(x[turned_from(at, each, groups, repeats)], scaled[at]);
            sum += __popc(s & mine) & 1 ? -a : a;
        }
        v[i] = sum;
    }
    for (int half = 1; half < part;) {
        __syncthreads();
        const int left = part/half;
        if (left >= 8) {
            hadamard_pass<3>(v, part, half);
            half *= 8;
        } else if (left >= 4) {
            hadamard_pass<2>(v, part, half);
            half *= 4;
        } else {
            hadamard_pass<1>(v, part, half);
            half *= 2;
        }
    }
    __syncthreads();
    // A warp a run of 32 values, as `quantize_q8_1`.
    const int lane = threadIdx.x % WARP_SIZE;
    for (int run = threadIdx.x / WARP_SIZE; run < part/32; run += blockDim.x / WARP_SIZE) {
        const float xi = v[32*run + lane];
        const float amax = warp_reduce_max(fabsf(xi));
        const float d = amax / 127;
        const int q = amax == 0.0f ? 0 : (int) roundf(xi / d);
        const int sum = (int) warp_reduce_sum((float) q); // at most 32 * 127

        const int at = first + 32*run + lane;
        y[(at%128)/16*plane + at/128*16 + at%16] = (char) q;
        if (lane == 0) {
            // Its place in its 128 values, not in this CUDA block: a run of 64 is half of them.
            swarm_planar_scale * ds = (swarm_planar_scale *) (y + 8*plane + at/128*16) + at%128/32;
            ds->d = __float2half(d);
            ds->sum = (short) sum;
        }
    }
}

// PTQ1_0 weights by 1 to 8 rows of planar activations. An item of work is `ROWS` rows of
// the weight at one of its K blocks; `rows_a_block` rows, all their K blocks, are one CUDA
// block's items, so a weight of 40 blocks a row keeps every one of 128 threads at work. An
// item's sums go through shared memory and are added up in an order that only the weight's
// width sets: a row's product is the same bits however many rows are beside it.
template <int COLS, int ROWS>
static __device__ __forceinline__ void swarm_ptq1_0_item(
    const block_ptq1_0 * const (&bq)[ROWS], const int4 * const (&y)[COLS], const int plane, const int kb,
    float (&out)[COLS][ROWS]) {
    int4 scales[COLS];
    int   sums[COLS][ROWS];
    float total[COLS][ROWS];
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        scales[j] = y[j][8*plane + kb];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            sums[j][i] = 0;
            total[j][i] = 0.0f;
        }
    }
    // Word `w` of a block's 32 has been added: at the end of a run of 32 values, its scale.
    auto add = [&](const int i, const int w, const uint32_t values, const int4 (&u)[COLS]) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const int four = w%4 == 0 ? u[j].x : w%4 == 1 ? u[j].y : w%4 == 2 ? u[j].z : u[j].w;
            sums[j][i] = ggml_cuda_dp4a(four, (int) values, sums[j][i]);
        }
    };
    auto end_of_run = [&](const int run) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const swarm_planar_scale ds = ((const swarm_planar_scale *) &scales[j])[run];
            const float d = __half2float(ds.d);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                // The values were taken 0 to 2: the activations' own sum is off here.
                total[j][i] = __fmaf_rn(d, (float) (sums[j][i] - ds.sum), total[j][i]);
                sums[j][i] = 0;
            }
        }
    };
    auto load = [&](const int t, int4 (&u)[COLS]) {
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            u[j] = y[j][t*plane + kb];
        }
    };

    uint32_t low[ROWS][4];
    uint32_t high[ROWS][4];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = ((const uint32_t *) bq[i]->qs)[g];
            low[i][g]  = __byte_perm(packed, 0, 0x4140);
            high[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
    int4 u[COLS];
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        load(n, u);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                add(i, 4*n + g, next_trits(low[i][g], high[i][g]), u);
            }
        }
        if (n == 1) { end_of_run(0); }
        if (n == 3) { end_of_run(1); }
    }
    half d[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = ((const uint32_t *) bq[i]->qs)[4 + g];
            low[i][g]  = __byte_perm(packed, 0, 0x4140);
            high[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        if (n%2 == 0) {
            load(5 + n/2, u);
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                add(i, 20 + 2*n + g, next_trits(low[i][g], high[i][g]), u);
            }
        }
        if (n == 1) { end_of_run(2); }
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const uint32_t last = ((const uint32_t *) bq[i]->qs)[6];
        d[i] = __ushort_as_half((unsigned short) (last >> 16));
        uint32_t four = __byte_perm(last, 0, 0x4140);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t a = four * 3;
            const uint32_t b = (a & 0x00FF00FF) * 3;
            four = b & 0x00FF00FF;
            add(i, 30 + n, __byte_perm(a, b, 0x7531), u);
        }
    }
    end_of_run(3);
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            out[j][i] = __fmul_rn(__half2float(d[i]), total[j][i]);
        }
    }
}

template <int COLS, int ROWS>
static __device__ __forceinline__ void swarm_ptq1_0_product(
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
    const int blocks, const int nrows, const int rows_a_block) {
    extern __shared__ float swarm_ptq1_0_smem[];
    float * partial = swarm_ptq1_0_smem;
    const block_ptq1_0 * x = (const block_ptq1_0 *) vx;
    const int row0 = blockIdx.x*rows_a_block;

    const int4 * y[COLS];
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        y[j] = (const int4 *) vy + (int64_t) j*9*blocks;
    }
    for (int item = threadIdx.x; item < rows_a_block/ROWS*blocks; item += blockDim.x) {
        const int first = item/blocks*ROWS;
        const int kb = item%blocks;
        const block_ptq1_0 * bq[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // Past the last row that one again, written nowhere.
            const int row = row0 + first + i;
            bq[i] = x + (int64_t) (row < nrows ? row : nrows - 1)*blocks + kb;
        }
        float out[COLS][ROWS];
        swarm_ptq1_0_item<COLS, ROWS>(bq, y, blocks, kb, out);
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                partial[((j*rows_a_block + first + i)*blocks) + kb] = out[j][i];
            }
        }
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    for (int p = threadIdx.x / WARP_SIZE; p < COLS*rows_a_block; p += blockDim.x / WARP_SIZE) {
        float sum = 0.0f;
        for (int kb = lane; kb < blocks; kb += WARP_SIZE) {
            sum += partial[p*blocks + kb];
        }
        sum = warp_reduce_sum(sum);
        const int row = row0 + p%rows_a_block;
        if (lane == 0 && row < nrows) {
            dst[(int64_t) (p/rows_a_block)*nrows + row] = sum;
        }
    }
}

// Two rows an item at every count of columns: 27B-sized products at 1 column 61.7 us (one
// row 65.3, four 72.4; the read alone 52.7), at 2 columns 75.8 (four 80.9).
#define SWARM_PTQ1_0_ROWS(COLS) \
extern "C" __global__ void swarm_ptq1_0_rows##COLS( \
    const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst, \
    const int blocks, const int nrows, const int rows_a_block) { \
    swarm_ptq1_0_product<COLS, 2>(vx, vy, dst, blocks, nrows, rows_a_block); \
}
SWARM_PTQ1_0_ROWS(1)
SWARM_PTQ1_0_ROWS(2)
SWARM_PTQ1_0_ROWS(3)
SWARM_PTQ1_0_ROWS(4)
SWARM_PTQ1_0_ROWS(5)
SWARM_PTQ1_0_ROWS(6)
SWARM_PTQ1_0_ROWS(7)
SWARM_PTQ1_0_ROWS(8)
