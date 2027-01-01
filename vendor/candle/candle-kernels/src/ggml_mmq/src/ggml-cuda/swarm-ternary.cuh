// SwarmLLM patch: the Ternary Bonsai uploads' two own formats, PQ2_0 and PTQ1_0
// (`candle-core/src/quantized/grid_quants.rs`), for MMQ: into the tile Q2_0 fills, eight-bit
// values and a scale for each 32, and so its products and its tile shapes. llama.cpp has
// neither type.
#pragma once

#define QK_TERNARY 128
typedef struct {
    ggml_half d;
    uint8_t qs[QK_TERNARY / 4];
} block_pq2_0;
static_assert(sizeof(block_pq2_0) == 34, "wrong pq2_0 block size/padding");

typedef struct {
    uint8_t qs[24];
    uint8_t qh[2];
    ggml_half d;
} block_ptq1_0;
static_assert(sizeof(block_ptq1_0) == 28, "wrong ptq1_0 block size/padding");

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PQ2_0> {
    static constexpr int qk = QK_TERNARY;
    static constexpr int qr = 1;
    static constexpr int qi = QK_TERNARY / 32;
    static constexpr int bs = sizeof(block_pq2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> {
    static constexpr int qk = QK_TERNARY;
    static constexpr int qr = 1;
    static constexpr int qi = QK_TERNARY / 32;
    static constexpr int bs = sizeof(block_ptq1_0);
};

// Where a tile's values and scales stand: `x_qs[i*qs_stride + word]`, a word four values,
// and `x_df[i*df_stride + i/df_pad + run]`, a run 32 (as `ggml_cuda_mmq_load_tiles_q2_0`).
template <ggml_type type, int J, bool fallback> struct swarm_ternary_tile {
    static constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback) / ggml_cuda_get_physical_warp_size();
    static constexpr int I      = ggml_cuda_mmq_get_I(type, J, fallback);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    static constexpr int qs_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    static constexpr int df_at     = 2*MMQ_TILE_NE_K;
    static constexpr int df_stride = qs_stride;
    static constexpr int df_pad    = I;
#else
    static constexpr int qs_stride = 2*MMQ_TILE_NE_K + 1;
    static constexpr int df_at     = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I).qs;
    static constexpr int df_stride = 2*MMQ_TILE_NE_K/QI8_0;
    static constexpr int df_pad    = QI8_0/2;
#endif
};

static constexpr __device__ int swarm_ternary_blocks = MMQ_ITER_K / QK_TERNARY;

// Each block's one scale, for each of its four runs.
template <ggml_type type, int J, bool fallback, typename block_t>
static __device__ __forceinline__ void swarm_mmq_load_ternary_scales(
        const block_t * __restrict__ x, float * __restrict__ x_df, const int i_max, const int stride) {
    using tile = swarm_ternary_tile<type, J, fallback>;
    constexpr int runs = MMQ_ITER_K / QK8_0;
    const int run = threadIdx.x % runs;
#pragma unroll
    for (int i0 = 0; i0 < tile::I; i0 += tile::nwarps) {
        const int i = fallback ? min(i0 + int(threadIdx.y), i_max) : i0 + int(threadIdx.y);
        x_df[i*tile::df_stride + i/tile::df_pad + run] = x[i*stride + run/(QK_TERNARY/QK8_0)].d;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void swarm_mmq_load_tiles_pq2_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    using tile = swarm_ternary_tile<type, J, fallback>;
    // A thread takes 32 values: a run.
    constexpr int threads_per_block = QK_TERNARY / 32;
    constexpr int threads_per_row   = swarm_ternary_blocks * threads_per_block;
    constexpr int nrows = ggml_cuda_get_physical_warp_size() / threads_per_row;

    const block_pq2_0 * blocks = (const block_pq2_0 *) x + kbx0;
    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / threads_per_block;
    const int kqsx = txi % threads_per_block;

#pragma unroll
    for (int i0 = 0; i0 < tile::I; i0 += nrows*tile::nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const uint16_t * qxi = (const uint16_t *) blocks[i*stride + kbx].qs + 4*kqsx;
        int * out = x_tile + i*tile::qs_stride + 32*kbx + 8*kqsx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = qxi[j];
            const uint32_t qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const uint32_t qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            out[2*j + 0] = __byte_perm(qe, qo, 0x5140);
            out[2*j + 1] = __byte_perm(qe, qo, 0x7362);
        }
    }

    swarm_mmq_load_ternary_scales<type, J, fallback>(blocks, (float *) (x_tile + tile::df_at), i_max, stride);
}

// Four values, -1 to 1, off the top of four bytes kept two a word, and what is left.
static __device__ __forceinline__ int swarm_next_trits(uint32_t & low, uint32_t & high) {
    const uint32_t a = low * 3;
    const uint32_t b = high * 3;
    low  = a & 0x00FF00FF;
    high = b & 0x00FF00FF;
    // 0 to 2 a byte, less one each, with no borrow between them.
    return ((__byte_perm(a, b, 0x7531) | 0x80808080) - 0x01010101) ^ 0x80808080;
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void swarm_mmq_load_tiles_ptq1_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    using tile = swarm_ternary_tile<type, J, fallback>;
    // Six threads take a word of five values a byte each, the seventh the two bytes of four
    // values, and the eighth is over.
    constexpr int threads_per_block = 8;
    constexpr int threads_per_row   = swarm_ternary_blocks * threads_per_block;
    constexpr int nrows = ggml_cuda_get_physical_warp_size() / threads_per_row;

    const block_ptq1_0 * blocks = (const block_ptq1_0 *) x + kbx0;
    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / threads_per_block;
    const int lane = txi % threads_per_block;

#pragma unroll
    for (int i0 = 0; i0 < tile::I; i0 += nrows*tile::nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_ptq1_0 * bxi = blocks + i*stride + kbx;
        int * out = x_tile + i*tile::qs_stride + 32*kbx;

        if (lane < 6) {
            const uint16_t * qxi = (const uint16_t *) bxi->qs + 2*lane;
            uint32_t low  = __byte_perm(qxi[0], 0, 0x4140);
            uint32_t high = __byte_perm(qxi[1], 0, 0x4140);
            const int first = lane < 4 ? lane : 20 + (lane - 4);
            const int step  = lane < 4 ? 4 : 2;
#pragma unroll
            for (int n = 0; n < 5; ++n) {
                out[first + n*step] = swarm_next_trits(low, high);
            }
        } else if (lane == 6) {
            // Bytes 120 + 2*n + m: two values of each of the two bytes a word.
            uint32_t four = __byte_perm(*(const uint16_t *) bxi->qh, 0, 0x4140);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t a = four * 3;
                const uint32_t b = (a & 0x00FF00FF) * 3;
                four = b & 0x00FF00FF;
                out[30 + n] = ((__byte_perm(a, b, 0x7531) | 0x80808080) - 0x01010101) ^ 0x80808080;
            }
        }
    }

    swarm_mmq_load_ternary_scales<type, J, fallback>(blocks, (float *) (x_tile + tile::df_at), i_max, stride);
}
