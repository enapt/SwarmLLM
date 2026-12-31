// SwarmLLM patch: llama.cpp's low-bit formats (FUTURE_WORK #404) on a card —
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M and Q2_0: their blocks,
// their products with a Q8_1 activation, and eight values of a block read back.
// One header for `quantized.cu` and `moe/gguf.cuh`, included where both have
// `block_q8_1`, `get_int_b2`, `get_int_b4` and `ggml_cuda_dp4a`.
//
// The products are llama.cpp's (`ggml-cuda/vecdotq.cuh`, `vec_dot_iq*_q8_1`,
// `vec_dot_q2_0_q8_1`) in candle's signature, `vbq` the block itself. IQ2 and
// IQ3_XXS multiply by the odd scale and an eighth (a quarter) in float where
// llama.cpp divides the whole number and drops the rest.
#pragma once

#include "grid_tables.cuh"

#define QI2_XXS (QK_K / 16)
typedef struct {
    half     d;
    uint16_t qs[QK_K / 8];      // a run of 32: four 8-bit rows, 28 sign bits, a 4-bit scale
} block_iq2_xxs;
static_assert(sizeof(block_iq2_xxs) == 66, "wrong iq2_xxs block size/padding");

#define QI2_XS (QK_K / 16)
typedef struct {
    half     d;
    uint16_t qs[QK_K / 8];      // a group of 8: a 9-bit row, 7 sign bits
    uint8_t  scales[QK_K / 32]; // 4 bits every 16 values
} block_iq2_xs;
static_assert(sizeof(block_iq2_xs) == 74, "wrong iq2_xs block size/padding");

#define QI2_S (QK_K / 16)
typedef struct {
    half    d;
    uint8_t qs[QK_K / 4];       // each group's row, its low byte; then its signs
    uint8_t qh[QK_K / 32];      // and the rows' two high bits
    uint8_t scales[QK_K / 32];
} block_iq2_s;
static_assert(sizeof(block_iq2_s) == 82, "wrong iq2_s block size/padding");

#define QI3_XXS (QK_K / 16)
typedef struct {
    half    d;
    uint8_t qs[3 * QK_K / 8];   // a row every 4 values; then 28 sign bits and a scale a run
} block_iq3_xxs;
static_assert(sizeof(block_iq3_xxs) == 98, "wrong iq3_xxs block size/padding");

#define QI3_S (QK_K / 16)
typedef struct {
    half    d;
    uint8_t qs[QK_K / 4];       // a row every 4 values, its low byte
    uint8_t qh[QK_K / 32];      // and its high bit
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];  // 4 bits every 32 values
} block_iq3_s;
static_assert(sizeof(block_iq3_s) == 110, "wrong iq3_s block size/padding");

#define QI1_S (QK_K / 32)
typedef struct {
    half     d;
    uint8_t  qs[QK_K / 8];      // each group's row, its low byte
    uint16_t qh[QK_K / 32];     // a run: four rows' 3 high bits, a 3-bit scale, the shift
} block_iq1_s;
static_assert(sizeof(block_iq1_s) == 50, "wrong iq1_s block size/padding");

#define QI1_M (QK_K / 32)
typedef struct {
    uint8_t  qs[QK_K / 8];
    uint8_t  qh[QK_K / 16];     // a group: 3 high bits and its own shift
    uint16_t scales[QK_K / 64]; // four 3-bit scales; and a nibble of the block's f16
} block_iq1_m;
static_assert(sizeof(block_iq1_m) == 56, "wrong iq1_m block size/padding");

#define QK2_0 64
#define QI2_0 (QK2_0 / 32)
typedef struct {
    half    d;
    uint8_t qs[QK2_0 / 4];      // 2 bits a value: -1, 0, 1, 2
} block_q2_0;
static_assert(sizeof(block_q2_0) == 18, "wrong q2_0 block size/padding");

// An IQ1 row is shifted by this much, up or down.
#define IQ1_SHIFT 0.125f

// Eight signs, a bit each, from seven: the eighth makes the number of negative
// values even.
static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    return v ^ p << 7;
}

// Four magnitudes against four activations, `signs`' low four bits theirs. A
// negative row is its bits turned over and one added, and the ones are summed as
// a product of their own: the byte-wise `__vcmpne4` and `__vsub4` this replaces
// are emulated since Maxwell, and cost more than all the rest (2027-01-01).
static __device__ __forceinline__ int dot_signed(const uint32_t row, const uint32_t signs, const int q, int sumi) {
    // Bit i to byte i.
    const uint32_t ones = ((signs & 0x0F) * 0x00204081u) & 0x01010101u;
    sumi = ggml_cuda_dp4a((int) ones, q, sumi);
    return ggml_cuda_dp4a((int) (row ^ (ones * 0xFFu)), q, sumi);
}

// The sum of a group of eight: two rows of four, against `q8`'s ints `at`, `at + 1`.
static __device__ __forceinline__ int dot_group(
    const uint32_t first, const uint32_t second, const uint32_t signs, const int8_t * q8, const int at, int sumi) {
    sumi = dot_signed(first,  signs, get_int_b4(q8, at + 0), sumi);
    return dot_signed(second, signs >> 4, get_int_b4(q8, at + 1), sumi);
}

static __device__ __forceinline__ float iq1_m_scale(const block_iq1_m * b) {
    const uint16_t * sc = b->scales;
    const uint16_t bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    __half_raw raw;
    raw.x = bits;
    return __half2float(half(raw));
}

// `iqs` steps by 2 (QI 16, VDR 2): a run of 32 values a call, against the
// activation block that meets it.
#define VDR_IQ2_XXS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq;
    const block_q8_1 * bq8 = bq8_1 + iqs/2;

    const uint32_t rows  = get_int_b2(bq2->qs, iqs);
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 row = ((const uint2 *) iq2xxs_grid)[(rows >> (8*l)) & 0xFF];
        sumi = dot_group(row.x, row.y, unpack_ksigns((aux32 >> (7*l)) & 0x7F), bq8->qs, 2*l, sumi);
    }
    sumi *= 2*(aux32 >> 28) + 1;

    return 0.125f * __half2float(bq2->d) * __low2float(bq8->ds) * sumi;
}

#define VDR_IQ2_XS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq;
    const int run = iqs/2;
    const block_q8_1 * bq8 = bq8_1 + run;

    int sumi[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint16_t q = bq2->qs[4*run + l];
        const uint2 row = ((const uint2 *) iq2xs_grid)[q & 0x1FF];
        sumi[l/2] = dot_group(row.x, row.y, unpack_ksigns(q >> 9), bq8->qs, 2*l, sumi[l/2]);
    }
    const int sum = sumi[0] * (2*(bq2->scales[run] & 0x0F) + 1) + sumi[1] * (2*(bq2->scales[run] >> 4) + 1);

    return 0.125f * __half2float(bq2->d) * __low2float(bq8->ds) * sum;
}

#define VDR_IQ2_S_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq;
    const int run = iqs/2;
    const block_q8_1 * bq8 = bq8_1 + run;

    const uint32_t rows  = get_int_b2(bq2->qs, run);
    const uint32_t signs = get_int_b2(bq2->qs, QK_K/32 + run);
    const int qh = bq2->qh[run];

    int sumi[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 row = ((const uint2 *) iq2s_grid)[((rows >> (8*l)) & 0xFF) | ((qh << (8 - 2*l)) & 0x300)];
        sumi[l/2] = dot_group(row.x, row.y, signs >> (8*l), bq8->qs, 2*l, sumi[l/2]);
    }
    const int sum = sumi[0] * (2*(bq2->scales[run] & 0x0F) + 1) + sumi[1] * (2*(bq2->scales[run] >> 4) + 1);

    return 0.125f * __half2float(bq2->d) * __low2float(bq8->ds) * sum;
}

#define VDR_IQ3_XXS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq;
    const int run = iqs/2;
    const block_q8_1 * bq8 = bq8_1 + run;

    const uint32_t rows[2] = {(uint32_t) get_int_b2(bq3->qs, iqs), (uint32_t) get_int_b2(bq3->qs, iqs + 1)};
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + run);

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t pair = rows[l/2] >> (16*(l%2));
        sumi = dot_group(iq3xxs_grid[pair & 0xFF], iq3xxs_grid[(pair >> 8) & 0xFF],
            unpack_ksigns((aux32 >> (7*l)) & 0x7F), bq8->qs, 2*l, sumi);
    }
    sumi *= 2*(aux32 >> 28) + 1;

    return 0.25f * __half2float(bq3->d) * __low2float(bq8->ds) * sumi;
}

#define VDR_IQ3_S_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq;
    const int run = iqs/2;
    const block_q8_1 * bq8 = bq8_1 + run;

    const uint32_t rows[2] = {(uint32_t) get_int_b2(bq3->qs, iqs), (uint32_t) get_int_b2(bq3->qs, iqs + 1)};
    const uint32_t signs = get_int_b2(bq3->signs, run);
    const int qh = bq3->qh[run];

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t pair = rows[l/2] >> (16*(l%2));
        const uint32_t first  = iq3s_grid[(pair & 0xFF)        | ((qh << (8 - 2*l)) & 0x100)];
        const uint32_t second = iq3s_grid[((pair >> 8) & 0xFF) | ((qh << (7 - 2*l)) & 0x100)];
        sumi = dot_group(first, second, signs >> (8*l), bq8->qs, 2*l, sumi);
    }
    sumi *= 2*((bq3->scales[run/2] >> (4*(run%2))) & 0x0F) + 1;

    return __half2float(bq3->d) * __low2float(bq8->ds) * sumi;
}

// `iqs` steps by 1 (QI 8, VDR 1). The card's table holds a row's values plus
// one, so the shift takes that one back.
#define VDR_IQ1_S_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq1_s * bq1 = (const block_iq1_s *) vbq;
    const block_q8_1 * bq8 = bq8_1 + iqs;

    const uint32_t rows = get_int_b2(bq1->qs, iqs);
    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t row = iq1s_grid_gpu[((rows >> (8*l)) & 0xFF) | (((qh >> (3*l)) & 0x07) << 8)];
        sumi = ggml_cuda_dp4a((row >> 0) & 0x0F0F0F0F, get_int_b4(bq8->qs, 2*l + 0), sumi);
        sumi = ggml_cuda_dp4a((row >> 4) & 0x0F0F0F0F, get_int_b4(bq8->qs, 2*l + 1), sumi);
    }

    const float  scale = __half2float(bq1->d) * (2*((qh >> 12) & 0x07) + 1);
    const float  shift = -1.0f + ((qh & 0x8000) ? -IQ1_SHIFT : IQ1_SHIFT);
    const float2 ds    = __half22float2(bq8->ds);
    return scale * (ds.x*sumi + ds.y*shift);
}

#define VDR_IQ1_M_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq;
    const block_q8_1 * bq8 = bq8_1 + iqs;

    const uint32_t rows = get_int_b4(bq1->qs, iqs);

    float sums[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int qhl = bq1->qh[2*iqs + l/2] >> (4*(l%2));
        const uint32_t row = iq1s_grid_gpu[((rows >> (8*l)) & 0xFF) | ((qhl & 0x07) << 8)];
        const int u0 = get_int_b4(bq8->qs, 2*l + 0);
        const int u1 = get_int_b4(bq8->qs, 2*l + 1);

        int sumi = ggml_cuda_dp4a((row >> 0) & 0x0F0F0F0F, u0, 0);
        sumi = ggml_cuda_dp4a((row >> 4) & 0x0F0F0F0F, u1, sumi);
        int sumy = ggml_cuda_dp4a(u0, 0x01010101, 0);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        const float shift = -1.0f + ((qhl & 0x08) ? -IQ1_SHIFT : IQ1_SHIFT);
        sums[l/2] += sumi + shift*sumy;
    }

    const int scales = bq1->scales[iqs/2] >> (6*(iqs%2));
    const float d = iq1_m_scale(bq1) * __low2float(bq8->ds);
    return d * (sums[0] * (2*(scales & 0x07) + 1) + sums[1] * (2*((scales >> 3) & 0x07) + 1));
}

// `iqs` is 0 or 1 (QI 2, VDR 1): half the block, against its activation block.
#define VDR_Q2_0_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    const block_q2_0 * bq2 = (const block_q2_0 *) vbq;
    const block_q8_1 * bq8 = bq8_1 + iqs;
    const uint16_t * qs = (const uint16_t *) bq2->qs + 4*iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q = qs[j];
        // Pairs of bits into bytes: the even ones, the odd, then in their order.
        const uint32_t even = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const uint32_t odd  = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        sumi = ggml_cuda_dp4a(get_int_b4(bq8->qs, 2*j + 0), __byte_perm(even, odd, 0x5140), sumi);
        sumi = ggml_cuda_dp4a(get_int_b4(bq8->qs, 2*j + 1), __byte_perm(even, odd, 0x7362), sumi);
    }

    return __half2float(bq2->d) * __low2float(bq8->ds) * sumi;
}

// Group `g` of a block, its eight values: what a whole-number table row says
// times its scale, in the processor's order of products (`grid_quants.rs`
// `to_float`), so that both read the same bits.
static __device__ __forceinline__ void put_group(
    const uint32_t first, const uint32_t second, const uint32_t signs, const float step, float * out) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = ((j < 4 ? first : second) >> (8*(j%4))) & 0xFF;
        out[j] = step * ((signs >> j) & 1 ? -v : v);
    }
}

static __device__ __forceinline__ void grid_values(const block_iq2_xxs * b, const int g, float * out) {
    const int run = g/4;
    const uint32_t rows  = get_int_b2(b->qs, 2*run);
    const uint32_t aux32 = get_int_b2(b->qs, 2*run + 1);
    const uint2 row = ((const uint2 *) iq2xxs_grid)[(rows >> (8*(g%4))) & 0xFF];
    const float step = __half2float(b->d) * (2*(aux32 >> 28) + 1) * 0.125f;
    put_group(row.x, row.y, unpack_ksigns((aux32 >> (7*(g%4))) & 0x7F), step, out);
}

static __device__ __forceinline__ void grid_values(const block_iq2_xs * b, const int g, float * out) {
    const uint2 row = ((const uint2 *) iq2xs_grid)[b->qs[g] & 0x1FF];
    const int scale = 2*((b->scales[g/4] >> (4*((g/2)%2))) & 0x0F) + 1;
    put_group(row.x, row.y, unpack_ksigns(b->qs[g] >> 9), __half2float(b->d) * scale * 0.125f, out);
}

static __device__ __forceinline__ void grid_values(const block_iq2_s * b, const int g, float * out) {
    const uint2 row = ((const uint2 *) iq2s_grid)[b->qs[g] | (((b->qh[g/4] >> (2*(g%4))) & 0x03) << 8)];
    const int scale = 2*((b->scales[g/4] >> (4*((g/2)%2))) & 0x0F) + 1;
    put_group(row.x, row.y, b->qs[QK_K/8 + g], __half2float(b->d) * scale * 0.125f, out);
}

static __device__ __forceinline__ void grid_values(const block_iq3_xxs * b, const int g, float * out) {
    const uint32_t aux32 = get_int_b2(b->qs, QK_K/16 + g/4);
    const float step = __half2float(b->d) * (2*(aux32 >> 28) + 1) * 0.25f;
    put_group(iq3xxs_grid[b->qs[2*g]], iq3xxs_grid[b->qs[2*g + 1]],
        unpack_ksigns((aux32 >> (7*(g%4))) & 0x7F), step, out);
}

static __device__ __forceinline__ void grid_values(const block_iq3_s * b, const int g, float * out) {
    const int high = b->qh[g/4] >> (2*(g%4));
    const int scale = 2*((b->scales[g/8] >> (4*((g/4)%2))) & 0x0F) + 1;
    put_group(iq3s_grid[b->qs[2*g] | ((high & 1) << 8)], iq3s_grid[b->qs[2*g + 1] | (((high >> 1) & 1) << 8)],
        b->signs[g], __half2float(b->d) * scale, out);
}

static __device__ __forceinline__ void put_iq1_group(const int row, const bool down, const float step, float * out) {
    const uint32_t values = iq1s_grid_gpu[row];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        // The table's first four values are its bytes' low nibbles.
        const int g = (int) ((values >> (8*(j%4) + 4*(j/4))) & 0x0F) - 1;
        out[j] = step * (8*g + (down ? -1 : 1));
    }
}

static __device__ __forceinline__ void grid_values(const block_iq1_s * b, const int g, float * out) {
    const int qh = b->qh[g/4];
    const float step = __half2float(b->d) * (2*((qh >> 12) & 0x07) + 1) * 0.125f;
    put_iq1_group(b->qs[g] | (((qh >> (3*(g%4))) & 0x07) << 8), qh & 0x8000, step, out);
}

static __device__ __forceinline__ void grid_values(const block_iq1_m * b, const int g, float * out) {
    const int high = b->qh[g/2] >> (4*(g%2));
    const int scale = 2*((b->scales[g/8] >> (3*((g/2)%4))) & 0x07) + 1;
    put_iq1_group(b->qs[g] | ((high & 0x07) << 8), high & 0x08, iq1_m_scale(b) * scale * 0.125f, out);
}

static __device__ __forceinline__ void grid_values(const block_q2_0 * b, const int g, float * out) {
    const float d = __half2float(b->d);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = (((b->qs[2*g + j/4] >> (2*(j%4))) & 0x03) - 1) * d;
    }
}
