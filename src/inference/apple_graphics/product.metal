// A quantized weight times a prompt's rows on an Apple graphics chip, reading the weight as our processor kernels
// keep it: four rows' blocks interleaved (candle-core `quantized/repack.rs`, one struct here for each `Kind` there).
// The tile product is ggml's `kernel_mul_mm` (MIT, ggml-metal/kernels/mul_mm.metal): 64 outputs by 32 rows a
// threadgroup of 128, the weight unpacked 32 columns at a time into threadgroup memory. Ours: the unpacking, and floats
// where ggml narrows weight and activations to half, in which a value past 65,504 is infinite: as fast to within the noise
// on every shape tried, and 50 times nearer the exact product (GitHub's virtual M1, 2026-12-31).
#include <metal_stdlib>
using namespace metal;

struct Shape {
    uint outputs; // the weight's rows, a multiple of 4
    uint inputs;  // its columns, a multiple of a block's
    uint rows;    // the activation's
    uint pad;
};

struct Q4KR4 {
    half d[8];
    uchar scales_h[16];
    uchar scales_l[32];
    uchar qs[512];
};
static_assert(sizeof(Q4KR4) == 576, "BlockQ4KR4");

struct Q6KR4 {
    half d[4];
    char scales[64];
    uchar qh[256];
    uchar ql[512];
};
static_assert(sizeof(Q6KR4) == 840, "BlockQ6KR4");

struct Q5KR4 {
    Q4KR4 low; // the scales, and the low four bits
    uchar qh[128];
};
static_assert(sizeof(Q5KR4) == 704, "BlockQ5KR4");

struct Q3KR4 {
    half d[4];
    uchar scales_h[16];
    uchar scales_l[32];
    uchar qh[128];
    uchar qs[256];
};
static_assert(sizeof(Q3KR4) == 440, "BlockQ3KR4");

struct Q2KR4 {
    half d[8];
    uchar scales[64];
    uchar qs[256];
};
static_assert(sizeof(Q2KR4) == 336, "BlockQ2KR4");

struct Q80R4 {
    half d[4];
    char qs[128];
};
static_assert(sizeof(Q80R4) == 136, "BlockQ8_0R4");

struct PtqR4 {
    half d[4];
    uchar qs[128];
};
static_assert(sizeof(PtqR4) == 136, "BlockPtq1_0R4");

// The scale and the minimum of row `k`'s weights 32 * ib .. 32 * ib + 32.
inline float2 scale_and_minimum(device const Q4KR4 & y, short k, short ib) {
    const short t = 4 * ib + k;
    const uint h = (uint(y.scales_h[t % 16]) >> (4 * (t / 16))) & 15;
    const uint l = y.scales_l[t];
    return float2(
        float(y.d[k]) * float((l & 15) | ((h & 3) << 4)),
        float(y.d[k + 4]) * float((l >> 4) | ((h >> 2) << 4)));
}

// Weights 16 * il .. 16 * il + 16 of row `k` (0..4) of a block.
inline float4x4 sixteen(device const Q4KR4 & y, short k, short il) {
    const short ib = il / 2, at = 64 * ib + 4 * k + 16 * (il % 2);
    const float2 both = scale_and_minimum(y, k, ib);
    const float s = both.x, m = both.y;
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.qs + at));
    const uchar4 b = uchar4(*(device const packed_uchar4 *)(y.qs + at + 32));
    return float4x4(s * float4(a & 15) - m, s * float4(b & 15) - m, s * float4(a >> 4) - m, s * float4(b >> 4) - m);
}

inline float4x4 sixteen(device const Q6KR4 & y, short k, short il) {
    const short ib = il / 2, half_ = il % 2, at = 64 * ib + 4 * k + 16 * half_;
    const float s = float(y.d[k]) * float(y.scales[8 * ib + 4 * half_ + k]);
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.ql + at));
    const uchar4 b = uchar4(*(device const packed_uchar4 *)(y.ql + at + 32));
    const uchar4 h = uchar4(*(device const packed_uchar4 *)(y.qh + 32 * ib + 4 * k + 16 * half_));
    return float4x4(
        s * (float4((a & 15) | ((h & 3) << 4)) - 32.0f),
        s * (float4((b & 15) | (((h >> 4) & 3) << 4)) - 32.0f),
        s * (float4((a >> 4) | (((h >> 2) & 3) << 4)) - 32.0f),
        s * (float4((b >> 4) | ((h >> 6) << 4)) - 32.0f));
}

// As Q4_K, and a fifth bit: of weights i, i + 4, i + 8, i + 12 in bits 0, 2, 1, 3, of the group's last 16 four bits on.
inline float4x4 sixteen(device const Q5KR4 & y, short k, short il) {
    const short ib = il / 2, half_ = il % 2, at = 64 * ib + 4 * k + 16 * half_;
    const float2 both = scale_and_minimum(y.low, k, ib);
    const float s = both.x, m = both.y;
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.low.qs + at));
    const uchar4 b = uchar4(*(device const packed_uchar4 *)(y.low.qs + at + 32));
    const uchar4 h = uchar4(*(device const packed_uchar4 *)(y.qh + 16 * ib + 4 * k)) >> uchar4(4 * half_);
    return float4x4(
        s * float4((a & 15) | ((h & 1) << 4)) - m,
        s * float4((b & 15) | (((h >> 2) & 1) << 4)) - m,
        s * float4((a >> 4) | (((h >> 1) & 1) << 4)) - m,
        s * float4((b >> 4) | (((h >> 3) & 1) << 4)) - m);
}

// The low two bits as Q2_K holds them, the third of weights i, i + 4, i + 8, i + 12 in bits 0 to 3, of the group's last 16
// four bits on.
inline float4x4 sixteen(device const Q3KR4 & y, short k, short il) {
    const short is = 4 * il + k;
    const uint l = (uint(y.scales_l[is % 32]) >> (4 * (is / 32))) & 15;
    const uint top = (uint(y.scales_h[is % 16]) >> (2 * (is / 16))) & 3;
    const float s = float(y.d[k]) * (float(l | (top << 4)) - 32.0f);
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.qs + 16 * il + 4 * k));
    const uchar4 h = uchar4(*(device const packed_uchar4 *)(y.qh + 16 * (il / 2) + 4 * k)) >> uchar4(4 * (il % 2));
    return float4x4(
        s * (float4((a & 3) | ((h & 1) << 2)) - 4.0f),
        s * (float4(((a >> 2) & 3) | (((h >> 1) & 1) << 2)) - 4.0f),
        s * (float4(((a >> 4) & 3) | (((h >> 2) & 1) << 2)) - 4.0f),
        s * (float4((a >> 6) | (((h >> 3) & 1) << 2)) - 4.0f));
}

inline float4x4 sixteen(device const Q2KR4 & y, short k, short il) {
    const uint both = y.scales[4 * il + k];
    const float s = float(y.d[k]) * float(both & 15), m = float(y.d[k + 4]) * float(both >> 4);
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.qs + 16 * il + 4 * k));
    return float4x4(
        s * float4(a & 3) - m,
        s * float4((a >> 2) & 3) - m,
        s * float4((a >> 4) & 3) - m,
        s * float4(a >> 6) - m);
}

inline float4x4 sixteen(device const Q80R4 & y, short k, short il) {
    const float s = float(y.d[k]);
    device const packed_char4 * q = (device const packed_char4 *)(y.qs + 16 * il + 4 * k);
    return float4x4(
        s * float4(char4(q[0])), s * float4(char4(q[8])), s * float4(char4(q[16])), s * float4(char4(q[24])));
}

// A ternary weight is its row's scale times -1, 0 or 1, kept plus one: four of them a byte, four apart.
inline float4x4 sixteen(device const PtqR4 & y, short k, short il) {
    const float s = float(y.d[k]);
    const uchar4 a = uchar4(*(device const packed_uchar4 *)(y.qs + 16 * il + 4 * k));
    return float4x4(
        s * (float4(a & 3) - 1.0f),
        s * (float4((a >> 2) & 3) - 1.0f),
        s * (float4((a >> 4) & 3) - 1.0f),
        s * (float4(a >> 6) - 1.0f));
}

// `WIDE`: the weights of a row in a block.
template <typename Block, uint WIDE>
[[kernel]] void product(
        constant Shape & shape [[buffer(0)]],
        device const Block * weight [[buffer(1)]],
        device const float * lhs [[buffer(2)]],
        device float * out [[buffer(3)]],
        threadgroup char * held [[threadgroup(0)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort me [[thread_index_in_threadgroup]],
        ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32;
    threadgroup float * sa = (threadgroup float *) held;
    threadgroup float * sb = (threadgroup float *) (held + NR0 * NK * sizeof(float));

    const int r0 = tile.y * NR0, r1 = tile.x * NR1;
    const short nr0 = min(int(shape.outputs) - r0, NR0), nr1 = min(int(shape.rows) - r1, NR1);
    // A thread past the matrix loads its last row again; what it makes is never written.
    const int row = r0 + min(short(me / 2), short(nr0 - 1));
    const int act = r1 + min(short(me / 4), short(nr1 - 1));
    const uint blocks = shape.inputs / WIDE;
    device const Block * x = weight + (row / 4) * blocks;
    device const float * y = lhs + ulong(act) * shape.inputs + 8 * (me % 4);

    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (int k = 0; k < int(shape.inputs); k += NK) {
        const float4x4 w = sixteen(x[k / WIDE], short(row % 4), short((k % WIDE) / 16 + me % 2));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 16; i++) {
            const short ib = 8 * (2 * (me % 2) + i / 8) + (me / 2) / 8;
            sa[64 * ib + 8 * (i % 8) + (me / 2) % 8] = w[i / 4][i % 4];
        }
        const short ib = 4 * (me % 4) + (me / 4) / 8;
        for (short i = 0; i < 8; i++) {
            sb[64 * ib + 8 * ((me / 4) % 8) + i] = y[k + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float * la = sa + 4 * 64 * (group % 2);
        threadgroup const float * lb = sb + 2 * 64 * (group / 2);
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_float8x8 ma[4];
            simdgroup_float8x8 mb[2];
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], la + 64 * i, 8, 0, false);
            }
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lb + 64 * i, 8, 0, false);
            }
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            la += 8 * 64;
            lb += 4 * 64;
        }
    }

    if (nr0 == NR0 && nr1 == NR1) {
        device float * c = out + ulong(r1 + 16 * (group / 2)) * shape.outputs + r0 + 32 * (group % 2);
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], c + 8 * (i % 4) + 8 * ulong(shape.outputs) * (i / 4), shape.outputs, 0, false);
        }
        return;
    }
    // Past the matrix's edge: by way of threadgroup memory.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * whole = (threadgroup float *) held;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], whole + 32 * (group % 2) + 16 * (group / 2) * NR0 + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short at = me; at < nr1 * NR0; at += 128) {
        if (at % NR0 < nr0) {
            out[ulong(r1 + at / NR0) * shape.outputs + r0 + at % NR0] = whole[at];
        }
    }
}
template [[host_name("product_q4k")]] [[kernel]] decltype(product<Q4KR4, 256>) product<Q4KR4, 256>;
template [[host_name("product_q6k")]] [[kernel]] decltype(product<Q6KR4, 256>) product<Q6KR4, 256>;
template [[host_name("product_q5k")]] [[kernel]] decltype(product<Q5KR4, 256>) product<Q5KR4, 256>;
template [[host_name("product_q3k")]] [[kernel]] decltype(product<Q3KR4, 256>) product<Q3KR4, 256>;
template [[host_name("product_q2k")]] [[kernel]] decltype(product<Q2KR4, 256>) product<Q2KR4, 256>;
template [[host_name("product_q80")]] [[kernel]] decltype(product<Q80R4, 32>) product<Q80R4, 32>;
template [[host_name("product_ptq")]] [[kernel]] decltype(product<PtqR4, 128>) product<PtqR4, 128>;
