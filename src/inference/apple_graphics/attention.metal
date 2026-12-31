// A prompt chunk's attention on an Apple graphics chip, reading the keys and values where the processor's cache keeps them:
// rows of W int8 values and a half scale for each 32 of them (`attn_rows::q8_row_len`).
//
// The loop is llama.cpp's `kernel_flash_attn_ext` (MIT, ggml-metal): eight query rows a simdgroup, the keys walked a tile at a
// time, the scores in floats and never written out whole. Ours: the unpacking, a tile of keys shared by every simdgroup of the
// group, each row's own range of keys in place of a mask, and a softmax weighed against a reference that moves only when a score
// passes it by 40, where llama.cpp rescales the sums at every tile.
//
// Keys are unpacked to floats, values to halves: a key's rounding is in the exponent of its weight, a value's only in the sum.
// The one who compiles this may say otherwise (KEY, VALUE).
#include <metal_stdlib>
using namespace metal;
#ifndef KEY
#define KEY float
#define VALUE half
#endif

struct Sizes {
    ulong key_head;   // bytes from one head of keys to the next
    ulong value_head; // and of values
    uint heads;       // query heads
    uint rows;        // query rows a head, whole threadgroups of them
    uint a_group;     // query heads that share a head of keys
    uint row_bytes;   // bytes from one key to the next
    float scale;
    float cap;        // Gemma 2's bound on a score, 0 where there is none
};

constant float NEVER = -1e30f; // a score no row sees; finite, since fast arithmetic knows no infinity
constant float UNSET = -1e20f;
constant float APART = 40.0f;

// `count` rows of the cache from `from` on, unpacked for every simdgroup; a tile's rows past them are zeroes.
template <typename TILE, int W, int KEYS>
inline void unpack(device const uchar * from, uint row_bytes, int count, threadgroup TILE * tile, uint me, uint threads) {
    for (uint at = me; at < uint(KEYS * W / 32); at += threads) {
        const int row = at % KEYS, block = at / KEYS;
        threadgroup TILE * to = tile + row * W + 32 * block;
        if (row >= count) {
            for (short i = 0; i < 32; i++) {
                to[i] = 0;
            }
            continue;
        }
        device const uchar * x = from + ulong(row) * row_bytes;
        const TILE s = TILE(as_type<half>(uchar2(x[W + 2 * block], x[W + 2 * block + 1])));
        device const packed_char4 * v = (device const packed_char4 *) (x + 32 * block);
        for (short i = 0; i < 8; i++) {
            const vec<TILE, 4> four = vec<TILE, 4>(char4(v[i])) * s;
            to[4 * i] = four.x;
            to[4 * i + 1] = four.y;
            to[4 * i + 2] = four.z;
            to[4 * i + 3] = four.w;
        }
    }
}

template <int W>
[[kernel]] void attention(
        constant Sizes & z [[buffer(0)]],
        device const uchar * keys [[buffer(1)]],
        device const uchar * values [[buffer(2)]],
        device const float * queries [[buffer(3)]], // heads x rows x W
        device const uint2 * seen [[buffer(4)]],    // a row's keys, from .x to before .y
        device const float * sinks [[buffer(5)]],   // a head's score with no value, NEVER where there is none
        device float * out [[buffer(6)]],
        threadgroup float * tile [[threadgroup(0)]],  // KEYS x W, as KEY and then as VALUE
        threadgroup float * held [[threadgroup(1)]],  // a simdgroup's 8 x KEYS scores and an 8 x 8 diagonal
        uint2 at [[threadgroup_position_in_grid]],
        uint me [[thread_index_in_threadgroup]],
        uint2 whole_group [[threads_per_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint groups [[simdgroups_per_threadgroup]]) {
    constexpr int TILES = W / 8;
    // A tile of the widest heads' keys is a group's whole memory at 32, and their queries do not fit the registers.
    constexpr int KEYS = W > 128 ? 16 : 32;
    constexpr bool HELD = W <= 128;
    threadgroup KEY * key_tile = (threadgroup KEY *) tile;
    threadgroup VALUE * value_tile = (threadgroup VALUE *) tile;
    const uint threads = whole_group.x;
    const uint first = at.x * groups * 8 + group * 8;
    const uint head = at.y;
    device const uchar * k = keys + z.key_head * (head / z.a_group);
    device const uchar * v = values + z.value_head * (head / z.a_group);
    threadgroup float * mine = held + group * (8 * KEYS + 64);
    threadgroup float * diagonal = mine + 8 * KEYS;
    device const float * asked = queries + (ulong(head) * z.rows + first) * W;

    uint from = UINT_MAX, to = 0;
    for (uint r = at.x * groups * 8; r < (at.x + 1) * groups * 8; r++) {
        const uint2 s = seen[r];
        if (s.x < s.y) {
            from = min(from, s.x);
            to = max(to, s.y);
        }
    }
    uint2 own[8];
    float reference[8], sum[8];
    for (short r = 0; r < 8; r++) {
        own[r] = seen[first + r];
        reference[r] = UNSET;
        sum[r] = 0.0f;
    }
    simdgroup_float8x8 o[TILES];
    for (short i = 0; i < TILES; i++) {
        o[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    simdgroup_float8x8 q[HELD ? TILES : 1];
    if (HELD) {
        for (short i = 0; i < TILES; i++) {
            simdgroup_load(q[i], asked + 8 * i, W);
        }
    }

    for (uint j = from; j < to; j += KEYS) {
        const int count = min(int(to - j), KEYS);
        unpack<KEY, W, KEYS>(k + ulong(j) * z.row_bytes, z.row_bytes, count, key_tile, me, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short c = 0; c < KEYS / 8; c++) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short i = 0; i < TILES; i++) {
                simdgroup_matrix<KEY, 8, 8> keys8;
                simdgroup_load(keys8, key_tile + 8 * c * W + 8 * i, W, 0, true);
                if (!HELD) {
                    simdgroup_load(q[0], asked + 8 * i, W);
                }
                simdgroup_multiply_accumulate(s, q[HELD ? i : 0], keys8, s);
            }
            simdgroup_store(s, mine + 8 * c, KEYS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // A thread has one key's column of the simdgroup's eight rows.
        const uint key = j + lane;
        float x[8];
        bool past = false;
        for (short r = 0; r < 8; r++) {
            float s = lane < uint(KEYS) ? mine[r * KEYS + lane] * z.scale : 0.0f;
            if (z.cap > 0.0f) {
                s = z.cap * precise::tanh(s / z.cap); // the plain one gives no-numbers far out (ggml-metal)
            }
            x[r] = lane < uint(KEYS) && key >= own[r].x && key < own[r].y ? s : NEVER;
            past = past || x[r] > reference[r] + APART;
        }
        if (simd_any(past)) {
            for (short r = 0; r < 8; r++) {
                const float top = simd_max(x[r]);
                const float now = top > reference[r] + APART ? top : reference[r];
                const float by = reference[r] > 0.5f * UNSET ? exp(reference[r] - now) : 0.0f;
                sum[r] *= by;
                reference[r] = now;
                if (lane < 8) {
                    diagonal[8 * r + lane] = lane == uint(r) ? by : 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 by;
            simdgroup_load(by, diagonal, 8);
            for (short i = 0; i < TILES; i++) {
                const simdgroup_float8x8 was = o[i];
                simdgroup_multiply(o[i], by, was);
            }
        }
        for (short r = 0; r < 8; r++) {
            const float p = x[r] > 0.5f * NEVER ? exp(x[r] - reference[r]) : 0.0f;
            sum[r] += p;
            if (lane < uint(KEYS)) {
                mine[r * KEYS + lane] = p;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack<VALUE, W, KEYS>(v + ulong(j) * z.row_bytes, z.row_bytes, count, value_tile, me, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short c = 0; c < KEYS / 8; c++) {
            simdgroup_float8x8 p;
            simdgroup_load(p, mine + 8 * c, KEYS);
            for (short i = 0; i < TILES; i++) {
                simdgroup_matrix<VALUE, 8, 8> values8;
                simdgroup_load(values8, value_tile + 8 * c * W + 8 * i, W);
                simdgroup_multiply_accumulate(o[i], p, values8, o[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short r = 0; r < 8; r++) {
        float whole = simd_sum(sum[r]);
        if (sinks[head] > 0.5f * NEVER && reference[r] > 0.5f * UNSET) {
            whole += exp(sinks[head] - reference[r]);
        }
        if (lane < 8) {
            diagonal[8 * r + lane] = lane == uint(r) && whole > 0.0f ? 1.0f / whole : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 by;
    simdgroup_load(by, diagonal, 8);
    for (short i = 0; i < TILES; i++) {
        simdgroup_float8x8 done;
        simdgroup_multiply(done, by, o[i]);
        simdgroup_store(done, out + (ulong(head) * z.rows + first) * W + 8 * i, W);
    }
}
template [[host_name("attention_64")]] [[kernel]] decltype(attention<64>) attention<64>;
template [[host_name("attention_96")]] [[kernel]] decltype(attention<96>) attention<96>;
template [[host_name("attention_128")]] [[kernel]] decltype(attention<128>) attention<128>;
template [[host_name("attention_256")]] [[kernel]] decltype(attention<256>) attention<256>;
