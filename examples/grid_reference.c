// llama.cpp's own low-bit arithmetic (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ1_S, IQ1_M, Q2_0) on fixed inputs: the figures the vendored candle's
// `grid_quants` tests assert (`src/inference/mod.rs`, `grid_tests`).
//
// Build against a llama.cpp checkout's CPU build (no cargo; not an [[example]]):
//
//   R=~/llama.cpp-master
//   gcc -O2 examples/grid_reference.c -I$R/ggml/include -L$R/build/bin \
//     -lggml-base -lggml-cpu -lm -Wl,-rpath,$R/build/bin -o /tmp/grid_reference
//   /tmp/grid_reference
//
// The inputs come from a xorshift32 the Rust test repeats step for step, begun
// again for every format. A line a format: an FNV-1a hash of every dequantized
// value's bits, and the bits of the product over one super-block's 256 weights
// and over eight (`ggml_get_type_traits_cpu(..)->vec_dot`, AVX2 on an AVX2 build).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ggml-cpu.h"
#include "ggml.h"

static uint32_t s;
static uint32_t next(void) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

#define QKK 256
#define NB 8
// block_q8_K: { float d; int8_t qs[256]; int16_t bsums[16]; }
#define Q8K_BYTES 292

int main(void) {
    ggml_cpu_init();
    const enum ggml_type types[] = {
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,   GGML_TYPE_IQ1_S,  GGML_TYPE_IQ1_M, GGML_TYPE_Q2_0,
    };
    for (size_t t = 0; t < sizeof types / sizeof *types; t++) {
        const enum ggml_type type = types[t];
        s = 0x12345678u;
        const size_t bytes = ggml_type_size(type);
        const size_t held = ggml_blck_size(type);
        const size_t blocks = NB * QKK / held;
        // Every byte of a block at random but its scale: a small positive f16,
        // first in the block, or for IQ1_M a nibble of each of its last four u16.
        static uint8_t x[NB * 4 * 128];
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *at = x + b * bytes;
            for (size_t j = 0; j < bytes; j++) at[j] = (uint8_t)(next() & 0xFF);
            const uint16_t d = (uint16_t)(0x2000 + next() % 0x1000);
            if (type == GGML_TYPE_IQ1_M) {
                for (int n = 0; n < 4; n++) {
                    uint8_t *high = &at[48 + 2 * n + 1];
                    *high = (uint8_t)((*high & 0x0F) | ((d >> (4 * n) & 15) << 4));
                }
            } else {
                memcpy(at, &d, 2);
            }
        }
        // Never an activation of -128: no quantizer writes one.
        static uint8_t y[NB * (Q8K_BYTES + 8 * 34)];
        if (type == GGML_TYPE_Q2_0) {
            for (size_t b = 0; b < NB * QKK / 32; b++) {
                const uint16_t d = (uint16_t)(0x2000 + next() % 0x1000);
                memcpy(&y[b * 34], &d, 2);
                for (int j = 0; j < 32; j++) y[b * 34 + 2 + j] = (uint8_t)(int8_t)((int)(next() % 255) - 127);
            }
        } else {
            for (size_t b = 0; b < NB; b++) {
                uint8_t *at = y + b * Q8K_BYTES;
                const float d = (float)(1 + next() % 1000) / 4096.0f;
                memcpy(at, &d, 4);
                for (int run = 0; run < 16; run++) {
                    int16_t sum = 0;
                    for (int j = 0; j < 16; j++) {
                        const int8_t q = (int8_t)((int)(next() % 255) - 127);
                        at[4 + 16 * run + j] = (uint8_t)q;
                        sum += q;
                    }
                    memcpy(&at[260 + 2 * run], &sum, 2);
                }
            }
        }
        static float deq[NB * QKK];
        ggml_get_type_traits(type)->to_float(x, deq, NB * QKK);
        float one = 0, all = 0;
        const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(type);
        cpu->vec_dot(QKK, &one, 0, x, 0, y, 0, 1);
        cpu->vec_dot(NB * QKK, &all, 0, x, 0, y, 0, 1);
        printf("%-8s dequant %016llx one %08x (%.9g) all %08x (%.9g)\n", ggml_type_name(type),
               (unsigned long long)fnv1a((const uint8_t *)deq, sizeof deq), *(uint32_t *)&one, one,
               *(uint32_t *)&all, all);
    }
    return 0;
}
