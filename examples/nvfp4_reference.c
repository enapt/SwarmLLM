// llama.cpp's own NVFP4 arithmetic on fixed inputs: the figures the vendored
// candle's `BlockNvfp4` tests assert (`src/inference/mod.rs`, `nvfp4_tests`).
//
// Build against a llama.cpp checkout's CPU build (no cargo; not an [[example]]):
//
//   R=~/llama.cpp-master
//   gcc -O2 examples/nvfp4_reference.c -I$R/ggml/include -L$R/build/bin \
//     -lggml-base -lggml-cpu -lm -Wl,-rpath,$R/build/bin -o /tmp/nvfp4_reference
//   /tmp/nvfp4_reference
//
// The inputs come from a xorshift32 the Rust test repeats step for step. It
// prints an FNV-1a hash of every dequantized value's bits, the bits of the dot
// product (`ggml_get_type_traits_cpu(GGML_TYPE_NVFP4)->vec_dot`, AVX2 on an
// AVX2 build) over 9 blocks and over 32, and a hash of `quantize_row_nvfp4_ref`'s
// bytes.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ggml-cpu.h"
#include "ggml.h"

static uint32_t s = 0x12345678u;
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

#define QK 64
#define BYTES 36
// Every scale a UE4M3 byte can hold, 0 and the NaN pattern included.
#define NB 32

int main(void) {
    ggml_cpu_init();
    // block_nvfp4: { uint8_t d[4]; uint8_t qs[32]; }, 36 bytes.
    uint8_t x[NB * BYTES];
    for (int b = 0; b < NB; b++) {
        for (int j = 0; j < 4; j++) x[b * BYTES + j] = (uint8_t)(4 * b + j);
        for (int j = 0; j < 32; j++) x[b * BYTES + 4 + j] = (uint8_t)(next() & 0xFF);
    }
    // block_q8_0: { ggml_half d; int8_t qs[32]; }, 34 bytes, d little-endian.
    uint8_t y[2 * NB * 34];
    for (int b = 0; b < 2 * NB; b++) {
        uint16_t d = (uint16_t)(0x2000 + next() % 0x2000);
        memcpy(&y[b * 34], &d, 2);
        // Never -128: no quantizer writes it, and the AVX2 kernel and the plain
        // loop part on it.
        for (int j = 0; j < 32; j++) {
            uint8_t v = (uint8_t)(next() & 0xFF);
            y[b * 34 + 2 + j] = v == 0x80 ? 0x81 : v;
        }
    }

    const struct ggml_type_traits *tt = ggml_get_type_traits(GGML_TYPE_NVFP4);
    const struct ggml_type_traits_cpu *ct = ggml_get_type_traits_cpu(GGML_TYPE_NVFP4);

    float deq[NB * QK];
    tt->to_float(x, deq, NB * QK);
    printf("dequant_fnv %016llx\n", (unsigned long long)fnv1a((const uint8_t *)deq, sizeof deq));

    float dot9 = 0, dot32 = 0;
    ct->vec_dot(9 * QK, &dot9, 0, x, 0, y, 0, 1);
    ct->vec_dot(NB * QK, &dot32, 0, x, 0, y, 0, 1);
    printf("dot9 %08x %.9g\n", *(uint32_t *)&dot9, dot9);
    printf("dot32 %08x %.9g\n", *(uint32_t *)&dot32, dot32);

    // Quantize: four blocks of spread values, one of zeros, one small, one past
    // the largest scale.
    float src[7 * QK];
    for (int i = 0; i < 4 * QK; i++) src[i] = (float)((int)(next() % 20001) - 10000) / 997.0f;
    for (int i = 4 * QK; i < 5 * QK; i++) src[i] = 0.0f;
    for (int i = 5 * QK; i < 6 * QK; i++) src[i] = (float)((int)(next() % 2001) - 1000) / 65536.0f;
    for (int i = 6 * QK; i < 7 * QK; i++) src[i] = (float)((int)(next() % 2001) - 1000) * 4.0f;
    uint8_t q[7 * BYTES];
    tt->from_float_ref(src, q, 7 * QK);
    printf("quant_fnv %016llx\n", (unsigned long long)fnv1a(q, sizeof q));
    return 0;
}
