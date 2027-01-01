// SwarmLLM patch: a PTQ1_0 weight by 3 to 16 rows of planar activations (`swarm_turn_planar`'s, as
// `swarm_ptq1_0_rows*` reads them) on the int8 tensor cores (`quantized/cuda.rs` `planar_products`; A/B
// SWARMLLM_PTQ_ROWS_TC=0).
//
// The vector kernel unpacks a block once for all its rows, but each row past the second costs it a third of
// a read more: loads of its own, 32 dp4a and four conversions a block. Here a run of 32 values of 16 weight
// rows by all eight rows is ONE mma.m16n8k32, so what a product takes is the read and the unpacking, whatever
// its rows: 17,408 x 5,120 (19.5 MB, 52.7 us at 370 GB/s) at 3 / 4 / 5 / 8 rows 98 / 128 / 156 / 278 us by
// the vector kernel, 78 / 77 / 79 / 79 here (RTX 3070 Laptop, 2027-01-02, `~/swarmllm-gate/n0102/tc`; with
// the digits left packed 65, so the staging is the rest).
//
// Four warps of 16 weight rows each share a stage of four blocks a row: 112 bytes, so every copy is 16
// aligned (K % 512 == 0). The sum an mma starts from is 1.5 * 2^23's bits less the row's own sum (the values
// are taken 0 to 2): it ends as a float's bits, and no conversion is made. An output is one thread's sum
// over the blocks in order: the same bits whatever rows are beside it, not the vector kernel's.
//
// Prior art: the row kernels above (Marlin's async staging, GemLite's few rows); PrismML's llama.cpp keeps
// up to 8 rows on `mmvq-ptq1_0.cuh`'s dp4a and goes to MMQ past them.
//
// `EIGHTS` runs of eight rows of the input: a second one shares the read and the unpacking. 17,408 x
// 5,120 by 8 / 9 / 12 / 16 rows 92 / 124 / 126 / 128 us, where a tall weight's blocks have eight warps
// (by four 126 / 131 / 140; a weight of 1,024 rows 26 / 27 / 28 by four, 37 / 37 / 38 by eight).
// W warps: grid (ceil(nrows / 16W)), block (32, W), dynamic shared 2 * (16W * 112 + EIGHTS * 4,608) bytes.
#pragma once

template <int EIGHTS>
static __device__ __forceinline__ void swarm_ternary_rows(
    const char * __restrict__ vx, const char * __restrict__ vy, float * __restrict__ dst,
    const int blocks, const int nrows, const int cols) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, SB = 4, ROWB = SB*28, PIECES = ROWB/16, ACT = SB*9*8*16, AB = EIGHTS*ACT;
    constexpr uint32_t LOW = 0x00FF00FFu;
    extern __shared__ __align__(16) char swarm_ternary_smem[];
    const int W = blockDim.y, warp = threadIdx.y, lane = threadIdx.x, tid = warp*32 + lane, T = W*32;
    const int WB = W*16*ROWB, STB = WB + AB;
    const int stages = blocks/SB, n0 = blockIdx.x*16*W;
    const size_t row_bytes = (size_t) blocks*28;

    auto issue = [&](const int s) {
        char * st = swarm_ternary_smem + (s % STAGES)*STB;
        for (int c = tid; c < PIECES*16*W; c += T) {
            const int row = c/PIECES, piece = c%PIECES;
            const bool ok = n0 + row < nrows;
            swarm_cp_async16(st + row*ROWB + piece*16, vx + (size_t) (ok ? n0 + row : n0)*row_bytes + (size_t) s*ROWB + piece*16, ok);
        }
        for (int c = tid; c < cols*9*SB; c += T) {
            const int j = c/(9*SB), q = c%(9*SB), p = q/SB, kb = q%SB;
            swarm_cp_async16(st + WB + j/8*ACT + ((kb*9 + p)*8 + j%8)*16, vy + ((size_t) (j*9 + p)*blocks + s*SB + kb)*16, true);
        }
    };
    // A thread's share of a tensor-core product: weight rows g and g + 8 of its warp's 16,
    // rows 2t and 2t + 1 of the input, words t of both halves of a run of 32 values.
    const int g = lane >> 2, t = lane & 3;
    float acc[EIGHTS][4] = {};
    issue(0);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int s = 0; s < stages; ++s) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        // The place filled next was read in the step before this one, which every warp has
        // left: its copy runs under this step's arithmetic.
        if (s + 1 < stages) { issue(s + 1); }
        asm volatile("cp.async.commit_group;\n" ::);
        const char * st = swarm_ternary_smem + (s % STAGES)*STB;
        const char * rg = st + (warp*16 + g)*ROWB;
#pragma unroll
        for (int kb = 0; kb < SB; ++kb) {
            uint32_t a[2][8];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t * bq = (const uint32_t *) (rg + i*8*ROWB + kb*28);
                const uint32_t w = bq[t], v = bq[4 + (t & 1)];
                // Five values a byte: the whole number in front of the point after n times 3
                // is the first n of them, base 3; less 3 times the one before, the nth.
                const uint32_t l = __byte_perm(w, 0, 0x4140), h = __byte_perm(w, 0, 0x4342);
                uint32_t before = 0;
                uint32_t power = 1;
#pragma unroll
                for (int n = 0; n < 5; ++n) {
                    power *= 3;
                    const uint32_t upto = __byte_perm(l*power, h*power, 0x7531);
                    a[i][n] = n == 0 ? upto : upto - 3*before;
                    before = upto;
                }
                // Values 80 to 119 are words 4 and 5, two threads a word: the first, third and
                // fifth of a byte, or the second and the fourth and then four of the last eight.
                const uint32_t skip = t < 2 ? 1 : 3;
                uint32_t vl = (__byte_perm(v, 0, 0x4140)*skip) & LOW, vh = (__byte_perm(v, 0, 0x4342)*skip) & LOW;
                a[i][5] = __byte_perm(vl*3, vh*3, 0x7531);
                vl = (vl*9) & LOW; vh = (vh*9) & LOW;
                a[i][6] = __byte_perm(vl*3, vh*3, 0x7531);
                vl = (vl*9) & LOW; vh = (vh*9) & LOW;
                const uint32_t el = (__byte_perm(bq[6], 0, 0x4140)*(t == 3 ? 9 : 1)) & LOW;
                const uint32_t eh = (el*3) & LOW;
                vl = t < 2 ? vl : el; vh = t < 2 ? vh : eh;
                a[i][7] = __byte_perm(vl*3, vh*3, 0x7531);
            }
            const float w0 = __half2float(__ushort_as_half((unsigned short) (((const uint32_t *) (rg + kb*28))[6] >> 16)));
            const float w1 = __half2float(__ushort_as_half((unsigned short) (((const uint32_t *) (rg + 8*ROWB + kb*28))[6] >> 16)));
#pragma unroll
            for (int e = 0; e < EIGHTS; ++e) {
                const char * act = st + WB + e*ACT + kb*(9*8*16);
                const int4 s0 = *(const int4 *) (act + (8*8 + 2*t)*16), s1 = *(const int4 *) (act + (8*8 + 2*t + 1)*16);
                const int e0[4] = {s0.x, s0.y, s0.z, s0.w}, e1[4] = {s1.x, s1.y, s1.z, s1.w};
                float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t b0 = *(const uint32_t *) (act + (2*r*8 + g)*16 + 4*t), b1 = *(const uint32_t *) (act + ((2*r + 1)*8 + g)*16 + 4*t);
                    // The sum starts at 1.5 * 2^23's bits, less the row's own sum: it ends as a float.
                    constexpr int ONE = 0x4B400000;
                    const int z0 = ONE - (e0[r] >> 16), z1 = ONE - (e1[r] >> 16);
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a[0][2*r]), "r"(a[1][2*r]), "r"(a[0][2*r + 1]), "r"(a[1][2*r + 1]), "r"(b0), "r"(b1),
                          "r"(z0), "r"(z1), "r"(z0), "r"(z1));
                    const float d0 = __half2float(__ushort_as_half((unsigned short) e0[r])), d1 = __half2float(__ushort_as_half((unsigned short) e1[r]));
                    total[0] = __fmaf_rn(d0, __int_as_float(c0) - 12582912.0f, total[0]);
                    total[1] = __fmaf_rn(d1, __int_as_float(c1) - 12582912.0f, total[1]);
                    total[2] = __fmaf_rn(d0, __int_as_float(c2) - 12582912.0f, total[2]);
                    total[3] = __fmaf_rn(d1, __int_as_float(c3) - 12582912.0f, total[3]);
                }
                acc[e][0] = __fmaf_rn(w0, total[0], acc[e][0]);
                acc[e][1] = __fmaf_rn(w0, total[1], acc[e][1]);
                acc[e][2] = __fmaf_rn(w1, total[2], acc[e][2]);
                acc[e][3] = __fmaf_rn(w1, total[3], acc[e][3]);
            }
        }
    }
    const int ng = n0 + warp*16 + g, ng8 = ng + 8;
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 8*e + 2*t + i;
            if (j < cols) {
                if (ng < nrows) { dst[(size_t) j*nrows + ng] = acc[e][i]; }
                if (ng8 < nrows) { dst[(size_t) j*nrows + ng8] = acc[e][2 + i]; }
            }
        }
    }
#else
    __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(4*WARP_SIZE) swarm_ptq1_0_rows_tc8(
    const char * __restrict__ vx, const char * __restrict__ vy, float * __restrict__ dst,
    const int blocks, const int nrows, const int cols) {
    swarm_ternary_rows<1>(vx, vy, dst, blocks, nrows, cols);
}

extern "C" __global__ void __launch_bounds__(8*WARP_SIZE) swarm_ptq1_0_rows_tc16(
    const char * __restrict__ vx, const char * __restrict__ vy, float * __restrict__ dst,
    const int blocks, const int nrows, const int cols) {
    swarm_ternary_rows<2>(vx, vy, dst, blocks, nrows, cols);
}
