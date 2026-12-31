/**
 * @brief CUDA kernel for Mixture-of-Experts (MoE) GEMM using GGUF quantized weights.
 *
 * This kernel performs a dot-product between quantized input tokens and
 * quantized expert weight matrices, accumulating into float outputs.
 * It supports per-token top-k weighting and tiling along the K dimension
 * for efficient vectorized execution.
 *
 * Adapted from: https://github.com/guoqingbao/attention.rs/tree/main/src/kernels/src/moe_gemm_gguf.cu
 */
#include "gguf.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <cassert>
constexpr int MATRIX_ROW_PADDING = 512;

constexpr int pad(int size, int padding) {
    if (padding == 0) return size;  // avoid divide-by-zero
    return ((size + padding - 1) / padding) * padding;
}

// Optional helper if you want ceil division explicitly
constexpr int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

namespace vllm_rs {

/*
* Template Parameters:
 * @tparam T                 Type of output elements (float, half, etc.)
 * @tparam qk                Quantization block size for weights (e.g., 32)
 * @tparam qi                Quantization block size for inputs (e.g., 32)
 * @tparam block_q_t         Type of quantized weight block (e.g., block_q8_0)
 * @tparam vdr               Vectorization factor (number of elements per lane)
 * @tparam vec_dot_q_cuda    Function for computing vectorized dot-product between quantized blocks
 *
 * Kernel Parameters:
 * @param all_weights         Pointer to all expert weight matrices, [num_experts, N, K] (quantized)
 * @param all_inputs          Pointer to all input tokens, [M_total, K] (quantized)
 * @param sorted_token_ids    Sorted token indices for batch processing
 * @param expert_ids          Expert ID for each token
 * @param topk_weights        Optional top-k MoE weight per token
 * @param all_outputs         Output buffer [M_total, N] (float)
 * @param num_experts         Number of experts
 * @param topk                Top-k experts selected per token
 * @param size_m              Number of tokens processed (M dimension)
 * @param size_n              Output feature dimension (N dimension)
 * @param size_k              Input feature dimension (K dimension)
 * @param k_padded            Padded K dimension for GGUF stride
*/
// SwarmLLM patch: each lane reads its blocks of the weight row straight from
// memory, as llama.cpp's `mul_mat_vec_q` does for its MoE path (`mmvq.cu`,
// MUL_MAT_ID) — the row is read once, so staging it in shared memory
// (`moe_gemm_gguf_kernel_staged`) only serialised the read on the few lanes
// that copied it. Each lane sums the same blocks in the same order, so the
// products are bit-identical. Measured on an RTX 3070 Laptop, 8 pairs
// (one token's top-8): Qwen3-30B-A3B's 768-wide down rows 96 -> 50 us (Q3_K)
// and 130 -> 37 us (Q6_K), Qwen3.6-35B-A3B's 512-wide down rows (Q6_K)
// 126 -> 27 us, gate/up 32 -> 23 us (Q2_K) and 40-61 -> 14-25 us (Q4_K),
// gpt-oss's MXFP4 92 -> 54 us (`scratchpad` microbench, 2026-12-11).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void moe_gemm_gguf_kernel(
    const void * __restrict__ all_weights,       // [num_experts, N, K] (quantized)
    const unsigned long long * __restrict__ expert_where, // SwarmLLM patch (#366 (5)): [num_experts] addresses, or null
    const void * __restrict__ all_inputs,        // [M_total, K] (quantized, M_total is total tokens)
    const int32_t* __restrict__ sorted_token_ids,// [M] (M = num tokens processed)
    const int32_t* __restrict__ expert_ids,      // [M]
    const float* __restrict__ topk_weights,      // [M]
    float * __restrict__ all_outputs,            // [M_total, N] (float)
    int num_experts,
    int topk,
    int size_m, int size_n, int size_k, // M, N, K are the logical dims
    int k_padded // Padded K-dim for GGUF stride
) {
    const int laneId = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y; // output row (n)
    const int m_idx = blockIdx.y;                          // pair (token, expert)
    if (row >= size_n || m_idx >= size_m) {
        return;
    }
    const size_t weight_expert_stride_bytes = (size_t)(size_n * size_k) / qk * sizeof(block_q_t);
    const size_t input_task_stride_bytes    = (size_t)k_padded / QK8_1 * sizeof(block_q8_1);
    const size_t output_task_stride_elems   = (size_t)size_n;
    // SwarmLLM patch: a null `sorted_token_ids` is pair m's own row — a decode
    // step hands its picks unsorted, as each pair is read on its own here.
    const int token_id = sorted_token_ids ? sorted_token_ids[m_idx] : m_idx;
    const int expert = expert_ids[m_idx];
    if (expert < 0 || expert >= num_experts) return;
    const float scale = (topk_weights) ? topk_weights[token_id] : 1.0f;
    // SwarmLLM patch (#366 (5)): an expert kept in system memory is read
    // where the layer's bank says — a slot on the card, or its place in mapped
    // host memory (`moe_bank.cu`).
    const block_q_t * __restrict__ w_expert = expert_where
        ? (const block_q_t *)expert_where[expert]
        : (const block_q_t *)((const char *)all_weights + (size_t)expert * weight_expert_stride_bytes);
    const int input_index = topk_weights ? token_id : (token_id / topk);
    const block_q8_1 * __restrict__ y_ptr =
        (const block_q8_1 *)((const char *)all_inputs + (size_t)input_index * input_task_stride_bytes);
    const int blocks_per_row_x = size_k / qk;
    const int blocks_per_iter  = vdr * WARP_SIZE / qi; // one warp per row
    const block_q_t * __restrict__ w_row = w_expert + (size_t)row * blocks_per_row_x;
    float acc = 0.0f;
    for (int kbx = laneId / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (laneId % (qi / vdr));
        acc += vec_dot_q_cuda(&w_row[kbx], &y_ptr[kby], kqs);
    }
    float v = warp_reduce_sum(acc) * scale;
    if (laneId == 0) {
        float * __restrict__ out_ptr =
            all_outputs + ((size_t)token_id) * output_task_stride_elems;
        out_ptr[row] = v;
    }
}

// The kernel as attention.rs wrote it, kept behind `SWARMLLM_MOE_ROW_READ=staged`
// for the A/B: each warp first copies its row into shared memory — done by
// only `size_k / qk` lanes (3 of 32 for Qwen3-30B-A3B's 768-wide down rows),
// each copying a whole block struct, then a barrier — though nothing else
// reads the row.
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void moe_gemm_gguf_kernel_staged(
    const void * __restrict__ all_weights,       // [num_experts, N, K] (quantized)
    const unsigned long long * __restrict__ expert_where, // SwarmLLM patch (#366 (5)): [num_experts] addresses, or null
    const void * __restrict__ all_inputs,        // [M_total, K] (quantized, M_total is total tokens)
    const int32_t* __restrict__ sorted_token_ids,// [M] (M = num tokens processed)
    const int32_t* __restrict__ expert_ids,      // [M]
    const float* __restrict__ topk_weights,      // [M]
    float * __restrict__ all_outputs,            // [M_total, N] (float)
    int num_experts,
    int topk,
    int size_m, int size_n, int size_k, // M, N, K are the logical dims
    int k_padded // Padded K-dim for GGUF stride
) {
    const int laneId = threadIdx.x;
    const int wrapId = threadIdx.y;
    const int nWraps = blockDim.y;
    const int row = blockIdx.x * nWraps + wrapId; // This is the 'n' dimension (output row)
    const int m_idx = blockIdx.y; // This is the 'm' dimension (token index)
    
    // This block computes the dot product for `output[token_id][n_row]`
    
    if (row >= size_n || m_idx >= size_m) {
        return;
    }

    // strides
    const size_t weight_expert_stride_bytes = (size_t)(size_n * size_k) / qk * sizeof(block_q_t);
    const size_t input_task_stride_bytes    = (size_t)k_padded / QK8_1 * sizeof(block_q8_1);
    const size_t output_task_stride_elems   = (size_t)size_n;

    const int token_id = sorted_token_ids ? sorted_token_ids[m_idx] : m_idx; // The *actual* row in input/output tensors
    const int expert = expert_ids[m_idx];
    
    // If expert is invalid, this token does not participate.
    if (expert < 0 || expert >= num_experts) return;

    // Get the scaling factor for this token/expert pair
    const float scale = (topk_weights) ? topk_weights[token_id] : 1.0f;

    // SwarmLLM patch (#366 (5)): an expert kept in system memory is read
    // where the layer's bank says — a slot on the card, or its place in mapped
    // host memory (`moe_bank.cu`).
    const block_q_t * __restrict__ w_expert = expert_where
        ? (const block_q_t *)expert_where[expert]
        : (const block_q_t *)((const char *)all_weights + (size_t)expert * weight_expert_stride_bytes);

    const int input_index = topk_weights ? token_id : (token_id / topk);
    const block_q8_1 * __restrict__ y_ptr =
        (const block_q8_1 *)((const char *)all_inputs + (size_t)input_index * input_task_stride_bytes);

    // dot-product tiling along k
    const int blocks_per_row_x = size_k / qk;
    const int blocks_per_iter  = vdr * WARP_SIZE / qi; // no nwarps factor: one warp per batch item

    extern __shared__ int8_t shared_bytes[];
    block_q_t* w_shared_row = reinterpret_cast<block_q_t*>(shared_bytes);
    for (int i = laneId; i < blocks_per_row_x; i += WARP_SIZE) {
        w_shared_row[wrapId * blocks_per_row_x + i] = w_expert[row * blocks_per_row_x + i];
    }
    __syncthreads();

    // accumulators for rows_per_block rows (usually 1)
    float acc = 0.0f;

    #pragma unroll
    for (int kbx = laneId / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (laneId % (qi / vdr));
        acc += vec_dot_q_cuda(
            // &w_expert[kbx + row * blocks_per_row_x],
            &w_shared_row[wrapId * blocks_per_row_x + kbx],
            &y_ptr[kby],
            kqs);
    }

    float v = warp_reduce_sum(acc) * scale;
    if (laneId == 0) {
        float * __restrict__ out_ptr =
            all_outputs + ((size_t)token_id) * output_task_stride_elems;
        out_ptr[row] = v;
    }
}

// SwarmLLM patch: a decode step's gate and up products and their SiLU
// product in ONE launch — `silu(gate . x) * (up . x)` for each pair's expert
// row — where three made it: two `moe_gemm_gguf_kernel`s (each after its own
// quantize of x) and `silu_mul_f32` (`kernels/fused_decode.cu`). A warp sums
// its gate row and its up row each exactly as `moe_gemm_gguf_kernel` sums one
// (the same blocks on the same lanes in the same order, the same butterfly,
// the same `* 1.0f`), and the product is `silu_mul_f32`'s expression, so the
// bits are the three launches'. Pair r is row r, input row r / topk (the
// one-row kernel's unsorted, unweighted gate and up). Prior art: llama.cpp's
// mmvq fuses a gate, an up and their GLU into one launch the same way
// (`ggml_cuda_mm_fusion_args_device`, `mul_mat_vec_q`'s `fusion.gate`).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void moe_gemm_gguf_silu_kernel(
    const void * __restrict__ gate_weights,             // [num_experts, N, K], or null
    const unsigned long long * __restrict__ gate_where, // [num_experts] addresses, or null
    const void * __restrict__ up_weights,
    const unsigned long long * __restrict__ up_where,
    const void * __restrict__ all_inputs,               // [M / topk, K] quantized
    const int32_t* __restrict__ expert_ids,             // [M]
    float * __restrict__ all_outputs,                   // [M, N]
    const float * __restrict__ gate_bias,               // [num_experts, N], or null
    const float * __restrict__ up_bias,                 // [num_experts, N], or null
    float oai_limit,                                    // 0: SiLU, else gpt-oss's SwiGLU clamped there
    int num_experts,
    int topk,
    int size_m, int size_n, int size_k,
    int k_padded
) {
    const int laneId = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int m_idx = blockIdx.y;
    if (row >= size_n || m_idx >= size_m) {
        return;
    }
    const size_t weight_expert_stride_bytes = (size_t)(size_n * size_k) / qk * sizeof(block_q_t);
    const size_t input_task_stride_bytes    = (size_t)k_padded / QK8_1 * sizeof(block_q8_1);
    const int expert = expert_ids[m_idx];
    if (expert < 0 || expert >= num_experts) return;
    const float scale = 1.0f;
    const block_q_t * __restrict__ g_expert = gate_where
        ? (const block_q_t *)gate_where[expert]
        : (const block_q_t *)((const char *)gate_weights + (size_t)expert * weight_expert_stride_bytes);
    const block_q_t * __restrict__ u_expert = up_where
        ? (const block_q_t *)up_where[expert]
        : (const block_q_t *)((const char *)up_weights + (size_t)expert * weight_expert_stride_bytes);
    const block_q8_1 * __restrict__ y_ptr =
        (const block_q8_1 *)((const char *)all_inputs + (size_t)(m_idx / topk) * input_task_stride_bytes);
    const int blocks_per_row_x = size_k / qk;
    const int blocks_per_iter  = vdr * WARP_SIZE / qi;
    const block_q_t * __restrict__ g_row = g_expert + (size_t)row * blocks_per_row_x;
    const block_q_t * __restrict__ u_row = u_expert + (size_t)row * blocks_per_row_x;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int kbx = laneId / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (laneId % (qi / vdr));
        acc_g += vec_dot_q_cuda(&g_row[kbx], &y_ptr[kby], kqs);
        acc_u += vec_dot_q_cuda(&u_row[kbx], &y_ptr[kby], kqs);
    }
    float g = warp_reduce_sum(acc_g) * scale;
    float u = warp_reduce_sum(acc_u) * scale;
    if (laneId == 0) {
        const size_t b = (size_t)expert * size_n + row;
        if (gate_bias) g += gate_bias[b];
        if (up_bias) u += up_bias[b];
        float& out = all_outputs[(size_t)m_idx * size_n + row];
        if (oai_limit == 0.0f) {
            out = (g / (1.0f + expf(-g))) * u;
        } else {
            // `swiglu_oai_mul_f32` (kernels/fused_decode.cu), alpha 1.702.
            const float x = fminf(g, oai_limit);
            const float y = fmaxf(fminf(u, oai_limit), -oai_limit);
            const float out_glu = x / (1.0f + expf(-x * 1.702f));
            out = out_glu * (1.0f + y);
        }
    }
}

// SwarmLLM patch: a decode step's down product and the sum over each token's
// picks in ONE launch, where two made it (`moe_gemm_gguf_kernel` weighted by
// the picks, then `moe_sum_picks`): a block a (output row, token), warp j its
// pick j's row — summed exactly as the one-row kernel sums it, then weighed by
// one rounded multiply (`__fmul_rn`, the `* scale` there) — and one thread
// adds the k values as `moe_sum_picks` does (`0.0f + v`, then the halving tree
// over zero-padded slots, candle's `fast_sum` order), so the bits are the two
// launches'. Pair t * topk + j is input row t * topk + j. topk <= 16.
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void moe_gemm_gguf_sum_kernel(
    const void * __restrict__ all_weights,              // [num_experts, N, K], or null
    const unsigned long long * __restrict__ expert_where, // [num_experts] addresses, or null
    const void * __restrict__ all_inputs,               // [tokens * topk, K] quantized
    const int32_t* __restrict__ expert_ids,             // [tokens * topk]
    const float* __restrict__ topk_weights,             // [tokens * topk]
    float * __restrict__ all_outputs,                   // [tokens, N]
    const float * __restrict__ bias,                    // [num_experts, N], or null: before the weight
    int num_experts,
    int topk,
    int size_n, int size_k,
    int k_padded,
    bool add                                            // to what `all_outputs` holds
) {
    constexpr int MOST_PICKS = 16;
    __shared__ float picked[MOST_PICKS];
    const int laneId = threadIdx.x;
    const int j = threadIdx.y;
    const int row = blockIdx.x;
    const int t = blockIdx.y;
    const int m_idx = t * topk + j;
    const size_t weight_expert_stride_bytes = (size_t)(size_n * size_k) / qk * sizeof(block_q_t);
    const size_t input_task_stride_bytes    = (size_t)k_padded / QK8_1 * sizeof(block_q8_1);
    const int expert = expert_ids[m_idx];
    float v = 0.0f;
    if (expert >= 0 && expert < num_experts) {
        const block_q_t * __restrict__ w_expert = expert_where
            ? (const block_q_t *)expert_where[expert]
            : (const block_q_t *)((const char *)all_weights + (size_t)expert * weight_expert_stride_bytes);
        const block_q8_1 * __restrict__ y_ptr =
            (const block_q8_1 *)((const char *)all_inputs + (size_t)m_idx * input_task_stride_bytes);
        const int blocks_per_row_x = size_k / qk;
        const int blocks_per_iter  = vdr * WARP_SIZE / qi;
        const block_q_t * __restrict__ w_row = w_expert + (size_t)row * blocks_per_row_x;
        float acc = 0.0f;
        for (int kbx = laneId / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (laneId % (qi / vdr));
            acc += vec_dot_q_cuda(&w_row[kbx], &y_ptr[kby], kqs);
        }
        float sum = warp_reduce_sum(acc);
        if (bias) sum += bias[(size_t)expert * size_n + row];
        v = __fmul_rn(sum, topk_weights[m_idx]);
    }
    if (laneId == 0) picked[j] = v;
    __syncthreads();
    if (j != 0 || laneId != 0) return;
    int p = 1;
    while (p < topk) p <<= 1;
    float s[MOST_PICKS];
#pragma unroll
    for (int i = 0; i < MOST_PICKS; i++) s[i] = (i < topk) ? 0.0f + picked[i] : 0.0f;
    for (int h = p / 2; h > 0; h >>= 1) {
#pragma unroll
        for (int i = 0; i < MOST_PICKS / 2; i++)
            if (i < h) s[i] += s[i + h];
    }
    float& out = all_outputs[(size_t)t * size_n + row];
    out = add ? out + s[0] : s[0];
}

}

#define LAUNCH_MOE_GGUF(qk, qi, block_q_t, vdr, vec_dot_q_cuda) \
    if (moe_rows_read_staged()) {\
    const int shared_bytes = size_k / qk * sizeof(block_q_t) * nWraps + 1024;\
    vllm_rs::moe_gemm_gguf_kernel_staged<qk, qi, block_q_t, vdr, vec_dot_q_cuda> \
        <<<grid_dim, block_dim, shared_bytes, stream>>>(\
        weights, expert_where, y_q8_1,\
        sorted_token_ids, expert_ids, topk_weights,\
        outputs,\
        num_experts, topk,\
        size_m, size_n, size_k,\
        kx_padded\
    );\
    } else {\
    vllm_rs::moe_gemm_gguf_kernel<qk, qi, block_q_t, vdr, vec_dot_q_cuda> \
        <<<grid_dim, block_dim, 0, stream>>>(\
        weights, expert_where, y_q8_1,\
        sorted_token_ids, expert_ids, topk_weights,\
        outputs,\
        num_experts, topk,\
        size_m, size_n, size_k,\
        kx_padded\
    );\
    }\

// SwarmLLM patch: `SWARMLLM_MOE_ROW_READ=staged` launches the kernel as it was
// (each row copied to shared memory first) — the A/B for the direct read.
// Read once (a local static's initializer runs once, thread-safe); host code,
// so a captured step reads it as an eager one does.
static bool moe_rows_read_staged() {
    static const bool staged = [] {
        const char* v = getenv("SWARMLLM_MOE_ROW_READ");
        return v != nullptr && strcmp(v, "staged") == 0;
    }();
    return staged;
}


// SwarmLLM patch (#366 (5)): `moe_gemm_gguf` with each expert read where
// `expert_where[e]` says (an expert bank's table, `moe_bank.cu`), or — null —
// at `weights + e * stride` as before. `moe_gemm_gguf` below keeps candle-nn's
// signature (its `moe.rs` calls it).
extern "C" void moe_gemm_gguf_where(
    const float* inputs, //must be float
    const void* weights,
    const unsigned long long* expert_where,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const float* topk_weights,
    float* outputs,
    int num_experts,
    int topk,
    int size_m,         // M (num tokens to process)
    int size_n,         // N (output dim)
    int size_k,         // K (input dim)
    int quant_type,     // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5, Q4_0: 15, Q4_1: 16, Q5_0: 17, Q5_1: 18, MXFP4: 19, IQ4_NL: 20, IQ4_XS: 21, NVFP4: 22, IQ2_XXS: 23, IQ2_XS: 24, IQ2_S: 25, IQ3_XXS: 26, IQ3_S: 27, IQ1_S: 28, IQ1_M: 29, Q2_0: 30
    cudaStream_t stream
) {
    const int QUANTIZE_BLOCK_SIZE = CUDA_QUANTIZE_BLOCK_SIZE;
    const int kx_padded = pad(size_k, MATRIX_ROW_PADDING);
    const int num_blocks = ceil_div(kx_padded, QUANTIZE_BLOCK_SIZE);
    int m = topk_weights ? size_m : size_m / topk;
    dim3 grid_dim_quant(num_blocks, m, 1);
    dim3 block_dim_quant(QUANTIZE_BLOCK_SIZE, 1, 1);
    int y_size_in_bytes =
        m * (kx_padded / QK8_1 * sizeof(block_q8_1));
    void* y_q8_1 = nullptr;
    cudaMallocAsync(&y_q8_1, y_size_in_bytes, stream);
    quantize_q8_1<<<grid_dim_quant, block_dim_quant, 0, stream>>>(inputs, y_q8_1, size_k, kx_padded);

    const int nWraps = 4;
    dim3 grid_dim(ceil_div(size_n, nWraps), size_m, 1);
    dim3 block_dim(WARP_SIZE, nWraps, 1);

    //Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5,
    switch (quant_type) {
        case 0: // Q8_0
        {
            LAUNCH_MOE_GGUF(QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
            break;
        }
        case 1: // Q4K
        {
            LAUNCH_MOE_GGUF(QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
            break;
        }
        case 2: // Q2_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1);
            break;
        }
        case 3: // Q3_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1);
            break;
        }
        case 4: // Q5_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
            break;
        }
        case 5: // Q6K
        {
            LAUNCH_MOE_GGUF(QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
            break;
        }
        // SwarmLLM patch: the 32-block types. A row whose width is not a
        // multiple of 256 cannot hold a K-quant, so llama.cpp's quantizer
        // stores it in one of these (`tensor_type_fallback`: Q2_K/Q3_K -> Q4_0,
        // Q4_K -> Q5_0, Q5_K -> Q5_1) — every Gemma 4 26B-A4B upload's down
        // experts (704 wide), FUTURE_WORK #292. Each launches as llama.cpp's
        // `mul_mat_vec_q` does for its type: the same vec_dot, qi and vdr.
        // Ids from 15: attention.rs, where this kernel comes from, numbers its
        // IQ types 6-14, so a port of those never meets these. The ids are
        // `layers::moe_card::kernel_type`'s (guard
        // `every_type_the_card_moe_kernels_are_handed_is_launched`).
        case 15: // Q4_0
        {
            LAUNCH_MOE_GGUF(QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1);
            break;
        }
        case 16: // Q4_1
        {
            LAUNCH_MOE_GGUF(QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1);
            break;
        }
        case 17: // Q5_0
        {
            LAUNCH_MOE_GGUF(QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1);
            break;
        }
        case 18: // Q5_1
        {
            LAUNCH_MOE_GGUF(QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1);
            break;
        }
        // SwarmLLM patch: MXFP4 (gpt-oss's experts, FUTURE_WORK #390 step 7),
        // as llama.cpp's `mul_mat_vec_q` launches it (qi 4, vdr 2 — Q4_0's).
        case 19: // MXFP4
        {
            LAUNCH_MOE_GGUF(QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1);
            break;
        }
        // SwarmLLM patch: IQ4_NL and IQ4_XS (FUTURE_WORK #404), as llama.cpp's
        // `mul_mat_vec_q` launches them.
        case 20: // IQ4_NL
        {
            LAUNCH_MOE_GGUF(QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);
            break;
        }
        case 21: // IQ4_XS
        {
            LAUNCH_MOE_GGUF(QK_K, QI4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1);
            break;
        }
        // SwarmLLM patch: NVFP4 (Inkling 2's experts, FUTURE_WORK #390), as
        // llama.cpp's `mul_mat_vec_q` launches it (qi 8, vdr 4).
        case 22: // NVFP4
        {
            LAUNCH_MOE_GGUF(QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1);
            break;
        }
        // SwarmLLM patch: the formats of `grid_quants.cuh` (FUTURE_WORK #404).
        case 23: { LAUNCH_MOE_GGUF(QK_K, QI2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1); break; }
        case 24: { LAUNCH_MOE_GGUF(QK_K, QI2_XS, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1); break; }
        case 25: { LAUNCH_MOE_GGUF(QK_K, QI2_S, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1); break; }
        case 26: { LAUNCH_MOE_GGUF(QK_K, QI3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1); break; }
        case 27: { LAUNCH_MOE_GGUF(QK_K, QI3_S, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1); break; }
        case 28: { LAUNCH_MOE_GGUF(QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1); break; }
        case 29: { LAUNCH_MOE_GGUF(QK_K, QI1_M, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1); break; }
        case 30: { LAUNCH_MOE_GGUF(QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1); break; }
        default:
            break;
    }
    cudaFreeAsync(y_q8_1, stream);
}

#define LAUNCH_MOE_GGUF_SILU(qk, qi, block_q_t, vdr, vec_dot_q_cuda) \
    vllm_rs::moe_gemm_gguf_silu_kernel<qk, qi, block_q_t, vdr, vec_dot_q_cuda> \
        <<<grid_dim, block_dim, 0, stream>>>(\
        gate_weights, gate_where, up_weights, up_where, y_q8_1, expert_ids, outputs,\
        gate_bias, up_bias, oai_limit,\
        num_experts, topk, size_m, size_n, size_k, kx_padded)

// SwarmLLM patch: `outputs` [size_m, size_n] = silu(gate) * up of each pair's
// expert (`moe_gemm_gguf_silu_kernel`): x [size_m / topk, size_k] quantized
// ONCE for both. Gate and up share one type and shape (the caller checks);
// each is a stack or, with its `where`, an expert bank (#366 (5)). For gpt-oss
// (#390) `gate_bias` and `up_bias` are each expert's own, added before the
// activation, and `oai_limit` its SwiGLU's; null, null and 0 otherwise. Prior
// art: llama.cpp's mmvq takes the same into its launch (`fusion.x_bias`,
// `fusion.gate_bias`, `GGML_GLU_OP_SWIGLU_OAI`).
extern "C" void moe_gemm_gguf_silu_where(
    const float* inputs,
    const void* gate_weights,
    const unsigned long long* gate_where,
    const void* up_weights,
    const unsigned long long* up_where,
    const int32_t* expert_ids,
    float* outputs,
    const float* gate_bias,
    const float* up_bias,
    float oai_limit,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int quant_type,
    cudaStream_t stream
) {
    const int kx_padded = pad(size_k, MATRIX_ROW_PADDING);
    const int num_blocks = ceil_div(kx_padded, CUDA_QUANTIZE_BLOCK_SIZE);
    const int m = size_m / topk;
    dim3 grid_dim_quant(num_blocks, m, 1);
    dim3 block_dim_quant(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    int y_size_in_bytes = m * (kx_padded / QK8_1 * sizeof(block_q8_1));
    void* y_q8_1 = nullptr;
    cudaMallocAsync(&y_q8_1, y_size_in_bytes, stream);
    quantize_q8_1<<<grid_dim_quant, block_dim_quant, 0, stream>>>(inputs, y_q8_1, size_k, kx_padded);
    const int nWraps = 4;
    dim3 grid_dim(ceil_div(size_n, nWraps), size_m, 1);
    dim3 block_dim(WARP_SIZE, nWraps, 1);
    // The ids `moe_gemm_gguf_where` launches (`layers::moe_card::kernel_type`).
    switch (quant_type) {
        case 0: LAUNCH_MOE_GGUF_SILU(QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1); break;
        case 1: LAUNCH_MOE_GGUF_SILU(QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1); break;
        case 2: LAUNCH_MOE_GGUF_SILU(QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1); break;
        case 3: LAUNCH_MOE_GGUF_SILU(QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1); break;
        case 4: LAUNCH_MOE_GGUF_SILU(QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1); break;
        case 5: LAUNCH_MOE_GGUF_SILU(QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1); break;
        case 15: LAUNCH_MOE_GGUF_SILU(QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1); break;
        case 16: LAUNCH_MOE_GGUF_SILU(QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1); break;
        case 17: LAUNCH_MOE_GGUF_SILU(QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1); break;
        case 18: LAUNCH_MOE_GGUF_SILU(QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1); break;
        case 19: LAUNCH_MOE_GGUF_SILU(QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1); break;
        case 20: LAUNCH_MOE_GGUF_SILU(QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1); break;
        case 21: LAUNCH_MOE_GGUF_SILU(QK_K, QI4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1); break;
        case 22: LAUNCH_MOE_GGUF_SILU(QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1); break;
        case 23: LAUNCH_MOE_GGUF_SILU(QK_K, QI2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1); break;
        case 24: LAUNCH_MOE_GGUF_SILU(QK_K, QI2_XS, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1); break;
        case 25: LAUNCH_MOE_GGUF_SILU(QK_K, QI2_S, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1); break;
        case 26: LAUNCH_MOE_GGUF_SILU(QK_K, QI3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1); break;
        case 27: LAUNCH_MOE_GGUF_SILU(QK_K, QI3_S, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1); break;
        case 28: LAUNCH_MOE_GGUF_SILU(QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1); break;
        case 29: LAUNCH_MOE_GGUF_SILU(QK_K, QI1_M, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1); break;
        case 30: LAUNCH_MOE_GGUF_SILU(QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1); break;
        default: break;
    }
    cudaFreeAsync(y_q8_1, stream);
}

#define LAUNCH_MOE_GGUF_SUM(qk, qi, block_q_t, vdr, vec_dot_q_cuda) \
    vllm_rs::moe_gemm_gguf_sum_kernel<qk, qi, block_q_t, vdr, vec_dot_q_cuda> \
        <<<grid_dim, block_dim, 0, stream>>>(\
        weights, expert_where, y_q8_1, expert_ids, topk_weights, outputs, bias,\
        num_experts, topk, size_n, size_k, kx_padded, add != 0)

// SwarmLLM patch: `outputs` [tokens, size_n] = each token's sum over its
// `topk` picks of weight * (down . act) (`moe_gemm_gguf_sum_kernel`): `inputs`
// [tokens * topk, size_k], pair r's own row. topk <= 16 (the caller checks).
// `add`: added to what `outputs` holds. `bias`: each expert's own on its down
// outputs, added before the weight (gpt-oss), or null.
extern "C" void moe_gemm_gguf_sum_where(
    const float* inputs,
    const void* weights,
    const unsigned long long* expert_where,
    const int32_t* expert_ids,
    const float* topk_weights,
    float* outputs,
    const float* bias,
    int num_experts,
    int topk,
    int tokens,
    int size_n,
    int size_k,
    int quant_type,
    int add,
    cudaStream_t stream
) {
    if (tokens <= 0 || topk <= 0 || topk > 16) return;
    const int kx_padded = pad(size_k, MATRIX_ROW_PADDING);
    const int num_blocks = ceil_div(kx_padded, CUDA_QUANTIZE_BLOCK_SIZE);
    const int m = tokens * topk;
    dim3 grid_dim_quant(num_blocks, m, 1);
    dim3 block_dim_quant(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    int y_size_in_bytes = m * (kx_padded / QK8_1 * sizeof(block_q8_1));
    void* y_q8_1 = nullptr;
    cudaMallocAsync(&y_q8_1, y_size_in_bytes, stream);
    quantize_q8_1<<<grid_dim_quant, block_dim_quant, 0, stream>>>(inputs, y_q8_1, size_k, kx_padded);
    dim3 grid_dim(size_n, tokens, 1);
    dim3 block_dim(WARP_SIZE, topk, 1);
    // The ids `moe_gemm_gguf_where` launches (`layers::moe_card::kernel_type`).
    switch (quant_type) {
        case 0: LAUNCH_MOE_GGUF_SUM(QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1); break;
        case 1: LAUNCH_MOE_GGUF_SUM(QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1); break;
        case 2: LAUNCH_MOE_GGUF_SUM(QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1); break;
        case 3: LAUNCH_MOE_GGUF_SUM(QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1); break;
        case 4: LAUNCH_MOE_GGUF_SUM(QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1); break;
        case 5: LAUNCH_MOE_GGUF_SUM(QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1); break;
        case 15: LAUNCH_MOE_GGUF_SUM(QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1); break;
        case 16: LAUNCH_MOE_GGUF_SUM(QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1); break;
        case 17: LAUNCH_MOE_GGUF_SUM(QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1); break;
        case 18: LAUNCH_MOE_GGUF_SUM(QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1); break;
        case 19: LAUNCH_MOE_GGUF_SUM(QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1); break;
        case 20: LAUNCH_MOE_GGUF_SUM(QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1); break;
        case 21: LAUNCH_MOE_GGUF_SUM(QK_K, QI4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1); break;
        case 22: LAUNCH_MOE_GGUF_SUM(QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1); break;
        case 23: LAUNCH_MOE_GGUF_SUM(QK_K, QI2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1); break;
        case 24: LAUNCH_MOE_GGUF_SUM(QK_K, QI2_XS, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1); break;
        case 25: LAUNCH_MOE_GGUF_SUM(QK_K, QI2_S, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1); break;
        case 26: LAUNCH_MOE_GGUF_SUM(QK_K, QI3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1); break;
        case 27: LAUNCH_MOE_GGUF_SUM(QK_K, QI3_S, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1); break;
        case 28: LAUNCH_MOE_GGUF_SUM(QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1); break;
        case 29: LAUNCH_MOE_GGUF_SUM(QK_K, QI1_M, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1); break;
        case 30: LAUNCH_MOE_GGUF_SUM(QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1); break;
        default: break;
    }
    cudaFreeAsync(y_q8_1, stream);
}

extern "C" void moe_gemm_gguf(
    const float* inputs,
    const void* weights,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const float* topk_weights,
    float* outputs,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int quant_type,
    cudaStream_t stream
) {
    moe_gemm_gguf_where(inputs, weights, nullptr, sorted_token_ids, expert_ids, topk_weights,
                        outputs, num_experts, topk, size_m, size_n, size_k, quant_type, stream);
}
