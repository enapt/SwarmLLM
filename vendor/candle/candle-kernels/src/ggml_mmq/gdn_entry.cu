// SwarmLLM: Qwen 3.5's gated delta rule, SIXTEEN tokens at a time on a card's
// tensor cores — llama.cpp's chunked kernel for a prompt's rows.
//
// `src/ggml-cuda/gated-delta-net-mma.{cuh,cu.inc}` are llama.cpp's
// `gated-delta-net-mma.{cuh,cu}` from commit 0bc838c75ca2 (2026-12-09; MIT, see
// LICENSE; the kernel is its #29353), the device half verbatim, cut where its
// host half begins. This file gives it what our older copies of `common.cuh`
// and `mma.cuh` lack, and a launcher that takes the caller's stream and answers
// with a code, as `swarm_mmq.cuh` does for the quantized products.
//
// What it is: the recurrence S <- a S + b k (v - a S'k)' over C = 16 rows is a
// block update (delta = (I + A)^-1 (v - K S), A the rows' own strictly lower
// Gram matrix), so a chunk is matrix products and one 16 x 16 triangular
// inverse, where `kernels/delta_rule.cu` walks the rows one after another. Each
// operand goes to the tensor cores as a bf16 value and its bf16 residual, the
// state stays f32 in registers. The same numbers to rounding, not the same bits.
//
// Why: 82 of a 512-row pass's 735 ms on a Qwen 3.8 27B (58 layers on an RTX
// 3070 Laptop) were the row-by-row kernel, 1.87 ms a layer, against 0.85 in
// llama.cpp (nsys, 2027-01-01).
#include "swarm_mmq.cuh"

namespace swarm_ggml {

// From llama.cpp's `common.cuh` of that commit.
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_GB10            1210

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width) {
    return __shfl_sync(0xffffffff, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width) {
    return __shfl_up_sync(0xffffffff, value, delta, width);
}

// From llama.cpp's `mma.cuh` of that commit, the NVIDIA branches.
namespace ggml_cuda_mma {
    template <int stride, typename T>
    static __device__ __forceinline__ uint32_t swizzle(const uint32_t offset, const uint32_t i) {
        static_assert(sizeof(T) <= 4, "unsupported type size");
        constexpr int stride_bytes = stride*sizeof(T);
        static_assert(stride_bytes % 16 == 0, "bad stride");
        constexpr uint32_t shift = sizeof(T) == 1 ? 4 : (sizeof(T) == 2 ? 3 : 2);
        if (stride_bytes % 32 != 0) {
            return offset; // Equivalent to padding with 16 bytes.
        }
        if (stride_bytes % 64 != 0) {
            return offset ^ (((i / 4) % 2) << shift);
        }
        if (stride_bytes % 128 != 0) {
            return offset ^ (((i / 2) % 4) << shift);
        }
        return offset ^ ((i % 8) << shift);
    }

    template <int stride, int I, int J, typename T, data_layout dl>
    static __device__ __forceinline__ void load_ldmatrix_swizzled(
            tile<I, J, T, dl> & t, const T * __restrict__ xs0, const int offset) {
#if defined(TURING_MMA_AVAILABLE)
        static_assert(I == 8 || I == 16, "bad tile width");
        static_assert(J ==  8, "bad tile height");
        const int i = threadIdx.x % t.I;
        const int j = ((threadIdx.x / t.I) * (t.J / 2)) % t.J;
        int offset_ij = offset + i * stride + j;
        offset_ij = swizzle<stride, T>(offset_ij, i);
        int * xi = (int *) t.x;
        if constexpr (I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                : "l"(xs0 + offset_ij));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
                : "=r"(xi[0]), "=r"(xi[1])
                : "l"(xs0 + offset_ij));
        }
#else
        GGML_UNUSED_VARS(t, xs0, offset);
        NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
    }

    template <int stride, int I, typename T, data_layout dl>
    static __device__ __forceinline__ void load_ldmatrix_trans_swizzled(
            tile<I, 8, T, dl> & t, const T * __restrict__ xs0, const int offset) {
#if defined(TURING_MMA_AVAILABLE)
        static_assert(I == 8 || I == 16, "bad tile width");
        static_assert(dl == DATA_LAYOUT_I_MAJOR, "bad data layout");
        const int i = threadIdx.x % 16;
        const int j = I == 16 ? (threadIdx.x / 16) * (t.J / 2) : 0;
        int offset_ij = offset + i * stride + j;
        offset_ij = swizzle<stride, T>(offset_ij, i);
        int * xi = (int *) t.x;
        if constexpr (I == 16) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                : "l"(xs0 + offset_ij));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0, %1}, [%2];"
                : "=r"(xi[0]), "=r"(xi[1])
                : "l"(xs0 + offset_ij));
        }
#else
        GGML_UNUSED_VARS(t, xs0, offset);
        NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
    }
} // namespace ggml_cuda_mma

#include "ggml-cuda/gated-delta-net-mma.cu.inc"
} // namespace ggml_cuda_gated_delta_net_mma: the .inc ends inside it

// Every image this build carries has bf16 tensor cores: a card newer than all
// of them runs the PTX of the lowest, whose kernel is empty below Ampere.
template <class... Archs>
static constexpr bool swarm_gdn_all_from_ampere(Archs... archs) {
    return ((archs >= GGML_CUDA_CC_AMPERE) && ...);
}

template <int C, int V, int BLOCKS>
static swarm_mmq_status swarm_gdn_launch(
        const swarm_mmq_device & dev, const ggml_cuda_gdn_mma_args & a, const int64_t blocks, cudaStream_t stream) {
    using namespace ggml_cuda_gated_delta_net_mma;
    if (sizeof(shared<C, V>) > dev.smpbo) {
        return SWARM_MMQ_NO_TILE;
    }
    // Raised once per kernel and device, as `swarm_mmq_launch` does.
    static bool raised[GGML_CUDA_MAX_DEVICES] = { false };
    int id = 0;
    if (cudaGetDevice(&id) != cudaSuccess || id < 0 || id >= GGML_CUDA_MAX_DEVICES) {
        return SWARM_MMQ_CUDA_ERROR;
    }
    if (!raised[id]) {
        if (cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 sizeof(shared<C, V>)) != cudaSuccess) {
            return SWARM_MMQ_CUDA_ERROR;
        }
        raised[id] = true;
    }
    gdn_single<C, V, BLOCKS><<<int(blocks), dim3(32, 8), sizeof(shared<C, V>), stream>>>(a);
    return cudaGetLastError() == cudaSuccess ? SWARM_MMQ_OK : SWARM_MMQ_CUDA_ERROR;
}

} // namespace swarm_ggml

using namespace swarm_ggml;

// The gated delta rule over `n_tokens` rows of `n_seqs` sequences: `H` value
// heads over `H_k` key heads (head h reads key head h % H_k), both 128 wide.
// Strides are in floats, for (head, token, sequence). `state` and `state_out`
// are `[n_seqs, H, 128, 128]`, a row a value dimension; `dst` is
// `[n_seqs, n_tokens, H, 128]`. Which cards, shapes and row counts it takes, and
// how a head is split over blocks, is llama.cpp's `select_gdn_mma_path`;
// SWARM_MMQ_UNSUPPORTED, nothing launched, for the rest.
extern "C" int swarm_gdn_chunks(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * state, float * dst, float * state_out,
        const int64_t H, const int64_t H_k, const int64_t n_tokens, const int64_t n_seqs,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const float scale, const int64_t stream) {
    if (H_k != 16 || (H != 16 && H != 32 && H != 48 && H != 64) || n_tokens < 64 || n_tokens > INT64_MAX - 32 ||
        n_seqs <= 0 || n_seqs > INT_MAX / (H * 4) || !swarm_gdn_all_from_ampere(__CUDA_ARCH_LIST__)) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &capture) != cudaSuccess) {
        (void) cudaGetLastError();
        return SWARM_MMQ_CUDA_ERROR;
    }
    if (capture != cudaStreamCaptureStatusNone) {
        return SWARM_MMQ_CAPTURING;
    }
    swarm_mmq_device dev;
    const swarm_mmq_status got = swarm_mmq_current_device(dev);
    if (got != SWARM_MMQ_OK) {
        return got;
    }
    // "Enable only architectures benchmarked for this schedule."
    if (dev.cc != GGML_CUDA_CC_AMPERE_GA10X && dev.cc != GGML_CUDA_CC_ADA_LOVELACE &&
        dev.cc != GGML_CUDA_CC_BLACKWELL && dev.cc != GGML_CUDA_CC_GB10) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    const ggml_cuda_gdn_mma_args a = {
        q, k, v, g, beta, state, dst, state_out,
        H, H_k, n_tokens, n_seqs, 1,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        scale, true,
    };
    (void) cudaGetLastError(); // an earlier call's error is not this launch's
    const cudaStream_t on = (cudaStream_t) stream;
    const int64_t heads = H * n_seqs;
    // "Value splitting pays off when whole heads leave at least half the SMs idle."
    if (heads * 2 <= dev.nsm) {
        // "A grid that already fits in one wave benefits from a larger register budget."
        return heads * 4 <= dev.nsm ? swarm_gdn_launch<16, 32, 1>(dev, a, heads * 4, on)
                                    : swarm_gdn_launch<16, 32, 2>(dev, a, heads * 4, on);
    }
    return swarm_gdn_launch<16, 128, 1>(dev, a, heads, on);
}
