// SwarmLLM: the C entry points of llama.cpp's MMQ, called from the vendored
// candle-core (`quantized/cuda.rs`, declared in candle-kernels' `ffi.rs`).
// Why this kernel, and what was replaced: `swarm_mmq.cuh`.
#include "swarm_mmq.cuh"

namespace swarm_ggml {

#include "ggml-cuda/quantize.cuh"
// llama.cpp's activation quantizers, verbatim (renamed so no build compiles
// it on its own: every kernel here is reached through this file).
#include "ggml-cuda/quantize.cu.inc"

// ggml's fatal-error hooks, which the copied headers call and which ggml.c
// and ggml-cuda.cu define (`ggml_abort` is `swarm_ggml_abort` here, see
// swarm_mmq.cuh). The launchers here check what they can first and
// return a status, so these are reached only by an assertion inside llama.cpp
// code that a valid call cannot trip.
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fprintf(stderr, "\n");
    abort();
}

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "CUDA error: %s\n  in %s at %s:%d\n  %s\n", msg, func, file, line, stmt);
    abort();
}

// ggml-cuda.cu's, verbatim: the quantizers' launch helper asks it which
// device a kernel runs on (`ggml_cuda_kernel_can_use_pdl`).
int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

// An empty kernel built with the rest of this library: where the driver has
// no image of it for the current card, it has none of the others either.
__global__ void swarm_mmq_probe() {}

swarm_mmq_status swarm_mmq_current_device(swarm_mmq_device & out) {
    static std::mutex       mu;
    static bool             known[GGML_CUDA_MAX_DEVICES] = { false };
    static swarm_mmq_device cache[GGML_CUDA_MAX_DEVICES];

    int id = 0;
    if (cudaGetDevice(&id) != cudaSuccess || id < 0 || id >= GGML_CUDA_MAX_DEVICES) {
        return SWARM_MMQ_CUDA_ERROR;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!known[id]) {
        int major = 0, minor = 0, nsm = 0, smpbo = 0, warp = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&smpbo, cudaDevAttrMaxSharedMemoryPerBlockOptin, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, id) != cudaSuccess) {
            return SWARM_MMQ_CUDA_ERROR;
        }
        cache[id] = swarm_mmq_device{ 100*major + 10*minor, nsm, size_t(smpbo), warp };
        known[id] = true;
    }
    out = cache[id];
    return SWARM_MMQ_OK;
}

} // namespace swarm_ggml

using namespace swarm_ggml;

// The types this build instantiates (the ones candle's own MMQ covered, MXFP4 —
// gpt-oss's experts, FUTURE_WORK #390 step 7 —, NVFP4 — Inkling 2's, #390 —,
// IQ4_NL / IQ4_XS and the formats below three bits a weight, #404, with the
// Ternary Bonsai uploads' own two, #837; llama.cpp has none for IQ1_M).
static int swarm_mmq_block_size(const int type) {
    switch (type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_MXFP4: case GGML_TYPE_IQ4_NL:
            return 32;
        case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_0:
            return 64;
        case GGML_TYPE_PQ2_0: case GGML_TYPE_PTQ1_0:
            return 128;
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S:
            return 256;
        default:
            return 0;
    }
}

// 1 where this kernel runs on the current device: int8 tensor cores
// (llama.cpp's `turing_mma_available`, which is also when llama.cpp itself
// takes MMQ for every batch), the 48 KiB of shared memory its tiles need, and
// an image of this library the driver can run here. The last is not implied
// by the first: `turing_mma_available` reads the architectures this file was
// compiled for (`__CUDA_ARCH_LIST__`), so it already says no to a card OLDER
// than the build, but yes to a newer one whose machine code it lacks (a 12.0
// card, a library built for 80). That card runs the library only from its
// PTX; without one, the first launch fails and the old kernels take over —
// this asks first instead.
extern "C" int swarm_mmq_available() {
    swarm_mmq_device dev;
    if (swarm_mmq_current_device(dev) != SWARM_MMQ_OK) {
        return 0;
    }
    if (!turing_mma_available(dev.cc) || dev.smpbo < 48 * 1024) {
        return 0;
    }
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, swarm_mmq_probe) != cudaSuccess) {
        (void) cudaGetLastError(); // not sticky: leave nothing for a later check to read
        return 0;
    }
    return 1;
}

// Each launch here is judged by the thread's last runtime error afterwards.
// An error an earlier, unrelated runtime call left behind would be read as the
// launch's own — and turn this kernel off for the process — so it is cleared
// before anything here launches.
static void swarm_mmq_clear_stale_error() {
    (void) cudaGetLastError();
}

// Which `block_q8_1_mmq` scale layout a weight type reads its activation in
// (0 = D4, 1 = DS4, 2 = D2S6), or -1 for a type not covered. Two weights
// whose layouts agree can share one quantized activation.
extern "C" int swarm_mmq_q8_1_layout(const int type) {
    if (swarm_mmq_block_size(type) == 0) {
        return -1;
    }
    return int(mmq_get_q8_1_ds_layout(ggml_type(type)));
}

// Bytes of the quantized activation for `ncols_y` rows of `ncols_x` values,
// with the tail llama.cpp allocates for a tile reading past the last row
// (`ggml_cuda_mmq_get_J_max` rows; the widest tile, 128, is always enough).
extern "C" size_t swarm_mmq_q8_1_bytes(const int64_t ncols_x, const int64_t ncols_y) {
    const int64_t padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    return size_t(ncols_y * padded) * sizeof(block_q8_1) / QK8_1 + 128 * sizeof(block_q8_1_mmq);
}

// `ncols_y` rows of `ncols_x` floats (`stride_y` floats apart) into `vy`, in
// the layout a weight of `type` reads.
extern "C" int swarm_mmq_quantize(
        const float * y, void * vy, const int type, const int64_t ncols_x, const int64_t ncols_y,
        const int64_t stride_y, const int64_t stream) {
    if (swarm_mmq_block_size(type) == 0 || ncols_x % 4 != 0 || ncols_y <= 0) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    const int64_t padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    swarm_mmq_clear_stale_error();
    quantize_mmq_q8_1_cuda(y, nullptr, vy, ggml_type(type), ncols_x, stride_y, stride_y*ncols_y, stride_y*ncols_y,
                           padded, ncols_y, 1, 1, (cudaStream_t) stream);
    return cudaGetLastError() == cudaSuccess ? SWARM_MMQ_OK : SWARM_MMQ_CUDA_ERROR;
}

// The one type switch both entries below launch through.
static swarm_mmq_status swarm_mmq_dispatch(
        const int type, const swarm_mmq_device & dev, const mmq_args & args, float * fixup,
        const size_t fixup_floats, size_t & needed, const bool go, const cudaStream_t s) {
    switch (type) {
        case GGML_TYPE_Q4_0: return swarm_mmq_case<GGML_TYPE_Q4_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q4_1: return swarm_mmq_case<GGML_TYPE_Q4_1>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q5_0: return swarm_mmq_case<GGML_TYPE_Q5_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q5_1: return swarm_mmq_case<GGML_TYPE_Q5_1>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q8_0: return swarm_mmq_case<GGML_TYPE_Q8_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_MXFP4: return swarm_mmq_case<GGML_TYPE_MXFP4>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_NVFP4: return swarm_mmq_case<GGML_TYPE_NVFP4>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ4_NL: return swarm_mmq_case<GGML_TYPE_IQ4_NL>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ4_XS: return swarm_mmq_case<GGML_TYPE_IQ4_XS>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ2_XXS: return swarm_mmq_case<GGML_TYPE_IQ2_XXS>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ2_XS: return swarm_mmq_case<GGML_TYPE_IQ2_XS>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ2_S: return swarm_mmq_case<GGML_TYPE_IQ2_S>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ3_XXS: return swarm_mmq_case<GGML_TYPE_IQ3_XXS>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ3_S: return swarm_mmq_case<GGML_TYPE_IQ3_S>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_IQ1_S: return swarm_mmq_case<GGML_TYPE_IQ1_S>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q2_0: return swarm_mmq_case<GGML_TYPE_Q2_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_PQ2_0: return swarm_mmq_case<GGML_TYPE_PQ2_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_PTQ1_0: return swarm_mmq_case<GGML_TYPE_PTQ1_0>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q2_K: return swarm_mmq_case<GGML_TYPE_Q2_K>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q3_K: return swarm_mmq_case<GGML_TYPE_Q3_K>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q4_K: return swarm_mmq_case<GGML_TYPE_Q4_K>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q5_K: return swarm_mmq_case<GGML_TYPE_Q5_K>(dev, args, fixup, fixup_floats, needed, go, s);
        case GGML_TYPE_Q6_K: return swarm_mmq_case<GGML_TYPE_Q6_K>(dev, args, fixup, fixup_floats, needed, go, s);
        default: return SWARM_MMQ_UNSUPPORTED;
    }
}

// dst[ncols_y][nrows_x] = vy · xᵀ. With `launch == 0` nothing is enqueued:
// `*need` is set to the floats of fixup buffer the launch will ask for (0 =
// none), so the caller can allocate it on its own pool and stream, and the
// chosen kernel's shared-memory limit is raised if it never was. With
// `launch != 0` the product is enqueued on `stream`.
extern "C" int swarm_mmq_matmul(
        const int type, const void * x, const void * vy, float * dst, float * fixup, const size_t fixup_floats,
        size_t * need, const int64_t ncols_x, const int64_t nrows_x, const int64_t ncols_y, const int launch,
        const int64_t stream) {
    const int qk = swarm_mmq_block_size(type);
    if (qk == 0 || ncols_x % qk != 0 || nrows_x <= 0 || ncols_y <= 0 || need == nullptr) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    swarm_mmq_device dev;
    const swarm_mmq_status got = swarm_mmq_current_device(dev);
    if (got != SWARM_MMQ_OK) {
        return got;
    }
    const swarm_mmq_dense p = { (const char *) x, (const int *) vy, dst, ncols_x, nrows_x, ncols_y, ncols_x / qk };
    size_t needed = 0;
    const bool go = launch != 0;
    if (go) {
        swarm_mmq_clear_stale_error();
    }
    const swarm_mmq_status status =
        swarm_mmq_dispatch(type, dev, swarm_mmq_args(p, ggml_type(type)), fixup, fixup_floats, needed, go,
                           (cudaStream_t) stream);
    *need = needed;
    return status;
}

// What `mm_ids_helper` (ggml-cuda/mmid.cu) gives llama.cpp's MUL_MAT_ID, from
// the picks as the router made them (`ids[r]` is pair r's expert; pair r is
// token r / topk's pick r % topk), grouped by expert: `ids_src1[i]`, the row
// of the input pair i reads (its token, or the pair itself where `topk` is 1);
// `ids_dst[i]`, the row it is written to (the pair), followed by 128 zeros a
// tile may read past the last; `expert_bounds[e]`, expert e's first pair, and
// `expert_bounds[n_experts]` the pairs. As `mm_ids_helper`'s generic form: one
// warp an expert, counting the pairs of every lower expert, then taking its
// own in pair order — no atomics, so each expert's pairs sit in the same
// order every run (a pair's tile, and so the order of its sums, never moves).
static __global__ void swarm_mmq_group_by_expert(
        const uint32_t * __restrict__ ids, const int n_pairs, const int topk, const int n_experts,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds) {
    const int      e    = blockIdx.x;
    const int      lane = threadIdx.x;
    const uint32_t mine = uint32_t(e);
    int lower = 0;
    for (int r = lane; r < n_pairs; r += 32) {
        lower += ids[r] < mine;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        lower += __shfl_xor_sync(0xFFFFFFFF, lower, offset, 32);
    }
    int taken = 0;
    for (int r0 = 0; r0 < n_pairs; r0 += 32) {
        const int      r    = r0 + lane;
        const bool     here = r < n_pairs && ids[r] == mine;
        const unsigned mask = __ballot_sync(0xFFFFFFFF, here);
        if (here) {
            const int at = lower + taken + __popc(mask & ((1u << lane) - 1u));
            ids_src1[at] = r / topk;
            ids_dst[at]  = r;
        }
        taken += __popc(mask);
    }
    if (lane == 0) {
        expert_bounds[e] = lower;
    }
    if (e == 0) {
        for (int i = lane; i < 128; i += 32) {
            ids_dst[n_pairs + i] = 0;
        }
    }
    // The last expert ends the pairs after its own, as `mm_ids_helper` does
    // (`expert_bounds[gridDim.x] = nex_prev + it_compact`), never at `n_pairs`:
    // a pick at or past `n_experts` belongs to no expert. Its slot is set to
    // row 0 — gathered by the quantize, written by no tile — where it would
    // otherwise be read unset inside the last expert's range.
    if (e == n_experts - 1) {
        const int total = lower + taken;
        if (lane == 0) {
            expert_bounds[n_experts] = total;
        }
        for (int i = total + lane; i < n_pairs; i += 32) {
            ids_src1[i] = 0;
            ids_dst[i]  = 0;
        }
    }
}

// The 32-bit entries `swarm_mmq_expert_ids` writes: `ids_src1` (n_pairs),
// `ids_dst` (n_pairs + 128), `expert_bounds` (n_experts + 1), in that order.
extern "C" size_t swarm_mmq_expert_ids_len(const int64_t n_pairs, const int64_t n_experts) {
    return size_t(2 * n_pairs + 128 + n_experts + 1);
}

// `ids` holds `n_pairs` picks, each under `n_experts` (the router's top-k
// over that many experts, distinct within a token). A larger one is in no
// expert's range: nothing reads past the buffers for it, but its pair's row of
// the result is never written, so its sum is not defined. The routers never
// make one (`moe_topk_rows`; the processor's picks are counted per token).
extern "C" int swarm_mmq_expert_ids(
        const uint32_t * ids, const int64_t n_pairs, const int64_t topk, const int64_t n_experts, int32_t * out,
        const int64_t stream) {
    if (n_pairs <= 0 || topk <= 0 || n_experts <= 0 || n_experts > 65535 || n_pairs + 128 >= INT_MAX) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    int32_t * ids_src1      = out;
    int32_t * ids_dst       = out + n_pairs;
    int32_t * expert_bounds = out + 2 * n_pairs + 128;
    swarm_mmq_clear_stale_error();
    swarm_mmq_group_by_expert<<<int(n_experts), 32, 0, (cudaStream_t) stream>>>(
        ids, int(n_pairs), int(topk), int(n_experts), ids_src1, ids_dst, expert_bounds);
    return cudaGetLastError() == cudaSuccess ? SWARM_MMQ_OK : SWARM_MMQ_CUDA_ERROR;
}

// Row `ids[i]` of `y` (rows of `ncols_x` floats, `stride_y` apart) as row i of
// `vy`, for `nrows` rows, in the layout a weight of `type` reads: the gather
// `quantize_mmq_q8_1_cuda` does for MUL_MAT_ID.
extern "C" int swarm_mmq_quantize_rows(
        const float * y, const int32_t * ids, void * vy, const int type, const int64_t ncols_x,
        const int64_t nrows, const int64_t stride_y, const int64_t stream) {
    if (swarm_mmq_block_size(type) == 0 || ncols_x % 4 != 0 || nrows <= 0 || ids == nullptr) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    const int64_t padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    swarm_mmq_clear_stale_error();
    quantize_mmq_q8_1_cuda(y, ids, vy, ggml_type(type), ncols_x, stride_y, 0, 0, padded, nrows, 1, 1,
                           (cudaStream_t) stream);
    return cudaGetLastError() == cudaSuccess ? SWARM_MMQ_OK : SWARM_MMQ_CUDA_ERROR;
}

// A mixture-of-experts projection: each of the `n_pairs` rows of `vy`
// (quantized by `swarm_mmq_quantize_rows` in expert order) through its
// expert's `nrows_x` x `ncols_x` weight (expert e at e × nrows_x rows of `x`),
// written to row `ids_dst[i]` of `dst` (rows of `nrows_x` floats). `launch` and
// `need` as `swarm_mmq_matmul`. Never inside a stream capture: planning may
// raise a kernel's shared-memory limit, a driver call a capture must not see.
extern "C" int swarm_mmq_experts_matmul(
        const int type, const void * x, const void * vy, const int32_t * ids_dst, const int32_t * expert_bounds,
        float * dst, float * fixup, const size_t fixup_floats, size_t * need, const int64_t ncols_x,
        const int64_t nrows_x, const int64_t n_experts, const int64_t n_pairs, const int64_t ncols_max,
        const int launch, const int64_t stream) {
    const int qk = swarm_mmq_block_size(type);
    if (qk == 0 || ncols_x % qk != 0 || nrows_x <= 0 || n_experts <= 0 || n_pairs <= 0 || ncols_max <= 0 ||
        need == nullptr || n_experts > 65535) {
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
    const swarm_mmq_experts p = {
        (const char *) x, (const int *) vy, ids_dst, expert_bounds, dst,
        ncols_x, nrows_x, n_experts, n_pairs, ncols_max, ncols_x / qk };
    size_t needed = 0;
    const bool go = launch != 0;
    if (go) {
        swarm_mmq_clear_stale_error();
    }
    const swarm_mmq_status status =
        swarm_mmq_dispatch(type, dev, swarm_mmq_experts_args(p, ggml_type(type)), fixup, fixup_floats, needed, go,
                           (cudaStream_t) stream);
    *need = needed;
    return status;
}

// Raises, on the current device, the shared-memory limit of the one kernel a
// product of 1-8 activation rows of a weight of `type` picks — tile width 8,
// with and without bounds checks (a weight's rows a multiple of 128 or not) —
// by planning such a product, which launches nothing. A launch raises it the
// first time itself, and that driver call is the one thing a CUDA graph
// capture must not see here: the vendored candle (`mmq_takes_few_rows`) lets
// a CAPTURED product of a few rows (≤ 8) take this kernel only after this has run
// outside a capture for its type and device.
extern "C" int swarm_mmq_prepare_few_rows(const int type) {
    const int qk = swarm_mmq_block_size(type);
    if (qk == 0) {
        return SWARM_MMQ_UNSUPPORTED;
    }
    for (const int64_t nrows_x : { int64_t(128), int64_t(129) }) {
        size_t need = 0;
        const int status = swarm_mmq_matmul(type, nullptr, nullptr, nullptr, nullptr, 0, &need, qk, nrows_x, 8, 0, 0);
        if (status != SWARM_MMQ_OK) {
            (void) cudaGetLastError(); // not sticky: leave nothing for a later check to read
            return status;
        }
    }
    return SWARM_MMQ_OK;
}
