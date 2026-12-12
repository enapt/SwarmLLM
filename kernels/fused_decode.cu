// SwarmLLM fused decode kernels.
//
// WHY THIS FILE EXISTS
// --------------------
// Decode on the GPU is bound by how many times the CPU thread talks to the
// driver, not by memory bandwidth — measured at 1,085 submissions and 17.6 of
// 23.0 ms/token with the card at 52%.
// → `docs/invariants/inference.md` § "A decode token is bound by GPU
//   submission COUNT, not bandwidth".
//
// So every candle op that a layer composes out of two kernels costs a launch,
// an allocation and a free that a single kernel would not. These are the
// fusions that remove such a pair.
//
// HOW IT GETS INTO THE BINARY
// ---------------------------
// `build.rs` compiles this to PTX with `nvcc --ptx` when the `candle-cuda`
// feature is on, and the PTX is `include_str!`d and handed to candle's
// `CudaDevice::get_or_load_custom_func`. That path had no callers upstream and
// is the whole reason no fifth crate had to be vendored: `candle-kernels` is a
// registry crate, so its `.cu` files are not ours to extend.
//
// ⚠ **Built WITHOUT `-use_fast_math`, deliberately.** Each kernel here has a
// composed candle equivalent that it must agree with BIT FOR BIT, so that an
// A/B between them is a test of the submission count and nothing else. Fast
// math would silently make every reply a little different and turn a
// correctness regression into a judgement call.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// silu(gate) * up, the SwiGLU tail of every dense FFN, as ONE kernel.
//
// candle composes it as `usilu_f32` then `bmul_f32` — two launches, two
// allocations and two frees per layer, for an elementwise pass over a few
// KB while decoding.
//
// ⚠ The expression is candle's `silu_fwd` (`x / (1 + expf(-x))`, see
// `candle-kernels/src/unary.cu`) followed by candle's `bmul` (`a * b`), in
// that order and with those exact operations. That is not stylistic: it is
// what makes the fused result bit-identical to the composed one, which
// `cuda_silu_mul_is_bit_identical_to_the_composed_path` asserts. There is no
// fused multiply-add to contract here — an add, a divide, then a multiply —
// so `-fmad=true` (nvcc's default) cannot change the answer either.
//
// The grid-stride loop assigns every element it owns, so the output buffer may
// come from `alloc_fully_overwritten` and skip its zero-fill.
extern "C" __global__ void silu_mul_f32(
    const size_t numel,
    const float *gate,
    const float *up,
    float *out
) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;
         i += blockDim.x * gridDim.x) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// `silu_mul_f32` over two views of rows — each row `width` wide, a row of the
// gate `gate_stride` elements after the last and of `up` `up_stride` after
// its last — into a contiguous `[rows, width]`. A gate and an up projection
// joined into one weight at load are two such views of ONE product
// (`layers::merge_projections_sharing_an_input`); reading them in place saves
// copying each out (llama.cpp's `ggml_swiglu_split` reads two `ggml_view_2d`s
// the same way). The same expression as `silu_mul_f32`, so bit-identical to it.
//
// The grid's `y` is the row (striding past 65,535) and its `x` the column, so
// no index is divided. The first version found each element's row as
// `i / width`; a card has no integer divider, so that 64-bit division was
// dozens of instructions an element and held this memory-bound pass well under
// the card's bandwidth: on a 7B's 512-row chunk 399-467 us against 325-332
// indexed by the grid, a plain copy of the same bytes 326 (2026-11-30,
// `docs/invariants/inference.md` § "Q|K|V and gate|up are ONE weight"). PyTorch's elementwise kernels
// never divide in hardware either (`IntDivider`), and llama.cpp's
// `rms_norm_f32` runs a block a row. Launched by `fast_math::rows_grid`.
extern "C" __global__ void silu_mul_rows_f32(
    const size_t rows,
    const size_t width,
    const float *gate,
    const size_t gate_stride,
    const float *up,
    const size_t up_stride,
    float *out
) {
    for (size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float *gate_row = gate + r * gate_stride;
        const float *up_row = up + r * up_stride;
        float *out_row = out + r * width;
        for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < width;
             c += (size_t)blockDim.x * gridDim.x) {
            const float g = gate_row[c];
            out_row[c] = (g / (1.0f + expf(-g))) * up_row[c];
        }
    }
}

// The first `silu_mul_rows_f32`, an element's row found as `i / width`: kept
// only for its A/B (`SWARMLLM_SILU_ROWS=divided`, `fast_math::silu_rows_divided`).
extern "C" __global__ void silu_mul_rows_divided_f32(
    const size_t rows,
    const size_t width,
    const float *gate,
    const size_t gate_stride,
    const float *up,
    const size_t up_stride,
    float *out
) {
    const size_t numel = rows * width;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t r = i / width;
        const size_t c = i - r * width;
        const float g = gate[r * gate_stride + c];
        out[i] = (g / (1.0f + expf(-g))) * up[r * up_stride + c];
    }
}

// gpt-oss's clamped SwiGLU (`ggml_swiglu_oai`, FUTURE_WORK #390 step 7) as ONE
// kernel: llama.cpp's CUDA `ggml_cuda_op_swiglu_oai_single` (ggml-cuda/unary.cuh,
// master 4b1a27f) expression for expression — the gate clamped from above
// (`fminf`), `up` both ways, a sigmoid sharpened by `alpha`, `up` lifted by one.
// candle composes it from scalar `minimum` / `clamp`, each of which copies its
// scalar from the host: inside a captured decode step that copy is replayed from
// the host address, so `htod_copies_so_far` discarded every gpt-oss capture.
// Grid-stride and assigning every element, as `silu_mul_f32` is.
extern "C" __global__ void swiglu_oai_mul_f32(
    const size_t numel,
    const float alpha,
    const float limit,
    const float *gate,
    const float *up,
    float *out
) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel;
         i += blockDim.x * gridDim.x) {
        const float x = fminf(gate[i], limit);
        const float g = fmaxf(fminf(up[i], limit), -limit);
        const float out_glu = x / (1.0f + expf(-x * alpha));
        out[i] = out_glu * (1.0f + g);
    }
}

// (a + b) and rms_norm(a + b) * alpha, as ONE kernel with TWO outputs.
//
// Every dense layer hands its residual stream through this pattern twice —
// `attn + residual` then the FFN norm, and `ffn + residual` then the NEXT
// layer's attention norm (or the final norm) — and candle composes each as
// `badd_f32` then `rmsnorm_f32`: two launches, and an allocation and a free for
// the sum. Both results are needed: the sum IS the next residual, and the
// normed value feeds the projections. candle's `CustomOp` returns one storage,
// so the caller allocates ONE 2N buffer and passes its two halves here;
// `inference::residual_norm` splits it back into two zero-copy views.
//
// ⚠ **This is candle's `rmsnorm` from `candle-kernels/src/reduce.cu`, statement
// for statement** — the same per-thread strided accumulation, the same warp
// reduction (`__shfl_xor_sync` over masks 16..1), the same shared-memory second
// stage when `block_size > 32`, the same `rsqrtf(mean + eps)` and the same
// `(scale * x) * alpha` order. The caller picks `block_size` by candle's rule
// (32 below 1024 columns, else 1024) and launches one block per row, as candle
// does. The only difference is where `x` comes from: candle loads what
// `badd_f32` stored (`x + y`, one IEEE add), and this computes the same add in
// a register. FMA contraction cannot fuse an add INTO the multiply that follows
// it, so `xi` is the same rounded value and `tmp += xi * xi` contracts exactly
// as candle's does. That is what makes the result BIT-identical, which
// `cuda_add_rms_norm_is_bit_identical_to_the_composed_path` asserts.
//
// Both loops assign every element of their row, so the 2N output may come from
// `alloc_fully_overwritten`.
static __device__ __forceinline__ float fd_warp_reduce_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

extern "C" __global__ void add_rmsnorm_f32(
    const float *a,
    const float *b,
    const float *alpha,
    float *normed,
    float *sum,
    const int ncols,
    const int block_size,
    const float eps
) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[row*ncols + col] + b[row*ncols + col];
        sum[row*ncols + col] = xi;
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = fd_warp_reduce_sum(tmp);
    if (block_size > 32) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = fd_warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        float al = alpha[col];
        normed[row*ncols + col] = scale * sum[row*ncols + col] * al;
    }
}

// `add_rmsnorm_f32` that ALSO writes its normed rows as the Q8_1 blocks the
// next quantized product reads — the `quantize_q8_1` launch that followed it,
// gone (FUTURE_WORK #366 (5): 2 of a dense layer's ~16 decode launches).
//
// ⚠ **Bit-identical to the pair it replaces.** The first loop, the reduction
// and every `normed` value are `add_rmsnorm_f32`'s, expression for expression;
// each 32-column block is then quantized as candle's `quantize_q8_1`
// (`candle-kernels/src/quantized.cu`) does it: the block's 32 values are one
// warp's lanes (`block_size` is 32 or 1024, so a pass's column `col` sits at
// lane `col % 32` of a whole warp), `amax` and `sum` by the same xor-shuffle
// reductions, `d = amax / 127`, `q = roundf(x / d)`, `ds = (half(d), half(sum))`.
// Columns past `ncols` up to `ncols_padded` (a multiple of 512, candle's
// `MATRIX_ROW_PADDING`) are zeros, as there. Pinned on the card by
// `cuda_the_norms_q8_rows_are_quantize_q8_1s`.
//
// LAYOUT: `q8` holds `rows * ncols_padded / 32` blocks of 36 bytes
// (`block_q8_1`: half2 ds, then 32 int8), row r's from block r * ncols_padded / 32
// — every byte assigned, so it may come from `alloc_fully_overwritten`.
struct fd_block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

static __device__ __forceinline__ float fd_warp_reduce_max(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, mask, 32));
    }
    return x;
}

// Lane `i_padded % 32` of the warp quantizing the Q8_1 block `i_padded / 32`
// holds `xi`: the block written as candle's `quantize_q8_1` writes it
// (`candle-kernels/src/quantized.cu`) — amax and sum by the same xor-shuffle
// reductions, d = amax / 127, q = roundf(x / d), ds = (half(d), half(sum)).
// Every lane of the warp must call it, for the same block.
static __device__ __forceinline__ void fd_quantize_q8_1_lane(
    const float xi, fd_block_q8_1 *q8, const size_t i_padded
) {
    float amax = fabsf(xi);
    float bsum = xi;
    amax = fd_warp_reduce_max(amax);
    bsum = fd_warp_reduce_sum(bsum);
    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    fd_block_q8_1 *y = q8 + i_padded / 32;
    y->qs[i_padded % 32] = q;
    if (i_padded % 32 == 0) {
        reinterpret_cast<half&>(y->ds.x) = d;
        reinterpret_cast<half&>(y->ds.y) = bsum;
    }
}

extern "C" __global__ void add_rmsnorm_q8_f32(
    const float *a,
    const float *b,
    const float *alpha,
    float *normed,
    float *sum,
    fd_block_q8_1 *q8,
    const int ncols,
    const int ncols_padded,
    const int block_size,
    const float eps
) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = a[row*ncols + col] + b[row*ncols + col];
        sum[row*ncols + col] = xi;
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = fd_warp_reduce_sum(tmp);
    if (block_size > 32) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = fd_warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    // `ncols_padded` and `block_size` are multiples of 32, so this bound is
    // the same for every lane of a warp: the shuffles below see all 32.
    for (int col = tid; col < ncols_padded; col += block_size) {
        float xi = 0.0f;
        if (col < ncols) {
            float al = alpha[col];
            xi = scale * sum[row*ncols + col] * al;
            normed[row*ncols + col] = xi;
        }
        fd_quantize_q8_1_lane(xi, q8, (size_t)row*ncols_padded + col);
    }
}

// candle's `rmsnorm_f32` (`candle-kernels/src/reduce.cu`) over a residual that
// is already one tensor — a layer's input after a graph group boundary, or the
// first layer's — writing its rows as Q8_1 too, as `add_rmsnorm_q8_f32` does for
// a pending sum. Bit-identical to that kernel at `residual_norm::norm_block`'s
// geometry (the one `RmsNorm::forward` launches it with) and to `quantize_q8_1`;
// pinned by `cuda_the_norms_q8_rows_are_quantize_q8_1s`.
extern "C" __global__ void rmsnorm_q8_f32(
    const float *x,
    const float *alpha,
    float *normed,
    fd_block_q8_1 *q8,
    const int ncols,
    const int ncols_padded,
    const int block_size,
    const float eps
) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row*ncols + col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = fd_warp_reduce_sum(tmp);
    if (block_size > 32) {
        __shared__ float s_sum[32];
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = fd_warp_reduce_sum(tmp);
    }

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols_padded; col += block_size) {
        float xi = 0.0f;
        if (col < ncols) {
            float a = alpha[col];
            xi = scale * x[row*ncols + col] * a;
            normed[row*ncols + col] = xi;
        }
        fd_quantize_q8_1_lane(xi, q8, (size_t)row*ncols_padded + col);
    }
}

// `silu_mul_rows_f32` that ALSO writes its rows as the Q8_1 blocks the down
// projection reads — the `quantize_q8_1` launch that followed it, gone
// (FUTURE_WORK #366 (5), beside `add_rmsnorm_q8_f32`). Each value is
// `silu_mul_rows_f32`'s expression; each 32-column block one warp's lanes
// (`blockDim.x` 256, `width_padded` a multiple of 512). Columns past `width` to
// `width_padded` are zeros. Pinned by `cuda_silu_mul_writes_quantize_q8_1s_rows`.
//
// LAYOUT: as `silu_mul_rows_f32`; `q8` holds `rows * width_padded / 32` blocks,
// row r's from block r * width_padded / 32, every byte assigned. Launched by
// `fast_math::rows_grid(rows, width_padded)`.
extern "C" __global__ void silu_mul_rows_q8_f32(
    const size_t rows,
    const size_t width,
    const size_t width_padded,
    const float *gate,
    const size_t gate_stride,
    const float *up,
    const size_t up_stride,
    float *out,
    fd_block_q8_1 *q8
) {
    for (size_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float *gate_row = gate + r * gate_stride;
        const float *up_row = up + r * up_stride;
        float *out_row = out + r * width;
        for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < width_padded;
             c += (size_t)blockDim.x * gridDim.x) {
            float xi = 0.0f;
            if (c < width) {
                const float g = gate_row[c];
                xi = (g / (1.0f + expf(-g))) * up_row[c];
                out_row[c] = xi;
            }
            fd_quantize_q8_1_lane(xi, q8, r * width_padded + c);
        }
    }
}

// The residual's pending sum `a + b` written straight into `out` — memory made
// outside a graph capture, where a group's last layer parks the hidden state
// for the next group (`cuda_graph::DecodeGraph::boundaries`). It was
// `badd_f32` into a new buffer, then `copy2d_f32` into the parked one: two
// launches and an allocation at every group boundary (13 a decode step on a
// 28-layer model at two layers a group). `out[i] = a[i] + b[i]` is candle's
// `badd` expression, so the parked state is bit-identical
// (`cuda_a_pending_sum_written_into_place_is_the_sum_copied`).
extern "C" __global__ void add_into_f32(
    const size_t numel,
    const float *a,
    const float *b,
    float *out
) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel;
         i += (size_t)blockDim.x * gridDim.x) {
        out[i] = a[i] + b[i];
    }
}

// Partial RoPE — rotate the leading `rope_dim` of every head, copy the rest —
// as ONE kernel.
//
// A model whose rotary width is narrower than its heads (Phi-4-mini: 96 of 128;
// GLM-4: 64 of 128; Qwen 3.5's attention layers: 64 of 256) was composed as
// `ucopy` (the rotated part made contiguous), `rope`, `ucopy` (the pass-through
// part) and a `cat` of two `copy2d`s — five launches for Q and five for K where
// a full-width model makes one each. llama.cpp's `rope_neox` / `rope_norm`
// (`ggml/src/ggml-cuda/rope.cu`, master 4b1a27f) copy every channel at or past
// `n_dims` inside the rope kernel itself; this is the same shape.
//
// ⚠ **Bit-identical to the composition.** The rotated pair is candle's `rope`
// (contiguous halves: element j pairs with j + rope_dim/2) or `ropei`
// (interleaved: 2j pairs with 2j+1) from `candle-kernels/src/reduce.cu`,
// expression for expression, with the same cos/sin index (position × half + j);
// the pass-through is a plain copy, as `ucopy` and `copy2d` are.
// `cuda_partial_rope_is_bit_identical_to_the_composed_path` pins it.
//
// LAYOUT: `src` and `dst` are `rows` contiguous heads of `head_dim` (a
// `[b, heads, seq, head_dim]` tensor, so row r is at position r % seq); `cos`
// and `sin` are `[seq, rope_dim / 2]`. Every element of `dst` is assigned, so it
// may come from `alloc_fully_overwritten`.
extern "C" __global__ void rope_partial_f32(
    const float *src,
    const float *cos,
    const float *sin,
    float *dst,
    const unsigned int rows,
    const unsigned int seq,
    const unsigned int head_dim,
    const unsigned int rope_dim,
    const int interleaved
) {
    const unsigned int half = rope_dim / 2;
    const unsigned int per_row = half + (head_dim - rope_dim);
    const size_t total = (size_t)rows * per_row;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t r = idx / per_row;
        const unsigned int j = (unsigned int)(idx - r * per_row);
        const size_t head = r * head_dim;
        if (j < half) {
            const size_t i_cs = (r % seq) * half + j;
            const float c = cos[i_cs];
            const float s = sin[i_cs];
            const size_t i1 = interleaved ? head + 2 * j : head + j;
            const size_t i2 = interleaved ? i1 + 1 : i1 + half;
            dst[i1] = src[i1] * c - src[i2] * s;
            dst[i2] = src[i1] * s + src[i2] * c;
        } else {
            const size_t k = head + rope_dim + (j - half);
            dst[k] = src[k];
        }
    }
}

// A projection's output to the heads-first layout attention reads, with its
// bias added and RoPE applied on the way — ONE kernel for what candle composes
// as `badd` (the bias), `ucopy` (the `transpose(1, 2).contiguous()` to
// `[b, heads, seq, head_dim]`) and `rope` / `ropei` (or `rope_partial_f32`):
// three launches for Q, three for K, two for V, each a pass over the tensor
// and an allocation. TensorRT-LLM's `addFusedQKVBiasTranspose` is the same
// shape (bias, rotary, transpose in one pass); llama.cpp fuses its rope with
// the cache's `set_rows` for the same reason.
//
// ⚠ **Bit-identical to the composition.** The bias is candle's `badd`
// (`x + b`); the rotated pair is candle's `rope` (contiguous halves: element j
// pairs with j + rope_dim/2) or `ropei` (interleaved: 2j with 2j+1) from
// `candle-kernels/src/reduce.cu`, expression for expression, over the biased
// values, with the same cos/sin index (position × half + j); every other
// channel is copied (biased). `cuda_heads_first_is_bit_identical_to_the_composed_path` pins it.
//
// LAYOUT: `src` is `[b, seq, heads, head_dim]` with each position's row
// `row_stride` elements after the last — `heads * head_dim` for a projection's
// own `[b, seq, heads * head_dim]`, wider for a view of one product of Q, K
// and V joined at load (`layers::merge_projections_sharing_an_input`), read in
// place as llama.cpp reads its `ggml_view_3d` of a fused QKV; `bias` is
// `[heads * head_dim]` or null;
// `cos` and `sin` are `[seq, rope_dim / 2]` (unread when `rope_dim` is 0);
// `dst` is `[b, heads, seq, head_dim]`. Every element of `dst` is assigned, so
// it may come from `alloc_fully_overwritten`.
//
// `norm_w` (`[head_dim]`, or null) normalises each head by RMS BEFORE the
// rotation, as Qwen 3's and Gemma 3's `attn_q_norm` / `attn_k_norm` do — over
// the biased values, candle's `rmsnorm` (`reduce.cu`) expression for
// expression at ITS geometry for a row under 512 columns: one warp, lane l
// summing the squares of columns l, l + 32, … in order, the butterfly
// (`fd_warp_reduce_sum`), `rsqrtf(sum / ncols + eps)`, `(scale * x) * w`. So a
// call with `norm_w` MUST be launched with blockDim.x == 32, which the
// launcher (`heads_first.rs`) does; it is four launches a layer folded into
// two on every Qwen 3 / Gemma 3 decode (norm and rope for Q, the same for K).
// Prior art: TensorRT-LLM's `fusedQKNormRopeKernel.cu`, vLLM's
// `fused_qknorm_rope_kernel.cu` (from it; Qwen3-30B-A3B) and SGLang's — a warp
// a head, Q and K in one launch — and llama.cpp's rms_norm + mul + rope fusion
// (PR #26767, a block a row). Not their sum: each gives a lane CONTIGUOUS
// elements and scales as `x * (rcp * w)`, both a different rounding from
// candle's strided lanes and `(scale * x) * w`; we keep candle's, so the A/B
// (`SWARMLLM_HEADS_FIRST_NORM=compose`) moves nothing but launches.
// The value a `heads_first_*` kernel stores: f32 for attention, or the half the
// cache keeps (`__float2half`, round to nearest even — `kv_write_pair_f16`'s).
__device__ __forceinline__ void hf_store(float *p, const float x) { *p = x; }
__device__ __forceinline__ void hf_store(__half *p, const float x) { *p = __float2half(x); }

// One row of `heads_first_f32` — one head of one position, `in` its `head_dim`
// values — into `out`: the bias added, the head normalised by `norm_w` (the
// caller launched blockDim.x == 32 then), the leading `rope_dim` channels
// rotated at position `t`, the rest copied. ONE body for the f32 kernel and the
// one writing K straight into the half cache (`heads_first_kv_f16`), so the two
// cannot compute a value apart: a second copy of these expressions could be
// contracted into FMAs differently by nvcc.
template <typename T>
__device__ __forceinline__ void heads_first_row(
    const float *in,
    const float *bias_h,
    const float *cos,
    const float *sin,
    const unsigned int t,
    const unsigned int head_dim,
    const unsigned int rope_dim,
    const int interleaved,
    const float *norm_w,
    const float norm_eps,
    T *out
) {
    const unsigned int half = rope_dim / 2;
    const unsigned int per_row = half + (head_dim - rope_dim);
    // candle's `rmsnorm` at 32 threads: `ncols` an int, as there.
    float scale = 0.0f;
    if (norm_w != nullptr) {
        float tmp = 0.0f;
        for (unsigned int col = threadIdx.x; col < head_dim; col += 32) {
            const float xi = bias_h == nullptr ? in[col] : in[col] + bias_h[col];
            tmp += xi * xi;
        }
        tmp = fd_warp_reduce_sum(tmp);
        const int ncols = (int)head_dim;
        const float mean = tmp / ncols;
        scale = rsqrtf(mean + norm_eps);
    }
    for (unsigned int j = threadIdx.x; j < per_row; j += blockDim.x) {
        if (j < half) {
            const size_t i_cs = (size_t)t * half + j;
            const float c = cos[i_cs];
            const float s = sin[i_cs];
            const unsigned int i1 = interleaved ? 2 * j : j;
            const unsigned int i2 = interleaved ? i1 + 1 : i1 + half;
            float x1 = bias_h == nullptr ? in[i1] : in[i1] + bias_h[i1];
            float x2 = bias_h == nullptr ? in[i2] : in[i2] + bias_h[i2];
            if (norm_w != nullptr) {
                x1 = scale * x1 * norm_w[i1];
                x2 = scale * x2 * norm_w[i2];
            }
            hf_store(&out[i1], x1 * c - x2 * s);
            hf_store(&out[i2], x1 * s + x2 * c);
        } else {
            const unsigned int k = rope_dim + (j - half);
            float x = bias_h == nullptr ? in[k] : in[k] + bias_h[k];
            if (norm_w != nullptr) {
                x = scale * x * norm_w[k];
            }
            hf_store(&out[k], x);
        }
    }
}

extern "C" __global__ void heads_first_f32(
    const float *src,
    const float *bias,
    const float *cos,
    const float *sin,
    float *dst,
    const unsigned int b,
    const unsigned int seq,
    const unsigned int heads,
    const unsigned int head_dim,
    const unsigned int rope_dim,
    const int interleaved,
    const size_t row_stride,
    const float *norm_w,
    const float norm_eps
) {
    // A block per row of `dst` (head across the grid's x, position down its y, batch along its z,
    // each striding past the grid), its threads across the row: nothing is divided.
    for (unsigned int bi = blockIdx.z; bi < b; bi += gridDim.z) {
        for (unsigned int t = blockIdx.y; t < seq; t += gridDim.y) {
            for (unsigned int h = blockIdx.x; h < heads; h += gridDim.x) {
                const float *in = src + ((size_t)bi * seq + t) * row_stride + (size_t)h * head_dim;
                const float *bias_h = bias == nullptr ? nullptr : bias + (size_t)h * head_dim;
                float *out = dst + (((size_t)bi * heads + h) * seq + t) * head_dim;
                heads_first_row(in, bias_h, cos, sin, t, head_dim, rope_dim, interleaved, norm_w, norm_eps, out);
            }
        }
    }
}

// A layer's K and V written straight into its HALF cache in one launch (#366
// (5)): K as `heads_first_f32` makes it (`heads_first_row`, the same body), V
// with its bias added (or copied), each element `__float2half` where
// `kv_write_pair_f16` would have landed it. Where it applies it replaces K's
// `heads_first_f32`, V's when V has a bias, and the pair write — and is
// bit-identical to them (`cuda_keys_and_values_go_into_the_cache_as_the_composition_puts_them`).
//
// LAYOUT: `k_src` / `v_src` are `[b, seq, heads, k_dim | v_dim]`, each
// position's row `k_row_stride` / `v_row_stride` elements after the last (a
// projection's own, or its share of one joined product read in place); the
// biases `[heads * dim]` or null; `cos` / `sin` `[seq, rope_dim / 2]` (unread
// when `rope_dim` is 0); `norm_w` K's head norm `[k_dim]` or null; the caches
// `[b, heads, cap, dim]` contiguous, `k_cap` / `v_cap` positions, this
// forward's first at `k_at` / `v_at`. Blocks stride over `q_heads + 2 * heads`
// rows — Q's first, then K's, then V's, so a warp never splits across them; with
// `norm_w` or `q_norm_w` the launcher gives a block one warp (`heads_first_row`).
//
// Q in the same launch (#366 (5), 2026-12-12): with `q_src` non-null its
// `q_heads` rows are made as `heads_first_f32` makes them — `q_bias`,
// `q_norm_w` / `q_norm_eps`, the SAME rotation (Q and K turn at one position) —
// into `q_dst`, f32 `[b, q_heads, seq, k_dim]` contiguous, every element
// assigned; `q_row_stride` as K's. With `q_src` null `q_heads` is 0 and the
// launch is K and V alone. One launch a layer fewer on every decoded token where
// it applies (`heads_first::write_into_the_cache`). Prior art: llama.cpp 4b1a27f
// fuses only K's rope with its cache write (`ggml_cuda_should_fuse_rope_set_rows`,
// `ggml-cuda.cu:2664`, `rope.cu`'s `set_rows_stride`) and ropes Q in a launch of
// its own; TensorRT-LLM's `applyBiasRopeUpdateKVCache` makes Q beside the cache write.
extern "C" __global__ void heads_first_kv_f16(
    const float *k_src,
    const float *k_bias,
    const float *cos,
    const float *sin,
    const float *norm_w,
    const float norm_eps,
    const float *v_src,
    const float *v_bias,
    __half *k_cache,
    __half *v_cache,
    const unsigned int b,
    const unsigned int seq,
    const unsigned int heads,
    const unsigned int k_dim,
    const unsigned int v_dim,
    const unsigned int rope_dim,
    const int interleaved,
    const size_t k_row_stride,
    const size_t v_row_stride,
    const size_t k_cap,
    const size_t k_at,
    const size_t v_cap,
    const size_t v_at,
    const float *q_src,
    const float *q_bias,
    const float *q_norm_w,
    const float q_norm_eps,
    float *q_dst,
    const unsigned int q_heads,
    const size_t q_row_stride
) {
    for (unsigned int bi = blockIdx.z; bi < b; bi += gridDim.z) {
        for (unsigned int t = blockIdx.y; t < seq; t += gridDim.y) {
            for (unsigned int row = blockIdx.x; row < q_heads + 2 * heads; row += gridDim.x) {
                if (row < q_heads) {
                    const float *in = q_src + ((size_t)bi * seq + t) * q_row_stride + (size_t)row * k_dim;
                    const float *bias_h = q_bias == nullptr ? nullptr : q_bias + (size_t)row * k_dim;
                    float *out = q_dst + (((size_t)bi * q_heads + row) * seq + t) * k_dim;
                    heads_first_row(in, bias_h, cos, sin, t, k_dim, rope_dim, interleaved, q_norm_w, q_norm_eps, out);
                    continue;
                }
                const unsigned int r = row - q_heads;
                if (r < heads) {
                    const float *in = k_src + ((size_t)bi * seq + t) * k_row_stride + (size_t)r * k_dim;
                    const float *bias_h = k_bias == nullptr ? nullptr : k_bias + (size_t)r * k_dim;
                    __half *out = k_cache + (((size_t)bi * heads + r) * k_cap + k_at + t) * k_dim;
                    heads_first_row(in, bias_h, cos, sin, t, k_dim, rope_dim, interleaved, norm_w, norm_eps, out);
                } else {
                    const unsigned int h = r - heads;
                    const float *in = v_src + ((size_t)bi * seq + t) * v_row_stride + (size_t)h * v_dim;
                    const float *bias_h = v_bias == nullptr ? nullptr : v_bias + (size_t)h * v_dim;
                    __half *out = v_cache + (((size_t)bi * heads + h) * v_cap + v_at + t) * v_dim;
                    for (unsigned int j = threadIdx.x; j < v_dim; j += blockDim.x) {
                        out[j] = __float2half(bias_h == nullptr ? in[j] : in[j] + bias_h[j]);
                    }
                }
            }
        }
    }
}

// The first `heads_first_f32`, which found each element's row by dividing its index three times
// (64-bit; a card has no integer divider) — kept only for its A/B (`SWARMLLM_HEADS_FIRST=divided`).
// The same expressions over the same elements, so the two are bit-identical.
extern "C" __global__ void heads_first_divided_f32(
    const float *src,
    const float *bias,
    const float *cos,
    const float *sin,
    float *dst,
    const unsigned int b,
    const unsigned int seq,
    const unsigned int heads,
    const unsigned int head_dim,
    const unsigned int rope_dim,
    const int interleaved,
    const size_t row_stride
) {
    const unsigned int half = rope_dim / 2;
    const unsigned int per_row = half + (head_dim - rope_dim);
    const size_t total = (size_t)b * heads * seq * per_row;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        // `r` is a row of `dst`: (batch, head, position).
        const size_t r = idx / per_row;
        const unsigned int j = (unsigned int)(idx - r * per_row);
        const unsigned int t = (unsigned int)(r % seq);
        const size_t bh = r / seq;
        const unsigned int h = (unsigned int)(bh % heads);
        const size_t bi = bh / heads;
        const float *in = src + (bi * seq + t) * row_stride + (size_t)h * head_dim;
        const float *bias_h = bias == nullptr ? nullptr : bias + (size_t)h * head_dim;
        float *out = dst + r * head_dim;
        if (j < half) {
            const size_t i_cs = (size_t)t * half + j;
            const float c = cos[i_cs];
            const float s = sin[i_cs];
            const unsigned int i1 = interleaved ? 2 * j : j;
            const unsigned int i2 = interleaved ? i1 + 1 : i1 + half;
            const float x1 = bias_h == nullptr ? in[i1] : in[i1] + bias_h[i1];
            const float x2 = bias_h == nullptr ? in[i2] : in[i2] + bias_h[i2];
            out[i1] = x1 * c - x2 * s;
            out[i2] = x1 * s + x2 * c;
        } else {
            const unsigned int k = rope_dim + (j - half);
            out[k] = bias_h == nullptr ? in[k] : in[k] + bias_h[k];
        }
    }
}

// Heads-first `[b, heads, seq, head_dim]` f32 (contiguous) as flash attention's
// `[b, seq, heads, head_dim]` half, in ONE pass.
//
// candle composes it as `transpose(1, 2).contiguous()` (`ucopy_f32`, an index divided four times
// an element to find it in four dimensions) and `to_dtype(F16)` (`cast_f32_f16`): two launches,
// the f32 written once and read back. This reads each head's row where it lies and writes it
// where flash wants it.
//
// ⚠ **Bit-identical to the composition**: the conversion is `__float2half`, round to nearest even,
// which is what candle's cast does (`out[i] = inp[i]` into a `__half`).
// `cuda_bshd_half_is_bit_identical_to_the_composed_path` pins it. Every element of `dst` is
// assigned, so it may come from `alloc_fully_overwritten`.
extern "C" __global__ void bhsd_to_bshd_f16(
    const float *src,
    __half *dst,
    const unsigned int b,
    const unsigned int heads,
    const unsigned int seq,
    const unsigned int head_dim
) {
    for (unsigned int bi = blockIdx.z; bi < b; bi += gridDim.z) {
        for (unsigned int t = blockIdx.y; t < seq; t += gridDim.y) {
            for (unsigned int h = blockIdx.x; h < heads; h += gridDim.x) {
                const float *in = src + (((size_t)bi * heads + h) * seq + t) * head_dim;
                __half *out = dst + (((size_t)bi * seq + t) * heads + h) * head_dim;
                for (unsigned int c = threadIdx.x; c < head_dim; c += blockDim.x) {
                    out[c] = __float2half(in[c]);
                }
            }
        }
    }
}
