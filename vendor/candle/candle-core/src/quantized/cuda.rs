use super::{GgmlDType, QStorage};
use crate::quantized::k_quants::GgmlType;
use crate::{
    backend::{BackendDevice, BackendStorage},
    cuda_backend::WrapErr,
};
use crate::{builder_arg as barg, CudaDevice, CudaStorage, Result};
use half::f16;

use cudarc::driver::{CudaSlice, CudaView, PushKernelArg};

#[derive(Clone, Debug)]
struct PaddedCudaSlice {
    inner: CudaSlice<u8>,
    len: usize,
}

impl PaddedCudaSlice {
    /// Whether the weight's first byte sits on an `align`-byte boundary (the
    /// row kernel copies 16 bytes at a time). Every constructor makes its own
    /// allocation, so this holds today; a weight that ever did not would keep
    /// the kernels before it rather than fail its product. A pointer read off
    /// the slice — no driver call, so a capture may ask.
    fn starts_aligned_to(&self, align: u64) -> bool {
        use cudarc::driver::DevicePtr;
        let stream = self.inner.stream();
        let (ptr, _guard) = self.inner.device_ptr(stream);
        ptr % align == 0
    }
}

#[derive(Clone, Debug)]
pub struct QCudaStorage {
    data: PaddedCudaSlice,
    dtype: GgmlDType,
    device: CudaDevice,
    /// This weight's products accumulate in f32 on the f16 cuBLAS path, where
    /// every other weight's accumulate in f16 — llama.cpp's `GGML_PREC_F32`
    /// mark, set by [`Self::accumulate_in_f32`] (SwarmLLM FUTURE_WORK #147).
    accumulate_f32: bool,
}

static FORCE_DMMV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_force_dmmv(f: bool) {
    FORCE_DMMV.store(f, std::sync::atomic::Ordering::Relaxed)
}

pub const WARP_SIZE: usize = 32;
pub const MMQ_X_Q4_0_AMPERE: usize = 4;
pub const MMQ_Y_Q4_0_AMPERE: usize = 32;
pub const NWARPS_Q4_0_AMPERE: usize = 4;
pub const GGML_CUDA_MMV_X: usize = 32;
pub const GGML_CUDA_MMV_Y: usize = 1;
pub const CUDA_QUANTIZE_BLOCK_SIZE: usize = 256;
pub const CUDA_DEQUANTIZE_BLOCK_SIZE: usize = 256;
pub const MATRIX_ROW_PADDING: usize = 512;

fn ceil_div(p: usize, q: usize) -> usize {
    p.div_ceil(q)
}

fn pad(p: usize, q: usize) -> usize {
    ceil_div(p, q) * q
}

fn quantize_q8_1(
    src: &CudaView<f32>,
    dst: &mut CudaSlice<u8>,
    k: usize,
    ky: usize,
    dev: &CudaDevice,
) -> Result<()> {
    let kx_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks = ceil_div(kx_padded, CUDA_QUANTIZE_BLOCK_SIZE);

    let total_rows = ky;
    // Get Q8_1 metadata.
    let q8_1_block_size = GgmlDType::Q8_1.block_size();
    let q8_1_type_size = GgmlDType::Q8_1.type_size();

    // Calculate the size of the output buffer in bytes.
    let num_blocks_per_row = kx_padded / q8_1_block_size;
    let dst_row_size_bytes = num_blocks_per_row * q8_1_type_size;

    const CHUNK_SIZE: usize = 65535; // gridDim.y limit
    let func = dev.get_or_load_func("quantize_q8_1", &candle_kernels::QUANTIZED)?;

    let mut rows_processed = 0;
    while rows_processed < total_rows {
        // --- calculate the number of rows for this chunk ---
        let remaining_rows = total_rows - rows_processed;
        // This is our gridDim.y, now <= 65535
        let rows_in_chunk = std::cmp::min(CHUNK_SIZE, remaining_rows);

        // --- slice the source (f32) tensor by elements ---
        let src_start_elem = rows_processed * k;
        let src_num_elems = rows_in_chunk * k;
        let src_chunk = src.slice(src_start_elem..(src_start_elem + src_num_elems));

        // --- slice the destination (u8) tensor by bytes ---
        let dst_start_byte = rows_processed * dst_row_size_bytes;
        let dst_num_bytes = rows_in_chunk * dst_row_size_bytes;
        let dst_chunk = dst.slice(dst_start_byte..(dst_start_byte + dst_num_bytes));

        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (num_blocks as u32, rows_in_chunk as u32, 1),
            block_dim: (CUDA_QUANTIZE_BLOCK_SIZE as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut builder = func.builder();
        builder.arg(&src_chunk);
        builder.arg(&dst_chunk);
        barg!(builder, k as i32, kx_padded as i32);
        unsafe { builder.launch(cfg) }.w()?;

        rows_processed += rows_in_chunk;
    }

    Ok(())
}

fn dequantize_f32(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    elem_count: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let nb = elem_count.div_ceil(256);
    let (kernel_name, is_k, block_dim, num_blocks) = match dtype {
        GgmlDType::Q4_0 => ("dequantize_block_q4_0_f32", false, 32, nb),
        GgmlDType::Q4_1 => ("dequantize_block_q4_1_f32", false, 32, nb),
        GgmlDType::Q5_0 => (
            "dequantize_block_q5_0_f32",
            false,
            CUDA_DEQUANTIZE_BLOCK_SIZE,
            ceil_div(elem_count, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE),
        ),
        GgmlDType::Q5_1 => (
            "dequantize_block_q5_1_f32",
            false,
            CUDA_DEQUANTIZE_BLOCK_SIZE,
            ceil_div(elem_count, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE),
        ),
        GgmlDType::Q8_0 => ("dequantize_block_q8_0_f32", false, 32, nb),
        // SwarmLLM patch: gpt-oss's experts (FUTURE_WORK #390 step 7).
        GgmlDType::Mxfp4 => ("dequantize_block_mxfp4_f32", false, 32, nb),
        GgmlDType::Nvfp4 => ("dequantize_block_nvfp4_f32", false, 32, nb),
        // SwarmLLM patch: FUTURE_WORK #404.
        GgmlDType::Iq4Nl => ("dequantize_block_iq4_nl_f32", false, 32, nb),
        GgmlDType::Iq4Xs => ("dequantize_block_iq4_xs_f32", true, 32, nb),
        GgmlDType::Iq2Xxs => ("dequantize_block_iq2_xxs_f32", true, 32, nb),
        GgmlDType::Iq2Xs => ("dequantize_block_iq2_xs_f32", true, 32, nb),
        GgmlDType::Iq2S => ("dequantize_block_iq2_s_f32", true, 32, nb),
        GgmlDType::Iq3Xxs => ("dequantize_block_iq3_xxs_f32", true, 32, nb),
        GgmlDType::Iq3S => ("dequantize_block_iq3_s_f32", true, 32, nb),
        GgmlDType::Iq1S => ("dequantize_block_iq1_s_f32", true, 32, nb),
        GgmlDType::Iq1M => ("dequantize_block_iq1_m_f32", true, 32, nb),
        GgmlDType::Q2_0 => ("dequantize_block_q2_0_f32", false, 32, nb),
        GgmlDType::Pq2_0 => ("dequantize_block_pq2_0_f32", false, 32, nb),
        GgmlDType::Ptq1_0 => ("dequantize_block_ptq1_0_f32", false, 32, nb),
        GgmlDType::Q2K => ("dequantize_block_q2_K_f32", true, 64, nb),
        GgmlDType::Q3K => ("dequantize_block_q3_K_f32", true, 64, nb),
        GgmlDType::Q4K => ("dequantize_block_q4_K_f32", true, 32, nb),
        GgmlDType::Q5K => ("dequantize_block_q5_K_f32", true, 64, nb),
        GgmlDType::Q6K => ("dequantize_block_q6_K_f32", true, 64, nb),
        GgmlDType::Q8K => ("dequantize_block_q8_K_f32", true, 32, nb),
        _ => crate::bail!("unsupported dtype for dequantize {dtype:?}"),
    };
    let func = dev.get_or_load_func(kernel_name, &candle_kernels::QUANTIZED)?;
    let dst = unsafe { dev.alloc::<f32>(elem_count)? };
    // See e.g.
    // https://github.com/ggerganov/llama.cpp/blob/cbbd1efa06f8c09f9dff58ff9d9af509cc4c152b/ggml-cuda.cu#L7270
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (num_blocks as u32, 1, 1),
        block_dim: (block_dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };

    if is_k {
        let mut builder = func.builder();
        builder.arg(&data.inner);
        builder.arg(&dst);
        unsafe { builder.launch(cfg) }.w()?;
    } else {
        let nb32 = match dtype {
            GgmlDType::Q5_0 | GgmlDType::Q5_1 => elem_count,
            _ => elem_count / 32,
        };
        let mut builder = func.builder();
        builder.arg(&data.inner);
        builder.arg(&dst);
        barg!(builder, nb32 as i32);
        unsafe { builder.launch(cfg) }.w()?;
    }
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// SwarmLLM patch: the dtypes that have a CUDA dequantize kernel.
///
/// `dequantize_f32` and `dequantize_f16` below are generated from the same
/// list of block types, so a dtype outside it — an *unquantized* GGUF, i.e.
/// `F16` / `BF16` / `F32` — has no kernel on either side and must be handled
/// on the host. Both `QCudaStorage::dequantize` and
/// `QCudaStorage::dequantize_f16` gate on this ONE predicate so they cannot
/// disagree about which dtypes they accept: they used to, and the f16 side
/// was the one missing the fallback.
fn has_dequantize_kernel(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::Q8K
            | GgmlDType::Mxfp4
            | GgmlDType::Nvfp4
            | GgmlDType::Iq4Nl
            | GgmlDType::Iq4Xs
            | GgmlDType::Iq2Xxs
            | GgmlDType::Iq2Xs
            | GgmlDType::Iq2S
            | GgmlDType::Iq3Xxs
            | GgmlDType::Iq3S
            | GgmlDType::Iq1S
            | GgmlDType::Iq1M
            | GgmlDType::Q2_0
            | GgmlDType::Pq2_0
            | GgmlDType::Ptq1_0
    )
}

fn dequantize_f16(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    elem_count: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let dst = dequantize_f16_slice(data, dtype, elem_count, dev)?;
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// SwarmLLM patch: [`dequantize_f16`]'s kernel launch, handing back the raw
/// slice so [`mul_mat_via_f16_cublas`] can pass it straight to cuBLAS.
fn dequantize_f16_slice(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    elem_count: usize,
    dev: &CudaDevice,
) -> Result<CudaSlice<f16>> {
    dequantize_f16_from(data, dtype, 0, elem_count, dev)
}

thread_local! {
    /// SwarmLLM patch: the most f16 elements one dequantization on this thread
    /// has made — how a test proves [`mul_mat_via_f16_cublas`] dequantized a
    /// weight in blocks. Per thread, so card tests running beside each other
    /// do not see each other's.
    static MOST_F16_DEQUANTIZED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// SwarmLLM patch: [`with_f16_weight_block_bytes`]'s block on this thread.
    static F16_WEIGHT_BLOCK_HERE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// SwarmLLM patch: the most f16 elements one dequantization made on this
/// thread since the last call, and the count started again — how a card test
/// proves a weight was dequantized a block at a time.
pub fn take_most_f16_dequantized_on_this_thread() -> usize {
    MOST_F16_DEQUANTIZED.with(|m| m.replace(0))
}

/// SwarmLLM patch: run `f` with [`f16_weight_block_bytes`] read as `bytes` on
/// this thread — a test's way to block a weight smaller than a real block.
pub fn with_f16_weight_block_bytes<T>(bytes: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            F16_WEIGHT_BLOCK_HERE.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(F16_WEIGHT_BLOCK_HERE.with(|b| b.replace(Some(bytes))));
    f()
}

/// SwarmLLM patch: [`dequantize_f16_slice`] of the `elem_count` elements
/// starting at `first_elem`, which must open a quantization block. Every block
/// type's size is a multiple of its struct's alignment, so the kernel reads
/// from a block boundary as it reads from the start.
fn dequantize_f16_from(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    first_elem: usize,
    elem_count: usize,
    dev: &CudaDevice,
) -> Result<CudaSlice<f16>> {
    if first_elem % dtype.block_size() != 0 {
        crate::bail!("dequantize from {first_elem}: not on a {dtype:?} block boundary")
    }
    let first_byte = first_elem / dtype.block_size() * dtype.type_size();
    let bytes = elem_count.div_ceil(dtype.block_size()) * dtype.type_size();
    if first_byte + bytes > data.len {
        crate::bail!(
            "dequantize {elem_count} from {first_elem}: past the weight's {} bytes",
            data.len
        )
    }
    MOST_F16_DEQUANTIZED.with(|m| m.set(m.get().max(elem_count)));
    let src = data.inner.slice(first_byte..);
    let nb = elem_count.div_ceil(256);
    let (kernel_name, is_k, block_dim, num_blocks) = match dtype {
        GgmlDType::Q4_0 => ("dequantize_block_q4_0_f16", false, 32, nb),
        GgmlDType::Q4_1 => ("dequantize_block_q4_1_f16", false, 32, nb),
        GgmlDType::Q5_0 => (
            "dequantize_block_q5_0_f16",
            false,
            CUDA_DEQUANTIZE_BLOCK_SIZE,
            ceil_div(elem_count, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE),
        ),
        GgmlDType::Q5_1 => (
            "dequantize_block_q5_1_f16",
            false,
            CUDA_DEQUANTIZE_BLOCK_SIZE,
            ceil_div(elem_count, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE),
        ),
        GgmlDType::Q8_0 => ("dequantize_block_q8_0_f16", false, 32, nb),
        GgmlDType::Mxfp4 => ("dequantize_block_mxfp4_f16", false, 32, nb),
        GgmlDType::Nvfp4 => ("dequantize_block_nvfp4_f16", false, 32, nb),
        // SwarmLLM patch: FUTURE_WORK #404.
        GgmlDType::Iq4Nl => ("dequantize_block_iq4_nl_f16", false, 32, nb),
        GgmlDType::Iq4Xs => ("dequantize_block_iq4_xs_f16", true, 32, nb),
        GgmlDType::Iq2Xxs => ("dequantize_block_iq2_xxs_f16", true, 32, nb),
        GgmlDType::Iq2Xs => ("dequantize_block_iq2_xs_f16", true, 32, nb),
        GgmlDType::Iq2S => ("dequantize_block_iq2_s_f16", true, 32, nb),
        GgmlDType::Iq3Xxs => ("dequantize_block_iq3_xxs_f16", true, 32, nb),
        GgmlDType::Iq3S => ("dequantize_block_iq3_s_f16", true, 32, nb),
        GgmlDType::Iq1S => ("dequantize_block_iq1_s_f16", true, 32, nb),
        GgmlDType::Iq1M => ("dequantize_block_iq1_m_f16", true, 32, nb),
        GgmlDType::Q2_0 => ("dequantize_block_q2_0_f16", false, 32, nb),
        GgmlDType::Pq2_0 => ("dequantize_block_pq2_0_f16", false, 32, nb),
        GgmlDType::Ptq1_0 => ("dequantize_block_ptq1_0_f16", false, 32, nb),
        GgmlDType::Q2K => ("dequantize_block_q2_K_f16", true, 64, nb),
        GgmlDType::Q3K => ("dequantize_block_q3_K_f16", true, 64, nb),
        GgmlDType::Q4K => ("dequantize_block_q4_K_f16", true, 32, nb),
        GgmlDType::Q5K => ("dequantize_block_q5_K_f16", true, 64, nb),
        GgmlDType::Q6K => ("dequantize_block_q6_K_f16", true, 64, nb),
        GgmlDType::Q8K => ("dequantize_block_q8_K_f16", true, 32, nb),
        _ => crate::bail!("unsupported dtype for dequantize {dtype:?}"),
    };
    let func = dev.get_or_load_func(kernel_name, &candle_kernels::QUANTIZED)?;
    let dst = unsafe { dev.alloc::<f16>(elem_count)? };
    // See e.g.
    // https://github.com/ggerganov/llama.cpp/blob/cbbd1efa06f8c09f9dff58ff9d9af509cc4c152b/ggml-cuda.cu#L7270
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (num_blocks as u32, 1, 1),
        block_dim: (block_dim as u32, 1, 1),
        shared_mem_bytes: 0,
    };

    if is_k {
        let mut builder = func.builder();
        builder.arg(&src);
        builder.arg(&dst);
        unsafe { builder.launch(cfg) }.w()?;
    } else {
        let nb32 = match dtype {
            GgmlDType::Q5_0 | GgmlDType::Q5_1 => elem_count,
            _ => elem_count / 32,
        };
        let mut builder = func.builder();
        builder.arg(&src);
        builder.arg(&dst);
        barg!(builder, nb32 as i32);
        unsafe { builder.launch(cfg) }.w()?;
    }
    Ok(dst)
}

/// SwarmLLM patch: the f16 bytes [`mul_mat_via_f16_cublas`] dequantizes of a
/// weight at once — a weight whose f16 copy is larger goes in blocks of rows.
/// Where llama.cpp's tensor-core MMQ runs ([`mmq_mma_layout`]: every row count
/// on a card with int8 tensor cores) this path is the fallback — a product MMQ
/// found no room for, an MXFP4 weight, a card without int8 tensor cores — and
/// there the whole copy was the largest request of the call: a 27B's merged
/// gate|up asked for 356 MB right after MMQ found no room for a 22 MB buffer,
/// the likeliest request a 3060 refused (SwarmLLM FUTURE_WORK #434). NOT what
/// sizes a card+processor split's prompt chunk on an Ampere card: MMQ runs
/// those products (checked 2026-12-13).
///
/// Prior art: llama.cpp's matmul op takes a `[row_low, row_high)` range of the
/// weight (`ggml_cuda_op_mul_mat_t`, its rows split across cards), so its f16
/// conversion is bounded by the range; here the range is the block, on one card.
/// Its newer MMQ (int8 tensor cores) avoids the copy altogether; ours has no
/// such kernel (see [`cublas_min_rows`]).
///
/// Measured 2026-12-14 (RTX 3070 Laptop, every prompt product on this route
/// with `SWARMLLM_QMATMUL_MMQ=dp4a`, Llama-3.1-8B whole on the card, a
/// 2,048-token prompt, four alternating pairs in one binary): the merged
/// gate|up dequantized 8,192 rows at a time instead of 28,672, prompt speed
/// 0.997× (pairs 0.989-1.004), the card's peak 320 MiB lower. gpt-oss's MXFP4
/// experts (2,880 × 2,880 each, 16 MB of f16) are under a block: unchanged.
///
/// `SWARMLLM_F16_WEIGHT_BLOCK_MB` sets it; `0` dequantizes every weight whole,
/// as before (the A/B arm). Read once.
fn f16_weight_block_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("SWARMLLM_F16_WEIGHT_BLOCK_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            << 20
    })
}

/// SwarmLLM patch: how many of a weight's `x_rows` rows of `k` columns
/// [`mul_mat_via_f16_cublas`] dequantizes at once for a block of `block_bytes`
/// f16 bytes: all of them when the whole fits (or `block_bytes` is 0), else
/// the most that fit, cut to a multiple of 256 so cuBLAS keeps whole tiles
/// (Sarathi-Serve measured a 257-row chunk 32% slower than 256), never fewer
/// than 256.
pub fn f16_weight_rows_per_block(x_rows: usize, k: usize, block_bytes: usize) -> usize {
    let row_bytes = k * std::mem::size_of::<f16>();
    if block_bytes == 0 || row_bytes == 0 || x_rows.saturating_mul(row_bytes) <= block_bytes {
        return x_rows;
    }
    (block_bytes / row_bytes / 256 * 256).max(256).min(x_rows)
}

/// SwarmLLM patch: the fewest activation rows for which a quantized matmul
/// dequantizes the weight to f16 and hands it to cuBLAS instead of running
/// the MMQ kernel.
///
/// **llama.cpp's own rule, for OUR kind of MMQ.** The MMQ kernels vendored here
/// are llama.cpp's older dp4a ones (`mul_mat_q4_K` and friends: `__dp4a`, no
/// tensor cores). llama.cpp keeps a dp4a MMQ only below
/// `MMQ_DP4A_MAX_BATCH_SIZE` = 64 rows when the card has fp16 tensor cores —
/// "Max. batch size to use for dp4a MMQ kernels when FP16 tensor cores are
/// available" (`ggml-cuda/mmq.cuh`); above it `ggml_cuda_should_use_mmq`
/// returns false and the weight is dequantized to f16 for a cuBLAS GEMM
/// (`ggml_cuda_op_mul_mat_cublas`). Its NEWER MMQ uses int8 tensor-core `mma`
/// instructions, which is why current llama.cpp keeps MMQ on Ampere; ours has
/// no such kernel, so the dp4a rule is the one that applies to us.
///
/// Decode (one row per slot, eight at most) never reaches it; a prompt pass
/// does, which is where time-to-first-token goes. `SWARMLLM_QMATMUL_CUBLAS=0`
/// keeps MMQ for every batch (the A/B in one binary);
/// `SWARMLLM_QMATMUL_CUBLAS_MIN_ROWS` moves the threshold for a measurement.
const CUBLAS_MIN_ROWS: usize = 64;

/// Rows at which [`mul_mat_via_f16_cublas`] takes over, or `None` when it
/// never does (switched off, or a card without fp16 tensor cores). Read once.
fn cublas_min_rows(dev: &CudaDevice) -> Option<usize> {
    static MIN_ROWS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        if matches!(
            std::env::var("SWARMLLM_QMATMUL_CUBLAS").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        ) {
            return None;
        }
        // fp16 tensor cores arrived with Volta (7.0). Below it cuBLAS runs the
        // f16 GEMM on the ordinary cores and the dp4a MMQ is the faster path —
        // llama.cpp's `fp16_mma_hardware_available` makes the same cut.
        use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR;
        let major = dev
            .cuda_stream()
            .context()
            .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        if major < 7 {
            return None;
        }
        Some(
            std::env::var("SWARMLLM_QMATMUL_CUBLAS_MIN_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(CUBLAS_MIN_ROWS),
        )
    })
}

/// SwarmLLM patch: `dst[y_cols, x_rows] = y[y_cols, x_cols] · Wᵀ` for a
/// quantized `W[x_rows, x_cols]`, as llama.cpp's cuBLAS path computes it: the
/// weight dequantized to f16, the activation cast to f16, one `cublasGemmEx`
/// on the tensor cores accumulating in f32.
///
/// Same layout as [`mul_mat_via_q8_1`]'s result (row-major `[y_cols, x_rows]`),
/// so a caller cannot tell which ran — except by precision: MMQ rounds the
/// activation to 8 bits (`q8_1`), this path to f16, so replies may move by a
/// near-tie between the two; judge them against a reference, not each other.
///
/// Temporary memory: the f16 weight — whole up to [`f16_weight_block_bytes`],
/// else one block of its rows at a time, each freed in stream order before the
/// next is made (one stream per device) — the f16 activation, and the result,
/// all freed on return into the card's pool, which keeps them for the next
/// matmul (`inference::cuda_pool`).
fn mul_mat_via_f16_cublas(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    x_rows: usize,
    x_cols: usize,
    y_cols: usize,
    f16_accumulate: bool,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let block_bytes = F16_WEIGHT_BLOCK_HERE
        .with(|b| b.get())
        .unwrap_or_else(f16_weight_block_bytes);
    let rows_per_block = f16_weight_rows_per_block(x_rows, x_cols, block_bytes);
    mul_mat_via_f16_cublas_in_blocks(
        data,
        y,
        dtype,
        (x_rows, x_cols, y_cols),
        rows_per_block,
        f16_accumulate,
        dev,
    )
}

/// SwarmLLM patch: [`mul_mat_via_f16_cublas`] with the weight dequantized
/// `rows_per_block` rows at a time. Each block's GEMM writes its rows of every
/// output row in place: the result is column-major `x_rows × y_cols` to cuBLAS,
/// so a block starting at weight row `r0` is the sub-matrix at `r0` with the
/// leading dimension `x_rows`. The `k` reduction of each output element is the
/// same arithmetic whatever the block; cuBLAS may still pick another kernel for
/// another `M`, so a blocked result is judged against the whole one within the
/// precision, not bit for bit.
///
/// Only the WEIGHT's f16 copy is bounded by the block. The activation's f16
/// copy (`y16`), the f32 result (`dst`) and, accumulating in f16, the f16
/// result (`dst16`) stay whole: at a 14B's merged gate|up (27,648 rows) and a
/// 4,096-row chunk the two results are 453 MB and 226 MB, where the weight's
/// f16 copy was 283 MB.
fn mul_mat_via_f16_cublas_in_blocks(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    (x_rows, x_cols, y_cols): (usize, usize, usize),
    rows_per_block: usize,
    f16_accumulate: bool,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    use cudarc::cublas::sys;
    use cudarc::driver::{DevicePtr, DevicePtrMut};

    let k = x_cols;
    if y.len() != k * y_cols {
        crate::bail!("unexpected y size {}, {k} {y_cols}", y.len())
    }
    if rows_per_block == 0 {
        crate::bail!("a block of no weight rows")
    }

    let el = y.len();
    let mut y16 = dev.alloc_fully_overwritten::<f16>(el)?;
    {
        // candle's own cast kernel; a null layout means contiguous, and it
        // assigns every one of the `el` elements.
        let func = dev.get_or_load_func("cast_f32_f16", &candle_kernels::CAST)?;
        let cfg = cudarc::driver::LaunchConfig::for_num_elems(el as u32);
        let mut builder = func.builder();
        barg!(builder, el, 1usize, 0usize);
        builder.arg(y);
        builder.arg(&mut y16);
        unsafe { builder.launch(cfg) }.w()?;
    }

    // cuBLAS is column-major: with `W` row-major [x_rows, k] read as a k×x_rows
    // column-major matrix, op(A) = Aᵀ is the x_rows×k weight; `y` row-major
    // [y_cols, k] is k×y_cols column-major, op(B) = B. C is x_rows×y_cols
    // column-major, i.e. row-major [y_cols, x_rows] — MMQ's layout. A block of
    // `rows` weight rows from `r0` is op(A) of `rows` × k, and its C the
    // sub-matrix starting `r0` elements in, leading dimension still `x_rows`.
    let mut dst = dev.alloc_fully_overwritten::<f32>(x_rows * y_cols)?;
    let stream = dst.stream().clone();
    let blas = dev.cublas_handle();
    let (b, _gb) = y16.device_ptr(&stream);
    if f16_accumulate {
        // llama.cpp's own default on NVIDIA (`ggml_cuda_mul_mat_cublas`): f16
        // accumulate into an f16 result, then widened — twice the tensor rate
        // of an f32 accumulate on GeForce cards.
        let mut dst16 = dev.alloc_fully_overwritten::<f16>(x_rows * y_cols)?;
        let alpha = f16::ONE;
        let beta = f16::ZERO;
        let mut r0 = 0;
        while r0 < x_rows {
            let rows = rows_per_block.min(x_rows - r0);
            let w = dequantize_f16_from(data, dtype, r0 * k, rows * k, dev)?;
            let (a, _ga) = w.device_ptr(&stream);
            let (c, _gc) = dst16.device_ptr_mut(&stream);
            let c = c + (r0 * std::mem::size_of::<f16>()) as u64;
            unsafe {
                cudarc::cublas::result::gemm_ex(
                    *blas.handle(),
                    sys::cublasOperation_t::CUBLAS_OP_T,
                    sys::cublasOperation_t::CUBLAS_OP_N,
                    rows as i32,
                    y_cols as i32,
                    k as i32,
                    (&alpha) as *const f16 as *const _,
                    a as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    b as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    (&beta) as *const f16 as *const _,
                    c as *mut _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    x_rows as i32,
                    sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                    sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .w()?;
            r0 += rows;
        }
        let el = x_rows * y_cols;
        let func = dev.get_or_load_func("cast_f16_f32", &candle_kernels::CAST)?;
        let cfg = cudarc::driver::LaunchConfig::for_num_elems(el as u32);
        let mut builder = func.builder();
        barg!(builder, el, 1usize, 0usize);
        builder.arg(&dst16);
        builder.arg(&mut dst);
        unsafe { builder.launch(cfg) }.w()?;
    } else {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let mut r0 = 0;
        while r0 < x_rows {
            let rows = rows_per_block.min(x_rows - r0);
            let w = dequantize_f16_from(data, dtype, r0 * k, rows * k, dev)?;
            let (a, _ga) = w.device_ptr(&stream);
            let (c, _gc) = dst.device_ptr_mut(&stream);
            let c = c + (r0 * std::mem::size_of::<f32>()) as u64;
            unsafe {
                cudarc::cublas::result::gemm_ex(
                    *blas.handle(),
                    sys::cublasOperation_t::CUBLAS_OP_T,
                    sys::cublasOperation_t::CUBLAS_OP_N,
                    rows as i32,
                    y_cols as i32,
                    k as i32,
                    (&alpha) as *const f32 as *const _,
                    a as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    b as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    (&beta) as *const f32 as *const _,
                    c as *mut _,
                    sys::cudaDataType_t::CUDA_R_32F,
                    x_rows as i32,
                    sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .w()?;
            r0 += rows;
        }
    }
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// [`mul_mat_via_f16_cublas`] accumulates in f16, as llama.cpp's cuBLAS path
/// does for a quantized weight on any card with fast f16 — except a weight
/// marked [`QCudaStorage::accumulate_in_f32`]. `SWARMLLM_QMATMUL_CUBLAS_ACC=32`
/// accumulates every weight in f32 (the A/B arm; the default until
/// 2026-10-09). Read once.
///
/// Judged 2026-10-09 (SwarmLLM FUTURE_WORK #147) on eight families at a
/// 4,096-token context on an RTX 3070, the prompt's last 128 positions'
/// logits against llama.cpp's: the median cosine moved by at most 2e-5 and
/// every argmax the two arms disagreed on was a near-tie (a gap of ≤ 0.29).
fn cublas_accumulates_in_f16() -> bool {
    static F16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F16.get_or_init(|| {
        std::env::var("SWARMLLM_QMATMUL_CUBLAS_ACC").ok().as_deref() != Some("32")
    })
}

fn dequantize_mul_mat_vec(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    ncols: usize,
    nrows: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let data_elems = data.len / dtype.type_size() * dtype.block_size();
    if data_elems < ncols * nrows {
        crate::bail!("unexpected data size {}, ncols {ncols} {nrows}", data_elems)
    }
    if y.len() != ncols {
        crate::bail!("unexpected y size {}, ncols {ncols} {nrows}", y.len())
    }
    let kernel_name = match dtype {
        GgmlDType::Q4_0 => "dequantize_mul_mat_vec_q4_0_cuda",
        GgmlDType::Q4_1 => "dequantize_mul_mat_vec_q4_1_cuda",
        GgmlDType::Q5_0 => "dequantize_mul_mat_vec_q5_0_cuda",
        GgmlDType::Q5_1 => "dequantize_mul_mat_vec_q5_1_cuda",
        GgmlDType::Q8_0 => "dequantize_mul_mat_vec_q8_0_cuda",
        GgmlDType::Mxfp4 => "dequantize_mul_mat_vec_mxfp4_cuda",
        GgmlDType::Q2K => "dequantize_mul_mat_vec_q2_k",
        GgmlDType::Q3K => "dequantize_mul_mat_vec_q3_k",
        GgmlDType::Q4K => "dequantize_mul_mat_vec_q4_k",
        GgmlDType::Q5K => "dequantize_mul_mat_vec_q5_k",
        GgmlDType::Q6K => "dequantize_mul_mat_vec_q6_k",
        _ => crate::bail!("unsupported dtype for quantized matmul {dtype:?}"),
    };
    let func = dev.get_or_load_func(kernel_name, &candle_kernels::QUANTIZED)?;
    let dst = unsafe { dev.alloc::<f32>(nrows)? };
    let block_num_y = ceil_div(nrows, GGML_CUDA_MMV_Y);
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (block_num_y as u32, 1, 1),
        block_dim: (WARP_SIZE as u32, GGML_CUDA_MMV_Y as u32, 1),
        shared_mem_bytes: 0,
    };

    let mut builder = func.builder();
    builder.arg(&data.inner);
    builder.arg(y);
    builder.arg(&dst);
    barg!(builder, ncols as i32, nrows as i32);
    unsafe { builder.launch(cfg) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// The rows a block of `mul_mat_vec_*_cuda1` answers (`mul_mat_vec_q`'s
/// `rows_of_one` in `candle-kernels`, which has to agree): four of a weight of
/// three bits and less, whose rows cost more work than reading.
fn rows_a_block(dtype: GgmlDType) -> u32 {
    use GgmlDType as G;
    match dtype {
        G::Q2K | G::Q2_0 | G::Pq2_0 | G::Ptq1_0 | G::Iq1S | G::Iq1M => 4,
        G::Iq2Xxs | G::Iq2Xs | G::Iq2S | G::Iq3Xxs | G::Iq3S => 4,
        _ => 1,
    }
}

fn mul_mat_vec_via_q8_1(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    ncols: usize,
    nrows: usize,
    b_size: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let data_elems = data.len / dtype.type_size() * dtype.block_size();
    if data_elems < ncols * nrows {
        crate::bail!("unexpected data size {}, ncols {ncols} {nrows}", data_elems)
    }
    if y.len() != ncols * b_size {
        crate::bail!("unexpected y size {}, ncols {ncols} {nrows}", y.len())
    }
    if b_size == 0 || b_size > 8 {
        crate::bail!("only bsize between 1 and 8 are supported, got {b_size}")
    }
    // Start by quantizing y
    let ncols_padded = pad(ncols, MATRIX_ROW_PADDING);
    let y_size_in_bytes =
        b_size * ncols_padded * GgmlDType::Q8_1.type_size() / GgmlDType::Q8_1.block_size();
    // SwarmLLM patch: uninitialized, not zeroed. `alloc_zeros` is
    // `alloc` + a `cuMemsetD8Async`, and that memset is a full GPU submission
    // costing as much as a kernel launch (~10 us measured on WSL2) for a
    // buffer `quantize_q8_1` then overwrites in its entirety: its grid covers
    // `kx_padded`, and the padding tail is written explicitly
    // (`ix < kx ? x[...] : 0.0f`). That ternary only exists because the
    // reference implementation does not pre-zero either — upstream llama.cpp
    // hands `quantize_row_q8_1_cuda` pool memory.
    //
    // Measured: a decode token on a 22-layer model issued 323 memsets, ~14.7
    // per layer, i.e. two per quantized matmul (this buffer and `dst` below),
    // for 3.8 of 23 ms. See `docs/invariants/inference.md` § "A decode token
    // is bound by GPU submission count, not bandwidth".
    //
    // SwarmLLM patch: reuse ONE quantization across weight matrices that share
    // this activation — see `shared_activation`. Outside such a group this is
    // exactly the old behaviour.
    let y_q8_1: std::sync::Arc<CudaSlice<u8>> = match shared_take(ncols, b_size, Q8_1_ROWS) {
        Some(existing) => existing,
        None => {
            let mut buf = dev.alloc_fully_overwritten::<u8>(y_size_in_bytes)?;
            quantize_q8_1(y, &mut buf, ncols, b_size, dev)?;
            let buf = std::sync::Arc::new(buf);
            shared_put(ncols, b_size, Q8_1_ROWS, &buf);
            buf
        }
    };

    let kernel_name = match dtype {
        GgmlDType::Q4_0 => "mul_mat_vec_q4_0_q8_1_cuda",
        GgmlDType::Q4_1 => "mul_mat_vec_q4_1_q8_1_cuda",
        GgmlDType::Q5_0 => "mul_mat_vec_q5_0_q8_1_cuda",
        GgmlDType::Q5_1 => "mul_mat_vec_q5_1_q8_1_cuda",
        GgmlDType::Q8_0 => "mul_mat_vec_q8_0_q8_1_cuda",
        GgmlDType::Mxfp4 => "mul_mat_vec_mxfp4_q8_1_cuda",
        GgmlDType::Nvfp4 => "mul_mat_vec_nvfp4_q8_1_cuda",
        GgmlDType::Iq4Nl => "mul_mat_vec_iq4_nl_q8_1_cuda",
        GgmlDType::Iq4Xs => "mul_mat_vec_iq4_xs_q8_1_cuda",
        GgmlDType::Iq2Xxs => "mul_mat_vec_iq2_xxs_q8_1_cuda",
        GgmlDType::Iq2Xs => "mul_mat_vec_iq2_xs_q8_1_cuda",
        GgmlDType::Iq2S => "mul_mat_vec_iq2_s_q8_1_cuda",
        GgmlDType::Iq3Xxs => "mul_mat_vec_iq3_xxs_q8_1_cuda",
        GgmlDType::Iq3S => "mul_mat_vec_iq3_s_q8_1_cuda",
        GgmlDType::Iq1S => "mul_mat_vec_iq1_s_q8_1_cuda",
        GgmlDType::Iq1M => "mul_mat_vec_iq1_m_q8_1_cuda",
        GgmlDType::Q2_0 => "mul_mat_vec_q2_0_q8_1_cuda",
        GgmlDType::Pq2_0 => "mul_mat_vec_pq2_0_q8_1_cuda",
        GgmlDType::Ptq1_0 => "mul_mat_vec_ptq1_0_q8_1_cuda",
        GgmlDType::Q2K => "mul_mat_vec_q2_K_q8_1_cuda",
        GgmlDType::Q3K => "mul_mat_vec_q3_K_q8_1_cuda",
        GgmlDType::Q4K => "mul_mat_vec_q4_K_q8_1_cuda",
        GgmlDType::Q5K => "mul_mat_vec_q5_K_q8_1_cuda",
        GgmlDType::Q6K => "mul_mat_vec_q6_K_q8_1_cuda",
        _ => crate::bail!("unsupported dtype for quantized matmul {dtype:?}"),
    };
    let kernel_name = format!("{kernel_name}{b_size}");
    let func = dev.get_or_load_func(&kernel_name, &candle_kernels::QUANTIZED)?;
    // SwarmLLM patch: uninitialized — see the note on `y_q8_1` above.
    // `mul_mat_vec_q` ASSIGNS every element it is responsible for
    // (`dst[j*nrows_dst + row0 + threadIdx.x] = tmp[...]`, not `+=`), and the
    // grid covers every row: `ceil_div(nrows, rows_a_block(dtype))` at b_size 1
    // and `ceil_div(nrows, 2)` above it, a row past the last left out. Nothing
    // reads `dst` before that write, so the zeroing is dead work.
    // ⚠ A kernel that ever ACCUMULATES into `dst` would need the zeroing back.
    let dst = dev.alloc_fully_overwritten::<f32>(nrows * b_size)?;
    // https://github.com/ggerganov/llama.cpp/blob/facb8b56f8fd3bb10a693bf0943ae9d69d0828ef/ggml-cuda/mmvq.cu#L98
    let (nblocks, nwarps) = match b_size {
        1 => ((nrows as u32).div_ceil(rows_a_block(dtype)), 4),
        2..=4 => ((nrows as u32).div_ceil(2), 4),
        5..=8 => ((nrows as u32).div_ceil(2), 2),
        _ => crate::bail!("unexpected bsize {b_size}"),
    };
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (nblocks, 1, 1),
        block_dim: (WARP_SIZE as u32, nwarps, 1),
        shared_mem_bytes: 0,
    };

    let mut builder = func.builder();
    builder.arg(&data.inner);
    builder.arg(&*y_q8_1);
    builder.arg(&dst);
    barg!(
        builder,
        /* ncols_x */ ncols as i32,
        /* nrows_x */ nrows as i32,
        /* nrows_y */ ncols_padded as i32,
        /* nrows_dst */ nrows as i32
    );
    unsafe { builder.launch(cfg) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// SwarmLLM patch: one Q8_1 quantization of an activation, reused by every
/// weight matrix that shares it.
///
/// **What it fixes.** `q`, `k` and `v` are three matmuls against the SAME
/// post-attention-norm hidden state, and the FFN's `gate` and `up` are two
/// against the same post-FFN-norm one. Each quantized its input independently,
/// so a layer ran **7 `quantize_q8_1` launches for 7 matmuls when only 4 of the
/// inputs were distinct** — measured at 7.05 quantize launches per layer
/// against 7.04 matmuls on tinyllama, with 3 per layer recomputing a buffer
/// byte-for-byte identical to one just built.
///
/// **Why this shape and not a cache.** A cache keyed on the input's device
/// pointer is unsound here: `cuMemAllocAsync` recycles addresses, so a freed
/// buffer's pointer reappears attached to different data, and a stale hit would
/// be a silently wrong reply rather than a failure. [`shared_activation`]
/// instead owns the whole window — it borrows `xs` for the duration, so the
/// storage cannot be freed, and it runs the matmuls itself, so no unrelated
/// matmul can observe the slot. That is "make the wrong call unrepresentable"
/// rather than "document that forgetting it is the bug".
///
/// The `(ncols, b_size)` check is a belt-and-braces assertion, not the
/// correctness argument: within one group every weight shares the activation's
/// `k` by construction.
///
/// → `docs/invariants/inference.md` § "A decode token is bound by GPU
///   submission COUNT, not bandwidth"
#[derive(Clone)]
struct SharedQ8 {
    ncols: usize,
    b_size: usize,
    /// Which arrangement `buf` is in: [`Q8_1_ROWS`] for candle's own kernels,
    /// else the `block_q8_1_mmq` scale layout llama.cpp's MMQ reads
    /// ([`mul_mat_via_mmq_mma`]). A Q4_K weight and a Q6_K one read the same
    /// activation in different layouts, so the layout is part of the key.
    layout: i32,
    buf: std::sync::Arc<CudaSlice<u8>>,
}

/// [`SharedQ8::layout`] of the plain `block_q8_1` rows candle's kernels read.
const Q8_1_ROWS: i32 = -1;

std::thread_local! {
    /// `Some` only while [`shared_activation`] is on the stack: one entry per
    /// layout the group's products have asked for (a Q4_K query on the row
    /// kernel and its key and value on MMQ read two).
    static SHARED_Q8: std::cell::RefCell<Option<Vec<SharedQ8>>> =
        const { std::cell::RefCell::new(None) };
}

/// The quantized activation for this group, if one has been built and matches.
fn shared_take(
    ncols: usize,
    b_size: usize,
    layout: i32,
) -> Option<std::sync::Arc<CudaSlice<u8>>> {
    SHARED_Q8.with(|s| {
        let slot = s.borrow();
        slot.as_ref()?
            .iter()
            .find(|sh| sh.ncols == ncols && sh.b_size == b_size && sh.layout == layout)
            .map(|sh| sh.buf.clone())
    })
}

/// Record the quantization so the rest of the group can reuse it. A no-op
/// unless a group is active, which is what keeps the non-grouped path identical.
fn shared_put(ncols: usize, b_size: usize, layout: i32, buf: &std::sync::Arc<CudaSlice<u8>>) {
    SHARED_Q8.with(|s| {
        let mut slot = s.borrow_mut();
        if let Some(entries) = slot.as_mut() {
            let held = entries
                .iter()
                .any(|sh| sh.ncols == ncols && sh.b_size == b_size && sh.layout == layout);
            if !held {
                entries.push(SharedQ8 {
                    ncols,
                    b_size,
                    layout,
                    buf: buf.clone(),
                });
            }
        }
    })
}

/// Run `f`, letting the quantized-matmul path quantize the shared activation
/// once and reuse it.
///
/// `f` must only run matmuls whose activation is the one the caller intends to
/// share; [`crate::quantized::QMatMul::forward_shared`] is the only public way
/// in, and it holds that invariant by owning the loop.
pub(crate) fn with_shared_activation<T>(f: impl FnOnce() -> T) -> T {
    with_entries(Vec::new(), f)
}

/// The group's slot for `f`, holding `seed` beside whatever an enclosing group
/// (of the SAME activation: [`with_quantized_activation`] wraps the products
/// of one input) already holds, and put back as it was when `f` ends.
fn with_entries<T>(seed: Vec<SharedQ8>, f: impl FnOnce() -> T) -> T {
    /// Restores the slot however the group ends. **Not cosmetic**: on a panic
    /// an early return would leave a quantized activation visible to the next
    /// matmul on this thread, and a stale reuse is a silently wrong reply.
    struct Restore(Option<Vec<SharedQ8>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let before = self.0.take();
            SHARED_Q8.with(|s| *s.borrow_mut() = before);
        }
    }
    let before = SHARED_Q8.with(|s| s.borrow_mut().take());
    let mut entries = before.clone().unwrap_or_default();
    entries.extend(seed);
    SHARED_Q8.with(|s| *s.borrow_mut() = Some(entries));
    let _restore = Restore(before);
    f()
}

/// Run `f`, whose products are all of one activation that is nobody else's: what an
/// enclosing group holds is of another (the input a turned weight turns first) and is out of
/// sight until `f` ends.
pub(crate) fn with_an_activation_of_its_own<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Vec<SharedQ8>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let before = self.0.take();
            SHARED_Q8.with(|s| *s.borrow_mut() = before);
        }
    }
    let _restore = Restore(SHARED_Q8.with(|s| s.borrow_mut().replace(Vec::new())));
    f()
}

/// SwarmLLM patch: a turned weight's signs on a card ([`super::turn::Turn`]).
pub struct CardTurn {
    /// A column's sign over the root of `block`.
    scaled: CudaSlice<f32>,
    width: usize,
    block: usize,
    /// `[each, groups, repeats]` of [`super::turn::Heads`], `[width, 1, 1]` without.
    heads: [usize; 3],
    dev: CudaDevice,
}

impl CardTurn {
    pub(crate) fn new(turn: &super::turn::Turn, dev: &CudaDevice) -> Result<Self> {
        let heads = match turn.heads() {
            Some(h) => [h.each, h.groups, h.repeats],
            None => [turn.width(), 1, 1],
        };
        Ok(Self {
            scaled: dev.clone_htod(turn.scaled())?,
            width: turn.width(),
            block: turn.block(),
            heads,
            dev: dev.clone(),
        })
    }

    pub(crate) fn is_on(&self, dev: &CudaDevice) -> bool {
        crate::backend::BackendDevice::same_device(&self.dev, dev)
    }

    /// The values at `layout` of `xs`: whole rows of this width.
    fn rows_of<'a>(&self, xs: &'a CudaStorage, layout: &crate::Layout) -> Result<(CudaView<'a, f32>, usize)> {
        let Some((from, to)) = layout.contiguous_offsets() else {
            Err(crate::Error::RequiresContiguous { op: "turn" }.bt())?
        };
        if !(to - from).is_multiple_of(self.width) {
            crate::bail!("{} values for a turned weight {} wide", to - from, self.width)
        }
        Ok((xs.as_cuda_slice::<f32>()?.slice(from..to), (to - from) / self.width))
    }

    /// A launch over `rows` rows of the width, a block of threads a run of them.
    fn grid(&self, rows: usize) -> cudarc::driver::LaunchConfig {
        cudarc::driver::LaunchConfig {
            grid_dim: ((self.width / self.block) as u32, rows as u32, 1),
            block_dim: ((self.block / 2).clamp(1, 256) as u32, 1, 1),
            shared_mem_bytes: (self.block * std::mem::size_of::<f32>()) as u32,
        }
    }

    /// The products of `ws`, each `(weight, its rows)`, by the rows at `layout` of `xs`, with the
    /// kernel PTQ1_0 has of its own (`swarm_ptq1_0_rows*`, `candle-kernels/src/turn.cuh` and
    /// `ternary_rows.cuh`), which reads an input turned and made eight-bit in ONE launch. `None` where it is not for them:
    /// another format, or more rows than a check of guesses has (MMQ's). A/B
    /// `SWARMLLM_PTQ_PLANAR=0`.
    pub(crate) fn planar_products(
        &self,
        ws: &[(&QCudaStorage, usize)],
        xs: &CudaStorage,
        layout: &crate::Layout,
    ) -> Result<Option<Vec<CudaStorage>>> {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SWARMLLM_PTQ_PLANAR").map_or(true, |v| v != "0"));
        let rows = layout.shape().elem_count() / self.width.max(1);
        let theirs = ws.iter().all(|(w, _)| w.dtype == GgmlDType::Ptq1_0)
            && self.block >= 64
            && self.width.is_multiple_of(GgmlDType::Ptq1_0.block_size());
        if !*ON || !theirs || !(1..=PTQ_MOST_ROWS).contains(&rows) || xs.dtype() != crate::DType::F32 {
            return Ok(None);
        }
        let blocks = self.width / GgmlDType::Ptq1_0.block_size();
        let rows_a_block = ptq_rows_a_block(rows, blocks);
        let sums = rows * rows_a_block * blocks * std::mem::size_of::<f32>();
        // Past eight rows the tensor cores' alone; up to eight, wider than a block of threads
        // has shared memory for.
        if rows > 8 && !ternary_rows_tc_takes(rows, 0, blocks) || rows <= 8 && sums > 48 << 10 {
            return Ok(None);
        }
        for (w, nrows) in ws {
            if *nrows == 0 || w.data.len < nrows * blocks * GgmlDType::Ptq1_0.type_size() {
                crate::bail!("a weight of {} bytes for {nrows} rows of {}", w.data.len, self.width)
            }
        }
        let (x, _) = self.rows_of(xs, layout)?;
        // Nine bytes for eight values, as Q8_1.
        let planar = self.dev.alloc_fully_overwritten::<u8>(rows * self.width / 8 * 9)?;
        let func = self.dev.get_or_load_func("swarm_turn_planar", &candle_kernels::QUANTIZED)?;
        let mut builder = func.builder();
        builder.arg(&x);
        builder.arg(&self.scaled);
        builder.arg(&planar);
        let [each, groups, repeats] = self.heads.map(|n| n as i32);
        // A block of threads makes a part of a run: small ones where the card has more blocks
        // than these, larger ones where they would wait for each other.
        let most = if rows * self.width <= 32 << 10 { 256 } else { 512 };
        let part = self.block.min(most);
        barg!(builder, self.width as i32, self.block as i32, part as i32, each, groups, repeats);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((self.width / part) as u32, rows as u32, 1),
            block_dim: (part.min(256) as u32, 1, 1),
            shared_mem_bytes: (part * std::mem::size_of::<f32>()) as u32,
        };
        unsafe { builder.launch(cfg) }.w()?;

        let product = |&(w, nrows): &(&QCudaStorage, usize)| {
            let dst = self.dev.alloc_fully_overwritten::<f32>(rows * nrows)?;
            let on_the_tensor_cores = ternary_rows_tc_takes(rows, nrows, blocks);
            let (name, last, cfg) = if on_the_tensor_cores {
                let eights = rows.div_ceil(8) as u32;
                let warps: u32 = if rows > 8 && nrows >= 4096 { 8 } else { 4 };
                let cfg = cudarc::driver::LaunchConfig {
                    grid_dim: ((nrows as u32).div_ceil(16 * warps), 1, 1),
                    block_dim: (WARP_SIZE as u32, warps, 1),
                    shared_mem_bytes: 2 * (16 * warps * 112 + eights * 4 * 9 * 8 * 16),
                };
                (format!("swarm_ptq1_0_rows_tc{}", 8 * eights), rows, cfg)
            } else {
                let cfg = cudarc::driver::LaunchConfig {
                    grid_dim: (nrows.div_ceil(rows_a_block) as u32, 1, 1),
                    block_dim: (PTQ_THREADS as u32, 1, 1),
                    shared_mem_bytes: sums as u32,
                };
                (format!("swarm_ptq1_0_rows{rows}"), rows_a_block, cfg)
            };
            let func = self.dev.get_or_load_func(&name, &candle_kernels::QUANTIZED)?;
            let mut builder = func.builder();
            builder.arg(&w.data.inner);
            builder.arg(&planar);
            builder.arg(&dst);
            barg!(builder, blocks as i32, nrows as i32, last as i32);
            unsafe { builder.launch(cfg) }.w()?;
            if on_the_tensor_cores {
                ROWS_TC_PRODUCTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(CudaStorage::wrap_cuda_slice(dst, self.dev.clone()))
        };
        ws.iter().map(product).collect::<Result<Vec<_>>>().map(Some)
    }

    /// The rows at `layout` of `xs` (f32) turned as the weight reads them, or, `back`, rows of
    /// the weight turned into the model's own (`candle-kernels/src/turn.cuh`): a launch.
    pub(crate) fn turn(&self, xs: &CudaStorage, layout: &crate::Layout, back: bool) -> Result<CudaStorage> {
        let (xs, rows) = self.rows_of(xs, layout)?;
        let dst = self.dev.alloc_fully_overwritten::<f32>(rows * self.width)?;
        let func = self.dev.get_or_load_func("swarm_turn_rows", &candle_kernels::QUANTIZED)?;
        const ROWS_A_LAUNCH: usize = 65535; // gridDim.y
        for first in (0..rows).step_by(ROWS_A_LAUNCH) {
            let rows = (rows - first).min(ROWS_A_LAUNCH);
            let span = first * self.width..(first + rows) * self.width;
            let (x, y) = (xs.slice(span.clone()), dst.slice(span));
            let cfg = self.grid(rows);
            let mut builder = func.builder();
            builder.arg(&x);
            builder.arg(&self.scaled);
            builder.arg(&y);
            let [each, groups, repeats] = self.heads.map(|n| n as i32);
            barg!(builder, self.width as i32, self.block as i32, each, groups, repeats, i32::from(back));
            unsafe { builder.launch(cfg) }.w()?;
        }
        Ok(CudaStorage::wrap_cuda_slice(dst, self.dev.clone()))
    }
}

/// Threads of a block of the PTQ1_0 kernel.
const PTQ_THREADS: usize = 128;

/// The weight rows one block of threads answers, of a weight `blocks` of 128 wide: four, and
/// twelve of a narrow one whose sums for several rows of the input still fit. Measured one
/// 19.5 MB product at a time (RTX 3070 Laptop, 2027-01-01; the read alone takes 52.7 us): two
/// input rows by a weight 5,120 wide 80.6 us by fours and 75.8 by twelves, four 140.8 and
/// 127.0; by one 17,408 wide 75.3 and 108.8.
fn ptq_rows_a_block(rows: usize, blocks: usize) -> usize {
    if rows > 1 && blocks <= 40 {
        12
    } else {
        4
    }
}

/// The most rows a PTQ1_0 weight multiplies with a kernel of its own; more are MMQ's.
const PTQ_MOST_ROWS: usize = 16;

/// Does a PTQ1_0 weight of `nrows` rows, `blocks` of 128 values each, multiply `rows` rows of
/// the input on the tensor cores (`candle-kernels/src/ternary_rows.cuh`)? From four, and at
/// three where the weight is tall. Timed beside the vector kernel (RTX 3070 Laptop,
/// 2027-01-02, microseconds, vector / tensor cores): three rows 8,192 x 4,096 42.6 / 37.8,
/// 4,096 x 5,120 24.3 / 25.4, 4,096 x 12,288 50.5 / 58.4; four rows 1,024 x 4,096 12.8 / 12.6,
/// 4,096 x 12,288 72.9 / 59.9. Pure, as [`rows_tc_takes`]. A/B `SWARMLLM_PTQ_ROWS_TC=0`.
fn ternary_rows_tc_takes(rows: usize, nrows: usize, blocks: usize) -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("SWARMLLM_PTQ_ROWS_TC").map_or(true, |v| v != "0")
            && quantized_ptx_target().is_some_and(|sm| sm >= 80)
    });
    let enough = rows >= 4 || (rows == 3 && nrows >= 5120);
    *ON && rows <= PTQ_MOST_ROWS && enough && blocks.is_multiple_of(4)
}

/// SwarmLLM patch: an activation's Q8_1 rows as candle's vector kernels read
/// them (`quantize_q8_1`'s layout: each row `pad(ncols, 512)` columns of
/// 36-byte blocks), made by the kernel that made the activation — SwarmLLM's
/// `add_rmsnorm_q8_f32`, which normalises a row and quantizes it in one launch
/// (FUTURE_WORK #366 (5)). [`with_quantized_activation`] hands them to the
/// products of that activation, in place of their own `quantize_q8_1`.
pub struct Q8Rows {
    ncols: usize,
    rows: usize,
    buf: std::sync::Arc<CudaSlice<u8>>,
}

impl Q8Rows {
    /// The columns a row is padded to.
    pub fn padded_cols(ncols: usize) -> usize {
        pad(ncols, MATRIX_ROW_PADDING)
    }

    /// The bytes `rows` rows of `ncols` take.
    pub fn bytes_for(ncols: usize, rows: usize) -> usize {
        rows * Self::padded_cols(ncols) * GgmlDType::Q8_1.type_size() / GgmlDType::Q8_1.block_size()
    }

    /// Rows already written into `buf`; refused unless `buf` is exactly their size.
    pub fn new(buf: CudaSlice<u8>, ncols: usize, rows: usize) -> Result<Self> {
        if ncols == 0 || rows == 0 || buf.len() != Self::bytes_for(ncols, rows) {
            crate::bail!(
                "q8 rows: {} bytes for {rows} rows of {ncols} (want {})",
                buf.len(),
                Self::bytes_for(ncols, rows)
            )
        }
        Ok(Self {
            ncols,
            rows,
            buf: std::sync::Arc::new(buf),
        })
    }

    /// `xs`'s rows (contiguous f32 on a card) quantized by candle's own
    /// `quantize_q8_1` — the reference another kernel's rows are checked
    /// against.
    pub fn quantize(xs: &crate::Tensor) -> Result<Self> {
        let ncols = xs.dims().last().copied().unwrap_or(0);
        if ncols == 0 || xs.dtype() != crate::DType::F32 {
            crate::bail!("q8 rows: want f32 rows, got {:?} {:?}", xs.dims(), xs.dtype())
        }
        let rows = xs.elem_count() / ncols;
        let (storage, layout) = xs.storage_and_layout();
        let crate::Storage::Cuda(s) = &*storage else {
            crate::bail!("q8 rows: not on a card")
        };
        let Some((o1, o2)) = layout.contiguous_offsets() else {
            crate::bail!("q8 rows: not contiguous")
        };
        let y = s.as_cuda_slice::<f32>()?.slice(o1..o2);
        let dev = &s.device;
        let mut buf = dev.alloc_zeros::<u8>(Self::bytes_for(ncols, rows))?;
        quantize_q8_1(&y, &mut buf, ncols, rows, dev)?;
        Self::new(buf, ncols, rows)
    }

    /// The rows' bytes, copied off the card.
    pub fn to_host(&self, dev: &CudaDevice) -> Result<Vec<u8>> {
        dev.clone_dtoh(&*self.buf)
    }
}

/// SwarmLLM patch: run `f`, whose quantized products all read the activation
/// `q8` was made from, with `q8` as that activation's Q8_1 rows — a product of
/// `q8`'s width and rows on the vector kernels takes them instead of
/// quantizing again (`shared_take`); one in another layout (MMQ, the row
/// kernels) quantizes its own as before. The caller answers for "`f` reads only
/// that activation" exactly as [`crate::quantized::QMatMul::forward_shared`]
/// does: SwarmLLM checks it by the activation tensor's identity, held for the
/// call.
pub fn with_quantized_activation<T>(q8: &Q8Rows, f: impl FnOnce() -> T) -> T {
    with_entries(
        vec![SharedQ8 {
            ncols: q8.ncols,
            b_size: q8.rows,
            layout: Q8_1_ROWS,
            buf: q8.buf.clone(),
        }],
        f,
    )
}

/// SwarmLLM patch: whether a product of `rows` activation rows against a
/// weight of `dtype` goes to llama.cpp's int8 tensor-core MMQ
/// ([`mul_mat_via_mmq_mma`]), and if so in which activation layout.
///
/// **llama.cpp's rule**: on a card with int8 tensor cores
/// (`turing_mma_available`) every batch above the vector kernel's eight rows
/// takes MMQ — `ggml_cuda_should_use_mmq` returns true before it asks about
/// batch size. This repo's [`CUBLAS_MIN_ROWS`] rule was llama.cpp's for the
/// OLD dp4a MMQ candle vendored, and now applies only where this kernel does
/// not run.
///
/// Measured before it (RTX 3070, Qwen2.5 Coder 7B Q4_K_M whole, 300-token
/// depth; SwarmLLM FUTURE_WORK #325): 16 rows 83.3 ms here against 22.9 in
/// llama.cpp, 32 rows 84.4 vs 25.8, 64 rows 107.8 (cuBLAS) vs 37.4.
///
/// `SWARMLLM_QMATMUL_MMQ=dp4a` keeps the old kernels (the A/B in one
/// binary); `SWARMLLM_QMATMUL_MMQ_MAX_ROWS` caps the rows it takes, for a
/// measurement. After a launch fails it is off for the process: the old
/// kernels answer, once with a line on stderr. A card the library has no
/// image for is told no before any launch (`swarm_mmq_available` probes for
/// one). The library carries its floor's PTX, so a card newer than the
/// build's CUDA_COMPUTE_CAP has one (candle-kernels `build.rs`).
fn mmq_mma_layout(dev: &CudaDevice, dtype: GgmlDType, rows: usize) -> Option<i32> {
    static ON: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    let (on, max_rows) = *ON.get_or_init(|| {
        let off = matches!(
            std::env::var("SWARMLLM_QMATMUL_MMQ").ok().as_deref(),
            Some("dp4a") | Some("0") | Some("off") | Some("false")
        );
        let max_rows = std::env::var("SWARMLLM_QMATMUL_MMQ_MAX_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        // The runtime API asks the CURRENT context's device: bind this one.
        let bound = dev.cuda_stream().context().bind_to_thread().is_ok();
        // SAFETY: a query of the current device; no pointers.
        let available =
            !off && bound && unsafe { candle_kernels::ffi::swarm_mmq_available() } == 1;
        (available, max_rows)
    });
    if !on || rows > max_rows || MMQ_MMA_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // SAFETY: a table lookup.
    let layout = unsafe { candle_kernels::ffi::swarm_mmq_q8_1_layout(dtype.to_u32() as i32) };
    if layout < 0 {
        return None;
    }
    mmq_prepare_few_rows_once(dev, dtype);
    Some(layout)
}

/// One step of Qwen 3.5's gated delta rule, as [`delta_rule_in_chunks`] takes
/// it: heads 128 wide, everything contiguous but `v`.
pub struct DeltaRuleStep<'a> {
    /// `[seqs, tokens, 2 · key_heads, 128]`: q's heads, then k's.
    pub qk: &'a CudaView<'a, f32>,
    /// Element (s, t, h, j) at `s · v_strides[0] + t · v_strides[1] +
    /// h · v_strides[2] + j`.
    pub v: &'a CudaView<'a, f32>,
    pub v_strides: [usize; 3],
    /// `[2, seqs, tokens, value_heads]`: the log-decay, then beta.
    pub gates: &'a CudaView<'a, f32>,
    /// `[seqs, value_heads, 128, 128]`, a row a value dimension.
    pub state: &'a CudaView<'a, f32>,
    /// The new state, written; other memory than `state`.
    pub state_out: &'a CudaView<'a, f32>,
    /// `[seqs, tokens, value_heads, 128]`, written.
    pub dst: &'a CudaSlice<f32>,
    pub key_heads: usize,
    pub value_heads: usize,
    pub tokens: usize,
    pub seqs: usize,
    pub scale: f32,
}

/// Steps [`delta_rule_in_chunks`] has launched.
static DELTA_RULE_CHUNKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn delta_rule_steps_in_chunks() -> usize {
    DELTA_RULE_CHUNKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// llama.cpp's chunked delta rule for a prompt's rows (candle-kernels'
/// `src/ggml_mmq/gdn_entry.cu`): sixteen rows a time as matrix products on the
/// tensor cores. `Ok(false)` — nothing launched, the row-by-row kernel is to
/// take the step — under 64 rows, for heads or a card it does not cover, inside
/// a graph capture, and for the rest of the process once a launch has failed.
pub fn delta_rule_in_chunks(dev: &CudaDevice, step: &DeltaRuleStep) -> Result<bool> {
    use cudarc::driver::DevicePtr;
    use std::sync::atomic::{AtomicBool, Ordering};
    const WIDTH: usize = 128;
    static FAILED: AtomicBool = AtomicBool::new(false);
    let (b, t, nv, nk) = (step.seqs, step.tokens, step.value_heads, step.key_heads);
    if t < 64 || b == 0 || nv == 0 || nk == 0 || FAILED.load(Ordering::Relaxed) {
        return Ok(false);
    }
    let [sv_seq, sv_token, sv_head] = step.v_strides;
    let v_last = (b - 1) * sv_seq + (t - 1) * sv_token + (nv - 1) * sv_head + WIDTH;
    let state = b * nv * WIDTH * WIDTH;
    if step.qk.len() < b * t * 2 * nk * WIDTH
        || step.v.len() < v_last
        || step.gates.len() < 2 * b * t * nv
        || step.state.len() < state
        || step.state_out.len() < state
        || step.dst.len() < b * t * nv * WIDTH
    {
        crate::bail!("the chunked delta rule: an operand is shorter than its shape")
    }
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().w()?;
    let (qk, _qk) = step.qk.device_ptr(&stream);
    let (v, _v) = step.v.device_ptr(&stream);
    let (gates, _gates) = step.gates.device_ptr(&stream);
    let (read, _read) = step.state.device_ptr(&stream);
    let (written, _written) = step.state_out.device_ptr(&stream);
    let (dst, _dst) = step.dst.device_ptr(&stream);
    let q = qk as *const f32;
    let g = gates as *const f32;
    // SAFETY: every operand holds the elements its shape and strides name
    // (checked above), all on `stream`, which orders the kernel after what
    // wrote them and before what reads `dst` and `state_out`; both are written
    // whole. `k` is q's block `key_heads` heads on, beta the gates' second.
    let code = unsafe {
        candle_kernels::ffi::swarm_gdn_chunks(
            q,
            q.add(nk * WIDTH),
            v as *const f32,
            g,
            g.add(b * t * nv),
            read as *const f32,
            dst as *mut f32,
            written as *mut f32,
            nv as i64,
            nk as i64,
            t as i64,
            b as i64,
            WIDTH as i64,
            (2 * nk * WIDTH) as i64,
            (t * 2 * nk * WIDTH) as i64,
            sv_head as i64,
            sv_token as i64,
            sv_seq as i64,
            1,
            nv as i64,
            (t * nv) as i64,
            step.scale,
            stream.cu_stream() as i64,
        )
    };
    match code {
        0 => {
            DELTA_RULE_CHUNKED.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        // Not this shape, this card or inside a capture.
        1 | 5 => Ok(false),
        _ => {
            if !FAILED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "the chunked delta rule failed with status {code}; prompts keep the row-by-row kernel"
                );
            }
            Ok(false)
        }
    }
}

/// The fewest rows below the vector kernel's limit (8) that llama.cpp's MMQ
/// takes instead, per weight type, where [`mmq_takes_few_rows`] allows it.
///
/// A k-quant costs more to decode and the vector kernel redoes that for every
/// row, so MMQ wins sooner — llama.cpp's own reasoning in
/// `ggml_cuda_should_use_mmvq`, whose per-type tables cover Volta, Ada,
/// Blackwell and Orin and keep every type on the vector kernel to 8 rows
/// elsewhere, this card's generation (Ampere) included. Ours sit lower because
/// our vector kernel is candle's copy of an older llama.cpp one, which at 8
/// rows costs ~1.5x its 7. Measured (RTX 3070 Laptop, whole models, decode
/// steps captured as graphs, two passes, 2026-10-22; SwarmLLM
/// `docs/invariants/inference.md` § "A card multiplies several rows"): Q4_K_M
/// files (Qwen2.5-Coder-7B, Llama-3.2-3B) gain from 4 rows and split at 3;
/// Q8_0 files (Qwen2.5-0.5B, Qwen2.5-Coder-1.5B, Llama-3.2-1B, Qwen3-1.7B)
/// lose at 5, split at 6 and gain from 7. IQ4 files (Llama-3.2-3B, all IQ4_XS,
/// and Qwen2.5-0.5B, mostly IQ4_NL) tie at 4 and gain from 5, two passes,
/// 2026-12-27. The other 32-value formats decode as simply as Q8_0 and take
/// its line, unmeasured. The formats read through a table (`grid_quants`) cost
/// more to decode than a k-quant and take its line, unmeasured too; llama.cpp
/// has no MMQ kernel for IQ1_M.
fn mmq_fewest_rows_default(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => 4,
        GgmlDType::Iq2Xxs
        | GgmlDType::Iq2Xs
        | GgmlDType::Iq2S
        | GgmlDType::Iq3Xxs
        | GgmlDType::Iq3S
        | GgmlDType::Iq1S => 4,
        GgmlDType::Iq4Nl | GgmlDType::Iq4Xs => 5,
        GgmlDType::Iq1M => 9,
        _ => 7,
    }
}

/// The smallest weight, in bytes, whose product of a few rows MMQ takes
/// ([`mmq_takes_few_rows`]). Below it the vector kernel is faster: a weight
/// of under ~7 tiles of 128 rows runs MMQ as stream-k plus a fixup pass, and a
/// small weight is quick to read anyway. At 8 rows on an RTX 3070 Laptop
/// (nsys, graph nodes traced, 2026-10-22): a Qwen2.5-0.5B's 128 × 896 Q8_0 key
/// (0.12 MB) 3.7 µs on the vector kernel against 8.7 + 4.8 (fixup) on MMQ; its
/// 4,864 × 896 feed-forward (4.6 MB) 43.5 against 24.7, its 151,936-row head
/// (145 MB) 1,190 against 560. llama.cpp draws its line by rows alone (per
/// card and type, [`mmq_fewest_rows_default`]).
const MMQ_FEW_ROWS_LEAST_BYTES: usize = 2 << 20;

/// SwarmLLM patch: whether a product of `rows` ≤ 8 activation rows against a
/// weight of `weight_bytes` goes to llama.cpp's MMQ rather than the vector
/// kernel — from the rows of [`mmq_few_rows_line`] (per type;
/// `SWARMLLM_QMATMUL_MMQ_MIN_ROWS` sets one line for all, above 8 = never) and
/// its bytes (`SWARMLLM_QMATMUL_MMQ_FEW_ROWS_BYTES`, 0 = any weight). While
/// the device's stream is being captured, only once the kernel such a product
/// picks is ready for it ([`mmq_few_rows_ready`]).
///
/// A CUDA graph records forwards of up to 8 positions — a drafter's tree level
/// of 8 rows among them since 2026-10-22 (`SplitModel::tree_steps_may_be_captured`)
/// — and at 8 rows the vector kernel reads a Qwen2.5-0.5B's weights at about a
/// quarter of the card's bandwidth: 43.5 µs for a feed-forward up (896 × 4,864)
/// where one row takes 13.3, 1.19 ms for the 151,936-row head where one row
/// takes 0.36 (RTX 3070 Laptop, nsys with graph nodes traced; SwarmLLM
/// `docs/invariants/inference.md` § "A card multiplies several rows").
fn mmq_takes_few_rows(
    dev: &CudaDevice,
    dtype: GgmlDType,
    rows: usize,
    weight_bytes: usize,
) -> bool {
    let (fewest, least_bytes) = mmq_few_rows_line(dtype);
    if rows < fewest.max(2) || weight_bytes < least_bytes {
        return false;
    }
    // Checked BEFORE `mmq_mma_layout`, whose first call asks the driver about
    // the card: when the kernel is ready, that call has been made.
    if stream_is_capturing(dev) && !(mmq_may_be_captured() && mmq_few_rows_ready(dev, dtype)) {
        return false;
    }
    mmq_mma_layout(dev, dtype, rows).is_some()
}

/// `SWARMLLM_QMATMUL_MMQ_CAPTURED=0` keeps every CAPTURED product of ≤ 8 rows
/// on the vector kernel, as before 2026-10-22 — the A/B in one binary.
fn mmq_may_be_captured() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_QMATMUL_MMQ_CAPTURED").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// SwarmLLM patch: `(fewest rows, fewest weight bytes)` of a weight of `dtype`
/// whose product of ≤ 8 rows MMQ takes in this process — the one answer
/// [`mmq_takes_few_rows`] reads, public for the card tests:
/// [`mmq_fewest_rows_default`] unless `SWARMLLM_QMATMUL_MMQ_MIN_ROWS` sets one
/// line for every type, [`MMQ_FEW_ROWS_LEAST_BYTES`] unless
/// `SWARMLLM_QMATMUL_MMQ_FEW_ROWS_BYTES` moves it. The environment is read once.
pub fn mmq_few_rows_line(dtype: GgmlDType) -> (usize, usize) {
    static ENV: std::sync::OnceLock<(Option<usize>, usize)> = std::sync::OnceLock::new();
    let (rows, bytes) = *ENV.get_or_init(|| {
        let read = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        (
            read("SWARMLLM_QMATMUL_MMQ_MIN_ROWS"),
            read("SWARMLLM_QMATMUL_MMQ_FEW_ROWS_BYTES").unwrap_or(MMQ_FEW_ROWS_LEAST_BYTES),
        )
    });
    (rows.unwrap_or_else(|| mmq_fewest_rows_default(dtype)), bytes)
}

/// Whether the device's stream is recording a CUDA graph.
fn stream_is_capturing(dev: &CudaDevice) -> bool {
    !matches!(
        dev.cuda_stream().capture_status(),
        Ok(cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    )
}

/// Per device ordinal (the first 16), one bit per weight type
/// (its place in `GgmlDType`): the few-rows kernel's shared-memory limit is raised.
static MMQ_FEW_ROWS_READY: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// The same, for a type whose raising was tried, so a refusal is not retried
/// on every product.
static MMQ_FEW_ROWS_TRIED: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// The slot and bit of `dtype` on this device, or `None` past the 16th card.
fn mmq_few_rows_slot(dev: &CudaDevice, dtype: GgmlDType) -> Option<(usize, u64)> {
    let ordinal = dev.cuda_stream().context().ordinal();
    let bit = 1u64.checked_shl(dtype as u32)?;
    (ordinal < MMQ_FEW_ROWS_READY.len()).then_some((ordinal, bit))
}

/// Whether a CAPTURED product of ≤ 8 rows against a weight of `dtype` may take
/// MMQ: its kernel's shared-memory limit was raised outside a capture. That
/// limit is raised by MMQ's first launch of each tile width, a driver call a
/// capture must not see (gotcha #841's class); with it raised, a product
/// enqueues kernels and stream-ordered allocations only. An atomic read —
/// nothing here touches the driver.
fn mmq_few_rows_ready(dev: &CudaDevice, dtype: GgmlDType) -> bool {
    mmq_few_rows_slot(dev, dtype).is_some_and(|(slot, bit)| {
        MMQ_FEW_ROWS_READY[slot].load(std::sync::atomic::Ordering::Acquire) & bit != 0
    })
}

/// Raises the few-rows kernel's limit for `dtype` on this device the first
/// time MMQ answers for that type outside a capture — the prompt a drafter
/// reads before its first tree level, a tree check of 9+ rows, an uncaptured
/// step of a few rows — so a later captured level can take it.
fn mmq_prepare_few_rows_once(dev: &CudaDevice, dtype: GgmlDType) {
    use std::sync::atomic::Ordering;
    let Some((slot, bit)) = mmq_few_rows_slot(dev, dtype) else {
        return;
    };
    if MMQ_FEW_ROWS_TRIED[slot].load(Ordering::Acquire) & bit != 0 || stream_is_capturing(dev) {
        return;
    }
    MMQ_FEW_ROWS_TRIED[slot].fetch_or(bit, Ordering::AcqRel);
    if dev.cuda_stream().context().bind_to_thread().is_err() {
        return;
    }
    // SAFETY: plans two products and launches nothing; no pointer is read.
    if unsafe { candle_kernels::ffi::swarm_mmq_prepare_few_rows(dtype.to_u32() as i32) } == 0 {
        MMQ_FEW_ROWS_READY[slot].fetch_or(bit, Ordering::AcqRel);
    }
}

/// Set after an MMQ launch fails; see [`mmq_mma_layout`].
static MMQ_MMA_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Products [`mul_mat_via_mmq_mma`] has enqueued in this process.
static MMQ_MMA_PRODUCTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// SwarmLLM patch: how many quantized products llama.cpp's tensor-core MMQ
/// has run in this process — the check that it fired, for a test or a bench
/// (SwarmLLM's diagnosis rule 4), never a decision.
pub fn mmq_mma_products() -> usize {
    MMQ_MMA_PRODUCTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SwarmLLM patch: why [`mul_mat_via_mmq_mma`] ran no product.
enum MmqFailure {
    /// The kernels refused or failed — a status, a launch, a shape they do not
    /// take. MMQ is not tried again in this process ([`MMQ_MMA_FAILED`]).
    Refused(crate::Error),
    /// This call found no card memory for one of its buffers. The older
    /// kernels are tried for this product and MMQ stays on: a card full of a
    /// split's layers fails an allocation now and then, and turning MMQ off for
    /// good on one left every later check 2-3x slower until a restart (the
    /// v0.3.247 pre-release review; gotcha #647's recovery half — a latch one
    /// transient condition must not set for the process's life).
    NoRoom(crate::Error),
}

/// Products [`mul_mat_via_mmq_mma`] found no card memory for, in this process.
static MMQ_MMA_NO_ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// SwarmLLM patch: how many products found no card memory for MMQ's buffers
/// and went to the older kernels instead ([`MmqFailure::NoRoom`]) — for a test
/// or a bench, never a decision.
pub fn mmq_mma_no_room() -> usize {
    MMQ_MMA_NO_ROOM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set by [`fail_the_next_mmq_allocation`]; taken by the next product.
static MMQ_FAULT_NO_ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SwarmLLM patch, a TEST hook: the next MMQ product's first allocation
/// fails as if the card had no room. Nothing in a running node calls it.
pub fn fail_the_next_mmq_allocation() {
    MMQ_FAULT_NO_ROOM.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// An allocation for MMQ: a failure is [`MmqFailure::NoRoom`].
fn mmq_alloc<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    dev: &CudaDevice,
    len: usize,
) -> std::result::Result<CudaSlice<T>, MmqFailure> {
    if MMQ_FAULT_NO_ROOM.swap(false, std::sync::atomic::Ordering::Relaxed) {
        return Err(MmqFailure::NoRoom(crate::Error::Msg(
            "an injected allocation failure (fail_the_next_mmq_allocation)".into(),
        )));
    }
    dev.alloc_fully_overwritten::<T>(len).map_err(MmqFailure::NoRoom)
}

/// SwarmLLM patch: `dst[y_cols][x_rows] = y · xᵀ` with llama.cpp's int8
/// tensor-core MMQ (candle-kernels `src/ggml_mmq`, its `mmq.cuh` verbatim,
/// launched on this device's stream). Same result layout as
/// [`mul_mat_via_q8_1`]. The activation is quantized ONCE per group of
/// weights reading it in the same `layout` ([`shared_take`]).
///
/// Every buffer is uninitialised, as llama.cpp's pool hands them out: the
/// quantizer writes every row it is given (the tail past the last row is read
/// only into tile rows the write-back skips), the kernel assigns every element
/// of `dst`, and each fixup slot is written by the block that leaves a tile
/// unfinished before the fixup kernel reads it.
#[allow(clippy::too_many_arguments)]
fn mul_mat_via_mmq_mma(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    layout: i32,
    x_rows: usize,
    x_cols: usize,
    y_cols: usize,
    dev: &CudaDevice,
) -> std::result::Result<CudaStorage, MmqFailure> {
    use cudarc::driver::DevicePtr;
    let refused = |e: String| MmqFailure::Refused(crate::Error::Msg(e));
    let data_elems = data.len / dtype.type_size() * dtype.block_size();
    if data_elems < x_rows * x_cols {
        return Err(refused(format!(
            "unexpected lhs size {data_elems}, {x_rows} {x_cols}"
        )));
    }
    if y.len() != x_cols * y_cols {
        return Err(refused(format!(
            "unexpected y size {}, {x_cols} {y_cols}",
            y.len()
        )));
    }
    let stream = dev.cuda_stream();
    stream
        .context()
        .bind_to_thread()
        .w()
        .map_err(MmqFailure::Refused)?;
    let raw_stream = stream.cu_stream() as i64;
    let ggml_type = dtype.to_u32() as i32;
    let status = |what: &str, code: i32| -> std::result::Result<(), MmqFailure> {
        if code == 0 {
            Ok(())
        } else {
            Err(refused(format!(
                "llama.cpp MMQ: {what} failed with status {code}"
            )))
        }
    };

    let y_mmq: std::sync::Arc<CudaSlice<u8>> = match shared_take(x_cols, y_cols, layout) {
        Some(existing) => existing,
        None => {
            // SAFETY: a size computation.
            let bytes =
                unsafe { candle_kernels::ffi::swarm_mmq_q8_1_bytes(x_cols as i64, y_cols as i64) };
            let buf = mmq_alloc::<u8>(dev, bytes)?;
            {
                let (y_ptr, _y_guard) = y.device_ptr(&stream);
                let (buf_ptr, _buf_guard) = buf.device_ptr(&stream);
                // SAFETY: `y` holds `y_cols` rows of `x_cols` floats and `buf`
                // the bytes `swarm_mmq_q8_1_bytes` asked for, both on `stream`.
                let code = unsafe {
                    candle_kernels::ffi::swarm_mmq_quantize(
                        y_ptr as *const f32,
                        buf_ptr as *mut core::ffi::c_void,
                        ggml_type,
                        x_cols as i64,
                        y_cols as i64,
                        x_cols as i64,
                        raw_stream,
                    )
                };
                status("quantizing the activation", code)?;
            }
            let buf = std::sync::Arc::new(buf);
            shared_put(x_cols, y_cols, layout, &buf);
            buf
        }
    };

    let (x_ptr, _x_guard) = data.inner.device_ptr(&stream);
    let (y_ptr, _y_guard) = y_mmq.device_ptr(&stream);
    let mut need: usize = 0;
    // SAFETY: `launch == 0` only computes the fixup size; nothing is read.
    let code = unsafe {
        candle_kernels::ffi::swarm_mmq_matmul(
            ggml_type,
            x_ptr as *const core::ffi::c_void,
            y_ptr as *const core::ffi::c_void,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            &mut need,
            x_cols as i64,
            x_rows as i64,
            y_cols as i64,
            0,
            raw_stream,
        )
    };
    status("planning the product", code)?;
    let dst = mmq_alloc::<f32>(dev, x_rows * y_cols)?;
    let fixup = if need > 0 {
        Some(mmq_alloc::<f32>(dev, need)?)
    } else {
        None
    };
    {
        let (dst_ptr, _dst_guard) = dst.device_ptr(&stream);
        let fixup_ptr = fixup
            .as_ref()
            .map(|f| f.device_ptr(&stream).0 as *mut f32)
            .unwrap_or(std::ptr::null_mut());
        // SAFETY: every pointer is a live allocation on `stream` of the size
        // the planning call and the shapes above give; the kernels are
        // enqueued on `stream`, which orders the frees of `fixup` and of a
        // dropped `y_mmq` after them (stream-ordered allocation).
        let code = unsafe {
            candle_kernels::ffi::swarm_mmq_matmul(
                ggml_type,
                x_ptr as *const core::ffi::c_void,
                y_ptr as *const core::ffi::c_void,
                dst_ptr as *mut f32,
                fixup_ptr,
                need,
                &mut need,
                x_cols as i64,
                x_rows as i64,
                y_cols as i64,
                1,
                raw_stream,
            )
        };
        status("the product", code)?;
    }
    drop(fixup);
    MMQ_MMA_PRODUCTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// Expert products [`ExpertPairs::matmul`] has enqueued in this process.
static EXPERT_MMQ_PRODUCTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set once the experts' MMQ refused or failed: the caller's older kernel
/// takes every later prompt (a shape or status it does not take will not
/// change). Running out of room never sets it.
static EXPERT_MMQ_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SwarmLLM patch: how many mixture-of-experts projections llama.cpp's MMQ
/// has run in this process ([`ExpertPairs`]) — the check that it fired, for a
/// test or a bench, never a decision.
pub fn expert_mmq_products() -> usize {
    EXPERT_MMQ_PRODUCTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What a [`ExpertPairs`] call that ran nothing means for its caller.
fn expert_mmq_none(failure: MmqFailure) -> Result<Option<CudaStorage>> {
    match failure {
        MmqFailure::NoRoom(_) => {
            MMQ_MMA_NO_ROOM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        }
        MmqFailure::Refused(e) => {
            EXPERT_MMQ_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            eprintln!("experts' MMQ refused, the older kernel takes prompts from now: {e}");
            Ok(None)
        }
    }
}

/// Which input row a pair of an [`ExpertPairs`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairInput {
    /// Its token's row (`pair / topk`): a layer's input, read by gate and up.
    Token,
    /// Its own row: the activation gate and up made, read by down.
    Pair,
}

/// SwarmLLM patch: a mixture-of-experts prompt's (token, pick) pairs, grouped
/// by expert, set up for llama.cpp's int8 tensor-core MMQ — its MUL_MAT_ID
/// (`ggml_cuda_mul_mat_q` with `ids`, read at 4b1a27fa0eb8): each pair's input
/// row is quantized in expert order ([`Self::quantize`]), then every expert
/// multiplies its own pairs in ONE launch ([`Self::matmul`]), each result
/// written to the pair's row. The products are llama.cpp's own: candle's
/// f16 tensor-core kernel (`moe_gemm_gguf_prefill`) multiplied a 30B-A3B
/// prompt's experts at ~1.2 TFLOPS, 81-83 ms a layer for 1,276 tokens on an
/// RTX 3070 Laptop (2026-12-18, `SWARMLLM_PROFILE`), a twentieth of the card.
pub struct ExpertPairs {
    /// `ids_src1` (n_pairs), `ids_dst` (n_pairs + 128), `expert_bounds`
    /// (n_experts + 1): `swarm_mmq_expert_ids`.
    ids: CudaSlice<i32>,
    n_pairs: usize,
    n_experts: usize,
    tokens: usize,
    dev: CudaDevice,
}

/// An [`ExpertPairs`]' input rows quantized for weights of one scale layout.
pub struct QuantizedPairs {
    buf: CudaSlice<u8>,
    layout: i32,
    cols: usize,
}

impl QuantizedPairs {
    /// Whether a weight of `dtype` reads these rows as they are.
    pub fn serves(&self, dtype: GgmlDType) -> bool {
        // SAFETY: a table lookup.
        let layout = unsafe { candle_kernels::ffi::swarm_mmq_q8_1_layout(dtype.to_u32() as i32) };
        layout == self.layout
    }
}

impl ExpertPairs {
    /// Whether the experts' MMQ runs on `dev` and reads weights of `dtype`
    /// (`SWARMLLM_MOE_CARD_PROMPT` chooses it; the caller asks this first).
    pub fn takes(dev: &CudaDevice, dtype: GgmlDType) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            // The runtime API asks the CURRENT context's device: bind this one.
            let bound = dev.cuda_stream().context().bind_to_thread().is_ok();
            // SAFETY: a query of the current device; no pointers.
            bound && unsafe { candle_kernels::ffi::swarm_mmq_available() } == 1
        });
        if !on || EXPERT_MMQ_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        // SAFETY: a table lookup.
        unsafe { candle_kernels::ffi::swarm_mmq_q8_1_layout(dtype.to_u32() as i32) >= 0 }
    }

    /// The pairs of `tokens` tokens' `topk` picks over `n_experts` experts,
    /// as the router made them: `ids[r]` is pair r's expert, pair r token r /
    /// topk's pick r % topk. Grouped by expert on the card
    /// (`swarm_mmq_expert_ids`), each expert's pairs in pair order. `ids` may be
    /// the start of a longer list, as `quantize`'s input may: the first call of
    /// a chunk cut in several hands over the whole chunk's (#821). `None`: no
    /// room for the ids.
    pub fn new(
        dev: &CudaDevice,
        ids: &CudaSlice<u32>,
        tokens: usize,
        topk: usize,
        n_experts: usize,
    ) -> Result<Option<Self>> {
        use cudarc::driver::DevicePtr;
        let n_pairs = tokens * topk;
        if ids.len() < n_pairs || n_pairs == 0 {
            crate::bail!(
                "ExpertPairs: {} picks for {tokens} tokens of {topk}",
                ids.len()
            )
        }
        // SAFETY: a size computation.
        let len = unsafe {
            candle_kernels::ffi::swarm_mmq_expert_ids_len(n_pairs as i64, n_experts as i64)
        };
        let grouped = match mmq_alloc::<i32>(dev, len) {
            Ok(grouped) => grouped,
            Err(_) => {
                MMQ_MMA_NO_ROOM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(None);
            }
        };
        let stream = dev.cuda_stream();
        stream.context().bind_to_thread().w()?;
        let code = {
            let (i_ptr, _i) = ids.device_ptr(&stream);
            let (o_ptr, _o) = grouped.device_ptr(&stream);
            // SAFETY: `ids` holds at least `n_pairs` entries and `grouped` the length
            // `swarm_mmq_expert_ids_len` gave, both on `stream`.
            unsafe {
                candle_kernels::ffi::swarm_mmq_expert_ids(
                    i_ptr as *const u32,
                    n_pairs as i64,
                    topk as i64,
                    n_experts as i64,
                    o_ptr as *mut i32,
                    stream.cu_stream() as i64,
                )
            }
        };
        if code != 0 {
            crate::bail!("experts' MMQ: grouping the pairs failed with status {code}")
        }
        Ok(Some(Self {
            ids: grouped,
            n_pairs,
            n_experts,
            tokens,
            dev: dev.clone(),
        }))
    }

    /// The grouping as the card wrote it, copied off: `ids_src1` and `ids_dst`
    /// (`n_pairs` each, without the 128 zeros after) and `expert_bounds`
    /// (`n_experts + 1`). For a check of `swarm_mmq_expert_ids`.
    pub fn grouping(&self) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
        let all = self.dev.clone_dtoh(&self.ids)?;
        let p = self.n_pairs;
        Ok((
            all[..p].to_vec(),
            all[p..2 * p].to_vec(),
            all[2 * p + 128..2 * p + 128 + self.n_experts + 1].to_vec(),
        ))
    }

    /// Each pair's input row of `input` (rows of `cols` floats: one a token,
    /// or one a pair, as `rows` says) quantized in expert order for a weight
    /// of `dtype`. `None`: no room, or refused (the older kernel takes it).
    pub fn quantize(
        &self,
        input: &CudaSlice<f32>,
        cols: usize,
        rows: PairInput,
        dtype: GgmlDType,
    ) -> Result<Option<QuantizedPairs>> {
        use cudarc::driver::DevicePtr;
        let input_rows = match rows {
            PairInput::Token => self.tokens,
            PairInput::Pair => self.n_pairs,
        };
        if input.len() < input_rows * cols {
            crate::bail!(
                "ExpertPairs::quantize: {} floats for {input_rows} rows of {cols}",
                input.len()
            )
        }
        let ggml_type = dtype.to_u32() as i32;
        // SAFETY: a table lookup.
        let layout = unsafe { candle_kernels::ffi::swarm_mmq_q8_1_layout(ggml_type) };
        if layout < 0 {
            return Ok(None);
        }
        // SAFETY: a size computation.
        let bytes = unsafe {
            candle_kernels::ffi::swarm_mmq_q8_1_bytes(cols as i64, self.n_pairs as i64)
        };
        let buf = match mmq_alloc::<u8>(&self.dev, bytes) {
            Ok(buf) => buf,
            Err(failure) => {
                expert_mmq_none(failure)?;
                return Ok(None);
            }
        };
        let stream = self.dev.cuda_stream();
        stream.context().bind_to_thread().w()?;
        let code = {
            let (y_ptr, _y) = input.device_ptr(&stream);
            let (ids_ptr, _i) = self.ids.device_ptr(&stream);
            let (buf_ptr, _b) = buf.device_ptr(&stream);
            let ids_ptr = ids_ptr as *const i32;
            let row_ids = match rows {
                PairInput::Token => ids_ptr,
                // SAFETY: `ids_dst` starts `n_pairs` entries in.
                PairInput::Pair => unsafe { ids_ptr.add(self.n_pairs) },
            };
            // SAFETY: every row id is under `input_rows` (a pair, or a pair
            // over `topk`), `input` holds that many rows of `cols`, and `buf`
            // the bytes `swarm_mmq_q8_1_bytes` asked for, all on `stream`.
            unsafe {
                candle_kernels::ffi::swarm_mmq_quantize_rows(
                    y_ptr as *const f32,
                    row_ids,
                    buf_ptr as *mut core::ffi::c_void,
                    ggml_type,
                    cols as i64,
                    self.n_pairs as i64,
                    cols as i64,
                    stream.cu_stream() as i64,
                )
            }
        };
        if code != 0 {
            expert_mmq_none(MmqFailure::Refused(crate::Error::Msg(format!(
                "quantizing the pairs failed with status {code}"
            ))))?;
            return Ok(None);
        }
        Ok(Some(QuantizedPairs { buf, layout, cols }))
    }

    /// Every pair of `input` through its expert of `weights` (`[n_experts,
    /// n, k]`, quantized, on this card): `[n_pairs, n]` f32, row r pair r's.
    /// `None`: no room, or refused — the caller's older kernel takes it.
    pub fn matmul(
        &self,
        input: &QuantizedPairs,
        weights: &super::QTensor,
    ) -> Result<Option<CudaStorage>> {
        use cudarc::driver::DevicePtr;
        let (n_experts, n, k) = weights.shape().dims3()?;
        let dtype = weights.dtype();
        if n_experts != self.n_experts || k != input.cols || !input.serves(dtype) {
            crate::bail!(
                "ExpertPairs::matmul: weights {n_experts}x{n}x{k} {dtype:?} against {} experts, {} columns",
                self.n_experts,
                input.cols
            )
        }
        let super::QStorage::Cuda(storage) = &weights.storage else {
            crate::bail!("ExpertPairs::matmul: the weights are not on a card")
        };
        if k % dtype.block_size() != 0
            || storage.data.len < n_experts * n * k / dtype.block_size() * dtype.type_size()
        {
            crate::bail!(
                "ExpertPairs::matmul: {} bytes for {n_experts}x{n}x{k} {dtype:?}",
                storage.data.len
            )
        }
        let ggml_type = dtype.to_u32() as i32;
        let stream = self.dev.cuda_stream();
        stream.context().bind_to_thread().w()?;
        let raw_stream = stream.cu_stream() as i64;
        let (x_ptr, _x) = storage.data.inner.device_ptr(&stream);
        let (y_ptr, _y) = input.buf.device_ptr(&stream);
        let (ids_ptr, _i) = self.ids.device_ptr(&stream);
        let ids_ptr = ids_ptr as *const i32;
        // SAFETY: offsets inside `ids` (`swarm_mmq_expert_ids_len`).
        let (ids_dst, bounds) =
            unsafe { (ids_ptr.add(self.n_pairs), ids_ptr.add(2 * self.n_pairs + 128)) };
        let launch = |dst: *mut f32, fixup: *mut f32, fixup_floats: usize, need: &mut usize, go: i32| {
            // SAFETY: with `go == 0` nothing is read; with `go == 1` every
            // pointer is a live allocation on `stream` of the size the
            // planning call and the shapes above give, the weights padded past
            // their last row as every quantized buffer here is (a tile reads
            // up to 255 values past a row's end, into zeros on the y side).
            unsafe {
                candle_kernels::ffi::swarm_mmq_experts_matmul(
                    ggml_type,
                    x_ptr as *const core::ffi::c_void,
                    y_ptr as *const core::ffi::c_void,
                    ids_dst,
                    bounds,
                    dst,
                    fixup,
                    fixup_floats,
                    need,
                    k as i64,
                    n as i64,
                    n_experts as i64,
                    self.n_pairs as i64,
                    self.tokens as i64,
                    go,
                    raw_stream,
                )
            }
        };
        let mut need = 0usize;
        let code = launch(std::ptr::null_mut(), std::ptr::null_mut(), 0, &mut need, 0);
        if code == 5 {
            // Inside a graph capture (`SWARM_MMQ_CAPTURING`): this product
            // only; a prompt outside one takes MMQ again.
            return Ok(None);
        }
        if code != 0 {
            return expert_mmq_none(MmqFailure::Refused(crate::Error::Msg(format!(
                "planning the experts' product failed with status {code}"
            ))));
        }
        let dst = match mmq_alloc::<f32>(&self.dev, self.n_pairs * n) {
            Ok(dst) => dst,
            Err(failure) => return expert_mmq_none(failure),
        };
        let fixup = if need > 0 {
            match mmq_alloc::<f32>(&self.dev, need) {
                Ok(f) => Some(f),
                Err(failure) => return expert_mmq_none(failure),
            }
        } else {
            None
        };
        let code = {
            let (dst_ptr, _d) = dst.device_ptr(&stream);
            let fixup_ptr = fixup
                .as_ref()
                .map(|f| f.device_ptr(&stream).0 as *mut f32)
                .unwrap_or(std::ptr::null_mut());
            launch(dst_ptr as *mut f32, fixup_ptr, need, &mut need, 1)
        };
        if code != 0 {
            return expert_mmq_none(MmqFailure::Refused(crate::Error::Msg(format!(
                "the experts' product failed with status {code}"
            ))));
        }
        drop(fixup);
        EXPERT_MMQ_PRODUCTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(CudaStorage::wrap_cuda_slice(dst, self.dev.clone())))
    }
}

/// [`SharedQ8::layout`] of the k-block-major activation
/// [`mul_mat_via_rows_tc`] reads for a Q8_0 weight (`quantize_q8_1_rows_tc`).
const ROWS_TC_LAYOUT: i32 = -2;

/// [`SharedQ8::layout`] of the one it reads for a Q4_K, Q5_K or Q6_K weight —
/// one layout for all three, so k-quant weights reading the same input share it
/// (`quantize_q8_1_rows_k`: 8, 16 or 24 rows, each k-block's scale beside the
/// sum of its 32 floats, which Q6_K does not read).
const ROWS_TC_K_LAYOUT: i32 = -3;

/// The fewest weight rows a Q5_K product on [`mul_mat_via_rows_tc`] has. The
/// kernel gives each block 64 of them over the whole of K, so a 1,024-row key
/// or value is 16 blocks on a card of 40 or more processors and ran at
/// 25-45 µs where MMQ takes 18-20 (Q5_K 15.7-21.3 against 17.8-20.8: no
/// gain); from 4,096 rows (64 blocks) both beat MMQ at every width measured
/// (RTX 3070 Laptop, 2026-11-24, `mul_mat_via_rows_tc`). Q5_K between was
/// never timed; Q4_K's line is [`ROWS_TC_Q4K_LEAST_WEIGHT_ROWS`].
const ROWS_TC_K_LEAST_WEIGHT_ROWS: usize = 4096;

/// The fewest weight rows a Q4_K product on [`mul_mat_via_rows_tc`] has: 2,048
/// since 2026-11-30, where 4,096 had sent a 7B's 3,584-row output and down
/// projections, a 3B's 3,072 and Gemma 2 2B's 2,304 to MMQ from 4 rows. Whole
/// forwards, one binary, `SWARMLLM_QMATMUL_ROWS_TC_K_LEAST_ROWS=4096` the other
/// arm, ABBA, graphs on (RTX 3070, ms a forward): Qwen2.5-Coder-7B 4 rows
/// 15.2-15.3 vs 16.5-16.6, 8 rows 16.1-16.4 vs 17.2-17.6, 16 rows 19.6-20.1 vs
/// 20.5-20.6; Llama 3.2 3B 4 rows 8.6-8.7 vs 9.3-9.4; Gemma 2 2B 8 rows 8.4-9.0
/// vs 9.4; 1 and 2 rows and prompts level. A 1,024-row key or value stays
/// below it.
const ROWS_TC_Q4K_LEAST_WEIGHT_ROWS: usize = 2048;

/// The same for a Q6_K weight, whose kernel stages two steps with the next
/// one's copy issued under this one's arithmetic: from 2,048 rows it beat MMQ at
/// 8, 16 and 24 activation rows (0.75-0.85x of its time at 2,048-2,560 rows,
/// within 2% at a 3B's 3,072 × 8,192 at 24), and at 1,536 it took 0.97-1.07x
/// (RTX 3070 Laptop, 2026-11-24, `rowstc_q6k.cu`).
const ROWS_TC_Q6K_LEAST_WEIGHT_ROWS: usize = 2048;

/// Products [`mul_mat_via_rows_tc`] has enqueued in this process.
static ROWS_TC_PRODUCTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// SwarmLLM patch: how many products of a few rows the tensor-core row kernel
/// ([`mul_mat_via_rows_tc`]) has run in this process — the check that it
/// fired, for a test or a bench, never a decision.
pub fn rows_tc_products() -> usize {
    ROWS_TC_PRODUCTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SwarmLLM patch: the bytes a `cp.async` of [`mul_mat_via_rows_tc`]'s Q8_0
/// kernel copies for a weight of `k` columns — 16, 8 or 4, the widest that
/// divides a row's `k / 32 * 34` bytes, so every row starts aligned to it — or
/// `None` where only 2 does (an odd number of k-blocks) or `k` is no whole
/// number of blocks. 16 is `k % 256 == 0`; 8 a Qwen2.5-0.5B's 896 or Gemma 3
/// 1B's 1,152; 4 gpt-oss's 2,880. The last stage then holds the k-blocks left
/// over, a whole number of copies by the same arithmetic. Prior art: llama.cpp
/// reads a Q8_0 row at any `k` through 2-byte-aligned int loads (`get_int_b2`:
/// a block is 34 bytes); a copy is the widest the stride allows here because
/// the copies are the kernel's bandwidth. `SWARMLLM_QMATMUL_ROWS_TC_UNALIGNED=0`
/// keeps 16 alone, as before 2026-11-30 — the A/B in one binary.
pub fn q8_0_rows_tc_copy_bytes(k: usize) -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let unaligned = *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_QMATMUL_ROWS_TC_UNALIGNED").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    });
    if k == 0 || k % 32 != 0 {
        return None;
    }
    let row_bytes = k / 32 * 34;
    let widths: &[usize] = if unaligned { &[16, 8, 4] } else { &[16] };
    widths.iter().copied().find(|w| row_bytes % w == 0)
}

/// SwarmLLM patch: whether a product of `rows` activation rows against a
/// weight of `dtype` with `n` rows and `k` columns goes to
/// [`mul_mat_via_rows_tc`]:
///
/// - a Q8_0 weight, 2-8 rows (one row stays on the vector kernel), whose rows
///   some copy width fits ([`q8_0_rows_tc_copy_bytes`]: `k` a multiple of 64);
///   before 2026-11-30 only a multiple of 256, which left a Qwen2.5-0.5B's
///   896-wide products on the vector kernel and MMQ at ~90-270 GB/s (#525);
/// - a Q4_K weight of at least [`ROWS_TC_Q4K_LEAST_WEIGHT_ROWS`] rows, a Q5_K
///   one of at least [`ROWS_TC_K_LEAST_WEIGHT_ROWS`], or a Q6_K one of at
///   least [`ROWS_TC_Q6K_LEAST_WEIGHT_ROWS`], `k` a multiple of 256 (a stage
///   is whole blocks at 16-byte aligned offsets), 2-24
///   activation rows — past 24 MMQ's tiles have caught up (1.02x of ours on a
///   27B's Q4_K feed-forward up). From 2 rows since 2026-11-30: 2-3 rows had
///   stayed on the vector kernel, a 2024 copy of llama.cpp's `mmvq` that
///   re-unpacks each block per row; the kernel pads them to 8 as it does 4-7.
///   `SWARMLLM_QMATMUL_ROWS_TC_K_FROM=4` restores the old line (the A/B);
///   `SWARMLLM_QMATMUL_ROWS_TC_K_LEAST_ROWS=4096` puts the Q4_K weight line
///   ([`ROWS_TC_Q4K_LEAST_WEIGHT_ROWS`]) back where it was, another A/B.
///   Prior art: llama.cpp now keeps 2-8 rows on a rewritten `mmvq`, tuned per
///   card (`ggml_cuda_should_use_mmvq`); ours is the row kernel already timed
///   against MMQ.
///
/// `SWARMLLM_QMATMUL_ROWS_TC=0` keeps the kernels before all of them (the
/// vector kernel, or MMQ from its few-rows line) and `SWARMLLM_QMATMUL_ROWS_TC_K=0`
/// before the k-quant ones only; `SWARMLLM_QMATMUL_ROWS_TC_K=q4k` (or `q5k`,
/// `q6k`, or a list such as `q4k,q5k`) keeps the row kernel for the types it
/// names alone — the A/B in one binary. The kernels need the int8
/// tensor cores and `cp.async` of compute 8.0 (the release's floor, SwarmLLM
/// `gpu_support`) and are built to a trap below it, so a module whose PTX
/// targets less ([`quantized_ptx_target`]: a build for an older card) never
/// takes them. A pure function of its arguments, the environment and the
/// compiled-in PTX: nothing here touches the driver, so a captured product
/// takes it as an uncaptured one does.
pub fn rows_tc_takes(dtype: GgmlDType, rows: usize, n: usize, k: usize) -> bool {
    static ON: std::sync::OnceLock<(bool, bool, bool, bool, usize, usize)> =
        std::sync::OnceLock::new();
    let (on, q4k_on, q5k_on, q6k_on, k_from, k_least) = *ON.get_or_init(|| {
        let off = |value: Option<&str>| matches!(value, Some("0") | Some("off") | Some("false"));
        let on = !off(std::env::var("SWARMLLM_QMATMUL_ROWS_TC").ok().as_deref())
            && quantized_ptx_target().is_some_and(|sm| sm >= 80);
        // Unset or on: every k-quant; off: none; else the types it names.
        let k = std::env::var("SWARMLLM_QMATMUL_ROWS_TC_K").ok().map(|v| v.to_ascii_lowercase());
        let (q4, q5, q6) = match k.as_deref() {
            None | Some("1") | Some("on") | Some("true") => (true, true, true),
            v if off(v) => (false, false, false),
            Some(list) => (list.contains("q4k"), list.contains("q5k"), list.contains("q6k")),
        };
        // The fewest rows of a k-quant it takes: 2, or what the A/B names.
        let k_from = std::env::var("SWARMLLM_QMATMUL_ROWS_TC_K_FROM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(2, |from| from.clamp(2, 24));
        // The fewest weight rows of a Q4_K it takes: the line, or what the A/B
        // names.
        let k_least = std::env::var("SWARMLLM_QMATMUL_ROWS_TC_K_LEAST_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(ROWS_TC_Q4K_LEAST_WEIGHT_ROWS);
        (on, on && q4, on && q5, on && q6, k_from, k_least)
    });
    if !on || k == 0 {
        return false;
    }
    if dtype == GgmlDType::Q8_0 {
        return (2..=8).contains(&rows) && q8_0_rows_tc_copy_bytes(k).is_some();
    }
    if k % 256 != 0 {
        return false;
    }
    let k_quant =
        |type_on: bool, least: usize| type_on && (k_from..=24).contains(&rows) && n >= least;
    match dtype {
        GgmlDType::Q4K => k_quant(q4k_on, k_least),
        GgmlDType::Q5K => k_quant(q5k_on, ROWS_TC_K_LEAST_WEIGHT_ROWS),
        GgmlDType::Q6K => k_quant(q6k_on, ROWS_TC_Q6K_LEAST_WEIGHT_ROWS),
        _ => false,
    }
}

/// The `.target sm_NN` the quantized kernels' PTX was compiled for (`NN` =
/// major × 10 + minor), read off the module's text; `None` where it names none.
fn quantized_ptx_target() -> Option<u32> {
    let ptx = candle_kernels::QUANTIZED.ptx();
    let at = ptx.find(".target sm_")? + ".target sm_".len();
    let digits: String = ptx[at..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// The warps [`mul_mat_via_rows_tc`] gives each 16 weight rows, from the
/// weight's shape alone, so a product's bits never depend on the card: one
/// where there are 128 or more groups of 16 rows (enough blocks to keep the
/// card's memory busy), else up to three sharing the K stages — a narrow,
/// long weight (an FFN down of 1,024 × 3,584 is 64 groups) left to one warp a
/// group streamed each long row alone at ~150 GB/s (2026-11-24, RTX 3070
/// Laptop: 26.3 µs one warp, 13.7 three). Three keeps the shared memory
/// (3 × 3 stages × 4,352 bytes) under the 48 KB a launch may ask for without
/// raising the kernel's limit — a driver call no capture may see.
fn rows_tc_warps(groups: usize, stages: usize) -> usize {
    if groups >= 128 {
        1
    } else {
        192usize.div_ceil(groups.max(1)).min(3).min(stages).max(1)
    }
}

/// SwarmLLM patch: a product of a few activation rows against a Q8_0, Q4_K,
/// Q5_K or Q6_K weight on the int8 tensor cores near the card's streaming rate
/// (`mul_mat_q8_0_rows_tc`, `mul_mat_q{4,5,6}_k_rows_tc_{8,16,24}`, candle-kernels
/// `quantized.cu`; [`rows_tc_takes`] says when).
///
/// **What it replaced.** At 8 rows llama.cpp's MMQ read a Qwen 3.5 0.8B
/// drafter's weights at 205-250 GB/s and ran a stream-k fixup launch after
/// each product; the vector kernel below MMQ's line read ~214 GB/s at 8 rows
/// (llama.cpp's newer one, measured on the same card). The card streams those
/// bytes once at 290-348 GB/s. Per product at 8 rows (RTX 3070 Laptop, best of
/// three, 2026-11-24; MMQ + fixup from nsys of a captured level → this
/// kernel; the floor of reading the bytes once): `wqkv` 6,144 × 1,024 29.3 →
/// 23.1 (19.1), `wz` 2,048 × 1,024 13.3 → 8.7 (7.2), `ssm_out` 1,024 × 2,048
/// 14.0 → 8.6 (7.2), FFN gate/up 3,584 × 1,024 21.2 → 15.1 (11.7), FFN down
/// 1,024 × 3,584 19.3 → 13.7 (11.7), the 248,320-row head 817 → 767 (725).
///
/// **A Q4_K weight** (2-24 rows, 2,048+ weight rows): MMQ unpacks each tile's
/// nibbles and scales into shared memory before its mma and read a Qwen 3.5
/// 9B's, a 14B's and a 27B's weights at 1.35-2.4x the time of streaming their
/// bytes once. Here the raw blocks are staged and a nibble mask in registers
/// makes each sub-block one mma operand; a block's four warps own 16 weight
/// rows each at the same k and share one copy of the activation's stage. Per
/// product, MMQ → this kernel (the floor of reading the bytes once), µs, RTX
/// 3070 Laptop, one graph-timed bench, 2026-11-24: 9B FFN gate/up 12,288 ×
/// 4,096 at 8 rows 127.4 → 94.5, 16 rows 141.0 → 108.3 (77.7); 9B down
/// 4,096 × 12,288 at 16 rows 145.3 → 101.8, 24 rows 167.8 → 146.1 (77.7);
/// 14B q/o 5,120 × 5,120 at 16 rows 75.8 → 57.2 (41.3); 27B down 5,120 ×
/// 17,408 at 16 rows 240.6 → 158.5 (136.9). At 24 rows a feed-forward up is
/// MMQ's within 2% (9B 148.2 → 150.1, 27B 234.0 → 239.5) and every other
/// shape faster, so a forward of 17-24 rows still gains.
///
/// **A Q5_K weight**, the same kernel with the fifth bit OR'd in from the
/// block's `qh` (a Qwen 3.5's `attn_qkv` and `ssm_out`, a Phi's fused QKV, all
/// of a Q5_K_M file): 0.65-0.98x of MMQ's time on every 4,096+-row weight at 8,
/// 16 and 24 rows, four warps and three stages. At 17-24 rows both types now
/// stage two steps, the next issued before the arithmetic: 1-24% faster at 24
/// rows than three (Q5_K `attn_qkv` 108.4 → 83.2, Q4_K 9B up 108.8 → 94.9;
/// `rowstc_q{4,5}k_early.cu`), whose 54,528 bytes left Q5_K one block a
/// multiprocessor. 9B `attn_qkv` 8,192 × 4,096 at 8 rows 91.3 → 68.4, 16 rows
/// 98.7 → 74.5, 24 rows 103.9 → 102.1 (63.7); `ssm_out` 4,096 × 4,096 at 16
/// rows 54.9 → 37.5 (32.5); a 14B's feed-forward down 5,120 × 13,824 at 24
/// rows 241.1 → 156.4 (132.5); same bench, `rowstc_q5k.cu`.
///
/// **A Q6_K weight** (a Q4_K_M file's feed-forward down in half its layers and
/// its output head; 2,048+ weight rows): its 210-byte blocks are staged as the
/// 16-byte-aligned windows covering them, each 16-value half of a sub-block is
/// one mma with its own scale, two stages with the next copy issued under this
/// one's arithmetic. MMQ → this kernel (floor), µs, same card and day,
/// `rowstc_q6k.cu`: 9B down 4,096 × 12,288 at 8 rows 159.2 → 124.0, 16 rows
/// 172.7 → 142.4, 24 rows 189.9 → 155.2 (113.5); 14B down 5,120 × 13,824 at 16
/// rows 236.8 → 172.6 (158.8); 27B down 5,120 × 17,408 at 16 rows 376.6 →
/// 220.8 (198.9); the 9B's 248,320-row head at 16 rows 2,787 → 2,343 (2,245);
/// Gemma 2 2B down 2,304 × 9,216 at 16 rows 83.9 → 64.8 (48.6).
///
/// Each output is ONE thread's sum over its k-blocks in order (for Q8_0 the
/// warps of a group added in warp order): the same bits every launch,
/// captured or not, and a row's outputs do not depend on how many rows ride
/// with it. Not the bits of MMQ or the vector kernel (another order of the
/// same exact block products): judged against the f64 product of the same
/// quantized weight.
fn mul_mat_via_rows_tc(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    y: &CudaView<f32>,
    x_rows: usize,
    k: usize,
    rows: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let data_elems = data.len / dtype.type_size() * dtype.block_size();
    if data_elems < x_rows * k {
        crate::bail!("unexpected lhs size {data_elems}, {x_rows} {k}")
    }
    if y.len() != k * rows || !rows_tc_takes(dtype, rows, x_rows, k) {
        crate::bail!("rows-tc: {rows} rows of {k} (y {}) are not its shape", y.len())
    }
    if matches!(dtype, GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K) {
        return mul_mat_k_quant_via_rows_tc(data, dtype, y, x_rows, k, rows, dev);
    }
    let blocks = k / 32;
    // `quantize_q8_1_rows_tc` writes every byte: 8 rows a block (zeros past
    // `rows`), then every row's scale.
    let act: std::sync::Arc<CudaSlice<u8>> = match shared_take(k, rows, ROWS_TC_LAYOUT) {
        Some(existing) => existing,
        None => {
            let buf = dev.alloc_fully_overwritten::<u8>(blocks * 288)?;
            let func = dev.get_or_load_func("quantize_q8_1_rows_tc", &candle_kernels::QUANTIZED)?;
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (WARP_SIZE as u32, 8, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = func.builder();
            builder.arg(y);
            builder.arg(&buf);
            barg!(builder, k as i32, rows as i32);
            unsafe { builder.launch(cfg) }.w()?;
            let buf = std::sync::Arc::new(buf);
            shared_put(k, rows, ROWS_TC_LAYOUT, &buf);
            buf
        }
    };
    let groups = x_rows.div_ceil(16);
    // A stage is 8 k-blocks; the last holds what is left (K % 256 != 0).
    let warps = rows_tc_warps(groups, blocks.div_ceil(8));
    let kernel = match q8_0_rows_tc_copy_bytes(k) {
        Some(16) => "mul_mat_q8_0_rows_tc",
        Some(8) => "mul_mat_q8_0_rows_tc_a8",
        Some(4) => "mul_mat_q8_0_rows_tc_a4",
        other => crate::bail!("rows-tc: no copy width for {k} columns ({other:?})"),
    };
    // Every element is assigned once: each group's rows < x_rows, each
    // activation row < rows.
    let dst = dev.alloc_fully_overwritten::<f32>(x_rows * rows)?;
    let func = dev.get_or_load_func(kernel, &candle_kernels::QUANTIZED)?;
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (groups as u32, 1, 1),
        block_dim: (WARP_SIZE as u32, warps as u32, 1),
        shared_mem_bytes: (warps * 3 * 16 * 8 * 34) as u32,
    };
    let mut builder = func.builder();
    builder.arg(&data.inner);
    builder.arg(&*act);
    builder.arg(&dst);
    barg!(builder, k as i32, x_rows as i32, rows as i32);
    unsafe { builder.launch(cfg) }.w()?;
    ROWS_TC_PRODUCTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

/// [`mul_mat_via_rows_tc`]'s k-quant half: the activation quantized to 8, 16 or
/// 24 rows (zeros past `rows`) by `quantize_q8_1_rows_k`, then ONE launch of
/// the kernel of that type and width, 64 weight rows a block.
fn mul_mat_k_quant_via_rows_tc(
    data: &PaddedCudaSlice,
    dtype: GgmlDType,
    y: &CudaView<f32>,
    x_rows: usize,
    k: usize,
    rows: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let blocks = k / 32;
    let tiles = rows.div_ceil(8);
    let width = 8 * tiles;
    // `quantize_q8_1_rows_k` writes every byte: each k-block's 32 bytes of
    // every one of `width` rows, then every row's (scale, sum).
    let act: std::sync::Arc<CudaSlice<u8>> = match shared_take(k, rows, ROWS_TC_K_LAYOUT) {
        Some(existing) => existing,
        None => {
            let buf = dev.alloc_fully_overwritten::<u8>(blocks * 36 * width)?;
            let func = dev.get_or_load_func("quantize_q8_1_rows_k", &candle_kernels::QUANTIZED)?;
            let cfg = cudarc::driver::LaunchConfig {
                grid_dim: (blocks as u32, tiles as u32, 1),
                block_dim: (WARP_SIZE as u32, 8, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = func.builder();
            builder.arg(y);
            builder.arg(&buf);
            barg!(builder, k as i32, rows as i32);
            unsafe { builder.launch(cfg) }.w()?;
            let buf = std::sync::Arc::new(buf);
            shared_put(k, rows, ROWS_TC_K_LAYOUT, &buf);
            buf
        }
    };
    // Every element is assigned once: each block's rows < x_rows, each
    // activation row < rows.
    let dst = dev.alloc_fully_overwritten::<f32>(x_rows * rows)?;
    // (kernel, bytes a weight row's stage takes, stages) — the kernels' own
    // STAGES: Q6_K two at every width, Q4_K / Q5_K three at 8 and 16 rows and
    // two at 24.
    let (name, slot_bytes, stages) = match (dtype, tiles) {
        (GgmlDType::Q6K, 1) => ("mul_mat_q6_k_rows_tc_8", 224, 2),
        (GgmlDType::Q6K, 2) => ("mul_mat_q6_k_rows_tc_16", 224, 2),
        (GgmlDType::Q6K, _) => ("mul_mat_q6_k_rows_tc_24", 224, 2),
        (GgmlDType::Q5K, 1) => ("mul_mat_q5_k_rows_tc_8", 176, 3),
        (GgmlDType::Q5K, 2) => ("mul_mat_q5_k_rows_tc_16", 176, 3),
        (GgmlDType::Q5K, _) => ("mul_mat_q5_k_rows_tc_24", 176, 2),
        (_, 1) => ("mul_mat_q4_k_rows_tc_8", 144, 3),
        (_, 2) => ("mul_mat_q4_k_rows_tc_16", 144, 3),
        _ => ("mul_mat_q4_k_rows_tc_24", 144, 2),
    };
    let func = dev.get_or_load_func(name, &candle_kernels::QUANTIZED)?;
    // Each stage holds four warps' 16 rows and the activation's 8 k-blocks (36
    // bytes a row): at most Q5_K's 47,616 bytes at 16 rows, under the 48 KB any
    // launch may ask for, so no launch raises the kernel's limit (a driver call
    // MMQ's few-rows rule keeps off a capturing thread, gotcha #841's class).
    // A layout past it would be refused at launch: say so here instead.
    let shared = stages * (4 * 16 * slot_bytes + 288 * width);
    if shared > 48 * 1024 {
        crate::bail!("rows-tc: {name} would ask {shared} bytes of shared memory, past the 48 KB a launch may")
    }
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (x_rows.div_ceil(64) as u32, 1, 1),
        block_dim: (WARP_SIZE as u32, 4, 1),
        shared_mem_bytes: shared as u32,
    };
    let mut builder = func.builder();
    builder.arg(&data.inner);
    builder.arg(&*act);
    builder.arg(&dst);
    barg!(builder, k as i32, x_rows as i32, rows as i32);
    unsafe { builder.launch(cfg) }.w()?;
    ROWS_TC_PRODUCTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

#[allow(clippy::too_many_arguments)]
fn mul_mat_via_q8_1(
    data: &PaddedCudaSlice,
    y: &CudaView<f32>,
    dtype: GgmlDType,
    x_rows: usize,
    x_cols: usize,
    y_rows: usize,
    y_cols: usize,
    dev: &CudaDevice,
) -> Result<CudaStorage> {
    let data_elems = data.len / dtype.type_size() * dtype.block_size();
    if data_elems < x_rows * x_cols {
        crate::bail!("unexpected lhs size {}, {x_rows} {x_cols}", data_elems)
    }
    if y.len() != y_rows * y_cols {
        crate::bail!("unexpected y size {}, {y_rows} {y_cols}", y.len())
    }
    if x_cols != y_rows {
        crate::bail!("unexpected x/y size {x_rows} {x_cols} {y_rows} {y_cols}")
    }
    let k = x_cols;
    // Start by quantizing y
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let y_size_in_bytes =
        k_padded * y_cols * GgmlDType::Q8_1.type_size() / GgmlDType::Q8_1.block_size();
    // SwarmLLM patch: uninitialized, and shared across the group — same kernel
    // and the same reasoning as the `mul_mat_vec_q8_1` path above.
    //
    // ⚠ **This path had to be fixed too, and nearly was not.** Sharing landed
    // on the vec path first, and a prefill still showed 7.05 `quantize_q8_1`
    // launches per layer where decode showed 4.05 — because a prompt takes the
    // MMQ kernel and not the vec one. That is
    // `.claude/rules/architecture.md` § "One invariant, N paths", this
    // project's most-repeated defect, and only the per-kernel measurement
    // caught it.
    //
    // It matters MORE here than at decode: the redundant quantization covers
    // every row of the prompt chunk rather than one position, so it is real
    // work and not a bare submission. It pays into time-to-first-token.
    let y_q8_1: std::sync::Arc<CudaSlice<u8>> = match shared_take(k, y_cols, Q8_1_ROWS) {
        Some(existing) => existing,
        None => {
            let mut buf = dev.alloc_fully_overwritten::<u8>(y_size_in_bytes)?;
            quantize_q8_1(y, &mut buf, k, y_cols, dev)?;
            let buf = std::sync::Arc::new(buf);
            shared_put(k, y_cols, Q8_1_ROWS, &buf);
            buf
        }
    };

    let (kernel_name, mmq_x, mmq_y) = match dtype {
        GgmlDType::Q4_0 => ("mul_mat_q4_0", 64, 128),
        GgmlDType::Q4_1 => ("mul_mat_q4_1", 64, 128),
        GgmlDType::Q5_0 => ("mul_mat_q5_0", 128, 64),
        GgmlDType::Q5_1 => ("mul_mat_q5_1", 128, 64),
        GgmlDType::Q8_0 => ("mul_mat_q8_0", 128, 64),
        GgmlDType::Q2K => ("mul_mat_q2_K", 64, 128),
        GgmlDType::Q3K => ("mul_mat_q3_K", 128, 128),
        GgmlDType::Q4K => ("mul_mat_q4_K", 64, 128),
        GgmlDType::Q5K => ("mul_mat_q5_K", 64, 128),
        GgmlDType::Q6K => ("mul_mat_q6_K", 64, 64),
        _ => crate::bail!("unsupported dtype for quantized matmul {dtype:?}"),
    };
    let func = dev.get_or_load_func(kernel_name, &candle_kernels::QUANTIZED)?;
    // SwarmLLM patch: uninitialized. The MMQ epilogue assigns
    // `dst[col_dst*nrows_dst + row_dst]` for every in-range element, skipping
    // only what is out of range (`col_dst >= ncols_dst` returns,
    // `row_dst >= nrows_dst` continues), and the grid is `ceil_div` of both
    // dimensions, so each in-range element is covered exactly once.
    let dst = dev.alloc_fully_overwritten::<f32>(x_rows * y_cols)?;
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (
            ceil_div(x_rows, mmq_y) as u32,
            ceil_div(y_cols, mmq_x) as u32,
            1,
        ),
        block_dim: (WARP_SIZE as u32, 4, 1),
        shared_mem_bytes: 0,
    };

    let mut builder = func.builder();
    builder.arg(/* vx */ &data.inner);
    builder.arg(/* vy */ &*y_q8_1);
    builder.arg(/* dst */ &dst);
    barg!(
        builder,
        /* ncols_x */ x_cols as i32,
        /* nrows_x */ x_rows as i32,
        /* ncols_y */ y_cols as i32,
        /* nrows_y */ k_padded as i32,
        /* nrows_dst */ x_rows as i32
    );
    unsafe { builder.launch(cfg) }.w()?;
    Ok(CudaStorage::wrap_cuda_slice(dst, dev.clone()))
}

#[allow(clippy::too_many_arguments)]
fn indexed_moe_forward_fused_q8_1_input(
    weight: &CudaView<u8>,
    w_shape: &crate::Shape, //[num_experts, n, k]
    w_dtype: GgmlDType,
    input: &CudaSlice<f32>,
    in_shape: &crate::Shape, //[batch, topk or 1, k]
    ids: &CudaView<u32>,
    idx_shape: &crate::Shape, //[batch, topk]
    dev: &CudaDevice,
) -> Result<(CudaStorage, crate::Shape)> {
    let (_, n, k) = w_shape.dims3()?;
    let batch = in_shape.dims()[0];
    let input_dim1 = in_shape.dims()[1];

    let topk = idx_shape.dims()[1];
    assert!(batch == idx_shape.dims()[0], "batch dim not match!");

    // Quantize input into q8_1.
    let total_rows = batch * input_dim1;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    // Get Q8_1 metadata.
    let q8_1_block_size = GgmlDType::Q8_1.block_size();
    let q8_1_type_size = GgmlDType::Q8_1.type_size();

    // Calculate the size of the output buffer in bytes.
    let num_blocks_per_row = k_padded / q8_1_block_size;
    let dst_row_size_bytes = num_blocks_per_row * q8_1_type_size;
    let y_size_in_bytes = total_rows * dst_row_size_bytes;
    // SwarmLLM patch: uninitialized — `quantize_q8_1` overwrites all of it,
    // as above. The `out` buffer below is deliberately left zeroed: the
    // `indexed_moe_forward_*` kernels' coverage of it has not been read, and
    // an unverified partial write would leak garbage into a reply.
    let mut input_quant = dev.alloc_fully_overwritten::<u8>(y_size_in_bytes)?;

    let input_view = input.slice(0..);
    quantize_q8_1(&input_view, &mut input_quant, k, total_rows, dev)?;

    // output buffer
    let outsize = batch * topk * n;
    let out = dev.alloc_zeros::<f32>(outsize)?;

    let kernel_name = match w_dtype {
        GgmlDType::Q2K => "indexed_moe_forward_q2k_q8_1",
        GgmlDType::Q3K => "indexed_moe_forward_q3k_q8_1",
        GgmlDType::Q4K => "indexed_moe_forward_q4k_q8_1",
        GgmlDType::Q5K => "indexed_moe_forward_q5k_q8_1",
        GgmlDType::Q6K => "indexed_moe_forward_q6k_q8_1",
        GgmlDType::Q8_0 => "indexed_moe_forward_q8_0_q8_1",
        _ => crate::bail!("unsupported dtype for indexed_moe_forward {w_dtype:?}"),
    };
    let func = dev.get_or_load_func(kernel_name, &candle_kernels::QUANTIZED)?;
    let (nblocks, nwarps) = (n as u32, 4);
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (nblocks, batch as u32, topk as u32),
        block_dim: (WARP_SIZE as u32, nwarps, 1),
        shared_mem_bytes: 0,
    };

    let mut builder = func.builder();
    builder.arg(weight);
    builder.arg(&input_quant);
    builder.arg(ids);
    builder.arg(&out);

    barg!(
        builder,
        n as i32,
        k as i32,
        batch as i32,
        topk as i32,
        k_padded as i32,
        input_dim1 as i32
    );
    unsafe { builder.launch(cfg) }.w()?;

    let mut out_shape = in_shape.dims().to_vec();
    out_shape.pop();
    out_shape.push(n);
    out_shape[1] = topk;
    Ok((
        CudaStorage::wrap_cuda_slice(out, dev.clone()),
        out_shape.into(),
    ))
}

impl QCudaStorage {
    pub fn indexed_moe_forward(
        &self,
        self_shape: &crate::Shape, //[num_experts, n, k]
        input: &CudaStorage,       //[batch, topk or 1, k]
        input_l: &crate::Layout,
        ids: &CudaStorage, //[batch, topk]
        ids_l: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        if matches!(
            self.dtype(),
            GgmlDType::Q8_0
                | GgmlDType::Q2K
                | GgmlDType::Q3K
                | GgmlDType::Q4K
                | GgmlDType::Q5K
                | GgmlDType::Q6K
        ) {
            let input_storage = input.as_cuda_slice::<f32>()?;
            let ids_storage = ids.as_cuda_slice::<u32>()?;
            indexed_moe_forward_fused_q8_1_input(
                &self.data.inner.slice(0..),
                self_shape, //[num_experts, n, k]
                self.dtype(),
                input_storage,
                input_l.shape(), //[batch, topk or 1, k]
                &ids_storage.slice(0..),
                ids_l.shape(), //[batch, topk]
                &self.device,
            )
        } else {
            crate::bail!(
                "The given quantized dtype {:?} is not supported for indexed_moe_forward!",
                self.dtype()
            );
        }
    }

    pub fn zeros(device: &CudaDevice, el_count: usize, dtype: GgmlDType) -> Result<Self> {
        let size_in_bytes = ceil_div(el_count, dtype.block_size()) * dtype.type_size();
        let padded_size_in_bytes =
            ceil_div(el_count + MATRIX_ROW_PADDING, dtype.block_size()) * dtype.type_size();
        let inner = device.alloc_zeros::<u8>(padded_size_in_bytes)?;
        Ok(QCudaStorage {
            data: PaddedCudaSlice {
                inner,
                len: size_in_bytes,
            },
            device: device.clone(),
            dtype,
            accumulate_f32: false,
        })
    }

    /// Keep this weight's products in f32 on the f16 cuBLAS path (llama.cpp's
    /// `ggml_prec_set_acc(.., GGML_PREC_F32)`), for the weights an
    /// architecture's numbers do not survive an f16 accumulator in.
    pub fn accumulate_in_f32(&mut self) {
        self.accumulate_f32 = true;
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<CudaStorage> {
        fn deq<T: GgmlType>(buffer: &[u8], n: usize, dst: &mut [f32]) {
            let slice = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const T, n) };
            let vec = slice.to_vec();
            T::to_float(&vec, dst)
        }

        if has_dequantize_kernel(self.dtype) {
            return dequantize_f32(&self.data, self.dtype, elem_count, self.device());
        }
        // Run the dequantization on cpu.

        let buffer = self
            .device
            .clone_dtoh(&self.data.inner.slice(..self.data.len))?;
        let mut out = vec![0.0; elem_count];
        let block_len = elem_count / self.dtype.block_size();
        match self.dtype {
            GgmlDType::F32 => deq::<f32>(&buffer, block_len, &mut out),
            GgmlDType::F16 => deq::<half::f16>(&buffer, block_len, &mut out),
            GgmlDType::BF16 => deq::<half::bf16>(&buffer, block_len, &mut out),
            GgmlDType::Q4_0 => deq::<crate::quantized::BlockQ4_0>(&buffer, block_len, &mut out),
            GgmlDType::Q4_1 => deq::<crate::quantized::BlockQ4_1>(&buffer, block_len, &mut out),
            GgmlDType::Q5_0 => deq::<crate::quantized::BlockQ5_0>(&buffer, block_len, &mut out),
            GgmlDType::Q5_1 => deq::<crate::quantized::BlockQ5_1>(&buffer, block_len, &mut out),
            GgmlDType::Q8_0 => deq::<crate::quantized::BlockQ8_0>(&buffer, block_len, &mut out),
            GgmlDType::Q8_1 => deq::<crate::quantized::BlockQ8_1>(&buffer, block_len, &mut out),
            GgmlDType::Q2K => deq::<crate::quantized::BlockQ2K>(&buffer, block_len, &mut out),
            GgmlDType::Q3K => deq::<crate::quantized::BlockQ3K>(&buffer, block_len, &mut out),
            GgmlDType::Q4K => deq::<crate::quantized::BlockQ4K>(&buffer, block_len, &mut out),
            GgmlDType::Q5K => deq::<crate::quantized::BlockQ5K>(&buffer, block_len, &mut out),
            GgmlDType::Q6K => deq::<crate::quantized::BlockQ6K>(&buffer, block_len, &mut out),
            GgmlDType::Q8K => deq::<crate::quantized::BlockQ8K>(&buffer, block_len, &mut out),
            GgmlDType::Mxfp4 => {
                deq::<crate::quantized::BlockMxfp4>(&buffer, block_len, &mut out)
            }
            GgmlDType::Nvfp4 => {
                deq::<crate::quantized::BlockNvfp4>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq4Nl => {
                deq::<crate::quantized::BlockIq4Nl>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq4Xs => {
                deq::<crate::quantized::BlockIq4Xs>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq2Xxs => {
                deq::<crate::quantized::BlockIq2Xxs>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq2Xs => {
                deq::<crate::quantized::BlockIq2Xs>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq2S => {
                deq::<crate::quantized::BlockIq2S>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq3Xxs => {
                deq::<crate::quantized::BlockIq3Xxs>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq3S => {
                deq::<crate::quantized::BlockIq3S>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq1S => {
                deq::<crate::quantized::BlockIq1S>(&buffer, block_len, &mut out)
            }
            GgmlDType::Iq1M => {
                deq::<crate::quantized::BlockIq1M>(&buffer, block_len, &mut out)
            }
            GgmlDType::Q2_0 => {
                deq::<crate::quantized::BlockQ2_0>(&buffer, block_len, &mut out)
            }
            GgmlDType::Pq2_0 => {
                deq::<crate::quantized::BlockPq2_0>(&buffer, block_len, &mut out)
            }
            GgmlDType::Ptq1_0 => {
                deq::<crate::quantized::BlockPtq1_0>(&buffer, block_len, &mut out)
            }
        }

        self.device
            .storage_from_cpu_storage(&crate::CpuStorage::F32(out))
    }

    pub fn dequantize_f16(&self, elem_count: usize) -> Result<CudaStorage> {
        if has_dequantize_kernel(self.dtype) {
            return dequantize_f16(&self.data, self.dtype, elem_count, self.device());
        }
        // SwarmLLM patch: an unquantized GGUF (F16 / BF16 / F32) has no
        // dequantize kernel, and this entry point used to `bail!` on it while
        // its `dequantize` sibling quietly fell back to the host. Nothing
        // upstream of here knows the difference, so the model LOADED on a CUDA
        // node and then failed every single request with "unsupported dtype
        // for dequantize F16" — while the same file served correctly on CPU.
        //
        // Go through the sibling (which owns the host fallback) and cast on
        // the device, so there is exactly one place that knows how to handle a
        // kernel-less dtype. This costs a transient f32 buffer, which is
        // acceptable for what is a one-shot load-time conversion.
        let storage = self.dequantize(elem_count)?;
        storage.to_dtype(&crate::Layout::contiguous(elem_count), crate::DType::F16)
    }

    /// SwarmLLM patch: gather whole rows out of this quantized buffer, on the
    /// device, returning a new quantized buffer holding just those rows.
    ///
    /// **Why this has to exist here.** An embedding lookup reads at most
    /// `seq_len` rows of a table that can be a gigabyte dequantized, so the
    /// table is better kept quantized and read a row at a time. On CPU that
    /// needs no new API — `QTensor::data()` is a zero-copy borrow, so the rows
    /// can be sliced out and handed back through `QStorage::from_data`. On CUDA
    /// `data()` copies the WHOLE table device-to-host, so the same approach
    /// would move a gigabyte across PCIe on every decoded token. llama.cpp hit
    /// exactly that shape: with the lookup off-device a Qwen3-1.7B decoded at
    /// 6.18 ms/token against 1.72 once `k_get_rows_kq` existed.
    ///
    /// It needs no new kernel. Rows are contiguous and block-aligned, the
    /// buffer is a flat `CudaSlice<u8>` whose padding is only ever TRAILING, so
    /// gathering rows is `index_select` over a `[vocab, row_bytes]` view of the
    /// bytes — and `is_u32_u8` is already instantiated in `candle-kernels`.
    ///
    /// `row_bytes` must be `hidden / block_size * type_size`; the caller owns
    /// that arithmetic because it also owns the block-alignment check that makes
    /// a row addressable at all.
    pub fn gather_rows(
        &self,
        ids: &cudarc::driver::CudaSlice<u32>,
        n_ids: usize,
        vocab: usize,
        row_bytes: usize,
    ) -> Result<Self> {
        if row_bytes == 0 {
            crate::bail!("gather_rows: row_bytes must be non-zero")
        }
        if self.data.len < vocab * row_bytes {
            crate::bail!(
                "gather_rows: buffer holds {} bytes, {vocab} rows of {row_bytes} need {}",
                self.data.len,
                vocab * row_bytes
            )
        }
        let dev = &self.device;
        let out_bytes = n_ids * row_bytes;
        // Same trailing padding every quantized buffer here carries, so the
        // result can be fed to the dequantize kernels unchanged.
        let padded_len = out_bytes + MATRIX_ROW_PADDING * self.dtype.type_size()
            / self.dtype.block_size();
        let out = unsafe { dev.alloc::<u8>(padded_len)? };

        // `index_select` over the bytes: one "element" is one byte, the
        // selected dimension is the row, and `right_size` is the row width.
        //
        // No layout is uploaded. The kernel reads `info` for one thing — is
        // the SOURCE contiguous? — and with zero dims `is_contiguous` answers
        // yes without a read, which is true: the source is a flat run of
        // bytes. The `[n_ids] / [1]` layout this passed before was contiguous
        // too, so every lookup takes the same branch as before. The upload was
        // a host→device copy on every decoded token, and a copy inside a CUDA
        // graph capture is replayed from a freed host address (see
        // `cuda_backend::device::HTOD_COPIES`).
        let func = dev.get_or_load_func("is_u32_u8", &candle_kernels::INDEXING)?;
        let cfg = cudarc::driver::LaunchConfig::for_num_elems(out_bytes as u32);
        let src = self.data.inner.slice(..self.data.len);
        let mut builder = func.builder();
        barg!(builder, out_bytes);
        barg!(builder, 0usize); // num_dims
        barg!(builder, 0u64); // info: a null `const size_t*`, never read with zero dims
        builder.arg(ids);
        builder.arg(&src);
        builder.arg(&out);
        barg!(builder, 1usize); // left_size — nothing left of the row dimension
        barg!(builder, vocab); // src_dim_size
        barg!(builder, n_ids); // ids_dim_size
        barg!(builder, row_bytes); // right_size — bytes per row
        unsafe { builder.launch(cfg) }.w()?;

        Ok(Self {
            data: PaddedCudaSlice {
                inner: out,
                len: out_bytes,
            },
            dtype: self.dtype,
            device: dev.clone(),
            // Rows of this weight keep its precision rule.
            accumulate_f32: self.accumulate_f32,
        })
    }

    /// SwarmLLM patch: `QTensor::rows_joined` on the card — the parts' bytes
    /// one after another in ONE new buffer, copied device to device on the
    /// device's stream, padded as [`load_quantized`] pads (zeroed: a kernel
    /// reading past the last row reads zeros). Every part of one type and
    /// precision rule; the caller checked the shapes.
    pub fn rows_joined(parts: &[&Self]) -> Result<Self> {
        let Some(first) = parts.first() else {
            crate::bail!("rows_joined: no parts")
        };
        let (dtype, dev) = (first.dtype, first.device.clone());
        if parts
            .iter()
            .any(|p| p.dtype != dtype || p.accumulate_f32 != first.accumulate_f32)
        {
            crate::bail!("rows_joined: parts of different types or precision rules")
        }
        let len: usize = parts.iter().map(|p| p.data.len).sum();
        let padded_len = len + MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
        let mut inner = dev.alloc_zeros::<u8>(padded_len)?;
        let mut at = 0;
        for p in parts {
            dev.memcpy_dtod(
                &p.data.inner.slice(..p.data.len),
                &mut inner.slice_mut(at..at + p.data.len),
            )?;
            at += p.data.len;
        }
        Ok(Self {
            data: PaddedCudaSlice { inner, len },
            dtype,
            device: dev,
            accumulate_f32: first.accumulate_f32,
        })
    }

    pub fn quantize(&mut self, src: &CudaStorage) -> Result<()> {
        // Run the quantization on cpu.
        let src = match &src.slice {
            crate::cuda_backend::CudaStorageSlice::F32(data) => self.device.clone_dtoh(data)?,
            _ => crate::bail!("only f32 can be quantized"),
        };
        let src_len = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(src_len, self.dtype)?;
        qcpu_storage.quantize(&src)?;
        let data = qcpu_storage.data()?;
        let padded_len =
            data.len() + MATRIX_ROW_PADDING * self.dtype.type_size() / self.dtype.block_size();
        // SwarmLLM patch: the padding ZEROED, as llama.cpp's
        // `ggml_backend_cuda_buffer_init_tensor` does "to avoid possible NaN
        // values": MMQ reads a row's last k-tile past its end, and a padding
        // block's scale left from earlier memory (the pool keeps what it
        // frees) times a zero activation is NaN in the weight's LAST output
        // (2026-11-30, `a_few_rows_product_takes_mmq_inside_a_capture` after
        // other card tests). Every load path already allocates zeroed.
        let mut inner = self.device.alloc_zeros::<u8>(padded_len)?;
        self.device
            .memcpy_htod(&*data, &mut inner.slice_mut(..data.len()))?;
        self.data = PaddedCudaSlice {
            inner,
            len: data.len(),
        };
        Ok(())
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &CudaStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Run the quantization on cpu.
        let src = match &src.slice {
            crate::cuda_backend::CudaStorageSlice::F32(data) => self.device.clone_dtoh(data)?,
            _ => crate::bail!("only f32 can be quantized"),
        };
        let src_len = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(src_len, self.dtype)?;
        qcpu_storage.quantize_imatrix(&src, imatrix_weights, n_per_row)?;
        let data = qcpu_storage.data()?;
        let padded_len =
            data.len() + MATRIX_ROW_PADDING * self.dtype.type_size() / self.dtype.block_size();
        // SwarmLLM patch: the padding ZEROED, as in `quantize` above.
        let mut inner = self.device.alloc_zeros::<u8>(padded_len)?;
        self.device
            .memcpy_htod(&*data, &mut inner.slice_mut(..data.len()))?;
        self.data = PaddedCudaSlice {
            inner,
            len: data.len(),
        };
        Ok(())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &crate::CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Run the quantization on cpu.
        let src_len = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(src_len, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
        } else {
            unreachable!()
        }

        let data = qcpu_storage.data()?;
        let padded_len =
            data.len() + MATRIX_ROW_PADDING * self.dtype.type_size() / self.dtype.block_size();
        // SwarmLLM patch: the padding ZEROED, as in `quantize` above.
        let mut inner = self.device.alloc_zeros::<u8>(padded_len)?;
        self.device
            .memcpy_htod(&*data, &mut inner.slice_mut(..data.len()))?;
        self.data = PaddedCudaSlice {
            inner,
            len: data.len(),
        };
        Ok(())
    }

    pub fn quantize_onto(&mut self, src: &crate::CpuStorage) -> Result<()> {
        // Run the quantization on cpu.
        let src_len = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(src_len, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float(src.as_slice::<f32>()?);
        } else {
            unreachable!()
        }

        let data = qcpu_storage.data()?;
        let padded_len =
            data.len() + MATRIX_ROW_PADDING * self.dtype.type_size() / self.dtype.block_size();
        // SwarmLLM patch: the padding ZEROED, as in `quantize` above.
        let mut inner = self.device.alloc_zeros::<u8>(padded_len)?;
        self.device
            .memcpy_htod(&*data, &mut inner.slice_mut(..data.len()))?;
        self.data = PaddedCudaSlice {
            inner,
            len: data.len(),
        };
        Ok(())
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.data.len
    }

    pub fn fwd(
        &self,
        self_shape: &crate::Shape,
        storage: &CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        let max_bm = if FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed) {
            1
        } else {
            8
        };
        let rows = match layout.shape().dims() {
            [b, m, _k] => b * m,
            [b, _k] => *b,
            _ => usize::MAX,
        };
        // SwarmLLM patch: 2-8 rows of a Q8_0 weight and 2-24 of a large Q4_K,
        // Q5_K or Q6_K one go to the tensor-core row kernels ([`rows_tc_takes`]),
        // ahead of both the vector kernel and MMQ. The 16-byte alignment is
        // the kernels' cp.async (Q6_K's windows are aligned off the start).
        if let Ok((n, k)) = self_shape.dims2() {
            if max_bm == 8 && rows_tc_takes(self.dtype, rows, n, k) && self.data.starts_aligned_to(16) {
                let src = storage.as_cuda_slice::<f32>()?;
                let src = match layout.contiguous_offsets() {
                    Some((o1, o2)) => src.slice(o1..o2),
                    None => Err(crate::Error::RequiresContiguous {
                        op: "quantized-matmul",
                    }
                    .bt())?,
                };
                let out = mul_mat_via_rows_tc(&self.data, self.dtype, &src, n, k, rows, self.device())?;
                let mut out_shape = layout.shape().dims().to_vec();
                out_shape.pop();
                out_shape.push(n);
                return Ok((out, out_shape.into()));
            }
        }
        // SwarmLLM patch: a type with no dequantize kernel (an unquantized
        // F16 / BF16 / F32 copy) never reaches the vector or MMQ kernels, which
        // would refuse it: `dequantize_matmul` multiplies its dequantized weight.
        let use_vec_kernel = has_dequantize_kernel(self.dtype)
            && rows <= max_bm
            && !mmq_takes_few_rows(self.device(), self.dtype, rows, self.data.len);
        if use_vec_kernel {
            self.dequantize_matmul_vec(self_shape, storage, layout)
        } else {
            self.dequantize_matmul(self_shape, storage, layout)
        }
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.data.len];
        self.device
            .memcpy_dtoh(&self.data.inner.slice(..self.data.len), &mut out)?;
        Ok(out)
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        use cudarc::driver::DevicePtr;
        Ok(self.data.inner.device_ptr(self.data.inner.stream()).0 as *const u8)
    }
}

impl QCudaStorage {
    fn dequantize_matmul_vec(
        &self,
        self_shape: &crate::Shape,
        rhs: &CudaStorage,
        rhs_l: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        let (nrows, ncols) = self_shape.dims2()?;
        let rhs = rhs.as_cuda_slice::<f32>()?;
        let rhs = match rhs_l.contiguous_offsets() {
            Some((o1, o2)) => rhs.slice(o1..o2),
            None => Err(crate::Error::RequiresContiguous { op: "dmmv" }.bt())?,
        };
        let (b_size, k) = match rhs_l.shape().dims() {
            [b, m, k] => (b * m, *k),
            [b, k] => (*b, *k),
            _ => crate::bail!("unexpected rhs shape in dmmv {:?}", rhs_l.shape()),
        };
        if ncols != k {
            crate::bail!("mismatch on matmul dim {self_shape:?} {:?}", rhs_l.shape())
        }

        let out = if FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed) {
            dequantize_mul_mat_vec(&self.data, &rhs, self.dtype, ncols, nrows, self.device())?
        } else {
            mul_mat_vec_via_q8_1(
                &self.data,
                &rhs,
                self.dtype,
                ncols,
                nrows,
                b_size,
                self.device(),
            )?
        };
        let mut out_shape = rhs_l.shape().dims().to_vec();
        out_shape.pop();
        out_shape.push(nrows);
        Ok((out, out_shape.into()))
    }

    fn dequantize_matmul(
        &self,
        self_shape: &crate::Shape,
        storage: &CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        use crate::backend::BackendStorage;
        let (n, k) = self_shape.dims2()?;
        let (b, m, k2) = match layout.shape().dims() {
            &[b, m, k2] => (b, m, k2),
            &[m, k2] => (1, m, k2),
            s => crate::bail!("unexpected shape for input {s:?}"),
        };
        if k2 != k {
            crate::bail!("mismatch on matmul dim {self_shape:?} {:?}", layout.shape())
        }

        let out = if FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed)
            || !has_dequantize_kernel(self.dtype)
        {
            let data_f32 = self.dequantize(n * k)?;
            let rhs_l = crate::Layout::new((k, n).into(), vec![1, k], 0).broadcast_as((b, k, n))?;
            storage.matmul(&data_f32, (b, m, n, k), layout, &rhs_l)?
        } else {
            let storage = storage.as_cuda_slice::<f32>()?;
            let storage = match layout.contiguous_offsets() {
                Some((o1, o2)) => storage.slice(o1..o2),
                None => Err(crate::Error::RequiresContiguous {
                    op: "quantized-matmul",
                }
                .bt())?,
            };
            // SwarmLLM patch: llama.cpp's tensor-core MMQ first, where it runs
            // ([`mmq_mma_layout`]); a refused or failed launch turns it off and
            // falls through to the old kernels for this and every later call,
            // a call that found no card memory for its buffers only for itself
            // ([`MmqFailure`]).
            let mma = match mmq_mma_layout(self.device(), self.dtype, b * m) {
                Some(layout) => match mul_mat_via_mmq_mma(
                    &self.data,
                    &storage,
                    self.dtype,
                    layout,
                    /* x_rows */ n,
                    /* x_cols */ k,
                    /* y_cols */ b * m,
                    self.device(),
                ) {
                    Ok(out) => Some(out),
                    Err(MmqFailure::NoRoom(e)) => {
                        if MMQ_MMA_NO_ROOM.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0
                        {
                            eprintln!(
                                "llama.cpp MMQ found no card memory for one product; the older \
                                 kernels ran it and MMQ stays on: {e}"
                            );
                        }
                        None
                    }
                    Err(MmqFailure::Refused(e)) => {
                        if !MMQ_MMA_FAILED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!(
                                "llama.cpp MMQ unavailable, using the older kernels from now on: {e}"
                            );
                        }
                        None
                    }
                },
                None => None,
            };
            // SwarmLLM patch: candle's old dp4a MMQ has no kernel for the types this
            // fork added, so where llama.cpp's MMQ did not run (a card without int8
            // tensor cores, `SWARMLLM_QMATMUL_MMQ=dp4a`, or IQ1_M) such a weight goes through
            // cuBLAS on its card-dequantized f16 copy at any row count.
            let old_mmq_reads_it = !matches!(
                self.dtype,
                GgmlDType::Mxfp4
                    | GgmlDType::Nvfp4
                    | GgmlDType::Iq4Nl
                    | GgmlDType::Iq4Xs
                    | GgmlDType::Iq2Xxs
                    | GgmlDType::Iq2Xs
                    | GgmlDType::Iq2S
                    | GgmlDType::Iq3Xxs
                    | GgmlDType::Iq3S
                    | GgmlDType::Iq1S
                    | GgmlDType::Iq1M
                    | GgmlDType::Q2_0
                    | GgmlDType::Pq2_0
                    | GgmlDType::Ptq1_0
            );
            if let Some(out) = mma {
                out
            } else if !old_mmq_reads_it
                || cublas_min_rows(self.device()).is_some_and(|min| b * m >= min)
            {
                mul_mat_via_f16_cublas(
                    &self.data,
                    &storage,
                    self.dtype,
                    /* x_rows */ n,
                    /* x_cols */ k,
                    /* y_cols */ b * m,
                    cublas_accumulates_in_f16() && !self.accumulate_f32,
                    self.device(),
                )?
            } else {
                mul_mat_via_q8_1(
                    &self.data,
                    &storage,
                    self.dtype,
                    /* x_rows */ n,
                    /* x_cols */ k,
                    /* y_rows */ k,
                    /* y_cols */ b * m,
                    self.device(),
                )?
            }
        };
        let mut out_shape = layout.shape().dims().to_vec();
        out_shape.pop();
        out_shape.push(n);
        Ok((out, out_shape.into()))
    }
}

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    device: &CudaDevice,
    data: &[T],
) -> Result<super::QStorage> {
    let data = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, core::mem::size_of_val(data))
    };
    let dtype = T::DTYPE;
    let padded_len = data.len() + MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
    let mut inner = device.alloc_zeros::<u8>(padded_len)?;
    device.memcpy_htod(data, &mut inner.slice_mut(..data.len()))?;
    Ok(QStorage::Cuda(QCudaStorage {
        data: PaddedCudaSlice {
            inner,
            len: data.len(),
        },
        device: device.clone(),
        dtype,
        accumulate_f32: false,
    }))
}

/// SwarmLLM patch (#424 step 3): the largest piece of a weight read and copied
/// at a time by [`load_quantized_read`]. A pageable copy here reaches ~6.5 GB/s
/// from 16 MiB up — pinned memory no faster (RTX 3070 laptop, 2026-11-07).
const LOAD_CHUNK_BYTES: usize = 16 << 20;

std::thread_local! {
    /// [`load_quantized_read`]'s staging, kept by the loading thread: at most
    /// [`LOAD_CHUNK_BYTES`], its pages faulted once rather than per weight.
    static LOAD_STAGING: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Inside [`with_pinned_load_staging`]: the pinned pair, made at the first
    /// weight bound for a card.
    static PINNED_STAGING: std::cell::RefCell<PinnedScope> =
        const { std::cell::RefCell::new(PinnedScope::Off) };
}

enum PinnedScope {
    /// No scope open: [`load_quantized_read`] copies through [`LOAD_STAGING`].
    Off,
    /// A scope is open; the pair once a weight has needed it.
    On(Option<PinnedStaging>),
    /// The driver refused page-locked memory: this scope copies as `Off` does.
    Refused,
}

/// SwarmLLM patch (#424 (3b)): two page-locked chunks and, for each, an event
/// recorded behind the copy made from it, so the file read into one runs while
/// the card takes the other — llama.cpp's `load_all_data` (4 pinned buffers, an
/// event each, `src/llama-model-loader.cpp`). Our own events: cudarc records a
/// pinned slice's event only where it manages stream synchronization, which one
/// stream per device (the default) leaves off. Host memory on the device's one
/// stream, so a host wait on the event is the whole guard (gotcha #836 is about
/// DEVICE pool frees across streams, which this is not). Measured with the 8B's
/// part files on this RTX 3070 laptop: 4.9 GB to the card in 0.80-0.83 s through
/// two pinned chunks against 1.24-1.25 through one reused pageable one (four
/// pinned: 0.78-0.81).
struct PinnedStaging {
    chunks: [cudarc::driver::PinnedHostSlice<u8>; 2],
    copied: [cudarc::driver::CudaEvent; 2],
    next: usize,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
}

impl PinnedStaging {
    fn new(device: &CudaDevice) -> Result<Self> {
        let stream = device.cuda_stream();
        let ctx = stream.context();
        // Plain page-locked memory (flags 0), as measured — not cudarc's default
        // write-combined. SAFETY: a chunk's bytes are read into before any copy.
        let chunk = || unsafe { ctx.alloc_pinned_with_flags::<u8>(LOAD_CHUNK_BYTES, 0) }.w();
        let chunks = [chunk()?, chunk()?];
        let copied = [ctx.new_event(None).w()?, ctx.new_event(None).w()?];
        Ok(Self {
            chunks,
            copied,
            next: 0,
            stream,
        })
    }

    fn holds_the_card_of(&self, device: &CudaDevice) -> bool {
        std::sync::Arc::ptr_eq(self.stream.context(), device.cuda_stream().context())
    }

    /// `len` bytes off `reader` into `dst`, a chunk at a time, alternating chunks:
    /// a chunk is read into only once the copy last made from it has finished.
    fn copy<R: std::io::Read>(
        &mut self,
        device: &CudaDevice,
        reader: &mut R,
        dst: &mut CudaSlice<u8>,
        len: usize,
    ) -> Result<()> {
        let mut done = 0;
        while done < len {
            let n = (len - done).min(LOAD_CHUNK_BYTES);
            let k = self.next;
            self.copied[k].synchronize().w()?;
            let chunk = self.chunks[k].as_mut_slice().w()?;
            reader.read_exact(&mut chunk[..n])?;
            device.memcpy_htod(&chunk[..n], &mut dst.slice_mut(done..done + n))?;
            self.copied[k].record(&self.stream).w()?;
            PINNED_LOAD_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.next = 1 - k;
            done += n;
        }
        Ok(())
    }
}

impl Drop for PinnedStaging {
    /// A chunk is never freed under a copy still reading it.
    fn drop(&mut self) {
        for copied in &self.copied {
            let _ = copied.synchronize();
        }
    }
}

static PINNED_LOAD_CHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Chunks this process has copied to a card through the pinned pair — the
/// proof [`with_pinned_load_staging`] fired, for a test or a bench.
pub fn pinned_load_chunks() -> u64 {
    PINNED_LOAD_CHUNKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SwarmLLM patch (#424 (3b)): run `load` with weights bound for a card copied
/// through two page-locked chunks ([`PinnedStaging`]), freed when it returns.
/// A scope, not a thread's for its life: a worker loads once and serves for
/// hours, and a loader running a thread per layer would pin a pair per thread.
/// Where the driver refuses page-locked memory the scope copies through the
/// pageable staging, as outside one. `SWARMLLM_LOAD_PINNED=0` never opens one.
pub fn with_pinned_load_staging<T>(load: impl FnOnce() -> T) -> T {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("SWARMLLM_LOAD_PINNED").as_deref() == Ok("0")) {
        return load();
    }
    struct Close;
    impl Drop for Close {
        fn drop(&mut self) {
            let _ = PINNED_STAGING.try_with(|s| *s.borrow_mut() = PinnedScope::Off);
        }
    }
    PINNED_STAGING.with(|s| *s.borrow_mut() = PinnedScope::On(None));
    let _close = Close;
    load()
}

/// Copies `len` bytes off `reader` into `dst` through the open scope's pinned
/// chunks — `None` where no scope is open or the driver refused the chunks.
fn copy_through_pinned_chunks<R: std::io::Read>(
    device: &CudaDevice,
    reader: &mut R,
    dst: &mut CudaSlice<u8>,
    len: usize,
) -> Option<Result<()>> {
    PINNED_STAGING.with(|s| {
        let mut scope = s.borrow_mut();
        let PinnedScope::On(staging) = &mut *scope else {
            return None;
        };
        if staging.as_ref().is_some_and(|p| !p.holds_the_card_of(device)) {
            *staging = None;
        }
        if staging.is_none() {
            match PinnedStaging::new(device) {
                Ok(made) => *staging = Some(made),
                Err(_) => {
                    *scope = PinnedScope::Refused;
                    return None;
                }
            }
        }
        staging.as_mut().map(|p| p.copy(device, reader, dst, len))
    })
}

/// SwarmLLM patch (#424 step 3): [`load_quantized`] read off `reader` — `len`
/// bytes of `dtype` blocks — through one staging buffer the loading thread
/// reuses, a chunk at a time, never a buffer of the weight's whole size made
/// fresh for it (`ggml_file::qtensor_read` says why). The copy is the one
/// [`load_quantized`] makes: pageable, and done with its source when it
/// returns, so the next chunk may be read into the same memory.
pub fn load_quantized_read<R: std::io::Read>(
    device: &CudaDevice,
    reader: &mut R,
    len: usize,
    dtype: GgmlDType,
) -> Result<super::QStorage> {
    let padded_len = len + MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
    let mut inner = device.alloc_zeros::<u8>(padded_len)?;
    if let Some(copied) = copy_through_pinned_chunks(device, reader, &mut inner, len) {
        copied?;
        return Ok(QStorage::Cuda(QCudaStorage {
            data: PaddedCudaSlice { inner, len },
            device: device.clone(),
            dtype,
            accumulate_f32: false,
        }));
    }
    LOAD_STAGING.with(|staging| -> Result<()> {
        let mut staging = staging.borrow_mut();
        let chunk = len.min(LOAD_CHUNK_BYTES);
        if staging.len() < chunk {
            staging.resize(chunk, 0);
        }
        let mut done = 0;
        while done < len {
            let n = (len - done).min(LOAD_CHUNK_BYTES);
            reader.read_exact(&mut staging[..n])?;
            device.memcpy_htod(&staging[..n], &mut inner.slice_mut(done..done + n))?;
            done += n;
        }
        Ok(())
    })?;
    Ok(QStorage::Cuda(QCudaStorage {
        data: PaddedCudaSlice { inner, len },
        device: device.clone(),
        dtype,
        accumulate_f32: false,
    }))
}

/// SwarmLLM patch: [`load_quantized`] from a weight's bytes, copied on the
/// device's copy stream (`CudaDevice::clone_htod_padded_beside`) and padded as
/// [`load_quantized`] pads.
pub fn load_quantized_beside(
    device: &CudaDevice,
    data: &[u8],
    dtype: GgmlDType,
) -> Result<super::QStorage> {
    let padding = MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
    let inner = device.clone_htod_padded_beside(data, padding)?;
    Ok(QStorage::Cuda(QCudaStorage {
        data: PaddedCudaSlice {
            inner,
            len: data.len(),
        },
        device: device.clone(),
        dtype,
        accumulate_f32: false,
    }))
}

/// SwarmLLM patch: a quantized stack of `entries` slots of `entry_bytes` each
/// on the card, holding only the slots `parts` names — `(slot, bytes)`, each
/// copied to `slot * entry_bytes`. Every other slot stays zero and must never be
/// read. A processor-held mixture-of-experts layer sends a prompt chunk's
/// chosen experts this way, one copy per expert straight from where the
/// processor keeps it (llama.cpp copies only the used experts too:
/// `ggml_backend_sched_compute_splits`, SwarmLLM FUTURE_WORK #138). The stack
/// is padded as [`load_quantized`] pads one, and the copies run on the
/// device's one stream, ordered with the kernels that read them.
pub fn load_quantized_entries(
    device: &CudaDevice,
    dtype: GgmlDType,
    entries: usize,
    entry_bytes: usize,
    parts: &[(usize, &[u8])],
) -> Result<super::QStorage> {
    let len = entries * entry_bytes;
    let padded_len = len + MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
    let mut inner = device.alloc_zeros::<u8>(padded_len)?;
    for &(slot, bytes) in parts {
        if slot >= entries || bytes.len() != entry_bytes {
            crate::bail!(
                "load_quantized_entries: slot {slot} of {entries} with {} bytes, expected {entry_bytes}",
                bytes.len()
            )
        }
        let at = slot * entry_bytes;
        device.memcpy_htod(bytes, &mut inner.slice_mut(at..at + entry_bytes))?;
    }
    Ok(QStorage::Cuda(QCudaStorage {
        data: PaddedCudaSlice { inner, len },
        device: device.clone(),
        dtype,
        accumulate_f32: false,
    }))
}

/// SwarmLLM patch: a stack's entries still crossing to the card on the copy
/// stream (`CudaDevice::htod_parts_beside`). [`Self::wait`] makes the device's
/// stream wait for them — before anything reads the stack — and dropping it
/// does the same, so the stack is never freed (on the device's stream) ahead
/// of the copy into it.
pub struct Arrival {
    copied: Option<cudarc::driver::CudaEvent>,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
}

impl Arrival {
    /// The device's stream waits for the copy from here on. Idempotent.
    pub fn wait(&mut self) -> Result<()> {
        if let Some(copied) = self.copied.take() {
            self.stream.wait(&copied).w()?;
        }
        Ok(())
    }
}

impl Drop for Arrival {
    fn drop(&mut self) {
        // An error here leaves only a stream that cannot run anything more.
        let _ = self.wait();
    }
}

/// SwarmLLM patch: a point on a card's stream — where stacks a copy fills
/// were made ([`QCudaStorage::mark`]).
pub struct Mark(cudarc::driver::CudaEvent);

impl QCudaStorage {
    /// SwarmLLM patch: the current end of this weight's card stream: taken
    /// right after stacks are made, it is what their fills wait for.
    pub fn mark(&self) -> Result<Mark> {
        Ok(Mark(self.device.mark()?))
    }

    /// SwarmLLM patch: `parts`' bytes, each `entry_bytes` long, written into
    /// this stack's entries at their slots on the copy stream once the card's
    /// stream has reached `made` (`CudaDevice::htod_parts_beside`) — the
    /// bytes `load_quantized_entries` would have copied, without holding the
    /// card's work since `made` behind them. `None`: they were copied on the
    /// device's stream, which needs no wait.
    pub fn fill_entries_beside(
        &self,
        entry_bytes: usize,
        parts: &[(usize, &[u8])],
        made: &Mark,
    ) -> Result<Option<Arrival>> {
        let mut at = Vec::with_capacity(parts.len());
        for &(slot, bytes) in parts {
            let start = slot.checked_mul(entry_bytes);
            match start {
                Some(start) if bytes.len() == entry_bytes && start + entry_bytes <= self.data.len => {
                    at.push((start, bytes))
                }
                _ => crate::bail!(
                    "fill_entries_beside: slot {slot} with {} bytes, entries of {entry_bytes} in {}",
                    bytes.len(),
                    self.data.len
                ),
            }
        }
        Ok(self
            .device
            .htod_parts_beside(&self.data.inner, &at, &made.0)?
            .map(|copied| Arrival {
                copied: Some(copied),
                stream: self.device.cuda_stream(),
            }))
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn cuda_quantize_q8_1() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let el = 256;
        let el_padded = pad(el, MATRIX_ROW_PADDING);
        let y_size_in_bytes =
            el_padded * GgmlDType::Q8_1.type_size() / GgmlDType::Q8_1.block_size();
        let mut y_q8_1 = dev.alloc_fully_overwritten::<u8>(y_size_in_bytes)?;
        let vs: Vec<f32> = (0..el).map(|v| v as f32).collect();
        let y = dev.clone_htod(&vs)?;
        quantize_q8_1(&y.as_view(), &mut y_q8_1, el, 1, &dev)?;
        Ok(())
    }

    #[test]
    fn cuda_mmv_q8_1() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let ncols = 256;
        let vs: Vec<f32> = (0..ncols).map(|v| v as f32).collect();
        let y = dev.clone_htod(&vs)?;
        let mut xs = QCudaStorage::zeros(&dev, ncols, GgmlDType::Q4_0)?;
        xs.quantize(&CudaStorage::wrap_cuda_slice(y.clone(), dev.clone()))?;
        let cuda_storage = mul_mat_vec_via_q8_1(
            &xs.data,
            &y.as_view(),
            /* dtype */ GgmlDType::Q4_0,
            /* ncols */ ncols,
            /* nrows */ 1,
            /* b_size */ 1,
            &dev,
        )?;
        let vs = cuda_storage.as_cuda_slice::<f32>()?;
        let vs = dev.clone_dtoh(&vs.as_view())?;
        assert_eq!(vs.len(), 1);
        // for n = 255, n.(n+1).(2n+1) / 6 = 5559680
        // Q8 means 1/256 precision.
        assert_eq!(vs[0], 5561664.5);

        let cuda_storage = dequantize_mul_mat_vec(
            &xs.data,
            &y.as_view(),
            /* dtype */ GgmlDType::Q4_0,
            /* ncols */ ncols,
            /* nrows */ 1,
            &dev,
        )?;
        let vs = cuda_storage.as_cuda_slice::<f32>()?;
        let vs = dev.clone_dtoh(&vs.as_view())?;
        assert_eq!(vs.len(), 1);
        assert_eq!(vs[0], 5561851.0);
        Ok(())
    }

    #[test]
    fn cuda_mm_q8_1() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let ncols = 256;
        let vs: Vec<f32> = (0..ncols * 4).map(|v| v as f32 / 4.).collect();
        let y = dev.clone_htod(&vs)?;
        let mut xs = QCudaStorage::zeros(&dev, ncols * 4, GgmlDType::Q4_0)?;
        xs.quantize(&CudaStorage::wrap_cuda_slice(y.clone(), dev.clone()))?;
        let cuda_storage = mul_mat_via_q8_1(
            &xs.data,
            &y.as_view(),
            /* dtype */ GgmlDType::Q4_0,
            /* x_rows */ 4,
            /* x_cols */ ncols,
            /* y_rows */ ncols,
            /* y_cols */ 4,
            &dev,
        )?;
        let vs = cuda_storage.as_cuda_slice::<f32>()?;
        let vs = dev.clone_dtoh(&vs.as_view())?;

        /*
           x = torch.tensor([float(v) for v in range(1024)]).reshape(4, 256)
           x @ x.t() / 16
        tensor([[  347480.0000,   869720.0000,  1391960.0000,  1914200.0000],
                [  869720.0000,  2440536.0000,  4011352.0000,  5582166.5000],
                [ 1391960.0000,  4011352.0000,  6630742.0000,  9250132.0000],
                [ 1914200.0000,  5582166.5000,  9250132.0000, 12918099.0000]])
                */
        assert_eq!(vs.len(), 16);
        assert_eq!(vs[0], 347604.0);
        assert_eq!(vs[1], 888153.06);
        assert_eq!(vs[4], 869780.7);
        assert_eq!(vs[5], 2483145.0);
        assert_eq!(vs[11], 9407368.0);
        assert_eq!(vs[14], 9470856.0);
        assert_eq!(vs[15], 13138824.0);
        Ok(())
    }

    // The following test used to fail under compute-sanitizer until #2526.
    #[test]
    fn cuda_mm_q8_1_pad() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let (x_rows, ncols, y_cols) = (4, 16, 2048);
        let vs: Vec<f32> = (0..ncols * y_cols).map(|v| v as f32 / 256.).collect();
        let y = dev.clone_htod(&vs)?;
        let mut xs = QCudaStorage::zeros(&dev, ncols * x_rows, GgmlDType::Q4_0)?;
        xs.quantize(&CudaStorage::wrap_cuda_slice(y.clone(), dev.clone()))?;
        let cuda_storage = mul_mat_via_q8_1(
            &xs.data,
            &y.as_view(),
            /* dtype */ GgmlDType::Q4_0,
            /* x_rows */ x_rows,
            /* x_cols */ ncols,
            /* y_rows */ ncols,
            /* y_cols */ y_cols,
            &dev,
        )?;
        let vs = cuda_storage.as_cuda_slice::<f32>()?;
        let _vs = dev.clone_dtoh(&vs.as_view())?;
        Ok(())
    }
}
