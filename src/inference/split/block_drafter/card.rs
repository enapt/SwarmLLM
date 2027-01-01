//! A DFlash 2 drafter's convolution on a card, one launch
//! (`kernels/block_conv.cu`, which says why).

use candle_core::{Device, Result, Tensor};

pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/block_conv.ptx"));

/// Convolutions launched in this process: what a test reads to know the kernel answered.
#[cfg(test)]
pub(super) static LAUNCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Threads a block of the kernel's grid, a channel each.
const THREADS: usize = 256;

/// [`super::convolve`] of `x` `[1, rows, hidden]`, or `None` where the kernel does not read
/// these: not f32 on a card, rows with gaps between them, or the kernels switched off.
/// `base` is `side`'s, `[taps, hidden]`.
pub(super) fn convolve(
    x: &Tensor,
    coefficients: &Tensor,
    base: &Tensor,
    group: usize,
    side: usize,
) -> Result<Option<Tensor>> {
    let plain = |t: &Tensor| {
        t.dtype() == candle_core::DType::F32
            && t.is_contiguous()
            && t.device().same_device(x.device())
    };
    if !matches!(x.device(), Device::Cuda(_))
        || !super::drafter_kernels_on()
        || ![x, coefficients, base].into_iter().all(plain)
    {
        return Ok(None);
    }
    let (one, rows, hidden) = x.dims3()?;
    let (taps, channels) = base.dims2()?;
    let (_, _, width) = coefficients.dims3()?;
    let fits = one == 1
        && rows > 0
        && rows <= usize::from(u16::MAX)
        && channels == hidden
        && group > 0
        && hidden.is_multiple_of(group)
        && side < 2
        && coefficients.dims() == [1, rows, width]
        && width == 2 * taps * (hidden / group);
    if !fits {
        return Ok(None);
    }
    let op = BlockConv {
        rows,
        hidden,
        taps,
        group,
        side,
    };
    x.apply_op3_no_bwd(coefficients, base, &op).map(Some)
}

struct BlockConv {
    rows: usize,
    hidden: usize,
    taps: usize,
    group: usize,
    side: usize,
}

impl candle_core::CustomOp3 for BlockConv {
    fn name(&self) -> &'static str {
        "block-conv"
    }

    /// Never reached: [`convolve`] hands only card tensors to this op.
    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("block-conv is card-only; block_drafter::convolve composes elsewhere")
    }

    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        x_at: &candle_core::Layout,
        own: &candle_core::CudaStorage,
        own_at: &candle_core::Layout,
        base: &candle_core::CudaStorage,
        base_at: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;

        let dev = x.device.clone();
        let all = self.rows * self.hidden;
        let width = 2 * self.taps * (self.hidden / self.group);
        let (Some(x_at), Some(own_at), Some(base_at)) = (
            x_at.contiguous_offsets(),
            own_at.contiguous_offsets(),
            base_at.contiguous_offsets(),
        ) else {
            candle_core::bail!("block-conv: an operand has gaps between its rows");
        };
        let holds = |(from, to): (usize, usize), count: usize| to - from == count;
        if !holds(x_at, all)
            || !holds(own_at, self.rows * width)
            || !holds(base_at, self.taps * self.hidden)
        {
            candle_core::bail!("block-conv: an operand is not the size its rows say");
        }
        let x = x.as_cuda_slice::<f32>()?.slice(x_at.0..x_at.1);
        let own = own.as_cuda_slice::<f32>()?.slice(own_at.0..own_at.1);
        let base = base.as_cuda_slice::<f32>()?.slice(base_at.0..base_at.1);
        let mut out = dev.alloc_fully_overwritten::<f32>(all)?;
        let figures = [
            self.hidden,
            self.taps,
            self.group,
            width,
            self.side * self.taps * (self.hidden / self.group),
        ]
        .map(|n| n as i32);
        let kernel = dev.get_or_load_custom_func("block_conv_f32", "swarmllm_block_conv", PTX)?;
        let mut builder = kernel.builder();
        builder.arg(&x);
        builder.arg(&own);
        builder.arg(&base);
        builder.arg(&mut out);
        for figure in &figures {
            builder.arg(figure);
        }
        let cfg = LaunchConfig {
            grid_dim: (self.hidden.div_ceil(THREADS) as u32, self.rows as u32, 1),
            block_dim: (THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi. Every operand's length is checked above against the figures the kernel
        // indexes by, and `out` is `rows * hidden` floats, each written by its own thread.
        unsafe { builder.launch(cfg) }.w()?;
        #[cfg(test)]
        LAUNCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev),
            candle_core::Shape::from((1, self.rows, self.hidden)),
        ))
    }
}
