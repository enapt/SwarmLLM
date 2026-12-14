//! Writing a step's K or V into a cache buffer of ANOTHER dtype — the half
//! cache a card keeps (`layers::KvStorage::F16`, FUTURE_WORK #194), fed by
//! projections that answer in f32.
//!
//! [`write_into`] is `slice_set` that converts. On a card, f32 into f16 is ONE
//! launch (`kernels/kv_append.cu`): composed from candle ops it was a cast and
//! then a copy — a launch, an allocation and a free more per tensor per layer
//! per decoded token than the f32 cache cost, on a decode step bound by how
//! many launches it makes (`docs/invariants/inference.md` § "A decode token is
//! bound by GPU submission COUNT"). Anything else — the processor, or the
//! direction the card never takes — converts with candle and copies, which is
//! correct everywhere and only ever runs off the per-token path (a hydrated
//! snapshot, a test).
//!
//! **The 8-bit cache too** (`KvStorage::Q8`, FUTURE_WORK #606): a buffer of
//! `u8` keeps each row of `d` values as `q8_row_len(d)` bytes, so a write into
//! one quantises ([`write_into`]), a buffer's row is as wide as its dtype
//! keeps it ([`stored_width`]), and anything that needs a cache's VALUES —
//! not its kernels — reads them through [`values_of`], the one widening: a
//! byte read as a number is plausible wrong attention, never an error.

use candle_core::{DType, Result, Tensor};

/// `t`'s values as `dtype` — `to_dtype`, except that an 8-bit cache's rows
/// (`u8`, #606) come back as the `[.., d]` values they hold. The one way a
/// consumer that needs values reads a cache that may be 8-bit: the matmul
/// attention a kernel's decline reaches, a snapshot sent to a peer, a history
/// crossing to a card.
pub(crate) fn values_of(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == DType::U8 {
        return crate::inference::decode_attn::values_of_q8_cache(t, dtype);
    }
    t.to_dtype(dtype)
}

/// The last dim a buffer of `buffer` dtype gives rows a source of `src`
/// dtype hands it `src_width` wide: an 8-bit cache's row bytes for values
/// (`q8_row_len`), the values for an 8-bit source written into a wider cache,
/// otherwise the same. `None` for a width the 8-bit cache cannot hold.
pub(crate) fn stored_width(buffer: DType, src: DType, src_width: usize) -> Option<usize> {
    use crate::inference::attn_rows::{q8_row_len, q8_values_in, Q8_BLOCK};
    match (buffer == DType::U8, src == DType::U8) {
        (true, false) => src_width
            .is_multiple_of(Q8_BLOCK)
            .then(|| q8_row_len(src_width)),
        (false, true) => q8_values_in(src_width),
        _ => Some(src_width),
    }
}

/// Write `src` into `buffer` at `offset` along `dim`, converting to `buffer`'s
/// dtype — `Tensor::slice_set`'s contract (both contiguous, equal on every
/// other dim), with the dtypes allowed to differ.
pub(crate) fn write_into(buffer: &Tensor, src: &Tensor, dim: usize, offset: usize) -> Result<()> {
    if src.dtype() == buffer.dtype() {
        return buffer.slice_set(src, dim, offset);
    }
    // Into an 8-bit cache: its rows, quantised (#606). Out of one into a
    // wider cache (`conform_to`, a snapshot hydrated where the switch is
    // off): the values they hold.
    if buffer.dtype() == DType::U8 {
        let Some(rows) = crate::inference::decode_attn::q8_cache_of(src)? else {
            candle_core::bail!(
                "an 8-bit KV cache cannot keep rows {} wide",
                src.dims().last().copied().unwrap_or(0)
            );
        };
        return buffer.slice_set(&rows, dim, offset);
    }
    if src.dtype() == DType::U8 {
        return buffer.slice_set(&values_of(src, buffer.dtype())?, dim, offset);
    }
    #[cfg(feature = "candle-cuda")]
    if buffer.device().is_cuda()
        && buffer.dtype() == candle_core::DType::F16
        && src.dtype() == candle_core::DType::F32
        && converting_write_enabled()
    {
        let src = src.contiguous()?;
        return buffer.inplace_op2(&src, &cuda::WriteHalf { dim, offset });
    }
    buffer.slice_set(&src.to_dtype(buffer.dtype())?, dim, offset)
}

/// A step's K into `k_buf` at `k_offset` and its V into `v_buf` at `v_offset`,
/// each along its own `dim` — [`write_into`] twice, as ONE launch on a card
/// when both buffers keep halves and both sources are f32 (the per-token case:
/// a decode step appends one position to a layer's K cache and its V cache).
/// Each element lands with the bits [`write_into`] would give it; anything the
/// pair does not cover writes the two apart.
///
/// Prior art: vLLM's `reshape_and_cache_flash` (csrc/cache_kernels.cu) writes
/// a step's key and value into their two caches in one kernel.
pub(crate) fn write_pair_into(
    (k_buf, k_src, k_dim, k_offset): (&Tensor, &Tensor, usize, usize),
    (v_buf, v_src, v_dim, v_offset): (&Tensor, &Tensor, usize, usize),
) -> Result<()> {
    #[cfg(feature = "candle-cuda")]
    if k_buf.device().is_cuda()
        && [k_buf.dtype(), v_buf.dtype()] == [candle_core::DType::F16; 2]
        && [k_src.dtype(), v_src.dtype()] == [candle_core::DType::F32; 2]
        && converting_write_enabled()
        && pair_write_enabled()
    {
        let (k_src, v_src) = (k_src.contiguous()?, v_src.contiguous()?);
        return k_buf.inplace_pair(
            &k_src,
            v_buf,
            &v_src,
            &cuda::WritePairHalf {
                k: cuda::At {
                    dim: k_dim,
                    offset: k_offset,
                },
                v: cuda::At {
                    dim: v_dim,
                    offset: v_offset,
                },
            },
        );
    }
    write_into(k_buf, k_src, k_dim, k_offset)?;
    write_into(v_buf, v_src, v_dim, v_offset)
}

/// `SWARMLLM_KV_WRITE_PAIR=apart` → K and V written by a launch each — the
/// A/B for [`write_pair_into`]'s one launch inside one binary.
#[cfg(feature = "candle-cuda")]
fn pair_write_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SWARMLLM_KV_WRITE_PAIR").as_deref() != Ok("apart"))
}

/// `SWARMLLM_KV_WRITE=compose` → cast with candle and `slice_set`, as two
/// launches — the A/B for the one-launch write inside one binary.
#[cfg(feature = "candle-cuda")]
fn converting_write_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SWARMLLM_KV_WRITE").as_deref() != Ok("compose"))
}

/// Whether the card writes K and V into a half cache in ONE launch — each
/// earlier step's switch still on (`SWARMLLM_KV_WRITE=compose` and
/// `SWARMLLM_KV_WRITE_PAIR=apart` bring their own composition back, so a write
/// that makes K and V in the cache, `heads_first::write_into_the_cache`, steps
/// aside for them and each A/B keeps measuring what it names).
#[cfg(feature = "candle-cuda")]
pub(crate) fn pair_written_in_one_launch() -> bool {
    converting_write_enabled() && pair_write_enabled()
}

/// PTX for `kernels/kv_append.cu`, compiled by `build.rs`.
#[cfg(feature = "candle-cuda")]
pub(crate) const KV_APPEND_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kv_append.ptx"));

#[cfg(feature = "candle-cuda")]
mod cuda {
    use candle_core::{CpuStorage, InplaceOp2, InplacePair, Layout, Result};

    /// Where along which dim a write lands.
    #[derive(Clone, Copy)]
    pub(super) struct At {
        pub(super) dim: usize,
        pub(super) offset: usize,
    }

    /// f32 `src` into the f16 buffer at `offset` along `dim`.
    pub(super) struct WriteHalf {
        pub(super) dim: usize,
        pub(super) offset: usize,
    }

    /// K's f32 step into its f16 buffer and V's into its own, one launch.
    pub(super) struct WritePairHalf {
        pub(super) k: At,
        pub(super) v: At,
    }

    /// `slice_set`'s 2D view of one write: every dim before `dim` is a row;
    /// `dim` and everything after it, one row's run of elements.
    struct Geometry {
        rows: usize,
        cols: usize,
        dst_row_stride: usize,
        dst_offset: usize,
        src: std::ops::Range<usize>,
        dst_start: usize,
    }

    impl Geometry {
        fn total(&self) -> usize {
            self.rows * self.cols
        }
    }

    /// The write `src` (layout `sl`) into the buffer (layout `dl`) at `at`
    /// makes, checked: both contiguous, equal on every dim but `at.dim`, and
    /// the source inside the buffer.
    fn geometry(name: &str, dl: &Layout, sl: &Layout, at: At) -> Result<Geometry> {
        let (Some((so, se)), Some((dst_start, _))) =
            (sl.contiguous_offsets(), dl.contiguous_offsets())
        else {
            candle_core::bail!("{name}: the buffer and the source must be contiguous");
        };
        let (dims, sdims) = (dl.dims(), sl.dims());
        let dim = at.dim;
        let same_elsewhere = dims.len() == sdims.len()
            && dim < dims.len()
            && dims
                .iter()
                .zip(sdims)
                .enumerate()
                .all(|(i, (a, b))| i == dim || a == b);
        if !same_elsewhere || at.offset + sdims[dim] > dims[dim] {
            candle_core::bail!(
                "{name}: {sdims:?} does not fit {dims:?} at {} along dim {dim}",
                at.offset
            );
        }
        let inner: usize = dims[dim + 1..].iter().product();
        Ok(Geometry {
            rows: dims[..dim].iter().product(),
            cols: sdims[dim] * inner,
            dst_row_stride: dims[dim] * inner,
            dst_offset: at.offset * inner,
            src: so..se,
            dst_start,
        })
    }

    impl InplaceOp2 for WriteHalf {
        fn name(&self) -> &'static str {
            "kv-write-f16"
        }

        /// Never reached: [`super::write_into`] takes this op only for a
        /// buffer on a card.
        fn cpu_fwd(
            &self,
            _: &mut CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<()> {
            candle_core::bail!("kv-write-f16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            dst: &mut candle_core::CudaStorage,
            dl: &Layout,
            src: &candle_core::CudaStorage,
            sl: &Layout,
        ) -> Result<()> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::WrapErr;

            let g = geometry(
                self.name(),
                dl,
                sl,
                At {
                    dim: self.dim,
                    offset: self.offset,
                },
            )?;
            let total = g.total();
            if total == 0 {
                return Ok(());
            }

            let dev = src.device.clone();
            let src = src.as_cuda_slice::<f32>()?.slice(g.src.clone());
            let dst = dst.as_cuda_slice_mut::<half::f16>()?;
            let mut dst = dst.slice_mut(g.dst_start..);
            let func = dev.get_or_load_custom_func(
                "kv_write_f16",
                "swarmllm_kv_append",
                super::KV_APPEND_PTX,
            )?;
            let cfg = LaunchConfig::for_num_elems(total as u32);
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&mut dst);
            builder.arg(&g.rows);
            builder.arg(&g.cols);
            builder.arg(&g.dst_row_stride);
            builder.arg(&g.dst_offset);
            // SAFETY: ffi. Both are contiguous (checked by `geometry`); the
            // kernel reads `rows * cols` elements of `src` and writes the same
            // number into `dst`, every one inside `rows * dst_row_stride`
            // elements from its start because `offset + n <= dims[dim]`.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(())
        }
    }

    impl InplacePair for WritePairHalf {
        fn name(&self) -> &'static str {
            "kv-write-pair-f16"
        }

        /// Never reached: [`super::write_pair_into`] takes this op only for
        /// buffers on a card.
        fn cpu_fwd(
            &self,
            _: &mut CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &mut CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<()> {
            candle_core::bail!("kv-write-pair-f16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            k_dst: &mut candle_core::CudaStorage,
            k_dl: &Layout,
            k_src: &candle_core::CudaStorage,
            k_sl: &Layout,
            v_dst: &mut candle_core::CudaStorage,
            v_dl: &Layout,
            v_src: &candle_core::CudaStorage,
            v_sl: &Layout,
        ) -> Result<()> {
            use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
            use candle_core::cuda_backend::WrapErr;

            let k = geometry(self.name(), k_dl, k_sl, self.k)?;
            let v = geometry(self.name(), v_dl, v_sl, self.v)?;
            let total = k.total() + v.total();
            if total == 0 {
                return Ok(());
            }

            let dev = k_src.device.clone();
            let k_src = k_src.as_cuda_slice::<f32>()?.slice(k.src.clone());
            let v_src = v_src.as_cuda_slice::<f32>()?.slice(v.src.clone());
            let k_dst = k_dst.as_cuda_slice_mut::<half::f16>()?;
            let mut k_dst = k_dst.slice_mut(k.dst_start..);
            let v_dst = v_dst.as_cuda_slice_mut::<half::f16>()?;
            let mut v_dst = v_dst.slice_mut(v.dst_start..);
            let func = dev.get_or_load_custom_func(
                "kv_write_pair_f16",
                "swarmllm_kv_append",
                super::KV_APPEND_PTX,
            )?;
            let cfg = LaunchConfig::for_num_elems(total as u32);
            let mut builder = func.builder();
            builder.arg(&k_src);
            builder.arg(&mut k_dst);
            builder.arg(&k.rows);
            builder.arg(&k.cols);
            builder.arg(&k.dst_row_stride);
            builder.arg(&k.dst_offset);
            builder.arg(&v_src);
            builder.arg(&mut v_dst);
            builder.arg(&v.rows);
            builder.arg(&v.cols);
            builder.arg(&v.dst_row_stride);
            builder.arg(&v.dst_offset);
            // SAFETY: ffi. Each half is `WriteHalf`'s write, checked by
            // `geometry` the same way: contiguous, and every element written
            // inside its own buffer. The two buffers are distinct storages
            // (`Tensor::inplace_pair` refuses a shared one), so no element is
            // written twice.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, IndexOp};

    /// The processor path: a converting write lands the rounded values where
    /// `slice_set` would have put the originals, and touches nothing else.
    #[test]
    fn a_converting_write_lands_where_slice_set_would() {
        let dev = Device::Cpu;
        let buffer = Tensor::zeros((1usize, 2, 8, 4), DType::F16, &dev).unwrap();
        let src = Tensor::randn(0f32, 1.0, (1usize, 2, 3, 4), &dev).unwrap();
        write_into(&buffer, &src, 2, 2).unwrap();
        let written = buffer.narrow(2, 2, 3).unwrap();
        assert_eq!(
            written
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            src.to_dtype(DType::F16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
        let untouched = buffer
            .i((.., .., 0..2, ..))
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(untouched.iter().all(|x| *x == 0.0));
    }

    /// The card's one-launch write against candle's cast + `slice_set`, bit for
    /// bit: both round to nearest even, so a half cache written either way holds
    /// the same values the f16 flash mirror did. ⚠ Gated, so no default build
    /// runs it: `cargo test --release --features cuda --lib kv_write`, and look
    /// for the SKIPPED line before believing a pass.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn the_cards_converting_write_matches_cast_then_slice_set() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED kv_write on the card: no CUDA device ({e})");
                return;
            }
        };
        for (src_len, at, cap) in [
            (1usize, 0usize, 64usize),
            (1, 37, 64),
            (130, 5, 512),
            (64, 0, 64),
        ] {
            let src = Tensor::randn(0f32, 3.0, (1usize, 4, src_len, 128), &card).unwrap();
            let fused = Tensor::zeros((1usize, 4, cap, 128), DType::F16, &card).unwrap();
            let composed = Tensor::zeros((1usize, 4, cap, 128), DType::F16, &card).unwrap();
            fused
                .inplace_op2(&src, &cuda::WriteHalf { dim: 2, offset: at })
                .unwrap();
            composed
                .slice_set(&src.to_dtype(DType::F16).unwrap(), 2, at)
                .unwrap();
            let a = fused.flatten_all().unwrap().to_vec1::<half::f16>().unwrap();
            let b = composed
                .flatten_all()
                .unwrap()
                .to_vec1::<half::f16>()
                .unwrap();
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "src_len={src_len} at={at} cap={cap}: the one-launch write differs from cast + slice_set"
            );
        }
    }
    fn values(t: &Tensor) -> Vec<u16> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<half::f16>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    /// The pair on the processor is two [`write_into`]s: K and V land where
    /// each would alone, K and V of different widths alike.
    #[test]
    fn a_pair_write_lands_where_two_writes_would() {
        let dev = Device::Cpu;
        let k_src = Tensor::randn(0f32, 1.0, (1usize, 2, 3, 6), &dev).unwrap();
        let v_src = Tensor::randn(0f32, 1.0, (1usize, 2, 3, 4), &dev).unwrap();
        let (k_pair, v_pair) = (
            Tensor::zeros((1usize, 2, 8, 6), DType::F16, &dev).unwrap(),
            Tensor::zeros((1usize, 2, 8, 4), DType::F16, &dev).unwrap(),
        );
        let (k_apart, v_apart) = (k_pair.zeros_like().unwrap(), v_pair.zeros_like().unwrap());
        write_pair_into((&k_pair, &k_src, 2, 1), (&v_pair, &v_src, 2, 4)).unwrap();
        write_into(&k_apart, &k_src, 2, 1).unwrap();
        write_into(&v_apart, &v_src, 2, 4).unwrap();
        assert_eq!(values(&k_pair), values(&k_apart));
        assert_eq!(values(&v_pair), values(&v_apart));
    }

    /// The card's one launch for K and V against a `WriteHalf` launch each,
    /// bit for bit, untouched positions included — K wider than V (MLA's
    /// shape), and the two sources cut from ONE tensor, as a merged
    /// projection hands them (`Tensor::inplace_pair` reads a shared source
    /// under one lock). Gated like the test above.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn the_cards_pair_write_matches_two_writes() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED kv_write pair on the card: no CUDA device ({e})");
                return;
            }
        };
        for (src_len, at, cap) in [(1usize, 0usize, 64usize), (1, 37, 64), (130, 5, 512)] {
            for (k_w, v_w, one_tensor) in [
                (128usize, 128usize, false),
                (192, 128, false),
                (128, 128, true),
            ] {
                let (k_src, v_src) = if one_tensor {
                    let both = Tensor::randn(0f32, 3.0, (2usize, 4, src_len, k_w), &card).unwrap();
                    (both.i(0..1).unwrap(), both.i(1..2).unwrap())
                } else {
                    (
                        Tensor::randn(0f32, 3.0, (1usize, 4, src_len, k_w), &card).unwrap(),
                        Tensor::randn(0f32, 3.0, (1usize, 4, src_len, v_w), &card).unwrap(),
                    )
                };
                let k_pair = Tensor::zeros((1usize, 4, cap, k_w), DType::F16, &card).unwrap();
                let v_pair = Tensor::zeros((1usize, 4, cap, v_w), DType::F16, &card).unwrap();
                let (k_apart, v_apart) =
                    (k_pair.zeros_like().unwrap(), v_pair.zeros_like().unwrap());
                // V three positions past K: a kernel that swapped the two
                // offsets would otherwise pass.
                let k_at = cuda::At { dim: 2, offset: at };
                let v_at = cuda::At {
                    dim: 2,
                    offset: at + 3,
                };
                k_pair
                    .inplace_pair(
                        &k_src,
                        &v_pair,
                        &v_src,
                        &cuda::WritePairHalf { k: k_at, v: v_at },
                    )
                    .unwrap();
                k_apart
                    .inplace_op2(
                        &k_src.contiguous().unwrap(),
                        &cuda::WriteHalf { dim: 2, offset: at },
                    )
                    .unwrap();
                v_apart
                    .inplace_op2(
                        &v_src.contiguous().unwrap(),
                        &cuda::WriteHalf {
                            dim: 2,
                            offset: at + 3,
                        },
                    )
                    .unwrap();
                let shape =
                    format!("src_len={src_len} at={at} cap={cap} k={k_w} v={v_w} one={one_tensor}");
                assert_eq!(values(&k_pair), values(&k_apart), "K differs: {shape}");
                assert_eq!(values(&v_pair), values(&v_apart), "V differs: {shape}");
            }
        }
    }
}
