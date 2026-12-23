//! A picture reader's passes over its rows, on every core.
//!
//! A block of a vision transformer is four large matrix products and an attention, each on every core already, and
//! between them passes that touch each value once: the biases, the activation, the split into heads, the residuals.
//! Candle runs those on ONE core. For Gemma 3's reader (27 blocks over 4,096 patches) the feed-forward's activation was
//! most of a block, 17.6 M `tanhf` in 0.40 s, and the split into heads 0.09 s: 13 s of the 23 s a picture took on eight
//! cores (2026-12-24, FUTURE_WORK #729). Candle's layer norm and the heads' merge were measured too, and are as fast as
//! ours was: they stay candle's.
//!
//! Prior art: `clip.cpp` builds the same block as a ggml graph, where every one of these is an op split over the threads
//! by rows, its GELU read from an f16 table; ours is [`fast_math::gelu_mul_into`], the text models' own. A pass takes the
//! bias with it, so each product is followed by one pass, not two or three.

use candle_core::{CpuStorage, DType, Device, Result, Storage, Tensor};
use rayon::prelude::*;

use super::fast_math;

/// Rows a task takes: 256 tasks for Gemma 3's 4,096 patches, and a task still outlasts its hand-over.
const ROWS_PER_TASK: usize = 16;

/// Values an activation takes at a time, on the stack.
const AT_A_TIME: usize = 256;

/// What a feed-forward's activation does to a slice, in place.
pub type Activation = fn(&mut [f32]);

/// The tanh form of GELU ([`fast_math::gelu_mul_into`]).
pub fn gelu_tanh(xs: &mut [f32]) {
    in_pieces(xs, fast_math::gelu_mul_into);
}

/// SiLU ([`fast_math::silu_mul_into`]).
pub fn silu(xs: &mut [f32]) {
    in_pieces(xs, fast_math::silu_mul_into);
}

/// CLIP's `quick_gelu`, `x · sigmoid(1.702 x)`.
pub fn gelu_quick(xs: &mut [f32]) {
    in_pieces(xs, |v, _, out| {
        for (o, v) in out.iter_mut().zip(v) {
            *o = -1.702 * v;
        }
        fast_math::exp_inplace(out);
        for (o, v) in out.iter_mut().zip(v) {
            *o = v / (1.0 + *o);
        }
    });
}

fn in_pieces(xs: &mut [f32], f: impl Fn(&[f32], &[f32], &mut [f32])) {
    let one = [1f32; AT_A_TIME];
    let mut v = [0f32; AT_A_TIME];
    for out in xs.chunks_mut(AT_A_TIME) {
        let n = out.len();
        v[..n].copy_from_slice(out);
        f(&v[..n], &one[..n], out);
    }
}

/// A tensor's values where these passes can read them: f32, on the processor, in one piece.
struct Rows<'a> {
    storage: std::sync::RwLockReadGuard<'a, Storage>,
    at: std::ops::Range<usize>,
}

impl<'a> Rows<'a> {
    fn of(t: &'a Tensor) -> Result<Self> {
        let (storage, layout) = t.storage_and_layout();
        let Some((from, to)) = layout.contiguous_offsets() else {
            candle_core::bail!("a picture's rows in one piece only")
        };
        if !matches!(&*storage, Storage::Cpu(CpuStorage::F32(_))) {
            candle_core::bail!("a picture's rows in f32 on the processor only")
        }
        Ok(Self {
            storage,
            at: from..to,
        })
    }

    fn values(&self) -> &[f32] {
        match &*self.storage {
            Storage::Cpu(CpuStorage::F32(data)) => &data[self.at.clone()],
            _ => &[],
        }
    }
}

/// Whether these passes can read `t`.
pub fn reads(t: &Tensor) -> bool {
    matches!(t.device(), Device::Cpu) && t.dtype() == DType::F32 && t.is_contiguous()
}

/// `rows` rows of `width` values, each written by `row(index, out)` on some core.
fn write_rows(rows: usize, width: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0f32; rows * width];
    out.par_chunks_mut(width * ROWS_PER_TASK)
        .enumerate()
        .for_each(|(task, block)| {
            for (i, o) in block.chunks_exact_mut(width).enumerate() {
                row(task * ROWS_PER_TASK + i, o);
            }
        });
    out
}

/// `x` through a linear layer's weight, its bias left for the pass that follows: `[rows, out]`.
pub fn product(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (out, width) = weight.dims2()?;
    let y = x.reshape(((), width))?.matmul(&weight.t()?)?;
    debug_assert_eq!(y.dims().last(), Some(&out));
    Ok(y)
}

/// The bias of a layer whose rows are `width` wide, as a slice (empty: it has none).
fn bias_values<'a>(bias: Option<&'a Rows<'_>>, width: usize) -> Result<&'a [f32]> {
    match bias.map(Rows::values) {
        Some(b) if b.len() != width => {
            candle_core::bail!("a bias of {} for rows of {width}", b.len())
        }
        Some(b) => Ok(b),
        None => Ok(&[]),
    }
}

/// `y + bias`, then the activation.
pub fn biased_and_activated(y: &Tensor, bias: Option<&Tensor>, act: Activation) -> Result<Tensor> {
    let (rows, width) = y.dims2()?;
    let ys = Rows::of(y)?;
    let bias = bias.map(Rows::of).transpose()?;
    let (yv, b) = (ys.values(), bias_values(bias.as_ref(), width)?);
    let out = write_rows(rows, width, |i, out| {
        out.copy_from_slice(&yv[i * width..][..width]);
        for (o, b) in out.iter_mut().zip(b) {
            *o += b;
        }
        act(out);
    });
    Tensor::from_vec(out, (rows, width), &Device::Cpu)
}

/// `y + bias + residual`, in the residual's shape.
pub fn biased_onto(y: &Tensor, bias: Option<&Tensor>, residual: &Tensor) -> Result<Tensor> {
    let (rows, width) = y.dims2()?;
    if residual.elem_count() != rows * width {
        candle_core::bail!("{:?} onto {:?}", y.dims(), residual.dims())
    }
    let (ys, rs) = (Rows::of(y)?, Rows::of(residual)?);
    let bias = bias.map(Rows::of).transpose()?;
    let (yv, rv, b) = (ys.values(), rs.values(), bias_values(bias.as_ref(), width)?);
    let out = write_rows(rows, width, |i, out| {
        out.copy_from_slice(&yv[i * width..][..width]);
        for (o, b) in out.iter_mut().zip(b) {
            *o += b;
        }
        for (o, r) in out.iter_mut().zip(&rv[i * width..][..width]) {
            *o += r;
        }
    });
    Tensor::from_vec(out, residual.shape(), &Device::Cpu)
}

/// `[images · patches, 3 · heads · dim]` plus the bias, as the queries, keys and values of every head:
/// three of `[images, heads, patches, dim]`.
pub fn biased_heads(
    qkv: &Tensor,
    bias: Option<&Tensor>,
    images: usize,
    heads: usize,
) -> Result<[Tensor; 3]> {
    let (rows, width) = qkv.dims2()?;
    if images == 0 || heads == 0 || rows % images != 0 || width % (3 * heads) != 0 {
        candle_core::bail!("{heads} heads of {images} pictures in {:?}", qkv.dims())
    }
    let (patches, dim) = (rows / images, width / (3 * heads));
    let from = Rows::of(qkv)?;
    let bias = bias.map(Rows::of).transpose()?;
    let (v, b) = (from.values(), bias_values(bias.as_ref(), width)?);
    let part = |part: usize| {
        let out = write_rows(images * heads * patches, dim, |i, out| {
            let (image, head, patch) = (i / (heads * patches), i / patches % heads, i % patches);
            let col = part * heads * dim + head * dim;
            out.copy_from_slice(&v[(image * patches + patch) * width + col..][..dim]);
            if let Some(b) = b.get(col..col + dim) {
                for (o, b) in out.iter_mut().zip(b) {
                    *o += b;
                }
            }
        });
        Tensor::from_vec(out, (images, heads, patches, dim), &Device::Cpu)
    };
    Ok([part(0)?, part(1)?, part(2)?])
}
