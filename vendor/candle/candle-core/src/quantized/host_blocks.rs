//! SwarmLLM patch (FUTURE_WORK #366 (5)): quantized blocks that live in memory
//! someone else owns — a slice of one buffer holding many weights.
//!
//! A mixture-of-experts layer whose experts stay in system memory keeps each
//! projection's experts as ONE buffer (the file's `[n_experts, rows, cols]`
//! stack), pinned and mapped so the card can read any expert in place and copy
//! the ones it uses often into slots of its own. The processor still multiplies
//! by single experts (a prompt of a few tokens, or a card that refused), so each
//! expert is a [`QTensor`](super::QTensor) whose storage is a VIEW of that
//! buffer ([`HostBlocks`]) — never a second copy of gigabytes of weights.
//!
//! The owner ([`HostBytes`]) is whatever allocated the buffer (the worker's
//! pinned allocation on a card machine); candle only borrows it, through an
//! `Arc` every view holds, so the bytes outlive the last view.

use super::{grid_quants, k_quants, GgmlDType, QStorage, QTensor};
use crate::Result;
use std::sync::Arc;

/// A buffer of bytes owned elsewhere, valid and unmoved for as long as it lives.
pub trait HostBytes: Send + Sync + std::fmt::Debug {
    /// The first byte.
    fn ptr(&self) -> *mut u8;
    /// How many bytes, from [`Self::ptr`].
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `n_blocks` quantized blocks of type `T` at byte `offset` of `owner`.
#[derive(Debug)]
pub struct HostBlocks<T> {
    owner: Arc<dyn HostBytes>,
    offset: usize,
    n_blocks: usize,
    _blocks: std::marker::PhantomData<T>,
}

impl<T> HostBlocks<T> {
    /// The blocks at `offset..offset + n_blocks * size_of::<T>()` of `owner`:
    /// refused where they would run past it or sit misaligned for `T`.
    pub fn new(owner: Arc<dyn HostBytes>, offset: usize, n_blocks: usize) -> Result<Self> {
        let bytes = n_blocks.checked_mul(std::mem::size_of::<T>());
        let end = bytes.and_then(|b| offset.checked_add(b));
        if end.is_none_or(|end| end > owner.len()) {
            crate::bail!(
                "host blocks: {n_blocks} blocks at byte {offset} run past a buffer of {} bytes",
                owner.len()
            )
        }
        if !(owner.ptr() as usize + offset).is_multiple_of(std::mem::align_of::<T>()) {
            crate::bail!("host blocks: byte {offset} is not aligned for its block type")
        }
        Ok(Self {
            owner,
            offset,
            n_blocks,
            _blocks: std::marker::PhantomData,
        })
    }
}

impl<T> std::ops::Deref for HostBlocks<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `new` checked the range lies inside the owner's buffer and is
        // aligned for `T`; the owner keeps it alive and unmoved while `self`
        // holds it. Quantized blocks are plain bytes, valid for any content.
        unsafe {
            std::slice::from_raw_parts(self.owner.ptr().add(self.offset) as *const T, self.n_blocks)
        }
    }
}

impl<T> std::ops::DerefMut for HostBlocks<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as `deref`. Writing goes through `&mut self`, and a view is
        // only ever written by a quantizer filling it, never while shared.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.owner.ptr().add(self.offset) as *mut T,
                self.n_blocks,
            )
        }
    }
}

fn view<T: k_quants::GgmlType + Send + Sync + 'static>(
    owner: Arc<dyn HostBytes>,
    offset: usize,
    size_in_bytes: usize,
    dims: Vec<usize>,
) -> Result<QTensor>
where
    T::VecDotType: 'static,
{
    let blocks = HostBlocks::<T>::new(owner, offset, size_in_bytes / std::mem::size_of::<T>())?;
    QTensor::new(QStorage::Cpu(Box::new(blocks)), dims)
}

/// A processor tensor of `dtype` and `dims` whose blocks are bytes
/// `offset..` of `owner`, laid out as a GGUF file stores them — no copy.
pub fn qtensor_over(
    owner: Arc<dyn HostBytes>,
    offset: usize,
    dtype: GgmlDType,
    dims: Vec<usize>,
) -> Result<QTensor> {
    let elems = dims.iter().product::<usize>();
    let block = dtype.block_size();
    if elems % block != 0 {
        crate::bail!("host view: {elems} elements is not a whole number of {block}-element blocks")
    }
    let bytes = elems / block * dtype.type_size();
    match dtype {
        GgmlDType::Q4_0 => view::<k_quants::BlockQ4_0>(owner, offset, bytes, dims),
        GgmlDType::Q4_1 => view::<k_quants::BlockQ4_1>(owner, offset, bytes, dims),
        GgmlDType::Q5_0 => view::<k_quants::BlockQ5_0>(owner, offset, bytes, dims),
        GgmlDType::Q5_1 => view::<k_quants::BlockQ5_1>(owner, offset, bytes, dims),
        GgmlDType::Q8_0 => view::<k_quants::BlockQ8_0>(owner, offset, bytes, dims),
        GgmlDType::Q2K => view::<k_quants::BlockQ2K>(owner, offset, bytes, dims),
        GgmlDType::Q3K => view::<k_quants::BlockQ3K>(owner, offset, bytes, dims),
        GgmlDType::Q4K => view::<k_quants::BlockQ4K>(owner, offset, bytes, dims),
        GgmlDType::Q5K => view::<k_quants::BlockQ5K>(owner, offset, bytes, dims),
        GgmlDType::Q6K => view::<k_quants::BlockQ6K>(owner, offset, bytes, dims),
        GgmlDType::Mxfp4 => view::<k_quants::BlockMxfp4>(owner, offset, bytes, dims),
        GgmlDType::Nvfp4 => view::<k_quants::BlockNvfp4>(owner, offset, bytes, dims),
        GgmlDType::Iq4Nl => view::<k_quants::BlockIq4Nl>(owner, offset, bytes, dims),
        GgmlDType::Iq4Xs => view::<k_quants::BlockIq4Xs>(owner, offset, bytes, dims),
        GgmlDType::Iq2Xxs => view::<grid_quants::BlockIq2Xxs>(owner, offset, bytes, dims),
        GgmlDType::Iq2Xs => view::<grid_quants::BlockIq2Xs>(owner, offset, bytes, dims),
        GgmlDType::Iq2S => view::<grid_quants::BlockIq2S>(owner, offset, bytes, dims),
        GgmlDType::Iq3Xxs => view::<grid_quants::BlockIq3Xxs>(owner, offset, bytes, dims),
        GgmlDType::Iq3S => view::<grid_quants::BlockIq3S>(owner, offset, bytes, dims),
        GgmlDType::Iq1S => view::<grid_quants::BlockIq1S>(owner, offset, bytes, dims),
        GgmlDType::Iq1M => view::<grid_quants::BlockIq1M>(owner, offset, bytes, dims),
        GgmlDType::Q2_0 => view::<grid_quants::BlockQ2_0>(owner, offset, bytes, dims),
        GgmlDType::Pq2_0 => view::<grid_quants::BlockPq2_0>(owner, offset, bytes, dims),
        GgmlDType::Ptq1_0 => view::<grid_quants::BlockPtq1_0>(owner, offset, bytes, dims),
        _ => crate::bail!("host view: {dtype:?} is not a quantized block type"),
    }
}

/// Is `tensor` a view of memory someone else owns ([`qtensor_over`])? Such a
/// tensor is never repacked: its bytes are read in the file's layout by a card.
pub fn is_host_view(tensor: &QTensor) -> bool {
    match &tensor.storage {
        QStorage::Cpu(s) => s.is_host_view(),
        _ => false,
    }
}
