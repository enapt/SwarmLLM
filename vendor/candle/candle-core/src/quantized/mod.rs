use crate::{
    backend::BackendStorage, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use grid_quants::*;
use k_quants::*;
use std::borrow::Cow;

#[cfg(target_feature = "avx2")]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod ggml_file;
pub mod gguf_file;
pub mod grid_quants;
mod grid_tables;
pub mod host_blocks;
use host_blocks::HostBlocks;
pub mod imatrix_file;
pub mod k_quants;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
pub mod turn;
use turn::Turn;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}
/// SwarmLLM patch: where stacks were made on a card's stream
/// ([`QTensor::mark_made`]), nameable with or without CUDA.
pub use cuda::Mark as CardMark;

#[cfg(target_feature = "neon")]
pub mod neon;
pub mod repack;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
use half::{bf16, f16};

pub use k_quants::GgmlType;

/// SwarmLLM patch (#424 (3b)): run `load` with every weight it reads onto a card
/// copied through two page-locked chunks, so the file read of one overlaps the
/// copy of the last; the chunks are freed when `load` returns. A build without
/// CUDA just runs `load`.
pub fn with_pinned_load_staging<T>(load: impl FnOnce() -> T) -> T {
    cuda::with_pinned_load_staging(load)
}

/// SwarmLLM patch (#424 (3b)): chunks copied to a card through the pinned pair
/// so far in this process — the proof the scope above fired.
pub fn pinned_load_chunks() -> u64 {
    cuda::pinned_load_chunks()
}

/// SwarmLLM patch (gotcha #326, hit twice): the bytes are BORROWED, so the
/// blocks handed back cannot outlive them. Upstream took the `Cow` by value
/// and returned a slice into it: an owned buffer was freed as this returned,
/// and the copy behind it read freed memory — a row's first bytes overwritten
/// by the allocator's own bookkeeping (a guess head's copied rows, #425 (b);
/// `QTensor::stack_some` on the processor), or a fault past the allocator's
/// map threshold. Prior art: bytemuck's `cast_slice(&[A]) -> &[B]`.
fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    /// SwarmLLM patch: how this weight is stored turned ([`turn`]), where it is.
    turn: Option<HeldTurn>,
}

/// SwarmLLM patch: a weight's turn, and its signs where the weight is.
#[derive(Clone)]
struct HeldTurn {
    turn: std::sync::Arc<Turn>,
    /// Held so that it stays on the card as long as the weight does.
    #[cfg(feature = "cuda")]
    card: Option<std::sync::Arc<cuda::CardTurn>>,
}

impl HeldTurn {
    fn new(turn: &std::sync::Arc<Turn>, storage: &QStorage) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let card = match storage {
            QStorage::Cpu(_) => None,
            QStorage::Cuda(s) => Some(turn.on_card(s.device())?),
            QStorage::Metal(_) => crate::bail!("a turned weight is not read on Metal"),
        };
        #[cfg(not(feature = "cuda"))]
        if !matches!(storage, QStorage::Cpu(_)) {
            crate::bail!("a turned weight is not read there")
        }
        Ok(Self {
            turn: turn.clone(),
            #[cfg(feature = "cuda")]
            card,
        })
    }

    fn is(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.turn, &other.turn)
    }

    /// The products of `ws`, all turned so, by `xs`, where the card has a kernel for them that
    /// takes them together ([`cuda::CardTurn::planar_products`]).
    #[cfg(feature = "cuda")]
    fn planar_products(&self, ws: &[&QTensor], xs: &Tensor) -> Result<Option<Vec<Tensor>>> {
        let Some(card) = &self.card else { return Ok(None) };
        let (storage, layout) = xs.storage_and_layout();
        let crate::Storage::Cuda(xs) = &*storage else { return Ok(None) };
        let mut weights = Vec::with_capacity(ws.len());
        for w in ws {
            let (QStorage::Cuda(weight), (n, _)) = (&w.storage, w.shape.dims2()?) else { return Ok(None) };
            weights.push((weight, n));
        }
        if layout.shape().dims().last() != Some(&self.turn.width()) {
            crate::bail!("{layout:?} for weights {} wide", self.turn.width())
        }
        let Some(products) = card.planar_products(&weights, xs, layout)? else { return Ok(None) };
        let tensors = products.into_iter().zip(&weights).map(|(product, &(_, n))| {
            let mut dims = layout.shape().dims().to_vec();
            dims.pop();
            dims.push(n);
            let none = crate::op::BackpropOp::none();
            crate::tensor::from_storage(crate::Storage::Cuda(product), dims, none, false)
        });
        Ok(Some(tensors.collect()))
    }
}

/// Are two weights' inputs turned alike (not at all, both)?
fn turned_alike(a: &Option<HeldTurn>, b: &Option<HeldTurn>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.is(b),
        _ => false,
    }
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
}

impl QStorage {
    /// SwarmLLM patch: [`Self::from_data`], except that a card's copy runs on
    /// its copy stream (`CudaDevice::clone_htod_beside`) — a card/processor
    /// split's prompt sends a processor-held weight this way so the copy does
    /// not wait for the work queued on the card. Any other device is
    /// `from_data`'s.
    pub fn from_data_beside(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        match device {
            Device::Cuda(d) => cuda::load_quantized_beside(d, &data, dtype),
            _ => Self::from_data(data, device, dtype),
        }
    }

    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(data))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(&data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(&data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(&data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(&data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(&data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(&data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(&data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(&data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(&data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(&data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(&data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(&data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(&data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(&data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(&data)),
                GgmlDType::Mxfp4 => metal::load_quantized(d, as_t_slice::<BlockMxfp4>(&data)),
                GgmlDType::Nvfp4 => metal::load_quantized(d, as_t_slice::<BlockNvfp4>(&data)),
                GgmlDType::Iq4Nl => metal::load_quantized(d, as_t_slice::<BlockIq4Nl>(&data)),
                GgmlDType::Iq4Xs => metal::load_quantized(d, as_t_slice::<BlockIq4Xs>(&data)),
                GgmlDType::Iq2Xxs => metal::load_quantized(d, as_t_slice::<BlockIq2Xxs>(&data)),
                GgmlDType::Iq2Xs => metal::load_quantized(d, as_t_slice::<BlockIq2Xs>(&data)),
                GgmlDType::Iq2S => metal::load_quantized(d, as_t_slice::<BlockIq2S>(&data)),
                GgmlDType::Iq3Xxs => metal::load_quantized(d, as_t_slice::<BlockIq3Xxs>(&data)),
                GgmlDType::Iq3S => metal::load_quantized(d, as_t_slice::<BlockIq3S>(&data)),
                GgmlDType::Iq1S => metal::load_quantized(d, as_t_slice::<BlockIq1S>(&data)),
                GgmlDType::Iq1M => metal::load_quantized(d, as_t_slice::<BlockIq1M>(&data)),
                GgmlDType::Q2_0 => metal::load_quantized(d, as_t_slice::<BlockQ2_0>(&data)),
                GgmlDType::Pq2_0 => metal::load_quantized(d, as_t_slice::<BlockPq2_0>(&data)),
                GgmlDType::Ptq1_0 => metal::load_quantized(d, as_t_slice::<BlockPtq1_0>(&data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(&data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(&data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(&data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(&data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(&data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(&data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(&data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(&data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(&data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(&data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(&data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(&data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(&data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(&data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(&data)),
                GgmlDType::Mxfp4 => cuda::load_quantized(d, as_t_slice::<BlockMxfp4>(&data)),
                GgmlDType::Nvfp4 => cuda::load_quantized(d, as_t_slice::<BlockNvfp4>(&data)),
                GgmlDType::Iq4Nl => cuda::load_quantized(d, as_t_slice::<BlockIq4Nl>(&data)),
                GgmlDType::Iq4Xs => cuda::load_quantized(d, as_t_slice::<BlockIq4Xs>(&data)),
                GgmlDType::Iq2Xxs => cuda::load_quantized(d, as_t_slice::<BlockIq2Xxs>(&data)),
                GgmlDType::Iq2Xs => cuda::load_quantized(d, as_t_slice::<BlockIq2Xs>(&data)),
                GgmlDType::Iq2S => cuda::load_quantized(d, as_t_slice::<BlockIq2S>(&data)),
                GgmlDType::Iq3Xxs => cuda::load_quantized(d, as_t_slice::<BlockIq3Xxs>(&data)),
                GgmlDType::Iq3S => cuda::load_quantized(d, as_t_slice::<BlockIq3S>(&data)),
                GgmlDType::Iq1S => cuda::load_quantized(d, as_t_slice::<BlockIq1S>(&data)),
                GgmlDType::Iq1M => cuda::load_quantized(d, as_t_slice::<BlockIq1M>(&data)),
                GgmlDType::Q2_0 => cuda::load_quantized(d, as_t_slice::<BlockQ2_0>(&data)),
                GgmlDType::Pq2_0 => cuda::load_quantized(d, as_t_slice::<BlockPq2_0>(&data)),
                GgmlDType::Ptq1_0 => cuda::load_quantized(d, as_t_slice::<BlockPtq1_0>(&data)),
            },
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            // The file's layout, whatever this storage keeps (#559).
            QStorage::Cpu(storage) => Ok(storage.bytes()),
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    /// SwarmLLM patch: GGML type 39 (gpt-oss's experts), `k_quants::BlockMxfp4`.
    Mxfp4,
    /// SwarmLLM patch: GGML type 40 (Inkling 2's experts), `k_quants::BlockNvfp4`.
    Nvfp4,
    /// SwarmLLM patch: GGML type 20, `k_quants::BlockIq4Nl` (#404).
    Iq4Nl,
    /// SwarmLLM patch: GGML type 23, `k_quants::BlockIq4Xs` (#404).
    Iq4Xs,
    // SwarmLLM patch: the formats below three bits a weight, `grid_quants` (#404).
    /// GGML type 16, IQ2_XXS.
    Iq2Xxs,
    /// GGML type 17, IQ2_XS.
    Iq2Xs,
    /// GGML type 22, IQ2_S.
    Iq2S,
    /// GGML type 18, IQ3_XXS.
    Iq3Xxs,
    /// GGML type 21, IQ3_S.
    Iq3S,
    /// GGML type 19, IQ1_S.
    Iq1S,
    /// GGML type 29, IQ1_M.
    Iq1M,
    /// GGML type 42, Q2_0.
    Q2_0,
    /// Type 142 of the Ternary Bonsai uploads, PQ2_0.
    Pq2_0,
    /// Type 143 of the same, PTQ1_0: five values a byte.
    Ptq1_0,
}

impl GgmlDType {
    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            // https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h (GGML_TYPE_MXFP4)
            39 => Self::Mxfp4,
            40 => Self::Nvfp4,
            // ggml.h `GGML_TYPE_IQ4_NL` and `GGML_TYPE_IQ4_XS`.
            20 => Self::Iq4Nl,
            23 => Self::Iq4Xs,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            22 => Self::Iq2S,
            18 => Self::Iq3Xxs,
            21 => Self::Iq3S,
            19 => Self::Iq1S,
            29 => Self::Iq1M,
            42 => Self::Q2_0,
            142 => Self::Pq2_0,
            143 => Self::Ptq1_0,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
            Self::Mxfp4 => 39,
            Self::Nvfp4 => 40,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq2S => 22,
            Self::Iq3Xxs => 18,
            Self::Iq3S => 21,
            Self::Iq1S => 19,
            Self::Iq1M => 29,
            Self::Q2_0 => 42,
            Self::Pq2_0 => 142,
            Self::Ptq1_0 => 143,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
            Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => Box::new(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => Box::new(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => Box::new(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => Box::new(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => Box::new(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => Box::new(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => Box::new(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => Box::new(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => Box::new(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => Box::new(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => Box::new(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => Box::new(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
            Self::Mxfp4 => Box::new(vec![BlockMxfp4::zeros(); elem_count / BlockMxfp4::BLCK_SIZE]),
            Self::Nvfp4 => Box::new(vec![BlockNvfp4::zeros(); elem_count / BlockNvfp4::BLCK_SIZE]),
            Self::Iq4Nl => Box::new(vec![BlockIq4Nl::zeros(); elem_count / BlockIq4Nl::BLCK_SIZE]),
            Self::Iq4Xs => Box::new(vec![BlockIq4Xs::zeros(); elem_count / BlockIq4Xs::BLCK_SIZE]),
            Self::Iq2Xxs => Box::new(vec![BlockIq2Xxs::zeros(); elem_count / BlockIq2Xxs::BLCK_SIZE]),
            Self::Iq2Xs => Box::new(vec![BlockIq2Xs::zeros(); elem_count / BlockIq2Xs::BLCK_SIZE]),
            Self::Iq2S => Box::new(vec![BlockIq2S::zeros(); elem_count / BlockIq2S::BLCK_SIZE]),
            Self::Iq3Xxs => Box::new(vec![BlockIq3Xxs::zeros(); elem_count / BlockIq3Xxs::BLCK_SIZE]),
            Self::Iq3S => Box::new(vec![BlockIq3S::zeros(); elem_count / BlockIq3S::BLCK_SIZE]),
            Self::Iq1S => Box::new(vec![BlockIq1S::zeros(); elem_count / BlockIq1S::BLCK_SIZE]),
            Self::Iq1M => Box::new(vec![BlockIq1M::zeros(); elem_count / BlockIq1M::BLCK_SIZE]),
            Self::Q2_0 => Box::new(vec![BlockQ2_0::zeros(); elem_count / BlockQ2_0::BLCK_SIZE]),
            Self::Pq2_0 => Box::new(vec![BlockPq2_0::zeros(); elem_count / BlockPq2_0::BLCK_SIZE]),
            Self::Ptq1_0 => Box::new(vec![BlockPtq1_0::zeros(); elem_count / BlockPtq1_0::BLCK_SIZE]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(as_t_slice::<f32>(&data).to_vec()),
            Self::F16 => Box::new(as_t_slice::<f16>(&data).to_vec()),
            Self::Q4_0 => Box::new(as_t_slice::<BlockQ4_0>(&data).to_vec()),
            Self::Q4_1 => Box::new(as_t_slice::<BlockQ4_1>(&data).to_vec()),
            Self::Q5_0 => Box::new(as_t_slice::<BlockQ5_0>(&data).to_vec()),
            Self::Q5_1 => Box::new(as_t_slice::<BlockQ5_1>(&data).to_vec()),
            Self::Q8_0 => Box::new(as_t_slice::<BlockQ8_0>(&data).to_vec()),
            Self::Q8_1 => Box::new(as_t_slice::<BlockQ8_1>(&data).to_vec()),
            Self::Q2K => Box::new(as_t_slice::<BlockQ2K>(&data).to_vec()),
            Self::Q3K => Box::new(as_t_slice::<BlockQ3K>(&data).to_vec()),
            Self::Q4K => Box::new(as_t_slice::<BlockQ4K>(&data).to_vec()),
            Self::Q5K => Box::new(as_t_slice::<BlockQ5K>(&data).to_vec()),
            Self::Q6K => Box::new(as_t_slice::<BlockQ6K>(&data).to_vec()),
            Self::Q8K => Box::new(as_t_slice::<BlockQ8K>(&data).to_vec()),
            Self::BF16 => Box::new(as_t_slice::<bf16>(&data).to_vec()),
            Self::Mxfp4 => Box::new(as_t_slice::<BlockMxfp4>(&data).to_vec()),
            Self::Nvfp4 => Box::new(as_t_slice::<BlockNvfp4>(&data).to_vec()),
            Self::Iq4Nl => Box::new(as_t_slice::<BlockIq4Nl>(&data).to_vec()),
            Self::Iq4Xs => Box::new(as_t_slice::<BlockIq4Xs>(&data).to_vec()),
            Self::Iq2Xxs => Box::new(as_t_slice::<BlockIq2Xxs>(&data).to_vec()),
            Self::Iq2Xs => Box::new(as_t_slice::<BlockIq2Xs>(&data).to_vec()),
            Self::Iq2S => Box::new(as_t_slice::<BlockIq2S>(&data).to_vec()),
            Self::Iq3Xxs => Box::new(as_t_slice::<BlockIq3Xxs>(&data).to_vec()),
            Self::Iq3S => Box::new(as_t_slice::<BlockIq3S>(&data).to_vec()),
            Self::Iq1S => Box::new(as_t_slice::<BlockIq1S>(&data).to_vec()),
            Self::Iq1M => Box::new(as_t_slice::<BlockIq1M>(&data).to_vec()),
            Self::Q2_0 => Box::new(as_t_slice::<BlockQ2_0>(&data).to_vec()),
            Self::Pq2_0 => Box::new(as_t_slice::<BlockPq2_0>(&data).to_vec()),
            Self::Ptq1_0 => Box::new(as_t_slice::<BlockPtq1_0>(&data).to_vec()),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
            Self::Mxfp4 => std::mem::size_of::<BlockMxfp4>(),
            Self::Nvfp4 => std::mem::size_of::<BlockNvfp4>(),
            Self::Iq4Nl => std::mem::size_of::<BlockIq4Nl>(),
            Self::Iq4Xs => std::mem::size_of::<BlockIq4Xs>(),
            Self::Iq2Xxs => std::mem::size_of::<BlockIq2Xxs>(),
            Self::Iq2Xs => std::mem::size_of::<BlockIq2Xs>(),
            Self::Iq2S => std::mem::size_of::<BlockIq2S>(),
            Self::Iq3Xxs => std::mem::size_of::<BlockIq3Xxs>(),
            Self::Iq3S => std::mem::size_of::<BlockIq3S>(),
            Self::Iq1S => std::mem::size_of::<BlockIq1S>(),
            Self::Iq1M => std::mem::size_of::<BlockIq1M>(),
            Self::Q2_0 => std::mem::size_of::<BlockQ2_0>(),
            Self::Pq2_0 => std::mem::size_of::<BlockPq2_0>(),
            Self::Ptq1_0 => std::mem::size_of::<BlockPtq1_0>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Mxfp4 => k_quants::QK_MXFP4,
            Self::Nvfp4 => k_quants::QK_NVFP4,
            Self::Iq4Nl => k_quants::QK4_NL,
            Self::Q2_0 => QK2_0,
            Self::Pq2_0 | Self::Ptq1_0 => QK_TERNARY,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::Iq4Xs => {
                k_quants::QK_K
            }
            Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq1S
            | Self::Iq1M => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
    /// SwarmLLM patch: the blocks an activation is quantized to before a
    /// product with this weight (`GgmlType::VecDotType`).
    fn input_blocks(&self) -> InputBlocks;
    /// SwarmLLM patch: activation rows (`xs`, rows of `k`) quantized for this
    /// weight type, as `k_quants::matmul` quantizes its input.
    fn quantize_rows(&self, xs: &[f32], k: usize) -> Box<dyn QuantizedBlocks>;
    /// SwarmLLM patch: weight rows `first..` against activation rows
    /// `lhs_rows` of `lhs` (from `quantize_rows` of a weight with the same
    /// `input_blocks`), column-major: weight row `first + j` times activation
    /// row `lhs_rows.start + r` lands at `dst[j * lhs_rows.len() + r]`.
    fn matmul_rows(
        &self,
        k: usize,
        lhs: &(dyn std::any::Any + Send + Sync),
        lhs_rows: std::ops::Range<usize>,
        first: usize,
        dst: &mut [f32],
    ) -> Result<()>;
    /// SwarmLLM patch (#559): the weight's bytes in the FILE's layout — every raw-byte
    /// reader (`QStorage::data`) gets these. A plain weight lends its own; a repacked one
    /// (`repack::Repacked`) hands back a plain copy.
    fn bytes(&self) -> Cow<'_, [u8]> {
        // SAFETY: `as_ptr` and `storage_size_in_bytes` describe this storage's own blocks.
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(self.as_ptr(), self.storage_size_in_bytes()) })
    }
    /// SwarmLLM patch (#559): rows `rows` (each `row_bytes` long in the file's layout), in
    /// that order, as file-layout bytes — without copying the whole weight.
    fn rows_bytes(&self, row_bytes: usize, rows: &mut dyn Iterator<Item = usize>) -> Result<Vec<u8>> {
        let all = self.bytes();
        let mut out = Vec::new();
        for row in rows {
            let Some(r) = all.get(row * row_bytes..(row + 1) * row_bytes) else {
                crate::bail!("rows_bytes: row {row} of {} bytes", all.len())
            };
            out.extend_from_slice(r);
        }
        Ok(out)
    }
    /// SwarmLLM patch (#559): this storage as a repacked Q4_K or Q6_K weight, where it is
    /// one — laid out other than the file's.
    fn as_repacked(&self) -> Option<repack::RepackedRef<'_>> {
        None
    }
    /// SwarmLLM patch: this storage as [`repack::FourRows`], where it is repacked.
    fn four_rows(&self) -> Option<repack::FourRows<'_>> {
        None
    }
    /// SwarmLLM patch: the weight's rows added up, each times its own number of `by` — what one
    /// row's product summed by the same numbers must come to (Freivalds' check). `None` where
    /// the weight is not repacked or `by` is not one number a row.
    fn rows_summed(&self, by: &[f32]) -> Option<Vec<f32>> {
        let _ = by;
        None
    }
    /// SwarmLLM patch (#800 (d)): [`Self::matmul_t`] for a caller that reads each output row's `best`
    /// highest scores alone: those are exact, the same bits, and every other one is below them (or its
    /// own). Only an output head kept for it does less for that ([`repack::HeadInTwo`]).
    fn likeliest(&self, mkn: (usize, usize, usize), lhs: &[f32], best: usize, dst: &mut [f32]) -> Result<()> {
        let _ = best;
        self.matmul_t(mkn, lhs, dst)
    }
    /// SwarmLLM patch (#800 (d)): is this weight in a layout of its own that no product's repacks
    /// ([`repack::HeadInTwo`])?
    fn stays_as_it_is(&self) -> bool {
        false
    }
    /// SwarmLLM patch (#366 (5)): are these blocks a view of a buffer owned
    /// elsewhere ([`host_blocks::HostBlocks`])? Such a weight is never repacked.
    fn is_host_view(&self) -> bool {
        false
    }
}

/// SwarmLLM patch: what a weight reads its input as. Rows made for one weight serve every other
/// that says the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputBlocks {
    blocks: std::any::TypeId,
    /// The values a block holds.
    values: usize,
}

impl InputBlocks {
    pub fn of<B: GgmlType + 'static>() -> Self {
        Self {
            blocks: std::any::TypeId::of::<B>(),
            values: B::BLCK_SIZE,
        }
    }
}

/// SwarmLLM patch: a type-erased buffer of quantized activation rows (a
/// `Vec<GgmlType::VecDotType>`), able to copy out some of its rows.
pub trait QuantizedBlocks: std::any::Any + Send + Sync {
    fn as_any(&self) -> &(dyn std::any::Any + Send + Sync);
    /// The rows `rows`, each `row_blocks` blocks long, in that order.
    fn gather(&self, row_blocks: usize, rows: &[usize]) -> Box<dyn QuantizedBlocks>;
}

impl<B: Clone + Send + Sync + 'static> QuantizedBlocks for Vec<B> {
    fn as_any(&self) -> &(dyn std::any::Any + Send + Sync) {
        self
    }

    fn gather(&self, row_blocks: usize, rows: &[usize]) -> Box<dyn QuantizedBlocks> {
        let mut out = Vec::with_capacity(rows.len() * row_blocks);
        for &r in rows {
            out.extend_from_slice(&self[r * row_blocks..(r + 1) * row_blocks]);
        }
        Box::new(out)
    }
}


/// Fewest rows [`QuantizedType::quantize_rows`] quantizes in parallel: a
/// decoded token's few rows are not worth a fork. Either way each row is the
/// same `from_float`, so the bits do not depend on it.
const QUANTIZE_ROWS_IN_PARALLEL: usize = 16;

/// SwarmLLM patch (#366 (5)): one implementation for blocks a weight owns
/// (`Vec<T>`) and blocks it views in a buffer owned elsewhere
/// ([`host_blocks::HostBlocks`]) — the same arithmetic over the same slice.
macro_rules! quantized_type_over_blocks {
    ($store:ident, $view:expr) => {
    impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for $store<T>
    where
        T::VecDotType: 'static,
    {
        fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
            k_quants::matmul(mkn, lhs, &self[..], dst)
        }

        fn input_blocks(&self) -> InputBlocks {
            InputBlocks::of::<T::VecDotType>()
        }

        // The quantization of `k_quants::matmul`, kept apart so that one quantized
        // input can serve several weights: same zeroed blocks, same direct copy or
        // one `from_float` per row.
        fn quantize_rows(&self, xs: &[f32], k: usize) -> Box<dyn QuantizedBlocks> {
            let act_blocks = k.div_ceil(T::VecDotType::BLCK_SIZE);
            let rows = xs.len() / k;
            let mut blocks = vec![T::VecDotType::zeros(); rows * act_blocks];
            if T::DIRECT_COPY {
                T::VecDotType::direct_copy(xs, &mut blocks);
            } else if rows < QUANTIZE_ROWS_IN_PARALLEL {
                for (b, x) in blocks.chunks_mut(act_blocks).zip(xs.chunks(k)) {
                    T::VecDotType::from_float(x, b);
                }
            } else {
                use rayon::prelude::*;
                blocks
                    .par_chunks_mut(act_blocks)
                    .zip(xs.par_chunks(k))
                    .for_each(|(b, x)| T::VecDotType::from_float(x, b));
            }
            Box::new(blocks)
        }

        // The loops of `k_quants::matmul` over a range of its columns: one
        // `T::vec_dot` per output for one row, `T::vec_dot_rows2` over column
        // pairs and blocks of `k_quants::row_block_for` rows for more
        // (`k_quants::matmul`'s blocks, which keep them in L2) — the same
        // operands, so the same bits.
        fn matmul_rows(
            &self,
            k: usize,
            lhs: &(dyn std::any::Any + Send + Sync),
            lhs_rows: std::ops::Range<usize>,
            first: usize,
            dst: &mut [f32],
        ) -> Result<()> {
            let Some(lhs) = lhs.downcast_ref::<Vec<T::VecDotType>>() else {
                crate::bail!(
                    "matmul_rows: the activation was not quantized for {:?}",
                    T::DTYPE
                )
            };
            let k_in_blocks = k.div_ceil(T::BLCK_SIZE);
            let act_blocks = k.div_ceil(T::VecDotType::BLCK_SIZE);
            let rows = lhs_rows.len();
            if rows == 0
                || lhs_rows.end * act_blocks > lhs.len()
                || !dst.len().is_multiple_of(rows)
                || (first + dst.len() / rows) * k_in_blocks > (**self).len()
            {
                crate::bail!(
                    "matmul_rows: rows {lhs_rows:?} of {} blocks against weight rows {first}..{} \
                     of {k} wide in {} blocks",
                    lhs.len(),
                    first + dst.len() / rows.max(1),
                    (**self).len()
                )
            }
            let lhs = &lhs[lhs_rows.start * act_blocks..lhs_rows.end * act_blocks];
            let col = |j: usize| &self[(first + j) * k_in_blocks..(first + j + 1) * k_in_blocks];
            if rows == 1 {
                for (j, out) in dst.iter_mut().enumerate() {
                    *out = T::vec_dot(k, col(j), lhs);
                }
                return Ok(());
            }
            let row_block = k_quants::row_block_for::<T>(act_blocks);
            let width = dst.len() / rows;
            let mut base = 0;
            while base < rows {
                let n = row_block.min(rows - base);
                let block = &lhs[base * act_blocks..(base + n) * act_blocks];
                // SwarmLLM patch (2026-11-30): two columns a call, as
                // `k_quants::matmul` makes them (a type's `vec_dot_rows2`: i8mm on
                // ARM for Q4_K / Q6_K, AVX2 for Q8_0), an odd last column alone —
                // each output the same bits either way (the `vec_dot_rows2`
                // contract). Prior art: llama.cpp's plain expert product
                // (`ggml_compute_forward_mul_mat_id_one_chunk`) calls its dot with
                // `nrc = 1` even where the dense one takes `nrc = 2`; only its
                // repacked-weight path tiles experts. Here experts take the dense
                // path's tile.
                let mut j = 0;
                while j + 1 < width {
                    let (first, second) = dst[j * rows..(j + 2) * rows].split_at_mut(rows);
                    k_quants::vec_dot_rows2_chosen::<T>(
                        k,
                        col(j),
                        col(j + 1),
                        block,
                        n,
                        &mut first[base..base + n],
                        &mut second[base..base + n],
                    );
                    j += 2;
                }
                if j < width {
                    let out = &mut dst[j * rows + base..j * rows + base + n];
                    k_quants::vec_dot_rows_chosen::<T>(k, col(j), block, n, out);
                }
                base += n;
            }
            Ok(())
        }
        fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
            k_quants::matmul_f16(mkn, lhs, &self[..], dst)
        }

        fn size(&self) -> usize {
            (**self).len() * core::mem::size_of::<T>()
        }

        fn from_float(&mut self, xs: &[f32]) {
            T::from_float(xs, self)
        }

        fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
            T::from_float_imatrix(xs, self, imatrix_weights, n_per_row)
        }

        fn dtype(&self) -> GgmlDType {
            T::DTYPE
        }

        fn block_size(&self) -> usize {
            T::BLCK_SIZE
        }

        fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
            let mut ys = vec![0.0f32; elem_count];
            T::to_float(&self[..], &mut ys);
            Ok(CpuStorage::F32(ys))
        }

        fn storage_size_in_bytes(&self) -> usize {
            (**self).len() * std::mem::size_of::<T>()
        }

        fn as_ptr(&self) -> *const u8 {
            (**self).as_ptr() as *const u8
        }

        fn is_host_view(&self) -> bool {
            $view
        }
    }
    };
}

quantized_type_over_blocks!(Vec, false);
quantized_type_over_blocks!(HostBlocks, true);

/// SwarmLLM patch: activation rows, quantized ONCE for a weight type
/// (`QTensor::quantize_rows`) and usable against any processor weight with
/// the same `input_blocks` — gate and up of every expert, usually.
pub struct QuantizedRows {
    blocks: Box<dyn QuantizedBlocks>,
    made: InputBlocks,
    k: usize,
    rows: usize,
    /// Turned for the weight they were made for, where it is stored turned.
    turn: Option<HeldTurn>,
}

impl QuantizedRows {
    /// Can these rows be multiplied by `weight` as they are?
    pub fn fits(&self, weight: &QTensor) -> bool {
        match (&weight.storage, weight.shape.dims2()) {
            (QStorage::Cpu(w), Ok((_, k))) => {
                w.input_blocks() == self.made
                    && k == self.k
                    && turned_alike(&self.turn, &weight.turn)
            }
            _ => false,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The rows `rows`, in that order, as rows of their own — an expert's
    /// tokens out of a prompt quantized once. A copy of blocks, so each row
    /// keeps its exact bits.
    pub fn gather(&self, rows: &[usize]) -> Result<Self> {
        if rows.is_empty() || rows.iter().any(|&r| r >= self.rows) {
            crate::bail!("gather: rows {rows:?} of {}", self.rows)
        }
        let row_blocks = self.k.div_ceil(self.made.values);
        Ok(Self {
            blocks: self.blocks.gather(row_blocks, rows),
            made: self.made,
            k: self.k,
            rows: rows.len(),
            turn: self.turn.clone(),
        })
    }
}

/// SwarmLLM patch: one job of [`matmul_many`] — `weight` times the rows
/// `lhs_rows` of `lhs`, COLUMN-major: output `j` of row `r` at
/// `dst[j * lhs_rows.len() + r]` (one row: the plain output vector).
pub struct MatMulJob<'a> {
    pub weight: &'a QTensor,
    pub lhs: &'a QuantizedRows,
    pub lhs_rows: std::ops::Range<usize>,
    pub dst: &'a mut [f32],
}

impl QTensor {
    /// SwarmLLM patch: `xs` (rows as wide as this weight) quantized as
    /// `forward` would quantize them. Processor weights only.
    pub fn quantize_rows(&self, xs: &[f32]) -> Result<QuantizedRows> {
        let QStorage::Cpu(w) = &self.storage else {
            crate::bail!("quantize_rows: processor weights only")
        };
        let (_, k) = self.shape.dims2()?;
        if k == 0 || xs.is_empty() || !xs.len().is_multiple_of(k) {
            crate::bail!("quantize_rows: {} values for a weight {k} wide", xs.len())
        }
        let turned = self.turn.as_ref().map(|held| held.turn.inputs(xs)).transpose()?;
        let xs = turned.as_deref().unwrap_or(xs);
        Ok(QuantizedRows {
            blocks: w.quantize_rows(xs, k),
            made: w.input_blocks(),
            k,
            rows: xs.len() / k,
            turn: self.turn.clone(),
        })
    }
}

/// Weight rows per task of [`matmul_many`] — llama.cpp's chunk for a product
/// with one activation row (`ggml_compute_forward_mul_mat_id`, `chunk_size =
/// 64` when `nr1 == 1`) and `k_quants::matmul`'s `COL_BLOCK`. Fixed, so no
/// result depends on the thread count.
pub const MATMUL_COLS_PER_TASK: usize = 64;

/// SwarmLLM patch: many products against processor weights in ONE parallel
/// region over 64-row chunks of every job's weight.
///
/// A mixture-of-experts layer multiplies each token by its chosen experts'
/// small matrices — 8 of 128 on Qwen3-30B-A3B, three each. Each expert as its
/// own `QMatMul::forward` is a parallel region of a few hundred rows with
/// tensor plumbing around it — for a 681-token prompt, 384 regions a layer of
/// ~12 tasks each; llama.cpp's `mul_mat_id` instead runs every chosen expert
/// of one projection in ONE thread region, its threads walking the experts'
/// row chunks with no barrier between experts. This is that shape (FUTURE_WORK
/// #138), each task applying its 64 weight rows to all of its job's
/// activation rows, as `k_quants::matmul` does.
///
/// Each output is the `T::vec_dot` (one row) or `T::vec_dot_rows2` /
/// `T::vec_dot_rows` (several) over the operands `forward` uses, so the result
/// is bit-identical to calling it per job.
pub fn matmul_many(jobs: Vec<MatMulJob<'_>>) -> Result<()> {
    use rayon::prelude::*;
    let mut tasks = Vec::new();
    for MatMulJob {
        weight,
        lhs,
        lhs_rows,
        dst,
    } in jobs
    {
        let QStorage::Cpu(w) = &weight.storage else {
            crate::bail!("matmul_many: processor weights only")
        };
        let (n, k) = weight.shape.dims2()?;
        let rows = lhs_rows.len();
        if rows == 0 || lhs_rows.end > lhs.rows || dst.len() != n * rows || !lhs.fits(weight) {
            crate::bail!(
                "matmul_many: {n} x {k} weight ({:?}), {} outputs, rows {lhs_rows:?} of {} \
                 {} wide for {:?}",
                weight.dtype(),
                dst.len(),
                lhs.rows,
                lhs.k,
                lhs.made
            )
        }
        for (chunk, out) in dst.chunks_mut(MATMUL_COLS_PER_TASK * rows).enumerate() {
            let first = chunk * MATMUL_COLS_PER_TASK;
            tasks.push((w.as_ref(), lhs.blocks.as_any(), k, lhs_rows.clone(), first, out));
        }
    }
    tasks
        .into_par_iter()
        .try_for_each(|(w, lhs, k, rows, first, out)| w.matmul_rows(k, lhs, rows, first, out))
}

/// SwarmLLM patch: one task of [`matmul_many`] on the calling thread — the
/// `dst.len()` outputs from weight row `first` on, of `weight` times row
/// `lhs_row` of `lhs` — for a caller that spreads the tasks itself. `first` is a
/// multiple of [`MATMUL_COLS_PER_TASK`], as every task's is.
pub fn matmul_task(
    weight: &QTensor,
    lhs: &QuantizedRows,
    lhs_row: usize,
    first: usize,
    dst: &mut [f32],
) -> Result<()> {
    let QStorage::Cpu(w) = &weight.storage else {
        crate::bail!("matmul_task: processor weights only")
    };
    let (n, k) = weight.shape.dims2()?;
    if lhs_row >= lhs.rows
        || !lhs.fits(weight)
        || !first.is_multiple_of(MATMUL_COLS_PER_TASK)
        || dst.len() > MATMUL_COLS_PER_TASK
        || first + dst.len() > n
    {
        crate::bail!("matmul_task: outputs {first}+{} of a {n} x {k} weight", dst.len())
    }
    w.matmul_rows(k, lhs.blocks.as_any(), lhs_row..lhs_row + 1, first, dst)
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self { storage, shape, turn: None })
    }

    /// SwarmLLM patch: this tensor, its bytes those of a weight stored turned by `turn`
    /// (`None`: as it is).
    pub fn turned_by(mut self, turn: Option<&std::sync::Arc<Turn>>) -> Result<Self> {
        self.turn = match turn {
            None => None,
            Some(turn) if self.shape.dims().last() != Some(&turn.width()) => {
                crate::bail!("{:?} turned as a weight {} wide", self.shape, turn.width())
            }
            Some(turn) => Some(HeldTurn::new(turn, &self.storage)?),
        };
        Ok(self)
    }

    /// SwarmLLM patch: how this weight is stored turned, where it is.
    pub fn turn(&self) -> Option<&std::sync::Arc<Turn>> {
        self.turn.as_ref().map(|t| &t.turn)
    }

    /// SwarmLLM patch: rows `rows` of a 2-D tensor, in that order, as a tensor of their own on
    /// `device`, still quantized and turned as this one is. Out of the file's layout, whatever
    /// layout the processor keeps (#559).
    pub fn rows_on(&self, rows: &[usize], device: &Device) -> Result<Self> {
        let (_, cols) = self.shape.dims2()?;
        let bytes = self.rows_stored(rows)?;
        let storage = QStorage::from_data(Cow::Owned(bytes), device, self.dtype())?;
        Self::new(storage, (rows.len(), cols))?.turned_by(self.turn())
    }

    /// SwarmLLM patch: this tensor copied to `device`, turned as this one is; `beside` on a
    /// stream of the copy's own ([`QStorage::from_data_beside`]).
    pub fn copied_to(&self, device: &Device, beside: bool) -> Result<Self> {
        let (bytes, dtype) = (self.storage.data()?, self.dtype());
        let storage = if beside {
            QStorage::from_data_beside(bytes, device, dtype)?
        } else {
            QStorage::from_data(bytes, device, dtype)?
        };
        Self::new(storage, self.shape.clone())?.turned_by(self.turn())
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            turn: None,
        })
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            turn: None,
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            turn: None,
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            turn: None,
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        let none = crate::op::BackpropOp::none();
        let mut values = crate::tensor::from_storage(storage, self.shape.clone(), none, false);
        if let Some(held) = &self.turn {
            values = held.turn.back_of(&values)?;
        }
        values.to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) if self.turn.is_none() => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(&self.device())?.to_dtype(crate::DType::F16)?;
                s.to_device(device)
            }
        }
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    /// The tensor's bytes in the file's layout. Not a turned weight's (SwarmLLM patch): what
    /// reads them would take them for the weight ([`Self::rows_on`], [`Self::copied_to`]).
    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        if let Some(held) = &self.turn {
            crate::bail!("the bytes of a weight stored turned ({:?})", held.turn)
        }
        self.storage.data()
    }

    /// SwarmLLM patch: a processor weight as its own kernels read it, in place — `None` where it
    /// is not repacked, not on the processor, or stored turned.
    pub fn four_rows(&self) -> Option<repack::FourRows<'_>> {
        match &self.storage {
            QStorage::Cpu(s) if self.turn.is_none() => s.four_rows(),
            _ => None,
        }
    }

    /// SwarmLLM patch: [`QuantizedType::rows_summed`] of a processor weight.
    pub fn rows_summed(&self, by: &[f32]) -> Option<Vec<f32>> {
        match &self.storage {
            QStorage::Cpu(s) => {
                let mut sums = s.rows_summed(by)?;
                if let Some(held) = &self.turn {
                    held.turn.back(&mut sums).ok()?;
                }
                Some(sums)
            }
            _ => None,
        }
    }

    /// SwarmLLM patch (#559): rows `rows` of a 2-D quantized tensor, in that order, as the
    /// file's layout — on the processor without copying the whole tensor out of a repacked
    /// layout; elsewhere sliced from [`Self::data`]. Not a turned weight's, as there.
    pub fn rows_bytes(&self, rows: &[usize]) -> Result<Vec<u8>> {
        if let Some(held) = &self.turn {
            crate::bail!("the bytes of a weight stored turned ({:?})", held.turn)
        }
        self.rows_stored(rows)
    }

    fn rows_stored(&self, rows: &[usize]) -> Result<Vec<u8>> {
        let (n, cols) = self.shape.dims2()?;
        let block = self.dtype().block_size();
        if block == 0 || !cols.is_multiple_of(block) {
            crate::bail!("rows_bytes: rows of {cols} are not whole {block}-element blocks")
        }
        if let Some(r) = rows.iter().find(|&&r| r >= n) {
            crate::bail!("rows_bytes: row {r} of {n}")
        }
        let row_bytes = cols / block * self.dtype().type_size();
        match &self.storage {
            QStorage::Cpu(s) => s.rows_bytes(row_bytes, &mut rows.iter().copied()),
            _ => {
                let all = self.storage.data()?;
                Ok(rows.iter().flat_map(|&r| all[r * row_bytes..(r + 1) * row_bytes].to_vec()).collect())
            }
        }
    }

    /// SwarmLLM patch: a `[slots, rows, cols]` stack on `device` holding only
    /// the `[rows, cols]` tensors `parts` names, each at its slot — every part
    /// of one type and shape. The other slots are zero and must never be read:
    /// a processor-held mixture-of-experts layer stacks the experts one prompt
    /// chunk chose, for a card kernel that reads the experts it is handed ids
    /// of (`cuda::load_quantized_entries`). Each part's bytes are copied from
    /// where they are; the processor arm builds the stack on the host.
    pub fn stack_some(device: &Device, slots: usize, parts: &[(usize, &QTensor)]) -> Result<Self> {
        let Some((_, first)) = parts.first() else {
            crate::bail!("stack_some: no parts")
        };
        let (dtype, dims) = (first.dtype(), first.shape().dims().to_vec());
        let [rows, cols] = dims[..] else {
            crate::bail!("stack_some: parts must be 2-D, got {dims:?}")
        };
        let entry_bytes = first.storage_size_in_bytes();
        let bytes = parts
            .iter()
            .map(|(slot, t)| {
                if t.dtype() != dtype || t.shape().dims() != dims {
                    crate::bail!("stack_some: part {slot} is {:?} {:?}, not {dtype:?} {dims:?}", t.dtype(), t.shape())
                }
                Ok((*slot, t.data()?))
            })
            .collect::<Result<Vec<_>>>()?;
        let storage = match device {
            Device::Cuda(d) => {
                let parts: Vec<(usize, &[u8])> = bytes.iter().map(|(s, b)| (*s, b.as_ref())).collect();
                cuda::load_quantized_entries(d, dtype, slots, entry_bytes, &parts)?
            }
            Device::Cpu => {
                let mut stack = vec![0u8; slots * entry_bytes];
                for (slot, b) in &bytes {
                    if *slot >= slots || b.len() != entry_bytes {
                        crate::bail!("stack_some: slot {slot} of {slots} with {} bytes", b.len())
                    }
                    stack[slot * entry_bytes..(slot + 1) * entry_bytes].copy_from_slice(b);
                }
                QStorage::from_data(Cow::Owned(stack), device, dtype)?
            }
            Device::Metal(_) => crate::bail!("stack_some: not implemented on Metal"),
        };
        Self::new(storage, (slots, rows, cols))
    }

    /// SwarmLLM patch: [`Self::stack_some`]'s `[slots, rows, cols]` stack of
    /// `dtype` on a card with every slot zero, its parts written later by
    /// [`Self::fill_entries_beside`] — so a prompt's three expert stacks can
    /// be made (and their types read) before any of their bytes cross.
    pub fn zeroed_stack(
        device: &Device,
        dtype: GgmlDType,
        slots: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let Device::Cuda(d) = device else {
            crate::bail!("zeroed_stack: only on a card")
        };
        if cols % dtype.block_size() != 0 {
            crate::bail!("zeroed_stack: {cols} columns of {dtype:?}")
        }
        let entry_bytes = rows * (cols / dtype.block_size()) * dtype.type_size();
        let storage = cuda::load_quantized_entries(d, dtype, slots, entry_bytes, &[])?;
        Self::new(storage, (slots, rows, cols))
    }

    /// SwarmLLM patch: the current end of this card weight's stream — taken
    /// right after [`Self::zeroed_stack`]s are made, it is the point their
    /// [`Self::fill_entries_beside`] copies wait for, and no later one.
    pub fn mark_made(&self) -> Result<CardMark> {
        let QStorage::Cuda(storage) = &self.storage else {
            crate::bail!("mark_made: only a weight on a card")
        };
        storage.mark()
    }

    /// SwarmLLM patch: each of `parts` — `[rows, cols]` tensors of this
    /// stack's type and entry shape — copied into its slot of this
    /// [`Self::zeroed_stack`] on the card's copy stream, once the card's
    /// stream reached `made` ([`Self::mark_made`]). The returned `Arrival`
    /// (`None`: copied on the device's stream) must be waited for before
    /// anything reads the stack; dropping it waits too.
    pub fn fill_entries_beside(
        &self,
        parts: &[(usize, &QTensor)],
        made: &CardMark,
    ) -> Result<Option<cuda::Arrival>> {
        let QStorage::Cuda(storage) = &self.storage else {
            crate::bail!("fill_entries_beside: only a stack on a card")
        };
        let dims = self.shape().dims();
        let [_, rows, cols] = dims[..] else {
            crate::bail!("fill_entries_beside: a stack is 3-D, got {dims:?}")
        };
        let dtype = self.dtype();
        let bytes = parts
            .iter()
            .map(|(slot, t)| {
                if t.dtype() != dtype || t.shape().dims() != [rows, cols] {
                    crate::bail!(
                        "fill_entries_beside: part {slot} is {:?} {:?}, not {dtype:?} [{rows}, {cols}]",
                        t.dtype(),
                        t.shape()
                    )
                }
                Ok((*slot, t.data()?))
            })
            .collect::<Result<Vec<_>>>()?;
        let entry_bytes = rows * (cols / dtype.block_size()) * dtype.type_size();
        let parts: Vec<(usize, &[u8])> = bytes.iter().map(|(s, b)| (*s, b.as_ref())).collect();
        storage.fill_entries_beside(entry_bytes, &parts, made)
    }

    /// SwarmLLM patch: `[rows_i, cols]` weights of one type on one device,
    /// joined into ONE `[Σ rows_i, cols]` weight there, still quantized — the
    /// parts' rows one after another. A quantized row is a whole number of
    /// blocks laid out on its own, so the join is the parts' bytes in order;
    /// on a card they are copied device to device, never through the host.
    /// Projections that read one activation (Q, K, V; a gated feed-forward's
    /// gate and up) multiplied as one weight are one product (vLLM's
    /// `QKVParallelLinear` / `MergedColumnParallelLinear`; SwarmLLM
    /// `layers::merge_projections_sharing_an_input`).
    pub fn rows_joined(parts: &[&QTensor]) -> Result<Self> {
        let Some(first) = parts.first() else {
            crate::bail!("rows_joined: no parts")
        };
        let (dtype, device) = (first.dtype(), first.device());
        let (_, cols) = first.shape().dims2()?;
        let mut rows = 0;
        for p in parts {
            let (r, c) = p.shape().dims2()?;
            if p.dtype() != dtype
                || c != cols
                || !p.device().same_device(&device)
                || !turned_alike(&p.turn, &first.turn)
            {
                crate::bail!(
                    "rows_joined: a {:?} {:?} part beside {dtype:?} rows of {cols}",
                    p.dtype(),
                    p.shape()
                )
            }
            rows += r;
        }
        let storage = match &device {
            Device::Cuda(_) => {
                let cards = parts
                    .iter()
                    .map(|p| match &p.storage {
                        QStorage::Cuda(s) => Ok(s),
                        _ => crate::bail!("rows_joined: a part is off the card"),
                    })
                    .collect::<Result<Vec<_>>>()?;
                QStorage::Cuda(cuda::QCudaStorage::rows_joined(&cards)?)
            }
            Device::Cpu => {
                let cpu: Vec<&dyn QuantizedType> = parts
                    .iter()
                    .filter_map(|p| match &p.storage {
                        QStorage::Cpu(s) => Some(s.as_ref()),
                        _ => None,
                    })
                    .collect();
                // Repacked parts of one kind (#559) join group by group — each part's rows
                // are whole groups of four — never copied out of their layout and repacked
                // again.
                match (cpu.len() == parts.len()).then(|| repack::joined(&cpu)).flatten() {
                    Some(joined) => QStorage::Cpu(joined?),
                    None => {
                        let mut joined = Vec::with_capacity(parts.iter().map(|p| p.storage_size_in_bytes()).sum());
                        for p in parts {
                            joined.extend_from_slice(&p.storage.data()?);
                        }
                        QStorage::from_data(Cow::Owned(joined), &device, dtype)?
                    }
                }
            }
            Device::Metal(_) => crate::bail!("rows_joined: not implemented on Metal"),
        };
        Ok(Self { turn: first.turn.clone(), ..Self::new(storage, (rows, cols))? })
    }

    /// SwarmLLM patch: rows of a `[vocab, hidden]` quantized tensor, gathered
    /// on whatever device the tensor lives on, returned still quantized.
    ///
    /// The caller dequantizes the (small) result, so an embedding lookup costs
    /// `n_ids` rows instead of a resident copy of the whole table. See
    /// `cuda::QCudaStorage::gather_rows` for why the CUDA half cannot simply
    /// reuse the CPU one.
    ///
    /// `ids` must be U32 and on the same device. Rows must be a whole number of
    /// quantization blocks — checked here, because a row that straddles a block
    /// cannot be addressed and reading across the boundary would silently
    /// return the wrong embedding.
    pub fn gather_rows(&self, ids: &Tensor) -> Result<Self> {
        let (vocab, hidden) = match *self.shape.dims() {
            [v, h] => (v, h),
            _ => crate::bail!("gather_rows expects a 2-D [vocab, hidden] tensor"),
        };
        let block = self.dtype().block_size();
        if block == 0 || !hidden.is_multiple_of(block) {
            crate::bail!(
                "gather_rows: hidden {hidden} is not a whole number of {block}-element blocks"
            )
        }
        let row_bytes = hidden / block * self.dtype().type_size();
        let n_ids = ids.elem_count();
        if ids.dtype() != crate::DType::U32 {
            crate::bail!("gather_rows: ids must be u32, got {:?}", ids.dtype())
        }
        let gathered = match &self.storage {
            #[cfg(feature = "cuda")]
            QStorage::Cuda(s) => {
                let ids_storage = ids.storage();
                let gathered = match &*ids_storage {
                    Storage::Cuda(c) => match &c.slice {
                        crate::cuda_backend::CudaStorageSlice::U32(sl) => {
                            s.gather_rows(sl, n_ids, vocab, row_bytes)?
                        }
                        _ => crate::bail!("gather_rows: ids must be u32"),
                    },
                    _ => crate::bail!("gather_rows: ids must be on the same CUDA device"),
                };
                QStorage::Cuda(gathered)
            }
            #[cfg(not(feature = "cuda"))]
            QStorage::Cuda(_) => crate::bail!("gather_rows: not compiled with CUDA support"),
            QStorage::Cpu(s) => {
                // Row by row out of the storage, in the file's layout (#559).
                let ids: Vec<u32> = ids.flatten_all()?.to_vec1()?;
                if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
                    crate::bail!("gather_rows: id {id} out of range for vocabulary {vocab}")
                }
                let gathered = s.rows_bytes(row_bytes, &mut ids.iter().map(|&id| id as usize))?;
                QStorage::from_data(Cow::Owned(gathered), &Device::Cpu, self.dtype())?
            }
            QStorage::Metal(_) => crate::bail!("gather_rows is not implemented for Metal"),
        };
        Ok(Self { turn: self.turn.clone(), ..Self::new(gathered, (n_ids, hidden))? })
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        if self.turn.is_some() {
            crate::bail!("a stack of experts stored turned")
        }
        match &self.storage {
            QStorage::Cuda(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => {
                    panic!("Non-cuda indexed_moe_forward is not implemented!");
                }
            },
            _ => {
                panic!("indexed_moe_forward is not implemented in this platform!");
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        // A processor Q4_K weight this process solely owns, repacked four rows at a time where
        // it asked for that (#559, `repack::set_cpu_repack`).
        let qtensor = repack::for_products(qtensor);
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    /// Keep this weight's products in f32 where a card's prompt pass would
    /// accumulate them in f16 (llama.cpp's `GGML_PREC_F32`; SwarmLLM
    /// FUTURE_WORK #147). Only a quantized weight on a card takes that path, so
    /// any other is answered `true` unchanged; `false` only for a quantized
    /// weight someone else also holds, which cannot be changed from here.
    pub fn accumulate_in_f32(&mut self) -> bool {
        match self {
            Self::QTensor(t) => match std::sync::Arc::get_mut(t) {
                Some(t) => {
                    if let QStorage::Cuda(s) = &mut t.storage {
                        s.accumulate_in_f32();
                    }
                    true
                }
                None => false,
            },
            Self::Tensor(_) | Self::TensorF16(_) => true,
        }
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    /// SwarmLLM patch: run several weight matrices against ONE activation,
    /// quantizing that activation once instead of once per matmul.
    ///
    /// `q`/`k`/`v` share the post-attention-norm hidden state and the FFN's
    /// `gate`/`up` share the post-FFN-norm one, but each matmul quantized its
    /// input independently — 7 `quantize_q8_1` launches per layer for 7 matmuls
    /// when only 4 inputs were distinct. On a machine where a decoded token is
    /// bound by how many times the CPU talks to the driver, 3 needless launches
    /// per layer is ~11% of them.
    ///
    /// **This owns the loop on purpose.** The sharing window must be closed to
    /// anything but these matmuls: a cache keyed on the input's device pointer
    /// would be unsound, because CUDA recycles freed addresses and a stale hit
    /// is a silently wrong reply; and a guard the caller opens would leave a
    /// window an unrelated matmul (LoRA, for one) could hit. Here `xs` is
    /// borrowed for the whole call, so its storage cannot be freed, and nothing
    /// else runs inside.
    ///
    /// Falls back to a plain loop off CUDA, for dequantized weights, and for a
    /// single weight — so it is always correct to call and never *required*.
    ///
    /// → `docs/invariants/inference.md` § "A decode token is bound by GPU
    ///   submission COUNT, not bandwidth"
    pub fn forward_shared(xs: &Tensor, ws: &[&Self]) -> Result<Vec<Tensor>> {
        // SwarmLLM patch: weights stored turned alike read one turned input.
        if let [Self::QTensor(first), _, ..] = ws {
            if let (Some(held), Some(all)) = (&first.turn, Self::all_turned_as(ws, first)) {
                #[cfg(feature = "cuda")]
                if let Some(products) = held.planar_products(&all, xs)? {
                    return Ok(products);
                }
                let xs = held.turn.of(xs)?;
                let each = || all.iter().map(|w| xs.apply_op1_no_bwd(&AsStored(w))).collect();
                #[cfg(feature = "cuda")]
                if xs.device().is_cuda() {
                    return cuda::with_an_activation_of_its_own(each);
                }
                return each();
            }
        }
        if ws.iter().any(|w| matches!(w, Self::QTensor(t) if t.turn.is_some())) {
            return ws.iter().map(|w| crate::Module::forward(*w, xs)).collect();
        }
        #[cfg(feature = "cuda")]
        {
            // Only the quantized CUDA path shares anything: a dequantized
            // weight goes through cuBLAS and never calls `quantize_q8_1`.
            let shareable = xs.device().is_cuda()
                && ws.len() > 1
                && ws.iter().all(|w| matches!(w, Self::QTensor(_)));
            if shareable {
                return cuda::with_shared_activation(|| {
                    ws.iter()
                        .map(|w| crate::Module::forward(*w, xs))
                        .collect()
                });
            }
        }
        ws.iter()
            .map(|w| crate::Module::forward(*w, xs))
            .collect()
    }

    /// The quantized weights of `ws`, where every one is stored turned as `first` is.
    fn all_turned_as<'a>(ws: &[&'a Self], first: &QTensor) -> Option<Vec<&'a QTensor>> {
        ws.iter()
            .map(|w| match w {
                Self::QTensor(t) if turned_alike(&t.turn, &first.turn) => Some(t.as_ref()),
                _ => None,
            })
            .collect()
    }

    /// SwarmLLM patch (#800 (d)): `forward` for a caller that reads each output row's `best` highest
    /// scores alone ([`QuantizedType::likeliest`]). A weight that does nothing less for that — any on a
    /// card, any but an output head read for it — gives the whole product.
    pub fn forward_likeliest(&self, xs: &Tensor, best: usize) -> Result<Tensor> {
        if let (Self::QTensor(t), DType::F32) = (self, xs.dtype()) {
            if let QStorage::Cpu(weight) = &t.storage {
                let weight = weight.as_ref();
                let turned = t.turn.as_ref().map(|held| held.turn.of(xs)).transpose()?;
                let xs = turned.as_ref().unwrap_or(xs);
                return xs.apply_op1_no_bwd(&Likeliest { weight, dims: t.shape.dims2()?, best });
            }
        }
        crate::Module::forward(self, xs)
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            _ => {
                panic!("Not implemented!")
            }
        }
    }
}

/// SwarmLLM patch (#800 (d)): [`QMatMul::forward_likeliest`] on the processor.
struct Likeliest<'a> {
    weight: &'a dyn QuantizedType,
    dims: (usize, usize),
    best: usize,
}

impl crate::CustomOp1 for Likeliest<'_> {
    fn name(&self) -> &'static str {
        "qmatmul-likeliest"
    }

    fn cpu_fwd(&self, storage: &crate::CpuStorage, layout: &crate::Layout) -> Result<(crate::CpuStorage, Shape)> {
        let (n, k) = self.dims;
        let mut dims = layout.shape().dims().to_vec();
        if !layout.is_contiguous() || dims.len() < 2 || dims.pop() != Some(k) {
            crate::bail!("input tensor {layout:?} against an output head of {:?}", self.dims)
        }
        let rows: usize = dims.iter().product();
        dims.push(n);
        let lhs = &storage.as_slice::<f32>()?[layout.start_offset()..layout.start_offset() + rows * k];
        let mut dst = vec![0f32; rows * n];
        self.weight.likeliest((rows, k, n), lhs, self.best, &mut dst)?;
        Ok((crate::CpuStorage::F32(dst), Shape::from(dims)))
    }
}

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    // SwarmLLM patch: a weight stored turned turns its input first ([`turn`]).
    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        let Some(held) = &self.turn else {
            return AsStored(self).cpu_fwd(storage, layout);
        };
        let Some((from, to)) = layout.contiguous_offsets() else {
            crate::bail!("input tensor is not contiguous {layout:?}")
        };
        let plain = crate::Layout::contiguous(layout.shape());
        if let crate::CpuStorage::F16(xs) = storage {
            let xs: Vec<f32> = xs[from..to].iter().map(|x| x.to_f32()).collect();
            let turned = crate::CpuStorage::F32(held.turn.inputs(&xs)?);
            let (out, shape) = AsStored(self).cpu_fwd(&turned, &plain)?;
            let out = out.as_slice::<f32>()?.iter().map(|&x| f16::from_f32(x)).collect();
            return Ok((crate::CpuStorage::F16(out), shape));
        }
        let turned = held.turn.inputs(&storage.as_slice::<f32>()?[from..to])?;
        AsStored(self).cpu_fwd(&crate::CpuStorage::F32(turned), &plain)
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        if self.turn.is_some() {
            crate::bail!("a turned weight is not read on Metal")
        }
        AsStored(self).metal_fwd(storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        #[cfg(feature = "cuda")]
        if let Some(held) = &self.turn {
            let Some(card) = &held.card else { crate::bail!("a turned weight is off its card") };
            if let (QStorage::Cuda(weight), Ok((n, _))) = (&self.storage, self.shape.dims2()) {
                let products = card.planar_products(&[(weight, n)], storage, layout)?;
                if let Some(product) = products.and_then(|mut all| all.pop()) {
                    let mut dims = layout.shape().dims().to_vec();
                    dims.pop();
                    dims.push(n);
                    return Ok((product, Shape::from(dims)));
                }
            }
            let turned = card.turn(storage, layout, false)?;
            let plain = crate::Layout::contiguous(layout.shape());
            return cuda::with_an_activation_of_its_own(|| AsStored(self).cuda_fwd(&turned, &plain));
        }
        AsStored(self).cuda_fwd(storage, layout)
    }
}

/// SwarmLLM patch: a weight's product as its bytes are — of a turned one, with an input
/// already turned.
struct AsStored<'a>(&'a QTensor);

impl crate::CustomOp1 for AsStored<'_> {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.0.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.0.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let self_storage = match &self.0.storage {
            QStorage::Cpu(storage) => storage,
            QStorage::Metal(_) | QStorage::Cuda(_) => crate::bail!("Invalid storage"),
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];
                self_storage.matmul_t(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.0.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.0.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.0.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.0.shape, storage, layout)
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => xs.apply_op1_no_bwd(t.as_ref()),
            Self::Tensor(w) => {
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}
