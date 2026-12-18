#![allow(unused)]
use super::GgmlDType;
use crate::{CudaDevice, CudaStorage, Error, Result};

pub struct QCudaStorage {
    dtype: GgmlDType,
    device: CudaDevice,
}

impl QCudaStorage {
    pub fn zeros(_: &CudaDevice, _: usize, _: GgmlDType) -> Result<Self> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn accumulate_in_f32(&mut self) {}

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn dequantize(&self, _elem_count: usize) -> Result<CudaStorage> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    /// SwarmLLM patch: the CUDA build's `rows_joined`.
    pub fn rows_joined(_parts: &[&Self]) -> Result<Self> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn dequantize_f16(&self, _elem_count: usize) -> Result<CudaStorage> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    /// SwarmLLM patch: CUDA-only row gather; see `cuda.rs::gather_rows`.
    pub fn gather_rows(&self, _ids: &(), _n_ids: usize, _v: usize, _rb: usize) -> Result<Self> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn quantize(&mut self, _src: &CudaStorage) -> Result<()> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn quantize_imatrix(
        &mut self,
        _src: &CudaStorage,
        _imatrix_weights: &[f32],
        _n_per_row: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        _src: &crate::CpuStorage,
        _imatrix_weights: &[f32],
        _n_per_row: usize,
    ) -> Result<()> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn quantize_onto(&mut self, _src: &crate::CpuStorage) -> Result<()> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        0
    }

    pub fn fwd(
        &self,
        _self_shape: &crate::Shape,
        _storage: &CudaStorage,
        _layout: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    pub fn indexed_moe_forward(
        &self,
        _: &crate::Shape,
        _: &CudaStorage,
        _: &crate::Layout,
        _: &CudaStorage,
        _: &crate::Layout,
    ) -> Result<(CudaStorage, crate::Shape)> {
        Err(Error::NotCompiledWithCudaSupport)
    }
}

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    _device: &CudaDevice,
    _data: &[T],
) -> Result<super::QStorage> {
    Err(Error::NotCompiledWithCudaSupport)
}

/// SwarmLLM patch: the CUDA build's `load_quantized_read`.
pub fn load_quantized_read<R: std::io::Read>(
    _device: &CudaDevice,
    _reader: &mut R,
    _len: usize,
    _dtype: GgmlDType,
) -> Result<super::QStorage> {
    Err(Error::NotCompiledWithCudaSupport)
}

/// SwarmLLM patch: the CUDA build's `with_pinned_load_staging` — no card, so
/// nothing to pin.
pub fn with_pinned_load_staging<T>(load: impl FnOnce() -> T) -> T {
    load()
}

/// SwarmLLM patch: the CUDA build's `pinned_load_chunks` — never any here.
pub fn pinned_load_chunks() -> u64 {
    0
}

/// SwarmLLM patch: the CUDA build's `load_quantized_beside`.
pub fn load_quantized_beside(
    _device: &CudaDevice,
    _data: &[u8],
    _dtype: GgmlDType,
) -> Result<super::QStorage> {
    Err(Error::NotCompiledWithCudaSupport)
}

/// SwarmLLM patch: the CUDA build's `Arrival` — never made without CUDA.
pub struct Arrival;

impl Arrival {
    pub fn wait(&mut self) -> Result<()> {
        Ok(())
    }
}

/// SwarmLLM patch: the CUDA build's `Mark` — never made without CUDA.
pub struct Mark;

impl QCudaStorage {
    /// SwarmLLM patch: the CUDA build's `mark`.
    pub fn mark(&self) -> Result<Mark> {
        Err(Error::NotCompiledWithCudaSupport)
    }

    /// SwarmLLM patch: the CUDA build's `fill_entries_beside`.
    pub fn fill_entries_beside(
        &self,
        _entry_bytes: usize,
        _parts: &[(usize, &[u8])],
        _made: &Mark,
    ) -> Result<Option<Arrival>> {
        Err(Error::NotCompiledWithCudaSupport)
    }
}

/// SwarmLLM patch: the CUDA build's `load_quantized_entries`.
pub fn load_quantized_entries(
    _device: &CudaDevice,
    _dtype: super::GgmlDType,
    _entries: usize,
    _entry_bytes: usize,
    _parts: &[(usize, &[u8])],
) -> Result<super::QStorage> {
    Err(Error::NotCompiledWithCudaSupport)
}
