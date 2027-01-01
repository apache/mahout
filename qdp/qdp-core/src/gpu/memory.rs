//
// Licensed to the Apache Software Foundation (ASF) under one or more
// contributor license agreements.  See the NOTICE file distributed with
// this work for additional information regarding copyright ownership.
// The ASF licenses this file to You under the Apache License, Version 2.0
// (the "License"); you may not use this file except in compliance with
// the License.  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Allow unused_unsafe: qdp_kernels functions are unsafe in CUDA builds but safe stubs in no-CUDA builds.
// The compiler can't statically determine which path is taken.
#![allow(unused_unsafe)]

use crate::error::{MahoutError, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr};
use qdp_kernels::{CuComplex, CuDoubleComplex};
use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use crate::error::cuda_error_to_string;

/// Precision of the GPU state vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Float32,
    Float64,
}

/// Backend GPU device type for DLPack metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuDeviceType {
    Cuda,
    Rocm,
}

#[cfg(target_os = "linux")]
use crate::gpu::cuda_ffi::{cudaDeviceSynchronize, cudaFreeHost, cudaHostAlloc, cudaMemGetInfo};

#[cfg(target_os = "linux")]
fn bytes_to_mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

#[cfg(target_os = "linux")]
fn query_cuda_mem_info() -> Result<(usize, usize)> {
    unsafe {
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        let result = cudaMemGetInfo(
            &mut free_bytes as *mut usize,
            &mut total_bytes as *mut usize,
        );

        if result != 0 {
            return Err(MahoutError::Cuda(format!(
                "cudaMemGetInfo failed: {} ({})",
                result,
                cuda_error_to_string(result)
            )));
        }

        Ok((free_bytes, total_bytes))
    }
}

#[cfg(target_os = "linux")]
fn build_oom_message(
    context: &str,
    requested_bytes: usize,
    qubits: Option<usize>,
    free: usize,
    total: usize,
) -> String {
    let qubit_hint = qubits
        .map(|q| format!(" (qubits={})", q))
        .unwrap_or_default();

    format!(
        "GPU out of memory during {context}{qubit_hint}: requested {:.2} MiB, free {:.2} MiB / total {:.2} MiB. Reduce qubits or batch size and retry.",
        bytes_to_mib(requested_bytes),
        bytes_to_mib(free),
        bytes_to_mib(total),
    )
}

/// The accept/reject decision itself, against caller-supplied `free`/`total` figures.
///
/// Split out of [`ensure_device_memory_available`] so the decision can be exercised without a
/// device: every path that queries CUDA is unreachable on the stub build, which would otherwise
/// leave the rejection rule — the behavior issue #1430 is about — untested wherever CI runs.
#[cfg(target_os = "linux")]
pub(crate) fn ensure_fits_in_free_memory(
    requested_bytes: usize,
    context: &str,
    qubits: Option<usize>,
    free: usize,
    total: usize,
) -> Result<()> {
    if (requested_bytes as u64) > (free as u64) {
        return Err(MahoutError::MemoryAllocation(build_oom_message(
            context,
            requested_bytes,
            qubits,
            free,
            total,
        )));
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn synchronize_device_for_memory_query() -> Result<()> {
    let result = unsafe { cudaDeviceSynchronize() };
    if result != 0 {
        return Err(MahoutError::Cuda(format!(
            "cudaDeviceSynchronize failed: {} ({})",
            result,
            cuda_error_to_string(result)
        )));
    }
    Ok(())
}

/// Guard that checks available GPU memory before attempting a large allocation.
///
/// If the initial `cudaMemGetInfo` reading looks too small, synchronizes the
/// device once and re-queries before failing. Freed device buffers from a
/// previous epoch may not be reflected in `cudaMemGetInfo` until the device
/// drains pending work.
#[cfg(target_os = "linux")]
pub(crate) fn ensure_device_memory_available_with<Q, S>(
    requested_bytes: usize,
    context: &str,
    qubits: Option<usize>,
    mut query_memory: Q,
    mut sync_device: S,
) -> Result<()>
where
    Q: FnMut() -> Result<(usize, usize)>,
    S: FnMut() -> Result<()>,
{
    let (free, total) = query_memory()?;
    match ensure_fits_in_free_memory(requested_bytes, context, qubits, free, total) {
        Ok(()) => Ok(()),
        Err(MahoutError::MemoryAllocation(_)) => {
            sync_device()?;
            let (free, total) = query_memory()?;
            ensure_fits_in_free_memory(requested_bytes, context, qubits, free, total)
        }
        Err(err) => Err(err),
    }
}

/// Guard that checks available GPU memory before attempting a large allocation.
///
/// Returns a MemoryAllocation error with a helpful message when the request
/// exceeds free memory even after synchronizing the device once.
#[cfg(target_os = "linux")]
pub(crate) fn ensure_device_memory_available(
    requested_bytes: usize,
    context: &str,
    qubits: Option<usize>,
) -> Result<()> {
    ensure_device_memory_available_with(
        requested_bytes,
        context,
        qubits,
        query_cuda_mem_info,
        synchronize_device_for_memory_query,
    )
}

/// Wraps CUDA allocation errors with an OOM-aware MahoutError.
#[cfg(target_os = "linux")]
pub(crate) fn map_allocation_error(
    requested_bytes: usize,
    context: &str,
    qubits: Option<usize>,
    source: impl std::fmt::Debug,
) -> MahoutError {
    match query_cuda_mem_info() {
        Ok((free, total)) => {
            if (requested_bytes as u64) > (free as u64) {
                MahoutError::MemoryAllocation(build_oom_message(
                    context,
                    requested_bytes,
                    qubits,
                    free,
                    total,
                ))
            } else {
                MahoutError::MemoryAllocation(format!(
                    "GPU allocation failed during {context}: requested {:.2} MiB. CUDA error: {:?}",
                    bytes_to_mib(requested_bytes),
                    source,
                ))
            }
        }
        Err(e) => MahoutError::MemoryAllocation(format!(
            "GPU allocation failed during {context}: requested {:.2} MiB. Unable to fetch memory info: {:?}; CUDA error: {:?}",
            bytes_to_mib(requested_bytes),
            e,
            source,
        )),
    }
}

/// RAII wrapper for GPU memory buffer
/// Automatically frees GPU memory when dropped
pub struct GpuBufferRaw<T> {
    pub(crate) slice: CudaSlice<T>,
}

impl<T> GpuBufferRaw<T> {
    /// Get raw pointer to GPU memory
    ///
    /// # Safety
    /// Valid only while GpuBufferRaw is alive
    pub fn ptr(&self) -> *mut T {
        *self.slice.device_ptr() as *mut T
    }
}

/// Storage wrapper for precision-specific GPU buffers
pub enum BufferStorage {
    F32(GpuBufferRaw<CuComplex>),
    F64(GpuBufferRaw<CuDoubleComplex>),
}

impl BufferStorage {
    fn precision(&self) -> Precision {
        match self {
            BufferStorage::F32(_) => Precision::Float32,
            BufferStorage::F64(_) => Precision::Float64,
        }
    }

    fn ptr_void(&self) -> *mut c_void {
        match self {
            BufferStorage::F32(buf) => buf.ptr() as *mut c_void,
            BufferStorage::F64(buf) => buf.ptr() as *mut c_void,
        }
    }

    fn ptr_f64(&self) -> Option<*mut CuDoubleComplex> {
        match self {
            BufferStorage::F64(buf) => Some(buf.ptr()),
            _ => None,
        }
    }

    fn ptr_f32(&self) -> Option<*mut CuComplex> {
        match self {
            BufferStorage::F32(buf) => Some(buf.ptr()),
            _ => None,
        }
    }
}

/// Quantum state vector on GPU
///
/// Manages complex array of size 2^n (n = qubits) in GPU memory.
/// Uses Arc for shared ownership (needed for DLPack/PyTorch integration).
/// Thread-safe: Send + Sync
#[derive(Clone)]
pub struct GpuStateVector {
    // Use Arc to allow DLPack to share ownership
    pub(crate) buffer: Arc<BufferStorage>,
    pub num_qubits: usize,
    pub size_elements: usize,
    /// Batch size (None for single state)
    pub(crate) num_samples: Option<usize>,
    /// CUDA device ordinal
    pub device_id: usize,
    /// GPU backend type used for DLPack device metadata.
    pub device_type: GpuDeviceType,
}

// Safety: CudaSlice and Arc are both Send + Sync
unsafe impl Send for GpuStateVector {}
unsafe impl Sync for GpuStateVector {}

impl GpuStateVector {
    /// Create GPU state vector for n qubits with the given precision.
    /// Allocates 2^n complex numbers (Float32 = CuComplex, Float64 = CuDoubleComplex).
    /// Default for most callers: use `Precision::Float64`.
    #[cfg(target_os = "linux")]
    pub fn new(_device: &Arc<CudaDevice>, qubits: usize, precision: Precision) -> Result<Self> {
        let _size_elements: usize = 1usize << qubits;

        let buffer = match precision {
            Precision::Float32 => {
                let requested_bytes = _size_elements
                    .checked_mul(std::mem::size_of::<CuComplex>())
                    .ok_or_else(|| {
                        MahoutError::MemoryAllocation(format!(
                            "Requested GPU allocation size overflow (elements={})",
                            _size_elements
                        ))
                    })?;

                ensure_device_memory_available(
                    requested_bytes,
                    "state vector allocation (f32)",
                    Some(qubits),
                )?;

                let slice = unsafe { _device.alloc::<CuComplex>(_size_elements) }.map_err(|e| {
                    map_allocation_error(
                        requested_bytes,
                        "state vector allocation (f32)",
                        Some(qubits),
                        e,
                    )
                })?;

                BufferStorage::F32(GpuBufferRaw { slice })
            }
            Precision::Float64 => {
                let requested_bytes = _size_elements
                    .checked_mul(std::mem::size_of::<CuDoubleComplex>())
                    .ok_or_else(|| {
                        MahoutError::MemoryAllocation(format!(
                            "Requested GPU allocation size overflow (elements={})",
                            _size_elements
                        ))
                    })?;

                ensure_device_memory_available(
                    requested_bytes,
                    "state vector allocation",
                    Some(qubits),
                )?;

                let slice =
                    unsafe { _device.alloc::<CuDoubleComplex>(_size_elements) }.map_err(|e| {
                        map_allocation_error(
                            requested_bytes,
                            "state vector allocation",
                            Some(qubits),
                            e,
                        )
                    })?;

                BufferStorage::F64(GpuBufferRaw { slice })
            }
        };

        Ok(Self {
            buffer: Arc::new(buffer),
            num_qubits: qubits,
            size_elements: _size_elements,
            num_samples: None,
            device_id: _device.ordinal(),
            device_type: GpuDeviceType::Cuda,
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn new(_device: &Arc<CudaDevice>, _qubits: usize, _precision: Precision) -> Result<Self> {
        Err(MahoutError::Cuda(
            "CUDA is only available on Linux. This build does not support GPU operations."
                .to_string(),
        ))
    }

    /// Get current precision of the underlying buffer.
    pub fn precision(&self) -> Precision {
        self.buffer.precision()
    }

    /// Get raw GPU pointer for DLPack/FFI
    ///
    /// # Safety
    /// Valid while GpuStateVector or any Arc clone is alive
    pub fn ptr_void(&self) -> *mut c_void {
        self.buffer.ptr_void()
    }

    /// Returns a double-precision pointer if the buffer stores complex128 data.
    pub fn ptr_f64(&self) -> Option<*mut CuDoubleComplex> {
        self.buffer.ptr_f64()
    }

    /// Returns a single-precision pointer if the buffer stores complex64 data.
    pub fn ptr_f32(&self) -> Option<*mut CuComplex> {
        self.buffer.ptr_f32()
    }

    /// Get the number of qubits
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Get the size in elements (2^n where n is number of qubits)
    pub fn size_elements(&self) -> usize {
        self.size_elements
    }

    /// Create GPU state vector for a batch of samples with the given precision.
    /// Allocates `num_samples * 2^qubits` complex numbers on GPU.
    pub fn new_batch(
        _device: &Arc<CudaDevice>,
        num_samples: usize,
        qubits: usize,
        precision: Precision,
    ) -> Result<Self> {
        let single_state_size: usize = 1usize << qubits;
        let total_elements = num_samples.checked_mul(single_state_size).ok_or_else(|| {
            MahoutError::MemoryAllocation(format!(
                "Batch size overflow: {} samples * {} elements",
                num_samples, single_state_size
            ))
        })?;

        #[cfg(target_os = "linux")]
        {
            let buffer = match precision {
                Precision::Float32 => {
                    let requested_bytes = total_elements
                        .checked_mul(std::mem::size_of::<CuComplex>())
                        .ok_or_else(|| {
                            MahoutError::MemoryAllocation(format!(
                                "Requested GPU allocation size overflow (elements={})",
                                total_elements
                            ))
                        })?;

                    let context = "batch state vector allocation (f32)";
                    ensure_device_memory_available(requested_bytes, context, Some(qubits))?;

                    let slice =
                        unsafe { _device.alloc::<CuComplex>(total_elements) }.map_err(|e| {
                            map_allocation_error(requested_bytes, context, Some(qubits), e)
                        })?;

                    BufferStorage::F32(GpuBufferRaw { slice })
                }
                Precision::Float64 => {
                    let requested_bytes = total_elements
                        .checked_mul(std::mem::size_of::<CuDoubleComplex>())
                        .ok_or_else(|| {
                            MahoutError::MemoryAllocation(format!(
                                "Requested GPU allocation size overflow (elements={})",
                                total_elements
                            ))
                        })?;

                    let context = "batch state vector allocation";
                    ensure_device_memory_available(requested_bytes, context, Some(qubits))?;

                    let slice = unsafe { _device.alloc::<CuDoubleComplex>(total_elements) }
                        .map_err(|e| {
                            map_allocation_error(requested_bytes, context, Some(qubits), e)
                        })?;

                    BufferStorage::F64(GpuBufferRaw { slice })
                }
            };

            Ok(Self {
                buffer: Arc::new(buffer),
                num_qubits: qubits,
                size_elements: total_elements,
                num_samples: Some(num_samples),
                device_id: _device.ordinal(),
                device_type: GpuDeviceType::Cuda,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            Err(MahoutError::Cuda(
                "CUDA is only available on Linux. This build does not support GPU operations."
                    .to_string(),
            ))
        }
    }

    /// Convert the state vector to the requested precision (GPU-side).
    ///
    /// Supports Float64 -> Float32 and Float32 -> Float64.
    pub fn to_precision(&self, device: &Arc<CudaDevice>, target: Precision) -> Result<Self> {
        if self.precision() == target {
            return Ok(self.clone());
        }

        match (self.precision(), target) {
            (Precision::Float32, Precision::Float64) => {
                #[cfg(target_os = "linux")]
                {
                    let requested_bytes = self
                        .size_elements
                        .checked_mul(std::mem::size_of::<CuDoubleComplex>())
                        .ok_or_else(|| {
                            MahoutError::MemoryAllocation(format!(
                                "Requested GPU allocation size overflow (elements={})",
                                self.size_elements
                            ))
                        })?;

                    ensure_device_memory_available(
                        requested_bytes,
                        "state vector precision conversion",
                        Some(self.num_qubits),
                    )?;

                    let slice = unsafe { device.alloc::<CuDoubleComplex>(self.size_elements) }
                        .map_err(|e| {
                            map_allocation_error(
                                requested_bytes,
                                "state vector precision conversion",
                                Some(self.num_qubits),
                                e,
                            )
                        })?;

                    let src_ptr = self.ptr_f32().ok_or_else(|| {
                        MahoutError::InvalidInput(
                            "Source state vector is not Float32; cannot convert to Float64"
                                .to_string(),
                        )
                    })?;

                    let ret = unsafe {
                        qdp_kernels::convert_state_to_double(
                            src_ptr as *const CuComplex,
                            *slice.device_ptr() as *mut CuDoubleComplex,
                            self.size_elements,
                            std::ptr::null_mut(),
                        )
                    };

                    if ret != 0 {
                        return Err(MahoutError::KernelLaunch(format!(
                            "Precision conversion kernel failed: {}",
                            ret
                        )));
                    }

                    device.synchronize().map_err(|e| {
                        MahoutError::Cuda(format!(
                            "Failed to sync after precision conversion: {:?}",
                            e
                        ))
                    })?;

                    Ok(Self {
                        buffer: Arc::new(BufferStorage::F64(GpuBufferRaw { slice })),
                        num_qubits: self.num_qubits,
                        size_elements: self.size_elements,
                        num_samples: self.num_samples,
                        device_id: device.ordinal(),
                        device_type: self.device_type,
                    })
                }

                #[cfg(not(target_os = "linux"))]
                {
                    Err(MahoutError::Cuda(
                        "Precision conversion requires CUDA (Linux)".to_string(),
                    ))
                }
            }
            (Precision::Float64, Precision::Float32) => {
                #[cfg(target_os = "linux")]
                {
                    let requested_bytes = self
                        .size_elements
                        .checked_mul(std::mem::size_of::<CuComplex>())
                        .ok_or_else(|| {
                            MahoutError::MemoryAllocation(format!(
                                "Requested GPU allocation size overflow (elements={})",
                                self.size_elements
                            ))
                        })?;

                    ensure_device_memory_available(
                        requested_bytes,
                        "state vector precision conversion",
                        Some(self.num_qubits),
                    )?;

                    let slice =
                        unsafe { device.alloc::<CuComplex>(self.size_elements) }.map_err(|e| {
                            map_allocation_error(
                                requested_bytes,
                                "state vector precision conversion",
                                Some(self.num_qubits),
                                e,
                            )
                        })?;

                    let src_ptr = self.ptr_f64().ok_or_else(|| {
                        MahoutError::InvalidInput(
                            "Source state vector is not Float64; cannot convert to Float32"
                                .to_string(),
                        )
                    })?;

                    let ret = unsafe {
                        qdp_kernels::convert_state_to_float(
                            src_ptr as *const CuDoubleComplex,
                            *slice.device_ptr() as *mut CuComplex,
                            self.size_elements,
                            std::ptr::null_mut(),
                        )
                    };

                    if ret != 0 {
                        return Err(MahoutError::KernelLaunch(format!(
                            "Precision conversion kernel failed: {}",
                            ret
                        )));
                    }

                    device.synchronize().map_err(|e| {
                        MahoutError::Cuda(format!(
                            "Failed to sync after precision conversion: {:?}",
                            e
                        ))
                    })?;

                    Ok(Self {
                        buffer: Arc::new(BufferStorage::F32(GpuBufferRaw { slice })),
                        num_qubits: self.num_qubits,
                        size_elements: self.size_elements,
                        num_samples: self.num_samples, // Preserve batch information
                        device_id: device.ordinal(),
                        device_type: self.device_type,
                    })
                }

                #[cfg(not(target_os = "linux"))]
                {
                    Err(MahoutError::Cuda(
                        "Precision conversion requires CUDA (Linux)".to_string(),
                    ))
                }
            }
            _ => Err(MahoutError::NotImplemented(
                "Requested precision conversion is not supported".to_string(),
            )),
        }
    }
}

// === Pinned Memory Implementation ===

/// Pinned Host Memory Buffer (owned allocation).
///
/// Allocates page-locked memory to maximize H2D throughput in streaming IO paths.
#[cfg(target_os = "linux")]
pub struct PinnedHostBuffer<T: Copy = f64> {
    ptr: *mut T,
    size_elements: usize,
}

#[cfg(target_os = "linux")]
impl<T: Copy> PinnedHostBuffer<T> {
    /// Allocate pinned memory holding `elements` values of type `T`.
    pub fn new(elements: usize) -> Result<Self> {
        unsafe {
            let bytes = elements
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| {
                    MahoutError::MemoryAllocation(format!(
                        "Requested pinned buffer allocation size overflow (elements={})",
                        elements
                    ))
                })?;
            let mut ptr: *mut c_void = std::ptr::null_mut();

            let ret = cudaHostAlloc(&mut ptr, bytes, 0); // cudaHostAllocDefault

            if ret != 0 {
                return Err(MahoutError::MemoryAllocation(format!(
                    "cudaHostAlloc failed with error code: {}",
                    ret
                )));
            }

            Ok(Self {
                ptr: ptr as *mut T,
                size_elements: elements,
            })
        }
    }

    /// Get mutable slice to write data into
    pub fn as_slice_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size_elements) }
    }

    /// Immutable slice view of the pinned region
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size_elements) }
    }

    /// Get raw pointer for CUDA memcpy
    pub fn ptr(&self) -> *const T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.size_elements
    }

    pub fn is_empty(&self) -> bool {
        self.size_elements == 0
    }
}

#[cfg(target_os = "linux")]
impl<T: Copy> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            let result = cudaFreeHost(self.ptr as *mut c_void);
            if result != 0 {
                eprintln!(
                    "Warning: cudaFreeHost failed with error code {} ({})",
                    result,
                    cuda_error_to_string(result)
                );
            }
        }
    }
}

// Safety: Pinned memory is accessible from any thread
#[cfg(target_os = "linux")]
unsafe impl<T: Copy + Send> Send for PinnedHostBuffer<T> {}

#[cfg(target_os = "linux")]
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuffer<T> {}

#[cfg(all(test, target_os = "linux"))]
mod memory_guard_tests {
    use super::*;

    #[test]
    fn memory_guard_skips_sync_when_first_query_fits() {
        let mut queries = 0;
        let mut syncs = 0;

        let result = ensure_device_memory_available_with(
            1024,
            "test",
            Some(10),
            || {
                queries += 1;
                Ok((2048, 4096))
            },
            || {
                syncs += 1;
                Ok(())
            },
        );

        assert!(result.is_ok());
        assert_eq!(queries, 1);
        assert_eq!(syncs, 0);
    }

    #[test]
    fn memory_guard_retries_after_sync_when_stale_free_is_too_low() {
        let mut queries = 0;
        let mut syncs = 0;

        let result = ensure_device_memory_available_with(
            3034,
            "test",
            Some(16),
            || {
                queries += 1;
                if queries == 1 {
                    Ok((2018, 6140))
                } else {
                    Ok((4096, 6140))
                }
            },
            || {
                syncs += 1;
                Ok(())
            },
        );

        assert!(result.is_ok());
        assert_eq!(queries, 2);
        assert_eq!(syncs, 1);
    }

    #[test]
    fn memory_guard_reports_post_sync_free_memory_when_still_insufficient() {
        let mut queries = 0;
        let mut syncs = 0;
        let mib = 1024 * 1024;

        let err = ensure_device_memory_available_with(
            300 * mib,
            "test",
            Some(16),
            || {
                queries += 1;
                if queries == 1 {
                    Ok((100 * mib, 1024 * mib))
                } else {
                    Ok((200 * mib, 1024 * mib))
                }
            },
            || {
                syncs += 1;
                Ok(())
            },
        )
        .expect_err("still insufficient after sync");

        assert!(matches!(err, MahoutError::MemoryAllocation(_)));
        assert!(err.to_string().contains("free 200.00 MiB"));
        assert_eq!(queries, 2);
        assert_eq!(syncs, 1);
    }

    #[test]
    fn memory_guard_does_not_sync_when_initial_query_fails() {
        let mut syncs = 0;

        let err = ensure_device_memory_available_with(
            1024,
            "test",
            Some(10),
            || Err(MahoutError::Cuda("query failed".to_string())),
            || {
                syncs += 1;
                Ok(())
            },
        )
        .expect_err("initial CUDA query error should propagate");

        assert!(matches!(err, MahoutError::Cuda(_)));
        assert_eq!(syncs, 0);
    }
}
