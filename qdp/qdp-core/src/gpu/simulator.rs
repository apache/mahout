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

// State-vector simulation: apply gates to and sample from a GPU-resident state.

// Allow unused_unsafe: qdp_kernels functions are unsafe in CUDA builds but safe stubs in no-CUDA builds.
// The compiler can't statically determine which path is taken.
#![allow(unused_unsafe)]

use crate::circuit::{GateExecutor, Matrix2};
use crate::dlpack::DLManagedTensor;
use crate::error::{MahoutError, Result, cuda_error_to_string};
use crate::gpu::cuda_ffi::cuda_runtime_available;
use crate::gpu::encodings::validate_qubit_count;
use crate::gpu::memory::{GpuStateVector, Precision};
use crate::gpu::metrics::download_complex_f64;
use cudarc::driver::{CudaDevice, DevicePtr, DevicePtrMut};
use std::ffi::c_void;
use std::sync::Arc;

/// A complex128 state vector on the GPU that gates can be applied to.
///
/// This is the execution half of QDP: an encoder produces a state on the
/// device, and a `StateVectorSimulator` evolves and measures it there.
///
/// Qubit `q` is bit `q` of the basis index (qubit 0 is the least-significant
/// bit), so the amplitude at index `i` belongs to the basis state whose
/// qubits spell the binary digits of `i`.
///
/// A simulator can also hold a batch of independent states of the same
/// size, laid out back to back in one buffer. A gate is then applied to
/// every state in a single kernel launch: because each state's length is a
/// power of two, the bits of a global buffer index below `num_qubits` are
/// exactly the qubit bits of whichever state the index falls in.
pub struct StateVectorSimulator {
    device: Arc<CudaDevice>,
    state: GpuStateVector,
    num_qubits: usize,
    num_states: usize,
}

fn check(ret: i32, what: &str) -> Result<()> {
    if ret != 0 {
        return Err(MahoutError::KernelLaunch(format!(
            "{} failed with CUDA error code: {} ({})",
            what,
            ret,
            cuda_error_to_string(ret)
        )));
    }
    Ok(())
}

/// Make `device`'s context current on the calling thread.
///
/// The `qdp_kernels` launchers go through the CUDA runtime, which launches on
/// whatever context is current on the calling thread rather than on the
/// device that owns the state buffer. Every method that touches the device
/// calls this first, so a simulator gives the same result on any thread and
/// next to simulators on other GPUs.
fn bind(device: &CudaDevice) -> Result<()> {
    device.bind_to_thread().map_err(|e| {
        MahoutError::Cuda(format!(
            "Failed to bind CUDA device {} to the current thread: {:?}",
            device.ordinal(),
            e
        ))
    })
}

/// SplitMix64: a small, well-distributed generator for the sampling draws.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl StateVectorSimulator {
    /// Create a simulator for `num_qubits` qubits on `device_id`, in |0...0>.
    ///
    /// Uses the process-wide handle for `device_id`, the same one every
    /// `QdpEngine` on that GPU uses.
    pub fn new(device_id: usize, num_qubits: usize) -> Result<Self> {
        if !cuda_runtime_available() {
            return Err(MahoutError::Cuda(format!(
                "no usable CUDA device for device_id={} (no NVIDIA driver or \
                 GPU detected, or QDP was built without the CUDA toolkit)",
                device_id
            )));
        }
        let device = crate::shared_cuda_device(device_id)?;
        Self::with_device(device, num_qubits)
    }

    /// Create a simulator on an already-open device, in |0...0>.
    pub fn with_device(device: Arc<CudaDevice>, num_qubits: usize) -> Result<Self> {
        validate_qubit_count(num_qubits)?;
        bind(&device)?;
        let state = GpuStateVector::new(&device, num_qubits, Precision::Float64)?;
        let mut simulator = Self {
            device,
            state,
            num_qubits,
            num_states: 1,
        };
        simulator.reset()?;
        Ok(simulator)
    }

    /// Take ownership of an encoded state and simulate on it in place.
    ///
    /// A complex128 state is adopted without a copy; a complex64 state is
    /// widened on the device first. A batch-encoded state becomes a batch
    /// simulator with one state per sample. `state` must live on `device`.
    pub fn from_state(device: Arc<CudaDevice>, state: GpuStateVector) -> Result<Self> {
        let num_states = state.num_samples.unwrap_or(1);
        if num_states == 0 {
            return Err(MahoutError::InvalidInput(
                "Cannot simulate an empty batch".to_string(),
            ));
        }
        // Check the buffer itself as well as the public metadata fields, which
        // callers can set to anything.
        let owner = state.buffer_device_ordinal();
        if state.device_id != device.ordinal() || owner != device.ordinal() {
            return Err(MahoutError::InvalidInput(format!(
                "State is on CUDA device {} (device_id {}), simulator device is {}",
                owner,
                state.device_id,
                device.ordinal()
            )));
        }
        let num_qubits = state.num_qubits;
        validate_qubit_count(num_qubits)?;
        let buffer_len = state.buffer_len();
        if state.size_elements != buffer_len
            || num_states.checked_mul(1usize << num_qubits) != Some(buffer_len)
        {
            return Err(MahoutError::InvalidInput(format!(
                "State buffer holds {} amplitudes, which does not match size_elements {} \
                 or {} state(s) of {} qubits",
                buffer_len, state.size_elements, num_states, num_qubits
            )));
        }
        bind(&device)?;
        let state = match state.precision() {
            Precision::Float64 => state,
            Precision::Float32 => state.to_precision(&device, Precision::Float64)?,
        };
        Ok(Self {
            device,
            state,
            num_qubits,
            num_states,
        })
    }

    /// Ordinal of the CUDA device this simulator runs on.
    pub fn device_id(&self) -> usize {
        self.device.ordinal()
    }

    /// Number of qubits.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Length of one state vector, `2^num_qubits`.
    pub fn state_len(&self) -> usize {
        1usize << self.num_qubits
    }

    /// Number of independent states held (1 unless batch-encoded).
    pub fn num_states(&self) -> usize {
        self.num_states
    }

    /// Total amplitudes across all states.
    fn total_len(&self) -> usize {
        self.num_states * self.state_len()
    }

    /// Device pointer to the start of state `index`.
    fn state_ptr_at(&self, index: usize) -> Result<*mut c_void> {
        let base = self.state.ptr_f64().ok_or_else(|| {
            MahoutError::InvalidInput(
                "Simulator state precision mismatch (expected float64 buffer)".to_string(),
            )
        })?;
        Ok(base.wrapping_add(index * self.state_len()) as *mut c_void)
    }

    fn require_single_state(&self, what: &str) -> Result<()> {
        if self.num_states != 1 {
            return Err(MahoutError::InvalidInput(format!(
                "{} is only supported on a single-state simulator, this one holds {} states",
                what, self.num_states
            )));
        }
        Ok(())
    }

    fn state_ptr(&self) -> Result<*mut c_void> {
        self.state
            .ptr_f64()
            .map(|ptr| ptr as *mut c_void)
            .ok_or_else(|| {
                MahoutError::InvalidInput(
                    "Simulator state precision mismatch (expected float64 buffer)".to_string(),
                )
            })
    }

    fn synchronize(&self) -> Result<()> {
        self.device
            .synchronize()
            .map_err(|e| MahoutError::Cuda(format!("CUDA device synchronize failed: {:?}", e)))
    }

    fn control_mask(&self, controls: &[usize], targets: &[usize]) -> Result<usize> {
        let mut mask = 0usize;
        for &control in controls {
            self.check_qubit(control)?;
            let bit = 1usize << control;
            if mask & bit != 0 {
                return Err(MahoutError::InvalidInput(format!(
                    "Control qubit {} is listed more than once",
                    control
                )));
            }
            if targets.contains(&control) {
                return Err(MahoutError::InvalidInput(format!(
                    "Qubit {} is both a control and a target",
                    control
                )));
            }
            mask |= bit;
        }
        Ok(mask)
    }

    fn check_qubit(&self, qubit: usize) -> Result<()> {
        if qubit >= self.num_qubits {
            return Err(MahoutError::InvalidInput(format!(
                "Qubit index {} out of range for {} qubits",
                qubit, self.num_qubits
            )));
        }
        Ok(())
    }

    /// Reset every state to |0...0>.
    pub fn reset(&mut self) -> Result<()> {
        bind(&self.device)?;
        for index in 0..self.num_states {
            let state_ptr = self.state_ptr_at(index)?;
            let ret = unsafe {
                qdp_kernels::launch_basis_encode(
                    0,
                    state_ptr,
                    self.state_len(),
                    std::ptr::null_mut(),
                )
            };
            check(ret, "State reset kernel")?;
        }
        self.synchronize()
    }

    /// Replace the state with host amplitudes, interleaved as (re, im) pairs.
    ///
    /// `amplitudes` must hold `2 * 2^num_qubits` values. The state must be
    /// normalized to within `1e-6`.
    pub fn load_host(&mut self, amplitudes: &[f64]) -> Result<()> {
        bind(&self.device)?;
        self.require_single_state("Loading a state")?;
        let expected = self.state_len() * 2;
        if amplitudes.len() != expected {
            return Err(MahoutError::InvalidInput(format!(
                "Expected {} interleaved values ({} amplitudes) for {} qubits, got {}",
                expected,
                self.state_len(),
                self.num_qubits,
                amplitudes.len()
            )));
        }
        let host_on_device = self.device.htod_sync_copy(amplitudes).map_err(|e| {
            MahoutError::MemoryAllocation(format!(
                "Failed to upload state amplitudes to the GPU: {:?}",
                e
            ))
        })?;
        // Interleaved (re, im) f64 pairs have the layout of CuDoubleComplex.
        let src_ptr = *host_on_device.device_ptr() as *const c_void;
        unsafe { self.load_device(src_ptr, self.state_len(), false) }
    }

    /// Replace the state with a copy of a state already on this device.
    ///
    /// # Safety
    /// `src` must point to `state_len` complex values on this simulator's
    /// device: `CuComplex` when `src_is_c64` is true, else `CuDoubleComplex`.
    pub unsafe fn load_device(
        &mut self,
        src: *const c_void,
        state_len: usize,
        src_is_c64: bool,
    ) -> Result<()> {
        bind(&self.device)?;
        self.require_single_state("Loading a state")?;
        if src.is_null() {
            return Err(MahoutError::InvalidInput(
                "Source state pointer is null".to_string(),
            ));
        }
        if state_len != self.state_len() {
            return Err(MahoutError::InvalidInput(format!(
                "State vector length {} does not match {} qubits (expected {})",
                state_len,
                self.num_qubits,
                self.state_len()
            )));
        }
        let state_ptr = self.state_ptr()?;
        let ret = unsafe {
            qdp_kernels::launch_sim_load_state(
                src,
                state_ptr,
                state_len,
                i32::from(src_is_c64),
                std::ptr::null_mut(),
            )
        };
        check(ret, "State load kernel")?;
        self.synchronize()?;

        let norm_sq = self.norm_sq()?;
        // complex64 sources carry float32 rounding, so allow a wider band.
        let tolerance = if src_is_c64 { 1e-4 } else { 1e-6 };
        if !norm_sq.is_finite() || (norm_sq.sqrt() - 1.0).abs() > tolerance {
            // Leave the simulator in a valid state rather than a rejected one.
            self.reset()?;
            return Err(MahoutError::InvalidInput(format!(
                "State vector must be normalized, got norm {}",
                norm_sq.sqrt()
            )));
        }
        Ok(())
    }

    /// Squared norm summed over every state (1.0 per valid state).
    pub fn norm_sq(&self) -> Result<f64> {
        bind(&self.device)?;
        let state_ptr = self.state_ptr()?;
        let mut norm_sq = 0.0f64;
        let ret = unsafe {
            qdp_kernels::launch_sim_norm_sq(
                state_ptr as *const c_void,
                self.total_len(),
                &mut norm_sq as *mut f64,
            )
        };
        check(ret, "State norm kernel")?;
        Ok(norm_sq)
    }

    /// Apply a 2x2 gate to `target`, conditioned on every qubit in `controls`.
    ///
    /// `matrix` is row-major (re, im) pairs: m00, m01, m10, m11.
    pub fn apply_gate(
        &mut self,
        matrix: &[f64; 8],
        target: usize,
        controls: &[usize],
    ) -> Result<()> {
        bind(&self.device)?;
        self.check_qubit(target)?;
        let control_mask = self.control_mask(controls, &[target])?;
        let state_ptr = self.state_ptr()?;
        let ret = unsafe {
            qdp_kernels::launch_sim_apply_gate(
                state_ptr,
                self.total_len(),
                target as u32,
                control_mask,
                matrix.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        check(ret, "Gate kernel")
    }

    /// Swap `qubit1` and `qubit2`, conditioned on every qubit in `controls`.
    pub fn apply_swap(&mut self, qubit1: usize, qubit2: usize, controls: &[usize]) -> Result<()> {
        bind(&self.device)?;
        self.check_qubit(qubit1)?;
        self.check_qubit(qubit2)?;
        if qubit1 == qubit2 {
            return Err(MahoutError::InvalidInput(format!(
                "SWAP needs two different qubits, got {} twice",
                qubit1
            )));
        }
        let control_mask = self.control_mask(controls, &[qubit1, qubit2])?;
        let state_ptr = self.state_ptr()?;
        let ret = unsafe {
            qdp_kernels::launch_sim_apply_swap(
                state_ptr,
                self.total_len(),
                qubit1 as u32,
                qubit2 as u32,
                control_mask,
                std::ptr::null_mut(),
            )
        };
        check(ret, "SWAP kernel")
    }

    /// Measure every qubit `shots` times per state.
    ///
    /// Returns `num_states * shots` basis indices, state by state: the
    /// outcomes of state `i` are at `[i * shots, (i + 1) * shots)`. States
    /// are not collapsed, so sampling can be repeated. The same `seed` gives
    /// the same outcomes.
    pub fn sample(&self, shots: usize, seed: u64) -> Result<Vec<u64>> {
        bind(&self.device)?;
        if shots == 0 {
            return Ok(Vec::new());
        }
        // Gate kernels are launched asynchronously; finish them before reading.
        self.synchronize()?;

        // Reserve host memory fallibly: an infallible allocation that fails
        // aborts the process under `panic = "abort"` instead of returning an error.
        let too_many = || {
            MahoutError::MemoryAllocation(format!(
                "Cannot allocate host memory for {} shots on {} state(s)",
                shots, self.num_states
            ))
        };
        let total = self.num_states.checked_mul(shots).ok_or_else(too_many)?;
        let mut outcomes: Vec<u64> = Vec::new();
        outcomes.try_reserve_exact(total).map_err(|_| too_many())?;
        outcomes.resize(total, 0);
        let mut draws: Vec<f64> = Vec::new();
        draws.try_reserve_exact(shots).map_err(|_| too_many())?;

        let mut rng_state = seed;
        for index in 0..self.num_states {
            draws.clear();
            draws.extend((0..shots).map(|_| {
                (splitmix64(&mut rng_state) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
            }));
            let draws_d = self.device.htod_sync_copy(&draws).map_err(|e| {
                MahoutError::MemoryAllocation(format!(
                    "Failed to upload sampling draws to the GPU: {:?}",
                    e
                ))
            })?;
            let mut outcomes_d = self.device.alloc_zeros::<u64>(shots).map_err(|e| {
                MahoutError::MemoryAllocation(format!(
                    "Failed to allocate sampling outcome buffer: {:?}",
                    e
                ))
            })?;

            let state_ptr = self.state_ptr_at(index)?;
            let ret = unsafe {
                qdp_kernels::launch_sim_sample(
                    state_ptr as *const c_void,
                    self.state_len(),
                    *draws_d.device_ptr() as *const f64,
                    shots,
                    *outcomes_d.device_ptr_mut() as *mut u64,
                )
            };
            check(ret, "Sampling kernel")?;

            let dst = &mut outcomes[index * shots..(index + 1) * shots];
            self.device
                .dtoh_sync_copy_into(&outcomes_d, dst)
                .map_err(|e| {
                    MahoutError::Cuda(format!("Failed to copy sampling outcomes to host: {:?}", e))
                })?;
        }
        Ok(outcomes)
    }

    /// Copy every state to host memory as interleaved (re, im) pairs, state by state.
    pub fn state_host(&self) -> Result<Vec<f64>> {
        bind(&self.device)?;
        self.synchronize()?;
        let state_ptr = self.state.ptr_f64().ok_or_else(|| {
            MahoutError::InvalidInput(
                "Simulator state precision mismatch (expected float64 buffer)".to_string(),
            )
        })?;
        download_complex_f64(&self.device, state_ptr as *const _, self.total_len())
    }

    /// Export a snapshot of the state as a DLPack tensor on the device.
    ///
    /// The snapshot is a device-side copy, so later gates on this simulator do
    /// not change a tensor that has already been handed out.
    pub fn export_dlpack(&self) -> Result<*mut DLManagedTensor> {
        bind(&self.device)?;
        self.synchronize()?;
        let snapshot = if self.num_states == 1 {
            GpuStateVector::new(&self.device, self.num_qubits, Precision::Float64)?
        } else {
            GpuStateVector::new_batch(
                &self.device,
                self.num_states,
                self.num_qubits,
                Precision::Float64,
            )?
        };
        let dst = snapshot.ptr_f64().ok_or_else(|| {
            MahoutError::InvalidInput(
                "Snapshot precision mismatch (expected float64 buffer)".to_string(),
            )
        })?;
        let src = self.state_ptr()?;
        let ret = unsafe {
            qdp_kernels::launch_sim_load_state(
                src as *const c_void,
                dst as *mut c_void,
                self.total_len(),
                0,
                std::ptr::null_mut(),
            )
        };
        check(ret, "State snapshot kernel")?;
        self.synchronize()?;
        Ok(snapshot.to_dlpack())
    }
}

impl GateExecutor for StateVectorSimulator {
    fn apply_unitary(&mut self, matrix: &Matrix2, target: usize, controls: &[usize]) -> Result<()> {
        self.apply_gate(matrix, target, controls)
    }

    fn apply_swap(&mut self, qubit1: usize, qubit2: usize, controls: &[usize]) -> Result<()> {
        StateVectorSimulator::apply_swap(self, qubit1, qubit2, controls)
    }
}
