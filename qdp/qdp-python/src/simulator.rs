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

use crate::tensor::QuantumTensor;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use qdp_core::circuit::{GateExecutor, GateOp};
use qdp_core::dlpack::DLDeviceType;
use qdp_core::gpu::StateVectorSimulator as CoreSimulator;
use std::ffi::c_void;

/// DLPack type code for complex numbers (kDLComplex).
const DLPACK_COMPLEX: u8 = 5;

/// GPU state-vector simulator: applies gates to and samples from a state
/// that stays on the CUDA device.
///
/// Created by ``QdpEngine.simulator()`` or ``QdpEngine.encode_into_simulator()``
/// so that it shares the engine's device.
///
/// Qubit ``q`` is bit ``q`` of the basis index (qubit 0 is the
/// least-significant bit).
///
/// Example:
///     >>> sim = QdpEngine(0, "float64").simulator(2)
///     >>> sim.run_circuit([("hadamard", [0], []), ("cnot", [0, 1], [])])
///     >>> sim.sample(4, seed=1)
#[pyclass]
pub struct StateVectorSimulator {
    pub(crate) inner: CoreSimulator,
}

impl StateVectorSimulator {
    pub(crate) fn from_core(inner: CoreSimulator) -> Self {
        Self { inner }
    }
}

fn runtime_err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pymethods]
impl StateVectorSimulator {
    /// Number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Number of independent states held (1 unless batch-encoded).
    #[getter]
    fn num_states(&self) -> usize {
        self.inner.num_states()
    }

    /// Reset the state to |0...0>.
    fn reset(&mut self) -> PyResult<()> {
        self.inner.reset().map_err(runtime_err)
    }

    /// Replace the state with host amplitudes.
    ///
    /// Args:
    ///     amplitudes: 1D float64 NumPy array of interleaved (re, im) pairs,
    ///         length ``2 * 2**num_qubits``
    fn load_amplitudes(&mut self, amplitudes: PyReadonlyArray1<f64>) -> PyResult<()> {
        let slice = amplitudes
            .as_slice()
            .map_err(|_| PyValueError::new_err("amplitudes must be a contiguous 1D array"))?;
        self.inner.load_host(slice).map_err(runtime_err)
    }

    /// Replace the state with a QDP-encoded state, without leaving the GPU.
    ///
    /// The tensor is copied on the device and is not consumed, so it can be
    /// loaded again or still be handed to PyTorch afterwards.
    ///
    /// Args:
    ///     tensor: A ``QuantumTensor`` holding one state of ``2**num_qubits``
    ///         amplitudes (shape ``[2**n]`` or ``[1, 2**n]``) on this device
    fn load_tensor(&mut self, tensor: PyRef<'_, QuantumTensor>) -> PyResult<()> {
        if tensor.consumed {
            return Err(PyRuntimeError::new_err(
                "QuantumTensor was already consumed through DLPack; its memory \
                 now belongs to the consumer",
            ));
        }
        if tensor.ptr.is_null() {
            return Err(PyRuntimeError::new_err("Invalid DLPack tensor pointer"));
        }

        let (data, state_len, is_c64) = unsafe {
            let dl = &(*tensor.ptr).dl_tensor;
            if !matches!(
                dl.device.device_type,
                DLDeviceType::kDLCUDA | DLDeviceType::kDLROCM
            ) {
                return Err(PyValueError::new_err(
                    "QuantumTensor is not on a CUDA/ROCm device",
                ));
            }
            if dl.device.device_id as usize != self.inner.device_id() {
                return Err(PyValueError::new_err(format!(
                    "QuantumTensor is on CUDA device {}, simulator is on device {}",
                    dl.device.device_id,
                    self.inner.device_id()
                )));
            }
            let is_c64 = match (dl.dtype.code, dl.dtype.bits) {
                (DLPACK_COMPLEX, 64) => true,
                (DLPACK_COMPLEX, 128) => false,
                (code, bits) => {
                    return Err(PyValueError::new_err(format!(
                        "QuantumTensor must be complex64 or complex128, got DLPack \
                         type code {} with {} bits",
                        code, bits
                    )));
                }
            };
            if dl.ndim < 1 || dl.shape.is_null() {
                return Err(PyValueError::new_err("QuantumTensor has no shape"));
            }
            let shape = std::slice::from_raw_parts(dl.shape, dl.ndim as usize);
            if shape.len() > 1 && shape[..shape.len() - 1].iter().any(|&dim| dim != 1) {
                return Err(PyValueError::new_err(format!(
                    "batched states are not supported, got shape {:?}",
                    shape
                )));
            }
            let state_len = shape[shape.len() - 1] as usize;
            let data = (dl.data as *const u8).add(dl.byte_offset as usize) as *const c_void;
            (data, state_len, is_c64)
        };

        unsafe { self.inner.load_device(data, state_len, is_c64) }.map_err(runtime_err)
    }

    /// Execute a whole circuit in one call.
    ///
    /// The gate list crosses into Rust once and runs with the GIL released.
    ///
    /// Args:
    ///     ops: List of ``(name, qubits, params)``. ``name`` is a gate name
    ///         from ``qumat.ir`` (``"hadamard"``, ``"cnot"``, ``"rx"``, ...),
    ///         ``qubits`` lists controls first and targets last, and
    ///         ``params`` holds rotation angles in radians.
    ///
    /// Raises:
    ///     RuntimeError: If a gate is unknown, malformed, or fails on the GPU
    fn run_circuit(
        &mut self,
        py: Python<'_>,
        ops: Vec<(String, Vec<usize>, Vec<f64>)>,
    ) -> PyResult<()> {
        let ops: Vec<GateOp> = ops
            .into_iter()
            .map(|(name, qubits, params)| GateOp::new(name, qubits, params))
            .collect();
        let inner = &mut self.inner;
        py.detach(|| inner.run(&ops)).map_err(runtime_err)
    }

    /// Apply a 2x2 gate to ``target``, conditioned on all ``controls``.
    ///
    /// Args:
    ///     matrix: 8 floats, row-major (re, im) pairs: m00, m01, m10, m11
    ///     target: Target qubit index
    ///     controls: Control qubit indices (empty for an uncontrolled gate)
    fn apply_gate(
        &mut self,
        matrix: Vec<f64>,
        target: usize,
        controls: Vec<usize>,
    ) -> PyResult<()> {
        let matrix: [f64; 8] = matrix.try_into().map_err(|v: Vec<f64>| {
            PyValueError::new_err(format!(
                "matrix must have 8 values (re, im of m00, m01, m10, m11), got {}",
                v.len()
            ))
        })?;
        self.inner
            .apply_gate(&matrix, target, &controls)
            .map_err(runtime_err)
    }

    /// Swap two qubits, conditioned on all ``controls``.
    fn apply_swap(&mut self, qubit1: usize, qubit2: usize, controls: Vec<usize>) -> PyResult<()> {
        self.inner
            .apply_swap(qubit1, qubit2, &controls)
            .map_err(runtime_err)
    }

    /// Measure every qubit ``shots`` times per state, without collapsing.
    ///
    /// Args:
    ///     shots: Number of samples per state
    ///     seed: Seed for reproducible sampling
    ///
    /// Returns:
    ///     list[int]: ``num_states * shots`` basis indices, state by state
    #[pyo3(signature = (shots, seed=0))]
    fn sample(&self, shots: usize, seed: u64) -> PyResult<Vec<u64>> {
        self.inner.sample(shots, seed).map_err(runtime_err)
    }

    /// Squared norm of the state (1.0 for a valid state).
    fn norm_sq(&self) -> PyResult<f64> {
        self.inner.norm_sq().map_err(runtime_err)
    }

    /// Copy the state to host memory.
    ///
    /// Returns:
    ///     list[float]: Interleaved (re, im) pairs, length ``2 * 2**num_qubits``
    fn state_vector(&self) -> PyResult<Vec<f64>> {
        self.inner.state_host().map_err(runtime_err)
    }

    /// Export a snapshot of the state as a DLPack tensor that stays on the GPU.
    ///
    /// Returns:
    ///     QuantumTensor: complex128, shape ``[1, 2**num_qubits]``
    fn to_tensor(&self) -> PyResult<QuantumTensor> {
        let ptr = self.inner.export_dlpack().map_err(runtime_err)?;
        Ok(QuantumTensor {
            ptr,
            consumed: false,
        })
    }
}
