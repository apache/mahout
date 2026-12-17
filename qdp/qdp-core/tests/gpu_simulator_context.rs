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

//
// Tests that StateVectorSimulator launches its kernels on its own device's
// context, whatever context is current on the calling thread (#1612).
//
// The kernel launchers go through the CUDA runtime, which launches on the
// thread's current context. On a single GPU a launch on the wrong context
// still computes the right answer, so the tests that need one GPU check which
// context the call leaves current, and the tests that check results need two.
//

#![cfg(target_os = "linux")]

use cudarc::driver::{CudaDevice, DevicePtr, sys};
use qdp_core::gpu::StateVectorSimulator;
use qdp_core::gpu::memory::GpuStateVector;
use qdp_core::{MahoutError, Precision};
use std::ffi::c_void;

mod common;

/// Pauli-X, row-major (re, im) pairs: m00, m01, m10, m11.
const X: [f64; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// Interleaved (re, im) amplitudes of basis state `index` on `num_qubits` qubits.
fn basis(num_qubits: usize, index: usize) -> Vec<f64> {
    let mut amplitudes = vec![0.0; 2 << num_qubits];
    amplitudes[2 * index] = 1.0;
    amplitudes
}

fn device_count() -> usize {
    if !qdp_core::cuda_runtime_available() {
        return 0;
    }
    CudaDevice::count().map_or(0, |n| n as usize)
}

fn current_context() -> sys::CUcontext {
    let mut ctx = std::ptr::null_mut();
    let ret = unsafe { sys::lib().cuCtxGetCurrent(&mut ctx) };
    assert_eq!(ret, sys::CUresult::CUDA_SUCCESS, "cuCtxGetCurrent failed");
    ctx
}

/// A second, non-primary context on the same GPU, current on this thread
/// from creation. Destroyed on drop.
struct ForeignContext(sys::CUcontext);

impl ForeignContext {
    /// Returns `None` when the GPU allows only one context per process, as in
    /// exclusive-process compute mode.
    fn make_current(device: &CudaDevice) -> Option<Self> {
        let mut cu_device: sys::CUdevice = 0;
        let mut ctx = std::ptr::null_mut();
        unsafe {
            let ret = sys::lib().cuDeviceGet(&mut cu_device, device.ordinal() as i32);
            assert_eq!(ret, sys::CUresult::CUDA_SUCCESS, "cuDeviceGet failed");
            // cuCtxCreate also makes the new context current on this thread.
            let ret = sys::lib().cuCtxCreate_v2(&mut ctx, 0, cu_device);
            if ret != sys::CUresult::CUDA_SUCCESS {
                return None;
            }
        }
        Some(Self(ctx))
    }
}

impl Drop for ForeignContext {
    fn drop(&mut self) {
        unsafe {
            sys::lib().cuCtxDestroy_v2(self.0);
        }
    }
}

/// Run `op` while a foreign context is current, and check that the
/// simulator's own context is current afterwards.
///
/// This only detects methods whose last CUDA call is a kernel launch:
/// `reset` and `load_device` finish with a cudarc synchronize, which binds
/// the right context again whichever context the launch went to. Those two
/// are covered by the two-GPU test below.
fn assert_leaves_own_context_current(
    what: &str,
    op: impl FnOnce(&mut StateVectorSimulator) -> qdp_core::Result<()>,
) {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let mut sim = StateVectorSimulator::with_device(device.clone(), 2).unwrap();
    let own = *device.cu_primary_ctx();

    let Some(foreign) = ForeignContext::make_current(&device) else {
        println!("SKIP: Cannot create a second CUDA context on this device");
        return;
    };
    assert_eq!(
        current_context(),
        foreign.0,
        "setup: foreign context not current"
    );

    op(&mut sim).unwrap_or_else(|e| panic!("{} failed: {:?}", what, e));
    assert_eq!(
        current_context(),
        own,
        "{} left another context current, so its kernel was launched there",
        what
    );
}

#[test]
fn apply_gate_binds_own_context() {
    assert_leaves_own_context_current("apply_gate", |sim| sim.apply_gate(&X, 0, &[]));
}

#[test]
fn apply_swap_binds_own_context() {
    assert_leaves_own_context_current("apply_swap", |sim| sim.apply_swap(0, 1, &[]));
}

#[test]
fn norm_sq_binds_own_context() {
    assert_leaves_own_context_current("norm_sq", |sim| sim.norm_sq().map(|_| ()));
}

/// `from_state` binds the device it is given, so a state that lives on
/// another device has to be rejected rather than run on the wrong GPU.
#[test]
fn from_state_rejects_a_state_on_another_device() {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let mut state = GpuStateVector::new(&device, 2, Precision::Float64).unwrap();
    // One GPU cannot hold a state elsewhere, so label it as if it did.
    state.device_id = device.ordinal() + 1;

    let result = StateVectorSimulator::from_state(device, state);
    assert!(matches!(result, Err(MahoutError::InvalidInput(_))));
}

/// The case from #1612: another GPU's context is current when a simulator
/// method is called. Without binding, the kernel runs on the other GPU
/// against memory it cannot reach, and the state is left unchanged.
#[test]
fn simulator_runs_on_its_own_gpu_when_another_gpu_is_current() {
    if device_count() < 2 {
        println!("SKIP: Needs at least two CUDA devices");
        return;
    }
    let own = CudaDevice::new(0).unwrap();
    let other = CudaDevice::new(1).unwrap();
    let mut sim = StateVectorSimulator::with_device(own.clone(), 2).unwrap();
    let src = own.htod_sync_copy(&basis(2, 1)).unwrap();

    other.bind_to_thread().unwrap();
    unsafe {
        sim.load_device(*src.device_ptr() as *const c_void, 4, false)
            .unwrap();
    }
    assert_eq!(sim.state_host().unwrap(), basis(2, 1), "load_device");

    other.bind_to_thread().unwrap();
    sim.apply_swap(0, 1, &[]).unwrap();
    assert_eq!(sim.state_host().unwrap(), basis(2, 2), "apply_swap");

    other.bind_to_thread().unwrap();
    sim.apply_gate(&X, 0, &[]).unwrap();
    assert_eq!(sim.state_host().unwrap(), basis(2, 3), "apply_gate");

    other.bind_to_thread().unwrap();
    assert_eq!(sim.norm_sq().unwrap(), 1.0, "norm_sq");

    other.bind_to_thread().unwrap();
    sim.reset().unwrap();
    assert_eq!(sim.state_host().unwrap(), basis(2, 0), "reset");
}

/// A thread with no current context makes the runtime fall back to device 0.
/// With two or more GPUs the simulator sits on the last one, so this fails
/// without binding; on a single GPU it is a smoke test.
#[test]
fn simulator_runs_on_its_own_gpu_from_a_fresh_thread() {
    let count = device_count();
    if count == 0 {
        println!("SKIP: No CUDA device available");
        return;
    }
    let mut sim = StateVectorSimulator::new(count - 1, 1).unwrap();

    std::thread::scope(|scope| {
        scope.spawn(|| sim.apply_gate(&X, 0, &[]).unwrap());
    });
    assert_eq!(sim.state_host().unwrap(), basis(1, 1));
}
