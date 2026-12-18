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
// Input validation in StateVectorSimulator: a state whose metadata does not
// match its buffer, and a shot count too large to allocate.
//

#![cfg(target_os = "linux")]

use qdp_core::gpu::StateVectorSimulator;
use qdp_core::gpu::memory::GpuStateVector;
use qdp_core::{MahoutError, Precision};

mod common;

/// Pauli-X, row-major (re, im) pairs: m00, m01, m10, m11.
const X: [f64; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

#[test]
fn from_state_rejects_num_qubits_larger_than_buffer() {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let mut state = GpuStateVector::new(&device, 2, Precision::Float64).unwrap();
    // Every kernel would then cover 8 amplitudes of a 4-amplitude buffer.
    state.num_qubits = 3;

    let result = StateVectorSimulator::from_state(device, state);
    assert!(matches!(result, Err(MahoutError::InvalidInput(_))));
}

#[test]
fn from_state_rejects_size_elements_that_does_not_match_buffer() {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let mut state = GpuStateVector::new(&device, 2, Precision::Float32).unwrap();
    // Widening to complex128 would size its new buffer from this field.
    state.size_elements = 1;

    let result = StateVectorSimulator::from_state(device, state);
    assert!(matches!(result, Err(MahoutError::InvalidInput(_))));
}

#[test]
fn sample_rejects_shots_that_cannot_be_allocated() {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let sim = StateVectorSimulator::with_device(device, 1).unwrap();

    assert!(matches!(
        sim.sample(usize::MAX, 0),
        Err(MahoutError::MemoryAllocation(_))
    ));
}

#[test]
fn sample_returns_outcomes_state_by_state_for_a_batch() {
    let Some(device) = common::cuda_device() else {
        println!("SKIP: No CUDA device available");
        return;
    };
    let state = GpuStateVector::new_batch(&device, 2, 1, Precision::Float64).unwrap();
    let mut sim = StateVectorSimulator::from_state(device, state).unwrap();
    sim.reset().unwrap();
    sim.apply_gate(&X, 0, &[]).unwrap();

    assert_eq!(sim.sample(4, 7).unwrap(), vec![1; 8]);
}
