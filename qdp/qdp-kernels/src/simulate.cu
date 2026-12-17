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

// State-Vector Simulation CUDA Kernels
//
// Gate application and measurement sampling on a GPU-resident state vector.
// These kernels let QDP execute a circuit on a state it has encoded, without
// the state leaving the device.
//
// Conventions:
// - The state is complex128 (cuDoubleComplex), length 2^num_qubits.
// - Qubit q is bit q of the basis index (qubit 0 is the least-significant bit).
// - A control mask has one bit set per control qubit; a gate acts only on
//   basis states where every control bit is 1.

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include "kernel_config.h"

namespace {

int sim_grid_size(size_t work_items) {
    size_t blocks = (work_items + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE;
    if (blocks == 0) blocks = 1;
    if (blocks > MAX_GRID_BLOCKS) blocks = MAX_GRID_BLOCKS;
    return static_cast<int>(blocks);
}

struct SimNormSq {
    __host__ __device__ double operator()(const cuDoubleComplex& a) const {
        return a.x * a.x + a.y * a.y;
    }
};

struct SimScale {
    double factor;
    __host__ __device__ double operator()(double value) const {
        return value * factor;
    }
};

struct SimClampIndex {
    unsigned long long max_index;
    __host__ __device__ unsigned long long operator()(unsigned long long index) const {
        return index > max_index ? max_index : index;
    }
};

}  // namespace

/// Apply a 2x2 unitary to one target qubit, optionally controlled.
///
/// Each thread handles amplitude pairs (i0, i1) that differ only in the
/// target bit. `pair_idx` enumerates the 2^(n-1) pairs; the target bit is
/// re-inserted as 0 to form i0.
__global__ void sim_apply_gate_kernel(
    cuDoubleComplex* __restrict__ state,
    size_t num_pairs,
    unsigned int target,
    size_t control_mask,
    cuDoubleComplex m00,
    cuDoubleComplex m01,
    cuDoubleComplex m10,
    cuDoubleComplex m11
) {
    const size_t target_mask = static_cast<size_t>(1) << target;
    const size_t low_mask = target_mask - 1;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_idx < num_pairs;
         pair_idx += stride) {
        const size_t i0 = ((pair_idx & ~low_mask) << 1) | (pair_idx & low_mask);
        if ((i0 & control_mask) != control_mask) continue;
        const size_t i1 = i0 | target_mask;

        const cuDoubleComplex a0 = state[i0];
        const cuDoubleComplex a1 = state[i1];
        state[i0] = cuCadd(cuCmul(m00, a0), cuCmul(m01, a1));
        state[i1] = cuCadd(cuCmul(m10, a0), cuCmul(m11, a1));
    }
}

/// Swap two qubits, optionally controlled.
///
/// Only indices with qubit1 = 1 and qubit2 = 0 act, exchanging with the
/// partner that has qubit1 = 0 and qubit2 = 1, so each pair is touched once.
__global__ void sim_apply_swap_kernel(
    cuDoubleComplex* __restrict__ state,
    size_t state_len,
    size_t qubit1_mask,
    size_t qubit2_mask,
    size_t control_mask
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < state_len;
         idx += stride) {
        if ((idx & qubit1_mask) == 0) continue;
        if ((idx & qubit2_mask) != 0) continue;
        if ((idx & control_mask) != control_mask) continue;

        const size_t partner = idx ^ (qubit1_mask | qubit2_mask);
        const cuDoubleComplex tmp = state[idx];
        state[idx] = state[partner];
        state[partner] = tmp;
    }
}

/// Copy a complex128 state into the simulator's buffer.
__global__ void sim_load_c128_kernel(
    const cuDoubleComplex* __restrict__ src,
    cuDoubleComplex* __restrict__ dst,
    size_t state_len
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < state_len;
         idx += stride) {
        dst[idx] = src[idx];
    }
}

/// Copy a complex64 state into the simulator's complex128 buffer.
__global__ void sim_load_c64_kernel(
    const cuComplex* __restrict__ src,
    cuDoubleComplex* __restrict__ dst,
    size_t state_len
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < state_len;
         idx += stride) {
        dst[idx] = make_cuDoubleComplex(
            static_cast<double>(src[idx].x), static_cast<double>(src[idx].y));
    }
}

extern "C" {

/// Apply a (controlled) single-qubit gate.
///
/// # Arguments
/// * state_d - Device pointer to the complex128 state vector
/// * state_len - State vector length (2^num_qubits)
/// * target - Target qubit index
/// * control_mask - Bit mask of control qubits (0 = uncontrolled)
/// * matrix - HOST pointer to 8 doubles: (re, im) of m00, m01, m10, m11
/// * stream - CUDA stream (nullptr = default stream)
///
/// # Returns
/// CUDA error code (0 = cudaSuccess)
int launch_sim_apply_gate(
    void* state_d,
    size_t state_len,
    unsigned int target,
    size_t control_mask,
    const double* matrix,
    cudaStream_t stream
) {
    if (state_d == nullptr || matrix == nullptr || state_len < 2) {
        return cudaErrorInvalidValue;
    }
    const size_t target_mask = static_cast<size_t>(1) << target;
    if (target_mask >= state_len || control_mask >= state_len) {
        return cudaErrorInvalidValue;
    }
    if ((control_mask & target_mask) != 0) {
        return cudaErrorInvalidValue;
    }

    cuDoubleComplex* state = static_cast<cuDoubleComplex*>(state_d);
    const size_t num_pairs = state_len / 2;

    sim_apply_gate_kernel<<<sim_grid_size(num_pairs), DEFAULT_BLOCK_SIZE, 0, stream>>>(
        state,
        num_pairs,
        target,
        control_mask,
        make_cuDoubleComplex(matrix[0], matrix[1]),
        make_cuDoubleComplex(matrix[2], matrix[3]),
        make_cuDoubleComplex(matrix[4], matrix[5]),
        make_cuDoubleComplex(matrix[6], matrix[7])
    );

    return (int)cudaGetLastError();
}

/// Apply a (controlled) SWAP between two qubits.
///
/// # Returns
/// CUDA error code (0 = cudaSuccess)
int launch_sim_apply_swap(
    void* state_d,
    size_t state_len,
    unsigned int qubit1,
    unsigned int qubit2,
    size_t control_mask,
    cudaStream_t stream
) {
    if (state_d == nullptr || state_len < 4 || qubit1 == qubit2) {
        return cudaErrorInvalidValue;
    }
    const size_t qubit1_mask = static_cast<size_t>(1) << qubit1;
    const size_t qubit2_mask = static_cast<size_t>(1) << qubit2;
    if (qubit1_mask >= state_len || qubit2_mask >= state_len || control_mask >= state_len) {
        return cudaErrorInvalidValue;
    }
    if ((control_mask & (qubit1_mask | qubit2_mask)) != 0) {
        return cudaErrorInvalidValue;
    }

    cuDoubleComplex* state = static_cast<cuDoubleComplex*>(state_d);

    sim_apply_swap_kernel<<<sim_grid_size(state_len), DEFAULT_BLOCK_SIZE, 0, stream>>>(
        state,
        state_len,
        qubit1_mask,
        qubit2_mask,
        control_mask
    );

    return (int)cudaGetLastError();
}

/// Copy a device state into the simulator buffer, widening complex64 if needed.
///
/// # Arguments
/// * src_d - Device pointer to the source state (complex128, or complex64
///   when `src_is_c64` is non-zero)
/// * dst_d - Device pointer to the complex128 destination
/// * state_len - Number of amplitudes
///
/// # Returns
/// CUDA error code (0 = cudaSuccess)
int launch_sim_load_state(
    const void* src_d,
    void* dst_d,
    size_t state_len,
    int src_is_c64,
    cudaStream_t stream
) {
    if (src_d == nullptr || dst_d == nullptr || state_len == 0) {
        return cudaErrorInvalidValue;
    }

    cuDoubleComplex* dst = static_cast<cuDoubleComplex*>(dst_d);
    const int grid = sim_grid_size(state_len);

    if (src_is_c64 != 0) {
        sim_load_c64_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            static_cast<const cuComplex*>(src_d), dst, state_len);
    } else {
        sim_load_c128_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            static_cast<const cuDoubleComplex*>(src_d), dst, state_len);
    }

    return (int)cudaGetLastError();
}

/// Compute the squared norm (sum of |amplitude|^2) of the state.
///
/// # Arguments
/// * norm_sq_out - HOST pointer receiving the result
///
/// # Returns
/// CUDA error code (0 = cudaSuccess)
int launch_sim_norm_sq(
    const void* state_d,
    size_t state_len,
    double* norm_sq_out
) {
    if (state_d == nullptr || norm_sq_out == nullptr || state_len == 0) {
        return cudaErrorInvalidValue;
    }

    try {
        thrust::device_ptr<const cuDoubleComplex> state(
            static_cast<const cuDoubleComplex*>(state_d));
        *norm_sq_out = thrust::transform_reduce(
            state, state + state_len, SimNormSq(), 0.0, thrust::plus<double>());
    } catch (...) {
        return cudaErrorUnknown;
    }

    return cudaSuccess;
}

/// Sample measurement outcomes of all qubits in the computational basis.
///
/// Builds the cumulative distribution of |amplitude|^2 on the device and maps
/// each uniform draw to a basis index by binary search (inverse-CDF sampling).
///
/// # Arguments
/// * state_d - Device pointer to the complex128 state vector
/// * state_len - State vector length (2^num_qubits)
/// * draws_d - Device pointer to `num_shots` uniform draws in [0, 1)
/// * num_shots - Number of samples
/// * outcomes_d - Device pointer receiving `num_shots` basis indices
///
/// # Returns
/// CUDA error code (0 = cudaSuccess)
int launch_sim_sample(
    const void* state_d,
    size_t state_len,
    const double* draws_d,
    size_t num_shots,
    unsigned long long* outcomes_d
) {
    if (state_d == nullptr || draws_d == nullptr || outcomes_d == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (state_len == 0 || num_shots == 0) {
        return cudaErrorInvalidValue;
    }

    try {
        thrust::device_ptr<const cuDoubleComplex> state(
            static_cast<const cuDoubleComplex*>(state_d));
        thrust::device_vector<double> cdf(state_len);
        thrust::transform(state, state + state_len, cdf.begin(), SimNormSq());
        thrust::inclusive_scan(cdf.begin(), cdf.end(), cdf.begin());

        const double total = cdf.back();
        if (!(total > 0.0)) {
            return cudaErrorInvalidValue;
        }

        thrust::device_ptr<const double> draws(draws_d);
        thrust::device_vector<double> scaled(num_shots);
        thrust::transform(draws, draws + num_shots, scaled.begin(), SimScale{total});

        thrust::device_ptr<unsigned long long> outcomes(outcomes_d);
        thrust::upper_bound(
            cdf.begin(), cdf.end(), scaled.begin(), scaled.end(), outcomes);

        SimClampIndex clamp{static_cast<unsigned long long>(state_len - 1)};
        thrust::transform(outcomes, outcomes + num_shots, outcomes, clamp);
    } catch (...) {
        return cudaErrorUnknown;
    }

    return cudaSuccess;
}

}  // extern "C"
