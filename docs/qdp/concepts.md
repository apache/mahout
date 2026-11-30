---
title: Core Concepts - QDP
---

# Core Concepts

This page explains the core concepts behind QDP (Quantum Data Plane): the architecture, the supported encoding methods, GPU memory management, DLPack zero-copy integration, and key performance characteristics.

---

## 1. Architecture overview

At a high level, QDP is organized as layered components:

- **Python API (Qumat)**: `qumat.qdp` is the Python package, shipped inside the `qumat` wheel. `Encoder(device=...)` selects the GPU platform.
- **Python native extension (PyO3)**: `qdp/qdp-python` builds the `_qdp` module, bridging Python ↔ Rust and implementing Python-side DLPack (`__dlpack__`).
- **Rust core**: `qdp/qdp-core` contains the engine (`QdpEngine`), which owns the GPU device for both encoding and simulation, plus encoder implementations, the device-independent gate definitions (`circuit.rs`), the state-vector simulator, IO readers, GPU pipelines, and DLPack export.
- **CUDA kernels**: `qdp/qdp-kernels` provides the CUDA kernels invoked by the Rust encoders, plus the gate and sampling kernels (`simulate.cu`) behind `Circuit(backend="qdp")`.

Data flow (conceptual):

```
Python (qumat.qdp)  →  _qdp (PyO3)  →  qdp-core (Rust)  →  qdp-kernels (CUDA)
        │                        │              │                 │
        └──── torch.from_dlpack(qtensor) ◄──────┴── DLPack DLManagedTensor (GPU ptr)
```

---

## 2. What QDP produces: a GPU-resident state vector

QDP encodes classical data into a **state vector** $\vert\psi\rangle$ for $n$ qubits.

- **State length**: $2^{n}$
- **Type**: complex numbers (on GPU)
- **Shape exposed via DLPack**:
  - Single sample: `[1, 2^n]` (always 2D)
  - Batch: `[batch_size, 2^n]`

QDP supports two output precisions:

- **complex64** (2×float32) when output precision is `float32`
- **complex128** (2×float64) when output precision is `float64`

---

## 3. Encoder selection and validation

QDP uses a strategy pattern for encoding methods:

- `encoding_method` is a string, e.g. `"amplitude"`, `"basis"`, `"angle"`
- QDP maps it to a concrete encoder at runtime

All encoders perform input validation (at minimum):

- $1 \le n \le 30$
- input is not empty
- for amplitude: `len(data) <= 2^n`; for angle: `len(data) = n` (one per qubit); for basis: index in range

Note: $n=30$ is already very large—just the output state for a single sample is on the order of $2^{30}$ complex numbers.

---

## 4. Encoding methods (amplitude, basis, angle, phase, IQP)

### 4.1 Amplitude encoding

**Goal**: represent a real-valued feature vector $x$ as quantum amplitudes:

$$
\vert\psi\rangle = \sum_{i=0}^{2^{n}-1} \frac{x_i}{\|x\|_2}\,\vert i\rangle
$$

Key properties in QDP:

- **Normalization**: QDP computes $\|x\|_2$ and rejects zero-norm inputs.
- **Padding**: if `len(x) < 2^n`, the remaining amplitudes are treated as zeros.
- **GPU execution**: the normalization and write into the GPU state vector is performed by CUDA kernels.
- **Batch support**: amplitude encoding supports a batch path to reduce kernel launch / allocation overhead (recommended when encoding many samples).

When to use it:

- You have dense real-valued vectors and want a direct amplitude representation.

Trade-offs:

- Output size grows exponentially with `num_qubits` ($2^n$), so it can become memory-heavy quickly.

### 4.2 Basis encoding

**Goal**: map an integer index $i$ into a computational basis state $\vert i\rangle$.

For $n$ qubits with $0 \le i < 2^n$:

- $\psi[i] = 1$
- $\psi[j] = 0$ for all $j \ne i$

Key properties in QDP:

- **Input shape**:
  - single sample expects exactly one value: `[index]`
  - batch expects one index per sample (effectively `sample_size = 1`)
- **Range checking**: indices must be valid for the chosen `num_qubits`
- **GPU execution**: kernel sets the one-hot amplitude at the requested index

When to use it:

- Your data naturally represents discrete states (categories, token IDs, hashed features, etc.).

### 4.3 Angle encoding

**Goal**: map one real angle per qubit to a product state. For angles $x_0, \ldots, x_{n-1}$ (one per qubit):

$$
\vert\psi(x)\rangle = \bigotimes_{k=0}^{n-1} \bigl( \cos(x_k)\,\vert 0\rangle + \sin(x_k)\,\vert 1\rangle \bigr)
$$

So each basis state $\vert i\rangle$ gets a real amplitude $\prod_{k} \bigl( (i_k=0 \Rightarrow \cos(x_k)),\ (i_k=1 \Rightarrow \sin(x_k)) \bigr)$ (no phase; state is real-valued in the computational basis).

Key properties in QDP:

- **Input shape**: exactly **one angle per qubit** — `sample_size` must equal `num_qubits`. Single sample: length-`n` vector; batch: shape `[batch_size, n]`.
- **Validation**: all angles must be finite (no NaN/Inf). Input is not normalized.
- **GPU execution**: CUDA kernels compute the product-state amplitudes directly (no circuit simulation).
- **Batch support**: angle encoding supports a batch path for many samples; streaming Parquet with `"angle"` is also supported.

When to use it:

- You have per-qubit or per-feature rotation angles (e.g. from classical preprocessing or embedding) and want a product state on GPU.

Trade-offs:

- Only $n$ real numbers per sample, so input is compact. Output is still $2^n$ complex amplitudes. Does not by itself create entanglement (product state).

### 4.4 Phase encoding

**Goal**: map one phase angle per qubit to a product state with uniform magnitudes and basis-dependent phases.

For phase angles $x_0, \ldots, x_{n-1}$:

$$
\vert\psi(x)\rangle = \bigotimes_{k=0}^{n-1} \frac{1}{\sqrt{2}}\left(\vert 0\rangle + e^{i x_k}\vert 1\rangle\right)
$$

Key properties in QDP:

- **Input shape**: exactly one phase angle per qubit.
- **Validation**: all phase angles must be finite.
- **State structure**: all computational-basis amplitudes have equal magnitude $1/\sqrt{2^n}$; the data changes the phases, not the magnitudes.
- **Route support**: phase encoding is available on the CUDA and AMD encode paths. It is not currently part of the CUDA tensor direct-input fast path.

When to use it:

- You want a product-state embedding where classical information is carried in phases instead of amplitude magnitudes.

### 4.5 IQP and IQP-Z encoding

**Goal**: build diagonal-phase embeddings in the IQP family.

QDP supports two related methods:

- **`iqp-z`**: Z-only diagonal phases with `n` parameters for `n` qubits.
- **`iqp`**: Z + ZZ diagonal phases with `n + n(n-1)/2` parameters.

Key properties in QDP:

- **Input shape**:
  - `iqp-z`: exactly `n` parameters
  - `iqp`: exactly `n + n(n-1)/2` parameters
- **Validation**: all parameters must be finite.
- **State structure**: unlike `angle` and `phase`, these methods can encode entangling structure through the diagonal phase construction.
- **Route support**: `iqp` and `iqp-z` are supported on the CUDA and AMD encode paths.

When to use them:

- You want an IQP-style feature map and need either the full Z+ZZ form (`iqp`) or the Z-only variant (`iqp-z`).

---

## 5. GPU memory management

QDP is designed to keep the encoded states on the GPU and to avoid unnecessary allocations/copies where possible.

### 5.1 Output state vector allocation

For each encoded sample, QDP allocates a state vector of size $2^n$. Memory usage grows exponentially:

- complex128 uses 16 bytes per element
- rough output size (single sample) is:
  - $2^n \times 16$ bytes for complex128
  - $2^n \times 8$ bytes for complex64

QDP performs **pre-flight checks** before large allocations to fail fast with an OOM-aware message (e.g., suggesting smaller `num_qubits` or batch size).

### 5.2 Pinned host memory and streaming pipelines

For high-throughput IO → GPU workflows (especially streaming from Parquet), QDP uses:

- **Pinned host buffers** (page-locked memory) to speed up host↔device transfers.
- **Double buffering** (ping-pong) so one buffer can be filled while another is being processed.
- **Device staging buffers** (for streaming) so that copies and compute can overlap.

Streaming Parquet encoding is implemented as a **producer/consumer pipeline**:

- a background IO thread reads chunks into pinned host buffers
- the GPU side processes each chunk while IO continues

In the current implementation, streaming Parquet supports:

- `"amplitude"`
- `"angle"`
- `"basis"`

### 5.3 Asynchronous copy/compute overlap (dual streams)

For large workloads, QDP uses multiple CUDA streams and CUDA events to overlap:

- **H2D copies** (copy stream)
- **kernel execution** (compute stream)

This reduces time spent waiting on PCIe transfers and can improve throughput substantially for large batches.

---

## 6. DLPack zero-copy integration

QDP exposes results using the **DLPack protocol**, which allows frameworks like PyTorch to consume GPU memory **without copying**.

Conceptually:

1. Rust allocates GPU memory for the state vector.
2. Rust wraps it into a DLPack `DLManagedTensor`.
3. Python returns an object that implements `__dlpack__`.
4. PyTorch calls `torch.from_dlpack(qtensor)` and takes ownership via DLPack's deleter.

Important details:

- The returned DLPack capsule is **single-consume** (can only be used once). This prevents double-free bugs.
- Memory lifetime is managed safely via reference counting on the Rust side, and freed by the DLPack deleter when the consumer releases it.

---

## 7. Performance characteristics and practical guidance

### 7.1 What makes QDP fast

- GPU kernels replace circuit-based state preparation for the supported encodings.
- Batch APIs reduce allocation and kernel launch overhead.
- Streaming pipelines overlap IO and GPU compute.

### 7.2 Choosing parameters wisely

- **Prefer batch encoding** when encoding many samples (lower overhead, better GPU utilization).
- **Keep `num_qubits` realistic**. Output size is $2^n$ and becomes the dominant cost quickly.
- **Pick the right encoding**:
  - amplitude: dense real-valued vectors
  - angle: one real angle per qubit (product state)
  - basis: discrete indices / categorical states

### 7.3 Profiling

If you need to understand where time is spent (copy vs compute), QDP supports NVTX-based profiling. See [Observability](./observability).
