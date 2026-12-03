---
title: Examples - QDP
---

# Examples

:::info Prerequisites
These examples require Linux with an NVIDIA GPU and CUDA.

- Install QDP support: `pip install qumat[qdp]`
- Optional deps used below: `torch`, `numpy`
:::

## Example 0: Encode and run a circuit entirely on the GPU

`Circuit.load_data()` encodes classical data with QDP and starts the circuit in
that state. On the `"qdp"` backend the encoded state is the buffer the gates
run on, so nothing is copied.

```python
import qumat

qc = qumat.Circuit(backend="qdp", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.load_data([1.0, 2.0, 3.0, 4.0], encoding_method="amplitude")
qc.apply_hadamard_gate(0)
counts = qc.execute_circuit()
```

To reuse a state you already encoded, pass it to `initialize()`. It accepts a
QDP tensor, a `torch.Tensor`, a NumPy array, or a list of amplitudes, and is
supported on the `qdp`, `qiskit`, and `cirq` backends. The third-party
backends copy the state to host memory first.

```python
encoder = qumat.Encoder(device="cuda")
state = encoder.encode([1.0, 2.0, 3.0, 4.0], num_qubits=2, encoding_method="amplitude")

qc = qumat.Circuit(backend="qiskit", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.initialize(state)
```

### Running the circuit over a batch

Pass a 2-D array, one sample per row. Every gate is applied to all samples in
one kernel launch.

```python
import numpy as np

batch = np.random.rand(64, 4)

qc = qumat.Circuit(backend="qdp", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.load_data(batch, encoding_method="amplitude")
qc.apply_hadamard_gate(0)

counts = qc.execute_circuit()            # list of 64 dicts
states = qc.get_final_state_vector()     # array of shape (64, 4)
```

## Example 1: Basic Encode + DLPack to PyTorch

```python
import torch
import qumat.qdp as qdp

engine = qdp.Encoder(device_id=0)
qtensor = engine.encode(
    [0.5, 0.5, 0.5, 0.5],
    num_qubits=2,
    encoding_method="amplitude",
)

# DLPack capsule is single-consume; convert once.
tensor = torch.from_dlpack(qtensor)
assert tensor.is_cuda
assert tensor.shape == (1, 4)  # [batch_size, 2^num_qubits]
```
