---
title: Getting Started
---

# Getting Started with Qumat

## Installation

Install Qumat from PyPI together with the backend you want to run circuits on:

```bash
pip install "qumat[qiskit]"   # or [cirq], [braket], [all]
```

The core package is light. Circuits are recorded in Mahout's own
representation, and each execution backend is an optional extra:

| Extra | Installs | Use it with |
|---|---|---|
| `qiskit` | Qiskit and Aer | `Circuit(backend="qiskit")` |
| `cirq` | Cirq | `Circuit(backend="cirq")` |
| `braket` | Amazon Braket SDK | `Circuit(backend="amazon_braket")` |
| `all` | all three of the above | any third-party backend |
| `qdp` | Mahout's GPU engine | `Encoder(device="cuda")`, `Circuit(backend="qdp")` |

Selecting a backend whose extra is not installed raises an `ImportError` that
names the extra to install.

QDP (the `qdp` extra) requires Python 3.10-3.12 and is not available on Python 3.13.

## From Source (Development)

For development or the latest changes, use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/apache/mahout.git
cd mahout
pip install uv
uv sync --group dev         # Qumat with every third-party backend and the test tools
uv sync --python '>=3.10,<3.13' --extra qdp  # With QDP (NVIDIA GPU + CUDA; QDP needs Python 3.10-3.12)
```

:::note Why uv?
The repository commits a `uv.lock`, so `uv sync` gives a reproducible development environment across Python 3.10-3.13.
:::

## Basic Usage

```python
from qumat import Circuit

qc = Circuit(backend="qiskit", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.apply_hadamard_gate(0)
qc.apply_cnot_gate(0, 1)
result = qc.execute_circuit()
print(result)
```

`backend` is one of `"qiskit"`, `"cirq"`, `"amazon_braket"`, or `"qdp"`; further
keyword arguments are that backend's options. A configuration dictionary is
also accepted:

```python
qc = Circuit({
    "backend_name": "qiskit",
    "backend_options": {"simulator_type": "aer_simulator"},
})
```

## Choosing a simulator

`backend_options["simulator_type"]` selects the simulator. Each backend
accepts the values below; anything else raises a `ValueError` that lists
them.

| `backend_name` | `simulator_type` |
|---|---|
| `"qiskit"` | `"aer_simulator"` (default), `"statevector_simulator"`, `"qasm_simulator"`, `"unitary_simulator"`, or any Aer method name such as `"matrix_product_state"` |
| `"cirq"` | `"default"` (or omit it) |
| `"amazon_braket"` | `"local"` (offline simulator, no AWS account), or `"default"` / omitted (the AWS SV1 managed simulator; needs AWS credentials and a region) |

## Reproducible sampling

Pass an integer `seed` to get the same counts every time you run a script:

```python
qc = Circuit(backend="qiskit", shots=1000, seed=42)
```

It works on the `"qiskit"`, `"cirq"`, and `"qdp"` backends. Amazon Braket's
simulators have no seed option, so `"amazon_braket"` raises a `ValueError`. The
same seed gives different counts on different backends. Seeds from 0 to
`2**32 - 1` work on all three.

Calling `execute_circuit()` again on the same `Circuit` repeats the same counts
on `"qiskit"` and `"qdp"`. On `"cirq"` each call draws new samples, and the
whole sequence of calls is reproducible.

## The QDP backend

`Circuit(backend="qdp")` runs the circuit on QDP, Mahout's own GPU engine.
Gates and measurement execute as CUDA kernels on a state vector that lives in
GPU memory. It is GPU-only: it needs the `_qdp` extension (`pip install
"qumat[qdp]"`) and an NVIDIA CUDA device, and it has no CPU fallback.

Results use the same conventions as the Qiskit backend: bitstring keys with
qubit 0 rightmost.

| Option | Values |
|---|---|
| `shots` | Number of measurement samples (default 1) |
| `device_id` | CUDA device ordinal (default 0) |
| `seed` | Integer seed for reproducible sampling |

`Circuit.load_data()` encodes classical data straight into the GPU buffer the
gates then run on:

```python
qc = Circuit(backend="qdp", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.load_data([1.0, 2.0, 3.0, 4.0], encoding_method="amplitude")
qc.apply_hadamard_gate(0)
counts = qc.execute_circuit()
```

The data goes from encoding through gates to measurement without leaving the
GPU. A state that was already encoded with `qumat.Encoder(device="cuda")` can
be passed to `Circuit.initialize()` instead; it is copied on the device.

The whole gate list is handed to the engine in one call. What each gate means
is defined once, in `qdp-core/src/circuit.rs`, independently of the GPU
platform; a platform only implements two primitives (apply a controlled 2x2
matrix, and a controlled swap). CUDA is the platform implemented today.

## Dependencies

Prior to installation, ensure Python 3.10-3.13 is installed. Qiskit, Cirq, and the Amazon Braket SDK are optional extras, installed as shown above. QDP (the `qdp` extra) requires Python 3.10-3.12 and is not available on Python 3.13.

## Apache Release

Official source releases are available at [apache.org/dist/mahout](http://www.apache.org/dist/mahout).

To verify the integrity of a downloaded release:

```bash
gpg --import KEYS
gpg --verify mahout-qumat-0.5.zip.asc mahout-qumat-0.5.zip
```

## Examples

Refer to repository examples:

- `examples/Simple_Example.ipynb`
- `examples/Optimization_Example.ipynb`

## Next Steps

- [Basic Gates](./basic-gates)
- [API Reference](./api)
- [QDP Getting Started](../qdp/getting-started.md)
