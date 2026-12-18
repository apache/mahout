
<!--
Licensed to the Apache Software Foundation (ASF) under one or more
contributor license agreements.  See the NOTICE file distributed with
this work for additional information regarding copyright ownership.
The ASF licenses this file to You under the Apache License, Version 2.0
(the "License"); you may not use this file except in compliance with
the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Apache Mahout

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![PyPI version](https://img.shields.io/pypi/v/qumat.svg?color=blue)](https://pypi.org/project/qumat/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/qumat.svg?color=blue)](https://pypi.org/project/qumat/)
[![GitHub Stars](https://img.shields.io/github/stars/apache/mahout.svg)](https://github.com/apache/mahout/stargazers)
[![GitHub Contributors](https://img.shields.io/github/contributors/apache/mahout.svg)](https://github.com/apache/mahout/graphs/contributors)

The goal of the Apache Mahout™ project is to build an environment for quickly creating scalable, performant machine learning applications.\
For additional information about Mahout, visit the [Mahout Home Page](http://mahout.apache.org/)

## Qumat

<p align="center">
  <img src="https://raw.githubusercontent.com/apache/mahout/refs/heads/main/docs/assets/mascot_with_text.png" width="400" alt="Apache Mahout">
</p>

Qumat is a high-level Python library for quantum computing that provides:

- **Quantum Circuit Abstraction** - Build quantum circuits with standard gates (Hadamard, CNOT, Pauli, etc.) and run them on Qiskit, Cirq, or Amazon Braket with a single unified API. Write once, execute anywhere. Check out [basic gates](https://mahout.apache.org/docs/qumat/basic-gates/) for a quick introduction to the basic gates supported across all backends.
- **QDP** - Mahout's own GPU-native engine. It encodes classical data into quantum states with GPU-accelerated kernels, and hands them to PyTorch, NumPy, and TensorFlow through zero-copy DLPack.

## Quick Start

```bash
pip install "qumat[qiskit]"     # or [cirq], [braket], [all]
```

The core package is light: circuits are recorded in Mahout's own
representation, and each execution backend is an optional extra.

| Extra | Installs | Use it with |
|---|---|---|
| `qiskit` | Qiskit and Aer | `Circuit(backend="qiskit")` |
| `cirq` | Cirq | `Circuit(backend="cirq")` |
| `braket` | Amazon Braket SDK | `Circuit(backend="amazon_braket")` |
| `all` | all three of the above | any third-party backend |
| `qdp` | Mahout's GPU engine | `Encoder(device="cuda")`, `Circuit(backend="qdp")` |

The `qdp` extra needs Linux, an NVIDIA GPU with CUDA, and Python 3.10-3.12.

### Qumat: Run a Quantum Circuit

```python
from qumat import Circuit

qc = Circuit(backend="qiskit", shots=1000)   # or "cirq", "amazon_braket"
qc.create_empty_circuit(num_qubits=2)
qc.apply_hadamard_gate(0)
qc.apply_cnot_gate(0, 1)
qc.execute_circuit()
```

The configuration dictionary form
`Circuit({"backend_name": ..., "backend_options": {...}})` is also accepted.

### QDP: Encode data for Quantum ML

```python
from qumat import Encoder

encoder = Encoder(device="cuda")   # or device="amd" on ROCm
state = encoder.encode([1.0, 2.0, 3.0, 4.0], num_qubits=2, encoding_method="amplitude")
```

`device` picks the GPU platform the encoding runs on. `backend` picks the
framework that executes a circuit. The two choices are independent.

### Encode and run entirely on the GPU

```python
qc = Circuit(backend="qdp", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.load_data([1.0, 2.0, 3.0, 4.0], encoding_method="amplitude")
qc.apply_hadamard_gate(0)
qc.execute_circuit()
```

`load_data()` encodes straight into the GPU buffer the gates then run on.
Give it a 2-D array to run the same circuit over a whole batch of samples.

Results have the same format on every backend: counts are `{bitstring: shots}`
with qubit 0 as the rightmost character.
To run an already-encoded state on another backend, pass it to
`initialize()`; the `qiskit` and `cirq` backends copy it to host memory first.

## Legal
Please see the `NOTICE.txt` included in this directory for more information.
