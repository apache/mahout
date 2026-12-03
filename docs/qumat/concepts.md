---
title: Core Concepts - Qumat
---

# Core Concepts

## A circuit belongs to Qumat, not to a backend

When you build a circuit, Qumat records it in its own representation, the
`CircuitIR` in `qumat.ir`. It is a plain list of gate operations, each with a
name, the qubits it acts on, and its parameters:

```python
from qumat import Circuit

qc = Circuit(backend="qiskit")
qc.create_empty_circuit(num_qubits=2)
qc.apply_hadamard_gate(0)
qc.apply_cnot_gate(0, 1)

print(qc.circuit.operations)
# [Operation(name='hadamard', qubits=(0,), params=()),
#  Operation(name='cnot', qubits=(0, 1), params=())]
```

No Qiskit, Cirq, or Braket object exists yet. The selected backend only sees
the circuit when you call `execute_circuit()`, `get_final_state_vector()`, or
`draw()`. At that point Qumat translates the recorded operations into a fresh
backend circuit and hands it over.

This has three consequences:

- **Executing never changes your circuit.** Each run works on a new
  translated copy, so you can execute, read the state vector, and execute
  again in any order.
- **The same circuit means the same thing on every backend.** Decisions such
  as how many qubits a circuit has are made once, by Qumat, before any
  backend is involved.
- **Qumat can run circuits itself.** The `"qdp"` backend executes the recorded
  operations directly on Mahout's own GPU engine. The third-party frameworks
  are one way to run a circuit, not the only one.

## One result format on every backend

Frameworks disagree about how to report results. Qiskit puts qubit 0 on the
right of a bitstring, Cirq and Braket put it on the left, and Cirq returns
integers rather than strings. Qumat hides this: whatever backend runs the
circuit, you get the same thing back.

- **Counts** from `execute_circuit()` are a `dict` mapping bitstrings to
  shots. Each bitstring has one character per qubit, with **qubit 0
  rightmost**. `"01"` means qubit 0 measured 1 and qubit 1 measured 0.
- **State vectors** from `get_final_state_vector()` are `complex128` NumPy
  arrays in which **qubit 0 is the lowest bit of the index**. The amplitude
  at index 5 (binary `101`) belongs to the state with qubits 0 and 2 set.
- **`initialize(state)`** takes a vector in that same order, so
  `initialize(v)` followed by `get_final_state_vector()` returns `v`.

```python
qc.create_empty_circuit(num_qubits=3)
qc.apply_not_gate(0)
qc.execute_circuit()          # {"001": shots} on every backend
```

## What a backend has to provide

A backend is a module `qumat/<name>_backend.py`. The full list of what it
must define is written down in one place, `qumat.backend_api`, and checked
when a `Circuit` is created, so an incomplete backend fails immediately with
a message naming what is missing.

Besides one function per gate and the functions that execute a circuit, a
backend declares four facts about itself:

| Constant | Meaning |
|---|---|
| `BIT_ORDER` | `"little"` or `"big"`: where qubit 0 sits in the framework's own results. Qumat converts; the backend does not. |
| `SUPPORTS_STATE_INITIALIZATION` | Whether it can start a circuit in an arbitrary state. |
| `ACCEPTS_DEVICE_STATE` | Whether it loads GPU-resident states itself. |
| `SUPPORTS_BATCH` | Whether one circuit can run over a batch of starting states. |

## Running one circuit over a batch

On the `"qdp"` backend, `load_data()` accepts a 2-D array with one sample per
row. The engine encodes the whole batch into one GPU buffer and applies every
gate to all samples in a single kernel launch.

```python
qc = Circuit(backend="qdp", shots=1000)
qc.create_empty_circuit(num_qubits=2)
qc.load_data(batch)              # shape (num_samples, 4)
qc.apply_hadamard_gate(0)

counts = qc.execute_circuit()            # one dict per sample
states = qc.get_final_state_vector()     # shape (num_samples, 4)
```

The other backends run one state at a time and raise `NotImplementedError`
when given a batch.

## Reaching the backend's own circuit

If you need a framework-specific feature, `to_native()` returns the translated
object:

```python
native = qc.to_native()   # a qiskit.QuantumCircuit for backend="qiskit"
```

The returned object is a copy. Changes you make to it are not written back
into the Qumat circuit.

## Backend versus device

Qumat has two independent choices that are easy to confuse:

- `Circuit(backend=...)` picks the framework that executes a circuit.
- `Encoder(device=...)` picks the GPU platform that QDP encodes data on.

`Circuit.initialize(state)` connects the two by preparing a circuit in a
state produced by an `Encoder`.

## Tying a circuit to an encoder

An `Encoder` and a `Circuit` each need to know which GPU to use. Pass the
encoder to the circuit and the GPU is chosen once:

```python
from qumat import Circuit, Encoder

encoder = Encoder(device="cuda", device_id=1)
qc = Circuit(backend="qdp", encoder=encoder)
```

On the `"qdp"` backend the circuit then runs on the encoder's own engine, so
the two cannot end up on different GPUs. On the other backends the encoder is
what `load_data()` encodes with. `QuantumDataLoader.use_encoder(encoder)` does
the same for a data loader.

There are two ways to get encoded data into a circuit, and they differ in
whether you keep the encoded state:

| Call | You get the encoded state | Copies on the GPU |
|---|---|---|
| `encoder.encode(...)` then `qc.initialize(state)` | Yes, to use elsewhere too | Once |
| `qc.load_data(data)` | No | Never (on `"qdp"`) |

An encoder defaults to `float32` while the `"qdp"` backend simulates in
`float64`, so `initialize()` also widens the state. Create the encoder with
`precision="float64"` to skip that conversion.
