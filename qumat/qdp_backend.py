#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""QDP circuit backend: executes a circuit on Mahout's own GPU engine.

Selected with ``Circuit(backend="qdp")``.  The whole gate list is handed to
the ``_qdp`` extension in one call; what each gate means is defined once in
Rust (``qdp-core/src/circuit.rs``) and executed by CUDA kernels
(``qdp-kernels/src/simulate.cu``) on a state vector that lives in GPU memory.

One engine owns the device for both halves of the pipeline: data passed to
``Circuit.load_data()`` is encoded straight into the buffer the gates then
run on, so nothing is copied between encoding and simulation.

This backend is GPU-only by design: it needs the ``_qdp`` extension and a
CUDA device, and it has no CPU fallback.

Conventions match the Qiskit backend so results are directly comparable:
qubit 0 is the least-significant bit of the basis index, and measurement
results are a ``dict`` mapping bitstrings (qubit 0 rightmost) to counts.

Backend options (all optional):

- ``shots``: number of measurement samples (default 1).
- ``device_id``: CUDA device ordinal (default 0).
- ``seed``: integer seed for reproducible sampling; without one, every
  execution draws fresh samples.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from qumat.qdp._native import get_qdp

#: ``Circuit.initialize()`` hands the caller's state to ``prepare_state()``
#: instead of converting it to a host array, so a GPU-resident QDP tensor is
#: loaded on the device.
ACCEPTS_DEVICE_STATE = True
BIT_ORDER = "little"  # qubit 0 is the least-significant bit, Qumat's own order
SUPPORTS_STATE_INITIALIZATION = True
#: One circuit can run over a whole batch of encoded samples in one call.
SUPPORTS_BATCH = True

SUPPORTED_SIMULATOR_TYPES = ("default", "statevector")

_INSTALL_MSG = (
    "The 'qdp' circuit backend runs on the GPU and needs the _qdp native "
    'extension with a CUDA device. Install it with: pip install "qumat[qdp]" '
    "(Python 3.10-3.12), or build it from source with: "
    "cd qdp/qdp-python && maturin develop --release."
)


@dataclass
class QdpBackend:
    """The QDP engine a circuit runs on, plus its execution settings.

    ``engine`` is the single native object that owns the GPU device; it both
    encodes data and creates the simulators that run gates.
    """

    engine: Any
    shots: int = 1
    seed: int | None = None


@dataclass(frozen=True)
class EncodedInput:
    """Classical data to encode as the circuit's starting state.

    Recorded by ``Circuit.load_data()``.  The engine encodes it directly into
    the simulator's buffer when the circuit runs.  ``data`` is one sample
    (1-D) or a batch with one sample per row (2-D); a batch gives a simulator
    holding one state per sample.
    """

    data: Any
    encoding_method: str = "amplitude"


@dataclass
class QdpNativeCircuit:
    """The gate list handed to the engine, plus an optional starting state.

    Each operation is ``(name, qubits, params)`` using the gate names of
    ``qumat.ir``; ``qubits`` lists controls first and targets last.
    """

    num_qubits: int | None = None
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = field(
        default_factory=list
    )
    initial_state: Any | None = None


def counts_as_bitstrings(
    raw_counts: Mapping[str, int], num_qubits: int
) -> dict[str, int]:
    return dict(raw_counts)


def initialize_backend(
    backend_config: Mapping[str, Any], encoder: Any | None = None
) -> QdpBackend:
    """Create the backend, optionally running on an ``Encoder``'s engine.

    With ``encoder``, the circuit runs on the very engine that encoder
    encodes with, so the GPU is chosen in one place and the two cannot
    disagree.  Without it, the backend creates its own engine for
    ``device_id`` (which still shares the GPU's device handle natively).
    """
    options = backend_config.get("backend_options", {})
    simulator_type = options.get("simulator_type", "default")
    if simulator_type not in SUPPORTED_SIMULATOR_TYPES:
        raise ValueError(
            f"Unsupported simulator_type {simulator_type!r} for the QDP backend. "
            "Supported values: 'default' or 'statevector', or omit simulator_type."
        )
    seed = options.get("seed")
    shots = int(options.get("shots", 1))
    seed = None if seed is None else int(seed)

    if encoder is not None:
        # Checked before the extension is needed, so a wrong pairing is
        # reported as such even where QDP is not installed.
        if encoder.device != "cuda":
            raise ValueError(
                "The 'qdp' circuit backend runs on CUDA only, but the encoder "
                f"uses device={encoder.device!r}. Use Encoder(device='cuda'), or "
                "run the circuit on another backend."
            )
        if "device_id" in options and int(options["device_id"]) != encoder.device_id:
            raise ValueError(
                f"device_id={options['device_id']} conflicts with the encoder, "
                f"which is on device_id={encoder.device_id}. Pass only the "
                "encoder; the circuit follows its GPU."
            )

    qdp = get_qdp()
    engine_class = getattr(qdp, "QdpEngine", None) if qdp else None
    if engine_class is None or not hasattr(qdp, "StateVectorSimulator"):
        raise RuntimeError(_INSTALL_MSG)

    if encoder is not None:
        engine = encoder.native_engine
    else:
        engine = engine_class(int(options.get("device_id", 0)), "float64")
    return QdpBackend(engine=engine, shots=shots, seed=seed)


def create_empty_circuit(num_qubits: int | None = None) -> QdpNativeCircuit:
    return QdpNativeCircuit(num_qubits=num_qubits)


def prepare_state(state: Any, num_qubits: int) -> Any:
    """Normalize what ``Circuit.initialize()`` received into a loadable state.

    A QDP tensor on a CUDA device is returned as the native tensor and is
    later copied device-to-device.  Anything else (lists, NumPy arrays, CPU
    or non-QDP tensors) is validated and converted to a host array.
    """
    qdp = get_qdp()
    native_tensor_type = getattr(qdp, "QuantumTensor", None) if qdp else None
    # qumat.qdp.QuantumTensor wraps the device-native object in ``value``.
    candidate = getattr(state, "value", state)
    if native_tensor_type is not None and isinstance(candidate, native_tensor_type):
        return candidate

    from qumat.circuit import _state_to_numpy

    return _state_to_numpy(state, num_qubits)


def initialize_state(circuit: QdpNativeCircuit, state: Any) -> None:
    circuit.initial_state = state


def _recorder(name: str) -> Any:
    def apply(circuit: QdpNativeCircuit, *args: Any) -> None:
        from qumat.ir import GATE_QUBITS

        arity = GATE_QUBITS[name]
        circuit.ops.append((name, tuple(args[:arity]), tuple(args[arity:])))

    apply.__name__ = f"apply_{name}_gate"
    return apply


# The engine understands the IR's gate names directly, so every gate is
# recorded as-is; there is nothing to translate.
apply_not_gate = _recorder("not")
apply_hadamard_gate = _recorder("hadamard")
apply_cnot_gate = _recorder("cnot")
apply_cz_gate = _recorder("cz")
apply_toffoli_gate = _recorder("toffoli")
apply_swap_gate = _recorder("swap")
apply_cswap_gate = _recorder("cswap")
apply_pauli_x_gate = _recorder("pauli_x")
apply_pauli_y_gate = _recorder("pauli_y")
apply_pauli_z_gate = _recorder("pauli_z")
apply_t_gate = _recorder("t")
apply_s_gate = _recorder("s")
apply_phase_gate = _recorder("phase")
apply_rx_gate = _recorder("rx")
apply_ry_gate = _recorder("ry")
apply_rz_gate = _recorder("rz")
apply_u_gate = _recorder("u")


def _resolve(value: Any, parameter_values: Mapping[str, Any]) -> float:
    if isinstance(value, str):
        if value not in parameter_values:
            raise ValueError(f"Circuit contains unbound parameter {value!r}.")
        return float(parameter_values[value])
    return float(value)


def _run(
    circuit: QdpNativeCircuit,
    backend: QdpBackend,
    parameter_values: Mapping[str, Any],
) -> Any:
    """Create the starting state on the GPU and run the whole circuit on it."""
    if not circuit.num_qubits:
        raise ValueError("The QDP backend needs a circuit with at least one qubit.")
    import numpy as np

    engine = backend.engine
    state = circuit.initial_state
    native_tensor_type = getattr(get_qdp(), "QuantumTensor", None)

    if isinstance(state, EncodedInput):
        data = np.ascontiguousarray(state.data, dtype=np.float64)
        if data.ndim == 2:
            simulator = engine.encode_batch_into_simulator(
                data, circuit.num_qubits, state.encoding_method
            )
        else:
            simulator = engine.encode_into_simulator(
                data.reshape(-1), circuit.num_qubits, state.encoding_method
            )
    else:
        simulator = engine.simulator(circuit.num_qubits)
        if native_tensor_type is not None and isinstance(state, native_tensor_type):
            simulator.load_tensor(state)
        elif state is not None:
            amplitudes = np.ascontiguousarray(state, dtype=np.complex128)
            simulator.load_amplitudes(amplitudes.view(np.float64))

    simulator.run_circuit(
        [
            (name, list(qubits), [_resolve(p, parameter_values) for p in params])
            for name, qubits, params in circuit.ops
        ]
    )
    return simulator


def _is_batch(circuit: QdpNativeCircuit) -> bool:
    state = circuit.initial_state
    return isinstance(state, EncodedInput) and getattr(state.data, "ndim", 1) == 2


def _count(outcomes: list[int], width: int) -> dict[str, int]:
    counts: dict[int, int] = {}
    for outcome in outcomes:
        counts[outcome] = counts.get(outcome, 0) + 1
    return {
        format(index, f"0{width}b"): count for index, count in sorted(counts.items())
    }


def execute_circuit(
    circuit: QdpNativeCircuit,
    backend: QdpBackend,
    backend_config: MutableMapping[str, Any],
) -> dict[str, int] | list[dict[str, int]]:
    """Run and measure; one counts dict, or one per sample for a batch."""
    shots = int(backend_config.get("backend_options", {}).get("shots", backend.shots))
    simulator = _run(circuit, backend, backend_config.get("parameter_values") or {})
    # Without a seed every execution must draw fresh samples.
    seed = backend.seed if backend.seed is not None else secrets.randbits(64)
    outcomes = simulator.sample(shots, seed)
    width = circuit.num_qubits or 0

    if _is_batch(circuit):
        return [
            _count(outcomes[start : start + shots], width)
            for start in range(0, len(outcomes), shots)
        ]
    return _count(outcomes, width)


def get_final_state_vector(
    circuit: QdpNativeCircuit,
    backend: QdpBackend,
    backend_config: MutableMapping[str, Any],
) -> Any:
    """Return the final state as a host NumPy array, like the other backends.

    For a batch, the states are concatenated sample by sample.
    """
    import numpy as np

    simulator = _run(circuit, backend, backend_config.get("parameter_values") or {})
    interleaved = np.asarray(simulator.state_vector(), dtype=np.float64)
    return interleaved.view(np.complex128)


def get_final_state_tensor(
    circuit: QdpNativeCircuit,
    backend: QdpBackend,
    backend_config: MutableMapping[str, Any],
) -> Any:
    """Return the final state as a native tensor that stays on the GPU."""
    simulator = _run(circuit, backend, backend_config.get("parameter_values") or {})
    return simulator.to_tensor()


def draw_circuit(circuit: QdpNativeCircuit) -> str:
    lines = [f"QdpCircuit({circuit.num_qubits or 0} qubits)"]
    if isinstance(circuit.initial_state, EncodedInput):
        lines.append(f"  load_data({circuit.initial_state.encoding_method})")
    elif circuit.initial_state is not None:
        lines.append("  initialize(state)")
    for name, qubits, params in circuit.ops:
        args = ", ".join(f"q{q}" for q in qubits)
        if params:
            args += "; " + ", ".join(str(p) for p in params)
        lines.append(f"  {name}({args})")
    return "\n".join(lines)


def calculate_prob_zero(
    results: dict[str, int] | list[dict[str, int]],
    ancilla_qubit: int,
    num_qubits: int,
) -> float:
    """Probability of measuring ``ancilla_qubit`` in |0>.

    Bitstrings are little-endian like Qiskit: the rightmost bit is qubit 0.
    """
    if isinstance(results, list):
        results = results[0]

    total_shots = sum(results.values())
    count_zero = 0
    for state, count in results.items():
        if len(state) > ancilla_qubit and state[-(ancilla_qubit + 1)] == "0":
            count_zero += count
    return count_zero / total_shots if total_shots > 0 else 0.0
