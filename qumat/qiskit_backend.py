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
from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import qiskit
from qiskit_aer import AerError, AerSimulator

# Backend contract (see qumat.backend_api).
BIT_ORDER = "little"  # Qiskit: qubit 0 is the rightmost bit
SUPPORTS_STATE_INITIALIZATION = True
ACCEPTS_DEVICE_STATE = False
SUPPORTS_BATCH = False


def counts_as_bitstrings(
    raw_counts: Mapping[str, int], num_qubits: int
) -> dict[str, int]:
    # Qiskit separates classical registers with spaces.
    return {bits.replace(" ", ""): shots for bits, shots in raw_counts.items()}


def initialize_backend(backend_config: Mapping[str, Any]) -> AerSimulator:
    backend_options = backend_config["backend_options"]
    simulator_type = backend_options.get("simulator_type", "aer_simulator")
    shots = backend_options.get("shots", 1)

    # Map legacy simulator types to AerSimulator methods
    simulator_methods = {
        "aer_simulator": "automatic",
        "statevector_simulator": "statevector",
        "qasm_simulator": "automatic",
        "unitary_simulator": "unitary",
    }

    # Anything else is passed to Aer as a simulation method name.
    method = simulator_methods.get(simulator_type, simulator_type)
    try:
        backend = AerSimulator(method=method)
    except AerError as exc:
        raise ValueError(
            f"Unsupported simulator_type {simulator_type!r} for the Qiskit backend. "
            f"Supported values: {', '.join(map(repr, simulator_methods))}, or an "
            f"Aer simulation method: "
            f"{', '.join(map(repr, AerSimulator().available_methods()))}."
        ) from exc

    backend.shots = shots  # type: ignore[assignment, misc]  # runtime-settable
    return backend


def create_empty_circuit(num_qubits: int | None = None) -> qiskit.QuantumCircuit:
    if num_qubits is not None:
        return qiskit.QuantumCircuit(num_qubits)
    else:
        return qiskit.QuantumCircuit()


def initialize_state(circuit: qiskit.QuantumCircuit, amplitudes: Any) -> None:
    # Qiskit's initialize() resets the qubits, then prepares ``amplitudes`` with
    # qubit 0 as the least-significant bit of the basis index, matching the
    # ordering of get_final_state_vector().
    circuit.initialize(amplitudes, list(range(circuit.num_qubits)))


def apply_not_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a NOT gate (X gate) on the specified qubit
    circuit.x(qubit_index)


def apply_hadamard_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a Hadamard gate on the specified qubit
    circuit.h(qubit_index)


def apply_cnot_gate(
    circuit: qiskit.QuantumCircuit,
    control_qubit_index: int,
    target_qubit_index: int,
) -> None:
    # Apply a CNOT gate (controlled-X gate) with the specified control and
    # target qubits
    circuit.cx(control_qubit_index, target_qubit_index)


def apply_cz_gate(
    circuit: qiskit.QuantumCircuit, qubit_index1: int, qubit_index2: int
) -> None:
    circuit.cz(qubit_index1, qubit_index2)


def apply_toffoli_gate(
    circuit: qiskit.QuantumCircuit,
    control_qubit_index1: int,
    control_qubit_index2: int,
    target_qubit_index: int,
) -> None:
    # Apply a Toffoli gate (controlled-controlled-X gate) with the
    # specified control and target qubits
    circuit.ccx(control_qubit_index1, control_qubit_index2, target_qubit_index)


def apply_swap_gate(
    circuit: qiskit.QuantumCircuit, qubit_index1: int, qubit_index2: int
) -> None:
    # Apply a SWAP gate to exchange the states of two qubits
    circuit.swap(qubit_index1, qubit_index2)


def apply_cswap_gate(
    circuit: qiskit.QuantumCircuit,
    control_qubit_index: int,
    target_qubit_index1: int,
    target_qubit_index2: int,
) -> None:
    # Apply a controlled-SWAP (Fredkin) gate with the specified control and target qubits
    circuit.cswap(control_qubit_index, target_qubit_index1, target_qubit_index2)


def apply_pauli_x_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a Pauli X gate on the specified qubit
    circuit.x(qubit_index)


def apply_pauli_y_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a Pauli Y gate on the specified qubit
    circuit.y(qubit_index)


def apply_pauli_z_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a Pauli Z gate on the specified qubit
    circuit.z(qubit_index)


def apply_t_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply a T gate (π/8 gate) on the specified qubit
    circuit.t(qubit_index)


def apply_s_gate(circuit: qiskit.QuantumCircuit, qubit_index: int) -> None:
    # Apply an S gate (phase gate, sqrt(Z)) on the specified qubit
    circuit.s(qubit_index)


def execute_circuit(
    circuit: qiskit.QuantumCircuit,
    backend: AerSimulator,
    backend_config: MutableMapping[str, Any],
) -> dict[str, int]:
    working_circuit = circuit.copy()

    # Add measurements if they are not already present
    # Check if circuit already has measurement operations
    has_measurements = any(
        isinstance(inst.operation, qiskit.circuit.Measure)
        for inst in working_circuit.data
    )
    if not has_measurements:
        working_circuit.measure_all()

    # Ensure the circuit is parameterized properly
    if working_circuit.parameters:
        # Parse the global parameter configuration
        parameter_bindings = {
            param: backend_config["parameter_values"][str(param)]
            for param in working_circuit.parameters
        }
        transpiled_circuit = qiskit.transpile(working_circuit, backend)
        bound_circuit = transpiled_circuit.assign_parameters(parameter_bindings)
        job = backend.run(
            bound_circuit, shots=backend_config["backend_options"].get("shots", 1)
        )
        result = job.result()
        return result.get_counts()
    else:
        transpiled_circuit = qiskit.transpile(working_circuit, backend)
        job = backend.run(
            transpiled_circuit, shots=backend_config["backend_options"].get("shots", 1)
        )
        result = job.result()
        return result.get_counts()


# placeholder method for use in the testing suite
def get_final_state_vector(
    circuit: qiskit.QuantumCircuit,
    backend: AerSimulator,
    backend_config: MutableMapping[str, Any],
) -> Any:
    working_circuit = circuit.copy()

    simulator = AerSimulator(method="statevector")

    # Add save_statevector instruction
    working_circuit.save_statevector()

    # Bind parameters if present
    if working_circuit.parameters:
        parameter_values = backend_config.get("parameter_values", {})
        parameter_bindings = {
            param: parameter_values[str(param)] for param in working_circuit.parameters
        }
        working_circuit = working_circuit.assign_parameters(parameter_bindings)

    # Simulate the circuit. The optimization level is capped at 1 on purpose:
    # from level 2 (Qiskit's default) the transpiler removes SWAP gates and
    # records them as a permutation of the output qubits, which the saved
    # state vector does not account for.
    transpiled_circuit = qiskit.transpile(
        working_circuit, simulator, optimization_level=1
    )
    job = simulator.run(transpiled_circuit)
    result = job.result()

    return result.get_statevector()


def draw_circuit(circuit: qiskit.QuantumCircuit) -> Any:
    # Use Qiskit's built-in drawing function
    return circuit.draw()


def _resolve_angle(
    circuit: qiskit.QuantumCircuit,
    angle: float | str | qiskit.circuit.Parameter,
) -> float | qiskit.circuit.Parameter:
    """Return the angle to use for a rotation gate.

    A string angle names a symbolic parameter. Qiskit treats two distinct
    ``Parameter`` objects with the same name as a conflict, so reuse the
    circuit's existing ``Parameter`` for that name when there is one, and
    only create a new one the first time the name appears.
    """
    if not isinstance(angle, str):
        return angle
    for existing in circuit.parameters:
        if existing.name == angle:
            return existing
    return qiskit.circuit.Parameter(angle)


def apply_rx_gate(
    circuit: qiskit.QuantumCircuit,
    qubit_index: int,
    angle: float | str | qiskit.circuit.Parameter,
) -> None:
    circuit.rx(_resolve_angle(circuit, angle), qubit_index)


def apply_ry_gate(
    circuit: qiskit.QuantumCircuit,
    qubit_index: int,
    angle: float | str | qiskit.circuit.Parameter,
) -> None:
    circuit.ry(_resolve_angle(circuit, angle), qubit_index)


def apply_rz_gate(
    circuit: qiskit.QuantumCircuit,
    qubit_index: int,
    angle: float | str | qiskit.circuit.Parameter,
) -> None:
    circuit.rz(_resolve_angle(circuit, angle), qubit_index)


def apply_u_gate(
    circuit: qiskit.QuantumCircuit,
    qubit_index: int,
    theta: float,
    phi: float,
    lambd: float,
) -> None:
    # Apply the U gate directly with specified parameters
    circuit.u(theta, phi, lambd, qubit_index)


def calculate_prob_zero(
    results: dict[str, int] | list[dict[str, int]],
    ancilla_qubit: int,
    num_qubits: int,
) -> float:
    """
    Calculate the probability of measuring the ancilla qubit in |0> state.

    Qiskit uses little-endian qubit ordering with string format results,
    where the rightmost bit corresponds to qubit 0.

    Args:
        results: Measurement results from execute_circuit() (dict with string keys)
        ancilla_qubit: Index of the ancilla qubit
        num_qubits: Total number of qubits in the circuit

    Returns:
        float: Probability of measuring ancilla in |0> state
    """
    # Handle different result formats from different backends
    if isinstance(results, list):
        results = results[0]

    total_shots = sum(results.values())
    count_zero = 0

    for state, count in results.items():
        # Qiskit: little-endian, rightmost bit is qubit 0
        if len(state) > ancilla_qubit and state[-(ancilla_qubit + 1)] == "0":
            count_zero += count

    return count_zero / total_shots if total_shots > 0 else 0.0
