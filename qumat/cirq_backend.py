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

import copy
import math
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

import cirq
import sympy

SUPPORTED_SIMULATOR_TYPES = ("default",)

# Backend contract (see qumat.backend_api).
BIT_ORDER = "big"  # Cirq: qubit 0 is the most-significant bit
SUPPORTS_STATE_INITIALIZATION = True
ACCEPTS_DEVICE_STATE = False
SUPPORTS_BATCH = False


def counts_as_bitstrings(
    raw_counts: Sequence[Mapping[int, int]], num_qubits: int
) -> dict[str, int]:
    # execute_circuit() returns a list holding one integer-keyed histogram.
    return {
        format(int(value), f"0{num_qubits}b"): int(shots)
        for value, shots in raw_counts[0].items()
    }


def initialize_backend(backend_config: Mapping[str, Any]) -> cirq.Simulator:
    simulator_type = backend_config.get("backend_options", {}).get(
        "simulator_type", "default"
    )
    if simulator_type not in SUPPORTED_SIMULATOR_TYPES:
        raise ValueError(
            f"Unsupported simulator_type {simulator_type!r} for the Cirq backend. "
            "Supported values: 'default' (cirq.Simulator), or omit simulator_type."
        )

    return cirq.Simulator()


def create_empty_circuit(num_qubits: int | None = None) -> cirq.Circuit:
    circuit = cirq.Circuit()
    if num_qubits is not None:
        qubits = [cirq.LineQubit(i) for i in range(num_qubits)]
        for qubit in qubits:
            circuit.append(cirq.I(qubit))
    return circuit


def initialize_state(circuit: cirq.Circuit, amplitudes: Any) -> None:
    # StatePreparationChannel prepares ``amplitudes`` on the sorted LineQubits,
    # so qubit 0 is the most-significant bit of the basis index, matching the
    # ordering of get_final_state_vector().
    num_qubits = int(round(math.log2(len(amplitudes))))
    qubits = [cirq.LineQubit(i) for i in range(num_qubits)]
    circuit.append(cirq.StatePreparationChannel(amplitudes).on(*qubits))


def apply_not_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.X(qubit))


def apply_hadamard_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.H(qubit))


def apply_cnot_gate(
    circuit: cirq.Circuit,
    control_qubit_index: int,
    target_qubit_index: int,
) -> None:
    control_qubit = cirq.LineQubit(control_qubit_index)
    target_qubit = cirq.LineQubit(target_qubit_index)
    circuit.append(cirq.CNOT(control_qubit, target_qubit))


def apply_cz_gate(circuit: cirq.Circuit, qubit_index1: int, qubit_index2: int) -> None:
    qubit1 = cirq.LineQubit(qubit_index1)
    qubit2 = cirq.LineQubit(qubit_index2)
    circuit.append(cirq.CZ(qubit1, qubit2))


def apply_toffoli_gate(
    circuit: cirq.Circuit,
    control_qubit_index1: int,
    control_qubit_index2: int,
    target_qubit_index: int,
) -> None:
    control_qubit1 = cirq.LineQubit(control_qubit_index1)
    control_qubit2 = cirq.LineQubit(control_qubit_index2)
    target_qubit = cirq.LineQubit(target_qubit_index)
    circuit.append(cirq.CCX(control_qubit1, control_qubit2, target_qubit))


def apply_swap_gate(
    circuit: cirq.Circuit, qubit_index1: int, qubit_index2: int
) -> None:
    qubit1 = cirq.LineQubit(qubit_index1)
    qubit2 = cirq.LineQubit(qubit_index2)
    circuit.append(cirq.SWAP(qubit1, qubit2))


def apply_cswap_gate(
    circuit: cirq.Circuit,
    control_qubit_index: int,
    target_qubit_index1: int,
    target_qubit_index2: int,
) -> None:
    control_qubit = cirq.LineQubit(control_qubit_index)
    target_qubit1 = cirq.LineQubit(target_qubit_index1)
    target_qubit2 = cirq.LineQubit(target_qubit_index2)
    circuit.append(cirq.CSWAP(control_qubit, target_qubit1, target_qubit2))


def apply_pauli_x_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.X(qubit))


def apply_pauli_y_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.Y(qubit))


def apply_pauli_z_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.Z(qubit))


def apply_t_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.T(qubit))


def apply_phase_gate(
    circuit: cirq.Circuit,
    qubit_index: int,
    angle: float | int | str | sympy.Expr,
) -> None:
    if isinstance(angle, str):
        exponent = sympy.Symbol(angle) / sympy.pi
    elif isinstance(angle, sympy.Expr):
        exponent = angle / sympy.pi
    else:
        exponent = angle / math.pi
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.ZPowGate(exponent=exponent).on(qubit))


def apply_s_gate(circuit: cirq.Circuit, qubit_index: int) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.S(qubit))


def execute_circuit(
    circuit: cirq.Circuit,
    backend: cirq.Simulator,
    backend_config: MutableMapping[str, Any],
) -> list[dict[int, int]]:
    # handle 0-qubit circuits before adding measurements
    if not circuit.all_qubits():
        shots = backend_config["backend_options"].get("shots", 1)
        return [{0: shots}]

    # Create a working copy to avoid mutating the original circuit
    working_circuit = copy.deepcopy(circuit)

    # Ensure measurement is added to capture the results
    if not working_circuit.has_measurements():
        working_circuit.append(
            cirq.measure(*sorted(working_circuit.all_qubits()), key="result")
        )
    simulator = cirq.Simulator()
    parameter_values = backend_config.get("parameter_values", None)
    if parameter_values:
        # Convert parameter_values to applicable resolvers
        res = [cirq.ParamResolver(parameter_values)]
        results = simulator.run_sweep(
            working_circuit,
            repetitions=backend_config["backend_options"].get("shots", 1),
            params=res,
        )
        return [result.histogram(key="result") for result in results]
    else:
        result = simulator.run(
            working_circuit,
            repetitions=backend_config["backend_options"].get("shots", 1),
        )
        return [result.histogram(key="result")]


def draw_circuit(circuit: cirq.Circuit) -> str:
    # Use Cirq's string representation for circuit visualization
    return str(circuit)


def apply_rx_gate(
    circuit: cirq.Circuit,
    qubit_index: int,
    angle: float | int | str | sympy.Expr,
) -> None:
    param = sympy.Symbol(angle) if isinstance(angle, str) else angle
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.rx(param).on(qubit))


def apply_ry_gate(
    circuit: cirq.Circuit,
    qubit_index: int,
    angle: float | int | str | sympy.Expr,
) -> None:
    param = sympy.Symbol(angle) if isinstance(angle, str) else angle
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.ry(param).on(qubit))


def apply_rz_gate(
    circuit: cirq.Circuit,
    qubit_index: int,
    angle: float | int | str | sympy.Expr,
) -> None:
    param = sympy.Symbol(angle) if isinstance(angle, str) else angle
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.rz(param).on(qubit))


def apply_u_gate(
    circuit: cirq.Circuit,
    qubit_index: int,
    theta: float,
    phi: float,
    lambd: float,
) -> None:
    qubit = cirq.LineQubit(qubit_index)
    circuit.append(cirq.rz(lambd).on(qubit))
    circuit.append(cirq.ry(theta).on(qubit))
    circuit.append(cirq.rz(phi).on(qubit))


def get_final_state_vector(
    circuit: cirq.Circuit,
    backend: cirq.Simulator,
    backend_config: MutableMapping[str, Any],
) -> Any:
    simulator = cirq.Simulator()
    parameter_values = backend_config.get("parameter_values", None)
    if parameter_values:
        resolver = cirq.ParamResolver(parameter_values)
        result = simulator.simulate(circuit, param_resolver=resolver)
    else:
        result = simulator.simulate(circuit)
    return result.final_state_vector


def calculate_prob_zero(
    results: dict[int, int] | list[dict[int, int]],
    ancilla_qubit: int,
    num_qubits: int,
) -> float:
    """
    Calculate the probability of measuring the ancilla qubit in |0> state.

    Cirq uses big-endian qubit ordering with integer format results,
    where qubit i corresponds to bit (num_qubits - 1 - i).

    Args:
        results: Measurement results from execute_circuit() (list of dicts with integer keys)
        ancilla_qubit: Index of the ancilla qubit
        num_qubits: Total number of qubits in the circuit

    Returns:
        float: Probability of measuring ancilla in |0> state
    """
    if isinstance(results, list):
        results = results[0]

    total_shots = sum(results.values())
    count_zero = 0

    for state, count in results.items():
        bit_position = num_qubits - 1 - ancilla_qubit
        if ((state >> bit_position) & 1) == 0:
            count_zero += count

    return count_zero / total_shots if total_shots > 0 else 0.0
