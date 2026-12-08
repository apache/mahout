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
from functools import reduce

import numpy as np

from qumat.circuit import Circuit


def get_backend_config(backend_name: str) -> dict | None:
    """Helper function to get backend configuration by name."""
    configs = {
        "qiskit": {
            "backend_name": "qiskit",
            "backend_options": {
                "simulator_type": "aer_simulator",
                "shots": 10000,
            },
        },
        "cirq": {
            "backend_name": "cirq",
            "backend_options": {
                "simulator_type": "default",
                "shots": 10000,
            },
        },
        "amazon_braket": {
            "backend_name": "amazon_braket",
            "backend_options": {
                "simulator_type": "local",
                "shots": 10000,
            },
        },
    }

    return configs.get(backend_name)


class BinaryString(str):
    def __new__(cls, value):  # noqa: ANN204
        if not all(char in ["0", "1"] for char in value):
            raise ValueError("String contains characters other than '0' and '1'")
        return str.__new__(cls, value)


def create_np_computational_basis_state(
    ket_str: BinaryString, np_dtype: str = "complex128"
) -> np.ndarray:
    single_qubit_state_dict = {
        "0": np.array([1, 0], dtype=np_dtype),
        "1": np.array([0, 1], dtype=np_dtype),
    }

    single_qubit_vectors = [single_qubit_state_dict[c] for c in ket_str]
    computational_basis_vector = reduce(
        lambda a, b: np.kron(a, b), single_qubit_vectors
    )

    return computational_basis_vector


def get_qumat_example_final_state_vector(
    backend_config: dict, initial_state_ket_str: str = "000"
):
    n_qubits = len(initial_state_ket_str)
    assert n_qubits == 3, print(
        "The current qumat testing example is strictly 3 qubits"
    )

    qumat_instance = Circuit(backend_config)

    qumat_instance.create_empty_circuit(num_qubits=3)

    # Initialize state using X gates (backend-agnostic)
    for i, bit in enumerate(initial_state_ket_str):
        if bit == "1":
            qumat_instance.apply_pauli_x_gate(qubit_index=i)

    qumat_instance.apply_hadamard_gate(qubit_index=1)
    qumat_instance.apply_cnot_gate(control_qubit_index=1, target_qubit_index=2)
    qumat_instance.apply_hadamard_gate(qubit_index=0)
    qumat_instance.apply_pauli_z_gate(qubit_index=0)
    qumat_instance.apply_cnot_gate(control_qubit_index=0, target_qubit_index=1)
    qumat_instance.apply_hadamard_gate(qubit_index=0)

    state_vector = qumat_instance.get_final_state_vector()

    return state_vector


def get_state_probability(results, target_state, num_qubits=1, backend_name=None):
    """
    Calculate the probability of measuring a target state.

    ``Circuit.execute_circuit()`` returns the same format on every backend:
    bitstring keys with qubit 0 as the rightmost character.

    Args:
        results: Counts from execute_circuit()
        target_state: Target state in reading order, where character ``i`` is
            qubit ``i`` (e.g. "100" means qubit 0 is 1), or the integer with
            that binary representation
        num_qubits: Number of qubits in the circuit
        backend_name: Unused; kept so existing call sites stay valid

    Returns:
        Probability of measuring the target state
    """
    if isinstance(results, list):
        results = results[0]

    total_shots = sum(results.values())
    if total_shots == 0:
        return 0.0

    if isinstance(target_state, str):
        target_str = target_state
    else:
        target_str = format(target_state, f"0{num_qubits}b")

    # Reading order puts qubit 0 first; result keys put qubit 0 last.
    return results.get(target_str[::-1], 0) / total_shots
