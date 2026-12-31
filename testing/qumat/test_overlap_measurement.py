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

import numpy as np
import pytest

from qumat import Circuit

from ..utils import TESTING_BACKENDS, get_backend_config


@pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
class TestOverlapMeasurement:
    """Test overlap measurement functionality across different backends."""

    def test_identical_zero_states(self, backend_name):
        """Test overlap measurement with two identical |0> states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap > 0.95

    def test_identical_one_states(self, backend_name):
        """Test overlap measurement with two identical |1> states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_pauli_x_gate(1)
        qumat.apply_pauli_x_gate(2)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap > 0.95

    def test_orthogonal_states(self, backend_name):
        """Test overlap measurement with orthogonal states |0> and |1>."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_pauli_x_gate(2)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap < 0.05

    def test_identical_plus_states(self, backend_name):
        """Test overlap measurement with two identical |+> states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_hadamard_gate(1)
        qumat.apply_hadamard_gate(2)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap > 0.95

    def test_plus_minus_states(self, backend_name):
        """Test overlap measurement with |+> and |-> states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_hadamard_gate(1)
        qumat.apply_pauli_x_gate(2)
        qumat.apply_hadamard_gate(2)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap < 0.05

    def test_partial_overlap_states(self, backend_name):
        """Test overlap measurement with states having partial overlap."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_hadamard_gate(1)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert 0.4 < overlap < 0.6

    def test_rotated_states(self, backend_name):
        """Test overlap measurement with rotated states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_ry_gate(1, np.pi / 4)
        qumat.apply_ry_gate(2, np.pi / 4)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        assert overlap > 0.95

    def test_different_rotated_states(self, backend_name):
        """Test overlap measurement with differently rotated states."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        qumat.apply_ry_gate(1, np.pi / 4)
        qumat.apply_ry_gate(2, np.pi / 2)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)
        expected_overlap = np.cos(np.pi / 8) ** 2
        assert abs(overlap - expected_overlap) < 0.05

    def test_entangled_states_same(self, backend_name):
        """Test overlap measurement with identical entangled states (Bell states)."""
        backend_config = get_backend_config(backend_name)
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=5)
        qumat.apply_hadamard_gate(1)
        qumat.apply_cnot_gate(1, 2)
        qumat.apply_hadamard_gate(3)
        qumat.apply_cnot_gate(3, 4)
        overlap = qumat.measure_overlap(qubit1=1, qubit2=3, ancilla_qubit=0)
        assert 0.0 <= overlap <= 1.0

    def test_measure_overlap_with_different_ancilla(self, backend_name):
        """Test overlap measurement with different ancilla qubit positions."""
        backend_config = get_backend_config(backend_name)

        qumat1 = Circuit(backend_config)
        qumat1.create_empty_circuit(num_qubits=4)
        qumat1.apply_hadamard_gate(1)
        qumat1.apply_hadamard_gate(2)
        overlap1 = qumat1.measure_overlap(qubit1=1, qubit2=2, ancilla_qubit=0)

        qumat2 = Circuit(backend_config)
        qumat2.create_empty_circuit(num_qubits=4)
        qumat2.apply_hadamard_gate(0)
        qumat2.apply_hadamard_gate(1)
        overlap2 = qumat2.measure_overlap(qubit1=0, qubit2=1, ancilla_qubit=3)

        assert overlap1 > 0.95
        assert overlap2 > 0.95
        assert abs(overlap1 - overlap2) < 0.05


class TestOverlapMeasurementConsistency:
    """Test class for consistency checks across all backends."""

    def test_all_backends_consistency(self):
        """Test that all backends produce consistent results."""
        results = {}
        for backend_name in TESTING_BACKENDS:
            backend_config = get_backend_config(backend_name)
            qumat = Circuit(backend_config)
            qumat.create_empty_circuit(num_qubits=3)
            results[backend_name] = qumat.measure_overlap(
                qubit1=1, qubit2=2, ancilla_qubit=0
            )

        overlaps = list(results.values())
        for i in range(len(overlaps)):
            for j in range(i + 1, len(overlaps)):
                assert abs(overlaps[i] - overlaps[j]) < 0.05


class TestOverlapEstimate:
    """Test how the overlap is estimated from the measured counts."""

    @pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
    @pytest.mark.parametrize(
        ("state", "expected"), [("identical", 1.0), ("orthogonal", 0.0), ("half", 0.5)]
    )
    def test_overlap_without_shots_option(self, backend_name, state, expected):
        """Test that a backend config without shots still gives a real estimate."""
        backend_config = get_backend_config(backend_name)
        assert backend_config is not None
        del backend_config["backend_options"]["shots"]
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        if state == "orthogonal":
            qumat.apply_pauli_x_gate(2)
        elif state == "half":
            qumat.apply_hadamard_gate(2)

        # The standard error is at most 0.032, so 0.2 is more than 6 sigma.
        assert qumat.measure_overlap(1, 2) == pytest.approx(expected, abs=0.2)

    @pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
    @pytest.mark.parametrize(("shots", "expected"), [(None, 1000), (50, 50)])
    def test_number_of_shots(self, backend_name, shots, expected, monkeypatch):
        """Test that only a missing shots option is replaced, and only here."""
        backend_config = get_backend_config(backend_name)
        assert backend_config is not None
        del backend_config["backend_options"]["shots"]
        if shots is not None:
            backend_config["backend_options"]["shots"] = shots
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        used = []
        calculate_prob_zero = qumat.calculate_prob_zero

        def record_shots(results, ancilla_qubit):
            used.append(sum(results.values()))
            return calculate_prob_zero(results, ancilla_qubit)

        monkeypatch.setattr(qumat, "calculate_prob_zero", record_shots)
        qumat.measure_overlap(1, 2)

        assert used == [expected]
        assert sum(qumat.execute_circuit().values()) == (shots or 1)

    @pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
    def test_shots_none_uses_default(self, backend_name, monkeypatch):
        """Test that shots=None counts as not set and is left in the config."""
        backend_config = get_backend_config(backend_name)
        assert backend_config is not None
        backend_config["backend_options"]["shots"] = None
        qumat = Circuit(backend_config)
        qumat.create_empty_circuit(num_qubits=3)
        used = []
        calculate_prob_zero = qumat.calculate_prob_zero

        def record_shots(results, ancilla_qubit):
            used.append(sum(results.values()))
            return calculate_prob_zero(results, ancilla_qubit)

        monkeypatch.setattr(qumat, "calculate_prob_zero", record_shots)

        assert qumat.measure_overlap(1, 2) == 1.0
        assert used == [1000]
        assert qumat.backend_config["backend_options"]["shots"] is None

    @pytest.mark.parametrize(
        ("counts", "expected"),
        [
            ({"000": 750, "001": 250}, 0.5),
            ({"000": 490, "001": 510}, 0.0),
            ({"001": 1000}, 0.0),
        ],
    )
    def test_prob_zero_below_half_is_zero_overlap(self, counts, expected, monkeypatch):
        """Test that P(ancilla=0) below 1/2 is clamped to 0, not mirrored."""
        qumat = Circuit(get_backend_config(TESTING_BACKENDS[0]))
        qumat.create_empty_circuit(num_qubits=3)
        monkeypatch.setattr(qumat, "execute_circuit", lambda: counts)

        assert qumat.measure_overlap(1, 2) == pytest.approx(expected)
