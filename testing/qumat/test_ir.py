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

"""Tests for Mahout's own circuit representation (``qumat.ir``) and for the
way ``Circuit`` records gates into it and translates it to a backend."""

import numpy as np
import pytest

from qumat import Circuit
from qumat.ir import GATE_QUBITS, CircuitIR, Operation
from testing.utils import TESTING_BACKENDS
from testing.utils.qumat_helpers import get_backend_config


class TestCircuitIR:
    def test_append_splits_qubits_from_parameters(self):
        ir = CircuitIR(num_qubits=3)
        ir.append("hadamard", 0)
        ir.append("toffoli", 0, 1, 2)
        ir.append("u", 1, 0.1, 0.2, 0.3)

        assert ir.operations == [
            Operation("hadamard", (0,)),
            Operation("toffoli", (0, 1, 2)),
            Operation("u", (1,), (0.1, 0.2, 0.3)),
        ]
        assert len(ir) == 3

    def test_unknown_gate_rejected(self):
        with pytest.raises(ValueError, match="Unknown gate 'frobnicate'"):
            CircuitIR(num_qubits=1).append("frobnicate", 0)

    def test_too_few_arguments_rejected(self):
        with pytest.raises(ValueError, match="acts on 2 qubit"):
            CircuitIR(num_qubits=2).append("cnot", 0)

    def test_non_integer_qubit_rejected(self):
        with pytest.raises(TypeError):
            CircuitIR(num_qubits=1).append("hadamard", 0.0)

    def test_width_is_declared_or_inferred(self):
        assert CircuitIR(num_qubits=4).width == 4
        assert CircuitIR().width is None
        inferred = CircuitIR()
        inferred.append("cnot", 0, 2)
        assert inferred.width == 3

    def test_parameter_names_in_first_use_order(self):
        ir = CircuitIR(num_qubits=2)
        ir.append("rx", 0, "theta")
        ir.append("ry", 1, 0.5)
        ir.append("rz", 1, "phi")
        ir.append("rx", 1, "theta")

        assert ir.parameter_names == ["theta", "phi"]

    def test_every_circuit_gate_method_has_an_ir_gate(self):
        methods = {
            name[len("apply_") : -len("_gate")]
            for name in dir(Circuit)
            if name.startswith("apply_") and name.endswith("_gate")
        }
        assert methods == set(GATE_QUBITS)


@pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
class TestCircuitRecordsIR:
    def test_circuit_attribute_is_backend_independent(self, backend_name):
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(num_qubits=2)
        qc.apply_hadamard_gate(0)
        qc.apply_cnot_gate(0, 1)
        qc.apply_rx_gate(1, "theta")

        assert isinstance(qc.circuit, CircuitIR)
        assert qc.circuit.operations == [
            Operation("hadamard", (0,)),
            Operation("cnot", (0, 1)),
            Operation("rx", (1,), ("theta",)),
        ]

    def test_to_native_builds_a_fresh_object_each_time(self, backend_name):
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(num_qubits=1)
        qc.apply_hadamard_gate(0)

        first, second = qc.to_native(), qc.to_native()

        assert first is not second
        assert not isinstance(first, CircuitIR)

    def test_state_vector_does_not_disturb_later_execution(self, backend_name):
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(num_qubits=1)
        qc.apply_not_gate(0)

        state = np.asarray(qc.get_final_state_vector())
        results = qc.execute_circuit()

        assert abs(state[1]) == pytest.approx(1.0)
        if isinstance(results, list):
            results = results[0]
        config = get_backend_config(backend_name)
        assert config is not None
        assert sum(results.values()) == config["backend_options"]["shots"]

    def test_new_circuit_starts_without_parameters(self, backend_name):
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(num_qubits=1)
        qc.apply_rx_gate(0, "theta")

        qc.create_empty_circuit(num_qubits=1)
        qc.apply_not_gate(0)

        assert qc.parameters == {}
        assert qc.execute_circuit() is not None


NUMPY_INTEGER_TYPES = [np.int8, np.int32, np.int64, np.uint8, np.uint64]


@pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
class TestQubitIndexTypes:
    def _circuit(self, backend_name):
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(num_qubits=3)
        return qc

    def _apply_every_gate(self, qc, q0, q1, q2):
        for name, arity in GATE_QUBITS.items():
            params = {"rx": (0.1,), "ry": (0.2,), "rz": (0.3,), "u": (0.4, 0.5, 0.6)}
            qubits = (q2, q0, q1)[:arity]
            getattr(qc, f"apply_{name}_gate")(*qubits, *params.get(name, ()))

    @pytest.mark.parametrize("integer_type", NUMPY_INTEGER_TYPES)
    def test_every_gate_accepts_numpy_integers(self, backend_name, integer_type):
        expected = self._circuit(backend_name)
        self._apply_every_gate(expected, 0, 1, 2)
        qc = self._circuit(backend_name)
        self._apply_every_gate(qc, *np.arange(3, dtype=integer_type))

        assert qc.circuit.operations == expected.circuit.operations
        for operation in qc.circuit:
            assert all(type(qubit) is int for qubit in operation.qubits)
        np.testing.assert_allclose(
            qc.get_final_state_vector(), expected.get_final_state_vector()
        )

    @pytest.mark.parametrize("integer_type", NUMPY_INTEGER_TYPES)
    @pytest.mark.parametrize("ancilla", [0, 2])
    def test_measure_overlap_accepts_numpy_integers(
        self, backend_name, integer_type, ancilla
    ):
        qc = self._circuit(backend_name)
        first, second = (qubit for qubit in range(3) if qubit != ancilla)

        overlap = qc.measure_overlap(
            integer_type(first), integer_type(second), integer_type(ancilla)
        )

        # Both qubits are in |0>, so the overlap is exactly 1.
        assert overlap == pytest.approx(1.0)

    @pytest.mark.parametrize("integer_type", NUMPY_INTEGER_TYPES)
    def test_calculate_prob_zero_accepts_numpy_integers(
        self, backend_name, integer_type
    ):
        qc = self._circuit(backend_name)
        counts = {"010": 3, "001": 1}

        assert qc.calculate_prob_zero(counts, integer_type(0)) == 0.75
        assert qc.calculate_prob_zero(counts, integer_type(1)) == 0.25

    @pytest.mark.parametrize("index", [0.0, "0", None, np.float64(0), np.bool_(True)])
    def test_non_integers_are_rejected(self, backend_name, index):
        message = f"qubit_index must be an integer, got {type(index).__name__}"
        with pytest.raises(TypeError, match=message):
            self._circuit(backend_name).apply_hadamard_gate(index)

    def test_out_of_range_numpy_integers_are_rejected(self, backend_name):
        qc = self._circuit(backend_name)
        with pytest.raises(ValueError, match="cannot be negative, got -1"):
            qc.apply_hadamard_gate(np.int64(-1))
        with pytest.raises(ValueError, match="qubit_index 3 out of range"):
            qc.apply_hadamard_gate(np.uint8(3))

    def test_python_bool_is_still_an_integer(self, backend_name):
        qc = self._circuit(backend_name)
        qc.apply_not_gate(True)
        assert qc.circuit.operations == [Operation("not", (1,))]
