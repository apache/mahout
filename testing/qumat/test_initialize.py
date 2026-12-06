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

"""Tests for ``Circuit.initialize()``, the seam that feeds a QDP-encoded state
vector into a circuit."""

import numpy as np
import pytest

from qumat import Circuit
from testing.utils.qumat_helpers import get_backend_config

STATE_BACKENDS = ["qiskit", "cirq"]


def _shots(backend_name: str) -> int:
    config = get_backend_config(backend_name)
    assert config is not None
    return config["backend_options"]["shots"]


def _random_state(num_qubits: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2**num_qubits) + 1j * rng.normal(size=2**num_qubits)
    return vec / np.linalg.norm(vec)


def _assert_same_state(actual, expected) -> None:
    actual = np.asarray(actual, dtype=np.complex128)
    # Compare up to a global phase.
    overlap = abs(np.vdot(expected, actual))
    assert overlap == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
def test_initialize_round_trips_through_state_vector(backend_name):
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=3)
    state = _random_state(3)

    qc.initialize(state)

    _assert_same_state(qc.get_final_state_vector(), state)


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
def test_initialize_accepts_qdp_shaped_batch_of_one(backend_name):
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=2)
    state = _random_state(2)

    qc.initialize(state.reshape(1, -1))

    _assert_same_state(qc.get_final_state_vector(), state)


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
def test_initialize_accepts_dlpack_producer(backend_name):
    torch = pytest.importorskip("torch")
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=2)
    state = _random_state(2)

    qc.initialize(torch.from_numpy(state))

    _assert_same_state(qc.get_final_state_vector(), state)


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
def test_initialize_then_gates_then_execute(backend_name):
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=2)
    # Basis state |11> in either ordering convention.
    qc.initialize([0.0, 0.0, 0.0, 1.0])
    qc.apply_not_gate(0)
    qc.apply_not_gate(1)

    results = qc.execute_circuit()

    shots = _shots(backend_name)
    assert results == {"00": shots}


def test_initialize_rejects_wrong_length():
    qc = Circuit(get_backend_config("qiskit"))
    qc.create_empty_circuit(num_qubits=2)
    with pytest.raises(ValueError, match="does not match 2 qubits"):
        qc.initialize([1.0, 0.0])


def test_initialize_rejects_unnormalized_vector():
    qc = Circuit(get_backend_config("qiskit"))
    qc.create_empty_circuit(num_qubits=1)
    with pytest.raises(ValueError, match="normalized"):
        qc.initialize([1.0, 1.0])


def test_initialize_rejects_batched_states():
    qc = Circuit(get_backend_config("qiskit"))
    qc.create_empty_circuit(num_qubits=1)
    with pytest.raises(ValueError, match="batched"):
        qc.initialize(np.eye(2, dtype=np.complex128))


def test_initialize_requires_explicit_qubit_count():
    qc = Circuit(get_backend_config("qiskit"))
    qc.create_empty_circuit()
    with pytest.raises(RuntimeError, match="explicit qubit count"):
        qc.initialize([1.0, 0.0])


def test_initialize_requires_circuit():
    qc = Circuit(get_backend_config("qiskit"))
    with pytest.raises(RuntimeError, match="circuit not initialized"):
        qc.initialize([1.0, 0.0])


def test_initialize_not_supported_on_braket():
    qc = Circuit(get_backend_config("amazon_braket"))
    qc.create_empty_circuit(num_qubits=1)
    with pytest.raises(NotImplementedError, match="Amazon Braket"):
        qc.initialize([1.0, 0.0])


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
def test_initialize_uses_one_bit_order_on_every_backend(backend_name):
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=2)
    # Index 1 is |q1=0, q0=1>: only qubit 0 is set.
    qc.initialize([0.0, 1.0, 0.0, 0.0])

    shots = _shots(backend_name)
    assert qc.execute_circuit() == {"01": shots}
    assert abs(np.asarray(qc.get_final_state_vector())[1]) == pytest.approx(1.0)


@pytest.mark.parametrize("backend_name", STATE_BACKENDS)
@pytest.mark.parametrize("bound", [False, True])
def test_initialize_discards_parameters_of_removed_gates(backend_name, bound):
    qc = Circuit(get_backend_config(backend_name))
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_rx_gate(0, "theta")
    if bound:
        qc.bind_parameters({"theta": 0.5})

    qc.initialize([1.0, 0.0])

    np.testing.assert_allclose(qc.get_final_state_vector(), [1.0, 0.0], atol=1e-6)
    assert qc.execute_circuit() == {"0": _shots(backend_name)}
    assert qc.backend_config["parameter_values"] == {}

    qc.apply_rx_gate(0, "theta")
    with pytest.raises(ValueError, match=r"unbound parameters: \['theta'\]"):
        qc.get_final_state_vector()
