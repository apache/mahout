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

from typing import Any

import numpy as np
import pytest

from qumat import Circuit

pytest.importorskip("qiskit_aer")
pytest.importorskip("cirq")
pytest.importorskip("braket")

SEEDED_BACKENDS = ("qiskit", "cirq")


def _circuit(backend, **options: Any):
    # 4 qubits x 1000 shots: two unseeded runs essentially never give equal counts
    qc = Circuit(backend=backend, shots=1000, **options)
    qc.create_empty_circuit(num_qubits=4)
    for qubit in range(4):
        qc.apply_hadamard_gate(qubit)
    return qc


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
@pytest.mark.parametrize("seed", [0, 42, np.int64(42)])
def test_same_seed_gives_same_counts(backend, seed):
    first = _circuit(backend, seed=seed).execute_circuit()
    second = _circuit(backend, seed=seed).execute_circuit()

    assert sum(first.values()) == 1000
    assert first == second


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
def test_different_seeds_give_different_counts(backend):
    first = _circuit(backend, seed=1).execute_circuit()
    second = _circuit(backend, seed=2).execute_circuit()

    assert first != second


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
@pytest.mark.parametrize("options", [{}, {"seed": None}])
def test_no_seed_stays_random(backend, options):
    first = _circuit(backend, **options).execute_circuit()
    second = _circuit(backend, **options).execute_circuit()

    assert first != second


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
def test_seed_applies_to_parameterized_circuits(backend):
    def run():
        qc = _circuit(backend, seed=7)
        qc.apply_rx_gate(0, "theta")
        qc.apply_ry_gate(1, "phi")
        return qc.execute_circuit({"theta": 0.5, "phi": 1.2})

    assert run() == run()


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
def test_seed_applies_to_measure_overlap(backend):
    def overlap(seed):
        qc = Circuit(backend=backend, shots=1000, seed=seed)
        qc.create_empty_circuit(num_qubits=3)
        qc.apply_ry_gate(1, 1.0)
        return qc.measure_overlap(1, 2)

    assert overlap(3) == overlap(3)
    assert len({overlap(seed) for seed in range(5)}) > 1


def test_repeated_execution_on_qiskit_repeats_the_counts():
    qc = _circuit("qiskit", seed=42)

    assert qc.execute_circuit() == qc.execute_circuit()


def test_repeated_execution_on_cirq_continues_the_sequence():
    first, second = _circuit("cirq", seed=42), _circuit("cirq", seed=42)

    first_runs = [first.execute_circuit() for _ in range(2)]
    second_runs = [second.execute_circuit() for _ in range(2)]

    assert first_runs == second_runs
    assert first_runs[0] != first_runs[1]


@pytest.mark.parametrize("backend", SEEDED_BACKENDS)
@pytest.mark.parametrize("seed", [1.5, "42"])
def test_non_integer_seed_is_rejected(backend, seed):
    with pytest.raises(TypeError, match="integer"):
        Circuit(backend=backend, seed=seed)


@pytest.mark.parametrize("simulator_type", ["local", "default"])
@pytest.mark.parametrize("seed", [0, 42])
def test_seed_is_rejected_on_amazon_braket(simulator_type, seed):
    with pytest.raises(ValueError, match="seed is not supported"):
        Circuit(backend="amazon_braket", simulator_type=simulator_type, seed=seed)


def test_seed_none_is_accepted_on_amazon_braket():
    qc = _circuit("amazon_braket", simulator_type="local", seed=None)

    assert sum(qc.execute_circuit().values()) == 1000
