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

import runpy
from pathlib import Path

import numpy as np
import pytest

from qumat import Circuit

from ..utils import TESTING_BACKENDS, get_backend_config

EXAMPLE = Path(__file__).parents[2] / "examples" / "qumat" / "quantum_teleportation.py"


def test_example_receives_the_state_in_every_shot(capsys):
    """Running the script reports that the state arrived in every shot."""
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert "State received in 1000 of 1000 shots" in capsys.readouterr().out


@pytest.mark.parametrize("backend_name", TESTING_BACKENDS)
def test_teleport_moves_any_state_to_qubit_2(backend_name):
    """Qubit 2 ends in the sent state, whatever qubits 0 and 1 would measure."""
    teleport = runpy.run_path(str(EXAMPLE))["teleport"]
    rng = np.random.default_rng(0)
    angles = [(0, 0), (np.pi, 0), (np.pi / 2, 0), (np.pi / 2, np.pi)]
    angles += [(rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)) for _ in range(5)]

    for theta, phi in angles:
        qc = Circuit(get_backend_config(backend_name))
        qc.create_empty_circuit(3)
        qc.apply_ry_gate(0, float(theta))
        qc.apply_rz_gate(0, float(phi))
        teleport(qc)

        sent = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
        # Qubit 2 is the most significant bit, so each column is its
        # (unnormalized) state for one outcome of qubits 0 and 1.
        received = np.asarray(qc.get_final_state_vector()).reshape(2, 4)
        probabilities = np.abs(sent.conj() @ received) ** 2
        np.testing.assert_allclose(probabilities, [0.25] * 4, atol=1e-6)
