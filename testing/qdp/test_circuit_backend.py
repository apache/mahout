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

"""GPU tests for the native ``"qdp"`` circuit backend.

The backend follows the Qiskit conventions (qubit 0 is the least significant
bit), so every result is compared directly against the Qiskit backend.
These tests need the ``_qdp`` extension and a CUDA device; they are skipped
otherwise.
"""

import math

import numpy as np
import pytest

from qumat import Circuit

from .qdp_test_utils import requires_qdp

pytestmark = [requires_qdp, pytest.mark.gpu]


def _assert_same_state(actual, expected, tolerance: float = 1e-9) -> None:
    actual = np.asarray(actual, dtype=np.complex128).reshape(-1)
    expected = np.asarray(expected, dtype=np.complex128).reshape(-1)
    # Compare up to a global phase.
    assert abs(np.vdot(expected, actual)) == pytest.approx(1.0, abs=tolerance)


def _build_every_gate(qc: Circuit) -> None:
    qc.create_empty_circuit(num_qubits=3)
    qc.apply_hadamard_gate(0)
    qc.apply_not_gate(1)
    qc.apply_ry_gate(2, 0.7)
    qc.apply_cnot_gate(0, 2)
    qc.apply_pauli_y_gate(1)
    qc.apply_rx_gate(0, 1.1)
    qc.apply_cz_gate(2, 1)
    qc.apply_t_gate(2)
    qc.apply_s_gate(0)  # after rx: qubit 0 is in superposition, so the phase shows
    qc.apply_tdg_gate(0)
    qc.apply_rz_gate(1, -0.4)
    qc.apply_toffoli_gate(0, 1, 2)
    qc.apply_pauli_z_gate(0)
    qc.apply_swap_gate(0, 2)
    qc.apply_u_gate(1, 0.3, 0.9, -1.2)
    qc.apply_cswap_gate(1, 0, 2)
    qc.apply_pauli_x_gate(2)


def _random_state(num_qubits: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = rng.normal(size=2**num_qubits) + 1j * rng.normal(size=2**num_qubits)
    return state / np.linalg.norm(state)


def test_state_vector_matches_qiskit_for_every_gate():
    qdp_circuit = Circuit(backend="qdp")
    qiskit_circuit = Circuit(backend="qiskit")
    _build_every_gate(qdp_circuit)
    _build_every_gate(qiskit_circuit)

    _assert_same_state(
        qdp_circuit.get_final_state_vector(),
        qiskit_circuit.get_final_state_vector(),
    )


def test_s_gate_phase_is_plus_i():
    """S maps |+> to (|0> + i|1>)/sqrt(2); S-dagger would give -i instead.

    Checked on its own so the sign does not depend on where S happens to sit
    in ``_build_every_gate``: on a basis state S is only a global phase and
    the comparison there could not tell it from S-dagger.
    """
    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_hadamard_gate(0)
    qc.apply_s_gate(0)

    expected = np.array([1, 1j]) / math.sqrt(2)
    _assert_same_state(qc.get_final_state_vector(), expected)


def test_tdg_gate_phase_is_minus_pi_over_4():
    """T-dagger maps |+> to (|0> + e^{-i*pi/4}|1>)/sqrt(2), opposite to T."""
    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_hadamard_gate(0)
    qc.apply_tdg_gate(0)

    expected = np.array([1, np.exp(-1j * math.pi / 4)]) / math.sqrt(2)
    _assert_same_state(qc.get_final_state_vector(), expected)


@pytest.mark.parametrize("target", [0, 1, 2, 3])
@pytest.mark.parametrize("control", [0, 1, 2, 3])
def test_controlled_gate_on_every_qubit_pair_matches_qiskit(control, target):
    if control == target:
        pytest.skip("control and target must differ")
    state = _random_state(4, seed=10 * control + target)
    results = []
    for backend in ("qdp", "qiskit"):
        qc = Circuit(backend=backend)
        qc.create_empty_circuit(num_qubits=4)
        qc.initialize(state)
        qc.apply_cnot_gate(control, target)
        qc.apply_ry_gate(target, 0.37)
        results.append(qc.get_final_state_vector())

    _assert_same_state(results[0], results[1])


@pytest.mark.parametrize(("qubit1", "qubit2"), [(0, 1), (0, 3), (2, 1), (3, 2)])
def test_swap_and_cswap_match_qiskit(qubit1, qubit2):
    state = _random_state(4, seed=qubit1 * 4 + qubit2)
    control = next(q for q in range(4) if q not in (qubit1, qubit2))
    results = []
    for backend in ("qdp", "qiskit"):
        qc = Circuit(backend=backend)
        qc.create_empty_circuit(num_qubits=4)
        qc.initialize(state)
        qc.apply_swap_gate(qubit1, qubit2)
        qc.apply_hadamard_gate(control)
        qc.apply_cswap_gate(control, qubit1, qubit2)
        results.append(qc.get_final_state_vector())

    _assert_same_state(results[0], results[1])


def test_bell_state_sampling():
    qc = Circuit(backend="qdp", shots=4000, seed=11)
    qc.create_empty_circuit(num_qubits=2)
    qc.apply_hadamard_gate(0)
    qc.apply_cnot_gate(0, 1)

    counts = qc.execute_circuit()

    assert set(counts) == {"00", "11"}
    assert sum(counts.values()) == 4000
    assert counts["00"] == pytest.approx(2000, abs=200)


def test_sampling_is_reproducible_with_a_seed():
    def run() -> dict:
        qc = Circuit(backend="qdp", shots=500, seed=42)
        qc.create_empty_circuit(num_qubits=3)
        for qubit in range(3):
            qc.apply_hadamard_gate(qubit)
        return qc.execute_circuit()

    assert run() == run()


def test_sampling_without_a_seed_differs_between_executions():
    qc = Circuit(backend="qdp", shots=2000)
    qc.create_empty_circuit(num_qubits=3)
    for qubit in range(3):
        qc.apply_hadamard_gate(qubit)

    runs = [qc.execute_circuit() for _ in range(3)]

    assert all(sum(counts.values()) == 2000 for counts in runs)
    # Eight outcomes over 2000 shots: identical counts would mean a fixed seed.
    assert not (runs[0] == runs[1] == runs[2])


def test_bitstring_is_little_endian():
    qc = Circuit(backend="qdp", shots=10)
    qc.create_empty_circuit(num_qubits=3)
    qc.apply_not_gate(0)

    assert qc.execute_circuit() == {"001": 10}


def test_parameter_binding():
    qc = Circuit(backend="qdp", shots=20)
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_rx_gate(0, "theta")

    assert qc.execute_circuit(parameter_values={"theta": math.pi}) == {"1": 20}


def test_initialize_from_host_array_round_trips():
    state = _random_state(3)
    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=3)

    qc.initialize(state)

    _assert_same_state(qc.get_final_state_vector(), state)


@pytest.mark.parametrize(
    ("precision", "tolerance"), [("float64", 1e-9), ("float32", 1e-5)]
)
def test_initialize_from_encoded_tensor_stays_on_gpu(precision, tolerance):
    import _qdp

    data = [1.0, 2.0, 3.0, 4.0]
    expected = np.asarray(data) / np.linalg.norm(data)
    encoded = _qdp.QdpEngine(0, precision).encode(data, 2, "amplitude")

    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=2)
    qc.initialize(encoded)

    # The backend keeps the native tensor instead of a host copy.
    assert qc.circuit is not None
    assert qc.circuit.initial_state is encoded
    _assert_same_state(qc.get_final_state_vector(), expected, tolerance)
    # Loading does not consume the tensor, so it can be executed again.
    _assert_same_state(qc.get_final_state_vector(), expected, tolerance)


def test_initialize_then_gate_matches_qiskit():
    state = _random_state(2, seed=8)
    results = []
    for backend in ("qdp", "qiskit"):
        qc = Circuit(backend=backend)
        qc.create_empty_circuit(num_qubits=2)
        qc.initialize(state)
        qc.apply_hadamard_gate(1)
        qc.apply_cnot_gate(1, 0)
        results.append(qc.get_final_state_vector())

    _assert_same_state(results[0], results[1])


def test_unnormalized_host_state_rejected():
    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=1)
    with pytest.raises(ValueError, match="normalized"):
        qc.initialize([1.0, 1.0])


def test_measure_overlap_of_identical_states():
    qc = Circuit(backend="qdp", shots=4000, seed=5)
    qc.create_empty_circuit(num_qubits=3)
    qc.apply_hadamard_gate(1)
    qc.apply_hadamard_gate(2)

    assert qc.measure_overlap(1, 2, ancilla_qubit=0) == pytest.approx(1.0, abs=0.05)


def test_final_state_tensor_stays_on_gpu():
    import torch

    from qumat import qdp_backend

    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=2)
    qc.apply_hadamard_gate(0)

    tensor = torch.from_dlpack(
        qdp_backend.get_final_state_tensor(qc.to_native(), qc.backend, {})
    )

    assert tensor.is_cuda
    assert tuple(tensor.shape) == (1, 4)
    _assert_same_state(tensor.cpu().numpy(), [2**-0.5, 2**-0.5, 0.0, 0.0])


def test_load_data_encodes_straight_into_the_simulator():
    data = [1.0, 2.0, 3.0, 4.0]
    expected = np.asarray(data) / np.linalg.norm(data)

    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=2)
    qc.load_data(data, encoding_method="amplitude")

    _assert_same_state(qc.get_final_state_vector(), expected)


def test_load_data_then_gates_matches_initialize_on_qiskit():
    data = [0.5, -1.5, 2.0, 0.25]
    expected_start = np.asarray(data) / np.linalg.norm(data)

    qdp_circuit = Circuit(backend="qdp")
    qdp_circuit.create_empty_circuit(num_qubits=2)
    qdp_circuit.load_data(data)
    qdp_circuit.apply_hadamard_gate(0)
    qdp_circuit.apply_cnot_gate(0, 1)

    qiskit_circuit = Circuit(backend="qiskit")
    qiskit_circuit.create_empty_circuit(num_qubits=2)
    qiskit_circuit.initialize(expected_start)
    qiskit_circuit.apply_hadamard_gate(0)
    qiskit_circuit.apply_cnot_gate(0, 1)

    _assert_same_state(
        qdp_circuit.get_final_state_vector(),
        qiskit_circuit.get_final_state_vector(),
    )


def test_one_engine_serves_every_execution():
    qc = Circuit(backend="qdp", shots=10)
    engine = qc.backend.engine
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_not_gate(0)

    assert qc.execute_circuit() == {"1": 10}
    assert qc.execute_circuit() == {"1": 10}
    assert qc.backend.engine is engine


def test_batch_runs_one_circuit_over_every_sample():
    batch = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])

    qc = Circuit(backend="qdp", shots=50, seed=3)
    qc.create_empty_circuit(num_qubits=2)
    qc.load_data(batch, encoding_method="amplitude")
    qc.apply_not_gate(0)

    states = qc.get_final_state_vector()
    counts = qc.execute_circuit()

    assert states.shape == (3, 4)
    # X on qubit 0 swaps index pairs (0, 1) and (2, 3) in every sample.
    _assert_same_state(states[0], [0.0, 1.0, 0.0, 0.0])
    _assert_same_state(states[1], [0.0, 0.0, 1.0, 0.0])
    _assert_same_state(states[2], [0.5, 0.5, 0.5, 0.5])
    assert len(counts) == 3
    assert counts[0] == {"01": 50}
    assert counts[1] == {"10": 50}
    assert sum(counts[2].values()) == 50


def test_batch_matches_running_each_sample_alone():
    rng = np.random.default_rng(21)
    batch = rng.normal(size=(4, 8))

    def build(qc: Circuit) -> None:
        qc.apply_hadamard_gate(1)
        qc.apply_cnot_gate(1, 2)
        qc.apply_ry_gate(0, 0.6)
        qc.apply_cswap_gate(0, 1, 2)

    batched = Circuit(backend="qdp")
    batched.create_empty_circuit(num_qubits=3)
    batched.load_data(batch)
    build(batched)
    batched_states = batched.get_final_state_vector()

    for row, expected in zip(batch, batched_states):
        single = Circuit(backend="qdp")
        single.create_empty_circuit(num_qubits=3)
        single.load_data(row)
        build(single)
        _assert_same_state(single.get_final_state_vector(), expected)


def test_circuit_runs_on_its_encoders_engine():
    from qumat import Encoder

    encoder = Encoder(device="cuda", precision="float64")
    qc = Circuit(backend="qdp", encoder=encoder, shots=10)

    assert qc.backend.engine is encoder.native_engine

    qc.create_empty_circuit(num_qubits=2)
    qc.initialize(encoder.encode([0.0, 1.0, 0.0, 0.0], 2, "amplitude"))
    assert qc.execute_circuit() == {"01": 10}

    qc.create_empty_circuit(num_qubits=2)
    qc.load_data([0.0, 0.0, 1.0, 0.0])
    assert qc.execute_circuit() == {"10": 10}


def test_circuit_follows_a_float32_encoder():
    from qumat import Encoder

    encoder = Encoder(device="cuda")  # float32 by default
    qc = Circuit(backend="qdp", encoder=encoder)
    qc.create_empty_circuit(num_qubits=2)
    qc.initialize(encoder.encode([1.0, 2.0, 3.0, 4.0], 2, "amplitude"))
    qc.apply_not_gate(0)

    expected = np.array([2.0, 1.0, 4.0, 3.0]) / np.linalg.norm([1, 2, 3, 4])
    _assert_same_state(qc.get_final_state_vector(), expected, 1e-5)


def test_engines_on_one_gpu_share_a_device_handle():
    import _qdp

    from qumat import Encoder

    first = _qdp.QdpEngine(0, "float32")
    second = _qdp.QdpEngine(0, "float64")
    assert first.shares_device_with(second)

    # Created independently, the encoder and the circuit still share it.
    encoder = Encoder(device="cuda")
    qc = Circuit(backend="qdp")
    assert qc.backend.engine.shares_device_with(encoder.native_engine)


class TestNativeSimulator:
    @pytest.fixture
    def engine(self):
        import _qdp

        return _qdp.QdpEngine(0, "float64")

    def test_starts_in_zero_state_with_unit_norm(self, engine):
        sim = engine.simulator(3)

        assert sim.num_qubits == 3
        assert sim.num_states == 1
        assert sim.norm_sq() == pytest.approx(1.0)
        assert sim.state_vector()[:2] == [1.0, 0.0]
        assert sim.sample(5) == [0] * 5

    def test_run_circuit_executes_a_whole_gate_list(self, engine):
        sim = engine.simulator(2)

        sim.run_circuit([("hadamard", [0], []), ("cnot", [0, 1], [])])

        state = np.asarray(sim.state_vector()).view(np.complex128)
        _assert_same_state(state, [2**-0.5, 0.0, 0.0, 2**-0.5])

    def test_run_circuit_rejects_unknown_and_malformed_gates(self, engine):
        sim = engine.simulator(2)

        with pytest.raises(RuntimeError, match="Unknown gate"):
            sim.run_circuit([("frobnicate", [0], [])])
        with pytest.raises(RuntimeError, match="acts on 2 qubit"):
            sim.run_circuit([("cnot", [0], [])])
        with pytest.raises(RuntimeError, match="takes 1 parameter"):
            sim.run_circuit([("rx", [0], [])])

    def test_encode_into_simulator_adopts_the_encoded_state(self, engine):
        data = np.array([3.0, 4.0])

        sim = engine.encode_into_simulator(data, 1, "amplitude")

        assert sim.num_qubits == 1
        state = np.asarray(sim.state_vector()).view(np.complex128)
        _assert_same_state(state, [0.6, 0.8])

    def test_rejects_bad_arguments(self, engine):
        sim = engine.simulator(2)
        x = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]

        with pytest.raises(RuntimeError, match="out of range"):
            sim.apply_gate(x, 2, [])
        with pytest.raises(RuntimeError, match="both a control and a target"):
            sim.apply_gate(x, 0, [0])
        with pytest.raises(ValueError, match="8 values"):
            sim.apply_gate([1.0, 0.0], 0, [])
        with pytest.raises(RuntimeError, match="two different qubits"):
            sim.apply_swap(1, 1, [])

    def test_unnormalized_state_rejected_and_simulator_reset(self, engine):
        sim = engine.simulator(1)
        with pytest.raises(RuntimeError, match="normalized"):
            sim.load_amplitudes(np.array([1.0, 0.0, 1.0, 0.0]))

        assert sim.norm_sq() == pytest.approx(1.0)
