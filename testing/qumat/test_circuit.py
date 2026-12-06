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

"""Tests for the ``Circuit`` constructor and the top-level ``qumat`` names."""

import pytest

import qumat
from qumat import Circuit


class TestCircuitConstructor:
    def test_backend_name_with_keyword_options(self):
        qc = Circuit(backend="qiskit", shots=100)
        assert qc.backend_name == "qiskit"
        assert qc.backend_config["backend_options"] == {"shots": 100}

    def test_legacy_config_dictionary_still_accepted(self):
        config = {
            "backend_name": "cirq",
            "backend_options": {"simulator_type": "default", "shots": 5},
        }
        assert Circuit(config).backend_name == "cirq"
        assert Circuit(backend_config=config).backend_name == "cirq"

    def test_unknown_backend_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported backend 'nope'"):
            Circuit(backend="nope")

    def test_options_cannot_be_mixed_with_config_dictionary(self):
        config = {"backend_name": "cirq", "backend_options": {}}
        with pytest.raises(ValueError, match="require a backend name"):
            Circuit(config, shots=10)

    def test_backend_name_and_config_are_exclusive(self):
        config = {"backend_name": "cirq", "backend_options": {}}
        with pytest.raises(ValueError, match="not both"):
            Circuit(backend="cirq", backend_config=config)

    def test_top_level_exports(self):
        assert qumat.Encoder is qumat.qdp.Encoder
        assert not hasattr(qumat, "QuMat")
        assert qumat.SUPPORTED_BACKENDS == ("qiskit", "cirq", "amazon_braket", "qdp")
        for name in ("Circuit", "Encoder", "QuantumDataLoader", "QuantumTensor"):
            assert name in qumat.__all__

    def test_missing_backend_framework_names_the_extra(self, monkeypatch):
        from qumat import circuit as circuit_module

        def fail(name, package=None):
            raise ModuleNotFoundError("No module named 'cirq'", name="cirq")

        monkeypatch.setattr(circuit_module, "import_module", fail)

        with pytest.raises(ImportError, match=r'pip install "qumat\[cirq\]"'):
            Circuit(backend="cirq")

    def test_every_backend_has_an_install_extra(self):
        from qumat.circuit import _BACKEND_EXTRAS

        assert set(_BACKEND_EXTRAS) == set(qumat.SUPPORTED_BACKENDS)


class TestLoadData:
    def test_requires_explicit_qubit_count(self):
        qc = Circuit(backend="qiskit")
        qc.create_empty_circuit()
        with pytest.raises(RuntimeError, match="explicit qubit count"):
            qc.load_data([1.0, 0.0])

    def test_requires_a_circuit(self):
        qc = Circuit(backend="qiskit")
        with pytest.raises(RuntimeError, match="circuit not initialized"):
            qc.load_data([1.0, 0.0])


class _FakeEncoder:
    """Stands in for ``qumat.Encoder`` without needing a GPU."""

    def __init__(self, device: str = "cuda", device_id: int = 0) -> None:
        self.device = device
        self.device_id = device_id
        self.native_engine = object()
        self.calls: list[tuple[int, str]] = []

    def encode(self, data, num_qubits, encoding_method="amplitude"):
        import numpy as np

        self.calls.append((num_qubits, encoding_method))
        vector = np.asarray(data, dtype=np.float64).reshape(-1)
        return (vector / np.linalg.norm(vector)).reshape(1, -1)


class TestCircuitFollowsAnEncoder:
    def test_encoder_is_kept_on_the_circuit(self):
        encoder = _FakeEncoder()
        qc = Circuit(backend="qiskit", encoder=encoder)

        assert qc.encoder is encoder
        # The encoder is not a backend option.
        assert qc.backend_config["backend_options"] == {}

    def test_circuit_without_encoder_has_none(self):
        assert Circuit(backend="qiskit").encoder is None

    @pytest.mark.parametrize("backend_name", ["qiskit", "cirq"])
    def test_load_data_encodes_with_the_circuits_encoder(self, backend_name):
        import numpy as np

        encoder = _FakeEncoder()
        qc = Circuit(backend=backend_name, encoder=encoder)
        qc.create_empty_circuit(num_qubits=2)

        qc.load_data([1.0, 2.0, 3.0, 4.0], encoding_method="amplitude")

        assert encoder.calls == [(2, "amplitude")]
        expected = np.array([1.0, 2.0, 3.0, 4.0]) / np.linalg.norm([1, 2, 3, 4])
        state = np.asarray(qc.get_final_state_vector())
        assert abs(np.vdot(expected, state)) == pytest.approx(1.0, abs=1e-6)

    def test_load_data_rejects_a_device_that_disagrees_with_the_encoder(self):
        qc = Circuit(backend="qiskit", encoder=_FakeEncoder(device="cuda"))
        qc.create_empty_circuit(num_qubits=1)

        with pytest.raises(ValueError, match="conflicts with this circuit's encoder"):
            qc.load_data([1.0, 0.0], device="amd")

    def test_load_data_accepts_the_encoders_own_device(self):
        encoder = _FakeEncoder(device="amd")
        qc = Circuit(backend="qiskit", encoder=encoder)
        qc.create_empty_circuit(num_qubits=1)

        qc.load_data([1.0, 0.0], device="amd")

        assert encoder.calls == [(1, "amplitude")]

    def test_qdp_backend_rejects_a_non_cuda_encoder(self):
        from qumat import qdp_backend

        config = {"backend_name": "qdp", "backend_options": {}}
        with pytest.raises(ValueError, match="runs on CUDA only"):
            qdp_backend.initialize_backend(config, encoder=_FakeEncoder(device="amd"))

    def test_qdp_backend_rejects_a_conflicting_device_id(self):
        from qumat import qdp_backend

        config = {"backend_name": "qdp", "backend_options": {"device_id": 0}}
        with pytest.raises(ValueError, match="conflicts with the encoder"):
            qdp_backend.initialize_backend(config, encoder=_FakeEncoder(device_id=1))

    def test_loader_takes_its_gpu_from_an_encoder(self):
        from qumat.qdp import QuantumDataLoader

        loader = QuantumDataLoader().use_encoder(_FakeEncoder("amd", device_id=3))

        assert loader._device_name == "amd"
        assert loader._device_id == 3

    def test_loader_rejects_an_encoder_without_a_usable_device(self):
        from qumat.qdp import QuantumDataLoader

        with pytest.raises(ValueError, match="needs an encoder on"):
            QuantumDataLoader().use_encoder(_FakeEncoder(device="tpu"))


class TestBackendContract:
    @pytest.mark.parametrize("backend_name", ["qiskit", "cirq", "amazon_braket"])
    def test_shipped_backends_fulfil_the_contract(self, backend_name):
        from importlib import import_module

        from qumat import backend_api

        module = import_module(f"qumat.{backend_name}_backend")
        backend_api.validate_backend(module, backend_name)

    def test_incomplete_backend_is_rejected_with_every_gap_listed(self):
        from types import ModuleType

        from qumat import backend_api

        module = ModuleType("broken_backend")
        setattr(module, "BIT_ORDER", "sideways")

        with pytest.raises(TypeError) as excinfo:
            backend_api.validate_backend(module, "broken")

        message = str(excinfo.value)
        assert "missing constant SUPPORTS_BATCH" in message
        assert "missing execute_circuit()" in message
        assert "missing apply_hadamard_gate()" in message
        assert "BIT_ORDER must be" in message

    def test_reverse_qubit_order_is_its_own_inverse(self):
        import numpy as np

        from qumat import backend_api

        vector = np.arange(8, dtype=np.complex128)
        swapped = backend_api.reverse_qubit_order(vector, 3)

        # Index 1 (001) and index 4 (100) trade places.
        assert swapped[4] == 1
        assert swapped[1] == 4
        assert np.array_equal(backend_api.reverse_qubit_order(swapped, 3), vector)


@pytest.mark.parametrize("backend_name", ["qiskit", "cirq", "amazon_braket"])
class TestOneResultFormat:
    def _config(self, backend_name):
        from testing.utils.qumat_helpers import get_backend_config

        return get_backend_config(backend_name)

    def test_counts_are_bitstrings_with_qubit_zero_rightmost(self, backend_name):
        config = self._config(backend_name)
        qc = Circuit(config)
        qc.create_empty_circuit(num_qubits=3)
        qc.apply_not_gate(0)

        assert qc.execute_circuit() == {"001": config["backend_options"]["shots"]}

    def test_state_vector_index_has_qubit_zero_as_lowest_bit(self, backend_name):
        import numpy as np

        qc = Circuit(self._config(backend_name))
        qc.create_empty_circuit(num_qubits=3)
        qc.apply_not_gate(0)
        qc.apply_not_gate(2)

        state = qc.get_final_state_vector()

        assert isinstance(state, np.ndarray)
        assert state.dtype == np.complex128
        # qubit 0 and qubit 2 set: index 0b101 = 5.
        assert abs(state[5]) == pytest.approx(1.0)

    def test_state_vector_reflects_swap_gates(self, backend_name):
        # Qiskit's transpiler can drop a SWAP and permute the output qubits
        # instead; the state vector must still show the swap.
        qc = Circuit(self._config(backend_name))
        qc.create_empty_circuit(num_qubits=2)
        qc.apply_not_gate(0)
        qc.apply_swap_gate(0, 1)

        state = qc.get_final_state_vector()

        # Only qubit 1 is set after the swap: index 0b10 = 2.
        assert abs(state[2]) == pytest.approx(1.0)

    def test_empty_circuit_returns_the_same_shape_everywhere(self, backend_name):
        config = self._config(backend_name)
        qc = Circuit(config)
        qc.create_empty_circuit(num_qubits=0)

        assert qc.execute_circuit() == {"": config["backend_options"]["shots"]}

    def test_batches_are_rejected_by_single_state_backends(self, backend_name):
        qc = Circuit(self._config(backend_name))
        qc.create_empty_circuit(num_qubits=1)

        with pytest.raises(NotImplementedError, match="one state at a time"):
            qc.load_data([[1.0, 0.0], [0.0, 1.0]])


@pytest.mark.parametrize("method", ["execute_circuit", "get_final_state_vector"])
@pytest.mark.parametrize("bound", [False, True])
def test_qdp_load_data_discards_parameters_of_removed_gates(monkeypatch, method, bound):
    import numpy as np

    from qumat import qdp_backend

    # Replace the GPU boundary; keep Circuit, the IR and native translation real.
    monkeypatch.setattr(qdp_backend, "initialize_backend", lambda config: object())
    expected = {"0": 1} if method == "execute_circuit" else np.array([1.0, 0.0])

    def run(native, backend, config):
        assert native.ops == []
        assert isinstance(native.initial_state, qdp_backend.EncodedInput)
        np.testing.assert_array_equal(native.initial_state.data, [1.0, 0.0])
        assert config["parameter_values"] == {}
        return expected

    monkeypatch.setattr(qdp_backend, method, run)
    qc = Circuit(backend="qdp")
    qc.create_empty_circuit(num_qubits=1)
    qc.apply_rx_gate(0, "theta")
    if bound:
        qc.bind_parameters({"theta": 0.5})

    qc.load_data([1.0, 0.0])

    actual = getattr(qc, method)()
    if method == "execute_circuit":
        assert actual == expected
    else:
        np.testing.assert_array_equal(actual, [1.0, 0.0])
