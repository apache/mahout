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

from collections.abc import Mapping
from importlib import import_module
from types import ModuleType
from typing import Any

from . import backend_api
from .ir import CircuitIR

# DLPack device_type codes (see dlpack.h): kDLCPU is the only one NumPy can
# import directly; everything else is routed through PyTorch and copied to host.
_DLPACK_CPU_DEVICE_TYPE = 1


def _state_to_numpy(state: Any, num_qubits: int) -> Any:
    """Convert an arbitrary state-vector input into a normalized 1-D complex array.

    Accepts anything NumPy can wrap (lists, NumPy arrays), any DLPack producer
    (``torch.Tensor``, a QDP ``QuantumTensor``), and the
    ``[1, 2**n]`` shape QDP uses for a single encoded sample.  GPU-resident
    producers are copied to host memory through PyTorch.

    :param state: The state vector to convert.
    :param num_qubits: Number of qubits the vector must describe.
    :returns: A ``numpy.ndarray`` of dtype ``complex128`` and length ``2**num_qubits``.
    :raises ValueError: If the vector has the wrong length, is batched, or is
        not normalized.
    :raises ImportError: If a GPU-resident DLPack producer is passed and
        PyTorch is not installed.
    """
    import numpy as np

    if hasattr(state, "__dlpack__") and not isinstance(state, np.ndarray):
        device_type = None
        if hasattr(state, "__dlpack_device__"):
            device_type = state.__dlpack_device__()[0]
        if device_type == _DLPACK_CPU_DEVICE_TYPE:
            array = np.from_dlpack(state)
        else:
            try:
                import torch
            except ImportError as exc:
                raise ImportError(
                    "initialize() received a GPU-resident DLPack tensor; PyTorch "
                    "is required to copy it to host memory."
                ) from exc
            array = torch.from_dlpack(state).detach().cpu().numpy()
    else:
        array = np.asarray(state)

    array = np.asarray(array, dtype=np.complex128)
    if array.ndim == 2 and array.shape[0] == 1:
        # QDP returns a single encoded sample as shape [1, 2**n].
        array = array[0]
    if array.ndim != 1:
        raise ValueError(
            "state must be a 1-D state vector (or shape [1, 2**n]); batched "
            f"states are not supported, got shape {array.shape}"
        )
    expected = 2**num_qubits
    if array.shape[0] != expected:
        raise ValueError(
            f"state vector length {array.shape[0]} does not match "
            f"{num_qubits} qubits (expected {expected})"
        )
    norm = float(np.linalg.norm(array))
    if not np.isclose(norm, 1.0, atol=1e-6):
        raise ValueError(f"state vector must be normalized, got norm {norm:.6g}")
    return array


#: Circuit backends ``Circuit`` can run on. ``"qdp"`` is Mahout's own GPU
#: engine (CUDA only); the others translate the circuit to a third-party framework.
SUPPORTED_BACKENDS = ("qiskit", "cirq", "amazon_braket", "qdp")

# pip extra that provides each backend's framework.
_BACKEND_EXTRAS = {
    "qiskit": "qiskit",
    "cirq": "cirq",
    "amazon_braket": "braket",
    "qdp": "qdp",
}


class Circuit:
    """A quantum circuit that runs on a selectable backend.

    Provides one API for building circuits and executing them on Qiskit,
    Cirq, Amazon Braket, or QDP (Mahout's own GPU engine)::

        qc = Circuit(backend="qiskit", shots=1000)
        qc.create_empty_circuit(num_qubits=2)
        qc.apply_hadamard_gate(0)
        qc.apply_cnot_gate(0, 1)
        counts = qc.execute_circuit()

    ``backend`` says *which framework executes the circuit*.  It is a
    different axis from the ``device`` of ``qumat.Encoder``, which says *which
    GPU platform encodes the data*.

    Pass ``encoder=`` to tie a circuit to an ``Encoder``, so both use the
    same GPU without naming it twice::

        encoder = Encoder(device="cuda", device_id=1)
        qc = Circuit(backend="qdp", encoder=encoder)

    The legacy configuration dictionary is still accepted, positionally or as
    ``backend_config=``::

        Circuit({"backend_name": "qiskit", "backend_options": {"shots": 1000}})

    :param backend: Backend name, one of ``SUPPORTED_BACKENDS``, or a legacy
        configuration dictionary with ``backend_name`` and ``backend_options``.
    :type backend: str | dict
    :param backend_options: Backend-specific options such as ``shots`` and
        ``simulator_type``, used only together with a backend name.
    """

    def __init__(
        self,
        backend: str | Mapping[str, Any] | None = None,
        *,
        backend_config: Mapping[str, Any] | None = None,
        encoder: Any | None = None,
        **backend_options: Any,
    ) -> None:
        """Create a circuit bound to the selected backend.

        :param backend: Backend name (``"qiskit"``, ``"cirq"``,
            ``"amazon_braket"``, ``"qdp"``) or a legacy configuration dictionary.
        :type backend: str | dict
        :param backend_config: Legacy configuration dictionary with the keys
            ``backend_name`` and ``backend_options``.
        :type backend_config: dict, optional
        :param encoder: An ``Encoder`` this circuit follows.  ``load_data()``
            encodes with it, and on the ``"qdp"`` backend the gates run on the
            encoder's own engine, so the GPU is chosen once, on the encoder.
        :type encoder: qumat.Encoder, optional
        :param backend_options: Backend-specific options (``shots``,
            ``simulator_type``, ...), used together with a backend name.
        :raises ValueError: If no valid backend is given, the backend name is
            unknown, options are mixed with a configuration dictionary, or
            ``encoder`` cannot be used with the backend.
        :raises KeyError: If a configuration dictionary lacks required keys.
        :raises ImportError: If the backend's framework is not installed.
        """
        if isinstance(backend, str):
            if backend_config is not None:
                raise ValueError(
                    "pass either a backend name or backend_config, not both"
                )
            config: Any = {
                "backend_name": backend,
                "backend_options": dict(backend_options),
            }
        else:
            config = backend if backend is not None else backend_config
            if backend is not None and backend_config is not None:
                raise ValueError("pass either backend or backend_config, not both")
            if not isinstance(config, dict):
                raise ValueError(
                    "backend_config must be a dictionary, or pass a backend name "
                    f"such as Circuit(backend='qiskit'); got {type(config).__name__}"
                )
            if backend_options:
                raise ValueError(
                    "backend options given as keyword arguments require a backend "
                    "name, e.g. Circuit(backend='qiskit', shots=1000); put them in "
                    "'backend_options' when passing a configuration dictionary"
                )

        if "backend_name" not in config:
            raise KeyError(
                "backend_config is missing required key 'backend_name'. "
                "Please provide a backend name (e.g., 'qiskit', 'cirq', 'amazon_braket')"
            )

        if "backend_options" not in config:
            raise KeyError(
                "backend_config is missing required key 'backend_options'. "
                "Please provide a dictionary with backend-specific options "
            )

        self.backend_config: dict[str, Any] = dict(config)
        self.backend_name: str = self.backend_config["backend_name"]
        if self.backend_name not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend {self.backend_name!r}. "
                f"Use one of: {', '.join(SUPPORTED_BACKENDS)}."
            )
        try:
            self.backend_module: ModuleType = import_module(
                f".{self.backend_name}_backend", package="qumat"
            )
        except ImportError as exc:
            extra = _BACKEND_EXTRAS[self.backend_name]
            raise ImportError(
                f"The {self.backend_name!r} backend is not installed "
                f"(missing module {exc.name!r}). Install it with: "
                f'pip install "qumat[{extra}]"'
            ) from exc
        backend_api.validate_backend(self.backend_module, self.backend_name)
        self.encoder: Any | None = encoder
        if encoder is not None and self.backend_module.ACCEPTS_DEVICE_STATE:
            # The backend runs on the encoder's own engine.
            self.backend = self.backend_module.initialize_backend(
                self.backend_config, encoder=encoder
            )
        else:
            self.backend = self.backend_module.initialize_backend(self.backend_config)
        self.circuit: CircuitIR | None = None
        self.num_qubits: int | None = None
        self.parameters: dict[str, float | None] = {}

    def create_empty_circuit(self, num_qubits: int | None = None) -> None:
        """Create an empty quantum circuit with the specified number of qubits.

        Must be called before applying any gates or executing operations.

        :param num_qubits: Number of qubits in the circuit. If ``None``,
            creates a circuit without pre-allocated qubits.
        :type num_qubits: int | None, optional
        """
        self.num_qubits = num_qubits
        self.circuit = CircuitIR(num_qubits=num_qubits)
        # Parameters belong to the circuit, so a new circuit starts with none.
        self.parameters = {}

    @property
    def _ir(self) -> CircuitIR:
        """The circuit being built; raises if none has been created."""
        self._ensure_circuit_initialized()
        assert self.circuit is not None
        return self.circuit

    def to_native(self) -> Any:
        """Translate the circuit into the selected backend's own circuit object.

        ``Circuit.circuit`` is Mahout's backend-independent representation
        (``qumat.ir.CircuitIR``).  This returns a freshly built
        ``qiskit.QuantumCircuit``, ``cirq.Circuit``, or Braket ``Circuit`` for
        use with framework-specific tools.  Changes made to the returned
        object are not reflected back into this circuit.

        :returns: The backend-native circuit object.
        :rtype: object
        :raises RuntimeError: If the circuit has not been initialized.
        """
        return self._ir.to_native(self.backend_module)

    def initialize(self, state: Any) -> None:
        """Prepare all qubits of the circuit in an arbitrary state vector.

        This is the bridge between encoding and circuits: encode classical data with
        ``qumat.qdp.Encoder`` and hand the resulting state to a circuit::

            engine = qumat.qdp.Encoder(device="cuda")
            state = engine.encode(data, num_qubits=2, encoding_method="amplitude")

            qc = Circuit(backend="qiskit")
            qc.create_empty_circuit(num_qubits=2)
            qc.initialize(state)
            qc.apply_hadamard_gate(0)

        Call it right after ``create_empty_circuit(num_qubits)`` and before
        applying gates; the preparation resets the qubits, so gates applied
        earlier are discarded.  The vector uses Qumat's bit order on every
        backend (qubit 0 is the least-significant bit of the index), the same
        order ``get_final_state_vector()`` returns, so ``initialize(v)``
        followed by ``get_final_state_vector()`` returns ``v``.

        :param state: A state vector of length ``2**num_qubits``: a list, a
            NumPy array, a ``torch.Tensor``, or a QDP ``QuantumTensor`` (shape ``[1, 2**num_qubits]`` is accepted).  GPU-resident
            tensors are copied to host memory via PyTorch.
        :type state: Any
        :raises RuntimeError: If the circuit has not been created, or was
            created without an explicit ``num_qubits``.
        :raises ValueError: If the vector has the wrong length, is batched, or
            is not normalized.
        :raises NotImplementedError: If the selected backend cannot prepare an
            arbitrary state (Amazon Braket).

        On the ``"qdp"`` backend a QDP tensor on a CUDA device is loaded on
        the device, with no copy to host memory.
        """
        self._ensure_circuit_initialized()
        if self.num_qubits is None:
            raise RuntimeError(
                "initialize() requires a circuit created with an explicit qubit "
                "count: call create_empty_circuit(num_qubits) first."
            )
        if self.backend_module.ACCEPTS_DEVICE_STATE:
            # The backend loads a GPU-resident tensor on the device itself.
            prepared = self.backend_module.prepare_state(state, self.num_qubits)
        else:
            prepared = _state_to_numpy(state, self.num_qubits)
            if not self.backend_module.SUPPORTS_STATE_INITIALIZATION:
                # Fail now rather than at execution time; the backend raises.
                self.backend_module.initialize_state(None, prepared)
        # Preparing a state resets the qubits, so earlier gates are dropped.
        self._ir.operations.clear()
        self._ir.initial_state = prepared
        self._ir.batch_size = None

    def load_data(
        self,
        data: Any,
        encoding_method: str = "amplitude",
        device: str | None = None,
    ) -> None:
        """Encode classical data with QDP and start the circuit in that state.

        This is the one-step form of ``Encoder.encode()`` followed by
        ``initialize()``::

            qc = Circuit(backend="qdp", shots=1000)
            qc.create_empty_circuit(num_qubits=2)
            qc.load_data([1.0, 2.0, 3.0, 4.0], encoding_method="amplitude")
            qc.apply_hadamard_gate(0)
            counts = qc.execute_circuit()

        On the ``"qdp"`` backend the data is encoded straight into the GPU
        buffer the gates then run on, so the state is never copied.  Other
        backends encode with the circuit's ``encoder`` (or a new one on
        ``device``) and copy the state to host memory.

        Like ``initialize()``, call it before applying gates; gates applied
        earlier are discarded.

        :param data: One sample of classical data (a list or 1-D array), or
            on the ``"qdp"`` backend a batch of samples (a 2-D array, one
            sample per row).  With a batch, the same circuit runs on every
            sample: ``execute_circuit()`` returns one counts dictionary per
            sample and ``get_final_state_vector()`` returns one row per sample.
        :type data: Any
        :param encoding_method: QDP encoding, such as ``"amplitude"``,
            ``"angle"``, or ``"basis"``.
        :type encoding_method: str
        :param device: GPU device to encode on for backends other than
            ``"qdp"``, ``"cuda"`` (the default) or ``"amd"``.  Leave it unset
            when the circuit was created with ``encoder=``; that encoder is
            used.
        :type device: str, optional
        :raises RuntimeError: If the circuit has not been created, was created
            without an explicit ``num_qubits``, or QDP is not available.
        :raises NotImplementedError: If a batch is given to a backend that
            runs one state at a time.
        :raises ValueError: If ``device`` disagrees with the circuit's encoder.
        """
        self._ensure_circuit_initialized()
        if self.num_qubits is None:
            raise RuntimeError(
                "load_data() requires a circuit created with an explicit qubit "
                "count: call create_empty_circuit(num_qubits) first."
            )
        import numpy as np

        array = np.asarray(data, dtype=np.float64)
        if array.ndim not in (1, 2):
            raise ValueError(
                "data must be one sample (1-D) or a batch of samples (2-D), "
                f"got an array with {array.ndim} dimensions"
            )
        batch_size = array.shape[0] if array.ndim == 2 else None
        if batch_size is not None and not self.backend_module.SUPPORTS_BATCH:
            raise NotImplementedError(
                f"The {self.backend_name!r} backend runs one state at a time. "
                "Use backend='qdp' to run a circuit over a batch of samples, "
                "or call load_data() once per sample."
            )

        if self.backend_module.ACCEPTS_DEVICE_STATE:
            if device not in (None, "cuda"):
                raise ValueError(
                    f"device={device!r} cannot be used with the "
                    f"{self.backend_name!r} backend, which encodes on its own "
                    "CUDA engine. Omit device."
                )
            self._ir.operations.clear()
            self._ir.initial_state = self.backend_module.EncodedInput(
                array, encoding_method
            )
            self._ir.batch_size = batch_size
            return

        encoder = self.encoder
        if encoder is None:
            from .qdp import Encoder

            encoder = Encoder(device=device or "cuda")
        elif device is not None and device != encoder.device:
            raise ValueError(
                f"device={device!r} conflicts with this circuit's encoder, which "
                f"uses device={encoder.device!r}. Omit device to use the encoder."
            )
        state = encoder.encode(array, self.num_qubits, encoding_method)
        self.initialize(state)

    def _ensure_circuit_initialized(self) -> None:
        """Ensure the circuit has been created before operations.

        Checks if the circuit has been initialized via ``create_empty_circuit()``.
        Raises ``RuntimeError`` if not initialized.

        :raises RuntimeError: If the circuit has not been initialized.
        """
        if self.circuit is None:
            raise RuntimeError(
                "circuit not initialized. call create_empty_circuit(num_qubits) "
                "before applying gates or executing operations."
            )

    def _validate_qubit_index(
        self, qubit_index: int, param_name: str = "qubit_index"
    ) -> None:
        """validate qubit index is within circuit bounds.

        :param qubit_index: the qubit index to validate.
        :type qubit_index: int
        :param param_name: name of the parameter for error messages.
        :type param_name: str
        :raises TypeError: if qubit_index is not an integer.
        :raises ValueError: if qubit_index is negative or out of range.
        """
        if not isinstance(qubit_index, int):
            raise TypeError(
                f"{param_name} must be an integer, got {type(qubit_index).__name__}"
            )
        if qubit_index < 0:
            raise ValueError(f"{param_name} cannot be negative, got {qubit_index}")
        if self.num_qubits is not None and qubit_index >= self.num_qubits:
            raise ValueError(
                f"{param_name} {qubit_index} out of range for circuit with "
                f"{self.num_qubits} qubits (valid range: 0-{self.num_qubits - 1})"
            )

    def _validate_distinct_qubits(self, *qubits: tuple[int, str]) -> None:
        """Validate that all qubit indices are in bounds and distinct.

        :param qubits: ``(qubit_index, param_name)`` pairs to validate.
        :raises TypeError: If any qubit index is not an integer.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        for qubit_index, param_name in qubits:
            self._validate_qubit_index(qubit_index, param_name)
        seen: dict[int, str] = {}
        for qubit_index, param_name in qubits:
            if qubit_index in seen:
                raise ValueError(
                    f"Qubit indices must be distinct, but {seen[qubit_index]} "
                    f"and {param_name} both refer to qubit {qubit_index}"
                )
            seen[qubit_index] = param_name

    def apply_not_gate(self, qubit_index: int) -> None:
        """Apply a NOT gate (Pauli-X gate) to the specified qubit.

        Flips the qubit state from |0⟩ to |1⟩ or |1⟩ to |0⟩.
        Equivalent to the Pauli-X gate.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("not", qubit_index)

    def apply_hadamard_gate(self, qubit_index: int) -> None:
        """Apply a Hadamard gate to the specified qubit.

        Creates a superposition state, transforming |0⟩ to (|0⟩ + |1⟩)/√2
        and |1⟩ to (|0⟩ - |1⟩)/√2.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("hadamard", qubit_index)

    def apply_cnot_gate(
        self, control_qubit_index: int, target_qubit_index: int
    ) -> None:
        """Apply a Controlled-NOT (CNOT) gate between two qubits.

        Fundamental for entangling qubits. Flips the target qubit if and only
        if the control qubit is in the |1⟩ state.

        :param control_qubit_index: Index of the control qubit.
        :type control_qubit_index: int
        :param target_qubit_index: Index of the target qubit.
        :type target_qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (control_qubit_index, "control_qubit_index"),
            (target_qubit_index, "target_qubit_index"),
        )
        self._ir.append("cnot", control_qubit_index, target_qubit_index)

    def apply_cz_gate(self, qubit_index1: int, qubit_index2: int) -> None:
        """Apply a controlled-Z gate between two qubits.

        The gate leaves the computational basis states unchanged except for
        applying a phase of -1 to |11>.

        :param qubit_index1: Index of the first qubit.
        :type qubit_index1: int
        :param qubit_index2: Index of the second qubit.
        :type qubit_index2: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (qubit_index1, "qubit_index1"),
            (qubit_index2, "qubit_index2"),
        )
        self._ir.append("cz", qubit_index1, qubit_index2)

    def apply_toffoli_gate(
        self,
        control_qubit_index1: int,
        control_qubit_index2: int,
        target_qubit_index: int,
    ) -> None:
        """Apply a Toffoli gate (CCX gate) to three qubits.

        Acts as a quantum AND gate. Flips the target qubit if and only if
        both control qubits are in the |1⟩ state.

        :param control_qubit_index1: Index of the first control qubit.
        :type control_qubit_index1: int
        :param control_qubit_index2: Index of the second control qubit.
        :type control_qubit_index2: int
        :param target_qubit_index: Index of the target qubit.
        :type target_qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (control_qubit_index1, "control_qubit_index1"),
            (control_qubit_index2, "control_qubit_index2"),
            (target_qubit_index, "target_qubit_index"),
        )
        self._ir.append(
            "toffoli", control_qubit_index1, control_qubit_index2, target_qubit_index
        )

    def apply_swap_gate(self, qubit_index1: int, qubit_index2: int) -> None:
        """Swap the states of two qubits.

        :param qubit_index1: Index of the first qubit.
        :type qubit_index1: int
        :param qubit_index2: Index of the second qubit.
        :type qubit_index2: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (qubit_index1, "qubit_index1"),
            (qubit_index2, "qubit_index2"),
        )
        self._ir.append("swap", qubit_index1, qubit_index2)

    def apply_cswap_gate(
        self,
        control_qubit_index: int,
        target_qubit_index1: int,
        target_qubit_index2: int,
    ) -> None:
        """Apply a controlled-SWAP (Fredkin) gate.

        Swaps the states of two target qubits if and only if the control
        qubit is in the |1⟩ state.

        :param control_qubit_index: Index of the control qubit.
        :type control_qubit_index: int
        :param target_qubit_index1: Index of the first target qubit.
        :type target_qubit_index1: int
        :param target_qubit_index2: Index of the second target qubit.
        :type target_qubit_index2: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (control_qubit_index, "control_qubit_index"),
            (target_qubit_index1, "target_qubit_index1"),
            (target_qubit_index2, "target_qubit_index2"),
        )
        self._ir.append(
            "cswap", control_qubit_index, target_qubit_index1, target_qubit_index2
        )

    def apply_pauli_x_gate(self, qubit_index: int) -> None:
        """Apply a Pauli-X gate to the specified qubit.

        Equivalent to the NOT gate. Flips the qubit state from |0⟩ to |1⟩
        or |1⟩ to |0⟩.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("pauli_x", qubit_index)

    def apply_pauli_y_gate(self, qubit_index: int) -> None:
        """Apply a Pauli-Y gate to the specified qubit.

        Rotates the qubit around the Y-axis of the Bloch sphere, affecting
        both phase and amplitude.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("pauli_y", qubit_index)

    def apply_pauli_z_gate(self, qubit_index: int) -> None:
        """Apply a Pauli-Z gate to the specified qubit.

        Rotates the qubit around the Z-axis of the Bloch sphere, altering
        the phase without changing the amplitude.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("pauli_z", qubit_index)

    def apply_t_gate(self, qubit_index: int) -> None:
        """Apply a T-gate (π/8 gate) to the specified qubit.

        Applies a relative pi/4 phase (multiplies the |1> state by e^{i*pi/4}).
        Essential for universal quantum computation when combined with
        Hadamard and CNOT gates.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("t", qubit_index)

    def apply_s_gate(self, qubit_index: int) -> None:
        """Apply an S-gate (phase gate, the square root of Pauli-Z).

        Applies a relative pi/2 phase (multiplies the |1> state by i), so
        S^2 = Z and T^2 = S.  S is a Clifford gate: together with Hadamard
        and CNOT it generates the Clifford group, which is not universal on
        its own.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("s", qubit_index)

    def execute_circuit(
        self, parameter_values: Mapping[str, float] | None = None
    ) -> Any:
        """Execute the quantum circuit and return the measurement results.

        Runs the circuit on the configured backend. For parameterized circuits,
        provide parameter values to bind before execution.

        :param parameter_values: Dictionary mapping parameter names to numerical
            values. Binds these values to circuit parameters before execution.
        :type parameter_values: dict, optional
        :returns: Measurement counts as ``{bitstring: shots}``, identical on
            every backend.  Each bitstring has one character per qubit with
            qubit 0 rightmost, so ``"01"`` means qubit 0 measured 1 and
            qubit 1 measured 0.  After ``load_data()`` with a batch, a list
            with one such dictionary per sample.
        :rtype: dict[str, int] | list[dict[str, int]]
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        if self.num_qubits == 0:
            shots = self.backend_config["backend_options"].get("shots", 1)
            return {"": shots}

        if parameter_values:
            self.bind_parameters(parameter_values)

        # Only pass bound parameters (non-None values) to backend
        bound_parameters = {
            param: value
            for param, value in self.parameters.items()
            if value is not None
        }

        # Check if there are unbound parameters in the circuit
        if self.parameters and len(bound_parameters) < len(self.parameters):
            unbound_params = [
                p for p in self.parameters.keys() if self.parameters[p] is None
            ]
            raise ValueError(
                f"Circuit contains unbound parameters: {unbound_params}. "
                f"Please provide parameter_values when executing the circuit."
            )

        self.backend_config["parameter_values"] = bound_parameters
        raw = self.backend_module.execute_circuit(
            self.to_native(), self.backend, self.backend_config
        )
        width = self._ir.width or 0
        if self._ir.batch_size is not None:
            return [
                backend_api.counts_to_qumat_order(self.backend_module, sample, width)
                for sample in raw
            ]
        return backend_api.counts_to_qumat_order(self.backend_module, raw, width)

    def bind_parameters(self, parameter_values: Mapping[str, float]) -> None:
        """Bind numerical values to circuit parameters.

        Assigns numerical values to symbolic parameters defined in parameterized
        gates.

        :param parameter_values: Dictionary mapping parameter names to numerical
            values.
        :type parameter_values: dict
        :raises ValueError: If a parameter name is not found in the circuit's
            parameter list.
        """
        for param, value in parameter_values.items():
            if param not in self.parameters:
                raise ValueError(
                    f"parameter '{param}' not found in circuit. "
                    f"available parameters: {list(self.parameters.keys())}"
                )
            self.parameters[param] = value

    def get_final_state_vector(self) -> Any:
        """Return the final state vector of the quantum circuit.

        The complete quantum state vector after circuit execution,
        representing the full quantum state of all qubits. For parameterized
        circuits, call bind_parameters() first to set parameter values.

        :returns: The final state vector as a ``complex128`` NumPy array, in
            the same bit order on every backend: the amplitude at index ``i``
            belongs to the basis state whose qubit ``q`` is bit ``q`` of
            ``i`` (qubit 0 is the least-significant bit).  After
            ``load_data()`` with a batch, a 2-D array with one row per sample.
        :rtype: numpy.ndarray
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If parameterized circuit has unbound parameters.
        """
        self._ensure_circuit_initialized()

        # Only pass bound parameters (non-None values) to backend
        bound_parameters = {
            param: value
            for param, value in self.parameters.items()
            if value is not None
        }

        # Check if there are unbound parameters in the circuit
        if self.parameters and len(bound_parameters) < len(self.parameters):
            unbound_params = [
                p for p in self.parameters.keys() if self.parameters[p] is None
            ]
            raise ValueError(
                f"Circuit contains unbound parameters: {unbound_params}. "
                f"Please call bind_parameters() before get_final_state_vector()."
            )

        self.backend_config["parameter_values"] = bound_parameters
        raw = self.backend_module.get_final_state_vector(
            self.to_native(), self.backend, self.backend_config
        )
        width = self._ir.width or 0
        if self._ir.batch_size is not None:
            import numpy as np

            return np.asarray(raw, dtype=np.complex128).reshape(self._ir.batch_size, -1)
        return backend_api.state_to_qumat_order(self.backend_module, raw, width)

    def draw_circuit(self) -> Any:
        """Visualize the quantum circuit.

        Generates a visual representation of the circuit. The output format
        depends on the backend implementation.

        :returns: Circuit visualization. The exact type depends on the backend.
        :rtype: str | object
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        return self.backend_module.draw_circuit(self.to_native())

    def draw(self) -> Any:
        """Alias for draw_circuit() for convenience.

        Provides a shorter method name that matches common quantum computing
        library conventions and documentation examples.

        :returns: Circuit visualization. The exact type depends on the backend.
        :rtype: str | object
        :raises RuntimeError: If the circuit has not been initialized.
        """
        return self.draw_circuit()

    def apply_rx_gate(self, qubit_index: int, angle: float | str) -> None:
        """Apply a rotation around the X-axis to the specified qubit.

        Rotates the qubit by the given angle around the X-axis of the Bloch
        sphere. The angle can be a static value or a parameter name for
        parameterized circuits.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :param angle: Rotation angle in radians. Can be a float or a string
            parameter name.
        :type angle: float | str
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._handle_parameter(angle)
        self._ir.append("rx", qubit_index, angle)

    def apply_ry_gate(self, qubit_index: int, angle: float | str) -> None:
        """Apply a rotation around the Y-axis to the specified qubit.

        Rotates the qubit by the given angle around the Y-axis of the Bloch
        sphere. The angle can be a static value or a parameter name for
        parameterized circuits.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :param angle: Rotation angle in radians. Can be a float or a string
            parameter name.
        :type angle: float | str
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._handle_parameter(angle)
        self._ir.append("ry", qubit_index, angle)

    def apply_rz_gate(self, qubit_index: int, angle: float | str) -> None:
        """Apply a rotation around the Z-axis to the specified qubit.

        Rotates the qubit by the given angle around the Z-axis of the Bloch
        sphere. The angle can be a static value or a parameter name for
        parameterized circuits.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :param angle: Rotation angle in radians. Can be a float or a string
            parameter name.
        :type angle: float | str
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._handle_parameter(angle)
        self._ir.append("rz", qubit_index, angle)

    def _handle_parameter(self, param_name: float | str) -> None:
        """Register parameter names when parameterized gates are applied.

        Automatically adds string parameter names to the parameters dictionary
        if not already registered.

        :param param_name: Parameter name to handle. If it's a string,
            registers it as a parameter.
        :type param_name: str | float
        """
        if isinstance(param_name, str) and param_name not in self.parameters:
            self.parameters[param_name] = None

    def apply_u_gate(
        self,
        qubit_index: int,
        theta: float,
        phi: float,
        lambd: float,
    ) -> None:
        """Apply a U gate (universal single-qubit gate) to the specified qubit.

        A universal single-qubit gate parameterized by three angles (theta,
        phi, lambd) that can represent any single-qubit unitary operation.

        :param qubit_index: Index of the qubit.
        :type qubit_index: int
        :param theta: First rotation angle in radians.
        :type theta: float
        :param phi: Second rotation angle in radians.
        :type phi: float
        :param lambd: Third rotation angle in radians.
        :type lambd: float
        :raises RuntimeError: If the circuit has not been initialized.
        """
        self._ensure_circuit_initialized()
        self._validate_qubit_index(qubit_index)
        self._ir.append("u", qubit_index, theta, phi, lambd)

    def swap_test(self, ancilla_qubit: int, qubit1: int, qubit2: int) -> None:
        """Implement the swap test circuit for measuring overlap between two quantum states.

        Measures the inner product between the states on ``qubit1`` and ``qubit2``.
        The probability of measuring the ancilla qubit in state |0⟩ is related
        to the overlap as: P(0) = (1 + |⟨ψ|φ⟩|²) / 2

        :param ancilla_qubit: Index of the ancilla qubit (should be initialized to |0⟩).
        :type ancilla_qubit: int
        :param qubit1: Index of the first qubit containing state |ψ⟩.
        :type qubit1: int
        :param qubit2: Index of the second qubit containing state |φ⟩.
        :type qubit2: int
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        self._ensure_circuit_initialized()
        self._validate_distinct_qubits(
            (ancilla_qubit, "ancilla_qubit"),
            (qubit1, "qubit1"),
            (qubit2, "qubit2"),
        )

        # Apply Hadamard to ancilla qubit
        self.apply_hadamard_gate(ancilla_qubit)

        # Apply controlled-SWAP (Fredkin gate) with ancilla as control
        self.apply_cswap_gate(ancilla_qubit, qubit1, qubit2)

        # Apply Hadamard to ancilla qubit again
        self.apply_hadamard_gate(ancilla_qubit)

    def measure_overlap(
        self, qubit1: int, qubit2: int, ancilla_qubit: int = 0
    ) -> float:
        """Measure the overlap (fidelity) between two quantum states using the swap test.

        Creates a swap test circuit to calculate the similarity between the
        quantum states on ``qubit1`` and ``qubit2``. Returns the squared overlap
        |⟨ψ|φ⟩|², which represents the fidelity between the two states.

        The swap test measures P(ancilla=0), related to overlap as:
        P(0) = (1 + |⟨ψ|φ⟩|²) / 2

        For certain states (especially identical excited states), global phase
        effects may cause the ancilla to measure predominantly |1⟩ instead of |0⟩.
        This method handles both cases by taking the measurement probability
        closer to 1.

        :param qubit1: Index of the first qubit containing state |ψ⟩.
        :type qubit1: int
        :param qubit2: Index of the second qubit containing state |φ⟩.
        :type qubit2: int
        :param ancilla_qubit: Index of the ancilla qubit. Default is 0. Should be
            initialized to |0⟩.
        :type ancilla_qubit: int, optional
        :returns: The squared overlap |⟨ψ|φ⟩|² between the two states (fidelity),
            clamped to the range [0.0, 1.0].
        :rtype: float
        :raises RuntimeError: If the circuit has not been initialized.
        :raises ValueError: If any qubit index is out of range or duplicated.
        """
        # Perform the swap test
        self.swap_test(ancilla_qubit, qubit1, qubit2)
        results = self.execute_circuit()

        # Calculate the probability of measuring ancilla in |0> state
        prob_zero = self.calculate_prob_zero(results, ancilla_qubit)
        prob_zero_or_one = max(prob_zero, 1 - prob_zero)
        overlap_squared = 2 * prob_zero_or_one - 1
        overlap_squared = max(0.0, min(1.0, overlap_squared))

        return overlap_squared

    def calculate_prob_zero(self, results: Any, ancilla_qubit: int) -> float:
        """Calculate the probability of measuring the ancilla qubit in |0⟩ state.

        :param results: Measurement counts from ``execute_circuit()``.
        :type results: dict[str, int]
        :param ancilla_qubit: Index of the ancilla qubit.
        :type ancilla_qubit: int
        :returns: Probability of measuring the ancilla qubit in |0⟩ state.
        :rtype: float
        """
        total_shots = sum(results.values())
        if total_shots == 0:
            return 0.0
        # Qubit q is the (q + 1)-th character from the right.
        zero_shots = sum(
            shots
            for bits, shots in results.items()
            if len(bits) > ancilla_qubit and bits[-(ancilla_qubit + 1)] == "0"
        )
        return zero_shots / total_shots
