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

"""The contract every circuit backend module fulfils.

A backend is a module named ``qumat/<name>_backend.py``.  ``Circuit`` never
reaches into a backend for anything that is not listed here, and
``validate_backend()`` checks a module against this list when a ``Circuit``
is created, so a backend that forgets something fails immediately with a
message naming what is missing.

Qumat's own conventions, which every backend is normalized to:

- **Bit order**: qubit 0 is the least-significant bit of a basis index.  In a
  bitstring it is the rightmost character; in a state vector, the amplitude
  of ``|q_{n-1} ... q_1 q_0>`` sits at index ``sum(q_i << i)``.
- **Counts**: a ``dict`` mapping bitstrings of length ``num_qubits`` to the
  number of shots that produced them.
- **State vector**: a 1-D ``numpy`` array of ``complex128``.

A backend declares which bit order its framework uses natively
(``BIT_ORDER``) and returns results in that native order; ``Circuit``
converts them.  Backends therefore never implement the conversion themselves.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType
from typing import Any, Protocol

#: Qubit 0 is the least-significant bit (rightmost character). Qumat's order.
LITTLE_ENDIAN = "little"
#: Qubit 0 is the most-significant bit (leftmost character).
BIG_ENDIAN = "big"


class BackendModule(Protocol):
    """Everything a circuit backend module must define.

    Constants
    ---------
    ``BIT_ORDER``
        ``"little"`` or ``"big"``: where qubit 0 sits in the framework's own
        bitstrings and state vectors.
    ``SUPPORTS_STATE_INITIALIZATION``
        Whether ``initialize_state()`` can prepare an arbitrary state.
    ``ACCEPTS_DEVICE_STATE``
        Whether the backend loads GPU-resident states itself.  When true it
        must also define ``prepare_state(state, num_qubits)`` and
        ``EncodedInput``, it receives states untouched instead of as host
        arrays, and its ``initialize_backend`` accepts an ``encoder`` keyword
        (the ``Encoder`` whose engine the circuit should run on).
    ``SUPPORTS_BATCH``
        Whether one circuit can run over a batch of starting states.

    Gate functions
    --------------
    One ``apply_<gate>_gate(circuit, *qubits, *params)`` per gate in
    ``qumat.ir.GATE_QUBITS``.
    """

    BIT_ORDER: str
    SUPPORTS_STATE_INITIALIZATION: bool
    ACCEPTS_DEVICE_STATE: bool
    SUPPORTS_BATCH: bool

    def initialize_backend(self, backend_config: Mapping[str, Any]) -> Any:
        """Create the object that executes circuits (a simulator or device)."""
        ...

    def create_empty_circuit(self, num_qubits: int | None = None) -> Any:
        """Create the framework's own empty circuit."""
        ...

    def initialize_state(self, circuit: Any, state: Any) -> None:
        """Prepare ``circuit`` in ``state``, given in the backend's native order."""
        ...

    def execute_circuit(self, circuit: Any, backend: Any, backend_config: Any) -> Any:
        """Run and measure the circuit; return the framework's raw counts."""
        ...

    def counts_as_bitstrings(self, raw_counts: Any, num_qubits: int) -> dict[str, int]:
        """Turn raw counts into ``{bitstring: shots}`` in the native bit order."""
        ...

    def get_final_state_vector(
        self, circuit: Any, backend: Any, backend_config: Any
    ) -> Any:
        """Return the final state vector in the native bit order."""
        ...

    def draw_circuit(self, circuit: Any) -> Any:
        """Return a drawing of the circuit."""
        ...


REQUIRED_CONSTANTS = (
    "BIT_ORDER",
    "SUPPORTS_STATE_INITIALIZATION",
    "ACCEPTS_DEVICE_STATE",
    "SUPPORTS_BATCH",
)

REQUIRED_FUNCTIONS = (
    "initialize_backend",
    "create_empty_circuit",
    "initialize_state",
    "execute_circuit",
    "counts_as_bitstrings",
    "get_final_state_vector",
    "draw_circuit",
)

#: Extra names a backend must define when ``ACCEPTS_DEVICE_STATE`` is true.
DEVICE_STATE_NAMES = ("prepare_state", "EncodedInput")


def validate_backend(module: ModuleType, name: str) -> None:
    """Check that ``module`` fulfils the backend contract.

    :raises TypeError: Listing every missing or invalid name.
    """
    from .ir import GATE_QUBITS

    problems: list[str] = []
    for constant in REQUIRED_CONSTANTS:
        if not hasattr(module, constant):
            problems.append(f"missing constant {constant}")
    required = list(REQUIRED_FUNCTIONS) + [f"apply_{gate}_gate" for gate in GATE_QUBITS]
    if getattr(module, "ACCEPTS_DEVICE_STATE", False):
        required += list(DEVICE_STATE_NAMES)
    for function in required:
        if not callable(getattr(module, function, None)):
            problems.append(f"missing {function}()")
    bit_order = getattr(module, "BIT_ORDER", None)
    if bit_order is not None and bit_order not in (LITTLE_ENDIAN, BIG_ENDIAN):
        problems.append(f"BIT_ORDER must be 'little' or 'big', got {bit_order!r}")
    if problems:
        raise TypeError(
            f"Backend {name!r} does not fulfil the backend contract "
            f"(see qumat.backend_api): {'; '.join(problems)}"
        )


def reverse_bitstring_counts(counts: Mapping[str, int]) -> dict[str, int]:
    """Flip the bit order of every key; converts between big and little endian."""
    return {bits[::-1]: shots for bits, shots in counts.items()}


def reverse_qubit_order(state_vector: Any, num_qubits: int) -> Any:
    """Reorder a state vector between big- and little-endian qubit order.

    The reordering is its own inverse, so the same call converts either way.
    """
    import numpy as np

    vector = np.asarray(state_vector).reshape(-1)
    if num_qubits <= 1:
        return vector
    tensor = vector.reshape((2,) * num_qubits)
    return np.ascontiguousarray(tensor.transpose(*reversed(range(num_qubits)))).reshape(
        -1
    )


def counts_to_qumat_order(
    module: Any, raw_counts: Any, num_qubits: int
) -> dict[str, int]:
    """Normalize a backend's raw counts to Qumat's bitstring convention."""
    counts = module.counts_as_bitstrings(raw_counts, num_qubits)
    if module.BIT_ORDER == BIG_ENDIAN:
        counts = reverse_bitstring_counts(counts)
    return dict(counts)


def state_to_qumat_order(module: Any, raw_state: Any, num_qubits: int) -> Any:
    """Normalize a backend's state vector to Qumat's convention."""
    import numpy as np

    vector = np.asarray(raw_state, dtype=np.complex128).reshape(-1)
    if module.BIT_ORDER == BIG_ENDIAN:
        vector = reverse_qubit_order(vector, num_qubits)
    return vector


def state_to_native_order(module: Any, state: Any, num_qubits: int) -> Any:
    """Convert a Qumat-order host state vector to the backend's native order."""
    if module.BIT_ORDER == BIG_ENDIAN:
        return reverse_qubit_order(state, num_qubits)
    return state
