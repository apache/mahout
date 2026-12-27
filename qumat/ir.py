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

"""Mahout's own circuit representation.

A ``Circuit`` records what the user builds in a ``CircuitIR``: a plain list of
gate operations plus an optional initial state.  Nothing in it belongs to a
third-party framework.  A backend only sees the circuit when it is executed,
at which point ``to_native()`` translates the IR into that backend's own
circuit object.

Owning the representation is what lets every backend agree on what a circuit
means, and it is the input a Mahout-native execution engine consumes.
"""

from __future__ import annotations

import operator
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

#: Every gate the IR can hold, mapped to the number of qubits it acts on.
#: Arguments after the qubits are the gate's parameters (rotation angles).
GATE_QUBITS: dict[str, int] = {
    "not": 1,
    "hadamard": 1,
    "pauli_x": 1,
    "pauli_y": 1,
    "pauli_z": 1,
    "t": 1,
    "s": 1,
    "rx": 1,
    "ry": 1,
    "rz": 1,
    "u": 1,
    "cnot": 2,
    "cz": 2,
    "swap": 2,
    "toffoli": 3,
    "cswap": 3,
}


@dataclass(frozen=True)
class Operation:
    """One gate applied to specific qubits.

    :param name: Gate name, a key of ``GATE_QUBITS``.
    :param qubits: Qubit indices the gate acts on, controls first.
    :param params: Gate parameters.  A ``str`` is a symbolic parameter name
        bound to a value at execution time.
    """

    name: str
    qubits: tuple[int, ...]
    params: tuple[float | str, ...] = ()


@dataclass
class CircuitIR:
    """A backend-independent quantum circuit.

    :param num_qubits: Declared qubit count, or ``None`` when the circuit was
        created without one; the count is then inferred from the gates.
    :param operations: Gates in application order.
    :param initial_state: Optional starting state instead of all zeros: a
        host state vector of length ``2**num_qubits`` in Qumat's bit order,
        or an object a GPU backend loads itself.
    :param batch_size: Number of samples when ``initial_state`` describes a
        batch the circuit runs over; ``None`` for a single state.
    """

    num_qubits: int | None = None
    operations: list[Operation] = field(default_factory=list)
    initial_state: Any | None = None
    batch_size: int | None = None

    def append(self, name: str, *args: Any) -> Operation:
        """Append a gate; ``args`` are its qubits followed by its parameters.

        Qubit indices are stored as plain ``int``, so backends never see
        NumPy integers.

        :raises TypeError: If a qubit index is not an integer.
        :raises ValueError: If ``name`` is not a known gate or the argument
            count does not match the gate.
        """
        if name not in GATE_QUBITS:
            raise ValueError(
                f"Unknown gate {name!r}. Known gates: {', '.join(sorted(GATE_QUBITS))}."
            )
        arity = GATE_QUBITS[name]
        if len(args) < arity:
            raise ValueError(
                f"Gate {name!r} acts on {arity} qubit(s), got {len(args)} argument(s)."
            )
        qubits = tuple(operator.index(qubit) for qubit in args[:arity])
        operation = Operation(name, qubits, tuple(args[arity:]))
        self.operations.append(operation)
        return operation

    def __len__(self) -> int:
        return len(self.operations)

    def __iter__(self) -> Iterator[Operation]:
        return iter(self.operations)

    @property
    def width(self) -> int | None:
        """Qubit count to build with: the declared one, else inferred from gates.

        ``None`` means no qubit count is known (an undeclared, empty circuit).
        """
        if self.num_qubits is not None:
            return self.num_qubits
        used = [qubit for operation in self.operations for qubit in operation.qubits]
        return max(used) + 1 if used else None

    @property
    def parameter_names(self) -> list[str]:
        """Symbolic parameter names in first-use order, without duplicates."""
        names: list[str] = []
        for operation in self.operations:
            for param in operation.params:
                if isinstance(param, str) and param not in names:
                    names.append(param)
        return names

    def to_native(self, backend_module: ModuleType) -> Any:
        """Translate this circuit into ``backend_module``'s own circuit object.

        A fresh native circuit is built on every call, so nothing a backend
        does to it while executing can leak back into the IR.
        """
        native = backend_module.create_empty_circuit(self.width)
        if self.initial_state is not None:
            state = self.initial_state
            if not backend_module.ACCEPTS_DEVICE_STATE and self.width:
                from .backend_api import state_to_native_order

                state = state_to_native_order(backend_module, state, self.width)
            backend_module.initialize_state(native, state)
        for operation in self.operations:
            apply = getattr(backend_module, f"apply_{operation.name}_gate")
            apply(native, *operation.qubits, *operation.params)
        return native
