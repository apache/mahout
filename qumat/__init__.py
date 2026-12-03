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

"""Qumat: build quantum circuits and encode data for quantum machine learning.

Two entry points, two independent choices:

- ``Circuit(backend=...)`` builds and runs circuits.  ``backend`` picks the
  engine that executes the circuit: ``"qiskit"``, ``"cirq"``,
  ``"amazon_braket"``, or ``"qdp"`` (Mahout's own GPU engine, CUDA only).
- ``Encoder(device=...)`` encodes classical data into quantum states with QDP.
  ``device`` picks the GPU platform: ``"cuda"`` or ``"amd"``.

``Circuit.initialize(state)`` connects them: it prepares a circuit in a state
produced by an ``Encoder``.
"""

from . import qdp
from .circuit import SUPPORTED_BACKENDS, Circuit
from .qdp import Encoder, QuantumDataLoader, QuantumTensor

__all__: list[str] = [
    "SUPPORTED_BACKENDS",
    "Circuit",
    "Encoder",
    "QuantumDataLoader",
    "QuantumTensor",
    "qdp",
]
