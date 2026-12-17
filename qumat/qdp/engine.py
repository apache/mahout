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

"""Unified Python facade for explicit QDP device selection."""

from __future__ import annotations

from typing import Any

from qumat.qdp.devices.cuda import CudaDeviceEngine
from qumat.qdp.tensor import QuantumTensor

#: Device selector for the Rust/CUDA extension on NVIDIA GPUs.
DEVICE_CUDA = "cuda"
#: Device selector for the Triton engine on AMD ROCm GPUs.
DEVICE_AMD = "amd"
#: Every device selector ``Encoder`` accepts.
SUPPORTED_DEVICES = frozenset({DEVICE_CUDA, DEVICE_AMD})

AmdDeviceEngine: Any | None = None


def _load_amd_device_engine_class() -> type[Any]:
    global AmdDeviceEngine
    if AmdDeviceEngine is None:
        from qumat.qdp.devices.amd import AmdDeviceEngine as cls

        AmdDeviceEngine = cls
    return AmdDeviceEngine


def _load_triton_engine_type() -> tuple[type[Any], Any]:
    from qumat.qdp.triton_amd import is_triton_amd_available

    return _load_amd_device_engine_class(), is_triton_amd_available


def _load_rust_cuda_engine_class() -> type[Any]:
    return CudaDeviceEngine


def _load_rust_cuda_engine(*, device_id: int, precision: str) -> Any:
    engine_class = _load_rust_cuda_engine_class()
    return engine_class(device_id=device_id, precision=precision)


def normalize_device(device: str) -> str:
    """Return the canonical device name, or raise ``ValueError``.

    :param device: User-supplied device selector such as ``"cuda"`` or
        ``"AMD"``.  Case and surrounding whitespace are ignored.
    :returns: One of ``SUPPORTED_DEVICES``.
    :raises ValueError: If ``device`` is not a supported selector.
    """
    if not isinstance(device, str):
        raise ValueError(
            f"device must be a string, got {type(device).__name__}. "
            f"Use one of: {', '.join(sorted(SUPPORTED_DEVICES))}."
        )
    normalized = device.lower().strip()
    if normalized not in SUPPORTED_DEVICES:
        raise ValueError(
            f"Unsupported device {device!r}. "
            f"Use one of: {', '.join(sorted(SUPPORTED_DEVICES))}."
        )
    return normalized


def _select_engine_adapter(
    device: str,
    device_id: int,
    precision: str,
) -> tuple[str, Any]:
    requested_device = normalize_device(device)

    if requested_device == DEVICE_CUDA:
        return DEVICE_CUDA, _load_rust_cuda_engine(
            device_id=device_id,
            precision=precision,
        )

    engine_class, _ = _load_triton_engine_type()
    return DEVICE_AMD, engine_class(device_id=device_id, precision=precision)


class Encoder:
    """Select a GPU device and delegate encoding to its native QDP engine.

    ``Encoder`` is the public Python entry point for QDP encoding.  The
    ``device`` argument picks the hardware platform: ``"cuda"`` routes to the
    Rust/CUDA extension on NVIDIA GPUs, ``"amd"`` routes to the Triton engine
    on AMD ROCm GPUs.  The selected device is exposed as ``self.device`` and
    every ``encode()`` call is forwarded to that engine.

    This is deliberately a different axis from the ``backend`` of a
    ``Circuit``: ``device`` says *where the encoding runs*, while a circuit
    backend says *which framework executes the circuit*.

    :param device: Device selector, ``"cuda"`` (default) or ``"amd"``.
    :param device_id: GPU device ordinal to use on the selected device.
    :param precision: Numeric precision requested from the engine, such as
        ``"float32"`` or ``"float64"`` when supported by that device.
    :raises ValueError: If ``device`` is not one of the supported selectors.
    :raises RuntimeError: If the selected device's engine is not installed on
        this host (for example the ``_qdp`` extension is missing).
    """

    def __init__(
        self,
        device: str = DEVICE_CUDA,
        device_id: int = 0,
        precision: str = "float32",
    ) -> None:
        """Create a device-selecting QDP engine facade.

        :param device: Device selector, ``"cuda"`` or ``"amd"``.
        :param device_id: GPU device ordinal to use.
        :param precision: Numeric precision requested from the engine.
        :raises ValueError: If ``device`` is not supported.
        """
        self.device_id = device_id
        self.precision = precision
        self.device, self._engine_adapter = _select_engine_adapter(
            device=device,
            device_id=device_id,
            precision=precision,
        )

    @property
    def native_engine(self) -> Any:
        """The device-native engine this encoder delegates to.

        For ``device="cuda"`` this is the ``_qdp.QdpEngine`` that owns the GPU
        device.  ``Circuit(backend="qdp", encoder=...)`` runs its gates on
        this same object, so encoding and simulation share one engine.
        """
        return self._engine_adapter

    def encode(
        self,
        data: Any,
        num_qubits: int,
        encoding_method: str = "amplitude",
    ) -> QuantumTensor:
        """Encode input samples on the configured device.

        :param data: Input samples accepted by the selected device's engine.
        :param num_qubits: Number of qubits in the output state vector.
        :param encoding_method: Encoding strategy, such as ``"amplitude"``,
            ``"angle"``, ``"basis"``, ``"iqp"``, ``"iqp-z"``, or
            ``"phase"`` when supported by the device.
        :returns: A ``QuantumTensor`` wrapping the device-native result; convert
            with ``torch.from_dlpack(result)`` or ``result.to_torch()``.
        :raises ValueError: If the device does not support ``encoding_method``.
        """
        return QuantumTensor(
            self._engine_adapter.encode(data, num_qubits, encoding_method),
            device=self.device,
        )
