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

import pytest

import qumat.qdp
from qumat.qdp import Encoder
from qumat.qdp import engine as engine_mod


def test_device_routing_rejects_unknown_device() -> None:
    with pytest.raises(ValueError):
        Encoder(device="unknown-device")


def test_create_encoder_engine_instantiates_python_facade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAdapter:
        def encode(self) -> str:
            return "ok"

    monkeypatch.setattr(
        engine_mod,
        "_select_engine_adapter",
        lambda *args, **kwargs: ("fake", FakeAdapter()),
    )

    engine = Encoder(device="cuda")
    assert isinstance(engine, Encoder)
    assert engine.device == "fake"


def test_cuda_route_uses_rust_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeRustEngine:
        def __init__(self, device_id: int = 0, precision: str = "float32") -> None:
            seen["init"] = {"device_id": device_id, "precision": precision}

        def encode(self, data: Any, num_qubits: int, encoding_method: str) -> str:
            seen["encode"] = {
                "data": data,
                "num_qubits": num_qubits,
                "encoding_method": encoding_method,
            }
            return "rust-quantum-tensor"

    monkeypatch.setattr(
        engine_mod, "_load_rust_cuda_engine_class", lambda: FakeRustEngine
    )

    engine = Encoder(device_id=3, precision="float64", device="cuda")
    value = engine.encode([1.0, 0.0], 1, "amplitude")

    assert engine.device == "cuda"
    assert isinstance(value, qumat.qdp.QuantumTensor)
    assert value.device == "cuda"
    assert value.value == "rust-quantum-tensor"
    assert seen["init"] == {"device_id": 3, "precision": "float64"}
    assert seen["encode"]["encoding_method"] == "amplitude"


def test_amd_route_wraps_triton_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeValue:
        def __dlpack__(self, stream: Any | None = None) -> Any:
            return ("capsule", stream)

        def __dlpack_device__(self) -> Any:
            return (2, 0)

    class FakeTritonEngine:
        def __init__(self, device_id: int = 0, precision: str = "float32") -> None:
            self.device_id = device_id
            self.precision = precision

        def check_runtime(self) -> None:
            return None

        def encode(self, data: Any, num_qubits: int, encoding_method: str) -> Any:
            return FakeValue()

    monkeypatch.setattr(
        engine_mod,
        "_load_triton_engine_type",
        lambda: (FakeTritonEngine, lambda: True),
    )

    engine = Encoder(device_id=1, precision="float32", device="amd")
    qt = engine.encode([1.0, 0.0], 1, "amplitude")

    assert engine.device == "amd"
    assert isinstance(qt, qumat.qdp.QuantumTensor)
    assert qt.device == "amd"
    assert isinstance(qt.value, FakeValue)
    assert qt.__dlpack_device__() == (2, 0)


def test_missing_cuda_device_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    class MissingCudaDeviceEngine:
        def __init__(self, device_id: int, precision: str) -> None:
            raise RuntimeError("_qdp.QdpEngine is unavailable.")

    monkeypatch.setattr(engine_mod, "CudaDeviceEngine", MissingCudaDeviceEngine)

    with pytest.raises(RuntimeError, match="_qdp.QdpEngine is unavailable"):
        Encoder(device="cuda")


def test_quantum_tensor_wrapper_requires_dlpack() -> None:
    with pytest.raises(RuntimeError):
        qumat.qdp.QuantumTensor(value=object(), device="fake").__dlpack__()


def test_package_exports_quantum_tensor_contract() -> None:
    assert hasattr(qumat.qdp, "QuantumTensor")
    assert not hasattr(qumat.qdp, "QdpTensor")
