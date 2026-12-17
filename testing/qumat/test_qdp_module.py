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

"""Tests for the ``qumat.qdp`` subpackage when the native extension is absent.

The pure-Python surface of ``qumat.qdp`` (device routing, loader builder,
tensor facade, Triton AMD engine) must import cleanly without ``_qdp``, and
selecting ``device="cuda"`` must fail with an actionable install message.
"""

import pytest


def test_qumat_exposes_qdp_subpackage():
    import qumat

    assert hasattr(qumat, "qdp")
    assert "qdp" in qumat.__all__


def test_qdp_public_exports():
    import qumat.qdp as qdp

    for name in (
        "Encoder",
        "QuantumTensor",
        "QuantumDataLoader",
        "SUPPORTED_DEVICES",
        "is_native_cuda_available",
        "is_triton_amd_available",
    ):
        assert name in qdp.__all__, name
        assert hasattr(qdp, name), name


def test_supported_devices():
    from qumat.qdp import SUPPORTED_DEVICES

    assert SUPPORTED_DEVICES == frozenset({"cuda", "amd"})


def test_unknown_device_rejected():
    from qumat.qdp import Encoder

    with pytest.raises(ValueError, match="Unsupported device 'tpu'"):
        Encoder(device="tpu")


def test_device_name_is_normalized(monkeypatch):
    from qumat.qdp import engine as engine_mod

    class FakeEngine:
        def __init__(self, device_id: int = 0, precision: str = "float32") -> None:
            pass

    monkeypatch.setattr(engine_mod, "_load_rust_cuda_engine_class", lambda: FakeEngine)
    assert engine_mod.Encoder(device=" CUDA ").device == "cuda"


def test_cuda_device_without_extension_has_install_hint(monkeypatch):
    from qumat.qdp import engine as engine_mod
    from qumat.qdp.devices import cuda as cuda_mod

    monkeypatch.setattr(
        engine_mod, "CudaDeviceEngine", cuda_mod._MissingCudaDeviceEngine
    )

    with pytest.raises(RuntimeError, match=r'pip install "qumat\[qdp\]"'):
        engine_mod.Encoder(device="cuda")
