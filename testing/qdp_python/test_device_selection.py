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

"""Tests for backend detection and builder backend selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from qumat.qdp.loader import QuantumDataLoader

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# GPU availability
# ---------------------------------------------------------------------------


class TestGpuAvailability:
    def test_is_native_cuda_available_returns_bool(self):
        """is_native_cuda_available() returns a plain bool without crashing.

        On a stub build (the extension built without the CUDA toolkit) or a host
        with no device it must be False -- and querying it must NOT abort the
        process, which is the regression this guards (a stub build previously
        aborted when GPU code ran).
        """
        from qumat.qdp import is_native_cuda_available

        assert isinstance(is_native_cuda_available(), bool)

    def test_is_native_cuda_available_matches_extension(self):
        """The helper mirrors the native ``_qdp.cuda_available()`` signal."""
        from qumat.qdp import is_native_cuda_available

        try:
            import _qdp
        except ImportError:
            assert is_native_cuda_available() is False
        else:
            assert is_native_cuda_available() == bool(_qdp.cuda_available())


# ---------------------------------------------------------------------------
# Loader backend selection
# ---------------------------------------------------------------------------


class TestLoaderDeviceSelection:
    def test_loader_helpers_cover_iqp_family_edges(self):
        from qumat.qdp import loader as loader_mod

        _build_sample = getattr(loader_mod, "_build_sample")
        _sample_dim = getattr(loader_mod, "_sample_dim")

        assert _sample_dim(3, "basis") == 1
        assert _sample_dim(3, "angle") == 3
        assert _sample_dim(3, "iqp-z") == 3
        assert _sample_dim(3, "phase") == 3
        assert _sample_dim(3, "iqp") == 6
        assert _sample_dim(3, "amplitude") == 8
        assert _build_sample(4, 0, "iqp") == []
        assert _build_sample(4, 0, "iqp-z") == []
        assert _build_sample(4, 0, "phase") == []

    def test_build_sample_phase_matches_angle_distribution(self):
        import math

        from qumat.qdp import loader as loader_mod

        _build_sample = getattr(loader_mod, "_build_sample")

        sample0 = _build_sample(0, 4, "phase")
        sample1 = _build_sample(1, 4, "phase")
        assert sample0 == pytest.approx([0.0, math.pi / 2, math.pi, 3 * math.pi / 2])
        assert sample1 == pytest.approx([math.pi / 2, math.pi, 3 * math.pi / 2, 0.0])
        assert _build_sample(5, 1, "basis", num_qubits=3) == [5.0]
        assert _build_sample(11, 1, "basis", num_qubits=3) == [3.0]
        assert _build_sample(5, 8, "basis") == [5.0]
        assert _build_sample(4, 0, "amplitude") == []
        assert _build_sample(4, 0, "basis", num_qubits=3) == []

    @staticmethod
    def _patch_cpu_triton_amd(monkeypatch: pytest.MonkeyPatch) -> None:
        from qumat.qdp.triton_amd import TritonAmdEngine

        monkeypatch.setattr(TritonAmdEngine, "check_runtime", lambda self: None)
        monkeypatch.setattr(TritonAmdEngine, "_device", lambda self: "cpu")

    def test_amd_synthetic_loader_phase_encoding(self, monkeypatch):
        """AMD synthetic loader generates qubit-sized phase angles for ``phase``."""
        from qumat.qdp.loader import QuantumDataLoader

        self._patch_cpu_triton_amd(monkeypatch)
        loader = (
            QuantumDataLoader(device_id=0)
            .device("amd")
            .qubits(4)
            .encoding("phase")
            .batches(2, size=3)
            .seed(0)
            .source_synthetic()
        )
        batches = list(loader)
        assert len(batches) == 2
        for qt in batches:
            state = torch.from_dlpack(qt)
            assert state.shape == (3, 16)
            assert state.dtype == torch.complex64
            norms = (state.abs() ** 2).sum(dim=1)
            assert torch.allclose(norms, torch.ones(3), atol=1e-5)

        # Verify sample 0 (seed=0, phases=[0, pi/2, pi, 3*pi/2]) matches exact phase state.
        import math

        state0 = torch.from_dlpack(batches[0])[0]
        phases0 = torch.tensor(
            [0.0, math.pi / 2, math.pi, 3 * math.pi / 2], dtype=torch.float32
        )
        bits = (
            (torch.arange(16, dtype=torch.int64).unsqueeze(1) >> torch.arange(4)) & 1
        ).to(torch.float32)
        phi = bits @ phases0
        expected0 = torch.complex(torch.cos(phi), torch.sin(phi)) / math.sqrt(16)
        assert torch.allclose(state0, expected0, atol=1e-5)

    def test_amd_synthetic_loader_basis_cycles_state_space(self, monkeypatch):
        """AMD synthetic ``basis`` samples mask against 2**num_qubits, not sample_size."""
        from qumat.qdp.loader import QuantumDataLoader

        self._patch_cpu_triton_amd(monkeypatch)
        loader = (
            QuantumDataLoader(device_id=0)
            .device("amd")
            .qubits(3)
            .encoding("basis")
            .batches(2, size=4)
            .seed(0)
            .source_synthetic()
        )
        batches = [torch.from_dlpack(qt) for qt in loader]
        assert batches[0].abs().argmax(dim=1).tolist() == [0, 1, 2, 3]
        assert batches[1].abs().argmax(dim=1).tolist() == [4, 5, 6, 7]

        wrapped = list(
            QuantumDataLoader(device_id=0)
            .device("amd")
            .qubits(3)
            .encoding("basis")
            .batches(1, size=4)
            .seed(6)
            .source_synthetic()
        )
        assert torch.from_dlpack(wrapped[0]).abs().argmax(dim=1).tolist() == [
            6,
            7,
            0,
            1,
        ]

    @pytest.mark.parametrize(
        "encoding", ["amplitude", "angle", "basis", "iqp", "iqp-z", "phase"]
    )
    def test_amd_synthetic_loader_wraps_u64_max_seed(self, monkeypatch, encoding: str):
        """Valid u64 seeds near 2**64 - 1 wrap modulo 2**64 like Rust u64::wrapping_add."""
        from qumat.qdp.loader import QuantumDataLoader

        self._patch_cpu_triton_amd(monkeypatch)
        loader = (
            QuantumDataLoader(device_id=0)
            .device("amd")
            .qubits(3)
            .encoding(encoding)
            .batches(1, size=3)
            .seed(2**64 - 1)
            .source_synthetic()
        )
        batches = list(loader)
        assert len(batches) == 1
        state = torch.from_dlpack(batches[0])
        assert state.shape == (3, 8)
        if encoding == "basis":
            assert state.abs().argmax(dim=1).tolist() == [7, 0, 1]

    def test_cuda_backend_without_qdp_raises(self, monkeypatch):
        """The default ``cuda`` backend raises when _qdp is unavailable."""
        from qumat.qdp import loader as loader_mod
        from qumat.qdp.loader import QuantumDataLoader

        monkeypatch.setattr(loader_mod, "_get_qdp", lambda: None)
        ld = (
            QuantumDataLoader(device_id=0)
            .qubits(2)
            .encoding("amplitude")
            .batches(1, size=1)
            .source_synthetic()
        )
        with pytest.raises(RuntimeError, match="Rust extension"):
            list(ld)

    @staticmethod
    def _auto_loader() -> QuantumDataLoader:
        from qumat.qdp.loader import QuantumDataLoader

        return (
            QuantumDataLoader(device_id=0)
            .device("auto")
            .qubits(2)
            .encoding("amplitude")
            .batches(1, size=2)
            .source_synthetic()
        )

    def test_device_names(self):
        from qumat.qdp.loader import QuantumDataLoader

        assert QuantumDataLoader()._device_name == "cuda"
        assert QuantumDataLoader().device("cuda")._device_name == "cuda"
        assert QuantumDataLoader().device("amd")._device_name == "amd"
        assert QuantumDataLoader().device("auto")._device_name == "auto"

    @pytest.mark.parametrize("name", ["invalid", "rust", "pytorch"])
    def test_invalid_backend_raises(self, name):
        from qumat.qdp.loader import QuantumDataLoader

        with pytest.raises(
            ValueError,
            match=rf"device must be one of \['amd', 'auto', 'cuda'\], got '{name}'",
        ):
            QuantumDataLoader(device_id=0).device(name)

    def test_amd_backend_requires_rocm_runtime(self, monkeypatch):
        from qumat.qdp import triton_amd
        from qumat.qdp.loader import QuantumDataLoader

        monkeypatch.setattr(triton_amd, "_is_rocm_runtime", lambda: False)
        ld = (
            QuantumDataLoader(device_id=0)
            .device("amd")
            .qubits(2)
            .batches(1, size=2)
            .source_synthetic()
        )
        with pytest.raises(RuntimeError, match="Triton AMD backend unavailable"):
            list(ld)

    def test_auto_backend_prefers_rust_cuda(self, monkeypatch):
        """``auto`` picks the Rust/CUDA iterator when CUDA is usable."""
        from types import SimpleNamespace

        from qumat.qdp import loader as loader_mod
        from qumat.qdp import triton_amd

        class FakeEngine:
            def __init__(self, device_id) -> None:
                self.device_id = device_id

            def create_synthetic_loader(self, *, total_batches, **_kwargs: object):
                return ["rust-batch"] * total_batches

        fake_qdp = SimpleNamespace(QdpEngine=FakeEngine, cuda_available=lambda: True)
        monkeypatch.setattr(loader_mod, "_get_qdp", lambda: fake_qdp)
        # AMD being available too must not override the NVIDIA route.
        monkeypatch.setattr(triton_amd, "is_triton_amd_available", lambda: True)
        batches = list(self._auto_loader())
        assert [b.value for b in batches] == ["rust-batch"]
        assert batches[0].device == "cuda"

    def test_auto_backend_without_gpu_raises(self, monkeypatch):
        """With no GPU backend usable, ``auto`` raises."""
        from qumat.qdp import loader as loader_mod
        from qumat.qdp import triton_amd

        monkeypatch.setattr(loader_mod, "_get_qdp", lambda: None)
        monkeypatch.setattr(triton_amd, "is_triton_amd_available", lambda: False)
        with pytest.raises(RuntimeError, match="No QDP GPU device is usable"):
            list(self._auto_loader())


# ---------------------------------------------------------------------------
# Benchmark API backend selection
# ---------------------------------------------------------------------------


class TestBenchmarkDeviceSelection:
    def test_device_names(self):
        from api import QdpBenchmark

        assert QdpBenchmark()._device_name == "cuda"
        assert QdpBenchmark()._dtype == "f32"
        assert QdpBenchmark().device("cuda")._device_name == "cuda"
        assert QdpBenchmark().device("amd")._device_name == "amd"

    @pytest.mark.parametrize("name", ["invalid", "auto", "rust", "pytorch"])
    def test_invalid_backend_raises(self, name):
        from api import QdpBenchmark

        with pytest.raises(ValueError, match=rf"'cuda' or 'amd', got '{name}'"):
            QdpBenchmark().device(name)

    def test_amd_backend_requires_rocm_runtime(self, monkeypatch):
        from api import QdpBenchmark

        from qumat.qdp import triton_amd

        monkeypatch.setattr(triton_amd, "_is_rocm_runtime", lambda: False)
        bench = QdpBenchmark().device("amd").qubits(2).batches(1, size=2)
        with pytest.raises(RuntimeError, match="Triton AMD backend unavailable"):
            bench.run_throughput()
