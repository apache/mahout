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

"""
QDP: Mahout's GPU-native engine for quantum data encoding.

QDP encodes classical data into quantum state vectors on the GPU and hands
them to PyTorch, NumPy, or TensorFlow through DLPack without a copy.  The
``device`` argument on every entry point selects the hardware platform
(``"cuda"`` for the Rust/CUDA extension on NVIDIA, ``"amd"`` for the Triton
engine on ROCm); this is independent of the ``backend`` a ``Circuit`` runs on.

Public API: ``Encoder`` (device-selecting encoder), ``QuantumTensor``
(DLPack facade), ``QuantumDataLoader`` (batched loader builder).

Usage:
    from qumat.qdp import Encoder, QuantumTensor
    from qumat.qdp import QuantumDataLoader

The pure-Python parts of this package (the Triton AMD engine, the loader
builder, the PyTorch reference encoders) import without the native extension.
Selecting ``device="cuda"`` requires the ``_qdp`` extension from the
``qumat-qdp`` wheel: ``pip install "qumat[qdp]"``.
"""

from __future__ import annotations

# Gracefully degrade when _qdp (Rust extension) is unavailable.
from qumat.qdp._native import get_qdp

_qdp_mod = get_qdp()
if _qdp_mod is not None:
    NativeQdpEngine = getattr(_qdp_mod, "QdpEngine")
    NativeQuantumTensor = getattr(_qdp_mod, "QuantumTensor")
else:
    NativeQdpEngine = None
    NativeQuantumTensor = None


def _warn_on_extension_version_mismatch() -> None:
    """Warn when the ``qumat-qdp`` extension and ``qumat`` versions differ.

    The Python layer in ``qumat.qdp`` and the compiled ``_qdp`` extension are
    released together under one version; a mismatch means the Python code may
    call native functions the installed extension does not have.
    """
    import warnings
    from importlib import metadata

    try:
        qumat_version = metadata.version("qumat")
        extension_version = metadata.version("qumat-qdp")
    except metadata.PackageNotFoundError:
        return
    if qumat_version != extension_version:
        warnings.warn(
            f"qumat {qumat_version} is installed with qumat-qdp {extension_version}; "
            "the two are released together and should match. Reinstall with: "
            'pip install --upgrade "qumat[qdp]"',
            RuntimeWarning,
            stacklevel=3,
        )


if _qdp_mod is not None:
    _warn_on_extension_version_mismatch()


def is_native_cuda_available() -> bool:
    """Return whether a usable CUDA device is available to the native engine.

    Unlike the importability of the ``_qdp`` extension -- which only means it
    was built, possibly against CUDA stubs on a host without the toolkit -- this
    reflects whether GPU work can actually run: ``False`` for a stub build or a
    host with no CUDA device, ``True`` only when the native runtime reports at
    least one device.
    """
    if _qdp_mod is None:
        return False
    probe = getattr(_qdp_mod, "cuda_available", None)
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:
        return False


from qumat.qdp.engine import SUPPORTED_DEVICES, Encoder
from qumat.qdp.estimate import MemoryEstimate, estimate_memory
from qumat.qdp.loader import QuantumDataLoader
from qumat.qdp.tensor import QuantumTensor
from qumat.qdp.triton_amd import TritonAmdEngine, is_triton_amd_available

__all__ = [
    "SUPPORTED_DEVICES",
    "Encoder",
    "MemoryEstimate",
    "NativeQdpEngine",
    "NativeQuantumTensor",
    "QuantumDataLoader",
    "QuantumTensor",
    "TritonAmdEngine",
    "estimate_memory",
    "is_native_cuda_available",
    "is_triton_amd_available",
]
