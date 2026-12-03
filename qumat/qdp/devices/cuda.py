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

"""CUDA device adapter backed by the native ``_qdp`` extension."""

from __future__ import annotations

from typing import Any

from qumat.qdp._native import get_qdp

_INSTALL_MSG = (
    "The QDP CUDA engine (_qdp native extension) is not installed. "
    'Install it with: pip install "qumat[qdp]" (Python 3.10-3.12), '
    "or build it from source with: cd qdp/qdp-python && maturin develop --release."
)


class _MissingCudaDeviceEngine:
    def __init__(self, device_id: int = 0, precision: str = "float32") -> None:
        raise RuntimeError(_INSTALL_MSG)


_qdp_mod = get_qdp()

CudaDeviceEngine: type[Any] = getattr(_qdp_mod, "QdpEngine", _MissingCudaDeviceEngine)

__all__ = ["CudaDeviceEngine"]
