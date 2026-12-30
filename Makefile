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

.PHONY: test_rust test_python tests pre-commit setup-test-python install-llvm-cov setup-benchmark

# Detect NVIDIA driver. Sufficient for `test_python` because `qdp-core` can
# build against its CUDA-stub fallback when the toolkit is absent (the
# Rust extension just won't be GPU-functional at runtime).
HAS_NVIDIA := $(shell command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && echo yes || echo no)

# qumat-qdp supports Python 3.10-3.12 only; keep uv on that range when QDP is built
ifeq ($(HAS_NVIDIA),yes)
UV_PY := --python '>=3.10,<3.13'
else
UV_PY :=
endif

# Detect CUDA Toolkit. Required for `test_rust` because the qdp-core
# integration tests link against libcudart from the toolkit. PyTorch's
# bundled cudart inside its wheel does *not* satisfy this; the toolkit
# (apt: nvidia-cuda-toolkit, or NVIDIA's installer) must be on PATH.
HAS_NVCC := $(shell command -v nvcc >/dev/null 2>&1 && echo yes || echo no)

setup-test-python:
	uv sync $(UV_PY) --group dev

install-llvm-cov:
	@cargo llvm-cov --version >/dev/null 2>&1 || (echo "[INFO] Installing cargo-llvm-cov..." && cargo install cargo-llvm-cov)

# Only require cargo-llvm-cov when the Rust tests will actually run, so that
# "make tests" still works on machines without a Rust toolchain.
ifeq ($(HAS_NVCC),yes)
test_rust: install-llvm-cov
	cd qdp && cargo llvm-cov test --workspace --exclude qdp-python --html --output-dir target/llvm-cov/html
	cd qdp && cargo llvm-cov report --summary-only
else
test_rust:
ifeq ($(HAS_NVIDIA),yes)
	@echo "[SKIP] NVIDIA driver detected but CUDA Toolkit (nvcc) is not on PATH."
	@echo "       qdp-core integration tests link against libcudart and require"
	@echo "       the toolkit. PyTorch's bundled cudart is not sufficient."
	@echo "       Install via: apt install nvidia-cuda-toolkit"
	@echo "       or from:     https://developer.nvidia.com/cuda-downloads"
else
	@echo "[SKIP] No NVIDIA GPU detected, skipping test_rust"
endif
endif

test_python: setup-test-python
ifeq ($(HAS_NVIDIA),yes)
	unset CONDA_PREFIX && uv run --active maturin develop --manifest-path qdp/qdp-python/Cargo.toml
else
	@echo "[SKIP] No NVIDIA GPU detected, skipping maturin develop"
endif
	uv run pytest --cov=qumat --cov-report=term-missing --cov-report=html:htmlcov

tests: test_rust test_python

pre-commit: setup-test-python
	uv run pre-commit run --all-files

setup-benchmark: setup-test-python
ifeq ($(HAS_NVIDIA),yes)
	@echo "[INFO] Setting up benchmark environment..."
	uv sync $(UV_PY) --group dev --extra qdp
	uv sync --project qdp/qdp-python --group benchmark --active
	unset CONDA_PREFIX && uv run --active maturin develop --manifest-path qdp/qdp-python/Cargo.toml
	@echo "[INFO] Benchmark environment ready. The following benchmarks are available:"
	@echo "[INFO] Available benchmark scripts:"
	@echo "  - benchmark_e2e.py: End-to-end latency (Disk -> GPU VRAM)"
	@echo "  - benchmark_latency.py: Data-to-State latency (CPU RAM -> GPU VRAM)"
	@echo "  - benchmark_throughput.py: DataLoader-style throughput"
	@echo ""
	@echo "[INFO] Run specific benchmarks with:"
	@echo "  uv run --active python qdp/qdp-python/benchmark/benchmark_e2e.py"
	@echo "  uv run --active python qdp/qdp-python/benchmark/benchmark_latency.py"
	@echo "  uv run --active python qdp/qdp-python/benchmark/benchmark_throughput.py"
	@echo ""
	@echo "[INFO] See qdp/qdp-python/benchmark/README.md for more options."
else
	@echo "[SKIP] No NVIDIA GPU detected, skipping maturin develop"
	@echo "[INFO] Setting up benchmark environment (CPU-only)..."
	uv sync --project qdp/qdp-python --group benchmark --active
	@echo "[INFO] Benchmarks require NVIDIA GPU. Setup completed for manual execution."
endif
