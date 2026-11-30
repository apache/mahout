---
title: QDP - Quantum Data Plane
---

# QDP

QDP (Quantum Data Plane) is Mahout's own GPU-native engine for encoding classical data into quantum states. `qumat.Encoder(device=...)` runs the encoding on NVIDIA (CUDA) or AMD (ROCm) GPUs and shares the result through zero-copy DLPack, and `qumat.Circuit.initialize()` feeds an encoded state into a circuit. With `qumat.Circuit(backend="qdp")` the circuit itself also runs on QDP: gates and measurement are CUDA kernels applied to the state where it already sits in GPU memory.

- [Getting Started](./getting-started)
- [Core Concepts](./concepts)
- [API Reference](./api)
- [Examples](./examples)
