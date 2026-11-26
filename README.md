# lif-snn-hpc

<div align="center">

**High-Performance Spiking Neural Network Simulator**
*C++20 · CUDA · OpenMP · MPI*

[![CI](https://github.com/a-delavega/lif-snn-hpc/actions/workflows/ci.yml/badge.svg)](https://github.com/a-delavega/lif-snn-hpc/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## Overview

**lif-snn-hpc** is a performance engineering study of large-scale Leaky Integrate-and-Fire (LIF) spiking neural network simulation. The project systematically investigates the fundamental HPC bottlenecks that arise when scaling neuromorphic workloads — sparse irregular memory access, atomic contention under convergent fan-in, and distributed synchronization barriers — through incremental parallelization across CPU (OpenMP), GPU (CUDA), and multi-node (MPI) backends.

> [!NOTE]
> This project is explicitly designed as a research-oriented engineering portfolio for graduate-level applications in high-performance computing and computational neuroscience (EPFL, ETH Zürich, CERN openlab). All performance claims are hypotheses validated through instrumented measurement at each development phase.

## Motivation

Spiking Neural Network (SNN) simulation at biologically relevant scales — $10^5$ to $10^7$ neurons, $10^8$ to $10^9$ synapses — is **not compute-bound**. The core bottleneck lies in memory hierarchy efficiency and interconnect subsystems. Unlike deep learning frameworks that delegate hardware management to high-level abstractions, this simulator exposes and instruments the physical characteristics of the underlying hardware: L1/L3 cache misses, warp divergence, DRAM bandwidth limits, and network interconnect latency.

### The Three Bottlenecks

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    HPC Bottlenecks in SNN Simulation                   │
├──────────────────────┬──────────────────────┬─────────────────────────┤
│   Extreme Sparsity   │  Atomic Contention   │  Sync Barriers (MPI)   │
│                      │                      │                         │
│  At firing rates of  │  Convergent fan-in   │  Time-stepped LIF       │
│  1–10 Hz with        │  forces concurrent   │  integration requires   │
│  dt = 0.1 ms, only   │  accumulation on     │  spike exchange at      │
│  0.01%–0.1% of       │  post-synaptic       │  every dt, exposing     │
│  neurons spike per   │  current variables,  │  latency from frequent  │
│  timestep. Selective │  serializing cache   │  message passing and    │
│  processing breaks   │  line access via     │  load imbalance across  │
│  spatial/temporal    │  atomicAdd (CUDA)    │  partitions.            │
│  cache locality.     │  or omp atomic.      │                         │
└──────────────────────┴──────────────────────┴─────────────────────────┘
```

## Architecture

### Neuron Model

The simulator implements the **Leaky Integrate-and-Fire (LIF)** model, discretized via forward Euler integration:

$$\frac{dV_m}{dt} = \frac{-(V_m - V_{\text{rest}}) + R \cdot I_{\text{syn}}(t)}{\tau_m}$$

The LIF model's minimal computational footprint (single ODE per neuron) deliberately stresses the **memory and communication subsystems** rather than the floating-point pipeline, isolating the architectural bottlenecks under study.

### Simulation Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                    Simulation Loop (per dt)                      │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Integration  │───▶│   Spike      │───▶│  Propagation     │  │
│  │  (time-driven)│    │  Detection   │    │  (event-driven)  │  │
│  │              │    │  + Stream    │    │  CSR scatter     │  │
│  │  Update V_m  │    │  Compaction  │    │  I_syn[post] +=  │  │
│  │  for all N   │    │  (GPU only)  │    │  w[active]       │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│         │                                        │              │
│         │            ┌──────────────┐             │              │
│         └────────────│   MPI Spike  │◀────────────┘              │
│                      │   Exchange   │                            │
│                      │  (async,     │                            │
│                      │   overlapped)│                            │
│                      └──────────────┘                            │
└─────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

| Design Decision | Alternative Discarded | HPC Rationale |
|:---|:---|:---|
| **CSR** (Compressed Sparse Row) synaptic graph | Dense adjacency matrix; `vector<vector<T>>` | Reduces memory from $O(N^2)$ to $O(N+E)$. Contiguous neighbor storage maximizes 64-byte cache line utilization. |
| **SoA** (Struct of Arrays) data layout | AoS (Array of Structures) | Enables direct SIMD vectorization (AVX2) on CPU and coalesced memory access on GPU, where contiguous warp threads access contiguous addresses. |
| **Hybrid time/event-driven** scheme | Pure time-driven | State integration is time-driven (vectorized, contiguous). Synaptic propagation is event-driven (reads only CSR rows of neurons that reached $V_{\text{th}}$). |
| **Async MPI** with delay-based overlap | Blocking `MPI_Allgatherv` | Spikes emitted at time $t$ are not needed until $t + d_{\text{syn}}$, enabling overlap of communication with local computation over $k = \lfloor d_{\text{syn}} / dt \rfloor$ steps. |

## Project Roadmap

| Phase | Description | Status |
|:---:|:---|:---:|
| **0** | Infrastructure — CMake, GoogleTest, CI, tooling | ✅ Done |
| **1** | Sequential baseline — LIF model, CSR graph (SoA/AoS), Erdős-Rényi & Small-World topologies, AoS vs SoA cache analysis | 🔲 |
| **2** | Shared-memory parallelism — OpenMP integration, 3 propagation strategies (atomics, per-thread buffers, owner partitioning), NUMA tuning | 🔲 |
| **3** | GPU acceleration — CUDA integration/propagation kernels, stream compaction (`__ballot_sync`), CSR push vs CSC pull vs sort+reduce, Nsight roofline | 🔲 |
| **4** | Distributed scaling — MPI graph partitioning (block vs METIS), async non-blocking spike exchange, delay-based communication overlap | 🔲 |
| **5** | Documentation & validation — benchmark suite, performance plots, NEST/Brian2 cross-validation, v1.0 release | 🔲 |

## Build

### Requirements

| Dependency | Minimum Version | Notes |
|:---|:---:|:---|
| C++ Compiler | C++20 | GCC ≥ 13, Clang ≥ 16 |
| CMake | 3.24 | Modern target-based CMake |
| CUDA Toolkit | 12.x | Optional (`-DLIF_ENABLE_CUDA=OFF`) |
| OpenMP | 4.5+ | Optional (`-DLIF_ENABLE_OPENMP=OFF`) |
| MPI | 3.0+ | Optional (`-DLIF_ENABLE_MPI=OFF`), tested with OpenMPI 5.x |

**Automatically fetched** (via CMake `FetchContent`): [nlohmann/json](https://github.com/nlohmann/json) v3.11.3, [GoogleTest](https://github.com/google/googletest) v1.14.0.

### Quick Start

```bash
# Clone
git clone https://github.com/a-delavega/lif-snn-hpc.git
cd lif-snn-hpc

# Configure (auto-detects CUDA, OpenMP, MPI)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build -j$(nproc)

# Test
ctest --test-dir build --output-on-failure

# Run
./build/lif_snn_app
```

### Build Options

```bash
# CPU-only build (no CUDA)
cmake -B build -DLIF_ENABLE_CUDA=OFF

# Minimal build (sequential only)
cmake -B build -DLIF_ENABLE_CUDA=OFF -DLIF_ENABLE_OPENMP=OFF -DLIF_ENABLE_MPI=OFF
```

## Benchmarking

> *Benchmarks will be populated as each phase is completed.*

The following performance analyses are planned:

- **Speedup & Real-Time Factor (RTF)** — Wall-clock time to simulate 1 s of biological activity vs. network size ($10^4$ to $5 \times 10^6$ neurons), comparing sequential C++20, OpenMP, and CUDA backends against the $RTF = 1.0$ real-time baseline.
- **Firing Rate Sensitivity** — Throughput in MSoPS (Million Synaptic Operations Per Second) as a function of mean firing rate (1, 5, 10, 20, 50 Hz), identifying the crossover point where sparse propagation ceases to outperform dense.
- **Latency Breakdown** — Stacked bar decomposition of per-step time across LIF integration, CSR propagation, and MPI communication latency as a function of system scale.

### Measurement Methodology

All benchmarks follow a strict protocol: warm-up iterations, repeated runs with mean and standard deviation, fixed CPU frequency (`cpupower frequency-set`), recorded seeds, and kernels expressed as a percentage of peak bandwidth (STREAM for CPU, Nsight Compute for GPU).

## Repository Structure

```
lif-snn-hpc/
├── .github/workflows/     CI pipeline (build + test on Ubuntu)
├── cmake/                 CMake modules (compiler warnings, CUDA setup)
├── include/lif_snn/       Public API headers
├── src/
│   ├── core/              Neuron models, CSR graph, data structures
│   ├── topology/          Graph generators (Erdős-Rényi, Small-World)
│   ├── engine/            Simulation backends (sequential, OpenMP, CUDA, MPI)
│   ├── cuda/              GPU kernels (.cu)
│   └── io/                Configuration parser, result writer
├── tests/                 GoogleTest unit and integration tests
├── benchmarks/            Performance benchmarks and plotting scripts
├── configs/               Simulation parameter files (JSON)
├── docs/                  Architecture docs, build guide, Doxygen
└── results/               Simulation outputs (git-ignored)
```

## References

### Simulators

- Gewaltig, M.-O. & Diesmann, M. (2007). *NEST (NEural Simulation Tool)*. Scholarpedia, 2(4):1430.
- Knight, J. C. & Nowotny, T. (2018). *GPUs outperform current HPC and neuromorphic solutions in terms of speed and energy when simulating a highly-connected cortical model*. Frontiers in Neuroscience, 12:941.
- Stimberg, M., Brette, R. & Goodman, D. F. M. (2019). *Brian 2, an intuitive and efficient neural simulator*. eLife, 8:e47314.

### Techniques

- Brette, R. & Gerstner, W. (2005). *Adaptive exponential integrate-and-fire model as an effective description of neuronal activity*. Journal of Neurophysiology, 94(5):3637–3642.
- Morrison, A., Mehring, C., Geisel, T., Aertsen, A. & Diesmann, M. (2005). *Advancing the boundaries of high-connectivity network simulation with distributed computing*. Neural Computation, 17(8):1776–1801.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
<sub>Built with focus on performance engineering, memory hierarchy analysis, and distributed systems.</sub>
</div>
