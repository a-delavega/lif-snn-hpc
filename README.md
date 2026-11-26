# lif-snn-hpc

**High-Performance Spiking Neural Network Simulator** — C++20 / CUDA / OpenMP / MPI

> Performance engineering study of large-scale Leaky Integrate-and-Fire (LIF)
> spiking neural networks, investigating memory hierarchy bottlenecks,
> atomic contention, and distributed synchronization barriers.

## Status

🚧 **Phase 0 — Infrastructure Setup**

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | C++20 |
| GPU Acceleration | CUDA 12.x |
| Shared Memory | OpenMP |
| Distributed Memory | MPI (OpenMPI) |
| Build System | CMake 3.24+ |
| Configuration | JSON (`nlohmann/json`) |
| Testing | GoogleTest |

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## License

MIT — see [LICENSE](LICENSE)
