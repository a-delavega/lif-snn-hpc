#pragma once

#include <cstdint>
#include <limits>

namespace lif_snn {

/// Index type for neurons (32-bit supports up to ~4.29e9 neurons, matching CSR & MPI packing).
using NeuronIdx = std::uint32_t;

/// Index type for synapses / CSR row offsets (64-bit avoids overflow beyond 4e9 synapses).
using SynapseIdx = std::uint64_t;

/// Discrete simulation timestep index / counter.
using StepIdx = std::uint32_t;

/// Membrane potential in millivolts (mV). FP32 maximizes AVX2 SIMD and GPU throughput.
using Voltage = float;

/// Synaptic or external current in nanoamperes (nA).
using Current = float;

/// Synaptic weight (conductance/current contribution in nA per spike).
using Weight = float;

/// Physical simulation time in milliseconds (ms).
using Time = float;

/// Deterministic RNG seed.
using Seed = std::uint64_t;

/// Sentinel value representing an invalid neuron index.
inline constexpr NeuronIdx INVALID_NEURON_IDX = std::numeric_limits<NeuronIdx>::max();

/// Supported synthetic network topologies.
enum class TopologyType : std::uint8_t {
    ErdosRenyi = 0,
    SmallWorld = 1,
};

/// Memory layout for neuron/synapse data structures (AoS vs SoA cache locality study).
enum class MemoryLayout : std::uint8_t {
    SoA = 0,
    AoS = 1,
};

/// Execution backend.
enum class BackendType : std::uint8_t {
    Sequential = 0,
    OpenMP = 1,
    Cuda = 2,
    Mpi = 3,
};

// Enforce HPC memory-footprint contracts at compile time.
static_assert(sizeof(NeuronIdx) == 4, "NeuronIdx must be 4 bytes for compact CSR/MPI packing");
static_assert(sizeof(SynapseIdx) == 8, "SynapseIdx must be 8 bytes to support >4e9 synapses");
static_assert(sizeof(Voltage) == 4, "Voltage must be 32-bit float for SIMD/GPU coalescing");
static_assert(sizeof(Current) == 4, "Current must be 32-bit float for SIMD/GPU coalescing");
static_assert(sizeof(Weight) == 4, "Weight must be 32-bit float for 8-byte (idx+weight) CSR entry");

}  // namespace lif_snn
