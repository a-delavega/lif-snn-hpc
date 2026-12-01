#pragma once

#include "lif_snn/core/types.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace lif_snn {

/// Directed weighted synapse used for graph construction and testing.
struct Edge {
    NeuronIdx src = 0;
    NeuronIdx dst = 0;
    Weight weight = 0.0f;
};

/// Compressed Sparse Row (CSR) directed synaptic graph in Struct-of-Arrays (SoA) layout.
///
/// Outgoing synapses of presynaptic neuron `u` live contiguously in:
///   `col_ind_[row_ptr_[u] .. row_ptr_[u + 1])`
///   `weights_[row_ptr_[u] .. row_ptr_[u + 1])`
///
/// Storing `col_ind_` and `weights_` in separate contiguous arrays avoids struct padding
/// and allows coalesced/vectorized traversal across CPU and GPU backends.
class CsrNetworkSoA {
public:
    CsrNetworkSoA() = default;

    /// Constructs a CSR network from pre-built raw CSR arrays and validates all invariants.
    /// Throws std::invalid_argument on any invariant violation.
    CsrNetworkSoA(NeuronIdx num_neurons,
                  std::vector<SynapseIdx> row_ptr,
                  std::vector<NeuronIdx> col_ind,
                  std::vector<Weight> weights);

    /// Builds a CSR network in O(N + E) time from an unsorted list of directed edges.
    /// If `sort_neighbors` is true, outgoing edges per row are sorted by ascending `dst`
    /// to improve spatial cache locality during scatter accumulation.
    [[nodiscard]] static CsrNetworkSoA from_edges(NeuronIdx num_neurons,
                                                  std::span<const Edge> edges,
                                                  bool sort_neighbors = true);

    /// Event-driven sequential synaptic propagation:
    /// For each active presynaptic neuron `u` in `active_spikes`, accumulates
    /// `i_syn[v] += w` for all outgoing synapses `(u -> v, w)`.
    /// Throws std::invalid_argument if `i_syn.size() != num_neurons()`.
    void propagate_spikes(std::span<const NeuronIdx> active_spikes,
                          std::span<Current> i_syn) const;

    [[nodiscard]] NeuronIdx num_neurons() const noexcept { return num_neurons_; }
    [[nodiscard]] SynapseIdx num_synapses() const noexcept {
        return static_cast<SynapseIdx>(col_ind_.size());
    }

    [[nodiscard]] std::size_t out_degree(NeuronIdx src) const noexcept {
        return static_cast<std::size_t>(row_ptr_[src + 1] - row_ptr_[src]);
    }

    [[nodiscard]] std::span<const NeuronIdx> neighbors(NeuronIdx src) const noexcept {
        const auto start = static_cast<std::size_t>(row_ptr_[src]);
        const auto count = static_cast<std::size_t>(row_ptr_[src + 1] - row_ptr_[src]);
        return {col_ind_.data() + start, count};
    }

    [[nodiscard]] std::span<const Weight> neighbor_weights(NeuronIdx src) const noexcept {
        const auto start = static_cast<std::size_t>(row_ptr_[src]);
        const auto count = static_cast<std::size_t>(row_ptr_[src + 1] - row_ptr_[src]);
        return {weights_.data() + start, count};
    }

    [[nodiscard]] std::span<const SynapseIdx> row_ptr() const noexcept { return row_ptr_; }
    [[nodiscard]] std::span<const NeuronIdx> col_ind() const noexcept { return col_ind_; }
    [[nodiscard]] std::span<const Weight> weights() const noexcept { return weights_; }

    /// Total heap memory footprint of the CSR arrays in bytes.
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return row_ptr_.size() * sizeof(SynapseIdx) + col_ind_.size() * sizeof(NeuronIdx) +
               weights_.size() * sizeof(Weight);
    }

private:
    void validate() const;

    NeuronIdx num_neurons_ = 0;
    std::vector<SynapseIdx> row_ptr_;
    std::vector<NeuronIdx> col_ind_;
    std::vector<Weight> weights_;
};

}  // namespace lif_snn
