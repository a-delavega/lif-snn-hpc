#include "lif_snn/core/network.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace lif_snn {

CsrNetworkSoA::CsrNetworkSoA(NeuronIdx num_neurons,
                             std::vector<SynapseIdx> row_ptr,
                             std::vector<NeuronIdx> col_ind,
                             std::vector<Weight> weights)
    : num_neurons_(num_neurons),
      row_ptr_(std::move(row_ptr)),
      col_ind_(std::move(col_ind)),
      weights_(std::move(weights)) {
    validate();
}

void CsrNetworkSoA::validate() const {
    if (num_neurons_ == 0 || num_neurons_ == INVALID_NEURON_IDX) {
        throw std::invalid_argument(
            "CsrNetworkSoA: num_neurons must be in [1, INVALID_NEURON_IDX)");
    }
    if (row_ptr_.size() != static_cast<std::size_t>(num_neurons_) + 1U) {
        throw std::invalid_argument("CsrNetworkSoA: row_ptr size must equal num_neurons + 1");
    }
    if (row_ptr_.front() != 0U) {
        throw std::invalid_argument("CsrNetworkSoA: row_ptr[0] must be 0");
    }
    if (col_ind_.size() != weights_.size()) {
        throw std::invalid_argument("CsrNetworkSoA: col_ind and weights must have identical size");
    }
    if (row_ptr_.back() != static_cast<SynapseIdx>(col_ind_.size())) {
        throw std::invalid_argument(
            "CsrNetworkSoA: row_ptr[num_neurons] must equal number of synapses");
    }

    for (std::size_t i = 0; i < static_cast<std::size_t>(num_neurons_); ++i) {
        if (row_ptr_[i] > row_ptr_[i + 1]) {
            throw std::invalid_argument("CsrNetworkSoA: row_ptr must be non-decreasing");
        }
    }

    for (std::size_t e = 0; e < col_ind_.size(); ++e) {
        if (col_ind_[e] >= num_neurons_) {
            throw std::invalid_argument("CsrNetworkSoA: col_ind entry out of bounds");
        }
        if (!std::isfinite(weights_[e])) {
            throw std::invalid_argument("CsrNetworkSoA: synaptic weight must be finite");
        }
    }
}

CsrNetworkSoA CsrNetworkSoA::from_edges(NeuronIdx num_neurons,
                                        std::span<const Edge> edges,
                                        bool sort_neighbors) {
    if (num_neurons == 0 || num_neurons == INVALID_NEURON_IDX) {
        throw std::invalid_argument(
            "CsrNetworkSoA::from_edges: num_neurons must be in [1, INVALID_NEURON_IDX)");
    }

    const auto n = static_cast<std::size_t>(num_neurons);
    std::vector<SynapseIdx> row_ptr(n + 1U, 0U);

    // Pass 1: validate edges and count outgoing degree per presynaptic neuron.
    for (const Edge& edge : edges) {
        if (edge.src >= num_neurons || edge.dst >= num_neurons) {
            throw std::invalid_argument("CsrNetworkSoA::from_edges: edge endpoint out of bounds");
        }
        if (!std::isfinite(edge.weight)) {
            throw std::invalid_argument("CsrNetworkSoA::from_edges: edge weight must be finite");
        }
        ++row_ptr[static_cast<std::size_t>(edge.src) + 1U];
    }

    // Prefix sum to compute row start offsets.
    std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());

    const auto num_edges = edges.size();
    std::vector<NeuronIdx> col_ind(num_edges);
    std::vector<Weight> weights(num_edges);
    std::vector<SynapseIdx> cursor = row_ptr;

    // Pass 2: scatter edges into their contiguous CSR row slices.
    for (const Edge& edge : edges) {
        const auto pos = static_cast<std::size_t>(cursor[edge.src]++);
        col_ind[pos] = edge.dst;
        weights[pos] = edge.weight;
    }

    if (sort_neighbors && num_edges > 0U) {
        std::vector<std::size_t> perm;
        std::vector<NeuronIdx> col_tmp;
        std::vector<Weight> weight_tmp;

        for (std::size_t u = 0; u < n; ++u) {
            const auto start = static_cast<std::size_t>(row_ptr[u]);
            const auto end = static_cast<std::size_t>(row_ptr[u + 1U]);
            const auto deg = end - start;
            if (deg <= 1U) {
                continue;
            }

            perm.resize(deg);
            std::iota(perm.begin(), perm.end(), 0U);
            std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
                return col_ind[start + a] < col_ind[start + b];
            });

            col_tmp.resize(deg);
            weight_tmp.resize(deg);
            for (std::size_t i = 0; i < deg; ++i) {
                col_tmp[i] = col_ind[start + perm[i]];
                weight_tmp[i] = weights[start + perm[i]];
            }
            std::copy(col_tmp.begin(), col_tmp.end(), col_ind.begin() + static_cast<std::ptrdiff_t>(start));
            std::copy(weight_tmp.begin(), weight_tmp.end(), weights.begin() + static_cast<std::ptrdiff_t>(start));
        }
    }

    return CsrNetworkSoA(num_neurons, std::move(row_ptr), std::move(col_ind), std::move(weights));
}

void CsrNetworkSoA::propagate_spikes(std::span<const NeuronIdx> active_spikes,
                                     std::span<Current> i_syn) const {
    if (i_syn.size() != static_cast<std::size_t>(num_neurons_)) {
        throw std::invalid_argument(
            "CsrNetworkSoA::propagate_spikes: i_syn size must match num_neurons");
    }

    const SynapseIdx* __restrict row_ptr = row_ptr_.data();
    const NeuronIdx* __restrict col_ind = col_ind_.data();
    const Weight* __restrict weights = weights_.data();
    Current* __restrict i_ptr = i_syn.data();

    for (const NeuronIdx pre : active_spikes) {
        const SynapseIdx begin = row_ptr[pre];
        const SynapseIdx end = row_ptr[pre + 1U];
        for (SynapseIdx e = begin; e < end; ++e) {
            i_ptr[col_ind[e]] += weights[e];
        }
    }
}

}  // namespace lif_snn
