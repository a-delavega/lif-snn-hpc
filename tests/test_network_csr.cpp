#include "lif_snn/core/network.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

namespace lif_snn {
namespace {

TEST(CsrNetworkSoATest, Manual4x4GraphConstructionAndSortedNeighbors) {
    // 4-neuron directed graph with unsorted input edges and an isolated row (neuron 2).
    // 0 -> 3 (w=0.5), 0 -> 1 (w=1.5)
    // 1 -> 2 (w=-2.0), 1 -> 0 (w=0.75)
    // 2 -> (no outgoing edges)
    // 3 -> 1 (w=1.25)
    const std::vector<Edge> edges = {
        {0, 3, 0.5f},
        {1, 2, -2.0f},
        {0, 1, 1.5f},
        {3, 1, 1.25f},
        {1, 0, 0.75f},
    };

    const CsrNetworkSoA net = CsrNetworkSoA::from_edges(4, edges, /*sort_neighbors=*/true);

    EXPECT_EQ(net.num_neurons(), 4U);
    EXPECT_EQ(net.num_synapses(), 5U);

    // Check row_ptr = [0, 2, 4, 4, 5]
    ASSERT_EQ(net.row_ptr().size(), 5U);
    EXPECT_EQ(net.row_ptr()[0], 0U);
    EXPECT_EQ(net.row_ptr()[1], 2U);
    EXPECT_EQ(net.row_ptr()[2], 4U);
    EXPECT_EQ(net.row_ptr()[3], 4U);
    EXPECT_EQ(net.row_ptr()[4], 5U);

    // Row 0 sorted: (1, 1.5), (3, 0.5)
    EXPECT_EQ(net.out_degree(0), 2U);
    EXPECT_EQ(net.neighbors(0)[0], 1U);
    EXPECT_EQ(net.neighbors(0)[1], 3U);
    EXPECT_FLOAT_EQ(net.neighbor_weights(0)[0], 1.5f);
    EXPECT_FLOAT_EQ(net.neighbor_weights(0)[1], 0.5f);

    // Row 1 sorted: (0, 0.75), (2, -2.0)
    EXPECT_EQ(net.out_degree(1), 2U);
    EXPECT_EQ(net.neighbors(1)[0], 0U);
    EXPECT_EQ(net.neighbors(1)[1], 2U);
    EXPECT_FLOAT_EQ(net.neighbor_weights(1)[0], 0.75f);
    EXPECT_FLOAT_EQ(net.neighbor_weights(1)[1], -2.0f);

    // Row 2 empty
    EXPECT_EQ(net.out_degree(2), 0U);
    EXPECT_TRUE(net.neighbors(2).empty());
    EXPECT_TRUE(net.neighbor_weights(2).empty());

    // Row 3: (1, 1.25)
    EXPECT_EQ(net.out_degree(3), 1U);
    EXPECT_EQ(net.neighbors(3)[0], 1U);
    EXPECT_FLOAT_EQ(net.neighbor_weights(3)[0], 1.25f);

    // Memory footprint contract: 5 * 8B + 5 * 4B + 5 * 4B = 80 bytes
    EXPECT_EQ(net.memory_bytes(), 5U * sizeof(SynapseIdx) + 5U * sizeof(NeuronIdx) + 5U * sizeof(Weight));
}

TEST(CsrNetworkSoATest, EmptyGraphHasZeroSynapses) {
    const std::vector<Edge> no_edges;
    const CsrNetworkSoA net = CsrNetworkSoA::from_edges(8, no_edges);

    EXPECT_EQ(net.num_neurons(), 8U);
    EXPECT_EQ(net.num_synapses(), 0U);
    EXPECT_EQ(net.row_ptr().size(), 9U);
    for (NeuronIdx u = 0; u < 8U; ++u) {
        EXPECT_EQ(net.out_degree(u), 0U);
    }
}

TEST(CsrNetworkSoATest, PropagateSpikesAccumulatesConvergentFanIn) {
    // Neurons 0 and 3 both project onto neuron 1 (convergent fan-in).
    // Neuron 1 also has outgoing edges, but does NOT spike in this test.
    const std::vector<Edge> edges = {
        {0, 1, 1.5f},
        {0, 2, -0.5f},
        {1, 3, 10.0f},  // Inactive presynaptic neuron: must NOT be propagated
        {3, 1, 2.25f},
        {3, 0, 0.75f},
    };
    const CsrNetworkSoA net = CsrNetworkSoA::from_edges(4, edges);

    std::vector<Current> i_syn(4, 0.0f);
    const std::vector<NeuronIdx> spikes = {0U, 3U};
    net.propagate_spikes(spikes, i_syn);

    EXPECT_FLOAT_EQ(i_syn[0], 0.75f);
    EXPECT_FLOAT_EQ(i_syn[1], 3.75f);  // 1.5 + 2.25
    EXPECT_FLOAT_EQ(i_syn[2], -0.5f);
    EXPECT_FLOAT_EQ(i_syn[3], 0.0f);
}

TEST(CsrNetworkSoATest, PropagateWithNoSpikesLeavesCurrentUnchanged) {
    const std::vector<Edge> edges = {{0, 1, 2.0f}, {1, 0, 3.0f}};
    const CsrNetworkSoA net = CsrNetworkSoA::from_edges(2, edges);

    std::vector<Current> i_syn = {1.0f, -1.0f};
    const std::vector<NeuronIdx> empty_spikes;
    net.propagate_spikes(empty_spikes, i_syn);

    EXPECT_FLOAT_EQ(i_syn[0], 1.0f);
    EXPECT_FLOAT_EQ(i_syn[1], -1.0f);
}

TEST(CsrNetworkSoATest, InvalidInputsAndInvariantsThrow) {
    const std::vector<Edge> empty;
    EXPECT_THROW((void)CsrNetworkSoA::from_edges(0, empty), std::invalid_argument);

    const std::vector<Edge> out_of_bounds_src = {{4, 0, 1.0f}};
    EXPECT_THROW((void)CsrNetworkSoA::from_edges(4, out_of_bounds_src), std::invalid_argument);

    const std::vector<Edge> out_of_bounds_dst = {{0, 4, 1.0f}};
    EXPECT_THROW((void)CsrNetworkSoA::from_edges(4, out_of_bounds_dst), std::invalid_argument);

    const std::vector<Edge> nan_weight = {{0, 1, std::numeric_limits<Weight>::quiet_NaN()}};
    EXPECT_THROW((void)CsrNetworkSoA::from_edges(4, nan_weight), std::invalid_argument);

    // Direct CSR constructor invariant checks
    EXPECT_THROW(CsrNetworkSoA(2, {0, 1}, {1}, {1.0f}), std::invalid_argument);        // wrong row_ptr size
    EXPECT_THROW(CsrNetworkSoA(2, {1, 1, 1}, {1}, {1.0f}), std::invalid_argument);     // row_ptr[0] != 0
    EXPECT_THROW(CsrNetworkSoA(2, {0, 2, 1}, {1}, {1.0f}), std::invalid_argument);     // non-monotonic row_ptr
    EXPECT_THROW(CsrNetworkSoA(2, {0, 1, 1}, {1}, {1.0f, 2.0f}), std::invalid_argument);  // size mismatch
    EXPECT_THROW(CsrNetworkSoA(2, {0, 1, 1}, {2}, {1.0f}), std::invalid_argument);     // col_ind out of bounds

    // Propagate size mismatch
    const CsrNetworkSoA valid_net = CsrNetworkSoA::from_edges(3, empty);
    std::vector<Current> wrong_i_syn(2, 0.0f);
    const std::vector<NeuronIdx> spikes = {0U};
    EXPECT_THROW(valid_net.propagate_spikes(spikes, wrong_i_syn), std::invalid_argument);
}

}  // namespace
}  // namespace lif_snn
