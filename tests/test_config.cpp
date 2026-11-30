#include "lif_snn/core/config.hpp"
#include "lif_snn/core/types.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace lif_snn {
namespace {

TEST(TypesTest, HpcMemoryFootprintContracts) {
    EXPECT_EQ(sizeof(NeuronIdx), 4U);
    EXPECT_EQ(sizeof(SynapseIdx), 8U);
    EXPECT_EQ(sizeof(Voltage), 4U);
    EXPECT_EQ(sizeof(Current), 4U);
    EXPECT_EQ(sizeof(Weight), 4U);
    EXPECT_EQ(INVALID_NEURON_IDX, std::numeric_limits<NeuronIdx>::max());
}

TEST(ConfigTest, DefaultConfigIsValid) {
    const SimConfig cfg{};
    EXPECT_TRUE(cfg.lif.is_valid());
    EXPECT_NO_THROW(cfg.validate());
    EXPECT_EQ(cfg.num_steps(), 10000U);
    EXPECT_EQ(cfg.refractory_steps(), 20U);
    EXPECT_EQ(cfg.delay_steps(), 10U);
}

TEST(ConfigTest, InvalidLifParamsThrow) {
    {
        LifParams p{};
        p.tau_m = 0.0f;
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
    {
        LifParams p{};
        p.r_m = -1.0f;
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
    {
        LifParams p{};
        p.t_ref = -0.5f;
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
    {
        LifParams p{};
        p.v_thresh = p.v_rest;
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
    {
        LifParams p{};
        p.v_thresh = p.v_reset - 1.0f;
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
    {
        LifParams p{};
        p.v_rest = std::numeric_limits<Voltage>::quiet_NaN();
        EXPECT_FALSE(p.is_valid());
        EXPECT_THROW(p.validate(), std::invalid_argument);
    }
}

TEST(ConfigTest, InvalidSimConfigThrows) {
    {
        SimConfig cfg{};
        cfg.num_neurons = 0;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.dt = 0.0f;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.t_sim = -10.0f;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.syn_delay = cfg.dt * 0.5f;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.dt = cfg.lif.tau_m;  // Violates forward Euler stability
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
}

TEST(ConfigTest, InvalidTopologyConfigThrows) {
    {
        SimConfig cfg{};
        cfg.topology.connection_prob = 1.5;
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.topology.type = TopologyType::SmallWorld;
        cfg.topology.k_neighbors = 5;  // Odd degree is invalid
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
    {
        SimConfig cfg{};
        cfg.num_neurons = 10;
        cfg.topology.type = TopologyType::SmallWorld;
        cfg.topology.k_neighbors = 10;  // Must be < num_neurons
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    }
}

}  // namespace
}  // namespace lif_snn
