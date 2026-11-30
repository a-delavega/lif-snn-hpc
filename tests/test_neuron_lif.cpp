#include "lif_snn/core/neuron_lif.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace lif_snn {
namespace {

TEST(LifPopulationTest, InitialStateAtRest) {
    const LifParams params{};
    const LifPopulation pop(16, params, 0.1f);

    EXPECT_EQ(pop.size(), 16U);
    EXPECT_FLOAT_EQ(pop.dt(), 0.1f);
    EXPECT_EQ(pop.refractory_steps(), 20U);
    EXPECT_TRUE(pop.active_spikes().empty());

    for (NeuronIdx i = 0; i < pop.size(); ++i) {
        EXPECT_FLOAT_EQ(pop.v_m()[i], params.v_rest);
        EXPECT_FLOAT_EQ(pop.i_syn()[i], 0.0f);
        EXPECT_EQ(pop.ref_counter()[i], 0U);
    }
}

TEST(LifPopulationTest, PassiveDecayTowardRest) {
    const LifParams params{};
    const Time dt = 0.1f;
    LifPopulation pop(1, params, dt);

    pop.v_m()[0] = -60.0f;  // 10 mV above v_rest (-70 mV), below v_thresh (-50 mV).
    const double alpha = 1.0 - static_cast<double>(dt) / static_cast<double>(params.tau_m);

    for (StepIdx step = 1; step <= 100; ++step) {
        pop.step(0.0f);
        EXPECT_TRUE(pop.active_spikes().empty());
        const double expected = static_cast<double>(params.v_rest) +
                                (-60.0 - static_cast<double>(params.v_rest)) * std::pow(alpha, step);
        EXPECT_NEAR(pop.v_m()[0], expected, 1e-4);
    }
}

TEST(LifPopulationTest, SubthresholdConstantCurrentConvergesWithoutSpiking) {
    const LifParams params{};  // v_rest=-70, v_thresh=-50, r_m=10, tau_m=10
    const Time dt = 0.1f;
    LifPopulation pop(1, params, dt);

    // Steady-state voltage: v_inf = -70 + 10 * 1.5 = -55 mV < -50 mV (subthreshold).
    const Current i_ext = 1.5f;
    for (StepIdx step = 0; step < 1000; ++step) {
        pop.step(i_ext);
        ASSERT_TRUE(pop.active_spikes().empty());
    }
    EXPECT_NEAR(pop.v_m()[0], -55.0f, 1e-3f);
}

TEST(LifPopulationTest, SuprathresholdConstantCurrentSpikesAtExpectedTime) {
    const LifParams params{};  // v_rest=-70, v_thresh=-50, r_m=10, tau_m=10
    const Time dt = 0.05f;
    LifPopulation pop(1, params, dt);

    // i_ext = 3.0 nA => R*I = 30 mV > (v_thresh - v_rest = 20 mV).
    // Continuous analytical first-spike time:
    //   t* = -tau_m * ln(1 - (v_thresh - v_rest) / (R * I)) = -10 * ln(1/3) ~= 10.9861 ms.
    const Current i_ext = 3.0f;
    const double t_analytical =
        -static_cast<double>(params.tau_m) *
        std::log(1.0 - static_cast<double>(params.v_thresh - params.v_rest) /
                           (static_cast<double>(params.r_m) * static_cast<double>(i_ext)));

    StepIdx first_spike_step = 0;
    for (StepIdx step = 1; step <= 500; ++step) {
        pop.step(i_ext);
        if (!pop.active_spikes().empty()) {
            ASSERT_EQ(pop.active_spikes().size(), 1U);
            EXPECT_EQ(pop.active_spikes()[0], 0U);
            first_spike_step = step;
            break;
        }
    }

    ASSERT_GT(first_spike_step, 0U);
    const double t_simulated = static_cast<double>(first_spike_step) * static_cast<double>(dt);
    // Forward Euler has O(dt) local/global error; with dt = 0.05 ms, error is well under 0.15 ms.
    EXPECT_NEAR(t_simulated, t_analytical, 0.15);
    EXPECT_FLOAT_EQ(pop.v_m()[0], params.v_reset);
    EXPECT_EQ(pop.ref_counter()[0], pop.refractory_steps());
}

TEST(LifPopulationTest, RefractoryPeriodPreventsSpikingAndResumesAfterward) {
    LifParams params{};
    params.t_ref = 0.5f;  // 5 steps at dt = 0.1 ms
    const Time dt = 0.1f;
    LifPopulation pop(1, params, dt);
    ASSERT_EQ(pop.refractory_steps(), 5U);

    // Drive a spike on step 1 with a large current impulse.
    const Current huge_current = 500.0f;
    pop.step(huge_current);
    ASSERT_EQ(pop.active_spikes().size(), 1U);
    EXPECT_FLOAT_EQ(pop.v_m()[0], params.v_reset);
    EXPECT_EQ(pop.ref_counter()[0], 5U);

    // During the next 5 steps, neuron must remain clamped at v_reset and must not spike.
    for (StepIdx s = 0; s < 5; ++s) {
        pop.step(huge_current);
        EXPECT_TRUE(pop.active_spikes().empty()) << "Unexpected spike during refractory step " << s;
        EXPECT_FLOAT_EQ(pop.v_m()[0], params.v_reset);
        EXPECT_EQ(pop.ref_counter()[0], 4U - s);
    }

    // On the step immediately after refractory period ends, neuron can spike again.
    pop.step(huge_current);
    EXPECT_EQ(pop.active_spikes().size(), 1U);
    EXPECT_EQ(pop.active_spikes()[0], 0U);
}

TEST(LifPopulationTest, SynapticCurrentConsumedAndResetAfterStep) {
    const LifParams params{};
    LifPopulation pop(2, params, 0.1f);

    pop.i_syn()[0] = 5.0f;
    pop.i_syn()[1] = 0.0f;

    pop.step(0.0f);

    EXPECT_FLOAT_EQ(pop.i_syn()[0], 0.0f);
    EXPECT_FLOAT_EQ(pop.i_syn()[1], 0.0f);
    EXPECT_GT(pop.v_m()[0], params.v_rest);
    EXPECT_FLOAT_EQ(pop.v_m()[1], params.v_rest);
}

TEST(LifPopulationTest, HeterogeneousExternalCurrentsWithSpan) {
    const LifParams params{};
    LifPopulation pop(4, params, 0.1f);

    const std::vector<Current> i_ext = {0.0f, 500.0f, 1.0f, 500.0f};
    pop.step(i_ext);

    ASSERT_EQ(pop.active_spikes().size(), 2U);
    EXPECT_EQ(pop.active_spikes()[0], 1U);
    EXPECT_EQ(pop.active_spikes()[1], 3U);

    // Reset restores clean initial state.
    pop.reset();
    EXPECT_TRUE(pop.active_spikes().empty());
    for (NeuronIdx i = 0; i < pop.size(); ++i) {
        EXPECT_FLOAT_EQ(pop.v_m()[i], params.v_rest);
        EXPECT_EQ(pop.ref_counter()[i], 0U);
    }
}

TEST(LifPopulationTest, InvalidArgumentsThrow) {
    const LifParams valid{};
    EXPECT_THROW(LifPopulation(0, valid, 0.1f), std::invalid_argument);
    EXPECT_THROW(LifPopulation(10, valid, 0.0f), std::invalid_argument);
    EXPECT_THROW(LifPopulation(10, valid, -0.1f), std::invalid_argument);
    EXPECT_THROW(LifPopulation(10, valid, valid.tau_m), std::invalid_argument);

    LifParams invalid{};
    invalid.tau_m = -1.0f;
    EXPECT_THROW(LifPopulation(10, invalid, 0.1f), std::invalid_argument);

    LifPopulation pop(4, valid, 0.1f);
    const std::vector<Current> wrong_size = {1.0f, 2.0f};
    EXPECT_THROW(pop.step(wrong_size), std::invalid_argument);
}

}  // namespace
}  // namespace lif_snn
