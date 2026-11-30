#pragma once

#include "lif_snn/core/config.hpp"
#include "lif_snn/core/types.hpp"

#include <span>
#include <vector>

namespace lif_snn {

/// Sequential Leaky Integrate-and-Fire (LIF) neuron population stored in
/// Struct-of-Arrays (SoA) layout for SIMD auto-vectorization and cache locality.
///
/// Discretized via forward Euler:
///   dV/dt = (-(V - V_rest) + R_m * I_total(t)) / tau_m
///   V(t + dt) = V(t) + (dt / tau_m) * (-(V(t) - V_rest) + R_m * I_total(t))
class LifPopulation {
public:
    /// Constructs a population of `num_neurons` initialized at `params.v_rest`.
    /// Throws std::invalid_argument if parameters or `dt` are invalid.
    LifPopulation(NeuronIdx num_neurons, const LifParams& params, Time dt);

    /// Resets membrane potentials to v_rest, clears synaptic currents,
    /// refractory counters, and active spikes.
    void reset();

    /// Advances all neurons by one timestep `dt` with a uniform external current `i_ext`.
    /// Consumes and resets `i_syn` to 0 after integration, and populates `active_spikes()`.
    void step(Current i_ext = 0.0f);

    /// Advances all neurons by one timestep `dt` with per-neuron external currents.
    /// Throws std::invalid_argument if `i_ext.size() != size()`.
    void step(std::span<const Current> i_ext);

    [[nodiscard]] NeuronIdx size() const noexcept { return num_neurons_; }
    [[nodiscard]] Time dt() const noexcept { return dt_; }
    [[nodiscard]] const LifParams& params() const noexcept { return params_; }
    [[nodiscard]] StepIdx refractory_steps() const noexcept { return ref_steps_; }

    [[nodiscard]] std::span<Voltage> v_m() noexcept { return v_m_; }
    [[nodiscard]] std::span<const Voltage> v_m() const noexcept { return v_m_; }

    [[nodiscard]] std::span<Current> i_syn() noexcept { return i_syn_; }
    [[nodiscard]] std::span<const Current> i_syn() const noexcept { return i_syn_; }

    [[nodiscard]] std::span<const StepIdx> ref_counter() const noexcept { return ref_counter_; }
    [[nodiscard]] std::span<const NeuronIdx> active_spikes() const noexcept {
        return active_spikes_;
    }

private:
    NeuronIdx num_neurons_;
    LifParams params_;
    Time dt_;
    float dt_over_tau_;
    StepIdx ref_steps_;

    // Struct-of-Arrays (SoA) state vectors.
    std::vector<Voltage> v_m_;
    std::vector<Current> i_syn_;
    std::vector<StepIdx> ref_counter_;
    std::vector<NeuronIdx> active_spikes_;
};

}  // namespace lif_snn
