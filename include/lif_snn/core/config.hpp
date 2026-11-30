#pragma once

#include "lif_snn/core/types.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace lif_snn {

/// Biophysical parameters for the Leaky Integrate-and-Fire (LIF) neuron model.
/// Units: voltage in mV, resistance in MOhm, current in nA, time in ms.
struct LifParams {
    Voltage v_rest = -70.0f;    ///< Resting membrane potential (mV).
    Voltage v_reset = -75.0f;   ///< Post-spike reset potential (mV).
    Voltage v_thresh = -50.0f;  ///< Firing threshold potential (mV).
    float r_m = 10.0f;          ///< Membrane resistance (MOhm).
    Time tau_m = 10.0f;         ///< Membrane time constant (ms).
    Time t_ref = 2.0f;          ///< Absolute refractory period (ms).

    /// Validates parameter ranges and throws std::invalid_argument on error.
    void validate() const {
        if (!std::isfinite(v_rest) || !std::isfinite(v_reset) || !std::isfinite(v_thresh) ||
            !std::isfinite(r_m) || !std::isfinite(tau_m) || !std::isfinite(t_ref)) {
            throw std::invalid_argument("LifParams: all parameters must be finite");
        }
        if (tau_m <= 0.0f) {
            throw std::invalid_argument("LifParams: tau_m must be strictly positive");
        }
        if (r_m <= 0.0f) {
            throw std::invalid_argument("LifParams: r_m must be strictly positive");
        }
        if (t_ref < 0.0f) {
            throw std::invalid_argument("LifParams: t_ref must be non-negative");
        }
        if (v_thresh <= v_rest) {
            throw std::invalid_argument("LifParams: v_thresh must be greater than v_rest");
        }
        if (v_thresh <= v_reset) {
            throw std::invalid_argument("LifParams: v_thresh must be greater than v_reset");
        }
    }

    [[nodiscard]] bool is_valid() const noexcept {
        return std::isfinite(v_rest) && std::isfinite(v_reset) && std::isfinite(v_thresh) &&
               std::isfinite(r_m) && std::isfinite(tau_m) && std::isfinite(t_ref) &&
               tau_m > 0.0f && r_m > 0.0f && t_ref >= 0.0f && v_thresh > v_rest &&
               v_thresh > v_reset;
    }
};

/// Parameters controlling synthetic network topology generation.
struct TopologyConfig {
    TopologyType type = TopologyType::ErdosRenyi;
    double connection_prob = 0.01;  ///< Edge probability p in [0, 1] for Erdos-Renyi.
    std::uint32_t k_neighbors = 10; ///< Ring lattice degree K (even) for Small-World.
    double rewire_prob = 0.1;       ///< Rewiring probability beta in [0, 1] for Small-World.
    Weight weight_mean = 1.5f;      ///< Mean synaptic weight (nA).
    Weight weight_std = 0.2f;       ///< Standard deviation of synaptic weights (nA).
    double excitatory_ratio = 0.8;  ///< Fraction of excitatory neurons in [0, 1].

    void validate(NeuronIdx num_neurons) const {
        if (!std::isfinite(connection_prob) || connection_prob < 0.0 || connection_prob > 1.0) {
            throw std::invalid_argument("TopologyConfig: connection_prob must be in [0, 1]");
        }
        if (!std::isfinite(rewire_prob) || rewire_prob < 0.0 || rewire_prob > 1.0) {
            throw std::invalid_argument("TopologyConfig: rewire_prob must be in [0, 1]");
        }
        if (!std::isfinite(weight_mean) || !std::isfinite(weight_std) || weight_std < 0.0f) {
            throw std::invalid_argument(
                "TopologyConfig: weight_mean must be finite and weight_std non-negative");
        }
        if (!std::isfinite(excitatory_ratio) || excitatory_ratio < 0.0 || excitatory_ratio > 1.0) {
            throw std::invalid_argument("TopologyConfig: excitatory_ratio must be in [0, 1]");
        }
        if (type == TopologyType::SmallWorld) {
            if (k_neighbors % 2 != 0) {
                throw std::invalid_argument(
                    "TopologyConfig: k_neighbors must be even for Small-World topology");
            }
            if (k_neighbors >= num_neurons) {
                throw std::invalid_argument(
                    "TopologyConfig: k_neighbors must be strictly less than num_neurons");
            }
        }
    }
};

/// Top-level simulation configuration.
struct SimConfig {
    NeuronIdx num_neurons = 1000;
    Time dt = 0.1f;         ///< Integration timestep (ms).
    Time t_sim = 1000.0f;   ///< Total biological simulation time (ms).
    Time syn_delay = 1.0f;  ///< Minimum uniform synaptic delay (ms), must satisfy syn_delay >= dt.
    Seed seed = 42;         ///< Global RNG seed for reproducibility.
    LifParams lif{};
    TopologyConfig topology{};
    MemoryLayout layout = MemoryLayout::SoA;
    BackendType backend = BackendType::Sequential;

    /// Total number of discrete simulation steps floor(t_sim / dt).
    [[nodiscard]] StepIdx num_steps() const noexcept {
        if (dt <= 0.0f || t_sim <= 0.0f) {
            return 0;
        }
        const auto steps = static_cast<double>(t_sim) / static_cast<double>(dt);
        return static_cast<StepIdx>(std::llround(steps));
    }

    /// Number of discrete steps a neuron remains in absolute refractory state.
    [[nodiscard]] StepIdx refractory_steps() const noexcept {
        if (dt <= 0.0f || lif.t_ref <= 0.0f) {
            return 0;
        }
        const auto steps = static_cast<double>(lif.t_ref) / static_cast<double>(dt);
        return static_cast<StepIdx>(std::llround(steps));
    }

    /// Number of discrete steps corresponding to the minimum synaptic delay: floor(syn_delay / dt).
    [[nodiscard]] StepIdx delay_steps() const noexcept {
        if (dt <= 0.0f || syn_delay <= 0.0f) {
            return 0;
        }
        // Small epsilon compensates for FP32 representation of decimals like dt = 0.1f.
        const auto steps = static_cast<double>(syn_delay) / static_cast<double>(dt);
        return static_cast<StepIdx>(std::floor(steps + 1e-6));
    }

    /// Validates the full simulation configuration.
    void validate() const {
        if (num_neurons == 0 || num_neurons == INVALID_NEURON_IDX) {
            throw std::invalid_argument("SimConfig: num_neurons must be in [1, INVALID_NEURON_IDX)");
        }
        if (!std::isfinite(dt) || dt <= 0.0f) {
            throw std::invalid_argument("SimConfig: dt must be strictly positive and finite");
        }
        if (!std::isfinite(t_sim) || t_sim <= 0.0f) {
            throw std::invalid_argument("SimConfig: t_sim must be strictly positive and finite");
        }
        if (!std::isfinite(syn_delay) || syn_delay < dt) {
            throw std::invalid_argument("SimConfig: syn_delay must be finite and >= dt");
        }
        if (dt >= lif.tau_m) {
            throw std::invalid_argument(
                "SimConfig: dt must be strictly smaller than tau_m for Euler stability");
        }
        lif.validate();
        topology.validate(num_neurons);
    }
};

}  // namespace lif_snn
