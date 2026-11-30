#include "lif_snn/core/neuron_lif.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lif_snn {

LifPopulation::LifPopulation(NeuronIdx num_neurons, const LifParams& params, Time dt)
    : num_neurons_(num_neurons),
      params_(params),
      dt_(dt),
      dt_over_tau_(0.0f),
      ref_steps_(0) {
    if (num_neurons == 0 || num_neurons == INVALID_NEURON_IDX) {
        throw std::invalid_argument(
            "LifPopulation: num_neurons must be in [1, INVALID_NEURON_IDX)");
    }
    params_.validate();
    if (!std::isfinite(dt_) || dt_ <= 0.0f) {
        throw std::invalid_argument("LifPopulation: dt must be strictly positive and finite");
    }
    if (dt_ >= params_.tau_m) {
        throw std::invalid_argument(
            "LifPopulation: dt must be strictly smaller than tau_m for Euler stability");
    }

    dt_over_tau_ = dt_ / params_.tau_m;
    const auto steps = static_cast<double>(params_.t_ref) / static_cast<double>(dt_);
    ref_steps_ = static_cast<StepIdx>(std::llround(steps));

    v_m_.assign(num_neurons_, params_.v_rest);
    i_syn_.assign(num_neurons_, 0.0f);
    ref_counter_.assign(num_neurons_, 0U);
    active_spikes_.reserve(std::max<NeuronIdx>(16U, num_neurons_ / 20U));
}

void LifPopulation::reset() {
    std::fill(v_m_.begin(), v_m_.end(), params_.v_rest);
    std::fill(i_syn_.begin(), i_syn_.end(), 0.0f);
    std::fill(ref_counter_.begin(), ref_counter_.end(), 0U);
    active_spikes_.clear();
}

void LifPopulation::step(Current i_ext) {
    active_spikes_.clear();

    const Voltage v_rest = params_.v_rest;
    const Voltage v_reset = params_.v_reset;
    const Voltage v_thresh = params_.v_thresh;
    const float r_m = params_.r_m;
    const float dt_over_tau = dt_over_tau_;
    const StepIdx ref_steps = ref_steps_;

    Voltage* __restrict v_ptr = v_m_.data();
    Current* __restrict i_ptr = i_syn_.data();
    StepIdx* __restrict ref_ptr = ref_counter_.data();

    for (NeuronIdx idx = 0; idx < num_neurons_; ++idx) {
        const Current i_syn = i_ptr[idx];
        i_ptr[idx] = 0.0f;

        if (ref_ptr[idx] > 0U) {
            --ref_ptr[idx];
            v_ptr[idx] = v_reset;
            continue;
        }

        const Current i_total = i_syn + i_ext;
        const Voltage dv = (-(v_ptr[idx] - v_rest) + r_m * i_total) * dt_over_tau;
        const Voltage v_next = v_ptr[idx] + dv;

        if (v_next >= v_thresh) {
            v_ptr[idx] = v_reset;
            ref_ptr[idx] = ref_steps;
            active_spikes_.push_back(idx);
        } else {
            v_ptr[idx] = v_next;
        }
    }
}

void LifPopulation::step(std::span<const Current> i_ext) {
    if (i_ext.size() != static_cast<std::size_t>(num_neurons_)) {
        throw std::invalid_argument(
            "LifPopulation::step: external current span size must match num_neurons");
    }

    active_spikes_.clear();

    const Voltage v_rest = params_.v_rest;
    const Voltage v_reset = params_.v_reset;
    const Voltage v_thresh = params_.v_thresh;
    const float r_m = params_.r_m;
    const float dt_over_tau = dt_over_tau_;
    const StepIdx ref_steps = ref_steps_;

    Voltage* __restrict v_ptr = v_m_.data();
    Current* __restrict i_ptr = i_syn_.data();
    StepIdx* __restrict ref_ptr = ref_counter_.data();
    const Current* __restrict ext_ptr = i_ext.data();

    for (NeuronIdx idx = 0; idx < num_neurons_; ++idx) {
        const Current i_syn = i_ptr[idx];
        i_ptr[idx] = 0.0f;

        if (ref_ptr[idx] > 0U) {
            --ref_ptr[idx];
            v_ptr[idx] = v_reset;
            continue;
        }

        const Current i_total = i_syn + ext_ptr[idx];
        const Voltage dv = (-(v_ptr[idx] - v_rest) + r_m * i_total) * dt_over_tau;
        const Voltage v_next = v_ptr[idx] + dv;

        if (v_next >= v_thresh) {
            v_ptr[idx] = v_reset;
            ref_ptr[idx] = ref_steps;
            active_spikes_.push_back(idx);
        } else {
            v_ptr[idx] = v_next;
        }
    }
}

}  // namespace lif_snn
