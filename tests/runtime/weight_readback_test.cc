// SPDX-License-Identifier: MIT
#include "runtime/weight_readback_backend.h"
#include "runtime/ffn_runtime.h"
#include "support/ffn_io.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace coral::runtime;
using namespace coral::runtime::detail;
using namespace coral::validation;

void ExpectPlan(const std::array<WeightSpan, 3> &weights,
                const std::array<void *, 5> &pointers,
                const std::array<std::size_t, 5> &lengths,
                const std::array<bool, 5> &writable, bool success,
                std::uint64_t bindings = 0, std::uint64_t bytes = 0) {
    iree_hal_executable_dispatch_state_v0_t state{};
    state.binding_count = pointers.size();
    auto binding_pointers = pointers;
    auto binding_lengths = lengths;
    state.binding_ptrs = binding_pointers.data();
    state.binding_lengths = binding_lengths.data();
    ReadbackPlan plan;
    const auto status = ValidateWeightReadbacks(weights, state, writable.data(), &plan);
    const bool ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    Require(ok == success, "unexpected access/range validation result");
    if (success) Require(plan.bindings == bindings && plan.bytes == bytes, "alias accounting differs");
}

void CheckAliases() {
    std::array<std::uint8_t, 256> storage{};
    std::array<WeightSpan, 3> weights{{
        {storage.data(), 32}, {storage.data() + 64, 32}, {storage.data() + 128, 32}}};
    std::array<void *, 5> pointers{storage.data(), storage.data() + 64,
        storage.data() + 128, storage.data() + 192, storage.data() + 224};
    std::array<std::size_t, 5> lengths{32, 32, 32, 16, 16};
    std::array<bool, 5> writable{false, false, false, true, true};
    ExpectPlan(weights, pointers, lengths, writable, true, 3, 96);

    auto flags = writable;
    flags[0] = true;
    ExpectPlan(weights, pointers, lengths, flags, false);
    auto alias = pointers;
    alias[3] = storage.data() + 4; // Writable subrange of gate.
    ExpectPlan(weights, alias, lengths, writable, false);
    alias[3] = storage.data() + 28; // Crosses gate's end.
    ExpectPlan(weights, alias, lengths, writable, false);
    flags = writable;
    flags[3] = false; // Read-only activation is not an immutable weight.
    ExpectPlan(weights, pointers, lengths, flags, false);
    auto bad_weights = weights;
    bad_weights[1] = {storage.data() + 16, 32};
    ExpectPlan(bad_weights, pointers, lengths, writable, false);
    auto bad_lengths = lengths;
    bad_lengths[0] = 0;
    ExpectPlan(weights, pointers, bad_lengths, writable, false);
    alias = pointers;
    alias[3] = reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 3);
    ExpectPlan(weights, alias, lengths, writable, false);

    // A covering read-only duplicate is legal and counts one physical range.
    alias = pointers;
    alias[3] = storage.data();
    flags = writable;
    flags[3] = false;
    ExpectPlan(weights, alias, lengths, flags, true, 3, 96);
}

PreparedFFNWeights Prepare(const DeviceContext &device, const coral::contracts::FFNCompileSpec &spec,
                           const FFNInputs &inputs) {
    const auto &s = inputs.spec.shape;
    return PreparedFFNWeights(device, spec,
        TensorBinding::Dense(inputs.values[1], s.f, s.d),
        TensorBinding::Dense(inputs.values[2], s.f, s.d),
        TensorBinding::Dense(inputs.values[3], s.d, s.f));
}
void BitEqual(const std::vector<float> &actual, const std::vector<float> &expected) {
    Require(actual.size() == expected.size() &&
            std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
            "readback policy changed numerical output");
}

void CheckLifecycle(const FFNRunnerOptions &options) {
    auto inputs = ReadFFNInputs(options.inputs.front());
    auto spec = inputs.spec;
    spec.weight_layout = options.weight_layout;
    if (options.capacity_m) spec.shape.m = options.capacity_m;
    DeviceContext baseline;
    DeviceOptions policy;
    policy.skip_ffn_weight_readback = true;
    policy.weight_residency_budget_bytes = options.weight_budget;
    DeviceContext optimized(policy);
    const auto *source_address = inputs.values[1].data();
    const auto weight_index = std::min<std::size_t>(17, inputs.values[1].size() - 1);
    for (int generation = 0; generation < 2; ++generation) {
        // Reset must preserve the option and create a new owned simulator.
        if (generation) {
            baseline.Reset();
            optimized.Reset();
            inputs.values[1][weight_index] += 0.125f;
        }
        FFNModule baseline_module(baseline, options.artifact, spec);
        FFNModule optimized_module(optimized, options.artifact, spec);
        auto reference_weights = Prepare(baseline, spec, inputs);
        auto prepared_weights = Prepare(optimized, spec, inputs);
        std::vector<float> previous;
        bool saw_changed_output = false;
        for (int step = 0; step < 4; ++step) {
            inputs.values[0][step % inputs.values[0].size()] += 0.25f;
            if (step == 2) {
                // Sparse mutation at the same caller address, then an explicit
                // new owning snapshot. No sampled-content cache is trusted.
                inputs.values[1][weight_index] += 0.5f;
                reference_weights = Prepare(baseline, spec, inputs);
                prepared_weights = Prepare(optimized, spec, inputs);
            }
            Require(inputs.values[1].data() == source_address, "weight mutation moved storage");
            const auto binding = TensorBinding::Dense(
                inputs.values[0], inputs.spec.shape.m, inputs.spec.shape.d);
            const auto reference = baseline_module.RunRows(binding, reference_weights);
            const auto actual = optimized_module.RunRows(binding, prepared_weights);
            BitEqual(actual, reference);
            if (!previous.empty() && actual != previous) saw_changed_output = true;
            previous = actual;
        }
        Require(saw_changed_output, "activation/weight test did not change the output");
        const auto stats = optimized.stats();
        const auto aligned_weight = (inputs.values[1].size() * sizeof(float) + 63u) & ~std::size_t(63u);
        const bool resident = options.weight_budget >= 3 * aligned_weight;
        Require(stats.ffn_weight_uploads_avoided == (resident ? 6 : 0) &&
                stats.weight_resident_peak_bytes <= options.weight_budget,
                "replacement/reset residency evidence differs");
        Require(stats.calls_completed == 4 && stats.ffn_weight_readbacks_skipped == 12 &&
                stats.ffn_weight_readback_bytes_saved ==
                    4 * 3 * inputs.values[1].size() * sizeof(float) &&
                stats.failed_dispatches == 0 && stats.observer_errors == 0,
                "incomplete readback or context-reset evidence");
    }
    Require(optimized.stats().weight_resident_bytes == 0, "released snapshots remained resident");
}
} // namespace

int main(int argc, char **argv) {
    try {
        CheckAliases();
        JSON report{{"status", "passed"}, {"alias_checks", 9},
                    {"lifecycle_calls_per_policy", argc > 1 ? 8 : 0}};
        if (argc > 1) {
            const auto options = ParseFFNOptions(argc, argv, true);
            CheckLifecycle(options);
            WriteNewJSON(options.output, report);
        }
        std::cout << report.dump() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
