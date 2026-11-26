// SPDX-License-Identifier: MIT
#include "runtime/ffn_runtime.h"
#include "runtime/host_buffer_pool.h"
#include "support/ffn_io.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <utility>

using namespace coral::runtime;
using namespace coral::validation;
namespace {
bool IsZero(float value);
void CheckPool() {
    // Preserve the previously published three-field aggregate configuration.
    const DeviceOptions previous_options{false, 0, WeightResidencyPolicy::PinFirst};
    Require(previous_options.host_buffer_pool_bytes == 0 && !previous_options.hal_buffer_cache,
            "legacy device configuration enabled pools");
    auto pool = std::make_shared<detail::HostBufferPool>(256);
    auto first = pool->Acquire(64, "test_allocate", "test_reuse");
    std::fill(first.data(), first.data() + first.size(), 42.0f);
    auto second = pool->Acquire(64, "test_allocate", "test_reuse");
    Require(first.data() != second.data(), "live results alias");
    Require(first.data()[0] == 42.0f, "second lease overwrote first");
    second = {};
    auto smaller = pool->Acquire(8, "test_allocate", "test_reuse");
    Require(std::all_of(smaller.data(), smaller.data() + smaller.size(), IsZero),
            "reused output has stale values");
    smaller = {};
    auto full = pool->Acquire(64, "test_allocate", "test_reuse");
    Require(std::all_of(full.data(), full.data() + full.size(), IsZero), "tail was not zeroed");
    full.Crop(8);
    auto vector = std::move(full).TakeVector();
    Require(vector.size() == 8 && pool->stats().detached == 1, "legacy ownership transfer failed");
    auto stats = pool->stats();
    Require(stats.allocations == 2 && stats.reuses == 2 && stats.leased_bytes == 256,
            "lease accounting differs");
    first = {};
    Require(pool->stats().idle_bytes <= 256, "idle byte budget exceeded");
    auto too_large = pool->Acquire(128, "test_allocate", "test_reuse");
    too_large = {};
    Require(pool->stats().idle_bytes <= 256, "oversized return escaped limit");
    auto survivor = pool->Acquire(16, "test_allocate", "test_reuse");
    survivor.data()[0] = 7.0f;
    pool->Close();
    bool rejected = false;
    try {
        pool->Acquire(1, "test_allocate", "test_reuse");
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    Require(rejected && pool->stats().idle_bytes == 0, "closed pool reused storage");
    std::weak_ptr<detail::HostBufferPool> weak = pool;
    pool.reset();
    Require(survivor.data()[0] == 7.0f && !weak.expired(), "lease lost its owner");
    survivor = {};
    Require(weak.expired(), "late release leaked its pool");

    auto disabled = std::make_shared<detail::HostBufferPool>(0);
    disabled->Acquire(16, "test_allocate", "test_reuse");
    Require(disabled->stats().idle_bytes == 0, "disabled pool retained a vector");
}
bool IsZero(float value) {
    return value == 0.0f;
}
void Equal(const TensorResult &actual, const std::vector<float> &expected) {
    Require(actual.size() == expected.size() &&
                std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
            "leased output changed at byte level");
}
PreparedFFNWeights Prepare(const DeviceContext &device, const FFNInputs &inputs,
                           const coral::contracts::FFNCompileSpec &spec) {
    const auto &s = spec.shape;
    return PreparedFFNWeights(device, spec, TensorBinding::Dense(inputs.values[1], s.f, s.d),
                              TensorBinding::Dense(inputs.values[2], s.f, s.d),
                              TensorBinding::Dense(inputs.values[3], s.d, s.f));
}
void CheckRuntime(const FFNRunnerOptions &options) {
    auto inputs = ReadFFNInputs(options.inputs.front());
    auto spec = inputs.spec;
    spec.weight_layout = options.weight_layout;
    if (options.capacity_m)
        spec.shape.m = options.capacity_m;
    DeviceOptions settings;
    settings.host_buffer_pool_bytes = 8192;
    settings.hal_buffer_cache = true;
    settings.skip_ffn_weight_readback = options.skip_weight_readback;
    settings.weight_residency_budget_bytes = options.weight_budget;
    settings.intermediate_residency_budget_bytes = options.intermediate_budget;
    auto pooled = std::make_unique<DeviceContext>(settings);
    DeviceContext reference;
    std::vector<TensorResult> held;
    std::vector<std::vector<float>> expected_held;
    const auto capacity = static_cast<std::size_t>(spec.shape.m);
    const auto width = static_cast<std::size_t>(spec.shape.d);
    for (int generation = 0; generation < 2; ++generation) {
        if (generation) {
            pooled->Reset();
            reference.Reset();
            inputs.values[1][17 % inputs.values[1].size()] += 0.25f;
        }
        FFNModule module(*pooled, options.artifact, spec);
        FFNModule baseline(reference, options.artifact, spec);
        auto weights = Prepare(*pooled, inputs, spec);
        auto baseline_weights = Prepare(reference, inputs, spec);
        for (std::size_t step = 0; step < 8; ++step) {
            const std::size_t rows =
                step % 2 ? 1 : (step == 2 ? std::max<std::size_t>(1, capacity - 1) : capacity);
            std::vector<float> activation(rows * width);
            for (std::size_t i = 0; i < activation.size(); ++i)
                activation[i] =
                    inputs.values[0][i % inputs.values[0].size()] + 0.01f * (step + generation);
            const auto binding = TensorBinding::Dense(activation, rows, width);
            auto expected = baseline.RunRows(binding, baseline_weights);
            auto output = module.RunRowsLeased(binding, weights);
            Equal(output, expected);
            if (step == 0 || step == 2) {
                held.push_back(std::move(output));
                expected_held.push_back(expected);
            }
            for (std::size_t i = 0; i < held.size(); ++i)
                Equal(held[i], expected_held[i]);
        }
        const auto before = pooled->stats();
        Require(before.host_pool.reuses > 0 && before.host_pool.idle_peak_bytes <= 8192,
                "pool did not reuse storage within its idle limit");
        auto invalid = TensorBinding::Dense(inputs.values[0], inputs.spec.shape.m, width);
        invalid.rows = capacity + 1;
        bool rejected = false;
        try {
            module.RunRowsLeased(invalid, weights);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        Require(rejected && pooled->stats().calls_attempted == before.calls_attempted,
                "invalid binding reached execution");
        const auto binding = TensorBinding::Dense(inputs.values[0], inputs.spec.shape.m, width);
        auto legacy = module.RunRows(binding, weights);
        const auto saved = legacy;
        module.RunRowsLeased(binding, weights);
        Require(legacy == saved, "pool overwrote a legacy owning vector");
    }
    pooled.reset(); // Results must outlive modules, snapshots and device owner.
    for (std::size_t i = 0; i < held.size(); ++i)
        Equal(held[i], expected_held[i]);
    held.clear();
}
} // namespace
int main(int argc, char **argv) {
    try {
        CheckPool();
        JSON result{{"status", "passed"},
                    {"lease_lifecycle", true},
                    {"runtime_generations", argc > 1 ? 2 : 0}};
        if (argc > 1) {
            auto options = ParseFFNOptions(argc, argv, true);
            CheckRuntime(options);
            WriteNewJSON(options.output, result);
        }
        std::cout << result.dump() << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
