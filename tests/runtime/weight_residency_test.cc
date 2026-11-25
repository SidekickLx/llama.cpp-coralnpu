// SPDX-License-Identifier: MIT
#include "runtime/weight_residency.h"
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace coral::runtime;
using namespace coral::runtime::detail;

namespace {
void Require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Fixture {
    std::array<std::uint8_t, 512> data{};
    std::array<WeightSpan, 3> weights{
        {{data.data(), 64}, {data.data() + 64, 64}, {data.data() + 128, 64}}};
    std::array<void *, 5> ptrs{data.data(), data.data() + 64, data.data() + 128, data.data() + 192,
                               data.data() + 256};
    std::array<std::size_t, 5> lengths{64, 64, 64, 64, 64};
    std::array<bool, 5> writable{false, false, false, true, true};
    iree_hal_executable_dispatch_state_v0_t state{};
    Fixture() {
        state.binding_count = 5;
        state.binding_ptrs = ptrs.data();
        state.binding_lengths = lengths.data();
    }
    ResidencyBindingPlan Plan(WeightResidency &cache, std::uint64_t id,
                              std::uint32_t end = 0x10000) {
        return cache.Plan(id, 0, weights, state, writable.data(), 0x1000, end);
    }
};
void CheckScan(std::size_t budget, WeightResidencyPolicy policy, std::uint64_t uploads) {
    RuntimeStats stats;
    DeviceOptions options;
    options.weight_residency_budget_bytes = budget;
    options.weight_residency_policy = policy;
    WeightResidency cache(stats, options);
    Fixture f;
    std::array<std::uint64_t, 5> ids{};
    for (auto &id : ids)
        id = cache.NewIdentity();
    std::uint64_t writes = 0;
    for (int round = 0; round < 4; ++round) {
        for (auto id : ids) {
            auto plan = f.Plan(cache, id);
            for (std::size_t i = 0; i < 3; ++i)
                writes += plan.upload[i];
            Require(plan.upload[3] && plan.upload[4], "activation/output must always upload");
            Require(stats.weight_resident_bytes <= budget, "budget exceeded");
            for (std::size_t i = 0; i < 5; ++i)
                for (std::size_t j = 0; j < i; ++j)
                    Require(plan.addresses[i] + 64 <= plan.addresses[j] ||
                                plan.addresses[j] + 64 <= plan.addresses[i],
                            "overlapping live ranges");
            cache.Complete(plan);
        }
    }
    Require(writes == uploads, "unexpected cyclic-scan upload count");
    Require(stats.ffn_weight_uploads_avoided == 60 - uploads, "hit counter differs from plan");
    for (auto id : ids)
        cache.Release(id);
    Require(stats.weight_resident_bytes == 0, "snapshot release leaked residency");
}
void CheckLifetimeAndPressure() {
    RuntimeStats stats;
    DeviceOptions options;
    options.weight_residency_budget_bytes = 384;
    WeightResidency cache(stats, options);
    Fixture f;
    auto id = cache.NewIdentity();
    auto cold = f.Plan(cache, id, 0x2000);
    cache.Complete(cold);
    auto warm = f.Plan(cache, id, 0x2000);
    Require(warm.hits == 3, "same snapshot did not hit");
    cache.Release(id);
    auto replacement = cache.NewIdentity();
    Require(replacement != id, "reused weight generation");
    auto replaced = f.Plan(cache, replacement, 0x2000);
    Require(replaced.hits == 0, "same host address reused retired data");
    bool rejected = false;
    try {
        cache.Plan(replacement, 1, f.weights, f.state, f.writable.data(), 0x1000, 0x2000);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    Require(rejected, "same identity changed layout");

    // A large unrelated dispatch must evict even a pinned layer.
    std::vector<std::uint8_t> scratch(4000);
    void *pointer = scratch.data();
    std::size_t length = scratch.size();
    bool writable = true;
    iree_hal_executable_dispatch_state_v0_t state{};
    state.binding_count = 1;
    state.binding_ptrs = &pointer;
    state.binding_lengths = &length;
    cache.Plan(0, 0, {}, state, &writable, 0x1000, 0x2000);
    Require(stats.weight_resident_bytes == 0 && stats.weight_residency_evictions > 0,
            "pinned cache obstructed dispatch staging");
    auto after_pressure = f.Plan(cache, replacement, 0x2000);
    Require(after_pressure.hits == 0, "evicted weights did not reupload");
    cache.Clear();
    Require(f.Plan(cache, replacement, 0x2000).hits == 0,
            "failure invalidation retained valid entries");
    cache.Clear();

    auto stable = cache.NewIdentity();
    f.Plan(cache, stable, 0x2000);
    auto changed = f.weights;
    changed[0].bytes = 32;
    rejected = false;
    try {
        cache.Plan(stable, 0, changed, f.state, f.writable.data(), 0x1000, 0x2000);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    Require(rejected, "same identity changed weight size");
    cache.Clear();
    RuntimeStats another_stats;
    WeightResidency another_owner(another_stats, options);
    auto other_id = another_owner.NewIdentity();
    Require(f.Plan(another_owner, other_id, 0x2000).hits == 0,
            "new device owner reused old residency");
    another_owner.Clear();

    length = 4097;
    rejected = false;
    try {
        cache.Plan(0, 0, {}, state, &writable, 0x1000, 0x2000);
    } catch (const std::length_error &) {
        rejected = true;
    }
    Require(rejected, "oversized staging accepted");
    f.lengths[0] = 32; // A subrange is streamed, never mistaken for a full snapshot.
    auto partial = f.Plan(cache, cache.NewIdentity(), 0x2000);
    Require(partial.upload[0], "partial snapshot not uploaded");
    cache.Clear();
}
} // namespace
int main() {
    try {
        CheckScan(0, WeightResidencyPolicy::PinFirst, 60);
        CheckScan(191, WeightResidencyPolicy::PinFirst, 60);
        CheckScan(192, WeightResidencyPolicy::PinFirst, 51);
        CheckScan(384, WeightResidencyPolicy::LRU, 60);
        CheckScan(384, WeightResidencyPolicy::PinFirst, 51);
        CheckScan(960, WeightResidencyPolicy::PinFirst, 15);
        CheckLifetimeAndPressure();
        RuntimeStats aligned_stats;
        DeviceOptions aligned_options;
        aligned_options.weight_residency_budget_bytes = 192;
        WeightResidency aligned_cache(aligned_stats, aligned_options);
        Fixture aligned;
        aligned.weights[0].bytes = aligned.lengths[0] = 32;
        aligned.weights[1].bytes = aligned.lengths[1] = 33;
        aligned.weights[2].bytes = aligned.lengths[2] = 1;
        aligned.Plan(aligned_cache, aligned_cache.NewIdentity());
        Require(aligned_stats.weight_resident_bytes == 192, "alignment padding escaped budget");
        aligned_cache.Clear();
        std::cout << "{\"status\":\"passed\",\"scan_cases\":6,\"lifetime_and_pressure\":true}\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
