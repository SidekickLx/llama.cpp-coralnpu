// SPDX-License-Identifier: MIT
#include "weight_residency.h"
#include "memory_trace.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace coral::runtime::detail {
namespace {
std::uint64_t next_owner_id = 0; // Single-host-thread runtime contract.
std::size_t Aligned(std::size_t size) {
    if (size > std::numeric_limits<std::uint32_t>::max() - 63u)
        throw std::length_error("weight or staging range exceeds device address space");
    return (size + 63u) & ~std::size_t(63u);
}
} // namespace
WeightResidency::WeightResidency(RuntimeStats &stats, DeviceOptions options)
    : stats_(stats), options_(options) {
    owner_id_ = ++next_owner_id;
    if (options.weight_residency_budget_bytes > (1ull << 30))
        throw std::invalid_argument("weight budget exceeds the 1 GiB simulator DDR window");
}
std::uint64_t WeightResidency::NewIdentity() {
    if (next_identity_ == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("weight generation exhausted");
    return ++next_identity_;
}
void WeightResidency::Record(const char *reason, std::uint64_t identity) noexcept {
    memory::Residency(reason, owner_id_, identity, stats_.weight_resident_bytes,
                      stats_.weight_resident_peak_bytes, options_.weight_residency_budget_bytes);
}
void WeightResidency::Erase(std::size_t index, bool invalidation) noexcept {
    const auto id = entries_[index].identity;
    stats_.weight_resident_bytes -= entries_[index].bytes;
    entries_.erase(entries_.begin() + index);
    if (invalidation)
        ++stats_.weight_residency_invalidations;
    else
        ++stats_.weight_residency_evictions;
    Record(invalidation ? "invalidate" : "evict", id);
}
void WeightResidency::Release(std::uint64_t identity) noexcept {
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].identity == identity) {
            Erase(i, true);
            return;
        }
    }
}
void WeightResidency::Clear() noexcept {
    while (!entries_.empty())
        Erase(entries_.size() - 1, true);
}
bool WeightResidency::FindSpace(std::size_t bytes, std::uint32_t begin, std::uint32_t end,
                                std::uint32_t &address) const {
    // Search holes from high DDR downward. No live allocation is relocated.
    std::uint64_t cursor = end;
    for (;;) {
        if (cursor < bytes || cursor - bytes < begin)
            return false;
        const auto candidate = (cursor - bytes) & ~63ull;
        if (candidate < begin)
            return false;
        bool overlap = false;
        for (const auto &entry : entries_) {
            if (candidate < std::uint64_t(entry.address) + entry.bytes && entry.address < cursor) {
                cursor = entry.address;
                overlap = true;
                break;
            }
        }
        if (!overlap) {
            address = static_cast<std::uint32_t>(candidate);
            return true;
        }
    }
}
ResidencyBindingPlan WeightResidency::Plan(std::uint64_t identity, std::uint32_t layout,
                                           const std::array<WeightSpan, 3> &weights,
                                           const iree_hal_executable_dispatch_state_v0_t &state,
                                           const bool *writable, std::uint32_t begin,
                                           std::uint32_t end) {
    if (begin >= end || state.binding_count > IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT)
        throw std::invalid_argument("invalid dispatch memory window");
    // Reserve the all-streaming footprint first, including immutable weights.
    std::uint64_t staging_end = begin;
    for (std::uint32_t i = 0; i < state.binding_count; ++i) {
        bool alias = false;
        for (std::uint32_t j = 0; j < i; ++j)
            if (state.binding_ptrs[j] == state.binding_ptrs[i] &&
                state.binding_lengths[j] >= state.binding_lengths[i])
                alias = true;
        if (!alias)
            staging_end += Aligned(state.binding_lengths[i]);
    }
    if (staging_end > end)
        throw std::length_error("dispatch staging exceeds simulator DDR");
    // Staging wins over residency, including pinned entries.
    for (std::size_t i = entries_.size(); i > 0; --i)
        if (entries_[i - 1].address < staging_end)
            Erase(i - 1, false);

    Entry *current = nullptr;
    for (auto &entry : entries_)
        if (entry.identity == identity)
            current = &entry;
    if (current) {
        if (current->layout != layout)
            throw std::invalid_argument("weight identity changed layout");
        for (std::size_t i = 0; i < 3; ++i)
            if (current->lengths[i] != weights[i].bytes)
                throw std::invalid_argument("weight identity changed shape");
        current->use = ++clock_;
    } else if (identity) {
        Entry candidate{};
        candidate.identity = identity;
        candidate.layout = layout;
        candidate.use = ++clock_;
        for (std::size_t i = 0; i < 3; ++i) {
            candidate.offsets[i] = candidate.bytes;
            candidate.lengths[i] = weights[i].bytes;
            candidate.bytes += Aligned(weights[i].bytes);
        }
        if (candidate.bytes && candidate.bytes <= options_.weight_residency_budget_bytes &&
            candidate.bytes <= end - staging_end) {
            for (;;) {
                const bool room = stats_.weight_resident_bytes + candidate.bytes <=
                                  options_.weight_residency_budget_bytes;
                if (room && entries_.size() < 2048 &&
                    FindSpace(candidate.bytes, staging_end, end, candidate.address)) {
                    bool has_pin = false;
                    for (const auto &entry : entries_)
                        has_pin |= entry.pinned;
                    candidate.pinned =
                        options_.weight_residency_policy == WeightResidencyPolicy::PinFirst &&
                        !has_pin;
                    entries_.push_back(candidate);
                    current = &entries_.back();
                    stats_.weight_resident_bytes += candidate.bytes;
                    stats_.weight_resident_peak_bytes =
                        std::max(stats_.weight_resident_peak_bytes, stats_.weight_resident_bytes);
                    Record("admit", identity);
                    break;
                }
                std::size_t victim = entries_.size();
                for (std::size_t i = 0; i < entries_.size(); ++i) {
                    if (!entries_[i].pinned &&
                        (victim == entries_.size() || entries_[i].use < entries_[victim].use))
                        victim = i;
                }
                if (victim == entries_.size())
                    break;
                Erase(victim, false);
            }
        }
    }

    ResidencyBindingPlan plan;
    std::uint64_t cursor = begin;
    for (std::uint32_t i = 0; i < state.binding_count; ++i) {
        for (std::uint32_t j = 0; j < i; ++j) {
            if (state.binding_ptrs[j] == state.binding_ptrs[i] &&
                state.binding_lengths[j] >= state.binding_lengths[i]) {
                plan.addresses[i] = plan.addresses[j];
                break;
            }
        }
        if (plan.addresses[i])
            continue;
        // Only whole snapshots reuse persistent entries. Subranges stream.
        if (current && !writable[i]) {
            for (std::size_t role = 0; role < 3; ++role) {
                if (state.binding_ptrs[i] != weights[role].data ||
                    state.binding_lengths[i] != weights[role].bytes)
                    continue;
                plan.addresses[i] = current->address + current->offsets[role];
                plan.upload[i] = !current->valid[role];
                if (current->valid[role]) {
                    ++plan.hits;
                    plan.saved_bytes += weights[role].bytes;
                }
                current->valid[role] = true;
                break;
            }
        }
        if (!plan.addresses[i]) {
            plan.addresses[i] = cursor;
            cursor += Aligned(state.binding_lengths[i]);
            plan.upload[i] = state.binding_lengths[i] != 0;
        }
    }
    return plan;
}
void WeightResidency::Complete(const ResidencyBindingPlan &plan) noexcept {
    stats_.ffn_weight_uploads_avoided += plan.hits;
    stats_.ffn_weight_upload_bytes_saved += plan.saved_bytes;
}
} // namespace coral::runtime::detail
