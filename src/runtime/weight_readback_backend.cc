// SPDX-License-Identifier: MIT
#include "weight_readback_backend.h"
#include "runtime/sim/simulator_inline.h"
#include <limits>
#include <stdexcept>

namespace coral::runtime::detail {
namespace {
bool Valid(WeightSpan span) {
    return span.data && span.bytes &&
        span.bytes <= std::numeric_limits<std::uintptr_t>::max() -
                          reinterpret_cast<std::uintptr_t>(span.data);
}
bool Overlaps(WeightSpan left, WeightSpan right) {
    const auto a = reinterpret_cast<std::uintptr_t>(left.data);
    const auto b = reinterpret_cast<std::uintptr_t>(right.data);
    return a < b + right.bytes && b < a + left.bytes;
}
bool Contains(WeightSpan outer, WeightSpan inner) {
    const auto a = reinterpret_cast<std::uintptr_t>(outer.data);
    const auto b = reinterpret_cast<std::uintptr_t>(inner.data);
    return b >= a && b - a <= outer.bytes && inner.bytes <= outer.bytes - (b - a);
}
} // namespace

iree_status_t ValidateWeightReadbacks(
    const std::array<WeightSpan, 3> &weights,
    const iree_hal_executable_dispatch_state_v0_t &dispatch,
    const bool *writable, ReadbackPlan *plan) {
    *plan = {};
    if (!writable || !dispatch.binding_ptrs || !dispatch.binding_lengths ||
        dispatch.binding_count > IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid dispatch bindings");
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!Valid(weights[i])) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid FFN weight span");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (Overlaps(weights[i], weights[j])) {
                return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                        "FFN weight snapshots overlap");
            }
        }
    }
    std::array<bool, IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT> eligible{};
    for (std::size_t i = 0; i < dispatch.binding_count; ++i) {
        const WeightSpan binding{dispatch.binding_ptrs[i], dispatch.binding_lengths[i]};
        if (!Valid(binding)) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid dispatch byte range");
        }
        for (const auto &weight : weights) {
            if (!Overlaps(weight, binding)) continue;
            // Reject partial crossings too: a writable alias must not be
            // concealed by extending beyond a weight's declared range.
            if (!Contains(weight, binding) || writable[i]) {
                return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                        "FFN weight has a writable or crossing binding alias");
            }
            eligible[i] = true;
        }
        if (!writable[i] && !eligible[i]) {
            return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                    "read-only FFN binding is not an owning weight snapshot");
        }
    }
    // Match upstream's same-pointer/covering-length dispatch alias rule.
    // Two read-only references to the same range skip only one physical read.
    for (std::size_t i = 0; i < dispatch.binding_count; ++i) {
        if (!eligible[i]) continue;
        bool duplicate = false;
        for (std::size_t j = 0; j < i; ++j) {
            if (dispatch.binding_ptrs[j] == dispatch.binding_ptrs[i] &&
                dispatch.binding_lengths[j] >= dispatch.binding_lengths[i]) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            ++plan->bindings;
            plan->bytes += dispatch.binding_lengths[i];
        }
    }
    return iree_ok_status();
}

WeightReadbackBackend::~WeightReadbackBackend() {
    if (simulator_) {
        iree_hal_simulator_inline_forget(simulator_);
        coralnpu_simulator_destroy(simulator_);
    }
}
iree_hal_coralnpu_exec_backend_t WeightReadbackBackend::Make() {
    iree_hal_coralnpu_exec_backend_t backend{};
    backend.self = this;
    backend.name = IREE_SV("mpact");
    backend.dispatch = Dispatch;
    return backend;
}
void WeightReadbackBackend::BeginFFN(const std::array<WeightSpan, 3> &weights) {
    if (active_) throw std::logic_error("nested FFN weight policy scope");
    weights_ = weights;
    active_ = true;
}
void WeightReadbackBackend::EndFFN() noexcept {
    weights_ = {};
    active_ = false;
}
iree_status_t WeightReadbackBackend::Dispatch(
    void *self, iree_const_byte_span_t image,
    const iree_hal_executable_dispatch_state_v0_t *state, const bool *writable,
    iree_host_size_t ordinal, iree_host_size_t local_memory,
    const iree_hal_coralnpu_run_hooks_t *hooks) {
    auto &backend = *static_cast<WeightReadbackBackend *>(self);
    ReadbackPlan plan;
    if (backend.active_) {
        IREE_RETURN_IF_ERROR(ValidateWeightReadbacks(backend.weights_, *state, writable, &plan));
    }
    if (!backend.simulator_) {
        backend.simulator_ = coralnpu_simulator_mpact_create();
        if (!backend.simulator_) {
            return iree_make_status(IREE_STATUS_UNAVAILABLE, "cannot create owned MPACT simulator");
        }
    }
    // Upstream's read-only flag controls both readback and its sampled cache.
    // Forget before AND after dispatch to implement readback-only optimization:
    // every binding is freshly uploaded, with no retained DDR/cache identity.
    iree_hal_simulator_inline_forget(backend.simulator_);
    const auto status = iree_hal_simulator_issue_dispatch_inline(
        backend.simulator_, image, state, writable, ordinal, local_memory, hooks);
    iree_hal_simulator_inline_forget(backend.simulator_);
    if (iree_status_is_ok(status)) {
        backend.stats_.ffn_weight_readbacks_skipped += plan.bindings;
        backend.stats_.ffn_weight_readback_bytes_saved += plan.bytes;
    }
    return status;
}
} // namespace coral::runtime::detail
