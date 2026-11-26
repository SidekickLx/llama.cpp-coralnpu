// SPDX-License-Identifier: MIT
#include "weight_readback_backend.h"
#include "weight_residency.h"
#include "intermediate_residency.h"
#include "runtime/sim/simulator_inline.h"
#include <limits>
#include <stdexcept>

#ifdef CORAL_MEMORY_TRACE
namespace coral::runtime::memory {
void BeginDispatch(coralnpu_simulator_t *, const iree_hal_executable_dispatch_state_v0_t *,
                   const bool *, std::size_t) noexcept;
void EndDispatch(iree_status_t) noexcept;
}
#endif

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

WeightReadbackBackend::WeightReadbackBackend(RuntimeStats &stats, DeviceOptions options,
    std::shared_ptr<IntermediateResidency> intermediates)
    : intermediates_(std::move(intermediates)), stats_(stats), options_(options),
      residency_(std::make_unique<WeightResidency>(stats, options)) {}
std::uint64_t WeightReadbackBackend::NewIdentity() { return residency_->NewIdentity(); }
void WeightReadbackBackend::Release(std::uint64_t identity) noexcept { residency_->Release(identity); }
void WeightReadbackBackend::Invalidate() noexcept {
    residency_->Clear();
    if (intermediates_) intermediates_->End();
}
iree_status_t WeightReadbackBackend::SynchronizeOutput(iree_hal_buffer_t *buffer, std::size_t bytes) {
    if (!intermediates_) return iree_ok_status();
    return intermediates_->SynchronizeOutput(simulator_, buffer, bytes);
}
WeightReadbackBackend::~WeightReadbackBackend() {
    residency_->Clear();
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
void WeightReadbackBackend::BeginFFN(const std::array<WeightSpan, 3> &weights,
                                      std::uint64_t identity, std::uint32_t layout) {
    if (active_) throw std::logic_error("nested FFN weight policy scope");
    if (intermediates_) intermediates_->Begin();
    weights_ = weights;
    identity_ = identity;
    layout_ = layout;
    active_ = true;
}
void WeightReadbackBackend::EndFFN() noexcept {
    if (intermediates_) intermediates_->End();
    weights_ = {};
    identity_ = 0;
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
        const auto validation = ValidateWeightReadbacks(backend.weights_, *state, writable, &plan);
        if (!iree_status_is_ok(validation)) {
            backend.residency_->Clear();
            return validation;
        }
    }
    if (!backend.simulator_) {
        backend.simulator_ = coralnpu_simulator_mpact_create();
        if (!backend.simulator_) {
            return iree_make_status(IREE_STATUS_UNAVAILABLE, "cannot create owned MPACT simulator");
        }
    }
    iree_status_t status;
    if (backend.options_.weight_residency_budget_bytes || backend.intermediates_) {
#ifdef CORAL_MEMORY_TRACE
        memory::BeginDispatch(backend.simulator_, state, writable, ordinal);
#endif
        try {
            status = IssueResidentDispatch(backend.simulator_, image, state, writable, ordinal,
                local_memory, hooks, *backend.residency_, backend.identity_, backend.layout_,
                backend.weights_, backend.intermediates_.get());
        } catch (const std::exception &error) {
            status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "%s", error.what());
        } catch (...) {
            status = iree_make_status(IREE_STATUS_INTERNAL, "unknown residency failure");
        }
        if (!iree_status_is_ok(status)) backend.residency_->Clear();
#ifdef CORAL_MEMORY_TRACE
        memory::EndDispatch(status);
#endif
    } else {
        // Readback-only gate: never retain upstream's sampled hash cache.
        iree_hal_simulator_inline_forget(backend.simulator_);
        status = iree_hal_simulator_issue_dispatch_inline(
            backend.simulator_, image, state, writable, ordinal, local_memory, hooks);
        iree_hal_simulator_inline_forget(backend.simulator_);
    }
    if (iree_status_is_ok(status)) {
        backend.stats_.ffn_weight_readbacks_skipped += plan.bindings;
        backend.stats_.ffn_weight_readback_bytes_saved += plan.bytes;
    }
    return status;
}
} // namespace coral::runtime::detail
