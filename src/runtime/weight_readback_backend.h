// SPDX-License-Identifier: MIT
#pragma once
#include "iree/hal/buffer.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include "runtime/matmul_runtime.h"
#include "runtime/sim/simulator_backend.h"

namespace coral::runtime::detail {
class WeightResidency;
struct WeightSpan {
    const void *data = nullptr;
    std::size_t bytes = 0;
};
class IntermediateResidency;

struct ReadbackPlan {
    std::uint64_t bindings = 0;
    std::uint64_t bytes = 0;
};
// Validate actual dispatch access flags and host byte ranges before execution.
// Weight snapshots are admitted only by the validated FFN call boundary.
iree_status_t ValidateWeightReadbacks(
    const std::array<WeightSpan, 3> &weights,
    const iree_hal_executable_dispatch_state_v0_t &dispatch,
    const bool *writable, ReadbackPlan *plan);

// An execution backend using upstream MPACT/ELF/dispatch APIs. It owns its
// simulator. Zero budget retains no weights; positive budgets use explicit
// snapshot generations and a device-owned address planner.
// Like DeviceContext, this object and all upstream simulator calls are confined
// to one host thread. No diagnostic link wrappers are needed for the policy.
class WeightReadbackBackend {
  public:
    WeightReadbackBackend(RuntimeStats &stats, DeviceOptions options,
                          std::shared_ptr<IntermediateResidency> intermediates = {});
    ~WeightReadbackBackend();
    WeightReadbackBackend(const WeightReadbackBackend &) = delete;
    WeightReadbackBackend &operator=(const WeightReadbackBackend &) = delete;
    iree_hal_coralnpu_exec_backend_t Make();
    std::uint64_t NewIdentity();
    void Release(std::uint64_t identity) noexcept;
    void Invalidate() noexcept;
    void BeginFFN(const std::array<WeightSpan, 3> &weights,
                  std::uint64_t identity, std::uint32_t layout);
    void EndFFN() noexcept;
    iree_status_t SynchronizeOutput(iree_hal_buffer_t *buffer, std::size_t bytes);
  private:
    static iree_status_t Dispatch(
        void *self, iree_const_byte_span_t image,
        const iree_hal_executable_dispatch_state_v0_t *state, const bool *writable,
        iree_host_size_t ordinal, iree_host_size_t local_memory,
        const iree_hal_coralnpu_run_hooks_t *hooks);
    std::shared_ptr<IntermediateResidency> intermediates_;
    RuntimeStats &stats_;
    DeviceOptions options_;
    std::unique_ptr<WeightResidency> residency_;
    std::uint64_t identity_ = 0;
    std::uint32_t layout_ = 0;
    coralnpu_simulator_t *simulator_ = nullptr;
    std::array<WeightSpan, 3> weights_{};
    bool active_ = false;
};
} // namespace coral::runtime::detail
