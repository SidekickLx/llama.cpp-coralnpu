// SPDX-License-Identifier: MIT
#pragma once
#include "runtime/weight_readback_backend.h"
#include <vector>

namespace coral::runtime::detail {
struct ResidencyBindingPlan {
    std::array<std::uint32_t, IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT> addresses{};
    std::array<bool, IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT> upload{}, defer_readback{};
    std::uint64_t hits = 0, saved_bytes = 0;
};

// Device-owned, synchronous cache. IDs are monotonically assigned snapshot
// generations, never host addresses or content samples. One allocation groups
// gate/up/down so a cyclic layer scan can pin one layer and rotate others.
class WeightResidency {
  public:
    WeightResidency(RuntimeStats &stats, DeviceOptions options);
    std::uint64_t NewIdentity();
    void Release(std::uint64_t identity) noexcept;
    void Clear() noexcept;
    ResidencyBindingPlan Plan(std::uint64_t identity, std::uint32_t layout,
                              const std::array<WeightSpan, 3> &weights,
                              const iree_hal_executable_dispatch_state_v0_t &state,
                              const bool *writable, std::uint32_t ddr_begin, std::uint32_t ddr_end);
    void Complete(const ResidencyBindingPlan &plan) noexcept;

  private:
    struct Entry {
        std::uint64_t identity, use;
        std::uint32_t layout, address;
        std::size_t bytes;
        std::array<std::size_t, 3> lengths;
        std::array<std::uint32_t, 3> offsets;
        std::array<bool, 3> valid{};
        bool pinned = false;
    };
    bool FindSpace(std::size_t bytes, std::uint32_t begin, std::uint32_t end,
                   std::uint32_t &address) const;
    void Erase(std::size_t index, bool invalidation) noexcept;
    void Record(const char *reason, std::uint64_t identity) noexcept;
    RuntimeStats &stats_;
    DeviceOptions options_;
    std::uint64_t owner_id_ = 0, next_identity_ = 0, clock_ = 0;
    std::vector<Entry> entries_;
};

iree_status_t IssueResidentDispatch(coralnpu_simulator_t *sim, iree_const_byte_span_t image,
                                    const iree_hal_executable_dispatch_state_v0_t *state,
                                    const bool *writable, iree_host_size_t ordinal,
                                    iree_host_size_t local_size,
                                    const iree_hal_coralnpu_run_hooks_t *hooks,
                                    WeightResidency &residency, std::uint64_t identity,
                                    std::uint32_t layout, const std::array<WeightSpan, 3> &weights,
                                    IntermediateResidency *intermediates);
} // namespace coral::runtime::detail
