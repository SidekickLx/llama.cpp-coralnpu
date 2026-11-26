// SPDX-License-Identifier: MIT
#pragma once
#include "runtime/weight_residency.h"
#include "iree/hal/api.h"
#include "iree/vm/api.h"
#include <memory>
#include <vector>

namespace coral::runtime::detail {
// This is a coherence contract for the pinned compiler, not a VMFB security
// sandbox. Unknown imports fail closed before module initialization.
bool IsIntermediateSafeImport(iree_string_view_t name) noexcept;
iree_status_t ValidateIntermediateImports(iree_vm_module_t *module);

class IntermediateResidency {
  public:
    IntermediateResidency(RuntimeStats &stats, std::size_t budget);
    ~IntermediateResidency();
    IntermediateResidency(const IntermediateResidency &) = delete;
    IntermediateResidency &operator=(const IntermediateResidency &) = delete;
    void Begin();
    void End() noexcept;
    bool active() const noexcept { return active_; }
    std::size_t budget() const noexcept { return budget_; }
    // Called only for VM allocation requests, never for explicit inputs.
    iree_status_t Track(iree_hal_buffer_t *buffer) noexcept;
    void Prepare(coralnpu_simulator_t *sim,
                 const iree_hal_executable_dispatch_state_v0_t &state,
                 const bool *writable, std::uint32_t base, ResidencyBindingPlan &plan);
    void Complete() noexcept;
    iree_status_t SynchronizeOutput(coralnpu_simulator_t *sim, iree_hal_buffer_t *buffer,
                                    std::size_t bytes);
  private:
    struct Range { std::size_t begin, end; };
    struct Entry {
        iree_hal_buffer_t *buffer = nullptr;
        iree_hal_buffer_mapping_t mapping{};
        std::size_t offset = 0, reserved = 0;
        std::vector<Range> valid, seen;
    };
    static std::vector<Range> Missing(Range range, const std::vector<Range> &covered);
    static void Add(std::vector<Range> &ranges, Range range);
    Entry *Find(const void *data, std::size_t bytes, std::size_t &offset);
    RuntimeStats &stats_;
    const std::size_t budget_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::size_t used_ = 0;
    std::uint32_t base_ = 0;
    std::uint64_t uploaded_ = 0, saved_ = 0, deferred_ = 0;
    bool active_ = false;
};

iree_hal_allocator_t *CreateIntermediateAllocator(
    iree_hal_allocator_t *backing, std::shared_ptr<IntermediateResidency> scope);
} // namespace coral::runtime::detail
