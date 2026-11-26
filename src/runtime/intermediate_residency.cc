// SPDX-License-Identifier: MIT
#include "intermediate_residency.h"
#include "memory_trace.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace coral::runtime::detail {
bool IsIntermediateSafeImport(iree_string_view_t name) noexcept {
    // These pinned HAL services manipulate references, metadata, synchronization
    // and direct numerical dispatches. None reads or writes tensor payloads on
    // the host. In particular, dispatch.indirect and queue.copy are not allowed.
    static constexpr const char *allowed[] = {
        "hal.buffer.assert", "hal.buffer_view.assert", "hal.buffer_view.buffer",
        "hal.buffer_view.create", "hal.buffer.subspan",
        "hal.command_buffer.create", "hal.command_buffer.dispatch",
        "hal.command_buffer.execution_barrier", "hal.command_buffer.finalize",
        "hal.device.allocator", "hal.device.query.i64", "hal.device.queue.alloca",
        "hal.device.queue.dealloca", "hal.device.queue.execute",
        "hal.device.queue.execute.indirect", "hal.devices.count", "hal.devices.get",
        "hal.executable.create", "hal.executable.lookup.function",
        "hal.fence.await", "hal.fence.create", "hal.fence.join"
    };
    // queue.execute.indirect resolves a binding table, not device-computed
    // workgroup counts. It does not read tensor contents.
    for (const auto *candidate : allowed)
        if (iree_string_view_equal(name, iree_make_cstring_view(candidate))) return true;
    return false;
}
iree_status_t ValidateIntermediateImports(iree_vm_module_t *module) {
    const auto count = iree_vm_module_signature(module).import_function_count;
    for (iree_host_size_t i = 0; i < count; ++i) {
        iree_vm_function_t function{};
        IREE_RETURN_IF_ERROR(iree_vm_module_lookup_function_by_ordinal(
            module, IREE_VM_FUNCTION_LINKAGE_IMPORT, i, &function));
        const auto name = iree_vm_function_name(&function);
        if (!IsIntermediateSafeImport(name))
            return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                "FFN intermediate residency rejects import: %.*s", (int)name.size, name.data);
    }
    return iree_ok_status();
}

IntermediateResidency::IntermediateResidency(RuntimeStats &stats, std::size_t budget)
    : stats_(stats), budget_(budget & ~std::size_t(63)) {
    if (budget > (128u << 20))
        throw std::invalid_argument("intermediate budget exceeds 128 MiB");
}
IntermediateResidency::~IntermediateResidency() { End(); }
void IntermediateResidency::Begin() {
    if (active_) throw std::logic_error("nested FFN intermediate scope");
    if (!entries_.empty()) throw std::logic_error("retained buffers outside FFN scope");
    active_ = true;
    ++stats_.intermediate_scopes;
}
void IntermediateResidency::End() noexcept {
    // Discard private dirty data before releasing mappings and references. No
    // later invocation is allowed to observe these DDR contents as valid.
    active_ = false;
    for (auto &entry : entries_) {
        iree_status_ignore(iree_hal_buffer_unmap_range(&entry->mapping));
        iree_hal_buffer_release(entry->buffer);
    }
    entries_.clear();
    used_ = 0;
    base_ = 0;
    stats_.intermediate_resident_bytes = 0;
}
iree_status_t IntermediateResidency::Track(iree_hal_buffer_t *buffer) noexcept {
    if (!active_) return iree_ok_status();
    const auto bytes = iree_hal_buffer_byte_length(buffer);
    if (!bytes || bytes > budget_ - used_ || entries_.size() >= 1024) {
        ++stats_.intermediate_budget_misses;
        return iree_ok_status();
    }
    const auto aligned = (static_cast<std::size_t>(bytes) + 63) & ~std::size_t(63);
    if (aligned > budget_ - used_) {
        ++stats_.intermediate_budget_misses;
        return iree_ok_status();
    }
    try {
        auto entry = std::make_unique<Entry>();
        // Reserve vector capacity before acquiring mapping/reference ownership.
        entries_.reserve(entries_.size() + 1);
        IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
            IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
            0, bytes, &entry->mapping));
        entry->buffer = buffer;
        iree_hal_buffer_retain(buffer);
        entry->offset = used_;
        entry->reserved = aligned;
        entries_.push_back(std::move(entry));
        used_ += aligned;
        ++stats_.intermediate_allocations_admitted;
        stats_.intermediate_resident_bytes = used_;
        stats_.intermediate_resident_peak_bytes =
            std::max<std::uint64_t>(stats_.intermediate_resident_peak_bytes, used_);
        return iree_ok_status();
    } catch (...) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "cannot retain FFN intermediate allocation");
    }
}
std::vector<IntermediateResidency::Range> IntermediateResidency::Missing(
    Range range, const std::vector<Range> &covered) {
    std::vector<Range> result;
    for (const auto &existing : covered) {
        if (existing.end <= range.begin) continue;
        if (existing.begin >= range.end) break;
        if (existing.begin > range.begin) result.push_back({range.begin, existing.begin});
        range.begin = std::max(range.begin, existing.end);
        if (range.begin >= range.end) return result;
    }
    if (range.begin < range.end) result.push_back(range);
    return result;
}
void IntermediateResidency::Add(std::vector<Range> &ranges, Range range) {
    auto position = ranges.begin();
    while (position != ranges.end() && position->end < range.begin) ++position;
    while (position != ranges.end() && position->begin <= range.end) {
        range.begin = std::min(range.begin, position->begin);
        range.end = std::max(range.end, position->end);
        position = ranges.erase(position);
    }
    ranges.insert(position, range);
}
IntermediateResidency::Entry *IntermediateResidency::Find(
    const void *data, std::size_t bytes, std::size_t &offset) {
    const auto start = reinterpret_cast<std::uintptr_t>(data);
    if (!data || bytes > std::numeric_limits<std::uintptr_t>::max() - start)
        throw std::invalid_argument("invalid intermediate binding range");
    for (auto &entry : entries_) {
        const auto begin = reinterpret_cast<std::uintptr_t>(entry->mapping.contents.data);
        const auto size = entry->mapping.contents.data_length;
        if (start < begin + size && begin < start + bytes) {
            if (start < begin || bytes > size - (start - begin))
                throw std::invalid_argument("binding crosses retained allocation boundary");
            offset = start - begin;
            return entry.get();
        }
    }
    return nullptr;
}
void IntermediateResidency::Prepare(
    coralnpu_simulator_t *sim, const iree_hal_executable_dispatch_state_v0_t &state,
    const bool *writable, std::uint32_t base, ResidencyBindingPlan &plan) {
    uploaded_ = saved_ = deferred_ = 0;
    if (!active_) return;
    if (base_ && base_ != base) throw std::logic_error("intermediate DDR window moved");
    base_ = base;
    for (auto &entry : entries_) entry->seen.clear();
    for (std::size_t i = 0; i < state.binding_count; ++i) {
        std::size_t offset = 0;
        auto *entry = Find(state.binding_ptrs[i], state.binding_lengths[i], offset);
        if (!entry) continue;
        if (!writable[i]) throw std::invalid_argument("VM intermediate marked immutable");
        plan.addresses[i] = base + entry->offset + offset;
        plan.upload[i] = false;
        plan.defer_readback[i] = true;
        const Range range{offset, offset + state.binding_lengths[i]};
        // Count a union of ranges per dispatch, including overlapping aliases.
        for (const auto &part : Missing(range, entry->seen)) {
            std::size_t uploaded = 0;
            for (const auto &gap : Missing(part, entry->valid)) {
                const auto length = gap.end - gap.begin;
                coralnpu_simulator_write_mem(sim, base + entry->offset + gap.begin,
                    entry->mapping.contents.data + gap.begin, length);
                uploaded += length;
            }
            deferred_ += part.end - part.begin;
            uploaded_ += uploaded;
            saved_ += part.end - part.begin - uploaded;
        }
        Add(entry->seen, range);
        Add(entry->valid, range);
    }
}
void IntermediateResidency::Complete() noexcept {
    if (!active_) return;
    stats_.intermediate_upload_bytes += uploaded_;
    stats_.intermediate_upload_bytes_saved += saved_;
    stats_.intermediate_readback_bytes_deferred += deferred_;
}
iree_status_t IntermediateResidency::SynchronizeOutput(
    coralnpu_simulator_t *sim, iree_hal_buffer_t *buffer, std::size_t bytes) {
    if (!active_) return iree_ok_status();
    iree_hal_buffer_mapping_t mapping{};
    IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_WRITE, 0, bytes, &mapping));
    try {
        std::size_t offset = 0;
        auto *entry = Find(mapping.contents.data, bytes, offset);
        if (entry) {
            // Never expose an untouched or incompletely computed returned range.
            if (!base_ || !Missing({offset, offset + bytes}, entry->valid).empty())
                throw std::runtime_error("FFN output has no complete resident binding");
            memory::BeginOutputSync(mapping.contents.data, bytes);
            coralnpu_simulator_read_mem(sim, base_ + entry->offset + offset,
                                        mapping.contents.data, bytes);
            memory::EndOutputSync();
            stats_.intermediate_output_sync_bytes += bytes;
        }
    } catch (...) {
        iree_status_ignore(iree_hal_buffer_unmap_range(&mapping));
        throw;
    }
    return iree_hal_buffer_unmap_range(&mapping);
}
} // namespace coral::runtime::detail
