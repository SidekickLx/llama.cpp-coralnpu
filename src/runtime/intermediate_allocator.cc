// SPDX-License-Identifier: MIT
#include "intermediate_residency.h"

namespace coral::runtime::detail {
namespace {
// A standard forwarding HAL allocator. Returned buffers retain their original
// backing allocator; this wrapper only adds scoped ownership for admitted data.
struct Allocator {
    iree_hal_resource_t resource;
    iree_hal_allocator_t *backing;
    std::shared_ptr<IntermediateResidency> scope;
    static Allocator &Get(iree_hal_allocator_t *value) {
        return *reinterpret_cast<Allocator *>(value);
    }
    static void Destroy(iree_hal_allocator_t *value) {
        auto &self = Get(value);
        iree_hal_allocator_release(self.backing);
        delete &self;
    }
    static iree_allocator_t Host(const iree_hal_allocator_t *value) {
        return iree_hal_allocator_host_allocator(reinterpret_cast<const Allocator *>(value)->backing);
    }
    static iree_status_t Trim(iree_hal_allocator_t *value) {
        return iree_hal_allocator_trim(Get(value).backing);
    }
    static void Statistics(iree_hal_allocator_t *value, iree_hal_allocator_statistics_t *out) {
        iree_hal_allocator_query_statistics(Get(value).backing, out);
    }
    static iree_status_t Heaps(iree_hal_allocator_t *value, iree_host_size_t capacity,
                              iree_hal_allocator_memory_heap_t *heaps, iree_host_size_t *count) {
        return iree_hal_allocator_query_memory_heaps(Get(value).backing, capacity, heaps, count);
    }
    static iree_hal_buffer_compatibility_t Compatibility(
        iree_hal_allocator_t *value, iree_hal_buffer_params_t *params, iree_device_size_t *bytes) {
        return iree_hal_allocator_query_buffer_compatibility(
            Get(value).backing, *params, *bytes, params, bytes);
    }
    static iree_status_t Allocate(iree_hal_allocator_t *value, const iree_hal_buffer_params_t *params,
                                  iree_device_size_t bytes, iree_hal_buffer_t **out) {
        auto &self = Get(value);
        IREE_RETURN_IF_ERROR(iree_hal_allocator_allocate_buffer(self.backing, *params, bytes, out));
        const auto status = self.scope->Track(*out);
        if (!iree_status_is_ok(status)) {
            iree_hal_buffer_release(*out);
            *out = nullptr;
        }
        return status;
    }
    static void Deallocate(iree_hal_allocator_t *value, iree_hal_buffer_t *buffer) {
        iree_hal_allocator_deallocate_buffer(Get(value).backing, buffer);
    }
    static iree_status_t Import(iree_hal_allocator_t *value, const iree_hal_buffer_params_t *params,
        iree_hal_external_buffer_t *external, iree_hal_buffer_release_callback_t callback,
        iree_hal_buffer_t **out) {
        // External data never becomes a private VM intermediate.
        return iree_hal_allocator_import_buffer(Get(value).backing, *params, external, callback, out);
    }
    static iree_status_t Export(iree_hal_allocator_t *value, iree_hal_buffer_t *buffer,
        iree_hal_external_buffer_type_t type, iree_hal_external_buffer_flags_t flags,
        iree_hal_external_buffer_t *out) {
        return iree_hal_allocator_export_buffer(Get(value).backing, buffer, type, flags, out);
    }
    static bool SupportsVirtualMemory(iree_hal_allocator_t *) { return false; }
    // This wrapper is restricted to the runtime's host-visible heap/cache.
    // Populate the complete vtable so capability probes and unsupported calls
    // return a status instead of dispatching through a null function pointer.
    template <typename... Args> static iree_status_t NoVirtualMemory(Args...) {
        return iree_make_status(IREE_STATUS_UNAVAILABLE,
                                "FFN intermediate allocator does not support virtual memory");
    }
    static iree_hal_allocator_vtable_t Vtable() {
        iree_hal_allocator_vtable_t table{};
        table.destroy = Destroy;
        table.host_allocator = Host;
        table.trim = Trim;
        table.query_statistics = Statistics;
        table.query_memory_heaps = Heaps;
        table.query_buffer_compatibility = Compatibility;
        table.allocate_buffer = Allocate;
        table.deallocate_buffer = Deallocate;
        table.import_buffer = Import;
        table.export_buffer = Export;
        table.supports_virtual_memory = SupportsVirtualMemory;
        table.virtual_memory_query_granularity = NoVirtualMemory;
        table.virtual_memory_reserve = NoVirtualMemory;
        table.virtual_memory_release = NoVirtualMemory;
        table.physical_memory_allocate = NoVirtualMemory;
        table.physical_memory_free = NoVirtualMemory;
        table.virtual_memory_map = NoVirtualMemory;
        table.virtual_memory_unmap = NoVirtualMemory;
        table.virtual_memory_protect = NoVirtualMemory;
        table.virtual_memory_advise = NoVirtualMemory;
        return table;
    }
};
} // namespace
iree_hal_allocator_t *CreateIntermediateAllocator(
    iree_hal_allocator_t *backing, std::shared_ptr<IntermediateResidency> scope) {
    static const auto table = Allocator::Vtable();
    auto *allocator = new Allocator{};
    iree_hal_resource_initialize(&table, &allocator->resource);
    allocator->backing = backing;
    allocator->scope = std::move(scope);
    iree_hal_allocator_retain(backing);
    return reinterpret_cast<iree_hal_allocator_t *>(allocator);
}
} // namespace coral::runtime::detail
