// SPDX-License-Identifier: MIT
#include "memory_trace.h"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
#include "nlohmann/json.hpp"
#include "iree/hal/api.h"
#include "iree/hal/buffer_heap_impl.h"
#include "iree/modules/hal/types.h"
#include "iree/vm/api.h"
#include "crt/coralnpu_dma.h"
#include "runtime/sim/simulator_inline.h"
#include "runtime/sim/simulator_elf_loader.h"

namespace coral::runtime::memory {
using JSON = nlohmann::json;
namespace {
struct Allocation {
    std::uint64_t id;
    std::uintptr_t begin;
    std::size_t length;
};
struct Binding {
    const void *pointer;
    std::size_t length;
    bool writable;
    std::uint64_t uploaded = 0, downloaded = 0;
};
struct Recorder {
    FILE *file = nullptr;
    std::uint64_t sequence = 0, call = 0, calls = 0, dispatch = 0, dispatches = 0;
    std::uint64_t allocation_id = 0, backing_id = 0, device = 0;
    std::map<const void *, std::pair<std::uint64_t, std::size_t>> backings;
    std::map<const void *, Allocation> allocations;
    std::map<const void *, std::uint64_t> simulators;
    std::vector<Binding> bindings;
    bool loading_elf = false, zeroing = false;
    const void *output_sync = nullptr;
    std::size_t output_sync_bytes = 0;
    std::string label;
    std::map<const void *, std::uint64_t> devices;
    std::uint64_t device_count = 0, simulator_count = 0;

    Recorder() {
        const auto *path = std::getenv("CORAL_MEMORY_TRACE");
        if (!path || !*path) return;
        file = std::fopen(path, "wx");
        if (!file) {
            std::perror("create exclusive memory trace");
            std::abort();
        }
        Write({{"event", "schema"}, {"schema", "coral.memory.trace.v1"},
               {"scope", "single host thread; host API transfers, not guest loads/stores"}});
    }
    ~Recorder() {
        if (file) {
            Write({{"event", "end"}, {"calls", calls}, {"dispatches", dispatches},
                   {"live_hal_allocations", allocations.size()}, {"live_hal_backings", backings.size()}});
            if (std::fclose(file)) std::abort();
        }
    }
    void Write(JSON row) noexcept {
        if (!file) return;
        row["seq"] = ++sequence;
        row["call"] = call;
        row["dispatch"] = dispatch;
        row["device"] = device;
        const auto line = row.dump();
        if (std::fwrite(line.data(), 1, line.size(), file) != line.size() ||
            std::fputc('\n', file) == EOF) std::abort();
    }
    JSON Storage(const void *pointer, std::size_t size) const {
        const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
        for (const auto &[handle, allocation] : allocations) {
            if (begin >= allocation.begin && begin - allocation.begin <= allocation.length &&
                size <= allocation.length - (begin - allocation.begin)) {
                return {{"allocation", allocation.id}, {"offset", begin - allocation.begin}};
            }
        }
        return {{"allocation", 0}, {"offset", 0}};
    }
};
Recorder &Trace() noexcept {
    static Recorder recorder;
    return recorder;
}
void RequireStatus(iree_status_t status) noexcept {
    if (!iree_status_is_ok(status)) {
        iree_status_fprint(stderr, status);
        iree_status_ignore(status);
        std::abort();
    }
}
void Tensor(const char *role, iree_hal_buffer_view_t *view) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    iree_hal_buffer_mapping_t mapping{};
    const auto length = iree_hal_buffer_view_byte_length(view);
    RequireStatus(iree_hal_buffer_map_range(iree_hal_buffer_view_buffer(view),
        IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0, length, &mapping));
    auto row = trace.Storage(mapping.contents.data, length);
    row.update({{"event", "tensor"}, {"role", role}, {"bytes", length}});
    trace.Write(std::move(row));
    RequireStatus(iree_hal_buffer_unmap_range(&mapping));
}
void Heap(iree_hal_allocator_t *allocator, const char *phase) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
#if IREE_STATISTICS_ENABLE
    iree_hal_allocator_statistics_t stats{};
    iree_hal_allocator_query_statistics(allocator, &stats);
    trace.Write({{"event", "heap"}, {"phase", phase},
                 {"host_allocated", stats.host_bytes_allocated},
                 {"host_freed", stats.host_bytes_freed}, {"host_peak", stats.host_bytes_peak},
                 {"device_allocated", stats.device_bytes_allocated},
                 {"device_freed", stats.device_bytes_freed}, {"device_peak", stats.device_bytes_peak}});
#else
#error "Memory diagnostics require the upstream allocator statistics."
#endif
}
} // namespace
bool Enabled() noexcept { return Trace().file != nullptr; }
void Event(const char *kind, std::size_t bytes) noexcept {
    auto &trace = Trace();
    if (trace.file) trace.Write({{"event", "host"}, {"kind", kind}, {"bytes", bytes}});
}
void Device(const void *identity) noexcept {
    auto &trace = Trace();
    if (trace.file) {
        trace.device = ++trace.device_count;
        trace.devices[identity] = trace.device;
        trace.Write({{"event", "device_create"}});
    }
}
void Label(const char *name, std::size_t length) noexcept {
    if (Trace().file) Trace().label.assign(name, length);
}
Call::Call(const char *kind, std::size_t rows, std::size_t cols,
           iree_vm_list_t *inputs, iree_hal_allocator_t *allocator, const void *owner) noexcept
    : allocator_(allocator) {
    auto &trace = Trace();
    if (!trace.file) return;
    if (trace.call) std::abort();
    trace.device = trace.devices.at(owner);
    trace.call = ++trace.calls;
    trace.Write({{"event", "call_begin"}, {"kind", kind}, {"rows", rows}, {"cols", cols}});
    const auto count = iree_vm_list_size(inputs);
    for (iree_host_size_t i = 0; i < count; ++i) {
        const std::string role = std::string("input") + std::to_string(i);
        Tensor(role.c_str(), iree_vm_list_get_buffer_view_assign(inputs, i));
    }
    Heap(allocator_, "begin");
}
Call::~Call() {
    auto &trace = Trace();
    if (!trace.file) return;
    Heap(allocator_, "end");
    trace.Write({{"event", "call_end"}, {"completed", completed_}});
    trace.call = 0;
}
void Call::Output(iree_hal_buffer_view_t *view) noexcept { Tensor("output", view); }

// Every wrapped operation is forwarded once. Diagnostics do not invalidate
// caches or change their admission/eviction decisions.
void BackingAllocate(iree_hal_buffer_t *buffer) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    const auto id = ++trace.backing_id;
    const auto bytes = iree_hal_buffer_allocation_size(buffer);
    trace.backings[buffer] = {id, bytes};
    trace.Write({{"event", "backing_allocate"}, {"backing", id}, {"bytes", bytes}});
}
void BackingFree(iree_hal_buffer_t *buffer) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    const auto found = trace.backings.find(buffer);
    if (found == trace.backings.end()) return;
    trace.Write({{"event", "backing_free"}, {"backing", found->second.first},
                 {"bytes", found->second.second}});
    trace.backings.erase(found);
}
void Allocate(iree_hal_buffer_t *buffer, std::size_t requested) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    iree_hal_buffer_mapping_t mapping{};
    const auto length = iree_hal_buffer_byte_length(buffer);
    RequireStatus(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ, 0, length, &mapping));
    const auto id = ++trace.allocation_id;
    trace.allocations[buffer] = {id, reinterpret_cast<std::uintptr_t>(mapping.contents.data), length};
    trace.Write({{"event", "allocate"}, {"allocation", id}, {"bytes", length},
                 {"requested_bytes", requested}});
    RequireStatus(iree_hal_buffer_unmap_range(&mapping));
}
void Deallocate(iree_hal_buffer_t *buffer) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    const auto entry = trace.allocations.find(buffer);
    if (entry == trace.allocations.end()) {
        // Subspan handles and a release followed by recycle have no new
        // physical allocation to retire.
        return;
    }
    trace.Write({{"event", "free"}, {"allocation", entry->second.id},
                 {"bytes", entry->second.length}});
    trace.allocations.erase(entry);
}
void Residency(const char *reason, std::uint64_t owner, std::uint64_t identity, std::uint64_t current,
               std::uint64_t peak, std::uint64_t budget) noexcept {
    Trace().Write({{"event", "residency"}, {"reason", reason}, {"owner", owner}, {"identity", identity},
                   {"resident_bytes", current}, {"peak_bytes", peak}, {"budget_bytes", budget}});
}
void BeginDispatch(coralnpu_simulator_t *sim,
                   const iree_hal_executable_dispatch_state_v0_t *state,
                   const bool *writable, std::size_t ordinal) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    if (trace.dispatch) std::abort();
    trace.dispatch = ++trace.dispatches;
    auto simulator = trace.simulators.find(sim);
    if (simulator == trace.simulators.end()) {
        simulator = trace.simulators.emplace(sim, ++trace.simulator_count).first;
    }
    trace.Write({{"event", "dispatch_begin"}, {"simulator", simulator->second},
                 {"ordinal", ordinal}, {"name", trace.label}, {"bindings", state->binding_count}});
    trace.bindings.clear();
    for (std::uint32_t i = 0; i < state->binding_count; ++i) {
        trace.bindings.push_back({state->binding_ptrs[i], state->binding_lengths[i], writable[i]});
        auto row = trace.Storage(state->binding_ptrs[i], state->binding_lengths[i]);
        row.update({{"event", "binding"}, {"index", i}, {"bytes", state->binding_lengths[i]},
                    {"writable", writable[i]}});
        trace.Write(std::move(row));
    }
}
void EndDispatch(iree_status_t status) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    for (std::size_t i = 0; i < trace.bindings.size(); ++i) {
        const auto &binding = trace.bindings[i];
        trace.Write({{"event", "binding_end"}, {"index", i}, {"upload", binding.uploaded},
                     {"download", binding.downloaded}});
    }
    trace.Write({{"event", "dispatch_end"}, {"status", iree_status_code(status)}});
    trace.bindings.clear();
    trace.dispatch = 0;
}
void DestroySimulator(coralnpu_simulator_t *sim) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    const auto found = trace.simulators.find(sim);
    if (found != trace.simulators.end()) {
        trace.Write({{"event", "simulator_destroy"}, {"simulator", found->second}});
        trace.simulators.erase(found);
    }
}
void BeginOutputSync(const void *data, std::size_t bytes) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    if (trace.dispatch || trace.output_sync) std::abort();
    trace.output_sync = data;
    trace.output_sync_bytes = bytes;
    auto row = trace.Storage(data, bytes);
    row.update({{"event", "output_sync_begin"}, {"bytes", bytes}});
    trace.Write(std::move(row));
}
void EndOutputSync() noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    trace.Write({{"event", "output_sync_end"}});
    trace.output_sync = nullptr;
    trace.output_sync_bytes = 0;
}
void Elf(bool loading) noexcept { Trace().loading_elf = loading; }
void Zero(bool zeroing) noexcept { Trace().zeroing = zeroing; }
void Transfer(bool write, std::uint32_t address, const void *data, std::size_t length) noexcept {
    auto &trace = Trace();
    if (!trace.file) return;
    const bool ddr = address >= 0x80000000u && std::uint64_t(address) + length <= 0xc0000000ull;
    const char *category = trace.loading_elf ? "firmware" : (trace.zeroing ? "scratch_zero" : "control");
    int index = -1;
    if (!trace.loading_elf && ddr) {
        category = "unclassified_ddr";
        for (std::size_t i = 0; i < trace.bindings.size(); ++i) {
            auto &binding = trace.bindings[i];
            const auto begin = reinterpret_cast<std::uintptr_t>(binding.pointer);
            const auto position = reinterpret_cast<std::uintptr_t>(data);
            if (position >= begin && position - begin <= binding.length &&
                length <= binding.length - (position - begin)) {
                category = "payload";
                index = static_cast<int>(i);
                if (write) binding.uploaded += length;
                else binding.downloaded += length;
                break;
            }
        }
    }
#if CORALNPU_DMA_TRACE_CAPACITY > 0
    if (ddr && index < 0 && address == CORALNPU_DMA_TRACE_ADDR &&
        write && length == sizeof(std::uint32_t)) {
        category = "control"; // Upstream resets the guest DMA trace count.
    }
#endif
    if (trace.output_sync && !write && ddr && data == trace.output_sync &&
        length == trace.output_sync_bytes) category = "payload";
    trace.Write({{"event", "transfer"}, {"phase", trace.output_sync ? "output_sync" : "dispatch"},
                 {"direction", write ? "write" : "read"},
                 {"category", category}, {"binding", index}, {"bytes", length},
                 {"space", ddr ? "DDR" : "TCM"}, {"sim_address", address}});
}
} // namespace coral::runtime::memory
extern "C" {
iree_status_t __real_iree_hal_allocator_allocate_buffer(
    iree_hal_allocator_t *, iree_hal_buffer_params_t, iree_device_size_t, iree_hal_buffer_t **);
void __real_iree_hal_buffer_recycle(iree_hal_buffer_t *);
void __real_iree_hal_buffer_release(iree_hal_buffer_t *);
iree_status_t __real_iree_hal_simulator_issue_dispatch_inline(
    coralnpu_simulator_t *, iree_const_byte_span_t,
    const iree_hal_executable_dispatch_state_v0_t *, const bool *, iree_host_size_t,
    iree_host_size_t, const iree_hal_coralnpu_run_hooks_t *);
iree_status_t __real_iree_hal_coralnpu_simulator_load_elf_with_layout(
    coralnpu_simulator_t *, iree_const_byte_span_t, iree_hal_coralnpu_simulator_elf_layout_t *);
void __real_coralnpu_simulator_destroy(coralnpu_simulator_t *);
void __real_iree_hal_coralnpu_simulator_zero_mem(coralnpu_simulator_t *, uint32_t, size_t);
void __real_coralnpu_simulator_write_mem(coralnpu_simulator_t *, uint32_t, const void *, size_t);
void __real_coralnpu_simulator_read_mem(coralnpu_simulator_t *, uint32_t, void *, size_t);

iree_status_t __real_iree_hal_heap_buffer_create(
    iree_hal_heap_allocator_statistics_t *, const iree_hal_buffer_params_t *, iree_device_size_t,
    iree_allocator_t, iree_allocator_t, iree_hal_buffer_t **);
void __real_iree_hal_buffer_destroy(iree_hal_buffer_t *);
iree_status_t __wrap_iree_hal_heap_buffer_create(
    iree_hal_heap_allocator_statistics_t *statistics, const iree_hal_buffer_params_t *params,
    iree_device_size_t size, iree_allocator_t data, iree_allocator_t host, iree_hal_buffer_t **output) {
    const auto status = __real_iree_hal_heap_buffer_create(statistics, params, size, data, host, output);
    if (iree_status_is_ok(status)) coral::runtime::memory::BackingAllocate(*output);
    return status;
}
void __wrap_iree_hal_buffer_destroy(iree_hal_buffer_t *buffer) {
    coral::runtime::memory::Deallocate(buffer);
    coral::runtime::memory::BackingFree(buffer);
    __real_iree_hal_buffer_destroy(buffer);
}
iree_status_t __wrap_iree_hal_allocator_allocate_buffer(
    iree_hal_allocator_t *allocator, iree_hal_buffer_params_t params,
    iree_device_size_t size, iree_hal_buffer_t **output) {
    // Cache misses recursively call the backing allocator. Count only the
    // outer logical request; heap-buffer creation counts physical allocations.
    static std::size_t depth = 0;
    ++depth;
    const auto status = __real_iree_hal_allocator_allocate_buffer(allocator, params, size, output);
    --depth;
    if (!depth && iree_status_is_ok(status)) coral::runtime::memory::Allocate(*output, size);
    return status;
}
void __wrap_iree_hal_buffer_release(iree_hal_buffer_t *buffer) {
    // The supported runtime is confined to one host thread. The C API's
    // same-translation-unit release->recycle call bypasses --wrap, so cover
    // both reference-release and vtable-recycle paths.
    if (buffer) {
        const auto *resource = reinterpret_cast<const iree_hal_resource_t *>(buffer);
        if (iree_atomic_ref_count_load(&resource->ref_count) == 1) {
            coral::runtime::memory::Deallocate(buffer);
            if (!buffer->pooling_allocator) coral::runtime::memory::BackingFree(buffer);
        }
    }
    __real_iree_hal_buffer_release(buffer);
}
void __wrap_iree_hal_buffer_recycle(iree_hal_buffer_t *buffer) {
    coral::runtime::memory::Deallocate(buffer);
    if (buffer && !buffer->pooling_allocator) coral::runtime::memory::BackingFree(buffer);
    __real_iree_hal_buffer_recycle(buffer);
}
iree_status_t __wrap_iree_hal_simulator_issue_dispatch_inline(
    coralnpu_simulator_t *sim, iree_const_byte_span_t image,
    const iree_hal_executable_dispatch_state_v0_t *state, const bool *writable,
    iree_host_size_t ordinal, iree_host_size_t local_size,
    const iree_hal_coralnpu_run_hooks_t *hooks) {
    coral::runtime::memory::BeginDispatch(sim, state, writable, ordinal);
    const auto status = __real_iree_hal_simulator_issue_dispatch_inline(
        sim, image, state, writable, ordinal, local_size, hooks);
    coral::runtime::memory::EndDispatch(status);
    return status;
}
iree_status_t __wrap_iree_hal_coralnpu_simulator_load_elf_with_layout(
    coralnpu_simulator_t *sim, iree_const_byte_span_t image,
    iree_hal_coralnpu_simulator_elf_layout_t *layout) {
    coral::runtime::memory::Elf(true);
    const auto status = __real_iree_hal_coralnpu_simulator_load_elf_with_layout(sim, image, layout);
    coral::runtime::memory::Elf(false);
    return status;
}
void __wrap_coralnpu_simulator_destroy(coralnpu_simulator_t *sim) {
    coral::runtime::memory::DestroySimulator(sim);
    __real_coralnpu_simulator_destroy(sim);
}
void __wrap_iree_hal_coralnpu_simulator_zero_mem(
    coralnpu_simulator_t *sim, uint32_t address, size_t size) {
    coral::runtime::memory::Zero(true);
    __real_iree_hal_coralnpu_simulator_zero_mem(sim, address, size);
    coral::runtime::memory::Zero(false);
}
void __wrap_coralnpu_simulator_write_mem(
    coralnpu_simulator_t *sim, uint32_t address, const void *data, size_t size) {
    __real_coralnpu_simulator_write_mem(sim, address, data, size);
    coral::runtime::memory::Transfer(true, address, data, size);
}
void __wrap_coralnpu_simulator_read_mem(
    coralnpu_simulator_t *sim, uint32_t address, void *data, size_t size) {
    __real_coralnpu_simulator_read_mem(sim, address, data, size);
    coral::runtime::memory::Transfer(false, address, data, size);
}
}
