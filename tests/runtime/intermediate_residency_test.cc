// SPDX-License-Identifier: MIT
#include "runtime/intermediate_residency.h"
#include "iree/modules/hal/types.h"
#include "iree/vm/bytecode/module.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace coral::runtime;
using namespace coral::runtime::detail;

namespace {
void Require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void Check(iree_status_t status) {
    if (iree_status_is_ok(status)) return;
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    throw std::runtime_error("IREE test operation failed");
}
struct Fixture {
    RuntimeStats stats;
    std::shared_ptr<IntermediateResidency> scope;
    iree_hal_allocator_t *heap = nullptr, *allocator = nullptr;
    coralnpu_simulator_t *sim = nullptr;
    Fixture(std::size_t budget) : scope(std::make_shared<IntermediateResidency>(stats, budget)) {
        Check(iree_hal_allocator_create_heap(IREE_SV("test"), iree_allocator_system(),
                                             iree_allocator_system(), &heap));
        allocator = CreateIntermediateAllocator(heap, scope);
        Require(!iree_hal_allocator_supports_virtual_memory(allocator),
                "heap wrapper advertises virtual memory");
        iree_device_size_t minimum = 0, recommended = 0;
        auto unsupported = iree_hal_allocator_virtual_memory_query_granularity(
            allocator, {}, &minimum, &recommended);
        Require(iree_status_code(unsupported) == IREE_STATUS_UNAVAILABLE,
                "unsupported allocator request did not fail safely");
        iree_status_ignore(unsupported);
        sim = coralnpu_simulator_mpact_create();
        Require(sim != nullptr, "simulator creation failed");
    }
    ~Fixture() {
        scope->End();
        iree_hal_allocator_release(allocator);
        iree_hal_allocator_release(heap);
        coralnpu_simulator_destroy(sim);
    }
    iree_hal_buffer_t *Allocate(std::size_t bytes) {
        iree_hal_buffer_params_t params{};
        params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
        params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
        iree_hal_buffer_t *buffer = nullptr;
        Check(iree_hal_allocator_allocate_buffer(allocator, params, bytes, &buffer));
        const std::uint8_t value = 7;
        Check(iree_hal_buffer_map_fill(buffer, 0, bytes, &value, 1));
        return buffer;
    }
};
struct Bindings {
    std::array<void *, 2> data{};
    std::array<std::size_t, 2> sizes{};
    std::array<bool, 2> writable{true, true};
    iree_hal_executable_dispatch_state_v0_t state{};
    Bindings(void *a, std::size_t an, void *b = nullptr, std::size_t bn = 0) {
        data = {a, b}; sizes = {an, bn};
        state.binding_ptrs = data.data();
        state.binding_lengths = sizes.data();
        state.binding_count = b ? 2 : 1;
    }
};
void CheckRangesAndOwnership() {
    Fixture f(64);
    f.scope->Begin();
    auto *buffer = f.Allocate(64);
    iree_hal_buffer_mapping_t mapping{};
    Check(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_READ, 0, 64, &mapping));
    auto *data = mapping.contents.data;
    Bindings first(data, 16, data + 8, 16);
    ResidencyBindingPlan plan;
    f.scope->Prepare(f.sim, first.state, first.writable.data(), 0x80000000, plan);
    f.scope->Complete();
    Require(plan.defer_readback[0] && plan.defer_readback[1] &&
            plan.addresses[1] == plan.addresses[0] + 8, "overlapping aliases lost identity");
    Require(f.stats.intermediate_upload_bytes == 24 &&
            f.stats.intermediate_readback_bytes_deferred == 24, "alias bytes counted twice");
    const std::array<std::uint8_t, 16> computed{42,42,42,42,42,42,42,42,42,42,42,42,42,42,42,42};
    coralnpu_simulator_write_mem(f.sim, 0x80000008, computed.data(), computed.size());
    Require(data[8] == 7, "test did not create a dirty device-only intermediate");
    Bindings second(data + 8, 24);
    ResidencyBindingPlan next;
    f.scope->Prepare(f.sim, second.state, second.writable.data(), 0x80000000, next);
    f.scope->Complete();
    std::array<std::uint8_t, 24> observed{};
    coralnpu_simulator_read_mem(f.sim, next.addresses[0], observed.data(), observed.size());
    Require(observed[0] == 42 && observed[15] == 42 && observed[16] == 7,
            "next dispatch uploaded stale host bytes over device results");
    Require(f.stats.intermediate_upload_bytes == 32 &&
            f.stats.intermediate_upload_bytes_saved == 16, "partial-range upload mismatch");
    iree_hal_buffer_t *view = nullptr;
    Check(iree_hal_buffer_subspan(buffer, 8, 24, iree_allocator_system(), &view));
    Check(f.scope->SynchronizeOutput(f.sim, view, 24));
    Require(std::memcmp(data + 8, observed.data(), observed.size()) == 0 &&
            f.stats.intermediate_output_sync_bytes == 24, "final view synchronization failed");
    iree_hal_buffer_release(view);

    Bindings crossing(data + 60, 8);
    bool rejected = false;
    try {
        f.scope->Prepare(f.sim, crossing.state, crossing.writable.data(), 0x80000000, next);
    } catch (const std::invalid_argument &) { rejected = true; }
    Require(rejected, "cross-allocation binding accepted");
    Check(iree_hal_buffer_unmap_range(&mapping));
    // The scope must keep a released VM allocation alive until its DDR state
    // has been discarded. The final release below exercises that ownership.
    iree_hal_buffer_release(buffer);
    Require(f.stats.intermediate_resident_bytes == 64, "allocation released too early");
    f.scope->End();
    Require(f.stats.intermediate_resident_bytes == 0, "scope leaked retained allocation");
}
void CheckBudgetAndGeneration() {
    Fixture f(127); // Aligned budget is 64 bytes.
    for (int generation = 0; generation < 2; ++generation) {
        f.scope->Begin();
        auto *buffer = f.Allocate(64);
        auto *overflow = f.Allocate(64);
        Require(f.stats.intermediate_resident_bytes == 64 &&
                f.stats.intermediate_budget_misses == std::uint64_t(generation + 1),
                "budget exceeded or missed fallback");
        iree_hal_buffer_mapping_t map{};
        Check(iree_hal_buffer_map_range(buffer, IREE_HAL_MAPPING_MODE_SCOPED,
            IREE_HAL_MEMORY_ACCESS_READ, 0, 64, &map));
        Bindings binding(map.contents.data, 64);
        ResidencyBindingPlan plan;
        const auto before = f.stats.intermediate_upload_bytes;
        f.scope->Prepare(f.sim, binding.state, binding.writable.data(), 0x80000000, plan);
        f.scope->Complete();
        Require(f.stats.intermediate_upload_bytes - before == 64,
                "new invocation reused stale device generation");
        bool rejected = false;
        try { f.scope->Begin(); }
        catch (const std::logic_error &) { rejected = true; }
        Require(rejected, "nested invocation accepted");
        Check(iree_hal_buffer_unmap_range(&map));
        iree_hal_buffer_release(buffer);
        iree_hal_buffer_release(overflow);
        f.scope->End(); // Also the failure-unwind path; no output is published.
        f.scope->End(); // Invalidation after scope unwind is idempotent.
        Require(f.stats.intermediate_resident_bytes == 0, "failure cleanup retained bytes");
    }
    Fixture disabled(0);
    disabled.scope->Begin();
    auto *buffer = disabled.Allocate(64);
    Require(disabled.stats.intermediate_allocations_admitted == 0, "zero budget admitted data");
    iree_hal_buffer_release(buffer);
}
void CheckImports(const char *path) {
    for (const char *name : {"hal.buffer.load", "hal.buffer.store", "hal.buffer_view.trace",
         "hal.command_buffer.copy_buffer", "hal.command_buffer.fill_buffer",
         "hal.command_buffer.dispatch.indirect", "hal.device.queue.copy", "unknown.native"}) {
        Require(!IsIntermediateSafeImport(iree_make_cstring_view(name)), "unsafe import accepted");
    }
    Require(IsIntermediateSafeImport(IREE_SV("hal.command_buffer.dispatch")), "direct dispatch rejected");
    Require(IsIntermediateSafeImport(IREE_SV("hal.device.queue.execute.indirect")),
            "indirect binding table confused with indirect workgroup counts");
    if (!path) return;
    std::ifstream stream(path, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(stream)), {});
    Require(!bytes.empty(), "missing test VMFB");
    iree_vm_instance_t *instance = nullptr;
    Check(iree_vm_instance_create(IREE_VM_TYPE_CAPACITY_DEFAULT, iree_allocator_system(), &instance));
    Check(iree_hal_module_register_all_types(instance));
    for (int control = 0; control < 2; ++control) {
        if (control) {
            const std::string original = "hal.fence.await", forbidden = "hal.buffer.load";
            Require(original.size() == forbidden.size(), "import fixture length differs");
            auto found = std::search(bytes.begin(), bytes.end(), original.begin(), original.end());
            Require(found != bytes.end(), "import fixture missing");
            std::copy(forbidden.begin(), forbidden.end(), found);
        }
        iree_vm_module_t *module = nullptr;
        Check(iree_vm_bytecode_module_create(instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE,
            iree_make_const_byte_span(bytes.data(), bytes.size()), iree_allocator_null(),
            iree_allocator_system(), &module));
        auto status = ValidateIntermediateImports(module);
        Require(iree_status_is_ok(status) == (control == 0), "actual VM import guard failed");
        iree_status_ignore(status);
        iree_vm_module_release(module);
    }
    iree_vm_instance_release(instance);
}
} // namespace
int main(int argc, char **argv) {
    try {
        CheckRangesAndOwnership();
        CheckBudgetAndGeneration();
        CheckImports(argc > 1 ? argv[1] : nullptr);
        std::cout << "intermediate residency: aliases, partial uploads, output views, ownership, budgets, generations, cleanup and imports passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
