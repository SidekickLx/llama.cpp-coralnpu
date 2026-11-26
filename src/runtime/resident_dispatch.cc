/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "weight_residency.h"
#include "intermediate_residency.h"

// Adapted from google-coral/coralnpu-compiler at 770dc9332dffed8ff91d8cface7e9d176227d912.
// Modifications: device-owned budgeted binding planning replaces the global
// pointer/hash cache. ELF loading, firmware ABI, hooks and readback protocol
// remain upstream-derived. See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.
#include <inttypes.h>

#include "crt/coralnpu_dispatch.h"
#include "crt/coralnpu_dma.h"
#include "iree/base/api.h"
#include "runtime/sim/simulator_api.h"
#include "runtime/sim/simulator_elf_loader.h"

// Returns the cycle counter of the simulator |self| to the run hooks.
static uint64_t iree_hal_coralnpu_simulator_cycle_count(void* self) {
  return coralnpu_simulator_get_cycle_count((coralnpu_simulator_t*)self);
}

// Reads the memory of the simulator |self| for the run hooks.
static void iree_hal_coralnpu_simulator_read_mem(void* self, uint32_t address,
                                                 void* data, size_t size) {
  coralnpu_simulator_read_mem((coralnpu_simulator_t*)self, address, data, size);
}

// Writes the memory of the simulator |self| for the run hooks.
static void iree_hal_coralnpu_simulator_write_mem(void* self, uint32_t address,
                                                  const void* data,
                                                  size_t size) {
  coralnpu_simulator_write_mem((coralnpu_simulator_t*)self, address, data,
                               size);
}

// Returns the access of the run hooks to the core of |sim|.
static iree_hal_coralnpu_core_access_t iree_hal_coralnpu_simulator_core_access(
    coralnpu_simulator_t* sim) {
  iree_hal_coralnpu_core_access_t core = {
      .self = sim,
      .cycle_count = iree_hal_coralnpu_simulator_cycle_count,
      .read_mem = iree_hal_coralnpu_simulator_read_mem,
      .write_mem = iree_hal_coralnpu_simulator_write_mem,
  };
  return core;
}

// Bump-allocates |size| bytes aligned to |alignment| below |limit|.
static iree_status_t iree_hal_coralnpu_allocate(uint32_t* cursor,
                                                uint64_t limit,
                                                uint32_t alignment, size_t size,
                                                const char* region,
                                                uint32_t* out_address) {
  uint64_t aligned =
      ((uint64_t)*cursor + alignment - 1u) & ~((uint64_t)alignment - 1u);
  uint64_t allocation_end = aligned + size;

  if (allocation_end < aligned || allocation_end > limit) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "dispatch data exceeds the %s", region);
  }

  *out_address = (uint32_t)aligned;
  *cursor = (uint32_t)allocation_end;
  return iree_ok_status();
}

// Simulated 1 GiB DDR window [0x80000000, 0xC0000000): writeable staging grows
// up from IREE_HAL_CORALNPU_DDR_START (above the guest DMA trace when enabled);
// cached read-only bindings grow down from IREE_HAL_CORALNPU_DDR_END.
#define IREE_HAL_CORALNPU_DDR_BASE 0x80000000u
#define IREE_HAL_CORALNPU_DDR_END 0xC0000000u
#define IREE_HAL_CORALNPU_STAGING_RESERVE (128u * 1024 * 1024)

#if CORALNPU_DMA_TRACE_CAPACITY > 0
// Computed in 64-bit so large ADDR/CAPACITY values cannot wrap 32-bit before
// the static_assert below.
#define IREE_HAL_CORALNPU_DMA_TRACE_END                   \
  ((uint64_t)CORALNPU_DMA_TRACE_ADDR + sizeof(uint32_t) + \
   (uint64_t)CORALNPU_DMA_TRACE_CAPACITY * sizeof(coralnpu_dma_trace_t))
static_assert(CORALNPU_DMA_TRACE_ADDR >= IREE_HAL_CORALNPU_DDR_BASE &&
                   ((IREE_HAL_CORALNPU_DMA_TRACE_END + 63u) & ~63ull) <=
                       IREE_HAL_CORALNPU_DDR_END -
                           IREE_HAL_CORALNPU_STAGING_RESERVE,
               "DMA trace region must stay in DDR below the staging reserve");
#define IREE_HAL_CORALNPU_DDR_START \
  ((uint32_t)((IREE_HAL_CORALNPU_DMA_TRACE_END + 63u) & ~63ull))
#else
#define IREE_HAL_CORALNPU_DDR_START IREE_HAL_CORALNPU_DDR_BASE
#endif  // CORALNPU_DMA_TRACE_CAPACITY > 0

iree_status_t coral::runtime::detail::IssueResidentDispatch(
    coralnpu_simulator_t* sim, iree_const_byte_span_t dispatch_image,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const bool* binding_writeable, iree_host_size_t ordinal,
    iree_host_size_t local_memory_size,
    const iree_hal_coralnpu_run_hooks_t* hooks, WeightResidency &residency,
    std::uint64_t identity, std::uint32_t layout, const std::array<WeightSpan, 3> &weights,
    IntermediateResidency *intermediates) {
  IREE_ASSERT_ARGUMENT(dispatch_state);
  IREE_ASSERT_LE(dispatch_state->binding_count,
                 IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT);

  iree_hal_coralnpu_simulator_elf_layout_t elf_layout;

  IREE_RETURN_IF_ERROR(iree_hal_coralnpu_simulator_load_elf_with_layout(
      sim, dispatch_image, &elf_layout));

  coralnpu_dispatch_request_t request = {0};

  if (elf_layout.dispatch_request_size != sizeof(request)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "CoralNPU dispatch ABI size mismatch: ELF=%" PRIu32
                            " runtime=%zu",
                            elf_layout.dispatch_request_size, sizeof(request));
  }

  request.magic = CORALNPU_DISPATCH_MAGIC;
  request.version = CORALNPU_DISPATCH_VERSION;
  request.status = CORALNPU_DISPATCH_STATUS_READY;

  request.workgroup_size_x = dispatch_state->workgroup_size_x;
  request.workgroup_size_y = dispatch_state->workgroup_size_y;
  request.workgroup_size_z = dispatch_state->workgroup_size_z;

  request.workgroup_count_x = dispatch_state->workgroup_count_x;
  request.workgroup_count_y = dispatch_state->workgroup_count_y;
  request.workgroup_count_z = dispatch_state->workgroup_count_z;

  request.max_concurrency = dispatch_state->max_concurrency;
  request.push_constant_count = dispatch_state->constant_count;
  request.binding_count = dispatch_state->binding_count;
  request.ordinal = (uint32_t)ordinal;

  uint32_t heap_cursor = elf_layout.heap_start_addr;

  const size_t constants_size =
      (size_t)dispatch_state->constant_count * sizeof(uint32_t);
  if (dispatch_state->constant_count != 0) {
    IREE_RETURN_IF_ERROR(iree_hal_coralnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr, 4, constants_size,
        "firmware heap", &request.push_constants_addr));
    coralnpu_simulator_write_mem(sim, request.push_constants_addr,
                                 dispatch_state->constants, constants_size);
  }

  const size_t binding_table_size =
      (size_t)dispatch_state->binding_count * sizeof(uint32_t);
  if (dispatch_state->binding_count != 0) {
    IREE_RETURN_IF_ERROR(iree_hal_coralnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr, 4, binding_table_size,
        "firmware heap", &request.binding_ptrs_addr));

    IREE_RETURN_IF_ERROR(iree_hal_coralnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr, 4, binding_table_size,
        "firmware heap", &request.binding_lengths_addr));
  }

  // Without local memory, the address and the size in the request stay 0.
  if (local_memory_size != 0) {
    IREE_RETURN_IF_ERROR(iree_hal_coralnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr, 64, local_memory_size,
        "firmware heap", &request.local_memory_addr));
    // The local memory fits in the firmware heap, so its size fits in 32 bits.
    request.local_memory_size = (uint32_t)local_memory_size;

    iree_hal_coralnpu_simulator_zero_mem(sim, request.local_memory_addr,
                                         local_memory_size);
  }

#if CORALNPU_DMA_TRACE_CAPACITY > 0
  // DDR outlives the dispatch, so reset the trace count.
  iree_hal_coralnpu_simulator_zero_mem(sim, CORALNPU_DMA_TRACE_ADDR,
                                       sizeof(uint32_t));
#endif  // CORALNPU_DMA_TRACE_CAPACITY > 0

  // Reserve the same low window even outside FFN calls. Persistent weight
  // addresses therefore cannot collide when the next FFN scope starts.
  const auto intermediate_bytes = intermediates ? intermediates->budget() : 0;
  auto plan = residency.Plan(identity, layout, weights, *dispatch_state,
                             binding_writeable,
                             IREE_HAL_CORALNPU_DDR_START + intermediate_bytes,
                             IREE_HAL_CORALNPU_DDR_END);
  if (intermediates)
    intermediates->Prepare(sim, *dispatch_state, binding_writeable,
                           IREE_HAL_CORALNPU_DDR_START, plan);
  const auto &binding_addresses = plan.addresses;
  uint32_t binding_sizes[IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT] = {0};
  for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
    binding_sizes[i] = static_cast<uint32_t>(dispatch_state->binding_lengths[i]);
    if (plan.upload[i]) {
      coralnpu_simulator_write_mem(sim, binding_addresses[i],
                                  dispatch_state->binding_ptrs[i], binding_sizes[i]);
    }
  }

  if (dispatch_state->binding_count != 0) {
    coralnpu_simulator_write_mem(sim, request.binding_ptrs_addr,
                                 binding_addresses.data(), binding_table_size);
    coralnpu_simulator_write_mem(sim, request.binding_lengths_addr,
                                 binding_sizes, binding_table_size);
  }

  coralnpu_simulator_write_mem(sim, elf_layout.dispatch_request_addr, &request,
                               sizeof(request));

  iree_hal_coralnpu_run_t run = {
      .core = iree_hal_coralnpu_simulator_core_access(sim),
      .dispatch_request_addr = elf_layout.dispatch_request_addr,
      .heap_cursor = heap_cursor,
  };
  if (hooks && hooks->before_run) hooks->before_run(hooks->self, &run);
  const bool halted = coralnpu_simulator_run(sim, elf_layout.start_pc);
  run.halted = halted;
  if (hooks && hooks->after_run) hooks->after_run(hooks->self, &run);
  if (!halted) {
    return iree_make_status(IREE_STATUS_INTERNAL, "CoralNPU core did not halt");
  }

  coralnpu_simulator_read_mem(sim, elf_layout.dispatch_request_addr, &request,
                              sizeof(request));

  if (request.magic != CORALNPU_DISPATCH_MAGIC ||
      request.version != CORALNPU_DISPATCH_VERSION) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "firmware corrupted the CoralNPU dispatch request");
  }

  if (request.status != CORALNPU_DISPATCH_STATUS_COMPLETE) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "firmware dispatch did not complete: status=%u return_code=%" PRId32,
        (unsigned)request.status, request.return_code);
  }

  for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
    if (plan.defer_readback[i] || !binding_writeable[i] || binding_sizes[i] == 0) {
      continue;
    }
    // Skip if an earlier writeable binding already read back this range.
    bool already_read = false;
    for (uint32_t j = 0; j < i; ++j) {
      if (binding_writeable[j] && binding_sizes[j] >= binding_sizes[i] &&
          binding_addresses[j] == binding_addresses[i]) {
        already_read = true;
        break;
      }
    }
    if (!already_read) {
      coralnpu_simulator_read_mem(sim, binding_addresses[i],
                                  dispatch_state->binding_ptrs[i],
                                  binding_sizes[i]);
    }
  }

  residency.Complete(plan);
  if (intermediates) intermediates->Complete();
  return iree_ok_status();
}
