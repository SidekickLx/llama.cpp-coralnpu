# M6: writable FFN intermediates across dispatches

## Contract

This opt-in optimization keeps VM-owned writable buffers in simulator DDR during
one synchronous FFN invocation. It does not modify llama.cpp or its scheduler.
The default budget is zero (disabled). Immutable weight residency, host pooling,
HAL caching, and static placement remain independent options.

* Only validated FFN artifacts with an explicit allowlist of HAL imports may
  enter this mode. Host buffer loads, stores, transfers, fills, mappings, tracing,
  indirect dispatches, and unknown native imports are rejected before execution.
  The accepted pinned compiler pipeline uses direct numerical dispatches.
* A forwarding IREE HAL allocator retains admitted allocations and their scoped
  mappings until the invocation ends. Identity belongs to that allocation and
  invocation, never to a recycled pointer. Non-admitted allocations stream using
  the existing coherent path.
* Each admitted allocation has one stable DDR extent. Binding subranges share
  its address plus offset. Only previously unseen bytes are uploaded; later
  dispatches consume the device copy. Host copies may be stale inside this scope.
* The runtime synchronizes the returned output range before reading it into the
  caller result. Internal dirty data is discarded at scope exit. Explicit
  activations and immutable weights are not admitted as writable intermediates.
* A fixed, aligned low-DDR window bounds intermediate residency and is disjoint
  from streaming and immutable weight allocations. Admission failure streams;
  admitted dirty buffers are never evicted or relocated mid-invocation.
* Failure invalidates device state and releases retained allocations. Reset,
  changed shapes, repeated calls, and reused host addresses cannot reuse dirty
  state from an earlier invocation. No CPU replay occurs on execution failure.
* Scope: single host thread, synchronous FFN, pinned IREE/Coral compiler. This is
  simulator DDR residency, not TCM placement, device-to-device DMA elimination,
  cross-FFN residency, or a general asynchronous coherence protocol.

## Acceptance

Require bit-identical results against the same-layout streaming baseline,
agreement with GGML/reference oracles, unchanged dispatch/instruction counts,
lower measured intermediate host/simulator traffic, bounded residency, clean
allocation lifetimes, and unchanged upstream llama.cpp. Test overlapping views,
small/zero budgets, HAL caching, repeated calls, reset and error cleanup. Report
untraced timings separately from trace evidence; simulator wall time is not
hardware performance.
