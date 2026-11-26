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


## Implementation

Both runners expose `--intermediate-residency-bytes N`. The corresponding C++
setting is `DeviceOptions::intermediate_residency_budget_bytes`. Zero disables
the feature; a positive setting requires `skip_ffn_weight_readback`. Budgets are
rounded down to 64-byte alignment and capped at 128 MiB. The independent weight
budget can still be zero. No default changed.

The implementation uses public HAL allocator and VM module inspection APIs:

| File | Responsibility |
| --- | --- |
| `src/runtime/intermediate_allocator.cc` | Forward VM allocation requests, retaining admitted buffers through their original allocator |
| `src/runtime/intermediate_residency.cc` | Import allowlist, invocation ownership, interval validity, stable DDR subranges and output synchronization |
| `src/runtime/weight_readback_backend.cc` | Enter/leave the FFN scope and retire state after execution failures |
| `src/runtime/resident_dispatch.cc` | Reserve disjoint DDR windows, upload missing ranges, defer admitted writable readbacks |
| `src/runtime/matmul_runtime.cc` | Validate imports before initialization and synchronize output before host publication |
| `src/runtime/memory_trace.cc` | Record partial transfers and final output synchronization separately from numerical dispatches |
| `tests/runtime/verify_intermediate_residency.py` | Reproducible numerical, lifecycle, scheduler, model, JIT and timing acceptance |

An allocation is admitted atomically, including alignment. The allocator retains
the buffer and its scoped mapping; freeing the VM reference cannot recycle its
address while device contents remain live. Subspans resolve to the same retained
allocation plus offset. An interval set tracks initialized device bytes; a
second dispatch uploads only previously uncovered intervals. Overlapping aliases
share device storage and transfer accounting uses their union. Crossing a retained
allocation boundary is rejected.

The fixed low-DDR window stays reserved even during interleaved non-FFN calls, so
persistent immutable weights cannot collide with a later FFN invocation. Admitted
buffers are never evicted while dirty. Non-admitted buffers use the existing
streaming/readback behavior. Explicit activations stay coherent on that streaming
path; immutable prepared weights keep their independent residency policy.

### Transfer flow

~~~mermaid
flowchart LR
  D1["Dispatch 1 writes workspace"] --> R["Read workspace into host HAL buffer"]
  R --> U["Upload workspace again"]
  U --> D2["Dispatch 2 consumes workspace"]
~~~

With intermediate residency enabled:

~~~mermaid
flowchart LR
  A["Retain VM allocation + mapping"] --> U["Upload first-used byte ranges"]
  U --> D1["Dispatch 1: stable DDR allocation"]
  D1 --> D2["Dispatch 2: same DDR allocation + offsets"]
  D2 --> D3["Remaining FFN dispatches"]
  D3 --> O["Synchronize returned output range"]
  O --> H["HAL → caller result"]
  H --> E["Discard private dirty state; release retained allocations"]
~~~

The import check is conservative across the entire module. It rejects host
payload reads/writes, fill/copy, debug payload tracing, indirect workgroup dispatch
and unknown native functions before module initialization. An import named
`hal.device.queue.execute.indirect` is allowed: it resolves binding-table
references and does not read indirect workgroup counts. The separate
`hal.command_buffer.dispatch.indirect` import is rejected.

This is a coherence contract for the pinned compiler/runtime, not a security
sandbox for arbitrary VMFB code. A future compiler that emits an additional import
must be reviewed before this optimization accepts it.

## Acceptance results

Completed on 2026-11-26 in WSL2, Ubuntu-22.04, Linux x86-64, MPACT. No physical
NPU was measured. The llama.cpp checkout remained clean at
`9fba51d2c9a1b5cb5f0c47986c031334e2d7663a`. No upstream source was changed for
this feature.

The portable [machine-readable evidence](m6-intermediate-residency-evidence.json)
contains counters, numerical comparisons, timing samples and binary hashes.
Raw inputs, outputs, logs, memory traces, JIT cache and compiler logs are retained
under `build/m6-intermediate-results-2i0f16e4/`. Existing build directories and
earlier evidence were preserved.

| Validation | Result |
| --- | --- |
| CTest | 10/10 passed, including the new intermediate range/ownership tests |
| Standalone FFN | 48 cases: native/P1 × logical M=1/5 × exact/B=8 × six memory configurations |
| Numerical reference | All standalone cases passed GGML and StableHLO reference tolerances; all 48 same-profile outputs matched F32 bytes after JSON roundtrip |
| Retained result lifetimes | Eight profiles: held results, changing activations/weights, shrinking rows, context reset, legacy vector ownership and late result destruction |
| Long run | 20 and 100 B=8 calls both used six physical HAL allocations, peak 147,200 B; resident peak stayed fixed |
| GGML scheduler | 18 configurations covering mutable/immutable weights, generation changes, split consumers, views, callbacks, subdivision, stale metadata and disabled FFN |
| Full language model | 12 cases: two layouts × six memory configurations; 20 FFN calls plus 84 member matmuls per run |
| Static placement combination | Four runs; 20 FFNs plus 24 member matmuls, identical logits with/without residency |
| JIT B=8 | Cold compile once; warm run compiled zero times, hit persistent cache once and executed all 20 FFNs with residency |
| Failure cleanup | Wrong-output artifact executed a numerical dispatch, failed before result publication, retained zero intermediate bytes, rejected retry; fresh context executed correctly |
| Import negative control | Rehashed VMFB containing `hal.buffer.load` rejected by the coherence gate, no result file |
| Trace negative controls | Five altered traces rejected: missing sync begin/end, missing bytes, wrong transfer direction or phase |
| Invalid CLI | Negative/oversized budgets and missing readback-skip prerequisite rejected |
| AOT deployment | Restricted PATH, exactly one `execve` (the runner); no compiler/worker launch |

Every traced successful process ended with zero live HAL allocations and zero
live physical backings. Every FFN call ended with zero resident intermediate
bytes. Numerical dispatch counts and simulated instruction counts were unchanged:
native `256 / 1,504,628` and P1 `208 / 1,008,044` for the full-model runs. Host
numerical executable loads, failed dispatches and observer errors were zero.

All same-layout full-model logits were byte-identical. Maximum absolute logit
error against CPU was `8.5831e-6` for native and `1.1444e-5` for P1. JIT cold/warm
logits also matched byte-for-byte and passed the CPU comparison.

### Execution evidence

The retained directory contains:

* `ctest.stdout.txt`: `100% tests passed, 0 tests failed out of 10`.
* `ranges-and-imports.stdout.txt`: real simulator-memory checks for aliases,
  partial uploads, output views, allocation ownership, generations and imports.
* `model-transposed-full/summary.json` and `logits.f32`: completed mixed
  matmul/FFN model inference, zero failures and the bytes compared against baseline.
* `model-transposed-full.memory.jsonl`: binding identities, actual simulator
  transfers and explicit final output synchronization.
* `failure-explicit.stdout.txt`: the injected failure admitted one allocation,
  executed one dispatch, completed zero calls, retained zero bytes and rejected
  retry; a fresh context then completed the correct FFN.
* `jit-cold/summary.json` and `jit-warm-resident/summary.json`: one compilation,
  followed by one disk hit with no compilation.
* `aot.execve.txt`: only the runner executable was launched.
* `f32-byte-comparison.json`: 48/48 retained standalone outputs compared as
  IEEE-754 F32 bytes.

### Actual simulator payload traffic

The comparison holds immutable-weight residency at 660,480 B, host idle pooling
at 8,192 B and HAL caching enabled. Only the intermediate budget changes from
zero to 262,144 B. The workload is stories260K F32, five prefill tokens and three
decode steps, using fixed replay tokens. These are simulator API payload bytes,
not guest memory instructions, physical DMA measurements or bandwidth estimates.

FFN-only traffic across 20 calls:

| Layout | Direction | Disabled, B | Enabled, B | Reduction |
| --- | --- | ---: | ---: | ---: |
| Native | host → simulator | 13,519,872 | 2,840,576 | 78.99% |
| Native | simulator → host | 12,859,392 | 27,648 | 99.78% |
| P1 transposed | host → simulator | 838,656 | 738,304 | 11.97% |
| P1 transposed | simulator → host | 178,176 | 27,648 | 84.48% |

Total model payload traffic, including the unchanged member-matmul path:

| Layout | Upload bytes, disabled → enabled | Readback bytes, disabled → enabled |
| --- | ---: | ---: |
| Native | 17,631,232 → 6,951,936 | 16,970,752 → 4,139,008 |
| P1 transposed | 4,950,016 → 4,849,664 | 4,289,536 → 4,139,008 |

P1 deferred 159,744 B of immediate writable readbacks and synchronized 9,216 B
of final outputs, giving a net readback reduction of 150,528 B. Its upload
reduction was 100,352 B. Those counters reconcile exactly with physical trace
transfers. The analyzer counts final output reads in payload totals even though
they occur after the final dispatch; they cannot disappear from accounting.

### Capacity and lifetime observations

| Profile | Intermediate DDR peak, B |
| --- | ---: |
| Native exact M=1 | 133,056 |
| Native/P1 exact M=5 | 8,192 |
| P1 exact M=1 | 1,664 |
| Native/P1 B=8 | 13,056 |

The native exact-decode artifact passes its 132,800 B workspace as a broad binding
through six dispatches. Retaining that allocation removes especially large
repeated host round trips. P1 has already changed the generated program and uses
a much smaller workspace, so its incremental opportunity is smaller.

A 128 B budget admits none of these allocations and safely streams. At 65,536 B,
native exact decode can retain the output but cannot admit its large workspace:
it remains correct without upload savings for that case. This is why the full
comparison uses 256 KiB. No admission guarantee is inferred from an arbitrary
nonzero budget.

Holding buffers to scope exit can extend host allocation lifetimes. In this
workload, full-model physical HAL peaks were unchanged: 1,341,888 B native and
1,210,496 B P1. That observation is not a guarantee for future graphs. The budget
limits aligned logical DDR reservations; the existing HAL cache independently
controls physical backing reuse and may use larger cached capacities.

### Simulator wall time

24 interleaved rounds per layout and setting, using the non-trace binary and
identical replay tokens. Each sample reports one prefill and the mean of three
decode steps. Entries are median ± median absolute deviation. Model process
startup is excluded from the step timers; first-use FFN work remains in prefill.

| Layout | Metric | Disabled | Enabled | Median change |
| --- | --- | ---: | ---: | ---: |
| Native | prefill, ms | 68.382 ± 0.468 | 68.293 ± 0.377 | -0.13% |
| Native | decode, ms/token | 27.058 ± 0.180 | 26.836 ± 0.235 | -0.82% |
| P1 transposed | prefill, ms | 72.499 ± 0.424 | 72.346 ± 0.309 | -0.21% |
| P1 transposed | decode, ms/token | 17.301 ± 0.131 | 17.378 ± 0.136 | +0.45% |

The payload reduction is deterministic. These small wall-time changes overlap
ordinary run-to-run variation; P1 decode was slightly slower in this sample.
There is no demonstrated material end-to-end simulator speedup, and these numbers
do not predict real NPU performance. The optimization remains opt-in.

## Reproduce

Using the retained workspace artifacts, run a standalone P1 decode:

~~~bash
source env.sh
RUN_DIR=$(mktemp -d "$PROJECT_ROOT/build/ffn-resident-XXXXXX")
build/m1/coral-ffn-runner \
    --artifact build/m5-p1-bxhl8mbv/catalog/real-decode \
    --inputs build/m3-model-ffn-results/model-ffn-1k4vkadq/capture/step-1-ffn-0/inputs.json \
    --weight-layout transposed \
    --ffn-weight-readback skip \
    --intermediate-residency-bytes 262144 \
    --repeat 10 \
    --output "$RUN_DIR/result.json"
~~~

Append the same two flags to a complete-FFN `coral-llama-runner` command. Member
matmuls alone do not enter this FFN residency scope. The optional weight budget,
host pool, HAL cache and static placement flags can be combined independently.

The full verifier consumes existing M3/M4/M5 fixtures and builds. It creates a
new evidence directory and a new JIT cache, without deleting prior artifacts:

~~~bash
source env.sh
cmake --build build/m1 -j4
cmake --build build/m6-memory -j4
python tests/runtime/verify_intermediate_residency.py \
    --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
    --layout-catalog build/m5-p1-bxhl8mbv/catalog \
    --bucket-evidence build/m5-p2-gbeyani2 \
    --real-fixtures build/m3-model-ffn-results/model-ffn-1k4vkadq \
    --fault-artifact build/m4-runtime-results/runtime-9b6tvve2/wrong-output \
    --valid-tiny build/m4-aot-results/aot-cvoknmn_/tiny \
    --rounds 24
~~~

`build/m6-memory` must be configured with `-DCORAL_MEMORY_TRACE=ON`; see the
[baseline guide](m6-memory-report.md) for its setup. On a new clone, generate the
equivalent fixtures using the [FFN artifact/runtime tests](m4-artifacts.md),
[model-region tests](m4-ggml-regions.md) and [P1/P2 tests](m5-optimization-test-report.md),
then pass their output directories instead of these local run names.

## Limits and follow-up

No writable data persists across FFN calls or tokens. Explicit activation
staging remains unchanged. The scope supports the pinned synchronous execution
model and the reviewed import set; it does not implement general host/device
coherence, asynchronous overlap, cross-FFN scheduling or TCM residency.
First-use output/workspace bytes are conservatively uploaded because the
dispatch ABI exposes allocation writability rather than precise per-kernel
read/write intent. Removing those uploads requires a separate proven access
contract. No quantized or SoC execution claim is made by this milestone.
