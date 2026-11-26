# M6: host staging/result pools and HAL allocation reuse

Status: the independent buffer-pool gate is implemented and accepted. Both
options default to **off**. The subsequent [static placement policy](m6-static-placement.md) is accepted
separately; writable intermediate residency remains a future M6 task.

For the fixed stories260K F32 replay, enabling both pools reduces actual HAL
backing allocations from **231 to 53**, and runtime host-vector allocations
from **104 to 2**. Logical allocation requests, copies, simulator traffic and
same-layout logits remain unchanged. These results establish allocation reuse;
they do not establish a consistent end-to-end speedup.

Evidence: [portable measurements and source hashes](m6-buffer-pools-evidence.json).
Raw logs, traces, logits and timing samples are retained in
`build/m6-pools-results-5ad6bc29`. The previous [weight-residency report](m6-weight-residency.md)
and [memory baseline](m6-memory-report.md) are historical comparisons.

## Architecture and ownership

The implementation reuses IREE's existing
`iree_hal_caching_allocator_create_with_pools` for VM-owned output/workspace
allocations. Application-owned host padding and result vectors use a small
free-list with exclusive leases; there is no new raw-memory allocator.

~~~mermaid
flowchart LR
    X["Caller activation"] --> P["Optional host padding lease<br/>initialize full B x D range"]
    P --> U["Module activation HAL buffer<br/>overwrite each invocation"]
    U --> V["IREE VM / Coral dispatch"]
    H["IREE caching allocator<br/>free compatible HAL buffers"] <-->|"acquire / last reference released"| V
    V --> D["Existing simulator staging<br/>upload / execute / read back"]
    D --> R["Exclusive host result lease"]
    R --> G["Copy into GGML destination<br/>after successful validation"]
    G --> F["Return host storage to free-list"]
    F --> P
    F --> R
~~~

The diagram shows storage ownership rather than a new execution schedule.
Host/HAL caching does not skip the simulator's per-dispatch transfers.
The independent weight-residency policy can still skip eligible weight uploads.

### Host vectors

`--host-buffer-pool-bytes N` enables up to N bytes of **idle vector capacity**
per device owner, with at most 64 idle vectors. N defaults to zero and is
limited to 1 GiB. Live leases are accounted separately and may exceed this
idle-cache limit. This is not a total process-memory budget.

The free-list selects the smallest available sufficient capacity. Every
checkout initializes the whole logical range, including padding tails when M
shrinks. `TensorResult` is move-only and keeps its storage exclusive until
release. Cropping changes the exposed element count without another copy.

A result retains only its host pool, not the VM, HAL device or simulator.
Closing a pool drops idle storage; already successful results remain valid.
Late releases to a closed pool free their vectors. Context failure closes the
pool, and device reset creates a new owner/pool. Externally retained old
modules retain their original device, as before.

GGML and the standalone FFN runner use `RunLeased` / `RunRowsLeased`. The
existing `Run` / `RunRows` vector APIs remain available: they detach vector
ownership without copying. Detached output cannot be reused by the pool
behind a live caller-owned vector. Padding may still be reused on that path.

~~~cpp
coral::runtime::DeviceOptions options;
options.host_buffer_pool_bytes = 8192;
options.hal_buffer_cache = true;
coral::runtime::DeviceContext device(options);

// After loading a module and preparing its weights:
auto output = module.RunRowsLeased(activation, weights);
// output.data() and output.size() remain valid until this lease is released.
~~~

The runtime remains synchronous and confined to one host thread; leases do
not introduce concurrent execution.

### HAL buffers

`--hal-buffer-cache on` wraps the base host-visible heap for VM-owned
allocation requests. Explicit module activation and prepared-weight uploads
continue to use the base heap. Upstream excludes immutable, exported and
replicated buffers from caching and reuses compatible exact-sized free
buffers only after the last HAL reference releases them.

The configuration is **64 free buffers and a 1 MiB trimming target**.
The pinned IREE allocator does not make that target a hard byte cap: live
allocations and retained large buffers can exceed it. We do not rely on an
allocation-size cutoff as an enforced limit. Cache trimming at owner
destruction and the final allocator release free the remaining backing
allocations. No upstream source patch is required.

## Allocation and memory results

The model workload is five prefill tokens followed by three decode steps:
20 FFN calls plus 84 matmuls, for 104 VM invocations. Values below hold for
both layouts and all three tested weight policies: original readback,
skip-readback with zero residency, and full residency.

| Pool mode | Logical HAL requests | HAL backing allocations | Host vector allocations | Host reuses |
| --- | ---: | ---: | ---: | ---: |
| off | 231 | 231 | 104 | 0 |
| host (8 KiB) | 231 | 231 | 2 | 102 |
| hal | 231 | 53 | 104 | 0 |
| both | 231 | 53 | 2 | 102 |
| tiny host (128 B) + hal | 231 | 53 | 75 | 29 |

The tiny cache can still retain small attention-projection outputs. It is
not expected to have zero hits. Its measured idle high-water is exactly
128 B; the 8 KiB pool's idle high-water is 3,328 B, with a separately measured
live-lease high-water of 2,048 B. These two maxima need not occur together.

Retaining free HAL buffers trades memory for fewer allocations:

| Layout | HAL backing payload peak, off | HAL backing payload peak, both | Increase |
| --- | ---: | ---: | ---: |
| Native | 1,175,296 B | 1,341,888 B | 166,592 B |
| P1 transposed | 1,175,296 B | 1,210,496 B | 35,200 B |

These are backing payload bytes, excluding allocator metadata. They are not
process RSS, simulator DDR usage or a new device-memory budget. The trace
assigns separate IDs to logical acquisitions and physical backing lifetimes;
nested cache-to-heap requests are not double-counted. All traced runs finish
with zero live logical HAL allocations and zero live backing allocations.

A repeated P1 FFN with logical M=1 and compiled capacity B=8 also demonstrates
a stable post-warmup allocation count:

| Invocations | HAL backings, off | HAL backings, both | Host vectors, off | Host vectors, both |
| --- | ---: | ---: | ---: | ---: |
| 20 | 44 | 6 | 40 | 2 |
| 100 | 204 | 6 | 200 | 2 |

The HAL backing payload peak stays at 147,200 B in these four runs.
The pooled host idle and live-lease high-waters are each 4,096 B, measured
separately. More invocations do not increase either pooled allocation count.

## Correctness and acceptance

| Coverage | Result |
| --- | --- |
| CTest, normal and diagnostic builds | 8/8 passed in each build |
| Standalone FFN | 32 layout/M/capacity/pool combinations, 20 repetitions each |
| Held results and runtime lifecycle | 16 profiles with two device generations each |
| GGML scheduler | 18 layout/scenario combinations with pools and residency enabled |
| Complete language model | 30 layout/weight-policy/pool combinations |
| Long loops | 20 and 100 calls, with pools disabled/enabled |
| Invalid CLI controls | 3 rejected |
| Malformed trace controls | 8 rejected |
| AOT process launch trace | Exactly one execve; no compiler subprocess |

Standalone controls cover native/P1 layouts, M=1/5, exact/B=8 capacity,
both pools independently and together. Results match both captured GGML and
StableHLO reference outputs within atol=rtol=1e-4; the largest absolute error
is **8.344650268554688e-7**.

Lifecycle controls hold results across later invocations, shrinking logical M,
weight mutation, reset and device destruction. They verify independent live
storage, zeroed tails, legacy-vector ownership and invalid-binding rejection.
The small pool unit test also verifies close/late-release behavior; it does
not inject a new simulator failure. Existing adapter failure tests remain in
CTest.

Scheduler controls cover mutable/immutable weights, model-generation changes,
external consumers, external views, callbacks, callback subdivision, stale
metadata and disabled fusion. Tests use the clean pinned llama.cpp revision
`9fba51d2c9a1b5cb5f0c47986c031334e2d7663a` without observer patches.

Same-layout model logits are byte-identical across pool modes, and six
pools-off model outputs also match the preceding weight-residency milestone
byte for byte. Maximum absolute error versus CPU is 8.58306884765625e-6
(native) and 1.1444091796875e-5 (P1). Dispatch/instruction counts stay at
256/1,504,628 for native and 208/1,008,044 for P1. Weight-residency counters,
host copy/initialization bytes and simulator transfer bytes are unchanged
for a fixed weight policy.

The AOT check proves this runtime did not spawn a compiler; it is not a
repeat of the earlier filesystem-isolated compiler-removal deployment test.

## Timing

The normal build has memory diagnostics compiled out. Each configuration runs
24 complete model replays, rotating pool order and alternating layout order.
Full weight residency is held fixed. Every timed replay has byte-identical
logits to its layout's reference. Decode values are the median of each
replay's three-step mean; prefill values are replay medians.

| Layout | Pool mode | Prefill ms | Decode ms/token |
| --- | --- | ---: | ---: |
| Native | off | 67.634 | 26.783 |
| Native | host | 67.612 | 26.812 |
| Native | hal | 67.735 | 26.842 |
| Native | both | 67.982 | 26.809 |
| P1 transposed | off | 72.126 | 17.318 |
| P1 transposed | host | 71.929 | 17.220 |
| P1 transposed | hal | 72.031 | 17.207 |
| P1 transposed | both | 72.041 | 17.155 |

P1 both-pools decode is about 0.94% lower than off in this run; native
both-pools decode is about 0.09% higher. The previous complete rehearsal
showed a smaller P1 difference. These small and variable differences do not
establish a consistent speedup. Both options remain opt-in. This is MPACT
simulator wall time, not real NPU performance.

## Run and reproduce

From the existing configured WSL workspace:

~~~bash
source env.sh
POOL_RUN="$(mktemp -d "$PROJECT_ROOT/build/pool-demo-XXXXXX")"
build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --mode coral --observation backend --ffn auto \
    --artifacts build/m5-p1-bxhl8mbv/catalog \
    --tokens build/m6-pools-results-5ad6bc29/cpu/tokens.txt \
    --ffn-weight-readback skip --weight-residency-bytes 660480 \
    --host-buffer-pool-bytes 8192 --hal-buffer-cache on \
    --output "$POOL_RUN/run"
~~~

Omit the two weight flags to evaluate the pools with the original weight
policy. Set the host budget to zero and HAL cache to off to disable both
pools. These switches are also available in `coral-ffn-runner`.

Rebuild incrementally and run the full gate without clearing existing builds:

~~~bash
source env.sh
cmake --build build/m1 -j4
cmake --build build/m6-memory -j4
ctest --test-dir build/m1 --output-on-failure
ctest --test-dir build/m6-memory --output-on-failure
python tests/runtime/verify_buffer_pools.py \
    --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
    --layout-catalog build/m5-p1-bxhl8mbv/catalog \
    --bucket-evidence build/m5-p2-gbeyani2 \
    --real-fixtures build/m3-model-ffn-results/model-ffn-1k4vkadq
~~~

`build/m1` requires `CORAL_MEMORY_TRACE=OFF` and `build/m6-memory` requires
`ON`; configuration is documented in the memory baseline report. The verifier
uses `strace` and creates a fresh evidence directory on every run.
The paths above are retained local M3/M4/M5 outputs, not files distributed in
Git. For a fresh clone, follow the README setup and those acceptance flows,
then substitute the newly generated catalog, fixture and bucket paths.

The subsequent [static placement policy](m6-static-placement.md) is accepted
separately, using explicit profile rules and measured evidence. Writable cross-dispatch
intermediate residency still needs its own ownership and synchronization
contract and validation.
