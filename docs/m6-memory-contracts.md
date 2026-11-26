# M6 memory contracts and accounting

Status: step 1 baseline, the opt-in [weight readback gate](m6-weight-readback.md),
and [budgeted weight residency](m6-weight-residency.md).
[Staging/output pools](m6-buffer-pools.md) are also accepted as independent opt-ins.
The [static placement policy](m6-static-placement.md) is also accepted.
Writable-intermediate residency remains future work.

## Ownership and synchronization

The supported execution model remains F32, static shapes, one host thread, synchronous VM/HAL calls.
A successful call publishes an owning result only after device execution and ABI checks.
An execution failure poisons its context; no partial output or implicit CPU replay is allowed.

| Object | Owner and lifetime | Mutation and identity | Release / invalidation |
|---|---|---|---|
| GGML weights | Model / GGML buffer; borrowed during preparation | Cache identity includes ordered tensor, buffer, data, shape and layout; immutable registration is a caller promise | Caller invalidates between graph calls before replacement or mutation |
| Prepared weights | Owning HAL snapshots; retain DeviceState | Native or transposed ABI; share across compatible M profiles on the same device | Destroy snapshots on generation changes; never modify them in place |
| Caller activation | Caller; borrowed until synchronous Run returns | Values can change every invocation, including at the same address | No value caching permitted by the runtime contract |
| Module activation HAL buffer | Module; allocated on first call | Same shape/capacity, overwritten each call | Released with module; cannot share across device owners |
| Padding lease | Host pool; exclusive until RunRowsLeased completes | Full B x D logical range initialized on every checkout; copies only M rows | Returned after synchronous execution; shrinking M cannot expose an old tail |
| VM temporaries and output | IREE allocator / VM references | Optional upstream caching allocator reuses compatible exact-sized free buffers | Last VM/HAL reference returns storage; idle backing may remain cached; trim at owner destruction |
| TensorResult | Exclusive host-vector lease with shared ownership of its host pool | No reissue while a result is live; only logical size is exposed | Return at lease destruction; outlives module/reset/device; late returns to a closed pool are freed |
| Legacy caller result vector | Ownership detached from TensorResult without another copy | Capacity may be B x D; resize crops logical rows | Caller controls lifetime; detached storage is never silently reclaimed by the pool |
| GGML destination | Scheduler / graph allocation | Runtime result copied here after successful execution | Scheduler controls reuse, views and external consumers |
| Default simulator read-only cache | Process-global simulator backend | Host pointer + length + sampled content hash, **not** model generation | Not explicitly cleared by DeviceContext::Reset; see gap below |
| Opt-in FFN readback/residency backend | DeviceState owns MPACT and the residency planner; modules and snapshots retain that owner | Only owning FFN snapshots receive immutable sharing; dispatch aliases are checked; identities are owner-local monotonically assigned generations | Zero budget forgets the upstream cache each dispatch; positive budget retires owned entries on snapshot release, eviction or failure; Reset creates a new owner |
| Simulator writable staging | Dispatch-local address planning | Upload before run, read back after run; may alias within one dispatch | Address reuse alone does not establish cross-dispatch data validity |

A model generation and a device-owner identity are different from a simulator lifetime.
None may be treated as interchangeable. A future residency implementation needs explicit owner,
generation, capacity, valid/dirty ranges, synchronization and invalidation transitions.

## Important lower-layer gaps found during step 1

The pinned `runtime/sim/simulator_backend.c` holds a process-global `cached_sim`.
Its successful MPACT dispatch path reuses that instance. Recreating our HAL DeviceContext does
not destroy it or call `iree_hal_simulator_inline_forget`. Earlier comments claiming that
DeviceContext recreation clears this cache were too strong and have been corrected.

`simulator_inline.c` hashes all bytes only for bindings of at most 4096 bytes. Larger bindings
use 256 eight-byte samples. The source explicitly notes that sparse same-address changes can
go undetected. Dispatch read-only access is not a promise of immutability across calls:
activations and generated intermediate values also change. Reallocated weight snapshots can
also reuse addresses. Existing M5 numerical tests did not prove safety for arbitrary sparse updates.

The step 1 baseline FFN path marks all bindings writable and does not enter the read-only
cache. Consequently these observations do not establish a current sparse-update failure in that
path. They are correctness requirements before enabling immutable residency. Step 1 does not
enable it or claim a reproduced stale-output failure.

The opt-in readback policy resolves this gate without relying on sampled hashes.
Its simulator belongs to DeviceState and uses upstream dispatch APIs with the
original access flags. Each FFN call borrows the three immutable snapshots'
mapped host ranges until synchronous completion. Before dispatch, the backend
rejects writable overlaps, crossing ranges and any other read-only binding.
The scope admits only prepared FFN weights from the validated artifact ABI;
it does not prove arbitrary kernel machine code cannot write an input.

With a zero residency budget, the read-only cache is forgotten before and after every dispatch, including
failed dispatches, so every weight is uploaded again. This removes valid reuse
entries; it does not erase old bytes in simulated DDR. A retained-byte budget of
zero is therefore a reuse policy, not a claim that simulator memory is zeroed.
Generation replacement destroys old snapshots; owner reset cannot reuse their
device bindings. Old externally retained modules/snapshots keep their original
owner alive and cannot be mixed with the new owner. Execution failure still
poisons the runtime context.

With a positive budget, the backend uses its own address planner and the
upstream-derived dispatch protocol instead of the sampled-hash cache. A snapshot
generation identifies one ordered gate/up/down set; layout and physical lengths
are checked on reuse. Each matrix is aligned to 64 bytes, and a set is admitted
atomically. Whole bindings can hit; partial bindings stream. Destruction of
FFNWeightState retires the set before releasing its HAL buffers. No caller pointer
is a persistent identity, and no content hash establishes validity.

The planner first reserves the dispatch's complete all-streaming footprint above
the DMA trace region. Resident allocations occupy disjoint holes from high DDR
downward. Staging pressure may evict even pinned sets. The budget counts reserved
aligned weight extents, including admitted matrices not uploaded yet; it is not
valid payload bytes, host RSS, workspace capacity or total device allocation.
Each successful dispatch publishes hit counters; execution failure clears valid
residency and poisons the context. A later eviction never moves an existing live
allocation or introduces an uncounted device copy.

## Pool ownership and limits

The host pool is one bounded free-list of standard vectors per DeviceState.
It chooses a free vector with sufficient capacity, initializes the full logical
range and issues an exclusive TensorResult. The byte limit covers idle vector
capacity; at most 64 free vectors are retained. Live leases are outside that
idle limit and are separately counted. Reset creates another pool. Context
poisoning/destruction closes the old pool and discards idle storage; existing
successful results remain valid and release their data normally when destroyed.

The legacy Run/RunRows APIs detach their vector ownership without copying.
Their output storage therefore cannot return to the pool. GGML and the FFN
runner use RunLeased/RunRowsLeased, with publication only after validated
synchronous execution.

HAL pooling uses the pinned IREE caching allocator with a 1 MiB capacity
**trimming target** and 64 free-buffer slots. This is not a hard byte budget
or a total process-memory cap: live allocations and a retained large buffer
can exceed that target. Underlying allocator compatibility and exact byte size
govern reuse. Explicit host activation/weight uploads bypass this cache;
immutable/exported buffers are also excluded by upstream. Buffers remain
unavailable while HAL references are live. No upstream source is changed.

## Static policy decisions

Placement decisions contain shape/capacity/layout and weight-reuse eligibility,
not tensor data or addresses. The policy/catalog snapshot is immutable for a
registration. Member decisions are prepared before scheduler queries; JIT FFN
profiles are memoized before execution. Actual model-weight invalidation
continues to retire device/weight state independently.

A CPU admission decision happens before GGML splits and allocates the graph.
After splitting, a rejected FFN retains its original Coral member execution.
Runtime metadata/lifetime guards still run on every invocation. The policy's
logical boundary estimate must not be interpreted as simulator traffic or a
device-residency guarantee. See the policy report for limits and measured costs.

## Accounting boundaries

1. **Host work:** semantic bytes copied by weight transpose, padding, result publication;
   vector capacity requested/zero-initialized is reported separately. A zero-init count is not
   an additional upload, and crop-by-resize is not a tensor copy. These are source-level byte
   counts, not CPU cache-line or allocator-overhead measurements.
2. **Host <-> HAL:** existing explicit input/weight copies and output readback. Both devices
   share a host-visible heap, so an H2D API name here does not imply a physical bus transfer.
3. **Host <-> simulated memory:** exact sizes passed to simulator write_mem/read_mem,
   separated into binding payload, firmware ELF/zeroing, local scratch zeroing, and control/observer traffic.
   Control includes dispatch tables, requests and existing instruction-statistics reads.
4. **Guest loads/stores and DMA:** not counted. Host simulator API transfers do not measure
   physical DDR bandwidth, TCM accesses made by kernels, cache misses, or DMA overlap.

Do not add these layers and call the sum hardware traffic. Report both direction and layer.
Firmware metadata caching does not imply firmware bytes remain resident: the pinned ELF loader
still writes PT_LOAD segments on every dispatch.

## Instrumentation and attribution

Configure `CORAL_MEMORY_TRACE=ON` and set `CORAL_MEMORY_TRACE` to a **new** JSONL filename.
Both are required. The normal build compiles the boundary events to no-ops.
Linux linker `--wrap` records the actual allocator, dispatch, ELF loader and simulator memory
calls in the pinned static libraries. No upstream source is changed by this step; existing Coral integration changes in IREE are retained.

The recorder forwards each call exactly once, streams records without retaining transfer history,
and never writes host pointers, tensor values, model paths or credentials. Simulated numeric
addresses are architectural addresses, not host addresses. A trace I/O or mapping error terminates
the diagnostic run instead of presenting incomplete accounting as valid.

Allocation IDs cover outer logical HAL allocation requests and retire when
their final active reference returns storage. Nested cache-to-heap calls do not
count a second logical request. Separate backing IDs record actual heap-buffer
creation/destruction, including retained idle blocks; the analyzer checks both
lifetimes and reports physical allocation count/payload high-water. These
payload bytes exclude allocator metadata and are not simulator DDR usage.
Input and output spans are recorded per invocation. Bindings carry allocation ID, byte offset,
length and access mode, which permits alias-aware reconstruction. Final-output attribution applies
only to its last dispatch; other anonymous slots remain internal/workspace.

A read-only binding with no observed upload is called **read-only transfer avoided**.
Same-dispatch alias reuse is excluded. This is observed transfer behavior, not an internal
cache hit/miss counter. Cache refresh versus initial admission cannot be reliably separated
without an upstream cache event interface, so no fabricated distinction is reported.

Heap statistics come from IREE's enabled allocator statistics. They cover tensor-buffer backing
allocations, not total process RSS, VM objects, C++ vectors or the simulator's own host memory.
Host-vector requests are separately counted. Stable HAL high-water is not proof of bounded
simulator cache or total process memory.

The evidence checker reconciles dispatch/call counts, logical copies, per-binding versus total
payload bytes, allocation/free pairs, and full trace completion. Traced timings include JSON
instrumentation and must not be used as an optimization speedup result.
