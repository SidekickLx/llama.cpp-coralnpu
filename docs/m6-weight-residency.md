# M6: budgeted immutable FFN weight residency

Status: the independent weight-residency gate is implemented and accepted.
Readback skipping remains opt-in and the residency budget defaults to **zero**.
The subsequent buffer-pool and [static placement](m6-static-placement.md) gates
are accepted separately. Writable intermediate residency remains future M6 work.

In the fixed stories260K F32 replay, full weight residency reduces FFN weight
uploads from **60 to 15** (75% fewer bytes), with zero weight readbacks.
A constrained pin-first policy reduces uploads to **51**; two-set LRU still
uploads **60** because the five-layer scan evicts each entry before reuse.
Same-layout logits are byte-identical, and reserved resident bytes stay within
the configured budget throughout the measured run.

Evidence: [portable results](m6-weight-residency-evidence.json).
Raw logs, transfer traces, logits, per-step statistics and timings are retained
at `build/m6-residency-results-m0lasdbp`.
The [memory baseline](m6-memory-report.md) and
[readback-only gate](m6-weight-readback.md) remain separate historical reports.

## Design

The owner is DeviceState: its backend owns the MPACT instance and a
`WeightResidency` planner. A new owning `PreparedFFNWeights` set receives a
monotonically assigned owner-local identity. That identity is the snapshot
generation; it is never derived from a host address or a sampled content hash.
The ordered gate/up/down matrices, physical lengths and layout belong to that
generation. Compatible M profiles share the same weights, while a new snapshot
or device owner cannot inherit their validity.

A resident allocation admits the three weights as one set. Each matrix starts
at a 64-byte-aligned offset; alignment padding counts against the byte budget.
Whole dispatch bindings can reuse resident matrices. A partial binding streams
through its normal staging path. Budgets too small for a complete set retain
no part of that set; partial-matrix admission is outside this first policy.

For a positive budget, dispatch proceeds as follows:

1. Validate the existing immutable-weight access/alias contract.
2. Reserve the full current dispatch's all-streaming footprint, including
   weights, activation and workspace, above the configured guest DMA trace area.
   This deliberately conservative bound ensures staging can always take priority.
3. Evict resident sets that would overlap staging, even if pinned. Find an
   aligned hole from high DDR downward for a new set, within both available DDR
   and the configured budget. Existing live allocations are never relocated.
4. Map eligible whole-weight bindings to their resident addresses. Upload on
   the first use of each matrix; later uses omit the upload. Other bindings
   follow the existing upload/writeback rules and same-dispatch alias handling.
5. Use the existing ELF loader, firmware ABI and execution hooks to run the
   Coral kernel. Read back writable bindings. Publish hit counters only after
   successful execution; failure clears residency and poisons the context.

~~~mermaid
flowchart LR
    H["Owning HAL weight snapshots<br/>owner + generation + layout"] -->|"first upload / after eviction"| R["Resident DDR weights<br/>aligned; byte-budgeted"]
    R -->|"reuse address on later tokens"| K["Coral kernel"]
    X["Host activation / workspace"] <-->|"normal per-dispatch staging"| K
    K -->|"read back result"| Y["Host result"]
    D["Snapshot destruction / replacement<br/>device reset / failure"] -->|"retire valid entries"| R
~~~

The pinned simulator exposes no public budgeted cache/address-binding interface.
Consequently `resident_dispatch.cc` adapts its small inline dispatch protocol
and replaces only the pointer/hash-based binding planner. It reuses upstream
ELF loading, simulator APIs, firmware request structures and observer hooks.
The adapted file retains its Apache-2.0 attribution and license in
[third-party notices](../THIRD_PARTY_NOTICES.md). Upstream source trees are not
patched for this change. The default and zero-budget paths still use the
previous upstream inline dispatcher.

The implementation uses the pinned simulator's 1 GiB DDR window. Its firmware
loader restricts ELF segments to ITCM/DTCM, so loading the next executable
does not overwrite resident DDR weights. Guest DMA trace memory is excluded
from staging. No DMA bandwidth, overlap or real hardware behavior is inferred.

## Policies and lifetime

- **pin-first**: protect the first admitted set from normal replacement; use
  least-recently-used replacement for the other admitted sets. If only the
  pinned set fits, all later sets stream. Staging pressure may still evict it.
- **lru**: all admitted sets participate in least-recently-used replacement.
- **Zero budget**: preserve the independently validated readback-only path.
- **Full budget**: all eligible sets can remain until release/invalidation.

At most 2,048 sets are retained per owner. The byte budget counts aligned
reserved weight extents, including a matrix admitted but not uploaded yet.
It does not count host snapshots, C++ metadata, total process RSS, firmware,
staging or other devices' memory. It also does not mean all budget bytes are
allocated in advance.

Destroying a weight snapshot retires its resident entry **before** its HAL
buffers can be freed or reused. Mutable GGML inputs still produce fresh owning
snapshots. Immutable registration may retain snapshots until explicit model
generation invalidation. DeviceContext reset preserves options and creates
a new owner; old externally retained modules/snapshots keep their original
owner and remain incompatible with the new one. Device destruction and
execution failure clear the corresponding resident state.

The execution model is still synchronous and confined to one host thread.
Only mathematically immutable weights are retained. Activation and workspace
are not reused by address, and no writable intermediate is claimed resident.
The read-only promise and alias checks do not prove arbitrary kernel machine
code cannot write its inputs; the validated FFN artifact contract remains the
semantic boundary.

## Enable and inspect

Use a complete FFN artifact catalog and a CPU-generated token replay:

~~~bash
source env.sh
RESIDENT_RUN="$(mktemp -d "$PROJECT_ROOT/build/residency-demo-XXXXXX")"
build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --mode coral --observation backend --ffn auto \
    --artifacts build/m5-p1-bxhl8mbv/catalog \
    --tokens build/m6-residency-results-m0lasdbp/cpu/tokens.txt \
    --ffn-weight-readback skip \
    --weight-residency-bytes 264192 \
    --weight-residency-policy pin-first \
    --output "$RESIDENT_RUN/run"
cat "$RESIDENT_RUN/run/summary.json"
~~~

These paths identify retained local acceptance artifacts. On a fresh checkout,
follow the [M4 region](m4-ggml-regions.md) / [M5 optimization](m5-optimizations.md)
workflows and substitute the generated catalog and CPU replay paths. No model
compilation or VMFB regeneration is required solely to change this runtime policy.

Both `coral-llama-runner` and `coral-ffn-runner` accept:

| Option | Default | Meaning |
|---|---|---|
| `--ffn-weight-readback` | `keep` | `skip` permits immutable FFN readback elimination |
| `--weight-residency-bytes` | `0` | Decimal bytes, 0 through 1,073,741,824; positive values require `skip` |
| `--weight-residency-policy` | `pin-first` | `pin-first` or `lru` |

The C++ equivalent, also exposed through GGML `Options::device_options`:

~~~cpp
coral::runtime::DeviceOptions options;
options.skip_ffn_weight_readback = true;
options.weight_residency_budget_bytes = 264192;
options.weight_residency_policy = coral::runtime::WeightResidencyPolicy::PinFirst;
coral::runtime::DeviceContext device(options);
~~~

The budget is a per-owner limit, not a guarantee that every weight fits. Current
staging requirements, alignment, the set admission rule and metadata capacity
can further restrict admission.

Summary counters distinguish:

- `ffn_weight_uploads_avoided` / `ffn_weight_upload_bytes_saved`: successful
  whole-binding reuse, cross-checked against actual simulator transfers.
- `ffn_weight_readbacks_skipped` / `ffn_weight_readback_bytes_saved`: the
  independent readback optimization.
- `weight_resident_bytes` / `weight_resident_peak_bytes`: current and peak
  reserved aligned weight extents. The GGML summary reports the latest device
  gauge and maximum individual-device peak, not a sum of concurrent devices.
- `weight_residency_evictions`: removed sets under replacement/staging pressure.
- `weight_residency_invalidations`: removed sets on release or explicit clear.
  Releasing an unadmitted set does not increment this counter.

Diagnostic `residency` events include an owner ID, generation, reason and
budget/current/peak bytes without exposing host pointers. All measured owners
end with zero reserved bytes.

## Measured model results

Same CPU-generated five-token prefill plus three decode inputs, 20 FFNs and
84 other matmuls per run. Each layer's weights contain 132,096 bytes (129 KiB).
Both native and P1/transposed layouts produce the following weight counts:

| Policy | Budget bytes | Peak reserved bytes | Uploads | Uploaded bytes | Readbacks |
|---|---:|---:|---:|---:|---:|
| keep | 0 | 0 | 60 | 2,641,920 | 60 |
| zero / readback-only | 0 | 0 | 60 | 2,641,920 | 0 |
| smaller than one set | 132,095 | 0 | 60 | 2,641,920 | 0 |
| one pinned set | 132,096 | 132,096 | 51 | 2,245,632 | 0 |
| two-set LRU | 264,192 | 264,192 | 60 | 2,641,920 | 0 |
| pin-first + rotation | 264,192 | 264,192 | 51 | 2,245,632 | 0 |
| five sets | 660,480 | 660,480 | 15 | 660,480 | 0 |
| unaligned two-set budget | 264,193 | 264,192 | 51 | 2,245,632 | 0 |
| full DDR-sized limit | 1,073,741,824 | 660,480 | 15 | 660,480 | 0 |

For this cyclic scan, one pinned layer gives the same transfer reduction as
pinning one plus rotating another. The second slot is not reused before it
is replaced, so the smaller 129 KiB budget achieves the same upload count.
This observation is specific to this access pattern, not a universal policy.

Full residency saves **1,981,440 upload bytes** versus readback-only execution.
The independent readback optimization saves **2,641,920 readback bytes** versus
keep. For the complete P1 model workload:

| Policy | Simulator payload write | Simulator payload read |
|---|---:|---:|
| keep | 6,931,456 | 6,931,456 |
| zero | 6,931,456 | 4,289,536 |
| pin | 6,535,168 | 4,289,536 |
| full | 4,950,016 | 4,289,536 |

Host copies, non-weight staging, firmware/scratch/control traffic, dispatch
signatures and instruction counts are unchanged. P1 executes 208 dispatches /
1,008,044 kernel instructions; native executes 256 / 1,504,628. Same-layout
logits are byte-identical to keep, with maximum CPU-reference errors
1.1444091796875e-5 (P1) and 8.58306884765625e-6 (native).

## Verification

- Normal and memory-diagnostic builds: **7/7 CTest tests each**.
- Policy unit cases: six scan/budget combinations; same-address replacement;
  layout/size rejection; independent owner; staging pressure evicts pinned data;
  explicit clear; oversized staging rejection; partial bindings; alignment.
  Pressure/overflow cases use a synthetic small address window, not a claim
  that the real model exhausts 1 GiB.
- 32 standalone cases: native/P1 x M=1/M=5 x exact/B=8 x
  keep/zero/undersized/one-set policies. Five calls per case compare against
  captured GGML CPU and official StableHLO outputs. Maximum absolute error
  8.344650268554688e-7, within atol=rtol=1e-4.
- Eight real-execution lifecycle controls: changing activation, sparse mutation
  at the same caller address, explicit snapshot replacement, reset and release.
  Across eight calls per policy, the reference uploads 24 weight matrices and
  the resident policy uploads 12; tracing and bitwise comparisons verify both.
- Eighteen GGML scheduler/layout cases with residency enabled: mutable and
  immutable weights, generation replacement, external consumers/views,
  callbacks/subdivision, stale metadata and disabled regions.
- Eighteen model layout/budget/policy cases from the table above. The verifier
  reconciles runtime hit counters, exact API bytes, every residency event's
  budget bound, final release and instruction/dispatch evidence.
- Four invalid CLI configurations are rejected.
- AOT execve tracing records only the runner and no compiler child. This gate
  does not rerun the prior M4/M5 filesystem-isolated deployment acceptance.
- llama.cpp remains unpatched at
  `9fba51d2c9a1b5cb5f0c47986c031334e2d7663a`.

## Performance

24 fresh-process rounds for each layout and keep/zero/pin/full policy. The
policy order rotates and layout order alternates. Memory tracing is compiled
out; normal runner statistics/observation remain enabled. Each process performs
one five-token prefill and three decode calls, with bytewise logit checks.
Decode is the median of each round's mean per-token time; prefill includes
first-use work inside inference.

| Layout | Policy | Median prefill ms | Median decode ms/token |
|---|---|---:|---:|
| native | keep | 67.3624 | 26.8229 |
| native | zero | 67.1465 | 26.8222 |
| native | pin | 67.5560 | 26.8573 |
| native | full | 67.6246 | 26.7503 |
| transposed | keep | 71.4391 | 17.2500 |
| transposed | zero | 71.6449 | 17.2879 |
| transposed | pin | 71.7247 | 17.2174 |
| transposed | full | 71.9306 | 17.3133 |

The differences are small and vary between runs. An earlier 24-round pass
measured P1 full residency slightly slower than keep, while another pass
measured it slightly faster. There is **no demonstrated repeatable end-to-end speedup**.
The default remains zero budget, with readback keep. Transfer savings are
independently demonstrated; these MPACT measurements are not hardware NPU
throughput, physical bandwidth or DMA overlap.

## Reproduce

Preserve the configured builds and existing artifact caches:

~~~bash
source env.sh
cmake --build build/m1 -j4
cmake --build build/m6-memory -j4
ctest --test-dir build/m1 --output-on-failure
ctest --test-dir build/m6-memory --output-on-failure
python tests/runtime/verify_weight_residency.py \
    --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
    --layout-catalog build/m5-p1-bxhl8mbv/catalog \
    --bucket-evidence build/m5-p2-gbeyani2 \
    --real-fixtures build/m3-model-ffn-results/model-ffn-1k4vkadq
~~~

The normal build requires `CORAL_MEMORY_TRACE=OFF` and the diagnostic build
`ON`; setup is documented in the baseline report. The verifier requires
`strace` and creates a new evidence directory each time. The supplied catalog,
bucket and fixture directories are outputs of the M3/M4/M5 acceptance flows;
substitute their new paths when regenerating them.

The subsequent [staging/output pool gate](m6-buffer-pools.md) is implemented
and accepted separately. [Static placement](m6-static-placement.md) has also
passed its gate. Writable cross-dispatch intermediate residency still requires
separate implementation and acceptance.
