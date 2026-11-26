# M6: immutable FFN weight readback

Status: the readback-only gate is implemented and accepted. It is **opt-in** and
uses a zero cross-dispatch weight-residency budget. Budgeted residency, buffer
pools, placement policy and writable intermediate residency remain separate work.
The subsequent [budgeted residency gate](m6-weight-residency.md) is implemented
separately; all measurements on this page retain the zero-budget policy.

In the fixed stories260K F32 replay, 20 FFN calls still upload their three
weights 60 times, but read them back **zero times instead of 60**. This saves
2,641,920 bytes of simulator payload readback in both native and P1 layouts.
Same-layout logits are bit-identical. Local simulator timings do not establish
a repeatable end-to-end speedup.

Portable results and binary/source hashes:
[m6-weight-readback-evidence.json](m6-weight-readback-evidence.json).
Raw evidence is retained at `build/m6-readback-results-ry579pov`.
The [step 1 report](m6-memory-report.md) remains the unoptimized baseline.

## Implementation and scope

The policy reuses upstream IREE/Coral buffer-sharing flags, execution backend
callbacks, MPACT creation/destruction, inline dispatch and cache invalidation.
It changes no upstream source and does not require diagnostic linker wrappers
in a normal build.

1. `PreparedFFNWeights` owns snapshots of gate, up and down. When the option is
   enabled, only these snapshots receive `SHARING_IMMUTABLE | SHARING_REPLICATE`.
   The current Coral command buffer translates those flags to read-only dispatch
   bindings. Caller and GGML weight storage are not marked immutable by this step.
2. The synchronous FFN call maps its three snapshots and lends their byte ranges
   to `WeightReadbackBackend`. Before execution, the backend checks actual
   dispatch flags/ranges: no writable overlap, no boundary-crossing alias, no
   overlapping snapshot ranges, and no unrelated read-only binding.
   Same-range read-only aliases follow upstream physical-transfer accounting.
3. The backend invokes the existing upstream dispatcher, which omits readback
   for those read-only bindings. Activation, workspace and output transfers
   retain their previous behavior, including staging between dispatches.
4. The backend forgets the upstream read-only cache **before and after every
   dispatch**, including a failed dispatch. All weights must upload again.
   This avoids relying on pointer identity or the upstream sampled-content hash.
5. DeviceState owns the MPACT simulator. Reset preserves the policy and creates
   a new owner; old retained modules/snapshots keep their old owner and cannot
   be mixed with the new context. Destruction forgets and destroys the simulator.

The read-only declaration is a semantic promise from the validated, pure FFN
artifact/ABI and private owning snapshots. The guard checks the lowered runtime
access flags and aliases; it is **not a machine-code proof** that an arbitrary
kernel cannot write an input. Loading arbitrary untrusted kernels is outside
this contract. Runtime execution failures still poison the context.

A zero residency budget means no valid reusable weight entry survives the
dispatch boundary. It does not mean old physical bytes in simulated DDR are
erased or that simulator RSS is zero. The backend and upstream simulator helpers
remain confined to one host thread.

~~~mermaid
flowchart LR
    W["Prepared owning FFN weights"] -->|"validate immutable flags and aliases"| G["Readback guard"]
    G -->|"upload every dispatch"| D["MPACT weights"]
    X["Host activation / workspace"] <-->|"original staging rules"| K["Coral kernel"]
    D -->|"read by kernel"| K
    K -->|"output readback"| Y["Host result"]
    K --> F["Forget read-only cache after dispatch"]
~~~

The omitted edge is the weight readback from MPACT to the host snapshot.
Module/code caching and host prepared-weight caching continue independently.

## Enable and inspect

The default is `keep`. Both runners accept `--ffn-weight-readback keep|skip`.
For a complete FFN model catalog, use backend observation and FFN auto:

~~~bash
source env.sh
READBACK_RUN="$(mktemp -d "$PROJECT_ROOT/build/readback-demo-XXXXXX")"
build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --mode coral --observation backend --ffn auto \
    --artifacts build/m5-p1-bxhl8mbv/catalog \
    --tokens build/m6-readback-results-ry579pov/cpu/tokens.txt \
    --ffn-weight-readback skip \
    --output "$READBACK_RUN/run"
cat "$READBACK_RUN/run/summary.json"
~~~

Those catalog/replay paths refer to the retained local acceptance inputs.
On another checkout, generate a complete FFN catalog using the
[M4 region](m4-ggml-regions.md) or [M5 optimization](m5-optimizations.md) workflow,
and substitute the catalog and CPU replay paths. A catalog without complete
FFN artifacts cannot demonstrate this optimization.

The summary should report `ffn_weight_readbacks_skipped=60` and
`ffn_weight_readback_bytes_saved=2641920` for this replay.
These count simulator payload readback, not host-to-HAL copies or bus bandwidth.
This first gate uses `weight_residency_budget_bytes=0`. The subsequent residency
guide documents the optional nonzero budget.

The standalone `coral-ffn-runner` accepts the same switch with its existing
`--artifact`, `--inputs`, `--output` and optional layout/capacity arguments.

C++ callers opt in before constructing a context:

~~~cpp
coral::runtime::DeviceOptions options;
options.skip_ffn_weight_readback = true;
coral::runtime::DeviceContext device(options);
~~~

For GGML registration, set `Options::device_options.skip_ffn_weight_readback`.
This does not imply `immutable_model_weights`: mutable GGML weights still
receive fresh owning snapshots, while immutable registration may cache snapshots
until explicit model-generation invalidation.

## Acceptance coverage

- Normal and memory-diagnostic builds: CTest **6/6 each**.
- Nine alias/range checks: valid weights; writable weight; writable subrange;
  crossing alias; unrelated read-only binding; overlapping snapshots; empty
  binding; address overflow; legal covering read-only duplicate.
- Eight standalone profiles: native/P1 x M=1/M=5 x exact/B=8, five calls per
  policy. Compare against captured GGML CPU and official StableHLO outputs.
  Maximum absolute error: 8.344650268554688e-07, within atol=rtol=1e-4.
- Lifecycle controls in all eight profiles: eight calls per policy over two
  device generations, changing activations, sparse same-address weight mutation
  followed by snapshot replacement, and DeviceContext reset. C++ checks
  bit-identical results; actual transfer traces prove every required upload
  occurs after replacement/reset.
- Eighteen GGML scheduler/layout pairs: mutable, immutable, weight generation,
  external consumer, external view, callbacks, callback subdivision, stale
  metadata and disabled regions. These reuse the existing planner/scheduler
  acceptance cases with the new policy enabled.
- Two complete-model layout pairs, same five-token prefill and three decode
  inputs. Each run executes 20 FFNs plus 84 matmuls. Logits are byte-identical
  to the same-layout `keep` policy; CPU maximum logit errors are
  8.58306884765625e-6 (native) and 1.1444091796875e-5 (P1).
- Runtime counters reconcile with actual simulator API transfers. Dispatch
  signatures, non-weight transfers, host copies and instruction counts stay
  unchanged; no failed dispatch, observer error or host executable fallback.
- 24 fresh-process timing rounds per policy/layout, memory tracing compiled
  out, alternate keep/skip order. Every timed run checks raw logits again.
- AOT `strace execve` evidence has exactly one invocation (the runner), with no
  compiler child. This is a launch check; the compiler-free filesystem
  deployment acceptance from M4/M5 is not rerun by this gate.
- llama.cpp is clean at locked revision
  `9fba51d2c9a1b5cb5f0c47986c031334e2d7663a`.

## Transfer and execution evidence

The following table counts only the three FFN weight matrices:

| Policy | Weight uploads | Uploaded bytes | Weight readbacks | Readback bytes |
|---|---:|---:|---:|---:|
| keep | 60 | 2,641,920 | 60 | 2,641,920 |
| skip | 60 | 2,641,920 | 0 | 0 |

Each layer's weights contain 132,096 bytes. This gate reduces no upload bytes.
Activation/workspace/output synchronization, firmware loading, scratch zeroing
and control traffic are unchanged.

| Complete-model layout | Payload write, both policies | Payload read, keep | Payload read, skip | Dispatches | Kernel instructions |
|---|---:|---:|---:|---:|---:|
| native | 19,612,672 | 19,612,672 | 16,970,752 | 256 | 1,504,628 |
| P1/transposed | 6,931,456 | 6,931,456 | 4,289,536 | 208 | 1,008,044 |

For the standalone exact P1 decode case, each invocation still uploads
137,088 payload bytes. Readback drops from 137,088 to **4,992 bytes**:
activation 512, workspace 4,224 and output 256. The 132,096 weight bytes are
the only omitted readback. This explains the optimization at a single FFN
boundary without conflating it with host preparation or full-model work.

## Performance

The medians below use the normal build, with memory instrumentation compiled out.
Each round starts a fresh process, performs one five-token prefill and three
decode calls. Decode is the mean per-token wall time within each round, then
the median across 24 rounds. Existing runner observation/statistics remain enabled.
Prefill includes first-use work within the inference step.

| Layout | Policy | Median prefill ms | Median decode ms/token |
|---|---|---:|---:|
| native | keep | 67.5154 | 26.9022 |
| native | skip | 67.2601 | 26.7467 |
| transposed | keep | 71.6189 | 17.2531 |
| transposed | skip | 71.5643 | 17.2515 |

The P1 decode difference is negligible. Native's sub-percent difference does
not establish a repeatable performance improvement; an earlier 24-round run
also showed near-equal timings. Keep the default disabled and judge a future
deployment using its own end-to-end measurements.

These are software MPACT timings on one host, not hardware NPU throughput,
DDR bandwidth, DMA overlap or guest load/store traffic. Measured simulator
transfer savings are valid independently of the timing result.

## Reproduce the acceptance

Use existing configured builds and retained AOT artifacts; do not clean them:

~~~bash
source env.sh
cmake --build build/m1 -j4
cmake --build build/m6-memory -j4
ctest --test-dir build/m1 --output-on-failure
ctest --test-dir build/m6-memory --output-on-failure
python tests/runtime/verify_ffn_weight_readback.py \
    --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
    --layout-catalog build/m5-p1-bxhl8mbv/catalog \
    --bucket-evidence build/m5-p2-gbeyani2 \
    --real-fixtures build/m3-model-ffn-results/model-ffn-1k4vkadq
~~~

The normal build must have `CORAL_MEMORY_TRACE=OFF`; the diagnostic build must
have it `ON`. See the [baseline reproduction](m6-memory-report.md) for diagnostic
build setup. The verifier requires `strace`. Its inputs are outputs of the M3
model capture, M4 region, M5 P1 and M5 P2 acceptance workflows; substitute new
paths when regenerating those fixtures. The verifier always creates a new
evidence directory and never overwrites earlier results.

The follow-up [residency gate](m6-weight-residency.md) implements explicit
identity/generation/layout and budget controls, with independent acceptance.
Intermediate residency and buffer pooling still require their own gates.
