# M6 step 1: memory accounting and case studies

This is a measured baseline for the design discussion, not completion of M6.
No weight-residency, pooling, placement or compiler optimization was added.
The later [weight readback gate](m6-weight-readback.md) is reported separately;
the measurements below remain the unoptimized step 1 baseline.

The most important result is that prepared-weight reuse currently saves host work,
but **does not avoid simulated weight uploads or readbacks**. All measured bindings
reach the Coral execution backend as writable, including mathematically read-only inputs.
Complete native FFN fusion can also move more data than the member path because
the compiled workspace is restaged in full at every dispatch.

Machine-independent aggregate evidence: [m6-memory-evidence.json](m6-memory-evidence.json).
Definitions and lifecycle requirements: [memory contracts](m6-memory-contracts.md).
Raw retained evidence: `build/m6-memory-results-zh9kmvob`. Byte values below are decimal bytes, not MiB.<br/>## Scope and verification

- Existing AOT code and captured stories260K F32 inputs; D=64, F=172.
- Decode M=1 and prefill M=5, native/P1, exact/B=8, fresh/prepared weights.
- Eight 20-call cases, a 100-call warm case, and two HAL device lifetimes.
- Three real-model replay cases: members, native full FFN, P1 full FFN.
- 638 traced VM calls / 1,658 successful real MPACT dispatches.
- All model outputs are bit-identical to the pre-step-1 M5 executable for the same policy.
- Standalone results compare with captured GGML CPU and official StableHLO outputs:
  maximum absolute error 8.344650268554688e-7, within atol=rtol=1e-4.
- Model logit errors versus CPU: 8.58306884765625e-6 for members/native FFN;
  1.1444091796875e-5 for P1.
- Trace validation reconciles calls, dispatches, logical bytes, payload bytes and
  allocation lifetimes. Five malformed-evidence cases are rejected.
- Both the default and diagnostic builds pass CTest 5/5.
- llama.cpp remains clean at its locked revision. This step changes no Coral/IREE
  source; pre-existing upstream Coral integration changes are retained.

Each trace is a fresh process. Instrumented timing includes JSON tracing overhead
and is intentionally not presented as a latency improvement. These are host-to-simulator
API bytes, **not** guest instruction memory accesses, physical bandwidth or DMA measurements.

## The three copy boundaries

```mermaid
flowchart LR
    G["GGML / caller host tensors"] -->|"prepare / update: host_to_hal"| H["IREE HAL buffers<br/>backed by host memory"]
    H -->|"payload_write before each dispatch"| S["MPACT simulated DDR"]
    S --> K["Coral kernel"]
    K --> S
    S -->|"payload_read for writable bindings"| H
    H -->|"hal_to_host"| V["Owning result vector"]
    V -->|"ggml_publish_copy"| O["GGML output tensor"]
    E["Firmware ELF + zero initialization"] -->|"firmware_write"| T["Simulated ITCM / DTCM"]
    C["Dispatch tables / request / scratch setup"] -->|"control_write / scratch_zero_write"| T
```

Host-to-HAL upload, HAL-to-host readback and GGML publication are distinct copies.
Do not add their counters to the simulator counters and call the result DDR traffic.
The HAL allocator's host/device classifications are memory-type accounting buckets:
both are backed by host memory in this simulator setup.

## Case A: a prepared P1 decode FFN

Profile: M=1, D=64, F=172. X and Y each contain 256 bytes. Each of the three
weights contains 44,032 bytes, for 132,096 bytes total.

Preparation transposes 132,096 bytes once, allocates/zero-initializes temporary
transpose storage, and copies those weights into three HAL snapshots. Every invocation
then copies X into a reused 256-byte HAL activation buffer and returns a 256-byte Y.

The compiled program has three dispatches:

| Dispatch | Role | Unique payload bindings | Upload | Readback |
|---|---|---|---:|---:|
| 0 | Up projection | X 256 + W_up 44,032 + workspace 1,408 | 45,696 | 45,696 |
| 1 | Gate projection and fused pointwise work | X 256 + W_gate 44,032 + workspace 1,408 | 45,696 | 45,696 |
| 2 | Down projection | workspace 1,408 + W_down 44,032 + Y 256 | 45,696 | 45,696 |
| Total | | | **137,088** | **137,088** |

The middle dispatch lists the workspace twice, but both bindings point to the same
allocation/range. The simulator aliases them within that dispatch, so the table counts
one transfer, not two. This is different from retaining that workspace across dispatches.

```mermaid
flowchart TB
    H["Host HAL buffers<br/>X + prepared weights + workspace"]
    H -->|"45,696 B upload"| D0["dispatch 0: up"]
    D0 -->|"45,696 B readback"| H1["Host HAL buffers<br/>workspace contains up result"]
    H1 -->|"45,696 B upload"| D1["dispatch 1: gate + pointwise"]
    D1 -->|"45,696 B readback"| H2["Host HAL buffers<br/>workspace contains FFN intermediate"]
    H2 -->|"45,696 B upload"| D2["dispatch 2: down"]
    D2 -->|"45,696 B readback"| H3["Host HAL buffers<br/>Y is available"]
    H3 -->|"256 B copy"| R["Caller-owned result"]
```

Per invocation, the 137,088 payload bytes in **each direction** break down as:

- Weights: 132,096 bytes (**96.36%**).
- Activation: 512 bytes (the same 256-byte X used in two dispatches).
- Workspace: 4,224 bytes (1,408 x 3).
- Final output: 256 bytes, including upload of its pre-execution storage.
- Additional traffic: firmware 6,864 bytes written; control 344 written / 504 read.
  Existing instruction-statistics reads are included in control.

First and warm invocations have the same simulator byte counts.
All ten binding occurrences are writable; observed read-only cache reuse is zero.
The compiled executable IR describes several bindings as ReadOnly, but the current
Coral command buffer builds its runtime writable flag from the buffer access/usage,
rather than using those per-export declarations. Our Upload uses default usage and
does not set the immutable + replicate sharing combination.

This is the highest-priority opportunity to discuss. Weight transfer is avoidable in
principle, but this step has **not** enabled or measured a safe immutable path.

## Case B: native decode and a large shared workspace

The native M=1 artifact contains three device-side transpose dispatches in addition
to three numerical dispatches. These are downstream lowering decisions; the original
StableHLO graph need not contain explicit transpose nodes.

It has one 132,800-byte workspace. Several compiler-level tensors are slices inside it,
but the dispatch ABI passes the entire workspace as a binding. All six dispatches
stage and read back that whole binding.

```mermaid
flowchart LR
    W["Native HAL weights<br/>3 x 44,032 B"] --> N["Native decode<br/>3 transpose + 3 numerical dispatches"]
    N <-->|"132,800 B whole workspace<br/>per dispatch, per direction"| H["Host workspace"]
    P["P1 prepared weights<br/>transposed once on host"] --> O["P1 decode<br/>3 numerical dispatches"]
    O <-->|"1,408 B whole workspace<br/>per dispatch, per direction"| S["Host workspace"]
```

| Per decode invocation | Native | P1 |
|---|---:|---:|
| Dispatches | 6 | 3 |
| Workspace capacity | 132,800 | 1,408 |
| Workspace payload per direction | 796,800 | 4,224 |
| Total payload per direction | 929,664 | 137,088 |
| Firmware writes | 13,008 | 6,864 |
| Control writes / reads | 648 / 1,008 | 344 / 504 |
| Logical steady-state X upload / Y readback | 256 / 256 | 256 / 256 |

P1 reduces this case's payload by **85.25%**. This measured reduction explains an
additional mechanism behind its decode benefit; it does not establish a hardware
latency speedup of the same percentage.

## Case C: prepared weights versus fresh preparation

Twenty calls reuse one module and equal input values. The fresh case constructs and
destroys a new prepared snapshot for every call; the prepared case retains one snapshot.

| Native policy | Host -> HAL bytes, 20 calls | HAL allocation requests | Simulator payload per direction, 20 calls |
|---|---:|---:|---:|
| decode-native-fresh | 2,647,040 | 101 | 18,593,280 |
| decode-native-prepared | 137,216 | 44 | 18,593,280 |
| prefill-native-fresh | 2,667,520 | 101 | 3,133,440 |
| prefill-native-prepared | 157,696 | 44 | 3,133,440 |

Preparation reuse saves 19 x 132,096 = **2,509,824 host-to-HAL bytes** and 57 HAL
allocation requests in either profile. It saves **zero simulator payload bytes** in
this baseline. Code cache hits, prepared-weight hits and device residency are separate facts.

## Case D: prefill and B=8 padding

| Per-call profile | Payload per direction | Workspace capacity | Firmware writes | Local scratch zeroing |
|---|---:|---:|---:|---:|
| Native M=5 exact | 156,672 | 6,912 | 7,872 | 8,192 |
| P1 M=5 exact | 156,672 | 6,912 | 13,600 | 40,960 |
| P1 capacity B=8 | 171,264 | 11,008 | 9,840 | 40,960 |

P1 does not reduce M=5 payload. Its selected kernels also require more firmware/setup
traffic than native M=5, consistent with the earlier caution that P1 is not universally
faster. This is a traffic observation, not a new isolated timing attribution.

For actual M=1 with B=8, each call zero-initializes a 2,048-byte padding vector,
copies 256 logical input bytes into it, uploads 2,048 bytes to HAL, and reads back
2,048 bytes before cropping to 256. Crop-by-resize does not copy the retained rows.
The result vector's allocation remains capacity-sized.

```mermaid
flowchart LR
    X["X: M=1<br/>256 B"] -->|"256 B host copy"| P["Zeroed padding: B=8<br/>2,048 B"]
    P -->|"2,048 B host-to-HAL"| H["HAL activation"]
    H --> K["3 dispatches<br/>171,264 B payload each direction"]
    K --> Y["HAL output<br/>2,048 B"]
    Y -->|"2,048 B HAL-to-host"| V["Result vector: capacity 2,048 B"]
    V -->|"resize; no tensor copy"| C["Logical Y: 256 B"]
```

Exact P1 decode uses 137,088 payload bytes per direction; B=8 uses 171,264,
an additional **34,176 bytes per direction** plus scratch initialization.
A profile count reduction is not evidence of a transfer reduction.

## Case E: real language-model replay

Same CPU-generated replay tokens, five-token prefill and three decode calls.
The member path runs three matmuls plus one SwiGLU VM call per FFN; it is not
a separate invocation for every primitive StableHLO operation.
The model has five layers. Its last prefill FFN uses M=1 after llama.cpp prunes
unneeded rows, so the twenty FFNs comprise four M=5 calls and sixteen M=1 calls.

| Strategy | VM calls | Dispatches | Host -> HAL | HAL -> host | GGML publication | Sim payload write | Sim payload read |
|---|---:|---:|---:|---:|---:|---:|---:|
| members | 164 | 276 | 1,172,032 | 122,432 | 122,432 | 11,156,608 | 11,156,608 |
| native-ffn | 104 | 256 | 1,088,512 | 48,128 | 48,128 | 19,612,672 | 19,612,672 |
| p1-ffn | 104 | 208 | 1,088,512 | 48,128 | 48,128 | 6,931,456 | 6,931,456 |

Native fusion reduces logical boundary copies but increases simulator payload by
**75.79%** versus members. P1 full FFN reduces simulator payload by **64.66%**
versus native FFN, and by **37.87%** versus members. These percentages describe
this replay and these artifacts only.

Additional simulator traffic, kept separate from tensor payload:

| Strategy | Firmware writes | Scratch zero writes | Control writes | Control reads |
|---|---:|---:|---:|---:|
| members | 591,584 | 32,768 | 30,016 | 46,368 |
| native-ffn | 566,304 | 32,768 | 27,808 | 43,008 |
| p1-ffn | 490,912 | 163,840 | 22,944 | 34,944 |

The raw evidence also contains per-operation, per-layer and prefill/decode totals
in each strategy's `*.layers.json`. The portable evidence includes phase and layer totals.
For example, layer 0 (its Coral-routed operations, excluding CPU-only operations):

| Strategy | Prefill payload per direction | Three decode calls payload per direction |
|---|---:|---:|
| members | 214,688 | 1,651,296 |
| native-ffn | 214,784 | 3,236,736 |
| p1-ffn | 214,784 | 859,008 |

All 1,940 real-model binding occurrences (716 members, 644 native FFN, 580 P1 FFN)
are writable. Thus no model case demonstrates immutable residency.

## Allocation and lifecycle findings

| Standalone P1 M=1 sequence | Calls | HAL allocation requests | Peak live requested tensor bytes | Outstanding allocations at exit |
|---|---:|---:|---:|---:|
| decode-p1-prepared | 20 | 44 | 134,016 | 0 |
| decode-long | 100 | 204 | 134,016 | 0 |

The 100-call run has four persistent allocations (three weights plus activation)
and two new HAL allocations per invocation (output and workspace). They are released,
so peak live requested tensor bytes stay **134,016**, while allocation requests keep
growing. It also requests a new 256-byte result vector on each call.

IREE's memory-type statistics report 132,352 host-class bytes peak and 1,664
device-class bytes peak here. These are not process RSS and not a measurement of
the simulator's memory footprint. No claim of fully bounded process memory is made.

Two recreated HAL contexts still use simulator identity 1. This directly confirms
that recreating a HAL context is not recreating the process-global simulator.
The sampled-hash issue is a **latent requirement before enabling the currently unused
read-only cache**, not a stale-output failure observed in the measured writable path.
The previous M5 documentation's stronger reset guarantee has been corrected.

## Design questions suggested by the evidence

1. Establish a real simulator invalidation contract before opting immutable snapshots
   into residency. A model generation alone cannot clear a lower-level cache.
2. Treat immutable weights, per-dispatch read-only inputs, and write-only outputs as
   different concepts. Residency, skipping readback, and skipping initial upload
   need separate correctness arguments.
3. Investigate exact binding ranges as well as residency: whole-workspace staging
   can amplify transfers even when compiled tensors only occupy slices.
4. Reuse existing IREE allocation facilities for the measured two transient HAL
   allocations, then address our padding/result interfaces and their ownership.
5. Keep placement decisions profile-specific. Native prefill and P1 decode have
   different data movement and setup behavior.

These are proposals for discussion; this commit implements none of these changes.

## Reproduction

The diagnostic configuration uses the same pinned simulator library and compiler
settings as the existing runtime build. Preserve both build directories.

```bash
source env.sh
cmake -S . -B build/m6-memory -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCORAL_BUILD_M2=ON \
  -DCORAL_MEMORY_TRACE=ON \
  -DCORALNPU_MPACT_SIMULATOR_LIB=/path/to/pinned/libcoralnpu_simulator_mpact.so
cmake --build build/m6-memory -j4

python tests/runtime/measure_memory.py \
  --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
  --layout-catalog build/m5-p1-bxhl8mbv/catalog \
  --bucket-evidence build/m5-p2-gbeyani2 \
  --real-fixtures build/m3-model-ffn-results/model-ffn-1k4vkadq \
  --baseline-build-dir build/m5-final-deployment-results/deployment-p0g9ne2d/rootfs/bin

# Use the new evidence directory printed by the previous command.
python tests/runtime/verify_memory_trace.py --evidence build/m6-memory-results-XXXX
```

These catalog directories are retained local M4/M5 evidence, not files shipped in Git.
The recorded baseline executable comes from the retained M5 deployment root, so rebuilding
the normal runtime does not replace that control. A new clone must prepare equivalent
AOT catalogs using the M4/M5 tools and select its own baseline executable directory.
Pass their paths explicitly; the measurement script never compiles or deletes artifacts.

For one call sequence:

```bash
CORAL_MEMORY_TRACE=build/new-memory.jsonl \
  build/m6-memory/coral-ffn-runner \
  --artifact build/m5-p1-bxhl8mbv/catalog/real-decode \
  --weight-layout transposed \
  --inputs build/m3-model-ffn-results/model-ffn-1k4vkadq/capture/step-1-ffn-0/inputs.json \
  --repeat 3 --output build/new-ffn-output.json

python tests/runtime/analyze_memory_trace.py build/new-memory.jsonl \
  --output build/new-memory-summary.json
```

Trace/output files must not already exist. The normal build has tracing disabled by
default, and setting the environment variable alone cannot enable a non-instrumented binary.
