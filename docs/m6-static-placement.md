# M6: static placement policy

Status: implemented and accepted as an independent, opt-in M6 gate.
No llama.cpp or other upstream source patch is required. The default remains
the previous supported-profile placement.

Evidence: [portable measurements and source hashes](m6-static-placement-evidence.json).
All raw logs, memory traces, model outputs, policy reports, JIT artifacts and
timings are retained in `build/m6-placement-results-zedjco_o`.

## Scope and scheduler boundary

This opt-in policy extends the existing GGML scheduler. It does not introduce
another scheduler, alter upstream sources, or move numerical work into IREE's
host device.

1. Before graph splitting, the backend checks structural compatibility and its
   in-memory member catalog, then applies a cached profile admission decision.
   Declined members remain available to GGML's CPU backend.
2. After splitting, the existing FFN legality/lifetime planner runs unchanged.
   For a legal region, policy may select the complete Coral FFN or preserve
   its individual Coral members. This stage cannot move a region back to CPU.
3. Live metadata, alias and scheduler-generation guards remain mandatory on
   every actual invocation. A stale plan or execution failure is never treated
   as permission to replay partially executed work on CPU.

Per-member admission may split an otherwise recognizable FFN. The first
policy does not perform a global search for the best partition, anticipate
future users from tensor names, or promise atomic CPU placement of a whole FFN.

## Policy v1

The runner accepts an optional `--placement-policy FILE`. Absence preserves
the previous supported-profile placement and strict dispatch checks.
The JSON file has exactly these fields:

~~~json
{
  "schema": "coral.placement-policy.v1",
  "min_matmul_macs": 8192,
  "max_amortized_boundary_bytes": 262144,
  "max_ffn_padding_overhead_percent": 100,
  "expected_weight_reuse": 4
}
~~~

The numbers above demonstrate a deployment policy; they are not calibrated
hardware-optimal thresholds. All limits except expected reuse may be zero:
zero disables the MAC floor or byte ceiling; zero padding overhead permits
only exact shapes. Expected reuse is an explicit caller assumption in
1..1,000,000 and is applied only with the immutable-model-weights contract.
Only leaf tensors backed by a WEIGHTS buffer qualify, matching the runtime's
prepared-snapshot rule. Mutable/dynamic operands always use reuse=1. All numbers are exact nonnegative integers;
unknown fields, duplicate keys, invalid values and overflow are rejected.

For matmul, MACs = M*K*N. For FFN, MACs = 3*M*D*F (pointwise work is not
included in this MAC count). The FFN padding gate compares
100*(B-M) against max_percent*M. The limits use logical useful MACs.

The logical boundary estimate is:

~~~text
activation bytes + result bytes + ceil(weight snapshot bytes / expected reuse)
~~~

This measures amortized host-to-HAL weight snapshot preparation and tensor
boundary volume. It is not simulated DDR traffic, an execution-time estimate,
a physical memory peak or a claim that weights are resident on the device.
For FFN, activation/result bytes cover compiled capacity B, while the three
weight matrices contain 3*D*F F32 values. For pointwise, all source tensors
and the output count as boundary bytes; weight reuse has no effect.
Internal workspace traffic, layout conversion and graph-wide transfer
interactions remain in the measured baseline, outside this first heuristic.

Checks are ordered: existing legality/artifact availability, FFN padding,
matmul/FFN useful MAC floor, then amortized boundary ceiling. Equality passes.
A policy can only narrow admission; it cannot authorize an unsupported dtype,
layout, operation or missing member artifact.

## Planning, reuse and evidence

The registration owns an immutable policy snapshot and eagerly precomputes
member and AOT FFN profile decisions. Capability queries perform metadata
checks and in-memory lookups: no file access, compiler invocation, simulator
execution or tensor-value inspection. Shape keys select different entries;
weight-reuse eligibility is also part of the key. No tensor addresses or model
data are stored in the decision cache. At most 4,096 profiles are retained;
exceeding that limit is an explicit configuration/planning error.

With JIT enabled, only its lightweight layout/bucket configuration is read
for planning. FFN profile decisions are memoized before execution. Compilation
remains in the existing JIT execution path. A later change to the JIT
layout/bucket selection must fail its placement guard instead of executing
a different, unplanned capacity.

The registration's policy, catalogs and device options are fixed for its
lifetime. A model-weight generation change does not invalidate shape-only
policy decisions: actual weights and runtime residency retain their existing
independent invalidation rules. Graph legality plans are still rebuilt as
required by GGML and checked at execution.

The report must expose policy identity, profile/shape/capacity/layout, chosen
action and reason, logical bytes/MACs, effective reuse, query/hit counts and
planning time. It must distinguish CPU admission decisions from post-split
FFN-versus-member decisions. Reports contain no model payloads or host paths.

The opt-in runner permits a step with no Coral dispatch when the configured
policy declines supported work. It reports actual dispatch counts, including
zero, and does not label CPU execution as offload. Without a policy, the prior
strict requirement for a Coral dispatch in every step stays intact.

## Acceptance scope

- Pure policy: threshold boundaries, padding, integer overflow, mutable versus
  immutable reuse, invalid configuration and cache identity.
- Scheduler: actual CPU/Coral ownership, mixed graphs, graph reuse, changed
  shape, FFN member fallback, views/external consumers, callbacks and failures.
- Complete model: policy disabled, permissive, selective and CPU-only controls;
  CPU numerical comparison and disabled/permissive bit-identical logits.
- Native/P1, exact/B=8, weight residency/pooling and JIT cache interaction.
- No compiler subprocess for AOT; no compilation during capability/reservation.
- Planning/query counters, reproducible timing with diagnostics off, transfer
  accounting and separate startup/preparation evidence.

Existing builds, caches and all raw evidence are retained. Static placement
does not complete writable cross-dispatch intermediate residency.

## Measured execution and correctness

The fixed stories260K F32 replay contains five prefill tokens and three decode
steps. The example selective policy uses only a MAC floor of 8,192 for
admission; the byte ceiling is disabled and padding allowance is permissive.
These thresholds demonstrate the mechanism, not a calibrated hardware optimum.

| Layout / policy | Complete Coral FFNs | Separate Coral matmuls | Coral dispatches | Simulator instructions |
| --- | ---: | ---: | ---: | ---: |
| Native, off or permissive | 20 | 84 | 256 | 1,504,628 |
| Native, selective | 20 | 24 | 136 | 1,316,678 |
| P1, off or permissive | 20 | 84 | 208 | 1,008,044 |
| P1, selective | 20 | 24 | 88 | 820,094 |
| Either layout, CPU-only policy | 0 | 0 | 0 | 0 |

Sixty small matrix multiplications move to GGML CPU under the selective rule.
All twenty FFNs remain on Coral. A separate synthetic scheduler test checks
the actual backend assigned to each output, repeats three calls on the same
graph and changes M from 1 to 5 and back. It also retains the policy file
under a different filename after registration, proving later queries do not
reopen it. Forcing a declined node into a direct Coral graph fails before any
numerical invocation.

With a 50,000-byte boundary limit, expected weight reuse=1 rejects all complete
FFNs and preserves individual member execution. Reuse=4 admits all twenty
regions for these immutable model weights. Mutable inputs do not acquire this
amortization permission. This control proves the stated rule, not a prediction
that either setting is fastest.

For B=8 and a 100% padding-overhead limit, M=1 regions use the member path and
M=5 regions remain fused: four complete FFNs execute in this model replay.
The last prefill layer already has M=1 after the upstream graph prunes rows.
This decision is about fusion within the existing Coral split; it does not
move the rejected FFN as a whole to CPU.

Disabled/permissive logits are byte-identical for each layout/capacity.
Four disabled-policy runs also match the preceding pool milestone byte for
byte. All selective, reuse-policy and padding cases pass the established CPU
logit tolerance. In the optimized selective runs, maximum absolute errors
are 8.821487426757812e-6 (native) and 7.62939453125e-6 (P1).
The CPU-only policy produces exactly the CPU reference logits.

## Data movement

With readback skipping, full weight residency and both pools held fixed,
selective placement changes measured simulator payload traffic as follows:

| Layout | Policy | Upload bytes | Readback bytes |
| --- | --- | ---: | ---: |
| Native | off | 17,631,232 | 16,970,752 |
| Native | selective | 15,392,512 | 14,732,032 |
| P1 | off | 4,950,016 | 4,289,536 |
| P1 | selective | 2,711,296 | 2,050,816 |

Each direction falls by 2,238,720 B because the selected operations now execute
on CPU. This is device-boundary traffic avoided by placement, not new
cross-dispatch intermediate residency. The heuristic's logical boundary bytes
are reported separately from these actual simulator transfers.

## Planning overhead and performance

Both builds pass 9/9 CTests. Timing uses the normal binary with memory
instrumentation compiled out, 24 fresh-process replays per configuration,
rotating policy order and alternating layouts. Weight residency and pools are
enabled throughout. Each timing run's logits match its diagnostic counterpart
byte for byte. OS file caches are not flushed.

| Layout | Policy | Policy initialization ms | Model/context preparation ms | Prefill ms | Decode ms/token |
| --- | --- | ---: | ---: | ---: | ---: |
| Native | off | 0.00000 | 9.831 | 68.984 | 27.256 |
| Native | permissive | 0.04475 | 9.826 | 68.987 | 27.131 |
| Native | selective | 0.04575 | 9.868 | 68.394 | 18.993 |
| P1 | off | 0.00000 | 9.817 | 72.404 | 17.397 |
| P1 | permissive | 0.04735 | 9.728 | 72.832 | 17.587 |
| P1 | selective | 0.04650 | 9.763 | 73.429 | 9.313 |

`placement_initialization_ms` measures incremental policy loading, all eager
profile decisions and lightweight JIT-option parsing when applicable.
`placement_planning_ms` measures policy parsing and decision evaluation as a
component, including later JIT-profile misses; do not add it to initialization
time. `preparation_ms` measures the runner's output setup, model loading and
context preparation before the first decode call. It excludes process startup
and the first inference itself.

The two policy-enabled AOT modes prepare 28 metadata profiles. The permissive
run has 440 decision queries/hits, and selective has 580/580. Queries include
scheduler probing/reservation and the execution preflight guard; they are not
counts of numerical nodes. Unused prepared profiles have zero queries.
Dynamic JIT FFN entries are memoized when first encountered before execution.
Model-weight invalidation reuses these metadata-only decisions while rebuilding
the actual runtime weight/device caches as before.

Policy initialization is about 0.045–0.047 ms in this small workload.
Permissive timing varies slightly around the disabled baseline; this does not
establish zero lookup overhead. Selective P1 decode falls from 17.397 to
9.313 ms/token here, while its prefill is slightly slower. This is hybrid
host/MPACT simulator timing: the improvement largely reflects avoiding
simulator calls for small operations and cannot predict real NPU speedups.
The policy remains disabled by default.

## Execution evidence

| Control | Result |
| --- | --- |
| CTest, normal / memory-diagnostic builds | 9/9 passed in each |
| Exact-profile full-model matrix | 24 layout/policy/memory cases |
| B=8 full-model matrix | 6 layout/padding controls |
| Mixed backend ownership | 2 layouts, M=1/5/1, graph reuse and forced-admission failure |
| FFN scheduler controls | 20 layout/scenario combinations |
| Invalid policy files | 8 rejected, no success marker |
| JIT policy rejection | Zero compiler requests or launches |
| JIT cold B=8 | One compilation for shared M=1/5 capacity |
| JIT new process | One persistent hit, zero compiler launches |
| JIT padding limit | Four FFNs; same selection as AOT |
| JIT configuration changed after planning | Explicit failure before numerical invocation |
| AOT exec trace | Exactly one execve, no compiler subprocess |
| Upstream llama.cpp | Clean locked revision throughout |

Scheduler scenarios cover mutable/immutable weights, generation invalidation,
external consumers/views, callbacks and callback subdivisions, stale metadata,
disabled fusion and B=8 member fallback. Unit controls exercise threshold
equality, integer overflow, invalid dimensions and decision-cache separation.
Existing execution-failure tests remain enabled.

The AOT process check verifies no compiler launch in this gate. It does not
repeat the earlier filesystem-isolated compiler-removal deployment test.
The eight malformed-policy controls include duplicate/unknown fields, invalid
schema, negative/fractional/oversized values and an invalid reuse count.

## Run the example

From the existing configured workspace:

~~~bash
source env.sh
PLACEMENT_RUN="$(mktemp -d "$PROJECT_ROOT/build/placement-demo-XXXXXX")"
build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --mode coral --observation backend \
    --artifacts build/m5-p1-bxhl8mbv/catalog \
    --tokens build/m6-placement-results-zedjco_o/cpu/tokens.txt \
    --placement-policy docs/placement-selective.example.json \
    --ffn-weight-readback skip --weight-residency-bytes 660480 \
    --host-buffer-pool-bytes 8192 --hal-buffer-cache on \
    --output "$PLACEMENT_RUN/run"
~~~

Inspect `placement.json` for cached decisions, reasons, eligibility and query
counts; `steps.jsonl` and `summary.json` contain actual execution and timing.
Omitting `--placement-policy` restores the previous behavior. The example
file is a policy demonstration, not a recommendation for future hardware.

To repeat acceptance without deleting builds or caches:

~~~bash
source env.sh
cmake --build build/m1 -j4
cmake --build build/m6-memory -j4
ctest --test-dir build/m1 --output-on-failure
ctest --test-dir build/m6-memory --output-on-failure
python tests/runtime/verify_static_placement.py \
    --native-catalog build/m4-region-model-results/model-69qio4fj/artifacts \
    --layout-catalog build/m5-p1-bxhl8mbv/catalog \
    --bucket-evidence build/m5-p2-gbeyani2
~~~

The catalog paths refer to retained local M4/M5 acceptance outputs. On a fresh
clone, follow the README and those acceptance flows, then substitute their
generated paths. The normal/diagnostic build configurations are documented in
the [memory baseline](m6-memory-report.md). The script creates a new evidence
directory and a separate JIT cache, retaining all prior artifacts.

Writable intermediate residency remains the next independent M6 implementation
and acceptance task.
