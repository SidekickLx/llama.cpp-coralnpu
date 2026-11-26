# M6: static placement policy

Status: interface and semantic contract. Implementation and acceptance follow
as separate commits on this branch.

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
Mutable weights always use reuse=1. All numbers are exact nonnegative integers;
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
no tensor addresses or model data are stored in the decision cache.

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

## Acceptance gates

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
