# M6 acceptance: F32 memory and scheduling

Status: **accepted**. This gate covers the M6 core and advanced requirements in
[the project plan](project-plan.md#m6-权重-内存与子图调度). It does not claim M6Q
quantized execution, SoC integration, DMA/compute overlap, or a release version.

## Gate assessment

| Requirement | Evidence | Outcome |
| --- | --- | --- |
| Separate host preparation, HAL allocations and simulator transfers; compare member and full-FFN paths | [Baseline and case studies](m6-memory-report.md) | Passed |
| Reuse owning prepared weights during warm inference | [Intermediate integration evidence](m6-intermediate-residency-evidence.json): 20 FFNs, five weight preparations, 15 preparation-cache hits in each layout | Passed |
| Eliminate immutable weight readback, including zero-residency operation | [Readback gate](m6-weight-readback.md): 60 uploads, zero readbacks | Passed |
| Budget device weight residency with correct identity and invalidation | [Residency gate](m6-weight-residency.md): zero, undersized, constrained and full budgets; full budget reduces uploads from 60 to 15 | Passed |
| Reuse host and HAL buffers without stale data or ownership violations | [Pool gate](m6-buffer-pools.md): held outputs, changed weights, shrinking rows, reset and late destruction | Passed |
| Stable memory high-water under repeated inference | [Latest integration gate](m6-intermediate-residency.md): 20/100-call runs both use six physical HAL allocations, peak 147,200 bytes | Passed |
| Static placement using upstream interfaces, with explainable decisions | [Placement gate](m6-static-placement.md): unchanged GGML scheduler, conservative admission and live legality checks | Passed |
| Retain writable intermediates across dispatches in a restricted region and prove lower staging bytes | [Intermediate gate](m6-intermediate-residency.md): stable invocation-owned allocations, subrange coherence, explicit final synchronization and actual transfer reductions | Passed |
| Preserve numerical contracts and propagate failures | Same-layout logits are byte-identical; GGML/StableHLO references, host-dispatch rejection, poisoned-context cleanup, AOT and JIT checks pass | Passed |
| Keep llama.cpp unchanged | Clean pinned checkout at 9fba51d2c9a1b5cb5f0c47986c031334e2d7663a | Passed |

The final integrated workload contains 20 complete FFN calls and 84 member
matmuls, with CPU execution for unsupported graph operations. The evidence
covers native and P1, exact and B=8 profiles. Combined exact-profile runs exercise
static placement, weight residency, both pools and intermediate residency.

The detailed latest gate includes 48 standalone configurations, eight lifecycle
profiles, 18 scheduler configurations, 12 full-workload model runs, four selective
placement runs and cold/warm JIT execution. Its untraced timing study uses 24
rounds per layout and setting.

## Merge verification

The working tree at 59ef4dd was clean. All six portable M6 evidence files report
success. Both current model runners match the binary hashes in the final
intermediate-residency evidence. Normal and diagnostic CTest builds were rerun:
**10/10 passed in each**. The documentation-only acceptance commit changes no
runtime behavior.

The merge audit and copies of those CTest logs are preserved in
`build/m6-acceptance-g7fpw_ao`. The original per-milestone logs, artifacts and
caches remain in
their existing build directories. Detailed reports link the portable numerical,
traffic and timing records.

## Interpretation and remaining scope

The measured reduction in simulator staging bytes satisfies the advanced M6
gate. A material inference-speed improvement is not a required or demonstrated
result of intermediate residency: P1 decode changed by approximately +0.45% in
the final sample, within small run-to-run variation. These simulator timings
do not predict hardware latency.

All runtime optimizations remain opt-in. Intermediate residency is confined to
one synchronous FFN invocation, with a reviewed import set and an explicit byte
budget. Future compiler imports require a coherence review; asynchronous or
cross-FFN residency is outside this gate.

M6Q W8A8/W4A8 validation and SoC integration remain separate work. This acceptance
creates no version tag and does not declare v0.1.0 or v0.2 complete.
