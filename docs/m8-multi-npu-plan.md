# M8 proposal: one CPU controlling multiple NPU instances

Status: **planning only**. Implementation follows M7 single-NPU SoC acceptance
and M6Q quantization. The revised execution order is
**M6 → M7 → M6Q → M8**. M6Q keeps its historical identifier for existing reports
and branches.

## Goal and scope

Build a compute cluster controlled by one host CPU domain, initially with two
independent CoralNPU instances and then four. Each instance owns its execution
state, local memory and matrix/vector compute resources. The first reproducible
SoC baseline enables one guest application CPU core; the NPU's own RISC-V
execution machinery is part of each accelerator.

An NPU instance is the unit of scheduling and reset. This proposal does not
change the internal PE array or introduce a custom matrix ISA. Upstream llama.cpp
remains unchanged. M8 first establishes F32 sharding and synchronization, then
applies the accepted W8A8/W4A8 numerical contracts.

Required outcomes are an architecture contract and a working multi-instance
prototype. A diagram or several HAL handles backed by one physical simulator
instance does not establish multi-NPU execution.

## Existing architecture patterns to reuse

* **Tensor parallel linear layers:** Megatron Core documents splitting a linear
  transform by output channels or its reduction dimension. We use that established
  decomposition for matmul and the two sides of an FFN, adapting it to this
  project's tensor orientations and inference ABI. It does not require a dependency
  on CUDA or NCCL. [Megatron Core linear layers](https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/apidocs/core/core.tensor_parallel.layers.html),
  [Megatron-LM paper](https://arxiv.org/abs/1909.08053).
* **Device topology and synchronization:** the pinned IREE HAL device-group API
  represents device relationships and capabilities. Review it before introducing
  new device or fence abstractions. A device group does not automatically shard
  an existing single-device VMFB or establish peer-access capability.
  [Pinned IREE device groups](https://github.com/iree-org/iree/blob/89ece87b89852100c0a4ac3d515e14842d090967/runtime/src/iree/hal/device_group.h).
* **Linux accelerator ownership:** use the accelerator/DRM and dma-buf/dma-fence
  models as precedents for buffer ownership and completion. Choose actual kernel
  APIs after checking the M7 guest and device capabilities; converting the small
  M7 platform driver into a full DRM driver is not an assumed prerequisite.
  [Linux accelerator subsystem](https://docs.kernel.org/accel/introduction.html),
  [Buffer sharing and synchronization](https://docs.kernel.org/driver-api/dma-buf.html).

The following topology, contracts and gates are project proposals, not claims
that the pinned Coral driver already provides these capabilities.

## Proposed topology

~~~mermaid
flowchart TD
    CPU["One ARM CPU: Linux guest + llama.cpp"] --> GGML["Existing GGML scheduler"]
    GGML --> C["Project cluster backend / region plan"]
    C --> W0["NPU 0 worker: module, bindings, queue"]
    C --> W1["NPU 1 worker: module, bindings, queue"]
    W0 --> DRV["Project Linux driver: per-device contexts"]
    W1 --> DRV
    DRV --> N0["NPU 0: CSR, ITCM/DTCM, execution state"]
    DRV --> N1["NPU 1: CSR, ITCM/DTCM, execution state"]
    N0 -.-> MEM["System memory: explicit owned ranges"]
    N1 -.-> MEM
    C --> JOIN["Completion join + declared reduction"]
    JOIN --> OUT["Publish complete GGML output"]
~~~

The memory edges express logical transfers. Shared system RAM does not imply
coherent caches, peer access, DMA support or zero-copy operation.

| Area | Initial decision | Gate before implementation |
| --- | --- | --- |
| Control | One CPU orchestrator, one outstanding command per NPU initially | Submission returns a request ID; submit both devices before waiting |
| Device identity | Stable instance ID plus reset epoch | Logs and buffer/cache keys distinguish all instances |
| Registers and local memory | Disjoint CPU-visible CSR/TCM windows | Check whether Renode's current model hardcodes windows or peripheral names |
| Interrupts | Per-device completion source, or documented shared-IRQ demultiplexing | Separate completion and error status; bounded polling remains a diagnostic path |
| System memory | Explicit staging and isolated output ranges first | Document CPU VA, guest physical and per-NPU addresses; no raw pointer exchange |
| Buffers | Owner, generation, range, access mode and completion dependency | No recycling before every referencing device has stopped |
| Reset | Device-scoped reset where the model permits it | If reset affects the whole platform, isolate that limitation and block the isolation gate |
| Compute | Standard StableHLO shard functions and existing compiler pipeline | Match each shard's ISA, memory, CRT and dispatch ABI to its target |

Replicating the M7 device model requires an address/IRQ audit; it is not assumed
to be a platform-file-only change. The existing
[pinned Renode example](https://github.com/renode/renode/blob/ab721d88e135a1bcb8ed2ecc5a38f51cbe61fdd2/scripts/complex/coral_npu/imx8mplus_linux_coral.resc)
is a single-NPU starting point.

## Runtime, driver and cache boundaries

GGML sees one logical cluster backend. The project region planner selects a
cluster execution plan, and per-device workers submit compiled shards beneath
that boundary. Avoid modifying llama.cpp's scheduler to distribute individual
members of a fused FFN.

Reuse IREE device groups and synchronization interfaces where supported. The
first implementation may use one module/context per device and an explicit
host orchestration plan; do not assume a single old VMFB can be rebound to an
arbitrary number of devices. Existing DeviceContext confinement and MPACT global
state must be audited before enabling concurrent threads. Isolated worker
processes are a possible MPACT functional test arrangement; they do not count
as the Renode SoC multi-device gate.

The driver submission contract includes device ID, reset epoch, request ID,
validated executable identity, buffer ranges and dependencies. Software queues
are sufficient initially; hardware command rings or a new NPU firmware scheduler
are not prerequisites. Proposed states are
`QUEUED → RUNNING → COMPLETE | FAILED`, with separate quiesce/reset handling.
Returned output is published only after every required shard and reduction
succeeds. A timeout must quiesce all tasks still referencing shared buffers before
release; it cannot trigger an invisible CPU replay.

Keep four identities distinct:

| Object | Identity and invalidation |
| --- | --- |
| Compiled shard | Typed computation, shape/layout, precision, compiler, target and ABI; identical compatible shard code may be shared |
| Cluster plan | Device topology/capabilities, shard axes and ranges, dependency/reduction strategy and quantization policy |
| Prepared weights | Model/tensor generation, global shard range, packing/scales, device ID and device lifetime |
| Resident payload | Actual device instance, allocation generation, valid range and completion state |

Physical device ordinals belong to runtime binding, not automatically to a
portable code-cache key. Changing device count invalidates the cluster plan;
reusing compatible shard code still requires all existing artifact checks.
Memory budgets are per device, with a separate total host/staging budget.
Resetting one NPU invalidates only its payloads unless the actual reset domain
is larger.

## Decomposition

### Matmul: start with output channels

For the existing ABI `Y[M,N] = X[M,K] × transpose(W[N,K])`, partition N:

~~~text
W_i = W[N_begin_i:N_end_i, :]
Y_i = X × transpose(W_i)
Y   = concatenate(Y_0, ..., Y_(P-1), axis=N)
~~~

Each NPU receives X and owns its weight slice and output interval. No arithmetic
reduction is needed. Cover uneven partitions and tails; use explicit packing when
a view is not supported by the existing contiguous-tensor ABI.

M-axis partitioning is an optional prefill experiment. It offers no decomposition
for a single decode row, so it is not the sole multi-NPU test. General K sharding
requires partial-sum reduction and comes after the basic channel-split gate.

### FFN: split the hidden feature dimension

For the bias-free SwiGLU contract:

~~~text
G_i = X × transpose(W_gate[F_i, :])
U_i = X × transpose(W_up[F_i, :])
Z_i = SiLU(G_i) * U_i
P_i = Z_i × transpose(W_down[:, F_i])
Y   = sum_i(P_i)
~~~

Here F_i denotes a disjoint interval of the global FFN hidden dimension.
Gate and up use identical intervals. Each worker retains its local Z_i through
the down projection, applying the M6 lifetime rules within that worker.
Do not gather the full expanded Z only to split it again for down.

~~~mermaid
flowchart LR
    X["Input X"] --> B["Broadcast or explicit copies"]
    B --> G0["NPU 0: gate/up shard F0"]
    B --> G1["NPU 1: gate/up shard F1"]
    G0 --> Z0["Local SiLU × up"]
    G1 --> Z1["Local SiLU × up"]
    Z0 --> D0["Local down shard → partial Y0"]
    Z1 --> D1["Local down shard → partial Y1"]
    D0 --> R["Declared sum reduction"]
    D1 --> R
    R --> Y["Complete Y"]
~~~

The initial host FP32 reduction is an explicitly labelled **hybrid** execution
profile, with its arithmetic time and transfer bytes counted. It must not be
reported as complete-NPU FFN execution. A designated-NPU reduction is a separate
gate and includes transfers of partial results to that NPU. Preserve the existing
strict host-executable checks; do not silently enable arbitrary host kernels.

Changing summation order changes floating-point rounding. Freeze an error budget
against independent per-shard and full-reference calculations before acceptance.
Do not demand bit-identical single/multi-device output or relax tolerances after
observing failures.

### Quantized shards

Preserve the M6Q signed-nibble format, global group indices, tail conventions and
per-group scales. Reduction-axis shard boundaries should align with quantization
groups except for the original global tail. Do not independently re-quantize
each shard under the same artifact identity.

A replicated X must use the same per-row activation scale on every NPU. For down,
Z is distributed across devices: if its scale is defined over the full token row,
compute per-shard maximum absolute values, reduce them to the global maximum,
and distribute the resulting scale before local quantization. This introduces a real synchronization
step. If a diagnostic baseline gathers Z to the host for quantization, report
that transfer and do not claim local intermediate residency for that boundary.

Reject device counts that cannot produce nonempty, group-aligned shards. For
example, F=172 with G=64 has only three groups and cannot support four nonempty
F-shards under this initial policy. Use a separately validated G=32 profile or
a larger FFN for the four-device quantized case; retain the legal one/two-device
path for G=64. Do not pad an empty shard and count it as a participating NPU.

Apply each group's scale before combining differently scaled group results.
Record quantization, local unpack, scale exchange and final-output reduction as
separate operations. F32 sharding success does not establish W4A8 correctness.

## Implementation order and acceptance

| Gate | Required evidence |
| --- | --- |
| A1: architecture | Reviewed ADR, topology/capability matrix, command/buffer/reset contracts, shard schema, numerical policy and failure tests |
| A2: independent execution | Two real instances execute different inputs and instructions, distinct request/epoch logs, both submitted before wait, repeated calls and one-device failure controls |
| A3: matmul | CPU and single-device comparisons for 1/2/4 devices, M=1/prefill, uneven N, tails and changed weights; every participating device computes a nonempty shard |
| A4: FFN | Per-shard and full-reference comparisons, local Z ownership, explicit reduction mode, F32 followed by accepted quantized profiles and shared-scale checks |
| A5: guest model | Guest llama.cpp drives the actual 2/4-NPU platform; fixed tokens, mixed CPU/NPU graph, AOT and cached JIT-artifact reuse, topology changes, stable high-water and fault cleanup |

M7's compiler-free guest remains a supported deployment. For A5, JIT-generated
packages may be built on the development host and then validated/reloaded in the
guest; native guest compiler execution is a separately labelled option.

Report performance against the same workload on one NPU. Record per-device
instructions/work, copy and reduction bytes, queue waits, submit/start/complete
timestamps, CPU orchestration cost and memory peaks. Distinguish host wall time,
guest virtual time and device instruction counts. If the model cannot support
meaningful overlap timing, report functional multi-device execution and leave
the parallel-performance gate open. Device count alone is not a speedup claim.

The one-device path must remain available when a profile cannot be legally
sharded. A failed in-flight multi-device job propagates an error; runtime failure
does not permit unannounced partial-result publication or replay.

## Proposed deliverables

* `docs/m8-multi-npu-plan.md`, a frozen ADR and topology/buffer/command schemas.
* `driver_lab/` multi-instance platform, device-tree and driver support.
* `src/planner/cluster/` execution plans and compiler entry points emitting
  ordinary StableHLO shards plus `cluster_plan.json` metadata.
* `src/runtime/cluster/` per-device workers, submission, fan-in and reduction.
* `tests/multi_npu/` mathematical, allocator, device, guest-model and failure
  controls, with reproducible traces and traffic reports.

A1 is provisionally estimated at 16–24 hours. Estimate A2–A5 after the M7
capability matrix and A1 design expose the actual model/driver changes. Full
NoC/RTL design, coherent shared caches, P2P DMA, multi-host execution and MoE
routing are outside the first M8 scope.
