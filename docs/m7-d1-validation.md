# M7 D1 environment and single-NPU SoC validation

Date: 2026-11-26. **D1 accepted.** Scope: D1 only. D2–D5 remain open.

## Environment inventory

| Component | Observed baseline |
| --- | --- |
| Host | x86-64 Ubuntu 22.04, WSL2 |
| Executed emulator | Renode 1.17.0, build `1.17.0+20260907gitf1dd1b4af`, bundled .NET 8.0.12 |
| Reference checkout | Renode `ab721d88e135a1bcb8ed2ecc5a38f51cbe61fdd2` |
| Reference device model | Infrastructure `066a7f13c052215632d469c995c89aea37c573b1` |
| Guest platform | i.MX 8M Plus; Cortex-A53 cores 0–3 online, one CoralNPU |
| Guest kernel | AArch64 `6.12.49-gdf24f9428e38`; SMP/PREEMPT |
| Guest memory report | `MemTotal: 3727980 kB` |
| Guest userspace | Minimal initramfs and statically linked BusyBox; no `/etc/os-release`, `/usr/src` or `/lib/modules` |
| Kernel configuration | Recovered from Image; `MODULES=y`, `MODULE_UNLOAD=y`, `IKCONFIG_PROC=y`, `DEVMEM=y`, `STRICT_DEVMEM=y` |
| Existing host ARM compiler | Ubuntu AArch64 GCC/G++ 11.4.0; cross libraries installed |
| Compiler used for guest kernel | Debian AArch64 GCC 14.2.0, binutils 2.44, from kernel build metadata |
| Other existing host tools | Clang 19, dtc, p7zip, separate Python 3.10 Renode test environment |

The executed binary is not represented as a build of the reference checkout.
Critical installed file hashes and source IDs are recorded separately in
[the platform lock](../driver_lab/m7/platform.lock.json). The two boot scripts,
platform description and upstream Robot test match the checkout byte for byte.

The lock includes SHA256/size for eight downloads and four members of the Coral
SD image. In particular:

| Guest member | Bytes | SHA256 |
| --- | ---: | --- |
| Image | 26421760 | `f7381c13b8ac4e45bb1e2858f66579a647d6f6cdfa57e24b26aa2f57eeba9bd0` |
| Linux DTB | 84051 | `3fcf9e6e0f73ad04124559beb40b8141828f5b2e44edda665f8c0d1cf64210c9` |
| initramfs.cpio.gz | 1554896 | `d5410b45216d78a67c0d072b1ac6cd793bdc71c5db3b07299834914fe15169a3` |
| boot.scr | 352 | `9529444e40407867e47f6341564e6c246cb2adec4d3501552f4988b27d018bab` |

The separately downloaded U-Boot DTB is 83584 bytes and is not the Linux DTB.
U-Boot can further modify the live DTB, so the in-guest `/sys/firmware/fdt` size
does not need to equal either file size. Kernel/rootfs rebuild provenance is
still a D2 task; verified downloaded images do not establish a reproducible
kernel build.

## Address and execution contract

~~~mermaid
flowchart LR
    UART["UART2 / guest shell"] --> CPU["ARM Linux + BusyBox devmem"]
    CPU --> IO["CPU physical aperture: 0xE00000000"]
    LOADER["Renode loader or guest ramdisk copy"] --> IO
    IO --> ITCM["NPU ITCM: 0x00000000, 8 KiB"]
    IO --> DTCM["NPU DTCM: 0x00010000, 32 KiB"]
    IO --> CSR["Reset / clock / PC / status"]
    ITCM --> NPU["One RV32 / RVV NPU"]
    NPU --> DTCM
    DTCM --> CPU
~~~

| Resource | ARM physical address | NPU-local address / meaning |
| --- | --- | --- |
| ITCM | `0xE00000000–0xE00001FFF` | `0x00000000–0x00001FFF`, 8 KiB |
| DTCM | `0xE00010000–0xE00017FFF` | `0x00010000–0x00017FFF`, 32 KiB |
| Reset control | `0xE00030000` | bit 0 reset; bit 1 clock gate; power-on `3` |
| Start PC | `0xE00030004` | reference payload entry `0` |
| Status | `0xE00030008` | bit 0 halted; bit 1 fault |
| Add input/output | `0xE00010000`, `0xE00010020`, `0xE00010040` | payload-specific offsets `0x10000`, `0x10020`, `0x10040` |

These are guest CPU physical addresses, not guest userspace pointers and not
WSL addresses. The MMIO aperture is above 4 GiB; D2 must preserve 64-bit
resource addresses even though the NPU executes with 32-bit local addresses.
Reset-control writes reset the core; the repeated-run test demonstrates that
loaded program bytes can be reused. Whole-platform recreation reloads its
images and restores initial state.

The reference model declares `rv32imfv_zve32x_zicsr_zifencei_zbb` plus a custom
MPAUSE halt instruction. It restricts instruction/data windows to TCM.
The source has halted/faulted outputs, but the stock platform does not wire
them to the GIC and the Linux DTB has no Coral platform node.
These are source-audit findings; the executed demo verifies only its actual
scalar/RVV instruction subset. [Pinned device model](https://github.com/renode/renode-infrastructure/blob/066a7f13c052215632d469c995c89aea37c573b1/src/Emulator/Cores/RiscV/CoralNPU.cs),
[pinned platform script](https://github.com/renode/renode/blob/ab721d88e135a1bcb8ed2ecc5a38f51cbe61fdd2/scripts/complex/coral_npu/imx8mplus_linux_coral.resc).

## Validation evidence

**D1 accepted: 8/8 SoC cases passed**, plus three preparation/reuse rejection
checks. Existing upstream llama.cpp and Renode source checkouts remain clean.

| Suite | Case | Result | Host wall seconds |
| --- | --- | --- | ---: |
| upstream | Should Boot Linux | PASS | 19.794 |
| upstream | Should Launch Sample Coral App | PASS | 3.972 |
| upstream | Should Launch Sample Coral App But Copy From Ramdisk | PASS | 113.342 |
| upstream | Should Launch Sample Coral App With Intrinsic Ops | PASS | 2.379 |
| project | Inventory Guest And Address Windows | PASS | 19.000 |
| project | Changed Inputs Execute After Core Reset | PASS | 17.216 |
| project | RVV Payload Executes And Can Be Reloaded | PASS | 16.882 |
| project | Platform Can Pause And Restart | PASS | 31.100 |

The upstream suite took **142.274 s**, and the final project suite **87.050 s**
including harness startup/cleanup. These are emulator/test host times, not NPU
kernel latency, cycle-accurate hardware measurements or an inference benchmark.
The ramdisk loader spends most of its time issuing guest devmem commands.

Observed device execution:

* Changed input words `2 + 5`, `11 + 19` and `1 + 8` produced `7`, `30` and `9`.
  Each run overwrote `0xDEADBEEF` and executed **208 NPU instructions**.
* The RVV payload returned `0x00070007` in both checked words and executed
  **10,149 NPU instructions**.
* Reloading the addition payload and cold-recreating the platform each produced
  a fresh correct result with **208 NPU instructions**.
* Runtime-file mismatch and asset mismatch were rejected before boot.
  Selecting an existing evidence directory also failed without overwriting it.

Local evidence, retained under ignored `build/`:

* `build/m7-d1-acceptance/upstream/{robot_output.xml,report.html,summary.json}`
* `build/m7-d1-project-final/project/{robot_output.xml,report.html,summary.json}`
* `build/m7-d1-project-final/*.uart.log` and `guest-assets/`
* `build/m7-d1-negative/summary.json`

One intermediate project run waited for a long UART command's unwrapped echo;
the guest had already executed it. The command was shortened and all four
project cases passed on the final rerun. The accepted upstream result did not
depend on that inventory command. Earlier diagnostic attempts are retained.

Reproduce both suites with `python3 driver_lab/m7/d1.py verify`; see the
[lab guide](../driver_lab/m7/README.md) for setup and persistent monitor controls.
The GUI analyzer itself was not exercised by the headless acceptance run.

Evidence identities:

| File | SHA256 |
| --- | --- |
| driver_lab/m7/d1.py | `cee911df767a6cbf37fd88e51fb1c0d237d79baa4fcd2b008403ea7936bbd4c4` |
| driver_lab/m7/d1.robot | `e838096270794ef76f42dff422586a582935f43f262ade1576f331716a563994` |
| driver_lab/m7/platform.lock.json | `a27ce0638ac3bcc422e6a91b22569182b95e1ec83f97e9e85c265ff4bb73a373` |
| upstream/robot_output.xml | `b7e61d1e1f87c384e584ded7300dc5587080a6ac914a233bf674701b39d79ce8` |
| project/robot_output.xml | `f2fcee4bf37038cfc0f24694bbd835885504850abfc15f397e913a6fdc51e907` |

The project checks cover changed inputs, a fresh output sentinel, no-fault
completion, nonzero NPU instruction counts, RVV payload replacement, pause/resume
and cold platform recreation in one emulator process. Cold recreation is not
a validation of the Linux `reboot` command or the future driver's reset API.

The small addition fixture follows the upstream program's raw word input/output
contract. It is not an IREE matmul, FFN or floating-point accuracy test.
RVV output checks cover the first two output words, not an independent
full-vector reference.

## Compatibility gaps and next actions

| Area | D1 evidence / gap | Next action |
| --- | --- | --- |
| Guest kernel build | Running 6.12.49, recovered config; no matching source/build tree or module directory; local GCC differs from original build | D2: pin kernel source/config/toolchain and build/deploy a trivial module before the device driver; rebuild a matching guest kernel if needed |
| Device discovery | NPU exists in Renode, absent from guest DTB and bound Linux drivers | D2: add platform device resources with 64-bit aperture and controlled TCM/CSR access |
| Submission | Guest `devmem` and monitor loader, payload-specific offsets | D2: validated load/run/wait/reset UAPI with explicit ownership |
| Completion and faults | Status polling passes; interrupts unwired; stock `run_coral` polls forever | D3: bounded completion, IRQ where supported, request identity, timeout/quiesce/reset tests |
| ISA | Scalar/RVV demo works; model does not advertise current compiler Zvt/BF16 extensions | D4 gate: compile/probe a common ISA subset; add model/compiler support only with separate evidence |
| Memory | 8 KiB ITCM and 32 KiB DTCM match the existing default sizes, but no NPU DDR access window is configured | D4 gate: reconcile IREE staging at `0x80000000–0xBFFFFFFF` with a validated SoC memory/translation profile |
| Dispatch ABI | Demo raw binaries enter at zero and halt; no IREE firmware request exercised | D4 gate: ELF/CRT loading, 84-byte request v1, binding addresses, local memory, completion status and return code |
| ARM userspace | Minimal static BusyBox image; no deployed llama.cpp/IREE or C++ runtime environment | D4/D5: cross-build compatible ARM programs and provide libraries/rootfs or a supported static deployment |
| Model execution | D1 has no GGUF/VMFB inference | D5: guest CPU reference and actual matmul/full FFN through the new driver, compiler-free AOT |
| Multi-NPU | One device; the upstream ARM cluster still has four cores | M8: independent device identities and one-controller-core baseline, after M7 and M6Q |

The DDR and dispatch comparison uses the locally inspected compiler
`runtime/sim/simulator_inline.c` and `crt/coralnpu_dispatch.h`, and the project's
current runtime. D1 has not frozen a compatible IREE SoC target profile.

The next implementation milestone is D2: establish the matching kernel/module
build first, then add the device-tree entry and minimal owned platform driver.
Upstream llama.cpp remains unchanged; all existing builds and caches are retained.
