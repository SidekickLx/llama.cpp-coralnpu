# M7 D1: single-NPU SoC baseline

This lab reproduces the pinned Renode i.MX 8M Plus Linux/CoralNPU demo and
adds guest inventory, changed-input, reload and restart checks. The application
CPU configuration is the upstream four-core Cortex-A53 cluster; there is exactly
one NPU. M8 will establish the single-controller-core, multi-NPU baseline.

D1 uses guest BusyBox `devmem` and Renode's loader. The project Linux driver,
IREE transport and guest llama.cpp integration belong to D2–D5.

## Run in the existing workspace

From the repository root inside WSL:

~~~bash
python3 driver_lab/m7/d1.py verify
~~~

The command checks 15 runtime/source files and eight downloaded assets, extracts
and verifies the kernel, Linux DTB, initramfs and boot script, then runs four
upstream tests and four project tests. It prints a new directory under `build/`.
Logs, generated platform scripts and downloaded assets are retained.

Useful variants:

~~~bash
python3 driver_lab/m7/d1.py verify --suite project
python3 driver_lab/m7/d1.py prepare
python3 driver_lab/m7/d1.py console
~~~

`prepare` performs inventory and asset checks without starting emulation.
`console` opens the monitor and the upstream UART2 analyzer; it needs working
GUI support (for example WSLg). Automated verification is headless.

Use `--renode-root`, `--python` and `--assets` to select existing installations.
`--output` must name a new directory so earlier evidence is never overwritten.
Keep output under ignored `build/` and assets under ignored `downloads/`:
local inventory and generated scripts contain machine paths.

## Set up a fresh host

The baseline host is x86-64 Ubuntu 22.04 / WSL2. Install Python 3.10 with venv,
p7zip-full, device-tree-compiler, curl and tar using the host package manager.
A C/C++ compiler is not needed to run these prebuilt demos; the cross compiler
is inventoried for D2.

Install the portable Renode release into `tools/renode-1.17.0`. The download URL
and SHA256 are in [platform.lock.json](platform.lock.json); verify the archive
before extraction. The runner also checks the installed executable, assemblies,
ARM/RISC-V translation libraries and platform/test files against that lock.

Create a separate test environment:

~~~bash
python3.10 -m venv tools/renode-venv
tools/renode-venv/bin/python -m pip install -r driver_lab/m7/python-requirements.txt
python3 driver_lab/m7/d1.py verify
~~~

The runner reuses matching Renode cache entries where available; otherwise it
downloads the exact locked assets and verifies size/SHA256 before use. It
localizes the pinned upstream scripts into the output directory, so a prepared
platform uses local images. Upstream installations and source checkouts are
not patched.

The portable binary build and the reference source checkout have different
revision IDs. The lock records both, instead of claiming that the checkout
produced this binary. The referenced platform, boot scripts and upstream test
are byte-identical in the installed release and the pinned checkout.

## Monitor and UART controls

The persistent platform and a single NPU job have separate lifetimes.
In the Renode monitor:

~~~text
start
pause
start
~~~

For a cold platform restart, use `Clear`, include the generated `soc.resc`
using its printed path, then `start`. The project restart test verifies this
sequence, including boot and another NPU calculation. It recreates the platform
inside the running Renode process; it does not claim Linux's `reboot` path has
been validated.

In the guest UART shell, a device reset/clock gate is:

~~~sh
devmem 0xE00030000 w 3
~~~

Release clock gate and then reset only after a valid program and inputs have
been loaded:

~~~sh
devmem 0xE00030000 w 1
devmem 0xE00030000 w 0
devmem 0xE00030008
~~~

The reference demo programs use entry PC zero. The status value `1` means
HALTED without FAULT; it also occurs before execution and therefore needs
fresh output and instruction-count checks. The project tests write an output
sentinel and validate both. This polling contract is a D1 diagnostic, not the
future driver completion ABI.

The guest also contains `prepare_coral`, `run_coral` and `arm_vector_add` in
`/usr/bin`. Their source is part of the locked initramfs. The upstream
`run_coral` loop has no timeout and reads a payload-specific output address;
it is not the future driver design. The automated suite uses bounded checks.

## Evidence and next gates

Each verification directory contains:

* `inventory.json` and `guest-assets/`: tool versions, verified images, recovered
  kernel config and decompiled Linux DTB.
* `upstream/` and `project/`: Robot XML, HTML report, console and Renode logs.
* `*.uart.log`: full UART transcripts for each project case.
* `summary.json`: exit status, case outcomes and host wall time.

See [D1 validation and compatibility gaps](../../docs/m7-d1-validation.md).
Build products, extracted upstream files and raw machine logs stay ignored.
Downloaded images/source retain their upstream licenses.

Renode's [test workflow](https://renode.readthedocs.io/en/latest/introduction/testing.html)
and [monitor syntax](https://renode.readthedocs.io/en/latest/basic/monitor-syntax.html)
describe the underlying interfaces.
