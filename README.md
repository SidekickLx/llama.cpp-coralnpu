# llama.cpp-coralnpu

An experimental **CoralNPU backend for llama.cpp / GGML**, using the
**IREE/MLIR compiler stack** and the **MPACT simulator**. The project explores
how model operations become device programs, how a persistent runtime executes
them, and how to prove where the computation happened.

The long-term goal is to run llama.cpp on a simulated SoC with a CoralNPU
accelerator. Today, llama.cpp runs on the Linux host and offloads supported
matrix multiplications, selected pointwise operations and complete F32 FFN regions
to MPACT through IREE.

**Status: unreleased research prototype.** M1 (standalone runtime), M2
(GGML integration and a small model), and M3 (F32 FFN import, reference semantics
and placement legality) have passed their scoped functional acceptance tests.
M4 provides [complete FFN AOT artifacts and an independent runtime](docs/m4-artifacts.md),
a [standalone runner with three-way numerical acceptance](docs/m4-runner.md), and
[complete-region GGML execution](docs/m4-ggml-regions.md).
Its [compiler-free deployment gate](docs/m4-deployment-test-report.md) has also
passed, completing the planned M4 AOT software acceptance scope.
The [M6 F32 memory and scheduling acceptance gate](docs/m6-acceptance.md) has
also passed, including budgeted weights, buffer pools, static placement and
writable intermediates within an FFN invocation.
These are development milestones. The first `v0.1.0` release
is reserved for SoC integration; completing M2 does not constitute that release.

[Quick start](#quick-start) · [Tests](#tests) ·
[Repository layout](#repository-layout) · [Development](#development) ·
[Project plan](docs/project-plan.md) · [M3 contracts](docs/m3-contracts.md)

## Roadmap

The next implementation order is **M7 → M6Q → M8**; M6 is accepted.
M6Q retains its historical identifier so existing reports and branches remain valid.

1. **M7 — single-NPU SoC:** run llama.cpp inside an ARM Linux guest, through the
   project driver and IREE Linux transport, covering matmul and complete FFNs.
   Linux boot and a driver demo are intermediate gates; full guest inference
   is required before considering the first v0.1.0 release.
2. **M6Q — quantization:** add W8A8, then packed W4A8 with device-side unpack,
   and validate the profiles through the accepted SoC path.
3. **M8 — one CPU, multiple NPUs:** design and validate a two-instance cluster,
   then four instances, with per-device ownership, matrix/FFN sharding,
   explicit reduction and fault handling. See the
   [multi-NPU proposal](docs/m8-multi-npu-plan.md).

These are planned capabilities. The [project plan](docs/project-plan.md) defines
their execution order, dependencies and acceptance gates.

M7 D1 is accepted: the pinned ARM Linux / single-NPU demo and reset/reload
checks pass (8/8). See the [SoC lab guide](driver_lab/m7/README.md) and
[D1 environment, evidence and compatibility gaps](docs/m7-d1-validation.md).
The project driver, IREE Linux transport and guest llama.cpp remain D2–D5 work.

## Features

- **GGML integration:** an out-of-tree Coral backend for supported, contiguous
  two-dimensional F32 matmul, SiLU, equal-shape multiply and split SwiGLU.
  Each operation requires a matching AOT artifact. The scheduler keeps
  unsupported operations on the CPU.
- **Ahead-of-time compilation:** static shapes are exported to StableHLO and
  compiled to IREE VM bytecode modules (`.vmfb`). Weights remain runtime inputs.
- **Complete FFN AOT:** verified imported StableHLO becomes a versioned,
  integrity-checked package; an independent four-input FFN runtime executes it
  with immutable weight snapshots and strict Coral execution evidence.
- **Complete FFN regions in GGML:** eligible same-split FFNs use one VM call,
  with live legality checks, allocation dependencies, layer-specific weight
  caches, member fallback and explicit region execution traces.
- **Optional static placement:** profile admission through the existing GGML
  scheduler, with explicit MAC, boundary-volume and FFN padding limits.
  Cached decisions include reasons and runtime evidence; upstream llama.cpp
  remains unmodified. See the [policy and acceptance report](docs/m6-static-placement.md).
- **Optional writable FFN residency:** retain private intermediates in simulator
  DDR across dispatches within one invocation, with a byte budget, import
  coherence checks and final output synchronization. See the
  [contract and acceptance report](docs/m6-intermediate-residency.md).
- **Persistent C++ runtime:** VM/device lifetime management, tensor ABI checks,
  module reuse, and an opt-in immutable model-weight cache.
- **A real model path:** llama.cpp loads GGUF, tokenizes the prompt, builds
  the graph, and performs short prefill and decode runs.
- **Execution evidence:** per-node placement, successful Coral dispatches,
  simulator kernel instruction counts, and module/weight-cache statistics.
- **Verified FFN frontend:** direct GGML-to-StableHLO import for static F32
  matmul, SiLU, multiply and complete SwiGLU FFNs, with fixed input roles,
  standard verification and the official StableHLO reference interpreter.
- **Optional FFN optimizations:** versioned prepared-weight layouts and verified
  token-row buckets, with explicit weight invalidation and shared capacity code.
  See the [optimization guide](docs/m5-optimizations.md) and
  [acceptance/performance report](docs/m5-optimization-test-report.md).
- **Numerical and failure tests:** fixed-token CPU/Coral comparison, adapter
  capability boundaries, mixed graphs, mutable weights, and error propagation.

An opt-in [FFN JIT path](docs/m5-jit.md) shares the AOT compiler service,
validates persistent artifacts and invokes an isolated compiler worker only
on a cache miss. [Steps 1–3 acceptance](docs/m5-jit-test-report.md) covers real
model inference, cache recovery and default compiler-free AOT regression.
Loaded modules remain in the inference process. Eligible
regions still require existing member capability and static F32 profiles;
optional row buckets share compiled capacities without changing this support gate.

Current limits: Linux x86_64, single-threaded diagnostic inference, synchronous
execution, and a validated tiny F32 model. Attention and other unsupported
operations still run on the CPU. General operator JIT, W8A8/W4A8, concurrent requests, and
SoC/Linux-driver integration remain future work.
There is no standalone installable backend package or general chat CLI yet.

M3 frontend and planning work provides the [FFN contracts](docs/m3-contracts.md),
[upstream graph integration](docs/m3-graph-export.md),
[typed StableHLO construction, verification and reference evaluation](docs/m3-stablehlo.md),
the [per-operation GGML importer](docs/m3-importer.md), and
[FFN recognition and legality checks](docs/m3-fusion.md).
[Complete FFN acceptance](docs/m3-ffn-acceptance.md) compares synthetic graphs
and all five layers of the tiny model across prefill and three decode steps
against GGML CPU. Fusion checks cover external consumers, views, callbacks,
graph reuse and input lifetime through unmodified upstream interfaces.
[Standalone member execution and real FFN placement](docs/m3-pointwise.md)
are verified: complete FFN members can share a Coral compute range.
M4 compiles and executes complete FFN VMFBs through a C++ interface and CLI.
The [runner acceptance](docs/m4-runner-test-report.md) covers 14 synthetic
cases and 20 captured real-model regions against GGML CPU and the official
StableHLO interpreter. [GGML region acceptance](docs/m4-ggml-region-test-report.md)
now proves 20 whole-FFN calls in real model inference, identical logits to
member execution, and safe handling of callbacks, graph reuse and fallback.
The [final deployment gate](docs/m4-deployment-test-report.md) verifies actual
model inference and all nine FFN profiles in a separate runtime filesystem
where compiler entry points are physically absent.

## How it works

~~~text
Preparation:
  CPU run -> observed matmul shapes -> StableHLO .mlir -> Coral compiler -> .vmfb

Inference:
  GGUF -> llama.cpp -> GGML scheduler
                        |-- unsupported operations -> CPU
                        +-- supported F32 members -> Coral adapter
                              |-- eligible FFN region -> one complete FFN VM call
                              +-- other members -> individual VM calls
                                                  -> IREE VM / HAL
                                                  -> MPACT CoralNPU simulation
~~~

GGUF contains model metadata and tensors. It is not translated wholesale into
StableHLO here. The exporter emits one matmul program per static shape, with
the contract `Y[M,N] = X[M,K] × transpose(W[N,K])`. In the default AOT mode, the compiler runs during
preparation; inference only loads existing VMFBs. The Quick start below retains
the matmul-only M2 path. The [M3 member guide](docs/m3-pointwise.md) adds
the separate `pointwise.tsv` catalog and same-split validation. The
[M4 region guide](docs/m4-ggml-regions.md) adds `ffn.tsv` packages and enables
whole-FFN execution with `--observation backend`; `--ffn off` retains members
for comparison.

A missing shape is ineligible for Coral and stays on the CPU. Once an operation
is accepted for Coral execution, an invalid artifact or runtime failure is
reported as an error; it is not silently rerun on the CPU.

## Requirements

The validated environment is **Ubuntu 22.04, x86_64, on WSL2**. The build
requires Linux x86_64; the package commands below target Ubuntu 22.04.

| Tool | Version used |
| --- | --- |
| Clang / LLD | 19.1.7 / major version 19 |
| Bazel | 9.1.0 |
| Python | 3.13.18 |
| CMake | 3.31.10; project minimum 3.26 |
| Ninja | 1.13.2 |
| uv, for local Python setup | 0.13.8 |

The first compiler build can take hours. As a practical starting point, provide
16 GiB of memory to Linux/WSL, use four build jobs, and allow about 80 GiB of
free SSD space. These are planning recommendations, not measured minimums;
the retained development workspace is already about 50 GiB. Keep WSL sources
and caches in its Linux filesystem, such as `~/projects`.

[dependencies.lock.json](dependencies.lock.json) pins source revisions, the
model, and target settings. This walkthrough needs the compiler and llama.cpp
checkouts. IREE, LLVM, CoralNPU, and MPACT come through the compiler's submodules
and Bazel dependencies. Separate Renode and MPACT checkouts are not needed.

## Quick start

Follow these steps in order for a **fresh checkout**, in the same Bash terminal.
If you already have a working environment, use
[Incremental builds](#incremental-builds) instead of recreating it.

### 1. Open Linux and clone the project

On Windows, install Ubuntu if needed from administrator PowerShell:

~~~powershell
wsl --install -d Ubuntu-22.04
~~~

Complete the distribution setup and restart if requested, then open it:

~~~powershell
wsl -d Ubuntu-22.04
~~~

See Microsoft's [WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)
for prerequisites. **All remaining commands run in Bash inside Linux/WSL.**

~~~bash
sudo apt update
sudo apt install -y git
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/SidekickLx/llama.cpp-coralnpu.git
cd llama.cpp-coralnpu

set -euo pipefail
export PROJECT_ROOT="$PWD"
mkdir -p downloads tools/bin repos models build
~~~

The SSH clone URL is `git@github.com:SidekickLx/llama.cpp-coralnpu.git`.

### 2. Install system prerequisites

The pinned upstream toolchain expects Clang 19 in `/usr/bin`. Ubuntu 22.04's
default CMake and Python packages alone are insufficient for this workflow.

~~~bash
sudo apt update
sudo apt install -y \
    build-essential git curl wget ca-certificates gnupg \
    lsb-release software-properties-common python3 python3-venv \
    pkg-config unzip zip zlib1g-dev

curl -fL https://apt.llvm.org/llvm.sh -o downloads/llvm.sh
sudo bash downloads/llvm.sh 19

/usr/bin/clang-19 --version
/usr/bin/ld.lld-19 --version
~~~

The installer from the [LLVM package repository](https://apt.llvm.org/) adds
the appropriate package source and installs the requested toolchain.

### 3. Install local Python and build tools

Use [uv](https://docs.astral.sh/uv/guides/install-python/) to install Python
inside the workspace, then install CMake and Ninja in a virtual environment.
The exporter and validation scripts use Python's standard library; PyTorch,
TensorFlow, JAX, and NumPy are not required for this walkthrough.

~~~bash
python3 -m venv tools/uv-bootstrap
tools/uv-bootstrap/bin/python -m pip install 'uv==0.13.8'

export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/tools/python"
tools/uv-bootstrap/bin/uv python install 3.13.18
tools/uv-bootstrap/bin/uv venv --python 3.13.18 --seed .venv
source .venv/bin/activate
python -m pip install 'cmake==3.31.10' 'ninja==1.13.2'

curl -fL \
    https://github.com/bazelbuild/bazel/releases/download/9.1.0/bazel-9.1.0-linux-x86_64 \
    -o downloads/bazel-9.1.0-linux-x86_64
(
    cd downloads
    echo 'a667454f3f4f8878df8199136b82c199f6ada8477b337fae3b1ef854f01e4e2f  bazel-9.1.0-linux-x86_64' \
        | sha256sum -c -
)
install -m 755 downloads/bazel-9.1.0-linux-x86_64 tools/bin/bazel-9.1.0
~~~

The binary/checksum come from the official
[Bazel 9.1.0 release](https://github.com/bazelbuild/bazel/releases/tag/9.1.0).
Create local configuration so later shells reuse the same tools and cache:

~~~bash
test ! -e env.sh
test ! -e bazel.local.rc
test ! -e tools/bin/bazel

cat > env.sh <<'EOF'
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CORAL_WORKSPACE="$PROJECT_ROOT"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/tools/python"
source "$PROJECT_ROOT/.venv/bin/activate"
export PATH="$PROJECT_ROOT/tools/bin:$PATH"
export CC=/usr/bin/clang-19
export CXX=/usr/bin/clang++-19
export CORALNPU_SIMULATOR=mpact
export CMAKE_BUILD_PARALLEL_LEVEL=4
EOF

cat > bazel.local.rc <<EOF
startup --output_user_root=$PROJECT_ROOT/.cache/bazel
build --jobs=4
build --local_resources=cpu=4
build --local_resources=memory=10000
test --test_output=errors
EOF

cat > tools/bin/bazel <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$workspace/tools/bin/bazel-9.1.0" \
    "--bazelrc=$workspace/bazel.local.rc" "$@"
EOF
chmod +x tools/bin/bazel

source ./env.sh
python --version
cmake --version
ninja --version
bazel --version
~~~

These configuration files are ignored by Git. Use a checkout path without
spaces for the generated Bazel configuration. If memory is limited, lower
`--jobs` and the memory budget in `bazel.local.rc` before the first build.

### 4. Fetch the pinned dependencies

This creates two checkouts at the exact commits in the lock file. It stops if
either destination already exists.

~~~bash
python - <<'PY'
import json
from pathlib import Path
import subprocess

lock = json.loads(Path("dependencies.lock.json").read_text())
for name in ("coralnpu-compiler", "llama.cpp"):
    target = Path("repos") / name
    if target.exists():
        raise SystemExit(f"Existing checkout: {target}; inspect it before continuing.")
    dependency = lock["repositories"][name]
    subprocess.run(["git", "init", str(target)], check=True)
    subprocess.run(
        ["git", "-C", str(target), "remote", "add", "origin", dependency["url"]],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(target), "fetch", "--depth=1", "origin", dependency["revision"]],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"],
        check=True,
    )
PY

export CORAL_SOURCE="$PROJECT_ROOT/repos/coralnpu-compiler"
(
    cd "$CORAL_SOURCE"
    git submodule update --init --depth=1 -j 4 -- .
    git -C third_party/iree submodule update --init --depth=1 -j 4 \
        -- . ':(exclude)third_party/llvm-project'
    ./scripts/patch-third_party.sh all
)
~~~

The official patches are necessary. Review their output: a fresh checkout
should apply them successfully. The script reports both already-applied patches
and conflicts as `SKIPPED`; investigate unexpected skips before building.
Patched submodules appearing modified is expected. See the
[pinned upstream instructions](https://github.com/google-coral/coralnpu-compiler/blob/770dc9332dffed8ff91d8cface7e9d176227d912/README.md)
for dependency details.

The pinned llama.cpp checkout is used without project patches.

### 5. Build the compiler, simulator, and runners

First build the compiler and MPACT shared library. This is the expensive step;
subsequent builds reuse its cache.

~~~bash
(
    cd "$CORAL_SOURCE"
    bazel build --config=dev \
        @iree_core//tools:iree-compile \
        @coralnpu_mpact//sim/hw_sim:libcoralnpu_simulator_mpact.so
)
MPACT_LIB="$(
    cd "$CORAL_SOURCE"
    bazel info --config=dev bazel-bin
)/external/coralnpu_mpact+/sim/hw_sim/libcoralnpu_simulator_mpact.so"
test -f "$MPACT_LIB"

cmake -S . -B build/m1 -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_C_COMPILER=clang-19 \
    -DCMAKE_CXX_COMPILER=clang++-19 \
    -DCORALNPU_MPACT_SIMULATOR_LIB="$MPACT_LIB" \
    -DCORAL_BUILD_M2=ON \
    -DBUILD_TESTING=ON

cmake --build build/m1 --target \
    coral-llama-runner coral-matmul-runner coral-adapter-test coral-ffn-planner-test -j 4
~~~

The `build/m1` name comes from the standalone runtime milestone; it also contains
M2. CMake imports the IREE runtime and llama.cpp sources. It requires an existing
MPACT library and does not launch a simulator build during configuration.

### 6. Download the first model and run the CPU baseline

**stories260K-f32** is a tiny Llama-architecture model with five layers, hidden
size 64, and a 512-token vocabulary. Its GGUF is about 1.13 MiB. It is useful
for integration tests, rather than general conversation.

Download the pinned revision and verify its checksum:

~~~bash
python - <<'PY'
import hashlib
import json
from pathlib import Path
import urllib.request

model = json.loads(Path("dependencies.lock.json").read_text())["model"]
target = Path("models") / model["file"]
target.parent.mkdir(exist_ok=True)

def verified(path):
    payload = path.read_bytes()
    return len(payload) == model["bytes"] and hashlib.sha256(payload).hexdigest() == model["sha256"]

if target.exists():
    if not verified(target):
        raise SystemExit(f"Checksum mismatch: {target}; preserve and inspect this file.")
else:
    url = f'https://huggingface.co/{model["repo"]}/resolve/{model["revision"]}/{model["file"]}'
    partial = target.with_suffix(target.suffix + ".partial")
    if partial.exists():
        raise SystemExit(f"Existing partial download: {partial}; inspect it before retrying.")
    with urllib.request.urlopen(url) as response, partial.open("xb") as output:
        output.write(response.read())
    if not verified(partial):
        raise SystemExit(f"Downloaded model failed checksum verification: {partial}")
    partial.rename(target)
print(f"Verified {target}: {model['sha256']}")
PY

export DEMO_DIR="$(mktemp -d "$PROJECT_ROOT/build/demo-XXXXXX")"
printf 'Demo directory: %s\n' "$DEMO_DIR"

./build/m1/coral-llama-runner \
    --mode cpu \
    --model models/stories260K-f32.gguf \
    --prompt "Once upon a time" \
    --decode 3 \
    --output "$DEMO_DIR/cpu"

python -m json.tool "$DEMO_DIR/cpu/summary.json"
~~~

Expect `"status": "completed"`, `"mode": "cpu"`, and
`"coral_registered": false`. This diagnostic runner writes tokens, logits, and
logs rather than printing a generated story. It performs one prefill and three
decode steps, continuing for the requested step count even if it selects EOS.

The CPU run records compatible matrix shapes in `profiles.tsv`. There are nine
for this model and prompt. They still need to be compiled for the Coral run.

### 7. Compile the observed shapes to VMFB

Define a shell helper for strict F32 compilation, also used by the tests below.
The default target allows Zvt and uses the pinned 8 KiB ITCM / 32 KiB DTCM profile.

~~~bash
compile_matmul() {
    local m="$1" k="$2" n="$3" stem="$4"

    python "$PROJECT_ROOT/compiler/export_matmul.py" \
        --m "$m" --k "$k" --n "$n" --output "$stem.mlir"
    (
        cd "$CORAL_SOURCE"
        bazel run --config=dev @iree_core//tools:iree-compile -- \
            "$stem.mlir" \
            --iree-input-type=stablehlo \
            --iree-execution-model=async-internal \
            --iree-hal-target-device=local \
            --iree-hal-local-target-device-backends=llvm-cpu \
            --iree-llvmcpu-target-cpu=host \
            --iree-hal-target-device=coralnpu \
            --coralnpu-fast-math=false \
            --coralnpu-roofline-speedup-threshold=0 \
            --coralnpu-dump-affinity-profile-format=pretty \
            -o "$stem.vmfb"
    ) > "$stem.compile.log" 2>&1
}

export ARTIFACT_DIR="$DEMO_DIR/artifacts"
mkdir "$ARTIFACT_DIR"

while read -r m k n filename; do
    compile_matmul "$m" "$k" "$n" "$ARTIFACT_DIR/${filename%.vmfb}"
done < <(tail -n +2 "$DEMO_DIR/cpu/profiles.tsv")

# Publish the index only after every compilation succeeds.
cp "$DEMO_DIR/cpu/profiles.tsv" "$ARTIFACT_DIR/profiles.tsv"
~~~

Each shape produces `.mlir`, `.vmfb`, and a `.compile.log` with compilation and
placement information. Inspect the log if compilation fails. The local target
supports VM/HAL orchestration; the runtime rejects host executable loading to
catch unintended compute placement. Actual Coral execution is checked at runtime.

Weights are passed to these programs by the adapter. There is no GGUF-to-MLIR
translation or compiler invocation inside inference.

### 8. Run the same token sequence through Coral

~~~bash
./build/m1/coral-llama-runner \
    --mode coral \
    --model models/stories260K-f32.gguf \
    --tokens "$DEMO_DIR/cpu/tokens.txt" \
    --artifacts "$ARTIFACT_DIR" \
    --output "$DEMO_DIR/coral"

python -m json.tool "$DEMO_DIR/coral/summary.json"
~~~

`--tokens` replays the exact CPU prefill and decode inputs. It cannot be
combined with `--prompt` or `--decode`. Comparisons therefore use the same
sequence even if an argmax decision differs.

The recorded successful run for the pinned setup has:

| Evidence | Recorded value |
| --- | ---: |
| Logits | 4 rows × 512 vocabulary entries |
| Completed Coral matmuls | 144 |
| Coral dispatches | 256 |
| Kernel instructions | 1,447,460 |
| IREE host executable load attempts | 0 |
| Failed dispatches / observer errors | 0 |
| Maximum absolute CPU/Coral logit error | `7.152557373046875e-6` |

The runner requires actual Coral dispatches at every inference step. Unsupported
operations still execute on the CPU; zero IREE host loads does not mean the
whole model ran on Coral. See the [M2 report](docs/m2-test-report.md) for the
node-level evidence.

### 9. Check correctness automatically

~~~bash
python tests/ggml/verify_runner.py \
    --runner build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --artifacts "$ARTIFACT_DIR"
~~~

This launches fresh CPU, CPU-replay, and Coral processes, compares all 2,048
logits, checks dispatch/cache evidence, and exercises six failure cases.
The fixed tolerance is `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`.
Inference subprocesses have no compiler or shell in `PATH`.

The script prints its new `build/m2-results/runner-*` directory and writes
`verification.json` on success. Keep that report with the logs.

## Outputs and reuse

| File | Purpose |
| --- | --- |
| `summary.json` | Completion marker, devices, dimensions, and cumulative statistics |
| `tokens.txt` | Exact prefill and decode inputs for replay |
| `logits.f32` | Little-endian F32 logits, one row per inference step |
| `steps.jsonl` | Per-step argmax, timing, placement counts, and runtime statistics |
| `trace.jsonl` | Tensor metadata, node placement, dispatches, and instructions |
| `placement.json` | Opt-in static policy, cached profile decisions, reasons, and planning statistics |
| `profiles.tsv` | Static matmul shapes and expected VMFB filenames |

Output directories must be new. The example uses `mktemp` to preserve earlier
runs. Keep `DEMO_DIR` and `ARTIFACT_DIR` for subsequent tests. In another terminal,
source `env.sh` and set those variables to your earlier run's actual directories.

A different prompt or model may introduce new shapes. Repeat the CPU-profile
and AOT steps in a new directory before the Coral run. Current acceptance
evidence covers the pinned stories260K model and short sequence only.

## Tests

### Model integration

Quick start step 9 is the model regression suite. Omitting `--artifacts` runs
only CPU and basic error-path checks; that does not validate Coral execution.
See the [runner guide](docs/m2-runner.md) for the full contract.

### Runtime and adapter boundaries

In the same terminal as Quick start, reuse `compile_matmul` to prepare three
small runtime fixtures and register them with CTest:

~~~bash
export TEST_ARTIFACTS="$(mktemp -d "$PROJECT_ROOT/build/test-artifacts-XXXXXX")"
for m in 1 16 32; do
    compile_matmul "$m" 16 8 "$TEST_ARTIFACTS/m${m}_zvt"
done

cmake -S . -B build/m1 \
    -DM1_VMFB_M1="$TEST_ARTIFACTS/m1_zvt.vmfb" \
    -DM1_VMFB_M16="$TEST_ARTIFACTS/m16_zvt.vmfb" \
    -DM1_VMFB_M32="$TEST_ARTIFACTS/m32_zvt.vmfb"
ctest --test-dir build/m1 --output-on-failure
~~~

Expect ten passing tests: three M1 shapes, `m2_adapter_boundaries`,
`m3_ffn_planner`, `m6_weight_readback_aliases`, `m6_weight_residency_policy`,
`m6_buffer_pool_lifetimes`, `m6_static_placement_policy`, and
`m6_intermediate_residency`.
The adapter suite runs 23 isolated cases with 95 checks covering capability
queries, CPU routing, mixed graphs, mutable/immutable weights, cache reuse,
and failure propagation. CTest registers artifact-dependent tests only after
you supply the VMFB paths.

To run the adapter suite directly:

~~~bash
python tests/ggml/verify_adapter.py \
    --runner build/m1/coral-adapter-test \
    --m1-vmfb "$TEST_ARTIFACTS/m1_zvt.vmfb" \
    --m16-vmfb "$TEST_ARTIFACTS/m16_zvt.vmfb"
~~~

See the [adapter acceptance report](docs/m2-adapter-validation.md) for coverage.
The broader M1 validation also compares Zvt/RVV and checks file I/O and
rejection paths; the [M1 guide](docs/m1-runtime.md) describes its extra fixtures.

### Complete M3 acceptance

After preparing the matmul artifacts above, follow the
[M3 member guide](docs/m3-pointwise.md) once to build the StableHLO tools and
prepare the separate pointwise artifacts. Reuse those directories and build
the acceptance executables:

~~~bash
cmake --build build/m1 --target \
    coral-matmul-runner coral-llama-runner coral-adapter-test \
    coral-ffn-planner-test coral-ggml-import-test coral-model-import-test \
    coral-pointwise-test coral-member-adapter-test -j4
# Set POINTWISE_DIR to the directory printed by prepare_pointwise.py.
python tests/verify_m3.py \
    --matmuls "$ARTIFACT_DIR" --pointwise "$POINTWISE_DIR"
~~~

The gate runs nine suites, including the five CTests, original M2 inference,
standard verifier/reference checks, synthetic and real complete FFN imports,
fusion/lifetime checks, and actual Coral member execution. It requires the
clean locked llama.cpp checkout and configured M1 fixtures. It keeps builds,
artifacts and logs, and writes a new report under `build/m3-acceptance-results/`.
See the [M3 acceptance report](docs/m3-ffn-acceptance.md) for exact coverage,
numerical results, diagnostic timing and the M4 boundary.

### Independent complete FFN runner

Build `coral-ffn-runner` and `coral-ffn-cpu-reference` using the existing M2
configuration. The [runner guide](docs/m4-runner.md) explains tensor inputs,
batch execution, safe result publication and the three-way verifier.
The [recorded report](docs/m4-runner-test-report.md) includes a command for
replaying a captured real-model FFN, all nine profiles, numerical errors,
fresh-process reload evidence and simulator timings.

### Complete GGML FFN regions

The [integration guide](docs/m4-ggml-regions.md) documents the optional
`ffn.tsv` catalog, plan lifetime, fallback rules, cache ownership and counters.
The [acceptance report](docs/m4-ggml-region-test-report.md) contains reproducible
commands, raw evidence locations and paired model measurements. Build
`coral-ffn-region-test` for scheduler boundary tests, then run
`tests/ggml/verify_ffn_region_backend.py` and `tests/ggml/verify_ffn_regions.py`
with your retained matmul, pointwise and complete FFN artifact directories.
Inference invokes no compiler; a clean locked llama.cpp checkout is required.

### AOT deployment without a compiler

The [deployment acceptance report](docs/m4-deployment-test-report.md) shows how
to prepare an isolated runtime root containing only runners, runtime libraries,
model data and AOT packages, then verify it in Linux namespaces.
The test checks actual compiler-launch failures, fresh-process loading,
mixed matmul/FFN model execution and numerical results. Development compilers
and caches stay intact. Namespace/chroot setup requires root; all deployed
programs run as an unprivileged user.

### FFN JIT and persistent cache

The [M5 guide](docs/m5-jit.md) covers configuration, worker isolation, cache
identity, invalidation, failure recovery, counters and reproducible tests.
JIT is disabled by default. Use `--jit-config` with backend observation and a
member catalog to compile missing complete FFN packages on demand.
Existing AOT entries take precedence.

P1/P2 are also opt-in. After the setup above, create a new local configuration:

~~~bash
python compiler/jit_worker.py configure \
  --cache build/ffn-cache --output build/jit-p1-p2.json \
  --weight-layout transposed --m-buckets 1 4 8
~~~

Pass that file to the runner's `--jit-config` option with a member-only catalog.
Decode M=1 stays exact; prefill can reuse a larger capacity. The
[guide](docs/m5-optimizations.md) covers AOT catalogs, runtime boundaries and
weight invalidation. These policies have profile-dependent costs; exact/native
remains the default. The [combined acceptance](docs/m5-optimization-test-report.md)
includes CPU/StableHLO/Coral checks and compiler-free deployment.

### M6 memory baseline

The [step 1 case studies](docs/m6-memory-report.md) separate host copies, HAL
allocations and actual simulator API transfers, with per-dispatch diagrams and
reproduction commands. The [memory contracts](docs/m6-memory-contracts.md)
define ownership and invalidation requirements. Diagnostics are opt-in; memory
pooling and immutable residency are not enabled by this step.

The next independent gate, [immutable FFN weight readback](docs/m6-weight-readback.md),
adds `--ffn-weight-readback skip` to both Coral runners. It is disabled by default
and retains no weight reuse across dispatches. It removes the three prepared
weights' simulator readbacks while preserving their uploads and all activation
and workspace synchronization. The guide includes the API, reproduction command,
alias/lifecycle checks and measured results.

[Budgeted FFN weight residency](docs/m6-weight-residency.md) now adds
`--weight-residency-bytes N` and `--weight-residency-policy pin-first|lru`.
It requires readback skipping and defaults to zero bytes. The device owns
aligned resident allocations, checks snapshot generation/layout, and retires
entries on replacement or release. Activation/workspace staging stays unchanged.
The report compares constrained and full budgets and includes actual transfer
counts, numerical controls and simulator timings.

[Staging/output pools](docs/m6-buffer-pools.md) add independent
`--host-buffer-pool-bytes N` and `--hal-buffer-cache on` options, both disabled
by default. Host result leases preserve ownership across later calls and resets;
the HAL path uses IREE's existing caching allocator. The report separates
logical requests from physical allocations and documents the memory/latency
tradeoffs. Pooling does not eliminate simulator staging transfers.

[Static placement](docs/m6-static-placement.md) adds optional
`--placement-policy FILE`. The existing GGML scheduler routes declined member
profiles to CPU; a separate post-split check selects complete FFN versus member
execution. The [example policy](docs/placement-selective.example.json) is a
demonstration, not a hardware-calibrated optimum. Every run writes
`placement.json`, including an explicit disabled marker when no policy is used.
The report covers planning overhead, actual mixed backend ownership, AOT/JIT,
bucket rejection, numerical checks and simulator transfer/performance evidence.

[Writable FFN intermediates](docs/m6-intermediate-residency.md) add
`--intermediate-residency-bytes N` to both runners. Default `0` disables the
optimization; positive budgets require `--ffn-weight-readback skip` and are
rounded down to 64-byte alignment (maximum 128 MiB). During one validated FFN,
admitted VM allocations retain stable DDR addresses and skip repeated uploads
and immediate readbacks. The returned output is synchronized before publication;
other private dirty data is discarded at scope exit. Insufficient capacity
streams safely. The tested 256 KiB budget covers both native and P1 workspaces;
it is a capacity example, not a universal recommendation. No llama.cpp patch is
required. The report includes standalone, full-model, JIT, lifecycle and measured
traffic/performance evidence.

### Performance measurements

After correctness passes, measure repeated CPU/Coral runs on the same inputs:

~~~bash
python tests/ggml/benchmark_runner.py \
    --runner build/m1/coral-llama-runner \
    --model models/stories260K-f32.gguf \
    --tokens "$DEMO_DIR/cpu/tokens.txt" \
    --artifacts "$ARTIFACT_DIR" \
    --warmup-pairs 2 \
    --repeats 20
~~~

Results go into a new `build/m2-benchmarks/paired-*` directory. The
[recorded report](docs/m2-test-report.md) measured median warm decode times of
0.782 ms/token on CPU and 25.972 ms/token through MPACT. These are timings of a
traced software simulator on one host, **not hardware NPU throughput**.
Logical upload/download counts also do not measure all internal DDR/TCM
traffic or peak device memory.

## Repository layout

| Path | Responsibility |
| --- | --- |
| [`src/runtime/`](src/runtime/) | Shared VM/HAL runtime, matmul/pointwise execution, complete FFN modules and weight snapshots |
| [`src/artifacts/`](src/artifacts/) | FFN package integrity, compatibility and ABI validation without compiler dependencies |
| [`src/ggml/`](src/ggml/) | Backend capability/routing logic, artifact and weight-cache integration, model runner |
| [`src/support/`](src/support/) | Shared JSON helpers and bounded FFN tensor input/output |
| [`src/validation/`](src/validation/) | Separate GGML CPU FFN oracle for numerical acceptance |
| [`src/contracts/`](src/contracts/) | FFN ABI, shapes, numerical policy, tensor roles and artifact contract |
| [`src/planner/`](src/planner/) | M3 FFN recognition, capability/legality checks, allocation dependencies and live guards |
| [`compiler/export_matmul.py`](compiler/export_matmul.py) | Export static F32 matmul shapes to StableHLO text |
| [`compiler/compile_ffn.py`](compiler/compile_ffn.py) | Admit, compile, validate and atomically publish complete FFN AOT packages |
| [`artifacts/`](artifacts/) | Versioned artifact manifest schemas; generated binaries stay in ignored build directories |
| [`tests/runtime/`](tests/runtime/) | Standalone runtime validation across compiled profiles |
| [`tests/ggml/`](tests/ggml/) | Adapter boundaries, model comparisons, and performance measurements |
| [`docs/`](docs/) | Plan, environment baseline, run guides, and validation reports |
| [`dependencies.lock.json`](dependencies.lock.json) | Dependency revisions, patch hashes, model checksum, and target profile |
| [`CMakeLists.txt`](CMakeLists.txt) | Runtime build, optional M2 integration, and CTest registration |

Local-only paths are excluded from Git:

| Path | Local contents |
| --- | --- |
| `repos/` | Downloaded upstream source checkouts |
| `tools/`, `.venv/` | Installed tools and Python environments |
| `downloads/`, `models/` | Downloaded installers and GGUF assets |
| `.cache/` | Dependency build cache |
| `build/` | Runners, VMFBs, compiler logs, inference outputs, and test reports |
| `.local/`, `env.sh`, `bazel.local.rc` | Machine-specific records and configuration |

## Development

### Where to start reading

1. Read [the project plan](docs/project-plan.md) and the
   [M3 FFN contract](docs/m3-contracts.md) for architecture, interfaces, and
   the ordered implementation/acceptance steps.
2. Follow [`compiler/export_matmul.py`](compiler/export_matmul.py) to see the
   tensor ABI in a small StableHLO module.
3. Read [`src/runtime/matmul_runtime.h`](src/runtime/matmul_runtime.h) and
   [its implementation](src/runtime/matmul_runtime.cc) for loading, binding,
   invocation, and dispatch observation.
4. Read [`src/ggml/ggml_coral.cc`](src/ggml/ggml_coral.cc) for operation support
   and backend integration, then
   [`src/ggml/llama_runner.cc`](src/ggml/llama_runner.cc) for the model entry point.
5. Extend the relevant test in `tests/runtime/` or `tests/ggml/` alongside
   a behavior change.

### Incremental builds

From an existing checkout with a configured `build/m1` directory:

~~~bash
source ./env.sh
cmake --build build/m1 --target \
    coral-llama-runner coral-matmul-runner coral-adapter-test coral-ffn-planner-test -j 4
~~~

Keep build outputs and dependency caches. Reuse the same toolchain and Bazel
configuration between shells. Project C++ changes normally need only the build
above; exporter, target-flag, or compiler changes require matching VMFBs.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| Clang 19 is missing | Step 2 must provide `/usr/bin/clang-19` and LLD 19 |
| CMake cannot find the simulator | Build MPACT and pass its existing `.so` with `CORALNPU_MPACT_SIMULATOR_LIB` |
| Compiler build is slow or runs out of memory | Preserve the cache, lower job/resource limits, and resume the same build |
| Compilation fails | Read the shape's `.compile.log`; confirm pinned sources and patches |
| Runner refuses an output directory | Select a new directory; existing results are preserved |
| No Coral offload occurs | Check dtype/layout/precision and whether shapes have compiled entries in `profiles.tsv` |
| VMFB ABI or load failure | Use artifacts matching these shapes and pinned dependencies; inspect compiler/runtime logs |
| CTest finds fewer than five tests | Enable M2/testing, build the test executable, and configure all three `M1_VMFB_M*` paths |
| Another terminal cannot find tools | Source `env.sh` before building or running preparation steps |

### Contributing and roadmap

See [CONTRIBUTING.md](CONTRIBUTING.md). Include numerical results and actual
execution evidence for backend changes. Keep machine-specific paths,
credentials, models, upstream checkouts, and generated binaries out of commits.

Future work includes device memory/staging reuse, W8A8 and packed W4A8 device
execution, concurrent request handling, and SoC/Linux-driver integration.
The [project plan](docs/project-plan.md) records the scope. Release numbers
will be assigned separately from development milestones.

## License

Original work is licensed under the [MIT License](LICENSE). Referenced and
downloaded upstream projects and models retain their respective licenses;
this repository does not relicense third-party materials. The adapted CoralNPU
dispatch protocol retains Apache-2.0; see [third-party notices](THIRD_PARTY_NOTICES.md).

M3 development: [interface and semantic contract](docs/m3-contracts.md) and
[upstream graph integration](docs/m3-graph-export.md), plus
[StableHLO construction, verification and reference evaluation](docs/m3-stablehlo.md),
[GGML importer interfaces and tests](docs/m3-importer.md),
[unpatched integration and fusion acceptance](docs/m3-unpatched-test-report.md),
and [complete M3 acceptance](docs/m3-ffn-acceptance.md).
