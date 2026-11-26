#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Accept host result leases and upstream HAL caching with physical allocation evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
from verify_ffn_weight_readback import (
    ROOT, run, write, payload, require, read_run, compare_logits, compare_tensors, require_clean)

MODES = {"off": (0, "off"), "host": (8192, "off"), "hal": (0, "on"),
         "both": (8192, "on"), "tiny": (128, "on")}
def switches(mode):
    host, hal = MODES[mode]
    return ["--host-buffer-pool-bytes", str(host), "--hal-buffer-cache", hal]

def normalized_host(memory):
    result = Counter()
    for name, count in memory["host_bytes"].items():
        result[name.replace("_allocate_zero", "_zero").replace("_reuse_zero", "_zero")] += count
    return result

def compare_memory(before, after):
    require(payload(before)["signatures"] == payload(after)["signatures"], "binding plan changed")
    require(before["simulator_bytes"] == after["simulator_bytes"], "simulator traffic changed")
    require(normalized_host(before) == normalized_host(after), "logical host work changed")
    require(before["hal_allocation_requests"] == after["hal_allocation_requests"],
            "pool changed logical HAL request count")
    require(after["hal_backing_allocations"] is not None, "missing physical allocation instrumentation")
    return {key: after[key] for key in (
        "hal_allocation_requests", "hal_backing_allocations", "hal_backing_allocated_bytes",
        "hal_backing_bytes_peak", "hal_requested_bytes_peak", "hal_host_bytes_peak",
        "hal_device_bytes_peak", "live_hal_allocations_at_exit")}

def pool_stats(stats, mode):
    result = {key: value for key, value in stats.items() if key.startswith("host_pool_")}
    require(result["host_pool_idle_peak_bytes"] <= MODES[mode][0], "idle pool limit exceeded")
    require(result["host_pool_leased_bytes"] == 0, "synchronous caller retained an unexpected lease")
    if MODES[mode][0] >= 8192:
        require(result["host_pool_reuses"] > 0 and result["host_pool_allocations"] <
                result["host_pool_requests"], "host pool did not reuse")
    elif MODES[mode][0] == 0:
        require(result["host_pool_reuses"] == 0, "disabled pool unexpectedly reused")
    else:
        # A small cache may still admit small attention projection results.
        require(result["host_pool_allocations"] > 0, "small-pool allocation evidence missing")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native-catalog", "layout-catalog", "bucket-evidence", "real-fixtures"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--trace-build", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    require(args.rounds >= 5, "at least five timing rounds")
    for key, value in vars(args).items():
        if isinstance(value, Path): setattr(args, key, value.resolve(strict=True))
    revision = require_clean()
    work = Path(tempfile.mkdtemp(prefix="m6-pools-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    catalogs = {"native": args.native_catalog, "transposed": args.layout_catalog}
    buckets = json.loads((args.bucket_evidence / "report.json").read_text())
    standalone = []
    long_options = None
    for layout, catalog in catalogs.items():
        for phase, m, step in (("decode", 1, 1), ("prefill", 5, 0)):
            fixture = args.real_fixtures / f"capture/step-{step}-ffn-0"
            oracles = [json.loads((fixture / name).read_text())["outputs"][0]
                       for name in ("ggml-output.json", "reference-output.json")]
            for capacity in (m, 8):
                name = f"{layout}-m{m}-b{capacity}"
                artifact = catalog / ("real-" + phase)
                if capacity != m:
                    record = next(c for c in buckets["cases"] if c["case"] == f"{layout}-m{m}-d64-f172")
                    artifact = args.bucket_evidence / "cache/entries" / record["key"]
                options = ["--artifact", artifact, "--inputs", fixture / "inputs.json",
                           "--weight-layout", layout, "--capacity-m", str(capacity)]
                if layout == "transposed" and m == 1 and capacity == 8: long_options = options
                baseline = None
                expected = None
                for mode in ("off", "host", "hal", "both"):
                    label = name + "-" + mode
                    memory = run([args.trace_build / "coral-ffn-runner", *options, *switches(mode),
                        "--repeat", "20", "--output", work / (label + ".json")], work, label, True)
                    report = json.loads((work / (label + ".json")).read_text())
                    actual = report["cases"][0]["outputs"][0]
                    errors = [compare_tensors(actual, oracle) for oracle in oracles]
                    require(all(e["status"] == "passed" for e in errors), "standalone numerical error")
                    if baseline is None: baseline, expected = memory, actual
                    require(actual == expected, "standalone output changed")
                    counters = pool_stats(report["cycles"][0]["stats"], mode)
                    allocation = compare_memory(baseline, memory)
                    if MODES[mode][1] == "on":
                        require(memory["hal_backing_allocations"] < baseline["hal_backing_allocations"],
                                "HAL cache did not reduce physical allocations")
                    standalone.append({"case": label, "allocations": allocation,
                                       "host_pool": counters, "numerical": errors})
                for residency in (0, 132096):
                    label = name + "-lifetime-" + str(residency)
                    extra = ["--ffn-weight-readback", "skip", "--weight-residency-bytes", str(residency)]
                    run([args.trace_build / "coral-buffer-pool-test", *options, *extra,
                         "--output", work / (label + ".json")], work, label, True)
    print("Standalone: 32 cases and sixteen held-result/reset controls passed", flush=True)

    long_runs = {}
    for mode in ("off", "both"):
        for count in (20, 100):
            label = f"long-{mode}-{count}"
            memory = run([args.trace_build / "coral-ffn-runner", *long_options, *switches(mode),
                "--repeat", str(count), "--output", work / (label + ".json")], work, label, True)
            stats = json.loads((work / (label + ".json")).read_text())["cycles"][0]["stats"]
            long_runs[label] = {"allocations": compare_memory(memory, memory),
                                "host_pool": pool_stats(stats, mode)}
    for field in ("hal_backing_allocations", "hal_backing_bytes_peak"):
        require(long_runs["long-both-20"]["allocations"][field] ==
                long_runs["long-both-100"]["allocations"][field], "HAL high-water grows after warmup")
    require(long_runs["long-both-20"]["host_pool"]["host_pool_allocations"] ==
            long_runs["long-both-100"]["host_pool"]["host_pool_allocations"], "host pool grows after warmup")

    scheduler = []
    for layout, catalog in catalogs.items():
        for mode in ("mutable", "immutable", "weight-generation", "external-consumer", "external-view",
                     "callbacks", "callback-subdivision", "stale-metadata", "disabled"):
            label = "scheduler-" + layout + "-" + mode
            run([args.build_dir / "coral-ffn-region-test", mode, catalog, "--buffer-pools"], work, label)
            scheduler.append(label)
    print("Scheduler: eighteen pool/residency combinations passed", flush=True)
    runner = args.build_dir / "coral-llama-runner"
    model = ROOT / "models/stories260K-f32.gguf"
    run([runner, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu")
    _, cpu = read_run(work / "cpu", "cpu")
    models, commands = {}, {}
    for layout, catalog in catalogs.items():
        commands[layout] = ["--model", model, "--mode", "coral", "--observation", "backend",
                            "--artifacts", catalog, "--tokens", work / "cpu/tokens.txt"]
        models[layout] = {}
        for policy, extra in (("keep", []), ("zero", ["--ffn-weight-readback", "skip"]),
                              ("full", ["--ffn-weight-readback", "skip", "--weight-residency-bytes", "660480"])):
            baseline = None
            base_stats = None
            for mode in MODES:
                label = f"model-{layout}-{policy}-{mode}"
                memory = run([args.trace_build / "coral-llama-runner", *commands[layout], *extra,
                    *switches(mode), "--output", work / label], work, label, True)
                summary, actual = read_run(work / label, "coral")
                stats = summary["stats"]
                error = compare_logits(actual, cpu)
                require(stats["ffn_calls"] == 20 and stats["matmuls"] == 84, "incomplete workload")
                if baseline is None: baseline, base_stats = memory, stats
                for key in ("coral_dispatches", "kernel_instructions", "failed_dispatches",
                            "observer_errors", "ffn_weight_uploads_avoided", "ffn_weight_readbacks_skipped"):
                    require(stats[key] == base_stats[key], "pool changed execution/residency")
                require((work / label / "logits.f32").read_bytes() ==
                        (work / f"model-{layout}-{policy}-off/logits.f32").read_bytes(),
                        "model logits not bit-identical")
                allocations = compare_memory(baseline, memory)
                if MODES[mode][1] == "on":
                    require(memory["hal_backing_allocations"] < baseline["hal_backing_allocations"],
                            "model physical allocations not reduced")
                models[layout][policy + "-" + mode] = {
                    "allocations": allocations, "host_pool": pool_stats(stats, mode),
                    "bit_identical_logits": True, "max_abs_logit_error_vs_cpu": error,
                    "simulator_bytes": memory["simulator_bytes"], "stats": stats}
    print("Model: thirty layout/residency/pool cases passed", flush=True)
    invalid = [["--host-buffer-pool-bytes", "-1"], ["--host-buffer-pool-bytes", "1073741825"],
               ["--hal-buffer-cache", "invalid"]]
    for index, extra in enumerate(invalid):
        run([runner, *commands["transposed"], *extra, "--output", work / f"invalid-{index}"],
            work, f"invalid-{index}", expected=1)
    require("CORAL_MEMORY_TRACE:BOOL=OFF" in (args.build_dir / "CMakeCache.txt").read_text(),
            "memory diagnostics compiled into timing binary")
    timed = ("off", "host", "hal", "both")
    timing = {layout: {mode: [] for mode in timed} for layout in catalogs}
    residency = ["--ffn-weight-readback", "skip", "--weight-residency-bytes", "660480"]
    for repeat in range(args.rounds):
        offset = repeat % 4
        for layout in (list(catalogs) if repeat % 2 == 0 else list(reversed(catalogs))):
            for mode in timed[offset:] + timed[:offset]:
                label = f"timing-{layout}-{mode}-{repeat}"
                run([runner, *commands[layout], *residency, *switches(mode), "--output", work / label], work, label)
                require((work / label / "logits.f32").read_bytes() ==
                        (work / f"model-{layout}-full-off/logits.f32").read_bytes(), "untraced output changed")
                steps = [json.loads(line) for line in (work / label / "steps.jsonl").read_text().splitlines()]
                timing[layout][mode].append({"prefill_ms": steps[0]["wall_ms"],
                    "decode_ms_per_token": statistics.mean(s["wall_ms"] for s in steps[1:])})
    for layout in timing:
        for mode, samples in list(timing[layout].items()):
            timing[layout][mode] = {"samples": samples,
                "median_prefill_ms": statistics.median(s["prefill_ms"] for s in samples),
                "median_decode_ms_per_token": statistics.median(s["decode_ms_per_token"] for s in samples)}
    label = "aot-exec-proof"
    run(["strace", "-f", "-e", "execve", "-o", work / (label + ".strace"), runner,
         *commands["transposed"], *residency, *switches("both"), "--output", work / label], work, label)
    execs = [s for s in (work / (label + ".strace")).read_text().splitlines() if "execve(" in s]
    require(len(execs) == 1, "AOT spawned a subprocess")
    run([sys.executable, ROOT / "tests/runtime/verify_memory_trace.py", "--evidence", work,
         "--trace-name", "transposed-m1-b1-both.memory.jsonl"], work, "trace-negatives")
    require_clean()
    report = {"schema": "coral.m6.buffer-pools.evidence.v1", "status": "passed",
        "llama_revision": revision, "standalone": standalone, "lifecycle_profiles": 16,
        "long_runs": long_runs, "scheduler": scheduler, "model": models, "timing": timing,
        "rounds": args.rounds, "trace_negative_cases": 8, "invalid_cli_cases": len(invalid), "aot_execve_count": len(execs),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "trace_runner_sha256": hashlib.sha256((args.trace_build / "coral-llama-runner").read_bytes()).hexdigest()}
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)

if __name__ == "__main__":
    main()
