#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Accept invocation-scoped writable FFN residency using numerical and traffic evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import shutil
from analyze_memory_trace import analyze
import tempfile
import sys
from verify_static_placement import member_catalog
from verify_ffn_weight_readback import (
    ROOT, run, write, require, read_run, compare_logits, compare_tensors, require_clean)

MODES = ("off", "tiny", "partial", "resident", "full-off", "full")
def switches(mode, model=False):
    result = ["--ffn-weight-readback", "skip", "--intermediate-residency-bytes",
              str(128 if mode == "tiny" else 65536 if mode == "partial" else 262144 if mode in ("resident", "full") else 0)]
    if mode.startswith("full"):
        result += ["--weight-residency-bytes", str(660480 if model else 132096),
                   "--host-buffer-pool-bytes", "8192", "--hal-buffer-cache", "on"]
    return result

def evidence(memory, stats):
    require(stats["intermediate_resident_bytes"] == 0, "dirty scope survived a call")
    require(stats["intermediate_resident_peak_bytes"] <= 262144, "intermediate budget exceeded")
    return {"stats": stats, "simulator_bytes": memory["simulator_bytes"],
            "hal_backing_bytes_peak": memory["hal_backing_bytes_peak"],
            "hal_backing_allocations": memory["hal_backing_allocations"],
            "live_hal_allocations_at_exit": memory["live_hal_allocations_at_exit"]}

def same_f32(actual, expected):
    return (actual["dtype"] == expected["dtype"] and actual["shape"] == expected["shape"] and
            struct.pack("<" + "f" * len(actual["values"]), *actual["values"]) ==
            struct.pack("<" + "f" * len(expected["values"]), *expected["values"]))

def execution_equal(before, after):
    for key in ("calls_completed", "coral_dispatches", "kernel_instructions",
                "failed_dispatches", "host_executable_load_attempts", "observer_errors"):
        require(before[key] == after[key], "execution changed: " + key)

def traffic_reduced(before, after):
    a, b = before["simulator_bytes"], after["simulator_bytes"]
    for field in ("payload_write", "payload_read"):
        require(b[field] < a[field], "resident traffic not reduced: " + field)
    for field in ("firmware_write", "control_write", "control_read"):
        require(b[field] == a[field], "non-payload traffic changed")
    return {field: a[field] - b[field] for field in ("payload_write", "payload_read")}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native-catalog", "layout-catalog", "bucket-evidence", "real-fixtures",
                "fault-artifact", "valid-tiny"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--trace-build", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    require(args.rounds >= 5, "at least five timing rounds")
    for key, value in vars(args).items():
        if isinstance(value, Path): setattr(args, key, value.resolve(strict=True))
    revision = require_clean()
    work = Path(tempfile.mkdtemp(prefix="m6-intermediate-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    catalogs = {"native": args.native_catalog, "transposed": args.layout_catalog}
    buckets = json.loads((args.bucket_evidence / "report.json").read_text())
    runner = args.build_dir / "coral-llama-runner"
    run([args.build_dir / "coral-intermediate-residency-test",
         args.layout_catalog / "real-decode/region.vmfb"], work, "ranges-and-imports")
    run(["ctest", "--test-dir", args.build_dir, "--output-on-failure"], work, "ctest")
    run([args.build_dir / "coral-ffn-runtime-test", "poison-resident",
         args.fault_artifact, "2", "3", "4", "output violates", args.valid_tiny], work, "failure-and-reset")
    # Change an actual VM import and rehash the counterfactual package, so
    # rejection must come from the coherence gate rather than file integrity.
    unsafe = work / "unsafe-import"
    shutil.copytree(args.layout_catalog / "real-decode", unsafe)
    vmfb = unsafe / "region.vmfb"
    contents = vmfb.read_bytes()
    require(b"hal.fence.await" in contents, "missing import negative fixture")
    vmfb.write_bytes(contents.replace(b"hal.fence.await", b"hal.buffer.load", 1))
    manifest = json.loads((unsafe / "manifest.json").read_text())
    manifest["files"]["region.vmfb"] = hashlib.sha256(vmfb.read_bytes()).hexdigest()
    (unsafe / "manifest.json").write_text(json.dumps(manifest))
    run([args.build_dir / "coral-ffn-runner", "--artifact", unsafe, "--inputs",
         args.real_fixtures / "capture/step-1-ffn-0/inputs.json", "--weight-layout", "transposed",
         *switches("resident"), "--output", work / "unsafe-output.json"],
         work, "unsafe-import", expected=1)
    require("intermediate residency rejects import: hal.buffer.load" in
            (work / "unsafe-import.stderr.txt").read_text(), "wrong unsafe-import rejection gate")
    require(not (work / "unsafe-output.json").exists(), "unsafe artifact published output")
    standalone, lifecycle = [], []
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
                modes, expected, baseline_stats = {}, None, None
                for mode in MODES:
                    label = name + "-" + mode
                    memory = run([args.trace_build / "coral-ffn-runner", *options, *switches(mode),
                                  "--repeat", "10", "--recreate", "2",
                                  "--output", work / (label + ".json")], work, label, True)
                    report = json.loads((work / (label + ".json")).read_text())
                    actual = report["cases"][0]["outputs"][0]
                    errors = [compare_tensors(actual, oracle) for oracle in oracles]
                    require(all(e["status"] == "passed" for e in errors), "standalone numerical error")
                    if expected is None:
                        expected = actual
                        baseline_stats = [cycle["stats"] for cycle in report["cycles"]]
                    require(same_f32(actual, expected), "standalone output differs bitwise")
                    for before, cycle in zip(baseline_stats, report["cycles"]):
                        execution_equal(before, cycle["stats"])
                    modes[mode] = evidence(memory, report["cycles"][0]["stats"])
                    modes[mode]["numerical"] = errors
                modes["resident"]["traffic_saved"] = traffic_reduced(modes["off"], modes["resident"])
                modes["full"]["traffic_saved"] = traffic_reduced(modes["full-off"], modes["full"])
                standalone.append({"case": name, "modes": modes})
                label = name + "-lifetime"
                run([args.trace_build / "coral-buffer-pool-test", *options, *switches("full"),
                     "--output", work / (label + ".json")], work, label, True)
                lifecycle.append(label)
    print("Standalone: forty-eight cases, eight held-result/reset/shrinking-row profiles passed", flush=True)
    # The analyzer must reject missing/misclassified final transfers. Otherwise
    # a missing readback could masquerade as a memory-traffic improvement.
    trace_rows = [json.loads(line) for line in
                  (work / "native-m1-b1-full.memory.jsonl").read_text().splitlines()]
    trace_negative_cases = 0
    for fault in ("begin", "end", "bytes", "direction", "phase"):
        rows = json.loads(json.dumps(trace_rows))
        if fault in ("begin", "end"):
            target = next(i for i, row in enumerate(rows) if row["event"] == "output_sync_" + fault)
            del rows[target]
        else:
            row = next(row for row in rows if row["event"] == "transfer" and row.get("phase") == "output_sync")
            if fault == "bytes": row["bytes"] -= 1
            elif fault == "direction": row["direction"] = "write"
            else: row["phase"] = "dispatch"
        for index, row in enumerate(rows): row["seq"] = index + 1
        path = work / ("trace-negative-" + fault + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        rejected = False
        try:
            analyze(path)
        except (RuntimeError, KeyError):
            rejected = True
        require(rejected, "trace analyzer accepted incomplete output synchronization")
        trace_negative_cases += 1

    long_runs = {}
    for count in (20, 100):
        label = "long-" + str(count)
        memory = run([args.trace_build / "coral-ffn-runner", *long_options, *switches("full"),
                      "--repeat", str(count), "--output", work / (label + ".json")], work, label, True)
        stats = json.loads((work / (label + ".json")).read_text())["cycles"][0]["stats"]
        long_runs[str(count)] = evidence(memory, stats)
    for field in ("hal_backing_allocations", "hal_backing_bytes_peak"):
        require(long_runs["20"][field] == long_runs["100"][field], "retention grows after warmup")
    require(long_runs["20"]["stats"]["intermediate_resident_peak_bytes"] ==
            long_runs["100"]["stats"]["intermediate_resident_peak_bytes"], "DDR high water grows")

    scheduler = []
    for layout, catalog in catalogs.items():
        for mode in ("mutable", "immutable", "weight-generation", "external-consumer", "external-view",
                     "callbacks", "callback-subdivision", "stale-metadata", "disabled"):
            label = "scheduler-" + layout + "-" + mode
            run([args.build_dir / "coral-ffn-region-test", mode, catalog, "--resident-intermediates"], work, label)
            scheduler.append(label)
    print("Scheduler: eighteen upstream GGML ownership/boundary cases passed", flush=True)
    model = ROOT / "models/stories260K-f32.gguf"
    run([runner, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu")
    _, cpu = read_run(work / "cpu", "cpu")
    models, commands = {}, {}
    for layout, catalog in catalogs.items():
        commands[layout] = ["--model", model, "--mode", "coral", "--observation", "backend",
                            "--artifacts", catalog, "--tokens", work / "cpu/tokens.txt"]
        models[layout] = {}
        expected, baseline = None, None
        for mode in MODES:
            label = f"model-{layout}-{mode}"
            memory = run([args.trace_build / "coral-llama-runner", *commands[layout],
                          *switches(mode, True), "--output", work / label], work, label, True)
            summary, actual = read_run(work / label, "coral")
            stats = summary["stats"]
            require(stats["ffn_calls"] == 20 and stats["matmuls"] == 84, "incomplete model workload")
            error = compare_logits(actual, cpu)
            contents = (work / label / "logits.f32").read_bytes()
            if expected is None: expected, baseline = contents, stats
            require(contents == expected, "model logits changed bitwise")
            execution_equal(baseline, stats)
            models[layout][mode] = evidence(memory, stats) | {
                "bit_identical_logits": True, "max_abs_logit_error_vs_cpu": error}
        models[layout]["resident"]["traffic_saved"] = traffic_reduced(models[layout]["off"], models[layout]["resident"])
        models[layout]["full"]["traffic_saved"] = traffic_reduced(models[layout]["full-off"], models[layout]["full"])
        # Combine with the already accepted static scheduler placement policy.
        for mode in ("full-off", "full"):
            label = f"selective-{layout}-{mode}"
            memory = run([args.trace_build / "coral-llama-runner", *commands[layout],
                *switches(mode, True), "--placement-policy", ROOT / "docs/placement-selective.example.json",
                "--output", work / label], work, label, True)
            summary, actual = read_run(work / label, "coral")
            compare_logits(actual, cpu)
            require(summary["stats"]["ffn_calls"] == 20 and summary["stats"]["matmuls"] == 24,
                    "placement workload changed")
            models[layout]["selective-" + mode] = evidence(memory, summary["stats"])
        require((work / f"selective-{layout}-full-off/logits.f32").read_bytes() ==
                (work / f"selective-{layout}-full/logits.f32").read_bytes(),
                "placement combination changed results")
    print("Model: twelve full-workload and four selective-placement cases passed", flush=True)

    # Exercise the same scope on a fresh JIT B=8 artifact and a subsequent
    # persistent-cache load, including real prefill/decode region execution.
    members = work / "jit-members"
    member_catalog(args.layout_catalog, members)
    config = work / "jit.json"
    run([sys.executable, ROOT / "compiler/jit_worker.py", "configure", "--cache", work / "jit-cache",
         "--output", config, "--weight-layout", "transposed", "--m-buckets", "8"], work, "jit-configure")
    common = ["--model", model, "--mode", "coral", "--observation", "backend",
              "--artifacts", members, "--tokens", work / "cpu/tokens.txt", "--jit-config", config]
    jit = {}
    for label, mode in (("jit-cold", "full-off"), ("jit-warm-resident", "full")):
        memory = run([args.trace_build / "coral-llama-runner", *common,
                      *switches(mode, True), "--output", work / label], work, label, True)
        summary, actual = read_run(work / label, "coral")
        compare_logits(actual, cpu)
        stats = summary["stats"]
        require(stats["jit_compilations"] == (1 if label == "jit-cold" else 0),
                "unexpected JIT compilation count")
        require(stats["ffn_calls"] == 20, "incomplete JIT FFN workload")
        if label != "jit-cold":
            require(stats["jit_disk_hits"] == 1, "JIT did not reuse persistent cache")
            execution_equal(jit["jit-cold"]["stats"], stats)
        jit[label] = evidence(memory, stats)
    require((work / "jit-cold/logits.f32").read_bytes() ==
            (work / "jit-warm-resident/logits.f32").read_bytes(), "JIT residency changed logits")
    jit["jit-warm-resident"]["traffic_saved"] = traffic_reduced(jit["jit-cold"], jit["jit-warm-resident"])
    print("JIT: cold B=8 compilation and warm resident execution passed", flush=True)

    invalid = [["--intermediate-residency-bytes", "-1"],
               ["--intermediate-residency-bytes", "134217729"],
               ["--intermediate-residency-bytes", "65536"]]
    for index, extra in enumerate(invalid):
        run([runner, *commands["transposed"], *extra, "--output", work / f"invalid-{index}"],
            work, f"invalid-{index}", expected=1)
    require("CORAL_MEMORY_TRACE:BOOL=OFF" in (args.build_dir / "CMakeCache.txt").read_text(),
            "timing binary contains memory tracing")
    timing = {layout: {mode: [] for mode in ("full-off", "full")} for layout in catalogs}
    for repeat in range(args.rounds):
        order = ("full-off", "full") if repeat % 2 == 0 else ("full", "full-off")
        for layout in (list(catalogs) if repeat % 2 == 0 else list(reversed(catalogs))):
            for mode in order:
                label = f"timing-{layout}-{mode}-{repeat}"
                run([runner, *commands[layout], *switches(mode, True), "--output", work / label], work, label)
                require((work / label / "logits.f32").read_bytes() ==
                        (work / f"model-{layout}-off/logits.f32").read_bytes(), "untraced output changed")
                steps = [json.loads(line) for line in (work / label / "steps.jsonl").read_text().splitlines()]
                timing[layout][mode].append({"prefill_ms": steps[0]["wall_ms"],
                    "decode_ms_per_token": statistics.mean(s["wall_ms"] for s in steps[1:])})
        if (repeat + 1) % 6 == 0: print("Timing rounds:", repeat + 1, flush=True)
    run(["/usr/bin/env", "PATH=/usr/bin:/bin", "/usr/bin/strace", "-f", "-e", "trace=execve",
         "-o", work / "aot.execve.txt", runner, *commands["transposed"], *switches("full", True),
         "--output", work / "aot"], work, "aot")
    execs = [line for line in (work / "aot.execve.txt").read_text().splitlines() if "execve(" in line]
    require(len(execs) == 1, "AOT launched another executable")
    require_clean()
    report = {"schema": "coral.m6.intermediate-residency.evidence.v1", "status": "passed",
        "llama_revision": revision, "standalone": standalone, "lifecycle": lifecycle,
        "long_runs": long_runs, "scheduler": scheduler, "model": models, "jit": jit, "timing": timing,
        "standalone_comparison": "IEEE-754 F32 byte equality after JSON roundtrip",
        "rounds": args.rounds, "trace_negative_cases": trace_negative_cases, "unsafe_import_cases": 1,
        "invalid_cli_cases": len(invalid), "aot_execve_count": len(execs),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "trace_runner_sha256": hashlib.sha256((args.trace_build / "coral-llama-runner").read_bytes()).hexdigest()}
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)

if __name__ == "__main__":
    main()
