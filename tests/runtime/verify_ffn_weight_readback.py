#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Accept zero-residency FFN weight readback elimination against measured baselines."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from analyze_memory_trace import analyze, require
from ffn_compare import compare as compare_tensors
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/ggml"))
from verify_runner import read_run
from verify_ffn_members import compare as compare_logits
from verify_unpatched import require_clean


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(command, work, name, trace=False, expected=0):
    environment = dict(os.environ)
    environment.pop("CORAL_MEMORY_TRACE", None)
    if trace:
        environment["CORAL_MEMORY_TRACE"] = str(work / (name + ".memory.jsonl"))
    with (work / (name + ".stdout.txt")).open("x") as out, (work / (name + ".stderr.txt")).open("x") as err:
        result = subprocess.run(list(map(str, command)), cwd=ROOT, env=environment,
                                stdout=out, stderr=err, timeout=120, check=False)
    require(result.returncode == expected, name + ": unexpected execution status")
    if trace:
        data = analyze(work / (name + ".memory.jsonl"))
        write(work / (name + ".memory.json"), data)
        return data
    return None


def payload(memory):
    weights = Counter()
    other = Counter()
    signatures = []
    for call in memory["call_details"]:
        for dispatch in call["dispatches"]:
            for binding in dispatch["bindings"]:
                weight = call["kind"] == "ffn" and binding["role"].startswith("weight_")
                group = weights if weight else other
                group["upload_bytes"] += binding["upload"]
                group["download_bytes"] += binding["download"]
                group["uploads"] += bool(binding["upload"])
                group["readbacks"] += bool(binding["download"])
                if weight and binding["upload"] == 0 and not binding["alias"]:
                    group["avoided_uploads"] += 1
                signatures.append([call["kind"], call["rows"], call["cols"], dispatch["name"],
                                   binding["index"], binding["role"], binding["bytes"]])
    return {"weights": dict(weights), "other": dict(other), "signatures": signatures}


def check_pair(before, after, calls, matrix_bytes):
    old, new = payload(before), payload(after)
    require(old["signatures"] == new["signatures"], "dispatch or binding plan changed")
    require(old["other"] == new["other"], "non-weight synchronization changed")
    for policy in (old, new):
        require(policy["weights"]["uploads"] == 3 * calls and
                policy["weights"]["upload_bytes"] == 3 * calls * matrix_bytes and
                policy["weights"].get("avoided_uploads", 0) == 0,
                "zero-residency policy unexpectedly reused/skipped a weight upload")
    require(old["weights"]["readbacks"] == 3 * calls and
            new["weights"]["readbacks"] == new["weights"]["download_bytes"] == 0,
            "weight readback was not eliminated")
    require(before["host_bytes"] == after["host_bytes"], "host boundary work changed")
    require(before["simulator_bytes"]["payload_write"] == after["simulator_bytes"]["payload_write"],
            "payload upload changed")
    require(before["simulator_bytes"]["payload_read"] - after["simulator_bytes"]["payload_read"] ==
            3 * calls * matrix_bytes, "readback savings do not reconcile")
    return {"keep": old["weights"], "skip": new["weights"],
            "non_weight_transfers_unchanged": True, "weight_residency_budget_bytes": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native-catalog", "layout-catalog", "bucket-evidence", "real-fixtures"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trace-build", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    require(args.rounds >= 5, "at least five timing rounds")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve(strict=True))
    revision = require_clean()
    work = Path(tempfile.mkdtemp(prefix="m6-readback-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    bucket = json.loads((args.bucket_evidence / "report.json").read_text())
    standalone = []
    for layout, catalog in (("native", args.native_catalog), ("transposed", args.layout_catalog)):
        for phase, m, step in (("decode", 1, 1), ("prefill", 5, 0)):
            fixture = args.real_fixtures / f"capture/step-{step}-ffn-0"
            source = fixture / "inputs.json"
            expected = json.loads((fixture / "ggml-output.json").read_text())["outputs"][0]
            reference = json.loads((fixture / "reference-output.json").read_text())["outputs"][0]
            for capacity in (m, 8):
                name = f"{layout}-m{m}-b{capacity}"
                artifact = catalog / ("real-" + phase)
                if capacity != m:
                    record = next(c for c in bucket["cases"] if c["case"] == f"{layout}-m{m}-d64-f172")
                    artifact = args.bucket_evidence / "cache/entries" / record["key"]
                options = ["--artifact", artifact, "--inputs", source,
                           "--weight-layout", layout, "--capacity-m", str(capacity)]
                memories, outputs, numerical = {}, {}, {}
                for policy in ("keep", "skip"):
                    label = name + "-" + policy
                    memories[policy] = run([args.trace_build / "coral-ffn-runner", *options,
                        "--ffn-weight-readback", policy, "--repeat", "5", "--output", work / (label + ".json")],
                        work, label, True)
                    data = json.loads((work / (label + ".json")).read_text())
                    outputs[policy] = data["cases"][0]["outputs"][0]
                    numerical[policy] = {}
                    for oracle_name, oracle in (("ggml_cpu", expected), ("stablehlo", reference)):
                        comparison = compare_tensors(outputs[policy], oracle)
                        require(comparison["status"] == "passed", label + ": numerical error")
                        numerical[policy][oracle_name] = comparison
                    stats = data["cycles"][0]["stats"]
                    require(stats["ffn_weight_readbacks_skipped"] == (15 if policy == "skip" else 0) and
                            stats["ffn_weight_readback_bytes_saved"] == (15 * 44032 if policy == "skip" else 0),
                            "runtime counter differs from trace")
                require(outputs["keep"] == outputs["skip"], "standalone output changed")
                result = check_pair(memories["keep"], memories["skip"], 5, 44032)
                lifecycle = run([args.trace_build / "coral-weight-readback-test", *options,
                    "--output", work / (name + "-lifecycle.json")], work, name + "-lifecycle", True)
                lifecycle_weights = payload(lifecycle)["weights"]
                require(lifecycle_weights["uploads"] == 48 and
                        lifecycle_weights["upload_bytes"] == 48 * 44032 and
                        lifecycle_weights["readbacks"] == 24 and
                        lifecycle_weights.get("avoided_uploads", 0) == 0,
                        "replacement/reset skipped a required upload or retained readback")
                standalone.append({"case": name, "numerical": numerical,
                                   "lifecycle_weight_transfers": lifecycle_weights, **result})
    print("Standalone: eight profiles and lifecycle controls passed", flush=True)

    # Existing scheduler cases, including callbacks, views and generation changes.
    scheduler = []
    for layout, catalog in (("native", args.native_catalog), ("transposed", args.layout_catalog)):
        for mode in ("mutable", "immutable", "weight-generation", "external-consumer", "external-view",
                     "callbacks", "callback-subdivision", "stale-metadata", "disabled"):
            label = "scheduler-" + layout + "-" + mode
            run([args.build_dir / "coral-ffn-region-test", mode, catalog, "--skip-weight-readback"],
                work, label)
            scheduler.append(label)
    print("Scheduler: eighteen modes/layout pairs passed", flush=True)

    model = ROOT / "models/stories260K-f32.gguf"
    llama = args.build_dir / "coral-llama-runner"
    run([llama, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu")
    _, cpu = read_run(work / "cpu", "cpu")
    model_results = {}
    commands = {}
    for layout, catalog in (("native", args.native_catalog), ("transposed", args.layout_catalog)):
        command = ["--model", model, "--mode", "coral", "--artifacts", catalog,
                   "--observation", "backend", "--tokens", work / "cpu/tokens.txt"]
        commands[layout] = command
        memories, model_stats, errors = {}, {}, {}
        for policy in ("keep", "skip"):
            label = "model-" + layout + "-" + policy
            memories[policy] = run([args.trace_build / "coral-llama-runner", *command,
                "--ffn-weight-readback", policy, "--output", work / label], work, label, True)
            summary, actual = read_run(work / label, "coral")
            errors[policy] = compare_logits(actual, cpu)
            model_stats[policy] = summary["stats"]
            require(summary["stats"]["ffn_calls"] == 20 and summary["stats"]["matmuls"] == 84,
                    "incomplete model workload")
        require((work / ("model-" + layout + "-keep") / "logits.f32").read_bytes() ==
                (work / ("model-" + layout + "-skip") / "logits.f32").read_bytes(),
                "model logits differ at byte level")
        model_results[layout] = check_pair(memories["keep"], memories["skip"], 20, 44032)
        for field in ("coral_dispatches", "kernel_instructions", "failed_dispatches",
                      "host_executable_load_attempts", "observer_errors"):
            require(model_stats["keep"][field] == model_stats["skip"][field],
                    "numerical execution statistics changed")
        require(model_stats["skip"]["ffn_weight_readbacks_skipped"] == 60 and
                model_stats["skip"]["ffn_weight_readback_bytes_saved"] == 2641920,
                "model counter differs from transfer evidence")
        model_results[layout]["max_abs_logit_error_vs_cpu"] = errors
        model_results[layout]["bit_identical_logits"] = True
        model_results[layout]["execution_stats"] = model_stats
        model_results[layout]["simulator_keep"] = memories["keep"]["simulator_bytes"]
        model_results[layout]["simulator_skip"] = memories["skip"]["simulator_bytes"]

    # Timings use the normal, non-instrumented build. Alternate order each round.
    require("CORAL_MEMORY_TRACE:BOOL=OFF" in (args.build_dir / "CMakeCache.txt").read_text(),
            "timing binary must have diagnostics compiled out")
    timing = {layout: {p: [] for p in ("keep", "skip")} for layout in commands}
    for repeat in range(args.rounds):
        for layout, command in commands.items():
            for policy in (("keep", "skip") if repeat % 2 == 0 else ("skip", "keep")):
                label = f"timing-{layout}-{policy}-{repeat}"
                run([llama, *command, "--ffn-weight-readback", policy, "--output", work / label], work, label)
                require((work / label / "logits.f32").read_bytes() ==
                        (work / ("model-" + layout + "-keep") / "logits.f32").read_bytes(),
                        "untraced output changed")
                steps = [json.loads(line) for line in (work / label / "steps.jsonl").read_text().splitlines()]
                timing[layout][policy].append({
                    "prefill_ms": steps[0]["wall_ms"],
                    "decode_ms_per_token": statistics.mean(row["wall_ms"] for row in steps[1:])})
    for layout in timing:
        for policy, samples in list(timing[layout].items()):
            timing[layout][policy] = {"samples": samples,
                "median_prefill_ms": statistics.median(s["prefill_ms"] for s in samples),
                "median_decode_ms_per_token": statistics.median(s["decode_ms_per_token"] for s in samples)}
    # Actual execve evidence: AOT model inference launches no compiler subprocess.
    label = "aot-exec-proof"
    run(["strace", "-f", "-e", "execve", "-o", work / (label + ".strace"),
         llama, *commands["transposed"], "--ffn-weight-readback", "skip", "--output", work / label],
        work, label)
    execs = [line for line in (work / (label + ".strace")).read_text().splitlines() if "execve(" in line]
    require(len(execs) == 1 and "coral-llama-runner" in execs[0], "unexpected AOT child execution")
    require_clean()
    report = {"status": "passed", "scope": "immutable FFN weight readback only; residency budget zero",
              "llama_revision": revision, "standalone": standalone, "scheduler": scheduler,
              "model": model_results, "timing": timing, "rounds": args.rounds,
              "timing_scope": "local MPACT; tracing compiled out; same fixed token replay; alternating order",
              "aot_execve_count": len(execs),
              "runner_sha256": hashlib.sha256(llama.read_bytes()).hexdigest(),
              "trace_runner_sha256": hashlib.sha256((args.trace_build / "coral-llama-runner").read_bytes()).hexdigest()}
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
