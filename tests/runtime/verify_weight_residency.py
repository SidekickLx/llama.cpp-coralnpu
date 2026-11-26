#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate bounded FFN residency using actual transfers and fixed model replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile

from verify_ffn_weight_readback import (
    ROOT, run, write, payload, require, read_run, compare_logits, compare_tensors, require_clean)

POLICIES = {
    "keep": ("keep", 0, "pin-first", 60),
    "zero": ("skip", 0, "pin-first", 60),
    "small": ("skip", 132095, "pin-first", 60),
    "one": ("skip", 132096, "pin-first", 51),
    "lru": ("skip", 264192, "lru", 60),
    "pin": ("skip", 264192, "pin-first", 51),
    "full": ("skip", 660480, "pin-first", 15),
    "unaligned": ("skip", 264193, "pin-first", 51),
    "window": ("skip", 1073741824, "pin-first", 15),
}

def switches(name):
    readback, budget, policy, _ = POLICIES[name]
    return ["--ffn-weight-readback", readback, "--weight-residency-bytes", str(budget),
            "--weight-residency-policy", policy]

def residency_events(path, budget):
    owners = {}
    peak = 0
    events = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["event"] != "residency":
            continue
        require(row["resident_bytes"] <= row["peak_bytes"] <= budget and
                row["budget_bytes"] == budget, "resident accounting exceeded budget")
        owners[row["owner"]] = row["resident_bytes"]
        peak = max(peak, row["peak_bytes"])
        events.append({key: row[key] for key in (
            "reason", "owner", "identity", "resident_bytes", "peak_bytes", "budget_bytes")})
    require(all(value == 0 for value in owners.values()), "owner destruction leaked residency")
    return {"peak_bytes": peak, "events": len(events), "owners": len(owners),
            "all_owners_released": True}

def transfers(before, after, expected_uploads, readback):
    old, new = payload(before), payload(after)
    require(old["signatures"] == new["signatures"], "dispatch signatures changed")
    require(old["other"] == new["other"], "non-weight transfer changed")
    require(before["host_bytes"] == after["host_bytes"], "host copies changed")
    weights = new["weights"]
    total = old["weights"]["uploads"]
    require(weights["uploads"] == expected_uploads and
            weights["upload_bytes"] == expected_uploads * 44032, "wrong weight uploads")
    require(weights.get("avoided_uploads", 0) == total - expected_uploads,
            "actual cache reuse disagrees with expected uploads")
    expected_reads = total if readback == "keep" else 0
    require(weights["readbacks"] == expected_reads and
            weights["download_bytes"] == expected_reads * 44032, "wrong weight readback")
    for direction, count in (("write", expected_uploads), ("read", expected_reads)):
        require(before["simulator_bytes"]["payload_" + direction] -
                after["simulator_bytes"]["payload_" + direction] == (total - count) * 44032,
                "payload totals do not reconcile")
    for kind, count in before["simulator_bytes"].items():
        if not kind.startswith("payload_"):
            require(after["simulator_bytes"][kind] == count, "firmware/control traffic changed")
    return weights

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native-catalog", "layout-catalog", "bucket-evidence", "real-fixtures"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--trace-build", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    require(args.rounds >= 5, "at least five timing rounds")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve(strict=True))
    revision = require_clean()
    work = Path(tempfile.mkdtemp(prefix="m6-residency-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    catalogs = {"native": args.native_catalog, "transposed": args.layout_catalog}
    bucket = json.loads((args.bucket_evidence / "report.json").read_text())
    standalone = []
    for layout, catalog in catalogs.items():
        for phase, m, step in (("decode", 1, 1), ("prefill", 5, 0)):
            fixture = args.real_fixtures / f"capture/step-{step}-ffn-0"
            expected = json.loads((fixture / "ggml-output.json").read_text())["outputs"][0]
            reference = json.loads((fixture / "reference-output.json").read_text())["outputs"][0]
            for capacity in (m, 8):
                name = f"{layout}-m{m}-b{capacity}"
                artifact = catalog / ("real-" + phase)
                if capacity != m:
                    record = next(c for c in bucket["cases"] if c["case"] == f"{layout}-m{m}-d64-f172")
                    artifact = args.bucket_evidence / "cache/entries" / record["key"]
                options = ["--artifact", artifact, "--inputs", fixture / "inputs.json",
                           "--weight-layout", layout, "--capacity-m", str(capacity)]
                baseline = None
                outputs = None
                for policy in ("keep", "zero", "small", "one"):
                    label = name + "-" + policy
                    memory = run([args.trace_build / "coral-ffn-runner", *options, *switches(policy),
                                  "--repeat", "5", "--output", work / (label + ".json")], work, label, True)
                    result = json.loads((work / (label + ".json")).read_text())
                    actual = result["cases"][0]["outputs"][0]
                    errors = [compare_tensors(actual, oracle) for oracle in (expected, reference)]
                    require(all(e["status"] == "passed" for e in errors), "FFN numerical error")
                    if baseline is None:
                        baseline, outputs = memory, actual
                    require(actual == outputs, "standalone output changed")
                    weights = transfers(baseline, memory, 3 if policy == "one" else 15, POLICIES[policy][0])
                    resident = residency_events(work / (label + ".memory.jsonl"), POLICIES[policy][1])
                    standalone.append({"case": label, "weights": weights, "residency": resident,
                                       "numerical": errors})
                label = name + "-lifecycle"
                memory = run([args.trace_build / "coral-weight-readback-test", *options,
                              *switches("one"), "--output", work / (label + ".json")], work, label, True)
                weights = payload(memory)["weights"]
                require(weights["uploads"] == 36 and weights["readbacks"] == 24 and
                        weights["avoided_uploads"] == 12, "generation/reset transfer proof failed")
                residency_events(work / (label + ".memory.jsonl"), 132096)
    print("Standalone: 32 cases plus eight replacement/reset controls passed", flush=True)

    scheduler = []
    for layout, catalog in catalogs.items():
        for mode in ("mutable", "immutable", "weight-generation", "external-consumer", "external-view",
                     "callbacks", "callback-subdivision", "stale-metadata", "disabled"):
            label = "scheduler-" + layout + "-" + mode
            run([args.build_dir / "coral-ffn-region-test", mode, catalog, "--resident-weights"], work, label)
            scheduler.append(label)
    print("Scheduler: eighteen residency cases passed", flush=True)
    model = ROOT / "models/stories260K-f32.gguf"
    runner = args.build_dir / "coral-llama-runner"
    run([runner, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu")
    _, cpu = read_run(work / "cpu", "cpu")
    model_results = {}
    commands = {}
    for layout, catalog in catalogs.items():
        command = ["--model", model, "--mode", "coral", "--artifacts", catalog,
                   "--observation", "backend", "--tokens", work / "cpu/tokens.txt"]
        commands[layout] = command
        model_results[layout] = {}
        baseline = None
        reference_stats = None
        for policy, (readback, budget, strategy, uploads) in POLICIES.items():
            label = "model-" + layout + "-" + policy
            memory = run([args.trace_build / "coral-llama-runner", *command, *switches(policy),
                          "--output", work / label], work, label, True)
            summary, actual = read_run(work / label, "coral")
            stats = summary["stats"]
            error = compare_logits(actual, cpu)
            require(stats["ffn_calls"] == 20 and stats["matmuls"] == 84, "incomplete model")
            if baseline is None:
                baseline, reference_stats = memory, stats
            for field in ("coral_dispatches", "kernel_instructions", "failed_dispatches",
                          "observer_errors", "host_executable_load_attempts"):
                require(stats[field] == reference_stats[field], "execution changed")
            require((work / label / "logits.f32").read_bytes() ==
                    (work / ("model-" + layout + "-keep") / "logits.f32").read_bytes(),
                    "model logits not byte-identical")
            weights = transfers(baseline, memory, uploads, readback)
            events = residency_events(work / (label + ".memory.jsonl"), budget)
            require(stats["weight_resident_peak_bytes"] == events["peak_bytes"] and
                    stats["ffn_weight_uploads_avoided"] == 60 - uploads and
                    stats["ffn_weight_upload_bytes_saved"] == (60 - uploads) * 44032,
                    "runtime counters differ from physical transfers")
            model_results[layout][policy] = {"weights": weights, "residency": events, "stats": stats,
                "max_abs_logit_error_vs_cpu": error, "bit_identical_logits": True,
                "simulator_bytes": memory["simulator_bytes"]}
    print("Model: eighteen layout/budget/policy cases passed", flush=True)

    invalid = [["--weight-residency-bytes", "-1"],
               ["--weight-residency-bytes", "1073741825"],
               ["--weight-residency-bytes", "1"],
               ["--weight-residency-policy", "unknown"]]
    for index, extra in enumerate(invalid):
        run([runner, *commands["transposed"], *extra, "--output", work / ("invalid-" + str(index))],
            work, "invalid-" + str(index), expected=1)
    require("CORAL_MEMORY_TRACE:BOOL=OFF" in (args.build_dir / "CMakeCache.txt").read_text(),
            "timing binary has memory diagnostics")
    timed = ("keep", "zero", "pin", "full")
    timing = {layout: {policy: [] for policy in timed} for layout in catalogs}
    for repeat in range(args.rounds):
        offset = repeat % len(timed)
        order = timed[offset:] + timed[:offset]
        layouts = list(catalogs) if repeat % 2 == 0 else list(reversed(catalogs))
        for layout in layouts:
            for policy in order:
                label = f"timing-{layout}-{policy}-{repeat}"
                run([runner, *commands[layout], *switches(policy), "--output", work / label], work, label)
                require((work / label / "logits.f32").read_bytes() ==
                        (work / ("model-" + layout + "-keep") / "logits.f32").read_bytes(),
                        "non-instrumented output changed")
                steps = [json.loads(line) for line in (work / label / "steps.jsonl").read_text().splitlines()]
                timing[layout][policy].append({"prefill_ms": steps[0]["wall_ms"],
                    "decode_ms_per_token": statistics.mean(step["wall_ms"] for step in steps[1:])})
    for layout in timing:
        for policy, samples in list(timing[layout].items()):
            timing[layout][policy] = {"samples": samples,
                "median_prefill_ms": statistics.median(s["prefill_ms"] for s in samples),
                "median_decode_ms_per_token": statistics.median(s["decode_ms_per_token"] for s in samples)}
    label = "aot-exec-proof"
    run(["strace", "-f", "-e", "execve", "-o", work / (label + ".strace"),
         runner, *commands["transposed"], *switches("full"), "--output", work / label], work, label)
    execs = [line for line in (work / (label + ".strace")).read_text().splitlines() if "execve(" in line]
    require(len(execs) == 1, "AOT spawned a subprocess")
    require_clean()
    report = {"schema": "coral.m6.residency.evidence.v1", "status": "passed",
        "llama_revision": revision, "standalone": standalone, "lifecycle_profiles": 8,
        "scheduler": scheduler, "model": model_results, "timing": timing, "rounds": args.rounds,
        "invalid_cli_cases": len(invalid), "aot_execve_count": len(execs),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "trace_runner_sha256": hashlib.sha256((args.trace_build / "coral-llama-runner").read_bytes()).hexdigest()}
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)

if __name__ == "__main__":
    main()
