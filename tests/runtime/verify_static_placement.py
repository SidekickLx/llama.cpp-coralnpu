#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Accept static placement through unmodified GGML scheduling and real execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import sys
import tempfile
from verify_ffn_weight_readback import ROOT, run, write, require, compare_logits, require_clean

BASE = {"schema": "coral.placement-policy.v1", "min_matmul_macs": 0,
        "max_amortized_boundary_bytes": 0, "max_ffn_padding_overhead_percent": 1000000,
        "expected_weight_reuse": 4}
POLICIES = {"permissive": {}, "selective": {"min_matmul_macs": 8192},
            "cpu": {"max_amortized_boundary_bytes": 1},
            "reuse-one": {"max_amortized_boundary_bytes": 50000, "expected_weight_reuse": 1},
            "reuse-four": {"max_amortized_boundary_bytes": 50000},
            "padding": {"max_ffn_padding_overhead_percent": 100}}
OPTIMIZED = ["--ffn-weight-readback", "skip", "--weight-residency-bytes", "660480",
             "--host-buffer-pool-bytes", "8192", "--hal-buffer-cache", "on"]

def load(directory):
    summary = json.loads((directory / "summary.json").read_text())
    steps = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    data = (directory / "logits.f32").read_bytes()
    require(summary["status"] == "completed" and len(steps) == 4, "incomplete model")
    require(len(data) == 4 * summary["vocab_size"] * len(steps), "invalid logits size")
    values = struct.unpack("<" + str(len(data) // 4) + "f", data)
    require(all(math.isfinite(v) for v in values), "non-finite output")
    stats = summary["stats"]
    for field in ("failures", "host_executable_load_attempts", "failed_dispatches", "observer_errors"):
        require(stats[field] == 0, "unexpected execution error: " + field)
    require(stats["instruction_samples"] == stats["coral_dispatches"], "missing execution evidence")
    placement = json.loads((directory / "placement.json").read_text())
    if placement["enabled"]:
        require(sum(p["queries"] for p in placement["profiles"]) == placement["queries"],
                "incomplete placement decisions")
        require(placement["cache_hits"] <= placement["queries"], "invalid cache accounting")
        require("/home/" not in json.dumps(placement), "placement leaks local paths")
    return summary, values, steps, placement

def member_catalog(source, destination):
    destination.mkdir()
    for name in ("profiles.tsv", "pointwise.tsv"):
        shutil.copyfile(source / name, destination / name)
        for line in (source / name).read_text().splitlines()[1:]:
            if line and not line.startswith("#"):
                filename = line.split()[-1]
                require(Path(filename).name == filename, "unsafe artifact filename")
                shutil.copyfile(source / filename, destination / filename)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native-catalog", "layout-catalog", "bucket-evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--trace-build", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    require(args.rounds >= 5, "at least five timing rounds required")
    for key, value in vars(args).items():
        if isinstance(value, Path): setattr(args, key, value.resolve(strict=True))
    revision = require_clean()
    work = Path(tempfile.mkdtemp(prefix="m6-placement-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    policies = {}
    for name, changes in POLICIES.items():
        policies[name] = work / (name + ".json")
        write(policies[name], BASE | changes)
    runner = args.build_dir / "coral-llama-runner"
    model = ROOT / "models/stories260K-f32.gguf"
    run([runner, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu")
    _, cpu, _, _ = load(work / "cpu")
    common = ["--model", model, "--mode", "coral", "--observation", "backend",
              "--tokens", work / "cpu/tokens.txt"]
    catalogs = {"native": args.native_catalog, "transposed": args.layout_catalog}
    models = {}
    for layout, catalog in catalogs.items():
        for configuration, extra in (("plain", []), ("optimized", OPTIMIZED)):
            reference = None
            for policy in ("off", "permissive", "selective", "cpu", "reuse-one", "reuse-four"):
                label = f"model-{layout}-{configuration}-{policy}"
                switches = [] if policy == "off" else ["--placement-policy", policies[policy]]
                trace = policy != "cpu"
                binary = args.trace_build / runner.name if trace else runner
                memory = run([binary, *common, "--artifacts", catalog, *extra, *switches,
                              "--output", work / label], work, label, trace)
                summary, actual, steps, placement = load(work / label)
                error = compare_logits(actual, cpu)
                stats = summary["stats"]
                data = (work / label / "logits.f32").read_bytes()
                if policy == "off": reference = data
                if policy == "permissive":
                    require(data == reference, "permissive policy changed logits")
                    require(placement["cache_hits"] == placement["queries"], "AOT missed eager profile cache")
                if policy in ("off", "permissive", "selective", "reuse-four"):
                    require(stats["ffn_calls"] == 20, "unexpected complete FFN count")
                if policy == "selective":
                    require(stats["matmuls"] == 24 and stats["placement_cpu_queries"] > 0,
                            "selective policy did not route small matmuls to CPU")
                if policy == "reuse-one":
                    require(stats["ffn_calls"] == 0 and stats["placement_region_rejections"] > 0,
                            "reuse assumption did not change region admission")
                if policy == "cpu":
                    require(stats["coral_dispatches"] == stats["calls_completed"] == 0,
                            "CPU policy unexpectedly offloaded work")
                    require(actual == cpu, "CPU-only policy differs from CPU reference")
                models[label] = {"stats": stats, "max_abs_logit_error_vs_cpu": error,
                    "preparation_ms": summary["preparation_ms"],
                    "placement": placement, "simulator_bytes": memory["simulator_bytes"] if memory else {},
                    "hal_backing_allocations": memory["hal_backing_allocations"] if memory else None}
    print("Model: 24 exact-profile layout/policy/memory cases passed", flush=True)

    bucket_report = json.loads((args.bucket_evidence / "report.json").read_text())
    bucket_catalogs = {}
    for layout, source in catalogs.items():
        catalog = work / (layout + "-bucket-catalog")
        member_catalog(source, catalog)
        entry = next(c for c in bucket_report["cases"] if c["case"] == layout + "-m1-d64-f172")
        require(entry["capacity_m"] == 8, "expected B=8 evidence")
        shutil.copytree(args.bucket_evidence / "cache/entries" / entry["key"], catalog / "bucket")
        (catalog / "ffn.tsv").write_text("coral-m5-ffn-v2\n" +
            "".join(f"{m}\t64\t172\tbucket\t{layout}\t8\n" for m in (1, 5)))
        bucket_catalogs[layout] = catalog
        baseline = None
        for policy in ("off", "permissive", "padding"):
            label = f"bucket-{layout}-{policy}"
            switches = [] if policy == "off" else ["--placement-policy", policies[policy]]
            memory = run([args.trace_build / runner.name, *common, "--artifacts", catalog,
                          *OPTIMIZED, *switches, "--output", work / label], work, label, True)
            summary, actual, _, placement = load(work / label)
            error = compare_logits(actual, cpu)
            data = (work / label / "logits.f32").read_bytes()
            if policy == "off": baseline = data
            if policy == "permissive": require(data == baseline, "B=8 permissive logits differ")
            require(summary["stats"]["ffn_calls"] == (4 if policy == "padding" else 20),
                    "padding rule did not select the expected region count")
            models[label] = {"stats": summary["stats"], "max_abs_logit_error_vs_cpu": error,
                "placement": placement, "simulator_bytes": memory["simulator_bytes"]}
    print("Bucket: six complete-model controls passed", flush=True)

    scheduler = []
    for layout, catalog in catalogs.items():
        policy = work / (layout + "-adapter-policy.json")
        write(policy, BASE | POLICIES["selective"])
        label = "adapter-" + layout
        run([args.build_dir / "coral-placement-adapter-test", catalog, policy], work, label)
        scheduler.append(label)
        for mode in ("mutable", "immutable", "weight-generation", "external-consumer", "external-view",
                     "callbacks", "callback-subdivision", "stale-metadata", "disabled"):
            label = "scheduler-" + layout + "-" + mode
            run([args.build_dir / "coral-ffn-region-test", mode, catalog, "--buffer-pools",
                 policies["permissive"]], work, label)
            scheduler.append(label)
        label = "scheduler-" + layout + "-bucket"
        run([args.build_dir / "coral-ffn-region-test", "mutable", bucket_catalogs[layout],
             "--buffer-pools", policies["padding"]], work, label)
        scheduler.append(label)
    print("Scheduler: mixed ownership, reuse and twenty FFN scenarios passed", flush=True)

    invalid = [BASE | {"expected_weight_reuse": 0}, BASE | {"min_matmul_macs": -1},
               BASE | {"max_amortized_boundary_bytes": 1.5}, BASE | {"unknown": 1},
               BASE | {"schema": "unknown"}, BASE | {"max_ffn_padding_overhead_percent": 1000001},
               BASE | {"min_matmul_macs": 2**64}]
    for i, value in enumerate(invalid):
        path = work / f"invalid-{i}.json"
        write(path, value)
    duplicate = work / f"invalid-{len(invalid)}.json"
    duplicate.write_text(json.dumps(BASE)[:-1] + ', "expected_weight_reuse": 1}')
    for i in range(len(invalid) + 1):
        label = f"invalid-{i}"
        run([runner, *common, "--artifacts", args.layout_catalog,
             "--placement-policy", work / (label + ".json"), "--output", work / label],
            work, label, expected=1)
        require(not (work / label / "summary.json").exists(), "invalid policy published success")

    # A new isolated JIT cache proves cold compilation and subsequent reuse.
    members = work / "jit-members"
    member_catalog(args.layout_catalog, members)
    config = work / "jit.json"
    run([sys.executable, ROOT / "compiler/jit_worker.py", "configure", "--cache", work / "jit-cache",
         "--output", config, "--weight-layout", "transposed", "--m-buckets", "8"], work, "jit-configure")
    jit = {}
    for label, policy in (("jit-rejected", "cpu"), ("jit-cold", "permissive"),
                          ("jit-warm", "permissive"), ("jit-padding", "padding")):
        run([runner, *common, "--artifacts", members, "--jit-config", config,
             "--placement-policy", policies[policy], "--output", work / label], work, label)
        summary, actual, _, placement = load(work / label)
        compare_logits(actual, cpu)
        stats = summary["stats"]
        require(stats["jit_compilations"] == (1 if label == "jit-cold" else 0), "JIT compile count")
        if label == "jit-rejected":
            require(stats["jit_worker_launches"] == stats["jit_requests"] == 0, "rejected work compiled")
        if label == "jit-warm":
            require(stats["jit_disk_hits"] == 1, "JIT persistent reuse missing")
            require((work / label / "logits.f32").read_bytes() ==
                    (work / "jit-cold/logits.f32").read_bytes(), "JIT reload changed logits")
        if label == "jit-padding":
            require(stats["ffn_calls"] == 4, "JIT padding selection differs from AOT")
        jit[label] = {"stats": stats, "placement": placement}
    changed = work / "changed-jit.json"
    shutil.copyfile(config, changed)
    run([args.build_dir / "coral-ffn-region-test", "jit-profile-change", members, changed,
         policies["permissive"]], work, "jit-profile-change")
    print("JIT: reject/cold/warm/bucket/profile-change controls passed", flush=True)

    run(["strace", "-f", "-e", "execve", "-o", work / "aot.strace", runner, *common,
         "--artifacts", args.layout_catalog, "--placement-policy", policies["selective"],
         "--output", work / "aot"], work, "aot")
    execs = [line for line in (work / "aot.strace").read_text().splitlines() if "execve(" in line]
    require(len(execs) == 1, "AOT launched a compiler/subprocess")
    require("CORAL_MEMORY_TRACE:BOOL=OFF" in (args.build_dir / "CMakeCache.txt").read_text(),
            "timing binary includes memory diagnostics")
    timing = {layout: {policy: [] for policy in ("off", "permissive", "selective")}
              for layout in catalogs}
    order = ("off", "permissive", "selective")
    for repeat in range(args.rounds):
        for layout in (list(catalogs) if repeat % 2 == 0 else list(reversed(catalogs))):
            for policy in order[repeat % 3:] + order[:repeat % 3]:
                label = f"timing-{layout}-{policy}-{repeat}"
                switches = [] if policy == "off" else ["--placement-policy", policies[policy]]
                run([runner, *common, "--artifacts", catalogs[layout], *OPTIMIZED, *switches,
                     "--output", work / label], work, label)
                summary, actual, steps, _ = load(work / label)
                require((work / label / "logits.f32").read_bytes() ==
                        (work / f"model-{layout}-optimized-{policy}/logits.f32").read_bytes(),
                        "timing run changed logits")
                timing[layout][policy].append({"preparation_ms": summary["preparation_ms"],
                    "planning_ms": summary["stats"]["placement_planning_ms"],
                    "initialization_ms": summary["stats"]["placement_initialization_ms"],
                    "prefill_ms": steps[0]["wall_ms"],
                    "decode_ms_per_token": statistics.mean(s["wall_ms"] for s in steps[1:])})
    for layout in timing:
        for policy, samples in list(timing[layout].items()):
            timing[layout][policy] = {"samples": samples,
                "median": {k: statistics.median(s[k] for s in samples) for k in samples[0]}}
    require_clean()
    report = {"schema": "coral.m6.static-placement.evidence.v1", "status": "passed",
        "llama_revision": revision, "models": models, "scheduler": scheduler, "jit": jit,
        "invalid_policies": len(invalid) + 1, "aot_execve_count": len(execs),
        "timing": timing, "rounds": args.rounds,
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "trace_runner_sha256": hashlib.sha256((args.trace_build / runner.name).read_bytes()).hexdigest()}
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)

if __name__ == "__main__":
    main()
