#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M6 step 1: measured memory cases using existing AOT artifacts, with no optimizations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from analyze_memory_trace import analyze, require
from ffn_compare import compare as compare_tensor
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/ggml"))
from verify_unpatched import require_clean
from verify_runner import read_run
from verify_ffn_members import compare as compare_logits


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(command, work, name, trace=True):
    environment = dict(os.environ)
    environment.pop("CORAL_MEMORY_TRACE", None)
    if trace:
        environment["CORAL_MEMORY_TRACE"] = str(work / (name + ".memory.jsonl"))
    with (work / (name + ".stdout.txt")).open("x") as out, (work / (name + ".stderr.txt")).open("x") as err:
        result = subprocess.run(list(map(str, command)), cwd=ROOT, env=environment,
                                stdout=out, stderr=err, timeout=180, check=False)
    require(result.returncode == 0, name + ": execution failed; see retained logs")
    if not trace:
        return None
    result = analyze(work / (name + ".memory.jsonl"))
    write(work / (name + ".memory.json"), result)
    return result


def compact(value):
    return {k: v for k, v in value.items() if k != "call_details"}


def reconcile(memory, stats):
    require(memory["calls"] == stats["calls_completed"], "VM count differs")
    require(memory["dispatches"] == stats["coral_dispatches"], "dispatch count differs")
    require(memory["host_bytes"]["host_to_hal"] ==
            stats.get("logical_upload_bytes", stats.get("upload_bytes")), "host/HAL upload differs")
    require(memory["host_bytes"]["hal_to_host"] ==
            stats.get("logical_download_bytes", stats.get("download_bytes")), "host/HAL readback differs")
    require(stats["failed_dispatches"] == stats["observer_errors"] ==
            stats["host_executable_load_attempts"] == 0, "failed strict execution gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native-catalog", "layout-catalog", "bucket-evidence", "real-fixtures"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/m6-memory")
    parser.add_argument("--baseline-build-dir", type=Path, default=ROOT / "build/m1")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    require(args.repeats >= 3, "at least three calls per case")
    for key in ("native_catalog", "layout_catalog", "bucket_evidence", "real_fixtures",
                "build_dir", "baseline_build_dir"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    revision = require_clean()
    # The compiler checkout carries its upstream IREE integration changes.
    # Preserve that established baseline; llama.cpp itself must stay clean.
    dependency_diffs = {}
    for name in ("coralnpu-compiler", "coralnpu-compiler/third_party/iree"):
        diff = subprocess.check_output(["git", "-C", ROOT / "repos" / name,
                                        "diff", "--binary", "--ignore-submodules"])
        dependency_diffs[name] = hashlib.sha256(diff).hexdigest()
    work = Path(tempfile.mkdtemp(prefix="m6-memory-results-", dir=ROOT / "build"))
    print("Evidence:", work, flush=True)
    write(work / "arguments.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    cases = {}
    bucket_report = json.loads((args.bucket_evidence / "report.json").read_text())
    runner = args.build_dir / "coral-ffn-runner"
    for m, phase, step in ((1, "decode", 1), (5, "prefill", 0)):
        fixture = args.real_fixtures / f"capture/step-{step}-ffn-0"
        expected = json.loads((fixture / "ggml-output.json").read_text())["outputs"][0]
        reference = json.loads((fixture / "reference-output.json").read_text())["outputs"][0]
        for policy in ("native-prepared", "native-fresh", "p1-prepared", "p1-b8"):
            name = f"{phase}-{policy}"
            layout = "transposed" if policy.startswith("p1") else "native"
            catalog = args.layout_catalog if layout == "transposed" else args.native_catalog
            artifact = catalog / ("real-" + phase)
            capacity = []
            if policy == "p1-b8":
                record = next(c for c in bucket_report["cases"] if c["case"] == f"transposed-m{m}-d64-f172")
                artifact = args.bucket_evidence / "cache/entries" / record["key"]
                capacity = ["--capacity-m", "8"]
            inputs = ["--inputs", fixture / "inputs.json"]
            repeat = args.repeats
            if policy == "native-fresh":
                inputs *= args.repeats
                repeat = 1
            command = [runner, "--artifact", artifact, *inputs, "--weight-layout", layout,
                       *capacity, "--repeat", str(repeat)]
            memory = run([*command, "--output", work / (name + ".json")], work, name)
            data = json.loads((work / (name + ".json")).read_text())
            errors = []
            for case in data["cases"]:
                for target in (expected, reference):
                    error = compare_tensor(case["outputs"][0], target)
                    require(error["status"] == "passed", name + ": numerical mismatch")
                    errors.append(error["max_abs_error"])
            reconcile(memory, data["cycles"][0]["stats"])
            cases[name] = compact(memory) | {"max_abs_error": max(errors)}
            # Same instrumented binary without tracing; numerical observer neutrality.
            run([*command, "--output", work / (name + ".untraced.json")], work, name + ".untraced", False)
            control = json.loads((work / (name + ".untraced.json")).read_text())
            require([c["outputs"] for c in data["cases"]] == [c["outputs"] for c in control["cases"]],
                    "diagnostic instrumentation changed output")
            print(name, "passed", flush=True)

    # A long warm sequence and new HAL contexts in the same process.
    fixture = args.real_fixtures / "capture/step-1-ffn-0/inputs.json"
    for name, repeats, recreate in (("decode-long", 100, 1), ("decode-recreate", 3, 2)):
        memory = run([runner, "--artifact", args.layout_catalog / "real-decode",
                      "--inputs", fixture, "--weight-layout", "transposed",
                      "--repeat", str(repeats), "--recreate", str(recreate),
                      "--output", work / (name + ".json")], work, name)
        if name == "decode-long":
            peaks = {(c["heap_end"]["host_peak"], c["heap_end"]["device_peak"])
                     for c in memory["call_details"]}
            require(len(peaks) == 1, "HAL high-water grows during repeated equal-profile execution")
        else:
            simulators = {d["simulator"] for c in memory["call_details"] for d in c["dispatches"]}
            require(len(simulators) == 1, "unexpected simulator lifecycle; re-audit invalidation contract")
        cases[name] = compact(memory)

    llama = args.build_dir / "coral-llama-runner"
    model = ROOT / "models/stories260K-f32.gguf"
    run([llama, "--model", model, "--mode", "cpu", "--output", work / "cpu"], work, "cpu", False)
    _, expected = read_run(work / "cpu", "cpu")
    model_cases = {}
    for name, catalog, ffn in (("members", args.native_catalog, "off"),
                               ("native-ffn", args.native_catalog, "auto"),
                               ("p1-ffn", args.layout_catalog, "auto")):
        command = [llama, "--model", model, "--mode", "coral", "--artifacts", catalog,
                   "--ffn", ffn, "--observation", "backend", "--tokens", work / "cpu/tokens.txt"]
        memory = run([*command, "--output", work / name], work, name)
        summary, actual = read_run(work / name, "coral")
        error = compare_logits(actual, expected)
        reconcile(memory, summary["stats"])
        # Compare with the untouched M5 executable, not just tracing disabled.
        command[0] = args.baseline_build_dir / "coral-llama-runner"
        run([*command, "--output", work / (name + "-baseline")], work, name + "-baseline", False)
        _, baseline = read_run(work / (name + "-baseline"), "coral")
        require(actual == baseline, "new runtime changed baseline model output")
        require((work / name / "logits.f32").read_bytes() ==
                (work / (name + "-baseline") / "logits.f32").read_bytes(),
                "model logits differ at the byte level")
        events = [json.loads(line) for line in (work / name / "trace.jsonl").read_text().splitlines()]
        events = [event for event in events if event["kind"] in ("node", "ffn_region")]
        require(len(events) == len(memory["call_details"]), "GGML/runtime trace count mismatch")
        layers, phase_totals, per_operation = {}, {}, []
        for event, call in zip(events, memory["call_details"]):
            require(event["dispatches"] == len(call["dispatches"]), "GGML/runtime dispatch ordering differs")
            node = event["name"] if event["kind"] == "node" else event["members"][-1]["name"]
            layer = node.rsplit("-", 1)[-1] if node.rsplit("-", 1)[-1].isdigit() else "output"
            key = event["phase"] + "/layer-" + layer
            layers.setdefault(key, Counter()).update(call["bytes"])
            phase_totals.setdefault(event["phase"], Counter()).update(call["bytes"])
            per_operation.append({"name": node, "step": event["step"], "phase": event["phase"],
                                  "call": call["call"], "shape_m": event.get("m", call["rows"]),
                                  "dispatches": len(call["dispatches"]), "bytes": call["bytes"]})
        write(work / (name + ".layers.json"), {"operations": per_operation, "layers": layers,
                                              "phases": phase_totals})
        model_cases[name] = compact(memory) | {"max_abs_error": error, "stats": summary["stats"],
                                              "phases": phase_totals, "layers": layers}
        print("model", name, "passed", flush=True)
    report = {"schema": "coral.m6.memory-study.v1", "status": "passed",
              "scope": "step 1 accounting, not full M6 acceptance",
              "llama_revision": revision, "repeats": args.repeats,
              "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
              "model_runner_sha256": hashlib.sha256(llama.read_bytes()).hexdigest(),
              "baseline_model_runner_sha256": hashlib.sha256(
                  (args.baseline_build_dir / "coral-llama-runner").read_bytes()).hexdigest(),
              "standalone": cases, "model": model_cases}
    for name, digest in dependency_diffs.items():
        diff = subprocess.check_output(["git", "-C", ROOT / "repos" / name,
                                        "diff", "--binary", "--ignore-submodules"])
        require(hashlib.sha256(diff).hexdigest() == digest, "dependency changed during measurement")
    report["dependency_diff_sha256"] = dependency_diffs
    write(work / "report.json", report)
    print(json.dumps({"status": "passed", "report": str(work / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
