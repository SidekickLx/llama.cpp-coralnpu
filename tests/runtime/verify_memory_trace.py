#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject missing transfers, stale allocation references and incomplete diagnostic evidence."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
from analyze_memory_trace import analyze, require


def rejected(path, rows):
    for index, row in enumerate(rows):
        row["seq"] = index + 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    try:
        analyze(path)
    except RuntimeError:
        return
    raise RuntimeError("malformed trace was accepted: " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    source = args.evidence / "decode-p1-prepared.memory.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    positive = analyze(source)
    work = Path(tempfile.mkdtemp(prefix="trace-negative-", dir=args.evidence))
    rejected(work / "truncated.jsonl", copy.deepcopy(rows[:-1]))
    missing = copy.deepcopy(rows)
    index = next(i for i, row in enumerate(missing)
                 if row["event"] == "transfer" and row["category"] == "payload")
    missing.pop(index)
    rejected(work / "missing-transfer.jsonl", missing)
    stale = copy.deepcopy(rows)
    next(row for row in stale if row["event"] == "binding")["allocation"] = 999999
    rejected(work / "stale-allocation.jsonl", stale)
    failed = copy.deepcopy(rows)
    next(row for row in failed if row["event"] == "dispatch_end")["status"] = 13
    rejected(work / "failed-dispatch.jsonl", failed)
    incomplete = copy.deepcopy(rows)
    next(row for row in incomplete if row["event"] == "call_end")["completed"] = False
    rejected(work / "incomplete-call.jsonl", incomplete)
    require(positive["readonly_bindings"] == 0, "baseline unexpectedly enables immutable binding")
    report = {"status": "passed", "positive": 1, "negative_cases": 5}
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report | {"evidence": str(work)}))


if __name__ == "__main__":
    main()
