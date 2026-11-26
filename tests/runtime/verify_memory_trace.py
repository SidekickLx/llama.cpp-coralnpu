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
    parser.add_argument("--trace-name", default="decode-p1-prepared.memory.jsonl")
    args = parser.parse_args()
    source = args.evidence / args.trace_name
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
    cases = 5
    if positive["hal_backing_allocations"] is not None:
        missing_free = copy.deepcopy(rows)
        index = next(i for i, row in enumerate(missing_free) if row["event"] == "backing_free")
        missing_free.pop(index)
        rejected(work / "missing-backing-free.jsonl", missing_free)
        duplicate = copy.deepcopy(rows)
        index = next(i for i, row in enumerate(duplicate) if row["event"] == "backing_allocate")
        duplicate.insert(index + 1, copy.deepcopy(duplicate[index]))
        rejected(work / "duplicate-backing.jsonl", duplicate)
        wrong_size = copy.deepcopy(rows)
        next(row for row in wrong_size if row["event"] == "backing_free")["bytes"] += 1
        rejected(work / "wrong-backing-size.jsonl", wrong_size)
        cases += 3
    report = {"status": "passed", "positive": 1, "negative_cases": cases}
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report | {"evidence": str(work)}))


if __name__ == "__main__":
    main()
