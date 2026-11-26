#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate and summarize opt-in runtime memory traces without inventing cache events."""
import argparse
from collections import Counter
import json
from pathlib import Path


def require(value, message):
    if not value:
        raise RuntimeError(message)


def covers(outer, inner):
    return (outer["allocation"] == inner["allocation"] and outer["offset"] <= inner["offset"]
            and inner["offset"] + inner["bytes"] <= outer["offset"] + outer["bytes"])


def analyze(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    require(rows and rows[0].get("schema") == "coral.memory.trace.v1"
            and rows[-1]["event"] == "end", "incomplete memory trace")
    require([r["seq"] for r in rows] == list(range(1, len(rows) + 1)), "missing/reordered events")
    calls, dispatches, live = {}, {}, {}
    output_sync = None
    host, transfers = Counter(), Counter()
    allocations = peak = current = 0
    backings = {}
    backing_count = backing_current = backing_peak = backing_bytes = 0
    for row in rows:
        event = row["event"]
        if event == "call_begin":
            calls[row["call"]] = {"kind": row["kind"], "rows": row["rows"], "cols": row["cols"],
                                  "tensors": [], "dispatches": [], "heap": [], "output_sync_bytes": 0}
        elif event == "call_end":
            require(row["completed"], "failed VM invocation in trace")
            calls[row["call"]]["completed"] = True
        elif event == "tensor":
            require(row["allocation"] in live, "tensor has no live backing allocation")
            calls[row["call"]]["tensors"].append(row)
        elif event == "heap":
            calls[row["call"]]["heap"].append(row)
        elif event == "backing_allocate":
            require(row["backing"] not in backings, "duplicate backing allocation")
            backings[row["backing"]] = row["bytes"]
            backing_count += 1
            backing_bytes += row["bytes"]
            backing_current += row["bytes"]
            backing_peak = max(backing_peak, backing_current)
        elif event == "backing_free":
            require(backings.pop(row["backing"], None) == row["bytes"], "invalid backing free")
            backing_current -= row["bytes"]
        elif event == "allocate":
            require(row["allocation"] not in live, "duplicate allocation ID")
            live[row["allocation"]] = row["bytes"]
            current += row["bytes"]
            peak = max(peak, current)
            allocations += 1
        elif event == "free":
            require(live.pop(row["allocation"], None) == row["bytes"], "invalid allocation/free pair")
            current -= row["bytes"]
        elif event == "untracked_free":
            raise RuntimeError("untracked HAL free")
        elif event == "host":
            host[row["kind"]] += row["bytes"]
        elif event == "dispatch_begin":
            require(row["call"] in calls, "dispatch outside a numerical call")
            dispatches[row["dispatch"]] = {"ordinal": row["ordinal"], "name": row["name"], "simulator": row["simulator"],
                                          "bindings": [], "transfers": []}
            calls[row["call"]]["dispatches"].append(row["dispatch"])
        elif event == "binding":
            require(row["allocation"] in live, "binding has no live backing allocation")
            dispatches[row["dispatch"]]["bindings"].append(dict(row))
        elif event == "binding_end":
            dispatches[row["dispatch"]]["bindings"][row["index"]].update(
                upload=row["upload"], download=row["download"])
        elif event == "dispatch_end":
            require(row["status"] == 0, "failed dispatch")
            dispatches[row["dispatch"]]["completed"] = True
        elif event == "output_sync_begin":
            require(output_sync is None and row["dispatch"] == 0, "nested output sync")
            require(row["allocation"] in live, "output sync allocation expired")
            require(any(t["role"] == "output" and covers(t, row)
                        for t in calls[row["call"]]["tensors"]), "sync is not final output")
            output_sync = dict(row, transferred=0)
        elif event == "output_sync_end":
            require(output_sync is not None and output_sync["call"] == row["call"],
                    "unpaired output sync")
            require(output_sync["transferred"] == output_sync["bytes"], "incomplete output sync")
            output_sync = None
        elif event == "transfer":
            if row.get("phase") == "output_sync":
                require(output_sync is not None and row["dispatch"] == 0 and
                        output_sync["call"] == row["call"] and row["direction"] == "read" and
                        row["category"] == "payload" and row["space"] == "DDR",
                        "invalid output synchronization transfer")
                output_sync["transferred"] += row["bytes"]
                calls[row["call"]]["output_sync_bytes"] += row["bytes"]
                transfers["payload_read"] += row["bytes"]
                continue
            require(row["dispatch"] in dispatches, "transfer outside dispatch")
            require(row["category"] != "unclassified_ddr", "unclassified simulated DDR traffic")
            transfers[row["category"] + "_" + row["direction"]] += row["bytes"]
            dispatches[row["dispatch"]]["transfers"].append(row)
    require(output_sync is None, "unfinished output synchronization")
    require(not live and current == 0 and rows[-1]["live_hal_allocations"] == 0,
            "unreleased HAL allocations at process exit")
    require(rows[-1]["calls"] == len(calls) and rows[-1]["dispatches"] == len(dispatches),
            "count mismatch")

    if "live_hal_backings" in rows[-1]:
        require(not backings and backing_current == rows[-1]["live_hal_backings"] == 0,
                "unreleased physical HAL allocations")

    summaries = []
    for call_id, call in calls.items():
        require(call.get("completed") and call["dispatches"], "incomplete invocation")
        totals = Counter()
        if call["output_sync_bytes"]:
            totals["payload_read"] += call["output_sync_bytes"]
            totals["output_download"] += call["output_sync_bytes"]
            totals["output_sync_bytes"] += call["output_sync_bytes"]
        steps = []
        for number, dispatch_id in enumerate(call["dispatches"]):
            dispatch = dispatches[dispatch_id]
            require(dispatch.get("completed"), "incomplete dispatch")
            for direction, field in (("write", "upload"), ("read", "download")):
                payload = sum(r["bytes"] for r in dispatch["transfers"]
                              if r["category"] == "payload" and r["direction"] == direction)
                require(payload == sum(b[field] for b in dispatch["bindings"]), "payload not conserved")
            bindings = []
            for index, binding in enumerate(dispatch["bindings"]):
                aliases = [b for b in dispatch["bindings"][:index] if covers(b, binding)]
                role = "internal"
                for tensor in call["tensors"]:
                    if covers(tensor, binding):
                        if tensor["role"] != "output":
                            role = tensor["role"]
                        elif number == len(call["dispatches"]) - 1:
                            role = "output"
                if role.startswith("input"):
                    weight = (call["kind"] == "matmul" and role == "input1") or (
                        call["kind"] == "ffn" and role != "input0")
                    role = ("weight_" if weight else "activation_") + role
                for field in ("upload", "download"):
                    totals[role + "_" + field] += binding[field]
                if not binding["writable"] and not aliases and binding["bytes"]:
                    totals["readonly_binding_bytes"] += binding["bytes"]
                    if not binding["upload"]:
                        totals["readonly_transfer_avoided_bytes"] += binding["bytes"]
                        totals["readonly_transfer_avoided_bindings"] += 1
                bindings.append({k: binding[k] for k in
                                 ("index", "allocation", "offset", "bytes", "writable", "upload", "download")}
                                | {"role": role, "alias": bool(aliases)})
            transfer = Counter()
            for row in dispatch["transfers"]:
                transfer[row["category"] + "_" + row["direction"]] += row["bytes"]
            totals.update(transfer)
            steps.append({"dispatch": dispatch_id, "ordinal": dispatch["ordinal"], "name": dispatch["name"],
                          "simulator": dispatch["simulator"], "bindings": bindings, "bytes": dict(transfer)})
        require(len(call["heap"]) == 2, "missing heap snapshots")
        summaries.append({"call": call_id, "kind": call["kind"], "rows": call["rows"],
                          "cols": call["cols"], "bytes": dict(totals), "dispatches": steps,
                          "heap_begin": call["heap"][0], "heap_end": call["heap"][1]})
    return {"schema": "coral.memory.summary.v1", "status": "passed",
            "calls": len(calls), "dispatches": len(dispatches), "host_bytes": dict(host),
            "simulator_bytes": dict(transfers), "hal_allocation_requests": allocations,
            "hal_requested_bytes_peak": peak,
            "hal_backing_allocations": backing_count if "live_hal_backings" in rows[-1] else None,
            "hal_backing_allocated_bytes": backing_bytes if "live_hal_backings" in rows[-1] else None,
            "hal_backing_bytes_peak": backing_peak if "live_hal_backings" in rows[-1] else None,
            "hal_host_bytes_peak": max(r["host_peak"] for r in rows if r["event"] == "heap"),
            "hal_device_bytes_peak": max(r["device_peak"] for r in rows if r["event"] == "heap"),
            "live_hal_allocations_at_exit": len(live),
            "binding_count": sum(len(d["bindings"]) for d in dispatches.values()),
            "readonly_bindings": sum(not b["writable"] for d in dispatches.values() for b in d["bindings"]),
            "transfer_api_calls": sum(r["event"] == "transfer" for r in rows),
            "call_details": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.trace)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "call_details"}, indent=2))


if __name__ == "__main__":
    main()
