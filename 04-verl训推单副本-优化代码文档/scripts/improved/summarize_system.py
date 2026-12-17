#!/usr/bin/env python3
"""Summarize node-local host/unified-memory samples from monitor_nodes.sh."""

import argparse
import json
import statistics
from pathlib import Path

GIB = 1024**3


def summarize(path: Path) -> dict:
    nodes = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        nodes.setdefault(row["node"], []).append(row)
    result = {}
    for node, rows in sorted(nodes.items()):
        used = [(row["meminfo_bytes"]["MemTotal"] - row["meminfo_bytes"]["MemAvailable"]) / GIB for row in rows]
        swap = [
            (row["meminfo_bytes"]["SwapTotal"] - row["meminfo_bytes"]["SwapFree"]) / GIB for row in rows
        ]
        result[node] = {
            "samples": len(rows),
            "start_time": rows[0]["time"],
            "end_time": rows[-1]["time"],
            "used_from_mem_available_gib": {
                "min": min(used),
                "median": statistics.median(used),
                "max": max(used),
                "last": used[-1],
                "peak_above_run_min": max(used) - min(used),
            },
            "swap_used_gib_max": max(swap),
            "gpu_utilization_percent_max": max(
                int(row["gpu_utilization_percent"]) for row in rows if row["gpu_utilization_percent"] is not None
            ),
        }
    return {"log": str(path), "nodes": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps([summarize(path) for path in args.logs], indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
