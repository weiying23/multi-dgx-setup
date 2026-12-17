#!/usr/bin/env python3
"""Summarize system memory between the first and last completed weight updates."""

import argparse
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

GIB = 1024**3
UPDATE_RE = re.compile(r"INFO:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+:update_weights done")


def summarize(run_log: Path, monitor_log: Path, timezone_offset_hours: int) -> dict:
    updates = []
    for line in run_log.read_text(errors="replace").splitlines():
        match = UPDATE_RE.search(line)
        if match:
            tz = timezone(timedelta(hours=timezone_offset_hours))
            updates.append(datetime.fromisoformat(match.group(1)).replace(tzinfo=tz).timestamp())
    assert updates, f"No completed weight update found in {run_log}"
    start, end = min(updates), max(updates)

    nodes = {}
    for line in monitor_log.read_text().splitlines():
        row = json.loads(line)
        if not start <= row["time"] <= end:
            continue
        nodes.setdefault(row["node"], []).append(row)
    assert set(nodes) == {"node1", "node2", "node3"}, (run_log, nodes.keys())

    result = {}
    for node, rows in sorted(nodes.items()):
        used = [(row["meminfo_bytes"]["MemTotal"] - row["meminfo_bytes"]["MemAvailable"]) / GIB for row in rows]
        result[node] = {
            "samples": len(rows),
            "used_gib": {
                "min": min(used),
                "median": statistics.median(used),
                "max": max(used),
                "last": used[-1],
            },
        }
    return {
        "run_log": str(run_log),
        "monitor_log": str(monitor_log),
        "window_start": start,
        "window_end": end,
        "nodes": result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path, help="Pairs of run log and monitor JSONL")
    parser.add_argument("--timezone-offset-hours", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assert len(args.paths) % 2 == 0
    results = [
        summarize(args.paths[index], args.paths[index + 1], args.timezone_offset_hours)
        for index in range(0, len(args.paths), 2)
    ]
    rendered = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
