#!/usr/bin/env python3
"""Summarize whole-node memory peaks from monitor_memory_detail.sh JSONL."""

import json
import sys
from collections import defaultdict
from pathlib import Path

GIB = 1024**3


def used_bytes(record):
    mem = record["meminfo_bytes"]
    return mem["MemTotal"] - mem["MemAvailable"]


def brief(record):
    return {
        "time": record["time"],
        "used_gib": used_bytes(record) / GIB,
        "available_gib": record["meminfo_bytes"]["MemAvailable"] / GIB,
        "gpu_processes": record.get("gpu_processes", ""),
        "top_processes": [
            {
                "pid": process["pid"],
                "name": process["name"],
                "rss_gib": process["rss_bytes"] / GIB,
                "pss_gib": None if process.get("pss_bytes") is None else process["pss_bytes"] / GIB,
                "cmd": process["cmd"][:240],
            }
            for process in record.get("processes", [])[:8]
        ],
    }


def main(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    by_node = defaultdict(list)
    for record in records:
        by_node[record["node"]].append(record)
    nodes = {}
    for node, samples in sorted(by_node.items()):
        peak = max(samples, key=used_bytes)
        nodes[node] = {
            "samples": len(samples),
            "initial": brief(samples[0]),
            "peak": brief(peak),
            "peak_minus_initial_gib": (used_bytes(peak) - used_bytes(samples[0])) / GIB,
        }

    # The monitor writes node1/node2/node3 consecutively on every pass. Only complete
    # consecutive triplets are used for a cluster total; independent node maxima are
    # deliberately not presented as a simultaneous cluster peak.
    triplets = []
    current = []
    for record in records:
        if record["node"] == "node1":
            current = [record]
        elif record["node"] == "node2" and [item["node"] for item in current] == ["node1"]:
            current.append(record)
        elif record["node"] == "node3" and [item["node"] for item in current] == ["node1", "node2"]:
            triplets.append(current + [record])
            current = []
    cluster = None
    if triplets:
        peak_triplet = max(triplets, key=lambda group: sum(used_bytes(item) for item in group))
        cluster = {
            "samples": len(triplets),
            "peak_total_gib": sum(used_bytes(item) for item in peak_triplet) / GIB,
            "times": [item["time"] for item in peak_triplet],
            "node_used_gib": {item["node"]: used_bytes(item) / GIB for item in peak_triplet},
        }
    result = {"input": str(path), "nodes": nodes, "simultaneous_cluster": cluster}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} MEMORY_JSONL")
    main(sys.argv[1])
