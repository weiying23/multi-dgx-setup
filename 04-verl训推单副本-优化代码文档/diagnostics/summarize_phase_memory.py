#!/usr/bin/env python3
"""Summarize measured whole-node memory inside trainer-emitted phase windows."""

import argparse
import ast
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

GIB = 2**30
MARKER_RE = re.compile(r"MEMORY_PHASE (\{.*\})")
MODEL_LOAD_RE = re.compile(r"Model loading took ([0-9.]+) GiB memory")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def used_gib(record: dict) -> float:
    meminfo = record["meminfo_bytes"]
    return (meminfo["MemTotal"] - meminfo["MemAvailable"]) / GIB


def load_run(root: Path, run: str) -> dict:
    log_path = root / "logs" / f"{run}.log"
    memory_path = root / "logs" / f"{run}.memory-detail.jsonl"
    markers = []
    model_loading_gib = []
    bindings = []
    with log_path.open(errors="replace") as stream:
        for line in stream:
            match = MARKER_RE.search(line)
            if match:
                markers.append(json.loads(match.group(1)))
            match = MODEL_LOAD_RE.search(line)
            if match:
                model_loading_gib.append(float(match.group(1)))
            if "MEGATRON_META_BASE_BOUND" in line:
                bindings.append(ast.literal_eval(line.split("MEGATRON_META_BASE_BOUND", 1)[1].strip()))
    with memory_path.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]

    step = min(marker["step"] for marker in markers)
    step_markers = {(marker["phase"], marker["event"]): marker for marker in markers if marker["step"] == step}
    intervals = {
        "rollout": (step_markers[("rollout", "start")], step_markers[("rollout", "end")]),
        "training_including_old_log_prob": (
            step_markers[("rollout", "end")],
            step_markers[("update_actor", "end")],
        ),
        "update_actor": (
            step_markers[("update_actor", "start")],
            step_markers[("update_actor", "end")],
        ),
    }
    result = {
        "run": run,
        "sources": {
            "log": str(log_path),
            "log_sha256": sha256(log_path),
            "memory": str(memory_path),
            "memory_sha256": sha256(memory_path),
        },
        "step": step,
        "markers": markers,
        "model_loading_gib": model_loading_gib,
        "copied_base_bytes": {binding["pp_rank"]: binding["copied_base_bytes"] for binding in bindings},
        "bound_base_bytes": {binding["pp_rank"]: binding["bound_bytes"] for binding in bindings},
        "nodes": {},
    }
    for node in sorted({record["node"] for record in records}):
        node_records = sorted((record for record in records if record["node"] == node), key=lambda row: row["time"])
        baseline = node_records[0]
        node_result = {
            "baseline_sample_time": baseline["time"],
            "baseline_used_gib": used_gib(baseline),
            "phases": {},
        }
        for phase, (start_marker, end_marker) in intervals.items():
            samples = [record for record in node_records if start_marker["time"] <= record["time"] <= end_marker["time"]]
            values = [used_gib(record) for record in samples]
            phase_result = {
                "start": start_marker["time"],
                "end": end_marker["time"],
                "sample_count": len(samples),
                "sample_times": [record["time"] for record in samples],
            }
            if values:
                phase_result.update(
                    {
                        "peak_used_gib": max(values),
                        "median_used_gib": statistics.median(values),
                        "peak_increment_over_baseline_gib": max(values) - used_gib(baseline),
                    }
                )
            node_result["phases"][phase] = phase_result
        result["nodes"][node] = node_result
    return result


def compare(before: dict, after: dict) -> dict:
    comparison = {"before": before["run"], "after": after["run"], "phases": {}}
    for phase in before["nodes"][next(iter(before["nodes"]))]["phases"]:
        phase_result = {"nodes": {}}
        for node in sorted(before["nodes"]):
            left = before["nodes"][node]["phases"][phase]
            right = after["nodes"][node]["phases"][phase]
            entry = {"before_sample_count": left["sample_count"], "after_sample_count": right["sample_count"]}
            if left["sample_count"] and right["sample_count"]:
                entry.update(
                    {
                        "before_peak_used_gib": left["peak_used_gib"],
                        "after_peak_used_gib": right["peak_used_gib"],
                        "reduction_gib": left["peak_used_gib"] - right["peak_used_gib"],
                        "reduction_percent": 100 * (left["peak_used_gib"] - right["peak_used_gib"]) / left["peak_used_gib"],
                        "before_peak_increment_gib": left["peak_increment_over_baseline_gib"],
                        "after_peak_increment_gib": right["peak_increment_over_baseline_gib"],
                        "increment_reduction_gib": left["peak_increment_over_baseline_gib"]
                        - right["peak_increment_over_baseline_gib"],
                    }
                )
            phase_result["nodes"][node] = entry
        complete = all(
            entry.get("before_peak_used_gib") is not None and entry.get("after_peak_used_gib") is not None
            for entry in phase_result["nodes"].values()
        )
        if complete:
            before_peak = sum(entry["before_peak_used_gib"] for entry in phase_result["nodes"].values())
            after_peak = sum(entry["after_peak_used_gib"] for entry in phase_result["nodes"].values())
            before_increment = sum(entry["before_peak_increment_gib"] for entry in phase_result["nodes"].values())
            after_increment = sum(entry["after_peak_increment_gib"] for entry in phase_result["nodes"].values())
            phase_result["three_node_sum"] = {
                "before_peak_used_gib": before_peak,
                "after_peak_used_gib": after_peak,
                "reduction_gib": before_peak - after_peak,
                "reduction_percent": 100 * (before_peak - after_peak) / before_peak,
                "before_peak_increment_gib": before_increment,
                "after_peak_increment_gib": after_increment,
                "increment_reduction_gib": before_increment - after_increment,
            }
        comparison["phases"][phase] = phase_result
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = {run: load_run(args.root, run) for run in args.runs}
    output = {
        "method": {
            "memory": "whole-node MemTotal-MemAvailable; no process RSS substitution",
            "baseline": "first monitor sample before job startup",
            "rollout": "trainer rollout start/end markers",
            "training_including_old_log_prob": "rollout end through update_actor end",
            "update_actor": "trainer update_actor start/end markers",
            "aggregation": "sum of per-node sampled maxima; maxima need not be simultaneous",
        },
        "runs": summaries,
        "comparisons": [compare(summaries[before], summaries[after]) for before, after in zip(args.runs[::2], args.runs[1::2])],
    }
    if any(not math.isfinite(value) for run in summaries.values() for node in run["nodes"].values() for value in [node["baseline_used_gib"]]):
        raise ValueError("Non-finite memory measurement")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
