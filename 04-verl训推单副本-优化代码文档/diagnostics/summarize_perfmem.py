#!/usr/bin/env python3
"""Finalize one or more monitored perf/memory runs into JSON summaries."""

import argparse
import ast
import hashlib
import json
import re
import statistics
from pathlib import Path

GIB = 2**30
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+) - (.*)")
PHASE_RE = re.compile(r"MEMORY_PHASE (\{.*\})")
LOAD_RE = re.compile(r"Model loading took ([0-9.]+) GiB memory")

METRIC_KEYS = [
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/update_actor",
    "timing_s/update_weights",
    "timing_s/step",
    "perf/throughput",
    "perf/total_num_tokens",
    "global_seqlen/mean",
    "response_length/mean",
    "response_length/max",
    "actor/entropy",
    "actor/grad_norm",
    "rollout_corr/training_ppl",
    "rollout_corr/training_log_ppl",
    "rollout_corr/rollout_ppl",
    "rollout_corr/rollout_log_ppl",
    "rollout_corr/log_ppl_abs_diff",
    "rollout_corr/log_ppl_diff_max",
    "rollout_corr/ppl_ratio",
    "training/rollout_logprobs_diff_max",
    "training/rollout_logprobs_diff_mean",
    "training/rollout_probs_diff_max",
    "training/rollout_probs_diff_mean",
    "training/rollout_logprobs_mismatch_count",
    "actor/perf/max_memory_allocated_gb",
    "actor/perf/max_memory_reserved_gb",
]


def used_gib(record: dict) -> float:
    mi = record["meminfo_bytes"]
    return (mi["MemTotal"] - mi["MemAvailable"]) / GIB


def analyze_run(root: Path, run: str) -> dict:
    log = root / "logs" / f"{run}.log"
    mem_path = root / "logs" / f"{run}.memory-detail.jsonl"
    text = ANSI_RE.sub("", log.read_text(errors="replace"))

    steps = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        parsed = {}
        for part in m.group(2).split(" - "):
            key, sep, value = part.rpartition(":")
            if sep and key in METRIC_KEYS:
                try:
                    parsed[key] = float(value)
                except ValueError:
                    pass
        steps[step] = parsed

    markers = [json.loads(m.group(1)) for m in PHASE_RE.finditer(text)]
    loads = [float(m.group(1)) for m in LOAD_RE.finditer(text)]
    bindings = []
    for line in text.splitlines():
        if "MEGATRON_META_BASE_BOUND" in line:
            raw = line.split("MEGATRON_META_BASE_BOUND", 1)[1].strip()
            try:
                bindings.append(ast.literal_eval(raw))
            except Exception:
                pass

    records = [json.loads(l) for l in mem_path.read_text().splitlines() if l.strip()]
    by_node = {}
    for r in records:
        by_node.setdefault(r["node"], []).append(r)
    for node in by_node:
        by_node[node].sort(key=lambda x: x["time"])

    # phase windows for the last step with both markers present
    phases_out = {}
    phase_defs = {}
    marker_by_step = {}
    for mk in markers:
        marker_by_step.setdefault(mk["step"], {})[(mk["phase"], mk["event"])] = mk
    for step in sorted(marker_by_step):
        mks = marker_by_step[step]
        if ("rollout", "start") in mks and ("rollout", "end") in mks:
            phase_defs[f"step{step}_rollout"] = (mks[("rollout", "start")]["time"], mks[("rollout", "end")]["time"])
        if ("rollout", "end") in mks and ("update_actor", "end") in mks:
            phase_defs[f"step{step}_training"] = (mks[("rollout", "end")]["time"], mks[("update_actor", "end")]["time"])
        if ("update_actor", "start") in mks and ("update_actor", "end") in mks:
            phase_defs[f"step{step}_update_actor"] = (mks[("update_actor", "start")]["time"], mks[("update_actor", "end")]["time"])

    for name, (start, end) in phase_defs.items():
        entry = {}
        for node, rows in by_node.items():
            vals = [used_gib(r) for r in rows if start <= r["time"] <= end]
            entry[node] = {
                "samples": len(vals),
                "peak_used_gib": max(vals) if vals else None,
                "median_used_gib": statistics.median(vals) if vals else None,
            }
        phases_out[name] = entry

    # whole-run per-node and coincident 3-node sum (closest samples within 5s window)
    nodes = sorted(by_node)
    whole = {}
    base = {}
    for node in nodes:
        rows = by_node[node]
        base[node] = used_gib(rows[0])
        whole[node] = {
            "samples": len(rows),
            "first_time": rows[0]["time"],
            "last_time": rows[-1]["time"],
            "baseline_gib": base[node],
            "peak_used_gib": max(used_gib(r) for r in rows),
        }
    coincident = []
    if len(nodes) == 3:
        anchor = nodes[0]
        for r0 in by_node[anchor]:
            trio = [r0]
            ok = True
            for node in nodes[1:]:
                best = min(by_node[node], key=lambda r: abs(r["time"] - r0["time"]))
                if abs(best["time"] - r0["time"]) > 8:
                    ok = False
                    break
                trio.append(best)
            if ok:
                coincident.append((sum(used_gib(r) for r in trio), r0["time"]))
    whole["coincident"] = {
        "cycles": len(coincident),
        "peak_sum_gib": max((x[0] for x in coincident), default=None),
        "peak_time": max(coincident, default=(None, None))[1],
        "baseline_sum_gib": sum(base.values()),
        "peak_increment_gib": (max((x[0] for x in coincident), default=None) - sum(base.values())) if coincident else None,
    }

    # rollout outputs (all step files combined; also retain per-file hashes)
    rollout = {"files": [], "sha256_joined_lines": None, "responses": [], "file_sha256": {}}
    cands = list((root / "output").glob(f"{run}-rollout/*.jsonl")) + list((root / "output").glob(f"{run}/rollout/*.jsonl"))
    all_outs = []
    total_records = 0
    for path in sorted(cands):
        recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        outs = [r.get("output") for r in recs]
        joined = "\n".join("" if o is None else str(o) for o in outs)
        rel = str(path.relative_to(root))
        rollout["files"].append(rel)
        rollout["file_sha256"][path.name] = hashlib.sha256(joined.encode()).hexdigest()
        all_outs.extend(outs)
        rollout["responses"].extend([len("" if o is None else str(o)) for o in outs])
        total_records += len(recs)
    if all_outs:
        combined = "\n".join("" if o is None else str(o) for o in all_outs)
        rollout["sha256_joined_lines"] = hashlib.sha256(combined.encode()).hexdigest()
    rollout["records"] = total_records

    return {
        "run": run,
        "steps": steps,
        "markers": markers,
        "model_loading_gib": loads,
        "bindings": bindings,
        "memory": {"nodes": whole, "phases": phases_out},
        "rollout": rollout,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    data = {"runs": {run: analyze_run(args.root, run) for run in args.runs}}
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    for run, d in data["runs"].items():
        print(run, "steps", sorted(d["steps"]), "loads", d["model_loading_gib"], "rollout_sha", d["rollout"]["sha256_joined_lines"])


if __name__ == "__main__":
    main()
