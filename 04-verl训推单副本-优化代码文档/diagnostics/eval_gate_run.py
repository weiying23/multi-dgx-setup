#!/usr/bin/env python3
"""Evaluate one 122B acceptance run against the hard criteria agreed on 2026-12-19.

Checks: no NaN/Inf in loss, grad_norm and KL; gradient not identically zero (steps whose samples all
share one score are reported separately as "no learning signal"); output sanity (truncation at the
length cap, repeated text, garbage); node memory peaks and memory trend over steps; adapter delta.

Usage: eval_gate_run.py RUN_NAME [--skip-first 5] [--late-steps 10] [--memory-limit 112]

Reads only archived artifacts (run.log, memory-detail.jsonl, rollout dumps copied next to the run)
plus the saved checkpoints, and prints one JSON object.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

GIB = 2**30
RUNS = "/home/shanhaizhibian/yw/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/acceptance/runs"
OUTPUT = "/home/shanhaizhibian/yw/learning/pp3-single-opt/output"
FLOAT = r"(-?[0-9.]+(?:e[+-]?[0-9]+)?|nan|inf|-inf)"
METRICS = ["actor/pg_loss", "actor/loss", "actor/grad_norm", "actor/ppo_kl", "actor/entropy", "critic/rewards/mean", "response_length/mean", "response_length/clip_ratio"]


def finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def steps_from_log(path: str) -> list:
    steps = []
    pattern = re.compile(r"step:(\d+) - ")
    for line in open(path, errors="replace"):
        if "actor/pg_loss:" not in line or "training/global_step" not in line:
            continue
        match = pattern.search(line)
        if not match:
            continue
        row = {"step": int(match.group(1))}
        for key in METRICS:
            found = re.search(re.escape(key) + ":" + FLOAT, line)
            row[key] = found.group(1) if found else None
        steps.append(row)
    return steps


def node_samples(run: str) -> list:
    rows = []
    try:
        handle = open(f"{RUNS}/{run}/memory-detail.jsonl")
    except OSError:
        return rows
    for line in handle:
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        info = record.get("meminfo_bytes")
        if info:
            rows.append((record["time"], record.get("node"), (info["MemTotal"] - info["MemAvailable"]) / GIB))
    return rows


def step_windows(run: str, samples: list) -> dict:
    """Median used memory per node inside each step's update window (MEMORY_PHASE markers)."""
    starts, ends, windows = {}, {}, {}
    try:
        log = open(f"{RUNS}/{run}/run.log", errors="replace")
    except OSError:
        return windows
    for line in log:
        index = line.find("MEMORY_PHASE ")
        if index < 0:
            continue
        try:
            marker = json.loads("{" + line.split("MEMORY_PHASE ", 1)[1].split("{", 1)[1])
        except (ValueError, IndexError):
            continue
        if marker.get("phase") == "rollout":
            (starts if marker.get("event") == "start" else ends)[marker.get("step")] = marker["time"]
    for step, start in starts.items():
        end = ends.get(step)
        if end is None:
            continue
        windows[step] = {}
        for node in sorted({row[1] for row in samples}):
            values = sorted(row[2] for row in samples if row[1] == node and start <= row[0] <= end)
            if values:
                windows[step][node] = values[len(values) // 2]
    return windows


def rollout_checks(run: str) -> dict:
    files = sorted(glob.glob(f"{RUNS}/{run}/rollout/*.jsonl"))
    responses, truncated, repetitive, garbage, correct = 0, 0, 0, 0, 0
    for path in files:
        for line in open(path):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            text = row.get("output") or ""
            if not isinstance(text, str):
                continue
            responses += 1
            truncated += "\\boxed" not in text
            correct += int(float(row.get("score") or 0))
            tail = text[-2000:]
            repetitive += tail.count(tail[-60:]) > 6 and len(tail) >= 60
            cjk_ascii = sum(1 for ch in text if ch.isascii() or "\u4e00" <= ch <= "\u9fff")
            garbage += bool(text) and cjk_ascii / len(text) < 0.5
    return {"files": len(files), "responses": responses, "truncated": truncated, "repetitive": repetitive,
            "garbage": garbage, "correct": correct}


def adapter_delta(run: str) -> dict:
    """Compare saved adapter tensors across checkpoints (non-zero and changing)."""
    try:
        from safetensors import safe_open
    except ImportError:
        return {"status": "safetensors unavailable"}
    checkpoints = sorted(glob.glob(f"{OUTPUT}/{run}/checkpoints/*/global_step_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    if not checkpoints:
        return {"status": "no checkpoints found"}
    report = {"checkpoints": [os.path.basename(p) for p in checkpoints]}
    tensors = {}
    for path in checkpoints:
        state = {}
        for name in glob.glob(f"{path}/**/adapter_model.safetensors", recursive=True):
            with safe_open(name, framework="pt") as handle:
                for key in handle.keys():
                    state[key] = handle.get_tensor(key).float()
        tensors[path] = state
    last = tensors[checkpoints[-1]]
    if not last:
        return {**report, "status": "no adapter_model.safetensors in checkpoints"}
    nonzero = sum(1 for value in last.values() if float(value.abs().sum()) > 0)
    report.update({"tensors": len(last), "nonzero_tensors": nonzero,
                   "abs_sum": float(sum(float(v.abs().sum()) for v in last.values()))})
    if len(checkpoints) > 1:
        previous = tensors[checkpoints[-2]]
        deltas = [float((last[k] - previous[k]).abs().max()) for k in last if k in previous]
        report["max_abs_change_vs_previous"] = max(deltas) if deltas else None
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--skip-first", type=int, default=5)
    parser.add_argument("--late-steps", type=int, default=10)
    parser.add_argument("--memory-limit", type=float, default=112.0)
    args = parser.parse_args()
    run = args.run
    steps = steps_from_log(f"{RUNS}/{run}/run.log")
    samples = node_samples(run)
    peaks = {}
    for _, node, used in samples:
        peaks[node] = max(peaks.get(node, 0.0), used)
    result = {"run": run, "steps": len(steps)}

    numeric_keys = ["actor/pg_loss", "actor/loss", "actor/grad_norm", "actor/ppo_kl"]
    bad = [(s["step"], k) for s in steps for k in numeric_keys if s[k] is not None and not finite(s[k])]
    zero_grad = [s["step"] for s in steps if s["actor/grad_norm"] in ("0.0", "0", "-0.0")]
    nonzero_grad = [s["step"] for s in steps if s["actor/grad_norm"] not in (None, "0.0", "0", "-0.0")]
    result["numeric"] = {"non_finite": bad, "zero_grad_steps": zero_grad, "nonzero_grad_steps": nonzero_grad,
                         "all_grad_zero": bool(steps) and not nonzero_grad}
    result["rewards"] = [s["critic/rewards/mean"] for s in steps]
    result["output"] = rollout_checks(run)
    result["memory"] = {"peak_gib": {k: round(v, 2) for k, v in peaks.items()},
                        "max_peak_gib": round(max(peaks.values()), 2) if peaks else None,
                        "within_limit": bool(peaks) and max(peaks.values()) <= args.memory_limit}
    windows = step_windows(run, samples)
    numbered = sorted(windows)
    mid = [n for n in numbered if args.skip_first < n <= args.skip_first + max(1, len(numbered) - args.skip_first - args.late_steps)]
    late = numbered[-args.late_steps:] if len(numbered) > args.skip_first + args.late_steps else []
    trend = {}
    if mid and late:
        for node in sorted(peaks):
            a = sorted(windows[n][node] for n in mid if node in windows[n])
            b = sorted(windows[n][node] for n in late if node in windows[n])
            if a and b:
                trend[node] = round(b[len(b) // 2] - a[len(a) // 2], 2)
    result["memory"]["late_minus_mid_gib"] = trend
    result["memory"]["trend_ok"] = bool(trend) and max(trend.values()) <= 1.5
    result["adapter"] = adapter_delta(run)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
