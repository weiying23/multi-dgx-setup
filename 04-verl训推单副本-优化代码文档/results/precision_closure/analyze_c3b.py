#!/usr/bin/env python3
"""Analyze 3B phase-C default reruns against pre-registered fluctuation criterion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def find_training_dump(run_dir: Path) -> Path:
    direct = run_dir / "precision_dump" / "training_steps.jsonl"
    if direct.exists():
        return direct
    candidates = sorted(run_dir.glob("**/precision_dump/training_steps.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"training_steps.jsonl not found under {run_dir}")
    return candidates[0]


def metric_for_row(rec: dict) -> dict:
    mask = np.asarray(rec["response_mask"], dtype=np.float64) > 0
    def mean_masked(field):
        arr = np.asarray(rec[field], dtype=np.float64)
        n = min(arr.size, mask.size)
        if n == 0:
            return float("nan")
        m = mask[:n]
        if not m.any():
            return float("nan")
        return float(arr[:n][m].mean())
    rm = np.asarray(rec.get("rm_scores", []), dtype=np.float64)
    nonzero = rm[rm != 0]
    reward = float(nonzero[-1]) if nonzero.size else (float(rm[-1]) if rm.size else float("nan"))
    return {
        "response_length": int(mask.sum()),
        "mean_rollout_logprob": mean_masked("rollout_log_probs"),
        "mean_old_logprob": mean_masked("old_log_probs"),
        "mean_advantage": mean_masked("advantages"),
        "mean_return": mean_masked("returns"),
        "reward": reward,
    }


def load_run(run_dir: Path) -> dict:
    path = find_training_dump(run_dir)
    per_step_rows: dict[int, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        per_step_rows.setdefault(int(rec["step"]), []).append(rec)
    per_step = {}
    for step, rows in sorted(per_step_rows.items()):
        metrics = [metric_for_row(r) for r in rows]
        per_step[str(step)] = {
            name: float(np.mean([m[name] for m in metrics]))
            for name in metrics[0]
        }
        per_step[str(step)]["num_sequences"] = len(rows)
        per_step[str(step)]["prompt_sha256"] = sorted({
            hashlib.sha256(json.dumps(r["prompt_ids"], separators=(",", ":")).encode()).hexdigest()
            for r in rows
        })
    return {"run_dir": str(run_dir), "dump": str(path), "steps": per_step}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--prefix", default="clos-3b-c-")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = {"native": [], "shared": []}
    for arm in ("native", "shared"):
        for rep in range(1, args.reps + 1):
            run_dir = Path(args.runs_dir) / f"{args.prefix}{arm}-r{rep}"
            runs[arm].append(load_run(run_dir))
    # common steps
    all_steps = sorted(
        set.intersection(
            *(set(r["steps"]) for arm in runs.values() for r in arm)
        ),
        key=int,
    )
    metrics = [
        "mean_rollout_logprob",
        "mean_old_logprob",
        "reward",
        "mean_advantage",
        "mean_return",
        "response_length",
    ]
    per_step = {}
    primary_pass = True
    for step in all_steps:
        per_step[step] = {}
        for metric in metrics:
            native_vals = [r["steps"][step][metric] for r in runs["native"]]
            shared_vals = [r["steps"][step][metric] for r in runs["shared"]]
            nrange = max(native_vals) - min(native_vals)
            srange = max(shared_vals) - min(shared_vals)
            fluctuation = max(nrange, srange)
            diff = abs(float(np.mean(native_vals)) - float(np.mean(shared_vals)))
            passed = bool(diff <= fluctuation)
            per_step[step][metric] = {
                "native_values": native_vals,
                "shared_values": shared_vals,
                "native_mean": float(np.mean(native_vals)),
                "shared_mean": float(np.mean(shared_vals)),
                "native_range": float(nrange),
                "shared_range": float(srange),
                "same_arm_fluctuation": float(fluctuation),
                "cross_arm_difference": float(diff),
                "passed": passed,
                "primary": metric in ("mean_rollout_logprob", "mean_old_logprob"),
            }
            if metric in ("mean_rollout_logprob", "mean_old_logprob") and not passed:
                primary_pass = False
    prompt_alignment = {}
    for step in all_steps:
        hashes = set()
        for arm in ("native", "shared"):
            for r in runs[arm]:
                hashes.update(r["steps"][step].get("prompt_sha256", []))
        prompt_alignment[step] = sorted(hashes)
    out = {
        "runs": {arm: [r["run_dir"] for r in runs[arm]] for arm in runs},
        "steps": all_steps,
        "prompt_sha256_by_step_across_runs": prompt_alignment,
        "primary_metrics": ["mean_rollout_logprob", "mean_old_logprob"],
        "criterion": "abs(mean_native - mean_shared) <= max(range_native, range_shared) for both primary metrics at every step",
        "per_step": per_step,
        "primary_passed": bool(primary_pass and bool(all_steps)),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("primary_metrics", "criterion", "primary_passed")}, indent=2))
    for step in all_steps:
        print("step", step)
        for metric in ("mean_rollout_logprob", "mean_old_logprob"):
            m = per_step[step][metric]
            print(" ", metric, "native", m["native_values"], "shared", m["shared_values"], "diff", m["cross_arm_difference"], "fluct", m["same_arm_fluctuation"], "pass", m["passed"])


if __name__ == "__main__":
    main()
