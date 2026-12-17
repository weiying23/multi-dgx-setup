#!/usr/bin/env python3
"""Run-level statistics for the 3B/27B revision matrix.

Each arm is summarized at the run level (median/mean/min/max + bootstrap 95% CI),
not by pooling steps from different runs. The coincident memory metric is the
8-second aligned three-node sum defined by summarize_perfmem.py.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 2**30
BOOT = 10000
SEED = 20261217

ARM_RUNS = {
    "3b_native_full": [f"perfmem-3b-native-t1-20261217-{s}" for s in "abcde"],
    "3b_native_piecewise": [f"perfmem-3b-native-piecewise-20261217-{s}" for s in "abcde"],
    "3b_shared": [f"perfmem-3b-shared-t1-20261217-{s}" for s in "abcde"],
    "3b_native_aligned": [f"perfmem-3b-native-aligned-20261217-{s}" for s in "abcde"],
    "27b_native": [f"perfmem-27b-native-20261217-{s}" for s in "abcde"],
    "27b_native_gdn_triton": [f"perfmem-27b-native-gdn-triton-20261217-{s}" for s in "abcde"],
    "27b_shared": [f"perfmem-27b-shared-20261217-{s}" for s in "abcde"],
}
STEADY = {
    "3b_native_full": [2, 3, 4],
    "3b_native_piecewise": [2, 3, 4],
    "3b_shared": [2, 3, 4],
    "3b_native_aligned": [2, 3, 4],
    "27b_native": [3, 4],
    "27b_native_gdn_triton": [3, 4],
    "27b_shared": [3, 4],
}
DELTAS = [
    ("3b_native_piecewise_vs_native_full", "3b_native_piecewise", "3b_native_full"),
    ("3b_native_aligned_vs_shared", "3b_native_aligned", "3b_shared"),
    ("3b_shared_vs_native_full", "3b_shared", "3b_native_full"),
    ("27b_native_gdn_triton_vs_native", "27b_native_gdn_triton", "27b_native"),
    ("27b_native_gdn_triton_vs_shared", "27b_native_gdn_triton", "27b_shared"),
    ("27b_shared_vs_native", "27b_shared", "27b_native"),
]
METRICS = [
    "coincident_peak_gib",
    "baseline_sum_gib",
    "peak_increment_gib",
    "per_node_peak_sum_gib",
    "vllm_loading_sum_gib",
    "gen_steady_median_s",
    "gen_steady_normal_median_s",
    "old_log_prob_steady_median_s",
    "update_actor_steady_median_s",
    "update_weights_steady_median_s",
    "step_steady_median_s",
    "rollout_phase_peak_sum_max_gib",
    "update_actor_phase_peak_sum_max_gib",
]


def safe_median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def run_metrics(summary: dict, arm: str, root: Path) -> dict:
    run = summary["run"]
    nodes = summary["memory"]["nodes"]
    coinc = nodes["coincident"]
    node_peaks = [nodes[n]["peak_used_gib"] for n in nodes if n.startswith("node")]
    loads = summary.get("model_loading_gib", [])
    steps = summary.get("steps", {})
    steady = STEADY[arm]

    def step_vals(key):
        out = []
        for s in steady:
            d = steps.get(str(s)) or steps.get(s)
            if d and key in d:
                out.append(d[key])
        return out

    gen_vals = step_vals("timing_s/gen")
    gen_normal = [v for v in gen_vals if v <= 60.0] if arm.startswith("3b_") else gen_vals
    phases = summary["memory"]["phases"]
    rollout_phase_sums = []
    actor_phase_sums = []
    for name, entry in phases.items():
        vals = [v["peak_used_gib"] for v in entry.values() if v and v.get("peak_used_gib") is not None]
        if not vals:
            continue
        if name.endswith("_rollout"):
            rollout_phase_sums.append(sum(vals))
        elif name.endswith("_update_actor"):
            actor_phase_sums.append(sum(vals))

    bindings = summary.get("bindings") or []
    bound_bytes = sum(int(b.get("bound_bytes", 0)) for b in bindings) if bindings else None
    copied_bytes = sum(int(b.get("copied_base_bytes", 0)) for b in bindings) if bindings else None

    log = root / "logs" / f"{run}.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    return {
        "run": run,
        "coincident_peak_gib": coinc.get("peak_sum_gib"),
        "baseline_sum_gib": coinc.get("baseline_sum_gib"),
        "peak_increment_gib": coinc.get("peak_increment_gib"),
        "per_node_peak_sum_gib": sum(node_peaks) if len(node_peaks) == 3 else None,
        "node1_peak_gib": nodes.get("node1", {}).get("peak_used_gib"),
        "node2_peak_gib": nodes.get("node2", {}).get("peak_used_gib"),
        "node3_peak_gib": nodes.get("node3", {}).get("peak_used_gib"),
        "vllm_loading_sum_gib": sum(loads) if loads else None,
        "vllm_loading_gib": loads,
        "gen_steady_median_s": safe_median(gen_vals),
        "gen_steady_normal_median_s": safe_median(gen_normal),
        "old_log_prob_steady_median_s": safe_median(step_vals("timing_s/old_log_prob")),
        "update_actor_steady_median_s": safe_median(step_vals("timing_s/update_actor")),
        "update_weights_steady_median_s": safe_median(step_vals("timing_s/update_weights")),
        "step_steady_median_s": safe_median(step_vals("timing_s/step")),
        "rollout_phase_peak_sum_max_gib": max(rollout_phase_sums) if rollout_phase_sums else None,
        "update_actor_phase_peak_sum_max_gib": max(actor_phase_sums) if actor_phase_sums else None,
        "bound_bytes_sum": bound_bytes,
        "copied_base_bytes_sum": copied_bytes,
        "binding_count": len(bindings),
        "base_audit_ok_count": len(re.findall(r"MEGATRON_BASE_AUDIT_OK", text)),
        "base_audit_fail_count": len(re.findall(r"MEGATRON_BASE_AUDIT_FAIL", text)),
        "content_audit_lines": len(re.findall(r"MEGATRON_BASE_CONTENT_AUDIT", text)),
        "rollout_sha256_joined_lines": summary.get("rollout", {}).get("sha256_joined_lines"),
        "exit_code": _exit_code(root, run),
    }


def _exit_code(root: Path, run: str):
    p = root / "results" / f"{run}.exit-code"
    if p.exists():
        try:
            return int(p.read_text().strip().split()[-1])
        except Exception:
            return p.read_text().strip()
    return None


def bootstrap_ci(vals, stat=statistics.median, n=BOOT, seed=SEED):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    if len(vals) == 1:
        return [vals[0], vals[0]]
    rng = random.Random(seed)
    out = []
    k = len(vals)
    for _ in range(n):
        sample = [vals[rng.randrange(k)] for _ in range(k)]
        out.append(stat(sample))
    out.sort()
    lo = out[int(0.025 * n)]
    hi = out[min(n - 1, int(0.975 * n))]
    return [lo, hi]


def summarize_arm(rows):
    vals_by_metric = {m: [r[m] for r in rows if r.get(m) is not None] for m in METRICS}
    out = {"n_runs": len(rows), "runs": rows, "metrics": {}}
    for m, vals in vals_by_metric.items():
        if not vals:
            out["metrics"][m] = None
            continue
        out["metrics"][m] = {
            "n": len(vals),
            "median": statistics.median(vals),
            "mean": statistics.mean(vals),
            "min": min(vals),
            "max": max(vals),
            "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "bootstrap_ci95": bootstrap_ci(vals),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, default=ROOT / "results/REVISION_5RUN_STATS.json")
    args = ap.parse_args()
    arms_out = {}
    arm_rows = {}
    for arm, runs in ARM_RUNS.items():
        rows = []
        for run in runs:
            p = args.root / "results" / f"{run}.summary.json"
            if not p.exists():
                continue
            data = json.loads(p.read_text())["runs"]
            if run not in data:
                continue
            rows.append(run_metrics(data[run], arm, args.root))
        arm_rows[arm] = rows
        arms_out[arm] = summarize_arm(rows)

    deltas = {}
    for name, a, b in DELTAS:
        ra, rb = arm_rows[a], arm_rows[b]
        if not ra or not rb:
            continue
        entry = {}
        for m in METRICS:
            va = [r[m] for r in ra if r.get(m) is not None]
            vb = [r[m] for r in rb if r.get(m) is not None]
            if not va or not vb:
                continue
            diff = statistics.median(va) - statistics.median(vb)
            # independent bootstrap of the difference of medians
            rng = random.Random(SEED)
            boots = []
            for _ in range(BOOT):
                sa = [va[rng.randrange(len(va))] for _ in range(len(va))]
                sb = [vb[rng.randrange(len(vb))] for _ in range(len(vb))]
                boots.append(statistics.median(sa) - statistics.median(sb))
            boots.sort()
            entry[m] = {
                "median_a": statistics.median(va),
                "median_b": statistics.median(vb),
                "median_diff_a_minus_b": diff,
                "bootstrap_ci95": [boots[int(0.025 * BOOT)], boots[min(BOOT - 1, int(0.975 * BOOT))]],
            }
        deltas[name] = {"a": a, "b": b, "metrics": entry}

    out = {
        "note": "Run-level statistics. coincident_peak_gib is the 8-second aligned three-node sum from summarize_perfmem.py; phase peaks are sums of per-node peaks within the phase window (not strictly simultaneous). Bootstrap CI uses 10,000 resamples with fixed seed.",
        "steady_steps": STEADY,
        "bootstrap_resamples": BOOT,
        "arms": arms_out,
        "deltas": deltas,
    }
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for arm, data in arms_out.items():
        m = data["metrics"]
        if m.get("coincident_peak_gib"):
            c = m["coincident_peak_gib"]
            inc = m.get("peak_increment_gib", {})
            print(f"{arm:24s} n={data['n_runs']} peak={c['median']:.2f} [{c['min']:.2f},{c['max']:.2f}] inc={inc.get('median', float('nan')):.2f} gen={m['gen_steady_median_s']['median']:.2f} step={m['step_steady_median_s']['median']:.2f}")
        else:
            print(f"{arm:24s} n={data['n_runs']}")


if __name__ == "__main__":
    main()
