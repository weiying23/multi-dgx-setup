#!/usr/bin/env python3
"""Final 3B phase-C analysis (clean runs only; prompt-aware + pre-registered)."""
from __future__ import annotations
import glob, hashlib, json, re, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/shanhaizhibian/yw/learning/pp3-single-opt/results/precision_closure")
VALID = {
    "native": ["clos-3b-c-native-r1", "clos-3b-c-native-r2", "clos-3b-c-native-r3"],
    "shared": ["clos-3b-c-shared-r1", "clos-3b-c-shared-r2", "clos-3b-c-shared-r4"],
}
EXCLUDED = {"clos-3b-c-shared-r3": "worker death at teardown after scoring (strict rule excludes); replacement is shared-r4"}
PAT = re.compile(r"([A-Za-z0-9_./-]+):([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")

def read_flags(run):
    d = ROOT / "runs" / run
    return {
        "run": run,
        "render_exit_code": (d / "render.exit-code").read_text().strip() if (d / "render.exit-code").exists() else None,
        "exit_code": (d / "exit-code").read_text().strip() if (d / "exit-code").exists() else None,
        "worker_death": bool(re.search(r"died unexpectedly|Worker proc", (d / "run.log").read_text(errors="ignore"))),
        "error_count": (d / "run.log").read_text(errors="ignore").count("ERROR"),
    }

def parse_log(run):
    steps = {}
    for line in (ROOT / "runs" / run / "run.log").read_text(errors="ignore").splitlines():
        if "training/global_step:" not in line or "rollout_logprobs_diff_mean" not in line:
            continue
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
        vals = {k: float(v) for k, v in PAT.findall(clean)}
        if "training/global_step" in vals:
            steps[int(vals["training/global_step"])] = vals
    return steps

def load_dump(run):
    paths = sorted((ROOT / "runs" / run).glob("**/precision_dump/training_steps.jsonl"))
    rows_by_step = defaultdict(list)
    for line in paths[0].read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows_by_step[int(r["step"])].append(r)
    out = {}
    for step, rows in sorted(rows_by_step.items()):
        prompt_sha = hashlib.sha256(json.dumps(rows[0]["prompt_ids"], separators=(",", ":")).encode()).hexdigest()[:16]
        roll_means, old_means, abs_diffs = [], [], []
        for r in rows:
            m = [i for i, x in enumerate(r["response_mask"]) if x]
            if not m:
                continue
            roll = [r["rollout_log_probs"][i] for i in m]
            old = [r["old_log_probs"][i] for i in m]
            roll_means.append(sum(roll) / len(roll))
            old_means.append(sum(old) / len(old))
            abs_diffs.append(sum(abs(a - b) for a, b in zip(old, roll)) / len(old))
        out[str(step)] = {
            "prompt_sha256": prompt_sha,
            "num_sequences": len(rows),
            "mean_rollout_logprob": statistics.mean(roll_means),
            "mean_old_logprob": statistics.mean(old_means),
            "mean_abs_rollout_old_diff": statistics.mean(abs_diffs),
            "rewards": [max(r["rm_scores"]) if r["rm_scores"] else None for r in rows],
            "response_lengths": [sum(r["response_mask"]) for r in rows],
        }
    return out

def eval_metric(native_vals, shared_vals):
    nrange = max(native_vals) - min(native_vals)
    srange = max(shared_vals) - min(shared_vals)
    fluct = max(nrange, srange)
    diff = abs(statistics.mean(native_vals) - statistics.mean(shared_vals))
    return {
        "native_values": native_vals, "shared_values": shared_vals,
        "native_mean": statistics.mean(native_vals), "shared_mean": statistics.mean(shared_vals),
        "native_range": nrange, "shared_range": srange,
        "same_arm_fluctuation": fluct, "cross_arm_difference": diff,
        "passed": bool(diff <= fluct),
    }

audit = {r: read_flags(r) for arm in VALID.values() for r in arm}
audit.update({r: read_flags(r) for r in EXCLUDED})
logs = {arm: {r: parse_log(r) for r in runs} for arm, runs in VALID.items()}
dumps = {arm: {r: load_dump(r) for r in runs} for arm, runs in VALID.items()}

LOG_METRICS = [
    "training/rollout_logprobs_diff_mean",
    "training/rollout_logprobs_diff_max",
    "training/rollout_probs_diff_mean",
    "training/rollout_actor_probs_pearson_corr",
    "rollout_corr/training_log_ppl",
    "rollout_corr/rollout_log_ppl",
    "rollout_corr/log_ppl_abs_diff",
    "rollout_corr/log_ppl_diff",
    "actor/entropy",
    "critic/rewards/mean",
    "response_length/mean",
]
per_step_log = {}
for step in (1, 2):
    per_step_log[str(step)] = {
        m: eval_metric(
            [logs["native"][r][step][m] for r in VALID["native"]],
            [logs["shared"][r][step][m] for r in VALID["shared"]],
        )
        for m in LOG_METRICS
    }
# Also report per-step sample-level metrics from dumps
for step in (1, 2):
    for key in ("mean_rollout_logprob", "mean_old_logprob", "mean_abs_rollout_old_diff"):
        per_step_log[str(step)][f"dump/{key}"] = eval_metric(
            [dumps["native"][r][str(step)][key] for r in VALID["native"]],
            [dumps["shared"][r][str(step)][key] for r in VALID["shared"]],
        )

# Prompt-aware comparison for the prompt common to all 3 shared clean runs (824ca...)
prompt824 = {}
for arm in ("native", "shared"):
    obs = []
    for r in VALID[arm]:
        for step, d in dumps[arm][r].items():
            if d["prompt_sha256"].startswith("824ca505"):
                obs.append({"run": r, "step": step, **d, "log": logs[arm][r][int(step)]})
    prompt824[arm] = obs
# Native prompt 824 only r1/r2 step1 (r3 picked a different prompt); shared r1/r2/r4 step1 (and r4 step2)
prompt824_metrics = {}
for m in LOG_METRICS:
    nv = [o["log"][m] for o in prompt824["native"] if o["step"] == "1"]
    sv = [o["log"][m] for o in prompt824["shared"] if o["step"] == "1"]
    if nv and sv:
        prompt824_metrics[m] = eval_metric(nv, sv)

primary_fail = [k for k, v in per_step_log.items() if not (v["dump/mean_rollout_logprob"]["passed"] and v["dump/mean_old_logprob"]["passed"])]
log_fail_step1 = [m for m, v in per_step_log["1"].items() if not v["passed"]]
all_log_metrics_step1_pass = all(v["passed"] for k, v in per_step_log["1"].items() if k in LOG_METRICS)
prompt824_fail = [m for m, v in prompt824_metrics.items() if not v["passed"]]

out = {
    "valid_runs": VALID,
    "excluded_runs": EXCLUDED,
    "run_audit": audit,
    "pre_registered_criterion": "per-step abs(mean_native - mean_shared) <= max(range_native, range_shared) for both primary metrics (mean_rollout_logprob, mean_old_logprob) at every step",
    "pre_registered_primary_failed_steps": primary_fail,
    "per_step_log_and_dump_metrics": per_step_log,
    "prompt824_native_observations": [{"run": o["run"], "step": o["step"], "rewards": o["rewards"], "lengths": o["response_lengths"]} for o in prompt824["native"]],
    "prompt824_shared_observations": [{"run": o["run"], "step": o["step"], "rewards": o["rewards"], "lengths": o["response_lengths"]} for o in prompt824["shared"]],
    "prompt824_step1_metrics": prompt824_metrics,
    "prompt824_step1_failed_metrics": prompt824_fail,
    "all_logged_metrics_step1_pass": all_log_metrics_step1_pass,
    "phase_c_passed": bool(not primary_fail and all_log_metrics_step1_pass and not prompt824_fail),
    "notes": [
        "Default runs have SHUFFLE=true; prompt selection/order varied across runs (native-r3 step1 got another prompt; shared-r4 step2 repeated prompt 824ca...). Step-index comparison is partly confounded; prompt-824 comparison is provided separately.",
        "shared-r3 completed exit 0 but its log contains 'Worker proc VllmWorker-1 died unexpectedly' at teardown; strict rule excludes it; shared-r4 is the clean replacement.",
        "Primary pre-registered metrics are sample-level mean logprobs and are content-sensitive under non-deterministic sampling; logged precision discrepancy metrics are also reported.",
    ],
}
(ROOT / "ANALYSIS_3B_C.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: out[k] for k in ("valid_runs", "excluded_runs", "pre_registered_primary_failed_steps", "all_logged_metrics_step1_pass", "prompt824_step1_failed_metrics", "phase_c_passed")}, indent=2))
for step in ("1", "2"):
    print("STEP", step)
    for k in ("dump/mean_rollout_logprob", "dump/mean_old_logprob", "training/rollout_logprobs_diff_mean", "training/rollout_probs_diff_mean", "rollout_corr/log_ppl_abs_diff", "training/rollout_actor_probs_pearson_corr", "critic/rewards/mean", "response_length/mean"):
        v = per_step_log[step][k]
        print(" ", k, "diff", round(v["cross_arm_difference"], 7), "fluct", round(v["same_arm_fluctuation"], 7), "pass", v["passed"])
