#!/usr/bin/env python3
"""Summarize and compare strict precision A/B runs (native vLLM vs shared Megatron base)."""

import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+) - (.*)")
LOAD_RE = re.compile(r"Model loading took ([0-9.]+) GiB memory")
BIND_RE = re.compile(r"MEGATRON_META_BASE_BOUND (\{.*\})")
AUDIT_OK_RE = re.compile(r"MEGATRON_BASE_AUDIT_OK stage=([^\s]+) params=(\d+)")
AUDIT_BAD_RE = re.compile(r"MEGATRON_BASE_AUDIT_(?:FAIL|MISMATCH|ERROR)", re.IGNORECASE)

PRECISION_KEYS = [
    "actor/entropy",
    "actor/loss",
    "actor/pg_loss",
    "actor/grad_norm",
    "critic/rewards/mean",
    "critic/advantages/max",
    "critic/advantages/min",
    "response_length/mean",
    "response_length/max",
    "global_seqlen/minmax_diff",
    "rollout_corr/training_ppl",
    "rollout_corr/training_log_ppl",
    "rollout_corr/rollout_ppl",
    "rollout_corr/rollout_log_ppl",
    "rollout_corr/log_ppl_diff",
    "rollout_corr/log_ppl_abs_diff",
    "rollout_corr/log_ppl_diff_max",
    "rollout_corr/log_ppl_diff_min",
    "rollout_corr/ppl_ratio",
    "rollout_corr/kl",
    "rollout_corr/k3_kl",
    "rollout_corr/chi2_token",
    "rollout_corr/chi2_seq",
    "training/rollout_probs_diff_valid",
    "training/rollout_probs_diff_max",
    "training/rollout_probs_diff_mean",
    "training/rollout_probs_diff_std",
    "training/rollout_actor_probs_pearson_corr",
    "training/rollout_logprobs_diff_max",
    "training/rollout_logprobs_diff_mean",
    "training/rollout_logprobs_mismatch_count",
]


def parse_steps(text: str) -> dict:
    steps = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        parsed = {}
        for part in m.group(2).split(" - "):
            key, sep, value = part.rpartition(":")
            if not sep:
                continue
            try:
                parsed[key] = float(value)
            except ValueError:
                parsed[key] = value
        steps[int(m.group(1))] = parsed
    return steps


def analyze_run(root: Path, run: str) -> dict:
    log_path = root / "logs" / f"{run}.log"
    text = ANSI_RE.sub("", log_path.read_text(errors="replace"))
    exit_code_path = root / "results" / f"{run}.exit-code"
    exit_code = None
    if exit_code_path.exists():
        raw = exit_code_path.read_text().strip()
        exit_code = int(raw) if raw else None

    steps = parse_steps(text)
    bindings = []
    for line in text.splitlines():
        if "MEGATRON_META_BASE_BOUND" not in line:
            continue
        m = BIND_RE.search(line)
        if not m:
            continue
        try:
            rec = ast.literal_eval(m.group(1))
        except Exception:
            continue
        bindings.append(
            {
                "pp_rank": rec.get("pp_rank"),
                "bound_tensors": rec.get("bound_tensors"),
                "bound_unique_parameters": rec.get("bound_unique_parameters"),
                "bound_bytes": rec.get("bound_bytes"),
                "copied_base_bytes": rec.get("copied_base_bytes"),
            }
        )
    audit_ok = [(m.group(1), int(m.group(2))) for m in AUDIT_OK_RE.finditer(text)]
    audit_bad = len(AUDIT_BAD_RE.findall(text))

    nonfinite = []
    for step, metrics in steps.items():
        for k, v in metrics.items():
            if isinstance(v, float) and not math.isfinite(v):
                nonfinite.append({"step": step, "key": k, "value": v})
    for pat in (r"\bNaN\b", r"\bnan\b", r"(?<![A-Za-z])Inf(?:inity)?\b"):
        if re.search(pat, text):
            # Keep a lightweight signal; step metric nonfinite above is the primary check.
            nonfinite.append({"pattern": pat, "matches": len(re.findall(pat, text))})

    rollout_files = sorted(
        list((root / "output").glob(f"{run}-rollout/*.jsonl"))
        + list((root / "output").glob(f"{run}/rollout/*.jsonl")),
        key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**9, p.name),
    )
    records = []
    file_sha = {}
    for path in rollout_files:
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        records.extend(recs)
        joined = "\n".join(str(r.get("output", "")) for r in recs)
        file_sha[path.name] = hashlib.sha256(joined.encode()).hexdigest()
    outputs = [str(r.get("output", "")) for r in records]
    full_lines = []
    for r in records:
        full_lines.append(
            json.dumps(
                {
                    "input": r.get("input"),
                    "output": r.get("output"),
                    "gts": r.get("gts"),
                    "score": r.get("score"),
                    "step": r.get("step"),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    rollout = {
        "files": [str(p.relative_to(root)) for p in rollout_files],
        "file_sha256": file_sha,
        "records": len(records),
        "output_sha256": hashlib.sha256("\n".join(outputs).encode()).hexdigest() if outputs else None,
        "full_sha256": hashlib.sha256("\n".join(full_lines).encode()).hexdigest() if full_lines else None,
        "response_chars": [len(o) for o in outputs],
        "scores": [r.get("score") for r in records],
        "records_detail": records,
    }

    return {
        "run": run,
        "exit_code": exit_code,
        "steps": steps,
        "precision_metrics": {
            str(step): {k: metrics[k] for k in PRECISION_KEYS if k in metrics}
            for step, metrics in sorted(steps.items())
        },
        "model_loading_gib": [float(m.group(1)) for m in LOAD_RE.finditer(text)],
        "bindings": bindings,
        "audit_ok": audit_ok,
        "audit_bad_count": audit_bad,
        "nonfinite": nonfinite,
        "rollout": rollout,
    }


def compare_pair(native: dict, shared: dict) -> dict:
    n_steps = set(native["steps"])
    s_steps = set(shared["steps"])
    metric_diffs = []
    exact = 0
    for step in sorted(n_steps & s_steps):
        keys = set(native["steps"][step]) & set(shared["steps"][step])
        for key in sorted(keys):
            nv = native["steps"][step][key]
            sv = shared["steps"][step][key]
            if isinstance(nv, float) and isinstance(sv, float):
                diff = abs(nv - sv)
                if diff == 0.0:
                    exact += 1
                else:
                    metric_diffs.append(
                        {"step": step, "key": key, "native": nv, "shared": sv, "abs_diff": diff}
                    )
            elif nv != sv:
                metric_diffs.append(
                    {"step": step, "key": key, "native": nv, "shared": sv, "abs_diff": None}
                )
            else:
                exact += 1

    nr = native["rollout"]["records_detail"]
    sr = shared["rollout"]["records_detail"]
    rec_equal = None
    mismatches = []
    if len(nr) == len(sr):
        rec_equal = 0
        for i, (a, b) in enumerate(zip(nr, sr)):
            same = all(a.get(k) == b.get(k) for k in ("input", "output", "gts", "score", "step"))
            if same:
                rec_equal += 1
            else:
                mismatches.append(
                    {
                        "index": i,
                        "uid_native": a.get("uid"),
                        "uid_shared": b.get("uid"),
                        "output_equal": a.get("output") == b.get("output"),
                        "score_native": a.get("score"),
                        "score_shared": b.get("score"),
                    }
                )

    precision_diffs = []
    for step in sorted(n_steps & s_steps):
        for key in PRECISION_KEYS:
            nv = native["steps"][step].get(key)
            sv = shared["steps"][step].get(key)
            if isinstance(nv, (int, float)) and isinstance(sv, (int, float)):
                precision_diffs.append(
                    {
                        "step": step,
                        "key": key,
                        "native": nv,
                        "shared": sv,
                        "abs_diff": abs(nv - sv),
                    }
                )

    return {
        "steps_native": sorted(n_steps),
        "steps_shared": sorted(s_steps),
        "steps_equal": n_steps == s_steps,
        "metric_fields_equal": exact,
        "metric_diffs": sorted(metric_diffs, key=lambda x: (x["abs_diff"] is None, -(x["abs_diff"] or 0))),
        "rollout_records_equal": rec_equal,
        "rollout_record_mismatches": mismatches,
        "rollout_output_sha_equal": native["rollout"]["output_sha256"] == shared["rollout"]["output_sha256"],
        "rollout_full_sha_equal": native["rollout"]["full_sha256"] == shared["rollout"]["full_sha256"],
        "precision_metrics": precision_diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--shared", required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    native = analyze_run(args.root, args.native)
    shared = analyze_run(args.root, args.shared)
    result = {
        "native": native,
        "shared": shared,
        "comparison": compare_pair(native, shared),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n")

    cmp = result["comparison"]
    print(f"native={args.native} exit={native['exit_code']} steps={sorted(native['steps'])}")
    print(f"shared={args.shared} exit={shared['exit_code']} steps={sorted(shared['steps'])}")
    print(
        "rollout:",
        "records_equal=",
        cmp["rollout_records_equal"],
        "output_sha_equal=",
        cmp["rollout_output_sha_equal"],
        "full_sha_equal=",
        cmp["rollout_full_sha_equal"],
    )
    print("metric_fields_equal=", cmp["metric_fields_equal"], "metric_diffs=", len(cmp["metric_diffs"]))
    print("precision metrics:")
    for d in cmp["precision_metrics"]:
        if d["key"] in (
            "rollout_corr/training_ppl",
            "rollout_corr/training_log_ppl",
            "rollout_corr/rollout_log_ppl",
            "rollout_corr/log_ppl_abs_diff",
            "training/rollout_logprobs_diff_max",
            "training/rollout_logprobs_diff_mean",
            "training/rollout_logprobs_mismatch_count",
            "actor/entropy",
            "actor/grad_norm",
            "critic/rewards/mean",
    "critic/advantages/max",
    "critic/advantages/min",
            "response_length/mean",
        ):
            print(
                f"  step{d['step']} {d['key']}: native={d['native']:.12g} "
                f"shared={d['shared']:.12g} diff={d['abs_diff']:.3g}"
            )


if __name__ == "__main__":
    main()
