#!/usr/bin/env python3
"""Compute precision-closure teacher-forcing statistics per ACCEPTANCE.md."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SEED = 20261217
N_BOOT = 10000


def nearest_rank_p95(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    ordered = np.sort(values.astype(np.float64))
    rank = int(math.ceil(0.95 * ordered.size))
    return float(ordered[max(0, min(rank - 1, ordered.size - 1))])


def find_scores_file(run_dir: Path) -> Path:
    direct = run_dir / "fixture_scores.jsonl"
    if direct.exists():
        return direct
    candidates = sorted(run_dir.glob("from_node*/fixture_scores.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No fixture_scores.jsonl in {run_dir}")
    return candidates[0]


def load_fixture(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    prompts = payload["prompts"]
    return {
        "path": str(path),
        "prompts": prompts,
        "by_id": {p["id"]: p for p in prompts},
        "ids": [p["id"] for p in prompts],
        "threshold": float(payload.get("main_logprob_threshold", -1.0)),
    }


def load_run(run_dir: Path, fixture: dict) -> dict:
    meta = None
    rows = {}
    with open(find_scores_file(run_dir), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("kind") == "meta":
                meta = obj
            elif obj.get("kind") == "prompt":
                rows[obj["id"]] = obj
    if meta is None:
        raise ValueError(f"Missing meta line in {run_dir}")
    if len(rows) != len(fixture["prompts"]):
        raise ValueError(f"Prompt count mismatch in {run_dir}: {len(rows)} != {len(fixture['prompts'])}")
    by_id = {}
    for pid in fixture["ids"]:
        if pid not in rows:
            raise ValueError(f"Missing prompt {pid} in {run_dir}")
        fp = fixture["by_id"][pid]
        rr = rows[pid]
        if rr["prompt_ids"] != fp["prompt_ids"] or rr["response_ids"] != fp["response_ids"]:
            raise ValueError(f"Token sequence mismatch for {pid} in {run_dir}")
        lps = rr["response_logprobs"]
        if len(lps) != len(fp["response_ids"]):
            raise ValueError(f"Logprob length mismatch for {pid} in {run_dir}")
        if not all(np.isfinite(x) for x in lps):
            raise ValueError(f"Non-finite logprob for {pid} in {run_dir}")
        by_id[pid] = np.asarray(lps, dtype=np.float64)
    return {"run_dir": str(run_dir), "meta": meta, "logprobs": by_id, "rows": rows}


def check_run_failures(run_dir: Path) -> list[str]:
    errors = []
    for filename in ("render.exit-code", "exit-code"):
        path = run_dir / filename
        if not path.exists():
            errors.append(f"missing {filename}")
        else:
            text = path.read_text(encoding="utf-8").strip()
            if text != "0":
                errors.append(f"{filename}={text!r} (requires 0)")
    log = run_dir / "run.log"
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="replace")
        if "died unexpectedly" in text or "Worker proc" in text:
            errors.append("worker-death line present in run.log")
    else:
        errors.append("missing run.log")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--prefix", default="clos-27b-tf2-")
    ap.add_argument("--arms", default="n1,n2,n3,s")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fixture = load_fixture(Path(args.fixture))
    arms = [a.strip().lower() for a in args.arms.split(",")]
    fixture_ids = fixture["ids"]
    threshold = fixture["threshold"]
    # Build per-prompt token masks: main > -1, low <= -1, all natural.
    masks = {}
    for pid in fixture_ids:
        lps = np.asarray(fixture["by_id"][pid]["native_reference_logprobs"], dtype=np.float64)
        masks[pid] = {
            "main": lps > threshold,
            "low_probability": lps <= threshold,
            "all_natural": np.ones_like(lps, dtype=bool),
        }
    main_token_count = int(sum(int(masks[pid]["main"].sum()) for pid in fixture_ids))
    all_token_count = int(sum(int(masks[pid]["all_natural"].sum()) for pid in fixture_ids))

    runs = {}
    run_checks = {}
    for arm in arms:
        for rep in range(1, args.reps + 1):
            name = f"{args.prefix}{arm}-r{rep}"
            run_dir = Path(args.runs_dir) / name
            errors = check_run_failures(run_dir)
            run_checks[name] = {
                "run_dir": str(run_dir),
                "render_exit_code": (run_dir / "render.exit-code").read_text().strip() if (run_dir / "render.exit-code").exists() else None,
                "exit_code": (run_dir / "exit-code").read_text().strip() if (run_dir / "exit-code").exists() else None,
                "worker_death": bool(errors and any("worker-death" in e for e in errors)),
                "errors": errors,
            }
            if errors:
                raise RuntimeError(f"Run check failed for {name}: {errors}")
            runs[(arm, rep)] = load_run(run_dir, fixture)

    def pair_metrics(a: dict, b: dict, token_set: str) -> dict:
        per_prompt = []
        abs_all = []
        signed_all = []
        for pid in fixture_ids:
            mask = masks[pid][token_set]
            n = int(mask.sum())
            if n == 0:
                continue
            d = a["logprobs"][pid][mask] - b["logprobs"][pid][mask]
            absd = np.abs(d)
            per_prompt.append(
                {
                    "id": pid,
                    "n_tokens": n,
                    "mean_abs": float(absd.mean()),
                    "p95_abs": nearest_rank_p95(absd),
                    "signed_mean": float(d.mean()),
                }
            )
            abs_all.append(absd)
            signed_all.append(d)
        all_abs = np.concatenate(abs_all) if abs_all else np.array([], dtype=np.float64)
        all_signed = np.concatenate(signed_all) if signed_all else np.array([], dtype=np.float64)
        macro_mean = float(np.mean([x["mean_abs"] for x in per_prompt])) if per_prompt else float("nan")
        macro_p95 = float(np.mean([x["p95_abs"] for x in per_prompt])) if per_prompt else float("nan")
        signed_macro_mean = float(np.mean([x["signed_mean"] for x in per_prompt])) if per_prompt else float("nan")
        return {
            "per_prompt": per_prompt,
            "macro_mean": macro_mean,
            "macro_p95": macro_p95,
            "signed_macro_mean": signed_macro_mean,
            "pooled_mean": float(all_abs.mean()) if all_abs.size else float("nan"),
            "pooled_p95": nearest_rank_p95(all_abs),
            "pooled_signed_mean": float(all_signed.mean()) if all_signed.size else float("nan"),
            "n_tokens": int(all_abs.size),
            "n_prompts": len(per_prompt),
        }

    def bootstrap_ci(a: dict, b: dict, token_set: str) -> dict:
        rng = np.random.default_rng(SEED)
        prompt_signed = []
        prompt_means = []
        prompt_p95 = []
        for pid in fixture_ids:
            mask = masks[pid][token_set]
            if not mask.any():
                continue
            d = a["logprobs"][pid][mask] - b["logprobs"][pid][mask]
            prompt_signed.append(float(d.mean()))
            absd = np.abs(d)
            prompt_means.append(float(absd.mean()))
            prompt_p95.append(nearest_rank_p95(absd))
        signed_arr = np.asarray(prompt_signed, dtype=np.float64)
        n = signed_arr.size
        idx = rng.integers(0, n, size=(N_BOOT, n))
        boot = signed_arr[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        signs = np.concatenate(
            [np.sign((a["logprobs"][pid][masks[pid][token_set]] - b["logprobs"][pid][masks[pid][token_set]])) for pid in fixture_ids if masks[pid][token_set].any()]
        )
        nonzero = signs[signs != 0]
        n_pos = int((nonzero > 0).sum())
        n_neg = int((nonzero < 0).sum())
        try:
            from scipy.stats import binomtest

            sign_p = float(binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided").pvalue) if n_pos + n_neg > 0 else 1.0
        except Exception:
            sign_p = None
        return {
            "method": "prompt-cluster bootstrap, resample prompts, equal prompt weight",
            "seed": SEED,
            "n_boot": N_BOOT,
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "contains_zero": bool(lo <= 0.0 <= hi),
            "sign_test_p": sign_p,
            "positive_tokens": n_pos,
            "negative_tokens": n_neg,
            "zero_tokens": int(signs.size - nonzero.size),
        }

    same_arm_noise = {}
    for arm in arms:
        pairs = []
        for i in range(1, args.reps + 1):
            for j in range(i + 1, args.reps + 1):
                pm = pair_metrics(runs[(arm, i)], runs[(arm, j)], "main")
                pairs.append({"pair": f"r{i}-r{j}", "macro_mean": pm["macro_mean"], "macro_p95": pm["macro_p95"], "pooled_mean": pm["pooled_mean"], "pooled_p95": pm["pooled_p95"]})
        same_arm_noise[arm] = {
            "pairs": pairs,
            "noise_mean": max(p["macro_mean"] for p in pairs),
            "noise_p95": max(p["macro_p95"] for p in pairs),
            "noise_pooled_mean": max(p["pooled_mean"] for p in pairs),
            "noise_pooled_p95": max(p["pooled_p95"] for p in pairs),
        }

    # Cross-arm diagnostics: use repetition-matched pairs (r1-r1, r2-r2, r3-r3)
    # with worst case for acceptance summaries; also report all 9 pairings in diagnostics.
    comparisons = {}
    comp_defs = [("N1-N2", "n1", "n2"), ("N2-N3", "n2", "n3"), ("N3-S", "n3", "s"), ("N1-S", "n1", "s")]
    for label, arm_a, arm_b in comp_defs:
        if arm_a not in arms or arm_b not in arms:
            continue
        paired_metrics = []
        for rep in range(1, args.reps + 1):
            a = runs[(arm_a, rep)]
            b = runs[(arm_b, rep)]
            main = pair_metrics(a, b, "main")
            paired_metrics.append(
                {
                    "pair": f"r{rep}-r{rep}",
                    "macro_mean": main["macro_mean"],
                    "macro_p95": main["macro_p95"],
                    "signed_macro_mean": main["signed_macro_mean"],
                    "pooled_mean": main["pooled_mean"],
                    "pooled_p95": main["pooled_p95"],
                    "pooled_signed_mean": main["pooled_signed_mean"],
                    "per_prompt": main["per_prompt"],
                    "bootstrap": bootstrap_ci(a, b, "main"),
                }
            )
        # Aggregate signed macro mean across matched pairs for CI/mean reporting.
        prompt_signed_avg = {}
        prompt_abs_lists = {}
        for pid in fixture_ids:
            mask = masks[pid]["main"]
            if not mask.any():
                continue
            d_pairs = [runs[(arm_a, r)]["logprobs"][pid][mask] - runs[(arm_b, r)]["logprobs"][pid][mask] for r in range(1, args.reps + 1)]
            prompt_signed_avg[pid] = float(np.mean([d.mean() for d in d_pairs]))
            # per-prompt mean/p95 across matched pairs, compute per pair then average
            prompt_abs_lists[pid] = [np.abs(d) for d in d_pairs]
        # Bootstrap over prompt-level averaged signed means
        rng = np.random.default_rng(SEED)
        signed_arr = np.array([prompt_signed_avg[pid] for pid in fixture_ids if pid in prompt_signed_avg], dtype=np.float64)
        n = signed_arr.size
        idx = rng.integers(0, n, size=(N_BOOT, n))
        boot = signed_arr[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        # sign test over token-level diffs across matched pairs (flattened)
        signs = []
        for pid in fixture_ids:
            mask = masks[pid]["main"]
            if not mask.any():
                continue
            for r in range(1, args.reps + 1):
                d = runs[(arm_a, r)]["logprobs"][pid][mask] - runs[(arm_b, r)]["logprobs"][pid][mask]
                signs.append(np.sign(d))
        signs = np.concatenate(signs) if signs else np.array([])
        nonzero = signs[signs != 0]
        n_pos = int((nonzero > 0).sum())
        n_neg = int((nonzero < 0).sum())
        try:
            from scipy.stats import binomtest

            sign_p = float(binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided").pvalue) if n_pos + n_neg > 0 else 1.0
        except Exception:
            sign_p = None
        # macro mean/p95 aggregated across matched pairs (average of per-pair metrics),
        # and worst-case across matched pairs.
        avg_macro_mean = float(np.mean([p["macro_mean"] for p in paired_metrics]))
        avg_macro_p95 = float(np.mean([p["macro_p95"] for p in paired_metrics]))
        worst_macro_mean = max(p["macro_mean"] for p in paired_metrics)
        worst_macro_p95 = max(p["macro_p95"] for p in paired_metrics)
        comp = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "paired_metrics": paired_metrics,
            "avg_macro_mean": avg_macro_mean,
            "avg_macro_p95": avg_macro_p95,
            "worst_macro_mean": worst_macro_mean,
            "worst_macro_p95": worst_macro_p95,
            "signed_macro_mean_avg": float(np.mean([p["signed_macro_mean"] for p in paired_metrics])),
            "bootstrap_avg_prompt_signed": {
                "method": "prompt-cluster bootstrap on per-prompt signed mean averaged over matched repeats",
                "seed": SEED,
                "n_boot": N_BOOT,
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "contains_zero": bool(lo <= 0.0 <= hi),
            },
            "sign_test_p": sign_p,
            "positive_tokens": n_pos,
            "negative_tokens": n_neg,
            "zero_tokens": int(signs.size - nonzero.size),
        }
        # secondary token sets
        for token_set in ("all_natural", "low_probability"):
            if token_set == "low_probability":
                sec = pair_metrics(runs[(arm_a, 1)], runs[(arm_b, 1)], token_set)
                # Compute matched average for all 3 pairs too
                sec_pairs = [pair_metrics(runs[(arm_a, r)], runs[(arm_b, r)], token_set) for r in range(1, args.reps + 1)]
                comp[token_set] = {
                    "macro_mean_avg": float(np.mean([x["macro_mean"] for x in sec_pairs])),
                    "macro_p95_avg": float(np.mean([x["macro_p95"] for x in sec_pairs])),
                    "pooled_mean_avg": float(np.mean([x["pooled_mean"] for x in sec_pairs])),
                    "pooled_p95_avg": float(np.mean([x["pooled_p95"] for x in sec_pairs])),
                    "n_tokens": sec["n_tokens"],
                    "n_prompts": sec["n_prompts"],
                }
            else:
                sec_pairs = [pair_metrics(runs[(arm_a, r)], runs[(arm_b, r)], token_set) for r in range(1, args.reps + 1)]
                comp[token_set] = {
                    "macro_mean_avg": float(np.mean([x["macro_mean"] for x in sec_pairs])),
                    "macro_p95_avg": float(np.mean([x["macro_p95"] for x in sec_pairs])),
                    "pooled_mean_avg": float(np.mean([x["pooled_mean"] for x in sec_pairs])),
                    "pooled_p95_avg": float(np.mean([x["pooled_p95"] for x in sec_pairs])),
                    "n_tokens": sec_pairs[0]["n_tokens"],
                    "n_prompts": sec_pairs[0]["n_prompts"],
                }
        comparisons[label] = comp

    acceptance = None
    if "n3" in arms and "s" in arms and "N3-S" in comparisons:
        bound_mean = max(same_arm_noise["n3"]["noise_mean"], same_arm_noise["s"]["noise_mean"])
        bound_p95 = max(same_arm_noise["n3"]["noise_p95"], same_arm_noise["s"]["noise_p95"])
        comp = comparisons["N3-S"]
        cond_mean = comp["worst_macro_mean"] <= bound_mean
        cond_p95 = comp["worst_macro_p95"] <= bound_p95
        cond_ci = comp["bootstrap_avg_prompt_signed"]["contains_zero"]
        cond_tokens = main_token_count >= 1088
        cond_runs = all(not rc["errors"] for rc in run_checks.values())
        acceptance = {
            "bound_mean": bound_mean,
            "bound_p95": bound_p95,
            "n3_minus_s_worst_macro_mean": comp["worst_macro_mean"],
            "n3_minus_s_worst_macro_p95": comp["worst_macro_p95"],
            "n3_minus_s_avg_macro_mean": comp["avg_macro_mean"],
            "n3_minus_s_avg_macro_p95": comp["avg_macro_p95"],
            "condition_mean_le_bound": cond_mean,
            "condition_p95_le_bound": cond_p95,
            "condition_ci_contains_zero": cond_ci,
            "condition_main_tokens_ge_1088": cond_tokens,
            "condition_all_runs_clean": cond_runs,
            "passed": bool(cond_mean and cond_p95 and cond_ci and cond_tokens and cond_runs),
        }

    summary = {
        "fixture": fixture["path"],
        "main_logprob_threshold": threshold,
        "num_prompts": len(fixture_ids),
        "main_set_token_count": main_token_count,
        "all_response_token_count": all_token_count,
        "low_probability_token_count": all_token_count - main_token_count,
        "run_checks": run_checks,
        "same_arm_noise": same_arm_noise,
        "comparisons": comparisons,
        "acceptance": acceptance,
        "notes": "Acceptance uses prompt-equal-weight macro mean/p95; cross-arm primary uses repetition-matched pairs (r1-r1, r2-r2, r3-r3) worst case; pooled reported for information only.",
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "num_prompts": summary["num_prompts"],
        "main_set_token_count": main_token_count,
        "all_response_token_count": all_token_count,
        "same_arm_noise": {k: {"noise_mean": v["noise_mean"], "noise_p95": v["noise_p95"]} for k, v in same_arm_noise.items()},
        "comparisons": {k: {"avg_macro_mean": v["avg_macro_mean"], "avg_macro_p95": v["avg_macro_p95"], "worst_macro_mean": v["worst_macro_mean"], "worst_macro_p95": v["worst_macro_p95"], "ci95": v["bootstrap_avg_prompt_signed"], "sign_test_p": v["sign_test_p"]} for k, v in comparisons.items()},
        "acceptance": acceptance,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
