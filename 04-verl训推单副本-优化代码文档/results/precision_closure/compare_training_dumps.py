#!/usr/bin/env python3
"""Compare 3B real-rollout training dumps (precision closure + parity dumps)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_training_rows(run_dir: Path) -> dict:
    path = run_dir / "precision_dump" / "training_steps.jsonl"
    if not path.exists():
        candidates = list(run_dir.glob("**/precision_dump/training_steps.jsonl"))
        if not candidates:
            raise FileNotFoundError(f"training_steps.jsonl not found under {run_dir}")
        path = candidates[0]
    groups = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompt_sha = hashlib.sha256(json.dumps(rec["prompt_ids"], separators=(",", ":")).encode()).hexdigest()
        groups.setdefault((int(rec["step"]), prompt_sha), []).append(rec)
    rows = {}
    # Trainer/agent completion order can vary between runs while the content is
    # identical. Align by prompt content + response identity, not sorted_index/uid.
    for (step, prompt_sha), group in groups.items():
        group.sort(key=lambda r: (r.get("token_sha256", ""), r.get("field_sha256", ""), json.dumps(r.get("response_ids", []), separators=(",", ":"))))
        for occurrence, rec in enumerate(group):
            key = (step, prompt_sha, rec.get("token_sha256"), occurrence)
            rows[key] = rec
    return rows


def load_parity(run_dir: Path) -> dict:
    out = {}
    for p in sorted(run_dir.glob("**/parity_dump/**/rank*.jsonl")):
        if "rank" not in p.name:
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            out[(int(rec["step"]), int(rec["rank"]))] = rec
    return out


def compare_field(a, b, field: str) -> dict:
    x = np.asarray(a[field], dtype=np.float64)
    y = np.asarray(b[field], dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_equal": False, "a_shape": list(x.shape), "b_shape": list(y.shape), "exact": False}
    if x.size == 0:
        return {"shape_equal": True, "exact": True, "max_abs_diff": 0.0, "n_nonzero_diff": 0}
    diff = np.abs(x - y)
    return {
        "shape_equal": True,
        "exact": bool(np.array_equal(x, y)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "n_nonzero_diff": int((diff != 0).sum()),
        "n_elements": int(x.size),
    }


def compare_runs(run_a: Path, run_b: Path) -> dict:
    ta = load_training_rows(run_a)
    tb = load_training_rows(run_b)
    keys = sorted(set(ta) & set(tb))
    missing_a = sorted(set(tb) - set(ta))
    missing_b = sorted(set(ta) - set(tb))
    comparisons = []
    all_exact = True
    for key in keys:
        a, b = ta[key], tb[key]
        rec = {
            "step": key[0],
            "prompt_sha256": key[1],
            "token_sha256": key[2],
            "occurrence": key[3],
            "uid_a": a.get("uid"),
            "uid_b": b.get("uid"),
            "prompt_equal": a["prompt_ids"] == b["prompt_ids"],
            "response_equal": a["response_ids"] == b["response_ids"],
            "token_sha_equal": a.get("token_sha256") == b.get("token_sha256"),
            "fields": {},
        }
        for field in (
            "response_mask",
            "rollout_log_probs",
            "old_log_probs",
            "training_log_probs",
            "rm_scores",
            "advantages",
            "returns",
        ):
            c = compare_field(a, b, field)
            rec["fields"][field] = c
            if not (c.get("shape_equal") and c.get("exact", False)):
                all_exact = False
        if not (rec["prompt_equal"] and rec["response_equal"] and rec["token_sha_equal"]):
            all_exact = False
        comparisons.append(rec)
    pa = load_parity(run_a)
    pb = load_parity(run_b)
    pkeys = sorted(set(pa) & set(pb))
    parity_cmp = []
    for key in pkeys:
        a, b = pa[key], pb[key]
        rec = {"step": key[0], "rank": key[1], "fields": {}}
        for field in ("grad", "adapter_before", "adapter_after", "optimizer_state_before", "optimizer_state_after"):
            va = a.get(field, {})
            vb = b.get(field, {})
            eq = va.get("sha256") == vb.get("sha256") and va.get("l2") == vb.get("l2")
            rec["fields"][f"{field}_sha256_equal"] = va.get("sha256") == vb.get("sha256")
            rec["fields"][f"{field}_l2_equal"] = va.get("l2") == vb.get("l2")
            rec["fields"][f"{field}_sha256_a"] = va.get("sha256")
            rec["fields"][f"{field}_sha256_b"] = vb.get("sha256")
            rec["fields"][f"{field}_l2_a"] = va.get("l2")
            rec["fields"][f"{field}_l2_b"] = vb.get("l2")
            if not eq:
                all_exact = False
        for field in ("adapter_delta", "optimizer_state_delta"):
            va = a.get(field, {})
            vb = b.get(field, {})
            rec["fields"][f"{field}_l2_equal"] = va.get("l2") == vb.get("l2")
            rec["fields"][f"{field}_max_abs_equal"] = va.get("max_abs") == vb.get("max_abs")
            rec["fields"][f"{field}_l2_a"] = va.get("l2")
            rec["fields"][f"{field}_l2_b"] = vb.get("l2")
            rec["fields"][f"{field}_max_abs_a"] = va.get("max_abs")
            rec["fields"][f"{field}_max_abs_b"] = vb.get("max_abs")
            if va.get("l2") != vb.get("l2") or va.get("max_abs") != vb.get("max_abs"):
                all_exact = False
        rec["all_equal"] = all(
            v for k, v in rec["fields"].items()
            if k.endswith("_equal") and not k.startswith("adapter_delta_") and not k.startswith("optimizer_state_delta_")
        ) if rec["fields"] else False
        parity_cmp.append(rec)
    training_exact = bool(comparisons) and all(
        rec["prompt_equal"]
        and rec["response_equal"]
        and rec["token_sha_equal"]
        and all(c.get("shape_equal", False) and c.get("exact", False) for c in rec["fields"].values())
        for rec in comparisons
    )
    parity_exact = bool(parity_cmp) and all(
        all(
            v
            for k, v in rec["fields"].items()
            if k.endswith("_equal") and not k.startswith("adapter_delta_") and not k.startswith("optimizer_state_delta_")
        )
        for rec in parity_cmp
    )
    all_exact = bool(training_exact and parity_exact and not missing_a and not missing_b)
    return {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "training_steps_common": len(keys),
        "training_missing_a": len(missing_a),
        "training_missing_b": len(missing_b),
        "parity_records_common": len(pkeys),
        "all_training_fields_exact": bool(training_exact),
        "all_parity_hashes_exact": bool(parity_exact),
        "all_exact": bool(all_exact),
        "training_comparisons": comparisons,
        "parity_comparisons": parity_cmp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = compare_runs(Path(args.run_a), Path(args.run_b))
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "run_a": res["run_a"],
        "run_b": res["run_b"],
        "training_steps_common": res["training_steps_common"],
        "parity_records_common": res["parity_records_common"],
        "all_training_fields_exact": res["all_training_fields_exact"],
        "all_parity_hashes_exact": res["all_parity_hashes_exact"],
        "all_exact": res["all_exact"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
