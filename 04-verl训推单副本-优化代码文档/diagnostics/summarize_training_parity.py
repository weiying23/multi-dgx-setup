#!/usr/bin/env python3
"""Summarize training parity dumps (grad/adapter/optimizer) and step logs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+) - (.*)")
KEYS = [
    "actor/loss",
    "actor/pg_loss",
    "actor/grad_norm",
    "actor/entropy",
    "critic/rewards/mean",
    "critic/rewards/max",
    "critic/rewards/min",
    "critic/advantages/max",
    "critic/advantages/min",
    "response_length/mean",
    "global_seqlen/mean",
]
GROUPS = {
    "3b_one_prompt_3step": {
        "native_official_gqa": "parity-3b-native-20261217-a",
        "native_contiguous": "parity-3b-native-contig-20261217-a",
        "shared": "parity-3b-shared-20261217-a",
    },
    "27b_one_prompt_3step": {
        "native_contiguous": "parity-27b-native-contig-20261217-a",
        "shared": "parity-27b-shared-20261217-a",
        "native_contiguous_delta": "parity-27b-native-contig-delta-20261217-a",
        "shared_delta": "parity-27b-shared-delta-20261217-a",
    },
    "3b_multi_prompt_4step": {
        "native_contiguous": "prec-3b-multiprompt-native-contig-20261217-a",
        "shared": "prec-3b-multiprompt-shared-20261217-a",
    },
    "27b_multi_prompt_4step": {
        "native_contiguous": "prec-27b-multiprompt-native-contig-20261217-a",
        "shared": "prec-27b-multiprompt-shared-20261217-a",
    },
}
PAIRWISE = [
    ("3b_one_prompt_3step", "native_contiguous", "shared"),
    ("3b_one_prompt_3step", "native_official_gqa", "shared"),
    ("27b_one_prompt_3step", "native_contiguous", "shared"),
    ("27b_one_prompt_3step", "native_contiguous_delta", "shared_delta"),
    ("3b_multi_prompt_4step", "native_contiguous", "shared"),
    ("27b_multi_prompt_4step", "native_contiguous", "shared"),
]


def parse_log(root: Path, run: str) -> dict:
    p = root / "logs" / f"{run}.log"
    if not p.exists():
        return {}
    text = ANSI_RE.sub("", p.read_text(errors="replace"))
    steps = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        vals = {}
        for part in m.group(2).split(" - "):
            k, sep, v = part.rpartition(":")
            if sep and k in KEYS:
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
        steps[str(step)] = vals
    return {
        "steps": steps,
        "fixed_response_lines": len(re.findall(r"TRAIN_PARITY_FIXED_RESPONSES applied", text)),
        "content_audit_lines": len(re.findall(r"MEGATRON_BASE_CONTENT_AUDIT", text)),
        "base_audit_ok": len(re.findall(r"MEGATRON_BASE_AUDIT_OK", text)),
        "base_audit_fail": len(re.findall(r"MEGATRON_BASE_AUDIT_FAIL", text)),
        "exit_code": (root / "results" / f"{run}.exit-code").read_text().strip() if (root / "results" / f"{run}.exit-code").exists() else None,
    }


def load_dump(root: Path, run: str) -> dict:
    d = root / "results" / "train_parity" / run
    out = {}
    if not d.exists():
        return out
    for p in sorted(d.glob("rank*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            out.setdefault(str(rec["step"]), {})[str(rec["rank"])] = rec
    return out


def compare_records(a: dict, b: dict) -> dict:
    res = {}
    def same(path):
        x, y = a, b
        for k in path:
            if isinstance(x, dict) and isinstance(y, dict):
                x = x.get(k); y = y.get(k)
            else:
                return False
        return x == y
    for field in ["grad", "adapter_before", "adapter_after", "optimizer_state_before", "optimizer_state_after"]:
        res[f"{field}_sha256_equal"] = same([field, "sha256"])
        res[f"{field}_l2_equal"] = same([field, "l2"])
        res[f"{field}_sha256_a"] = a.get(field, {}).get("sha256")
        res[f"{field}_sha256_b"] = b.get(field, {}).get("sha256")
    for field in ["adapter_delta", "optimizer_state_delta"]:
        res[f"{field}_available_a"] = bool(a.get(field, {}).get("available"))
        res[f"{field}_available_b"] = bool(b.get(field, {}).get("available"))
        res[f"{field}_l2_equal"] = a.get(field, {}).get("l2") == b.get(field, {}).get("l2")
        res[f"{field}_max_abs_equal"] = a.get(field, {}).get("max_abs") == b.get(field, {}).get("max_abs")
        res[f"{field}_a"] = a.get(field)
        res[f"{field}_b"] = b.get(field)
    res["grad_norm_returned_equal"] = a.get("grad_norm_returned") == b.get("grad_norm_returned")
    res["update_successful_equal"] = a.get("update_successful") == b.get("update_successful")
    res["all_hashes_equal"] = all(res[f"{f}_sha256_equal"] for f in ["grad", "adapter_before", "adapter_after", "optimizer_state_before", "optimizer_state_after"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, default=ROOT / "results/TRAIN_PARITY_3B_27B.summary.json")
    args = ap.parse_args()
    out = {"groups": {}, "pairwise": {}}
    dumps = {}
    logs = {}
    for group, arms in GROUPS.items():
        gout = {}
        for label, run in arms.items():
            dump = load_dump(args.root, run)
            log = parse_log(args.root, run)
            dumps[(group, label)] = dump
            logs[(group, label)] = log
            gout[label] = {
                "run": run,
                "dump_present": bool(dump),
                "steps": sorted(int(s) for s in dump),
                "ranks": sorted({r for s in dump.values() for r in s}),
                "log": log,
                "step_records": dump,
            }
        out["groups"][group] = gout
    for group, a, b in PAIRWISE:
        da, db = dumps[(group, a)], dumps[(group, b)]
        la, lb = logs[(group, a)], logs[(group, b)]
        if not da or not db:
            continue
        per_step = {}
        all_equal = True
        for step in sorted(set(da) & set(db), key=int):
            step_res = {}
            for rank in sorted(set(da[step]) & set(db[step])):
                c = compare_records(da[step][rank], db[step][rank])
                step_res[rank] = c
                all_equal = all_equal and c["all_hashes_equal"]
            per_step[step] = step_res
        log_steps = {}
        for step in sorted(set(la.get("steps", {})) & set(lb.get("steps", {})), key=int):
            log_steps[step] = {}
            for k in KEYS:
                va = la["steps"][step].get(k); vb = lb["steps"][step].get(k)
                if va is not None or vb is not None:
                    log_steps[step][k] = {"a": va, "b": vb, "equal": va == vb}
        out["pairwise"][f"{group}:{a}_vs_{b}"] = {
            "a_run": GROUPS[group][a],
            "b_run": GROUPS[group][b],
            "steps": per_step,
            "all_dump_hashes_equal": all_equal,
            "log_steps": log_steps,
        }
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for key, p in out["pairwise"].items():
        print(key, "all_dump_hashes_equal=", p["all_dump_hashes_equal"], "steps=", sorted(p["steps"]))
    for group, arms in out["groups"].items():
        for label, d in arms.items():
            print(group, label, "dump_present=", d["dump_present"], "steps=", d["steps"])


if __name__ == "__main__":
    main()
