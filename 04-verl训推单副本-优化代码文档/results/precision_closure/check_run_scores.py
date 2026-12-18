#!/usr/bin/env python3
"""Validate one teacher-forcing run's exit codes, worker-death logs, tokens, and finiteness."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def find_scores(run_dir: Path) -> Path:
    direct = run_dir / "fixture_scores.jsonl"
    if direct.exists():
        return direct
    candidates = sorted(run_dir.glob("from_node*/fixture_scores.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No fixture_scores.jsonl in {run_dir}")
    return candidates[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    errors = []
    for name in ("render.exit-code", "exit-code"):
        p = run_dir / name
        if not p.exists():
            errors.append(f"missing {name}")
        elif p.read_text().strip() != "0":
            errors.append(f"{name}={p.read_text().strip()!r}")
    log = run_dir / "run.log"
    if not log.exists():
        errors.append("missing run.log")
    else:
        text = log.read_text(encoding="utf-8", errors="replace")
        if "died unexpectedly" in text or "Worker proc" in text:
            errors.append("worker-death log line present")
    try:
        scores_path = find_scores(run_dir)
        meta = None
        rows = {}
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("kind") == "meta":
                meta = obj
            elif obj.get("kind") == "prompt":
                rows[obj["id"]] = obj
        if meta is None:
            errors.append("missing meta")
        if len(rows) != len(fixture["prompts"]):
            errors.append(f"prompt count {len(rows)} != {len(fixture['prompts'])}")
        for fp in fixture["prompts"]:
            pid = fp["id"]
            rr = rows.get(pid)
            if rr is None:
                errors.append(f"missing prompt {pid}")
                continue
            if rr["prompt_ids"] != fp["prompt_ids"] or rr["response_ids"] != fp["response_ids"]:
                errors.append(f"token mismatch {pid}")
            if len(rr["response_logprobs"]) != len(fp["response_ids"]):
                errors.append(f"logprob length mismatch {pid}")
            if not all(math.isfinite(x) for x in rr["response_logprobs"]):
                errors.append(f"non-finite logprob {pid}")
    except Exception as exc:
        errors.append(f"scores error: {type(exc).__name__}: {exc}")
    if errors:
        print(json.dumps({"run_dir": str(run_dir), "ok": False, "errors": errors}, ensure_ascii=False))
        sys.exit(1)
    print(json.dumps({"run_dir": str(run_dir), "ok": True, "errors": []}, ensure_ascii=False))


if __name__ == "__main__":
    main()
