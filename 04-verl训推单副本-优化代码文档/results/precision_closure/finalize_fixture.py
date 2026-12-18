#!/usr/bin/env python3
"""Validate a generated natural-response fixture and write the canonical fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    src = Path(args.input)
    payload = json.loads(src.read_text(encoding="utf-8"))
    errors = []
    eos = int(payload.get("eos_token_id"))
    threshold = float(payload.get("main_logprob_threshold", -1.0))
    prompts = payload.get("prompts", [])
    if payload.get("status") != "ok":
        errors.append(f"status={payload.get('status')!r}")
    if not (58 <= len(prompts) <= 108):
        errors.append(f"num_prompts={len(prompts)} outside [58,108]")
    total_main = 0
    total_all = 0
    for p in prompts:
        pid = p.get("id")
        resp = p.get("response_ids", [])
        lps = p.get("native_reference_logprobs", [])
        if len(resp) < 8:
            errors.append(f"{pid}: too_short len={len(resp)}")
        if not resp or resp[-1] != eos:
            errors.append(f"{pid}: response does not end with eos")
        if resp.count(eos) != 1:
            errors.append(f"{pid}: eos count={resp.count(eos)} != 1")
        if len(resp) != len(lps):
            errors.append(f"{pid}: response/logprob length mismatch {len(resp)} != {len(lps)}")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in lps):
            errors.append(f"{pid}: non-finite reference logprob")
        main_count = sum(1 for x in lps if x > threshold)
        if main_count < 1:
            errors.append(f"{pid}: main token count 0")
        if main_count != p.get("native_main_token_count"):
            errors.append(f"{pid}: recorded main count mismatch")
        total_main += main_count
        total_all += len(resp)
    if total_main < 1088:
        errors.append(f"main_set_token_count={total_main} < 1088")
    if total_main != payload.get("main_set_token_count"):
        errors.append(f"summary main_set_token_count mismatch {payload.get('main_set_token_count')} != {total_main}")
    if errors:
        print(json.dumps({"ok": False, "errors": errors[:50], "error_count": len(errors)}, ensure_ascii=False, indent=2))
        sys.exit(1)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(src.read_bytes())
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({
        "ok": True,
        "output": str(out),
        "sha256": sha,
        "num_prompts": len(prompts),
        "main_set_token_count": total_main,
        "all_response_token_count": total_all,
        "rejected_count": payload.get("rejected_count"),
        "rejected_reasons": {r: sum(1 for x in payload.get("rejected", []) if x.get("reason") == r) for r in sorted({x.get("reason") for x in payload.get("rejected", [])})},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
