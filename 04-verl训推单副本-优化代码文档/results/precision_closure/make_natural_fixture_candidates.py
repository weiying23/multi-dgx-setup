#!/usr/bin/env python3
"""Tokenize candidate prompts for natural-response 27B teacher-forcing fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet")
    ap.add_argument("--model", default="/opt/models/Qwen3.8-27B-BF16-DEQUANT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-candidates", type=int, default=220)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    df = pd.read_parquet(args.source)
    candidates = []
    seen = set()
    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        messages = [dict(m) for m in list(row["prompt"])]
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids.input_ids
        prompt_ids = [int(x) for x in prompt_ids]
        if len(prompt_ids) > 256:
            continue
        key = tuple(prompt_ids)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "id": f"nat-row{row_idx:04d}",
                "source_row": row_idx,
                "source_id": str(row.get("extra_info", {}).get("id", "")),
                "data_source": str(row.get("data_source", "")),
                "ground_truth": str(row["reward_model"]["ground_truth"]),
                "prompt_ids": prompt_ids,
            }
        )
        if len(candidates) == args.num_candidates:
            break
    if len(candidates) < args.num_candidates:
        raise RuntimeError(f"Only found {len(candidates)} candidate prompts")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "precision-closure-natural-candidates-v1",
        "mode": "generate_fixture",
        "source": args.source,
        "model": args.model,
        "tokenizer": args.model,
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "num_candidates": len(candidates),
        "generation": {
            "max_tokens": 768,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "seed": 42,
            "ignore_eos": False,
            "stop_token_ids": [int(tokenizer.eos_token_id)],
            "concurrency": 12,
            "target_prompts": 58,
            "max_prompts": 108,
            "min_prompts": 50,
            "min_main_tokens": 1088,
            "min_response_length": 8,
            "main_logprob_threshold": -1.0,
        },
        "candidates": candidates,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} candidates={len(candidates)} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
