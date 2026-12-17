#!/usr/bin/env python3
"""Build small fixed-response fixtures for actor training parity A/B runs."""
import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


def build_fixed_responses(tokenizer, length: int) -> dict:
    answers = ["917", "0", "1"]
    sequences = []
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = tokenizer.pad_token_id
    if eos is None:
        raise RuntimeError("Tokenizer has neither eos nor pad token id")
    for answer in answers:
        text = f"The final answer is \\boxed{{{answer}}}."
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > length:
            raise RuntimeError(f"Fixed response too long: {len(ids)} > {length}")
        ids = ids + [eos] * (length - len(ids))
        sequences.append(ids)
    return {
        "length": length,
        "responses": sequences,
        "scores": [1.0, 0.0, 0.0],
        "texts": [f"The final answer is \\boxed{{{a}}}." for a in answers],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--response-length", type=int, default=64)
    parser.add_argument("--model", action="append", required=True, help="label=path")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.source)
    # Use one prompt with a short, unambiguous ground truth and create three rows
    # so a 3-step run has deterministic prompt ordering without relying on shuffle.
    row = df.iloc[[0]].copy()
    parity_df = pd.concat([row] * 3, ignore_index=True)
    parity_path = out / "train-parity-one-prompt-x3.parquet"
    parity_df.to_parquet(parity_path, index=False)
    for item in args.model:
        label, path = item.split("=", 1)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        payload = build_fixed_responses(tokenizer, args.response_length)
        payload["model_label"] = label
        payload["ground_truth"] = parity_df.iloc[0]["reward_model"]["ground_truth"]
        target = out / f"fixed-responses-{label}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {target} responses={len(payload['responses'])} len={payload['length']}")


if __name__ == "__main__":
    main()
