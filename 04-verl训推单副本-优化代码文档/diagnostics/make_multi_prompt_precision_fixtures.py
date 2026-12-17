#!/usr/bin/env python3
"""Build multi-prompt fixed-response fixtures for nonzero-advantage precision A/B."""
import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


def encode_response(tokenizer, answer: str, length: int, eos_id: int) -> list[int]:
    text = f"The final answer is \\boxed{{{answer}}}."
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > length:
        raise RuntimeError(f"response too long: {len(ids)} > {length}")
    return ids + [eos_id] * (length - len(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--response-length", type=int, default=64)
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--model", action="append", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.source).iloc[: args.num_prompts].copy().reset_index(drop=True)
    data_path = out / f"train-parity-{args.num_prompts}prompts.parquet"
    df.to_parquet(data_path, index=False)
    for item in args.model:
        label, path = item.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        eos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
        if eos is None:
            raise RuntimeError("no eos/pad token")
        steps = []
        for i, row in df.iterrows():
            gt = str(row["reward_model"]["ground_truth"])
            wrong = ["0", "1"]
            if gt in wrong:
                wrong = ["2", "3"]
            answers = [gt, wrong[0], wrong[1]]
            steps.append(
                {
                    "step": i + 1,
                    "ground_truth": gt,
                    "scores": [1.0, 0.0, 0.0],
                    "responses": [encode_response(tok, a, args.response_length, eos) for a in answers],
                    "texts": [f"The final answer is \\boxed{{{a}}}." for a in answers],
                }
            )
        payload = {"model_label": label, "length": args.response_length, "num_prompts": len(steps), "steps": steps}
        target = out / f"fixed-responses-multi-{label}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {target} prompts={len(steps)}")
    print(f"wrote {data_path}")


if __name__ == "__main__":
    main()
