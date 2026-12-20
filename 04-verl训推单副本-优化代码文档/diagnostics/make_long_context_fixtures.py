#!/usr/bin/env python3
"""Build synthetic long-context fixtures for the 122B 1k-4k gate from the 1410-question pool.

Method (agreed with the user): each prompt = short system instruction + N filler questions from the
pool ("reading material, do not answer") + one target question with its rule-based ground truth.
Only the target question is scored. These fixtures exercise long-sequence mechanics (GDN/THD
handling, memory, real EOS); they are not a realistic task distribution.

Output schema matches the existing verl fixtures:
  data_source, prompt (chat messages), ability, reward_model{style, ground_truth}, extra_info
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

SYSTEM = (
    "解下面的数学题。请逐步推理，写出关键计算过程，最终答案写入 \\boxed{} 中。"
    "答案若为分数，用最简分数 a/b 表示；若为整数或小数，直接写出。"
)
FILLER_HEAD = "下面是一些与本题无关的题目，仅作为阅读材料，不需要解答：\n\n"
TARGET_HEAD = "\n\n请只解答下面这道题：\n\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet")
    ap.add_argument("--tokenizer", default="/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompts-per-fixture", type=int, default=4)
    ap.add_argument("--max-tokens-per-tier", type=int, nargs="+", default=[1024, 2048, 4096])
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    pool = pd.read_parquet(args.pool)
    questions = [next(m["content"] for m in msgs if m["role"] == "user") for msgs in pool["prompt"]]
    truths = [r["ground_truth"] for r in pool["reward_model"]]
    ids = [e["id"] for e in pool["extra_info"]]

    def count(messages):
        # tokenize=True returns a mapping in transformers 5.x, so render first and count explicitly.
        text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    base_tokens = count([{"role": "system", "content": SYSTEM}, {"role": "user", "content": ""}])
    # Token cost of one filler line, measured once per question; the exact prompt is counted at the end.
    line_tokens = [len(tok(f"{q}\n", add_special_tokens=False)["input_ids"]) for q in questions]
    target_tokens = [len(tok(q, add_special_tokens=False)["input_ids"]) for q in questions]

    def build(target_index, budget):
        """Longest filler list that keeps the rendered prompt within `budget` tokens."""
        n, est = 0, base_tokens + 8
        while est + line_tokens[(target_index + 1 + n) % len(questions)] + target_tokens[target_index] <= budget:
            est += line_tokens[(target_index + 1 + n) % len(questions)]
            n += 1
        filler_ids = [ids[(target_index + 1 + k) % len(ids)] for k in range(n)]

        def render(count_):
            body = "".join(f"{questions[(target_index + 1 + k) % len(questions)]}\n" for k in range(count_))
            return [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": FILLER_HEAD + body + TARGET_HEAD + questions[target_index]},
            ]

        tokens = count(render(n))
        while tokens > budget and n > 0:
            n -= 1
            filler_ids.pop()
            tokens = count(render(n))
        return render(n), tokens, n, filler_ids

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"method": "filler_questions_then_target", "pool": args.pool, "pool_sha256": sha256(Path(args.pool)),
               "pool_rows": int(len(pool)), "empty_chat_tokens": base_tokens, "fixtures": []}

    plans = [(f"longctx-{t // 1024}k", [t] * args.prompts_per_fixture) for t in args.max_tokens_per_tier]
    mixed = args.max_tokens_per_tier[: args.prompts_per_fixture]
    plans.append(("longctx-mixed", (mixed * args.prompts_per_fixture)[: args.prompts_per_fixture]))

    for name, budgets in plans:
        recs = []
        for target_index, budget in enumerate(budgets):
            msgs, tokens, n_fill, filler_ids = build(target_index, budget)
            recs.append(
                {
                    "data_source": "q38/arithmetic-longctx",
                    "prompt": msgs,
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": truths[target_index]},
                    "extra_info": {
                        "split": "train",
                        "index": target_index,
                        "id": ids[target_index],
                        "synthetic": "long_context_filler",
                        "budget_prompt_tokens": budget,
                        "prompt_tokens": tokens,
                        "filler_questions": n_fill,
                        "filler_ids": filler_ids,
                    },
                }
            )
        df = pd.DataFrame(recs)
        path = out_dir / f"{name}-4prompts.parquet"
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
        df.to_parquet(path, index=False)
        entry = {
            "name": name,
            "path": str(path),
            "sha256": sha256(path),
            "rows": int(len(df)),
            "budget_prompt_tokens": budgets,
            "prompt_tokens": [r["extra_info"]["prompt_tokens"] for r in recs],
            "filler_questions": [r["extra_info"]["filler_questions"] for r in recs],
            "max_prompt_tokens": max(r["extra_info"]["prompt_tokens"] for r in recs),
            "ground_truth": [r["reward_model"]["ground_truth"] for r in recs],
        }
        summary["fixtures"].append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    (out_dir / "LONGCTX_FIXTURES_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
