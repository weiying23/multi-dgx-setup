#!/usr/bin/env python3
"""Validate the fixed-load A/B summary without assuming equal prompt lengths across steps."""

import json
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RUNS = json.loads((BASE / "results/fixed-ab-summary.json").read_text())
assert len(RUNS) == 3
assert all(run["succeeded"] and set(run["steps"]) == {"1", "2", "3", "4"} for run in RUNS)
for run in RUNS:
    config = run["config"]
    assert config["actor_rollout_ref.rollout.ignore_eos"] == "true"
    assert config["algorithm.filter_groups.enable"] == "false"
    assert config["actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory"] == "8589934592"
    assert set(run["vllm_available_kv_cache_gib"]) == {8.0}

tokens = [[metrics["perf/total_num_tokens"] for metrics in run["steps"].values()] for run in RUNS]
assert tokens[0] == tokens[1] == tokens[2], tokens
for run in RUNS:
    metrics = list(run["steps"].values())
    print(
        json.dumps(
            {
                "job_id": run["job_id"],
                "config": run["config"],
                "tokens_per_step": [m["perf/total_num_tokens"] for m in metrics],
                "mean_step_seconds": statistics.mean(m["timing_s/step"] for m in metrics),
                "steady_step_2_to_4_seconds": statistics.mean(m["timing_s/step"] for m in metrics[1:]),
                "mean_gen_seconds": statistics.mean(m["timing_s/gen"] for m in metrics),
                "mean_update_weights_seconds": statistics.mean(m["timing_s/update_weights"] for m in metrics),
                "vllm_model_weights_gib": run["vllm_model_weights_gib"],
                "vllm_kv_cache_gib": sorted(set(run["vllm_available_kv_cache_gib"])),
            },
            ensure_ascii=False,
        )
    )
print("Fixed-load validation passed; per-step token counts match across all three runs.")
