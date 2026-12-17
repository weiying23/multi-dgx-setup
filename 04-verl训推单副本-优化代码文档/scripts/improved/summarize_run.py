#!/usr/bin/env python3
"""Extract reproducible correctness, timing, and memory facts from one experiment log."""

import argparse
import json
import re
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+) - (.*)")
UPDATE_RE = re.compile(r"update_weights done, time cost: ([0-9.]+)s")
WEIGHTS_RE = re.compile(r"Model loading took ([0-9.]+) GiB memory")
KV_CACHE_RE = re.compile(r"(?:Available KV cache memory: |reserved )([0-9.]+) GiB")

SELECTED_METRICS = {
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/update_actor",
    "timing_s/update_weights",
    "timing_s/save_checkpoint",
    "timing_s/step",
    "perf/throughput",
    "perf/total_num_tokens",
    "actor/perf/max_memory_allocated_gb",
    "actor/perf/max_memory_reserved_gb",
    "actor/perf/cpu_memory_used_gb",
    "training/rollout_probs_diff_max",
    "training/rollout_probs_diff_mean",
    "rollout_corr/log_ppl_diff_max",
    "actor/grad_norm",
}


def parse_metric_parts(parts: list[str]) -> dict[str, float]:
    result = {}
    for part in parts:
        key, separator, value = part.rpartition(":")
        if not separator or key not in SELECTED_METRICS:
            continue
        try:
            result[key] = float(value)
        except ValueError:
            pass
    return result


def summarize(path: Path) -> dict:
    text = ANSI_RE.sub("", path.read_text(errors="replace"))
    steps = {}
    for line in text.splitlines():
        match = STEP_RE.search(line)
        if match:
            step = int(match.group(1))
            steps[step] = {**steps.get(step, {}), **parse_metric_parts(match.group(2).split(" - "))}

    job_match = re.search(r"Job '([^']+)' submitted successfully", text)
    entrypoint_match = re.search(r"Running entrypoint for job [^:]+: (.*)", text)
    entrypoint = entrypoint_match.group(1) if entrypoint_match else ""
    config = {}
    for name in (
        "actor_rollout_ref.rollout.pipeline_model_parallel_size",
        "actor_rollout_ref.rollout.agent.num_workers",
        "actor_rollout_ref.actor.megatron.param_offload",
        "actor_rollout_ref.actor.megatron.optimizer_offload",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory",
        "actor_rollout_ref.rollout.ignore_eos",
        "algorithm.filter_groups.enable",
    ):
        match = re.search(rf"(?:^|\s)\+?{re.escape(name)}=([^\s]+)", entrypoint)
        if match:
            config[name] = match.group(1)

    weights_by_pp = {}
    for line in text.splitlines():
        match = re.search(r"Worker_PP(\d+).*Model loading took ([0-9.]+) GiB memory", line)
        if match:
            weights_by_pp[match.group(1)] = float(match.group(2))

    return {
        "log": str(path),
        "job_id": job_match.group(1) if job_match else None,
        "succeeded": bool(re.search(r"Job '[^']+' succeeded", text)),
        "failed": bool(re.search(r"Job '[^']+' failed", text)),
        "config": config,
        "steps": {str(step): metrics for step, metrics in sorted(steps.items())},
        "update_weights_seconds": [float(value) for value in UPDATE_RE.findall(text)],
        "vllm_model_weights_gib": [float(value) for value in WEIGHTS_RE.findall(text)],
        "vllm_model_weights_by_pp_gib": weights_by_pp,
        "vllm_available_kv_cache_gib": [float(value) for value in KV_CACHE_RE.findall(text)],
        "lora_loaded_tensor_counts": [
            int(value) for value in re.findall(r"vLLM load weights, loaded_params: (\d+)(?:\s|$)", text)
        ],
        "error_lines": [
            line[:2000]
            for line in text.splitlines()
            if "Traceback (most recent call last)" in line or "RuntimeError:" in line or "AssertionError:" in line
        ][-10:],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = [summarize(path) for path in args.logs]
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
