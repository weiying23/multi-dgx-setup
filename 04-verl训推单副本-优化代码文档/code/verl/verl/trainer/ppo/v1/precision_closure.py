# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Opt-in teacher-forcing scoring and training-step dumps for precision closure."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SCORING_ENV_KEYS = (
    "VERL_QKV_STORAGE_LAYOUT",
    "VLLM_GDN_DECODE_KERNEL",
    "VERL_TEST_NATIVE_NORM_ADD_FP32",
    "VERL_MEGATRON_BASE_SHARE",
    "VERL_BASE_CONTENT_AUDIT",
    "VERL_FULL_DETERMINISM",
    "VLLM_BATCH_INVARIANT",
    "PYTORCH_CUDA_ALLOC_CONF",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "VLLM_PP_NCCL_CUMEM_ENABLE",
)


def _env_snapshot() -> dict[str, Any]:
    return {key: os.environ.get(key) for key in _SCORING_ENV_KEYS}


def _sha256_ints(values: list[int]) -> str:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _sha256_floats(values: list[float]) -> str:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


async def _score_fixture_async(config, client, fixture_path: str, output_path: Path) -> None:
    payload = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    entries = payload["prompts"] if isinstance(payload, dict) and "prompts" in payload else payload
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "kind": "meta",
        "fixture": fixture_path,
        "model_path": str(config.actor_rollout_ref.model.path),
        "rollout_load_format": str(config.actor_rollout_ref.rollout.load_format),
        "share_megatron_base": bool(config.actor_rollout_ref.rollout.get("share_megatron_base", False)),
        "logprobs_mode": str(config.actor_rollout_ref.rollout.logprobs_mode),
        "enforce_eager": bool(config.actor_rollout_ref.rollout.enforce_eager),
        "full_determinism": bool(config.actor_rollout_ref.rollout.full_determinism),
        "env": _env_snapshot(),
    }
    with output_path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(meta, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
        for index, entry in enumerate(entries):
            item_id = entry.get("id", f"prompt-{index:02d}")
            prompt_ids = [int(x) for x in entry["prompt_ids"]]
            response_ids = [int(x) for x in entry["response_ids"]]
            sequence_ids = prompt_ids + response_ids
            if len(prompt_ids) < 1 or len(response_ids) < 1:
                raise ValueError(f"Empty prompt/response in fixture entry {item_id}")
            sampling_params = {
                "max_tokens": 1,
                "min_tokens": 1,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "prompt_logprobs": 0,
                "ignore_eos": True,
                "detokenize": False,
            }
            output = await client.generate(
                request_id=f"precision-closure-{item_id}",
                prompt_ids=sequence_ids,
                sampling_params=sampling_params,
            )
            extra = output.extra_fields
            returned_ids = extra.get("prompt_ids")
            returned_logprobs = extra.get("prompt_logprobs")
            if returned_ids is None or returned_logprobs is None:
                raise RuntimeError(
                    f"prompt_logprobs missing for {item_id}; keys={sorted(extra.keys())}"
                )
            if len(returned_ids) != len(sequence_ids) or len(returned_logprobs) != len(sequence_ids):
                raise RuntimeError(
                    f"Unexpected prompt_logprobs shape for {item_id}: ids={len(returned_ids)} "
                    f"logprobs={len(returned_logprobs)} sequence={len(sequence_ids)}"
                )
            # extract_prompt_logprobs: row j (0..L-2) is token sequence[j+1], final row is a dummy pad.
            for pos in range(len(sequence_ids) - 1):
                got = int(returned_ids[pos][0])
                expected = sequence_ids[pos + 1]
                if got != expected:
                    raise RuntimeError(
                        f"Prompt-logprob token mismatch for {item_id} row={pos}: got={got} expected={expected}"
                    )
            prompt_len = len(prompt_ids)
            response_len = len(response_ids)
            response_logprobs = [
                float(returned_logprobs[prompt_len + offset - 1][0]) for offset in range(response_len)
            ]
            all_rows = [float(row[0]) for row in returned_logprobs]
            record = {
                "kind": "prompt",
                "id": item_id,
                "index": index,
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "prompt_length": prompt_len,
                "response_length": response_len,
                "sequence_sha256": _sha256_ints(sequence_ids),
                "returned_token_ids": [int(row[0]) for row in returned_ids],
                "returned_logprobs_flat": all_rows,
                "response_logprobs": response_logprobs,
                "response_mean_logprob": sum(response_logprobs) / len(response_logprobs),
                "generated_token_ids": [int(x) for x in (output.token_ids or [])],
            }
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()


async def _generate_fixture_async(config, client, fixture_path: str, output_path: Path) -> None:
    """Test-only natural response generation and native reference scoring.

    Reads candidate prompt token IDs, asks native vLLM for one natural response per
    prompt (stop at the first EOS; never pad or repeat EOS), then runs a teacher-
    forcing prompt_logprobs=0 request to obtain the native reference logprobs.
    """
    payload = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    gen = dict(payload["generation"])
    eos_id = int(payload["eos_token_id"])
    candidates = payload["candidates"]
    target_prompts = int(gen.get("target_prompts", 60))
    max_prompts = int(gen.get("max_prompts", 100))
    min_prompts = int(gen.get("min_prompts", 50))
    min_main_tokens = int(gen.get("min_main_tokens", 1000))
    min_response_length = int(gen.get("min_response_length", 8))
    main_threshold = float(gen.get("main_logprob_threshold", -1.0))
    max_tokens = int(gen.get("max_tokens", 256))
    concurrency = max(1, int(gen.get("concurrency", 3)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def process(entry: dict) -> tuple[str, dict]:
        prompt_ids = [int(x) for x in entry["prompt_ids"]]
        gen_params = {
            "max_tokens": max_tokens,
            "temperature": float(gen.get("temperature", 1.0)),
            "top_p": float(gen.get("top_p", 1.0)),
            "top_k": int(gen.get("top_k", -1)),
            "seed": int(gen.get("seed", 42)),
            "ignore_eos": bool(gen.get("ignore_eos", False)),
            "stop_token_ids": [eos_id],
            "detokenize": False,
        }
        generated = await client.generate(
            request_id=f"natural-gen-{entry['id']}",
            prompt_ids=prompt_ids,
            sampling_params=gen_params,
        )
        raw_ids = [int(x) for x in (generated.token_ids or [])]
        stop_reason = str(getattr(generated, "stop_reason", "") or "")
        eos_positions = [i for i, token_id in enumerate(raw_ids) if token_id == eos_id]
        if eos_positions:
            first_eos = eos_positions[0]
            response_ids = raw_ids[: first_eos + 1]
        elif stop_reason == "completed":
            # vLLM may omit the terminating EOS from token_ids when it stops on it;
            # append the single emitted EOS so the fixed response includes it once.
            response_ids = raw_ids + [eos_id]
        else:
            return (
                "rejected",
                {
                    "reason": "no_eos",
                    "stop_reason": stop_reason,
                    "generated_length": len(raw_ids),
                    "source_row": entry.get("source_row"),
                },
            )
        if len(response_ids) < min_response_length:
            return (
                "rejected",
                {
                    "reason": "too_short",
                    "stop_reason": stop_reason,
                    "response_length": len(response_ids),
                    "source_row": entry.get("source_row"),
                },
            )

        sequence_ids = prompt_ids + response_ids
        score_params = {
            "max_tokens": 1,
            "min_tokens": 1,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "prompt_logprobs": 0,
            "ignore_eos": True,
            "detokenize": False,
        }
        scored = await client.generate(
            request_id=f"natural-ref-{entry['id']}",
            prompt_ids=sequence_ids,
            sampling_params=score_params,
        )
        extra = scored.extra_fields
        returned_ids = extra.get("prompt_ids")
        returned_logprobs = extra.get("prompt_logprobs")
        if returned_ids is None or returned_logprobs is None:
            raise RuntimeError(f"prompt_logprobs missing for native reference {entry['id']}")
        if len(returned_ids) != len(sequence_ids) or len(returned_logprobs) != len(sequence_ids):
            raise RuntimeError(
                f"Unexpected reference prompt_logprobs shape for {entry['id']}: "
                f"ids={len(returned_ids)} logprobs={len(returned_logprobs)} sequence={len(sequence_ids)}"
            )
        for pos in range(len(sequence_ids) - 1):
            got = int(returned_ids[pos][0])
            expected = sequence_ids[pos + 1]
            if got != expected:
                raise RuntimeError(
                    f"Reference token mismatch for {entry['id']} row={pos}: got={got} expected={expected}"
                )
        prompt_len = len(prompt_ids)
        response_id_count = len(response_ids)
        reference_logprobs = [
            float(returned_logprobs[prompt_len + offset - 1][0]) for offset in range(response_id_count)
        ]
        if not all(np.isfinite(x) for x in reference_logprobs):
            raise RuntimeError(f"Non-finite reference logprob for {entry['id']}")
        main_count = sum(1 for value in reference_logprobs if value > main_threshold)
        if main_count < 1:
            return (
                "rejected",
                {
                    "reason": "insufficient_main_tokens",
                    "stop_reason": stop_reason,
                    "response_length": response_id_count,
                    "native_main_token_count": main_count,
                    "source_row": entry.get("source_row"),
                },
            )
        record = {
            "kind": "natural_prompt",
            "id": entry["id"],
            "source_row": entry.get("source_row"),
            "source_id": entry.get("source_id", ""),
            "data_source": entry.get("data_source", ""),
            "ground_truth": entry.get("ground_truth", ""),
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "prompt_length": prompt_len,
            "response_length": response_id_count,
            "sequence_sha256": _sha256_ints(sequence_ids),
            "native_reference_logprobs": reference_logprobs,
            "native_reference_mean_logprob": sum(reference_logprobs) / len(reference_logprobs),
            "native_main_token_count": main_count,
            "native_low_probability_token_count": response_id_count - main_count,
            "generation_stop_reason": stop_reason,
            "generation_generated_length": len(raw_ids),
            "generation_has_explicit_eos_token": bool(eos_positions),
            "eos_token_id": eos_id,
        }
        return ("accepted", record)

    accepted: list[dict] = []
    rejected: list[dict] = []
    discarded_extra: list[dict] = []
    total_main = 0
    for start in range(0, len(candidates), concurrency):
        if len(accepted) >= target_prompts and total_main >= min_main_tokens:
            break
        if len(accepted) >= max_prompts:
            break
        batch = candidates[start : start + concurrency]
        results = await asyncio.gather(*(process(entry) for entry in batch), return_exceptions=True)
        for entry, result in zip(batch, results):
            if isinstance(result, BaseException):
                raise result
            kind, data = result
            if kind == "accepted":
                if len(accepted) < max_prompts:
                    accepted.append(data)
                    total_main += int(data["native_main_token_count"])
                else:
                    discarded_extra.append({"id": entry["id"], "source_row": entry.get("source_row"), "reason": "max_prompts_reached"})
            else:
                rejected.append(
                    {
                        "id": entry["id"],
                        "source_row": entry.get("source_row"),
                        "reason": data["reason"],
                        **{k: v for k, v in data.items() if k not in ("reason",)},
                    }
                )
        logger.info(
            "precision_closure natural fixture progress: processed=%d accepted=%d rejected=%d extra=%d main_tokens=%d target_prompts=%d target_main_tokens=%d",
            min(start + concurrency, len(candidates)),
            len(accepted),
            len(rejected),
            len(discarded_extra),
            total_main,
            target_prompts,
            min_main_tokens,
        )
        output_path.write_text(
            json.dumps(
                {
                    "schema": "precision-closure-teacher-forcing-natural-v1-progress",
                    "status": "in_progress",
                    "processed": min(start + concurrency, len(candidates)),
                    "accepted_count": len(accepted),
                    "rejected_count": len(rejected),
                    "main_set_token_count": total_main,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    total_all_tokens = sum(len(item["response_ids"]) for item in accepted)
    low_prob_tokens = total_all_tokens - total_main
    ok = len(accepted) >= min_prompts and len(accepted) <= max_prompts and total_main >= min_main_tokens
    output = {
        "schema": "precision-closure-teacher-forcing-natural-v1",
        "mode": "fixture",
        "status": "ok" if ok else "failed",
        "source": payload.get("source"),
        "model": str(config.actor_rollout_ref.model.path),
        "tokenizer": payload.get("tokenizer"),
        "generation_config": gen,
        "generation_env": _env_snapshot(),
        "eos_token_id": eos_id,
        "main_set_definition": f"native_reference_logprob > {main_threshold}",
        "main_logprob_threshold": main_threshold,
        "num_prompts": len(accepted),
        "main_set_token_count": total_main,
        "all_response_token_count": total_all_tokens,
        "low_probability_token_count": low_prob_tokens,
        "rejected_count": len(rejected),
        "rejected": rejected,
        "discarded_extra_count": len(discarded_extra),
        "discarded_extra": discarded_extra,
        "note": "Responses stop at first EOS and include it; no padding and no repeated EOS.",
        "prompts": accepted,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not ok:
        raise RuntimeError(
            f"Natural fixture insufficient: accepted={len(accepted)} main_tokens={total_main} "
            f"(requires {min_prompts}-{max_prompts} prompts and >= {min_main_tokens} main tokens)"
        )


def _shutdown_rollout_servers(trainer) -> None:
    """Gracefully stop vLLM server actors before the fixture job exits."""
    import ray

    manager = getattr(trainer, "llm_server_manager", None)
    if manager is None:
        return
    logger.info("precision_closure: gracefully shutting down rollout servers")
    try:
        results = ray.get(manager.shutdown_servers.remote(), timeout=240)
    except Exception as exc:
        logger.exception("precision_closure: rollout server shutdown failed")
        raise RuntimeError(f"rollout server shutdown failed: {type(exc).__name__}: {exc}") from exc
    logger.info("precision_closure: rollout servers shut down: %s", results)


def run_teacher_forcing_scoring(trainer, fixture_path: str, output_path: str) -> None:
    client = trainer.get_llm_client()
    payload = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    scoring_error: BaseException | None = None
    try:
        if isinstance(payload, dict) and payload.get("mode") == "generate_fixture":
            asyncio.run(_generate_fixture_async(trainer.config, client, fixture_path, Path(output_path)))
        else:
            asyncio.run(_score_fixture_async(trainer.config, client, fixture_path, Path(output_path)))
    except BaseException as exc:
        scoring_error = exc
        raise
    finally:
        try:
            _shutdown_rollout_servers(trainer)
        except Exception:
            if scoring_error is None:
                raise
            logger.exception("precision_closure: ignoring secondary shutdown error after scoring failure")


def _sorted_indices(batch, count: int) -> list[int]:
    try:
        from verl.trainer.ppo.v1 import tq_schema

        sort_keys = [tq_schema.parse_trajectory_key(key) or (str(key), 0, 0) for key in batch.keys]
        return sorted(range(count), key=lambda i: sort_keys[i])
    except Exception:
        return list(range(count))


def _floats(tensor, row: int, length: int) -> list[float]:
    return [float(x) for x in tensor[row, :length].detach().cpu().float().tolist()]


def dump_training_step(trainer, batch) -> None:
    out_dir = os.getenv("VERL_PRECISION_CLOSURE_DUMP_DIR")
    if not out_dir:
        return
    import transfer_queue as tq

    step = int(getattr(trainer, "global_steps", -1))
    fields = [
        "uid",
        "prompts",
        "responses",
        "response_mask",
        "rm_scores",
        "rollout_log_probs",
        "old_log_probs",
        "advantages",
        "returns",
    ]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    raw_uids = data["uid"]
    uids = raw_uids.tolist() if hasattr(raw_uids, "tolist") else list(raw_uids)
    prompt_lens = [int(x) for x in data["prompts"].offsets().diff().tolist()]
    response_lens = [int(x) for x in data["responses"].offsets().diff().tolist()]
    pad_id = trainer.tokenizer.pad_token_id if trainer.tokenizer.pad_token_id is not None else 0

    prompts = data["prompts"].to_padded_tensor(padding=pad_id).detach().cpu().long()
    responses = data["responses"].to_padded_tensor(padding=pad_id).detach().cpu().long()
    response_mask = data["response_mask"].to_padded_tensor(padding=0.0).detach().cpu().float()
    rm_scores = data["rm_scores"].to_padded_tensor(padding=0.0).detach().cpu().float()
    rollout_log_probs = data["rollout_log_probs"].to_padded_tensor(padding=0.0).detach().cpu().float()
    old_log_probs = data["old_log_probs"].to_padded_tensor(padding=0.0).detach().cpu().float()
    advantages = data["advantages"].to_padded_tensor(padding=0.0).detach().cpu().float()
    returns = data["returns"].to_padded_tensor(padding=0.0).detach().cpu().float()

    order = _sorted_indices(batch, len(response_lens))
    out_path = Path(out_dir) / "training_steps.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as stream:
        for sort_pos, idx in enumerate(order):
            plen = prompt_lens[idx]
            rlen = response_lens[idx]
            prompt_ids = [int(x) for x in prompts[idx, :plen].tolist()]
            response_ids = [int(x) for x in responses[idx, :rlen].tolist()]
            mask = _floats(response_mask, idx, rlen)
            rollout_lp = _floats(rollout_log_probs, idx, rlen)
            old_lp = _floats(old_log_probs, idx, rlen)
            scores = _floats(rm_scores, idx, rlen)
            adv = _floats(advantages, idx, rlen)
            ret = _floats(returns, idx, rlen)
            record = {
                "kind": "training_step",
                "step": step,
                "sorted_index": sort_pos,
                "source_index": idx,
                "key": str(batch.keys[idx]),
                "uid": str(uids[idx]),
                "prompt_length": plen,
                "response_length": rlen,
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "response_mask": mask,
                "token_sha256": _sha256_ints(response_ids),
                "field_sha256": {
                    "rollout_log_probs": _sha256_floats(rollout_lp),
                    "old_log_probs": _sha256_floats(old_lp),
                    "training_log_probs": _sha256_floats(old_lp),
                    "rm_scores": _sha256_floats(scores),
                    "advantages": _sha256_floats(adv),
                    "returns": _sha256_floats(ret),
                },
                "rollout_log_probs": rollout_lp,
                "old_log_probs": old_lp,
                "training_log_probs": old_lp,
                "training_log_probs_note": "actor forward log-prob (old_log_probs); update-forward equality is checked by actor/old_logprobs_mismatch_count",
                "rm_scores": scores,
                "advantages": adv,
                "returns": ret,
                "response_mask": mask,
            }
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
