# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest

from verl.workers.config.rollout import RolloutConfig, RolloutQuantizationConfig


def _config(cudagraph_mode, *, enforce_eager=False, dtype="bfloat16", quantization=None):
    return RolloutConfig(
        name="vllm",
        mode="async",
        prompt_length=256,
        pipeline_model_parallel_size=3,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        load_format="megatron_ipc",
        free_cache_engine=False,
        enable_sleep_mode=False,
        share_megatron_base=True,
        dtype=dtype,
        quantization=quantization or RolloutQuantizationConfig(),
        enforce_eager=enforce_eager,
        engine_kwargs={"vllm": {"compilation_config": {"cudagraph_mode": cudagraph_mode}}},
    )


def test_shared_base_accepts_validated_piecewise_graph():
    _config("PIECEWISE")


def test_shared_base_rejects_non_bf16_and_quantized_rollout():
    with pytest.raises(NotImplementedError, match="dtype=bfloat16"):
        _config("PIECEWISE", dtype="float16")
    with pytest.raises(NotImplementedError, match="disables rollout quantization"):
        _config("PIECEWISE", quantization=RolloutQuantizationConfig(linear="FP8_BLOCK"))


def test_shared_base_rejects_full_graph():
    with pytest.raises(NotImplementedError, match="FULL graphs produced incorrect logits"):
        _config("FULL")


def test_shared_base_allows_eager_without_graph_config():
    _config("", enforce_eager=True)
