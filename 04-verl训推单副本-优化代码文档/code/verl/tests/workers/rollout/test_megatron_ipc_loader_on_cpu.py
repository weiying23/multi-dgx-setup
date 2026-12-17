# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import PPMissingLayer, StageMissingLayer

from verl.workers.rollout.vllm.utils.megatron_ipc_loader import (
    _materialize_runtime_buffers,
    _skip_nonfirst_pp_input_embeddings,
    _skip_nonfirst_pp_towers,
)


def _pp_model():
    model = torch.nn.Module()
    model.visual = torch.nn.Module()
    model.visual.weight = torch.nn.Parameter(torch.empty(2, device="meta"))
    model.language = torch.nn.Module()
    model.language.weight = torch.nn.Parameter(torch.empty(3, device="meta"))
    model._tower_model_names = ["visual"]
    return model


def test_nonfirst_pp_skips_marked_tower_without_deleting_language_parameters():
    model = _pp_model()
    assert _skip_nonfirst_pp_towers(model, is_first_rank=False) == ["visual"]
    assert isinstance(model.visual, StageMissingLayer)
    assert [name for name, _ in model.named_parameters()] == ["language.weight"]
    with pytest.raises(RuntimeError, match="non_first_pp_tower"):
        model.visual()


def test_first_pp_retains_marked_tower():
    model = _pp_model()
    assert _skip_nonfirst_pp_towers(model, is_first_rank=True) == []
    assert not isinstance(model.visual, StageMissingLayer)
    assert {name for name, _ in model.named_parameters()} == {"visual.weight", "language.weight"}


def _meta_vocabulary_module(module_type):
    module = module_type.__new__(module_type)
    torch.nn.Module.__init__(module)
    module.weight = torch.nn.Parameter(torch.empty(2, device="meta"))
    return module


def test_nonfirst_pp_skips_input_embedding_but_retains_output_head():
    model = torch.nn.Module()
    model.embed_tokens = _meta_vocabulary_module(VocabParallelEmbedding)
    model.lm_head = _meta_vocabulary_module(ParallelLMHead)

    assert _skip_nonfirst_pp_input_embeddings(model, is_first_rank=False) == ["embed_tokens"]
    assert isinstance(model.embed_tokens, PPMissingLayer)
    assert not isinstance(model.lm_head, PPMissingLayer)
    assert [name for name, _ in model.named_parameters()] == ["lm_head.weight"]


def test_nonfirst_pp_retains_tied_input_embedding_and_output_head():
    model = torch.nn.Module()
    model.embed_tokens = _meta_vocabulary_module(VocabParallelEmbedding)
    model.lm_head = _meta_vocabulary_module(ParallelLMHead)
    model.lm_head.weight = model.embed_tokens.weight

    assert _skip_nonfirst_pp_input_embeddings(model, is_first_rank=False) == []
    assert not isinstance(model.embed_tokens, PPMissingLayer)
    assert not isinstance(model.lm_head, PPMissingLayer)
    assert [name for name, _ in model.named_parameters(remove_duplicate=False)] == [
        "embed_tokens.weight",
        "lm_head.weight",
    ]


def test_first_pp_retains_input_embedding():
    model = torch.nn.Module()
    model.embed_tokens = _meta_vocabulary_module(VocabParallelEmbedding)
    assert _skip_nonfirst_pp_input_embeddings(model, is_first_rank=True) == []
    assert not isinstance(model.embed_tokens, PPMissingLayer)
    assert [name for name, _ in model.named_parameters()] == ["embed_tokens.weight"]


def test_meta_rotary_cache_matches_native_dtype_and_values(monkeypatch):
    monkeypatch.setattr(
        CustomOp,
        "dispatch_forward",
        lambda self, **kwargs: self.forward_native,
    )
    monkeypatch.setattr(RotaryEmbedding, "enabled", classmethod(lambda cls: False))

    def create_rotary():
        return RotaryEmbedding(
            head_size=8,
            rotary_dim=4,
            max_position_embeddings=16,
            base=10000.0,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )

    model = torch.nn.Module()
    with torch.device("meta"):
        model.rotary = create_rotary()
    with torch.device("cpu"):
        reference = create_rotary()

    _materialize_runtime_buffers(model, torch.device("cpu"), object())

    assert model.rotary.cos_sin_cache.dtype == torch.bfloat16
    assert model.rotary.cos_sin_cache.device.type == "cpu"
    torch.testing.assert_close(model.rotary.cos_sin_cache, reference.cos_sin_cache, rtol=0, atol=0)


def test_meta_input_norm_is_rebuilt_with_processor_values(monkeypatch):
    monkeypatch.setattr(
        FusedMMInputNorm,
        "dispatch_forward",
        lambda self, **kwargs: self.forward_native,
    )
    model = torch.nn.Module()
    model.visual = torch.nn.Module()
    with torch.device("meta"):
        model.visual.input_norm = FusedMMInputNorm(
            image_mean=[0.5, 0.25, 0.125],
            image_std=[0.5, 0.25, 0.125],
            rescale_factor=2.0,
        )
    assert model.visual.input_norm.weight.is_meta
    assert model.visual.input_norm.bias.is_meta

    monkeypatch.setattr(
        "vllm.model_executor.layers.fusion.mm_input_norm.build_mm_input_norm",
        lambda config: FusedMMInputNorm(
            image_mean=[0.5, 0.25, 0.125],
            image_std=[0.5, 0.25, 0.125],
            rescale_factor=2.0,
        ),
    )
    _materialize_runtime_buffers(model, torch.device("cpu"), object())

    assert model.visual.input_norm.weight.dtype == torch.float32
    assert model.visual.input_norm.bias.dtype == torch.float32
    torch.testing.assert_close(model.visual.input_norm.weight, torch.tensor([4.0, 8.0, 16.0]))
    torch.testing.assert_close(model.visual.input_norm.bias, torch.tensor([-1.0, -1.0, -1.0]))
