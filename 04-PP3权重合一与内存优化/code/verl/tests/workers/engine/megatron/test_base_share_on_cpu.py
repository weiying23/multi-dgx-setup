# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest
import torch

from verl.workers.engine.megatron.utils.base_share import _parameter


class EffectiveWeightWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_wrap = torch.nn.Linear(3, 2, bias=False)
        self.effective_weight_reads = 0

    @property
    def weight(self):
        self.effective_weight_reads += 1
        return self.to_wrap.weight + 1.0


def test_lora_wrapper_exports_raw_parameter_without_merged_temporary():
    wrapper = EffectiveWeightWrapper()
    exported = _parameter(wrapper, "weight")
    assert exported.data_ptr() == wrapper.to_wrap.weight.data_ptr()
    assert exported.untyped_storage().data_ptr() == wrapper.to_wrap.weight.untyped_storage().data_ptr()
    assert wrapper.effective_weight_reads == 0


def test_computed_weight_without_raw_wrapper_is_rejected():
    class ComputedOnly(torch.nn.Module):
        @property
        def weight(self):
            return torch.ones(2, 3)

    with pytest.raises(TypeError, match="computed/merged tensors are forbidden"):
        _parameter(ComputedOnly(), "weight")
