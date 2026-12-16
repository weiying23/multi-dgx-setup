# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verl.workers.engine.megatron.utils.megatron_utils import _load_adapter_checkpoint


class _Bridge:
    def __init__(self):
        self.calls = []

    def load_hf_adapter(self, model, path, peft_config):
        self.calls.append((model, path, peft_config))


@pytest.mark.parametrize("decoupled", [False, True])
def test_hf_safetensors_uses_strict_bridge_for_fused_and_decoupled(tmp_path, decoupled):
    (tmp_path / "adapter_model.safetensors").touch()
    bridge = _Bridge()
    model = object()
    peft_cls = SimpleNamespace(decoupled_gdn_lora=decoupled)
    _load_adapter_checkpoint(
        bridge, model, str(tmp_path), {"merge": False, "decoupled_gdn_lora": decoupled}, peft_cls
    )
    assert bridge.calls == [(model, str(tmp_path), peft_cls)]


def test_native_distributed_adapter_path_is_preserved(tmp_path):
    bridge = _Bridge()
    model = object()
    peft_cls = SimpleNamespace(decoupled_gdn_lora=False)
    with patch("megatron.bridge.peft.utils.load_peft_adapter_checkpoint") as native_load:
        _load_adapter_checkpoint(bridge, model, str(tmp_path), {"merge": False}, peft_cls)
    native_load.assert_called_once_with(model, str(tmp_path), peft=peft_cls, strict=False)
    assert bridge.calls == []


def test_hf_adapter_rejects_merge(tmp_path):
    (tmp_path / "adapter_model.safetensors").touch()
    with pytest.raises(ValueError, match="merge=false"):
        _load_adapter_checkpoint(
            _Bridge(), object(), str(tmp_path), {"merge": True}, SimpleNamespace(decoupled_gdn_lora=False)
        )
