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

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

import verl.workers.engine_workers as engine_workers
from verl.workers.engine_workers import ActorRolloutRefWorker


class _Device:
    def empty_cache(self):
        pass

    def synchronize(self):
        pass


class _Engine:
    is_param_offload_enabled = False

    def get_per_tensor_param(self, **kwargs):
        return iter(()), None


class _CheckpointEngine:
    is_colocated = True
    requires_engine = True
    send_weights_takes_engine = False

    def __init__(self, fail):
        self.fail = fail

    async def send_weights(self, engine, global_steps=None):
        if self.fail:
            raise RuntimeError("injected checkpoint-engine failure")
        return {}


class _Rollout:
    def __init__(self, fail):
        self.fail = fail

    async def update_weights(self, weights, **kwargs):
        if self.fail:
            raise RuntimeError("injected rollout failure")


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("backend", ["naive", "modelexpress"])
@pytest.mark.parametrize("fail", [False, True])
def test_update_weights_restores_allocator(monkeypatch, previous, backend, fail):
    settings = []
    monkeypatch.setattr(
        torch._C,
        "_accelerator_getAllocatorSettings",
        lambda: f"expandable_segments:{str(previous)}",
    )
    monkeypatch.setattr(engine_workers, "set_expandable_segments", settings.append)
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: _Device())
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = ActorRolloutRefWorker.__new__(ActorRolloutRefWorker)
    worker.config = OmegaConf.create(
        {
            "rollout": {
                "checkpoint_engine": {"backend": backend},
                "free_cache_engine": False,
                "name": "vllm",
            }
        }
    )
    worker.actor = SimpleNamespace(engine=_Engine())
    worker.checkpoint_engine = _CheckpointEngine(fail)
    worker.rollout = _Rollout(fail)
    worker.layered_summon = None
    worker.peft_merge = True
    worker.base_sync_done = True

    call = ActorRolloutRefWorker.update_weights.__wrapped__(worker, global_steps=1, mode="auto")
    if fail:
        with pytest.raises(RuntimeError, match="injected"):
            asyncio.run(call)
    else:
        asyncio.run(call)

    assert settings == [False, previous]
