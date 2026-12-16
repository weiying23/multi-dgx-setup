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

import numpy as np
import torch

from verl.trainer.config.algorithm import AlgoConfig
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss_vanilla
from verl.workers.config.actor import ActorConfig, PolicyLossConfig


def test_grpo_advantage_epsilon_is_configurable():
    rewards = torch.tensor([[0.0], [1.0], [1.0]])
    mask = torch.ones_like(rewards)
    index = np.array(["same", "same", "same"], dtype=object)
    config = AlgoConfig(adv_estimator="grpo", grpo_adv_epsilon=1e-4)

    advantages, returns = compute_grpo_outcome_advantage(rewards, mask, index=index, config=config)

    scores = rewards[:, 0]
    expected = (scores - scores.mean()) / (scores.std() + 1e-4)
    torch.testing.assert_close(advantages[:, 0], expected)
    torch.testing.assert_close(returns[:, 0], expected)


def _actor_config(clip_ratio_c):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        clip_ratio_c=clip_ratio_c,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode="vanilla"),
    )


def test_null_clip_ratio_c_disables_dual_clip():
    old_log_prob = torch.zeros((1, 1))
    log_prob = torch.log(torch.tensor([[10.0]]))
    advantages = -torch.ones((1, 1))
    response_mask = torch.ones((1, 1))

    loss, metrics = compute_policy_loss_vanilla(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=_actor_config(None),
    )

    # Ordinary PPO clipping gives max(10, 1.2)=10. Dual clip C=3 would give 3.
    torch.testing.assert_close(loss, torch.tensor(10.0))
    assert metrics["actor/pg_clipfrac_lower"] == 0.0


def test_default_dual_clip_behavior_is_unchanged():
    old_log_prob = torch.zeros((1, 1))
    log_prob = torch.log(torch.tensor([[10.0]]))
    advantages = -torch.ones((1, 1))
    response_mask = torch.ones((1, 1))

    loss, _ = compute_policy_loss_vanilla(
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        config=_actor_config(3.0),
    )

    torch.testing.assert_close(loss, torch.tensor(3.0))
