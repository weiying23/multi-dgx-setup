# 3B / 27B 性能与精度 A/B 踩坑记录

日期：2026-12-17

本文件记录本轮同权重 BF16 A/B 中实际遇到的配置、权重、精度口径与测量卫生坑，供复现前自检。**这些是实验流程坑，不作为性能/内存瓶颈结论，也不改写正式 perfmem 归档与历史结论。** 逐 run 的失败/排除记录见 `results/attempts.json`；正式结论见 `results/PERF_MEMORY_3B_27B.md` 与 `results/PRECISION_PARITY_3B_27B.md`。

> veRL 如何适配三节点 DGX Spark、换新模型要改/验哪些点，见上位手册 `results/VERL_DGX3_ADAPTATION_PLAYBOOK.md`（同步副本：`multi-dgx-setup/04-verl训推单副本-优化代码文档/04-verl三机适配与新模型接入踩坑.md`）。

## 1. 权重与精度口径

| # | 坑 | 症状/根因 | 处理与复现前检查 |
|---|---|---|---|
| 1 | FP8 native vs BF16 shared 混比 | `q38-27b-precision-{native,shared}-20261217-a` 两臂都 exit 0，但 native 加载原始 FP8、shared 加载 BF16；权重精度不同，不是同权重 parity。 | 严格 parity 前先核对两臂 `model.path`/safetensors dtype 与 scale key；27B 统一用 `/opt/models/Qwen3.8-27B-BF16-DEQUANT`。 |
| 2 | BF16 反量化目录只做了一半或未同步到三节点 | `q38-27b-precision-bf16-native-20261217-a` 报 `HFValidationError/OSError: Repo id must be in the form ...`（目录不可见被当 Hub repo id）；`b/d` 报 `KeyError ... in_proj_qkv.weight_scale_inv`；`c` 报 vLLM `AttributeError: 'MergedColumnParallelLinear' object has no attribute 'data'`。 | 转换后校验：1199 个张量全为 BF16、0 个 FP8/uint8、0 个 `*_scale_inv` 键、config 移除 `quantization_config` 且 `dtype=bfloat16`；三节点同步后再跑，失败轮保留日志且不复用输出目录。 |
| 3 | 27B 共享 `linear_attn.norm.weight` 延迟变换边界 | 共享臂通过 `add_fp32` 延迟 +1，并走常规 GDN/norm 路径（48 个张量）；对齐 token 下 actor 指标逐位一致，但 vLLM 侧 logprob 存在 BF16 数值级差。 | 精度表述保留边界：不宣称 27B 逐 token 位级一致；若必须逐位复核，需先让 GDN 确定性/fused 路径支持该延迟变换或提供等价确定性内核。 |

## 2. 采样与 logprob 退化

| # | 坑 | 症状/根因 | 处理与复现前检查 |
|---|---|---|---|
| 4 | `TEMPERATURE=0` 下 actor `compute_log_prob` 退化 | actor 侧把温度 0 替换为 `1e-8`，logits 变 one-hot：27B perfmem step 2–4 `training_ppl=1.0`/`training_log_ppl=0.0`；3B 首次无 `t1` 的 768-token perfmem `training_ppl=inf`、`rollout_logprobs_diff_max≈1.25e7`。 | 正式 perfmem 与 precision 分开配置：3B perfmem 固定 `TEMPERATURE=1.0`；27B perfmem 的 temp0 组只代表固定零梯度负载，不用 actor-vs-rollout PPL 做精度门槛。 |
| 5 | `top_k=1` + 默认 `processed_logprobs` 产生 one-hot | vLLM 只返回 top-k 后处理 logprob，温度为 1 也退化成 one-hot，无法与 actor 全词表 logprob 比较。 | precision-only 配置用 `TOP_K=1`（token 确定）+ `LOGP_PROBS_MODE=raw_logprobs`（全词表 raw softmax）。 |
| 6 | `TEMPERATURE=0` + `n=3` 导致零梯度负载 | 三条 greedy 输出通常相同；若奖励也相同（27B 本组 reward 全 0），GRPO 组内优势全 0，`grad_norm=0`，训练步只剩 rollout/logprob/空更新。 | 记录负载属性；要验证非零梯度/更新必须另设独立任务（非零 reward 差异），不要把零梯度组当作通用训练性能。 |

## 3. 确定性与复跑对照

| # | 坑 | 症状/根因 | 处理与复现前检查 |
|---|---|---|---|
| 7 | 默认模式近等概率 token 分叉 | 3B/27B 默认 `full_determinism=false` 时，vLLM 批调度/shape 改变 BF16 归约顺序，近等概率 token 的 argmax 会翻转；3B 默认组 `training_log_ppl` 差约 `5.4e-4`、`rollout_log_ppl` 差约 `6.9e-4`。 | 不能把默认模式的分叉直接归因于共享基座；先看同臂复跑是否也分叉，再做严格确定性组。 |
| 8 | 3B 严格确定性开关 | 3B 默认组分叉；启用 `FULL_DETERMINISM=true`（`VLLM_BATCH_INVARIANT=1`）后，`prec-3b-{native,shared}-det-20261217-a` 3/3 条 768-token 输出逐字一致、output SHA 相同、全部精度指标逐位相同。 | 3B 精度零退化以该严格组为主证据；默认组仅作补充。 |
| 9 | 27B 不支持 batch-invariant | `prec-27b-native-det-20261217-a` exit 1：`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` | 该失败轮作废、不混入结论；27B 用同臂复跑对照（native a/b 2/3 条不一致，shared a/b 1/3 条不一致）说明非确定性，结论限定为“未观察到精度退化”，不宣称逐 token 位级一致。 |

## 4. 测量与归档卫生

| # | 坑 | 症状/根因 | 处理与复现前检查 |
|---|---|---|---|
| 10 | 作废/被停止的同名无 `t1` 运行 | `perfmem-3b-native-20261217-a`（temp0+768 数值异常）与被停止的 `perfmem-3b-shared-20261217-a` 无 `t1`；不得与后续 `*-t1-*` 有效轮混用。 | 正式 3B 只用 `perfmem-3b-native-t1-20261217-a/b`、`perfmem-3b-shared-t1-20261217-a/b/c`；运行名带配置标识，失败/作废轮保留归档不复用。 |
| 11 | precision-only 配置污染 perfmem 证据 | precision-only 使用 `top_k=1`、`raw_logprobs`、`full_determinism`、独立 rollout dump、1 step/不保存；与正式 4 步 perfmem 配置不同。 | 两套运行分开命名、分开归档；正式 perfmem 报告结论不得引用 precision-only 轮次覆盖。 |
| 12 | 只用进程 PSS 会漏掉权重副本 | 3B native 三节点 PSS 增量约 29 GiB，但整机增量约 48 GiB，约 19 GiB 在 CUDA/驱动/内核/共享页等非进程 PSS 口径；只看 PSS 无法反映 GPU/pinned/IPC 权重副本差异。 | 内存结论同时看三节点 `MemTotal-MemAvailable` 同刻峰值、基线增量、模型加载/bound bytes、PSS 与 phase 窗口；逐节点峰值之和 ≠ 同刻三节点合计峰值。 |
| 13 | 27B 精度补充与正式 perfmem 结论混淆 | 正式 27B perfmem 为 temp0/零梯度负载；精度补充为独立 precision-only 运行（temp1.0、top_k=1、raw_logprobs、1 step/64 token、独立 dump）。 | 正式 perfmem 报告与精度报告的结论口径分栏标注，互不覆盖；精度补充已写入 `PERF_MEMORY_3B_27B.md` 的独立说明。 |

## 5. 排除运行索引

- 3B：`perfmem-3b-native-20261217-a`、`perfmem-3b-shared-20261217-a`（无 `t1`）不计入正式 perfmem。
- 27B：`q38-27b-precision-{native,shared}-20261217-a`（FP8/BF16 混比）、`q38-27b-precision-bf16-native-20261217-{a,b,c,d}`（目录/转换失败）、`prec-27b-native-det-20261217-a`（GDN_ATTN 不支持 batch-invariant）均排除；`q38-27b-precision-bf16-*-e` 仅作历史旁证。
- 历史归档与运行日志均未改动；precision-only 与正式 perfmem 归档隔离；源码/脚本修改保持未提交。
