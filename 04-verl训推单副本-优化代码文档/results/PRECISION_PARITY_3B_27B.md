# 3B / 27B 精度对照记录

日期：2026-12-17

## 结论摘要

- **3B：严格双基座 A/B 通过，逐位一致。** 在独立 precision-only 配置下（同 BF16 权重、同任务、同配置、仅切换 `SHARE_MEGATRON_BASE`），启用 `full_determinism=true` 后，两臂 1 step / 3 条 768-token rollout 输出逐字一致，合并 SHA-256 相同；所有精度指标（`actor/entropy`、`training_log_ppl`、`rollout_log_ppl`、`log_ppl_abs_diff`、`rollout_logprobs_diff_max/mean` 等）**逐位相同**。共享臂三 rank `copied_base_bytes=0`，storage/audit 通过。默认（非 deterministic）模式下两臂出现近等概率 token 分叉，但两臂 reward 均为 1.0，平均 logprob 差约 `5e-4`；结合 27B 同臂复跑证据，属于 vLLM 批调度/BF16 归约顺序的非确定性，不是共享权重精度退化。
- **27B：同一份 BF16 权重、对齐样本 actor 逐位一致；vLLM rollout logprob 有 BF16 数值级小差，未观察到精度退化，但不能宣称逐 token 位级一致。** 对齐的一次 temp=1.0 / `top_k=1` / `raw_logprobs` 运行中，两臂 3/3 rollout 输出逐字一致（SHA-256 相同），actor 重算指标逐位相同；vLLM 侧 `rollout_log_ppl` 差约 `1.1e-3`（绝对值量级约 0.001），且同臂重复运行本身会出现近等概率 token 分叉（native a/b 2/3 条不一致、shared a/b 1/3 条不一致），说明 vLLM 运行期存在与共享无关的数值非确定性。27B 的 `full_determinism=true` 因 vLLM batch-invariant 不支持 `GDN_ATTN` 无法启动，故 27B 尚无与 3B 相同的逐位复核；`shared` 的 `linear_attn.norm.weight` 使用 `add_fp32` 延迟 +1 并走常规 GDN 路径，这是已知的共享边界与后续可收敛项。

**口径隔离**：以下 precision-only 运行与 `perfmem-*` 正式性能/内存组完全隔离；`perfmem-*` 的归档与结论不被覆盖或复用为精度证明。

---

## 1. Precision-only 固定配置

公共配置：同模型目录、同 LoRA adapter（frozen unmerged，rank 8 / alpha 32）、PP3/TP1/DP1、`param_offload=false`、`optimizer_offload=false`、`NCCL_MIN/MAX_NCHANNELS=1`、`enforce_eager=true`、`IGNORE_EOS=true`、`FILTER_GROUPS=false`、`n=3`、data/actor/rollout seed=42、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`PARAM_OFFLOAD=false`、`OPTIMIZER_OFFLOAD=false`、`ROLLOUT_DATA_DIR` 独立目录。

精度专用采样/日志参数（与正式 perfmem 配置不同，单独标注）：

- `TEMPERATURE=1.0`
- `TOP_K=1`（每步 argmax 等价，token 确定；避免 `TEMPERATURE=0` 时 actor `compute_log_prob` 把温度替换为 `1e-8` 导致 logprob one-hot/退化）
- `LOGP_PROBS_MODE=raw_logprobs`（vLLM 返回全词表 raw softmax logprob，而非 top-k 后 one-hot 的 `processed_logprobs`，使 rollout logprob 与 actor temp=1 logprob 可非退化对比）
- `FULL_DETERMINISM`：3B 严格组 `true`；3B/27B 默认组 `false`（与正式生产配置一致）
- 3B：同正式 3B 配置的 `MAX_RESPONSE_LENGTH=768`、`KV_CACHE_BYTES=67108864`
- 27B：同正式 27B 配置的 `MODEL=/opt/models/Qwen3.8-27B-BF16-DEQUANT`、`MAX_RESPONSE_LENGTH=64`、`KV_CACHE_BYTES=536870912`

launcher 仅为本次精度测试增加可选环境变量：`MODEL`、`TOP_K`、`LOGP_PROBS_MODE`、`FULL_DETERMINISM`；未设置时默认值与正式 perfmem 配置一致（`TOP_K=-1`、`LOGP_PROBS_MODE=processed_logprobs`、`FULL_DETERMINISM=false`），且所有修改保持未提交。

### Precision-only 运行清单

| 模型/组 | run | 目的 | exit | 结果 |
|---|---|---|---:|---|
| 3B 默认 | `prec-3b-native-20261217-a` | native 独立加载 | 0 | 有效 |
| 3B 默认 | `prec-3b-shared-20261217-a` | IPC 共享 | 0 | 有效，0 copy，audit OK |
| 3B 严格 | `prec-3b-native-det-20261217-a` | native + `full_determinism=true` | 0 | 有效 |
| 3B 严格 | `prec-3b-shared-det-20261217-a` | shared + `full_determinism=true` | 0 | 有效，0 copy，audit OK |
| 27B 默认 | `prec-27b-native-20261217-a` | native 独立加载 | 0 | 有效 |
| 27B 默认 | `prec-27b-shared-20261217-a` | IPC 共享 | 0 | 有效，0 copy，audit OK |
| 27B 复跑 | `prec-27b-native-20261217-b` | native 同配置复跑 | 0 | 非确定性对照 |
| 27B 复跑 | `prec-27b-shared-20261217-b` | shared 同配置复跑 | 0 | 非确定性对照 |
| 27B 尝试 | `prec-27b-native-det-20261217-a` | native + `full_determinism=true` | 1 | **失败/排除**：vLLM `VLLM batch_invariant mode is not supported for GDN_ATTN` |

聚合文件：`results/PRECISION_AB_3B_27B.summary.json`；分项：`results/prec-3b.summary.json`、`results/prec-3b-det.summary.json`、`results/prec-27b.summary.json`、`results/prec-27b-native-rerun.summary.json`、`results/prec-27b-shared-rerun.summary.json`。

---

## 2. 3B 双基座精度 A/B

### 2.1 `full_determinism=true` 严格组（原生 vs 共享）

- 两臂均 exit 0；`response_length/mean=768`（3 条 768 token）；`critic/rewards/mean=1.0`；无 NaN/Inf。
- rollout 输出：两臂 3/3 条逐字一致，长度 `[1107, 1107, 1107]` 字符；output 合并 SHA-256 均为
  `d3dc8230719c64c32f7778977f81e84a2988c21dbef4558c6eeb8f7528569602`；
  full JSON record SHA-256 均为
  `daed1893809cd5a86facb06617298492cf026d2ad0ba010f6b1f57e2e5702a78`。
- 95 个日志指标字段中仅 13 个不同，全部为计时/CPU 内存类字段（`timing_s/gen`、`timing_s/step`、`perf/throughput`、`actor/perf/cpu_memory_used_gb` 等）；**所有精度指标逐位相同**：

| 指标 | native | shared | 差 |
|---|---:|---:|---:|
| `actor/entropy` | 0.491046279669 | 0.491046279669 | 0 |
| `rollout_corr/training_ppl` | 1.23936975002 | 1.23936975002 | 0 |
| `rollout_corr/training_log_ppl` | 0.214602947235 | 0.214602947235 | 0 |
| `rollout_corr/rollout_log_ppl` | 0.212630346417 | 0.212630346417 | 0 |
| `rollout_corr/log_ppl_abs_diff` | 0.00197260081768 | 0.00197260081768 | 0 |
| `training/rollout_logprobs_diff_max` | 0.127340078354 | 0.127340078354 | 0 |
| `training/rollout_logprobs_diff_mean` | 0.00772600853816 | 0.00772600853816 | 0 |
| `training/rollout_logprobs_mismatch_count` | 2205 | 2205 | 0 |
| `critic/rewards/mean` | 1.0 | 1.0 | 0 |
| `response_length/mean` | 768.0 | 768.0 | 0 |

- 共享臂三 rank binding：`bound_bytes` 合计 `6,794,207,232` B（约 6.328 GiB）；params 85/84/86（PP0/PP1/PP2）；三 rank `copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 共 12 次（每个 stage 3 rank），0 FAIL。
- 结论：**3B 共享路径未引入任何 A/B 数值精度退化**；在冻结基座存储零拷贝绑定下，actor 与 vLLM 两侧精度指标与原生独立加载逐位一致。

### 2.2 默认（非 deterministic）组（补充）

- 两臂均 exit 0，3 条响应均 768 token，reward 均为 `1.0`，无 NaN/Inf。
- rollout 输出字符长度：native `[1115, 1098, 1107]`，shared `[1125, 1117, 1117]`；输出文本在公共前缀后于近等概率格式 token 处分叉（按 tokenizer 对齐约第 70/153 token），两臂均解出正确答案。
- 指标差（共享臂 - 原生臂）：`actor/entropy` `0.505706→0.506790`（+0.00108）；`training_log_ppl` `0.227591→0.227047`（-0.000544）；`rollout_log_ppl` `0.228041→0.227352`（-0.000690）；`training/rollout_logprobs_diff_mean` `0.008039→0.008315`（+0.000276）；`rollout_logprobs_diff_max` `0.165502→0.135986`（shared 反而更小）；`logprobs_mismatch_count` `2189→2185`。
- 解释：默认模式下 vLLM 批调度/批次 shape 会改变 BF16 归约顺序，导致近等概率 token 的 argmax 分叉；27B 同臂复跑（见 4.2）直接证明即使同一臂、同一配置重复运行也会发生同类分叉。共享臂没有系统性变差；严格确定性复核（2.1）已给出逐位一致证明。

---

## 3. 3B 历史权重/张量审计（保留）

- 对比运行：`q25-3b-baseline-content-v26`（独立 loader 基线）与 `q25-3b-meta-raw-base-v29`（共享基座）。
- 对比内容：三 rank 各自的 PP-local 基座 parameter 与 buffer 的 SHA-256（含 RoPE cache、attention scale 等）。
- 结果：三个 rank 全部 **0 差异**：
  - PP0：85 parameters + 49 buffers = 134 tensors
  - PP1：84 parameters + 49 buffers = 133 tensors
  - PP2：87 parameters + 49 buffers = 136 tensors
- 另外，vLLM 侧 `MODEL_CONTENT_AUDIT` 提取对比：baseline v26 与 shared v29 共 255 个参数 + 147 个 buffer 哈希全部 0 差异（`model.layers.0.self_attn.qkv_proj.weight/bias` 等逐一相等）。
- 504 个初始 adapter 张量与 HF adapter 内容一致（见 `META_IPC_VALIDATION.md`）。

---

## 4. 27B 双基座精度 A/B

### 4.1 同一份 BF16 权重准备

- 原始目录：`/opt/models/Qwen3.8-27B-FP8`，dtype 直方图为 **1199 个 BF16 + 407 个 `F8_E4M3`**，407 个 FP8 权重均带 128×128 block 的 `weight_scale_inv`。FP8 以 `float8_e4m3` 存储，不是 `uint8`。
- 转换脚本：`diagnostics/dequant_fp8_to_bf16.py`，复用 Megatron-Bridge 的 `dequantize_fp8_scale_inv` 对 407 个 FP8 权重反量化后转 BF16，删除全部 scale 键，并从 `config.json` 移除 `quantization_config`、设 `dtype=bfloat16`。
- 输出目录：`/opt/models/Qwen3.8-27B-BF16-DEQUANT`，三节点同路径同步。校验结果：1199 个张量全部为 `torch.bfloat16`，0 个 FP8 / uint8，0 个 scale 键；抽查 `layers.21.linear_attn.in_proj_qkv.weight` 与 Bridge 反量化公式的 BF16 最大绝对差为 `0.0`。
- 两臂加载同一目录：原生臂由 vLLM 独立从磁盘加载（`load_format=auto`，`gqa_interleaved`）；共享臂由 Megatron 加载并通过 CUDA IPC 绑定给 vLLM（`load_format=megatron_ipc`，`projection_contiguous`，`copied_base_bytes=0`）。

### 4.2 本次 temp=1.0 / `top_k=1` / `raw_logprobs` 运行

**对齐对 native a vs shared a**（两臂均 exit 0）：

- rollout 输出：两臂均 3/3 条 107 字符、逐字一致；output 合并 SHA-256 均为
  `5f5d7ab92b0d9a9322d9782a243fd4a530ef3f66909b6f380f77f17d7122f741`；
  full JSON record SHA 均为 `98151e6180e4af9f8ddd74f94e120ab6ec79e12866317b69c1f1726be2289e3b`。
- 非退化指标：`response_length/mean=64`；`actor/entropy=0.216287657619`（两臂逐位相同）；`training_log_ppl=0.0940316915512085`（两臂逐位相同）；rollout logprob 均值约 0.09（不是 one-hot 0）；无 NaN/Inf。
- vLLM 侧差异：

| 指标 | native a | shared a | 差 |
|---|---:|---:|---:|
| `rollout_corr/rollout_log_ppl` | 0.09169178456068039 | 0.09058649092912674 | 0.001105293632 |
| `rollout_corr/log_ppl_abs_diff` | 0.002339909551665187 | 0.0034452006220817566 | 0.001105291070 |
| `training/rollout_logprobs_diff_mean` | 0.004543375689536333 | 0.0054940469563007355 | 0.000950671267 |
| `training/rollout_logprobs_diff_max` | 0.06646060943603516 | 0.09852981567382812 | 0.032069206238 |
| `training/rollout_logprobs_mismatch_count` | 183 | 180 | 3 |
| `training/rollout_actor_probs_pearson_corr` | 0.9984176754951477 | 0.998473048210144 | 0.000055373 |

- actor 侧完整指标逐位相同（`actor/entropy`、`training_ppl`、`training_log_ppl`、`response_length`、`global_seqlen` 等），说明在相同 token 序列下共享基座/actor 数值完全一致；差异只在 vLLM 侧 BF16 logprob 计算。
- 共享臂三 rank binding：`bound_bytes` 合计 `54,713,461,728` B（约 50.955 GiB，不含 MTP）；params 550/227/215（PP0/PP1/2）；三 rank `copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 12 次，0 FAIL。`transformed_names` 为 `linear_attn.norm.weight` 共 17+15+16=48 个，通过 `add_fp32` 延迟 +1（Megatron 零中心 norm）且消费者侧走常规 GDN/norm 路径。

**同臂复跑非确定性对照**：

- native a vs native b：3 条输出只有 1/3 完全一致（native b 字符长度 `[101, 101, 107]`，native a `[107,107,107]`）；b 的 `training_log_ppl=0.119434` vs a `0.094032`。
- shared a vs shared b：3 条输出只有 2/3 完全一致（shared b `[107,107,101]`，shared a `[107,107,107]`）；b 的 `training_log_ppl=0.106733` vs a `0.094032`。
- 两条同臂复跑都在近等概率 token 处发生 argmax 翻转，且翻转位置不同；因此跨臂在默认模式下出现的少数 token 分叉、以及 rollout logprob 的 `1e-3` 级波动，不能归因于共享基座引入退化。各运行 `training/rollout_logprobs_diff_mean` 范围：native `0.004543–0.004669`，shared `0.005030–0.005494`（大部分来自不同 token 序列与 BF16 归约；对齐同 token 差异 ~0.00095）。

**27B `full_determinism` 尝试**：

- `prec-27b-native-det-20261217-a` exit 1，根因明确：`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.`（vLLM 在启动阶段拒绝 27B 的 GDN 线性注意力层）。该轮作废，不进入精度结论；因此 27B 没有与 3B 2.1 完全同规格的逐位确定性复核。

### 4.3 历史补充对照 run e（保留，仅作旁证）

`q38-27b-precision-bf16-{native,shared}-20261217-e`：同 BF16 目录，PP3/TP1/DP1、KV 512 MiB、eager、`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`、1 step，未落盘 rollout dump（由 actor 重算指标推断 token 一致）。

| 指标 | 原生臂 | 共享臂 |
|---|---:|---:|
| `rollout_corr/training_ppl` | 1.0108892917633057 | 1.0108892917633057 |
| `rollout_corr/training_log_ppl` | 0.010830424726009369 | 0.010830424726009369 |
| `rollout_corr/rollout_log_ppl` | 0.0918814167380333 | 0.09179327636957169 |
| `rollout_corr/rollout_log_ppl` 差 | — | 8.81e-5 |
| `training/rollout_logprobs_diff_max` | 0.9347905516624451 | 0.9360480308532715 |
| `training/rollout_logprobs_diff_mean` | 0.08105098456144333 | 0.08096284419298172 |

- 该组 `TEMPERATURE=0` 导致 actor `compute_log_prob` 把温度替换为 `1e-8`，actor `training_log_ppl≈0.0108`、`entropy=0` 为退化负载，不可用于 actor-vs-rollout 精度门槛；仅记录 vLLM 侧 rollout logprob 在该组下差 `8.8e-5`。新组用 `TEMPERATURE=1.0 + top_k=1 + raw_logprobs` 解决了 actor 退化问题，且有了 rollout JSONL/SHA 直接证据。
- 原始 FP8 原生 vs BF16 共享的 `q38-27b-precision-{native,shared}-20261217-a` 权重精度不同，**不用于严格 parity 结论**；前四次 BF16 原生尝试 `-a/b/c/d` 因目录同步/FP8 转换错误失败，均不用于结论。

---

## 5. 证据文件

- 3B 默认：`logs/prec-3b-{native,shared}-20261217-a.log`、`results/prec-3b.summary.json`
- 3B 严格：`logs/prec-3b-{native,shared}-det-20261217-a.log`、`results/prec-3b-det.summary.json`
- 27B 默认/复跑：`logs/prec-27b-{native,shared}-20261217-{a,b}.log`、`results/prec-27b.summary.json`、`results/prec-27b-{native,shared}-rerun.summary.json`
- 聚合：`results/PRECISION_AB_3B_27B.summary.json`
- 失败尝试（排除）：`logs/prec-27b-native-det-20261217-a.log`、`results/prec-27b-native-det-20261217-a.exit-code`
- 历史 27B run e：`logs/q38-27b-precision-bf16-{native,shared}-20261217-e.log`、`results/q38-27b-precision-bf16-{native,shared}-20261217-e.exit-code`
- BF16 转换脚本：`diagnostics/dequant_fp8_to_bf16.py`
- 3B 张量/内容审计来源：`logs/q25-3b-baseline-content-v26.log`、`logs/q25-3b-meta-raw-base-v29.log`
- 3B 历史 greedy 来源：`logs/q25-3b-ab-baseline-greedy.log`、`logs/q25-3b-clean-eager-v31.log`、`logs/q25-3b-piecewise-v33.log`、`logs/q25-3b-nccl-ch1-kv64m-greedy-v44.log`
- 3B 历史训练指标来源：`logs/q25-3b-meta-piecewise-4step-v34.log`、`logs/q25-3b-nccl-ch1-kv64m-4step-v43.log`、`results/memory-reduction-v44-derived.json`
