# 3B / 27B 精度对照记录

日期：2026-12-17

本文件记录同权重 BF16 A/B 的 precision-only 推理/actor 前向对照、训练 parity（有梯度）与扩展精度样本。**结论严格区分“单 prompt/单步/零梯度前向”与“有梯度训练 parity”**；正式 `perfmem-*` 性能/内存归档不被本文件覆盖，precision/parity-only 配置也不混入正式 perfmem 结论。

## 0. 口径与结论边界

- **3B 严格组（单 prompt、单步、零梯度）**：`FULL_DETERMINISM=true` 下两臂 3/3 条 768-token 输出逐字一致、output SHA 相同、所有精度指标逐位相同。该组只有 **1 个 prompt、1 个训练步、零梯度**，且 `top_k=1` 下 `n=3` 的 3 条输出是**确定性重复样本，不是 3 个独立样本**。因此只能表述为：**在单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异**；不能写成通用“训练精度零退化”。
- **3B 默认组（非 deterministic）**：出现近等概率 token 分叉；这与 27B 同臂复跑观察到的非确定性一致，但 **3B 默认组尚无同臂复跑直接证据**，不能写成“已证明不是共享基座引入”。
- **27B 默认组**：对齐样本 actor 指标逐位相同，vLLM rollout logprob 约 `1.1e-3` 差；同臂复跑确实出现非确定性，但该 `1.1e-3` **包含 GDN fused→常规 triton 路径与 `linear_attn.norm.weight` 的 `add_fp32` 延迟变换差异**，不能仅用同臂复跑排除。结论限定为“未观察到精度退化”，不宣称逐 token 位级一致。
- **有梯度训练 parity**：固定响应 fixture 保证组内 reward 方差、非零 advantage、非零梯度；两臂比较 gradient/adapter/optimizer 状态 hash 与数值 delta。**正式 native 的 `gqa_interleaved` 与 shared 的 `projection_contiguous` 不是同一 Megatron actor 计算路径**；对齐 layout 的 `native-contig` 与 shared 在 3B/27B、单 prompt 3 步和多 prompt 4 步上均逐位一致。正式 native vs shared 的差异是路径差异，不是共享基座退化证据。
- **扩展样本**：4 个不同 prompt，每题固定 1 个正确 + 2 个错误响应（scores `[1,0,0]`），4 步均非零 advantage、非零梯度；覆盖正确/错误答案、多 prompt、非零 advantage step。固定响应运行使用 `CALCULATE_LOG_PROBS=false`，只评估 actor/训练前向与优化器路径，不用于 vLLM rollout logprob 对照；vLLM rollout logprob 对照仍由单独的 `top_k=1`/`raw_logprobs` 运行提供。

## 1. Precision-only 与训练 parity 运行矩阵

公共配置：同模型目录、同 LoRA adapter（frozen unmerged，rank 8 / alpha 32）、PP3/TP1/DP1、`param_offload=false`、`optimizer_offload=false`、`NCCL_MIN/MAX_NCHANNELS=1`、`IGNORE_EOS=true`、`FILTER_GROUPS=false`、`n=3`、seed=42、`SAVE_FREQ=-1`、`ROLLOUT_DATA_DIR` 独立目录。

| 类别 | 模型/臂 | run | 目的 / 结果 |
|---|---|---|---|
| precision-only 默认 | 3B native / shared | `prec-3b-native-20261217-a` / `prec-3b-shared-20261217-a` | 单 prompt/单步/零梯度；默认非确定性，近等概率 token 分叉；有效但仅作补充 |
| precision-only 严格 | 3B native / shared | `prec-3b-native-det-20261217-a` / `prec-3b-shared-det-20261217-a` | `FULL_DETERMINISM=true`；3/3 输出一致、精度指标逐位相同；仅限单 prompt/单步/零梯度前向 |
| precision-only 默认 | 27B native / shared | `prec-27b-native-20261217-a` / `prec-27b-shared-20261217-a` | 同 BF16 目录；actor 指标逐位相同，vLLM rollout logprob 差约 `1.1e-3`；未观察到精度退化 |
| 同臂复跑 | 27B native a/b、shared a/b | `prec-27b-native-20261217-b` / `prec-27b-shared-20261217-b` | 同臂复跑出现近等概率 token 分叉；证明默认运行存在非确定性 |
| 失败尝试 | 27B native + `FULL_DETERMINISM=true` | `prec-27b-native-det-20261217-a` | exit 1：`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.`；排除 |
| 训练 parity（单 prompt×3 行） | 3B native(正式 gqa) / native-contig / shared | `parity-3b-native-20261217-a` / `parity-3b-native-contig-20261217-a` / `parity-3b-shared-20261217-a` | 3 步；fixed 64-token 响应 `[917,0,1]`、scores `[1,0,0]`；native-contig 与 shared 的 grad/adapter/optimizer hash 与 delta 逐位一致；正式 gqa 路径不同 |
| 训练 parity（单 prompt×3 行） | 27B native-contig / shared | `parity-27b-native-contig-20261217-a` / `parity-27b-shared-20261217-a` | 3 步；hash 逐位一致；旧 dump 因 16M delta 上限无数值 delta，已由下行重跑补齐 |
| 训练 parity delta 重跑 | 27B native-contig / shared | `parity-27b-native-contig-delta-20261217-a` / `parity-27b-shared-delta-20261217-a` | 3 步；adapter/optimizer 数值 delta 逐位一致；shared 内容/版本审计稳定 |
| 扩展样本（4 prompt×4 步） | 3B native-contig / shared | `prec-3b-multiprompt-native-contig-20261217-a` / `prec-3b-multiprompt-shared-20261217-a` | 4 个不同 prompt，每题 1 正确+2 错误，scores `[1,0,0]`，非零 advantage/梯度；244 个精度/训练指标逐位相同；shared 审计通过 |
| 扩展样本（4 prompt×4 步） | 27B native-contig / shared | `prec-27b-multiprompt-native-contig-20261217-a` / `prec-27b-multiprompt-shared-20261217-a` | 同上；244 个精度/训练指标逐位相同；shared 审计通过 |

聚合文件：
- 精度：`results/PRECISION_AB_3B_27B.summary.json`、`results/prec-3b.summary.json`、`results/prec-3b-det.summary.json`、`results/prec-27b.summary.json`、`results/prec-27b-native-rerun.summary.json`、`results/prec-27b-shared-rerun.summary.json`、`results/prec-3b-multiprompt.summary.json`、`results/prec-27b-multiprompt.summary.json`
- 训练 parity：`results/TRAIN_PARITY_3B_27B.summary.json`、`results/train_parity/<run>/rank{0,1,2}.jsonl`

---

## 2. 3B 精度与训练 parity

### 2.1 `full_determinism=true` 严格组（原生 vs 共享）

- 两臂均 exit 0；`response_length/mean=768`；`critic/rewards/mean=1.0`；无 NaN/Inf。
- 3 条输出为 `top_k=1` 下的确定性重复样本；两臂 3/3 条逐字一致，output 合并 SHA-256 均为
  `d3dc8230719c64c32f7778977f81e84a2988c21dbef4558c6eeb8f7528569602`；
  full JSON record SHA-256 均为 `daed1893809cd5a86facb06617298492cf026d2ad0ba010f6b1f57e2e5702a78`。
- 95 个日志指标字段中仅 13 个不同，全部为计时/CPU 内存类字段；所有精度指标逐位相同：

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

- 共享臂三 rank binding：`bound_bytes` 合计 `6,794,207,232` B（约 6.328 GiB）；params 85/84/86（PP0/PP1/PP2）；真实计算的 `copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 共 12 次，0 FAIL。
- **结论范围**：单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异。该组不是有梯度训练精度证明。

### 2.2 默认（非 deterministic）组（补充）

- 两臂均 exit 0，3 条响应均 768 token，reward 均为 `1.0`，无 NaN/Inf。
- rollout 输出字符长度：native `[1115, 1098, 1107]`，shared `[1125, 1117, 1117]`；输出文本在近等概率格式 token 处分叉（按 tokenizer 对齐约第 70/153 token），两臂均解出正确答案。
- 指标差（shared - native）：`actor/entropy` `0.505706→0.506790`（+0.00108）；`training_log_ppl` `0.227591→0.227047`（-0.000544）；`rollout_log_ppl` `0.228041→0.227352`（-0.000690）；`training/rollout_logprobs_diff_mean` `0.008039→0.008315`（+0.000276）；`logprobs_mismatch_count` `2189→2185`。
- **解释边界**：默认模式下 vLLM 批调度/批次 shape 会改变 BF16 归约顺序，导致近等概率 token 的 argmax 分叉；27B 同臂复跑直接证明同类分叉可在同一臂发生。3B 默认组尚无同臂复跑直接证据，因此只表述为“与 27B 同臂非确定性一致”，不写成“已证明不是共享基座引入”。

### 2.3 有梯度训练 parity（单 prompt×3 行，3 步）

固定 fixture：`diagnostics/parity_fixtures/train-parity-one-prompt-x3.parquet` + `fixed-responses-3b.json`；固定 64-token 响应 `[917, 0, 1]`、scores `[1.0, 0.0, 0.0]`；每步 reward 均值 `0.3333`，advantage 范围约 `-0.5773 ~ 1.1547`，`grad_norm` 约 `3.9 / 4.8 / 2.7`，非零梯度；`actor/loss≈5.96e-8` 是 GRPO 在 ratio=1、等长序列、组内 advantage 和为 0 时的自然结果，梯度 hash/norm 才是主要判据。

| 对照 | gradient hash | adapter before/after hash | optimizer before/after hash | adapter delta | optimizer delta |
|---|---|---|---|---|---|
| 3B native-contig vs shared（3 rank×3 步） | 逐位一致 | 逐位一致 | 逐位一致 | l2/max_abs 一致 | 第 2–3 步 l2/max_abs 一致；第 1 步旧 dump 未记录 initial-state delta |
| 3B 正式 native(gqa) vs shared（3 rank×3 步） | 不一致 | 不一致 | 不一致 | 数值不同 | 数值不同 |

- 3B native-contig 与 shared 的 step 1/2/3 adapter delta l2（rank0）约 `0.01745 / 0.01942 / 0.01876`，step 2/3 optimizer delta l2 约 `0.07241 / 0.06489`；两臂完全相同。
- 正式 native 的 `gqa_interleaved` 与 shared 的 `projection_contiguous` 使 Megatron actor 的 QKV 存储/计算路径不同；因此正式 native vs shared 的梯度差异是**路径差异**，不能归因于共享基座。对齐 layout 后（native-contig vs shared）逐位一致。

### 2.4 扩展精度样本：4 prompt、正确/错误、非零 advantage（4 步）

- fixture：`diagnostics/parity_fixtures/train-parity-4prompts.parquet`（4 个不同 prompt，ground truth 依次为 `917, 1760, 44, 3901`）+ `fixed-responses-multi-3b.json`。
- 每个 prompt 固定 3 条 64-token 响应：1 条正确（`The final answer is \boxed{gt}.`）+ 2 条错误（`0`、`1`），scores `[1.0, 0.0, 0.0]`；4 步 reward 均值均为 `0.3333`，`critic/advantages/max=1.154698`、`min=-0.577349`（非零 advantage），`actor/grad_norm` 依次约 `3.915 / 4.774 / 2.728 / 4.154`（非零梯度）。
- 两臂（native-contig vs shared）均 exit 0；4 步全部 244 个精度/训练指标字段逐位相同（仅 52 个计时/CPU 内存/吞吐类非精度字段不同）；`actor/loss=5.960464477539063e-08`、`actor/entropy` 约 `0.5125 / 0.5471 / 0.5404 / 0.5847` 逐位一致。
- 训练 parity dump：4 步×3 rank 的 gradient/adapter/optimizer before/after hash 以及 adapter/optimizer delta（含 step 1 的 optimizer initial-state delta）全部逐位一致。
- 共享臂三 rank binding 合计 `6,794,207,232` B，`copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 30 次、0 FAIL；`VERL_BASE_CONTENT_AUDIT=1` 记录 30 条（3 rank×3 阶段，各 rank 的 `after_bind`/`before_remove_lora`/`after_adapter_sync` 内容与 `_version` 哈希稳定）。
- 该组 `CALCULATE_LOG_PROBS=false`，用于 actor/训练前向与优化器路径 parity，不用于 vLLM rollout logprob 对照；vLLM rollout logprob 对照见 2.1/2.2。

---

## 3. 3B 历史权重/张量审计（保留）

- 对比运行：`q25-3b-baseline-content-v26`（独立 loader 基线）与 `q25-3b-meta-raw-base-v29`（共享基座）。
- 对比内容：三 rank 各自的 PP-local 基座 parameter 与 buffer 的 SHA-256（含 RoPE cache、attention scale 等）。
- 结果：三个 rank 全部 **0 差异**：PP0 85 params + 49 buffers；PP1 84 params + 49 buffers；PP2 87 params + 49 buffers。
- vLLM 侧 `MODEL_CONTENT_AUDIT`：baseline v26 与 shared v29 共 255 个参数 + 147 个 buffer 哈希全部 0 差异。
- 504 个初始 adapter 张量与 HF adapter 内容一致（见 `META_IPC_VALIDATION.md`）。

---

## 4. 27B 精度与训练 parity

### 4.1 同一份 BF16 权重准备

- 原始目录 `/opt/models/Qwen3.8-27B-FP8`：1199 个 BF16 + 407 个 `F8_E4M3` 权重（带 128×128 block `weight_scale_inv`）。
- 转换脚本 `diagnostics/dequant_fp8_to_bf16.py`，输出 `/opt/models/Qwen3.8-27B-BF16-DEQUANT`，三节点同路径同步；校验 1199 个张量全部 BF16、0 FP8/uint8、0 scale 键；抽查 `layers.21.linear_attn.in_proj_qkv.weight` 与 Bridge 反量化公式最大绝对差 `0.0`。
- 两臂加载同一目录：native 由 vLLM 独立从磁盘加载（`load_format=auto`、`gqa_interleaved`、默认 fused GDN）；shared 由 Megatron 加载并通过 CUDA IPC 绑定（`load_format=megatron_ipc`、`projection_contiguous`、`linear_attn.norm.weight` 走 `add_fp32` 延迟变换、关闭 fused GDN decode 走常规 triton 路径）。

### 4.2 单 prompt 默认组（temp=1.0 / top_k=1 / raw_logprobs）

**对齐对 native a vs shared a**（两臂均 exit 0）：

- 3 条输出是 `top_k=1` 下的确定性重复样本；两臂 3/3 条 107 字符逐字一致；output 合并 SHA-256 均为 `5f5d7ab92b0d9a9322d9782a243fd4a530ef3f66909b6f380f77f17d7122f741`；full JSON record SHA 均为 `98151e6180e4af9f8ddd74f94e120ab6ec79e12866317b69c1f1726be2289e3b`。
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

- actor 侧完整指标逐位相同（相同 token 序列下共享基座/actor 数值一致）；差异只在 vLLM 侧 BF16 logprob 计算。共享臂 `bound_bytes` 合计 `54,713,461,728` B（约 50.955 GiB，不含 MTP）；params 550/227/215；真实计算的 `copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 12 次，0 FAIL；`transformed_names` 为 `linear_attn.norm.weight` 共 48 个。
- **1.1e-3 的归因边界**：它包含 GDN fused→常规 triton 路径与 norm `add_fp32` 延迟变换差异，不只是同臂非确定性；不能写成“已证明由非确定性单独解释”。

**同臂复跑非确定性对照**：

- native a vs native b：3 条输出只有 1/3 完全一致（b 字符长度 `[101, 101, 107]`）；b 的 `training_log_ppl=0.119434` vs a `0.094032`。
- shared a vs shared b：3 条输出只有 2/3 完全一致（b `[107, 107, 101]`）；b 的 `training_log_ppl=0.106733` vs a `0.094032`。
- 两条同臂复跑都在近等概率 token 处发生 argmax 翻转，说明默认 vLLM 运行存在与共享无关的数值非确定性；但它不能单独排除 GDN/norm 路径差异。各运行 `training/rollout_logprobs_diff_mean` 范围：native `0.004543–0.004669`，shared `0.005030–0.005494`。

**27B `full_determinism` 尝试**：

- `prec-27b-native-det-20261217-a` exit 1：`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.`；该轮排除，不进入结论。27B 没有与 3B 2.1 完全同规格的逐位确定性复核。

### 4.3 有梯度训练 parity（单 prompt×3 行，3 步）

固定 fixture 同 3B：`fixed-responses-27b.json`，3 条 64-token 响应 `[917, 0, 1]`、scores `[1.0, 0.0, 0.0]`；每步 reward 均值 `0.3333`，advantage 非零，`grad_norm` 约 `19.48 / 22.95 / 22.30`；`actor/loss≈5.96e-8` 为 GRPO ratio=1 的自然结果。

- 27B native-contig vs shared：3 rank×3 步的 gradient/adapter/optimizer before/after hash 全部逐位一致；数值 adapter delta 与 optimizer delta 逐位一致（旧 dump 的 16M 上限已提高到 64M，并补齐第一步 optimizer 从空状态初始化的 delta）。
- 27B delta 重跑数值（rank0，两臂完全相同）：
  - step 1：adapter delta l2 `0.0375492`、max_abs `1.5258789e-05`；optimizer initial-state delta l2 `0.0570762`、max_abs `0.00307642`。
  - step 2：adapter delta l2 `0.0434449`、max_abs `3.0517578e-05`；optimizer delta l2 `0.0728251`、max_abs `0.00522685`。
  - step 3：adapter delta l2 `0.0293879`、max_abs `3.0517578e-05`；optimizer delta l2 `0.0675639`、max_abs `0.00237279`。
- shared 内容/版本审计：`VERL_BASE_CONTENT_AUDIT=1` 记录 3 阶段（`after_bind`/`before_remove_lora`/`after_adapter_sync`）多步稳定哈希；例如 PP0/PP1/PP2 的 `content_sha256` 分别为 `25f5ec4d...` / `b226f791...` / `fc31a60f...`，`version_sha256` 稳定；真实 `copied_base_bytes=0`。
- 与 3B 同理：27B 对齐 layout 的 native-contig vs shared 逐位一致，证明在相同 actor 计算路径下共享基座不引入梯度/更新差异；正式 native vs shared 还包含 QKV layout、GDN/norm 路径等差异。

### 4.4 扩展精度样本：4 prompt、正确/错误、非零 advantage（4 步）

- fixture：`train-parity-4prompts.parquet` + `fixed-responses-multi-27b.json`；4 个 prompt ground truth `917, 1760, 44, 3901`；每题 1 正确 + 2 错误响应，scores `[1,0,0]`；4 步 reward 均值均 `0.3333`，`critic/advantages/max=1.154698`、`min=-0.577349`，`actor/grad_norm` 依次约 `19.480 / 23.183 / 18.995 / 24.169`（非零梯度）。
- 两臂（native-contig vs shared）均 exit 0；4 步 244 个精度/训练指标字段逐位相同（仅 52 个计时/CPU 内存/吞吐类字段不同）；`actor/loss=5.960464477539063e-08`、`actor/entropy` 约 `0.1727 / 0.1018 / 0.2088 / 0.2084` 逐位一致。
- 训练 parity dump：4 步×3 rank 的 gradient/adapter/optimizer hash 及数值 delta 全部逐位一致。
- 共享臂三 rank binding：`bound_bytes` 合计 `54,713,461,728` B；`copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK` 30 次、0 FAIL；`VERL_BASE_CONTENT_AUDIT` 记录 30 条（3 rank×3 阶段），各 rank 内容/版本哈希稳定。
- 该组同样 `CALCULATE_LOG_PROBS=false`，不用于 vLLM rollout logprob 对照。

### 4.5 历史补充对照 run e（仅旁证）

`q38-27b-precision-bf16-{native,shared}-20261217-e`：同 BF16 目录、`TEMPERATURE=0`、1 step、无 rollout dump。actor 重算指标逐位相同；vLLM `rollout_log_ppl` 差约 `8.8e-5`。但 `TEMPERATURE=0` 使 actor `compute_log_prob` 使用 `1e-8`、logprob one-hot/退化，**不用于 actor-vs-rollout 精度门槛**，仅作历史旁证。

---

## 5. 总结：哪些结论已证明、哪些尚未证明

| 主张 | 证据强度 | 准确表述 |
|---|---|---|
| 3B 单 prompt/单步/零梯度前向数值差异 | 强（逐位一致） | 在单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异；`top_k=1` 的 3 条输出是重复样本 |
| 3B 有梯度训练 parity（对齐 layout） | 强（3 步 + 4 prompt 4 步，hash/数值 delta 逐位一致） | 对齐 `projection_contiguous` 的 native-contig 与 shared 梯度/adapter/optimizer 更新逐位一致 |
| 正式 3B native(gqa) vs shared | 路径不同 | 差异来自 QKV layout 等路径差异，不是共享基座退化 |
| 3B 默认组非确定性 | 间接（与 27B 同臂复跑一致） | 与 27B 同臂非确定性一致，3B 默认组尚无同臂复跑直接证据 |
| 27B 对齐样本 actor 指标 | 强（逐位一致） | 相同 token 序列下 actor 重算指标逐位相同 |
| 27B vLLM rollout logprob 1.1e-3 | 有限 | 包含 GDN/norm 实现路径差异；同臂复跑只证明存在非确定性，不能单独排除路径差异；未观察到精度退化，不宣称逐 token 位级一致 |
| 27B 有梯度训练 parity（对齐 layout） | 强（3 步 + 4 prompt 4 步，hash/数值 delta 逐位一致） | 对齐 layout 的 native-contig 与 shared 梯度/adapter/optimizer 更新逐位一致 |
| 27B 正式 native vs shared 训练差异 | 路径不同 | 包含 QKV layout、GDN fused→常规、norm `add_fp32` 等路径差异；不归因于共享基座退化 |

## 6. 证据文件

- 3B 默认：`logs/prec-3b-{native,shared}-20261217-a.log`、`results/prec-3b.summary.json`
- 3B 严格：`logs/prec-3b-{native,shared}-det-20261217-a.log`、`results/prec-3b-det.summary.json`
- 3B 多 prompt：`logs/prec-3b-multiprompt-{native-contig,shared}-20261217-a.log`、`results/prec-3b-multiprompt.summary.json`
- 27B 默认/复跑：`logs/prec-27b-{native,shared}-20261217-{a,b}.log`、`results/prec-27b.summary.json`、`results/prec-27b-{native,shared}-rerun.summary.json`
- 27B 多 prompt：`logs/prec-27b-multiprompt-{native-contig,shared}-20261217-a.log`、`results/prec-27b-multiprompt.summary.json`
- 训练 parity：`results/TRAIN_PARITY_3B_27B.summary.json`、`results/train_parity/parity-*/rank*.jsonl`、`results/train_parity/prec-*-multiprompt-*/rank*.jsonl`
- 失败尝试（排除）：`logs/prec-27b-native-det-20261217-a.log`、`results/prec-27b-native-det-20261217-a.exit-code`
- 历史 27B run e：`logs/q38-27b-precision-bf16-{native,shared}-20261217-e.log`
- BF16 转换脚本：`diagnostics/dequant_fp8_to_bf16.py`
- 3B 张量/内容审计来源：`logs/q25-3b-baseline-content-v26.log`、`logs/q25-3b-meta-raw-base-v29.log`
- 固定响应 fixture：`diagnostics/make_training_parity_fixtures.py`、`diagnostics/make_multi_prompt_precision_fixtures.py`、`diagnostics/parity_fixtures/`
- 汇总脚本：`diagnostics/summarize_precision.py`、`diagnostics/summarize_training_parity.py`

---

## 2026-12-18 精度闭环补充：3B 默认组同臂复跑（C 组）

补充运行：3B 默认配置 native ×3（`clos-3b-c-native-r1/r2/r3`）与 shared ×3（`clos-3b-c-shared-r1/r2/r4`）；`shared-r3` 因 teardown 出现 `Worker proc ... died unexpectedly` 按严格规则排除并由 `shared-r4` 替代。详细数据见 `results/precision_closure/REPORT.md` 与 `ANALYSIS_3B_C.json`。

结论：C 组**未通过**预注册判据。预注册 sample-level mean rollout/old logprob 在 step1、step2 均超过同臂波动；共同 prompt `824ca505...` 的 step1 对齐对照中 `training/rollout_logprobs_diff_mean` 跨臂差 `0.0086975 >` 同臂波动 `0.0041033`，reward/长度/熵等也显示系统性差异（shared 三次均出现长响应并降低平均 reward）。默认组存在 `SHUFFLE=true` 跨运行 prompt 选择差异（`native-r3` step1、`shared-r4` step2），且默认 native/shared 本身包含 layout/GDN/norm 路径差异。因此前面“尚无同臂复跑”的旧表述不删除为“已证明不是共享基座引入”：现在已有同臂复跑，但跨臂差异仍超出同臂波动；Phase B 的对齐确定性主实验逐位一致只证明对齐路径，不外推到默认配置。
