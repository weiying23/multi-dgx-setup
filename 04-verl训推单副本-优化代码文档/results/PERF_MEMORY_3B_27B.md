# 3B / 27B 性能与整机内存 A/B 对比

日期：2026-12-17

本报告对比同一份 BF16 权重下：

- 原始框架：vLLM 独立加载第二份权重；
- 优化框架：Megatron 单基座 + 同节点 CUDA IPC 导出/绑定给 vLLM（`copied_base_bytes=0`）。

所有数字均来自本轮实测日志与 2 秒三节点整机内存采样；历史归档与已作废组未混入。原始汇总 JSON：

- 每轮：`results/perfmem-*.summary.json`
- 聚合：`results/PERF_MEMORY_3B_27B.summary.json`

## 1. 实验配置

| 项 | 3B | 27B |
|---|---|---|
| 权重 | `Qwen2.5-3B-Instruct` BF16（safetensors 5.748 GiB） | `/opt/models/Qwen3.8-27B-BF16-DEQUANT`（两臂共用；全部 safetensors 51.75 GiB，IPC 绑定不含 MTP 约 50.96 GiB） |
| 负载 | 4 步，3 输出/题，`MAX_RESPONSE_LENGTH=768` | 4 步，3 输出/题，`MAX_RESPONSE_LENGTH=64` |
| 采样 | `TEMPERATURE=1.0` | `TEMPERATURE=0` |
| 其他 | `IGNORE_EOS=true`、`FILTER_GROUPS=false`、`KV_CACHE_BYTES=67108864`、NCCL 通道=1、seed=42、保存关闭 | `IGNORE_EOS=true`、`FILTER_GROUPS=false`、eager、`KV_CACHE_BYTES=536870912`、NCCL 通道=1、seed=42、保存关闭 |
| 并行/约束 | PP3/TP1/DP1`，单基座，frozen unmerged LoRA，`param_offload=false`，`optimizer_offload=false` | 同左 |
| native 臂 | `load_format=auto`、`gqa_interleaved`、vLLM 默认 graph（`FULL_AND_PIECEWISE`）；无 IPC binding | `load_format=auto`、`gqa_interleaved`、eager；无 IPC binding |
| shared 臂 | `load_format=megatron_ipc`、`projection_contiguous`、强制 `PIECEWISE`；绑定 audit OK | `load_format=megatron_ipc`、`projection_contiguous`、eager；绑定 audit OK |
| 有效轮次 | native a/b；shared a/b + c（第三轮用于长尾复核） | native a/b；shared a/b |

内存口径：

- 三节点每 2 秒采 `MemTotal - MemAvailable`，单位 GiB。
- **基线**：实验命令启动前约 5 秒起采样，监控首个样本的三节点合计。
- **同刻三节点合计峰值**：以 node1 样本为锚点，与 node2/node3 最近时刻样本（≤8 秒）配对后求和的最大值。
- **相对基线增量** = 同刻合计峰值 - 基线合计。
- **逐节点峰值之和**与同刻合计峰值分开列，二者不一定相等。
- phase 窗口为 marker 定义的 `rollout` 与 `update_actor`，表内为窗口内**逐节点峰值之和**（非严格同刻）。

## 2. 关键结果

| 模型/臂 | 同刻峰值合计 GiB（均值，范围） | 基线合计 GiB | 峰值增量 GiB（均值，范围） | vLLM 加载合计 GiB | 稳态 step 中位数 s（正常范围） |
|---|---:|---:|---:|---:|---:|
| 3B native | 69.89 (69.73–70.05) | 21.75–21.86 | 48.08 (47.86–48.30) | 6.41 (1.75/2.33/2.33) | 41.74 (41.59–41.92) |
| 3B shared | 64.24 (63.59–64.73) | 21.81–22.69 | 42.14 (41.78–42.60) | 0.06 (0.02/rank) | 43.72 (41.79–43.82) |
| 27B native | 177.84 (177.43–178.26) | 21.82–22.65 | 155.60 (155.60–155.61) | 57.97 (20.65/18.3/19.02) | 26.09 (26.02–26.27) |
| 27B shared | 118.64 (118.21–119.06) | 22.66–22.72 | 95.94 (95.49–96.40) | 0.51 (0.17/rank) | 26.26 (25.96–26.30) |

稳态定义：3B 取 step 2–4（step 1 为预热；shared 有 1 个长尾步 86.4 s gen / 89.85 s step，未计入正常范围）；27B 取 step 3–4（step 1–2 含首次调用/过渡开销）。

**差值汇总**

- **3B**：同刻峰值均值 **-5.64 GiB（-8.1%）**，峰值增量均值 **-5.94 GiB（-12.4%）**，vLLM 模型加载合计 **6.41 → 0.06 GiB**（-6.35 GiB）。
  - 3B 降幅绝对值小是因为本轮是**一个 vLLM PP3 副本**，其独立加载的模型合计就只有 6.41 GiB；去掉第二份权重最多只能省约 6.35 GiB，实测已接近该上限（约 89–94%）。3B 整机峰值里固定开销（启动前基线约 21.8 GiB、Ray/Python/vLLM/actor 运行时、CUDA/分配器、激活等）占主导，所以相同量级的节省在百分比上远小于 27B。
  - 若采用历史讨论中的 3 个独立 PP1 副本，重复权重上限才是约 3×5.82 GiB，但本轮拓扑不是该配置，不能套用该上限。
- **27B**：同刻峰值均值 **-59.21 GiB（-33.3%）**，峰值增量均值 **-59.66 GiB（-38.3%）**，vLLM 模型加载合计 **57.97 → 0.51 GiB**（-57.46 GiB）。
- 27B shared 增量约 95.94 GiB，约为整份 BF16 权重 51.75 GiB 的 **1.85×**；native 增量 155.60 GiB 约为 **3.01×**；节省的 59.66 GiB 约等于 **1.15×** 整份权重。

## 3. 27B 详细数据

### 3.1 内存与加载

| run | 基线 | node1 峰值 | node2 峰值 | node3 峰值 | 逐节点峰值和 | 同刻峰值合计 | 增量 | vLLM 加载 GiB (rank0/1/2) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native a | 21.825 | 62.896 | 55.857 | 58.920 | 177.673 | 177.426 | 155.601 | 20.65 / 18.30 / 19.02 |
| native b | 22.654 | 63.450 | 53.220 | 61.640 | 178.310 | 178.260 | 155.606 | 20.65 / 18.30 / 19.02 |
| shared a | 22.661 | 51.677 | 36.741 | 37.652 | 126.070 | 119.061 | 96.400 | 0.17 / 0.17 / 0.17 |
| shared b | 22.724 | 47.520 | 33.510 | 37.640 | 118.670 | 118.211 | 95.487 | 0.17 / 0.17 / 0.17 |

- shared 臂两 rank binding 日志均 `copied_base_bytes=0`；三 rank `bound_bytes` 合计约 50.96 GiB，与不含 MTP 的 27B BF16 权重一致。
- phase 窗口（逐节点峰值之和，GiB）：
  - native：`rollout` 176.73–177.22；`update_actor` 177.32–177.35。
  - shared：`rollout` 118.06–118.12；`update_actor` 118.29–118.32。

### 3.2 性能

每步均值（两轮 native / 两轮 shared）：

| step | gen native / shared (s) | old_log_prob native / shared (s) | update_actor native / shared (s) | update_weights native / shared (s) | step native / shared (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 32.75 / 32.82 | 6.96 / 6.95 | 5.22 / 5.26 | 1.26 / 1.39 | 46.22 / 46.46 |
| 2 | 19.12 / 22.14 | 4.41 / 4.21 | 5.59 / 5.61 | 1.36 / 1.43 | 30.51 / 33.43 |
| 3 | 22.13 / 22.14 | 0.76 / 0.77 | 1.92 / 1.91 | 1.32 / 1.45 | 26.16 / 26.30 |
| 4 | 22.13 / 22.13 | 0.74 / 0.72 | 1.87 / 1.90 | 1.32 / 1.31 | 26.08 / 26.09 |

稳态（step 3–4 全部轮次）中位数与范围：

| 指标 | 27B native | 27B shared |
|---|---:|---:|
| `timing_s/gen` | 22.131 s (22.124–22.134) | 22.137 s (22.124–22.143) |
| `timing_s/old_log_prob` | 0.739 s (0.731–0.774) | 0.738 s (0.718–0.790) |
| `timing_s/update_actor` | 1.891 s (1.868–1.936) | 1.907 s (1.885–1.918) |
| `timing_s/update_weights` | 1.318 s (1.244–1.396) | 1.422 s (1.197–1.472) |
| `timing_s/step` | 26.093 s (26.024–26.268) | 26.258 s (25.957–26.298) |

生成吞吐（每步 3×64=192 个响应 token 计算）：稳态 gen 吞吐 native 约 **8.68 tok/s**，shared 约 **8.67 tok/s**；按 step 时间约 **7.36 / 7.31 tok/s**。日志 `perf/throughput`（tok/s/GPU）稳态 step 3–4 均值约 6.1 / 5.6（两臂基本一致）。step 2 native a 的 gen=16.10 s 为单次偏快样本，native b 为 22.14 s；因此 steady 结论以 step 3–4 为准。

### 3.3 数值门槛

- 4 个正式 run 全部 exit 0；每步 `response_length/mean=64`；无 NaN/Inf；token 数一致。
- 四个 run（native a/b、shared a/b）**4 步 rollout 输出合并 SHA-256 完全一致**：`1c294aa302e47d98077a497ba0a97c226e3404385ab3c161a6f3a9ed05a45e46`。
- shared 臂 3 rank 全部 `copied_base_bytes=0`，`MEGATRON_BASE_AUDIT_OK` 通过（审计参数数 215/227/550）。
- 口径限制：本配置 `TEMPERATURE=0`，actor `compute_log_prob` 的 logits 温度被替换为 `1e-8` 后呈 one-hot，step 2–4 出现 `training_ppl=1.0`/`training_log_ppl=0.0`（两臂一致），因此**不把这两项作为多步 actor-vs-rollout 精度指标**；本组精度证据采用 rollout token SHA 完全一致及 rollout logprob 指标稳定。另因 3 个 greedy 输出相同且奖励全 0，`actor/grad_norm=0`，本组代表零梯度更新负载。
- 精度补充（独立 precision-only 运行，与上述 4 个正式 perfmem run 隔离）：`results/PRECISION_PARITY_3B_27B.md` 记录的 27B `prec-27b-{native,shared}-20261217-a`（`TEMPERATURE=1.0`、`top_k=1`、`raw_logprobs`、1 step/64 token）两臂 3/3 输出逐字一致（output SHA 相同）、actor logprob 逐位相同；vLLM `rollout_log_ppl` 差约 `1.1e-3`。同配置同臂复跑 native a/b 有 2/3 条输出不一致、shared a/b 有 1/3 条不一致，均为近等概率 token 分叉，说明该差异处于 vLLM 默认运行的批调度/BF16 数值非确定性范围内；`full_determinism` 因 vLLM 不支持 `GDN_ATTN` batch-invariant 而失败，已排除。27B 结论：未观察到精度退化，但不宣称逐 token 位级一致；正式 perfmem 组结论不变。

## 4. 3B 详细数据

### 4.1 内存与加载

| run | 基线 | node1 峰值 | node2 峰值 | node3 峰值 | 逐节点峰值和 | 同刻峰值合计 | 增量 | vLLM 加载 GiB (rank0/1/2) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| native a | 21.864 | 28.630 | 18.730 | 22.890 | 70.252 | 69.725 | 47.861 | 1.75 / 2.33 / 2.33 |
| native b | 21.750 | 26.500 | 18.760 | 25.190 | 70.459 | 70.048 | 48.298 | 2.33 / 1.75 / 2.33 |
| shared a | 21.810 | 23.740 | 17.020 | 23.760 | 64.520 | 64.407 | 42.597 | 0.02 / 0.02 / 0.02 |
| shared b | 21.812 | 25.470 | 17.800 | 20.640 | 63.910 | 63.594 | 41.782 | 0.02 / 0.02 / 0.02 |
| shared c | 22.689 | 24.170 | 19.240 | 21.480 | 64.890 | 64.729 | 42.040 | 0.02 / 0.02 / 0.02 |

- 三轮 shared 腕 `MEGATRON_META_BASE_BOUND` 均 `copied_base_bytes=0`；`bound_bytes` 合计约 6.328 GiB；`MEGATRON_BASE_AUDIT_OK` 全部通过（rank 参数数 85/84/87）。
- phase 窗口（逐节点峰值之和，GiB）：
  - native：`rollout` 67.56–67.75；`update_actor` 70.10–70.23。
  - shared：`rollout` 61.46–62.43；`update_actor` 63.59–64.80。

### 4.2 性能

每步均值（2 轮 native / 3 轮 shared）：

| step | gen native / shared (s) | old_log_prob native / shared (s) | update_actor native / shared (s) | update_weights native / shared (s) | step native / shared (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 46.52 / 63.31* | 2.85 / 2.90 | 2.13 / 2.17 | 0.70 / 0.78 | 52.24 / 69.19* |
| 2 | 38.21 / 38.88 | 0.93 / 0.94 | 1.95 / 1.96 | 0.80 / 0.68 | 41.91 / 42.50 |
| 3 | 38.20 / 39.55 | 0.84 / 0.85 | 1.93 / 1.93 | 0.74 / 0.79 | 41.74 / 43.14 |
| 4 | 38.19 / 55.62* | 0.82 / 0.82 | 1.87 / 1.88 | 0.73 / 0.75 | 41.64 / 59.09* |

\* shared 三轮中存在长尾：shared a step1 gen=96.76 s（step=102.64 s，属首步窗口异常），shared b step4 gen=86.41 s（step=89.85 s）；shared c 无 >60 s 长尾。

正常稳态（step 2–4，剔除 >60 s 长尾单步）中位数与范围：

| 指标 | 3B native | 3B shared |
|---|---:|---:|
| `timing_s/gen` | 38.199 s (38.193–38.215) | 40.215 s (38.193–40.231)；另有 1 个 86.41 s 长尾 |
| `timing_s/old_log_prob` | 0.844 s (0.800–0.929) | 0.848 s (0.808–0.955) |
| `timing_s/update_actor` | 1.929 s (1.864–1.952) | 1.930 s (1.877–1.964) |
| `timing_s/update_weights` | 0.747 s (0.711–0.809) | 0.740 s (0.642–0.823) |
| `timing_s/step` | 41.739 s (41.594–41.922) | 43.717 s (41.792–43.819)；另有 1 个 89.85 s 长尾 |

生成吞吐（每步 3×768=2304 个响应 token）：稳态 gen 吞吐 native 约 **60.3 tok/s**，shared 正常步约 **57.3 tok/s**（按 step 时间约 55.2 / 52.7 tok/s）。

注意：3B native 使用默认 `FULL_AND_PIECEWISE`，shared 按已验证共享路径强制 `PIECEWISE`；约 5% 的稳态差异与 graph 模式差异混杂，不能全部归因于 IPC 共享。三轮 shared 的稳态 gen 有交替出现 38.2 s / 40.2 s 的现象，且存在偶发 86–96 s 长尾，因此同时报告范围与长尾频次。

### 4.3 数值门槛

- 5 个正式 run 全部 exit 0；每步 `response_length/mean=768`；`global_seqlen/mean` 按 step 固定为 `[2556, 2574, 2619, 2556]`，无 NaN/Inf。
- `rollout_corr/training_ppl` 全部为有限正常值（非 1.0 饱和）；`rollout_corr/log_ppl_abs_diff` 全轮最大约 **0.0031**；`training/rollout_logprobs_diff_max` 全轮最大约 **2.28**（finite）。
- shared 三轮全部 `copied_base_bytes=0` 且 `MEGATRON_BASE_AUDIT_OK` 通过。
- `TEMPERATURE=1.0` 为随机采样，各轮 rollout SHA 不同属预期，不作为跨轮一致性条件；数值门槛使用上述有限 logprob/长度/审计指标。
- 精度补充（独立 precision-only 运行，与 5 个正式 perfmem run 隔离）：3B `prec-3b-{native,shared}-det-20261217-a`（`TEMPERATURE=1.0`、`top_k=1`、`raw_logprobs`、`full_determinism=true`、1 step/768 token）两臂 3/3 输出逐字一致，output SHA 均为 `d3dc8230719c64c32f7778977f81e84a2988c21dbef4558c6eeb8f7528569602`；所有精度指标逐位相同（仅计时/CPU 内存字段不同），shared 三 rank `copied_base_bytes=0` 且 audit 通过。默认非 deterministic precision-only 对 `prec-3b-{native,shared}-20261217-a` 出现近等概率 token 分叉，但两臂 reward 均为 1.0，`training_log_ppl` 差约 `5.4e-4`、`rollout_log_ppl` 差约 `6.9e-4`。结论：3B 共享路径严格精度零退化，正式 perfmem 组结论不变。

## 5. 进程 PSS 与 GPU 侧旁证

- 监控样本的 `nvidia-smi` 内存字段为 `[N/A]`，本轮没有可用的逐 rank GPU 显存读数；GPU 侧证据使用 vLLM `Model loading took ... GiB memory` 与 IPC `bound_bytes`。
- 进程 PSS 合计峰值（三节点分别求和，GiB）：
  - 3B native：32.07 / 32.84；3B shared：32.64 / 31.80 / 32.32。
  - 27B native：65.03 / 63.38；27B shared：66.49 / 64.19。
  - 进程 PSS 合计在两臂间没有明显下降，说明仅看 CPU 进程 PSS 无法反映 GPU/pinned/IPC 权重副本差异；这正与“必须看整机 `MemAvailable` + 模型加载/bound bytes”的口径一致。

## 6. 算法侧限制与被迫修改算法的困境

### 6.1 当前算法侧限制

1. **固定任务与固定采样协议是 A/B 的前提**
   - 单题 `train_batch_size=1`、每题 3 个输出（`n=3`）、固定 seed、固定 reward（数学题最终答案精确匹配）、固定最大响应长度（3B 768 / 27B 64）。
   - 一旦改这些量，生成 token 分布、响应长度、old logprob、奖励分布、内存峰值和步时全部变化，当前两臂对比立即失去可比性。

2. **GRPO 需要组内奖励有方差；当前固定负载可能没有学习信号**
   - GRPO 用同题多输出的组内相对奖励做 advantage。`n=3` 且 `TEMPERATURE=0` 时三条 greedy 输出通常完全相同；若奖励也相同（27B 本组全部 reward=0），组内优势全为 0，梯度为 0，训练步退化为“只做 rollout + logprob + 空更新”。
   - 3B 使用 `TEMPERATURE=1.0` 时输出有差异、部分 step `grad_norm` 非零；27B 固定为已验证的 greedy 64-token 配置，是零梯度负载。这是算法负载属性，不是共享基座导致。

3. **长链推理 + 稀疏二值奖励**
   - 768 token 的长 CoT 让 rollout 解码时间和 KV/激活内存按长度增长；数学最终答案奖励稀疏，很多样本全 0 或全 1，组内无梯度。
   - 奖励只检查最终答案，过程错误无法区分；长度越长越容易截断，越可能全 0 奖励。

4. **在线 RL 的训推数值耦合**
   - 需要 actor 重算 `old_log_prob`、维护 rollout 与 training 概率一致性；rollout 与 actor 的 logprob 偏差通过 importance ratio/clip 影响更新稳定性。
   - 为避免数值偏差，当前选择 frozen unmerged LoRA、关闭 KL/reference、保持 BF16 actor logprob；这些算法约束减少了显存和优化器状态，但也限制了可训练容量和策略探索强度。

5. **单基座共享只解除内存副本，不解除算法约束**
   - IPC 共享让同一份权重同时服务 actor 和 vLLM，但不改变 reward、采样、响应长度、GRPO 组方差和 off-policy 问题。

### 6.2 如果被迫修改算法，困境是什么

| 被迫修改 | 直接后果 | 困境 |
|---|---|---|
| 提高 `temperature` 或改采样策略 | 增加输出多样性，可能产生非零组内奖励方差 | token 分布改变，A/B 数值基线失效；rollout/actor logprob 偏差和 importance ratio 方差变大，需要更严格一致性门槛和更多旧策略重算 |
| 开启 `filter_groups` / 过滤全同奖励组 | 保留有学习信号的组 | 需要额外生成/重采样，rollout 步时和峰值内存变得不稳定，固定步时对比失效；组淘汰后 batch 大小/序列数也变化 |
| 缩短最大响应长度 / 提前截断 | 降低 gen 时间和 KV 内存 | 长推理题被截断、奖励更稀疏，可能学不到；改变负载后不能与 768-token 基准直接比 |
| 增大 `n` 或 batch size | GRPO 组统计更稳、摊销权重读取 | 线性增加 decode token 数和激活/KV 内存；受限内存下可能直接 OOM 或被迫减 KV/并发 |
| 改 reward / 数据集 / 任务 | 可能得到更密的学习信号 | 换了算法目标，历史精度/性能基线全部作废，必须重新建立同权重数值门槛 |
| 改 advantage / KL / critic / off-policy 参数 | 改变优化目标和稳定性 | 需要重新验证收敛、奖励和 KL，不可与当前结果混比 |
| 为提速改用 FP8/FP4 rollout 或近似 logprob | 降低权重带宽/计算量 | 概率分布偏移，importance ratio 和 clip 失真；必须先证明 token/logprob 偏差门槛，否则会污染训练信号 |
| 去掉 `old_log_prob` 重算或降低重算频率 | 省 old-log_prob 时间 | 变成更 off-policy 的训练；必须重新验证 staleness 和 clip；当前 old_log_prob 只占小部分时间，收益有限风险大 |
| 全参微调替代冻结 LoRA | 提高容量 | 27B 优化器状态和梯度内存不可承受，违背当前单基座/受限内存约束 |

核心困境是：**不修改算法，固定负载可能没有学习信号或泛化不足；修改算法，又会让性能/内存 A/B、数值门槛和历史基线全部不可直接比较，而且许多“省算力”的修改（低精度 rollout、少算 old_log_prob、异步 staleness）恰好会增加 policy mismatch，破坏 RL 稳定性。**

### 6.3 解决方案

1. **把“算法契约”和“系统工程优化”分开**
   - 当前报告只把**算法不变**的优化放进 A/B：单基座 IPC、零拷贝、共享 KV/内存边界、NCCL 通道数、固定 graph/eager 路径、有界 KV。
   - 算法变更另立实验，不复用当前 A/B 结论。

2. **先解决学习信号，再谈吞吐**
   - 单独验证配置：`temperature > 0` 的随机采样，或启用 group filtering/refill，并选能让同组出现不同 reward 的数据/长度；记录每个 step 的非零 advantage 比例、reward 分布、`grad_norm`。
   - 27B 若必须用 greedy 评测性能，则继续作为**零梯度性能/内存负载**报告；训练有效性用带梯度负载（如 3B temp=1 或另验 27B 随机采样配置）证明。

3. **保持数值安全边界**
   - actor/old_log_prob 保留 BF16 + FP32 归约/softmax；不把低精度近似直接用于 importance weight。
   - 任何低精度 rollout、近似 logprob、过滤/截断、异步更新，必须先过：token 长度一致、无 NaN/Inf、rollout-vs-actor logprob 偏差有限、权重/storage 审计通过、奖励/收敛不退化。

4. **优先做代价小、算法语义不变的改动**
   - 例如在单基座已省出内存后适度增加并发/微批填满 PP 流水线；对 3B 尝试单节点 PP1 副本或更大 batch 的独立实验；对 27B 保持 PP3 但增加可并行微批/请求数；这些都不改 GRPO 数学定义，但需要另开兼容性验证。

---

## 7. 算力是否足够支撑训练，需要什么精度

### 7.1 当前算力是否足够

按本轮实测，**当前 3 节点 BF16 算力足够支撑本固定负载的 actor/LoRA 训练，真正卡住的是 rollout 解码和内存/带宽，而不是 Tensor Core 算力**：

| 模型 | 稳态 gen 时间 | old_log_prob | update_actor | update_weights | step 合计 | gen 占 step 比例 |
|---|---:|---:|---:|---:|---:|---:|
| 3B | 38.2 s | 0.84 s | 1.93 s | 0.75 s | 41.74 s | ~91.5% |
| 27B | 22.13 s | 0.74 s | 1.89 s | 1.32 s | 26.09 s | ~84.8% |

- 每步实际生成 token 数：3B 3×768=2304，27B 3×64=192；actor 前向/反向在 3B 上约 1.9 s，27B 上约 1.9 s，远小于 gen 时间，说明当前 batch/序列长度下 GPU 计算单元利用率不高，算力不是主瓶颈。
- 反过来说明：如果增大 batch/并发，直到算力打满之前，首先遇到的会是内存容量、273 GB/s 内存带宽和跨节点 PP 通信，而不是 BF16 FLOPS 不够。
- 但必须加两个限制：
  1. 27B 本组是零奖励/零梯度负载，`update_actor` 未包含有效梯度更新，不能据此宣称“27B 大 batch 有效训练算力充足”；需要带非零 advantage 的配置复测。
  2. 3B 本组 batch=1、n=3、响应 768，actor 更新也只有 ~1.9 s；这证明当前负载足够，不证明高并发/更长的生产训练负载足够。

### 7.2 需要什么精度的算力

- **训练/actor 侧（含 old_log_prob 和梯度）**：
  - 矩阵乘/前反向：**BF16（或 FP16）Tensor Core** 足够且是合理基线；动态范围要求高的地方用 BF16。
  - 累加、softmax、cross-entropy、loss/advantage 归约和优化器状态：**FP32 累加/FP32 主状态**，避免 BF16 累加造成 logprob/梯度精度问题。
  - 不需要 FP32 矩阵乘：FP32 计算会把权重/激活带宽和算力需求显著放大，在当前 273 GB/s 和受限内存下是不可取的。
  - 当前已验证基线是 **BF16 actor + BF16 rollout + FP32 关键归约**；FP8 训练、FP4 训练都未验证，不能用于 actor gradient/old_log_prob。

- **Rollout/推理侧**：
  - 当前基线：**BF16** 权重与 activation，保持与 actor 一致的数值门槛。
  - FP8（E4M3）权重/激活可用显存带宽换吞吐，理论上把权重读取字节减半，对 273 GB/s 的 decode 瓶颈有直接价值；但它改变 logits/logprob，必须先过与 BF16 基线一致的 token/logprob 偏差门槛，且不能把 FP8 rollout 与 BF16 actor 的混合结果直接当严格 parity。
  - FP4/INT4 只可能在 rollout 侧配合更强校准/验证作为未来选项，不适合作为训练/logprob 基线。

- **结论**：需要的是 **BF16/FP16 Tensor Core 计算能力 + FP32 累加与数值归约**；当前硬件算力对固定小 batch 负载是够的。限制精度的目的是省内存带宽和显存，而不是补算力；任何低精度 rollout 都必须在算法侧先通过数值一致性验证。

---

## 8. 273 GB/s 内存带宽在 verl 训练框架下的问题与改进

### 8.1 为什么 273 GB/s 是核心约束

当前每节点是统一内存节点，CPU、GPU、KV、激活和跨进程通信共享 **273 GB/s**（峰值，实际可用还受并发/调度影响）。RL 后训练同时有 actor 和 vLLM，权重、KV、激活都在这套内存体系里；即使单基座 IPC 省掉了第二份权重**容量**，每个 decode step 仍必须把当前 PP stage 的权重从内存流一遍。

按 IPC 绑定的实际权重字节估算（单批 1 题×3 输出、PP3 流水线需要串行经过三 stage 的保守下界）：

| 模型 | 三 rank 绑定字节合计 | 串行权重流下界（÷273 GB/s）×响应 token 数 | 实测 gen 时间 | 实测 / 权重流下界 | 有效权重流带宽（按串行等价） |
|---|---:|---:|---:|---:|---:|
| 3B | 6.794 GB（6.328 GiB） | 6.794/273×768 = **19.1 s** | 38.2–40.2 s | **2.0–2.1×** | 约 134–141 GB/s（约 50%） |
| 27B | 54.713 GB（50.96 GiB） | 54.713/273×64 = **12.8 s** | 22.13 s | **1.73×** | 约 158 GB/s（约 58%） |

这里的“下界”只算每个响应 token 读一遍模型权重的最小流量，不含 KV/激活读写、kernel 开销、跨节点 PP 通信和调度气泡；实测仍比这个下界慢约 1.7–2.1 倍，说明：

1. **小 batch 下权重读取没有被并发摊销**：当前 1 题×3 输出，decode 每次只产 3 个 token，却要流整份模型权重；batch 越大，每字节权重对应的生成 token 数越多，273 GB/s 的吞吐才用得更值。
2. **PP3 在单微批下 stage 串行**：PP3 的单请求无法用多个 microbatch 填满流水线，stage 0 读完自己的分片算完，发跨节点激活后才轮到 stage 1，三节点带宽没有并行起来。若能把多个请求/微批填入流水线，理想下界从“三 stage 串行权重和”变为“最大 stage 权重”，按字节估算有约 **2.7–2.8×** 的流水线重叠空间（3B 9.1 ms/步 vs 24.9 ms/步；27B 71.3 ms/步 vs 200.4 ms/步），之后才会遇到通信/KV/算力瓶颈。
3. **verl 同步阶段切换让带宽利用率更低**：sync 模式下 `rollout → old_log_prob → update_actor` 分阶段运行，阶段之间还有权重同步（27B 约 1.3–1.4 s/step，尽管 LoRA adapter 本身很小，屏障/同步开销明显）；rollout 时 actor 不用带宽，训练时 vLLM 不用带宽，统一内存带宽无法跨阶段重叠。
4. **KV 和激活也走同一带宽**：长响应 768 token 使 KV/激活显著；有界 KV 只限制容量，不消除每 token attention 的 KV 读写；响应越长、越接近 decode 带宽上限。
5. **273 GB/s 是统一内存共享的**：GPU 读写权重/KV 时，CPU Ray、tokenizer、reward、监控、页面回收也会竞争同一内存带宽；高分区/高并发时带宽争用会放大步时波动。

### 8.2 在 verl 框架下的具体改进方向

按优先级（都需要单独立项验证，不能混入当前 A/B 结论）：

1. **先提高 rollout 并发和微批，摊销权重流**
   - 当前 `max_num_seqs=3`、1 题×3 输出生产 3 token/次权重流，带宽利用率只有约 50–58% 串行下界。可在内存余量内增加并发请求数/题目数或微批，使一次权重读取服务更多 token；3B 单基座省出约 6 GiB 后更有条件提高并发，27B 省出约 59 GiB 后可用部分余量换取更大 KV/并发，但需要同时检查 KV 容量和 273 GB/s 争用。
   - 对 3B 可单独评估单节点 PP1 多副本（若整模型和 KV/激活能放入单节点 128 GiB）：消除跨节点 PP 串行与通信；对 27B PP3 保持容量可行，但用多请求填流水线。

2. **改善 PP 流水线与跨节点通信重叠**
   - 当前单批 PP3 三 stage 顺序执行，建议引入多 microbatch/异步请求调度，让 stage 间重叠；同时尽量把跨节点发送与下一 token/下一请求计算重叠。
   - verl 的 `update_weights` 目前是同步屏障；可研究异步权重同步/与 rollout 尾部 overlap，但会引入 staleness/off-policy 问题，必须先过算法侧 logprob/收敛门槛。

3. **减少每 token 需要读取的字节**
   - rollout 侧低精度权重（如 FP8 E4M3）可把权重流减半，对 273 GB/s 最直接；actor/old_log_prob 保持 BF16 + FP32 归约。需验证 token/logprob 偏差与 importance ratio 稳定性，且不能把 FP8 rollout 与 BF16 actor 当严格同精度 A/B。
   - KV 侧可研究量化/压缩/更精细的容量预算；当前 3B 64 MiB/rank、27B 512 MiB/rank 已是有界设置，但 768-token 长响应下 KV/激活带宽仍是结构性成本。

4. **减少无效流量和额外拷贝**
   - 单基座 IPC 已消除第二份权重加载与拷贝（`copied_base_bytes=0`）；进一步避免权重同步/权重格式转换中的 host 往返和额外打包。
   - 保持 frozen unmerged LoRA（adapter 很小，27B 约 131 MiB），避免全量权重 merge/复制产生额外带宽峰值。
   - 3B 已验证 graph 路径的差异会影响 gen 约 5%（native `FULL_AND_PIECEWISE` vs shared `PIECEWISE`）；在正确性允许时回到更高效的 graph 模式可减少 kernel launch/小算子开销，但不能只靠这个突破 273 GB/s 的权重流下界。

5. **监控指标要加“带宽效率”**
   - 以后每轮报告建议记录：每步有效权重读字节、decode step 数、等效权重流带宽（GB/s）、gen 时间与 `sum(shard_bytes)/273GB/s` 下界比值、PP 各 stage 等待时间及跨节点通信时间；否则只看整机内存峰值和 step 时间，无法区分“带宽打满”与“流水线/通信空转”。

---

## 9. 未纳入与限制

- 已作废/未验证组不纳入本报告：`perfmem-3b-native-20261217-a`（`temperature=0 + 768` 数值异常）、被停止的 `perfmem-3b-shared-20261217-a`（同名无 `t1`），以及历史 `q25-3b-memory-pair-native-20261216-a` 与配对组；FP8 native vs BF16 shared 组不作严格 parity 证据。
- 27B 本组配置来自已验证 run e，但 4 步运行暴露了 `temperature=0` 下 actor logprob one-hot、零奖励/零梯度的负载限制；结论仅适用于该固定零梯度负载，不代表非零 reward 更新负载。
- 3B 两臂 graph mode 不一致（native `FULL_AND_PIECEWISE` vs shared `PIECEWISE`）是性能结论的主要混杂项；shared 长尾步使两轮波动较大，已追加第三轮。
- 同刻三节点合计峰值按 8 秒窗口对齐，不是微秒级同刻；phase 窗口内逐节点峰值之和也不是严格同刻。
- 精度专项结果单独记录在 `results/PRECISION_PARITY_3B_27B.md` 与 `results/PRECISION_AB_3B_27B.summary.json`；precision-only 配置（`top_k=1`、`raw_logprobs`、`full_determinism`）不复用为 perfmem 证据。27B 的 `full_determinism` 尝试 `prec-27b-native-det-20261217-a` 以 exit 1 失败（vLLM 不支持 `GDN_ATTN` 的 batch-invariant），已排除，不进入任何结论。
- 历史 run 日志与作废组归档未改动；本报告仅更新汇总与精度口径说明。
