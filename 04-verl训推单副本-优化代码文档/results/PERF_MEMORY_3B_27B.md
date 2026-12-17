# 3B / 27B 性能与整机内存 A/B 对比（修订版）

日期：2026-12-17

本报告对比同一份 BF16 权重下：

- 原始框架：vLLM 独立加载第二份权重；
- 优化框架：Megatron 单基座 + 同节点 CUDA IPC 导出/绑定给 vLLM。

**重要口径修正**：正式 A/B 不是“仅切换 `SHARE_MEGATRON_BASE`”。切换到共享路径同时伴随 shared 路径所需的 `load_format=megatron_ipc`、QKV `projection_contiguous`；3B 还伴随 `VLLM_CUDAGRAPH_MODE=PIECEWISE`、`INIT_ROLLOUT_BEFORE_ACTOR=false`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`；27B 还伴随 GDN fused→常规 triton 路径和 `linear_attn.norm.weight` 的 `add_fp32` 延迟变换。为拆分这些因素，本轮额外补了 3B `native + PIECEWISE`、3B `native aligned`、27B `native + GDN triton + projection_contiguous` 对照臂，并对每臂做 5 次随机/交替顺序运行。

所有正式性能/内存数字来自本轮实测日志、2 秒三节点整机内存采样与 5 次 run 级统计；历史归档与作废组未混入。原始汇总与统计：

- 每轮：`results/perfmem-*.summary.json`
- 5 次统计：`results/REVISION_5RUN_STATS.json`、`results/REVISION_TABLES.md`
- 原始内存时间序列：`results/memory_series/*.memory-detail.jsonl.gz`、`results/memory_series/index.json`

## 1. 实验配置与 A/B 差异表

### 1.1 固定任务/系统配置

| 项 | 3B | 27B |
|---|---|---|
| 权重 | `Qwen2.5-3B-Instruct` BF16（safetensors 5.748 GiB） | `/opt/models/Qwen3.8-27B-BF16-DEQUANT`（两臂共用；全部 safetensors 51.75 GiB，IPC 绑定不含 MTP 约 50.96 GiB） |
| 负载 | 4 步，3 输出/题，`MAX_RESPONSE_LENGTH=768` | 4 步，3 输出/题，`MAX_RESPONSE_LENGTH=64` |
| 采样 | `TEMPERATURE=1.0` | `TEMPERATURE=0` |
| 其他 | `IGNORE_EOS=true`、`FILTER_GROUPS=false`、`KV_CACHE_BYTES=67108864`、NCCL 通道=1、seed=42、保存关闭 | `IGNORE_EOS=true`、`FILTER_GROUPS=false`、eager、`KV_CACHE_BYTES=536870912`、NCCL 通道=1、seed=42、保存关闭 |
| 并行/约束 | PP3/TP1/DP1，单基座，frozen unmerged LoRA，`param_offload=false`，`optimizer_offload=false` | 同左 |

### 1.2 两臂及对照臂的配置差异（完整列出）

| 配置项 | 3B native 正式 | 3B native + PIECEWISE | 3B native aligned | 3B shared 正式 | 27B native 正式 | 27B native GDN triton | 27B shared 正式 |
|---|---|---|---|---|---|---|---|
| `SHARE_MEGATRON_BASE` | false | false | false | true | false | false | true |
| `load_format` | auto | auto | auto | megatron_ipc | auto | auto | megatron_ipc |
| `VERL_QKV_STORAGE_LAYOUT` | gqa_interleaved | gqa_interleaved | projection_contiguous | projection_contiguous | gqa_interleaved | projection_contiguous | projection_contiguous |
| `VLLM_CUDAGRAPH_MODE` | FULL_AND_PIECEWISE（默认） | PIECEWISE | PIECEWISE | PIECEWISE（强制） | PIECEWISE（eager） | PIECEWISE（eager） | PIECEWISE（eager） |
| `INIT_ROLLOUT_BEFORE_ACTOR` | true（默认） | true | false | false（强制） | false（默认） | false | false |
| `PYTORCH_CUDA_ALLOC_CONF` | 空 | 空 | expandable_segments:False | expandable_segments:False（强制） | 空 | 空 | 空 |
| `ENFORCE_EAGER` | false | false | false | false | true | true | true |
| `VLLM_GDN_DECODE_KERNEL` | n/a | n/a | n/a | n/a | 默认 fused CUDA | triton（关闭 fused decode） | triton（shared 强制关闭 fused decode） |
| norm 路径 | n/a | n/a | n/a | n/a | 直接读 norm weight | 直接读 norm weight | `linear_attn.norm.weight` 走 `add_fp32` 延迟 +1（常规 GDN/norm） |
| 权重来源 | 独立磁盘加载 | 独立磁盘加载 | 独立磁盘加载 | Megatron IPC 绑定 | 独立磁盘加载 | 独立磁盘加载 | Megatron IPC 绑定 |

说明：
- 3B `native aligned` 与 3B `shared` 的差异只剩 `SHARE_MEGATRON_BASE` / `load_format`（共享绑定）；graph、QKV layout、初始化顺序、allocator 已对齐，用于拆分 IPC 共享的贡献。
- 3B `native + PIECEWISE` 与 `native 正式` 只差 graph mode，用于量化 3B graph 模式对内存/时延的影响。
- 27B `native GDN triton` 同时关闭 fused GDN 并把 QKV layout 对齐到 `projection_contiguous`；它与 27B `shared` 的差异只剩共享绑定与 norm 延迟变换。它相对 27B native 的差值是 GDN+layout 路径组合差异，不是单一 GDN 因素。
- 所有运行在 `results/revision_batch_manifest_remaining.json` 中按固定随机种子打乱顺序执行；每臂 5 次。第一轮 `perfmem-27b-native-gdn-triton-20261217-e` 在修正批处理 stdin 问题前已完成并保留，其余 24 轮按打乱顺序续跑。

### 1.3 内存口径（改名为“8 秒对齐峰值”）

- 三节点每 2 秒采 `MemTotal - MemAvailable`，单位 GiB。
- **基线**：实验命令启动前约 5 秒起采样，监控首个样本的三节点合计。
- **8 秒对齐三节点合计峰值**（原“同刻峰值”）：以 node1 样本为锚点，与 node2/node3 最近时刻样本（≤8 秒）配对后求和的最大值。不是微秒级同刻。
- **相对基线增量** = 8 秒对齐峰值 - 基线合计。
- **逐节点峰值之和**与 8 秒对齐合计峰值分开列，二者不一定相等。
- phase 窗口为 marker 定义的 `rollout` 与 `update_actor`，表内为窗口内**逐节点峰值之和**（非严格同刻）。
- 每臂报告 run 级中位数、bootstrap 95% CI（10,000 次重采样，固定 seed）与最小–最大值；不把不同 run 的 step 混在一起统计。
- 原始 `MemTotal/MemAvailable` JSONL 已压缩归档（见第 4 节和 `results/memory_series/index.json`），可重算基线、峰值、增量与 phase 窗口。

## 2. 关键结果与归因

### 2.1 正式 A/B（每臂 5 次 run 级中位数与 95% CI）

| 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 最小–最大 | 基线中位数 | 增量中位数 [95% CI] | vLLM 加载合计中位数 | 逐节点峰值和中位数 | 稳态 gen 中位数 s | 稳态 step 中位数 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B native 正式（FULL_AND_PIECEWISE） | 5 | 70.66 [69.73, 71.60] | 69.73–71.60 | 22.10 | 48.30 [47.86, 48.64] | 6.41 | 70.79 | 38.20 [38.20, 40.20] | 41.75 [41.73, 43.62] |
| 3B native + PIECEWISE（graph 对照） | 5 | 70.52 [70.16, 71.33] | 70.16–71.33 | 22.17 | 48.19 [48.14, 48.49] | 6.41 | 70.71 | 40.21 [40.20, 40.23] | 43.75 [43.67, 43.93] |
| 3B native aligned（PIECEWISE+contiguous+init=false+allocator=False） | 5 | 71.23 [70.77, 71.81] | 70.77–71.81 | 22.92 | 48.68 [48.26, 48.87] | 6.41 | 71.63 | 38.21 [38.19, 38.22] | 41.85 [41.64, 41.93] |
| 3B shared 正式（PIECEWISE） | 5 | 64.41 [63.57, 64.73] | 63.57–64.73 | 22.03 | 41.78 [41.55, 42.60] | 0.06 | 64.52 | 38.22 [38.21, 40.23] | 41.88 [41.74, 43.82] |
| 27B native 正式（fused GDN） | 5 | 177.43 [176.25, 178.26] | 176.25–178.26 | 22.06 | 155.60 [153.52, 156.21] | 57.97 | 177.67 | 22.13 [22.13, 22.13] | 26.15 [26.09, 26.18] |
| 27B native GDN triton（triton+projection_contiguous） | 5 | 177.28 [176.37, 177.69] | 176.37–177.69 | 22.12 | 154.72 [154.25, 155.20] | 57.97 | 177.48 | 22.13 [22.12, 22.14] | 26.12 [26.10, 26.25] |
| 27B shared 正式（triton 常规 GDN + add_fp32 norm） | 5 | 118.70 [118.13, 119.14] | 118.13–119.14 | 22.66 | 96.20 [95.49, 96.67] | 0.51 | 125.22 | 22.13 [22.11, 22.14] | 26.19 [26.13, 26.28] |

- **3B 正式 native → shared**：8 秒对齐峰值中位数 **70.66 → 64.41 GiB**（变化 **-6.25 GiB，-8.8%**；95% CI [-7.32, -5.32]）；峰值增量中位数 **48.30 → 41.78 GiB**（变化 **-6.51 GiB，-13.5%**）；vLLM 加载合计中位数 **6.41 → 0.06 GiB**（-6.35 GiB）。
- **27B 正式 native → shared**：8 秒对齐峰值中位数 **177.43 → 118.70 GiB**（变化 **-58.72 GiB，-33.1%**；95% CI [-60.05, -57.55]）；峰值增量中位数 **155.60 → 96.20 GiB**（变化 **-59.40 GiB，-38.2%**）；vLLM 加载合计中位数 **57.97 → 0.51 GiB**（-57.46 GiB）。

### 2.2 3B 归因：graph、allocator/init/layout 与 IPC 共享拆分

- 3B 独立 vLLM 加载上限约 **6.35 GiB**（单个 vLLM PP3 副本）；去掉第二份权重最多只能省约 6.35 GiB。实测加载合计下降 **6.35 GiB**，与上限量级一致。
- **graph 对照**：3B `native + PIECEWISE` 峰值中位数 **70.52 GiB**，相对 `native 正式（FULL_AND_PIECEWISE）` 变化 **-0.13 GiB（-0.2%，95% CI [-1.07, 1.28]）**。本轮固定负载下 graph mode 单独变化对峰值内存的影响很小（95% CI 跨 0），但它是明确的配置差异且使稳态 gen 变慢约 2.0 s；不能把它当作“不存在”，也不能把正式 native vs shared 的峰值差全部归因于 IPC 共享，必须用对齐对照拆分。
- **对齐对照**：3B `native aligned`（PIECEWISE + `projection_contiguous` + `INIT_ROLLOUT_BEFORE_ACTOR=false` + `expandable_segments:False`）峰值中位数 **71.23 GiB**，相对 `shared` 为 **+6.83 GiB（+10.6%，95% CI [6.23, 7.70]）**；其 vLLM 加载合计中位数 **6.41 GiB**。这一对照在 graph/layout/init/allocator 对齐后，仍显示 shared 相对 native 的加载/整机峰值下降，方向与共享基座去掉第二份权重一致；但不能把正式两臂的差全部写成“仅 IPC 共享”。
- **结论**：3B 共享路径带来约 6.35 GiB 的 vLLM 加载消除；整机峰值中位数下降 6.25 GiB。正式 native vs shared 是“共享路径及其必要配置组合”的差异，不是单一开关；本轮 graph 对照显示 graph 单独变化对峰值影响很小（-0.13 GiB，CI 跨 0），而对齐对照（仅共享绑定/load_format 差异）为 +6.83 GiB，说明共享路径的贡献与加载消除量级一致，但正式两臂仍不能写成“仅切换 SHARE”。

### 2.3 27B 归因：GDN/norm 路径、残余与共享基座

- 27B 独立 vLLM 加载合计中位数 **57.97 GiB**，shared 为 **0.51 GiB**，加载下降 **57.46 GiB**，与少一份 27B BF16 基座（约 50.96 GiB IPC 绑定 + 独立 loader 运行时开销）量级一致。
- 正式 27B 峰值变化 **-58.72 GiB**；按中位数计算，峰值下降量与 vLLM 加载下降之间仍有约 **1.26 GiB** 的残余差。该残余**不能归因于共享基座**：正式两臂还包含 QKV layout（gqa→projection_contiguous）、GDN fused→常规 triton、norm `add_fp32` 延迟变换，以及运行时/allocator/测量口径差异。
- **GDN 对照**：27B `native + GDN triton + projection_contiguous` 峰值中位数 **177.28 GiB**，相对 27B native 变化 **-0.15 GiB（95% CI [-1.06, 1.03]）**，相对 27B shared 为 **+58.57 GiB（95% CI [57.67, 59.48]）**。本轮固定负载下 GDN+layout 路径单独变化对峰值内存的影响很小（-0.15 GiB，95% CI 跨 0）；该对照关闭了 fused GDN 并统一了 QKV layout，与 shared 之间仍存在的 58.57 GiB 差异只包含 load_format/共享绑定、norm `add_fp32` 延迟变换和运行时/测量差异（扣除加载差 57.46 GiB 后残余约 1.11 GiB），不能再笼统写成“共享基座引入”。
- **结论**：27B 正式 A/B 的总内存下降主要与消除第二份 vLLM 权重加载一致；本轮 5 次中位数残余约 1.26 GiB（此前 4 次均值口径约 1.75 GiB，以本轮统计为准）必须标注为“包含 GDN/norm 实现路径、layout、运行时与测量口径差异”。对照臂结果见上；不能仅用同臂复跑排除路径差异。

### 2.4 数值门槛与审计（正式 perfmem）

- 本轮 35 个正式/对照 run 中，有效臂均 exit 0；每步长度/有限性门槛通过（逐 run 明细见第 4 节）。
- shared 臂使用真实计算的 `copied_base_bytes`（按活跃参数 storage 是否属于 retained IPC storages 计算，不再硬编码为 0）；非 0 会在 post-load 直接报错。shared 运行需同时核对真实 `copied_base_bytes=0` 与 `MEGATRON_BASE_AUDIT_OK`。
- 3B 正式 shared 绑定合计约 6.328 GiB（`bound_bytes` 6,794,207,232 B）；27B shared 绑定合计约 50.955 GiB（54,713,461,728 B，不含 MTP）；shared 审计参数数 3B 85/84/87、27B 550/227/215。
- 训练 parity 的 shared 运行额外开启 `VERL_BASE_CONTENT_AUDIT=1`，记录 `after_bind`/`before_remove_lora`/`after_adapter_sync` 的采样内容 SHA 与 `_version` SHA；3B/27B 各 rank 多步哈希稳定（见 `results/PRECISION_PARITY_3B_27B.md`）。
- 27B 正式 perfmem 的 `TEMPERATURE=0` 导致 actor `compute_log_prob` 温度替换为 `1e-8`、step 2–4 `training_ppl=1.0`/`training_log_ppl=0.0`，且奖励全 0、零梯度；该组仅代表固定零梯度负载，不用于 actor-vs-rollout 精度门槛。精度结论来自独立 precision-only/训练 parity 运行，见 `results/PRECISION_PARITY_3B_27B.md`。

## 3. 性能与带宽

每臂稳态 gen/step 中位数（run 级中位数；3B 取 step 2–4，27B 取 step 3–4）：

| 模型/臂 | 稳态 gen 中位数 s | 稳态 step 中位数 s |
|---|---:|---:|
| 3B native 正式 | 38.20 | 41.75 |
| 3B native + PIECEWISE | 40.21 | 43.75 |
| 3B native aligned | 38.21 | 41.85 |
| 3B shared 正式 | 38.22 | 41.88 |
| 27B native 正式 | 22.13 | 26.15 |
| 27B native GDN triton | 22.13 | 26.12 |
| 27B shared 正式 | 22.13 | 26.19 |

- 27B 正式 perfmem 仍是零梯度负载；性能数字仅代表该固定 64-token greedy 负载。
- 3B/27B 的完整每轮明细（基线、逐节点峰值、逐节点峰值和、8 秒对齐峰值、增量、加载、gen/step）见第 4 节 `REVISION_TABLES.md` 内容。

## 4. 5 次运行明细（run 级，自动生成）

## 5 次运行 run 级统计（自动生成）

| 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 最小–最大 | 基线中位数 | 增量中位数 [95% CI] | vLLM 加载合计中位数 | 逐节点峰值和中位数 | 稳态 gen 中位数 s [95% CI] | 稳态 step 中位数 s [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B native 正式（FULL_AND_PIECEWISE） | 5 | 70.66 [69.73, 71.60] | 69.73–71.60 | 22.10 | 48.30 [47.86, 48.64] | 6.41 | 70.79 | 38.20 [38.20, 40.20] | 41.75 [41.73, 43.62] |
| 3B native + PIECEWISE（graph 对照） | 5 | 70.52 [70.16, 71.33] | 70.16–71.33 | 22.17 | 48.19 [48.14, 48.49] | 6.41 | 70.71 | 40.21 [40.20, 40.23] | 43.75 [43.67, 43.93] |
| 3B shared 正式（PIECEWISE） | 5 | 64.41 [63.57, 64.73] | 63.57–64.73 | 22.03 | 41.78 [41.55, 42.60] | 0.06 | 64.52 | 38.22 [38.21, 40.23] | 41.88 [41.74, 43.82] |
| 3B native 对齐对照（PIECEWISE+contiguous+init=false+allocator=False） | 5 | 71.23 [70.77, 71.81] | 70.77–71.81 | 22.92 | 48.68 [48.26, 48.87] | 6.41 | 71.63 | 38.21 [38.19, 38.22] | 41.85 [41.64, 41.93] |
| 27B native 正式（fused GDN） | 5 | 177.43 [176.25, 178.26] | 176.25–178.26 | 22.06 | 155.60 [153.52, 156.21] | 57.97 | 177.67 | 22.13 [22.13, 22.13] | 26.15 [26.09, 26.18] |
| 27B native 对齐对照（GDN triton+projection_contiguous） | 5 | 177.28 [176.37, 177.69] | 176.37–177.69 | 22.12 | 154.72 [154.25, 155.20] | 57.97 | 177.48 | 22.13 [22.12, 22.14] | 26.12 [26.10, 26.25] |
| 27B shared 正式（triton 常规 GDN + add_fp32 norm） | 5 | 118.70 [118.13, 119.14] | 118.13–119.14 | 22.66 | 96.20 [95.49, 96.67] | 0.51 | 125.22 | 22.13 [22.11, 22.14] | 26.19 [26.13, 26.28] |

### 关键对照差值（a - b，run 级中位数差与 bootstrap 95% CI）

| 对照 | 指标 | a 中位数 | b 中位数 | 差 a-b | 95% CI |
|---|---|---:|---:|---:|---:|
| 3b_native_piecewise_vs_native_full | coincident_peak_gib | 70.52 | 70.66 | -0.13 | [-1.07, 1.28] |
| 3b_native_piecewise_vs_native_full | peak_increment_gib | 48.19 | 48.30 | -0.11 | [-0.45, 0.50] |
| 3b_native_piecewise_vs_native_full | vllm_loading_sum_gib | 6.41 | 6.41 | 0.00 | [0.00, 0.00] |
| 3b_native_piecewise_vs_native_full | gen_steady_median_s | 40.21 | 38.20 | 2.01 | [0.01, 2.03] |
| 3b_native_piecewise_vs_native_full | step_steady_median_s | 43.75 | 41.75 | 2.00 | [0.13, 2.18] |
| 3b_native_aligned_vs_shared | coincident_peak_gib | 71.23 | 64.41 | 6.83 | [6.23, 7.70] |
| 3b_native_aligned_vs_shared | peak_increment_gib | 48.68 | 41.78 | 6.90 | [6.09, 7.14] |
| 3b_native_aligned_vs_shared | vllm_loading_sum_gib | 6.41 | 0.06 | 6.35 | [6.35, 6.35] |
| 3b_native_aligned_vs_shared | gen_steady_median_s | 38.21 | 38.22 | -0.01 | [-2.02, 0.01] |
| 3b_native_aligned_vs_shared | step_steady_median_s | 41.85 | 41.88 | -0.04 | [-2.08, 0.11] |
| 3b_shared_vs_native_full | coincident_peak_gib | 64.41 | 70.66 | -6.25 | [-7.32, -5.32] |
| 3b_shared_vs_native_full | peak_increment_gib | 41.78 | 48.30 | -6.51 | [-6.86, -5.70] |
| 3b_shared_vs_native_full | vllm_loading_sum_gib | 0.06 | 6.41 | -6.35 | [-6.35, -6.35] |
| 3b_shared_vs_native_full | gen_steady_median_s | 38.22 | 38.20 | 0.02 | [-1.98, 2.03] |
| 3b_shared_vs_native_full | step_steady_median_s | 41.88 | 41.75 | 0.13 | [-1.74, 2.07] |
| 27b_native_gdn_triton_vs_native | coincident_peak_gib | 177.28 | 177.43 | -0.15 | [-1.06, 1.03] |
| 27b_native_gdn_triton_vs_native | peak_increment_gib | 154.72 | 155.60 | -0.89 | [-1.49, 1.20] |
| 27b_native_gdn_triton_vs_native | vllm_loading_sum_gib | 57.97 | 57.97 | 0.00 | [0.00, 0.00] |
| 27b_native_gdn_triton_vs_native | gen_steady_median_s | 22.13 | 22.13 | 0.00 | [-0.01, 0.01] |
| 27b_native_gdn_triton_vs_native | step_steady_median_s | 26.12 | 26.15 | -0.02 | [-0.06, 0.11] |
| 27b_native_gdn_triton_vs_shared | coincident_peak_gib | 177.28 | 118.70 | 58.57 | [57.67, 59.48] |
| 27b_native_gdn_triton_vs_shared | peak_increment_gib | 154.72 | 96.20 | 58.52 | [58.03, 59.23] |
| 27b_native_gdn_triton_vs_shared | vllm_loading_sum_gib | 57.97 | 0.51 | 57.46 | [57.46, 57.46] |
| 27b_native_gdn_triton_vs_shared | gen_steady_median_s | 22.13 | 22.13 | -0.00 | [-0.01, 0.02] |
| 27b_native_gdn_triton_vs_shared | step_steady_median_s | 26.12 | 26.19 | -0.06 | [-0.16, 0.07] |
| 27b_shared_vs_native | coincident_peak_gib | 118.70 | 177.43 | -58.72 | [-60.05, -57.55] |
| 27b_shared_vs_native | peak_increment_gib | 96.20 | 155.60 | -59.40 | [-60.11, -57.32] |
| 27b_shared_vs_native | vllm_loading_sum_gib | 0.51 | 57.97 | -57.46 | [-57.46, -57.46] |
| 27b_shared_vs_native | gen_steady_median_s | 22.13 | 22.13 | 0.01 | [-0.01, 0.01] |
| 27b_shared_vs_native | step_steady_median_s | 26.19 | 26.15 | 0.04 | [-0.02, 0.14] |

### 每轮明细

#### 3B native 正式（FULL_AND_PIECEWISE）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-3b-native-t1-20261217-a | 0 | 21.864 | 28.632 | 18.733 | 22.887 | 70.252 | 69.725 | 47.861 | 6.41 | 38.20 | 41.75 |
| perfmem-3b-native-t1-20261217-b | 0 | 21.750 | 26.500 | 18.765 | 25.195 | 70.459 | 70.048 | 48.298 | 6.41 | 38.20 | 41.73 |
| perfmem-3b-native-t1-20261217-c | 0 | 22.105 | 28.866 | 18.798 | 23.131 | 70.794 | 70.658 | 48.553 | 6.41 | 38.20 | 41.74 |
| perfmem-3b-native-t1-20261217-d | 0 | 22.942 | 29.690 | 18.767 | 23.068 | 71.526 | 70.892 | 47.950 | 6.41 | 38.22 | 41.77 |
| perfmem-3b-native-t1-20261217-e | 0 | 22.961 | 27.778 | 21.184 | 23.066 | 72.028 | 71.599 | 48.638 | 6.41 | 40.20 | 43.62 |

#### 3B native + PIECEWISE（graph 对照）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-3b-native-piecewise-20261217-a | 0 | 22.972 | 27.570 | 21.002 | 23.079 | 71.651 | 71.330 | 48.358 | 6.41 | 40.20 | 43.70 |
| perfmem-3b-native-piecewise-20261217-b | 0 | 22.960 | 26.689 | 21.848 | 23.070 | 71.607 | 71.102 | 48.142 | 6.41 | 40.20 | 43.67 |
| perfmem-3b-native-piecewise-20261217-c | 0 | 22.033 | 26.629 | 18.788 | 25.273 | 70.690 | 70.525 | 48.492 | 6.41 | 40.21 | 43.79 |
| perfmem-3b-native-piecewise-20261217-d | 0 | 22.174 | 25.814 | 18.780 | 26.073 | 70.667 | 70.362 | 48.188 | 6.41 | 40.22 | 43.75 |
| perfmem-3b-native-piecewise-20261217-e | 0 | 21.973 | 28.054 | 18.785 | 23.868 | 70.707 | 70.163 | 48.190 | 6.41 | 40.23 | 43.93 |

#### 3B shared 正式（PIECEWISE）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-3b-shared-t1-20261217-a | 0 | 21.810 | 23.740 | 17.019 | 23.764 | 64.524 | 64.407 | 42.597 | 0.06 | 40.22 | 43.75 |
| perfmem-3b-shared-t1-20261217-b | 0 | 21.812 | 25.467 | 17.797 | 20.641 | 63.905 | 63.594 | 41.782 | 0.06 | 40.23 | 43.82 |
| perfmem-3b-shared-t1-20261217-c | 0 | 22.689 | 24.173 | 19.242 | 21.481 | 64.896 | 64.729 | 42.040 | 0.06 | 38.22 | 41.87 |
| perfmem-3b-shared-t1-20261217-d | 0 | 22.756 | 24.866 | 19.253 | 20.701 | 64.820 | 64.539 | 41.783 | 0.06 | 38.21 | 41.88 |
| perfmem-3b-shared-t1-20261217-e | 0 | 22.028 | 24.108 | 16.865 | 22.809 | 63.782 | 63.574 | 41.546 | 0.06 | 38.21 | 41.74 |

#### 3B native 对齐对照（PIECEWISE+contiguous+init=false+allocator=False）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-3b-native-aligned-20261217-a | 0 | 22.972 | 26.766 | 21.926 | 23.148 | 71.840 | 71.232 | 48.261 | 6.41 | 38.22 | 41.73 |
| perfmem-3b-native-aligned-20261217-b | 0 | 22.918 | 26.700 | 21.866 | 23.065 | 71.631 | 71.270 | 48.352 | 6.41 | 38.19 | 41.64 |
| perfmem-3b-native-aligned-20261217-c | 0 | 22.049 | 25.913 | 21.072 | 23.991 | 70.976 | 70.918 | 48.869 | 6.41 | 38.22 | 41.85 |
| perfmem-3b-native-aligned-20261217-d | 0 | 22.965 | 26.793 | 21.959 | 23.218 | 71.970 | 71.815 | 48.850 | 6.41 | 38.20 | 41.93 |
| perfmem-3b-native-aligned-20261217-e | 0 | 22.085 | 28.896 | 18.887 | 23.214 | 70.996 | 70.767 | 48.682 | 6.41 | 38.21 | 41.86 |

#### 27B native 正式（fused GDN）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-27b-native-20261217-a | 0 | 21.825 | 62.896 | 55.857 | 58.920 | 177.673 | 177.426 | 155.601 | 57.97 | 22.13 | 26.15 |
| perfmem-27b-native-20261217-b | 0 | 22.654 | 63.454 | 53.220 | 61.645 | 178.319 | 178.260 | 155.606 | 57.97 | 22.13 | 26.09 |
| perfmem-27b-native-20261217-c | 0 | 22.730 | 66.185 | 53.059 | 57.839 | 177.083 | 176.250 | 153.520 | 57.97 | 22.13 | 26.15 |
| perfmem-27b-native-20261217-d | 0 | 21.986 | 66.825 | 53.237 | 58.144 | 178.206 | 178.194 | 156.208 | 57.97 | 22.13 | 26.18 |
| perfmem-27b-native-20261217-e | 0 | 22.058 | 65.219 | 53.871 | 58.160 | 177.250 | 177.102 | 155.044 | 57.97 | 22.13 | 26.14 |

#### 27B native 对齐对照（GDN triton+projection_contiguous）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-27b-native-gdn-triton-20261217-a | 0 | 22.081 | 63.807 | 55.856 | 57.822 | 177.484 | 177.277 | 155.195 | 57.97 | 22.14 | 26.10 |
| perfmem-27b-native-gdn-triton-20261217-b | 0 | 22.965 | 64.229 | 56.026 | 57.812 | 178.068 | 177.666 | 154.701 | 57.97 | 22.14 | 26.12 |
| perfmem-27b-native-gdn-triton-20261217-c | 0 | 22.118 | 66.166 | 53.020 | 57.826 | 177.012 | 176.372 | 154.253 | 57.97 | 22.13 | 26.25 |
| perfmem-27b-native-gdn-triton-20261217-d | 0 | 22.058 | 63.366 | 56.045 | 57.833 | 177.244 | 177.205 | 155.147 | 57.97 | 22.12 | 26.11 |
| perfmem-27b-native-gdn-triton-20261217-e | 0 | 22.971 | 63.672 | 54.002 | 60.517 | 178.191 | 177.687 | 154.716 | 57.97 | 22.12 | 26.16 |

#### 27B shared 正式（triton 常规 GDN + add_fp32 norm）

| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| perfmem-27b-shared-20261217-a | 0 | 22.661 | 51.677 | 36.741 | 37.652 | 126.070 | 119.061 | 96.400 | 0.51 | 22.13 | 26.13 |
| perfmem-27b-shared-20261217-b | 0 | 22.724 | 47.524 | 33.507 | 37.643 | 118.674 | 118.211 | 95.487 | 0.51 | 22.14 | 26.26 |
| perfmem-27b-shared-20261217-c | 0 | 22.034 | 51.339 | 34.768 | 39.960 | 126.067 | 118.704 | 96.670 | 0.51 | 22.11 | 26.19 |
| perfmem-27b-shared-20261217-d | 0 | 22.944 | 48.213 | 34.009 | 36.935 | 119.156 | 119.144 | 96.199 | 0.51 | 22.13 | 26.14 |
| perfmem-27b-shared-20261217-e | 0 | 21.981 | 51.773 | 33.758 | 39.692 | 125.223 | 118.128 | 96.147 | 0.51 | 22.13 | 26.28 |

## 5. 进程 PSS 与 GPU 侧旁证

- 监控样本的 `nvidia-smi` 内存字段为 `[N/A]`，本轮没有可用的逐 rank GPU 显存读数；GPU 侧证据使用 vLLM `Model loading took ... GiB memory` 与 IPC `bound_bytes`/真实 `copied_base_bytes`。
- 进程 PSS 合计峰值（三节点分别求和）在两臂间没有明显下降；仅看 CPU 进程 PSS 无法反映 GPU/pinned/IPC 权重副本差异，因此必须以整机 8 秒对齐峰值 + 模型加载/bound bytes + PSS + phase 窗口联合判断。
- phase 窗口（逐节点峰值之和，非严格同刻）随 5 次统计归档在 `REVISION_5RUN_STATS.json` 与每轮 `summary.json`。

## 6. 算法侧限制与被迫修改算法的困境

### 6.1 当前算法侧限制

1. **固定任务与固定采样协议是 A/B 的前提**：单题 `train_batch_size=1`、每题 3 个输出（`n=3`）、固定 seed、固定数学答案精确匹配 reward、固定最大响应长度（3B 768 / 27B 64）。改这些量会同时改变 token 分布、响应长度、old logprob、奖励分布、内存峰值和步时，当前两臂对比立即失去可比性。
2. **GRPO 需要组内奖励有方差；当前固定性能负载可能没有学习信号**：27B `TEMPERATURE=0` 时三条 greedy 输出相同且奖励全 0，组内优势全 0、梯度为 0，训练步退化为“rollout + logprob + 空更新”。3B `TEMPERATURE=1.0` 时输出有差异、部分 step `grad_norm` 非零。训练有效性不能只靠零梯度性能组证明；本报告另用固定响应非零 advantage parity 组验证有梯度路径（见精度报告）。
3. **长链推理 + 稀疏二值奖励**：768 token 长 CoT 使 rollout 解码时间和 KV/激活内存按长度增长；数学最终答案奖励稀疏，很多样本全 0 或全 1，组内无梯度；奖励只检查最终答案，过程错误无法区分。
4. **在线 RL 的训推数值耦合**：需要 actor 重算 `old_log_prob`、维护 rollout 与 training 概率一致性；rollout 与 actor 的 logprob 偏差通过 importance ratio/clip 影响更新稳定性。为避免数值偏差，当前选择 frozen unmerged LoRA、关闭 KL/reference、保持 BF16 actor logprob；这些约束减少了显存和优化器状态，也限制了可训练容量和探索强度。
5. **单基座共享只解除内存副本，不解除算法约束**：IPC 共享让同一份权重同时服务 actor 和 vLLM，但不改变 reward、采样、响应长度、GRPO 组方差和 off-policy 问题。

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

核心困境：**不修改算法，固定负载可能没有学习信号或泛化不足；修改算法，又会让性能/内存 A/B、数值门槛和历史基线全部不可直接比较，而且许多“省算力”的修改（低精度 rollout、少算 old_log_prob、异步 staleness）恰好会增加 policy mismatch，破坏 RL 稳定性。**

### 6.3 解决方案

1. **把“算法契约”和“系统工程优化”分开**：当前报告只把算法不变的优化放进 A/B（单基座 IPC、零拷贝、共享 KV/内存边界、NCCL 通道数、固定 graph/eager 路径、有界 KV）。算法变更另立实验，不复用当前 A/B 结论。
2. **先解决学习信号，再谈吞吐**：单独验证 `temperature > 0` 的随机采样或 group filtering/refill，选能让同组出现不同 reward 的数据/长度；记录每步非零 advantage 比例、reward 分布、`grad_norm`。27B 若必须用 greedy 评测性能，则继续作为零梯度性能/内存负载报告；训练有效性用带梯度负载（固定响应 scores `[1,0,0]` 或另验随机采样配置）证明。
3. **保持数值安全边界**：actor/old_log_prob 保留 BF16 + FP32 归约/softmax；不把低精度近似直接用于 importance weight。任何低精度 rollout、近似 logprob、过滤/截断、异步更新，必须先过 token 长度一致、无 NaN/Inf、rollout-vs-actor logprob 偏差有限、权重/storage 审计通过、奖励/收敛不退化。
4. **优先做代价小、算法语义不变的改动**：在单基座已省出内存后适度增加并发/微批填满 PP 流水线；对 3B 尝试单节点 PP1 副本或更大 batch 的独立实验；对 27B 保持 PP3 但增加可并行微批/请求数；这些都不改 GRPO 数学定义，但需要另开兼容性验证。

## 7. 算力是否足够支撑训练，需要什么精度

### 7.1 当前算力是否足够

按本轮 5 次统计，**当前 3 节点 BF16 算力足够支撑本固定负载的 actor/LoRA 训练，真正卡住的是 rollout 解码和内存/带宽，而不是 Tensor Core 算力**：

- 3B 稳态 gen 中位数约 **38.20 s**（shared 38.22 s），稳态 step 约 **41.75 s**（shared 41.88 s）；gen 占 step 绝大多数时间，actor 前向/反向只占约 1.9 s 量级。
- 27B 稳态 gen 中位数约 **22.13 s**（shared 22.13 s），稳态 step 约 **26.15 s**（shared 26.19 s）；actor 更新约 1.9 s，仍远小于 gen。
- 当前 batch/序列长度下 GPU 计算单元利用率不高；增大 batch/并发直到算力打满之前，首先遇到的是内存容量、273 GB/s 内存带宽和跨节点 PP 通信，而不是 BF16 FLOPS 不够。
- 限制：27B 正式 perfmem 是零奖励/零梯度负载，`update_actor` 未包含有效梯度更新，不能据此宣称 27B 大 batch 有效训练算力充足；3B 本组 batch=1、n=3、响应 768，也只证明当前负载足够，不证明高并发/更长生产负载足够。

### 7.2 需要什么精度的算力

- **训练/actor 侧（含 old_log_prob 和梯度）**：矩阵乘/前反向使用 **BF16（或 FP16）Tensor Core** 是合理基线；累加、softmax、cross-entropy、loss/advantage 归约和优化器状态使用 **FP32 累加/FP32 主状态**，避免 BF16 累加造成 logprob/梯度精度问题。不需要 FP32 矩阵乘（会显著放大权重/激活带宽和算力需求）。当前已验证基线是 **BF16 actor + BF16 rollout + FP32 关键归约**；FP8/FP4 训练未验证，不能用于 actor gradient/old_log_prob。
- **Rollout/推理侧**：当前基线是 **BF16** 权重与 activation。FP8（E4M3）理论上把权重读取字节减半，对 273 GB/s decode 瓶颈有直接价值；但会改变 logits/logprob，必须先过与 BF16 基线一致的 token/logprob 偏差门槛，且不能把 FP8 rollout 与 BF16 actor 的混合结果当严格 parity。FP4/INT4 只可能在 rollout 侧配合更强校准/验证作为未来选项。
- **结论**：需要的是 **BF16/FP16 Tensor Core 计算能力 + FP32 累加与数值归约**；当前硬件算力对固定小 batch 负载是够的。限制精度的目的是省内存带宽和显存，而不是补算力；任何低精度 rollout 都必须在算法侧先通过数值一致性验证。

## 8. 273 GB/s 内存带宽在 verl 训练框架下的问题与改进

### 8.1 为什么 273 GB/s 是核心约束

当前每节点是统一内存节点，CPU、GPU、KV、激活和跨进程通信共享 **273 GB/s**（峰值，实际可用还受并发/调度影响）。即使单基座 IPC 省掉了第二份权重**容量**，每个 decode step 仍必须把当前 PP stage 的权重从内存流一遍。

按 IPC 绑定的实际权重字节估算（单批 1 题×3 输出、PP3 流水线需要串行经过三 stage 的保守下界）：

| 模型 | 三 rank 绑定字节合计 | 串行权重流下界（÷273 GB/s）×响应 token 数 | 本轮实测 gen 中位数 | 实测 / 权重流下界 | 有效权重流带宽（按串行等价） |
|---|---:|---:|---:|---:|---:|
| 3B | 6.794 GB（6.328 GiB） | 6.794/273×768 = **19.1 s** | native 38.20 s / shared 38.22 s | 约 **2.0–2.1×** | 约 134–141 GB/s（约 50%） |
| 27B | 54.713 GB（50.96 GiB） | 54.713/273×64 = **12.8 s** | native 22.13 s / shared 22.13 s | 约 **1.73×** | 约 158 GB/s（约 58%） |

这里的“下界”只算每个响应 token 读一遍模型权重的最小流量，不含 KV/激活读写、kernel 开销、跨节点 PP 通信和调度气泡；实测仍比这个下界慢约 1.7–2.1 倍，说明：

1. **小 batch 下权重读取没有被并发摊销**：当前 1 题×3 输出，decode 每次只产 3 个 token，却要流整份模型权重；batch 越大，每字节权重对应的生成 token 数越多，273 GB/s 的吞吐才用得更值。
2. **PP3 在单微批下 stage 串行**：PP3 单请求无法用多个 microbatch 填满流水线，stage 0 读完自己的分片算完，发跨节点激活后才轮到 stage 1，三节点带宽没有并行起来。若能把多个请求/微批填入流水线，理想下界从“三 stage 串行权重和”变为“最大 stage 权重”，按字节估算有约 **2.7–2.8×** 的流水线重叠空间（3B 9.1 ms/步 vs 24.9 ms/步；27B 71.3 ms/步 vs 200.4 ms/步），之后才会遇到通信/KV/算力瓶颈。
3. **verl 同步阶段切换让带宽利用率更低**：sync 模式下 `rollout → old_log_prob → update_actor` 分阶段运行，阶段之间还有权重同步（27B 约 1.3–1.4 s/step，尽管 LoRA adapter 本身很小，屏障/同步开销明显）；rollout 时 actor 不用带宽，训练时 vLLM 不用带宽，统一内存带宽无法跨阶段重叠。
4. **KV 和激活也走同一带宽**：长响应 768 token 使 KV/激活显著；有界 KV 只限制容量，不消除每 token attention 的 KV 读写；响应越长、越接近 decode 带宽上限。
5. **273 GB/s 是统一内存共享的**：GPU 读写权重/KV 时，CPU Ray、tokenizer、reward、监控、页面回收也会竞争同一内存带宽；高分区/高并发时带宽争用会放大步时波动。

### 8.2 在 verl 框架下的具体改进方向

按优先级（都需要单独立项验证，不能混入当前 A/B 结论）：

1. **先提高 rollout 并发和微批，摊销权重流**：当前 `max_num_seqs=3`、1 题×3 输出生产 3 token/次权重流，带宽利用率只有约 50–58% 串行下界。可在内存余量内增加并发请求数/题目数或微批，使一次权重读取服务更多 token；3B 单基座省出约 6 GiB 后更有条件提高并发，27B 省出约 59 GiB 后可用部分余量换取更大 KV/并发，但需同时检查 KV 容量和 273 GB/s 争用。对 3B 可单独评估单节点 PP1 多副本（若整模型和 KV/激活能放入单节点 128 GiB）：消除跨节点 PP 串行与通信；对 27B PP3 保持容量可行，但用多请求填流水线。
2. **改善 PP 流水线与跨节点通信重叠**：引入多 microbatch/异步请求调度，让 stage 间重叠；尽量把跨节点发送与下一 token/下一请求计算重叠。verl 的 `update_weights` 目前是同步屏障；可研究异步权重同步/与 rollout 尾部 overlap，但会引入 staleness/off-policy 问题，必须先过算法侧 logprob/收敛门槛。
3. **减少每 token 需要读取的字节**：rollout 侧低精度权重（如 FP8 E4M3）可把权重流减半，对 273 GB/s 最直接；actor/old_log_prob 保持 BF16 + FP32 归约。需验证 token/logprob 偏差与 importance ratio 稳定性，且不能把 FP8 rollout 与 BF16 actor 当严格同精度 A/B。KV 侧可研究量化/压缩/更精细的容量预算；当前 3B 64 MiB/rank、27B 512 MiB/rank 已是有界设置，但 768-token 长响应下 KV/激活带宽仍是结构性成本。
4. **减少无效流量和额外拷贝**：单基座 IPC 已消除第二份权重加载与拷贝（真实计算的 `copied_base_bytes=0`）；进一步避免权重同步/权重格式转换中的 host 往返和额外打包。保持 frozen unmerged LoRA（adapter 很小，27B 约 131 MiB），避免全量权重 merge/复制产生额外带宽峰值。3B 的 graph 模式对照见第 2/3 节；在正确性允许时回到更高效的 graph 模式可减少 kernel launch/小算子开销，但不能只靠这个突破 273 GB/s 的权重流下界。
5. **监控指标要加“带宽效率”**：以后每轮报告建议记录每步有效权重读字节、decode step 数、等效权重流带宽（GB/s）、gen 时间与 `sum(shard_bytes)/273GB/s` 下界比值、PP 各 stage 等待时间及跨节点通信时间；否则只看整机内存峰值和 step 时间，无法区分“带宽打满”与“流水线/通信空转”。

## 9. 对四点质疑的核对与限制

### 9.1 四点质疑逐条核对

1. **“3B CUDA Graph 模式差异可能显著影响 5.64 GiB 的归因”**：**部分成立，已补对照**。3B native 默认 `FULL_AND_PIECEWISE`，shared 强制 `PIECEWISE`；新增 `native + PIECEWISE` 量化 graph 差（-0.13 GiB），新增 `native aligned`（graph/layout/init/allocator 对齐）与 shared 对照拆分共享路径贡献。报告不再把 5.64 GiB 全部归因于 IPC 共享。
2. **“27B GDN fused→常规路径差异；残余约 1.75 GiB 未解释”**：**成立，已补对照并改口径**。27B 新增 `native + GDN triton + projection_contiguous` 臂；正式 native vs shared 的残余约 1.26 GiB（本轮 5 次中位数；此前 4 次均值约 1.75 GiB）不归因于共享基座，明确记为包含 GDN/norm 实现路径、layout、运行时与测量口径差异。GDN 对照 vs native 为 -0.15 GiB（95% CI [-1.06, 1.03]，跨 0），说明该固定负载下 GDN+layout 单独变化对峰值内存影响很小；GDN 对照 vs shared 仍差 +58.57 GiB（含共享绑定/norm 延迟变换/运行时），不写成“已完全解释”。
3. **“初始化顺序、allocator、QKV 布局未列入 A/B 配置表，不能声称只切换 `SHARE_MEGATRON_BASE`”**：**成立，已改**。第 1.2 节列出完整差异表；3B 增加 aligned 对照；训练 parity 证明 `VERL_QKV_STORAGE_LAYOUT` 同时影响 Megatron actor；全文改称“切换共享路径及其必要配置组合”，不再声称只切换 `SHARE_MEGATRON_BASE`。
4. **“整条优化链/边缘设备推断混杂拓扑、NCCL、KV、宿主机清理、不同负载和 baseline，不能与 27B 干净 A/B 混同”**：**成立，已降级**。本报告的 27B 因果结论只引用本轮同权重、固定负载、5 次统计与对照臂的干净 A/B；历史优化链（拓扑、NCCL、KV、宿主机清理、不同负载/baseline）仅作为工程观察/外推假设，不混入 27B 干净 A/B 因果结论。

### 9.2 限制与未纳入

- 已作废/未验证组不纳入正式结论：`perfmem-3b-native-20261217-a`（`temperature=0 + 768` 数值异常）、被停止的 `perfmem-3b-shared-20261217-a`（同名无 `t1`），以及历史 `q25-3b-memory-pair-native-20261216-a` 与配对组；FP8 native vs BF16 shared 组不作严格 parity 证据。
- 27B 本组配置来自已验证 run e，但 4 步运行暴露了 `temperature=0` 下 actor logprob one-hot、零奖励/零梯度的负载限制；结论仅适用于该固定零梯度负载，不代表非零 reward 更新负载。有梯度路径见独立训练 parity/扩展样本（`results/PRECISION_PARITY_3B_27B.md`）。
- 3B/27B 正式 A/B 都是“共享路径及其必要配置组合”，并非单一 `SHARE_MEGATRON_BASE` 开关；对齐对照仍有少量差异（3B aligned 与 shared 仅差 load_format/共享绑定；27B GDN 对照与 shared 还差共享绑定与 norm 延迟变换）。
- 同 8 秒对齐峰值按 ≤8 秒窗口配对，不是微秒级同刻；phase 窗口内逐节点峰值之和也不是严格同刻。
- 每臂 5 次统计的 bootstrap 95% CI 基于 10,000 次重采样，n=5 的区间较粗；原始内存时间序列已压缩归档，可重算。
- 精度结论单独记录在 `results/PRECISION_PARITY_3B_27B.md` 与 `results/PRECISION_AB_3B_27B.summary.json`、`results/TRAIN_PARITY_3B_27B.summary.json`；precision-only/训练 parity 配置（`top_k=1`、`raw_logprobs`、固定响应、`full_determinism` 等）不复用为 perfmem 证据。27B 的 `full_determinism` 尝试 `prec-27b-native-det-20261217-a` 以 exit 1 失败（vLLM 不支持 `GDN_ATTN` 的 batch-invariant），已排除。
- 3B 严格精度组是单 prompt、单步、零梯度、`top_k=1` 重复样本，只能支撑推理/actor 前向结论；3B 默认组尚无同臂复跑直接证据；27B `1.1e-3` 包含 GDN/norm 实现路径差异，不能仅用同臂复跑排除。
- 历史 run 日志与作废组归档未改动；本报告仅更新汇总、对照臂与统计口径说明。
