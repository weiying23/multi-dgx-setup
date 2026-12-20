# veRL 训推单副本：优化代码、文档与数据归档

日期：2026-12-16；2026-12-17 更新 3B/27B 同权重 BF16 A/B（5 次随机顺序 run 级统计、对齐对照臂、训练 parity、多 prompt 非零 advantage 精度样本）。实验模型为 Qwen2.5-3B-Instruct BF16 与 Qwen3.8-27B BF16-DEQUANT，硬件为 3×DGX Spark，Megatron PP3/TP1/DP1，冻结未合并 LoRA 基座。本目录归档源码、脚本、分析文档和机器可读汇总数据，不包含模型权重、运行响应或大型日志。

> 三机/新模型接入踩坑与可复用接入手册见 [04-verl三机适配与新模型接入踩坑.md](04-verl三机适配与新模型接入踩坑.md)（含 3B/27B 实测、GDN 特殊路径、resume/rebind 边界与硬规则）。

## 2026-12-17 最新结论：3B / 27B 同权重 BF16 A/B

**口径修正**：正式 A/B 不是“仅切换 `SHARE_MEGATRON_BASE`”，而是“切换共享路径及其必要配置组合”（`load_format=megatron_ipc`、QKV `projection_contiguous`；3B 还伴随 graph mode/初始化顺序/allocator，27B 还伴随 GDN fused→常规 triton 与 `linear_attn.norm.weight` 的 `add_fp32` 延迟变换）。本轮每臂 5 次随机/交替顺序运行，报告 run 级中位数、bootstrap 95% CI 与最小–最大值；内存口径统一为“**8 秒对齐三节点合计峰值**”。原始 2 秒 `MemTotal/MemAvailable` 序列压缩归档在 `results/memory_series/`（附 `index.json`）。

| 模型 | 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 基线增量中位数 GiB [95% CI] | vLLM 加载合计中位数 GiB | 变化 |
|---|---|---:|---:|---:|---:|---:|
| 3B | native 正式（FULL_AND_PIECEWISE） | 5 | 70.66 [69.73, 71.60] | 48.30 [47.86, 48.64] | 6.41 | — |
| 3B | native + PIECEWISE（graph 对照） | 5 | 70.52 [70.16, 71.33] | 48.19 [48.14, 48.49] | 6.41 | 相对 native 正式 -0.13 GiB（CI [-1.07, 1.28]，跨 0）；gen 慢约 2.0 s |
| 3B | native aligned（PIECEWISE+contiguous+init=false+allocator=False） | 5 | 71.23 [70.77, 71.81] | 48.68 [48.26, 48.87] | 6.41 | 相对 shared +6.83 GiB（CI [6.23, 7.70]） |
| 3B | shared 正式（PIECEWISE） | 5 | 64.41 [63.57, 64.73] | 41.78 [41.55, 42.60] | 0.06 | 峰值 **-6.25 GiB (-8.8%)**；增量 -6.51 GiB (-13.5%) |
| 27B | native 正式（fused GDN） | 5 | 177.43 [176.25, 178.26] | 155.60 [153.52, 156.21] | 57.97 | — |
| 27B | native GDN triton（triton+projection_contiguous） | 5 | 177.28 [176.37, 177.69] | 154.72 [154.25, 155.20] | 57.97 | 相对 native -0.15 GiB（CI [-1.06, 1.03]，跨 0） |
| 27B | shared 正式（triton 常规 GDN + add_fp32 norm） | 5 | 118.70 [118.13, 119.14] | 96.20 [95.49, 96.67] | 0.51 | 峰值 **-58.72 GiB (-33.1%)**；增量 -59.40 GiB (-38.2%) |

- 全部 35 个正式/对照 run exit 0；shared 三 rank 真实计算的 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` 通过（每轮 30 条 OK、0 FAIL）；训练 parity 的 shared 内容/版本审计各 rank 稳定。
- **3B 归因**：独立 vLLM 加载上限约 6.35 GiB，实测加载下降 6.35 GiB；graph mode 单独变化对峰值内存影响很小（-0.13 GiB，CI 跨 0）但使 gen 慢约 2.0 s；对齐对照 native aligned vs shared 仍差 +6.83 GiB，说明共享路径贡献与去掉第二份权重一致。正式 native vs shared 仍不能写成“仅切换 SHARE”。
- **27B 归因**：vLLM 加载下降 57.46 GiB；5 次中位数峰值下降 58.72 GiB，残余约 1.26 GiB（此前 4 次均值口径约 1.75 GiB）；GDN+layout 对照相对 native 为 -0.15 GiB（CI 跨 0），相对 shared 仍差 58.57 GiB（扣除加载差 57.46 GiB 后残余约 1.11 GiB，包含共享绑定/norm 延迟变换/运行时与测量差异）；残余不归因于共享基座。
- **3B 精度口径**：`full_determinism=true` 严格组两臂 3/3 条 768-token 输出逐字一致、精度指标逐位相同；但该组是单 prompt、单步、零梯度、`top_k=1` 下 3 条重复样本，只能表述为“在单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异”。3B 默认组尚无同臂复跑直接证据，只与 27B 同臂非确定性一致，不写成“已证明不是共享基座引入”。
- **27B 精度口径**：对齐样本 actor 指标逐位相同，vLLM `rollout_log_ppl` 差约 `1.1e-3`，**包含 GDN fused→常规 triton 路径与 norm `add_fp32` 延迟变换差异**；同臂复跑（native a/b 2/3 条不一致、shared a/b 1/3 条不一致）证明存在非确定性，但不能单独排除路径差异；`FULL_DETERMINISM=true` 因 vLLM 不支持 `GDN_ATTN` batch-invariant 失败。结论限定为“未观察到精度退化”，不宣称逐 token 位级一致。
- **有梯度训练 parity 与扩展样本**：3B/27B 固定响应单 prompt×3 行 3 步 + 4 prompt×4 步（每题 1 正确+2 错误、scores `[1,0,0]`、非零 advantage/梯度）中，对齐 layout 的 native-contig 与 shared 的 gradient/adapter/optimizer hash 与数值 delta 逐位一致；4 prompt 运行 244 个精度/训练指标字段逐位相同（仅 52 个计时/CPU 内存/吞吐字段不同）。正式 native 的 `gqa_interleaved` 与 shared 的 `projection_contiguous` 存在 Megatron actor QKV layout 路径差异，不能当作共享基座退化。
- **27B 正式 perfmem 口径**：`TEMPERATURE=0` 导致 actor `compute_log_prob` 使用 `1e-8`、step 2–4 `training_ppl=1.0`/`training_log_ppl=0.0`、reward 全 0、`grad_norm=0`；只代表固定零梯度负载，不用于 actor-vs-rollout 精度门槛。精度补充来自独立 precision-only/训练 parity 运行。

### 最新文档与数据索引

| 内容 | 文件 |
|---|---|
| 正式性能/整机内存 A/B 报告（含完整配置差异表、4 点质疑核对、算法限制、算力/精度、273 GB/s 带宽分析） | [results/PERF_MEMORY_3B_27B.md](results/PERF_MEMORY_3B_27B.md) |
| 5 次 run 级统计与自动生成表 | [results/REVISION_5RUN_STATS.json](results/REVISION_5RUN_STATS.json)、[results/REVISION_TABLES.md](results/REVISION_TABLES.md) |
| 原始 MemTotal/MemAvailable 时间序列（gzip）与索引 | `results/memory_series/*.memory-detail.jsonl.gz`、[results/memory_series/index.json](results/memory_series/index.json) |
| 3B/27B 精度 A/B、训练 parity 与多 prompt 非零 advantage 样本 | [results/PRECISION_PARITY_3B_27B.md](results/PRECISION_PARITY_3B_27B.md)、[results/TRAIN_PARITY_3B_27B.summary.json](results/TRAIN_PARITY_3B_27B.summary.json)、`results/train_parity/` |
| 3B/27B 实验流程踩坑与复现自检（23 条） | [results/PITFALLS_3B_27B.md](results/PITFALLS_3B_27B.md) |
| 三机适配与新模型接入踩坑手册 | [04-verl三机适配与新模型接入踩坑.md](04-verl三机适配与新模型接入踩坑.md) |
| 27B 单基座 IPC 端到端验收（训练/adapter/checkpoint/resume8/greedy） | [results/q38-27b-bf16-ipc-single-base-validation.md](results/q38-27b-bf16-ipc-single-base-validation.md) |
| 3B 共享基座 IPC 验证与历史张量审计 | [results/META_IPC_VALIDATION.md](results/META_IPC_VALIDATION.md) |
| NCCL 单通道、KV 预算与历史进程清理 | [results/MEMORY_REDUCTION_NCCL_KV.md](results/MEMORY_REDUCTION_NCCL_KV.md) |
| 通用 BF16 IPC 定向测试（142 passed） | [results/generic-bf16-ipc-tests.md](results/generic-bf16-ipc-tests.md) |
| 逐 run 失败/排除/口径受限索引（31 条） | [results/attempts.json](results/attempts.json) |
| 机器可读汇总 JSON（perfmem/precision/parity/phase/PSS/失败退出码等） | `results/*.summary.json`、`results/*.json`、`results/*.exit-code` |
| 当前源码、launcher、诊断与汇总脚本 | `code/verl/`、`scripts/improved/`、`diagnostics/` |
| 归档完整性校验 | [SHA256SUMS](SHA256SUMS) |

## 历史工作及结论（01–03，保留原文）

| 工作 | 过程与结果 | 分析文档 |
|---|---|---|
| 三份 rollout 权重合一 | 将三个完整 TP1 vLLM 副本改为一个跨三节点 PP3/TP1 引擎；完成训练、adapter 热更新、checkpoint 和非共享路径 resume。rollout 权重由 17.46 降至 6.41 GiB，但固定负载 step 2–4 慢 21.8%，不是性能优化。 | [01-三份rollout权重合一.md](01-三份rollout权重合一.md) |
| RL 与 rollout 权重合一 | Megatron 先启动并提供同节点 CUDA IPC；vLLM 以 meta 建模并在 profiling 前绑定冻结基座，不调用 vLLM 基座 `load_weights()`。三个 rank 均为 `copied_base_bytes=0`，greedy 输出与原始 loader 一致。 | [02-RL与rollout权重合一.md](02-RL与rollout权重合一.md) |
| 内存清理 | 将大额非权重开销归因到 NCCL 初始化并限制为单通道，KV 从 1 GiB/rank 降至 64 MiB/rank，同时在用户确认后清理 8.66 GiB 历史 pytest/Ray 残留。 | [03-内存从125GiB压缩到61GiB.md](03-内存从125GiB压缩到61GiB.md) |

内存数字必须保留测量口径：

- 旧共享路径四步采样峰值约 **125.008 GiB**；优化后的 v43 四步峰值为 **71.989 GiB**。
- 清理历史残留后的 v44 是较短的一步 greedy 验证，峰值为 **61.620 GiB**，不能冒充与 v37 完全相同的四步负载。
- 三节点启动前占用由约 30.05 降至 **21.55 GiB**。v43 的 GPU 进程读数合计约 13.742 GiB，单一 BF16 基座为 6.328 GiB。
- 历史等 KV 对照保留在 [provenance/历史等KV内存对照.md](provenance/历史等KV内存对照.md)，不用新结果改写旧记录。

## 源码、补丁与脚本

- `code/verl/` 是唯一源码目录，不另存 original/improved 两份副本；2026-12-17 已更新为包含通用 BF16 IPC（27B GDN 延迟 norm transform、meta loader v2、tied PP、QKV layout、checkpoint metadata 广播/校验）的当前实验源码。
- 第一次提交 `d591f75` 在同一路径加入 PP3 实验前的本地原始 veRL 工作树；`b591ceb` 更新为 3B 共享基座版；`fcd5337` 重命名归档目录；2026-12-17 提交把代码更新到 3B/27B 通用 BF16 IPC 版。
- 原始工作树包含 2026-12-15 之前的已有本地修改，**不是强制恢复的 GitHub 纯净 HEAD**。其 HEAD、remote 和已有 dirty 状态见 `provenance/original-git-*.txt`。
- 源码树排除了 `.git`、虚拟环境、pytest/ruff 缓存、`__pycache__` 和 pyc 文件；其他源码、测试、配置和文档完整保留。

已生成的差异文件：

- `patches/00-verl-original-to-improved.patch` / `.stat`：历史阶段原始→3B 共享基座版的组合差异（22 个文件，约 1186 行新增、20 行删除）。
- `patches/01-三份rollout权重合一-历史阶段.diff`：第一项工作的历史阶段 diff。
- `patches/03-launcher-original-to-improved.diff`：历史 launcher 从共享前到最终内存优化版的变化。
- `patches/02-generic-bf16-ipc-3b-27b.diff` / `.stat`：2026-12-17 从上一归档版本到当前 3B/27B 通用 BF16 IPC 源码的差异。

脚本与诊断：

- `scripts/improved/run_q25_3b_pp3_single.sh`：3B launcher（支持 native/shared、precision-only 可选 env、KV/NCCL/图模式控制）。
- `scripts/improved/run_q38_27b_bf16_ipc.sh`：27B launcher（同骨架，BF16-DEQUANT、GDN LoRA 配置、共享基座）。
- `scripts/improved/run_fixed_ab.sh`、`validate_fixed_ab.py`、`run_memory_monitored.sh`、`monitor_memory_detail.sh`、`monitor_nodes.sh`、`probe_*.sh`、`snapshot_process_pss.py`、`summarize_*.py`：固定负载 A/B、内存监控与汇总。
- `diagnostics/dequant_fp8_to_bf16.py`：27B FP8→BF16 反量化与配置清理。
- `diagnostics/sitecustomize.py`：opt-in vLLM worker 内存探针。
- `diagnostics/summarize_perfmem.py`、`summarize_precision.py`、`summarize_phase_memory.py`、`summarize_memory_jsonl.py`、`nccl_memory_probe.py`、`estimate_qwen3_235b_capacity.py`：正式 perfmem、精度、phase 窗口、内存 JSONL、NCCL 探针与容量评估。

脚本中的 `/workspace/learning`、`/opt/models` 等路径对应当前三机实验容器，复用时需按环境调整。原始运行日志与响应仍保留在 `~/yw/learning/pp3-single-opt/logs/` 和 `output/`，大型日志与响应按约定不进入 Git；`results/` 已包含全部机器可读汇总、报告与失败退出码。

## 验证范围与未完成项

- 3B/27B 共享路径均已通过：三 rank 真实计算的 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`、adapter-only 热更新、正式 perfmem 4 步（每臂 5 次）、精度 A/B、训练 parity 与 4 prompt 非零 advantage 样本；27B 另通过非零 LoRA 训练、checkpoint 保存、新进程 `resume8`/IPC rebind 和固定 greedy。
- 3B 严格组在单 prompt、单步、零梯度、`top_k=1` 重复样本条件下逐位一致；27B 对齐样本 actor 指标逐位一致，vLLM rollout logprob 约 `1.1e-3` 数值级差（含 GDN/norm 实现路径差异），未观察到精度退化但未证明逐 token 位级一致（GDN batch-invariant 不支持）。有梯度训练 parity 与 4 prompt 非零 advantage 样本见 `results/PRECISION_PARITY_3B_27B.md`。
- 共享路径仍拒绝 FULL CUDA Graph（3B 实测错误 token/NaN logprob），只允许 eager 或 PIECEWISE；3B launcher 仍 fail-closed 禁止 shared resume；27B shared resume 已由 `resume8` 验证，但按模型单独验证前保持默认禁用。
- 3B 历史回归 169 项通过；通用 BF16 IPC 定向测试 142 项通过（见 `results/generic-bf16-ipc-tests.md`）。
- 当前结论不覆盖 35B FP8/MoE 或 200B 左右模型；235B 容量评估属于后续独立工作，不混入本轮验收数字。
- 保留 C1 500→700 步结论；PP3 单副本不是性能优化（固定负载可能慢于三副本），本轮 3B/27B A/B 的核心收益是整机内存下降；不声称更大模型或更高并发下的性能/内存结论。

## 2026-12-18 精度闭环补充（不改写历史结论）

详见 `results/precision_closure/REPORT.md`、`ANALYSIS_27B_TF2.json`、`ANALYSIS_3B_C.json`。

- **27B 自然响应 teacher-forcing A 组**：66 个自然响应 prompt、主集 33,160 token；12 个 `clos-27b-tf2-*` 运行全部 `render.exit-code=0`、`exit-code=0`、无 worker death/ERROR；N3−S 最差 macro mean `0.00150444 ≤ 0.00152393`、最差 p95 `0.00653961 ≤ 0.00657127`，signed mean 95% CI `[-4.16e-5, 7.00e-5]` 包含 0，**A 通过**。
- **3B B 组（real rollout→backward，对齐 `projection_contiguous` + `FULL_DETERMINISM=true` + 非零 reward 方差/advantage）**：2-prompt smoke 4 个干净运行可复现；8-prompt×3-step 主实验 `native-r1` 与 `shared-r1` 的 72 条训练 dump 逐字段一致、9 条 rank parity 记录 grad/adapter/optimizer 全部逐位一致，**B 通过**。
- **3B C 组（默认配置 native/shared ×3 干净复跑）**：**未通过**。预注册 sample-level mean logprob 判据在 step1/2 均失败；prompt `824ca505...` 的 step1 对齐对照中 `training/rollout_logprobs_diff_mean`（0.0086975 > 0.0041033）、reward、response length、actor entropy 等跨臂差异也超过同臂波动。`clos-3b-c-shared-r3` 因 teardown 出现 worker death 被严格排除并由 `shared-r4` 替代。故历史“3B 默认组尚无同臂复跑直接证据”限制表述不删除、不改写为“已证明不是共享基座引入”；补充事实是已有同臂复跑，但默认组跨臂差异仍超出同臂波动（默认配置仍包含 layout/GDN/norm 路径差异）。

## 2026-12-18/19 新增：Qwen3.5-122B-A10B（MoE）隔离接入与有界冒烟/回归

详见新建手册 [05-Qwen3.5-122B-A10B-MoE接入与三机共享基座.md](05-Qwen3.5-122B-A10B-MoE接入与三机共享基座.md)、`results/qwen35_122b_bringup_20261218/`（smoke 摘要、反量化/预检结果、回归摘要/JSON、CPU 测试日志）和 `patches/05-qwen35-122b-moe-ipc.diff`。历史条目中“未覆盖 MoE/35B/200B”保留为 2026-12-17 当时边界；本次只新增 122B MoE 接入证据，不改写历史 3B/27B 结论。

- **模型/权重**：`Qwen3_5MoeForConditionalGeneration`（`qwen3_5_moe`，122B 总参 / ~10B 激活；48 HF 层=36 GDN+12 full attention；256 experts top-8 + 1 shared；MTP 禁用）。官方 config/FP8 权重独立反量化到三节点 `/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT`；39 shards/38,717 keys 全 BF16，53 个文件 sha256 三节点一致，`dequant.exit-code=0`（脚本 `diagnostics/dequant_qwen35_122b_fp8_to_bf16.py`）。
- **共享基座/零拷贝**：新增 opt-in `VERL_CONTIGUOUS_MOE_EXPERTS=1` 预加载连续化 hook（`moe_storage.py`；32 modules / 8192 experts / 77,309,411,328 B per stage；`preserve_values=False` 在 HF load 前丢弃旧分散 storage 再连续分配）。新增 canonical per-expert → fused `w13_weight`/`w2_weight` zero-copy binder；122B 固定 `moe_backend=triton` 以避免 FlashInfer CUTLASS `swap_w13_to_w31()` copy。三 rank 实测 `copied_base_bytes=0`（bound bytes 82.82 / 80.39 / 81.92 GB）。`megatron_ipc_loader.py` post-load 校验忽略 `replace_parameter()` 重置的 `_version`，仍比较 data_ptr/storage_ptr/shape/stride/storage_offset。
- **有界冒烟**：`q35-122b-a10b-bf16-ipc-smoke3-20261218-213127` **PASS**：`render.exit-code=0` 且 `exit-code=0`，0 `Worker proc ... died unexpectedly`，0 Traceback/ERROR；完成 3 节点 rollout（46.2 s）、compute_log_prob、update_actor（102.1 s）、LoRA adapter sync（456 params/rank）与 `MEGATRON_BASE_AUDIT_OK`（before/after）；全节点 2 s 监控峰值 used node1/2/3 = 108.95/101.31/102.66 GiB（合计 312.92 GiB）。smoke1（连续化旧+新约 166 GB OOM）与 smoke2（共享基座驻留时 `gpu_memory_utilization=0.30` 过不了 vLLM 初始 free-memory 校验）保留为失败现场且未复用；隔离 122B launcher 默认 `GPU_MEMORY_UTILIZATION=0.20`、`KV_CACHE_BYTES=536870912`。
- **LoRA/目标边界**：rank 8/alpha 32、冻结未合并；仅 attention/GDN 投影（`linear_qkv`/`linear_proj`/`in_proj`/`out_proj`），不挂 routed-expert LoRA、不使用 `moe_single_grouped_weight=True`。冒烟单 prompt 抽到全 0 reward/advantage（`actor/pg_loss=0.0`、`actor/grad_norm=0.0`）；forward/backward/adapter sync 路径已跑通，但非零梯度 LoRA 更新幅度、外部 adapter 激活、122B resume/rebind/长训未验证（非阻塞边界）。
- **回归（新 run 名，不改写既有 `clos-*`）**：27B 自然响应 teacher-forcing A 组 4 臂×3 个 `reg122b-tf2-*` run 全部 `render.exit-code=0`/`exit-code=0`、无 worker death/ERROR/Traceback；N3−S worst macro mean `0.00150600 ≤ 0.00156133`、worst p95 `0.00605815 ≤ 0.00618767`、signed 95% CI `[-6.50e-5, 2.86e-5]` 含 0，`acceptance.passed=true`。3B B 组对齐 native/shared main pair `reg122b-3b-b-main-native-r1`/`shared-r1` 两个 run 均 3.0–3.1 min 干净退出，72 条训练 dump/9 条 parity 记录逐字段/逐位一致（`all_exact=true`）。CPU 4 套件 `30 passed`。回归过程透明记录：首个 wrapper 因 host `python3` 缺 numpy 在 analyzer 步骤失败（12 个 A run 本身均干净），已改用容器 `.venv/bin/python` 重跑分析并另启 phase-B runner；所有 run 目录未复用，详见 `results/qwen35_122b_bringup_20261218/regression/REGRESSION_SUMMARY.md`。
- **源码/脚本更新**：`code/verl/` 已同步上述 4 个改动文件与 2 个测试文件；新增 `scripts/improved/run_q35_122b_a10b_bf16_ipc.sh`、`run_q35_122b_bounded_smoke.sh`、`run_122b_regression_checks.sh`、`run_122b_regression_phaseB.sh`；`patches/05-qwen35-122b-moe-ipc.diff` / `.stat` 记录本轮相对上一归档源码/脚本/诊断的 13 文件变更。3B/27B 已验证 launcher 与既有 precision closure 脚本未修改。

### 2026-12-19 第一版验收更新（Run A/Run B PASS，fixed greedy 待跑）

按 27B/3B 标准补充的证据已追加到 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md`、`RUN_A_SUMMARY.json`、`RUN_B_SUMMARY.json`、`ACCEPTANCE_STATUS.json`；新增验收 runner `scripts/improved/run_q35_122b_acceptance_case.sh`，fixtures/parity dump/日志摘要见同目录。

- **CPU 全量定向测试**：12 个文件（含 122B 新 `test_moe_storage_on_cpu.py`）**150 passed**（`cpu_tests_full.log`）。
- **Run A（4 prompt×4 步固定响应非零训练 + 保存）PASS**：`acc122b-train4fixedsave2-20261218-234045`，`render.exit-code=0`/`exit-code=0`，0 worker death/Traceback/ERROR；4 步 `grad_norm=3.8954/4.5812/3.6649/4.3680`、reward mean `0.3333`、advantages 非零、adapter/optimizer delta 每步非零；`MEGATRON_BASE_AUDIT_OK=30`/FAIL=0/`MEGATRON_BASE_CONTENT_AUDIT=33`，`copied_base_bytes=0`；保存 `global_step_2`/`global_step_4`，adapter 32,780,400 B，合并 `global_step_2` 快照 26 文件/240 MB，无完整基座。
- **Run B（新进程 resume/rebind）PASS**：`acc122b-resume3-snap-20261218-235129`，`exit-code=0`，三 rank 均加载 PEFT/optimizer/RNG 并重新 IPC bind，`MEGATRON_BASE_AUDIT_OK=12`/FAIL=0；续训 step3 `grad_norm=3.9689`、advantage 非零，保存 `global_step_3`，三 rank `adapter_before` 与 Run A step2 `adapter_after` 一致。边界：不声称续训 step3 与未中断 step3 逐位一致（固定响应 fixture/index 与本地步计数差异）。
- **内存**：Run A node1/2/3 峰值 `106.592/103.118/103.203 GiB`；Run B `108.585/101.095/103.131 GiB`，均在 121.69 GiB/node 内。
- **边界/待跑**：122B 原生双基座 parity 因 128 GB/node 无法同时容纳双 stage 不适用；fixed greedy 尚未运行，后续在同一 acceptance 目录追加第二版，不改写本节历史。

### 2026-12-19 第二版验收更新（fixed greedy、CALCULATE_LOG_PROBS、外部 ADAPTER、PIECEWISE、IPC 修复）

上述第一版“固定 greedy 待跑”已由第二版覆盖；完整细节、逐项指标和失败现场见 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md` 第 8/9 节、`ACCEPTANCE_STATUS.json` 及各 `*_SUMMARY.json`。

- **Run B 诊断与 resume 边界**：新进程 resume 诊断 `acc122b-resume3-diag-20261219-001301` PASS，三 rank 完整 parity dump 与 Run B 逐字节一致；`adapter_before`/`optimizer_state_before` 与 Run A step2 结束态一致，说明 resume 路径本身确定可复现，但 Run B/诊断 step3 与 Run A 未中断 step3 的数值差异仍未定位到具体隐藏状态。
- **`CALCULATE_LOG_PROBS=true` 非零梯度训练**：`acc122b-logprob-true-20261219-004059` PASS，`render.exit-code=0`/`exit-code=0`、0 worker death/Traceback/ERROR；`actor/old_logprobs_mismatch_count=0`、`actor/grad_norm=3.895411968231201`、adapter/optimizer delta 非零、`MEGATRON_BASE_AUDIT_OK=12`/FAIL=0/content=15、`copied_base_bytes=0`；峰值 node1/2/3 `109.322/100.277/106.689 GiB`，8 秒对齐 `315.438 GiB`。
- **fixed greedy（重试）PASS**：第一次 `acc122b-greedy-20261219-002116` 因收尾 `Worker proc VllmWorker-1 died unexpectedly` 严格判 FAIL（3 条输出仍逐字一致、sha256 `d8ca5699...`）；新 run `acc122b-greedy-retry-20261219-010258` 三输出逐字一致、`exit-code=0`、0 worker death/Traceback/ERROR，峰值 `106.715/100.217/102.563 GiB`，8 秒对齐 `309.202 GiB`。失败目录保留在 `failed-greedy-attempts/`。
- **外部 `ADAPTER` + `PIECEWISE` CUDA Graph 单步 PASS**：`acc122b-adapter-piecewise-20261219-011131` 三 rank 外部 adapter 哈希与 Run A step2 `adapter_after` 逐位一致；`adapter_delta.l2=0.017923/0.018230/0.018356`、`optimizer_state_before.numel=0`→`9,330,688`；`grad_norm=4.399457931518555`、`entropy=0.4489353`；三 rank `cudagraph_mode=PIECEWISE`、8/8 图捕获完成（8 s，capture 增量 `0.06/0.27/0.16 GiB`）；峰值 `106.936/99.849/102.719 GiB`，8 秒对齐 `309.018 GiB`。仅 1 个冷启动步，不据此声称稳态加速倍数。
- **共享基座 IPC 关闭顺序修复**：`direct_base_ipc.py` 增加 ZMQ `LINGER=300000` 并用 `close()` 替代 `close(0)`，三节点与 archive 同 sha256 `0524ec0b...`。此前两次 fresh4 启动均因 vLLM `request_base_ipc` 300 s 超时失败（现场保留）；修复后 fresh4c `acc122b-fresh4-diag-ipcfix-20261219-012040` 不再超时、完成 4 步，三 rank × 4 步 parity dump 与 Run A **逐字段完全相等**（step3 `entropy=0.4106636`/`grad_norm=3.6649287`，与 Run B/诊断的 `0.4224475`/`3.9689102` 不同），将差异确定缩小到 resume 路径隐藏状态。但 fresh4c 在 step4 完成后的 vLLM teardown 出现 1 条 `Worker proc VllmWorker-2 died unexpectedly`（ERROR=1，Ray job 仍 SUCC），按严格判据记为 **FAIL_STRICT_TEARDOWN_WORKER_DEATH**，保留在 `failed-attempt-metadata/fresh4c-teardown-worker-death-*/`，不计为干净 PASS；峰值 `108.841/101.647/107.244 GiB`，8 秒对齐 `304.935 GiB`。
- **CPU/同步/补丁**：IPC 与护栏修改后三节点与 archive 同步 `trainer_base.py`（debug 日志字段，`a18eefc2...`）、launcher（`fe0f29eb...`）、acceptance runner（`5b8a1b20...`）；最终 12 文件 CPU 定向测试 **150 passed, 63 warnings in 17.20s**（`cpu_tests_full_final.log`）。`patches/05-qwen35-122b-moe-ipc.diff` / `.stat` 从 `065f5d3` 重新生成（16 文件），`SHA256SUMS` 全量重算。边界仍包括 1410-prompt 长训练未启动、node 余量约 12.85–14.75 GiB、PIECEWISE 仅单步验证、resume 隐藏状态未定位、fresh4c 严格判据失败。

### 2026-12-19 收尾 worker death 修复与三道阶段关

- **定性**：fresh4c 收尾时的 `Worker proc ... died unexpectedly (exit code: None)` 是 job 结束后 Ray 回收 rollout actor 时的顺序竞争，不是训练或 IPC 问题；`exit code: None` 只是日志时刻尚未回收退出码。谁先终止了 worker 没有拿到直接证据。详见 `ACCEPTANCE_SUMMARY.md` 第 10 节。
- **修复**：`trainer_base.py` 在训练正常结束后调用 `LLMServerManager.shutdown_servers()`（先标记所有节点，再从头节点停引擎），由 `VERL_ROLLOUT_GRACEFUL_SHUTDOWN=1` 开启；仅 122B launcher 默认开启，3B/27B 行为不变，训练失败时不执行。新增单测 5 条（该文件 28 passed）；更大范围的 CPU 测试有 15 条失败，改动前基线同样是这 15 条（`cpu_tests_teardown_fix.log`）。
- **验证**：`acc122b-teardownfix-fresh4-{a,b,c}-20261219-020140` 与 `acc122b-teardownfix-piecewise4-20261219-020140` 共 4 次，严格判据全部 PASS，三节点均记录优雅关闭；各步 entropy/grad_norm 与 Run A 相同。这 4 次未开启 parity dump。证据在 `teardownfix-metadata/`。
- **耗时基线**（固定响应，3 序列 × 64 token）：不含保存的步约 `19 s`，含保存的步约 `22–26 s`；波动主要来自 `old_log_prob`；PIECEWISE 与 eager 在该负载上无可分辨差别。
- **三道阶段关**：第 1 关的报错已清除，耗时目标值待定；第 2 关（1k–4k 变长 + 真实 EOS）与第 3 关（真实数据 20–30 步 + 独立推理端加载 adapter）未开始。定义与现状见 `06-122B优化方案评估与实验计划.md` 第 3 节；两项“去写死”重构的评估与各模型支持现状见同文档第 5 节。

### 2026-12-19 优化方案评估

新增 [06-122B优化方案评估与实验计划.md](06-122B优化方案评估与实验计划.md)，汇总原始优化建议、审查修正、技术口径、实验顺序和验收门槛。当前决定：**3B 改 DP3 暂不执行**；122B 先做 4 步稳态基线与 node1 非权重内存归因，再评估并发/微批、PIECEWISE、分块 LM-head CE、FP8 POC；PP3 切层暂缓，`real_nvfp4` 对 122B PP3 直接排除。
- 2026-12-20 第三轮：真实 EOS 与长序列结果、第三关数据问题、性能定位，见 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md` 第 11 节与 `PERF_DIAGNOSIS_122B.md`；run 证据在 `round3-metadata/`。
