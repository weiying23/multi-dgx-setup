# veRL 训推单副本：优化代码、文档与数据归档

日期：2026-12-16；2026-12-17 更新 3B/27B 同权重 BF16 A/B、通用 BF16 IPC 与三机接入手册。实验模型为 Qwen2.5-3B-Instruct BF16 与 Qwen3.8-27B BF16-DEQUANT，硬件为 3×DGX Spark，Megatron PP3/TP1/DP1，冻结未合并 LoRA 基座。本目录归档源码、脚本、分析文档和机器可读汇总数据，不包含模型权重、运行响应或大型日志。

> 三机/新模型接入踩坑与可复用接入手册见 [04-verl三机适配与新模型接入踩坑.md](04-verl三机适配与新模型接入踩坑.md)（含 3B/27B 实测、GDN 特殊路径、resume/rebind 边界与 12 条硬规则）。

## 2026-12-17 最新结论：3B / 27B 同权重 BF16 A/B

两臂使用同一份 BF16 权重、同一任务/并行/seed/KV/NCCL 配置，仅切换 `SHARE_MEGATRON_BASE`；共享臂三 rank 均 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` 通过。正式 perfmem 为 4 步固定负载，与 precision-only 精度运行隔离。

| 模型 | 臂 | 同刻三节点峰值 | 基线增量 | vLLM 加载 | 峰值变化 |
|---|---|---:|---:|---:|---:|
| 3B | native | 69.89 GiB | 48.08 GiB | 6.41 GiB | — |
| 3B | shared | 64.24 GiB | 42.14 GiB | 0.06 GiB | **-5.64 GiB (-8.1%)**；增量 -5.94 GiB (-12.4%) |
| 27B | native | 177.84 GiB | 155.60 GiB | 57.97 GiB | — |
| 27B | shared | 118.64 GiB | 95.94 GiB | 0.51 GiB | **-59.21 GiB (-33.3%)**；增量 -59.66 GiB (-38.3%) |

精度结论必须保留边界：

- **3B**：`full_determinism=true`（`VLLM_BATCH_INVARIANT=1`）严格组两臂 3/3 条 768-token 输出逐字一致、output SHA 相同、所有精度指标逐位相同；默认非确定性组在近等概率 token 处分叉但两臂 reward 均为 1.0，且同臂复跑对照证明分叉非共享基座引入。可作为 3B 精度零退化强证据。
- **27B**：同 BF16 目录、temp=1/top_k=1/raw_logprobs 对齐运行中两臂 3/3 输出逐字一致、actor 重算指标逐位相同；vLLM 侧 `rollout_log_ppl` 差约 `1.1e-3`，同臂复跑本身会出现近等概率 token 分叉；`FULL_DETERMINISM=true` 因 vLLM 不支持 `GDN_ATTN` batch-invariant 启动失败。结论限定为“未观察到精度退化”，不能宣称逐 token 位级一致。
- **27B 正式 perfmem 口径**：`TEMPERATURE=0` 导致 actor `compute_log_prob` 使用 `1e-8`、step 2–4 `training_ppl=1.0`/`training_log_ppl=0.0`、reward 全 0、`grad_norm=0`；该组只代表固定零梯度负载，不用于 actor-vs-rollout 精度门槛。精度补充来自独立 precision-only 运行。
- **3B 降幅小的原因**：本轮是单个 vLLM PP3 副本，独立加载合计仅 6.41 GiB，最多可省约 6.35 GiB，实测降幅已达上限约 89–94%；历史 3×PP1 的 17.46 GiB 上限不适用于本轮。

### 最新文档与数据索引

| 内容 | 文件 |
|---|---|
| 正式性能/整机内存 A/B 报告（含算法限制、算力/精度、273 GB/s 带宽分析） | [results/PERF_MEMORY_3B_27B.md](results/PERF_MEMORY_3B_27B.md) |
| 3B/27B 精度 A/B 完整记录与边界 | [results/PRECISION_PARITY_3B_27B.md](results/PRECISION_PARITY_3B_27B.md) |
| 3B/27B 实验流程 13 条踩坑与复现自检 | [results/PITFALLS_3B_27B.md](results/PITFALLS_3B_27B.md) |
| 三机适配与新模型接入踩坑手册 | [04-verl三机适配与新模型接入踩坑.md](04-verl三机适配与新模型接入踩坑.md) |
| 27B 单基座 IPC 端到端验收（训练/adapter/checkpoint/resume8/greedy） | [results/q38-27b-bf16-ipc-single-base-validation.md](results/q38-27b-bf16-ipc-single-base-validation.md) |
| 3B 共享基座 IPC 验证与历史张量审计 | [results/META_IPC_VALIDATION.md](results/META_IPC_VALIDATION.md) |
| NCCL 单通道、KV 预算与历史进程清理 | [results/MEMORY_REDUCTION_NCCL_KV.md](results/MEMORY_REDUCTION_NCCL_KV.md) |
| 通用 BF16 IPC 定向测试（142 passed） | [results/generic-bf16-ipc-tests.md](results/generic-bf16-ipc-tests.md) |
| 逐 run 失败/排除/口径受限索引（25 条） | [results/attempts.json](results/attempts.json) |
| 机器可读汇总 JSON（perfmem/precision/phase/PSS/失败退出码等） | `results/*.summary.json`、`results/*.json`、`results/*.exit-code` |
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

- 3B/27B 共享路径均已通过：三 rank `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`、adapter-only 热更新、正式 perfmem 4 步、精度 A/B；27B 另通过非零 LoRA 训练、checkpoint 保存、新进程 `resume8`/IPC rebind 和固定 greedy。
- 3B 严格精度对照为逐位一致；27B 对齐样本 actor 指标逐位一致、vLLM rollout logprob 约 `1.1e-3` 数值级差，未观察到精度退化但未证明逐 token 位级一致（GDN batch-invariant 不支持）。
- 共享路径仍拒绝 FULL CUDA Graph（3B 实测错误 token/NaN logprob），只允许 eager 或 PIECEWISE；3B launcher 仍 fail-closed 禁止 shared resume；27B shared resume 已由 `resume8` 验证，但按模型单独验证前保持默认禁用。
- 3B 历史回归 169 项通过；通用 BF16 IPC 定向测试 142 项通过（见 `results/generic-bf16-ipc-tests.md`）。
- 当前结论不覆盖 35B FP8/MoE 或 200B 左右模型；235B 容量评估属于后续独立工作，不混入本轮验收数字。
- 保留 C1 500→700 步结论；PP3 单副本不是性能优化（固定负载可能慢于三副本），本轮 3B/27B A/B 的核心收益是整机内存下降；不声称更大模型或更高并发下的性能/内存结论。
