# PP3 权重合一与内存优化归档

日期：2026-12-16。实验模型为 Qwen2.5-3B-Instruct BF16，硬件为 3×DGX Spark，Megatron PP3/TP1，冻结未合并 LoRA 基座。本目录只归档源码、脚本和分析文档，不包含模型权重、运行响应或大型日志。

## 三项工作及结论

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

## 原始与改进源码

- `code/verl/` 是唯一源码目录，不另存 original/improved 两份副本。
- 第一次提交 `d591f75` 在同一路径加入 PP3 实验前的本地原始 veRL 工作树；第二次提交直接把这份代码更新为最终实验版，因此 Git 历史本身就是原始→改进的 diff。
- 原始工作树包含今天之前的已有本地修改，**不是强制恢复的 GitHub 纯净 HEAD**。其 HEAD、remote 和已有 dirty 状态见 `provenance/original-git-*.txt`。
- 源码树排除了 `.git`、虚拟环境、pytest/ruff 缓存、`__pycache__` 和 pyc 文件；其他源码、测试、配置和文档完整保留。

查看同一路径上的原始→改进差异：

```bash
git diff d591f75..HEAD -- 04-PP3权重合一与内存优化/code/verl
```

已生成的组合差异：

- `patches/00-verl-original-to-improved.patch`：由上述同路径源码变更生成，22 个文件，约 1186 行新增、20 行删除。
- `patches/00-verl-original-to-improved.stat`：逐文件统计。
- `patches/01-三份rollout权重合一-历史阶段.diff`：第一项工作的历史阶段 diff；最终代码以 `code/verl`、第二次提交和组合 patch 为准。
- `patches/03-launcher-original-to-improved.diff`：实验 launcher 从共享前到最终内存优化版的变化。

## 脚本

- `scripts/original/run_q25_3b_pp3_single.sh`：三份 rollout 合一之后、RL/rollout 基座共享之前的 launcher 快照。
- `scripts/improved/run_q25_3b_pp3_single.sh`：最终共享基座、单通道 NCCL、64 MiB/rank KV、PIECEWISE 配置。
- `scripts/improved/run_fixed_ab.sh` 和 `validate_fixed_ab.py`：固定负载 A/B。
- `scripts/improved/monitor_memory_detail.sh`：分节点 RSS/PSS、GPU 进程、meminfo 和 `/dev/shm` 采样。
- `scripts/improved/nccl_memory_probe.py`：独立 NCCL channel 内存探针。

脚本中的 `/workspace/learning` 等路径对应当前三机实验容器，复用时需按环境调整。原始运行证据仍保留在 `~/yw/learning/pp3-single-opt/logs/`、`results/` 和 `output/`；大型日志与响应按约定不进入 Git。

## 验证范围与未完成项

- 第一项工作的历史回归为 169 项通过；最终共享/布局/配置相关的 11 个 CPU 测试通过。
- 共享路径已通过四步训练、逐步 adapter 同步、PIECEWISE capture、基座零拷贝/身份/布局审计和 greedy 对照。
- FULL CUDA Graph 数值损坏尚未解决；共享基座自动 resume 尚未实现，保持禁用。
- 当前结论不覆盖 35B FP8/MoE 或 200B 左右模型。235B 容量评估属于后续独立工作，不混入本次三项已完成工作的验收数字。
- 保留 C1 500→700 步结论；不声称 PP3 比三副本更快，也不以本归档代替大模型实测。
