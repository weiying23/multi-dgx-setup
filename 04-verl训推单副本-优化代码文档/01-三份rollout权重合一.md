# Qwen2.5-3B 单副本 PP3 + 关闭 offload 验证报告

日期：2026-12-15；cuMem/eager 复验：2026-12-16
实验根目录：`/home/shanhaizhibian/yw/learning/pp3-single-opt`

## 结论

- **功能链路已完成**：三节点组成一个 vLLM PP3/TP1 引擎，与 Megatron actor PP3/TP1 对齐；两步训练、逐步 adapter 热更新、关闭 param/optimizer offload、checkpoint 保存及从 step 2 恢复并训练到 step 4 均通过。PP3-only cuMem=1 下也独立完成了上述生成、连续热更新、保存和恢复验证。
- **rollout 权重副本显著减少**：三副本为 `3 × 5.82 = 17.46 GiB`；单 PP3 的 PP0/PP1/PP2 分别为 `2.33/1.75/2.33 GiB`，合计 `6.41 GiB`，下降 **63.3%**。PP0 和 PP2 均包含词表相关权重，不能简单按完整模型的三分之一估算。
- **性能没有提升**：原四步固定负载下，单 PP3 稳态 step 2–4 为 **41.71 s**，三副本 offload-off 为 **34.25 s**，慢 **21.8%**；固定回复生成吞吐下降 **19.7%**。因此它是副本/权重拓扑优化，不是速度优化。
- **等 KV 的实际系统内存仍未达标**：默认 cuMem=0 时，等 1 GiB KV 的 PP3 为 `140.653 GiB`，比三副本 `124.979 GiB` 高 **15.674 GiB**。PP3-only cuMem=1 后降至 `133.709 GiB`，但仍高 **8.730 GiB**；再开 eager 为 `133.488 GiB`，仍高 **8.509 GiB**。两次复验均为 **failed**，不能把权重分片节省直接写成系统内存节省。
- **未采纳 cuMem=1/eager 默认值**：当前只证明 cuMem=1 在本机 naive CUDA-IPC+ZMQ 后端和已跑路径上的功能可用，不构成其他 backend/version 的生产安全保证。veRL 全局及实验默认仍为 `NCCL_CUMEM_ENABLE=0`，`enforce_eager=false`；Megatron 环境未改。
- 实验 launcher 默认使用独立、有界的 **1 GiB KV/PP rank**，实测全局容量 **87,376 tokens**，远高于 `max_num_seqs=3 × max_model_len=1024` 的 3072-token 需求；KV1 与 KV8 的第二步耗时分别为 41.859 s 和 41.893 s，基本不变。KV 收益与单副本收益分开报告。

## 代码改动

增量 diff：`results/pp3-single-code-cumem1.diff`（214 行）。

1. `RolloutConfig`：仅允许已验证的 async vLLM、PP>1、DP1 路径；SGLang、TRT-LLM 和未验证 PP+DP 继续拒绝。
2. `vLLMHttpServer`：传递 `pipeline_parallel_size`；禁止 `engine_kwargs` 覆盖 verl 管理的 PP 参数；多节点启动前按 Ray node IP 设置 Gloo/NCCL 接口，无法选择且未显式配置时直接失败。
3. LoRA 热更新：空 adapter tensor 或 vLLM `add_lora` 返回失败时立即抛错，不再静默生成。
4. 实验脚本与源码均在隔离目录；默认 `param_offload=false`、`optimizer_offload=false`，KV 独立管理。
5. 新增实验开关 `VERL_VLLM_PP_NCCL_CUMEM_ENABLE`：仅对 vLLM `PP>1` 的 server actor 生效，只接受 `0/1`，非法值 fail closed；PP1 和 Megatron 不受影响，默认仍为 `0`。launcher 另提供 `ENFORCE_EAGER`，默认 `false`。

## 正确性与恢复验证

- 扩大后的 CPU 回归：**169 passed**，日志为 `logs/test-pp3-regression-cumem-final.log`；其中新增 3 项覆盖 cuMem 默认/PP3 覆盖、PP1 不受影响及非法值拒绝。
- 初次两步：`q25-3b-pp3-single-offload-off-smoke-v3`，Ray job `raysubmit_ZDJwfi9UKnQFJGVU`，退出码 0。
- 加固后两步：`q25-3b-pp3-single-offload-off-final-v8`，Ray job `raysubmit_6KUG4U3gkSNr7F9k`，退出码 0。
- 独立 1 GiB KV 两步：`q25-3b-pp3-single-offload-off-kv1-v12`，退出码 0。
- 原默认路径关闭 Ray 日志去重后，每次更新在三个 PP rank 均记录 `loaded_params: 504`；v8/v12 各得到 9 条记录（初始同步及两轮更新）。
- 原默认路径初始 adapter→step 2：**504/504** 张量发生变化，最大绝对变化 `3.0517578125e-05`；恢复 step 2→step 4：**504/504** 张量继续变化，最大绝对变化 `6.103515625e-05`。
- cuMem=1 两步：`q25-3b-pp3-cumem1-smoke-v1`，Ray job `raysubmit_SaSYtFx746kdx61B` 成功，得到 9 条每 rank `loaded_params: 504` 记录并保存 step 2；无同步 hang、Traceback 或 DistNetworkError。
- cuMem=1 恢复：`q25-3b-pp3-cumem1-resume-v1`，Ray job `raysubmit_wLykzSbVVesbSru8` 成功；从独立 step 2 快照训练 step 3/4，得到另外 9 条同步记录，**504/504** 张量继续变化，最大绝对变化 `7.62939453125e-06`，并保存新 step 4 checkpoint。
- 非共享文件系统上的 DCP 恢复需要独立快照：每个节点都要有 `.metadata` 和全部三个 rank 的 model/optimizer/extra 分片，task-runner 节点还需 `data.pt`。两次恢复均未向原始 checkpoint 补写文件。
- 未使用 GSM8K/MATH-500 调参或选点，也未改动历史 C1/700 步结论。

## 四步固定负载 A/B

固定条件：相同数据顺序；`ignore_eos=true`；每步 3 条回复、每条 768 tokens；关闭动态补样；每节点 KV 8 GiB；不保存 checkpoint。三组逐步总 tokens 均为 `[2556, 2574, 2619, 2556]`（含不同 prompt 长度），跨组完全一致。

| 配置 | 平均 step (s) | 稳态 step 2–4 (s) | 平均 gen (s) | old-log-prob (s) | update actor (s) | 权重同步 (s) | 固定回复 gen tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 三副本 TP1，offload 开 | 37.382 | 34.650 | 32.741 | 1.602 | 2.412 | 0.606 | 70.37 |
| 三副本 TP1，offload 关 | 36.963 | 34.250 | 32.769 | 1.396 | 2.150 | 0.624 | 70.31 |
| 单副本 PP3，offload 关 | 45.109 | 41.711 | 40.817 | 1.368 | 2.145 | 0.758 | 56.45 |

解释：

- 仅关闭 offload，平均 step 快 **1.12%**，生成时间不变；old-log-prob 和 update actor 分别约快 13% 和 11%。
- 关闭 offload 后，运行内系统峰值相对起始低点在 node1/2/3 分别减少约 **3.65/3.53/2.46 GiB**。
- PP3 的 actor 更新时间与三副本 offload-off 基本一致，主要回归来自跨节点 pipeline generation 和权重同步。
- 这是四步单次实测，不作为统计显著性或模型精度结论。

## 实际内存与 1 GiB KV 对照

以下使用 `/proc/meminfo` 的 `MemTotal-MemAvailable`，窗口为首次权重同步完成到最后一次权重同步，排除模型加载与进程销毁。每行是各节点窗口中位数；合计是三个中位数之和，并非同一时刻的全局快照。每个配置只有一轮运行，跨 run 数值仍含主机波动。

| 配置 | KV/节点 | node1 (GiB) | node2 (GiB) | node3 (GiB) | 三节点中位数合计 (GiB) |
|---|---:|---:|---:|---:|---:|
| 三副本 TP1，offload 关 | 8 GiB | 59.106 | 43.690 | 49.846 | 152.642 |
| 单 PP3，offload 关 | 8 GiB | 64.579 | 46.913 | 50.429 | 161.921 |
| 单 PP3，offload 关，cuMem=0 | 1 GiB | 54.511 | 42.839 | 43.302 | 140.653 |
| 三副本 TP1，offload 关 | 1 GiB | 50.241 | 36.076 | 38.662 | 124.979 |
| 单 PP3，offload 关，cuMem=1 | 1 GiB | 54.434 | 35.833 | 43.442 | 133.709 |
| 单 PP3，offload 关，cuMem=1 + eager | 1 GiB | 53.623 | 37.968 | 41.897 | 133.488 |

进程 PSS 对照（`results/pss-comparison-final.json`）：

- 普通 TP1 vLLM worker：约 `2.55/2.69/2.55 GiB`。
- PP worker，8 GiB KV：`10.90/12.59/11.07 GiB`。
- PP worker，1 GiB KV：`10.91/12.54/11.07 GiB`。
- KV 缩减不改变 worker PSS；额外 PP 驻留主要是 `Private_Dirty` 中的 `/dev/zero (deleted)` 设备映射，不是 KV，也不能仅凭 PSS 断言它是完整 CPU 权重副本。训练态每个 rank 的 `Pss_Anon` 实际仅约 2.0–2.2 GiB。

**等 1 GiB KV 的最终判定**：cuMem=1 固定负载相对 cuMem=0 减少 **6.944 GiB**，主要发生在 node2（7.007 GiB）；node1 仅减少 0.077 GiB，node3 反而增加 0.140 GiB。它不是三 rank PSS 差值约 12.24 GiB 的等量系统内存回收。cuMem=1 仍比三副本高 **8.730 GiB**；eager 只再减少 **0.221 GiB**，仍高 **8.509 GiB**。因此“单副本降低实际系统内存”保持 **未通过**，不以节省系统内存为目的替换原三副本路径。未继续调整 NCCL channel/buffer，共享冻结基座仍暂缓。

## PP worker 内存根因与修复复验（2026-12-16）

使用独立原生 vLLM PP3 探针及一次最小训练态探针，在 worker 初始化、NCCL 建环、模型加载、profiling、KV、warmup/CUDA Graph 和 adapter IPC 同步前后读取 `smaps_rollup/smaps`。未使用评测集；训练态根因探针仅跑 1 步。

| rank | 原生 PP3，NCCL_CUMEM 未设置 PSS | 原生 PP3，NCCL_CUMEM_ENABLE=0 PSS | 差值 | 训练态 warmup PSS |
|---|---:|---:|---:|---:|
| PP0 | 7.676 GiB | 10.995 GiB | +3.319 GiB | 11.078 GiB |
| PP1 | 7.069 GiB | 12.693 GiB | +5.624 GiB | 12.703 GiB |
| PP2 | 7.948 GiB | 11.244 GiB | +3.296 GiB | 11.298 GiB |

结论：

1. verl rollout 默认设置的 `NCCL_CUMEM_ENABLE=0` 可以单独复现训练态高 PSS；增量主要出现在 NCCL 建环及 warmup 中新建 P2P 通信器时。对应 `/dev/zero (deleted)` 私有脏页分别增加 3.448/5.747/3.448 GiB。
2. 这不是模型加载残留：模型加载后 `Pss_Anon` 仅约 1.3–1.45 GiB；原有加载后 `gc.collect()+malloc_trim(0)` 只释放 0–0.01 GiB。
3. 这也不是 KV、LoRA 本体或 adapter IPC 同步泄漏：1 GiB KV 分配前后 PSS 不变；磁盘加载 adapter 并生成 3×768 tokens 基本不增 PSS；训练态两次同步最多只增加约 0.02–0.03 GiB，同步后的释放三连首轮仅释放约 0.04–0.05 GiB，第二轮接近 0。
4. 后续仅在实验 vLLM PP3 server 上设置 cuMem=1 后，两步生成/训练、连续 adapter 热更新、四步固定负载、checkpoint 保存及恢复均成功；Megatron 未改，也不要求两端 NCCL_CUMEM 一致。该结论限定于当前 naive CUDA-IPC+ZMQ backend 和已验证路径，不外推为所有环境安全。
5. cuMem=1 的固定负载 tokens 与原 A/B 完全一致，step 2–4 平均 **42.391 s**，得到 15 条每 rank 504 张量记录；实际内存仍未达标，因此没有设为默认。
6. eager 复验也保持 tokens 和 15 条同步记录一致，但 step 2 generation 出现 **88.407 s** 离群值，step 3/4 分别约 43.64/43.54 s；内存仅比 cuMem=1 + Graph 少 0.221 GiB，不采纳。首次 eager 尝试 `raysubmit_GBFuGe6DHTdWUJif` 在模型初始化前因随机 master port `39529` 的 `EADDRINUSE` 失败，换新运行名和端口后的 v2 成功；该失败未记为 eager 功能错误。

原始探针：`logs/pp3-native-baseline-rank*.jsonl`、`logs/pp3-native-cumem0-rank*.jsonl`、`logs/pp3-sync-trim-rank*.jsonl`；根因汇总：`results/memory-probe-summary.json`；修复复验汇总：`results/cumem1-validation.json`。

## 产物与复现

- 默认优化 launcher：`scripts/run_q25_3b_pp3_single.sh`；cuMem/eager 均为显式可选环境变量，默认分别是 `0/false`。
- 四步 A/B：`scripts/run_fixed_ab.sh`；独立校验器：`scripts/validate_fixed_ab.py`。
- 原固定负载汇总：`results/fixed-ab-summary.json`、`results/fixed-ab-derived.json`、`results/fixed-ab-steady-system.json`。
- 本轮固定负载：`results/q25-3b-fixed-single-pp3-cumem1-kv1-v1-derived.json`、`results/q25-3b-fixed-single-pp3-cumem1-eager-kv1-v2-derived.json`。
- 恢复校验：`results/adapter-and-resume-validation.json`、`results/cumem1-resume-adapter-validation.json`。
- 失败及修复记录：`results/attempts.json`；所有失败日志均保留，未复用输出目录。
- 当前文件哈希：`state/cumem1-final-sha256.json`；三节点源码一致性：`logs/cumem1-source-hashes-by-node.log`。
- 原始 verl 基线文件 SHA256 均未改变：`state/original-source-integrity-cumem1.json`。历史 checkpoint 和评测产物未修改。
- 实验源码与脚本保持本地未提交、未推送。此前报告版本已提交并推送为 `031483150871ca0a8d50b3d96f0990b989e22aef`；本轮根因及修复复验仅更新本地报告，尚未提交或推送。原始回答、模型权重和大日志未放入 Git。
