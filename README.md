# 三机 DGX Spark → 多机复现手册

> 从零组建 DGX Spark 集群 → 三机 vLLM 并行推理 → 三机 ms-swift/veRL 训练与单基座共享的完整复现文档。
> 所有数字为 2026-12 本集群实测 (中位+范围口径), 原始数据见各文档引用路径。

## 文档地图

| 文档 | 内容 | 验收标准 |
|---|---|---|
| [01-集群组建与网络.md](01-集群组建与网络.md) | 硬件/拓扑/SSH/Docker/NCCL/Ray/监控 | NCCL ≥20GB/s, Ray 3/3 |
| [02-vllm三机推理.md](02-vllm三机推理.md) | 容器/权重/三档位/关停纪律/性能表/坑 | 服务健康 + 性能复现 ±5% |
| [03-ms-swift三机训练.md](03-ms-swift三机训练.md) | swift vs Megatron 选型决策(8维度) + 训练底座 + Qwen3.8-27B-FP8 LoRA 全流程(✅已通) + V4-Flash 封存档案 + 15 坑总表 | 双模型 API 出话 + loss 收敛 |
| [04-verl训推单副本-优化代码文档](04-verl训推单副本-优化代码文档/README.md) | 三份 rollout 权重合一 + RL/rollout 共享基座 + NCCL/KV/内存清理；2026-12-17 增补 3B/27B 同权重 BF16 性能/整机内存/精度 A/B、通用 BF16 IPC 源码与三机接入踩坑手册 | 3B 严格精度逐位一致、27B 对齐样本 actor 逐位一致且未观察到退化；共享臂三 rank 零拷贝、`copied_base_bytes=0`；27B 峰值 -59.21 GiB、3B 峰值 -5.64 GiB；27B resume8/rebind 与 142 项 CPU 测试通过 |

**阅读顺序**: 01 是底座 (推理训练都依赖), 02/03 可按需求独立看；04 是隔离 veRL 副本上的 PP3 RL 实验，不改写 01–03 的历史结论。做新模型或新节点接入时，先读 [04-verl三机适配与新模型接入踩坑.md](04-verl训推单副本-优化代码文档/04-verl三机适配与新模型接入踩坑.md)，再看 04/results 下的性能、精度与踩坑记录。

## 文档与代码结构

```text
multi-dgx-setup/
├── README.md                         # 总入口、文档地图、集群事实与关键路径
├── 01-集群组建与网络.md               # 硬件、网络、SSH、Docker、NCCL、Ray 与监控
├── 02-vllm三机推理.md                 # vLLM 三机部署、并行档位、性能与排障
├── 03-ms-swift三机训练.md             # ms-swift/Megatron 选型、训练复现与实验记录
└── 04-verl训推单副本-优化代码文档/
    ├── README.md                     # 04 归档总入口、结论边界与验证范围
    ├── 01-三份rollout权重合一.md      # 单个 PP3 rollout 引擎的过程、结果与分析
    ├── 02-RL与rollout权重合一.md      # Megatron/vLLM CUDA IPC 零拷贝共享
    ├── 03-内存从125GiB压缩到61GiB.md   # NCCL、KV 与历史进程清理的内存审计
    ├── 04-verl三机适配与新模型接入踩坑.md # 三机/新模型接入手册（12 条硬规则、GDN、resume/rebind、checklist）
    ├── results/                      # 3B/27B 性能/内存/精度报告、踩坑记录、summary JSON 与退出码
    ├── code/verl/                    # 单份源码：原始→3B 共享→3B/27B 通用 BF16 IPC
    ├── patches/                      # 原始→改进组合 patch、历史 diff 与 3B/27B 通用 IPC 增量 patch
    ├── diagnostics/                  # FP8→BF16 反量化、perfmem/precision/phase 汇总与内存探针
    ├── scripts/
    │   ├── original/                 # 共享前 launcher 快照
    │   └── improved/                 # 3B/27B launcher、A/B、监控、汇总与 NCCL 探针
    ├── provenance/                   # 基线 HEAD、remote、dirty 状态和历史对照
    └── SHA256SUMS                    # 归档内普通文件的完整性校验清单
```

01–03 是复现文档，实际集群操作脚本的位置见下方[关键路径索引](#关键路径索引)；04 才包含独立归档的 veRL 源码、实验脚本、3B/27B 汇总数据和接入手册。模型权重、响应、大型日志、虚拟环境和缓存不进入本仓库。

## 全流程一览

```
[冷启动]   上电 → 容器自启 → ~/cluster-start.sh (Ray + PP3 默认档, ~6-8分钟)
[切档]     ~/serve-1m-pp3.sh | ~/serve-single-tp2.sh | ~/serve-multi-dpep.sh
[停服务]   ~/serve-stop.sh (三步关停纪律, 查端口!)
[进训练]   train-nodes.sh up → run-smoke.sh → 正式训练
[回推理]   train-nodes.sh down → ~/serve-1m-pp3.sh
```

## 三条贯穿全程的铁律

1. **永远不虚报数字**: 性能/资源数字一律"中位 + 范围 + 测法", 原始数据落盘。本手册所有数字可复现 (12-03 复测与历史 ±5% 内吻合)。
2. **基础链路只动配置层，源码实验必须隔离**: 01–03 的三个容器 (vllm/msswift) 零源码修改，通过 flags/env/脚本实现；04 的 veRL 改动只保存在独立实验副本和归档中，不回写原始工作树。
3. **改任何参数前先问用户**: 集群是生产状态, 盲改参数 = 毁掉可复现性。

## 集群事实卡 (排障时先核对这些)

| 项 | 值 |
|---|---|
| 节点 | node1=192.168.0.1 (head), node2=192.168.0.2 (user: user), node3=192.168.2.2 (user: j00937444) |
| 拓扑 | 3 根 DAC 两两直连 = 全网状, 每对 2×200G, 子网 0.x-5.x |
| 模型 | DeepSeek-V4-Flash: 290B/13B激活, MXFP4+FP8, 148.6GB, @ /opt/models/ (三机各一份) |
| 显存 | 每机统一内存 128GB, GPU 可用 ~121.69GB, nvidia-smi 显存项 = N/A (用进程 RSS) |
| NCCL | 总线带宽 ~22GB/s, env 五件套见 01 §5 |
| ssh | node1 不可 ssh 自己 (脚本走 LOCAL); 三机用户名不同, 远端路径必须写死 |

## 关键路径索引

| 内容 | 路径 |
|---|---|
| 推理脚本族 | `~/serve-1m-pp3.sh`, `~/serve-single-tp2.sh`, `~/serve-multi-dpep.sh`, `~/serve-stop.sh`, `~/serve-status.sh`, `~/cluster-start.sh` |
| 聊天/压测工具 | `~/bin/ds-chat.sh`, `~/bin/chat.py`, `~/bin/bench-sweep.py` |
| 性能原始数据 | `~/yw/ds-cluster-bench/` (README.md 主文档 + tp2-repro-2026-12-03.md 复现研究) |
| 监控 | `~/bin/cluster-smi`, `~/bin/node-stats`, `tmux attach -t smi` |
| 训练全家桶 | `~/yw/learning/` (PLAN.md, Dockerfile.ms-swift, train-nodes.sh, run-smoke.sh, check_env.py, gen-smoke-data.py, smoke-data.jsonl) |
| NCCL 测试 | `~/spark-nccl-test.sh` |
| 本手册 | `~/yw/multi-dgx-setup/` |

## 在更多台 DGX 上扩展

- **拓扑**: 每台只有 2 个 QSFP 口 → 3 台 = 全网状 (特例); **4 台组环** (node1-n2-n3-n4-n1), 对角 2 跳。
- 新机器接入步骤: 物理连纤 → 01 §2 排子网表 → 01 §3 配 ssh → 01 §4 分发镜像 (环网 save/load) → 01 §6 重跑 NCCL 验收 → 按 02/03 更新各脚本里的节点清单。
- 4 台解锁 TP2×DP2 / TP4 等档位; V4-Pro 级模型 (~1TB) 放不进 4×GB10, 别试。
- 用户名/家目录每台可能都不同——**所有跨机脚本部署后先跑一遍 status/自检再干正事**。
