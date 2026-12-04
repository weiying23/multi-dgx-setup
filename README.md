# 三机 DGX Spark → 多机复现手册

> 从零组建 DGX Spark 集群 → 三机 vLLM 并行推理 → 三机 ms-swift 训练的完整复现文档。
> 所有数字为 2026-12 本集群实测 (中位+范围口径), 原始数据见各文档引用路径。

## 文档地图

| 文档 | 内容 | 验收标准 |
|---|---|---|
| [01-集群组建与网络.md](01-集群组建与网络.md) | 硬件/拓扑/SSH/Docker/NCCL/Ray/监控 | NCCL ≥20GB/s, Ray 3/3 |
| [02-vllm三机推理.md](02-vllm三机推理.md) | 容器/权重/三档位/关停纪律/性能表/坑 | 服务健康 + 性能复现 ±5% |
| [03-ms-swift三机训练.md](03-ms-swift三机训练.md) | 训练镜像/容器编排/多机 ZeRO-3/冒烟判据 | P0: RSS 50-80GB/节点 + loss 打印 |
| [04-qwen38-lora全流程.md](04-qwen38-lora全流程.md) | Qwen3.8-27B-FP8: 三机 LoRA 训练→vLLM 运行时挂载全闭环 + 8 坑表 | 双模型 API 出话 + loss 收敛 (✅ 已通) |

**阅读顺序**: 01 是底座 (推理训练都依赖), 02/03 可按需求独立看。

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
2. **只动配置层, 不碰源码**: 三个容器 (vllm/msswift) 零源码修改, 一切通过 flags/env/脚本实现——升级镜像不丢工作。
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
