# 02 · vLLM 三机并行推理 (DeepSeek-V4-Flash)

> **目的**: 用 NGC vLLM 容器在三机上服务 V4-Flash, 三种档位按场景切换。
> **前置**: 01 文档全通 (网络 + NCCL + Ray)。
> **性能口径**: 下表全部"中位+范围"诚实口径, 原始数据存档于 `~/yw/ds-cluster-bench/`。

---

## 1. 容器与权重

- 镜像: `nvcr.io/nvidia/vllm:26.10-py3` (vLLM 0.31 NGC 构建, GB10/sm_121 官方适配), 三台各跑一个 `vllm` 容器, `--restart unless-stopped`。
- 权重: ModelScope 下载 → **三台各放一份** `/opt/models/DeepSeek-V4-Flash` (PP/DP 模式每台都要读)。
- 冷启动顺序: 机器上电 → 容器自动回来 → `~/cluster-start.sh` (Ray + 默认档)。

### 1.1 模型档案 (DeepSeek-V4-Flash)

| 项 | 值 |
|---|---|
| 总参/激活 | 290B / 13B (MoE) |
| 量化 | MXFP4 权重 + FP8 (e4m3/ue8m0, 128×128 块) |
| 磁盘体积 | 148.6GB |
| 结构 | 43 层, 64 注意力头, MLA (1 个 KV 头), 256 专家每 token 激活 6 |
| 上下文 | 原生 1M |
| 启动 | 必须加 `--trust-remote-code` |

### 1.2 显存现实 (决定了为什么必须切分)

- 每台 GPU 可分配 ~121.69GB **< 权重 148.6GB** → 单机放不下, 必须多机切分。
- 统一内存 (LPDDR ~273GB/s): GPU/CPU 之间无本质带宽差 → **KV offload 无收益**, 不要在这上面花时间。

## 2. 三种服务档位

三档共用: `--distributed-executor-backend ray`、`--served-model-name ds-v4-flash`、`--port 8000 --trust-remote-code`, 以及 01 文档 §5 的 NCCL env (注入容器的 raylet)。

### 2.1 PP=3 日常默认档 —— `~/serve-1m-pp3.sh`

适用: 日常聊天/长文档/代码库, 1-8 路通吃, 集群日常驻留此形态。

```bash
docker exec -d vllm bash -c "$SERVE_ENV; vllm serve /opt/models/DeepSeek-V4-Flash \
  --served-model-name ds-v4-flash \
  --pipeline-parallel-size 3 --tensor-parallel-size 1 \
  --distributed-executor-backend ray \
  --max-model-len 1048576 --max-num-seqs 8 --gpu-memory-utilization 0.73 \
  --max-num-batched-tokens 32768 \
  --port 8000 --trust-remote-code > /tmp/vllm-serve.log 2>&1"
```

参数逐条:
- `--pipeline-parallel-size 3`: 43 层切 3 段, 每台 ~50GB 权重, 给 KV 留出空间 → **1M 上下文唯一解**。
- `--max-num-seqs 8`: 实测上限。**mns=16 在 PP3 下会 attention workspace 炸**; 保 1M 就只能 8。
- `--gpu-memory-utilization 0.73`: PP 模式必须留余量 (流水线第一段最重)。
- `--max-num-batched-tokens 32768`: chunked prefill 尺寸, 长文档预填充的主力参数。

性能 (实测, 中位口径):
| 指标 | 值 |
|---|---|
| 单流解码 | 15.5 tok/s (TPOT 64ms) |
| 8 路聚合 | ~43 tok/s |
| prefill | 20万级 2680 tok/s; 90万级 2018 tok/s |
| 上下文 | 1M ✅ |

### 2.2 TP=2 单流极速档 —— `~/serve-single-tp2.sh`

适用: 1-2 路, 纯交互速度 (双节点, node3 闲置)。

```bash
docker exec -d vllm bash -c "$SERVE_ENV; vllm serve /opt/models/DeepSeek-V4-Flash \
  --served-model-name ds-v4-flash \
  --tensor-parallel-size 2 \
  --distributed-executor-backend ray \
  --max-model-len 262144 --max-num-seqs 4 --gpu-memory-utilization 0.85 \
  --port 8000 --trust-remote-code > /tmp/vllm-serve.log 2>&1"
```

- 代价: MLA 的 KV 复制税 → 上下文上限 26万 (装不下 1M)。
- `--gpu-memory-utilization 0.85`: KV 分布在两台, 可比 PP 档吃更满。

性能 (2026-12-03 复现研究修正后的诚实口径):
| 指标 | 值 |
|---|---|
| 单流中位 | **18.5 tok/s (TPOT 54-55ms)** |
| 峰值窗口 | 20.3 tok/s (49ms) —— 仅充分预热的窗口内出现 |
| 振荡 | 49-67ms |
| 预热期 | 前 10-15 次生成只有 ~15 tok/s |
| 脏集群 | 连测多日后罚 5-7ms (先 ray 全停全起) |

> ⚠️ **"20.3 稳定"是误报事件**: 早期把峰值窗口当稳态报了。复现研究 (`~/yw/ds-cluster-bench/tp2-repro-2026-12-03.md`, 4 组原始数据 + 8 个已排除假设) 修正为中位 18.5。**教训写进流程: 一切数字用"中位+范围+测法"报, 原始数据必须落盘。**

### 2.3 DP+EP 高并发档 —— `~/serve-multi-dpep.sh`

适用: 9-48 路 agent 群/多用户 API (8 路以内用默认档即可)。

```bash
docker exec -d vllm bash -c "$SERVE_ENV; vllm serve /opt/models/DeepSeek-V4-Flash \
  --served-model-name ds-v4-flash \
  --data-parallel-size 3 --tensor-parallel-size 1 \
  --data-parallel-backend ray --data-parallel-address 192.168.0.1 --data-parallel-size-local 1 \
  --enable-expert-parallel --enable-ep-weight-filter \
  --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.80 \
  --port 8000 --trust-remote-code > /tmp/vllm-serve.log 2>&1"
```

- `--enable-expert-parallel`: 专家分布三台, all2all 交换激活。
- `--enable-ep-weight-filter`: EP 下每台只加载自己那份专家权重 → 省显存。
- 单流只有 ~10 tok/s (跨机 all2all 税) —— 并发才是它的战场。

性能: **24 路 113 tok/s | 48 路 182 tok/s (带宽墙, 零失败)** | 上下文 32K。

## 3. 关停纪律 (vLLM 0.31 最大的坑, 单独成节)

**现象**: `vllm serve` 的子进程会改名成 `VLLM::xxx`; SIGTERM 主进程后, 这些**孤儿会存活并占住 8000 端口**, 下次启动报 "address already in use"。反过来, **直接 -9 主进程 = 必留孤儿**。

`~/serve-stop.sh` (全文——唯一正确的关停方式):

```bash
#!/bin/bash
echo ">>> 停止模型服务 (SIGTERM 优雅退出)..."
docker exec vllm pkill -f "vllm serve" 2>/dev/null; sleep 12
# 补刀: 改名的孤儿 + 漏网主进程 (直接 -9 主进程会留孤儿占8000端口)
docker exec vllm pkill -9 -f "VLLM::" 2>/dev/null
docker exec vllm pkill -9 -f "vllm serve" 2>/dev/null; sleep 2

ALIVE=$(docker exec vllm ps aux 2>/dev/null | grep -E "vllm serve|VLLM::" | grep -vc " Z ")
PORT=$(docker exec vllm bash -c "awk '\$2 ~ /:1F40\$/ && \$4 == \"0A\"' /proc/net/tcp" 2>/dev/null | grep -q . && echo "占用" || echo "空闲")
RAY=$(docker exec vllm ray status 2>/dev/null | grep -cE '^ 1 node')

[ "$ALIVE" = "0" ] && [ "$PORT" = "空闲" ] \
  && echo "✅ 已退出: 进程清零, 8000端口空闲 (Ray ${RAY}/3 保留在线, 便于快速重启)" \
  || { echo "❌ 未清干净: 存活进程 $ALIVE, 端口 $PORT"; exit 1; }
```

三步纪律: **① SIGTERM 主进程 → ② -9 补刀 `VLLM::` 孤儿和漏网主进程 → ③ `/proc/net/tcp` 里 `:1F40`(=8000 的十六进制) 状态 `0A` 行数为 0 才算干净**。Ray 保留在线 (重载模型只要 3-5 分钟)。

## 4. 性能数据总表 (诚实口径)

| 档位 | 单流 | 并发 | 上下文 | 定位 |
|---|---|---|---|---|
| PP3 | 15.5 tok/s (TPOT 64ms) | 8路 43 tok/s | 1M | 日常默认, 长文档 |
| TP2 | 中位 18.5 (54-55ms), 峰值 20.3, 振荡 49-67 | 1-2 路 | 26万 | 单流极速 |
| DP+EP | ~10 | 24路 113 / 48路 182 | 32K | 高并发 |

并发梯度复测 (12-03): conc8 **43.8-46.9**, conc16 **68.8-71.1**, 与历史数据 ±5% 内吻合 → 说明集群性能可复现。完整原始数据: `~/yw/ds-cluster-bench/README.md` (主文档) + `tp2-repro-2026-12-03.md`。

已判死刑的模式 (别再试): TP3 (整除性不合)、PP+EP 组合 (静默降级 EP=1)、PP2 (被 TP2 全面碾压)、TP2+EP、DCP/PCP (V4 家族 sparse-attn×ctx-parallel 上游缺失)。

## 5. 客户端与基准工具

- `~/bin/ds-chat.sh` → `chat.py`: 交互聊天。退出: `/exit` 或在提示符处 Ctrl+C (流式中 Ctrl+C 只断当次回复)。
- `~/bin/bench-sweep.py`: 并发梯度扫描 (TTFT/TPOT/吞吐), 结果落盘。
- needle-test: 1M 大海捞针验证。
- 注意 chat.py 的显示口径: **TTFT 摊进了 tok/s** → 短回复显示值比真实解码率低 (~85%), 看解码率以 TPOT 为准。

### 基准方法论 (保证数字可复现的三条铁律)

1. **预热后再测**: 冷启动前 1-2 分钟 TPOT 高 15-20%。
2. **测前保证集群干净**: 连测多日的脏状态罚 5-7ms → 先 `serve-stop` + 全停全起。
3. **报"中位 + 范围 + 测法"**, 原始数据落盘 `~/yw/ds-cluster-bench/`。任何"峰值窗口"必须显式标注为峰值。

## 6. 坑汇总 (按疼的程度排序)

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | 重启服务报 "address in use" | `VLLM::` 孤儿占 8000 | §3 三步关停纪律 |
| 2 | 默认 max-num-seqs 启动即炸 | GB10 上 CUDA graph 预估失败 | 显式 `--max-num-seqs` (8/4/16 按档) |
| 3 | PP3 + mns16 崩 | attention workspace 超限 | PP3 固定 mns=8 |
| 4 | TP3 不可用 | 层数/头数整除性 | 放弃 TP3 |
| 5 | PP+EP 无加速 | 静默降级 EP=1 | 这两个别同用 |
| 6 | MTP 起不来 | vLLM 0.31 对本模型 build 坏 (FP8-as-BF16 draft) | 等上游修复 |
| 7 | KV offload 无加速 | 统一内存无位移收益 | 不用 |
| 8 | 长短混合 batch 解码停顿 | 调度器行为 | 基准长短分开测 |
| 9 | 复测数字偏低 | 未预热 / 集群脏 | §5 铁律 |
| 10 | Ray 多机起不来 | 自动探测 IP 选错接口 | `VLLM_HOST_IP` 钉死 (01 文档) |
| 11 | 容器内 CUDA False | 没加 `--gpus all` | 01 文档 §4 三件套 |
| 12 | 短回复 tok/s 偏低 | chat.py 把 TTFT 摊进去了 | 看 TPOT 口径 |

## 7. 档位切换速查

| 场景 | 命令 |
|---|---|
| 冷启动 (上电后) | `~/cluster-start.sh` |
| 日常聊天/长文档 | `~/serve-1m-pp3.sh` (幂等, 已在线则秒进对话) |
| 极速单流 | `~/serve-single-tp2.sh` |
| agent/API 高并发 | `~/serve-multi-dpep.sh` |
| 退出服务 (释放显存) | `~/serve-stop.sh` |
| 看当前状态 | `~/serve-status.sh` |

所有档位切换都内置 §3 的关停流程, 直接跑即可; 就绪等待 ~6 分钟 (重载 3-5 分钟 + 健康检查)。
