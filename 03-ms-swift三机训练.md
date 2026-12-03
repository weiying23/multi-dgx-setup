# 03 · ms-swift 三机训练 (LoRA + ZeRO-3)

> **目的**: 在同一集群上用独立的 `msswift` 容器对 V4-Flash 做 LoRA 微调, 路线 P0 冒烟 → P1 SFT → P2 GRPO。
> **设计原则**: 训练栈与推理栈完全分离 (不同容器), 只用配置层不碰任何源码。
> **状态 (2026-12-03)**: P0 首跑失败——HF+ZeRO-3 路线对此模型**架构性不匹配**（swift 每台先整载全模型，bf16 反量化 580GB 撞 118GB 天花板），死因链见 §6.2；官方支持路线为 **Megatron 后端**（§6.3），关键探针已通过（TE fp8 GEMM ✓ / megatron-core 0.20 可装 ✓）。**当前决策：训练线暂停**，集群回到推理可用状态；恢复训练时从 §6.3 的 Megatron 路线起步（半天到一天工作量，方案已备好）。

---

## 1. 训练镜像

`Dockerfile.ms-swift` (全文):

```dockerfile
# ms-swift 三合一框架镜像（微调/RL；推理由 NGC vllm 容器独立承担）
# 基于官方为 DGX Spark (sm_121) 验证的 NGC PyTorch 容器
FROM nvcr.io/nvidia/pytorch:26.10-py3

# 国内镜像源加速；ms-swift=训练框架, modelscope=权重下载, deepspeed=三机 ZeRO 分片
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ \
    ms-swift modelscope deepspeed

# 统一模型/数据挂载点
ENV HF_HOME=/models/hf \
    MODELSCOPE_CACHE=/models/ms \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace
```

产出镜像版本 (实测): ms-swift **4.6.1** + deepspeed **0.20.2** + transformers **5.22.2**。

### 1.1 构建与分发

```bash
docker build -t msswift:latest -f Dockerfile.ms-swift .     # 任一台构建
ssh node3 "docker save msswift:latest" | docker load        # 其余台环网分发
# 实测 25GB / 4m50s
```

### 1.2 镜像构建五坑 (全部实际踩过)

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | 公网构建慢到怀疑人生 (node1 拉底座 2h+ 未完) | CDN 慢 | 放弃 CDN, 一台构建 + 环网 save/load |
| 2 | `failed to Lchown ... UID 0` 构建失败 | containerd overlayfs 偶发抽风 | 直接重试 (底座层已缓存, 重试便宜) |
| 3 | 多台同时构建出诡异状态 | 并行 build 抢缓存竞态 | 只在一台构建, 其余 load |
| 4 | 镜像 size 两台显示不一致 (10.3GB vs 25GB) | 存储快照器记账差异, **不是损坏** | 以功能实测为准 (import + CUDA + GB10) |
| 5 | NGC 容器 banner 污染 stdout | NGC 入口脚本打印版权信息 | 输出用 `grep -vE 'Copyright|NVIDIA'` 过滤或 tail |

### 1.3 镜像自检 (每台 load 完必跑)

```bash
docker run --rm --gpus all msswift:latest python3 -c \
  "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 预期: CUDA: True | NVIDIA GB10
```

环境深检 (模型注册/量化配置): `~/yw/learning/check_env.py` —— 验证 V4-Flash 模板注册 (`deepseek_v4_flash` + `DeepseekV41Loader`)、config 的 `quant_method=fp8` (e4m3/ue8m0/128×128 块)、43 层/64 头。

## 2. 容器编排

`~/yw/learning/train-nodes.sh` (全文):

```bash
#!/bin/bash
# train-nodes.sh — 三机 msswift 训练容器启动/停止
# 用法: ~/yw/learning/train-nodes.sh up|down|status
# 注意: 训练期间推理服务必须停 (~/serve-stop.sh); Ray 在线不影响训练
NCCL_ENV="NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1 NCCL_IB_SUBNET_AWARE_ROUTING=1 NCCL_IB_MERGE_NICS=0 NCCL_NET_PLUGIN=none"
CMD="$1"

# 各节点数据目录 (注意各机 ssh 用户不同!)
N1_DATA=/home/shanhaizhibian/yw/learning
N2_DATA=/home/user/yw/learning
N3_DATA=/home/j00937444/yw/learning

build_run_args() {  # $1=data_dir $2=hostip
  local data_dir=$1 hostip=$2
  local args=(run -d --name msswift --network host --ipc host
    --shm-size 64g --restart unless-stopped --gpus all)
  local kv
  for kv in $NCCL_ENV "MASTER_ADDR=192.168.0.1" "MASTER_PORT=29500" "VLLM_HOST_IP=$hostip"; do
    args+=( -e "$kv" )
  done
  args+=( -v /opt/models:/opt/models -v "$data_dir":/workspace/learning
    -w /workspace/learning msswift:latest sleep infinity )
  REPLY="${args[@]}"
}

up_node() {  # $1=ssh目标(或LOCAL) $2=data_dir $3=hostip
  local target=$1 data_dir=$2 hostip=$3
  build_run_args "$data_dir" "$hostip"
  if [ "$target" = "LOCAL" ]; then
    docker rm -f msswift >/dev/null 2>&1
    if docker $REPLY >/dev/null; then echo "  ✅ node1(本地): msswift 容器已起"; else echo "  ❌ node1 失败"; fi
  else
    ssh "$target" "docker rm -f msswift" >/dev/null 2>&1
    if ssh "$target" "$(printf '%q ' docker $REPLY)" >/dev/null; then
      echo "  ✅ $target: msswift 容器已起"
    else
      echo "  ❌ $target 失败"
    fi
  fi
}

case "$CMD" in
  up)
    echo ">>> 三机启动 msswift 容器..."
    up_node LOCAL "$N1_DATA" 192.168.0.1
    up_node node2 "$N2_DATA" 192.168.0.2
    up_node node3 "$N3_DATA" 192.168.2.2
    echo ">>> 训练从这里发: docker exec msswift ... (rank0=node1)"
    ;;
  down)
    docker rm -f msswift >/dev/null 2>&1 && echo "  ✅ node1: 已清" || echo "  ⚠️ node1: 无容器"
    for n in node2 node3; do
      ssh "$n" "docker rm -f msswift" >/dev/null 2>&1 && echo "  ✅ $n: 已清" || echo "  ⚠️ $n: 无容器"
    done
    ;;
  status)
    s=$(docker inspect -f '{{.State.Status}}' msswift 2>/dev/null || echo "无"); echo "node1: $s"
    for n in node2 node3; do
      s=$(ssh "$n" "docker inspect -f '{{.State.Status}}' msswift 2>/dev/null" 2>/dev/null || echo "无"); echo "$n: $s"
    done
    ;;
  *) echo "用法: $0 up|down|status"; exit 1;;
esac
```

设计决策:
- **容器只是"常驻驾驶舱"**: 主进程 `sleep infinity`, 训练每次用 `docker exec` 进去发命令 (与 vllm 容器常驻服务不同)。
- NCCL env 与推理完全一致 (01 文档 §5) + `MASTER_ADDR/PORT` 固化进容器。
- **每机数据目录写死**: 三台 ssh 用户名不同, `$HOME` 不可信 (01 文档 §3)。
- **node1 走 LOCAL 分支**: `ssh node1`(自己) 不可用。
- **ssh 传参用 `printf %q` 安全引用**: 带空格/特殊字符的 docker 参数跨机不变形。
- **env 逐个 `-e` 循环传**: 见 §9 坑4。

## 3. 多机启动机制 (swift 怎么变 torchrun)

ms-swift CLI 读环境变量, **内部自己拼 torchrun**, 不需要手写 torchrun:

```bash
NNODES=3 NPROC_PER_NODE=1 NODE_RANK=<r> MASTER_ADDR=192.168.0.1 MASTER_PORT=29500 \
  swift sft --model /opt/models/DeepSeek-V4-Flash ...
```

实测 rank0 日志里展开成:

```
python3 -m torch.distributed.run --nproc_per_node 1 --master_port 29500 \
  --nnodes 3 --node_rank 0 --master_addr 192.168.0.1 \
  .../swift/cli/sft.py --model /opt/models/DeepSeek-V4-Flash ...
```

**三台各发一次** (docker exec, NODE_RANK=0/1/2)。rank0 会阻塞等会合——**任何一台没起来, rank0 永远等**。排障第一件事永远是: 查 node2/3 容器里进程在不在、日志文件有没有生成。

## 4. 为什么是 ZeRO-3 + LoRA (算术, 不是拍脑袋)

- 权重 148.6GB > 单机可用 121.69GB → **单机放不下, 必须切参数本身** → 只有 ZeRO-3 切参数 (ZeRO-1/2 只切梯度/优化器状态, 对 LoRA 场景无用)。
- ZeRO-3 分片: 148.6 / 3 ≈ **49.5GB/节点** 权重常驻。
- LoRA (rank 16-32, all-linear) 冻结底座 → 底座零梯度、零优化器状态, 训练状态量极小。
- **代价**: ZeRO-3 每层前向/反向要 allgather 整层参数, 每个优化器步的集合通信量 ~198GB/节点 → 22GB/s 环网下 **4-8 秒/步** (带宽墙, 固定开销) → 用**大梯度累积 (16-32)** 摊薄, 让每步多算几批样本。
- 对比 Megatron (参数永久摆位, 每步通信 ~0.5GB, 但有流水线气泡 + 生态约束): LoRA 场景只有 ~1.3× 潜在收益, **不作为首选**, 留作全参训练需求的逃生通道 (P3, 当前缺 megatron-core + TE sm_121 未验证 + 权重格式转换未验证)。
- **不存在全参路线**: bf16 反量化 580GB > 三机 384GB 总量, 直接判死。

## 5. ms-swift 4.6.1 CLI 差异 (老教程会坑你)

| 项 | 老版本/老教程 | 4.6.1 实测 |
|---|---|---|
| LoRA 开关 | `--train_type lora` | **`--tuner_type lora`** |
| DeepSpeed | `--deepspeed zero_stage_3 ...` | **`--deepspeed zero3`** (另有 `zero3_offload`) |
| 子命令 | `swift.llm.sft ...` | `swift sft ...` (`swift.llm` 没了) |
| 模型注册表 | `swift.llm.MODEL_MAPPING` | 位置已迁移, 用容器内 python 自查 (check_env.py) |

数据格式 (messages jsonl, 一行一个样本):

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

冒烟数据生成 `gen-smoke-data.py` (全文——400 条极简算术+小代码, 只为验证链路):

```python
#!/usr/bin/env python3
import json, random
random.seed(42)
rows = []
for i in range(400):
    if i % 2 == 0:
        a, b = random.randint(100, 9999), random.randint(100, 9999)
        op = random.choice(["+", "-", "*"])
        ans = a + b if op == "+" else (a - b if op == "-" else a * b)
        q = f"计算: {a} {op} {b} = ? 只输出结果数字。"
        a_txt = str(ans)
    else:
        q = "用Python写一个函数: 输入列表求和。只输出代码。"
        a_txt = "def sum_list(xs):\n    return sum(xs)"
    rows.append({"messages": [{"role": "user", "content": q},
                              {"role": "assistant", "content": a_txt}]})
with open("smoke-data.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"生成 {len(rows)} 条 → smoke-data.jsonl")
```

## 6. P0 冒烟测试

`~/yw/learning/run-smoke.sh` (全文——三机 ZeRO-3 + LoRA rank16, 10 步, RSS 监控):

```bash
#!/bin/bash
# 前提: ~/yw/learning/train-nodes.sh up (三机容器在线) + 推理已停
LOGDIR=~/yw/learning/logs; mkdir -p $LOGDIR

train_cmd() {  # $1=node_rank
  local R=$1
  echo "mkdir -p /workspace/learning/logs && cd /workspace/learning && \
    NNODES=3 NPROC_PER_NODE=1 NODE_RANK=$R MASTER_ADDR=192.168.0.1 MASTER_PORT=29500 \
    swift sft \
      --model /opt/models/DeepSeek-V4-Flash \
      --dataset smoke-data.jsonl \
      --tuner_type lora --lora_rank 16 --target_modules all-linear \
      --deepspeed zero3 \
      --max_length 512 --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
      --max_steps 10 --learning_rate 1e-4 --logging_steps 1 \
      --save_strategy no \
      --output_dir output/smoke \
    > logs/smoke-node$R.log 2>&1"
}

rss_of() {  # $1=LOCAL|node2|node3 → 最大python进程RSS (GB10统一内存的真实占用口径)
  local P
  if [ "$1" = "LOCAL" ]; then
    P=$(ps aux --sort=-rss | grep -E "[p]ython3" | head -1 | awk '{print $6}')
  else
    P=$(ssh "$1" "ps aux --sort=-rss | grep -E '[p]ython3' | head -1 | awk '{print \\$6}'" 2>/dev/null)
  fi
  [ -n "$P" ] && awk -v b="$P" 'BEGIN{printf "%.1fGB", b/1048576}' || echo "无进程"
}

echo ">>> [1/3] 后台启动 node2 (rank1), node3 (rank2) ..."
ssh node2 "docker exec -d msswift bash -c \"$(train_cmd 1)\""
ssh node3 "docker exec -d msswift bash -c \"$(train_cmd 2)\""

echo ">>> [2/3] 前台跑 node1 (rank0) ..."
docker exec msswift bash -c "$(train_cmd 0)" &
TRAIN_PID=$!

echo ">>> [3/3] 监控三台最大python进程RSS (每30s, 共40次) ..."
for i in $(seq 1 40); do
  sleep 30
  echo "[$i] node1=$(rss_of LOCAL) node2=$(rss_of node2) node3=$(rss_of node3)"
  kill -0 $TRAIN_PID 2>/dev/null || { echo "rank0 已退出"; break; }
done
wait $TRAIN_PID; RC=$?

echo "════ rank0 退出码: $RC ════"
grep -aE "loss|error|Error|Traceback|OOM|out of memory" $LOGDIR/smoke-node0.log | tail -8
tail -12 $LOGDIR/smoke-node0.log
ssh node2 "tail -4 ~/yw/learning/logs/smoke-node1.log" 2>/dev/null
ssh node3 "tail -4 /home/j00937444/yw/learning/logs/smoke-node2.log" 2>/dev/null
exit $RC
```

### 6.1 成败判据 (make-or-break)

| 观测 | 结论 |
|---|---|
| 训练进程 RSS 稳在 **~50-80GB/节点** | ✅ 量化态加载成功, 148.6GB 被三机分片, 继续 P1 |
| RSS 爬向 **~190GB/节点** (=580÷3, bf16 反量化) | ❌ 框架把量化权重解包成了 bf16, 三机也放不下 → 转逃生通道 (§8) |
| 10 步 loss 正常打印 | ✅ 前反向 + 三机 ZeRO-3 通信链路通 |

### 6.2 P0 首跑实测 (2026-12-03): 失败档案

**结果**: 三台 rank 全部 SIGKILL, 10 步未出, 退出码 1。加载进度: node1 死在 90% (1555/1736 张量), node3 在 76%。

**RSS 实测曲线** (30s 采样, 进程 RSS 口径):
- t=0.5min: 三台 15-16GB (加载启动)
- t=2min: 爬到 100-110GB
- t=2~12min: 平台期 95-112GB (内核狂逐页, 加载速度从 19it/s 崩到 0.5-1.5it/s)
- t≈7min node2 首个被杀; t≈12min node1 被杀; node3 被 torchrun 弹性组拆除

**内核 OOM 日志铁证** (三台一致, `journalctl -k`):

```
total-vm: 585-591GB   ← ≈ 290B 参数 × 2 字节 = 580GB (整模型 bf16!)
anon-rss: 112-119GB   ← 撞每台 ~118GB 统一内存天花板
file-rss: 0.13GB      ← 几乎无文件缓存, 全是真实分配
```

**死因链 (源码逐级验证)**:
1. 未传 torch_dtype → `swift/model/model_meta.py:306-309` 强制 `torch_dtype=bfloat16` (日志: `Setting torch_dtype: torch.bfloat16`)
2. transformers finegrained_fp8 quantizer `validate_environment`: GB10 (sm_121) 通过算力检查, 只发 device_map=None 警告, 未主动反量化
3. 但 swift 全包无 `HfDeepSpeedConfig`/`zero.Init` 早期注入 → 模型在 Trainer/DS 引擎存在**之前**整载 → 每台 rank 独立物化完整 bf16 模型 (total-vm 580GB)
4. GB10 天花板 ~118GB → 内核 OOM killer (不是参数没调对, 是加载架构)
5. **即使保住 fp8 (148.6GB), 单台整载也 > 121.69GB** → "模型 > 单机内存"在此路线无解

### 6.3 上游情报: 官方微调路线 = Megatron 后端

ms-swift 官方文档 "DeepSeek-V4 Training Support" (swift 4.7.0.dev):
- V4-Flash 微调**官方只支持 Megatron 后端** (`megatron sft`), HF+ZeRO-3 不在支持列表
- 依赖: `megatron-core>=0.20` + `mcore-bridge` (modelscope) + 最新 ms-swift (GitHub)
- FP4 blockwise 训练暂不支持 → **FP4 专家权重加载时自动转 FP8/BF16** ✓
- LoRA 配方: rank16 alpha32; TP 不支持 (TP=1); PP 支持自定义 layout (43 层可 14+14+15 不均分)
- **LoRA+FP8 注意**: 只存 adapter (`--merge_lora false`), 别合并进 FP8 权重 (delta 会舍入抹零); 推理用 vLLM LoRA 运行时挂 adapter ✓
- FP8 训练开关: `--fp8_recipe blockwise --fp8_format e4m3 --fp8_param_gather true`

**3×GB10 适配预判** (官方配方是单机 8×GPU EP=8):
- EP=3 不可行 (256 专家 % 3 ≠ 0); DP3+EP1 不可行 (每台整模型)
- **可行布局 = PP=3**: 每台 14-15 层切片, fp8 权重 ~95GB/台 + LoRA + 激活 ≈ 100-110GB, 贴 121.69 天花板但可过, 配 heavy recompute
- 训完导出 adapter → vLLM PP3 挂 LoRA 推理, 闭环成立

**关键探针实测 (2026-12-03, msswift 容器)**:
- TE 2.20.2 在 GB10 上 fp8 `_scaled_mm` (e4m3) 计算正确 ✓
- 阿里源 `megatron-core==0.20.0` 依赖可解、可装 ✓
- 剩余未知: mcore-bridge/最新 ms-swift 需 GitHub 安装 (网络 ✓); PP layout 语法需实测; TE **blockwise** (非 per-tensor) fp8 内核未单独验证

## 7. GB10 显存监控口径 (再次强调)

`nvidia-smi memory.used` = `[N/A]`。一切"显存"监控用**进程 RSS**:
`ps aux --sort=-rss | grep '[p]ython3'`。统一内存下 RSS 就是 GPU+CPU 共用池的真实占用。

## 8. 后续路线图

**2026-12-03 更新**: HF+ZeRO-3 路线已判死 (§6.2)，原 P3 (Megatron) 升格为新 P0；P1/P2 视转向结果排期。

- **P1 SFT**: GSM8K train 7.4k (ModelScope `AI-ModelScope/gsm8k`, subset `main`, HF 不可用) + 代码 instruct 混合 ~20k; 1-2 epoch; LoRA rank16-32, 梯度累积 16-32 (实测每步通信耗时后定); 前后用 GSM8K test 1319 题规则打分对比。
- **P2 GRPO**: rule-based reward (GSM8K 答案比对, 不需要 reward model); rollout 侧内存策略 (colocate vs offload) 待 P0 结果后定。
- **P3 逃生通道** (P0 失败时): Megatron——先 `pip install megatron-core`, 验证 transformer_engine 对 sm_121 aarch64 的内核支持, 再攻权重格式转换 (transformers 量化格式 → Megatron 格式)。

## 9. 坑汇总 (训练专属, 按疼的程度排序)

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | rank0 永远等, 无报错 | `docker exec -d` 分离模式**吞掉一切错误**: logs/ 目录不存在 → 重定向失败 → bash 秒死 | 分离命令**自带 `mkdir -p`**; 发完必查"日志文件是否产生" |
| 2 | 显存监控全是 N/A | GB10 统一内存无独立显存记账 | RSS 口径 (§7) |
| 3 | 清理命令把自己 shell 杀了 | `pkill -f` 匹配到了自己命令行里的模式串 | `[x]` 括号技巧; 更隐蔽的是: 命令前半段真有目标字面量时, 后半段的括号技巧也会误伤——**排障命令用 grep 不用 pkill** |
| 4 | `docker run` 报 `invalid reference format: repository name (library/NCCL_IB_HCA=...)` | `-e $ENV_VAR_STRING` 未加引号被空格拆分, 第二个 `VAR=VAL` 被当成镜像名 | 循环逐个 `-e "$kv"` (见 train-nodes.sh) |
| 5 | rank0 挂死等会合 | 三台任何一台没起来, torchrun 无超时阻塞 | 排障先查 node2/3 进程 + 日志 |
| 6 | 训练起不来/OOM | 推理服务还占着内存 | 训练前必须 `~/serve-stop.sh` (Ray 留着无妨) |
| 7 | 远端路径找不到 | 各机 ssh 用户不同, `$HOME` 推测失败 | 路径写死 (§2) |
| 8 | 脚本输出被 banner 糊住 | NGC 入口脚本打印版权信息 | grep -vE 过滤 / tail |
| 9 | 三机加载即 OOM (SIGKILL 无 traceback) | swift HF 路线整载全模型 + 默认 torch_dtype=bf16，模型 > 单机内存必死 | 见 §6.2；大模型改走 Megatron 后端 (§6.3) |

## 10. 训练日操作速查

> **当前状态 (2026-12-03)**: 训练线暂停。msswift 容器闲置在线（0GB 占用，不碍推理）；`train-nodes.sh down` 可全清。恢复训练从 §6.3 Megatron 路线起步。

```bash
~/serve-stop.sh                        # 0. 停推理 (内存互斥)
~/yw/learning/train-nodes.sh up        # 1. 三机起训练容器
~/yw/learning/run-smoke.sh             # 2. 冒烟 (或 P1 换成正式训练命令)
~/yw/learning/train-nodes.sh status    #    随时查容器状态
~/yw/learning/train-nodes.sh down      # 3. 清场
~/serve-1m-pp3.sh                      # 4. 恢复推理服务
```
