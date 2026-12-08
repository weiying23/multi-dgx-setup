# 03 · ms-swift 三机训练 (训练环境底座 + V4-Flash 封存线 + Qwen3.8 活跃线)

> **目的**: 训练栈与既有 V4-Flash 推理栈完全分离；优先使用配置和运行时 wrapper，不修改 ms-swift 源码。
> **状态 (2026-12-04)**:
> **A. V4-Flash 线: 封存** (HF+ZeRO-3 架构性死因见 §7，V4 Megatron 恢复路径备而未用);
> **B. Qwen3.8-27B-FP8 当前主线: Megatron 三机 PP=3 LoRA SFT + 单套 TP=1 rollout GRPO/GKD** ✅（§5.6/§5.7）；
> **C. 通用 RLHF 入口: GRPO/GKD/DPO/KTO/RM 五种算法均已完成三机 1-step 冒烟** ✅（§5.7）；
> 旧 HF 三机 DDP SFT、单机 GRPO 仅作历史验证（§5.2/§5.5），**不符合当前 PP=3、禁止 DDP 数据并行的约束**。

---

## 选型决策：HF vs Megatron（按当前约束重新决策）

**历史事实**：HF/Transformers 路线曾最快打通 Qwen3.8 LoRA SFT 和 server-mode GRPO；Megatron 在 V4-Flash 上则经历过导入内存墙和多次环境排雷。上述历史结果仍保留在 §5.2、§5.5、§7，但不能替代当前架构验收。

**当前约束**：三机必须共同承担模型/流水线并行，`TP=1 / PP=3 / CP=1 / DP=1`，禁止把三机当成 DDP 数据并行；内存优先；允许额外一套同 policy 的 rollout 权重。

| 维度 | HF/Transformers | Megatron 后端（当前主线） |
|---|---|---|
| 三机 PP=3 | `sequence_parallel_size` 不是权重 PP；不满足 | uneven PP 22/21/21，已实测 |
| DP=1、禁止三机 DDP | 原流程三机各持完整权重，DP=3 | world_size=3、TP1×PP3×CP1，故 DP=1 |
| FP8 LoRA | 可跑，但需要多个 HF/PEFT 补丁 | blockwise FP8 + LoRA，`merge_lora=false` 已跑通 |
| GRPO rollout | server TP1 已验证 | server TP1 + PP3 训练已验证；vLLM TP3 因模型维度不可整除而排除 |
| 内存 | 每机完整权重 | 训练权重按 PP 分片；仅 node2 额外保留一套 rollout |
| 工程成本 | 历史环境较简单 | 新硬件/新模型组合需要 TE、APEX、FLA 和 attention 后端排雷（§6） |

**结论**：当前约束下选择 Megatron，不再以 HF 的部署便利性覆盖模型并行要求。旧 HF 结果只证明旧链路可运行，不作为新架构成功证据。Megatron 的 `DistributedDataParallel` wrapper 即使在 `DP=1` 时仍会创建；这里 DP group size=1，不进行三机数据切分，也不存在有意义的跨 DP 梯度规约。

---

## 0. 阅读导航

| 想干什么 | 看 |
|---|---|
| 看选型依据 (swift vs Megatron) | 开头"选型决策"节 |
| 起训练容器、发多机命令、避 CLI 坑 | §1-§4 (共享底座) |
| 跑当前 Qwen3.8 三机 PP=3 SFT→GRPO | §5.6 |
| 用同一入口跑 GRPO/GKD/DPO/KTO/RM | §5.7 |
| 看旧 HF DDP/单机 GRPO 历史结果 | §5.2、§5.5 |
| 查坑 (所有踩过的) | §6 坑总表 |
| 复盘 V4-Flash 为什么封存 / 想复活它 | §7 |
| 日常操作 | §8 速查 |

## 1. 训练镜像

### 1.1 底座: `msswift:latest`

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

产出 (实测): ms-swift 4.6.1 + deepspeed 0.20.2 + transformers 5.22.2。

构建与分发:

```bash
docker build -t msswift:latest -f Dockerfile.ms-swift .     # 只在一台构建
ssh node2 "docker save msswift:latest" | docker load        # 其余台环网分发 (实测 25GB / 4m50s)
```

镜像构建五坑 (全部实际踩过):

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | 公网构建慢到怀疑人生 | CDN 慢 | 放弃 CDN, 一台构建 + 环网 save/load |
| 2 | `failed to Lchown ... UID 0` | containerd overlayfs 偶发抽风 | 直接重试 (底座层已缓存) |
| 3 | 多台同时构建出诡异状态 | 并行 build 抢缓存竞态 | 只在一台构建, 其余 load |
| 4 | 镜像 size 两台显示不一致 (10.3GB vs 25GB) | 存储快照器记账差异, **不是损坏** | 以功能实测为准 |
| 5 | NGC 容器 banner 污染 stdout | NGC 入口脚本打印版权信息 | `grep -vE 'Copyright|NVIDIA'` 或 tail |

镜像自检 (每台 load 完必跑):

```bash
docker run --rm --gpus all msswift:latest python3 -c \
  "import torch; print('CUDA:', torch.cuda.isavailable() and torch.cuda.get_device_name(0))"
# 预期: NVIDIA GB10
```

### 1.2 增量 (2026-12-04, Qwen3.8 线需要; 三机容器内各执行一次)

```bash
pip install -e /workspace/learning/ms-swift-main --no-deps   # swift git-main (版本串仍显示 4.7.0.dev0)
pip install "qwen_vl_utils>=0.0.14"                          # 硬依赖, 见坑表 #12
pip install kernels==0.17.2                                  # peft FP8 LoRA 前向算子, 见坑表 #13
```

- swift git-main 源码放 `~/yw/learning/ms-swift-main` (三机同步, 容器内 `/workspace/learning/ms-swift-main`)。
- **decord 不装**: aarch64 无轮子 (阿里源 none), 纯文本训练不需要。
- 环境深检: `~/yw/learning/check_env.py` (模型注册/量化配置验证)。

## 2. 容器编排

`~/yw/learning/train-nodes.sh` (up|down|status; 全文见该文件, 要点):

- **容器是"常驻驾驶舱"**: 主进程 `sleep infinity`, 训练每次 `docker exec` 发命令。
- NCCL env 与推理完全一致 (01 §5) + `MASTER_ADDR=192.168.0.1` / `MASTER_PORT=29500` 固化注入。
- **每机数据目录写死** (三台 ssh 用户不同, `$HOME` 不可信): N1=`/home/shanhaizhibian/yw/learning`, N2=`/home/user/yw/learning`, N3=`/home/j00937444/yw/learning`; 容器内统一 `/workspace/learning`。
- node1 走 LOCAL 分支 (自 ssh 不可用); ssh 传参用 `printf %q` 安全引用; env 逐个 `-e "$kv"` (防坑表 #4)。
- 镜像默认 `msswift:latest`, 可 `SWIFT_IMAGE=<img>` 覆盖。

## 3. 多机启动机制 (swift 怎么变 torchrun)

ms-swift CLI 读环境变量, **内部自己拼 torchrun**, 不用手写:

```bash
NNODES=3 NPROC_PER_NODE=1 NODE_RANK=<0/1/2> swift sft --model <路径> ...
```

rank0 日志实际展开成 `python3 -m torch.distributed.run --nnodes 3 --node_rank 0 --master_addr 192.168.0.1 ...`。

**三台各发一次** (docker exec)。rank0 会阻塞等会合——**任何一台没起来, rank0 永远等**, 无超时。排障第一件事: 查 node2/3 容器进程在不在、日志文件有没有生成。

## 4. CLI 差异与数据格式 (老教程会坑你, 新旧版本合并汇总)

| 项 | 老版本/老教程 | 实测 (4.6.1 与 git-main 一致) |
|---|---|---|
| LoRA 开关 | `--train_type lora` | **`--tuner_type lora`** (严格校验, 未知参数直接 `ValueError: remaining_argv` 拒绝) |
| DeepSpeed | `--deepspeed zero_stage_3` | **`--deepspeed zero3`** (另有 `zero3_offload`) |
| 子命令 | `swift.llm.sft` | `swift sft` |
| 推理后端 | `--infer_backend pt` | **`transformers`** (pt 弃用) |
| 推理数据入参 | `--load_data` | **`--val_dataset`** |
| 参数预验证 | — | 发射前用 `parse_args(SftArguments, argv)` 全量校验, `remaining_argv` 必须为空 (`~/yw/learning/validate-args.py`) |

数据格式 (messages jsonl, 一行一个样本):

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

冒烟数据生成 `gen-smoke-data.py` (400 条极简算术+小代码, 只为验证链路; 产物 `smoke-data.jsonl` 三机同步)。

## 5. Qwen3.8-27B-FP8 LoRA 全流程 (活跃线, 2026-12-04 ✅)

### 5.1 为什么是它

| 候选 | 结论 |
|---|---|
| Qwen4-35B-A3B (新发布) | swift main 已注册, 但需 transformers>=5.26 (阿里源未上) + 60G 下载 ~9h; 当天不可跑 |
| Qwen3.8-27B-FP8 (**选用**) | 本地已有 29GB; 支持表 ✔ 可训练; transformers 5.22.2 满足; 零缺口 |
| 量化版 (W4A8/AWQ/GPTQ) | 官方两家都没有; Qwen4 只有 GGUF/MLX/NVFP4 (进不了训练栈) |

架构: `model_type=qwen3_5`, **Qwen3_5ForConditionalGeneration (VLM)**, 混合 Gated DeltaNet 线性注意力。纯文本训练可用 (vision 冻结)。权重三机分发: 环网 `tar -C /opt/models -c ... | ssh <node> "docker exec -i msswift tar -x -C /opt/models"` (走容器 root 管道, 避远程用户写权限)。

### 5.2 HF/Transformers 训练（三机 DDP，历史验证；不符合当前 PP=3/DP=1 约束）

`~/yw/learning/run-smoke-qwen38.sh <rank 0|1|2>` (三机发射器, node1 上执行):

```bash
swift sft \
  --model /opt/models/Qwen3.8-27B-FP8 \
  --tuner_type lora --lora_rank 8 --lora_alpha 32 \
  --torch_dtype bfloat16 \          # 权重实际保持 FP8 (29GB), 非 54GB bf16
  --dataset /workspace/learning/smoke-data.jsonl \
  --max_steps 10 --per_device_train_batch_size 1 --max_length 1024 \
  --learning_rate 1e-4 --logging_steps 1 --save_steps 10 \
  --output_dir /workspace/learning/output/q38-lora-smoke
# 多机: NNODES=3 NODE_RANK=<r> NPROC_PER_NODE=1 (HF_ENDPOINT=hf-mirror 备算子下载)
```

**实测 (12-04)**: 10/10 步, loss 0.132→0.005, token_acc 1.0; **6.4s/步** (三机 DDP; 单机 20s/步); **35 GiB/节点** (RSS 口径见 §2 坑表 #2); checkpoint `output/q38-lora-smoke/v3-*/checkpoint-10`。

内存模型: 模型在显存里保持 **FP8 量化态 (29GB)**——peft LoRA 挂在量化层上靠 kernels 算子前向; 单机只占统一内存池 1/4。

### 5.3 vLLM 服务 (基座 + 运行时 LoRA)

```bash
docker run -d --name q38-vllm --network host --ipc host --gpus all \
  -v /opt/models:/opt/models -v ~/yw/learning:/workspace/learning \
  nvcr.io/nvidia/vllm:26.10-py3 \
  vllm serve /opt/models/Qwen3.8-27B-FP8 \
    --served-model-name q38-test \
    --enable-lora --lora-modules smoke=<checkpoint-10路径> \
    --max-model-len 4096 --gpu-memory-utilization 0.35 \
    --max-num-seqs 64 \
    --port 8000
```

**实测**: 起服 240s; 双模型在线 (`q38-test`=基座, `smoke`=LoRA); 算术/代码题均正确 (1924×509→979316)。vLLM 26.10 **原生支持 Qwen3_5ForConditionalGeneration** (registry 实测), FP8 走 vLLM 自家算子, 绕开 transformers 的 kernels 版本漂移坑。关思维链: 请求加 `"chat_template_kwargs":{"enable_thinking":false}`。

### 5.4 验收判据 (已全过)

1. 三机 loss 收敛 + checkpoint 落盘 (adapter_model.safetensors)
2. vLLM /health 通过, 基座与 LoRA 两个 model name 都出话
3. 训练格式约束生效 (只输出数字/代码)
4. 显存: 训练 35GiB/节点; 服务 42GB 预算 (utilization 0.35)

### 5.5 HF GRPO 全流程（单机训练，历史验证；不符合当前三机 PP=3 约束）

**架构**：训练/rollout 分离，各占一节点内存。奖励 = swift 内置 `accuracy`（math_verify 数学比对，吃数据集 `solution` 列）。

| 角色 | 节点 | 容器 | 要点 |
|---|---|---|---|
| rollout 服务器 | node2 | `q38-rollout`（vllm:26.10 底座） | `swift rollout` 起服（~240s），LoRA 同步端点 |
| 训练 | node1 | `q38-grpo`（vllm:26.10 底座） | **vllm 包在训练侧是硬依赖**（权重同步用 PyNcclCommunicator） |

启动：`bash ~/yw/learning/run-grpo-smoke.sh`（变量可覆盖 DATASET/STEPS/OUTPUT）。

训练侧核心参数（实测配置）：
```bash
python /workspace/learning/fix-grpo-fp8.py \   # 运行时补丁 wrapper，非源码修改
  --rlhf_type grpo --model /opt/models/Qwen3.8-27B-FP8 \
  --tuner_type lora --lora_rank 8 --lora_alpha 32 --lora_dtype bfloat16 \
  --beta 0.0 --reward_funcs accuracy \
  --use_vllm true --vllm_mode server \
  --vllm_server_host 192.168.0.2 --vllm_server_port 8000 --vllm_enable_lora true \
  --dataset /workspace/learning/grpo-data.jsonl \
  --max_completion_length 256 --max_length 768 \
  --num_generations 4 --per_device_train_batch_size 8 \
  --max_steps 5 --learning_rate 1e-5 --logging_steps 1 --save_steps 5 \
  --output_dir /workspace/learning/output/grpo-smoke
```

rollout 侧：`swift rollout --model /opt/models/Qwen3.8-27B-FP8 --vllm_gpu_memory_utilization 0.5 --vllm_max_num_seqs 64 --vllm_max_model_len 2048 --vllm_enable_lora true --vllm_max_lora_rank 8 --host 0.0.0.0 --port 8000`（vllm 参数全部走 swift 原生参数，**不要**塞 engine_kwargs——swift 自己也传会撞 kwarg 重复）。

**验收（2026-12-04）**：

| run | 数据集 | 步数 | 结果 | 学习信号 |
|---|---|---|---|---|
| grpo-smoke v11 | 200 条 4 位数乘法（`grpo-data.jsonl`） | 5/5, EXIT:0, 49.6s/step | checkpoint-5 ✅ | reward 恒 0 = 题太难（base 心算必错），非管线故障 |
| grpo-easy v1 | 200 条两位数算术，无格式示例 | 8/8, EXIT:0, 19.2s/step | checkpoint-8 ✅ | reward 恒 0 = 撞上坑 #26（`<answer>` 契约） |
| **grpo-fmt v0** | 200 条两位数算术 + `<answer>` 格式示例（`grpo-fmt-data.jsonl`） | **8/8, EXIT:0** | checkpoint-8 ✅ | **reward 0.125→0.5→0.625**（12.5%→62.5% 合规+正确率），zero_std→0，loss 非零（真实梯度更新）——**学习实锤** |

学习信号 = 格式合规率与算术正确率被 RL 同时拉起。完整日志：`~/yw/learning/logs/grpo-{smoke,easy,fmt}.log`。

### 5.6 Megatron 三机 PP=3 SFT→GRPO（当前主线，2026-12-04 ✅）

**统一环境**：`~/yw/learning/docker-q38-megatron/Dockerfile` 产出 `q38-megatron:26.10`。以已验证的 vLLM/swift 依赖快照为底座，从相同 NGC 26.10 torch 构建复制 TE 2.20.2、APEX 及所需系统库，再以 `--no-deps` 固定 `megatron-core==0.20.0`、`mcore-bridge==1.7.1`、`flash-linear-attention==0.4.2`、`fla-core==0.4.2`。禁止 pip 替换 NGC torch/transformers/vLLM。

三机使用独立容器 `q38-mg`，由 `~/yw/learning/q38-mg-up.sh` 创建；`nofile=1048576`、memlock 无限制，挂载各机真实 `learning` 路径到 `/workspace/learning`。原 `msswift`、`q38-grpo` 和 V4-Flash 推理脚本不改动。

#### 拓扑与最低内存参数

| 项 | 实测配置 |
|---|---|
| 训练 world | 3 节点 × 1 GPU，`TP=1 / PP=3 / CP=1 / DP=1` |
| PP 分层 | 64 层按 **22/21/21** 非均匀分段：`--decoder_first_pipeline_num_layers 22` |
| LoRA | rank=8、alpha=32、bf16、`all-linear`、`merge_lora=false` |
| FP8 | `fp8_recipe=blockwise`、`fp8_format=e4m3`、`fp8_param_gather=true` |
| 激活 | full recompute、uniform、num_layers=1 |
| attention | `unfused` + `padding_free=false`；原因见坑 #29 |
| SFT batch | microbatch=1、global_batch=1、1 step |
| GRPO batch | microbatch=1、global_batch=3、G=3、steps_per_generation=1、DP=1 |
| GRPO 其他 | `beta=0`（不建 ref model）、max_completion=256、2 steps |
| rollout | **仅 node2 一套 TP=1**，gpu_memory_utilization=0.30、max_num_seqs=4、eager、enable_lora |
| offload | `offload_model=true`、`offload_optimizer=true`、`offload_bridge=true` |

GRPO 整除关系：`generation_batch=3`，每轮 1 个 prompt × 3 completions；rollout group=3 个训练 rank，每 rank 1 个 completion；训练侧 `3/(microbatch 1×DP 1)=3` 个 microbatch。没有 DDP 数据切分。

#### 启动与运行时 wrapper

```bash
bash ~/yw/learning/q38-mg-up.sh
bash ~/yw/learning/run-q38-mg-sft-smoke.sh
bash ~/yw/learning/run-q38-mg-grpo-smoke.sh
```

- 容器内训练脚本：`q38-mg-sft.sh`、`q38-mg-grpo.sh`；rollout：`q38-mg-rollout.sh`。
- `run-q38-mg-grpo-smoke.sh` 当前固定使用下文已验证的 SFT `checkpoint-1`，并通过容器内 tar 流同步到另外两机。
- 三机基座的 68 个配置/权重文件 SHA256 清单完全一致，清单位于 `logs/q38-base-sha256-node{1,2,3}.txt`。
- vLLM 当前全量 reload 对 Qwen3.8 fused 参数报 `Parameter.output_dim`，且 server fire-and-forget 会吞错。因此 `q38-grpo-preloaded.py` 是**运行时 wrapper，不改 ms-swift 源码**：确认基座不可变且三机完全一致后，跳过重复 base sync，第一次 rollout 前也发送当前 SFT/GRPO LoRA。
- 此 wrapper 只适用于当前 **LoRA + 同一不可变基座 + sleep_level=0**；全参训练或基座变化时禁止使用。

#### 实测结果

| run | 结果 | 数值与耗时 | 产物 |
|---|---|---|---|
| SFT `q38-mg-sft-20261204-054307` | 三 rank `EXIT:0` | 1/1 step，loss=0.4754971、grad_norm=9.93126869，3m34s，框架记录 18.81GiB | node1 `output/.../checkpoint-1/adapter_model.safetensors` 116877688 bytes |
| GRPO `q38-mg-grpo-20261204-055507` | 进程虽全 `EXIT:0`，**权重链验收不通过** | 首次 full sync 在 rollout 内报 `Parameter.output_dim` 且被吞；不能作为最终结果 | 留作失败证据 |
| **GRPO `q38-mg-grpo-20261204-061650`** | **三 rank `EXIT:0`，同步验收通过** | step1 reward=0.3333、loss=6e-8、grad_norm=2.547；step2 reward=0、zero_std=1、grad_norm=0；训练段 1m11s | node1 `output/.../checkpoint-2/adapter_model.safetensors` 116877688 bytes |

最终 GRPO rollout 日志核验：`update_flattened_params=0`、`update_adapter_flattened_param=2`、ERROR/Traceback=0，证明两次 rollout 前都走了 adapter-only 同步，而非仅看进程退出码。

真实三机内存采样（`free` 的 used/available，不是只读框架 allocator）：

| 节点 | used 峰值 | available 最低值 | 说明 |
|---|---:|---:|---|
| node1 | 63.76GiB | 57.92GiB | PP rank0 |
| node2 | 98.04GiB | 23.65GiB | PP rank1 + 唯一 TP1 rollout |
| node3 | 62.30GiB | 59.39GiB | PP rank2 / 主进程 |

资源原始日志：`logs/q38-mg-grpo-20261204-061650-resources.log`；rank 日志：`logs/q38-mg-{sft,grpo}-<RUN_ID>-r{0,1,2}.log`（node2/node3 在各自宿主 `learning/logs`）。rollout 日志在 node2。

**效果边界**：这些是 1-step SFT 和 2-step GRPO 的管线冒烟，不是正式训练。数据仍是同批 200 条简单算术题，无独立验证集/测试集；两步 reward 没有单调提升，不能宣称泛化或训练效果提升。

### 5.7 五种 RLHF 算法统一入口与实测（2026-12-04 ✅）

当前源码的 Megatron RLHF 映射为 **GRPO/GKD/DPO/KTO/RM**，没有 PPO 映射。本轮固定 Qwen3.8，只改变算法，避免同时换模型和算法而无法定位问题；没有宣称已做跨模型验收。

#### 公共入口与算法配置

```bash
# 单项；可替换为 grpo|gkd|dpo|kto|rm
bash ~/yw/learning/run-q38-mg-algo.sh dpo

# 顺序全部冒烟；单项失败保留日志并继续下一项
bash ~/yw/learning/run-q38-mg-all-algos.sh
```

- `q38-mg-algo.sh`：公共容器内启动器，固定三机 `TP=1 / PP=3 / CP=1 / DP=1`、22/21/21、FP8 LoRA、full recompute 和 unfused attention。
- `run-q38-mg-algo.sh`：公共 checkpoint/数据同步、rollout、三 rank 发射、资源采样、监控和精确清理。
- `algo-confs/{grpo,gkd,dpo,kto,rm}.conf`：只保存算法差异；不再逐算法复制三机脚本。
- `q38-online-preloaded.py`：patch 共用 `MegatronRolloutMixin`，GRPO/GKD 均校验 server 实际支持 LoRA 后跳过同基座 full sync，仅发送 adapter。旧 `q38-grpo-preloaded.py` 保留作历史复现，二者不要叠加。
- 这是**算法维度通用化**：模型路径、SFT checkpoint 和 22/21/21 仍固定为当前 Qwen3.8 配方，换模型仍需独立模型配置和结构/显存验证。

数据均为从现有 SFT 首条算术样本生成的最小合法 JSONL：DPO/RM 各 1 个 chosen/rejected 偏好对；KTO 为一正一负 2 条，默认 KTO loss 要求 global batch>1。GRPO/GKD 复用 `grpo-fmt-data.jsonl`。

| 算法 | 本轮关键参数 | reference / teacher / rollout |
|---|---|---|
| DPO | GBS=1、beta=0.1、sigmoid | LoRA 临时关闭 adapter 复用基座做 ref forward；无 rollout |
| KTO | GBS=2、beta=0.1、calculate_KL=true | 每 microbatch 含 KL 与普通 ref/policy forward；无 rollout |
| RM | GBS=1、center_rewards=0.01 | 自动 `task_type=seq_cls`、num_labels=1；无 ref/rollout |
| GRPO | GBS=3、G=3、beta=0、1 step | node2 TP1 rollout，1 次 adapter-only sync |
| GKD | GBS=3、lmbda=1、beta=0.5、topk=8、1 step | 同基座固定 teacher 复用 student PP 分片并 disable adapter；node2 TP1 student rollout |

**DPO/KTO 正式训练注意**：本轮从 SFT adapter 初始化 policy，但没有传独立 `ref_adapters`，因此 disable-adapter reference 是不可变基座而不是 SFT adapter；这只用于链路验收。若正式任务要求 SFT policy 对 SFT reference，必须另配对应 ref adapter。

#### 真实结果

| 算法 / RUN_ID | loss | grad_norm | 训练段 | checkpoint（node1） |
|---|---:|---:|---:|---|
| DPO `20261204-074842` | 0.67054194 | 3.49633169 | 23.12s | 116877688 bytes |
| RM `20261204-075232` | 1.09010398 | 31.64401054 | 11.62s | 116888032 bytes，含可训练 `base_model.model.score.weight` |
| KTO `20261204-075607` | 0.48204386 | 1.09336984 | 13.84s | 116877688 bytes |
| GRPO `20261204-075941` | 4e-08 | 2.57775354 | 37.55s | 116877688 bytes |
| GKD `20261204-082209` | 0.03071348 | 1.38262928 | 30.80s | 116877688 bytes |

五项均满足：三 rank `EXIT:0`、`iteration=1/1`、loss/grad_norm 为有限数、`checkpoint-1/adapter_model.safetensors` 与 `adapter_config.json` 非空；所有 rank 日志均无 Traceback、CUDA OOM 或非零退出。RM 初始 reward head 的 chosen/rejected 排序不理想不属于管线失败，不能据此宣称奖励模型效果。

真实 `free` 采样（used 峰值 / available 最低值，GiB）：

| 算法 | node1 | node2 | node3 |
|---|---|---|---|
| DPO | 60.15 / 61.54 | 52.81 / 68.88 | 56.77 / 64.92 |
| RM | 63.24 / 58.45 | 55.41 / 66.28 | 58.39 / 63.29 |
| KTO | 61.41 / 60.27 | 54.82 / 66.87 | 58.60 / 63.09 |
| GRPO | 60.17 / 61.52 | **95.53 / 26.16**（含 rollout） | 59.42 / 62.27 |
| GKD | 59.91 / 61.78 | **95.77 / 25.92**（含 rollout） | 59.08 / 62.61 |

在线链额外验收：GRPO/GKD 均只有 1 次 `update_adapter_flattened_param`，`update_flattened_params=0`、`process_weights_after_loading=0`、`Parameter.output_dim=0`、ERROR/Traceback=0，且各只有 1 次 `/infer/`。GRPO 有 3 条 completion、reward=0.3333。GKD 的 3 个不同 prompt 各生成 1 条，但 `completions.jsonl` 把三条重复记录三次（9 条、`gen_step` 全 0）；实际 rollout 请求仍只有一次，见坑 #36。

GKD 首个编排 run `20261204-080502` 未进入训练：上一轮 rollout 端口未完全释放，框架自动从 8000 改到 8001，而健康检查仍等 8000，15 分钟后超时。修复端口释放等待和实际监听端口核验后，上表 GKD 独立重跑通过；该失败不是 GKD 算法失败或 OOM，见坑 #35。

所有原始 driver/rank/rollout/resource 日志和输出保留在 `logs/q38-mg-*`、`output/q38-mg-*`（node2/node3 位于各自宿主目录）。这些仍是最小链路冒烟，没有独立验证集，不证明长训稳定性、算法效果或泛化提升。

### 5.8 RSI-agent `arm_W`：3B/27B 的 SFT vs GRPO 精度对照（2026-12-05，运行中）

目标是把训练 reward 与真实精度分开，固定各模型的初始权重与推理/判分 harness，直接比较 **SFT 与 GRPO 两臂**。复用 `RSI-agent@04f5944` 的冻结题库、数据隔离和唯一判分实现 `rsi/grade.py`；训练使用 Megatron，独立评测使用 `swift infer + vLLM`，不修改 ms-swift 源码。

> **模型口径**：先运行 `Qwen/Qwen2.5-3B-Instruct`（BF16）的 SFT/GRPO，再运行 `Qwen3.8-27B-FP8` 的 SFT/GRPO。原仓库是 `mlx-community/Qwen2.5-3B-Instruct-4bit + MLX`；本轮3B属于同模型家族的实用复现，量化、后端和硬件仍不同，不能与原 V20 绝对分数直接横比。

- 每个模型内部，SFT 与 GRPO 必须从**同一初始 checkpoint** 出发：3B 先建立共享 `q25-sft-init`，27B 使用现有 `q38-mg-sft-20261204-054307/.../checkpoint-1`；禁止一个臂从基座、另一个从 SFT 开始。两者均为**一步 SFT warm-start 对照**，不是原始基座冷启动对照。
- 固定 `H0-core`：仓库默认中文指令、无 few-shot、无格式重试、无自洽投票，`temperature=0.7`、`top_p=0.9`、`max_new_tokens=384`。各模型使用自身正确的 chat template。
- 27B 的50题初始 probe：**42/50 = 84.00%**，`parse_fail=14%`、`multi_boxed=26%`。仅依据 probe 的 `n>=5 且 accuracy<=0.8` 规则，预选 `frac_addsub/lcm/mult_chain/percent` 四个困难模板，合计约 **61.90%**；没有用 held-out 选题。
- 固定 SFT 数据：80道困难训练题各采样3次，只保留 `correct && lint` 的最短正确响应。SFT 臂在这份固定正确解数据上训练80步；GRPO 臂使用相同80道题、`G=3`、80步，奖励插件直接调用 `grade_one`。不再单设 RFT 第三臂。
- 两臂均保存40/80步；40题 promo-val（冻结 gen1+gen2）用于各臂 checkpoint 选择。最终 lockbox 为450题 avg@3，使用相同逐题 seed；报告困难子集、简单模板回归、全450题、格式失败率、绝对 pp、paired bootstrap 95% CI 和 rep0 McNemar。
- 公共入口：`run-q38-rsi-sft-grpo-pipeline.sh`、`run-q38-mg-algo.sh`、`q38-mg-algo.sh`；模型/算法差异只在 `experiments/*.conf`，判分与比较代码为 `q38-rsi-reward.py`、`RSI-agent/lockbox/q38_eval.py`、`compare-q38-rsi-evals.py`。

**3B 最终结果（已完成）**：promo 选择两臂的80步 checkpoint；初始/SFT/GRPO 的 promo 准确率分别为62.5%/55.0%/67.5%，SFT 未晋升、GRPO 晋升，最终测试未再改选。固定450题 held-out avg@3，三臂相对同一个一步 SFT 中间态：

| 模型 | held-out avg@3 | 相对中间态 | paired bootstrap 95% CI | McNemar rep0 p |
|---|---:|---:|---:|---:|
| 中间态基线 | 64.59% | — | — | — |
| SFT | 66.89% | +2.30pp | [-1.19, +5.78] | 0.1745 |
| GRPO | 75.11% | **+10.52pp** | [+7.70, +13.19] | 5.313e-10 |

SFT 相对中间态的区间跨零，不能宣称稳定提升；GRPO 相对中间态提升明确。下表为最终两臂的直接配对比较：

| 子集 | n | SFT | GRPO | GRPO-SFT | paired bootstrap 95% CI | McNemar rep0 p |
|---|---:|---:|---:|---:|---:|---:|
| 困难模板 | 181 | 42.54% | 59.48% | **+16.94pp** | [+11.05, +22.84] | 9.613e-05 |
| 简单模板 | 269 | 83.27% | 85.63% | +2.35pp | [-0.74, +5.58] | 0.04438 |
| 全部 | 450 | 66.89% | 75.11% | **+8.22pp** | [+5.04, +11.41] | 1.17e-05 |

全量1350次生成的 parse failure 从9.56%降至7.04%，multi-boxed 从5.26%降至0.22%；总体精度增幅大于格式失败降幅，不能只用格式修复解释。逐回答转移复核进一步拆分截断近似T、非截断parse/format F和可解析错误W：GRPO−SFT的+8.22pp中，T/F/W净贡献分别为+1.19/+1.70/+5.33pp，故相对SFT主要来自可解析错误的净改善；GRPO−初始的+10.52pp则分别为+1.33/+8.52/+0.67pp，主要是非截断的输出格式恢复，而非仅修token截断。详见`rsi-q38/analysis-q25-grpo-error-transitions.{json,md}`。3B SFT 纯训练约43秒，GRPO 约25分1秒，三 rank 均 `EXIT:0`。实际 GRPO rollout `max_completion_length=256`（基础算法数组先于实验覆盖展开），最终评测固定384；27B保持相同实际设置。原始逐题输出、三次判分、选择记录和统计位于 `rsi-q38/{eval,selection-q25.json,final-comparison-q25.*}`。

**3B 768-token补充复测（2026-12-06）**：在同一450题held-out、avg@3、无thinking、`max_new_tokens=768`下，基线从384-token的64.59%升至**69.63%**，GRPO-80从75.11%升至**75.41%**；GRPO−基线由+10.52pp缩小到**+5.78pp**。Parse failure从基线12.89%降至GRPO 3.85%，下降9.04pp，仍大于准确率增幅，说明768-token下仍有明显格式/截断修复贡献。3B GRPO相对27B基线仍低约23pp。

**27B 阶段结果**：原256/G3的SFT/GRPO均完成80步。40题 promo 上，初始/SFT40/SFT80/GRPO40/GRPO80分别为75.00%/72.50%/82.50%/60.00%/72.50%；SFT80晋升，GRPO80未晋升。初始checkpoint的450题 held-out 已完成两轮，准确率87.11%/84.44%（两轮均值85.78%）；按用户决定停止原两臂后续 held-out，因此没有原27B两臂的最终精度结论。

2026-12-06 04:52起，用户决定**弃用此前27B 384/G6的think-on结果，不作为后续结论**。新实验`grpo-rsi-hard-len384-g6-nothink-v1`保持相同初始一步SFT checkpoint、80道训练题、80步、LoRA、384/G6及评测协议不变，仅在Megatron训练、node2 rollout和全部推理中显式加入`--enable_thinking false`。05:03已核验实际训练、rollout参数均为`enable_thinking=False`，completion均无非空思考段。think-off初始promo为**0/40**，40题均在完整boxed前截断。训练到35/80步时，35步奖励均为0、零方差比例100%、梯度均为0，且每步6条completion全部触及384上限，完全没有学习信号。**该实验已于07:31手动停止，三机训练、rollout及后续promo/held-out流水线全部终止，不再继续浪费算力。**此前未在首次确认持续零梯度后立即停止，是实验监控决策错误。状态见`rsi-q38/interim-q38-grpo-len384-g6-nothink.json`；不会生成新held-out最终结论。旧文件仅为审计保留，不参与新结果。

2026-12-06 07:39起，按用户要求直接启动27B **think-on + 768/G6 + 80步**实验，RUN_NAME=`grpo-rsi-hard-len768-g6-think-v1`。初始一步SFT checkpoint、80题、LoRA、G6/on-policy和H0-core不变；训练/rollout/评测均显式`enable_thinking=true`，训练与评测`max_length=1024`，rollout `vllm_max_model_len=1024`，driver超时上调至12小时。流水线先完成80步训练，再跑初始及40/80步promo，仅用promo选择checkpoint，最后对选中checkpoint和初始基线各跑450题held-out avg@3并计算配对CI/McNemar。状态见`rsi-q38/interim-q38-grpo-len768-g6-think.json`，最终结果将写入`final-comparison-q38-grpo-len768-g6-think-vs-init.{json,md}`。首次运行`20261206-073922`受UniVPN路由变化影响，卡在4/80且恢复路由后仍未推进，已于08:31清理三rank及rollout。GPU核查未发现任何非训练进程。第二次运行`20261206-083100`在初始化时发现NCCL使用的192.168.4.1仍被UniVPN接管，driver正常清理，未产生训练步。随后为node2/node3管理地址及192.168.4.1/.2添加/32直连路由并确认可达，于08:36以RUN_ID `20261206-083651`再次从同一初始checkpoint启动，旧输出保留审计。

27B当前阶段补充：`20261206-083651`已完成80步训练并保存checkpoint-40/80；promo选择因三臂均为40/40，按平局规则选checkpoint-80。GRPO-80与初始基线的450题held-out avg@3均已完成：初始**98.59%**，GRPO-80**98.89%**，差值**+0.30pp**，95% CI **[-0.30, +0.96]pp**，McNemar rep0 p=1.0000，不能宣称稳定提升。GRPO的parse failure为1.04%，基线为1.33%。

3B 768-token训练验证补充（RUN_ID=20261207-012632）：为验证"768预算训练能否提升数学能力"，用`experiments/q25-grpo-rsi-len768.conf`（`--max_completion_length 768`、`max_length 1024`，其余协议不变）重训80步。held-out avg@3：初始69.63%、384训练GRPO 75.41%、**768训练GRPO 78.00%**（+8.37pp，CI [+5.56, +11.11]，McNemar p=2.7e-05）。但错误转移分解显示**数学净贡献−0.74pp**，全部增益来自格式（+9.11pp）；基线174个parse_fail中76%末尾已算出正确答案，格式修满反事实基线为79.41%（高于GRPO）。768预算下截断类别为空（completion最长510 token从未触及上限）。

3B GRPO v2文献配方验证（RUN_ID=20261207-041356，RUN_NAME=q25-grpo-rsi-v2-500）：按文献修复四个死区——DAPO动态采样（`--dynamic_sample true`）、1410道全池（`train-pool-v2.jsonl`，frozen bank全量扣除评测集）、多分量奖励（`q38-rsi-reward-v2.py`：正确1.0/gold出现0.2/合规0.05）、500步不重复题。held-out avg@3 **81.33%**（vs init +11.70pp，CI [+8.89,+14.59]，p=4.9e-10；vs v1 +3.33pp，CI [+0.89,+5.78]，p=0.0165）。**数学净贡献首次转正：+0.81pp**（v1为−0.74pp）；v1→v2配方效应+3.33pp中一半来自数学（+1.70pp）。**pass@3突破天花板：89.56%→92.00%→93.11%**（v1训练后纹丝不动，v2首次扩大可解集合）。parse_fail 0.44%（格式收益已榨干）。结论：旧配方"只教格式"有相当部分是配方问题，文献配方让数学学习真实发生但量级小（3B采样天花板93.11%仍距27B约17pp）。v3最优先变量：LoRA rank 8→64（文献普遍64）。

全池泛化检验（2026-12-07晚，v2 checkpoint-500 vs init，1410题×3轮@768，node2/node3并行各~2h）：init 70.02% vs v2 **83.05%**，delta **+13.03pp**（CI [+11.35,+14.73]，p=1.4e-18），仅比held-out delta（+11.70pp）高1.33pp——**记忆/曝光红利很小，提升主体可泛化**。全池C/T/F/W分解：F+10.09pp、**W+2.93pp**（held-out为+0.81pp，池子含训过题故更大）；pass@3扩大在两集合一致（90.50→94.33，+3.83pp vs held-out +3.56pp）。逐题审计：56强增益=30格式+**26严格数学**，26题**全部手工验算通过**（覆盖7种模板；2道文字"已最简"表述有误但数值与gold相等）。注意：v2训练池实际只消耗~500道（500步×每步1题，G3），剩余~910道未训——本检验赶在续训前完成（续训后池子全变训过题，对照失效）。评测harness新增`--input`参数支持自定义题集（判分/生成协议不变）。产物`rsi-q38/generalization-pool1410-init-vs-v2.{json,md}`。

## 6. 坑总表 (全部实测, V4 线 + Qwen3.8 线合并去重)

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | rank0 永远等, 无报错 | `docker exec -d` 分离模式吞错: logs/ 不存在→重定向失败→bash 秒死 | 分离命令自带 `mkdir -p`; 发完查日志文件是否产生 |
| 2 | "显存"监控全是 N/A | GB10 统一内存无独立显存记账 | **RSS 口径**: `ps aux --sort=-rss \| grep '[p]ython3'` |
| 3 | 清理命令把自己 shell 杀了 | `pkill -f` 匹配自己命令行里的模式串 | 排障命令用 grep 不用 pkill; `[x]` 括号技巧 (仍有隐蔽误伤) |
| 4 | `docker run` 报 `invalid reference format` | `-e $ENV_STRING` 未引号被空格拆分 | 循环逐个 `-e "$kv"` |
| 5 | rank0 挂死等会合 | 任一台没起来, torchrun 无超时阻塞 | 排障先查 node2/3 进程+日志 |
| 6 | 训练起不来/OOM | 推理服务还占内存 | 训练前 `~/serve-stop.sh` (Ray 留着无妨) |
| 7 | 远端路径找不到 | 各机 ssh 用户不同 | 路径写死 (§2) |
| 8 | 三机加载即 SIGKILL 无 traceback | swift HF 路线整载全模型+默认 bf16, 模型>单机内存必死 (§7.2) | 大模型改 Megatron (§7.3); 小模型选 FP8 基座 |
| 9 | 全网下载只有 0.7-2MB/s | **clash-verge TUN 透明代理限速 ~2MB/s**; 关后 16 并发 1.8MB/s (线路本身也慢) | 大下载前 `ps aux \| grep clash` 并 kill |
| 10 | 启动即 `ValueError: remaining_argv` | 参数改名 (`--train_type`→`--tuner_type` 等) + 严格校验零容错 | §4 CLI 表; 发射前 validate-args.py |
| 11 | `PackageNotFoundError: qwen_vl_utils` | 支持表 requires 列是**硬**依赖, import 时 require_version 直接炸 | `pip install "qwen_vl_utils>=0.0.14"` |
| 12 | peft 前向 `finegrained-fp8 kernel unavailable` | FP8 基座 LoRA 需 kernels-community 算子 | `pip install kernels==0.17.2`; 训练可用; transformers 推理路径仍缺符号 (版本漂移)——**推理走 vLLM 绕开** |
| 13 | vLLM 炸 `max_num_seqs (256) exceeds Mamba cache blocks (110)` | GatedDeltaNet: 每解码序列一块 Mamba 状态缓存, 显存预算装不下 256 并发 | `--max-num-seqs 64` 或提高 utilization |
| 14 | API 输出全是 "We need answer..." 思考前导 | 默认开思维链 | `"chat_template_kwargs":{"enable_thinking":false}` |
| 15 | 训练日志: causal_conv1d / flash-linear-attention 回退参考实现 | aarch64 无预编译轮子 | 慢但正确, 不阻塞; 提速需自编译 (**未做**, 正式训练前评估) |
| 16 | GRPO server 模式训练侧 ImportError vllm | 参数初始化即建 VLLMClient + 权重同步要 PyNcclCommunicator, 纯 HTTP 不够 | **训练容器直接用 vllm 镜像当底座**（同镜像两侧协议匹配）; 往 msswift 装 vllm 会拖它自己的 torch = 毁环境 |
| 17 | pip editable 装 swift 失败 metadata-generation-failed | 构建隔离子进程不继承 `-i` 镜像参数 | **`.pth` 路径注入**（`echo 源码路径 > site-packages/swift-dev.pth`），等效 editable，零构建零网络；但无 console script → 用 `python -m swift.cli.xxx` 或 wrapper 脚本 |
| 18 | rollout 容器连环缺包 (modelscope/datasets/json_repair...) | vllm 镜像只有推理栈 | 按 `requirements/framework.txt` 剔除 cpm_kernels 一次装齐 |
| 19 | GRPO 起训 `ValueError: fp8 quantization method do not support training` | vllm 镜像 transformers 5.17 无 fp8 训练支持 | 训练容器升 **transformers==5.22.2**（rollout 侧不用动） |
| 20 | 权重同步 `addmm_cuda not implemented for Float8` | fp8 base 层 LoRA 天生跟随 base dtype=fp8, peft merge 的 B@A 矩阵乘不支持 fp8 | **FP8FIX**: 运行时跳过 fp8 层 merge/unmerge（vllm LoRA 只需 A/B，不依赖 merge 状态）+ `--lora_dtype bfloat16` |
| 21 | 训练 forward `GET unable to find engine` (conv3d) | vllm 镜像 torch 缺 patch_embed conv3d(3,1152,(2,16,16)) bf16 引擎（两 NGC 镜像同版本号不同构建）; swift 纯文本训练也跑一次 32×32 假图视觉前向（×0 丢弃，为 DDP 兼容） | **VISIONFIX**: 纯文本跳过 dummy 视觉前向（LoRA 只挂语言塔时视觉全冻结，安全） |
| 22 | 上述修完仍 `fused_dropout not implemented for Float8` | 有代码在挂载后把 LoRA 权重转 fp8（幽灵行为，未定位到源头） | **LORAFIX forward 入口自愈**: Linear.forward 前强制 fp8→bf16（Adam 状态在首个 step 才建，时序安全） |
| 23 | reward 恒 0 + frac_reward_zero_std 恒 1（假学习） | qwen3_5 模板 `default_enable_thinking=True`，rollout 思考链被 max_completion 截断答案到不了 | **THINKFIX**: 模板层 `_get_enable_thinking` 强制 False（训练+rollout 一致） |
| 24 | GRPO 加 `--torch_dtype bfloat16` 内存爆 | GRPO 路径会把 fp8 dequant 成 bf16，policy+ref 双份 108G+ 顶爆 | **GRPO 不加 torch_dtype**（保持 fp8 加载，SFT 的 bf16 配方不能照搬）; `--beta 0.0` 砍 ref 模型再省 29G |
| 25 | 监控误杀训练 | `free -g` 读 `free` 列（不含 page cache），模型加载读盘灌缓存把 free 压到个位数 | 守卫必须读 **`available` 列**（$7）；buff/cache 是可回收的 |
| 26 | GRPO reward 恒 0（题简单也 0） | 内置 `accuracy`（MathAccuracy）**只认 `<answer>...</answer>` 标签**（单元测试：裸数字/带文字全 0，带标签才 1.0）; `math`（MathORM）是旧 API 签名不能直接用 | 数据集 prompt 必须带 `<answer>` 格式示例（如 `回答格式示例: <answer>42</answer>`），否则奖励永远 0 |
| 27 | Megatron+vLLM 统一镜像连环缺 TE/apex/cublasmp/onnx/protobuf | NGC PyTorch 与 NGC vLLM 镜像各自只含一半训练/推理依赖 | 只在**相同 NGC 26.10 torch 构建**之间复制 TE/apex 及运行库；pip 用 `--no-deps`，禁止覆盖 torch/vLLM |
| 28 | Megatron GDN 缺 FLA；FLA 0.6.1 又缺 `fla.modules.convolution` | GDN 强制 FLA；新 FLA 模块路径与 Megatron 0.20.0 不兼容 | 固定 `flash-linear-attention==0.4.2` + `fla-core==0.4.2`，不改框架源码 |
| 29 | Qwen3.8 前向 `No dot product attention backend` | head_dim=256：FA2 支持列表不含 sm121；TE cuDNN fused 又要求 head_dim≤128；强制后端会禁用其他后端 | 当前短序列用 `attention_backend=unfused` + `padding_free=false` + full recompute；不要强开已知反向 NaN 的保护路径 |
| 30 | 后续重跑突然 OOM/SIGKILL | 失败 rank 的其他节点训练进程仍驻留，多份模型叠加；rollout 父进程退出也可能留下 EngineCore | 编排器发射前/失败/成功均按精确命令行清理；同时清 vLLM spawn/EngineCore；监视 available |
| 31 | 训练 step 已完成，保存时 NCCL/文件报 `Too many open files` | Docker 默认 nofile 不足，最后表现为 SIGKILL 或 matplotlib import Errno 24 | 容器创建加 `--ulimit nofile=1048576:1048576`，三机发射前检查 soft/hard 都生效 |
| 32 | vLLM rollout TP=3 无法初始化 | Qwen3.8 KV heads=4、GDN key_dim=2048/conv_dim=10240、MLP 17408 等均不能整除 3 | 不绕过结构断言；训练仍 PP3，rollout 改为**单套 TP1 server**；三 rank colocate TP1 会产生三份完整 rollout，不采用 |
| 33 | GRPO 三 rank `EXIT:0`，但首次全量权重同步实际失败 | server fire-and-forget 接口吞掉 vLLM `Parameter.output_dim` reload 异常 | 必须核验 rollout 日志；同基座 LoRA 场景校验全部分片 SHA256 后用运行时 wrapper 走 adapter-only；不能把 EXIT:0 当同步成功 |
| 34 | root 私有 checkpoint 无法 scp，或把 node1 绝对路径用于 node2/3 | 容器 root 保存权限 + 三机 ssh 用户/宿主根目录不同 | 各机统一容器内 `/workspace/learning`；用 `docker exec tar -cf - … | ssh … docker exec -i … tar -xf -` 同步并校验 SHA256 |
| 35 | 连续在线算法测试中，新 rollout 已加载完成但健康检查超时 | 旧服务 8000 尚未完全释放，deploy 参数解析静默 `find_free_port` 改到 8001；训练/监控仍固定 8000 | 启动前等待 8000 确认释放；启动后核对 Uvicorn 实际监听端口，禁止自动换端口造成假等待；不清理未知占用服务 |
| 36 | GKD 3 个 prompt 的 completion 日志出现 9 条 | 当前 `completions.jsonl` 将同一组 3 条重复记录 3 次，`gen_step` 全 0；rollout 日志实际只有 1 次 `/infer/` | 以 rollout 请求和去重后的 prompt/completion 核验真实生成数，不把日志行数当生成次数；不为此修改框架源码 |
| 37 | 实验 conf 改 `--max_completion_length`/`--dynamic_sample` 不生效，rollout 仍是 256/关闭 | 基座 `algo-confs/grpo.conf` 的 EXTRA_ARGS 数组在 source 阶段先展开烧录（256、`dynamic_sample=false`），实验 conf 追加的同名 flag 位置不定 | 实验 conf 必须在 EXTRA_ARGS **重追加**同名 flag（同名参数后值覆盖前值）；冒烟时核验 rollout 日志实际生效值——v1 曾因 256 烧录事故返工 |
| 38 | node1 起 vLLM rollout/生成类评测即 flash-attention 崩溃 | node1 驱动 580.173.02 与 FA 不兼容（node2/3 同版本驱动正常） | 职责固定：node1 只跑训练 rank0；rollout server 与 held-out 评测放 node2，promo/基线评测放 node3 |
| 39 | 发射脚本找不到实验 conf / 后台启动无环境变量 | `run-q38-mg-algo.sh` 要求 `EXP_CONF` 为相对 `$HOME/yw/learning` 的相对路径（按该相对路径 scp 到 node2/3）；后台发射必须 `exec env EXP_CONF=... bash run-q38-mg-algo.sh grpo`，写成 `exec bash env ...` 无效 | conf 路径写相对；env 前置于 bash |
| 40 | 评测节点找不到训练产出的 PEFT adapter | launcher 只同步配置/AUX 文件；训练 checkpoint 产物只落在 rank0 (node1) | 用坑 #34 的 `docker exec tar` 管道把 checkpoint 目录手动同步到评测节点并校验 SHA256（3B v2 的 checkpoint-500 即此法同步到 node2/3） |

## 7. V4-Flash 线档案 (封存, 2026-12-03)

### 7.1 为什么是 ZeRO-3 + LoRA (当时算术)

权重 148.6GB > 单机 121.69GB → 必须切参数本身 → ZeRO-3 分片 ≈49.5GB/节点; LoRA 冻结底座训练状态量极小; 代价: 每步集合通信 ~198GB/节点 → 22GB/s 环网 4-8s/步 → 大梯度累积摊薄。全参路线 bf16 反量化 580GB > 三机 384GB 总量, 直接判死。

### 7.2 P0 首跑失败档案 (死因链, 源码逐级验证)

**结果**: 三台 rank 全部 SIGKILL (内核 OOM), 10 步未出。RSS 曲线: 15GB→110GB→平台期 95-112GB (内核狂逐页, 加载 19it/s 崩到 0.5-1.5it/s), node2 t≈7min 首个被杀。

内核 OOM 铁证 (`journalctl -k`, 三台一致): `total-vm 585-591GB (≈290B×2=580GB 整模型 bf16) / anon-rss 112-119GB (撞 ~118GB 天花板)`。

死因链: ①未传 torch_dtype→swift 强制 bf16 ②finegrained_fp8 quantizer 不主动反量化 ③swift 全包无 `zero.Init` 早期注入→模型在 DS 引擎前**整载** ④GB10 天花板 118GB ⑤即使保住 fp8 (148.6GB) 单台整载也 >121.69GB——**"模型>单机内存"此路线无解**。

### 7.3 Megatron 恢复路径 (备而未用)

官方微调路线 = Megatron 后端 (`megatron sft`): megatron-core≥0.20 + mcore-bridge + 最新 ms-swift; FP4 专家加载自动转 FP8/BF16; LoRA 配方 rank16 alpha32, TP 不支持, PP 可 14+14+15 不均分; **只存 adapter 别合并进 FP8 权重** (delta 舍入抹零), 推理 vLLM 运行时挂载。
探针已过 (12-03): TE 2.20.2 fp8 `_scaled_mm` ✓ / megatron-core 0.20 可装 ✓。3×GB10 适配: EP=3 不可行 (256 专家%3≠0), 可行 = PP=3 每台 14-15 层 fp8 ~95GB/台+heavy recompute。
另注: V4-Flash FP8 导入曾两次尝试, node1 因统一内存墙触发 SBSA 看门狗硬重启一次 (pagecache+构建瞬时超 128GB); nemo-dsv4 镜像与全套脚本已随 12-04 环境清理删除, 恢复需按本节重建。

## 8. 日常操作速查与待办

```bash
# 当前 Qwen3.8 三机 PP=3 主线（训练与既有 V4 推理互斥，先停推理）
~/serve-stop.sh
bash ~/yw/learning/q38-mg-up.sh                  # 三机 q38-mg 容器 + 依赖自检
bash ~/yw/learning/run-q38-mg-sft-smoke.sh        # PP3 SFT 1 step + checkpoint
bash ~/yw/learning/run-q38-mg-grpo-smoke.sh       # PP3 GRPO 2 steps + 单套 TP1 rollout

# 通用 RLHF 冒烟入口（当前仍固定 Qwen3.8 模型/PP 配方）
bash ~/yw/learning/run-q38-mg-algo.sh dpo           # grpo|gkd|dpo|kto|rm
bash ~/yw/learning/run-q38-mg-all-algos.sh          # 五种顺序执行，失败保留证据并继续

# 旧 HF 历史流程不要误当成当前 PP3 主线：
# run-smoke-qwen38.sh / run-sft-grpo-round.sh

# 恢复既有推理线（未修改）
~/serve-1m-pp3.sh
```

待办: ① 正式数据的 Megatron PP3 SFT/RLHF 长训与独立验证集评估（DPO/KTO 按需配置 SFT ref adapter） ② 在不降低当前约 25.9GiB 最低余量保护的前提下评估 rollout 内存下限 ③ 抽离模型配置后才做其他模型实测 ④ V4 线恢复（§7.3）。~~Qwen4-35B-A3B 切换~~: **用户已决定放弃 (12-04), 相关下载/镜像已清理**。

## 9. 文件清单

| 文件 | 作用 |
|---|---|
| `~/yw/learning/Dockerfile.ms-swift`, `train-nodes.sh`, `gen-smoke-data.py` | 共享底座 |
| `~/yw/learning/ms-swift-main/` | swift git-main 源码 (三机) |
| `~/yw/learning/run-smoke-qwen38.sh`, `validate-args.py`, `smoke-data.jsonl` | Qwen3.8 线 |
| `~/yw/learning/logs/q38-*.log`, `output/q38-lora-smoke/v3-*/checkpoint-10` | Qwen3.8 原始数据/checkpoint |
| `~/yw/learning/docker-q38-megatron/Dockerfile`, `q38-mg-up.sh`, `q38-mg-cleanup.py` | 当前 Megatron+vLLM 统一环境与三机容器 |
| `~/yw/learning/q38-mg-{sft,grpo,rollout}.sh`, `run-q38-mg-{sft,grpo}-smoke.sh` | 当前 PP3 SFT/GRPO 可复现启动器 |
| `~/yw/learning/q38-grpo-preloaded.py` | 同基座 LoRA adapter-only 同步的运行时 wrapper（不改框架源码） |
| `~/yw/learning/q38-mg-algo.sh`, `run-q38-mg-algo.sh`, `run-q38-mg-all-algos.sh` | 五种 RLHF 的公共训练/编排/顺序冒烟入口 |
| `~/yw/learning/algo-confs/*.conf`, `q38-{dpo,kto,rm}-smoke.jsonl` | 算法差异配置与最小 DPO/KTO/RM 数据 |
| `~/yw/learning/q38-online-preloaded.py` | GRPO/GKD 共用同基座 adapter-only 同步 wrapper |
| `~/yw/learning/logs/q38-mg-*`, `output/q38-mg-*` | 当前原始日志、资源采样和 checkpoint |
| `/opt/models/Qwen3.8-27B-FP8` | 基座权重 (三机，SHA256 清单一致) |
| `~/yw/learning/night-runner.sh` 等 nemo-*.sh/py | V4 线脚本 (镜像已删, 脚本留档) |