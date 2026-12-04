# 03 · ms-swift 三机训练 (训练环境底座 + V4-Flash 封存线 + Qwen3.8 活跃线)

> **目的**: 训练栈与推理栈完全分离 (msswift 容器), 只动配置层不碰源码。
> **状态 (2026-12-04)**: 两条线——
> **A. V4-Flash 线: 封存** (HF+ZeRO-3 架构性死因见 §7, Megatron 恢复路径备而未用);
> **B. Qwen3.8-27B-FP8 小模型线: 活跃** ✅ LoRA 全流程走通 (训练→checkpoint→vLLM 运行时挂载, 见 §5)。

---

## 选型决策：swift vs Megatron（为什么当前主线是 swift）

**背景**：两条路我们都真实试过，不是纸面对比——swift/HF+ZeRO-3 路线在 V4-Flash 上架构性死亡（§7.2）；Megatron 路线（Megatron-LM main + Megatron-Bridge）经 **11 轮诊断、5 个镜像构建坑**（pypi 屏蔽/bridge 构建隔离/PyYAML RECORD/setup.py 超时/fast_hadamard 需手工编 sm_121）后，死在 FP8 导入的统一内存墙——**触发过一次 SBSA 看门狗硬重启**（§7.3）。小模型线重启时做此正式选型。

**维度对比**（打分以"当前主线目标 = 小模型 LoRA SFT + GRPO"为基准）：

| 维度 | ms-swift (HF 生态) | Megatron (NVIDIA 栈) | 胜方 |
|---|---|---|---|
| 目标模型适配 | 整载假设；27B FP8 量化态 29GB 单机轻松放下 | 为"模型>单机内存"设计；27B 用不上 TP/PP/EP 分片优势 | swift |
| 新模型注册速度 | Qwen 全家 day-0（qwen4_moe 连 PLE 表/FSDP2 都有专门处理） | 跟 NVIDIA 发版节奏，新架构注册滞后需自适配 | swift |
| 本集群实测代价 | 底座镜像 + 3 个增量包，**当天端到端走通** | 25GB 镜像 + 11 轮诊断 + 5 坑，导入阶段仍未跑通 | swift |
| serving 衔接 | PEFT 标准 checkpoint → **vLLM 运行时直接挂载**（§5.3 实测） | 训完是 mcore 权重格式，需 bridge 导出转换——多一道工序就多一处死因风险 | swift |
| RL/GRPO 能力 | 自带 trl GRPO 全栈，与 vLLM rollout 天然衔接 | RL 栈另起炉灶（MegaRL 类），工程量再上一个量级 | swift |
| GB10 统一内存风险 | 训练实测 35GiB/节点 稳定 | 导入瞬时内存（pagecache+构建）曾把 node1 打到看门狗硬重启 | swift |
| 调试成本 | Python 栈报错可读，今天 8 个坑当天全修完 | 报错层级深（桥接层/分布式/算子三层黑盒），11 轮才摸到 model-build 阶段 | swift |
| 大模型全参/极限吞吐 | 模型>单机内存即无解 | PP/TP/EP 全套、参数永久摆位通信量小——**唯一不可替代场景** | **Megatron** |

**结论**：

1. **当前主线选 swift**：8 个维度 7 胜——且不是"应该能跑"，是已当天端到端实测打通（§5）；Megatron 在小模型场景等于"用大炮打蚊子，还得先修炮"。
2. **Megatron 保留唯一不可替代场景**：模型超过单机内存（V4-Flash 290B）或全参大规模训练——即封存线（§7），恢复路径与探针结果已备。
3. **决策可逆成本低**：两线共享全部底座（§1-§4 镜像/容器/网络/数据），切换只发生在命令层，不动集群。

---

## 0. 阅读导航

| 想干什么 | 看 |
|---|---|
| 看选型依据 (swift vs Megatron) | 开头"选型决策"节 |
| 起训练容器、发多机命令、避 CLI 坑 | §1-§4 (共享底座) |
| 跑 Qwen3.8 LoRA 全流程 (训练+服务) | §5 |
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

### 5.2 训练 (三机 DDP)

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

### 5.5 GRPO 全流程 (活跃线, 2026-12-04 ✅)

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
~/serve-stop.sh                                  # 0. 停推理 (内存互斥; Ray 可留)
~/yw/learning/train-nodes.sh up                  # 1. 三机起训练容器
bash ~/yw/learning/run-smoke-qwen38.sh 0/1/2     # 2. Qwen3.8 冒烟 (三台各发)
#   vLLM 服务: §5.3 命令 (训练完挂 LoRA)
~/yw/learning/train-nodes.sh down                # 3. 清场
~/serve-1m-pp3.sh                                # 4. 恢复推理
```

待办: ① GRPO 首跑 (rollout 底座已就位) ② 正式 LoRA SFT + delta-net 算子提速评估 ③ V4 线恢复 (§7.3)。~~Qwen4-35B-A3B 切换~~: **用户已决定放弃 (12-04), 相关下载/镜像已清理**。

## 9. 文件清单

| 文件 | 作用 |
|---|---|
| `~/yw/learning/Dockerfile.ms-swift`, `train-nodes.sh`, `gen-smoke-data.py` | 共享底座 |
| `~/yw/learning/ms-swift-main/` | swift git-main 源码 (三机) |
| `~/yw/learning/run-smoke-qwen38.sh`, `validate-args.py`, `smoke-data.jsonl` | Qwen3.8 线 |
| `~/yw/learning/logs/q38-*.log`, `output/q38-lora-smoke/v3-*/checkpoint-10` | Qwen3.8 原始数据/checkpoint |
| `/opt/models/Qwen3.8-27B-FP8` | 基座权重 (三机) |
| `~/yw/learning/night-runner.sh` 等 nemo-*.sh/py | V4 线脚本 (镜像已删, 脚本留档) |