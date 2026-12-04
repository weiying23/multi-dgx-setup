# 04 · Qwen3.8-27B-FP8 LoRA 全流程 (小模型训练线)

> **目的**: V4-Flash/Megatron 训练线封存后 (见 03), 小模型线承担 LoRA SFT + GRPO。本线用 **Qwen3.8-27B-FP8** (本地已有, 零下载) 跑通 "训练 → checkpoint → vLLM 运行时挂 LoRA 服务" 的完整闭环。
> **状态 (2026-12-04)**: ✅ **全流程已走通**——三机 DDP LoRA 冒烟 10/10 步 + vLLM 起服 240s + 基座/LoRA 双模型 OpenAI API 出话正确。GRPO rollout 底座 (vLLM) 同步就位。

---

## 1. 为什么是 Qwen3.8-27B-FP8

| 候选 | 结论 |
|---|---|
| Qwen4-35B-A3B (新发布) | swift main 已注册 qwen4_moe, 但需 transformers>=5.26 (阿里源未上) + 60GB 下载 ~9h (出口限速 ~2MB/s); 当天不可跑 |
| Qwen3.8-27B-FP8 (**选用**) | 本地已有 29GB; swift 支持表 ✔ 可训练; transformers 5.22.2 满足 >=5.2.0; 零依赖缺口 |
| 各家量化版 (W4A8/AWQ/GPTQ) | Qwen3.8-27B 官方无; Qwen4-35B 只有 GGUF/MLX/NVFP4 (进不了训练栈)。FP8 就是最小可用版本 |

架构注意: `model_type=qwen3_5`, **Qwen3_5ForConditionalGeneration (VLM, vision+video)**, 混合 Gated DeltaNet 线性注意力。纯文本训练完全可用 (vision 分支冻结)。

## 2. 环境 (相对 msswift:latest 基础镜像的增量)

```bash
# 三机各执行一次 (容器内):
pip install -e /workspace/learning/ms-swift-main --no-deps   # swift git-main (含最新注册表; 版本串仍显示 4.7.0.dev0)
pip install "qwen_vl_utils>=0.0.14"                          # 硬依赖! (见 §6 坑1)
pip install kernels==0.17.2                                  # peft FP8 LoRA 前向算子 (坑3)
```

swift git-main 源码放 `~/yw/learning/ms-swift-main` (三机同步), 容器内路径 `/workspace/learning/ms-swift-main` (train-nodes.sh 已挂载)。
**decord 不装**: 阿里源无 aarch64 轮子, 纯文本训练不需要。

## 3. 全流程命令

### 3.1 三机 LoRA 训练 (冒烟 10 步)

`~/yw/learning/run-smoke-qwen38.sh` (在 node1 执行, 自动路由三机):

```bash
swift sft \
  --model /opt/models/Qwen3.8-27B-FP8 \
  --tuner_type lora \              # 注意: 新版参数名 (旧 --train_type 会被严格校验直接拒!)
  --lora_rank 8 --lora_alpha 32 \
  --torch_dtype bfloat16 \         # 权重实际保持 FP8 (29GB), 非 54GB bf16
  --dataset /workspace/learning/smoke-data.jsonl \
  --max_steps 10 --per_device_train_batch_size 1 --max_length 1024 \
  --learning_rate 1e-4 --logging_steps 1 --save_steps 10 \
  --output_dir /workspace/learning/output/q38-lora-smoke
# 多机靠环境变量: NNODES=3 NODE_RANK=<0/1/2> NPROC_PER_NODE=1 (MASTER 由容器注入)
```

**实测 (2026-12-04)**: 10/10 步, loss 0.132→0.005, token_acc 1.0; **6.4 s/步** (三机 DDP, 单机 20 s/步); **35 GiB/节点** 稳定; checkpoint `output/q38-lora-smoke/v3-*/checkpoint-10`。

内存模型: 训练时模型在显存里保持 **FP8 量化态 (29GB)** 而非 bf16——peft LoRA 直接挂在量化层上, 靠 kernels 算子前向。单机 (121.7GB 池) 只占 1/4。

### 3.2 vLLM 服务 (基座 + 运行时 LoRA)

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

**实测**: 起服 240s; 两个模型同时在线 (`q38-test`=基座, `smoke`=LoRA); 算术/代码题均答对 (1924×509→979316)。
**vLLM 26.10 原生支持 Qwen3_5ForConditionalGeneration** (registry 实测), FP8 走 vLLM 自家算子, 完全绕开 transformers 的 kernels 依赖。

调用 (关思维链):

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"smoke","messages":[{"role":"user","content":"..."}],
       "max_tokens":200,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 4. 全流程验收判据 (已全部通过)

1. 三机训练 loss 收敛 + checkpoint 文件落盘 (adapter_model.safetensors)
2. vLLM /health 通过, 基座与 LoRA 两个 model name 都能出话
3. 训练过的格式约束生效 (只输出数字/代码类指令)
4. 显存水位: 训练 35GiB/节点; 服务 42GB 预算 (utilization 0.35)

## 5. GRPO 衔接 (下一步)

- rollout 底座 = 本文档 §3.2 的 vLLM 服务 (同一容器, sw GRPO 外挂)
- msswift 镜像内无 vllm, GRPO 走 "vLLM server + swift rl" 分离部署
- 奖励函数/数据集另定; 训练侧参数不动 (铁律 3)

## 6. 今日踩坑清单 (全部实测, 复现手册价值所在)

| # | 现象 | 死因 | 解法 |
|---|---|---|---|
| 1 | swift 启动即 `ValueError: remaining_argv` | 新版参数改名: `--train_type`→`--tuner_type`, 且严格校验零容错 | 用 `parse_args(SftArguments, argv)` 预验证全部参数再发射 |
| 2 | `PackageNotFoundError: qwen_vl_utils` | 支持表 requires 列是**硬**依赖, import 时 transformers require_version 直接炸 | `pip install "qwen_vl_utils>=0.0.14"` (阿里源有) |
| 3 | peft 前向 `finegrained-fp8 kernel unavailable` | FP8 基座 + LoRA 需要 kernels-community 算子 | `pip install kernels==0.17.2`; **训练可用**; transformers 推理路径仍报缺符号 (版本漂移), **推理走 vLLM 绕开** |
| 4 | vLLM 起服炸 `max_num_seqs (256) exceeds Mamba cache blocks (110)` | GatedDeltaNet 混合架构: 每解码序列一块 Mamba 状态缓存, 显存预算不够 256 并发 | `--max-num-seqs 64` (或加显存占比) |
| 5 | API 输出全是 "We need answer..." 思考前导 | 模型默认开思维链 | 请求加 `"chat_template_kwargs":{"enable_thinking":false}` |
| 6 | 训练日志: causal_conv1d / flash-linear-attention 缺失回退参考实现 | aarch64 无预编译轮子 | 不阻塞 (慢但正确); 提速需自编译, **未做** (正式训练前再评估) |
| 7 | 全网下载只有 ~0.7-2MB/s | **clash-verge TUN 透明代理把出口限到 ~2MB/s**; 关掉后 ModelScope 16 并发 1.8MB/s (线路本身也慢) | 大下载前查 `ps aux \| grep clash`; `kill <pid>` |
| 8 | `--load_data` 不存在 / `--infer_backend pt` 弃用 | 新版改名 | `--val_dataset` / `--infer_backend transformers` |

## 7. 文件清单

| 文件 | 作用 |
|---|---|
| `~/yw/learning/run-smoke-qwen38.sh` | 三机 LoRA 冒烟发射器 (rank 路由) |
| `~/yw/learning/smoke-data.jsonl` | 400 条冒烟数据 (messages 格式) |
| `~/yw/learning/validate-args.py` | swift 参数预验证器 (防坑 1) |
| `~/yw/learning/logs/q38-*.log` | 全部运行日志 (原始数据) |
| `~/yw/learning/output/q38-lora-smoke/v3-*/checkpoint-10` | 冒烟 checkpoint |
| `/opt/models/Qwen3.8-27B-FP8` | 基座权重 (三机各一份, 环网 tar 管道分发) |

## 8. 后续待办

- [ ] GRPO 首跑 (rollout 底座已就位)
- [ ] 正式 LoRA SFT: 评估 causal_conv1d/fla 自编译提速 (当前 delta-net 走参考实现)
- [ ] Qwen4-35B-A3B 切换: 等下载完成 + transformers 5.26 上镜像源; 届时对比两模型同流程指标
- [ ] V4-Flash 训练线状态见 03 (封存, 恢复路径已备)