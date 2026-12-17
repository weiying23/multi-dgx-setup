# Qwen3.8-27B PP3/TP1 单基座 CUDA IPC 端到端验收记录

日期：2026-12-17（run 名使用宿主编码，容器日志时区可能显示为次日）。

## 结论

27B 的真实单基座生成、非零 LoRA 训练、adapter-only 热更新、checkpoint 保存、新进程 resume/rebind 和固定 greedy 均已跑通。Megatron 持有唯一 BF16 基座，vLLM 通过同节点 CUDA IPC 绑定；`param_offload=false`、`optimizer_offload=false`，未 merge LoRA。27B 使用 PIECEWISE CUDA Graph，未启用 FULL CUDA Graph；未使用 GSM8K/MATH-500。

## 真实运行

| 用途 | run | 结果 |
|---|---|---|
| 两步训练、adapter 热更新、checkpoint | `q38-27b-bf16-ipc-single-base-probe12-20261216-204246` | exit 0，完成 2/2 步并保存 `global_step_2` |
| 新进程 checkpoint/resume | `q38-27b-bf16-ipc-single-base-resume8-20261216-213942` | exit 0，从 step 2 恢复并完成 step 3 |
| 固定 greedy | `q38-27b-bf16-ipc-single-base-greedy-20261216-215613` | exit 0，64-token 上限，单步 64.77 秒 |
| 同权重 BF16 精度对照（原生独立加载） | `q38-27b-precision-bf16-native-20261217-e` | exit 0，独立 vLLM 加载 `/opt/models/Qwen3.8-27B-BF16-DEQUANT`，1 step |
| 同权重 BF16 精度对照（单基座共享） | `q38-27b-precision-bf16-shared-20261217-e` | exit 0，同目录 BF16，Megatron + CUDA IPC，1 step |
| Qwen2.5-3B shared-base 回归 | `q25-3b-post27b-ipc-regression6-20261216-221732` | exit 0，真实生成及一步训练，14.03 秒 |

### 单基座、storage identity 和无第二次基座加载

- 三个 PP rank 均有 `MEGATRON_META_BASE_BOUND`，且 `copied_base_bytes=0`。
- probe12 有 18 条 `MEGATRON_BASE_AUDIT_OK`，覆盖三个 rank 的同步前、同步后及结束阶段；resume8 有 12 条。
- 三 rank 的 vLLM `Model loading took` 均约 0.17 GiB；没有第二次 27B BF16 基座加载的量级。
- checkpoint manifest 指向 PEFT adapter、optimizer、extra/RNG；HF 目录为 131 MiB，adapter 文件为 116,877,688 字节，没有完整基座文件。
- 初始 adapter SHA256 为 `629d853f8049f3beb7aa23e33ec863db700cb8e2156f98f60b49cfeb32e19261`，`global_step_2` adapter SHA256 为 `314a111e4f38ef4b723aa79afe5ba4c0fb8002961d658f325560a1d7504325bb`，确认训练更新了 adapter。

### 非零训练和 adapter-only 同步

- step 1：`actor/grad_norm=0.19980807602405548`，组内 reward min/max 为 0/1，耗时 720.76 秒。
- step 2：同组 reward 全 1，`grad_norm=0`，属于 GRPO 组内无 advantage 的预期结果，不计作非零训练证据。
- resume 后 step 3：`actor/grad_norm=0.1871737241744995`，reward min/max 为 0/1，耗时 803.26 秒。
- 两轮训练均执行 LoRA 删除/重建和 adapter 同步；同步后的共享基座 identity 审计通过。

### checkpoint / 新进程 resume

resume8 日志明确记录：

- `Resuming from .../global_step_2, setting global step to 2`；
- 三个 rank 均 `Loaded PEFT adapter checkpoint`；
- 三个 rank 均 `Loaded optimizer checkpoint`；
- 新进程重新完成三 rank IPC bind，之后完成 step 3 并 exit 0。

本环境三节点使用节点本地 checkpoint 目录，而 DCP 全局读计划可能读取其他 rank 的 shard。因此 resume 前将 `global_step_2` 的完整 adapter/optimizer/extra/RNG 与 metadata 合并并同步到三节点，合并后为 810 MiB。此操作不包含也不复制任何基座。通用 loader 仅补充 rank 0 common metadata 的广播；layout 缺失、不一致或 metadata 读取失败仍 fail-closed。

### 固定 greedy

`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`。同组三个输出长度均为 107 字符，逐字一致，SHA256 均为：

`a1ee0386347c813a5f82bad4511a6777dd298146952b2122af43a7870792ddce`

结果归档：`q38-27b-bf16-ipc-single-base-greedy-20261216-215613-rollout/1.jsonl`。由于 64-token 截断，该组 reward 为 0；这里验收的是固定 greedy 生成与确定性，不把 reward 作为数值对照。

### 同权重 BF16 精度对照

两臂使用同一份 BF16 目录 `/opt/models/Qwen3.8-27B-BF16-DEQUANT`：由 `/opt/models/Qwen3.8-27B-FP8` 经 Bridge `dequantize_fp8_scale_inv` 对 407 个 `float8_e4m3` 权重复用 128×128 scale 反量化得到，输出 1199 个 BF16 张量、0 个 scale 键，config 移除 `quantization_config` 并设 `dtype=bfloat16`，三节点同步。固定配置为 PP3/TP1/DP1、KV 512 MiB/rank、`NCCL_MIN/MAX_NCHANNELS=1`、eager、greedy、64 tokens、3 条输出、seed 42、1 step、不保存 checkpoint、frozen unmerged LoRA、param/optimizer offload 关闭。

两臂唯一主动差异为 `SHARE_MEGATRON_BASE`：

| 臂 | run | load_format | QKV layout | 结果 |
|---|---|---|---|---:|
| 原生独立加载 | `q38-27b-precision-bf16-native-20261217-e` | `auto` | `gqa_interleaved` | exit 0 |
| 单基座共享 | `q38-27b-precision-bf16-shared-20261217-e` | `megatron_ipc` | `projection_contiguous` | exit 0 |

关键实测指标：

| 指标 | 原生臂 | 共享臂 |
|---|---:|---:|
| `global_seqlen` | 438 | 438 |
| `response_length/mean,max` | 64.0 / 64.0 | 64.0 / 64.0 |
| `rollout_corr/training_ppl` | 1.0108892917633057 | 1.0108892917633057 |
| `rollout_corr/training_log_ppl` | 0.010830424726009369 | 0.010830424726009369 |
| `rollout_corr/rollout_log_ppl` | 0.0918814167380333 | 0.09179327636957169 |
| `training/rollout_logprobs_diff_max` | 0.9347905516624451 | 0.9360480308532715 |
| `training/rollout_logprobs_diff_mean` | 0.08105098456144333 | 0.08096284419298172 |
| `actor/entropy` | 0.0 | 0.0 |

结论：actor 侧对生成 token 重算的指标逐位相同（`training_ppl`、`training_log_ppl` 完全相同，长度与 `global_seqlen` 一致），可判定两臂 greedy 生成 token 序列一致；两臂 actor 的 QKV layout 不同但训练侧数值逐位相同，说明 layout 只改变存储排列。vLLM 侧 `rollout_log_ppl` 差约 `8.8e-5`，两臂 rollout-vs-training 偏差幅度相同，属于不同权重布局下内核归约顺序的数值噪声。本轮未设置 `ROLLOUT_DATA_DIR`，没有文本 SHA 直接对照，token 一致性由 actor 侧聚合指标逐位相同推出。完整 3B/27B 精度数据与边界见 `results/PRECISION_PARITY_3B_27B.md`。

## 三节点整节点内存

以下为 `/proc/meminfo` 的 `MemTotal-MemAvailable` 采样峰值，不是仅进程 RSS，也不是 phase 级理论估算。

| 运行 | node1 峰值 | node2 峰值 | node3 峰值 | 同时刻合计峰值 |
|---|---:|---:|---:|---:|
| probe12 两步训练+保存 | 46.004 GiB | 38.371 GiB | 43.639 GiB | 128.014 GiB |
| resume8 新进程恢复+step 3 | 48.528 GiB | 35.503 GiB | 48.443 GiB | 129.568 GiB |
| greedy | 47.561 GiB | 35.140 GiB | 40.347 GiB | 121.576 GiB |

三次运行中各节点观测最大值分别为 **48.528 / 38.371 / 48.443 GiB**，均低于 128 GiB。

## 回归测试

- veRL 最终定向测试：**142 passed**，见 `q38-27b-bf16-ipc-final-tests.log`。
- Megatron Bridge：**8 passed**（此前通用 IPC mapping 回归）。
- Megatron Core 真实 GDN/CUDA：**1 passed**（此前混合精度回归）。
- 新增 tied PP 修复后，Qwen2.5-3B shared-base 真实 CUDA 回归 exit 0；三个 rank 均 `copied_base_bytes=0`。

## 边界说明

- 固定 greedy 验收包含同组三次输出的逐字一致性；双基座同权重 BF16 数值 parity 已由 `q38-27b-precision-bf16-{native,shared}-20261217-e` 完成（见“同权重 BF16 精度对照”），但该轮未落盘文本 SHA，token 一致性由 actor 侧重算指标逐位相同推出；不据此声称性能优于双基座。
- `_version` 和 storage identity 审计能发现参数替换及已跟踪的原地写，但不是所有原生 CUDA 异步原地写的绝对数学证明。
- 内存数据是 2 秒间隔的整节点采样峰值，不是严格初始/运行阶段切分后的逐算子峰值。
- 3B 短回归组内 reward 全 0，因此该步梯度为 0；27B 的非零训练证据来自上述 step 1 和 resume step 3。
