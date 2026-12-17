# 通用 BF16 IPC 定向测试记录

日期：2026-12-17（容器日志时区可能显示为次日）。

## veRL：142 passed

在 `q38-mg` 容器的现有环境中执行：

```bash
cd /workspace/learning/pp3-single-opt/verl
../.venv/bin/python -m pytest -q \
  tests/workers/rollout/test_zero_centered_rms_norm_on_cpu.py \
  tests/workers/rollout/test_megatron_ipc_common_on_cpu.py \
  tests/workers/rollout/test_megatron_ipc_loader_on_cpu.py \
  tests/workers/engine/megatron/test_base_share_on_cpu.py \
  tests/workers/engine/megatron/test_qkv_contiguous_on_cpu.py \
  tests/workers/engine/megatron/test_qkv_checkpoint_layout_on_cpu.py \
  tests/workers/engine/megatron/test_dist_checkpointing_metadata_on_cpu.py \
  tests/workers/config/test_megatron_base_rollout_config_on_cpu.py \
  tests/workers/config/test_rollout_config_on_cpu.py \
  tests/workers/rollout/test_vllm_cli_args_on_cpu.py \
  tests/utils/ckpt/test_megatron_checkpoint_manager_on_cpu.py
```

结果：**142 passed**。完整输出见 `q38-27b-bf16-ipc-final-tests.log`。

覆盖：

- GDN 四段连续 view 的 mapper/packing 和 storage identity；
- IPC v1 兼容、v2 transform/capability、失败前不修改 meta 参数；
- raw zero-centered norm 的 FP32 `raw + 1`，包含 `raw=2^-8` 回归样例；
- 真实 vLLM `RMSNormGated` 经 IPC binder 绑定后的 CPU 数值；
- raw 参数 bitwise 不变，无持久 norm 转换副本；
- 有 transform 时禁用会绕过该语义的 fused GDN decode；无 transform 保持原路径；
- QKV forward/backward、rollout 配置和 vLLM CLI 回归；
- 非首 PP rank 通过 vLLM 通用 tower 元数据跳过视觉基座，PP0 保留 tower；
- 非首 PP rank 跳过未使用的输入 embedding，保留末段 `ParallelLMHead`；
- tied embedding/output head 保留两个 vLLM 别名，并从末段 output storage 导出 Bridge canonical embedding view；
- meta `FusedMMInputNorm` 按 processor 配置重建为正确 FP32 buffer；
- meta rotary cache 恢复构造时 dtype，并与原生 CPU 初始化逐值一致；
- resume 从 `global_step_N` 根目录解析 `actor/ckpt_contents.json`，QKV layout 不一致仍 fail-closed；
- 节点本地 DCP 仅复制 common metadata，tensor shard 仍由各 rank 本地加载，metadata 缺失时 fail-closed。

## Megatron Core：1 passed（真实 GDN / CUDA）

```bash
cd /workspace/learning/Megatron-LM
UV_PROJECT_ENVIRONMENT=/workspace/learning/pp3-single-opt/.venv \
  uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node 1 \
  -m pytest -q --confcutdir=/workspace/learning/Megatron-LM/tests/unit_tests/ssm \
  tests/unit_tests/ssm/test_gated_delta_net.py::test_gate_parameter_dtypes_survive_float16_module
```

结果：**1 passed**。显式 BF16 配置下，真实 GDN 初始化及 `Float16Module` 包装后，普通投影和 `dt_bias` 为 BF16，`A_log` 保持 FP32，两者数值逐位不变。

## Megatron-Bridge：8 passed

```bash
cd /workspace/learning/Megatron-Bridge
UV_PROJECT_ENVIRONMENT=/workspace/learning/pp3-single-opt/.venv \
  uv run --no-sync python -m pytest -q \
  tests/unit_tests/models/test_local_conversion_params.py
```

结果：**8 passed**。

覆盖 GDN view 的名称、shape、stride、offset、完整无缝覆盖、唯一行 ID、共享 storage，以及 norm transform 声明、raw bitwise 不变和 TP2 fail-closed。

## 初始化转换路径的静态证据

- `HFPreTrained.state` 使用 `SafeTensorsStateSource`，不是完整 HF 模型实例。
- `StateDict` 单键访问只调用 `load_tensors([key])`。
- `load_weights_hf_to_megatron()` 按 conversion task 读取、转换并写入本地 Megatron 参数。
- 因此当前代码路径不是“完整 FP8 HF 模型 + 完整 BF16 Megatron 模型”同时常驻；仍存在逐 task 的源 tensor、转换临时值、小型缓存和 allocator 峰值，必须由真实整节点时间序列验收。

## 尚未由这些测试证明

- 27B 真实 CUDA IPC identity、生成、非零训练、adapter 热更新、checkpoint/resume；
- Qwen2 新通用 binder 的真实三节点回归；
- 27B 初始化及训推整节点峰值；
- TP>1、MoE、FP8 运行时共享；这些路径当前 fail-closed。

真实探针结果单独记录，不能用上述 CPU 测试替代。
