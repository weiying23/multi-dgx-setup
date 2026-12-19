# Qwen3.5-122B-A10B MoE 三机共享基座接入与踩坑（2026-12-18）

本文记录在已验证的 3×DGX Spark（每节点 128 GB 统一内存，约 121.69 GiB 可见）3B/27B 优化栈之上，为 `Qwen3.5-122B-A10B`（MoE，48 层，12×（3 GDN + 1 gated attention），256 experts top-8 + 1 shared，BF16）新增的隔离路径、冒烟结果、回归结果和踩坑。3B/27B 已验证启动脚本及代码路径保持不变；所有 122B 新行为都放在独立 launcher / opt-in env / MoE 专用分支中。

> 前置背景、3B/27B 正式口径与通用 IPC 架构见 [04-verl三机适配与新模型接入踩坑.md](04-verl三机适配与新模型接入踩坑.md)。
> 原始运行日志、完整 `memory-detail.jsonl` 和失败现场保留在实验根目录 `/home/shanhaizhibian/yw/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/`；归档目录只放源码快照、脚本、分析/机器可读结果与摘要，不放大型日志或模型权重。

## 1. 结论摘要

- 模型：统一 VLM `Qwen3_5MoeForConditionalGeneration`（`model_type=qwen3_5_moe`），BF16 总参数 122B / 激活约 10B；HF 48 层 = 36 GDN + 12 full attention；MTP 1 层但禁用。
- 权重：官方 BF16 config + FP8 权重经独立脚本反量化到三节点各自的 `/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT`；53 个文件 sha256 三节点完全一致，`dequant.exit-code=0`；全部 38,717 tensors 为 BF16、无 scale、保留 MTP 权重但配置关闭 MTP。
- PP3 布局：`Et*16|t*16|t*16L`（按 legacy HF block 计数，Bridge 将每个 `t` 展开为两个 hybrid 位置，共 96 个位置：`GEGEGE*E` ×12，`mtp_num_layers=None`），三节点每 stage 参数量 41,414,077,168 / 40,199,947,264 / 40,962,789,376。
- 共享基座：MoE 专家权重必须保持 vLLM 端为 Megatron 连续 backing tensor 的零拷贝借出视图。新增 opt-in `VERL_CONTIGUOUS_MOE_EXPERTS=1` 预加载整合 hook（每 stage 32 个 MoE module / 8192 个专家 / 77,309,411,328 B），以及 canonical per-expert → fused `w13_weight`/`w2_weight` 零拷贝 binder；三 rank 实测 `copied_base_bytes=0`。
- vLLM MoE 后端：122B unquantized 路径强制 `moe_backend=triton`，避免 FlashInfer CUTLASS 自动后端在加载后执行 `swap_w13_to_w31()` 拷贝每 stage 约 48 GB；Triton 路径 `Using TRITON Unquantized MoE LoRA backend` + `Using TritonExperts MoE backend`，零拷贝。
- LoRA：rank 8 / alpha 32，冻结基座、未合并；122B 目标仅 attention/GDN 投影（`*language_model*linear_qkv`、`*language_model*linear_proj`、`*language_model*in_proj`、`*language_model*out_proj`），不挂 routed-expert LoRA，不使用 `moe_single_grouped_weight=True`。
- 有界冒烟：**smoke3 通过**（`render.exit-code=0` 且 `exit-code=0`；无 `Worker proc ... died unexpectedly`；无 Traceback/ERROR）；3 节点共同完成 rollout（128 token cap）、compute_log_prob、update_actor、LoRA adapter sync 与 vLLM base storage audit。smoke1（旧+新内存翻倍 OOM）和 smoke2（`gpu_memory_utilization=0.30` 初始 free memory 校验失败）均保留为失败现场且目录未复用。
- 回归：**PASS**。用新 run 名复跑 27B 自然响应 teacher-forcing A 组（4 臂×3 = 12 runs，全部 `render.exit-code=0`/`exit-code=0`，0 ERROR/Traceback/worker death；N3−S worst macro mean `0.00150600 ≤ 0.00156133`、worst p95 `0.00605815 ≤ 0.00618767`、signed 95% CI `[-6.50e-5, 2.86e-5]` 含 0，`acceptance.passed=true`）与 3B B 组 aligned native/shared main pair（各 3.0 min，72 条训练 dump 与 9 条 parity 记录逐字段/逐位一致，`all_exact=true`）；CPU 4 套件 30 passed。详见第 6 节与 `results/qwen35_122b_bringup_20261218/regression/REGRESSION_SUMMARY.md`。
- 已知边界：冒烟单 prompt 抽到全 0 reward/advantage，`actor/pg_loss=0`、`actor/grad_norm=0`；完整 forward/backward/update_actor 与 adapter sync 已跑通，但“非零梯度 LoRA 更新幅度”和外部导出 adapter 的完整激活仍需后续用 reward-variance fixture 验证。`use_remove_padding=true` 在本次 1-step 冒烟中跑通（官方示例为 `remove_padding=false`/BSHD），更广泛序列/长度组合未验证；MTP 关闭；122B 保存/恢复（resume/rebind）未验证，按约定不阻塞本阶段。

## 2. 模型/权重事实与物理内存预算

### 2.1 结构细节（易错点）

- HF `config.json` 没有显式 `attention_output_gate` 字段，但 BF16 config 中 `attn_output_gate=True`，需要按实际 `text_config` 读取。
- `rope_parameters`：`mrope_interleaved=True`、`mrope_section=[11,11,10]`、`partial_rotary_factor=0.25`。
- vision：27 层 encoder，hidden 1152，`deepstack_visual_indexes=[]`。
- 48 个 HF 文本层 = 12 组 `(3 GDN + 1 full attention)`；Bridge 的 hybrid 位置计数会把一个 legacy HF layer 展开为两个 hybrid position；PP3 launcher 使用 `pipeline_model_parallel_layout=Et*16|t*16|t*16L`；finalize 后 preflight 确认 `mtp_num_layers=None`，无 MTP 残留字段。
- GDN：value heads 64、key heads 16、key/value head_dim 128、conv kernel 4。真实 122B vLLM 日志使用 FlashInfer GDN prefill kernel（`head_k_dim=128`）与 `GDN decode kernel: cuda`，并额外 warmup `model_type=qwen3_5_moe_text` 的 GDN Triton kernel；tiny preflight 因 K=V=32 会 fallback 到 Triton decode，这属于 tiny 维度差异，不要误判为真实模型问题。

### 2.2 BF16 反量化与三机一致性

- 官方 BF16 config 来自 ModelScope；BF16 repo commit `dc4d348443bc740c68e2d77492492c11606384d5`，FP8 repo commit `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`。
- 独立脚本：`diagnostics/dequant_qwen35_122b_fp8_to_bf16.py`（实验根目录同文件；按 39 个 shard 反量化，37,939 个 FP8 tensor 转 BF16、丢弃 scale；38,717 keys；输出约 250,178,398,680 B；每节点约 168.8 s）。
- 三节点各自独立执行，`dequant.exit-code=0`；53 个文件（含 safetensors、config、tokenizer 等）三节点 sha256 完全一致（`bf16_dequant.sha256`、`bf16_dequant.node2.sha256`、`bf16_dequant.node3.sha256`、`ALL_NODES_VERIFIED`）；模型路径 `/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT` 成为公共只读基座。

### 2.3 122B 三机内存预算（实测/估算）

| 项目 | 约值 | 说明 |
|---|---:|---|
| 每 stage BF16 参数 | 40.2B / 41.4B / 40.96B → 名义 BF16 权重约 77.2 GB/stage | 全部参数 + 预留后 device used 95.6–101.6 GB（121.69 GiB 卡） |
| 专家连续 backing | 77,309,411,328 B / node | 32 modules × 8192 experts |
| actor 初始化后 device used | 95.6–101.6 GB | `After offload ... memory allocated ~77 GB, reserved ~78 GB` |
| vLLM 额外加载 | 0.71 GiB / rank | `VLLM load weights ... 0.71 GiB in 6.0–6.3 s`（LoRA/MoE buffers，基座零拷贝） |
| 显式 KV | 0.5 GiB / rank | `kv_cache_memory=536870912`；GPU KV cache 7,936 tokens，max concurrency 7.75×@1024 |
| 冒烟峰值（节点 used） | node1 108.95 GiB / node2 101.31 / node3 102.66 | 2 s 监控；三节点合计峰值 312.92 GiB @21:37:34；最紧 node1 仅 12.73 GiB available |

## 3. 关键实现与代码地图

| 文件 | 变更 |
|---|---|
| `verl/verl/workers/engine/megatron/utils/moe_storage.py`（新增） | 共享/连续专家 backing 工具：把 Megatron grouped MoE 的 per-expert 参数按 expert 顺序重整为每 module 一段连续 storage；保留 Parameter 对象/外部 view 身份；提供 `preserve_values=False` 预加载丢弃式重分配。 |
| `verl/verl/workers/engine/megatron/utils/megatron_utils.py` | 仅在 `VERL_CONTIGUOUS_MOE_EXPERTS=1` 时注册 pre-wrap hook（PEFT hooks 后、DDP/HF load 前）；找不到 grouped modules 时显式报错；hook 调用 `consolidate_moe_expert_storage(models, preserve_values=False)`，随后 `gc.collect()`、`torch.cuda.synchronize()`、`torch.cuda.empty_cache()`，再分配连续 backing。 |
| `verl/verl/workers/rollout/vllm/utils/megatron_ipc_common.py` | 新增 canonical MoE per-expert 目标解析与 3D packed-view 零拷贝 binder；绕过通用 `packed_modules_mapping`，直接把 `linear_fc1.weight{N}`/`linear_fc2.weight{N}` 映射到 fused `w13_weight`/`w2_weight`（gate-first/up-second、expert 顺序一致），并校验 storage 连续性、stride/offset/形状。 |
| `verl/verl/workers/rollout/vllm/utils/megatron_ipc_loader.py` | post-load 完整性检查从仅 data_ptr 改为比较 `(data_ptr, storage_ptr, shape, stride, storage_offset)`，同时忽略 vLLM `replace_parameter()` 重置的 `_version`（audit 仍记录 version）；保持 base 为零拷贝借出。 |
| `verl/tests/workers/engine/megatron/test_moe_storage_on_cpu.py`（新增） | CPU 单测：连续化、Parameter/view 身份保持、`preserve_values=False` 丢弃模式、异常输入。 |
| `verl/tests/workers/rollout/test_megatron_ipc_common_on_cpu.py` | 追加 MoE 3D packing/重排/gate-first-up-second/stride/storage 不相交拒绝等 CPU 单测。 |
| `scripts/run_q35_122b_a10b_bf16_ipc.sh`（新增） | 隔离 122B 启动器；默认 `ADAPTER=""`→`adapter_path=null`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`MAX_RESPONSE_LENGTH=128`、`FILTER_GROUPS=false`、`ENFORCE_EAGER=true`、`KV_CACHE_BYTES=536870912`、`GPU_MEMORY_UTILIZATION=0.20`、`MOE_BACKEND=triton`、`VERL_CONTIGUOUS_MOE_EXPERTS=1`、全 recompute、micro-batch 1。 |
| `scripts/run_q35_122b_bounded_smoke.sh`（新增） | detached 冒烟包装：记录 render/exit-code、命令、三节点宿主/容器 env、2 s 内存监控、smoke log；`render.command.txt` 包含 `-e PRINT_ONLY=1`；不覆盖失败目录。 |
| `scripts/run_122b_regression_checks.sh`（新增） | 独立回归 runner：调用未修改的 precision closure `run_job.sh`/`run_job_3b.sh`，使用新 run 名跑 27B TF2 4 臂×3 与 3B B main native/shared 对（analyzer/compare 使用容器 `.venv/bin/python`）。 |
| `scripts/run_122b_regression_phaseB.sh`（新增） | 独立 phase-B runner：在 A 组完成后用新 run 名跑 3B B main native/shared 对并用容器 python compare（attempt-1 wrapper analyzer 环境失败后的续跑脚本）。 |

所有 MoE 改动都通过新增文件、env 开关或 MoE 专用分支隔离；3B/27B 正式 launcher 未改动。

## 4. 关键踩坑（按发现顺序）

### 4.1 专家权重初始分散 + 不能在 122B 上复制改连续（smoke1 OOM）

- 问题：Megatron grouped MoE 在模型构建后是每个专家单独 Parameter 分散分配；vLLM FusedMoE 要求每个 module 的 `w13_weight`/`w2_weight` 是 single contiguous 3D tensor。若不整理，binder 只能拷贝（每 stage 约 77 GB），违背零拷贝共享基座；若在模型已分配后再“旧→新”复制整理，122B 每节点同时触碰旧+新约 150–166 GB，超过 128 GB 统一内存。
- 现场：smoke1（`q35-122b-a10b-bf16-ipc-smoke1-20261218-212014`）`render.exit-code=0` 但 `exit-code=1`；node2/node3 Ray OOM kill（`Memory usage 129748803584B exceeded threshold of 129354596352B (99.0% of 130661203968B limit)`），worker 在 hook 未完成时死亡；失败目录原样保留不复用。
- 解决：利用 pre-wrap hook 在 `bridge.load_hf_weights()` **之前**执行；`consolidate_moe_expert_storage(models, preserve_values=False)` 直接丢弃尚未装载值的分散参数 storage（保留 Parameter 身份与外部引用），`gc.collect()` + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()`，随后只分配连续 backing，由后续 HF loader 把权重写进对应 views。`preserve_values=True` 默认路径仅保留给测试/已加载场景，122B pre-wrap 明确使用 `False`。
- 实测：hook 输出 `MOE_CONTIGUOUS_EXPERT_STORAGE modules=32 experts=8192 bytes=77309411328`；分配过程节点 used 维持 ~95–102 GB，没有再触发旧+新翻倍。

### 4.2 vLLM `gpu_memory_utilization=0.30` 在共享基座驻留时仍会先卡住（smoke2）

- 现象：共享基座初始化后 device used 已 95.6–101.6 GB（121.69 GiB 卡），vLLM worker `init_device` 先执行 `request_memory(init_snapshot, cache_config)`；即使我们传了显式 `kv_cache_memory=512 MiB`（后续会跳过 memory profiling），仍必须先满足 `free >= gpu_memory_utilization × total`。0.30 × 121.69 = 36.51 GiB，而初始 free 仅 28.03–34.10 GiB，因此 `ValueError: Free memory on device cuda:0 ... less than desired GPU memory utilization (0.3, 36.51 GiB)`。
- 现场：smoke2（`q35-122b-a10b-bf16-ipc-smoke2-20261218-212417`）`render.exit-code=0`、`exit-code=1`；失败目录保留不复用。
- 解决：仅在隔离 122B launcher 默认 `GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.20}`（24.34 GiB 校验阈值），保留显式 `KV_CACHE_BYTES=536870912`；实际 KV 容量由 `kv_cache_memory` 决定，0.20 只用于通过初始 free-memory 检查。不要改已验证的 3B/27B launcher。
- 实测：smoke3 初始 free memory 27.68 / 33.97 / 32.86 GiB 均通过；日志明确提示 `reserved 0.5 GiB ... skipped memory profiling. This does not respect gpu_memory_utilization config`，KV cache 7,936 tokens，符合预期。

### 4.3 FlashInfer CUTLASS 自动 MoE 后端会在 load 后 copy `swap_w13_to_w31`

- vLLM unquantized MoE 自动选择 FlashInfer CUTLASS 时，会对 `w13_weight` 做 `swap_w13_to_w31()`（把 gate/up 顺序重排），对 122B 每节点约 48 GB 拷贝，既破坏零拷贝共享基座又增加内存峰值。
- 122B 启动器固定 `moe_backend=triton`：Triton 保持标准 gate-first/up-second 布局，binder 直接给 `w13_weight`/`w2_weight` 的连续借出 view 即可。tiny preflight 与 smoke3 均确认 `Using TRITON Unquantized MoE LoRA backend`、`Using TritonExperts MoE backend`、`copied_base_bytes=0`，无 `swap_w13_to_w31` 日志。

### 4.4 vLLM `replace_parameter()` 重置 `_version`，不能当作 base 替换

- 现象：vLLM 在 model load/post-load 阶段对部分绑定参数执行 `replace_parameter()`，新 Parameter 共享同一 storage/data_ptr，但 `Parameter._version` 会归零；原本比较 `_version` 的 post-load 检查会误报 base storage 被替换。
- 解决：`megatron_ipc_loader.py` post-load 校验只比较 `(data_ptr, storage_ptr, shape, stride, storage_offset)`（这些完全一致），`_version` 仅写入 audit 日志不参与通过/失败；真正的 storage 替换/复制仍会被拒绝。smoke3 的 `MEGATRON_BASE_AUDIT_OK` 在 `before_remove_lora` 和 `after_adapter_sync` 两处均通过（rank0/1/2 params+versions 642/308/310）；`copied_base_bytes=0`。

### 4.5 MoE binder 名称与 LoRA 目标边界

- canonical per-expert 名称（如 `...linear_fc1.weight{N}`）不能走通用 `packed_modules_mapping`；新增 resolver 直接识别 MoE 模块并按 expert 顺序映射到 fused `w13_weight`/`w2_weight`，注意 gate-first/up-second 与 layer 内 expert 顺序。
- 继续禁用/规避 `moe_single_grouped_weight=True` 与 routed-expert LoRA；122B adapter 只挂 attention/GDN 投影，避免专家权重的 MoE LoRA 兼容性问题。LoRA manager 可包裹 `FusedMoE3DWithLoRA` 作为 base layer，但不给 expert 加 adapter；smoke3 出现 `LORA changed_base []`、`LORA copied 0`，base storage 未变。
- binder 统计口径：`collect_pp_base` 每 rank 有 12866 / 12532 / 12534 个 per-expert/普通 tensor；vLLM `MEGATRON_META_BASE_BOUND` 只显示 562 / 228 / 230 个目标，因为每个 stage 的 8192 个专家 per-expert tensor 被折叠绑定到 32 个 fused `w13/w2` tensor 上（16 层 ×2）。不要把 `bound_tensors` 小于 `collect_pp_base` 误判为漏绑；要看 `bound_bytes`（约 80–82 GB/stage）和 `copied_base_bytes=0`。

### 4.6 显存/内存监控与 detached 运行

- 122B 任何额外大拷贝都会在峰值时 OOM：node1 峰值 used 108.95 GiB / total 121.69 GiB（available 12.73 GiB），三节点合计峰值 312.92 GiB。改动权重路径前后必须带 2 s `memory-detail.jsonl` 监控。
- OpenCode 后台 shell 子进程生命周期不可靠；长跑 smoke/回归必须用 `nohup setsid`（或 tmux）脱离 session，并落盘记 PID/状态/命令/exit-code。Ray 集群本身独立于 session。
- 成功判定必须是 `render.exit-code=0` **且** `exit-code=0`，且日志不存在 `Worker proc ... died unexpectedly`；任一非零即使有 score 也判失败。失败目录记录保留，新 attempt 必须使用新 run 名与新输出目录；smoke1/smoke2 就是保留的失败现场。

### 4.7 真实 122B GDN 内核与 tiny preflight 差异

- 真实 122B smoke3 日志：三个 rank 均为 `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`、`GDN decode kernel: cuda`，并 `Warming up Qwen GDN Triton kernels for model_type=qwen3_5_moe_text`；无 fallback warning。tiny preflight 的 K=V=32 维度会打印 `Falling back to the Triton GDN decode path`，这是 tiny 权重维度不满足 fused CUDA kernel 条件，不代表真实 122B。

### 4.8 tiny preflight 注意事项（CPU/单机验证可复用）

- 必须在 `collect_pp_base` 之前设置 `VERL_QKV_STORAGE_LAYOUT=projection_contiguous`。
- vLLM meta model 构造需在 `set_default_torch_dtype(mc.dtype)` 下执行，并在模型构造前运行 `patch_zero_centered_rms_norm_gated()`。
- tiny preflight（`preflight_tiny_bridge.py` 及日志）已验证 Bridge build、连续化、`collect_pp_base`（254 weights，其中 96 expert weights）、vLLM meta model、IPC bind（`bound_tensors=150`、`bound_bytes=8070688`、`copied_base_bytes=0`）、buffer materialization、post-load 处理、LoRA 包裹（8 个 `FusedMoE3DWithLoRA`，base storage/version 不变，`LORA copied 0`）。

## 5. 有界冒烟结果（smoke3 PASS）

完整失败/成功汇总见 `results/qwen35_122b_bringup_20261218/smoke/SMOKE_SUMMARY.md`（实验根目录有原始 smoke 目录、smoke.log 和 2 s memory-detail.jsonl）；本归档保留摘要与机器可读结果。

- 命令入口：`bash scripts/run_q35_122b_bounded_smoke.sh q35-122b-a10b-bf16-ipc-smoke3-20261218-213127`（`nohup setsid` 启动）。
- 关键环境：`SHARE_MEGATRON_BASE=true`、`QKV_STORAGE_LAYOUT=projection_contiguous`、`MOE_BACKEND=triton`、`VERL_CONTIGUOUS_MOE_EXPERTS=1`、`GPU_MEMORY_UTILIZATION=0.20`、`KV_CACHE_BYTES=536870912`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`MAX_RESPONSE_LENGTH=128`、`FILTER_GROUPS=false`、`IGNORE_EOS=false`、`MAX_NUM_SEQS=3`、seed 42、PP3/TP1/CP1、`ENFORCE_EAGER=true`、`ADAPTER` 空；详见 smoke 目录 `render.log` / `env.*.txt` / `render.command.txt`。
- 验收：`render.exit-code=0`、`exit-code=0`；`Worker proc ... died unexpectedly` 计数 0；`Traceback` 计数 0；`ERROR` 行计数 0。
- 时间：Ray job `raysubmit_gdADYkrL7PKLkSw3`，05:31:27Z start → 05:43:04Z done（约 11m37s）；rollout 46.21 s（05:38:06.828→05:38:53.038）；update_actor 102.08 s（05:40:57.104→05:42:39.183）；训练循环 273.64 s。
- 阶段绑定：

| PP rank | Megatron params | collect_pp_base tensors | vLLM bound tensors | bound bytes | copied_base_bytes |
|---|---:|---:|---:|---:|---:|
| 0 (node1) | 41,414,077,168 | 12,866 | 562 | 82,818,825,184 | 0 |
| 1 (node2) | 40,199,947,264 | 12,532 | 228 | 80,390,565,376 | 0 |
| 2 (node3) | 40,962,789,376 | 12,534 | 230 | 81,916,249,600 | 0 |

- 步骤指标：`global_seqlen=630`；`actor/entropy=0.22438`；`training/rollout_probs_diff_valid=1.0`；`training/rollout_actor_probs_pearson_corr=0.99622`；KL -0.00380；response length mean 128（全截断，ratio 1.0）；prompt length mean 82；actor `max_memory_allocated_gb=77.10`、`max_memory_reserved_gb=79.06`、`cpu_memory_used_gb=98.50`。
- 边界说明：本次单 prompt 三个样本 reward 全 0，advantage 全 0，因此 `actor/pg_loss=0.0`、`actor/grad_norm=0.0`；forward/backward/update_actor 和 adapter sync 路径真实执行并通过 storage audit，但不能代替“非零 reward variance 下 LoRA 参数更新幅度”的验证（后续可用 precision-closure 风格 fixture/TEMPERATURE 采样做非零 advantage 冒烟）。
- LoRA/适配器：vLLM load weights 0.71 GiB、6.0–6.3 s；adapter sync 每 rank 加载 456 params；LoRA manager 包裹 `FusedMoE3DWithLoRA`、`MergedColumnParallelLinearWithLoRA`、`RowParallelLinearWithLoRA`；`MEGATRON_BASE_AUDIT_OK` before_remove_lora 与 after_adapter_sync 均通过；`LORA changed_base []`、`LORA copied 0`。
- 内存峰值：overall node1 108.95 GiB @21:37:33、node2 101.31 @21:37:34、node3 102.66 @21:37:34；三节点合计 312.92 GiB @21:37:34；rollout 窗口 node1/2/3 99.82/92.75/95.34 GiB；update_actor 窗口 103.31/96.21/99.13 GiB；完成后每节点空闲 used 约 5–8 GiB。

## 6. 3B/27B 回归检查（PASS）

详见 `results/qwen35_122b_bringup_20261218/regression/REGRESSION_SUMMARY.md`、`regression_status.txt`（attempt-1 原始记录，保留 analyzer 环境失败现场）、`phaseB_status.txt`、`ANALYSIS_27B_TF2.json`、`COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json`、`cpu_tests.log`。回归 runner `scripts/run_122b_regression_checks.sh` / `scripts/run_122b_regression_phaseB.sh` 不修改已验证的启动器/精度闭环脚本，只是用新的不重复 run 名调用现有 `run_job.sh` / `run_job_3b.sh` 并强制检查 `render.exit-code=0`、`exit-code=0`、无 worker death/`Worker proc` 行。既有 `clos-*` 目录未被复用或改写。

### 6.1 27B 自然响应 teacher-forcing A 组（12/12 clean，A 通过）

- 沿用 `a_run_order.json` 的随机顺序（seed 20261217），4 臂 `n1/n2/n3/s` ×3，新的前缀 `reg122b-tf2-`；fixture 66 prompts，主集 33,160 tokens；每次 3.55–3.68 min，合计 43.4 min。
- 12 个 run 全部 `render.exit-code=0`、`exit-code=0`、0 `ERROR`、0 `Traceback`、0 `Worker proc`/worker death；`check_run_scores.py` 每次 `ok=true`。
- 同臂噪声 `noise_mean/noise_p95`：n1 `0.00155394/0.00655150`、n2 `0.00149601/0.00650981`、n3 `0.00150140/0.00609469`、s `0.00156133/0.00618767`；bound mean `0.001561334879947425`、p95 `0.0061876652973958035`。
- N3−S：worst macro mean `0.0015060016517115795 ≤ bound`；worst macro p95 `0.006058151043499961 ≤ bound`；avg macro mean `0.0014898010603155744`、avg macro p95 `0.005962630561870438`；signed 95% prompt-cluster bootstrap CI `[-6.504128407177774e-05, 2.857993288304371e-05]` 含 0；`condition_*` 全部 true，`acceptance.passed=true`。
- 过程透明记录：第一个 wrapper attempt 跑完并验证全部 12 个 A run 后，因 host `python3` 缺 `numpy` 在 analyzer 步骤退出（`ModuleNotFoundError`），没有模型/run 失败也没有复用任何 run 目录；随后改用容器 `.venv/bin/python` 重跑 analyzer（`analyze_27b.log`，rc=0），并用独立 phase-B runner 以新 run 名跑 B 组。

### 6.2 3B B 组 real rollout→backward 对齐 native/shared main pair（B 通过）

- 新 run 名 `reg122b-3b-b-main-native-r1`（3.03 min）与 `reg122b-3b-b-main-shared-r1`（3.07 min），参数与历史 `run_b3b.sh main` 完全一致（8 prompts ×3 steps、`FULL_DETERMINISM=true`、`projection_contiguous`、`MAX_RESPONSE_LENGTH=256`、distinct-seed parity dump 等）。
- 两个 run 均 `render.exit-code=0`、`exit-code=0`、0 ERROR/Traceback/`Worker proc`。
- `compare_training_dumps.py`：72 条 common training steps、0 missing、9 条 parity records；`all_training_fields_exact=true`、`all_parity_hashes_exact=true`、`all_exact=true`。

### 6.3 CPU 单测（30 passed）

```bash
docker exec q38-mg bash -lc 'cd /workspace/learning/pp3-single-opt && .venv/bin/python -m pytest -q \
  verl/tests/workers/engine/megatron/test_moe_storage_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_common_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_loader_on_cpu.py \
  verl/tests/workers/engine/megatron/test_base_share_on_cpu.py'
```

结果：`30 passed, 59 warnings in 12.88s`（`cpu_tests.log`）。

## 7. 复现命令

### 7.1 122B print-only

```bash
cd /home/shanhaizhibian/yw/learning/pp3-single-opt
docker exec -e PRINT_ONLY=1 q38-mg bash -lc \
  'cd /workspace/learning/pp3-single-opt && PRINT_ONLY=1 bash scripts/run_q35_122b_a10b_bf16_ipc.sh' \
  > /tmp/render_122b.log 2>&1
grep -E 'moe_backend|adapter_path|pipeline_model_parallel_layout|gpu_memory_utilization|kv_cache_memory' /tmp/render_122b.log
```

### 7.2 122B bounded smoke（detached，新 run 名）

```bash
cd /home/shanhaizhibian/yw/learning/pp3-single-opt
RUN="q35-122b-a10b-bf16-ipc-smoke-$(date +%Y%m%d-%H%M%S)"
nohup setsid bash scripts/run_q35_122b_bounded_smoke.sh "$RUN" \
  > "/tmp/smoke_launcher_${RUN}.log" 2>&1 < /dev/null &
echo "RUN=$RUN PID=$!"
# 完成后检查
SMOKE="results/qwen35_122b_bringup_20261218/smoke/$RUN"
cat "$SMOKE/status.txt" "$SMOKE/render.exit-code" "$SMOKE/exit-code"
grep -aE 'Worker proc .*died unexpectedly|Traceback \(most recent call last\)|\bERROR\b' "$SMOKE/smoke.log" | head
```

### 7.3 CPU 回归单测（30 项）

```bash
docker exec q38-mg bash -lc 'cd /workspace/learning/pp3-single-opt && .venv/bin/python -m pytest -q \
  verl/tests/workers/engine/megatron/test_moe_storage_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_common_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_loader_on_cpu.py \
  verl/tests/workers/engine/megatron/test_base_share_on_cpu.py'
```

结果：`30 passed, 59 warnings in 12.88s`（`cpu_tests.log`）；与第 6.3 节一致。

## 8. 未完成/后续非阻塞项

1. 非零 reward variance 下 LoRA 梯度与参数更新幅度验证；可复用 3B precision-closure 风格的 reward-variance fixture，并检查导出 adapter 在 vLLM 中的激活。
2. 外部 `ADAPTER=...` 路径的 122B 完整加载/激活验证（当前仅为 `adapter_path=null` + 初始化 LoRA + adapter sync；tiny preflight 验证了 MoE manager 包裹和 base storage/version 不变）。
3. 122B 保存/恢复（checkpoint save/resume/rebind）未验证，本阶段按约定不做；3B 的共享 resume/rebind 也不在本次回归范围。
4. `use_remove_padding=true` 已在 1-step 冒烟跑通，但官方示例为 `remove_padding=false`/BSHD；长序列/变长 batch 需后续验证。
5. 更长训练/吞吐/内存稳定性（本阶段仅 `TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`MAX_RESPONSE_LENGTH=128` 有界冒烟）。

> 2026-12-19 更新：上述第 1、3 项中的“非零 LoRA 训练”和“122B checkpoint save/resume/rebind”已由本章第 9 节第一版验收覆盖（Run A/Run B PASS）；外部 adapter 激活、fixed greedy 与更长训练仍待后续。第 8 节原文保留为 2026-12-18 当时边界。

> 2026-12-19 第二版补充：外部 adapter、fixed greedy、`CALCULATE_LOG_PROBS=true`、PIECEWISE 与 IPC 修复后的 fresh 4-step 诊断已由第 10 节覆盖；1410-prompt one-epoch 长训练仍未启动。

## 9. 按 27B/3B 标准验收（第一版：非零训练、保存、resume/rebind PASS；greedy 待跑）

完整证据见 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md`、`RUN_A_SUMMARY.json`、`RUN_B_SUMMARY.json`、`ACCEPTANCE_STATUS.json`、`runA-metadata/`、`runB-metadata/`、`fixtures/`、`cpu_tests_full.log`；验收 runner 已归档到 `scripts/improved/run_q35_122b_acceptance_case.sh`。

- **对照标准**：沿用 27B probe12/resume8/greedy 与 3B/27B 4-prompt fixed-response 扩展样本的做法。**native-contig vs shared 双基座 A/B 对 122B 现硬件不适用**：每节点 128 GB 统一内存、单个 actor stage 已约 80 GB，双基座约 160 GB/node，无法同时常驻；不伪造 parity 对照。
- **CPU 全量定向测试**：12 个文件（27B 的 11 个 + 122B 新增 `test_moe_storage_on_cpu.py`）**150 passed, 63 warnings in 14.07s**（`cpu_tests_full.log`）。
- **Run A（4 prompt×4 步非零训练 + adapter 同步 + checkpoint）PASS**：`acc122b-train4fixedsave2-20261218-234045`，Ray job `raysubmit_E7fW5XzZrbKL8zFQ`；`render.exit-code=0`、`exit-code=0`、0 worker death/Traceback/ERROR。fixture 用 122B tokenizer 生成（4 prompts，fixed 64-token 响应 scores `[1,0,0]`，`CALCULATE_LOG_PROBS=false`、`IGNORE_EOS=true`、`SHUFFLE=false`、`SAVE_FREQ=2`）。4 步 `grad_norm=3.8954/4.5812/3.6649/4.3680`、reward mean `0.3333`（min/max `0/1`）、advantage max/min `1.1547/-0.5773`；每步每 rank `adapter_delta_l2`（如 rank0 `0.01681/0.01349/0.01512/0.01532`）和 optimizer delta 均非零；`MEGATRON_META_BASE_BOUND` 三 rank `copied_base_bytes=0`（82.82/80.39/81.92 GB），`MEGATRON_BASE_AUDIT_OK=30`、FAIL=0、`MEGATRON_BASE_CONTENT_AUDIT=33`，base content/version hash 全程稳定。实际保存 `global_step_2`/`global_step_4`，adapter 文件 32,780,400 B（无完整基座）；合并 `global_step_2` 快照 26 文件/约 240 MB，三节点同路径 sha256 一致。
- **Run B（新进程 resume/rebind）PASS**：`acc122b-resume3-snap-20261218-235129`，`TOTAL_STEPS=3`、`RESUME_MODE=resume_path` 从合并快照 `global_step_2` 启动；`render.exit-code=0`、`exit-code=0`、0 worker death/Traceback/ERROR。日志确认三 rank `Resuming from ... global_step_2`、`Loaded PEFT adapter checkpoint`/`Loaded optimizer checkpoint`/`Loaded RNG states` 各 3 条、重新 IPC bind（`copied_base_bytes=0`）、`MEGATRON_BASE_AUDIT_OK=12`/FAIL=0/`MEGATRON_BASE_CONTENT_AUDIT=15`。续训 step3 `grad_norm=3.9689`、reward mean `0.3333`、advantage 非零，保存 `global_step_3`（adapter SHA256 `2e745d27...`）；三 rank `adapter_before` sha256 与 Run A step2 `adapter_after` 完全一致。边界：续训 step3 指标与 Run A 未中断 step3 不完全一致（固定响应 fixture 的 step 索引/本地步计数在 resume 后记录为 dump step 1、日志 step:3），本验收按 27B resume8 标准只确认加载+rebind+完成 step3+审计，不声称续训 step3 与未中断 run 逐位一致。
- **内存峰值（2 s 整节点监控）**：Run A node1/2/3 `106.592/103.118/103.203 GiB`，8 s 对齐合计 `308.111 GiB`；Run B node1/2/3 `108.585/101.095/103.131 GiB`，逐节点峰值和 `312.812 GiB`；均在 121.69 GiB/node 内。
- **过程记录**：首次 Run A 尝试 `acc122b-train4fixedsave2-20261218-233936` 因 fixture 仅同步到 node1、node2 TaskRunner `FileNotFoundError` 退出（render 0/exit 1）；目录保留不复用，同步 fixtures 到三节点核对 sha256 后以全新 run 名重跑通过；失败元数据见 `failed-attempt-metadata/`。
- **仍待跑**：fixed greedy（`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`、3 输出一致性）尚未启动；第二版完成后追加结果，不改写本版。

## 10. 第二版验收补充（2026-12-19）

第一版第 9 节末尾“仍待跑”的 fixed greedy 已由本节覆盖；完整证据仍以 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md` 第 8/9 节、`ACCEPTANCE_STATUS.json` 与各 `*_SUMMARY.json` 为准。

- **Run B 诊断（PASS）**：`acc122b-resume3-diag-20261219-001301` 三 rank parity dump 与 Run B 逐字节一致，`adapter_before`/`optimizer_state_before` 与 Run A step2 结束态三 rank sha256 一致；resume 路径确定可复现，但 Run B/诊断 step3（`entropy=0.4224475`、`grad_norm=3.9689102`）与 Run A step3（`0.4106636`、`3.6649287`）的差异仍未定位到具体隐藏状态。
- **`CALCULATE_LOG_PROBS=true` 非零训练（PASS）**：`acc122b-logprob-true-20261219-004059` 严格通过；3 条 rollout scores `[1,0,0]`、`old_logprobs_mismatch_count=0`、`grad_norm=3.895411968231201`、`entropy=0.42552241683006287`；三 rank adapter delta l2 `0.016810/0.017052/0.017120`、optimizer 初始空态→9,330,688 元素、optimizer delta l2 `0.037509/0.056415/0.073557`、grad l2 `1.461140/2.197581/2.865299`；`MEGATRON_BASE_AUDIT_OK=12`/FAIL=0/content=15、`copied_base_bytes=0`；峰值 `109.322/100.277/106.689 GiB`，8 秒对齐 `315.438 GiB`。
- **fixed greedy（重试 PASS）**：第一次 `acc122b-greedy-20261219-002116` 收尾出现 `Worker proc VllmWorker-1 died unexpectedly`，严格判 FAIL 并保留到 `failed-greedy-attempts/`；新 run `acc122b-greedy-retry-20261219-010258` 三输出逐字一致（长度 101、sha256 `d8ca569960beff1c63b7e801f7a38b57734d9aaab5e0a4cd68e06cc03d76a921`，64-token 截断 score=0）、`exit-code=0`/`render.exit-code=0`、0 错误；峰值 `106.715/100.217/102.563 GiB`，8 秒对齐 `309.202 GiB`。
- **外部 `ADAPTER` + `PIECEWISE` CUDA Graph 单步（PASS）**：`acc122b-adapter-piecewise-20261219-011131` 三 rank 外部 adapter 哈希与 Run A step2 `adapter_after` 完全一致；`update_successful=true`×3、`adapter_delta.l2=0.017923/0.018230/0.018356`、optimizer 初始空态→9,330,688 元素、`grad_norm=4.399457931518555`、`entropy=0.4489353`；三 rank `cudagraph_mode=PIECEWISE`，8/8 图捕获完成耗时 8 s，capture 增量 `0.06/0.27/0.16 GiB`；`MEGATRON_BASE_AUDIT_OK=12`/FAIL=0/content=15、`copied_base_bytes=0`；峰值 `106.936/99.849/102.719 GiB`，8 秒对齐 `309.018 GiB`。仅 1 个冷启动步，不声称稳态加速倍数。
- **IPC 修复与 fresh 4-step 诊断**：`direct_base_ipc.py` 对 ZMQ server 设置 `LINGER=300000` 并用 `close()` 替代 `close(0)`，修复前两次 fresh4 均因 vLLM `request_base_ipc` 300 s 超时失败（现场保留）；修复后 `acc122b-fresh4-diag-ipcfix-20261219-012040` 启动无超时、完成 4 步并保存 `global_step_2/4`；三 rank × 4 步 parity dump 与 Run A **完全相等**，step1–4 指标与 Run A 逐项一致（step3 `entropy=0.4106636345386505`/`grad_norm=3.664928674697876`），证明 fresh 路径完全可复现，差异仅在 resume 路径。但该 run 在 step4 完成后的 vLLM teardown 出现 1 条 `Worker proc VllmWorker-2 died unexpectedly`（`ERROR=1`、Traceback=0，Ray job 仍 SUCC），按严格判据统计为 `FAIL_STRICT_TEARDOWN_WORKER_DEATH` 并保留在 `failed-attempt-metadata/fresh4c-teardown-worker-death-*/`，不计为干净 PASS；峰值 `108.841/101.647/107.244 GiB`，8 秒对齐 `304.935 GiB`。
- **同步、CPU 与补丁**：`trainer_base.py`（debug 日志字段）、`direct_base_ipc.py`、122B launcher 与 acceptance runner 已同步三节点和 archive；最终 12 文件 CPU 定向测试 **150 passed, 63 warnings in 17.20s**（`cpu_tests_full_final.log`）。`patches/05-qwen35-122b-moe-ipc.diff` / `.stat` 由 `065f5d3` 重新生成（16 文件），`SHA256SUMS` 全量重算。
- **尚未覆盖**：1410-prompt one-epoch 长训练未启动；node 余量约 12.85–14.75 GiB；PIECEWISE 仅单步验证、未做稳态 A/B；resume 隐藏状态未定位；fresh4c 严格判据未通过；长序列/大 batch/更高并发未做压力验收。

## 11. 2026-12-19 补充：收尾 worker death 的原因与修复

- 现象与定性见 `results/qwen35_122b_bringup_20261218/acceptance/ACCEPTANCE_SUMMARY.md` 第 10 节：训练全部完成后，Ray 回收 rollout actor 的顺序不确定，非头节点的 worker 先于父进程退出时，vLLM 监视线程会报一条 ERROR。
- 修复：`trainer_base.py` 的 `fit()` 在正常结束后调用 `LLMServerManager.shutdown_servers()`；开关 `VERL_ROLLOUT_GRACEFUL_SHUTDOWN`，仅 `run_q35_122b_a10b_bf16_ipc.sh` 默认设为 `1`。
- 接新模型时的注意点：只有独立部署 rollout server（非 colocate）的启动脚本需要打开该开关；训练中途失败的运行不会执行这一步。
