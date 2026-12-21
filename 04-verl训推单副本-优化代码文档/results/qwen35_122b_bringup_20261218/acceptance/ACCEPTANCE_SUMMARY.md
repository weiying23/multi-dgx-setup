# Qwen3.5-122B-A10B 按 27B/3B 标准的验收记录（第一版历史 + 2026-12-19 第二版追加）

日期：2026-12-19（宿主本地时间 2026-12-18 深夜/2026-12-19 凌晨；容器日志时区为 UTC+8 的 2026-12-19 07:xx）。

本文件保留**第一版增量归档**（Run A 4 步非零训练+保存、Run B 新进程 resume/rebind 均 PASS），并在第 8/9 节追加第二版：Run B 诊断、`CALCULATE_LOG_PROBS=true` 非零梯度训练、fixed greedy 重试、外部 `ADAPTER` 加载、`PIECEWISE` CUDA Graph、共享基座 IPC 关闭顺序修复与 fresh 4-step 诊断。第一版历史叙述不覆盖；失败尝试现场均保留不复用。

## 0. 对照 27B/3B 验收标准与本轮范围

| 标准项 | 27B/3B 验收口径 | 122B 本轮做法与状态 |
|---|---|---|
| 单基座零拷贝 | 3B/27B 三 rank `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` | **通过**：三次 run（含运行中 resume）三 rank 均 `bound_bytes=82.82/80.39/81.92 GB`、`copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` |
| 非零 reward/advantage/梯度训练 | fixed-response 扩展样本：4 prompt×4 步，scores `[1,0,0]`，非零 advantage/梯度，adapter/optimizer delta 非零 | **通过（Run A）**：4 步固定响应，每步 `grad_norm>0`、reward min/max `0/1`、advantage min/max `-0.577/1.155`，adapter/optimizer delta 非零 |
| adapter-only 热更新与 base 不变 | `MEGATRON_BASE_AUDIT_OK`、base content/version audit、无 base copy | **通过（Run A）**：`MEGATRON_BASE_AUDIT_OK=30`、FAIL=0、`MEGATRON_BASE_CONTENT_AUDIT=33`，3 个 rank 的 `content_sha256`/`version_sha256` 跨步稳定 |
| checkpoint 保存（不存完整基座） | 27B probe12 保存 `global_step_2`；HF 目录仅 PEFT adapter/config/tokenizer，无完整基座 | **通过（Run A）**：保存 `global_step_2`、`global_step_4`；adapter 32,780,400 B，合并后 26 文件/240 MB，无完整基座 |
| 新进程 resume/rebind | 27B resume8 从 `global_step_2` 加载 PEFT/optimizer/RNG，重新 IPC bind，完成 step 3 | **通过（Run B）**：三 rank 加载 PEFT/optimizer/RNG，重新 IPC bind，完成 step 3 并保存 `global_step_3`；`exit-code=0`、`MEGATRON_BASE_AUDIT_OK=12`、候选 base content audit 15 |
| 固定 greedy | 27B `TEMPERATURE=0`，`MAX_RESPONSE_LENGTH=64`，同组 3 输出逐字一致 | **通过（第二次尝试）**：`acc122b-greedy-retry-20261219-010258` 三输出逐字一致（sha256 `d8ca5699...`），`exit-code=0`、0 错误；第一次尝试因收尾 worker death 严格判 FAIL 并保留现场（见 8.3/8.5） |
| CPU/回归单测 | 27B 定向单测 142 passed；122B 已补 MoE storage 测试 | **通过**：12 个测试文件共 **150 passed**；IPC/护栏/日志修改后重跑最终 **150 passed, 63 warnings in 17.20s**（`cpu_tests_full.log`、`cpu_tests_full_after_fixes.log`、`cpu_tests_full_final.log`） |
| native-contig vs shared 双基座 parity | 3B/27B 可对齐 native-contig/shared 并比较哈希/数值 delta | **不适用于 122B 现硬件**：每节点仅 128 GB 统一内存，actor 单个 stage 约 80 GB；双基座需约 160 GB/node，无法在 128 GB 上同时常驻（记录为边界，不伪造 A/B） |
| 3B/27B 回归 | 27B A 组 12/12 + 3B B 组 main pair + CPU | **已通过（历史提交 0e238e5）**，本轮未重跑、未改写 |

## 1. 第一轮失败现场（保留，未复用）

- Run：`acc122b-train4fixedsave2-20261218-233936`
- 结果：`render.exit-code=0`、`exit-code=1`；失败原因不是模型/内存，而是新 fixture 只同步到了 node1，Ray TaskRunner 在 node2 上读取 `train-parity-4prompts.parquet` 时 `FileNotFoundError`。
- 处理：目录原样保留（`failed-attempt-metadata/` 仅归档元数据），未复用该 run 名；将 `fixtures/` 四文件同步到三节点容器同路径并核对 sha256 一致后，用全新 run 名 `acc122b-train4fixedsave2-20261218-234045` 重跑。
- fixture sha256（三节点一致）：
  - `fixed-responses-multi-122b.json` `dfef6518e002d2bdd35d81e602e0ebf03255ad4ee5a6b078d217025811173c50`
  - `train-parity-4prompts.parquet` `d996f5f2088d6cd235dc13bfa57808546e9feba0cbfb4389baeb6c065e813363`
  - `fixed-responses-122b.json` `a6d404591deb6956bf8e216f6d9859c141f02e7d19aff5240f18db7e20d8b4f8`
  - `train-parity-one-prompt-x3.parquet` `9bc66a2f32c75336f6b911244e6d0eaed35e2b110006f39eaa1c85892e32abf8`
- fixture 使用 122B tokenizer 重新生成，响应固定 64 token、EOS 248046；与 27B/3B 的 fixture 文件分开命名。

## 2. Run A：4 prompt×4 步非零训练 + adapter-only 同步 + checkpoint（PASS）

- Run：`acc122b-train4fixedsave2-20261218-234045`
- Ray job：`raysubmit_E7fW5XzZrbKL8zFQ`
- 验收：`render.exit-code=0` 且 `exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`。
- 关键配置：`DATA=fixtures/train-parity-4prompts.parquet`；`VERL_TRAIN_PARITY_FIXED_RESPONSES=fixtures/fixed-responses-multi-122b.json`；`TOTAL_STEPS=4`、`SAVE_FREQ=2`、`MAX_RESPONSE_LENGTH=64`、`IGNORE_EOS=true`、`CALCULATE_LOG_PROBS=false`、`SHUFFLE=false`、`TEMPERATURE=1.0`、`FILTER_GROUPS=false`；`VERL_BASE_CONTENT_AUDIT=1`；`SHARE_MEGATRON_BASE=true`、`MOE_BACKEND=triton`、`VERL_CONTIGUOUS_MOE_EXPERTS=1`、`GPU_MEMORY_UTILIZATION=0.20`、`KV_CACHE_BYTES=536870912`、`ENFORCE_EAGER=true`；PP3/TP1/CP1、seed 42、LoRA rank 8/alpha 32 冻结未合并、`ADAPTER` 为空（`adapter_path=null`）。
- 执行时间：容器日志 07:40:57 提交/启动，07:50:33 完成（约 9.5 min，含完整 rollout/vLLM 初始化与 4 步训练）。

### 2.1 逐步指标（4 步均为非零梯度）

| step | global_seqlen | reward mean (min/max) | advantage max/min | grad_norm | actor/entropy | response_len clip_ratio | gen s | update_actor s | step s |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 447 | 0.3333 (0/1) | 1.1547 / -0.5773 | 3.8954 | 0.4255 | 64 / 1.0 | 30.87 | 15.56 | 68.53 |
| 2 | 444 | 0.3333 (0/1) | 1.1547 / -0.5773 | 4.5812 | 0.4524 | 64 / 1.0 | 12.12 | 14.20 | 41.42 |
| 3 | 456 | 0.3333 (0/1) | 1.1547 / -0.5773 | 3.6649 | 0.4107 | 64 / 1.0 | 12.09 | 4.65 | 19.28 |
| 4 | 480 | 0.3333 (0/1) | 1.1547 / -0.5773 | 4.3680 | 0.4600 | 64 / 1.0 | 14.08 | 6.44 | 27.07 |

- `actor/loss = actor/pg_loss = 5.960464477539063e-08` 是 GRPO ratio=1、等长响应、组内 advantage 和为 0 时的自然结果；判据是梯度/adapter/optimizer 非零（与 3B/27B 说明一致）。
- parity dump（`runA-metadata/parity_dump/rank{0,1,2}.jsonl`，3 rank×4 步）：所有记录 `update_successful=true`、`grad_norm_returned` 与日志一致；每步每个 rank 的 `grad`、`adapter_before/after` sha256 均不同，`adapter_delta_l2` 和 `optimizer_state_delta_l2` 均非零：
  - rank0 adapter delta l2：step1 `0.016810`、step2 `0.013492`、step3 `0.015118`、step4 `0.015324`；max_abs 为 `1.0e-5`~`3.05e-5`。
  - rank1 adapter delta l2：`0.017052 / 0.013435 / 0.015421 / 0.015786`；rank2：`0.017120 / 0.013687 / 0.015658 / 0.016251`。
  - rank0 optimizer delta l2：`0.037509 / 0.027186 / 0.026989 / 0.031382`。

### 2.2 单基座/审计（Run A）

- 三 rank `MOE_CONTIGUOUS_EXPERT_STORAGE modules=32 experts=8192 bytes=77309411328`。
- `MEGATRON_META_BASE_BOUND`：rank0/1/2 `bound_tensors=562/228/230`、`bound_bytes=82,818,825,184 / 80,390,565,376 / 81,916,249,600`、`copied_base_bytes=0`。
- `TRAIN_PARITY_FIXED_RESPONSES applied=4`；`MEGATRON_BASE_AUDIT_OK=30`（3 rank×(after_adapter_sync 5 次 + before_remove_lora 5 次)）、`MEGATRON_BASE_AUDIT_FAIL=0`；`MEGATRON_BASE_CONTENT_AUDIT=33`（after_bind 3 + before_remove_lora 15 + after_adapter_sync 15）。
- 每个 rank 的 base `content_sha256`/`version_sha256` 在 `after_bind`、`before_remove_lora`、`after_adapter_sync` 全程稳定（例如 rank1 308 params content `9fb2422f...`/version `3de09944...`；rank2 310 params content `341bd24f...`/version `e2d6205e...`；rank0 642 params content `813515f3...`/version `e5ef4d50...`）。
- vLLM 三 rank 均加载 `Using TRITON Unquantized MoE LoRA backend`。

### 2.3 checkpoint 保存与合并快照

- Run A 实际保存 `global_step_2` 与 `global_step_4`；每个 step 保存耗时约 2–5 s；日志 `Saved HF PEFT adapter checkpoint`。
- `global_step_2`（三节点本地分片合并前）包含：
  - `actor/model/dist_ckpt`：3 rank 分片 `__0_0.distcp` 9,470,853 B、`__1_0`/`__2_0` 9,469,464 B + `.metadata` 95,821 B；
  - `actor/optimizer/dist_ckpt`：3 rank 分片约 56,404,559–56,406,268 B + `.metadata` 107,445 B；
  - `actor/extra/dist_ckpt`：3 rank 分片 15,449–16,838 B + `.metadata` 1,006 B；
  - HuggingFace 目录：`adapter/adapter_model.safetensors` **32,780,400 B**、`adapter/adapter_config.json`、config/tokenizer/chat_template/generation_config/processor_config；**无任何完整基座 shard**；
  - `data.pt`（node2，1,947 B）与 `ckpt_contents.json`/`transformer_config.json`（node1）。
- 按 27B 做法创建独立合并快照（不修改 Run A 原始目录）：`acceptance_snapshots/acc122b-step2-snapshot-20261218-234045/global_step_2`，合并后 **26 文件、约 240 MB**；adapter SHA256 `1150c93c20e4130fe7b72e3540f6015a508887dd6ef6af62ce7b7e3944e17036`；三节点同路径文件数及关键 SHA256 完全一致。

### 2.4 整节点内存峰值（2 s 监控，Run A）

口径：`MemTotal - MemAvailable`，GiB；不是仅 actor 进程 RSS。合并快照/训练负载为 64-token 固定响应，峰值低于 smoke3。

| 指标 | node1 | node2 | node3 |
|---|---:|---:|---:|
| 整节点 used 峰值 | 106.592 GiB | 103.118 GiB | 103.203 GiB |
| 基线 used | 9.021 GiB | 6.554 GiB | 6.060 GiB |
| actor perf max_allocated / reserved | 77.05 / 79.06 GiB | — | — |
| 三节点逐节点峰值之和 | 312.913 GiB | | |
| 8 秒对齐三节点合计峰值 | **308.111 GiB** | | |

内存仍保持在 121.69 GiB/node 上限内；node1 峰值余量约 15 GiB。

## 3. Run B：新进程 resume/rebind（PASS）

- Run：`acc122b-resume3-snap-20261218-235129`
- 配置：与 Run A 相同 fixture/固定响应/审计，`TOTAL_STEPS=3`、`SAVE_FREQ=3`、`RESUME_MODE=resume_path`、`RESUME_FROM_PATH=/workspace/learning/pp3-single-opt/acceptance_snapshots/acc122b-step2-snapshot-20261218-234045/global_step_2`。
- 验收：`render.exit-code=0` 且 `exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`。
- 日志确认：
  - `Resuming from .../global_step_2, setting global step to 2`；
  - 三 rank `Loaded PEFT adapter checkpoint`、`Loaded optimizer checkpoint`、`Loaded RNG states` 各 3 条；
  - 三 rank 重新完成 IPC bind，`MEGATRON_META_BASE_BOUND` bound bytes 同 Run A、`copied_base_bytes=0`；
  - `MEGATRON_BASE_AUDIT_OK=12`、`MEGATRON_BASE_AUDIT_FAIL=0`；`MEGATRON_BASE_CONTENT_AUDIT=15`；`TRAIN_PARITY_FIXED_RESPONSES applied=1`。
- 续训 step 3 指标：`global_seqlen=456`、reward mean/min/max=`0.3333/0/1`、advantages max/min=`1.1547/-0.5773`、`actor/grad_norm=3.9689`、`actor/entropy=0.4224`、`response_length=64`（clip_ratio 1.0），非零梯度/非零 advantage。step 3 保存 `global_step_3`，adapter SHA256 `2e745d27f0111d657f09a86cb8524e527db783b229018ac6ea78116107f7e66c`。
- checkpoint 加载证据：Run B 三 rank parity dump 的 `adapter_before` sha256 与 Run A step2 `adapter_after` 完全一致（rank0 `68e571...`、rank1 `4525c7...`、rank2 `0ad588...`），三 rank adapter delta/optimizer delta 均非零。
- 精度边界说明：Run B 的续训 step3 指标（entropy/grad_norm）与 Run A 未中断 step3 不完全相同；Run B parity dump 内部把续训步记为 step 1（日志训练步为 step:3），固定响应 fixture 的 step 索引/本地步计数与 sampler 状态在 resume 后并非与原 run 同一路径。因此本验收按 27B resume8 标准确认“PEFT/optimizer/RNG 加载 + 重新 IPC bind + 完成 step 3 + base audit 通过”，**不声称**与未中断 4 步 run 的 step3 逐位一致。
- 整节点内存峰值（2 s 监控）：node1 `108.585 GiB`、node2 `101.095 GiB`、node3 `103.131 GiB`，逐节点峰值和 `312.812 GiB`，8 秒对齐三节点合计峰值 `312.426 GiB`；actor `max_memory_allocated=76.97 GiB`、`max_memory_reserved=79.06 GiB`。均在 121.69 GiB/node 上限内。

## 4. fixed greedy（待跑）

- 计划与 27B 对齐：`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`、`IGNORE_EOS=false`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`ROLLOUT_DATA_DIR=.../rollout`，检查同组 3 条输出一致并记录输出文本 SHA256。
- 第一版尚未启动，完成后追加。

## 5. CPU/单元测试（PASS，150 passed）

执行 12 个测试文件（27B 的 11 个文件 + 122B 新增 `test_moe_storage_on_cpu.py`），结果 **150 passed, 63 warnings in 14.07s**；完整日志见 `cpu_tests_full.log`。此前回归记录（27B teacher-forcing A 组 12/12、3B B 组 native/shared exact pair、30 项 CPU 子集）见 `../regression/REGRESSION_SUMMARY.md` 与 `../smoke/SMOKE_SUMMARY.md`。

## 6. 复现/归档文件索引

- 机器可读摘要：`RUN_A_SUMMARY.json`、`RUN_B_SUMMARY.json`、`ACCEPTANCE_STATUS.json`、`runA_memory_summary.json`
- Run A 元数据/原始日志（gzip）：`runA-metadata/`（`command.txt`、`render.command.txt`、`render.exit-code`、`exit-code`、`status.txt`、`run.log.gz`、`parity_dump/rank*.jsonl`）
- Run B 元数据/原始日志（gzip）：`runB-metadata/`（同上，含 `global_step_3` 保存记录与 resume 加载日志）
- 失败 attempt 元数据：`failed-attempt-metadata/`
- fixtures：`fixtures/`（122B tokenizer 生成）
- 新验收 runner：`scripts/improved/run_q35_122b_acceptance_case.sh`（实验根目录 `scripts/run_q35_122b_acceptance_case.sh`）
- 原始大日志/2 s memory-detail/完整 checkpoint 位于实验根目录 `results/qwen35_122b_bringup_20261218/acceptance/`、`logs/`、`output/`，按约定不全部放入 Git。

## 7. 2026-12-19 评审反馈修复（第二版增量，部分待跑项见下）

### 7.1 launcher 护栏与 seed

`scripts/run_q35_122b_a10b_bf16_ipc.sh` 已增加并验证：

- `SHARE_MEGATRON_BASE=true` 时强制：`PARAM_OFFLOAD=false`、`VERL_CONTIGUOUS_MOE_EXPERTS=1`、`MOE_BACKEND=triton`、`VERL_TEST_NATIVE_NORM_ADD_FP32=0/false`、无 `expandable_segments`；违反时在提交 Ray 前退出 `2`。实测：
  - `VERL_CONTIGUOUS_MOE_EXPERTS=0` → rc=2，`Shared base requires VERL_CONTIGUOUS_MOE_EXPERTS=1 (zero-copy MoE storage)`
  - `MOE_BACKEND=flashinfer` → rc=2，`Shared base requires MOE_BACKEND=triton (no FlashInfer swap_w13_to_w31 copy)`
  - `VERL_TEST_NATIVE_NORM_ADD_FP32=1` → rc=2，`Shared base is incompatible with VERL_TEST_NATIVE_NORM_ADD_FP32=1`
  - `PARAM_OFFLOAD=true` → rc=2，`Shared base requires PARAM_OFFLOAD=false`
  - `VERL_TEST_NATIVE_NORM_ADD_FP32=false` → render rc=0。
  - 证据：`guardrail-checks/guard_tests.txt`。
- 去掉硬编码 seed：`SEED=${SEED:-42}`，并传给 `data.seed`、`actor_rollout_ref.actor.data_loader_seed`、`actor_rollout_ref.actor.megatron.seed`（ref 通过 Hydra select 继承）、`actor_rollout_ref.rollout.seed`、`critic.megatron.seed`、`reward.reward_model.rollout.seed`。`SEED=123` render 验证值均为 123（证据：`guardrail-checks/seed_render_123.txt`）。

### 7.2 acceptance runner 三节点 fixture 同步预检

`scripts/run_q35_122b_acceptance_case.sh` 在创建 output/render/提交 Ray 之前，对 `DATA`、`VERL_TRAIN_PARITY_FIXED_RESPONSES`、`VERL_PRECISION_CLOSURE_FIXTURE`（非空时）在三节点容器内执行 `sha256sum`，任一节点缺失或 sha 不一致即写 `precheck.log`、`exit-code=4` 并退出，不启动模型。实测仅 node1/node3 有临时文件、node2 缺失时：

`PRECHECK_FAIL label=DATA ... missing node1=7f9d6e24... node2=MISSING node3=7f9d6e24...`，rc=4，未提交 Ray（证据：`guardrail-checks/precheck_node2_missing.log`）。runner 也新增 `SEED`、`VERL_TEST_NATIVE_NORM_ADD_FP32`、`FULL_DETERMINISM`、`VLLM_CUDAGRAPH_MODE`、`VLLM_GDN_DECODE_KERNEL` 透传。

### 7.3 第一版归档小瑕疵修复

- `RUN_A_SUMMARY.json` 的 `resume_run_snapshot` 已从旧的 `running_or_not_finalized` 更新为 Run B 最终 `exit_code=0`、`state=PASS_RESUME_REBIND`、PEFT/optimizer/RNG 加载与审计计数、以及 `optimizer_state_before`/`adapter_before` 与 Run A step2 一致的核对结果。
- `RUN_B_SUMMARY.json` 已补 `memory.aligned_peak_gib=312.426`、`memory.aligned_peak_local=2026-12-18T23:57:37.948503`，逐节点峰值和 `312.812 GiB`。
- `ACCEPTANCE_SUMMARY.md` 的 `3 rank×?` 已改为精确计数：Run A `MEGATRON_BASE_AUDIT_OK=30 = 3 rank×(after_adapter_sync 5 次 + before_remove_lora 5 次)`；content audit `33 = after_bind 3 + before_remove_lora 15 + after_adapter_sync 15`；Run B `MEGATRON_BASE_AUDIT_OK=12 = 3 rank×2 类阶段各 2 次`，content audit `15`。
- 修复后重跑 12 文件 CPU 定向测试：**150 passed, 63 warnings in 24.96s**，见 `cpu_tests_full_after_fixes.log`；launcher 改动不涉及 3B/27B 脚本。

### 7.4 余量与未覆盖边界（不夸大结论）

- **内存余量小**：121.69 GiB/node 上限下，Run A node1 峰值 106.592 GiB（余量约 15.1 GiB），Run B node1 峰值 108.585 GiB（余量约 13.1 GiB）；这是 64-token 固定响应小负载。长序列、更大 batch、更多并发序列会显著提高激活/optimizer/KV 占用，存在 OOM 风险，当前未做长序列/大 batch 压力验收。
- **训练覆盖范围**：LoRA 仅覆盖 attention/GDN 投影（`linear_qkv`、`linear_proj`、`in_proj`、`out_proj`，rank 8/alpha 32），未启用 routed experts 的 `linear_fc1`/`linear_fc2` LoRA（刻意保持 MoE 共享基座零拷贝）；不声称 MoE router/expert 微调精度。
- **待补测试**：真实 `CALCULATE_LOG_PROBS=true` 非零梯度、fixed greedy、外部 `ADAPTER` 加载、PIECEWISE CUDA Graph 尚未完成（截至本节写入时；后续结果见追加节，不改写本节历史）。第一版已完成的 Run A/B 固定响应训练使用 `CALCULATE_LOG_PROBS=false`，只证明固定响应下的非零梯度/更新/恢复路径，不等同于真实 rollout logprob 路径。

## 8. 第二版追加验收（2026-12-19 宿主机 00:13–）

本节只追加后续实测结果，不覆盖前面历史记录；失败或中止的 run 目录原样保留、不复用。

### 8.1 Run B resume 差异诊断（PASS，精确复现 Run B）

- 诊断 run：`acc122b-resume3-diag-20261219-001301`（与 Run B 相同的 step2 快照、`TOTAL_STEPS=3`、`SAVE_FREQ=3`；新增固定响应 `step_index`/`input_sha256` 日志）。
- 验收：`render.exit-code=0`、`exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`。
- 固定响应日志：`TRAIN_PARITY_FIXED_RESPONSES applied count=3 step_index=2 scores=[1.0, 0.0, 0.0] input_sha256=9f41e6d6...`；按 `apply_chat_template(add_generation_prompt=True, enable_thinking=False)` 独立计算 prompt2 + fixture index2 的 88+64 token 拼接哈希与它完全一致，排除了 step 索引/输入行选择错误。
- 与 Run B 对比：step3 的全部日志指标一致（`global_seqlen/mean=456.0`、`actor/entropy=0.42244753241539`、`actor/grad_norm=3.9689102172851562`、reward mean `0.33333334`、advantages max/min `1.1546985/-0.5773493`、`timing_s/step=56.08`），三个 rank 的完整 parity dump JSON 与 Run B 逐字节相等。
- 关键状态核对：Run B/诊断 run 的 `adapter_before`、`optimizer_state_before`（9,330,688 元素、176 tensor）sha256 均与 Run A step2 结束态在三 rank 逐项一致；三 run 的 9 个 `(stage, sampled_elements)` base `content_sha256`/`version_sha256` 组合也全部一致。
- 诊断 run 整节点内存峰值：node1/2/3 `110.347/99.445/101.728 GiB`，逐节点峰值和 `311.519 GiB`，8 秒对齐峰值 `307.602 GiB`；node1 余量约 `11.3 GiB`。
- 结论边界：resume 路径本身是确定可复现的；目前差异只缩小到 **fresh 连续运行到 step3** 与 **resume 到 step3** 之间未被 adapter/base/optimizer/输入哈希覆盖的隐藏状态或数值路径差异，fresh 4-step 诊断正在重试确认，尚未把它归因到某个具体组件。证据：`runB-diag-metadata/`、`RUN_B_DIAG_SUMMARY.json`。

### 8.2 `CALCULATE_LOG_PROBS=true` 固定响应非零梯度（PASS）

- Run：`acc122b-logprob-true-20261219-004059`
- 配置：`DATA=train-parity-4prompts.parquet`、`VERL_TRAIN_PARITY_FIXED_RESPONSES=fixed-responses-122b.json`（单步 3 条 64-token 响应，scores `[1,0,0]`）、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`MAX_RESPONSE_LENGTH=64`、`TEMPERATURE=1.0`、`IGNORE_EOS=true`、`CALCULATE_LOG_PROBS=true`、`SHUFFLE=false`、`ENFORCE_EAGER=true`、`RESUME_MODE=disable`、seed 42。
- 验收：`render.exit-code=0`、`exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`。
- 固定响应/rollout：`TRAIN_PARITY_FIXED_RESPONSES applied count=3 step_index=None scores=[1.0, 0.0, 0.0] input_sha256=cf70ab45...`；3 条 rollout 输出为 `The final answer is \boxed{917}.`、`The final answer is \boxed{0}.`、`The final answer is \boxed{1}.`，score `1/0/0`；`actor/old_logprobs_mismatch_count=0`。
- 训练指标：`global_seqlen/mean=447.0`、`prompt_length/mean=85.0`、`response_length=64`、`actor/entropy=0.42552241683006287`、`actor/grad_norm=3.895411968231201`、reward mean `0.33333334`（min/max `0/1`）、advantages max/min `1.1546985/-0.5773493`、`timing_s/step=56.50`（gen `24.00`、old_log_prob `20.99`、update_actor `9.55`、update_weights `0.85`）。
- 非零更新（parity dump，三 rank 全部 `update_successful=true`）：`adapter_before` 与 `adapter_after` sha256 全部改变，adapter delta l2 rank0/1/2 = `0.016810/0.017052/0.017120`（max_abs 约 `1.0e-5`）；optimizer 从初始空态更新为 9,330,688 元素/176 tensors，optimizer delta l2 = `0.037509/0.056415/0.073557`；三 rank grad l2 = `1.461140/2.197581/2.865299`。
- 单基座审计：三 rank `MEGATRON_META_BASE_BOUND` 且 `copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK=12`、`FAIL=0`、`MEGATRON_BASE_CONTENT_AUDIT=15`，`before_remove_lora`/`after_adapter_sync` 的 base content/version hash 均稳定。
- 整节点内存峰值（2 s 监控）：node1 `109.322 GiB`、node2 `100.277 GiB`、node3 `106.689 GiB`；逐节点峰值和 `316.288 GiB`；8 秒对齐峰值 `315.438 GiB`（node1/2/3 分量 `108.472/100.277/106.689 GiB`）。node1 峰值余量约 `12.37 GiB`（121.69 GiB 上限）。
- 证据：`logprob-true-metadata/`（含 `run.log.gz`、三 rank parity dump、rollout、command/env）；机器摘要 `LOGP_TRUE_SUMMARY.json`。

### 8.3 fixed greedy 第一次尝试（FAIL，保留不复用）

- Run：`acc122b-greedy-20261219-002116`
- 配置：`DATA=train-parity-4prompts.parquet`、`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`、`IGNORE_EOS=false`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`SHUFFLE=false`、`CALCULATE_LOG_PROBS=true`、`ENFORCE_EAGER=true`、`RESUME_MODE=disable`，rollout 写入 `output/$RUN/rollout`；无固定响应覆盖。
- 生成结果：3 条输出逐字一致，文本长度 101、文本 sha256 `d8ca569960beff1c63b7e801f7a38b57734d9aaab5e0a4cd68e06cc03d76a921`（3 条在 `rollout-1.jsonl`），因 64-token 截断未写出 `\boxed{}`，score 均为 0；`actor/entropy=0.0`、`global_seqlen/mean=447`。
- 严格判据结果：虽然 `render.exit-code=0` 且 `exit-code=0`，但日志在收尾阶段出现 `Worker proc VllmWorker-1 died unexpectedly (exit code: None)`，按既定“任意 worker died unexpectedly 即失败”的规则记为 **FAIL**，不宣称 greedy PASS。
- 内存峰值：node1/2/3 `107.773/99.189/101.812 GiB`，逐节点峰值和 `308.774 GiB`，8 秒对齐峰值 `302.663 GiB`。
- 处理：证据保留在 `failed-greedy-attempts/acc122b-greedy-20261219-002116/`，不复用该目录；相同配置用新 run 名重试的结果在后续追加节记录。

### 8.4 fresh 4-step 诊断第一次尝试（FAIL，启动阶段 vLLM IPC 超时，保留不复用）

- Run：`acc122b-fresh4-diag-20261219-002914`（`TOTAL_STEPS=4`、`SAVE_FREQ=2`、固定响应 multi fixture、parity dump）。
- 结果：`render.exit-code=0`、`exit-code=1`；训练尚未开始。node2 的 vLLM `Worker_PP1` 在 `request_base_ipc` 接收 handle 时 300 s 超时（`zmq.error.Again: Resource temporarily unavailable`），尽管 actor 侧记录已向 `pp-1.sock` 交付 handles；node1/node3 vLLM bind 成功。失败发生在 IPC 初始化阶段，不是训练/数值错误。
- 处理：元数据与 `run.log.gz` 保留在 `failed-attempt-metadata/fresh4-ipc-timeout-acc122b-fresh4-diag-20261219-002914/`，不复用目录；使用全新 run 名重试（结果见后续追加节）。

### 8.5 fixed greedy 重试（PASS）

- Run：`acc122b-greedy-retry-20261219-010258`
- 配置与第一次失败尝试相同（`TEMPERATURE=0`、`MAX_RESPONSE_LENGTH=64`、`IGNORE_EOS=false`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`SHUFFLE=false`、`CALCULATE_LOG_PROBS=true`、`ENFORCE_EAGER=true`、`RESUME_MODE=disable`，新 run 名）。
- 验收：`render.exit-code=0`、`exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`（收尾没有再出现第一次尝试的 worker death）。
- 输出：3 条输出逐字一致（unique=1），文本长度 101、sha256 `d8ca569960beff1c63b7e801f7a38b57734d9aaab5e0a4cd68e06cc03d76a921`，score `0/0/0`（64-token 截断），与第一次尝试以及同一 tokenizer/prompt 的贪心输出一致；`actor/entropy=0.0`、`actor/grad_norm=0.0`、`global_seqlen/mean=447`。
- 内存峰值（2 s 监控）：node1 `106.715 GiB`、node2 `100.217 GiB`、node3 `102.563 GiB`；逐节点峰值和 `309.495 GiB`；8 秒对齐峰值 `309.202 GiB`（分量 `106.421/100.217/102.563 GiB`）。
- 证据：`greedy-metadata/`、`GREEDY_RETRY_SUMMARY.json`；第一次失败的目录仍保留在 `failed-greedy-attempts/`。

### 8.6 fresh 4-step 诊断第二次尝试（FAIL，启动阶段 vLLM IPC 超时，保留不复用）

- Run：`acc122b-fresh4-diag-retry-20261219-005043`（相同 fresh 4-step 配置、全新 run 名）。
- 结果：`render.exit-code=0`、`exit-code=1`；训练尚未开始。这次是 node3 的 vLLM `Worker_PP2` 在 `request_base_ipc` 300 s 超时（`zmq.error.Again: Resource temporarily unavailable`），actor 侧同样已记录向 `pp-2.sock` 发送 handles，node1/node2 bind 成功。
- 两次失败的共同特征：actor 的 `send_pyobj` 返回并打印 `handles delivered` 后 socket 立即 `close(0)`；最大可能是大 payload 尚未完全传给 receiver 时被 linger=0 丢弃。证据保留在 `failed-attempt-metadata/fresh4-ipc-timeout-acc122b-fresh4-diag-retry-20261219-005043/`，不复用目录。

### 8.7 共享基座 IPC server 关闭顺序修复（代码已同步，待重跑验证）

- 改动文件：`code/verl/verl/workers/rollout/vllm/utils/direct_base_ipc.py`（实验根目录三节点同 sha256 `0524ec0b972c446ba0822c692954a58b43abccc9c1a6b01ed1109404e3dcf0be`）。
- `MegatronBaseIPCServer` 在 `bind()` 前设置 `zmq.LINGER=300000`，发送后使用 `close()` 而不是 `close(0)`，让较大的 CUDA handle payload 在关闭前传输完；不改协议、不改训练数值路径，3B/27B 共享基座同样受益于该稳定性修复。
- 验证：IPC 修复后的 fresh 4-step 诊断 run 已排队，结果见第 9 节。

### 8.8 第二版追加项完成情况（详见第 9 节）

- 外部 `ADAPTER` 加载与 `ENFORCE_EAGER=false`/`VLLM_CUDAGRAPH_MODE=PIECEWISE` 的单步组合测试已 PASS（见 9.1）。
- IPC 修复后的 fresh 4-step 诊断已完成：启动不再超时、4 步与 Run A 逐位一致，但收尾出现 vLLM worker death，严格判据记为 FAIL 并保留现场（见 9.2）。
- 最终 CPU 回归、README/05 文档、patch、SHA256SUMS 已在本目录与归档根目录统一更新。

## 9. 第二版追加验收（2026-12-19）

### 9.1 外部 `ADAPTER` + `PIECEWISE` CUDA Graph 单步（PASS）

- Run：`acc122b-adapter-piecewise-20261219-011131`
- 配置：`ADAPTER=/workspace/learning/pp3-single-opt/acceptance_snapshots/acc122b-step2-snapshot-20261218-234045/global_step_2/actor/model/huggingface/adapter`、`DATA=train-parity-4prompts.parquet`、`VERL_TRAIN_PARITY_FIXED_RESPONSES=fixed-responses-122b.json`（单步 3 条 64-token 响应，scores `[1,0,0]`）、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`CALCULATE_LOG_PROBS=true`、`ENFORCE_EAGER=false`、`VLLM_CUDAGRAPH_MODE=PIECEWISE`、`MAX_RESPONSE_LENGTH=64`、`TEMPERATURE=1.0`、`IGNORE_EOS=true`、`SHUFFLE=false`、`RESUME_MODE=disable`、seed 42。
- 验收：`render.exit-code=0`、`exit-code=0`；`Worker proc ... died unexpectedly=0`、`Traceback=0`、`ERROR=0`。
- 外部 adapter 加载：3 个 rank 均出现 `Loading adapter weights from: .../global_step_2/.../adapter`；三 rank parity dump `adapter_before.sha256` 分别为 `68e57114...`、`4525c727...`、`0ad58807...`，与 Run A step2 `adapter_after` 逐位一致。新进程 optimizer 初始为空（`optimizer_state_before.numel=0`），更新后为 `9,330,688` 元素且 `optimizer_state_delta.l2` 三 rank `0.029752/0.055910/0.077392`；`update_successful=true`×3，`adapter_delta.l2=0.017923/0.018230/0.018356`，`grad.l2=1.308912/2.459613/3.404744`。
- 训练指标：`global_seqlen/mean=447.0`、`prompt_length/mean=85.0`、`response_length=64`、`actor/old_logprobs_mismatch_count=0`、`actor/entropy=0.44893530011177063`（外部 step2 adapter 权重，故与 fresh 初始 LoRA 的 0.425522 不同）、`actor/grad_norm=4.399457931518555`、`actor/pg_loss=5.960464477539063e-08`、`critic/rewards/mean=0.3333333432674408`（min/max `0/1`）、advantages max/min `1.1546985/-0.5773493`。3 条 rollout 输出为 `\boxed{0}.`、`\boxed{1}.`、`\boxed{917}.`（与 logprob-true 同一输出集合，行顺序不同，score 均值 1/3；训练使用的 fixed override 仍为 3 条 `[1,0,0]` 响应）。
- PIECEWISE 验证：三 rank 均确认 `cudagraph_mode=PIECEWISE`；`Capturing CUDA graphs (PIECEWISE) 8/8`，`Graph capturing finished in 8 secs`，capture 内存增量分别 `0.06 GiB`（PP0）/`0.27 GiB`（PP1）/`0.16 GiB`（PP2），无 OOM/图捕获失败。该 run 仅有 1 个冷启动 step，`timing_s/gen=28.795`、`old_log_prob=12.409`、`update_actor=8.631`、`update_weights=0.824`、`step=51.808`，不能据此单独声称相对 eager 的稳态加速倍数；需按方案用 4-step 稳态中位数做对照。
- 共享基座审计：`MEGATRON_META_BASE_BOUND`×3，`bound_bytes=82.819/80.391/81.916 GB`，`copied_base_bytes=0`；`MEGATRON_BASE_AUDIT_OK=12`、`FAIL=0`、`MEGATRON_BASE_CONTENT_AUDIT=15`；三 rank base content/version hash 在 bind/adapter sync/remove-lora 阶段保持一致。
- 内存峰值（2 s 整节点监控）：node1 `106.936 GiB`、node2 `99.849 GiB`、node3 `102.719 GiB`；逐节点峰值和 `309.504 GiB`；8 秒对齐峰值 `309.018 GiB`（分量 `106.936/99.849/102.234 GiB`）；node1 距 121.69 GiB 上限余量约 `14.75 GiB`。证据：`adapter-piecewise-metadata/`、`ADAPTER_PIECEWISE_SUMMARY.json`。

### 9.2 IPC 修复后的 fresh 4-step 诊断（IPC 修复有效；全部 4 步与 Run A 逐位一致；收尾 worker death 使严格判据为 FAIL）

- Run：`acc122b-fresh4-diag-ipcfix-20261219-012040`（新 run 名；不覆盖此前两次 IPC 超时失败现场）。
- 配置：`TOTAL_STEPS=4`、`SAVE_FREQ=2`、`CALCULATE_LOG_PROBS=false`、`DATA=train-parity-4prompts.parquet`、`VERL_TRAIN_PARITY_FIXED_RESPONSES=fixed-responses-multi-122b.json`、`MAX_RESPONSE_LENGTH=64`、`TEMPERATURE=1.0`、`IGNORE_EOS=true`、`SHUFFLE=false`、`ENFORCE_EAGER=true`、`RESUME_MODE=disable`、seed 42；`direct_base_ipc.py` linger 修复在宿主 experiment/archive 及三节点同 sha256 `0524ec0b...`。
- IPC 修复验证：启动阶段不再出现 `request_base_ipc` 300 s 超时或 `zmq.error.Again`；三节点均 `Megatron base IPC handles delivered`，训练完成全部 4 步并保存 `global_step_2`/`global_step_4`；`MEGATRON_META_BASE_BOUND`×3、`MEGATRON_BASE_AUDIT_OK=30`、`FAIL=0`、`MEGATRON_BASE_CONTENT_AUDIT=33`。
- 四步训练指标（与 Run A 逐项一致）：
  - step1：`global_seqlen/mean=447`、`actor/entropy=0.42552241683006287`、`actor/grad_norm=3.895411968231201`、`timing_s/step=47.786`（gen 22.844、old_log_prob 14.341、update_actor 8.625、update_weights 0.865）。
  - step2：`global_seqlen/mean=444`、`actor/entropy=0.45237764716148376`、`actor/grad_norm=4.581155776977539`、`timing_s/step=31.291`（gen 12.089、old_log_prob 5.900、update_actor 8.378、update_weights 0.837）。
  - step3：`global_seqlen/mean=456`、`actor/entropy=0.4106636345386505`、`actor/grad_norm=3.664928674697876`、`timing_s/step=19.308`（gen 12.103、old_log_prob 1.646、update_actor 4.674、update_weights 0.817）。
  - step4：`global_seqlen/mean=480`、`actor/entropy=0.45999374985694885`、`actor/grad_norm=4.367954254150391`、`timing_s/step=21.772`（gen 12.090、old_log_prob 1.642、update_actor 4.646、update_weights 0.823）。
- parity/结论：三 rank × 4 步共 12 条 parity dump 记录与 Run A **逐字段、逐字节相等**（`all_3ranks_4steps_exact_equal_to_runA=true`）；step3 `adapter_before` 三 rank 哈希与 Run A step2 `adapter_after` 一致（`68e57114.../4525c727.../0ad58807...`），step3 `adapter_after` 三 rank 哈希与 Run A step3 一致（`a0e15b44.../c440b563.../02fdf2dc...`）。结合 Run B 与 Run B 诊断逐字节一致、而 Run B/诊断 step3 `entropy=0.42244753241539`/`grad_norm=3.9689102172851562` 不同，**差异确定缩小到 resume 路径的隐藏状态/数值路径，不是 fresh 启动、vLLM rollout、输入哈希或步计数本身**；仍未定位到具体隐藏状态（列为未决边界，不伪造归因）。
- 严格判据：`render.exit-code=0`、`exit-code=0`、`Traceback=0`，但 `run.log` 在 step4 完成、`Final validation metrics: None` 之后的 vLLM teardown 阶段出现 1 条 `ERROR ... Worker proc VllmWorker-2 died unexpectedly (exit code: None)`（`Worker proc ... died unexpectedly=1`、`ERROR=1`；Ray job 仍 `SUCC`）。按“不得出现 Worker proc died unexpectedly/Traceback/ERROR”的严格成功判据统计为 **FAIL_STRICT_TEARDOWN_WORKER_DEATH**，不计入干净验收 PASS，不复用目录；这与第一次 greedy 的收尾 worker death 类似但未影响四步数值/parity 证据。现场保留在 `failed-attempt-metadata/fresh4c-teardown-worker-death-acc122b-fresh4-diag-ipcfix-20261219-012040/`、`FRESH4_IPC_FIX_SUMMARY.json`。
- 内存峰值（2 s 整节点监控）：node1 `108.841 GiB`、node2 `101.647 GiB`、node3 `107.244 GiB`；逐节点峰值和 `317.732 GiB`；8 秒对齐 `304.935 GiB`（分量 `96.044/101.647/107.244 GiB`）；node1 距 121.69 GiB 余量约 `12.85 GiB`（4 步含保存的观测边界）。

### 9.3 第二版最终状态与边界

| 验收项 | 结果 | 关键证据/说明 |
|---|---|---|
| Run A（4 步非零训练+保存） | PASS | `acc122b-train4fixedsave2-20261218-234045`；`RUN_A_SUMMARY.json`、`runA-metadata/` |
| Run B（resume/rebind） | PASS | `acc122b-resume3-snap-20261218-235129`；`RUN_B_SUMMARY.json`、`runB-metadata/` |
| Run B 诊断（resume 可复现） | PASS | `acc122b-resume3-diag-20261219-001301`；与 Run B parity 逐字节一致；`RUN_B_DIAG_SUMMARY.json`、`runB-diag-metadata/` |
| `CALCULATE_LOG_PROBS=true` 非零梯度 | PASS | `acc122b-logprob-true-20261219-004059`；`LOGP_TRUE_SUMMARY.json`、`logprob-true-metadata/` |
| 固定 greedy | PASS（重试）；首次 FAIL 保留 | `acc122b-greedy-retry-20261219-010258`；`GREEDY_RETRY_SUMMARY.json`、`greedy-metadata/`、`failed-greedy-attempts/` |
| 外部 `ADAPTER` + `PIECEWISE` CUDA Graph | PASS | `acc122b-adapter-piecewise-20261219-011131`；`ADAPTER_PIECEWISE_SUMMARY.json`、`adapter-piecewise-metadata/` |
| fresh 4-step 诊断 + IPC 修复验证 | parity 与 Run A 全等；严格判据 FAIL（收尾 worker death） | `acc122b-fresh4-diag-ipcfix-20261219-012040`；`FRESH4_IPC_FIX_SUMMARY.json`、`failed-attempt-metadata/fresh4c-teardown-worker-death-*/`；IPC 超时已消除 |
| CPU 12 文件定向回归（最终） | **150 passed, 63 warnings in 17.20s** | `cpu_tests_full_final.log` |
| native-contig/shared 双基座 parity | 不适用（128 GB/node 无法同时容纳双 stage） | 不伪造 A/B |
| 1410-prompt one-epoch 长训练 | 未启动 | 等待用户选择 |
| 其余运行边界 | 记录 | node 余量约 12.85–14.75 GiB（依 run 配置）；PIECEWISE 仅单步验证，未做稳态加速 A/B；resume 隐藏状态未定位；fresh4c 收尾 worker death 按严格判据保留为 FAIL；未覆盖更长序列/大 batch/更高并发压力验收 |

- 代码/脚本同步：`trainer_base.py`（debug log 字段，三节点+archive 同 sha256 `a18eefc2...`）、`direct_base_ipc.py`（linger 修复，四份同 `0524ec0b...`）、launcher（`fe0f29eb...`）、acceptance runner（`5b8a1b20...`）均已同步三节点与 archive；没有修改已验证的 3B/27B launcher 或 precision-closure 脚本。
- 归档补丁：`patches/05-qwen35-122b-moe-ipc.diff` / `.stat` 由 base commit `065f5d3` 重新生成，覆盖本轮 16 个源码/脚本/诊断文件（含 acceptance runner、trainer_base debug logging、direct_base_ipc linger 修复）。`SHA256SUMS` 按当前归档全量文件重算。


## 10. 收尾 worker death 定性与修复（2026-12-19，宿主本地 02:01–02:40）

### 10.1 定性（基于 fresh4c 保留现场）

- 现象：仅 node3（`ip=192.168.2.2`）报 `ERROR [multiproc_executor.py:314] Worker proc VllmWorker-2 died unexpectedly (exit code: None)`，时间在 step4 保存、`Final validation metrics: None` 之后，与三个训练 rank 的 `SubprocPool unclean exit` 同一秒。
- `exit code: None` 的含义：vLLM 监视线程在 worker 进程 sentinel 触发的瞬间读 `proc.exitcode`，此时子进程尚未被回收，所以恒为 `None`；它不表示崩溃。
- worker 自身没有输出任何一条退出路径日志：既没有 death pipe EOF 的 `Parent process exited, terminating worker queues`，也没有收到 SIGTERM 的 `WorkerProc was terminated`，更没有 `WorkerProc failed` 的异常栈。
- 对比：Run A、Run B、logprob_true、greedy、adapter+PIECEWISE 五次通过的运行，非头节点在收尾阶段同样没有任何输出。即非头节点的 worker 一直是在 Ray 回收 actor 时被动结束的，只是先后顺序不同。
- 结论：这是 job 结束后 Ray 强制回收 rollout actor 时的**收尾顺序竞争**，与 IPC、共享基座、训练正确性无关。谁先给 worker 发了信号（Ray 回收进程树的具体顺序）没有拿到直接证据：node3 的 Ray worker 日志已不在保留范围内，宿主 `dmesg` 无 segfault/OOM 记录。

### 10.2 修复

- `verl/trainer/ppo/v1/trainer_base.py`：`fit()` 在训练**正常完成**后调用已有的 `LLMServerManager.shutdown_servers()`（verl 上游为 precision-closure 入口准备的同一流程）：先对所有节点执行 `prepare_shutdown_engine`，把 headless executor 标记为 `shutting_down=True`，再按节点顺序 `shutdown_engine`。训练抛异常时不执行，避免掩盖原始错误。
- 开关：`VERL_ROLLOUT_GRACEFUL_SHUTDOWN=1`；仅 `run_q35_122b_a10b_bf16_ipc.sh` 默认开启（取值可覆盖），3B/27B 脚本与默认行为不变。colocate 模式下没有独立 server actor，该调用为空操作。
- 新增单测 5 条（`tests/trainer/ppo/v1/test_trainer_base_on_cpu.py`，共 28 passed）：默认关闭、正常完成后按“标记 → 关闭”顺序调用、`fit` 失败时不调用、关闭失败/超时只告警不抛错。
- 三节点与 archive 同步后 sha256：`trainer_base.py` `0f74dfc4...`、测试文件 `1b526060...`、launcher `aa1d259b...`。

### 10.3 验证运行（4 次，严格判据全部 PASS）

链式脚本在 tmux 会话 `teardownfix` 中脱离终端运行，每次使用新 run 名，均经 acceptance runner 留存 command/env/seed/log/exit-code。

| run | 配置 | render/exit | worker died / Traceback / ERROR | 优雅关闭日志 | step2–4 `timing_s/step` 中位数 | node1/2/3 峰值 GiB |
|---|---|---|---|---|---|---|
| `acc122b-teardownfix-fresh4-a-20261219-020140` | fresh4c 同配置：4 步、save_freq 2、固定响应、eager | 0 / 0 | 0 / 0 / 0 | 3 节点 `ok` | 25.61 s | 108.309 / 101.175 / 105.238 |
| `acc122b-teardownfix-fresh4-b-20261219-020140` | 同上 | 0 / 0 | 0 / 0 / 0 | 3 节点 `ok` | 21.75 s | 106.513 / 99.792 / 102.479 |
| `acc122b-teardownfix-fresh4-c-20261219-020140` | 同上 | 0 / 0 | 0 / 0 / 0 | 3 节点 `ok` | 21.85 s | 107.974 / 98.206 / 103.663 |
| `acc122b-teardownfix-piecewise4-20261219-020140` | 4 步、`CALCULATE_LOG_PROBS=true`、`PIECEWISE` | 0 / 0 | 0 / 0 / 0 | 3 节点 `ok` | 25.66 s | 109.340 / 98.705 / 102.484 |

- 数值一致性：四次运行每一步的 `actor/entropy`、`actor/grad_norm` 与 Run A / fresh4c 完全相同（如 step3 `entropy=0.4106636345386505`、`grad_norm=3.664928674697876`）。
- 未覆盖：这四次没有设置 `VERL_TRAIN_PARITY_DUMP_DIR`，**没有生成 adapter/梯度 parity dump**，所以“与 Run A 逐字节一致”的结论只到指标层面。修复本身只在训练结束后新增一次调用，不进入训练路径。
- 统计意义：该竞争此前约 7 次运行出现 1 次；修复后 3 次同配置加 1 次 PIECEWISE 均无报错，且每次都留下了显式的优雅关闭日志，说明收尾不再依赖 Ray 的回收顺序。3 次样本不足以给出“发生率为 0”的结论。
- 证据：`teardownfix-metadata/<run>/`（command、env、exit-code、`run.log.gz`、memory-monitor.log）与 `teardownfix-metadata/TEARDOWN_FIX_SUMMARY.txt`。

### 10.4 这批运行给出的稳态基线（固定响应，3 序列 × 64 token）

- `timing_s/gen` 在四次运行中恒为 `12.08–12.10 s`（step1 除外，含预热），固定响应路径下不随 step 变化。
- step2 与 step4 含 checkpoint 保存，`gen` 为 `12.1–20.1 s`；step3 是唯一不含保存的步，四次均为 `18.9–19.0 s`。
- 步耗时的波动主要来自 `timing_s/old_log_prob`（`1.6–22.3 s`），不是 `update_actor`（稳定在 `4.3–4.4 s`，step1–2 为 `8.1–8.6 s`）。
- PIECEWISE 相对 eager 在这个负载上看不出差别（step3：`18.93 s` 对 `18.9–19.0 s`；`gen` 均约 `12.1 s`）。3 序列 × 64 token 远未到 CUDA Graph 能体现开销差距的规模，不能据此判断 PIECEWISE 在更大并发下无效。
- “稳态中位数耗时达标”目前没有约定目标值；上表数值先作为基线记录。

## 11. 第三轮：真实结束符、长序列与第三关（2026-12-19 07:45 – 2026-12-20）

内存规则：峰值 ≤112.0 GiB 通过；112.0–115.0 GiB 为预警区，只算单次压力探测；≥115.0 GiB 为硬红线。本轮默认开启 `EMPTY_CACHE_PER_MICRO_BATCH=1`、`ENTROPY_CHUNKING=true`、`LOGPROB_ENTROPY=0`、`CHUNKED_LOGPROBS=1`、`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`。

### 11.1 第二关补充项

| run | 内容 | render/exit | 结论 | 峰值 GiB（node1 / node2 / node3） |
|---|---|---|---|---|
| `acc122b-g2b-realeos6-20261219-074503` | 真实 EOS，6 步 | 0 / 0 | PASS | 108.9（最高节点） |
| `acc122b-g2b-longctx-1k-20261219-184317` | 1k 输入，4 步 | 0 / 0 | 跑完；峰值在预警区 | node3 114.2 |
| `acc122b-g2d-chunk-2k-20261219-222143` | 2k 输入，小批 3 | 0 / 0 | 跑完；峰值在预警区 | node1 113.16 |
| `acc122b-g2f-mb1-2k-20261220-034106` | 2k 输入，小批 1 | 0 / 0 | 跑完；峰值在预警区 | node1 114.02，node3 108–109.5 |
| `acc122b-g2f-mb1-longctx-4k-20261220-040512` | 4k 输入，不设红线 | — / 1 | 第 1 步参数更新时出错：node1 主机内存不足，Ray 节点内存保护杀掉训练进程；无显存不足异常 | 118.42 / 114.53 / 113.63 |
| `acc122b-g2f-mb1-longctx-mixed-20261220-040512` | 1k/2k/4k 混合，不设红线 | — / 1 | 跑完 2 步，第 3 步出错，原因同上 | 120.74 / 112.79 / 115.15 |

- 设 115 GiB 红线时的 4k 与混合档结果（均被看门狗停掉，未通过）：`acc122b-g2c-noent-longctx-4k-20261219-204523` node3 115.85；`acc122b-g2d-chunk-longctx-4k-20261219-222143` node3 118.42、node1 114.58；`acc122b-g2e-gc-longctx-4k-20261219-231541` node3 115.48；`acc122b-g2e-gc-longctx-mixed-20261219-231541` node1 115.02。
- 长序列 fixture 每步组内得分相同，梯度为 0，只能验证内存与真实结束。
- 边界：2k 以内的输入可以跑完但峰值落在预警区；超过 2k 目前在 node1 上失败。

### 11.2 分段对数概率路径的精度

- CPU 与 GPU 单元测试通过：前向最大差 3.8e-6，反向梯度最大相对偏差 0.39%（bf16）。
- 贪心对照（`acc122b-greedy-ref/chunk-fixed4-20261219-222143`）判定通过，但该对照梯度范数全为 0，只对前向有验证力。

### 11.3 第三关：未通过，原因在数据

- `acc122b-g3-prelim-pool8x3-20261219-231541`（8 题 × 3 条，3 并发）：第 14 步前后停止，不计结果。其逐步 `critic/score/mean` 13 步全为 1.0。
- `acc122b-g3-fb-pool16x48-20261220-040512`（16 题 × 3 条，48 并发）：第 1 步生成期间由代理停止，不计结果。
- 训练池 `train-pool-v2.parquet` 上，完整答完的回答全部得 1.0：真实 EOS 6 步运行 6 步均值均为 1.0；上述初步运行 13 步均为 1.0；`acc122b-perf-decode-seq18-20261219-074503` 中答完的 25 条全部正确，另 29 条得 0 是因为回答上限 512 被截断。同组得分相同使优势为 0、梯度为 0。
- 初步运行留下的第 10 步 adapter（已取回归档到 `artifacts/acc122b-g3-prelim-pool8x3-20261219-231541/`，二进制不入库）：456 个张量，228 个 `lora_B` 全部恰好为 0，228 个 `lora_A` 全部非零。静态检查脚本 `diagnostics/adapter_static_check.py`，输出 `ADAPTER_STEP10_STATIC_CHECK.txt`。
- 训练机制本身的对照：`acc122b-emptycache-parity-fixed4-20261219-074503` 第 4 步 adapter 的 `lora_B` 有 98.9% 非零。
- `filter631.parquet`（631 道筛选题）的通过率摸底 `acc122b-screen-filter631-48x1-20261220-044238` 在第 1 步生成期间停止（回答过长，生成过慢），没有得到通过率。
- 第三关硬门槛核对、50 条固定评估、adapter 加载验证均未进行。

### 11.4 性能定位

见 [PERF_DIAGNOSIS_122B.md](PERF_DIAGNOSIS_122B.md)。要点：每步耗时中生成占 89%–95%；并发 16 时每生成一个 token 的一步 0.84 秒，其中按实测带宽算的读权重下限为 0.45 秒；并发 1 时实测 0.32 秒、下限 0.09 秒；分段 CUDA Graph 在 16 并发下比逐算执行慢 11%；整步 graph 被框架检查拒绝；算子级时间线尚未取得。

### 11.5 脚本与代码改动

- launcher `scripts/improved/run_q35_122b_a10b_bf16_ipc.sh` 与 acceptance runner `scripts/improved/run_q35_122b_acceptance_case.sh`：新增默认为空的 `EXTRA_TRAINER_ARGS` 透传，仅供剖析运行追加覆盖项。
- `code/verl/` 四个文件与本仓库工作区同步（内容与上一轮归档一致）。
- 证据：`round3-metadata/<run>/`（command、env、exit-code、status、`run.log.gz`、`peaks.json`，共 27 个 run）；`diagnostics/roofline/`（三节点原始数据与对照表）。

### 11.6 性能定位补充（2026-12-20 07:30 – 10:10）

- 并发扫描（逐算执行，256 token，第 2 步）：整次生成时间按样本折算，并发 1、2、4、8、16 分别为每 token 0.32、0.38、0.61、0.92、0.84 秒。这是整次运行的平均值，不是解码一步的时间；解码一步的实际耗时见 `PERF_DIAGNOSIS_122B.md` 第 12.2 节（1 条序列约 107 毫秒，8 条约 285 毫秒，16 条约 385 毫秒）。
- 算子级时间线已拿到 node1 一侧：解码期间 node1 执行计算算子的时间占 43%–45%（三次剖析一致），算子之间的启动空档约 2%，专家层算子占计算时间约 70%；训练侧（对数概率重算加参数更新）显卡忙碌 58%，空闲集中在几个 1–7 秒的大空档。详见 `PERF_DIAGNOSIS_122B.md` 第 12、13 节与 `diagnostics/traces/`。
- 三段流水的时间线均已拿到（node2、node3 的文件写在各自本地磁盘，已取回）。剖析运行使 node1 内存峰值升到 112.8–114.5 GiB（预警区），这类运行已停止。
- 剖析接入共尝试 12 次，失败原因逐条记录在 `PERF_DIAGNOSIS_122B.md` 第 12.1 节；各次 run 的元数据在 `round3-metadata/`。
