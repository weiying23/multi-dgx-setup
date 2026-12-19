# Qwen3.5-122B-A10B 按 27B/3B 标准的验收记录（第一版，进行中）

日期：2026-12-19（宿主本地时间 2026-12-18 深夜/2026-12-19 凌晨；容器日志时区为 UTC+8 的 2026-12-19 07:xx）。

本文件是**第一版增量更新**，先把已完成并核对的证据归档；Run A（4 步非零训练+保存）与 Run B（新进程 resume/rebind）均已 PASS，fixed greedy 尚未运行，完成后在同一目录追加第二版，不覆盖本版历史。

## 0. 对照 27B/3B 验收标准与本轮范围

| 标准项 | 27B/3B 验收口径 | 122B 本轮做法与状态 |
|---|---|---|
| 单基座零拷贝 | 3B/27B 三 rank `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` | **通过**：三次 run（含运行中 resume）三 rank 均 `bound_bytes=82.82/80.39/81.92 GB`、`copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK` |
| 非零 reward/advantage/梯度训练 | fixed-response 扩展样本：4 prompt×4 步，scores `[1,0,0]`，非零 advantage/梯度，adapter/optimizer delta 非零 | **通过（Run A）**：4 步固定响应，每步 `grad_norm>0`、reward min/max `0/1`、advantage min/max `-0.577/1.155`，adapter/optimizer delta 非零 |
| adapter-only 热更新与 base 不变 | `MEGATRON_BASE_AUDIT_OK`、base content/version audit、无 base copy | **通过（Run A）**：`MEGATRON_BASE_AUDIT_OK=30`、FAIL=0、`MEGATRON_BASE_CONTENT_AUDIT=33`，3 个 rank 的 `content_sha256`/`version_sha256` 跨步稳定 |
| checkpoint 保存（不存完整基座） | 27B probe12 保存 `global_step_2`；HF 目录仅 PEFT adapter/config/tokenizer，无完整基座 | **通过（Run A）**：保存 `global_step_2`、`global_step_4`；adapter 32,780,400 B，合并后 26 文件/240 MB，无完整基座 |
| 新进程 resume/rebind | 27B resume8 从 `global_step_2` 加载 PEFT/optimizer/RNG，重新 IPC bind，完成 step 3 | **通过（Run B）**：三 rank 加载 PEFT/optimizer/RNG，重新 IPC bind，完成 step 3 并保存 `global_step_3`；`exit-code=0`、`MEGATRON_BASE_AUDIT_OK=12`、候选 base content audit 15 |
| 固定 greedy | 27B `TEMPERATURE=0`，`MAX_RESPONSE_LENGTH=64`，同组 3 输出逐字一致 | **待跑** |
| CPU/回归单测 | 27B 定向单测 142 passed；122B 已补 MoE storage 测试 | **通过**：12 个测试文件共 **150 passed**（`cpu_tests_full.log`） |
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
- `TRAIN_PARITY_FIXED_RESPONSES applied=4`；`MEGATRON_BASE_AUDIT_OK=30`（3 rank×? 同步阶段）、`MEGATRON_BASE_AUDIT_FAIL=0`；`MEGATRON_BASE_CONTENT_AUDIT=33`。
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
- 整节点内存峰值（2 s 监控）：node1 `108.585 GiB`、node2 `101.095 GiB`、node3 `103.131 GiB`，逐节点峰值和 `312.812 GiB`；actor `max_memory_allocated=76.97 GiB`、`max_memory_reserved=79.06 GiB`。均在 121.69 GiB/node 上限内。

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
