# veRL 适配 3×DGX Spark 与接入新模型：踩坑与接入手册

日期：2026-12-17（基于 Qwen2.5-3B BF16 与 Qwen3.8-27B BF16-DEQUANT 的 veRL 单基座 PP3 实测）

本文件是 `results/PITFALLS_3B_27B.md` 的上位手册：后者记录 3B/27B 本轮性能与精度 A/B 的实验流程坑，本文件记录**veRL 这套训练/rollout 栈如何真正在三节点 DGX Spark 上跑起来、换新模型时需要改/验哪些点、以及实际踩过的机器与框架适配坑**。范围仍是 BF16、dense、TP1/PP3/DP1、frozen unmerged LoRA；35B/200B、FP8/MoE、FULL CUDA Graph 不在已验证范围内。

---

## 0. 先记住的 12 条硬规则

1. **三节点没有共享文件系统**。源码、`.venv`、launcher、模型、数据、adapter、checkpoint/snapshot 必须在三个节点以同一容器路径存在；只在一台机器上放文件，peer Ray worker 或远端 PP rank 会直接起不来。
2. **每节点 1 张 GB10、128 GB 统一内存**。整机内存看三节点 `MemTotal - MemAvailable` 的 8 秒对齐峰值，不看 `nvidia-smi` 显存，也不能只看进程 PSS。
3. **Ray 多网口必须先选对 Gloo/NCCL 接口**。容器 hostname 可能解析到 `127.0.0.1`；从 Ray 的 `NodeManagerAddress` 反查网口，设 `GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME`，否则 vLLM 跨节点 Gloo 初始化失败。
4. **共享基座是同节点 CUDA IPC**。Megatron 必须先启动并持有唯一 BF16 基座，vLLM 以 meta 建模后在同节点绑定；因此每节点一个 PP rank，且 `param_offload=false`、LoRA 不 merge、`TP=1/DP=1/PP=3`。
5. **PP 切层必须与 vLLM 一致**。Megatron `pipeline_model_parallel_layout` 要匹配 vLLM 的 `get_pp_indices`（3B `12/12/12`，27B `21/22/21`），首段带 embedding、末段带输出头；否则导出/绑定缺张量或 layout mismatch。
6. **共享基座只支持 eager 或 PIECEWISE CUDA Graph**。FULL CUDA Graph 在 3B 共享路径实测产生错误 token/NaN logprob，配置层直接拒绝；3B 原生臂仍可用默认 `FULL_AND_PIECEWISE`，共享臂强制 `PIECEWISE`（或 eager）。
7. **共享基座要求 BF16、无量化、无 expandable_segments、不 offload**。FP8 与 BF16 混比不是同权重 A/B；`expandable_segments` 与 IPC 导入存储不兼容；`param_offload=true`、`free_cache_engine=true`、`enable_sleep_mode=true` 都会被配置拒绝。
8. **GDN/zero-centered norm 不能原地改共享权重**。27B 的 `linear_attn.norm.weight` 是零中心 raw 参数，vLLM 侧需要 `+1`，只能在消费者每次使用时 FP32 加，并禁用读取 raw 权重的 fused GDN decode；27B 因 vLLM 不支持 `GDN_ATTN` batch-invariant，不能启用 `FULL_DETERMINISM` 做 3B 那样的逐位复核。
9. **Checkpoint 有三道 gate**：QKV layout metadata 必须匹配；非共享文件系统 DCP 需要所有 rank shard + `.metadata` + `data.pt` 同步到三节点；共享路径新进程 resume 必须先验证 IPC rebind（3B launcher 仍 fail-closed 禁止，27B 已用 `resume8` 验证）。
10. **NCCL 通道与 KV 预算要按整机内存单独设**。默认 NCCL 通道会在每节点吃约 7–8 GiB；正式配置固定 `NCCL_MIN/MAX_NCHANNELS=1`，KV 按 `max_num_seqs × max_model_len` 计算并留余量（3B 64 MiB/rank、27B 512 MiB/rank）。`VERL_VLLM_PP_NCCL_CUMEM_ENABLE` 只是实验开关，默认 0，不当作通用解。
11. **精度验证与性能验证必须隔离**。同权重；所谓“切换共享开关”实际伴随 shared 路径所需的 `load_format`/QKV layout（3B 还伴随 graph mode、初始化顺序和 allocator 设置），必须在报告中列出完整 A/B 配置差异表，并尽量增加对齐对照臂。精度用独立 precision-only 配置（temp=1、`top_k=1`、`raw_logprobs`、独立 rollout dump、1 step/不保存）；正式 perfmem 归档不可被覆盖。`top_k=1` 下 `n=3` 是重复样本，不是 3 个独立样本；单 prompt/单步/零梯度结论不能写成通用“训练精度零退化”。
12. **失败也留档，换新 run/output 重跑**。不要复用失败轮目录，不要改历史归档；把失败原因记入 `results/attempts.json`。源码和脚本改动保持未提交，由用户确认后再提交。

---

## 1. 三节点 DGX Spark 底座与容器适配

### 1.1 机器事实（适配前先核对）

| 项目 | 实测事实 | 适配含义 |
|---|---|---|
| 节点 | node1 `192.168.0.1`、node2 `192.168.0.2`、node3 `192.168.2.2`（各自取 0.x/2.x 主子网） | Ray worker 报到地址不同：node2 走 `192.168.0.1:6379`，node3 走 `192.168.2.1:6379` |
| GPU | 每机 1× GB10 Grace Blackwell，sm_121，aarch64 | `trainer.nnodes=3`、`trainer.n_gpus_per_node=1`；vLLM/actor 都是三机各 1 rank |
| 内存 | 每机 128 GB LPDDR5x 统一内存，GPU 可分配约 121.69 GB | 没有独立显存；训练/rollout/驱动/内核共享同一池，必须整机计量 |
| 网络 | 两两直连 QSFP-DD 200G，无交换机；多网口、非对称子网 | 必须固定接口与 HCA，不能让多网口乱选；集合通信可能挂死而不是报错 |
| 容器 | 当前实验用 `q38-mg` 容器（`--network host --ipc host --gpus all`、`nofile`/memlock 已调大） | 缺 `--gpus all` 时 `torch.cuda.is_available()` 为 False；host 网络才直通环网 |
| 路径 | 三台 SSH 用户名不同；宿主目录不同；容器内统一挂到 `/workspace/learning` | 脚本里写死容器路径 `/workspace/learning/...`，绝不能用 `$HOME` 推远端路径 |
| 实验目录 | 容器内 `/workspace/learning/pp3-single-opt` | 三节点都必须是同一份源码/venv/脚本 |
| node1 特殊 | node1 无自 SSH（走 LOCAL 分支） | 三机脚本统一判断 `node1` 本地执行，node2/node3 走 SSH/docker exec |
| 历史已知 | 旧 ms-swift 线曾遇 node1 驱动 580.173.02 与 flash-attn 不兼容；node1 曾残留 pytest/Ray 约 8.66 GiB | 独立 vLLM 服务优先放 node2/3；跑 veRL 前清理历史残留（需用户确认），不要把它算进本轮增量 |

### 1.2 三节点同步清单

每次换模型/改代码，至少同步并校验以下内容：

| 类别 | 内容 | 不同步的典型症状 |
|---|---|---|
| 源码 | `pp3-single-opt/verl`（含新增 IPC/loader/norm 模块） | peer worker import 失败；行为与 node1 不一致 |
| 虚拟环境 | `pp3-single-opt/.venv` 或三节点等价可执行路径 | Ray `py_executable` 找不到；依赖版本漂移 |
| 启动脚本 | `scripts/run_*.sh`、`diagnostics/*`、reward 代码 | node2/3 仍跑旧配置 |
| 模型 | 3B 原始 BF16 目录；27B `/opt/models/Qwen3.8-27B-BF16-DEQUANT` | 远端 PP rank 加载失败或回退成 Hub repo id |
| 数据 | `train-pool-v2.parquet` 等 | rank 读不到数据集 |
| Adapter | 初始 LoRA adapter 目录 | 三 rank adapter 不一致或加载失败 |
| Checkpoint | 保存目录；resume 用的合并 snapshot（含所有 rank shard） | DCP 缺 `.metadata` 或 peer shard |
| 输出/日志 | 当前 run 输出目录；注意 TaskRunner 产物可能落在 node2/3 容器 `output/` | 汇总时漏日志/响应 |

同步后做一致性检查：文件清单、关键文件 SHA-256、模型目录 tensor dtype/scale 键、launcher `bash -n`。失败示例见 `results/attempts.json` 的 `smoke-v1`、`q38-27b-precision-bf16-native-20261217-{a,b,c,d}`。

### 1.3 网络与 Ray 适配

1. **Ray 集群**：`ray start --head --node-ip-address=192.168.0.1`；node2 以 `--address=192.168.0.1:6379 --node-ip-address=192.168.0.2`；node3 以 `--address=192.168.2.1:6379 --node-ip-address=192.168.2.2`。`VLLM_HOST_IP` 也要按节点写对应环网地址。
2. **接口选择**：`verl/verl/utils/distributed/net_utils.py::configure_ray_socket_ifname()` 根据当前 Ray 节点 `NodeManagerAddress` 找到拥有该地址的网卡，设置 `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME`。vLLM server actor 不继承 worker 环境，所以 `vllm_async_server.py::launch_server()` 在多节点时再次调用；找不到接口且没有显式 env 就 fail-closed 报错。
3. **容器 hostname 坑**：默认 Gloo 可能把 hostname 解析到 `127.0.0.1`，表现为跨节点 Gloo 组失败（`smoke-v2`）。不要靠 `/etc/hosts` 碰运气，直接用上面的接口自动选择或显式设 `GLOO_SOCKET_IFNAME=enp1s0f0np0`（按实际集群网口名核对）。
4. **NCCL 基础 env**（来自 `multi-dgx-setup/01`）：`NCCL_SOCKET_IFNAME=enp1s0f0np0`、`GLOO_SOCKET_IFNAME=enp1s0f0np0`、`NCCL_IB_HCA=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1`、`NCCL_IB_SUBNET_AWARE_ROUTING=1`、`NCCL_IB_MERGE_NICS=0`、`NCCL_NET_PLUGIN=none`。换集群先按 01 文档跑 NCCL 验收。
5. **Ray 内存监控**：启动 Ray 时设 `RAY_memory_monitor_refresh_ms=0`，避免 Ray 在统一内存压力下按默认策略杀 worker；整机内存仍靠外部采样观测。
6. **Ray job runtime env**：launcher 同时用 `--runtime-env-json` 和 Hydra `ray_kwargs.ray_init.runtime_env` 注入 `PYTHONPATH`、`VLLM_ALLOW_RUNTIME_LORA_UPDATING`、`VERL_QKV_STORAGE_LAYOUT`、`NCCL_MIN/MAX_NCHANNELS`、`PYTORCH_CUDA_ALLOC_CONF` 等；两处保持字符串一致，且 `RAY_OVERRIDE_JOB_RUNTIME_ENV=1`。
7. **Hydra 字符串坑**：`RAY_DEDUP_LOGS` 在 Hydra 里会被解析成 int，Ray 要求字符串；必须写 `"ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEDUP_LOGS='0'"` 和 runtime JSON 的 `"RAY_DEDUP_LOGS":"0"`（`final-v7` 即因此失败）。
8. **端口**：vLLM server 现在用 `get_free_port(..., with_alive_sock=True)` 预留 master/dp 端口；历史上仍出现过随机端口 `EADDRINUSE`（`q25-3b-fixed-single-pp3-cumem1-eager-kv1-v1`）。端口冲突不是模型/eager 失败；保留日志、换新 run/output 和端口重跑。
9. **Ray/进程卫生**：每次正式测量前检查三节点 `ray status`、残留 python/vLLM/pytest 进程、监听端口与内存基线。只清理已确认属于旧实验的进程；不要动无关任务，也不要用 drop caches 美化数字。

### 1.4 启动前健康检查（建议固定成脚本）

```bash
# 每个节点容器内
python - <<'PY'
import torch, os
print(os.uname().machine, torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
ray status --address=192.168.0.1:8265
test -d /workspace/learning/pp3-single-opt/verl
test -d /workspace/learning/models/Qwen2.5-3B-Instruct
test -d /opt/models/Qwen3.8-27B-BF16-DEQUANT
```

同时确认当前没有旧 Ray job 占用 GPU/端口，三节点容器内 `bash -n scripts/run_*.sh` 通过。

---

## 2. veRL 三机 PP3 + 单基座 IPC 适配架构

### 2.1 拓扑

```text
node1: Megatron PP rank0 (actor)  ── CUDA IPC ──> vLLM PP rank0
node2: Megatron PP rank1 (actor)  ── CUDA IPC ──> vLLM PP rank1
node3: Megatron PP rank2 (actor)  ── CUDA IPC ──> vLLM PP rank2

一个 vLLM rollout replica 横跨三节点（PP3/TP1/DP1）
每个节点只有一个 PP stage，因此 IPC 是同机同卡，不需要跨机传权重
```

固定配置（两个模型共用骨架，仅模型/长度/KV 等不同）：

| 配置 | 3B 正式 perfmem | 27B 正式 perfmem | 说明 |
|---|---|---|---|
| 模型 | `/workspace/learning/models/Qwen2.5-3B-Instruct` | `/opt/models/Qwen3.8-27B-BF16-DEQUANT` | 两臂必须同一份 BF16 权重 |
| actor/ref Megatron | TP1/PP3/CP1/VPP null，BF16，`use_mbridge=true` | 同左 | `pipeline_model_parallel_layout` 必须与 vLLM 一致 |
| rollout | vLLM async，PP3/TP1/DP1，`load_format=megatron_ipc`（shared）或 `auto`（native） | 同左 | PP>1 仅支持 async vLLM + DP1 |
| trainer | `trainer.nnodes=3`、`n_gpus_per_node=1`、`trainer.v1.trainer_mode=sync` | 同左 | 单 rollout replica 跨三机 |
| offload | `param_offload=false`、`optimizer_offload=false` | 同左 | 共享路径要求参数驻留 |
| LoRA | rank 8/alpha 32，frozen，`merge=false`，`decoupled_gdn_lora=false` | 同左但 `decoupled_gdn_lora=true` | 只热更新 adapter |
| KV/通道/图 | 64 MiB/rank、NCCL 通道 1；shared 强制 PIECEWISE（或 eager），native 默认 FULL_AND_PIECEWISE | 512 MiB/rank、NCCL 通道 1、eager（正式 perfmem）；shared 允许 eager/PIECEWISE | KV 必须按负载算容量 |
| 初始化顺序 | 原生臂可 `init_rollout_before_actor=true`；共享臂必须 false | 共享臂 false | 共享臂必须 Megatron 先起 |
| 精度专用 | temp1、top_k1、raw_logprobs、1 step、独立 dump；`n=3` 为重复样本 | 同左，64 token | 与正式 perfmem 隔离；单 prompt/单步/零梯度，仅支撑推理/actor 前向 |
| 多 prompt 非零 advantage 精度对照 | 4 prompt 固定响应（1 正确+2 错误，scores `[1,0,0]`）、4 步、`calculate_log_probs=false`、对齐 layout 的 native-contig vs shared | 同左，64 token | 固定响应 fixture 覆盖正确/错误与非零 advantage；不替代 vLLM rollout logprob 对照 |

### 2.2 共享基座启动时序

1. **actor 先初始化**：`trainer_base.py` 在 `init_rollout_before_actor=false` 时先 `actor_rollout_wg.init_model()`；`engine_workers.py` 检测到 `rollout.share_megatron_base=true`：
   - 检查 `actor.engine.is_param_offload_enabled` 必须为 false、`lora.merge` 必须为 false、`len(actor.engine.module)==1`（不支持 VPP）；
   - 调用 `collect_pp_base(bridge, module)` 从 Megatron Bridge 导出本 PP stage 的冻结基座视图；
   - 启动 `MegatronBaseIPCServer`，在 `/tmp/rl-megatron-base-{ray_job_id}-pp-{pp_rank}.sock` 上做一次性 ZMQ REQ/REP；绑定前 `torch.cuda.synchronize()`。
2. **vLLM 后初始化**：`vllm_async_server.py` 设 `VERL_MEGATRON_BASE_SHARE=1`，vLLM worker import `vllm_utils` 时注册 `megatron_ipc` loader。`MegatronIPCModelLoader.load_model()`：
   - 先 `patch_zero_centered_rms_norm_gated()`（必须在创建任何 norm/GDN 模块之前，CustomOp 会缓存 dispatch）；
   - 在 `torch.device("meta")` 下构建 vLLM 模型；
   - 跳过非首 PP rank 的远端 tower 和输入 embedding（输出头保留在末 rank）；
   - 从 IPC server 请求本 rank 的 payload，`rebuild_ipc()` 在接收进程当前 device 上重建 storage；
   - `bind_meta_base()` 把 meta 参数替换为共享 storage 的视图，保留 `model._megatron_base_ipc_refs` 防止 storage 被释放；
   - 物化 runtime buffers（RoPE `cos_sin_cache`、`FusedMMInputNorm`、attention scale 等）；
   - 调用 `process_weights_after_loading()` 后校验每个参数 `data_ptr/storage_ptr/shape/stride/offset/version` 未被替换，且无 meta、无非有限值；
   - 打印 `MEGATRON_META_BASE_BOUND`，审计阶段打印 `MEGATRON_BASE_AUDIT_OK`；`copied_base_bytes` 必须按活跃参数 storage 是否属于 retained IPC storages 真实计算（不能硬编码为 0），非 0 直接失败；同时核对 `_version` 哈希与采样内容哈希（`VERL_BASE_CONTENT_AUDIT=1` 时记录 `after_bind`/`before_remove_lora`/`after_adapter_sync`）。
3. **adapter 同步**：每步后只把 LoRA adapter 张量（3B 504 个）通过 `TensorLoRARequest` 热更新到 vLLM；`_update_weights()` 在 `peft_config` 且 `base_sync_done` 时不走整基座 `load_weights()`。同步后再次做 storage audit。

### 2.3 配置层 fail-closed 清单（新增模型前先看）

| 检查 | 位置 | 拒绝条件 |
|---|---|---|
| PP 拓扑 | `workers/config/rollout.py` | `pipeline_model_parallel_size>1` 仅允许 `name=vllm`、`mode=async`、`data_parallel_size=1` |
| 共享模式 | 同上 | 要求 async vLLM、PP>1、TP1、DP1、`load_format=megatron_ipc`、`free_cache_engine=false`、`enable_sleep_mode=false` |
| 图模式 | 同上 + launcher | shared 且非 eager 时 `compilation_config.cudagraph_mode` 必须 `PIECEWISE`；FULL 直接 `NotImplementedError` |
| 精度 | 同上 + loader | `rollout.dtype=bfloat16`、`quantization.enabled=false`；loader 还要求 `model_config.quantization is None` 且 dtype BF16 |
| 参数驻留 | `engine_workers.py` | `param_offload` 开启、LoRA merge、VPP 任一成立即拒绝 |
| 初始化顺序 | `trainer_base.py` | `share_megatron_base=true` 与 `init_rollout_before_actor=true` 互斥 |
| 分配器 | 3B launcher | shared + `expandable_segments:True` 直接退出；强制 `expandable_segments:False` |
| 共享 resume | 3B launcher | shared + `RESUME_MODE!=disable` 直接退出（等待 3B IPC rebind 验证） |
| 权重布局 | `checkpoint_manager.py` | `projection_contiguous` 不能读无 layout metadata 的 checkpoint；layout 不一致直接拒绝 |

### 2.4 内存机制与相关开关

- **NCCL 初始化**：默认多通道会在每节点约 7–8 GiB 的运行时分配（`mpu.initialize_model_parallel()` 阶段，PyTorch allocator 仍为 0）。`NCCL_MIN_NCHANNELS=1` + `NCCL_MAX_NCHANNELS=1` 把它压到约 0.04–0.10 GiB/节点。这是 3B 共享路径内存大幅下降的主因之一。
- **KV 预算**：不要用 `KV_CACHE_BYTES=auto` 吃满统一内存。3B `max_num_seqs=3 × max_model_len=1024 = 3072` token，64 MiB/rank 给 5,456 token；27B 用 512 MiB/rank。换模型必须重新算容量，并在日志里核对实际可用 token 数。
- **cuMem 开关**：`VERL_VLLM_PP_NCCL_CUMEM_ENABLE` 只覆盖 vLLM PP server 的 `NCCL_CUMEM_ENABLE`（默认 0）。实验过 1 可降低部分内存，但仍高于三副本基线，未作为默认；不要把它和通道数、KV 预算混为一谈。
- **expandable_segments**：共享 IPC 导入存储时不能开 expandable segments；launcher 显式设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`。
- **PSS 不够**：3B native 三节点 PSS 增量约 29 GiB，但整机增量约 48 GiB，约 19 GiB 落在 CUDA/驱动/内核/共享页等非进程 PSS；必须同时看整机 8 秒对齐峰值、模型加载、bound bytes、PSS、phase 窗口。详见 `results/PERF_MEMORY_3B_27B.md` 与 `results/MEMORY_REDUCTION_NCCL_KV.md`。

---

## 3. 新模型接入：Megatron → meta-vLLM IPC 适配点

这是换新模型最容易“接不上”的部分。按下面的顺序逐项过。

### 3.1 权重导出 `collect_pp_base`（`engine/megatron/utils/base_share.py`）

- **只接受冻结的原始 `torch.nn.Parameter`**：plain dense CUDA storage，BF16 或 FP32；`requires_grad` 必须为 false；禁止 computed/merged tensor。
- **必须解包 LoRA wrapper**：Megatron-Bridge `LoRALinear.weight` 是“有效合并权重”属性，不是冻结基座参数。直接读会临时分配一个全尺寸基座并把 adapter 应用两次。代码用 `_base_module()` 取 `base_layer`/`to_wrap`；回归测试确认从不读 merged property。
- **零拷贝视图优先**：优先用 Bridge 的 `local_hf_param_specs()` / `iter_local_hf_params()`，要求 `view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()`；任何“导出时分配新存储”的 mapping 直接拒绝。
- **支持的映射形态**：
  - 直接 view；
  - `ChunkedMapping`（TP1、连续向量切片）；
  - `QKVMapping` / `ConcatenatedQKVMapping`（要求 `projection_contiguous` QKV 布局，见 3.2）；
  - GDN 四段连续 view（27B 的 `in_proj_qkvz` 等）；
  - FP32 标量/状态参数（如 `A_log`）只允许 TP1 直接 view。
- **不支持的形态 fail-closed**：需要 TP gather、layout conversion、GDN regrouping、zero-centered norm 算术隐藏在 IPC 里的映射都会抛 `NotImplementedError`，不能静默 copy。
- **tied embedding**：3B 是 tied output；末 PP rank 的 `output_layer.weight` 可能没有独立 Bridge task，`_tied_last_stage_embedding_view()` 把它按 canonical HF 名称导出，确保 vLLM 末 rank 能绑到同一 storage。新模型先确认 `tie_word_embeddings` 和 vLLM 参数名。
- **非首 PP 的 VLM tower / 输入 embedding**：loader 用 vLLM 的 `_tower_model_names`、`StageMissingLayer`、`PPMissingLayer` 跳过未挂载的远端模块；27B 是 `Qwen3_5ForConditionalGeneration` VLM wrapper，语言模型路径带 `language_model` 前缀，导出名称和 vLLM 树要对齐。

### 3.2 QKV storage layout（`engine/megatron/utils/qkv_contiguous.py`）

- 原生臂用 `gqa_interleaved`（Megatron 默认）；共享臂用 `projection_contiguous`（`VERL_QKV_STORAGE_LAYOUT=projection_contiguous`），让 Megatron 的 fused QKV 存储可以按 `[Q_all; K_all; V_all]` 零拷贝拆成 vLLM 需要的 `q/k/v` view。
- `split_contiguous_qkv()` 按 `num_attention_heads`、`num_query_groups`、`kv_channels` 以及 attention output gate 计算行数；行数不匹配会报错。
- 两种布局只改变存储排列，不改变数值：27B 同权重 BF16 对齐运行中两臂 actor 重算指标逐位相同。
- checkpoint manifest 的 `ckpt_contents.json` 记录 `qkv_storage_layout`；`checkpoint_manager.py` 在加载前检查：
  - 当前是 `projection_contiguous` 但旧 checkpoint 没有 layout metadata → 拒绝；
  - saved 与 current 不一致 → 拒绝。
- 新增模型若 attention 不是 GQA/fused QKV（例如 MLA、GDN-only 或不同 gate 排布），需要扩展 `split_contiguous_qkv` 或 `collect_pp_base` 的 mapping，不能假设 3B/27B 的规则通用。

### 3.3 PP layout 必须与 vLLM 对齐

- 3B（12 层，PP3）：`Et*12|t*12|t*12L`（每段 12 层，首段 embedding，末段输出头）。
- 27B（64 层，PP3）：`Et*21|t*22|t*21L`，与 vLLM `get_pp_indices(64, pp=3)` 的 `[21, 22, 21]` 一致。
- 规则：先根据模型层数和 vLLM 的 `get_pp_indices` 算出每段层数，再写 Megatron `override_transformer_config.pipeline_model_parallel_layout`；actor 和 ref 两处都要写。`Et`/`L` 位置不能随意挪；首段必须有 embedding，末段必须有输出头（tied 时按 3.1 处理）。
- 若导出日志出现缺参数、vLLM `Base layout mismatch`、`No live vLLM parameter`、`Unhandled meta runtime buffers`，优先核对 PP layout、vLLM 版本模型树和 tied/non-tied 命名。

### 3.4 vLLM meta loader 与 IPC binder

- **注册**：`@register_model_loader("megatron_ipc")`；`vllm_utils.py` 在 `VERL_MEGATRON_BASE_SHARE=1` 时 import 该模块完成注册。必须保证 vLLM worker 在 model loading 前执行到这段 import。
- **payload 描述符**：`megatron_ipc_common.py` 对每个张量记录 `name/dtype/shape/stride/storage_offset/storage_nbytes/storage_id/handle_index`，按 storage 去重后对每个 representative 调 `reduce_tensor()` 生成 CUDA IPC handle；支持 v1（无 transform）和 v2（带 `required_capabilities` + `add_fp32.v1`）。接收端 `restore_ipc_payload()` 逐个重建 storage、校验 dtype/size/offset、恢复 exact strided view，并保留 refs。
- **绑定器**：`bind_meta_base()` 组合 vLLM 的 `hf_to_vllm_mapper`、`packed_modules_mapping`、shard order、`base_layer` 命名等，把 HF 名称映射到 vLLM 活参数树；对 mapper 做 passthrough 检查，任何值变换直接拒绝；对 packed 参数检查各 component 来自同一 storage、dtype/stride/shape 一致、offset 连续无 gap/overlap。绑定失败前不修改任何 meta 参数。
- **meta 建模的边界**：
  - `zero_centered_norm.py` 把 `RMSNormGated.__init__` 改成 meta-safe：vLLM GDN 构造器显式传 `device=cuda` 会逃出 meta context，必须强制成 meta，否则会多分配一份权重；
  - runtime buffers 由 `_materialize_runtime_buffers()` 补建：`FusedMMInputNorm`、RoPE `cos_sin_cache`、attention `_k_scale/_v_scale/_q_scale/_prob_scale`；如果新模型还有别的 meta buffer，会明确报 `Unhandled meta runtime buffers`，需要在 loader 里补物化逻辑；
  - `process_weights_after_loading()` 之后不能替换参数 storage（比如某些融合/重排会新建 Parameter）；代码逐参数检查并拒绝；
  - 检查所有参数 finite，防止 IPC 绑定错位/未初始化。
- **IPC 生命周期**：
  - 端点 `/tmp/rl-megatron-base-{job_id}-pp-{pp_rank}.sock`，job_id 唯一，避免旧 socket 串扰；一次性服务，绑定后关闭；
  - 同机 CUDA IPC，要求 producer/consumer 在同一 device index；`rebuild_ipc()` 用接收进程本地 device index 重建；
  - producer 在 export 前 `torch.cuda.synchronize()`，因为 CUDA IPC 传的是 storage handle，不是 stream-ordered 值；
  - consumer 必须保留 `model._megatron_base_ipc_refs`，否则共享 storage 可能被释放；
  - `copied_base_bytes` 必须按活跃参数 storage 是否属于 retained IPC storages 真实计算（不能硬编码 0），非 0 直接失败；同时核对 `_version` 与采样内容哈希审计。

### 3.5 GDN / zero-centered norm 特殊路径（27B 的关键坑）

- Qwen3.8-27B 含 Gated DeltaNet 线性注意力；Megatron 侧 `linear_attn.norm.weight` 是零中心 raw 参数，vLLM `RMSNormGated` 需要 `weight + 1`。
- **不能原地加 1**：会改坏 Megatron 共享参数；也不能在 BF16 里加（例如 raw=`2^-8` 会在 BF16 加法中舍入丢失），必须在 FP32 做 `raw.float() + 1.0` 再参与归一化。
- **延迟变换**：`collect_pp_base` 为这些参数附带 `{"op":"add_fp32","value":1.0,"execution":"consumer_per_use"}`；`bind_meta_base` 调 `prepare_ipc_weight_transform()` 记录 transform，不修改 raw storage；`RMSNormGated.forward_*` 每次使用前做 FP32 加法，再走 `forward_static`。
- **必须 patch 在模型创建前**：`patch_zero_centered_rms_norm_gated()` 同时 patch `RMSNormGated` 和 `QwenGatedDeltaNetAttention.forward_cuda`。
- **禁用 fused GDN decode**：vLLM 的 fused CUDA decode 直接读 `norm.weight`，会绕过延迟 +1；代码在检测到 transform 时把 `enable_fused_gdn_decode=False`、`gdn_decode_kernel` 从 `cuda` 退回 `triton`，并永久走常规 core + norm 路径。新模型若有类似 fused kernel，必须逐一核对是否会绕过 transform。
- **不支持 packed 参数带 transform**：`_packed_view()` 明确拒绝 `transform is not None`；如果新模型把 norm 参数打包，需要扩展 binder。
- **确定性限制与路径差异**：27B 启用 `FULL_DETERMINISM=true`（`VLLM_BATCH_INVARIANT=1`）会启动失败：`RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.`。同时 shared 路径对 `linear_attn.norm.weight` 用 `add_fp32` 延迟 +1，并强制关闭 fused GDN decode（`enable_fused_gdn_decode=False`、`gdn_decode_kernel=triton` 常规路径），而 native 默认是 fused GDN。因此 `prec-27b-{native,shared}` 的 rollout logprob 约 `1.1e-3` 差要记为“包含 GDN/norm 实现路径差异”；同臂复跑只证明默认运行有非确定性，不能单独排除路径差异。可用 `VLLM_GDN_DECODE_KERNEL=triton` 控制 native 的 GDN 路径，做 `native + triton + projection_contiguous` 对照。27B 结论只能是“未观察到精度退化”，不能宣称逐 token 位级一致；若未来必须逐位复核，需要实现支持 GDN + 延迟 transform 的确定性/融合内核。

### 3.6 LoRA、adapter 与模型特定配置

- 冻结未合并 LoRA：`freeze_language_model=true`、`freeze_vision_model=true`、`freeze_vision_projection=true`、`merge=false`、`resync_base=false`；`target_modules` 只选训练需要的投影（3B：`linear_qkv/linear_proj/linear_fc1/linear_fc2`；27B 额外包含 `in_proj/out_proj` 并开 `decoupled_gdn_lora=true`）。
- `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`；`free_cache_engine=false`、`enable_sleep_mode=false`（共享路径配置强制）。
- adapter 同步走 `TensorLoRARequest`，不调用基座 `load_weights()`；每步后校验三 rank 都 `loaded_params` 正确数量，再做 storage audit。
- 其他固定项：`trust_remote_code=false`、`use_mbridge=true`、`attention_backend=unfused`、full recompute、MTP 关闭、chat template `enable_thinking=false`；reward 使用自定义函数，数据用 `train-pool-v2.parquet`。
- checkpoint 的 `hf_model` 目录只存 adapter（27B 约 131 MiB，adapter 文件 116,877,688 B），不能出现完整基座文件。

### 3.7 同权重 BF16 准备与校验（27B 教训）

- **两臂必须加载同一份权重**：`q38-27b-precision-{native,shared}-20261217-a` 两臂都 exit 0，但 native 读原始 FP8、shared 读 BF16，不能做 parity 结论。
- 27B 准备流程：用 `diagnostics/dequant_fp8_to_bf16.py` 复用 Megatron-Bridge 的 `dequantize_fp8_scale_inv`，对 407 个 `float8_e4m3` 权重按 128×128 `weight_scale_inv` 反量化，输出到 `/opt/models/Qwen3.8-27B-BF16-DEQUANT`；删除所有 `*_scale_inv` 键，`config.json` 移除 `quantization_config` 并设 `dtype=bfloat16`。
- 同步到三节点后必须校验：
  - 所有 safetensors 张量均为 BF16（27B：1199 个 BF16，0 个 FP8/uint8）；
  - 0 个 `*_scale_inv` 键；
  - `config.json` 无 `quantization_config`、`dtype=bfloat16`；
  - 抽查一个权重与 Bridge 反量化公式结果一致（27B 最大绝对差 0.0）。
- 失败症状对照：目录未同步/不完整时 transformers 会把本地路径当 Hub repo id（`HFValidationError/OSError: Repo id must be in the form ...`）；转换/同步半成品会报 `KeyError ... in_proj_qkv.weight_scale_inv` 或 vLLM `AttributeError: 'MergedColumnParallelLinear' object has no attribute 'data'`。失败轮保留日志并换新 run/output，不能复用。

---

## 4. Checkpoint / resume / snapshot

1. **保存内容**：`actor.checkpoint.save_contents=["model","optimizer","extra","hf_model"]`；`async_save=false`；保存目录是新的 `global_step_N`。共享基座不进 checkpoint，`hf_model` 只有 adapter。
2. **layout gate**：manifest 写 `qkv_storage_layout`；加载前 `_validate_qkv_checkpoint_layout()` 拒绝缺失 metadata（当前 `projection_contiguous` 时）或与当前 layout 不一致的 checkpoint，避免用错 QKV 排列恢复。
3. **非共享文件系统 DCP 坑**（3B `resume-v4/v5`）：只把 `.metadata` 复制到 peer 不够，DCP 全局读计划可能读其他 rank 的 shard；需要把完整 `global_step_N`（所有 rank 的 model/optimizer/extra shard、`.metadata`、`data.pt`）合并/同步到三个节点，并放在独立 snapshot 目录，不改原 checkpoint。27B `resume8` 合并后约 810 MiB（不含基座）。
4. **新进程 resume 与 IPC rebind**：
   - 新进程会重新创建 actor/Megatron 和 vLLM，必须重新完成三 rank `collect_pp_base` + IPC server + vLLM meta bind；
   - 27B `q38-27b-bf16-ipc-single-base-resume8-20261216-213942` 已验证：从 step 2 恢复、三 rank `Loaded PEFT adapter checkpoint`/`Loaded optimizer checkpoint`、重新 IPC bind、完成 step 3 且 exit 0；
   - 3B launcher 目前对 shared + resume 直接 fail-closed（提示 IPC rebind 尚未验证）；不要因为 27B 通过就放开 3B，需按模型单独验证；
   - `results/META_IPC_VALIDATION.md` 里“shared-base automatic resume disabled”是 3B 阶段的旧结论，27B 的 resume8 是新验证，文档口径要按模型区分。
5. **resume 后验证**：adapter SHA 变化、步数/optimizer 恢复、`MEGATRON_BASE_AUDIT_OK` 仍通过、`copied_base_bytes=0`、`hf_model` 不含基座；保存到新目录，不覆盖恢复来源。

---

## 5. 测量与归档卫生（不重复性能报告正文）

- **统一内存口径**：三节点每 2 秒采 `/proc/meminfo` 的 `MemTotal - MemAvailable`（GiB）；基线取启动前约 5 秒起首个样本；**8 秒对齐峰值**以 node1 为锚点配对 node2/3 最近样本（≤8 秒）；分别报告逐节点峰值、8 秒对齐三节点合计峰值、基线增量。逐节点峰值之和 ≠ 8 秒对齐合计峰值。原始 `MemTotal/MemAvailable` JSONL 压缩归档到 `results/memory_series/*.memory-detail.jsonl.gz`，附 `index.json` 可重算。每臂 5 次随机/交替顺序运行，报告 run 级中位数与 bootstrap 95% CI，不只报单轮或按 step 混合。
- **多口径旁证**：vLLM `Model loading took ... GiB`、`MEGATRON_META_BASE_BOUND` 的 bound bytes、进程 PSS、phase 窗口（`VERL_MEMORY_PHASE_MARKERS=1`）分别记录，不能互相替代。3B 例子说明只看 PSS 会漏掉约 19 GiB。
- **采样探针**：`diagnostics/sitecustomize.py` 通过 `PP3_MEMORY_PROBE` 等 opt-in 开关记录 vLLM worker 的 `smaps_rollup`/阶段；默认关闭，不影响正式运行。
- **正式 perfmem 与 precision-only 隔离**：正式 perfmem 是 4 步固定负载；precision-only 是 1 step、`top_k=1`、`raw_logprobs`、独立 rollout dump、`SAVE_FREQ=-1`。precision-only 不得覆盖或混入 perfmem 归档。
- **历史归档不改**：作废/停止轮（如无 `t1` 的 3B perfmem）保留日志但不作为证据；所有失败/排除 run 记入 `results/attempts.json`，汇总脚本 `diagnostics/summarize_perfmem.py`、`summarize_precision.py`、`summarize_phase_memory.py` 只读归档。

---

## 6. 精度验证与常见误判

本轮 23 条具体实验坑见 `results/PITFALLS_3B_27B.md`，完整数据见 `results/PRECISION_PARITY_3B_27B.md`。接入新模型时重点防这几类：

1. **`TEMPERATURE=0` 的 actor logprob 退化**：actor `compute_log_prob` 会把温度 0 换成 `1e-8`，logits 变 one-hot；3B 无 `t1` 的 768-token perfmem 出现 `training_ppl=inf`，27B temp0 组 step 2–4 `training_ppl=1.0`/`training_log_ppl=0.0`。精度验证用 `TEMPERATURE=1.0`；若需要 argmax token 确定，用 `TOP_K=1`。
2. **`top_k=1` + 默认 `processed_logprobs` 也是 one-hot**：vLLM 只回 top-k 后处理 logprob；必须用 `LOGP_PROBS_MODE=raw_logprobs` 才能和 actor 全词表 logprob 比较。
3. **默认非确定性**：`full_determinism=false` 时 vLLM 批调度/shape 改变 BF16 归约顺序，近等概率 token 会翻转；同臂复跑（27B native a/b、shared a/b）也会分叉。先做同臂复跑对照，不能把跨臂分叉直接归因于共享基座。
4. **严格确定性**：3B 设 `FULL_DETERMINISM=true`（`VLLM_BATCH_INVARIANT=1`）后两臂 3/3 条 768-token 输出逐字一致、所有精度指标逐位相同；但该组是单 prompt、单步、零梯度，`n=3` 且 `top_k=1` 是重复样本。结论只能表述为“在单 prompt、单步、零梯度配置下，推理/actor 前向未观察到数值差异”。27B 因 `GDN_ATTN` 不支持 batch-invariant 失败，且 1.1e-3 含 GDN/norm 实现路径差异，结论只能是“未观察到精度退化”，不是逐 token 位级一致。
5. **有梯度训练 parity 与多 prompt 样本**：固定响应 fixture（3 行/题或 4 prompt，每题 1 正确+2 错误、scores `[1,0,0]`、固定 64-token 序列、3–4 步）保证 reward 有组内方差、非零 advantage、非零梯度；两臂比较 gradient/adapter/optimizer hash 与数值 delta，以及 log 中的 loss/entropy/grad_norm/advantages。注意 `VERL_QKV_STORAGE_LAYOUT` 同时影响 Megatron actor：正式 native 的 `gqa_interleaved` 与 shared 的 `projection_contiguous` 不是同一计算路径；对齐 layout 的 `native-contig` 与 shared 才应逐位一致。
5. **同权重是前提**：先校验两臂模型目录、dtype、scale 键一致；27B 的 FP8/BF16 混比、BF16 目录同步失败轮全部排除。
6. **零梯度负载要标注**：27B 正式 perfmem 为 temp0、三条输出相同、reward 全 0、`grad_norm=0`，只代表固定零梯度负载，不用于 actor-vs-rollout 精度门槛；要验证非零梯度需另设 reward 有差异的任务（如固定响应 scores `[1,0,0]` 或 group filtering/随机采样实验）。

---

## 7. 新模型接入 Checklist（照着做）

### Step 1：三机底座与文件同步

- [ ] 三节点容器 `q38-mg` 在跑，`--gpus all/--network host/--ipc host` 生效，`torch.cuda.is_available()` 为 True。
- [ ] Ray 3/3 在线，node2/node3 报到地址和 `VLLM_HOST_IP` 正确，`ray status` 干净。
- [ ] `pp3-single-opt/verl`、`.venv`、scripts、diagnostics、reward 代码、模型、数据、adapter 在三个节点同路径存在；关键文件 SHA-256 一致。
- [ ] 检查残留进程/端口/内存基线；需要清理时先得到用户确认。

### Step 2：权重准备（BF16 同权重）

- [ ] 新模型目录三节点同步完整；所有张量 dtype 符合预期。
- [ ] 若从 FP8 反量化：跑 `diagnostics/dequant_fp8_to_bf16.py` 同款流程，校验全 BF16、无 scale 键、config 无 `quantization_config`、`dtype=bfloat16`。
- [ ] 两臂配置都指向同一个模型目录；确认 `rollout.dtype=bfloat16`、`quantization.enabled=false`。

### Step 3：模型结构兼容性评估

- [ ] Megatron-Bridge 能加载并列出 conversion tasks；确认没有需要 TP gather/重排/值变换的 mapping，或已扩展 exporter。
- [ ] vLLM 版本支持该架构；确认模型类型（纯语言 / VLM wrapper）、`language_model` 前缀、tied embeddings、输出头命名、MTP 是否需要关闭、GDN/线性注意力、LoRA target modules。
- [ ] 若是 GDN 模型：确认 `linear_attn.norm.weight` 等零中心参数是否触发 transform；确认 fused GDN/其他 fused kernel 是否绕过 transform；补 CPU/GPU 回归。
- [ ] 设定冻结未合并 LoRA 配置（rank/alpha/target modules/freeze/merge=false；GDN 模型检查 `decoupled_gdn_lora`）。

### Step 4：PP 切层与 QKV layout

- [ ] 按模型层数用 vLLM `get_pp_indices` 算 PP3 切分；设置 actor 和 ref 的 `pipeline_model_parallel_layout`（首段 embedding、末段 head）。
- [ ] 共享臂设 `VERL_QKV_STORAGE_LAYOUT=projection_contiguous`；确认 `split_contiguous_qkv` 支持该 attention 结构；否则先扩展并加测试。
- [ ] 确认 tied embedding 的末 rank 输出头导出路径（3.1）。

### Step 5：共享模式固定配置

- [ ] `SHARE_MEGATRON_BASE=true`：自动设 `load_format=megatron_ipc`、`INIT_ROLLOUT_BEFORE_ACTOR=false`、`projection_contiguous`；`PARAM_OFFLOAD=false`、`OPTIMIZER_OFFLOAD=false`。
- [ ] `free_cache_engine=false`、`enable_sleep_mode=false`、`dtype=bfloat16`、量化关闭、`expandable_segments:False`。
- [ ] 非 eager 时 `VLLM_CUDAGRAPH_MODE=PIECEWISE`（FULL 被拒绝）；27B 正式 perfmem 用 eager，验证用 PIECEWISE。
- [ ] `NCCL_MIN/MAX_NCHANNELS=1`；按 `max_num_seqs × max_model_len` 计算 KV 容量并留余量；不要默认开 cuMem 覆盖。
- [ ] 原生臂不能只写“把 `SHARE_MEGATRON_BASE` 切回 false”：shared 路径还要求 `load_format=megatron_ipc`、QKV `projection_contiguous`；3B 还自动切 `INIT_ROLLOUT_BEFORE_ACTOR=false`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`、`PIECEWISE`；27B 还涉及 GDN fused→常规路径和 norm `add_fp32`。把这些全部列入 A/B 配置差异表，并尽量增加对齐 native 对照臂（如 3B native+PIECEWISE、native-aligned；27B native+GDN triton+projection_contiguous）。

### Step 6：先 dry-run 再短跑

- [ ] `PRINT_ONLY=1 bash scripts/run_...sh` 渲染 Hydra，核对 layout、PP/TP/DP、load_format、KV、NCCL、graph、offload、precision 开关。
- [ ] 运行 veRL 定向 CPU 测试（至少覆盖 base_share、qkv_contiguous、qkv_checkpoint_layout、megatron_ipc_common、megatron_ipc_loader、zero_centered_rms_norm、rollout config、checkpoint manager、vllm cli args）。现有清单在 `results/generic-bf16-ipc-tests.md`（142 passed）。
- [ ] 短跑 1–2 步（独立 output、独立 run 名）检查日志：
  - 三 rank `Megatron base IPC ready`；
  - 三 rank `MEGATRON_META_BASE_BOUND` 且 `copied_base_bytes=0`；
  - 多阶段 `MEGATRON_BASE_AUDIT_OK` 0 FAIL；
  - vLLM `Model loading took` 为小量级（没有第二份基座）；
  - 每步三 rank adapter `loaded_params` 正确；
  - 无 meta/非有限参数、无 `Unhandled meta runtime buffers`、无 `storage replaced`；
  - 如验证训练，确认有非零 reward 差异/非零梯度（零梯度步单独标注）。

### Step 7：精度 A/B

- [ ] 两臂同一份 BF16 权重、同任务参数；注意共享路径伴随 `load_format`/layout（3B 还伴随 graph/init/allocator），完整列出配置差异，不能写“仅切换 `SHARE_MEGATRON_BASE`”。
- [ ] precision-only：`TEMPERATURE=1.0`、`TOP_K=1`、`LOGP_PROBS_MODE=raw_logprobs`、`TOTAL_STEPS=1`、`SAVE_FREQ=-1`、`ROLLOUT_DATA_DIR` 独立目录；不要把 precision-only 结果混入正式 perfmem。明确 `top_k=1` 下 `n=3` 是重复样本；单 prompt/单步/零梯度只能支撑前向结论。
- [ ] 训练 parity / 多 prompt 样本：固定响应 fixture 覆盖多 prompt、正确/错误答案、scores `[1,0,0]`、非零 advantage、3–4 步；比较 grad/adapter/optimizer hash 与 delta；对齐 layout 后应逐位一致；正式 native 与 shared 若 layout 不同，报告为路径差异而非共享基座退化。
- [ ] 先看是否支持 `FULL_DETERMINISM=true`；支持则做严格逐位对照（3B 模式）；不支持（如 27B GDN）则做同臂 a/b 复跑对照，并明确结论边界。
- [ ] 核对 rollout 输出 SHA、actor 指标、vLLM rollout logprob；同权重/同 token 下 actor 指标应逐位一致；若 vLLM logprob 有数值级差，记录来源和限制，不夸大“位级一致”。

### Step 8：性能/内存 A/B

- [ ] 固定负载（步数、token、temp、ignore_eos、filter_groups、seed、KV、NCCL 通道、graph/eager）写进 run 名；两臂差异是共享路径及其必要配置组合，不是“仅切换 SHARE”；完整差异写入配置差异表。
- [ ] 每臂 5 次随机/交替顺序运行，报告 run 级中位数与 bootstrap 95% CI；内存口径写“8 秒对齐峰值”；归档原始 `MemTotal/MemAvailable` JSONL（gzip）供重算。
- [ ] 清理残留后取三节点基线；2 秒采样整机 `MemTotal-MemAvailable`；按第 5 节口径计算逐节点峰值、8 秒对齐合计峰值、增量、模型加载/bound bytes/PSS/phase 窗口。
- [ ] 运行 `diagnostics/summarize_perfmem.py`、`diagnostics/summarize_revision_stats.py`、`diagnostics/archive_memory_series.py` 等脚本生成汇总；核对共享臂真实计算的 `copied_base_bytes=0`、`MEGATRON_BASE_AUDIT_OK`、内容/版本审计、exit 0。

### Step 9：Checkpoint / resume

- [ ] 保存新 `global_step_N`，检查 manifest 的 `qkv_storage_layout`、`hf_model` 只有 adapter、无完整基座文件。
- [ ] 若测 resume：复制完整 checkpoint 到三节点独立 snapshot（所有 rank shard + `.metadata` + `data.pt`）；新进程从 snapshot 恢复，验证重新 IPC bind、adapter/optimizer 加载、后续 step 正常。
- [ ] 测 layout mismatch 是否被拒绝（不同 layout 的 checkpoint 不能加载）。
- [ ] 共享路径 resume 仍按模型单独验证；未验证前保持 fail-closed。

### Step 10：归档与记录

- [ ] 失败/作废 run 记入 `results/attempts.json`；保留日志/exit code，不复用输出目录。
- [ ] 更新本手册/相关报告中的模型差异、限制和新增坑；正式 perfmem 与历史归档不改。
- [ ] 源码/脚本改动保持未提交，向用户汇报变更清单，由用户确认提交。

---

## 8. 症状 → 根因 → 处理速查

| 症状 | 根因 | 处理 |
|---|---|---|
| peer Ray worker 起不来 | 源码/.venv 只在 node1 | 同步到三节点同路径 |
| 跨节点 vLLM Gloo 失败/连到 127.0.0.1 | 容器 hostname 解析 loopback，接口未选 | `configure_ray_socket_ifname()` 或显式 `GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME` |
| Hydra 报 `RAY_DEDUP_LOGS` 类型错误 | Hydra 把 `0` 解析成 int，Ray 要字符串 | 值加引号 `'0'` |
| vLLM master 端口 `EADDRINUSE` | 端口竞态/旧进程占用 | 保留日志，换新 run/output；确认 `get_free_port` 预留生效 |
| resume 报缺 `.metadata` 或 peer shard | 非共享 FS 的 DCP 需要所有 rank 文件 | 独立 snapshot 合并所有 shard+metadata+data.pt 同步三节点 |
| 本地模型目录被当 Hub repo id | 远端节点目录不可见/不完整 | 同步模型目录；检查三节点路径与完整性 |
| `KeyError ... weight_scale_inv` | FP8 反量化/同步不完整 | 重新转换并校验全 BF16、0 scale 键、config dtype |
| vLLM `MergedColumnParallelLinear` 无 `data` | 权重目录半成品/不一致 | 重新生成并同步一致目录 |
| 共享路径临时多出一份全尺寸基座 | 读取了 `LoRALinear.weight` 合并属性 | exporter 必须解包 `base_layer`/`to_wrap`，只读 raw Parameter |
| FULL CUDA Graph 输出错 token/NaN | 共享路径 FULL graph 数值异常 | 共享强制 eager 或 PIECEWISE，配置拒绝 FULL |
| meta 参数残留 / 参数逃出 meta | 构造器显式 `device=cuda` 或未物化 runtime buffer | meta-safe patch；补 `_materialize_runtime_buffers` |
| `Base layout mismatch` / 无 zero-copy view | PP layout、tied head、mapping 或 QKV layout 不匹配 | 对齐 vLLM `get_pp_indices`、tied 导出、`projection_contiguous` |
| packed view 报 gap/overlap/stride | QKV/GDN 打包顺序或 offset 不连续 | 检查 `packed_modules_mapping`、shard order、`split_contiguous_qkv` |
| norm 结果在小值上有偏差 | BF16 里做 `raw+1` 舍入 | 必须 FP32 加；确认 transform 生效 |
| GDN 输出不对/融合路径绕过 norm | fused GDN decode 直接读 raw weight | patch `forward_cuda` 禁用 fused decode，退回常规/triton 路径 |
| `storage replaced` / 非有限参数 | `process_weights_after_loading` 新建参数或 IPC 绑定错位 | 修 vLLM patch/loader，审计 storage identity 与 finite |
| `expandable_segments` 相关 IPC 失败 | 共享 IPC 导入存储与 expandable segments 不兼容 | 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` |
| 共享配置直接 `NotImplementedError` | offload/merge/VPP/非 async/非 PP/TP≠1/非 BF16/量化/FULL graph/sleep | 按 2.3 表逐项修正 |
| resume 报 QKV layout mismatch/缺 metadata | checkpoint 布局与当前布局不一致 | 用匹配布局的 checkpoint，或保留旧布局运行 |
| 27B `FULL_DETERMINISM` 启动失败 | `VLLM batch_invariant mode is not supported for GDN_ATTN` | 不启用；改用同臂复跑对照并限定结论 |
| 27B rollout logprob 差约 1e-3 | BF16 归约/内核非确定性 + GDN transform 边界 | 记录为数值级差，不宣称逐 token 位级一致 |
| 只看 PSS 以为省了很多/漏了内存 | CUDA/驱动/内核/共享页不在进程 PSS | 同时看整机 8 秒对齐峰值、加载/bound bytes、PSS、phase 窗口 |
| 整机内存基线偏高 | 旧 pytest/Ray 残留或容器服务 | 确认后清理残留，固定基线口径，不 drop caches |
| 汇总缺日志/响应 | TaskRunner 产物落在 node2/node3 容器 | 去对应节点容器 `output/`/`logs/` 取回并核对 |

---

## 9. 代码改动地图（便于维护/审查）

| 文件 | 职责 |
|---|---|
| `scripts/run_q25_3b_pp3_single.sh` | 3B launcher：模型/长度/KV/NCCL/共享开关/精度专用 env；shared 下校验 offload、expandable_segments、resume、自动切 `megatron_ipc`/`projection_contiguous`/PIECEWISE |
| `scripts/run_q38_27b_bf16_ipc.sh` | 27B launcher：同上；默认 shared；支持 `MODEL` 覆盖为 BF16-DEQUANT；`decoupled_gdn_lora=true` |
| `verl/verl/workers/config/rollout.py` | 新增 `share_megatron_base`、`pipeline_model_parallel_size`、`full_determinism` 等字段及 fail-closed 校验 |
| `verl/verl/trainer/config/rollout/rollout.yaml` | 配置默认值 |
| `verl/verl/trainer/ppo/v1/trainer_base.py` | actor/rollout 初始化顺序；共享要求 `init_rollout_before_actor=false` |
| `verl/verl/workers/engine_workers.py` | actor 初始化后收集 PP 基座并启动 IPC server |
| `verl/verl/workers/engine/megatron/utils/base_share.py` | `collect_pp_base()` 零拷贝导出、tied 输出头、解包 LoRA、映射支持 |
| `verl/verl/workers/engine/megatron/utils/qkv_contiguous.py` | `projection_contiguous` QKV 布局与拆分 |
| `verl/verl/workers/engine/megatron/utils/checkpoint_manager.py` | checkpoint 的 QKV layout 记录与加载校验、metadata 广播 |
| `verl/verl/workers/rollout/vllm/vllm_async_server.py` | `VERL_MEGATRON_BASE_SHARE`、多节点接口选择、`VERL_VLLM_PP_NCCL_CUMEM_ENABLE`、端口预留、server 启动 |
| `verl/verl/workers/rollout/vllm/utils/direct_base_ipc.py` | 同节点一次性 ZMQ IPC server/request，CUDA IPC handle 导出 |
| `verl/verl/workers/rollout/vllm/utils/megatron_ipc_common.py` | IPC payload v1/v2、描述符、transform capability、meta 参数绑定/校验 |
| `verl/verl/workers/rollout/vllm/utils/megatron_ipc_loader.py` | `megatron_ipc` loader：meta 建模、请求绑定、runtime buffer 物化、storage/finite 审计 |
| `verl/verl/workers/rollout/vllm/utils/zero_centered_norm.py` | 零中心 norm 的消费者延迟 FP32 +1、meta-safe 初始化、禁用 fused GDN decode |
| `verl/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py` | `rebuild_ipc()` 接收端按本地 device 重建 storage |
| `verl/verl/workers/rollout/vllm/utils/vllm_utils.py` | 注册 loader、共享审计 `MEGATRON_BASE_AUDIT_OK`、adapter-only 热更新 |
| `verl/verl/utils/distributed/net_utils.py` | `configure_ray_socket_ifname()`、`get_free_port()` |
| `diagnostics/dequant_fp8_to_bf16.py` | 27B FP8→BF16 反量化与配置清理 |
| `diagnostics/sitecustomize.py` | opt-in vLLM worker 内存探针 |
| `diagnostics/summarize_perfmem.py` / `summarize_precision.py` / `summarize_phase_memory.py` | 正式 perfmem、精度 A/B、phase 窗口汇总 |
| `verl/tests/workers/...`、`verl/tests/utils/test_bucketed_weight_transfer.py` | IPC/common/loader/norm/QKV/base_share/checkpoint/config 单测（本轮 142 passed） |

---

## 10. 当前边界与后续演进

- **已验证**：Qwen2.5-3B BF16、Qwen3.8-27B BF16-DEQUANT；dense、TP1/PP3/DP1；frozen unmerged LoRA；eager/PIECEWISE；同节点 CUDA IPC；三节点整机内存与精度 A/B。27B 已跑通真实训练、adapter-only 同步、checkpoint、新进程 resume/rebind、固定 greedy。
- **未验证/禁止**：35B/200B、FP8/MoE 的完整 exporter/binder；FULL CUDA Graph（共享路径拒绝）；VPP；TP>1；`free_cache_engine`/sleep 开启；3B shared resume；27B 逐 token 位级确定性（GDN batch-invariant 不支持）；一通道 NCCL 在更大模型/MoE 上的内存与性能。
- **已知待收敛**：27B GDN 的 `add_fp32` 延迟变换与确定性/fused 内核；通用 MoE/FP8 导出；把新模型接入 checklist 自动化成启动前自检脚本；三节点文件同步与校验自动化；launcher 配置去重（3B/27B 大量重复参数可抽公共片段）。
- **文档关系**：
  - 性能/整机内存结论：`results/PERF_MEMORY_3B_27B.md`
  - 精度 A/B：`results/PRECISION_PARITY_3B_27B.md`
  - 3B/27B 实验流程 23 条坑：`results/PITFALLS_3B_27B.md`
  - 逐 run 失败/排除：`results/attempts.json`
  - 27B 单基座验收：`results/q38-27b-bf16-ipc-single-base-validation.md`
  - 3B IPC 验证：`results/META_IPC_VALIDATION.md`
  - NCCL/KV/内存清理：`results/MEMORY_REDUCTION_NCCL_KV.md`
  - 通用 BF16 IPC 测试：`results/generic-bf16-ipc-tests.md`
  - 机器/集群底座：`multi-dgx-setup/01-集群组建与网络.md`、`02-vllm三机推理.md`、`03-ms-swift三机训练.md`
  - 本手册同步副本：`multi-dgx-setup/04-verl训推单副本-优化代码文档/04-verl三机适配与新模型接入踩坑.md`

---

## 11. 2026-12-18/19 补充：Qwen3.5-122B-A10B（MoE）接入

上面第 10 节保留 2026-12-17 当时边界（“35B/200B、FP8/MoE 未验证”）；2026-12-18/19 已新增 **Qwen3.5-122B-A10B（`Qwen3_5MoeForConditionalGeneration`，122B 总参 / ~10B 激活）** 隔离接入与三节点有界冒烟，详见：

- [05-Qwen3.5-122B-A10B-MoE接入与三机共享基座.md](05-Qwen3.5-122B-A10B-MoE接入与三机共享基座.md)
- 摘要：`results/qwen35_122b_bringup_20261218/smoke/SMOKE_SUMMARY.md`

要点（不改变 3B/27B 已验证路径与脚本）：

- 新增 opt-in `VERL_CONTIGUOUS_MOE_EXPERTS=1` 预加载连续化 hook（`moe_storage.py`），32 modules/8192 experts/77.3 GB per stage；必须在 HF loader 前 `preserve_values=False` 丢弃旧分散 storage 再连续分配，否则 122B 旧+新约 166 GB 在 128 GB 节点 OOM（smoke1 失败现场保留）。
- `megatron_ipc_common.py` 新增 MoE canonical per-expert → fused `w13_weight`/`w2_weight` 零拷贝 binder；`moe_backend=triton` 避免 FlashInfer CUTLASS `swap_w13_to_w31()` 拷贝；smoke3 三 rank `copied_base_bytes=0`。
- `megatron_ipc_loader.py` post-load 检查忽略 vLLM `replace_parameter()` 重置的 `_version`，仍严格比较 data_ptr/storage_ptr/shape/stride/storage_offset；smoke3 `MEGATRON_BASE_AUDIT_OK` 通过。
- 隔离 122B launcher 默认 `GPU_MEMORY_UTILIZATION=0.20`（共享基座驻留时 `0.30` 会被 vLLM 初始 free-memory 校验拒绝，smoke2 失败现场保留）与显式 512 MiB KV reserve。
- smoke3：`render.exit-code=0`、`exit-code=0`、无 worker death/traceback/ERROR；LoRA 仅挂 attention/GDN 投影，未验证非零 advantage 梯度幅度、外置 adapter 激活、122B resume/rebind 与长训练（非阻塞）。
- 限制修正：原第 10 节“MoE 完整 exporter/binder 未验证”仅适用于该历史日期；2026-12-18/19 已通过 122B 有界 1-step 冒烟与 MoE 零拷贝 binder/连续化测试，但上述未完成项仍保留为边界，不声称长训稳定性。
