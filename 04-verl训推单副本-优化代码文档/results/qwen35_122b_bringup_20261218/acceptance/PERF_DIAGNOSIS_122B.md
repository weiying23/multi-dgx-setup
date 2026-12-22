# 122B 训练流程性能定位（2026-12-22 更新，已收尾）

所有数据来自三节点 GB10（每节点 128 GB 统一内存，20 核 aarch64）上的 Qwen3.5-122B-A10B BF16 训练流程，模型按层切成三段流水（PP3），每节点一段。未注明来源的数字均取自各 run 的 `run.log` 逐步指标、调度日志或保留的剖析 trace，run 名见文末。

## 1. 结论（2026-12-22 更新）

1. **当前单步主要瓶颈仍是 rollout 生成。** 8 并发 2+6 基线 `acc122b-bsweep-b8-eager-20261220-073023`：单步 307.89 s，其中 rollout 生成 231.36 s（75.1%），旧策略对数概率重算 33.69 s（10.9%），参数更新 41.44 s（13.5%）。24 并发配置 `acc122b-nseq24-pool8x1-20261221-022539`（`max_num_seqs=24`、KV 1.5 GiB）：单步 267.64 s，其中 rollout 生成 196.94 s（73.6%），`old_log_prob` 25.02 s（9.3%），`update_actor` 44.42 s（16.6%）。真实 24 并发 + KV 1.75 GiB `acc122b-kv175-nseq24log-pool8x1-20261221-030817`：单步 251.22 s，其中 rollout 生成 163.44 s（65.1%），`old_log_prob` 32.98 s（13.1%），`update_actor` 53.27 s（21.2%），其余约 0.6%。两相位均衡 `acc122b-kv175-pp1212-pool8x1-20261221-034438`（12/12/0）：单步 196.51 s，其中 rollout 生成 129.34 s（65.8%），`old_log_prob` 24.82 s（12.6%），`update_actor` 40.97 s（20.8%），其余约 0.7%。单相位 `24/0/0`（`acc122b-kv175-pp2400-pool8x1-20261221-035810`）：单步 204.90 s，其中 rollout 生成 138.63 s（67.7%），`old_log_prob` 24.37 s（11.9%），`update_actor` 40.64 s（19.8%），其余约 0.6%；比 12/12/0 慢，说明每轮前向次数不是越少越好。偏斜两相位 `16/8/0`（`acc122b-kv175-pp1680-pool8x1-20261221-050636`）：单步 217.56 s，其中 rollout 生成 142.52 s（65.5%），`old_log_prob` 32.99 s（15.2%），`update_actor` 40.63 s（18.7%），比 12/12/0 更慢。生成仍是最大单项；训练侧两项合计约 24%–34%，不是唯一瓶颈。
2. **8 并发 v12 trace 的相位等待（已更正时钟对齐）：** 周期约 306.5 ms，node1 忙碌约 133 ms，空泡约 172.1 ms（约 56%）。node1 2-token 段约 [0, 43.9] ms、6-token 段约 [45, 134.4] ms，主计算流在 134.39→306.50 ms 没有 kernel；空泡约等于 node2 6-token [135.0, 218.1] 的 83.1 ms + node3 6-token [218.1, 306.0] 的 87.9 ms + 采样/广播/交接约 0.5–1 ms（末项为推断）。阶段间真实交接约 0.5–1 ms。
   - **更正：** 旧版基于未对齐跨节点时间戳的“node3 +约 103 ms、交接 17.6 ms、三段全空 16/65 ms、全空 6.3% / 单节点 61.4% / 双节点 32.4%”全部作废。相对 node1，node2 原始时间戳需减 17.1 ms，node3 原始时间戳需加约 67.9 ms。
   - 旧 `diagnostics/traces/decode_step_diagram_v12.txt` 的原始时间线已替换为更正摘要；旧对齐图不再作为依据。
3. **为什么 2+6 会形成、且 6→2 会卡住（代码 + trace）：**
   - vLLM 0.31.0 的 `v1/core/sched/async_scheduler.py` 设置 `decode_stagger = pp_size`；CUDA 固定为 3，只有 XPU 可用 `VLLM_XPU_PP_MICROBATCH` 关闭。请求被 decode 调度后设置 `next_decode_eligible_step = current_step + 3`，即同一请求每隔 3 个 engine step 才能再次 decode，相位由首次 decode 的 step 模 3 决定，最多 3 个相位档。
   - v2 `PPHandler` 在非末段 rank 用 `broadcast_stream` 接收 `pp_broadcast` 组两次广播（Long `sampled_tokens`、Int `combined`），记录 event 存入 `PendingRecv`；后续 `get_prev_sampled_outputs` 执行 `main_stream.wait_event(slot.event)`，整步主计算流等待，不按请求组区分。
   - 8 并发 2+6 的实测步序为 `gen_2 → gen_0 → gen_6 → gen_2`：2→6 中间有空步，`gen_6` 阻塞 copy [33.34, 44.88] 只等 node1 2-token 前向结束（43.9 ms）；6→2 相邻无空步，`gen_2` 被 6-token 广播事件挡到 306.50 ms。下一个 2-token 是另一组请求，其采样 token 已在 128.3 ms 回传，物理上可更早开始，但实现被整步广播等待挡住。
4. **分批/相位实验实测（除注明外，均为 8 prompts × n=3 = 24 请求、256 token、eager、无剖析器）：**
   - **2+6 基线** `acc122b-bsweep-b8-eager-20261220-073023`：`max_num_seqs=8`，3 波；rollout 231.36 s，单步 307.89 s，峰值 105.76 GiB。
   - **3+3+2** `acc122b-pp332-pool8x1-20261221-003823`：临时改 `AsyncScheduler` 按相位轮转分配；前两波 3/3/2、第三波漂为 4/3/1；rollout 267.45 s（比基线慢 15.6%），单步 338.92 s，峰值 108.93 GiB，rc=0。更慢的原因：每轮前向从 2 次变 3 次，固定权重读取和 kernel 启动开销增加；未开剖析器，无法用 GPU trace 验证内部等待。
   - **4+4** `acc122b-pp44b-pool8x1-20261221-012316`：按绝对相位 0/1 固定轮转；三波 rollout 67.46 / 67.32 / 67.68 s，总 rollout 215.31 s（比基线快 6.9%），单步 295.06 s，峰值 108.74 GiB，rc=0；相位稳定为 4/4/0，每条请求周期均值约 264.6 ms，仍保留第三相位空档。
   - **错误 4+4 尝试** `acc122b-pp44-pool8x1-20261221-010623`：按请求到达时的步号偏移，实际仍落成 3/3/2；rollout 252.52 s，峰值 108.82 GiB，不作为有效 4+4 结果保留。
   - **24 并发（无调度日志）** `acc122b-nseq24-pool8x1-20261221-022539`：`max_num_seqs=24`、`KV_CACHE_BYTES=1.5 GiB`；rollout 196.94 s（比基线快 14.9%），单步 267.64 s，峰值 108.74 GiB，rc=0。
   - **24 并发 + 调度日志** `acc122b-nseq24log-pool8x1-20261221-025231`：原始调度逻辑只加日志；rollout 189.38 s，峰值 108.69 GiB，rc=0。vLLM 日志显示 GPU KV cache 11,904 tokens，512 tokens/请求最大并发 23.25x，因此实际只有 **23 条同时在线**，第 24 条一直等待。稳态批次循环为 **7 → 6 → 10**（三个相位档），每条请求周期均值约 576 ms；第 24 条到 step 770（约 150.85 s）才开始 prefill，之后单独 decode 255 轮，约 103.9 ms/token、约 27 s 尾部。故该配置不是“24 条真正同时 decode”。
   - **KV 1.75 GiB + 24 并发 + 调度日志** `acc122b-kv175-nseq24log-pool8x1-20261221-030817`：`KV_CACHE_BYTES=1879048192`（1.75 GiB）、`MAX_NUM_SEQS=24`，原始调度逻辑只加日志。vLLM 日志显示 GPU KV cache **13,952 tokens**、512 tokens/请求最大并发 **27.25x**；24 条请求全部同时在 run（step 4 起 running=24，直到 step 769 才依次收尾），不再有 1.5 GiB 时第 24 条等待约 150 s、尾部单独 decode 约 27 s 的现象。稳态纯 decode（step 5–769）批次循环为 **6 → 6 → 12**，按首次 decode 相位分为 **12 / 6 / 6**（不是 8/8/8）；每条请求周期均值约 **584.6–586.8 ms**；调度日志 step 1–773 跨度 152.03 s。run.log 实测 rollout **163.44 s**，单步 **251.22 s**（`gen` 163.44、`old_log_prob` 32.98、`update_actor` 53.27、`adv` 0.11、`update_weights` 0.99、`dump_rollout_generations` 0.26 s），峰值 **108.64 GiB**（node2 100.63 / node3 103.92），rc=0、watchdog=0。相对同样只加日志的 1.5 GiB 轮 `acc122b-nseq24log-...`，rollout 189.38 → 163.44 s（-13.7%）；相对 8 并发基线，rollout 231.36 → 163.44 s（-29.4%），单步 307.89 → 251.22 s（-18.4%）；峰值与 1.5 GiB 轮基本持平（108.69 → 108.64 GiB），提高 0.25 GiB KV 未增加峰值。注意 rollout 计时与调度日志跨度口径不同，不能把 152.03 s 当作完整 rollout。
   - **KV 1.75 GiB + 强制 8/8/8** `acc122b-kv175-pp888-pool8x1-20261221-032056`：临时按绝对相位 0/1/2 轮转分配，实测首次 decode 相位为 **8 / 8 / 8**；稳态纯 decode 共 761 个 step 均为 batch=8。rollout **179.70 s**，单步 **255.81 s**（`gen` 179.70、`old_log_prob` 33.33、`update_actor` 41.33、`adv` 0.09、`update_weights` 1.00、`dump_rollout_generations` 0.25 s），峰值 **108.95 GiB**（node2 101.93 / node3 103.10），rc=0、watchdog=0。相比 12/6/6 的 `acc122b-kv175-nseq24log-...`：rollout 163.44 → 179.70 s（**慢 9.9%**），单步 251.22 → 255.81 s（慢 1.8%），调度日志稳态 3 步周期均值约 580 → 637 ms。8/8/8 仍是 3 个非空相位、每轮仍 3 次前向，没有减少前向/广播次数；按 256 专家、top8、均匀路由估算每轮每层触达专家数约 170 → 172（约 +1.3%，估算不是实测），不足以单独解释 10% 变慢；没有 24 并发 trace，不能确定剩余原因，且为单次对照。结论：暂不采用 8/8/8。
   - **KV 1.75 GiB + 两相位 12/12/0** `acc122b-kv175-pp1212-pool8x1-20261221-034438`：用可复用相位配额临时分配 12 条到相位 0、12 条到相位 1、第三相位空。实测首次 decode 相位为 **12 / 12 / 0**，稳态循环 **12 → 12 → 空**（纯 decode 510 个 step 均为 batch=12，另有 259 个空 step 不跑前向）；每条请求仍每 3 个 engine step decode 一次，每轮只有 **2 次非空前向**；调度日志 step 1–773 跨度 116.44 s，三相位 3 步周期均值约 **441 ms**（12/6/6 约 580 ms）。vLLM 日志仍为 KV cache 13,952 tokens、最大并发 27.25x，24 条全部在线。run.log 实测 rollout **129.34 s**，单步 **196.51 s**（`gen` 129.34、`old_log_prob` 24.82、`update_actor` 40.97、`adv` 0.08、`update_weights` 0.93、`dump_rollout_generations` 0.23 s），峰值 **106.60 GiB**（node2 99.80 / node3 101.70），rc=0、watchdog=0。相比 12/6/6 `acc122b-kv175-nseq24log-...`：rollout 163.44 → 129.34 s（**快 20.9%**），单步 251.22 → 196.51 s（**快 21.8%**），峰值 108.64 → 106.60 GiB（-2.04 GiB）；相比 8/8/8 rollout 179.70 → 129.34 s（快 28.0%）；相比 8 并发基线 rollout 231.36 → 129.34 s（-44.1%），单步 307.89 → 196.51 s（-36.2%）。临时补丁退出后已恢复原始 sha256 并清理配额文件。
   - **KV 1.75 GiB + 单相位 24/0/0** `acc122b-kv175-pp2400-pool8x1-20261221-035810`：全部 24 条固定在相位 0，实测首次 decode 全部 mod3=0，稳态循环 **24 → 空 → 空**；pure decode 256 个 step 中 254 个 batch=24（另有启动/收尾 17、7 各 1 个 step），515 个空 step 不跑前向；每轮只有 **1 次非空前向**；调度日志 step 1–775 跨度 126.91 s，3 步周期均值约 **480.8 ms**（12/12/0 约 441 ms），其中 batch=24 的 step 平均约 477 ms，两个空 step 各约 1.8–1.9 ms。vLLM 日志仍为 KV cache 13,952 tokens、最大并发 27.25x，24 条全部在线。run.log 实测 rollout **138.63 s**，单步 **204.90 s**（`gen` 138.63、`old_log_prob` 24.37、`update_actor` 40.64、`adv` 0.03、`update_weights` 0.95、`dump_rollout_generations` 0.22 s），峰值 **108.29 GiB**（node1 108.29 / node2 101.14 / node3 99.77），rc=0、watchdog=0。相比 12/12/0：rollout 129.34 → 138.63 s（**慢 7.2%**），单步 196.51 → 204.90 s（慢 4.3%），峰值 106.60 → 108.29 GiB（+1.69 GiB），周期约 441 → 480.8 ms（+9.0%）；相比 12/6/6 rollout 163.44 → 138.63 s（快 15.2%），单步 251.22 → 204.90 s（快 18.4%）；相比 8 并发基线 rollout 231.36 → 138.63 s（-40.1%）。结论：单次 batch=24 前向（约 477 ms）比 12/12/0 的两次 batch=12 前向合计（约 439 ms，由周期扣除空步推算）更慢；减少前向次数不是单调越快，batch 12→24 后激活/专家并集/访存或 PP 重叠损失抵消了少一次前向的收益。不采用。补丁退出后已恢复原始 sha256 并清理配额文件。
   - **KV 1.75 GiB + 偏斜两相位 16/8/0** `acc122b-kv175-pp1680-pool8x1-20261221-050636`：用参数化配额固定 16 条到相位 0、8 条到相位 1、第三相位空；实测首次 decode 相位为 **16 / 8 / 0**，稳态每轮 2 次非空前向；pure decode 510 个 step 均为 batch=16 或 batch=8（各 255 个），另有 263 个空 step。调度日志 step 1–773 跨度 131.25 s，3 步周期均值约 **498 ms**（其中 batch=16 相位步间隔约 382.5 ms、batch=8 约 114.5 ms、空步约 1.9 ms）。run.log 实测 rollout **142.52 s**，单步 **217.56 s**（`gen` 142.52、`old_log_prob` 32.99、`update_actor` 40.63、`adv` 0.10、`update_weights` 0.93、`dump_rollout_generations` 0.26 s），峰值 **108.52 GiB**（node2 102.38 / node3 102.37），rc=0、watchdog=0。相比 12/12/0：rollout 129.34 → 142.52 s（**慢 10.2%**），单步 196.51 → 217.56 s（慢 10.7%），峰值 106.60 → 108.52 GiB（+1.92 GiB），周期约 441 → 498 ms（+12.9%）。结论：同为 2 次非空前向，偏向大 batch 的 16/8 比均衡 12/12 更慢；不采用。补丁退出后已恢复原始 sha256 并清理配额文件。
5. **机制/下一步：** 对外部分波（`max_num_seqs=8` 的 3 波）只是问题的一层；KV 1.5 GiB 时实际只能容纳 23 条，扩到 1.75 GiB 后 24 条才真正同时在线，rollout 从 231.36 s 降到 163.44 s。真实 24 条原始分档为 12/6/6；强制 8/8/8 实测反而更慢（rollout +9.9%），说明同是三相位时单纯均分不减少前向次数，未带来收益；两相位 12/12/0 把每轮非空前向从 3 次降到 2 次，rollout 降到 129.34 s（比 12/6/6 快 20.9%），且峰值更低；单相位 24/0/0 实测 rollout 138.63 s、单步 204.90 s、峰值 108.29 GiB，比 12/12/0 慢 7.2%；偏斜两相位 16/8/0 实测 rollout 142.52 s、单步 217.56 s、峰值 108.52 GiB，比 12/12/0 慢 10.2%，说明前向次数并非越少越好，且同为两次前向时均衡 12/12 优于偏斜 16/8；当前最优实测配置仍是 **KV 1.75 GiB + 24 并发 + 12/12/0**。实验补丁已做成参数化 `/tmp/pp_phase_quota` 机制，后续不再手改调度器。精度回归已完成：单组 24 请求固定响应下原始调度与 `12/12/0` 的 3 个 rank 梯度、LoRA adapter、optimizer 状态 hash 全部逐位一致；固定 greedy 输出波动与基线同量级，未发现相位配额导致精度退化。完整答案正确率评测当时尚未做（256 token 截断导致 score 全为 0；已由第16.5节完成）。下一步转向受控时间窗（而非全量）的 24 并发 trace，定位剩余等待后再决定是否修改 `PPHandler`/广播等待逻辑；训练侧优化放在最后。
6. **早期结论的保留与限制：** 第 2–14 节中的并发扫描、硬件上限、CUDA Graph、训练侧时间线和 `decode_three_stages_v12_v8.txt` 保留为历史数据；其中第 12.2 节已按更正后的对齐重写。文中“读权重下限”均为按带宽推算的估算值，不是实测耗时，不能与实测忙碌时间混用。

7. **本轮收尾结论（2026-12-21，详见第 16 节）：** 训练侧单变量 `EMPTY_CACHE_PER_MICRO_BATCH=0` 通过固定 24 响应逐位 parity，单步 195.23 s（基线 196.51 s，-0.65%）；受控 24 并发 rollout trace 确认 12/12/0 窗口内三节点非通信计算占空比 52.7%/44.7%/47.6%，空泡 47%–55% 来自下游计算/广播依赖等待而非链路传输带宽；将每次 active step 的两次广播合并为一次 int64 打包广播的 `PPHandler` 临时补丁单次 A/B 把 rollout 129.08→98.75 s（-23.5%）、单步 195.23→164.70 s（-15.6%），固定 24 响应逐位 parity 通过，峰值 108.99 GiB；补丁临时应用后已恢复原 `pp_utils.py` sha256。完整答案 greedy 门禁（24 个固定 prompt）：基线原 PP、960 token 上限 21/24=87.5%，3 题截断；最终候选 960 token 上限 22/24=91.67%，2 题截断；最终候选放宽到 1536 token、并发 6（实际 vLLM 日志 KV cache 48,832 tokens、1,792 tokens/请求最大并发 27.25x，峰值 109.78 GiB）后 **24/24=100%**，24 条全部含 `\boxed{}`、最大 1858 字符、无截断；按输入文本 sha256 匹配，最终候选 24 题全对，相对基线无回退。最终推荐性能候选：**KV 1.75 GiB + 24 并发 + 相位 12/12/0 + `EMPTY_CACHE_PER_MICRO_BATCH=0` + `PPHandler` 单次打包广播补丁**；补丁 diff/完整命令/日志/精度输出已合并归档，当前集群 vLLM 文件保持原始 sha256。限制：无 ncu/nsys，NVML `mem_util` 始终为 0，无法给出可信的内存带宽利用率直接测量值；IB RDMA 计数器全程静态，网络仅能引用 netdev 计数。

8. **多步稳态复核（2026-12-22，详见第 17 节）：** 在 6 prompts×n=3=18 请求、真实 EOS、384 token 响应上限、KV 1.75 GiB、相位 9/9/0、`EMPTY_CACHE_PER_MICRO_BATCH=0` 下无剖析器跑完 20 步（`acc122b-kv175-steady20cap384-pool8x1-20261222-023503`，rc=0，峰值 110.18/100.48/105.46 GiB）：step1 启动开销为 `old_log_prob` 31.173 s、`update_actor` 33.587 s、单步 228.970 s；稳态 step6–20 均值降到 **8.799 / 26.887 / 181.791 s**（`gen` 145.099 s），启动等待只出现在首步。稳态时间里 rollout 生成占 79.82%，`old_log_prob` 4.84%，`update_actor` 14.79%（训练两阶段内部 `old_log_prob` 约 24.7%、`update_actor` 约 75.3%）。step10 短窗口 trace（`acc122b-kv175-steadytr10-pool8x1-20261222-034654`，rc=0，峰值 108.30 GiB）直接实测：update 阶段 node1/node2/node3 非通信计算并集 **23.994 / 21.454 / 20.536 s**（node1/node3=1.168），通信并集 2.117 / 4.919 / 5.943 s，空闲 1.563 / 1.302 / 1.195 s；node1/stage0 计算仍是关键路径，node2/node3 的通信并集主要是等 stage0 的 SendRecv 等待；profiler 开/关的 oldlog/update 相位仅 +2.7%/+2.9%，但 trace 收尾使 step wall 从 181.57 s 增到 274.23 s。实测奖励混有完成=1、截断=0，20 步中 13 步 `grad_norm>0`；但这是截断驱动的学习信号，不是自然难度混合数据，真正收敛验证仍需困难题混合数据。内存带宽仍无有效硬件计数器，IB 计数器不可用，网络流量仍远低于链路容量。稳态 run 使用 18 请求/384 上限，步绝对值不能与第 16 节 24 请求/256 固定长度直接对比；相对比例与阶段不均衡可比。

## 2. 每步时间构成

固定 256 token 回答、16 条并发、逐算执行、取第 2 步（`acc122b-graphab-eager-20261220-060347`）：

| 阶段 | 耗时（秒） | 占比 |
|---|---|---|
| 生成 `timing_s/gen` | 215.5 | 89.3% |
| 对数概率重算 `timing_s/old_log_prob` | 6.3 | 2.6% |
| 参数更新 `timing_s/update_actor` | 18.5 | 7.7% |
| 其余 | 1.0 | 0.4% |
| 合计 `timing_s/step` | 241.3 | 100% |

其他配置下生成的占比：

| run | 并发 | 每步合计 | 生成 | 生成占比 |
|---|---|---|---|---|
| `acc122b-g3-prelim-pool8x3-20261219-231541` step2 | 3 | 766 s | 728 s | 95% |
| `acc122b-g2f-mb1-2k-20261220-034106` step2（2k 输入） | 3 | 150 s | 117 s | 78% |
| `acc122b-perf-decode-seq18-20261219-074503` step1 | 18 | 436 s | 366 s | 84% |

## 3. 每个生成 token 一步的耗时与并发的关系

回答长度固定（`IGNORE_EOS=true`），逐算执行：

| 并发 | 回答长度 | 生成耗时 | 每 token 一步 | 折合总吞吐 | run |
|---|---|---|---|---|---|
| 1 | 256 | 82.4 s（step2） | 0.322 s | 3.1 token/s | `acc122b-bsweep-b1-eager-20261220-071217` |
| 4 | 256 | 运行中 | — | — | `acc122b-bsweep-b4-eager-20261220-071217` |
| 16 | 256 | 215.5 s（step2） | 0.842 s | 19.0 token/s | `acc122b-graphab-eager-20261220-060347` |
| 18 | 上限 512，均值 437–466 | 352–404 s | 0.69–0.88 s | 20–24 token/s | `acc122b-perf-decode-seq18-20261219-074503` |

并发 18 一行按最长回答 512 token 折算是 0.69–0.79 s，按平均长度折算是 0.78–0.88 s。并发 3 的历史运行折合每 token 一步约 0.17 s（`acc122b-g2b-realeos6-20261219-074503`，生成 68–103 s，均值 384–641 token）。

单步运行（`TOTAL_STEPS=1`）的生成时间比第 2 步多约 13–15 秒的固定部分，因此比较一律取 2 步运行的第 2 步。

## 4. 硬件上限（`diagnostics/roofline_micro.py`，三节点空闲时测）

| 节点 | 读带宽（1/2/4 GiB 求和） | bf16 方阵乘峰值 |
|---|---|---|
| node1 | 196.6 / 186.5 / 193.0 GiB/s | 81.0 / 87.1 TFLOP/s（4096³ / 8192³） |
| node2 | 222.8 / 222.0 / 222.9 GiB/s | 85.0 / 97.7 TFLOP/s |
| node3 | 220.1 / 222.1 / 222.4 GiB/s | 88.6 / 96.6 TFLOP/s |

同一块 4096×4096 权重分别对 1、16、64、256 行做矩阵乘，每秒处理的行数为 5.6 千、11.8 万、44 万、135 万（node2/3）：对普通矩阵乘，批量越大每读一次权重产出的 token 越多。

## 5. 解码一步的读权重下限

模型配置：48 层，每层 256 个路由专家、每个 token 用 8 个，专家中间维 1024，隐藏维 3072。每层专家权重 4.83 GB，其余（注意力、线性注意力、共享专家）约 0.30 GB。并发为 B 时每层被读到的专家比例是 `1 − (1 − 8/256)^B`。

| 并发 | 每层被读专家数 | 一步读取量 | 读权重下限（按 236 GB/s） | 实测 | 实测 / 下限 |
|---|---|---|---|---|---|
| 1 | 8.0 | 21.6 GB | 0.091 s | 0.322 s | 28% |
| 3 | 23.3 | 35.5 GB | 0.150 s | 0.17 s | 88% |
| 4 | 30.3 | 41.8 GB | 0.177 s | 运行中 | — |
| 16 | 101.7 | 106.6 GB | 0.451 s | 0.842 s | 54% |
| 18 | 111.4 | 115.4 GB | 0.487 s | 0.69–0.88 s | 56%–71% |

三节点按层接力，同一时刻只有一个节点在读权重，所以下限按单节点带宽算，不能用三节点聚合带宽。计算量方面，并发 16 时一步的浮点运算按三节点峰值算不到 0.002 秒，可以忽略。

由并发 1 与并发 16 两点：`每步时间 ≈ 读权重下限 + 约 0.23 s 固定开销 + 随批量增长的其余开销（并发 16 时约 0.16 s）`。并发 4、8、2 的结果出来后可以检验这个拆分。

## 6. CUDA Graph 对照（16 并发，256 token，逐算执行为基准）

| 执行方式 | step2 生成耗时 | 每 token 一步 | 相对基准 | 内存峰值 node1 | 结果 |
|---|---|---|---|---|---|
| 逐算执行（`ENFORCE_EAGER=true`） | 215.5 s | 0.842 s | — | 109.19 GiB | 完成 |
| 分段 graph（`VLLM_CUDAGRAPH_MODE=PIECEWISE`） | 239.3 s | 0.934 s | 慢 11% | 110.02 GiB | 完成 |
| 仅解码整步 graph（`FULL_DECODE_ONLY`） | — | — | — | — | 启动被拒 |

- 整步 graph 被框架自身的检查拒绝：`share_megatron_base currently requires compilation_config.cudagraph_mode=PIECEWISE; FULL graphs produced incorrect logits in the Qwen2 IPC validation`。要测它需要先去掉该检查并重新验证 logits。
- 分段 graph 的日志：`Graph capturing finished in 8 secs, took 0.16 GiB`；推理过程中出现 `_lora_shrink_kernel`、`_lora_expand_kernel`、`fused_moe_kernel`、`_fused_moe_lora_one_shot_kernel` 的 Triton 现场编译告警，这些算子在图外执行。
- 18 并发下的历史对照（上限 512 token）：分段 graph 376–386 s，逐算执行 352–404 s，无差别。

## 7. 生成进程的线程采样（48 并发，py-spy，30 秒 2999 个样本）

- 78.5% 的样本停在 `LoRAKernelMeta.prepare_tensors` 的一处显卡到内存同步上，即主线程在等待此前排队的显卡计算结束。
- 约 21% 的样本在处理器侧：算子调用与启动、LoRA 收缩/扩展、专家层调用等。
- 局限：同步等待的时间里除显卡实际计算外还可能包含算子之间的空档，线程采样区分不了。
- 采样方法：容器默认不允许附加到其他进程，需用 `docker exec --privileged` 运行 py-spy。

## 8. 训练侧

- 并发 16 的一步里，对数概率重算 6.3 秒、参数更新 18.5 秒，合计占每步 10%。
- 按 4096 个回答 token、每个 token 前向加反向约 6×2×10¹⁰ 次浮点运算估算，参数更新的计算量在三节点峰值下约 1.7 秒，实测 18.5 秒；对数概率重算约 1.1 秒，实测 6.3 秒。
- 即使训练侧快 30%，每步总时间也只减少约 3%。

## 9. 未完成项

- ~~真实 24 并发与 KV 1.75 GiB 验证~~：已完成（`acc122b-kv175-nseq24log-pool8x1-20261221-030817`）：KV 13,952 tokens、最大并发 27.25x，24 条全部同时在线，相位 12/6/6，rollout 163.44 s，峰值 108.64 GiB，rc=0。
- 8/8/8 对照已完成（`acc122b-kv175-pp888-pool8x1-20261221-032056`）：相位 8/8/8，rollout 179.70 s（比 12/6/6 慢 9.9%），峰值 108.95 GiB，不采用。
- 12/12/0 两相位对照已完成（`acc122b-kv175-pp1212-pool8x1-20261221-034438`）：相位 12/12/0，rollout 129.34 s（比 12/6/6 快 20.9%，比 8/8/8 快 28.0%），单步 196.51 s，峰值 106.60 GiB，rc=0；复用工具见 `patches/06-pp-phase-quota/`。
- 24/0/0 单相位对照已完成（`acc122b-kv175-pp2400-pool8x1-20261221-035810`）：相位 24/0/0，rollout 138.63 s（比 12/12/0 慢 7.2%），单步 204.90 s，峰值 108.29 GiB，rc=0；不采用。
- 16/8/0 偏斜两相位对照已完成（`acc122b-kv175-pp1680-pool8x1-20261221-050636`）：相位 16/8/0，rollout 142.52 s（比 12/12/0 慢 10.2%），单步 217.56 s，峰值 108.52 GiB，rc=0；不采用。
- 真实 24 并发在内存安全范围内的算子级时间线；当前 8 并发 v12 空泡 172.1 ms 的结论不能直接套到 24 并发；下一次需用受控 token 时间窗限制 trace 体积和内存。
- 相位配额配置的精度回归：已完成受控固定响应与固定 greedy 对照。决定性验证为单组 24 请求（1 prompt × `rollout.n=24`、固定 64-token 响应、scores `[1,0,0]×8`、KV 1.75 GiB）：原始调度 `acc122b-kv175-prec-1g24-orig-pool8x1-20261221-063809` 与 `12/12/0` `acc122b-kv175-prec-1g24-pp1212-pool8x1-20261221-064741` 的 `input_sha256=37082e57...` 相同，3 个 rank 的 `grad`、`adapter_before/after/delta`、`optimizer_state_before/after/delta` sha256 全部一致，`grad_norm=4.672774314880371`、`actor/pg_loss=5.960464477539063e-08`、`old_logprobs_mismatch_count=0`、advantage max/min `1.384434/-0.692217` 均逐位相同；两边 rc=0、无 Traceback/ERROR/worker death，峰值 108.90/108.62 GiB。固定 greedy 24 请求对照（`...051957` vs `...053152`）：基线与候选都因 MoE/批次数值非确定性出现同 prompt 多输出（基线 15/24 唯一输出、候选 17/24，重复样本平均字符相似度 0.930/0.962），差异未超出基线自身噪声。注意：256-token 截断使两轮 greedy score 全 0，**完整答案正确率/基准精度评测当时仍未做（已由第16.5节补完）**，不能把上述一致性表述成完整模型精度 benchmark 通过；早期 fixed24/same8 对照因 prompt 顺序或 GRPO uid 分组随机而污染梯度，仅保留为排查记录，不作结论依据。
- ~~真实 24 并发在内存安全范围内的算子级时间线~~：已完成受控时间窗三节点 trace（`acc122b-kv175-rollprof24w-pp1212-pool8x1-20261221-163322`，峰值 108.83/101.09/102.97 GiB，rc=0），分阶段计算/空转与广播等待见第 16.3 节。
- ~~`PPHandler` 整步采样广播等待的源码级修改与验证~~：已完成最小安全补丁（sampled_tokens + num_sampled/num_rejected 打包为一次 int64 广播），单次 A/B 与固定响应 parity 通过，完整答案正确率见第 16.5 节；临时补丁退出后三节点 `pp_utils.py` sha256 均恢复为 `c3e10545...`。
- ~~完整答案正确率/基准精度评测~~：2026-12-21 已完成 24 固定 prompt 的 greedy 门禁；基线 960 上限 21/24（3 题截断），最终候选 960 上限 22/24（2 题截断），最终候选 1536 上限 24/24=100%、全部含 `\boxed{}`、无截断；此前“完整答案正确率尚未做”的表述自此作废，仅保留为历史上下文。注意基线只跑到 960 上限，未单独跑基线 1536；最终候选 24/24 已达到该 24 题上限且覆盖基线 21 个正确样本，因此无回退，但严格同长度基线扩展对照未做。
- 仍未完成/硬件限制：训练侧无 ncu/nsys（内存带宽无硬件计数器）、IB RDMA 计数器静态；无剖析器与带剖析器运行每步约 25% 差异及跨节点 trace 偏移根因仍保留为开放问题；`PPHandler` 补丁收益为单次性能 A/B，建议长期采用前再复测一次以排除主机/时序噪声（固定响应 parity、greedy 24 题 100% 与 coherence 输出已交叉验证正确性）。
- 整步 graph（被检查拒绝，见第 6 节）。
- FP8 权重：节点上已有 `/opt/models/Qwen3.5-122B-A10B-FP8`，但框架在共享基座模式下拒绝量化模型，需要改设计后才能测。

## 10. 本文档用到的 run

`acc122b-g3-prelim-pool8x3-20261219-231541`、`acc122b-g2f-mb1-2k-20261220-034106`、`acc122b-perf-decode-seq18-20261219-074503`、`acc122b-perf-decode-seq18-pw-20261219-204523`、`acc122b-g2b-realeos6-20261219-074503`、`acc122b-graphab-eager-20261220-060347`、`acc122b-graphab-piecewise-20261220-060347`、`acc122b-graphab-fulldecode-20261220-060347`、`acc122b-bsweep-b1-eager-20261220-071217`。各 run 的 command、env、exit-code、日志与内存峰值见 `round3-metadata/<run>/`。

2026-12-21 新增的瓶颈与分批实验 run（command、env、exit-code、峰值原始记录合并见 `round4-metadata/round4-experiments.txt`；每个 run 的 `run.log.gz` 与调度日志合并归档在 `round4-metadata/round4-logs.tar.xz` 的 `<run>/` 路径下，不再按实验拆目录）：

- 基线 `acc122b-bsweep-b8-eager-20261220-073023`（2+6，`max_num_seqs=8`）
- 3+3+2 `acc122b-pp332-pool8x1-20261221-003823`
- 错误 4+4 `acc122b-pp44-pool8x1-20261221-010623`（实际仍 3/3/2，仅保留为失败尝试）
- 有效 4+4 `acc122b-pp44b-pool8x1-20261221-012316`
- 24 并发无日志 `acc122b-nseq24-pool8x1-20261221-022539`
- 24 并发 + 调度日志 `acc122b-nseq24log-pool8x1-20261221-025231`
- KV 1.75 GiB + 24 并发 + 调度日志 `acc122b-kv175-nseq24log-pool8x1-20261221-030817`（真实 24 条在线，12/6/6，rollout 163.44 s）
- KV 1.75 GiB + 24 并发 + 强制 8/8/8 `acc122b-kv175-pp888-pool8x1-20261221-032056`（8/8/8，rollout 179.70 s，较 12/6/6 慢 9.9%）
- KV 1.75 GiB + 24 并发 + 12/12/0 两相位 `acc122b-kv175-pp1212-pool8x1-20261221-034438`（12/12/0，rollout 129.34 s，单步 196.51 s，峰值 106.60 GiB）
- KV 1.75 GiB + 24 并发 + 24/0/0 单相位 `acc122b-kv175-pp2400-pool8x1-20261221-035810`（24/0/0，rollout 138.63 s，单步 204.90 s，峰值 108.29 GiB）
- KV 1.75 GiB + 24 并发 + 16/8/0 偏斜两相位 `acc122b-kv175-pp1680-pool8x1-20261221-050636`（16/8/0，rollout 142.52 s，单步 217.56 s，峰值 108.52 GiB）
- 精度：固定 greedy 24 请求基线/`12/12/0` `acc122b-kv175-prec-greedy-orig-pool8x1-20261221-051957` / `acc122b-kv175-prec-greedy-pp1212-pool8x1-20261221-053152`（基线/候选 15、17 个唯一输出，得分均 0，仅作输出波动对照）
- 精度：早期固定响应 24 请求 `acc122b-kv175-prec-fixed24-orig-pool8x1-20261221-054350` / `...-pp1212-...055418`、8 个重复 prompt `acc122b-kv175-prec-same8-orig-pool8x1-20261221-060434` / `...-pp1212-...061431` / `...-orig2-...062627`（prompt 顺序或 uid 分组随机导致梯度污染，不作结论依据，仅保留排查记录）
- 精度：单组 24 请求固定响应决定性对照 `acc122b-kv175-prec-1g24-orig-pool8x1-20261221-063809` / `acc122b-kv175-prec-1g24-pp1212-pool8x1-20261221-064741`（3 rank grad/adapter/optimizer hash 逐位一致，grad_norm 4.672774，rc=0）
- 本轮收尾（2026-12-21，均在 `round4-metadata/round4-experiments.txt` 与合并归档 `round4-logs.tar.xz` 中保留 command/env/exit-code/peak/日志/sha）：
  - 阶段1 训练三节点 trace：`acc122b-kv175-trainprof-pp1212-pool8x1-20261221-153902`（峰值 110.56 GiB；trace summary 归档）
  - 阶段2 `EMPTY_CACHE_PER_MICRO_BATCH=0` 性能与固定响应精度：`acc122b-kv175-emptycache0-pp1212-pool8x1-20261221-161310` / `acc122b-kv175-prec-emptycache0-pp1212-1g24-pool8x1-20261221-162417`（峰值 111.40/111.01 GiB）
  - 阶段3 24 并发受控 rollout trace：`acc122b-kv175-rollprof24w-pp1212-pool8x1-20261221-163322`（峰值 108.83 GiB）
  - 阶段4 PPHandler 单次打包广播性能与固定响应精度：`acc122b-kv175-ppopt-pp1212-pool8x1-20261221-165809` / `acc122b-kv175-prec-ppopt-pp1212-1g24-pool8x1-20261221-170831`（峰值 108.99/107.42 GiB，parity rc=0）
  - 阶段5 完整答案 greedy 门禁：基线 `acc122b-accfull-base-greedy-1g24-20261221`（960 上限，21/24，3 题截断，峰值 108.60 GiB）；最终候选 960 上限 `acc122b-accfull-final-greedy-1g24-20261221`（22/24，2 题截断，峰值 109.21 GiB）；最终候选 1536 上限 `acc122b-accfull-final-greedy-1g24-ext1536-20261221`（24/24=100%，全部 `\boxed{}`，峰值 109.78 GiB）
- 归档补充：`round4-logs.tar.xz` 的 `_fixtures/pp_utils.optimized.py`、`pp_utils_packed_broadcast.diff`、`pp_utils.orig.py` 保存 PPHandler 补丁与原文件；`_fixtures/stage5_accuracy_compare.txt` / `stage5_accuracy_compare_ext.txt` 保存按输入文本 sha256 匹配的分数对比（不同 run 的 uid 前缀/顺序会变化，不能按 uid 直接配对）。

可复用相位配额实验工具（不修改原验收 runner/launcher）：`patches/06-pp-phase-quota/`；调度器补丁从容器内 `/tmp/pp_phase_quota` 读取 3 个非负整数配额，运行脚本 `phase_quota_run.sh "12,12,0" pp1212` 负责应用到三节点、采集日志/峰值、退出时恢复原始 `async_scheduler.py`。

## 11. 并发扫描补全（逐算执行，256 token，取第 2 步）

| 并发 | 生成耗时 | 每 token 一步 | 读权重下限 | 实测 / 下限 | run |
|---|---|---|---|---|---|
| 1 | 82.4 s | 0.322 s | 0.091 s | 29% | `acc122b-bsweep-b1-eager-20261220-071217` |
| 2 | 96.5 s | 0.377 s | 0.120 s | 32% | `acc122b-bsweep-b2-eager-20261220-073023` |
| 4 | 154.8 s | 0.605 s | 0.177 s | 29% | `acc122b-bsweep-b4-eager-20261220-071217` |
| 8 | 235.2 s | 0.919 s | 0.281 s | 31% | `acc122b-bsweep-b8-eager-20261220-073023` |
| 16 | 215.5 s | 0.842 s | 0.451 s | 54% | `acc122b-graphab-eager-20261220-060347` |

- 并发 2、4、8 的下限按第 5 节公式补算：每层被读专家数分别为 15.6、30.3、57.4。
- 并发 8 慢于并发 16，同一次运行的两步之间则一致（231 s、235 s），不是单步抖动。原因未查明。
- 并发 1、2、4、8 的实测都约为下限的 3 倍：读权重的量解释不了耗时，另有一部分时间与读多少权重无关。第 12 节的时间线显示这部分主要是流水线等待，但时间线只在并发 16 下采集过。

## 12. 解码的算子级时间线（并发 16，逐算执行）

来源：run `acc122b-prof-torch-v7-pool8x16-20261220-084557`，PyTorch 剖析器记录 node1 上第一段流水的推理进程，分析脚本 `diagnostics/decode_timeline2.py`，输出保存在 `diagnostics/traces/decode_stage0_b16_eager_summary.txt`。原始时间线文件（168 MB）在运行结束后被验收脚本的清理步骤删除，未保留；v8 与 v12 的 node1 原始时间线已拷出，放在本机 `/tmp/opencode/prof-traces/`，因体积原因不入库。

剖析本身会拖慢运行（该 run 生成 128 个 token 用了约 107 秒，折合每个 token 一步 835 毫秒；不带剖析的同一配置为 842 毫秒，两者接近）。

每个 token 一步 835 毫秒，在 node1 上的构成：

| 项目 | 每 token 耗时 | 占比 |
|---|---|---|
| node1 执行计算算子 | 374 ms | 45% |
| 其中 `fused_moe_kernel`（专家层） | 269 ms | 32% |
| 其中稠密矩阵乘（cutlass 小分块核） | 82 ms | 10% |
| 其中线性注意力、逐元素、拷贝、LoRA 等 | 23 ms | 3% |
| 计算算子之间的启动空档 | 约 15 ms | 2% |
| node1 没有计算算子在运行（流水线等待；期间只有通信算子） | 约 445 ms | 53% |

- 每个计算段含约 2600 次算子启动，段内空档合计 6.2 毫秒。
- 专家层算子每次约 1.69 毫秒，每个计算段 63 次；稠密矩阵乘每次 151–313 微秒，每个计算段 182 次。
- 读权重下限（node1 负责的 16 层加词嵌入，并发 16）：专家权重 30.7 GB 约 130 毫秒，稠密部分约 6.3 GB 约 27 毫秒。专家算子实测为下限的 48%，稠密矩阵乘为 33%。
- 通信算子（NCCL）在该进程的显卡时间线上累计 83.5 秒，其中多数是等待对端的长时通信核，不能算作有效计算，已从“计算算子”中剔除。
- 该 run 在时间线保存之后被 112 GiB 看门狗停掉（剖析器使 node1 峰值到 112.76 GiB），另外两段流水的时间线没有保存；补充采集在进行中。

### 12.1 复核（另外两次剖析，结论一致）

| run | 并发 | 时间线长度 | 折合每个 token | node1 计算算子 | 占比 | 其中专家层算子 | 其中稠密矩阵乘 |
|---|---|---|---|---|---|---|---|
| `acc122b-prof-torch-v7-pool8x16-20261220-084557` | 16 | 109.6 s | 835 ms | 374 ms | 45% | 269 ms | 82 ms |
| `acc122b-prof-torch-v8-pool8x16-20261220-090211` | 16 | 96.6 s | 755 ms | 323 ms | 43% | — | — |
| `acc122b-prof-torch-v12-pool8x1-20261220-094225` | 8 | 118.8 s | 928 ms | 404 ms | 44% | 280 ms | 98 ms |

- 三次都是 node1 的计算算子占解码时间的 43%–45%，专家层算子占计算时间的约 70%。
- node1 的一次完整前向（16 层）的计算算子时长：16 条序列时约 210 毫秒，8 条序列时约 136 毫秒。按实测带宽算，读这一段权重的下限分别约 151 毫秒和 100 毫秒，即一次前向跑在带宽下限的 72%–74%。
- 时间线里还能看到与完整前向交错出现的较短的一组算子（约为完整前向的一半，90–120 毫秒），它们是什么没有查明；上面“每个 token”的数字把它们一并计入。
- 另外两段流水（node2、node3）的时间线没有拿到：日志显示三个节点的推理进程都启用了剖析器，但输出目录里只有 node1 这一段的文件。
- 剖析运行自身的内存峰值偏高：v11 为 113.67 GiB、v12 为 114.48 GiB（node1，在 112–115 GiB 预警区内，看门狗按 112 的限值停掉了运行）。这类运行不再继续做。
- 接入过程中的失败尝试（均保留在 `round3-metadata/`，不复用）：v3 两次（与其他运行撞车、覆盖项前缀写错）、v4（配置键不存在）、v6（配置键放错层级）、v9（未开启全局剖析器开关，推理侧剖析不会启动）、v10（覆盖项前缀写错）、v11（拷贝脚本在文件写完前拷贝，只得到残缺文件）。剖析运行结束后验收脚本会删除输出目录，时间线必须在运行结束前拷出。

### 12.2 三段流水的时间线（2026-12-21 更正）

node2、node3 的时间线写在各自本地的 `/workspace/learning/pp3-single-opt/output/<run>/profile/rollout/` 下：`/workspace` 不是三台机器共享的目录，验收脚本只清理 node1 上的那份。已取回 v7、v8、v11、v12 的三段文件，放在本机 `/tmp/opencode/prof-traces/`。

**关键更正：三段原始时间戳不能直接对齐。** 以 node1 为基准，node2 原始时间戳需要减 17.1 ms，node3 原始时间戳需要加约 67.9 ms；对齐后阶段之间的真实交接约 0.5–1 ms。旧版没有做这个校正，因此“node3 +约 103 ms、交接 17.6 ms、三台同时空闲 16/65 ms、全空 6.3% / 单节点 61.4% / 双节点 32.4%”以及按原始时间戳画出的 `diagnostics/traces/decode_step_diagram_v12.txt` 全部作废。

**8 条序列（`acc122b-prof-torch-v12-pool8x1-20261220-094225`）对齐后的实测：**

- node1 每周期约 306.5 ms；其中 2-token 前向约 [0, 43.9] ms，6-token 前向约 [45, 134.4] ms；主计算流在 134.39→306.50 ms 没有 kernel，空档约 172.1 ms（约 56%）。
- node1 全部忙碌约 133 ms（包含读权重与全部计算；读权重未单独打点）；空泡 172.1 ms 大于整个忙碌段，不能用估算的读权重下限来替代实测忙碌时间。
- 空泡组成：node2 6-token 前向约 [135.0, 218.1] ms（83.1 ms），node3 6-token 前向约 [218.1, 306.0] ms（87.9 ms），再加采样结果广播/交接约 0.5–1 ms（最后一项为结合代码与时间线的推断）。两者串行相加约 171 ms，与空档计算一致。
- 8 并发 2+6 步序为 `gen_2 → gen_0 → gen_6 → gen_2`：2→6 中间有空步，`gen_6` 的阻塞 copy [33.34, 44.88] 只等 node1 2-token 前向结束（43.9 ms）；6→2 相邻无空步，`gen_2` 的阻塞 copy 延续到 306.59 ms，被前一组 6-token 的采样广播事件挡到 306.50 ms。
- 下一个 2-token 是另一组请求，其采样 token 已在 128.3 ms 回传，物理上可在 134.4 ms 左右开始，但当前 `PPHandler` 的整步广播等待挡住了它。

**分档与广播等待的代码路径（vLLM 0.31.0）：**

- `v1/core/sched/async_scheduler.py` 中 `decode_stagger = pp_size`；CUDA 固定为 3，只有 XPU 可用 `VLLM_XPU_PP_MICROBATCH` 关闭。请求被 decode 调度后执行 `next_decode_eligible_step = current_step + decode_stagger`，同一请求每隔 3 个 engine step 才能再次 decode；相位由首次 decode 的 step 模 3 决定，最多 3 档。
- v2 `PPHandler`（`v1/worker/gpu/pp_utils.py`）在非末段 rank 通过 `broadcast_stream` 接收 `pp_broadcast` 组两次广播（Long `sampled_tokens`、Int `combined`），把 event 记入 `PendingRecv`；后续 `get_prev_sampled_outputs` 执行 `self.main_stream.wait_event(slot.event)`，整步主计算流等待，不按请求组区分。
- 因此 `max_num_seqs` 只扩大活跃请求池；相位档数仍是固定的 3 档。8 并发时 8 条请求落成 2+6，第三档空着；KV 1.5 GiB 时 24 条请求实际只有 23+1；KV 扩到 1.75 GiB 后 24 条全部在线，分档为 12/6/6；强制 8/8/8 实测更慢（179.70 s vs 163.44 s），见第 1 节。

**16 条序列（`acc122b-prof-torch-v8-pool8x16-20261220-090211`）：** 三段 busy 时长仍来自 trace 本身，不依赖跨节点对齐；v8 的 node1/node2/node3 计算忙碌分别为 41.4 s/35.7 s/37.5 s（窗口约 96 s，占比 43%/37%/39%）。旧版的跨节点重叠比例和“三台同时空闲”结论不再引用。

**没有解释的部分：** 跨节点 trace 时间戳存在固定偏移（NTP 已同步，根因未查明）；不带剖析器的运行与带剖析器运行之间每步约 25% 的差异未查明；24 并发这轮没有 GPU trace，不能把 v12 的 172.1 ms 空泡直接套到 24 并发。

## 13. 训练侧的算子级时间线

来源：run `acc122b-prof-torch-v5-pool8x16-20261220-082225`，node1 上 rank 0 的训练进程，覆盖对数概率重算（25.2 秒）与参数更新（22.3 秒），分析脚本 `diagnostics/trace_summary.py`，输出在 `diagnostics/traces/train_rank0_logprob_update_summary.txt`。

- 52.2 秒的时间窗内，显卡执行算子 30.2 秒（58%），空闲 22.0 秒（42%）。空闲时间几乎全部在几个大空档里（6.6 秒、3.3 秒、1.4 秒、1.3 秒等，1 毫秒以上的空档合计 21.0 秒）；1 毫秒以下的小空档合计 0.9 秒。
- 算子时长按类别：矩阵乘 38.0 秒，通信 12.9 秒（流水线收发），拷贝与填充 1.2 秒，线性注意力 0.8 秒，逐元素 0.8 秒，归一化 0.3 秒。矩阵乘与通信有重叠，合计大于忙碌时间。
- 解读：训练侧的损耗是阶段之间的等待（流水线、主机侧准备），不是算子太碎或启动太慢。训练侧只占每步 10%，即使完全消除等待，每步总时间也只减少约 4%。

## 14. 对硬件与部署方式的含义（按第 12.2 节更正）

- 单条序列时一步约 107 毫秒，读权重下限约 91 毫秒（估算），基本是带宽限制；该历史数字不能当作并发 8 的实测。
- 8 并发 v12 trace 对齐后：周期约 306.5 毫秒，node1 忙碌约 133 毫秒（43%），空泡 172.1 毫秒（56%）；限制不是单节点带宽或计算量，而是三段流水之间的相位等待和广播等待。
- 分段等待的核心证据是 node1 主计算流 134.39→306.50 毫秒无 kernel；同期 node2/node3 的 6-token 前向约 83.1/87.9 毫秒串行执行，之外还有约 0.5–1 毫秒广播/交接。
- 权重从 BF16 换成 FP8 可以把读权重时间约减半；但按现有 trace，它的收益小于解决等待问题，且共享基座模式拒绝量化模型，需要先改设计。
- 启动开销和 CUDA Graph 没有可争取的空间（分段 graph 实测慢 11%）。
- 减少外部 3 波分批（`max_num_seqs` 提高到 24）实测有收益；1.5 GiB KV 只能容纳 23 条，第 24 条要等到尾部；把 KV 提到 1.75 GiB 后 24 条全部在线，原始相位 12/6/6 实测 rollout 163.44 s、单步 251.22 s、峰值 108.64 GiB；强制 8/8/8 实测更慢（rollout 179.70 s，+9.9%）；两相位 12/12/0 实测 rollout 129.34 s（比 12/6/6 快 20.9%）、单步 196.51 s（快 21.8%）、峰值 106.60 GiB；单相位 24/0/0 实测 rollout 138.63 s（比 12/12/0 慢 7.2%）、单步 204.90 s、峰值 108.29 GiB，不采用；偏斜两相位 16/8/0 实测 rollout 142.52 s（比 12/12/0 慢 10.2%）、单步 217.56 s、峰值 108.52 GiB，不采用；同为两次非空前向，均衡 12/12 优于偏斜 16/8。精度回归已完成：单组 24 请求固定响应下原始调度与 `12/12/0` 三 rank 梯度/adapter/optimizer hash 逐位一致，固定 greedy 输出波动未超出基线自身噪声；完整答案正确率评测当时尚未做（已由第16.5节完成）。下一步在受控时间窗内补 24 并发 trace，之后再评估 `PPHandler` 整步广播等待修复。

## 15. 分批实验总结与可复用相位配额工具（2026-12-21）

**已确认的规律（实测优先）：**

- `AsyncScheduler` 的 `decode_stagger = pp_size = 3`：每条请求每 3 个 engine step 才能再次 decode；最多 3 个相位档。非空相位个数就是每轮 token 的非空前向次数。
- 8 请求实验：2+6 基线 rollout 231.36 s；3+3+2 拆成 3 次前向反而 267.45 s（+15.6%）；4+4/0 保持 2 次前向但均衡分档，215.31 s（-6.9%）。结论：**不要盲目增加相位档数**；在非空相位数不变时，均衡分档才可能有益。
- 24 请求实验：KV 1.5 GiB 实际只能容纳 23 条，第 24 条尾部单独跑约 27 s；KV 1.75 GiB 后 24 条全部在线，rollout 163.44 s、峰值 108.64 GiB。原版相位 12/6/6（3 次非空前向）比强制 8/8/8（仍是 3 次非空前向）快：8/8/8 rollout 179.70 s（+9.9%），周期约 580 → 637 ms；按均匀路由估算每轮专家读取约 170 → 172（+1.3%，估算不是实测），不能单独解释 10% 差距，具体原因待 trace。
- 两相位 12/12/0（每轮 2 次非空前向，12 → 12 → 空）实测 rollout 129.34 s（比 12/6/6 快 20.9%，比 8/8/8 快 28.0%），单步 196.51 s，周期约 580 → 441 ms，峰值 106.60 GiB（比 12/6/6 低 2.04 GiB）。实测收益明显大于单靠专家读取估算的 -4.5%，说明减少一次前向带来的固定开销/相位与广播等待收益更大；具体仍需 trace 分解。
- 单相位 24/0/0（每轮 1 次非空前向，24 → 空 → 空）实测 rollout 138.63 s（比 12/12/0 慢 7.2%，但比 12/6/6 快 15.2%），单步 204.90 s，周期约 480.8 ms，峰值 108.29 GiB。调度日志中单次 batch=24 前向约 477 ms，而 12/12/0 两次 batch=12 前向合计约 439 ms；减少前向次数并非单调越快，batch 12→24 后激活/专家并集/访存或 PP 重叠损失抵消了少一次前向的收益。结论：在 24 请求、KV 1.75 GiB 下，**2 次非空相位（12/12/0）优于 1 次（24/0/0）和 3 次（12/6/6、8/8/8）**。
- 偏斜两相位 16/8/0（每轮仍是 2 次非空前向，16 → 8 → 空）实测 rollout 142.52 s（比 12/12/0 慢 10.2%），单步 217.56 s，3 步周期约 498 ms，峰值 108.52 GiB；batch=16 相位步间隔约 382.5 ms，batch=8 相位约 114.5 ms。说明同为 2 次前向时偏向大 batch 也不优，当前 12/12 均衡分档仍是最佳实测。
- 下一步不再继续极端的相位配额组合；转向受控时间窗的 24 并发 trace 与 `PPHandler`/广播等待分析。
- 精度回归（2026-12-21，`temperature=1.0`、`fixed_responses=` 的性能实验本身未做精度评测）：已完成受控固定响应与固定 greedy 对照。**决定性单组 24 请求对照**：1 prompt × `rollout.n=24`、固定 64-token 响应、scores `[1,0,0]×8`、同一 GRPO 组、KV 1.75 GiB，原始调度 `acc122b-kv175-prec-1g24-orig-pool8x1-20261221-063809` 与 `12/12/0` `acc122b-kv175-prec-1g24-pp1212-pool8x1-20261221-064741` 的输入 hash、3 个 rank 的 grad / adapter_before / adapter_after / adapter_delta / optimizer_state / optimizer_state_delta sha256 全部一致，`grad_norm=4.672774314880371`、`actor/pg_loss=5.960464477539063e-08`、`old_logprobs_mismatch_count=0`、advantage max/min `1.384434/-0.692217` 均逐位相同，rc=0、严格错误计数 0，峰值 108.90/108.62 GiB。**固定 greedy 24 请求对照**：`acc122b-kv175-prec-greedy-orig-pool8x1-20261221-051957` 与 `...-pp1212-...053152` 都存在同一 prompt 3 次 greedy 输出不完全一致（基线 15/24 唯一输出、候选 17/24；重复样本平均字符相似度 0.930/0.962），候选差异未超出基线自身噪声；两边 `old_logprobs_mismatch_count=1`、`rollout_probs_diff_mean` 0.0301/0.0331，score 因 256 token 截断全为 0。**局限**：早期 fixed24/same8 固定响应对照因 `SHUFFLE=false` 仍出现 prompt 顺序变化或固定响应按 batch key 顺序分配导致 GRPO 组配对随机，梯度差（如 same8 基线 3.53/3.41 vs 候选 2.77）是测试设计污染，已作废不作依据；完整答案正确率/外部基准精度评测当时尚未做（已由第16.5节补完24题门禁），当前结论只能表述为“未发现相位配额导致推理/训练数值退化，受控训练一致性逐位通过”。

**为什么不再手改补丁：**

- 以前每次分组都要改一次 `AsyncScheduler` 代码；现已改为统一的相位配额补丁：容器内 `/tmp/pp_phase_quota` 存放 3 个非负整数（对应相位 0/1/2 配额），补丁在请求首次进入 decode 时按配额把它固定到目标绝对相位，后续保持每 3 步 cadence；未提供配额文件时行为与原始调度一致。
- 复用入口在 `patches/06-pp-phase-quota/`：`async_scheduler.phase_quota.py`、`phase_quota_run.sh`、`README.txt`。例：`bash phase_quota_run.sh "12,12,0" pp1212`。脚本负责三节点定时应用、写配额、跑原验收包装、采集调度日志/峰值/退出码，并在退出时恢复原 `async_scheduler.py` 和清理 `/tmp/pp_phase_quota`，不修改原验收 runner/launcher。
- 后续只改参数即可比较 `12/12/0`、`24/0/0` 等；每次仍必须保留 command、seed、log、exit-code、峰值和调度日志，且临时补丁必须恢复原 sha256。脚本现已支持 `orig` 原始调度基线、precision/parity 环境变量覆写与自动收集 rollout/parity dump，默认行为仍是 24 请求性能配置。

## 16. 2026-12-21 收尾轮：训练侧 A/B、24 并发受控 trace、PP 广播优化与完整答案精度

本节所有数字按来源区分：**直接实测**指 run.log/调度日志/NVML/netdev/trace 中直接读出的值；**推算/换算**单独注明；**代码推断**单独注明。

### 16.1 训练侧单变量与三节点 trace（阶段 1/2）

- **阶段 1 训练 trace**（`acc122b-kv175-trainprof-pp1212-pool8x1-20261221-153902`，rc=0，峰值 110.56/103.61/105.94 GiB；profiling run 峰值高于正式 run 属预期）。
  - 对齐方法（直接实测 + 换算）：以三节点 `gloo:all_gather` 序列配对，相对 node1 原始时间戳 node2 约 +30 ms、node3 约 +4 ms；对齐后 `actor_update` 起止时间差约 10–20 ms。
  - 区间（直接实测）：`old_log_prob` marker 区间 25.545 s，`update_actor` marker 区间 41.814 s；node1 `actor_compute_log_prob` 22.404 s、`actor_update` 41.753 s。
  - 启动/编译等待（直接实测 + 换算）：oldlog 前段 node1 torch.compile/dynamo CPU 约 4.65 s、compile_fx/AOT 约 4.6 s（CPU 段与 GPU 段有重叠）；node2/node3 首次 P2P/编译等待约 4.60/8.91 s。update 启动阶段 node1 `batch_op_issue` 阻塞约 5.96 s（在 marker 后 1.79 s 处），node2 约 3.22 s（在 1.36 s 处）；尾部 node3 最大空档 1.73 s（39.97 s 处），node2 尾段 0.96 s（40.76 s 处）。

- **阶段 2 单变量优化**（`EMPTY_CACHE_PER_MICRO_BATCH=0`，`MICRO_BATCH=1`，其他配置不变；run `...emptycache0...161310` 与固定响应精度 `...prec-emptycache0...162417`，均 rc=0）。
  - 直接实测性能对比（基线 `acc122b-kv175-pp1212-pool8x1-20261221-034438` → 候选 `...161310`）：`timing_s/gen` 129.3447 → 129.0833 s（-0.20%）；`old_log_prob` 24.8166 → 24.2246 s（-2.39%）；`update_actor` 40.9662 → 40.5010 s（-1.14%）；`perf/time_per_step` 196.5141 → 195.2273 s（-0.65%）；`perf/throughput` 13.8514 → 13.9427（+0.66%）；`global_seqlen/mean=8166`、`response_length/mean=256` 不变。
  - 内存（直接实测）：候选性能 run 峰值 **111.40 / 101.64 / 101.37 GiB**，最大 111.40 GiB ≤112 GiB，但余量仅 0.60 GiB；固定响应精度 run 峰值 111.01 GiB。
  - 精度（直接实测）：`compare_parity.py` 对基线精度 run `...064741` 返回 rc=0，固定 24 响应逐位一致。结论：该单变量可采纳，但接近内存红线。

### 16.2 训练侧算力/内存带宽/网络带宽利用率与对齐流水线图（阶段 1 trace + 遥测）

- **算力利用率（直接实测 + 换算）**：
  - 按 NVML `gpu_util` 的相位时间加权平均（阶段 1 训练 trace run）：oldlog node1/node2/node3 = 60.8% / 45.2% / 27.8%；update = 72.2% / 76.9% / 79.1%；rollout = 85.9% / 81.5% / 56.3%。注意 NVML“GPU active”包含 NCCL 等待 kernel 空转占卡的时间，不等于有用浮点计算。
  - 按 GPU trace 非通信计算 kernel 区间并集（直接实测 + 换算）：oldlog node1/node2/node3 = **37.3% / 32.3% / 31.0%**；update = **71.8% / 61.9% / 58.4%**。通信 kernel 并集占空比 oldlog = 25.2% / 15.4% / 0.1%，update = 1.5% / 16.6% / 22.2%。计算与通信有重叠，故各项之和可大于 busy 并集。
- **内存带宽利用率（直接实测限制）**：遥测采样的 NVML `mem_util` 在阶段 1/2/4 所有样本均为 **0.00%**（该字段/驱动路径未给出有效数值），且无 ncu/nsys 硬件计数器；因此**不能给出可信的内存带宽利用率百分比，也不能把 0.00% 解读为空闲**。从 trace 看计算 kernel 以 GEMM 等大算子为主，update 属算力主导；但内存带宽侧无法定量，保留为限制。
- **网络带宽利用率（直接实测 + 换算）**：
  - netdev counters（阶段 1 遥测；4 个 200G 接口，聚合容量 100 GB/s/方向；单口 25 GB/s）：rollout rx/tx 约 0.001 GB/s；oldlog 约 0.002 GB/s；update 约 0.002–0.003 GB/s。折算聚合带宽利用率 ≤0.003%，按单 200G 口折算 ≤0.012%。阶段 2 遥测更新相位约 0.003 GB/s，量级一致。
  - IB RDMA `/sys/class/infiniband/*/ports/1/counters/port_xmit_data|port_rcv_data` 在整轮及后续复采中始终不变（delta=0）；`analyze_telemetry.py` 的 `ports=0` 表示计数静态/无可见增量，**不能据此虚构 IB 利用率**。真实节点间流量主要被 netdev 计数捕获且远低于链路容量。
- **瓶颈区分（直接实测 + 推断）**：
  - oldlog：通信等待 + 启动串行化/编译为主（node1 通信并集 6.43 s、node2/node3 首次等待 4.60/8.91 s，node2/3 空转占比 52%/69%），不是链路带宽饱和。
  - update：算力主导（node1 计算并集 71.8%，稳态几乎连续 GEMM），空泡主要是启动一次性 `batch_op_issue`（5.96/3.22 s）与尾部收尾（node3 1.73 s、node2 0.96 s）；网络带宽利用率极低；内存带宽无有效硬件读数，不能定量归为带宽瓶颈。
- **对齐后的阶段占空比流水线图（ASCII，直接实测的累计并集，非逐事件先后顺序；对齐后 update 起止差约 10–20 ms）**：

```text
时间轴（对齐后）  0 ------------------------------------------------ wall(s)
oldlog 25.545s
node1  [ 计算 9.533s(37.3%) | 通信 6.432s(25.2%) | 空闲 9.550s(37.4%) ]
node2  [ 计算 8.258s(32.3%) | 通信 3.926s(15.4%) | 空闲 13.331s(52.2%) ]  首次等待4.599s
node3  [ 计算 7.924s(31.0%) | 通信0.025s(0.1%) | 空闲 17.565s(68.8%) ]  首次等待8.912s

update 41.814s
node1  [ 计算 30.020s(71.8%) | 通0.616s(1.5%) | 空闲 11.103s(26.6%) ]  启动阻塞5.961s@1.79s
node2  [ 计算 25.901s(61.9%) | 通6.924s(16.6%)| 空闲 8.915s(21.3%) ]  启动3.219s@1.36s;尾0.955s@40.76s
node3  [ 计算 24.423s(58.4%) | 通9.271s(22.2%)| 空闲 8.045s(19.2%) ]  尾1.729s@39.97s
```
注：上图各段为 trace 区间并集累计占空比，计算与通信可重叠；节点已按 gloo all_gather 配对偏移对齐，非 raw timestamp 直接拼接。

### 16.3 24 并发受控 rollout trace 与空泡来源（阶段 3）

- run `acc122b-kv175-rollprof24w-pp1212-pool8x1-20261221-163322`，rc=0，峰值 108.83/101.09/102.97 GiB；三节点 trace 有效窗口约 3.9–4.2 s，可重叠对齐。
- **时钟对齐（直接实测 + 换算）**：用 Broadcast GPU kernel 配对得到对齐量（加在原始 ts）：node2 **+6.515 ms**、node3 **−200.34 ms**，Broadcast kernel 时间中位偏差 stdev 约 0.27 ms；这是本轮 v24 trace 的专属偏移，不能沿用旧 v12 trace 的 node2 −17.1 ms/node3 +67.9 ms。node2 约 14.1 s、node3 约 23.3 s 的极晚 SendRecv kernel 属停采/导出残留，已剔除，不参与稳态统计。
- **调度形态（直接实测）**：窗口覆盖 36 个 worker step = 24 个 `generation_12(12)` active + 12 个 `generation_0(0)` empty，呈 A/B/E 重复；每节点每边界 24 组 SendRecv、每组 2 kernel；每节点 48 个 Broadcast kernel（24 active ×2 次）。稳态取 10 个完整对齐周期 342.93–3730.10 ms，平均周期 **338.7 ms**（这是受控 trace 窗口值，不等于整个 rollout 平均周期）。
- **各流水线实际计算与空转（直接实测 + 换算，稳态 10 周期）**：
  - node1：计算 busy **1785.4 ms / 10 周期 = 178.5 ms/周期（52.7%）**，空闲 **160.2 ms/周期（47.3%）**；逐周期计算 156.7–204.5 ms。
  - node2：计算 busy **151.3 ms/周期（44.7%）**，空闲 **187.5 ms/周期（55.3%）**；逐周期 133.2–172.6 ms。
  - node3：计算 busy **161.1 ms/周期（47.6%）**，空闲 **177.6 ms/周期（52.4%）**；逐周期 151.4–170.3 ms。
  - 隐藏状态 SendRecv 接收 kernel 长等待（直接实测）：node2 20 个长 kernel 共 816.1 ms = **81.6 ms/周期**（max 81.6 ms）；node3 16 个长 kernel 共 636.3 ms = **63.6 ms/周期**（max 67.1 ms）；node1 发送 kernel 仅 0.03–0.05 ms。
  - Broadcast 接收 kernel（直接实测）：node1 20 个长 kernel 共 2469.8 ms = **247.0 ms/周期**（max 174.1 ms）；node2 20 个长 kernel 共 1640.5 ms = **164.1 ms/周期**（max 88.1 ms）；node3 sender kernel 约 0.01 ms；接收端第二个广播 kernel 仅 0.02–0.04 ms。
- **代表稳态周期 [986.50, 1325.35] ms 对齐时间线（直接实测，相对窗口起点）**：

```text
相对ms   0         91        178  249 262        339
node1   |--A 90.9--|--B 87.2--|---- idle 160.7 ----|   sendA@91 sendB@178
        bcast recv: [----- A wait 170.5 -----][-- B 77.3 --]  (主计算流等B广播返回才开下一周期)
node2    [recvA wait 70.5]|--A 85.1--|recvB1.9|--B 71.1--| idle...
         recvA kernel 20.3->90.8; 计算A 90.9->176.0; 计算B 178.0->249.1
         bcast recv A 176.0->261.6, B 261.7->338.7 (与主计算流并行等待)
node3              [recvA 64.0]|----A 84.5----|----B 77.1----|
          hidden recvA kernel 112.9->177.0; 计算burst 177.2->338.8(161.6ms)
          broadcastA@261.6; broadcastB@339.1
```
注：上图为相对周期起点 986.5 ms 的对齐时间；node2 的 `recvA` kernel 在 20.3→90.8 ms 期间等待，node3 的 `recvA` kernel 在 112.9→177.0 ms 期间等待；广播接收长 kernel 与主计算流并行，主计算流的空转在等待广播事件。
- **空泡来源（直接实测 + 推断）**：
  - node1 每周期约 160 ms 主计算流空转，等于等待下游 stage1/stage2 两段前向与采样广播返回的链路依赖；A 广播在约 261.5 ms 已完成，但下一周期要等到 B 广播约 338.8 ms 才启动（B 比 A 晚约 77 ms），并非链路带宽不足。
  - node2/node3 的明显空转来自上游节拍等待与隐藏状态 P2P 接收等待（81.6/63.6 ms/周期）叠加；Broadcast 接收 kernel 自身长时间等待是等待下游计算/广播事件，不是 NCCL 传输耗时。
  - **代码与 trace 的差异保留（代码推断）**：当前 `PPHandler` 源码 `ring_depth = get_pp_group().world_size = 3`，初始化预置 3 个 `None`，按代码应等 3 步前的 slot；但 trace 中下一周期明显在 B 广播完成后才启动，A 广播提前约 77 ms 未利用，表观上像“2 步等待”。该矛盾未查明前不修改 `ring_depth`，也不直接移除 `wait_stream`。

### 16.4 PPHandler 单次打包广播补丁与阶段 4 A/B（直接实测 + 代码说明）

- **补丁内容**：`PPHandler.broadcast()`/`receive()` 在每次 active step 原来顺序执行两次集体通信：int64 `sampled_tokens` 与 int32 `(num_sampled,num_rejected)`。补丁将两者按原有字节布局打包进单个 int64 buffer（`sampled_tokens.reshape(-1)` 后接 `combined.reshape(-1).view(torch.int64)`），sender/receiver 各仅调用一次 `torch.distributed.broadcast`；receiver 按 `num_reqs * max_sample_len` 切回 `sampled_tokens` 与 `combined.view(torch.int32).view(2,num_reqs)`，保留 `record_stream(main_stream)` 语义。未改动 draft_tokens 广播、`ring_depth` 或 `wait_stream`。
- **阶段 4 性能 A/B（直接实测，单次运行）**：`EMPTY_CACHE_PER_MICRO_BATCH=0` 下，原 PP `...161310` → 打包广播 `acc122b-kv175-ppopt-pp1212-pool8x1-20261221-165809`：`gen` 129.0833 → **98.7545 s（-30.33 s，-23.5%）**；`old_log_prob` 24.2246 → 23.8333 s（-1.6%）；`update_actor` 40.5010 → 40.7019 s（+0.5%）；`perf/time_per_step` 195.2273 → **164.7004 s（-15.6%）**；`perf/throughput` 13.9427 → **16.5270（+18.5%）**；`global_seqlen/mean=8166`、`response_length/mean=256` 不变。调度日志周期中位数从原 PP 的约 456 ms 降至约 **333 ms** 且全程较平稳（原 PP 有从早期约310 ms 漂移到后期约456 ms 的现象）。峰值 **108.99/99.69/102.34 GiB**，≤112 GiB。
- **阶段 4 精度 parity（直接实测）**：`acc122b-kv175-prec-ppopt-pp1212-1g24-pool8x1-20261221-170831` 对比阶段 2 固定响应 run `...162417`，`compare_parity.py` rc=0：3 个 rank `all_hash_equal=True`、`grad_norm=4.672774314880371`、`pg_loss` 一致，固定 24 响应逐位一致；峰值 107.42 GiB。
- **收尾恢复（直接实测）**：stage4 及 stage5 final/ext 退出后三节点 `/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/pp_utils.py` sha256 均为原值 `c3e1054575c3427e232c9d3253763fb1d0a28edef88f8b32d2f168a83d4b5705`；`async_scheduler.py` 三节点均为原值 `b342ef3ea839b56557127e5b89ad245a1018f57eb813cd5f64ed066db2c0da7e`，无残留 `/tmp/pp_phase_quota`。
- **机制说明与谨慎性（直接实测 + 推断）**：trace 中第二次广播 GPU kernel 仅 0.02–0.04 ms，单 kernel 时间不足以解释 30 s 收益；推测收益主要来自去掉每次 active step 的第二次阻塞式 c10d broadcast 带来的 CPU/GPU 同步与发射耦合（未做 CPU 级独立 trace），属单次 A/B 实测，长期采用前建议复测；正确性已由固定响应逐位 parity 与完整答案 greedy 24/24 交叉验证。

### 16.5 完整答案正确率门禁（阶段 5，直接实测）

- 配置：`train-pool-v2.parquet` 前 24 个固定 prompt（`SHUFFLE=false`、`rollout.n=1`、`TEMPERATURE=0.0`、`IGNORE_EOS=false`、`MAX_PROMPT_LENGTH=256`、`MAX_NUM_BATCHED_TOKENS=512`、`MAX_NUM_SEQS=12`、`MAX_RESPONSE_LENGTH=960`、`MAX_MODEL_LEN=1024`、KV 1.75 GiB、相位 12/12/0；reward `q38_reward.py` → `rsi.grade.grade_one`）。
- **基线**（原 PP + `EMPTY_CACHE_PER_MICRO_BATCH=1`，`acc122b-accfull-base-greedy-1g24-20261221`，rc=0，峰值 108.60/100.64/102.62 GiB）：rollout 455.15 s、old_log_prob 37.12 s、update_actor 51.43 s、单步 545.16 s；24 条输出，**21/24=87.5% 正确**，`by_score={1.0:21, 0.0:3}`，22 条含 `\boxed{}`，字符数 392–1512（均值 875.9）。3 条错题 `gts=2`（1368 字符）、`gts=67760`（1512 字符，尾部停在 `\boxed{6`）、`gts=110055`（1463 字符，尾部停在乘法表）均达到 960 token 上限被截断，不是完整作答。
- **最终候选 960 上限**（`EMPTY_CACHE_PER_MICRO_BATCH=0` + 打包广播补丁，`acc122b-accfull-final-greedy-1g24-20261221`，rc=0，峰值 109.21/100.76/108.40 GiB）：rollout 422.56 s、old_log_prob 35.76 s、update_actor 49.25 s、单步 509.00 s；**22/24=91.67% 正确**，`by_score={1.0:22, 0.0:2}`，22 条含 `\boxed{}`，字符数 379–1483（均值 843.5）；剩余两条错题 `gts=2`（1369 字符）、`gts=110055`（1483 字符）仍是 960 token 截断；阶段 4 中被截断的 `gts=67760` 本轮在 960 内完成并答对。
- **按输入文本 sha256 匹配的对照（换算）**：不同 run 的 uid 前缀/顺序会变，不能按 uid 配对；24 个输入 hash 全部相同。基线 vs 最终 960：同分 23/24，变化为 `gts=67760` 0→1（改善），无回退；注意 greedy 也有运行间数值非确定性（精确字符全同仅 5/24，且此前 fixed greedy 已见同 prompt 多输出），但本题集分数只升不降。
- **最终候选放宽到 1536 token（完整答案门禁）**（`acc122b-accfull-final-greedy-1g24-ext1536-20261221`，`MAX_RESPONSE_LENGTH=1536`、`MAX_MODEL_LEN=1792`、`MAX_NUM_SEQS=6`、KV 1.75 GiB、打包广播 + `EMPTY_CACHE_PER_MICRO_BATCH=0`；vLLM 日志直接实测 GPU KV cache **48,832 tokens**、1,792 tokens/请求最大并发 **27.25x**，6 并发可完全容纳；rc=0，峰值 **109.78/101.10/107.24 GiB** ≤112 GiB）：rollout 615.15 s、old_log_prob 26.57 s、update_actor 52.60 s、单步 695.70 s；24 条输出 **24/24=100% 正确**，`by_score={1.0:24}`，24 条全部含 `\boxed{}`，字符数 392–1858（均值 896.5），无截断；基线 3 条截断题全部答对，基线已对的 21 题全部保持正确（按输入 hash 对比同分 21/24，`gts=67760,2,110055` 由 0→1；相对最终 960 同分 22/24，`gts=2,110055` 由 0→1）。
- **结论**：完整答案门禁 24/24 通过，最终候选相对基线无正确率回退；基线未单独跑 1536 上限（960 已给出 21/24 的严格下界，理论上限 24/24），但最终候选已达到该 24 题上限并覆盖基线全部正确题，故可判定最终候选完整答案正确率不低于基线。未做更大规模/外部基准，不应外推为数据集总体精确率。

### 16.6 最终冻结配置与收尾状态

- 最终推荐推理/训练配置：**KV_CACHE_BYTES=1.75 GiB（1879048192）+ `max_num_seqs=24`（24 请求性能配置）+ 相位配额 12/12/0 + `EMPTY_CACHE_PER_MICRO_BATCH=0`（`MICRO_BATCH=1`）+ `PPHandler` 单次 int64 打包广播补丁**；固定响应逐位 parity rc=0；完整答案 1536 上限 24/24=100%，峰值 109.78 GiB（余量 2.22 GiB）。
- 归档：本轮 9 个 run 的 command/env/exit-code/peak/日志/调度日志/rollout/parity/accuracy 与 PPHandler 补丁、原文件 diff 已合并写入 `round4-metadata/round4-experiments.txt` 与 `round4-metadata/round4-logs.tar.xz`（不新建 per-run 目录）；保留历史 run，不复用输出目录。
- 临时 vLLM 文件已恢复（sha 见 16.4）；三节点服务未被重启；3B/27B 路径未修改/未运行。
- 遗留限制：无 ncu/nsys（内存带宽利用率无有效直接值）、IB RDMA 计数器静态（不能报 IB 利用率）、无剖析器 vs 带剖析器约 25% 差异与跨节点时钟偏移根因未解、PPHandler 收益为单次性能 A/B 建议复测。

## 17. 2026-12-22 多步稳态复核（训练侧启动 vs 稳态、step10 短窗口 trace）

本节数字区分来源：**直接实测**来自 run.log、调度日志、三节点 torch trace、NVML/netdev/IB 遥测；**换算**为对直接值求和/求比；**推断**单独注明。

### 17.1 无剖析器 20 步稳态（启动 vs 稳态）

- 配置（直接实测）：`acc122b-kv175-steady20cap384-pool8x1-20261222-023503`，`train-pool-v2.parquet`，6 prompts×n=3=18 请求，真实 EOS（`IGNORE_EOS=false`），`MAX_RESPONSE_LENGTH=384`、`MAX_MODEL_LEN=512`、`MAX_NUM_BATCHED_TOKENS=512`、`MAX_NUM_SEQS=18`，KV 1.75 GiB，相位配额 9/9/0，`MICRO_BATCH=1`、`EMPTY_CACHE_PER_MICRO_BATCH=0`，`TEMPERATURE=1.0`，`SEED=42`，`TOTAL_STEPS=20`；rc=0、watchdog=0，峰值 **110.18 / 100.48 / 105.46 GiB** ≤112 GiB。使用 18 请求而非 24 请求是因为真实 EOS 下 24 请求×长输出主机内存超出 112 GiB 红线；此前 256 上限试跑 `acc122b-kv175-steady20-pool8x1-20261222-022020` 第 1 步 18/18 全部截断、`score=0`、`grad_norm=0`，已主动停止且不计入结果（原始 run 保留）。
- 学习信号（直接实测）：step1–20 的 reward 在 0–1 间变化，20 步中 13 步 `grad_norm>0`；step6、7、9、11、16、17、18 因组内奖励全相同 `grad_norm=0`。奖励差异来自“真实完成且答对=1 / 达到 384 截断=0”，**不是自然难度混合下的正确/错误信号**，因此只解决“全步零梯度”，不能替代真正的困难题混合数据做收敛验证。
- 逐步关键值（直接实测，秒）：

```text
step  old_log_prob  update_actor  gen      step     grad_norm   reward_mean  tokens
1       31.173        33.587      162.801  228.970   0.133017    0.222222     8087
2        8.921        26.534      150.805  187.294   0.167583    0.166667     8119
5        8.729        26.211      144.764  180.679   0.092470    0.388889     7525
10       8.855        26.985      144.769  181.570   0.068844    0.277778     8186
20       8.769        26.617      144.782  181.226   0.086687    0.444444     7754
```

- 稳态统计（直接实测 + 换算，step6–20）：`old_log_prob` 均值 **8.799 s**（min 8.634 / max 8.903 / stdev 0.065）；`update_actor` 均值 **26.887 s**（26.481 / 27.243 / 0.231）；`gen` 均值 **145.099 s**（142.760 / 148.777 / 1.773）；单步均值 **181.791 s**（179.235 / 185.114 / 1.623）。相对 step1：`old_log_prob` -22.374 s（**-71.8%**）、`update_actor` -6.700 s（-19.9%）、`gen` -17.702 s（-10.9%）、单步 -47.179 s（-20.6%）。
- 稳态占比（换算）：单步时间中 `gen` **79.82%**、`update_actor` **14.79%**、`old_log_prob` **4.84%**（其余约 0.6%）；只看训练两阶段，`update_actor` 约 **75.3%**、`old_log_prob` 约 **24.7%**。此前 step1 trace 中 oldlog 37%/update 27% 的占比确为启动污染；稳态 oldlog 占比显著下降，但它在训练侧仍不是可忽略项。
- 内存稳定性（直接实测，按运行时间 5 等分桶的最大值 GiB）：node1 **110.18 / 103.48 / 106.45 / 105.89 / 106.57**；node2 **100.48 / 96.15 / 96.05 / 96.05 / 96.08**；node3 **105.46 / 104.97 / 104.81 / 104.02 / 105.10**。峰值出现在启动第一桶，后 4 桶 node1 稳定在 106.6 GiB 以下，没有随 20 步单调上涨；仍保留约 1.8 GiB 红线余量。
- 恢复状态（直接实测）：三节点 `async_scheduler.py` sha256 均为原值 `b342ef3ea839b56557127e5b89ad245a1018f57eb813cd5f64ed066db2c0da7e`，无 `/tmp/pp_phase_quota` 残留；本次未加载 PPHandler 打包补丁（只测训练稳态，rollout 走原 PP 路径）。

### 17.2 step10 短窗口 trace 与遥测（稳态瓶颈拆解）

- run `acc122b-kv175-steadytr10-pool8x1-20261222-034654`，与 17.1 同配置，`TOTAL_STEPS=10`、`global_profiler.steps=[10]`；rc=0、watchdog=0，峰值 **108.30 / 100.46 / 105.48 GiB**。三节点 trace 成功导出（约 87/103/95 MB `.json.gz`，不并入归档，只归档摘要）。日志出现 profiler/Kineto 的 `ERROR: External init callback must run in same thread as registerClient`（三个 worker pid 各一条），无 Traceback、无进程异常，属剖析器已知回调消息；因此严格 `ERROR` 扫描显示 strict=false，实际训练与导出 rc=0。
- profiler 开/关对照（直接实测）：同为 step10，开剖析器 `old_log_prob` 9.095 vs 8.855 s（+2.7%）、`update_actor` 27.761 vs 26.985 s（+2.9%）、`gen` 146.773 vs 144.769 s（+1.4%）；但 `step` wall 274.235 vs 181.570 s（+92.66 s，+51.0%），增量来自剖析器收尾/导出，不应解读为训练计算变慢。相位计时在开关间差异 <3%。
- step10 稳态拆解（直接实测的 GPU kernel 并集；wall 为 marker 区间 9.118 s / 27.761 s）：

```text
oldlog 9.118s       计算(非通信)      通信(含SendRecv等待)  空闲      wall
  node1/stage0      7.618 s (93.3%*)   0.008 s             1.460 s   9.118 s
  node2/stage1      6.822 s (79.4%*)   1.187 s             1.079 s   9.118 s
  node3/stage2      6.640 s (73.5%*)   1.525 s             0.921 s   9.118 s

update 27.761s      计算(非通信)      通信(含SendRecv等待)  空闲      wall
  node1/stage0     23.994 s (86.4%)    2.117 s (7.6%)      1.563 s  27.761 s
  node2/stage1     21.454 s (77.3%)    4.919 s (17.7%)     1.302 s  27.761 s
  node3/stage2     20.536 s (74.0%)    5.943 s (21.4%)     1.195 s  27.761 s
```
注：* oldlog 百分比以各 rank `actor_compute_log_prob` annotation wall（8.167/8.595/9.034 s）为分母；update 百分比以 marker wall 27.761 s 为分母。计算与通信并集在本 trace 中不重叠（overlap=0）；通信并集中的 SendRecv kernel 很长部分是等待上游依赖，不等于网络传输耗时（代码 + 前轮 trace 推断）。
- 阶段不均衡（换算）：update 非通信计算 node1/node2/node3 = **23.994 / 21.454 / 20.536 s**，node1 比 node3 高 **16.8%**、比 node2 高 **11.8%**；oldlog 计算 7.618/6.822/6.640 s，node1/node3=1.147；两阶段合计计算 31.612/28.276/27.176 s，node1/node3=1.163。node1 update 的 23.994 s 计算 + 2.117 s 通信 + 1.563 s 空闲 ≈27.674 s（加 memcpy/memset 约 0.088 s 即 27.762 s），与 wall 完全闭合；关键路径是 **stage0 的 update 计算**，不是 node2/node3 的通信等待。
- 流水线空泡（直接实测）：update 三 rank idle 仅 1.195–1.563 s（占 wall 4.3%–5.6%），最大单 gap ≤33 ms；busy 并集约 94.4%–95.8%。稳态不存在秒级 `batch_op_issue`、编译或长空泡；node2/node3 的 SendRecv 等待（4.919/5.943 s）是随 stage0 计算节拍产生的稳态等待，不是带宽饱和。
- 遥测（直接实测 + 换算）：step10 相位加权 NVML `gpu_util`（包含等待 kernel）：oldlog 82.83/88.72/89.75%，update 90.87/91.96/92.37%，rollout 95.85/90.74/62.08%。训练总窗口 netdev 聚合 rx/tx ≤0.004 GB/s（4×200G 聚合容量 100 GB/s/方向，利用率 ≤0.004%），网络不是瓶颈。IB 遥测 `ports=0`（RDMA counter 无可见增量，不能报 IB 利用率）；`mem_util` 仍恒 0，且无 ncu/nsys，内存带宽利用率仍无有效直接测量值，不能把计算主导写成“内存带宽已排除”。

### 17.3 本轮结论与仍开放项

- **启动 vs 稳态（直接实测）**：启动等待与编译阻塞只在 step1 出现；20 步稳态中 oldlog 8.8 s、update 26.9 s、单步 181.8 s，长时间训练不会反复支付 step1 的 oldlog 31.2 s/update 33.6 s。
- **稳态主瓶颈（直接实测 + 推断）**：在完整 RL 步里生成占 79.8%，训练两阶段合计约 20%；训练内部 `update_actor` 占约 75%，其关键路径是 node1/stage0 计算（node1 比 node3 高 16.8%），不是网络带宽、PP 打包广播或 node2/node3 的 SendRecv。下一步若优化训练稳态，优先拆解 stage0 的 GEMM/MoE/attention/recompute 计算量或评估三段层数重配；任何重配都必须重新过 ≤112 GiB 内存门禁与完整答案精度；当前稳态峰值余量约 1.8 GiB。
- **推理经验迁移边界不变**：PPHandler 打包广播只走 rollout 路径，不压缩训练 update 的 stage0 计算；`EMPTY_CACHE_PER_MICRO_BATCH=0` 已迁移且本轮保持；训练侧不能用 vLLM forward-only kernel/量化直接替代反向。
- **开放项**：① 20 步的奖励信号由截断产生，真正自然混合正确/错误数据仍未具备；② 未跑 ncu/nsys，内存带宽利用率无直接值；③ IB counter 不可用；④ step10 trace 未做 CPU 级 Kineto/CUPTI 细粒度 stage0 子算子归因，需后续短窗口分析而不是长期开 profiler。
