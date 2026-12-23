# 122B 算子瓶颈实测汇总（2026-12-23）

术语纠正：GB10 是 128 GB LPDDR5X 统一内存，没有 HBM；本文统一使用“统一内存/LPDDR5X”，不把 ncu `Memory Throughput` 当外部内存百分比。

- 采样阶段：Training 数据来自 `acc122b-kv175-steadytr10-pool8x1-20261222-034654`（`total_steps=10`、`global_profiler.steps=[10]`，稳定 step10，非首步）；Rollout 来自 `acc122b-rollprof18-pp900-pool8x1-20261223-133706`（`profile_token_start=12`、`profile_token_end=48`，第12 token 后稳定 decode 窗口，约2.6s/24次广播，非首步、非384全程平均）；ncu 为真实形状隔离微基准，非整模型同步 ncu。
测量隔离：所有硬件峰值/ncu 微基准/训练 trace 均在 GPU 0% 空闲时采集；测试前确认无 rollout/training/ncu 残留任务，未停止原有 q38-mg/q38-grpo/msswift/vllm 服务；watchdog pid=1931707 持续监督。

## A. GB10 实测硬件上限（直接实测）
- 统一内存只读（Triton vector read，4 GiB）：232.8 GB/s；copy（读+写，4 GiB）：223.1 GB/s；write：197.7 GB/s。
- BF16 GEMM 峰值（torch.matmul 8192^3）：97.37 TFLOPS；4096^3：92.78 TFLOPS；FP32 GEMM 4096^3：18.96 TFLOPS。
- roofline 拐点：97.37 TFLOPS / 232.8 GB/s = 418 FLOP/byte。
- ncu 直接 pipe：8192 GEMM tensor pipe 88.33%，M=768/384 TN 分别 68.29%/49.18%，M=9 TN 2.6%–3.2%。
- GB10 ncu DRAM 直接计数器 `mcc__dram_*` 全部 n/a；下文“带宽”均用 ncu 直接 `lts__t_bytes.sum / gpu__time_duration.sum` 或权重字节/时间换算，并对照同卡实测上限，不能冒充 DRAM 硬件利用率。

## B. Rollout 三节点算子占比与瓶颈（stage2 真实 18×384 9/9/0 trace 窗口 + 真实路由 ncu + 单算子微基准）
算子在 3 节点 trace kernel 时间总和的占比（直接统计；trace window 24 calls/层/节点，3 节点 kernel sum 11336.09 ms；含 NCCL 等待，不是墙钟占比）：
- PP 通信 `record_param_comms`：6205.86 ms = 54.74%（node1 broadcast 2655.97 ms/58.6%，平均 110.665 ms/次；node2 2719.48 ms，node3 828.21 ms SendRecv 17.247 ms/次）。
- MoE `vllm::moe_forward_shared`/`fused_moe_kernel`：3419.53 ms = 30.17%（node1 1364.51/30.1%，node2 1059.45/24.8%，node3 995.57/39.8%）。
- dense `aten::mm`（cutlass wmma TN）：1235.92 ms = 10.90%（node1 353.72/7.8%，node2 357.09/8.4%，node3 525.11/20.9%，node3 含 LM head）。
- GDN `qwen_gdn_attention_core`：268.96 ms = 2.37%（三节点 89.37/89.23/90.36 ms）。
- LoRA expand+shrink：76.91 ms = 0.68%（n=3672/节点窗口，avg 5–10 us）。
- 其余 MoE align/topk/sum/act、flash attention、elementwise/reduce、KV copy 等：约 1.13%（flash varlen_fwd 仅 1.49 ms/节点窗口，0.03%）。

各问题算子带宽/算力瓶颈：
- MoE `fused_moe_kernel`（真实 top-k 路由 ncu，M=9，3 条真实路由，route0 active=53）：
  - w1/w2 Tensor pipe 3.47%/3.43%，SM throughput 3.60%/4.09%，active warps 8.33%，L2 throughput 23.17%/22.95%，L2 hit 2.07%。
  - w1 duration 2.9136 ms，lts bytes 681.65 MB → 233.9 GB/s；仅权重字节 666.9 MB → 228.9 GB/s（98.3% 实测只读峰值）。
  - w2 duration 1.4708 ms，lts bytes 341.83 MB → 232.4 GB/s；权重 333.4 MB → 226.7 GB/s（97.4% 只读峰值）。
  - 另两条真实路由 lts bytes/时间 230.1–231.3 GB/s；结论：统一内存 读权重带宽瓶颈（97%–98% 实测峰值），不是 Tensor 算力瓶颈；padding factor 10.5–13.3x 造成大量无效执行，但墙钟由 active expert 权重字节决定。
  - 全长 18×384 路由换算：权重流量 node1 13.269 TB、node2 11.808 TB、node3 10.448 TB；按 gen 109.915 s 折算全程均值 120.7/107.4/95.1 GB/s（kernel 活跃时约 228 GB/s，其余为 PP 等待/不均衡）；有用算力仅 0.145 TFLOPS/节点。
- Rollout dense `aten::mm`（M=9 TN，ncu 冷缓存）：
  - qkv 8192×3072：tensor 2.79%，SM 8.57%，L2 18.68%，warps 9.81%，权重 50.33 MB/0.2732 ms=184.2 GB/s（79.1% 峰值）。
  - qkv gate 16384×3072：tensor 3.18%，SM 9.77%，L2 21.27%，warps 10.00%，权重 100.66 MB/0.4793 ms=210.0 GB/s（90.2%）。
  - shared/GDN 2048×3072：tensor 2.99%，L2 20.09%，warps 5.47%，197.2 GB/s；down 3072×1024：tensor 2.78%，L2 18.69%，warps 7.87%，183.4 GB/s；o_proj 3072×3072：tensor 2.97%，L2 19.96%，warps 8.03%，196.4 GB/s。
  - LM head（node3，M=9,N=248320,K=3072）：event 6.579 ms，权重 1.5257 GB→231.9 GB/s（99.6% 只读峰值）；ncu 6.713 ms/tensor 3.44%/SM 10.46%/L2 23.00%/warps 20.71%。
  - 结论：全部是统一内存权重带宽瓶颈（79%–99.6% 实测峰值），Tensor pipe 2.8%–3.4%；小矩阵同时受 warps 数量少/小 tile 限制。
- GDN `fused_recurrent_gated_delta_rule_packed_decode_kernel`（模型实际 FP32 状态由 mamba_ssm_dtype=float32 传入 cache_config）：
  - 直接 ncu：0.3287 ms，lts bytes 76.87 MB，lts 吞吐 13.50%，Compute Memory 13.50%，SM 5.81%，tensor pipe 0%，FMA 1.77%，warps active 21.98%。
  - 状态读写 75.50 MB / 0.3287 ms = 229.7 GB/s（lts 233.9 GB/s），约 98.7% 只读峰值/103% copy；结论：统一内存状态读写带宽瓶颈，算力可忽略；事件计时 FP32 0.3634 ms=207.7 GB/s，trace 实际均值 0.303 ms。
- PP 通信：NCCL kernel 累计时间占 54.74%，但不是墙钟占比，也不是纯通信瓶颈。直接 trace：纯传输（node1 SendRecv 48 次 2.2 ms、node3 root Broadcast 24 次 0.33 ms、node2/3 短 SendRecv 2.4/1.2 ms）每步 <0.1 ms；长耗时是等待。node1/node2 Broadcast 24 次分别 2656.0/1735.3 ms（avg 110.7/72.3 ms），node3 root 仅 0.014 ms/次，是 stage0/stage1 在侧 stream 等最后 stage root 完成同一步采样（2 hop/1 hop）；node1 1790.8 ms（67.4%）、node2 673.3 ms（37.4%）与计算重叠。主 stream 阻塞等待是 node2/node3 长 SendRecv 23 次 981.8/826.7 ms（avg 42.7/35.9 ms，几乎全不与计算重叠），分别等 stage0/stage1 activation。每步非通信计算 busy 约 77.7/65.2/70.0 ms（node1 最慢、node2 最快），计算占 68.3%/58.1%/67.0%，依赖等待占 31.7%/41.9%/33.0%。准确表述：PP 依赖等待/阶段不均衡气泡（stage 串行依赖 + 计算不均衡 + 3 级 decode 微批未隐藏），不是纯通信或统一内存带宽瓶颈；计算阶段内 MoE/dense/GDN 才是统一内存带宽瓶颈。
- LoRA expand/shrink：0.68%；既有 ncu（18.5）直接值 shrink grid 64/block128、13.856 us、Compute 3.01%/Mem 1.85%/occup 10.79%；expand grid24/block128、14.688 us、Compute 3.51%/Mem 4.24%/occup 12.84%；grid 不足 1 wave/SM，属 kernel launch/occupancy 瓶颈，不是带宽/算力瓶颈。
- flash attention：0.03%，非瓶颈。

## C. Training 训练侧算子占比与瓶颈（step10 完整训练 trace，3 节点）
3 节点 kernel 时间和 238720.30 ms（node1 86956.55，node2 79413.79，node3 72349.96；多 stream 重叠，故和大于墙钟）：
- BF16 GEMM 类：207757.38 ms = 87.03%（node1 92.0%，node2 86.6%，node3 81.5%）。
- 通信 NCCL：15904.51 ms = 6.66%（node1 2.5%，node2 7.8%，node3 10.4% SendRecv 等待）。
- 其他（KV cache convert、sort/permute、moe mapping 等）：9639.96 ms = 4.04%。
- elementwise/reduce：3914.82 ms = 1.64%；GDN chunk attn：1130.23 ms = 0.47%；norm：373.42 ms = 0.16%。
- node1 语义归因：grouped expert GEMM（前向/重算/反向，`_GroupedLinear`/`_GroupedLinearBackward`/CheckpointFunction/oldlog 未归因同组 kernel）78.90 s = 90.7% kernel 时间；非 grouped dense GEMM 约 1.1%；KV cache convert 1.75 s=2.0%；PP 通信 2.21 s=2.5%；GDN chunk fwd+bwd+causal conv 0.87 s=1.0%。
- 顶部 kernel 直接计数（node1）：cutlass wmma 4 个变体合计 54.77 s=63.0% 全 kernel 时间；nvjet 系列约 21 s=24%；gemvx 1.36 s=1.6%。

训练热点算子瓶颈：
- grouped expert GEMM（训练主瓶颈；单专家形状 `_GroupedLinear` 实际每次调用约 252 个独立小 kernel，平均 0.1–0.2 ms/个）：
  - ncu 对 trace 同款 kernel（M=12,N=2048,K=3072，cutlass 16x16_128x2_tn，grid 8×16）：0.0643 ms，SM 9.10%，tensor 2.96%，FMA 0.02%，L2 19.96%，warps active 5.41%，lts 17.81 MB，权重 12.58 MB→195.7 GB/s（84.1% 峰值）。
  - 同款 fc2（M=12,N=3072,K=1024，cutlass 16x16_128x1_tn，grid 8×24）：0.0363 ms，SM 8.20%，tensor 2.63%，FMA 0.04%，L2 17.69%，warps 8.03%，lts 7.74 MB，权重 6.29 MB→173.5 GB/s（74.5% 峰值）。
  - 真实 trace GEMM 类别时间加权 occupancy 仅 5.85%；结论：不是 Tensor 算力瓶颈；是大量低 occupancy（5%–8%）、小 grid、per-expert 串行小 kernel 的调度/延迟与访存并行度瓶颈；隔离冷缓存权重带宽 74%–84% 只读峰值但未打满。
- 训练 dense GEMM（非 grouped，占比约 1%）：ncu M=384,N=8192,K=3072，0.3684 ms，tensor 50.16%，SM 50.16%，L2 42.60%，warps 8.33%，lts 308.66 MB，权重 50.33 MB→136.6 GB/s；实现 52.5 TFLOPS（ncu；约 54% 实测峰值），中等 compute-bound/小 M 下 occupancy 受限；不是训练总时间主因。
- GDN chunk 训练（约 1%）：trace occupancy 14.15%（时间加权）；非训练主瓶颈；rollout GDN decode 已直接证明其内存带宽受限。
- KV cache convert（node1 约 2%）：thd<->bshd 转换是纯 copy/内存带宽算子，非主瓶颈。
- PP 通信（三节点 6.66% kernel 时间，node2/3 SendRecv 等待为主）：非带宽瓶颈；训练 step wall 38.2 s，各节点 GPU busy union 33.8/34.4/34.7 s，约 3.5–4.5 s 为 PP 不均衡/等待空泡。
- 结论：训练侧绝对主瓶颈是 grouped expert GEMM 小 kernel 的低 occupancy/调度延迟（90.7% kernel 时间，tensor 2.6%–3.0%，warps 5%–8%）；次要是 PP 等节点不均衡（node2/3 comm 6%–10%）与 KV cache 转换；Tensor 算力和 统一内存峰值均未在训练侧打满。

## D. 证据边界
- 直接实测：GB10 峰值微基准；ncu 的 tensor/SM/L2/warps 百分比、`lts__t_bytes.sum`、duration、occupancy；stage2/step10 trace kernel 时间/次数/occupancy；真实路由 dump。
- 换算：由 lts bytes/duration 或权重字节/duration 得到的 GB/s；ML 全程均值=权重总字节/109.915 s；padding factor/FLOPs；ncu DRAM 百分比 n/a，未使用 ncu `Memory Throughput` 当 统一内存利用率。
- 微基准代表性：dense/grouped 为实际 kernel 名称和真实形状的独立冷缓存 ncu，不是整模型同步 ncu；训练 trace 为真实 step10 多 stream trace（含 profiler 开销）。
