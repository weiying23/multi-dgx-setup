# 训练事件 trace 对齐报告（old_log_prob / update_actor）

结论：满足

## 数据与时钟
- run_id: `acc122b-kv175-eventtrace-trace-pool8x1-20261225-100624`；raw JSONL: 三节点 `timeline_node1.jsonl` / `timeline_node2.jsonl` / `timeline_node3.jsonl`，总记录 3096 条（old_log_prob 264 条，update_actor 2832 条）。
- 时钟源：`CLOCK_REALTIME(time.time_ns())` 作为 host anchor，GPU 事件用同设备 CUDA Event `elapsed_time` 推进；compute 锚点与 NCCL 通信 stream 锚点分开记录，没有把 compute stream 锚点直接套给 NCCL 事件。
- 偏移符号约定：`offset_ms[r] = clock_r - clock_node1`，`t_aligned = t_local - offset_ms[r]`；node1 为参考，offset=0。
- phase 入口只做逻辑起点 `dist.barrier()`；无 PTP，使用 rank0 hub 与各 peer 的 Gloo CPU 双向 RTT ping-pong（5 reps）估计偏移与 RTT。phase 内没有循环同步/读时钟；每 phase 结束只做一次 `torch.cuda.synchronize()` 后批量读 elapsed_time。
- 主机时钟记录（采集前后文件实测）：system_clock_synchronized=['yes']；ntp_service=['active']；chronyc_tracking_available=['False']；记录文件数=12。这些记录与 RTT 校准不可互相替代，跨节点 residual 以本报告下面数值为准。
### old_log_prob 时钟/锚点（直接实测）
- node1 pp_rank=0 hostname=aitopatom-bcc3 method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=0.000 rtt_ms=0.000 residual_ms=0.000 anchor_local_ns=1798193725812171282 aligned_anchor_ms=1798193725812.171143 calib_wall_ms=9.632
- node2 pp_rank=1 hostname=aitopatom-1bdd method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=-2.055 rtt_ms=0.297 residual_ms=1.176 anchor_local_ns=1798193725810336119 aligned_anchor_ms=1798193725812.391113 calib_wall_ms=8.000
- node3 pp_rank=2 hostname=aitopatom-1b58 method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=-137.369 rtt_ms=0.319 residual_ms=0.238 anchor_local_ns=1798193725674733901 aligned_anchor_ms=1798193725812.102539 calib_wall_ms=8.664
- old_log_prob 三节点共享 offset_ms_all=[0.0, -2.054969, -137.368875]；rtt_ms_all=[0.0, 0.297329, 0.318786]；residual_ms_all=[0.0, 1.175757, 0.23761500000000524]。
### update_actor 时钟/锚点（直接实测）
- node1 pp_rank=0 hostname=aitopatom-bcc3 method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=0.000 rtt_ms=0.000 residual_ms=0.000 anchor_local_ns=1798193750317527996 aligned_anchor_ms=1798193750317.528076 calib_wall_ms=8.264
- node2 pp_rank=1 hostname=aitopatom-1bdd method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=-3.051 rtt_ms=0.281 residual_ms=0.146 anchor_local_ns=1798193750314584380 aligned_anchor_ms=1798193750317.635498 calib_wall_ms=23.008
- node3 pp_rank=2 hostname=aitopatom-1b58 method=bidirectional_rtt_pingpong_gloo_cpu_rank0_hub offset_ms=-138.832 rtt_ms=0.569 residual_ms=0.285 anchor_local_ns=1798193750178739332 aligned_anchor_ms=1798193750317.571289 calib_wall_ms=10.976
- update_actor 三节点共享 offset_ms_all=[0.0, -3.051311, -138.832112]；rtt_ms_all=[0.0, 0.281024, 0.569392]；residual_ms_all=[0.0, 0.14566100000000004, 0.284696]。

## 阶段 wall 与插桩开销
- 基线要求对照（当前历史基线，旧 run 带 Kineto）：old_log_prob 25.545 s，update_actor 41.814 s。
- old_log_prob: baseline=25.545 s；uninstrumented control=25.035 s；instrumented trace=24.877 s；trace-control=-0.158 s（-0.63%）。
- old_log_prob phase_summary method_wall_s（含校准/barrier/all_gather/事件初始化/结束同步/写文件，直接实测）：三节点=[21.901, 22.259, 23.766] s。
- old_log_prob 三节点 phase 记录数/种类：
  - node1: total=72 by_kind={'forward': 24, 'sendrecv': 48} p2p={'send:send_forward': 48}
  - node2: total=120 by_kind={'sendrecv': 96, 'forward': 24} p2p={'recv:recv_forward': 48, 'send:send_forward': 48}
  - node3: total=72 by_kind={'sendrecv': 48, 'forward': 24} p2p={'recv:recv_forward': 48}
- update_actor: baseline=41.814 s；uninstrumented control=41.179 s；instrumented trace=41.187 s；trace-control=0.008 s（0.02%）。
- update_actor phase_summary method_wall_s（含校准/barrier/all_gather/事件初始化/结束同步/写文件，直接实测）：三节点=[41.126, 41.138, 41.113] s。
- update_actor 三节点 phase 记录数/种类：
  - node1: total=912 by_kind={'forward': 24, 'sendrecv': 96, 'backward': 24, 'recompute': 768} p2p={'recv:recv_backward': 48, 'send:send_forward': 48}
  - node2: total=1008 by_kind={'sendrecv': 192, 'forward': 24, 'backward': 24, 'recompute': 768} p2p={'recv:recv_backward': 48, 'recv:recv_forward': 48, 'send:send_backward': 48, 'send:send_forward': 48}
  - node3: total=912 by_kind={'sendrecv': 96, 'forward': 24, 'backward': 24, 'recompute': 768} p2p={'recv:recv_forward': 48, 'send:send_backward': 48}
- 直接实测 trace_run.log `timing_s/old_log_prob`=24.877 s；control_run.log `timing_s/old_log_prob`=25.035 s；perf/time_per_step trace=198.397 s control=198.207 s。
- 直接实测 trace_run.log `timing_s/update_actor`=41.187 s；control_run.log `timing_s/update_actor`=41.179 s；perf/time_per_step trace=198.397 s control=198.207 s。

## 实际微批数与 1F1B 阶梯
- old_log_prob:
  - node1: actual_num_microbatches=[24] schedules=[(0, 24, True)] total=24 hook_calls=48 overflow=0 nccl_anchor_recorded=True
  - node2: actual_num_microbatches=[24] schedules=[(0, 24, True)] total=24 hook_calls=96 overflow=0 nccl_anchor_recorded=True
  - node3: actual_num_microbatches=[24] schedules=[(0, 24, True)] total=24 hook_calls=48 overflow=0 nccl_anchor_recorded=True
- 实际 schedules 存在多微批（num_microbatches=[24]）；图中按 warmup/steady/cooldown 实际事件绘制，没有合成阶梯。
- update_actor:
  - node1: actual_num_microbatches=[24] schedules=[(0, 24, False)] total=24 hook_calls=96 overflow=0 nccl_anchor_recorded=True
  - node2: actual_num_microbatches=[24] schedules=[(0, 24, False)] total=24 hook_calls=192 overflow=0 nccl_anchor_recorded=True
  - node3: actual_num_microbatches=[24] schedules=[(0, 24, False)] total=24 hook_calls=96 overflow=0 nccl_anchor_recorded=True
- 实际 schedules 存在多微批（num_microbatches=[24]）；图中按 warmup/steady/cooldown 实际事件绘制，没有合成阶梯。

## 对齐与硬检查
- 三份原始 JSONL 存在：True；字段完整性：True；时钟元数据：True；实际 num_microbatches：True；无 overflow：True。
- 三阶段/三节点/全部微批覆盖：True；覆盖详情：
  - old_log_prob/node1: forward=24 missing=[] backward=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] recompute=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  - old_log_prob/node2: forward=24 missing=[] backward=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] recompute=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  - old_log_prob/node3: forward=24 missing=[] backward=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] recompute=0 missing=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  - update_actor/node1: forward=24 missing=[] backward=24 missing=[] recompute=24 missing=[]
  - update_actor/node2: forward=24 missing=[] backward=24 missing=[] recompute=24 missing=[]
  - update_actor/node3: forward=24 missing=[] backward=24 missing=[] recompute=24 missing=[]
- 每节点时间单调/端点检查：True；end<t_start 违规=0；同 stream host 顺序导致 GPU start 回退=0。单调统计：{"old_log_prob:node1": {"records": 72, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193725863.115, "max_end_ms": 1798193747456.4617}, "old_log_prob:node2": {"records": 120, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193725884.6814, "max_end_ms": 1798193747829.088}, "old_log_prob:node3": {"records": 72, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193725855.4268, "max_end_ms": 1798193749290.7686}, "update_actor:node1": {"records": 912, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193750360.3918, "max_end_ms": 1798193791315.7234}, "update_actor:node2": {"records": 1008, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193750356.7263, "max_end_ms": 1798193790419.3965}, "update_actor:node3": {"records": 912, "bad_end_lt_start": 0, "host_order_stream_start_regressions": 0, "min_start_ms": 1798193750357.9568, "max_end_ms": 1798193789668.053}}
- send/recv 因果配对：True；匹配明细：
  - old_log_prob: pairs=96 unmatched=0 min(recv_end-send_start)_ms=0.489502 median=807.585938 max=4102.262451；recv_end-send_end min/median/max=0.117188/802.450439/4066.520264
    - 残差边界内负边界数=0；超残差硬倒挂=0；按事件：{"forward": {"pairs": 96, "min_recv_end_minus_send_start_ms": 0.489501953125, "median_recv_end_minus_send_start_ms": 807.5859375, "max_residual_bound_ms": 1.4133720000000052, "boundary_within_residual_count": 0, "violations_beyond_residual_count": 0}}
  - update_actor: pairs=192 unmatched=0 min(recv_end-send_start)_ms=0.126953 median=1.284180 max=6055.169434；recv_end-send_end min/median/max=-0.646484/0.448730/3.327881
    - 残差边界内负边界数=0；超残差硬倒挂=0；按事件：{"backward": {"pairs": 96, "min_recv_end_minus_send_start_ms": 0.126953125, "median_recv_end_minus_send_start_ms": 3.502685546875, "max_residual_bound_ms": 0.43035700000000005, "boundary_within_residual_count": 0, "violations_beyond_residual_count": 0}, "forward": {"pairs": 96, "min_recv_end_minus_send_start_ms": 0.135009765625, "median_recv_end_minus_send_start_ms": 0.8321533203125, "max_residual_bound_ms": 0.43035700000000005, "boundary_within_residual_count": 0, "violations_beyond_residual_count": 0}}
- 对齐方式：marker `t_start_ms = aligned_anchor_ms + elapsed_time(compute_anchor, marker_event)`；NCCL send/recv `t_start_ms = aligned_anchor_ms + elapsed_time(compute_anchor, nccl_anchor) + elapsed_time(nccl_anchor, event)`。若 NCCL 记录存在 grouped send+recv，其事件区间会包含同组内核，按实际 CUDA Event 原样报告。

## 交付物
- 原始三节点 JSONL：`timeline_node1.jsonl`、`timeline_node2.jsonl`、`timeline_node3.jsonl`
- 元数据：`metadata.json`（含 run_id、config、clock_source、三节点 offsets/RTT/residual/anchors、actual_num_microbatches、插桩文件 SHA256、校验结果）
- 对齐报告：`alignment_report.md`
- 共同时钟 stage×时间图：`old_log_prob_stage_time.png`、`update_actor_stage_time.png`（每图 3 个 PP stage lane，含 forward/backward/recompute/sendrecv 与 microbatch 标注；无节点级汇总柱状图）

## 局限与诚实边界
- 跨节点时钟残差由 RTT 校准给出，非 PTP 硬同步；边界事件只在残差界内可解释，超界即判不满足。
- CUDA Event elapsed_time 受 GPU 时间戳粒度/异步发射影响；grouped p2p 持续时间为组内实际事件跨度；recompute 标记落在 active .venv MCore CheckpointFunction.backward 的 run_function 调用处，若未启用 recompute 则数量为 0 并列出。
- 本报告不将旧 run 的 Kineto trace 当作新 schema 原始数据；旧 trace 仅作为历史基线对照。
