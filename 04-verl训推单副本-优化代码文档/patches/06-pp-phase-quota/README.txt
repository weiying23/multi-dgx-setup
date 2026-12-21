Qwen3.5-122B PP3 相位配额实验工具（2026-12-21）

用途
  不再为每种相位分组手改 AsyncScheduler：同一个临时补丁从容器内
  /tmp/pp_phase_quota 读取 3 个非负整数（对应 PP=3 的相位 0/1/2 配额），
  按顺序把新请求分配到目标绝对相位，例如：
    12,12,0  → 两个非空相位，每个相位 12 条，第三相位空
    8,8,8    → 三个相位各 8 条
    24,0,0   → 只有一个非空相位
    12,6,6   → 三个相位 12/6/6

使用方式（在 node1 的当前实验环境）
  bash phase_quota_run.sh "12,12,0" pp1212
  原始调度基线（不应用补丁）：bash phase_quota_run.sh orig mybaseline

精度/对照扩展（默认行为仍是上面的 24 请求性能配置）
  - 可用环境变量覆盖 TEMPERATURE、IGNORE_EOS、SHUFFLE、PROMPTS_PER_STEP、
    MAX_NUM_SEQS、DATA、MAX_RESPONSE_LENGTH、MAX_MODEL_LEN、
    MAX_NUM_BATCHED_TOKENS、MAX_PROMPT_LENGTH、EXTRA_TRAINER_ARGS、
    VERL_TRAIN_PARITY_FIXED_RESPONSES、VERL_TRAIN_PARITY_DUMP_DIR
    （设为 auto 时写到 output/<run>/parity_dump）、VERL_BASE_CONTENT_AUDIT。
  - 运行结束会从三节点收集 rollout/1.jsonl 和可选的 parity_dump/rank*.jsonl
    到本次 /tmp/opencode/pp-balance/<run>/ 产物目录。

脚本行为
  - 等集群空闲，并确认三个节点的 async_scheduler.py 都是原始 sha256。
  - 配额模式下把补丁和 /tmp/pp_phase_quota 写到三个节点的容器；orig 模式
    不应用补丁、不写配额文件。
  - 调用原有验收包装脚本跑默认配置：24 请求、max_num_seqs=24、
    KV_CACHE_BYTES=1879048192（1.75 GiB）、256 token、eager、无 profiler。
  - 保存调度日志、峰值内存、退出码；退出时无条件恢复原始
    async_scheduler.py，并删除 /tmp/pp_phase_quota，校验恢复后的 sha256。
  - 不修改原有验收 runner、launcher 或队列脚本。

约束
  - 这是诊断用临时补丁，运行结束必须恢复 vLLM 原文件。
  - 实验输出目录不复用，run 名按时间戳唯一。
  - 补丁中同时保留只追加 /tmp/pp_sched.log 的调度日志逻辑。
