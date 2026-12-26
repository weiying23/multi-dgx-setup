# Qwen3.5-122B-A10B step500 / init training curve

- `logging.jsonl`: 500 条逐步训练指标，step 1..500，来自 `run.log` 解析；每行包含 `step`、原始指标字段、`_source_run`、`_source_range`。
- `raw_run_logs/`: 最终 step500 训练链的 3 个原始 `run.log.gz` 分段（steps 1-100、101-200、201-500）。
- `probe_and_excluded/`: 未纳入最终曲线的原始日志：10-step probe、失败启动 run、被最终链取代的 201-235 分支。
- `metadata.json`: 源路径、SHA256、步数范围、排除原因。

说明：

- 122B 训练脚本 `trainer.logger=["console"]`，没有原始 `logging.jsonl`；训练曲线只存在于各 run 的 `run.log`。
- `init` 指训练起点 step 0（base/init 模型），没有独立训练 run 或训练曲线，因此不存在 `init` 的 `logging.jsonl` / `run.log`。
- 最终 step500 曲线按 checkpoint 续训链拼接：steps 1-100（首个 run）→ steps 101-200（resume100 run）→ steps 201-500（最终 resume200-ep3 run，产出 step500 checkpoint）。resume100 run 中 201-235 的旧分支不纳入。
