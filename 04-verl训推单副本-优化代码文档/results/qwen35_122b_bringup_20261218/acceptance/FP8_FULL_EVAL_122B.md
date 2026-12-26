# Qwen3.5-122B-A10B FP8 全量公开集评测结果（2026-12-26）

## 结论

- GSM8K-test（1319）：base native FP8 1266/1319 = 95.98%；step500 merged FP8 1268/1319 = 96.13%。step500 多对 2 条，+0.15 个百分点。
- MATH-500（500）：base native FP8 484/500 = 96.80%；step500 merged FP8 480/500 = 96.00%。step500 少对 4 条，-0.80 个百分点。
- step500 的 MATH-500 结果相对 base 小幅倒退，主要差异为 base 对、step500 错的 5 条（18、71、126、204、425）和 step500 对、base 错的 1 条（340）。
- step500 在 MATH-500 的 204、425、478 上出现严重重复输出：持续重复同一个 `\boxed{...}`，到 32768 上限仍未结束；其中 204、425 解析失败并判错，478 判对。继续提高长度上限不会解决该重复退化，只会增加 token 消耗。

## 模型与评测协议

- base：`/opt/models/Qwen3.5-122B-A10B-FP8`，native FP8。
- step500：`/opt/models/Qwen3.5-122B-A10B-FP8-STEP500`，LoRA 已合并并重新量化为 FP8，服务端不挂 runtime LoRA。
- 数据集：GSM8K-test 全量 1319 条；MATH-500 全量 500 条；reps=1。
- Prompt 与采样：H0 messages，zero-shot，format_retry=0，`enable_thinking=false`，temperature=0.7，top_p=0.9；逐题配对种子 `seed*1000003 + rep*1000003 + original_row_index`，seed=20261205；base 与 step500 相同。
- 生成长度上限：16384；长输出样本使用 32768。服务 `max_model_len=17408`（16384 阶段）或 `33792`（32768 阶段），`max_num_seqs=24`；3 节点 PP3，KV cache 固定 16 GiB，并发 24。
- Grader：GSM8K=numeric；MATH-500=math_verify。
- 原始输出与逐题结果：`/home/shanhaizhibian/yw/learning/pp3-single-opt/results/qwen35_122b_eval_public_fp8_full/{base,step500}/`。

## 结果明细

### GSM8K-test（n=1319）

- base：1266/1319 = 95.98%；完成计数 `stop=1319, length=0`。
- step500：1268/1319 = 96.13%；完成计数 `stop=1319, length=0`。
- 对比：step500 +2 条，+0.15 个百分点。

### MATH-500（n=500）

- base：484/500 = 96.80%；完成计数 `stop=500, length=0`。
- step500：480/500 = 96.00%；完成计数 `stop=497, length=3`（204、425、478 在 32768 上限仍未结束）。
- 对比：step500 -4 条，-0.80 个百分点。
- 配对结果：双方都对 479 条，双方都错 15 条；仅 base 对 5 条（18、71、126、204、425）；仅 step500 对 1 条（340）。

## 204、425、478 的具体输出表现（直接实测）

- 204：32768 completion tokens，墙钟 3962.9 s，输出 58,503 字符，重复 `\boxed{0}` 3863 次，`finish_reason=length`，解析失败。base 在 16384 阶段 7966 tokens 正常停止并答对。
- 425：32768 completion tokens，墙钟 3962.9 s，输出 53,784 字符，重复 `\boxed{3R^2}` 3110 次，`finish_reason=length`，解析失败。base 在 16384 阶段 5995 tokens 正常停止并答对。
- 478：32768 completion tokens，墙钟 3962.9 s，输出 50,689 字符，重复 `\boxed{2/1005}` 2665 次，`finish_reason=length`，答案判对。
- 结论：这 3 条不是长度不足，而是 step500 在给出答案后缺少 EOS、持续重复最终框选答案；将上限从 32768 提高到 65536 只会近似翻倍生成时间，因此已停止该方向的继续运行。

## 总体判断

- step500 merged FP8 相比 base native FP8：GSM8K 基本持平（+0.15 个百分点）；MATH-500 小幅倒退（-0.80 个百分点），且存在个别题重复循环退化。
- 两者在给足生成长度后都处于 96% 左右的高位，继续增大长度上限的收益有限；step500 的主要问题是个别长输出的重复退化与解析失败，而不是最大长度不足。
