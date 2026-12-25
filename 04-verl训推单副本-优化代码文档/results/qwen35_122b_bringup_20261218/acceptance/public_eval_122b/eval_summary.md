# Qwen3.5-122B 公开集评测结果（固定子集）

范围声明：仅完成固定配对子集评测（每个数据集 N=32，reps=1），不是全量 GSM8K-test（1319）或 MATH-500（500）结果，不能当作全量基准准确率引用。

## 结果（直接来自 summary.json）
- base / gsm8k: subset_accuracy=0.968750 (31/32), reps=1, full_dataset_n=1319, subset_mode=systematic_center
- base / math500: subset_accuracy=0.843750 (27/32), reps=1, full_dataset_n=500, subset_mode=systematic_center
- step500 / gsm8k: subset_accuracy=0.968750 (31/32), reps=1, full_dataset_n=1319, subset_mode=systematic_center
- step500 / math500: subset_accuracy=0.937500 (30/32), reps=1, full_dataset_n=500, subset_mode=systematic_center

## 冻结协议与实际参数
- H0 messages（输入 jsonl 的 system+user），shots=0，format_retry=0；enable_thinking=False；temperature=0.7，top_p=0.9；GSM8K max_new=768，MATH-500 max_new=1536；max_model_len=2560；reps=1。
- 每题配对种子：`base_seed*1000003 + rep*1000003 + original_row_index`，base_seed=20261205；base 与 step500 使用相同原始行索引和种子。
- 子集采样：`systematic_center`，索引 = floor((k+0.5)*N_full/N_sample)，k=0..31；各数据集原始索引见 `eval_summary.json` 与 `raw/*/*/sample_indices.json`。
- grader：GSM8K=numeric (rsi.grade.grade_one)；MATH-500=math_verify (rsi.public_math_grade.grade_one)。

## 模型与服务
- base：`/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT`。
- step500：同一基座 + runtime LoRA adapter `step500`，路径 `/workspace/learning/pp3-single-opt/output/acc122b-kv2625-3bstyle18-nofilter-mb6densefp8-pp900-save50-resume200-ep3-pool8x1-20261225-011814/global_step_500/actor/model/huggingface/adapter`；adapter_model.safetensors sha256=`18b46fc650f38e480a1cde30044ae083521f1f51abccde81295d88d8269484eb`。
- 独立 native vLLM PP3 服务（BF16，无量化改动），max_model_len=2560，max_num_seqs=48，KV memory=16GiB，`compilation_config={"cudagraph_mode":"FULL_AND_PIECEWISE"}`，moe-backend=triton，生成并发实际=16；server script sha256=`f19c23c52aa75fe8df5f73cf9cf30a1fa5f23e9cfe3560d8a68574c358d0c868`。
- 请求中 temperature/top_p 由请求覆盖 server 默认值；修复前 server 的 override-generation-config 中误带 max_new_tokens=768，导致 MATH-500 前一次运行被截断为 768（已判无效并重跑）。修复后该 override 字段已删除；GSM8K 的 max_new=768 不受影响。

## 限制与如实记录
- Full GSM8K-test (1319) and MATH-500 (500) were NOT evaluated to completion. An initial full GSM8K reps=1 attempt with 48-way client concurrency was aborted after 25/1319 completions because measured throughput was insufficient for full-set completion in available time; its partial output is preserved separately under results/qwen35_122b_eval_public/base/gsm8k_FULL_EAGER_ABORTED_PARTIAL_20261225 and is not used here.
- Reported accuracies are for fixed systematic_center subsets N=32 per dataset, reps=1, paired across base and step500 by identical original indices and per-problem seeds; they are not full-dataset accuracies and have small-sample uncertainty.
- An earlier MATH-500 run used a server override max_new_tokens=768 bug and is marked invalid; 15 naturally stopped rows (<768 tokens, finish_reason=stop) were reused for base MATH-500, and all other MATH-500 rows were generated with the fix honoring max_new_tokens=1536.
- Training was on 122B BF16-DEQUANT with LoRA; no SFT path exists for 122B, so this is not a full reproduction of the 3B C1 SFT->GRPO pipeline.

## 文件清单
- `eval_summary.json`：机器可读汇总（含各子集原始索引、harness、summary、adapter/server hash）。
- `raw/{base,step500}/{gsm8k,math500}/`：逐题 `raw-r0.jsonl`、`grades-r0.jsonl`、`per_problem.jsonl`、`summary.json`、`harness.json`、`sample_indices.json`、`input.jsonl`。
- `scripts/`：评测客户端、编排器与服务启动脚本副本。
- 训练事件 trace 交付位于 `../train_event_trace/`（硬检查结论：满足）。
