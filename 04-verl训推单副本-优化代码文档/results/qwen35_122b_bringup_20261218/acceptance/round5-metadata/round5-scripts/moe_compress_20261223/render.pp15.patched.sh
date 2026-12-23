#!/usr/bin/env bash
# Qwen3.5-122B-A10B (MoE) single-base bringup: one Megatron BF16 base shared to
# same-node vLLM PP ranks via CUDA IPC. Isolated from the verified 3B/27B launchers.
# Model-specific settings below describe training/LoRA only; the IPC exporter and loader stay generic.
# PRINT_ONLY=1 renders Hydra without submitting a Ray job.
set -euo pipefail
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ROOT=/workspace/learning
EXPERIMENT_ROOT=$ROOT/pp3-single-opt
VENV=$EXPERIMENT_ROOT/.venv/bin
PYTHON=$VENV/python
RAY=$VENV/ray
MODEL=${MODEL:-/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT}
ADAPTER=${ADAPTER:-}
DATA=${DATA:-$ROOT/rsi-q38/verl/datasets/train-pool-v2.parquet}
TOTAL_STEPS=${TOTAL_STEPS:-1}
SEED=${SEED:-42}
SAVE_FREQ=${SAVE_FREQ:--1}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-128}
# Sequence-shape knobs. Defaults reproduce the verified short-sequence configuration.
# PROMPTS_PER_STEP is the number of prompts drawn per trainer step (each gets rollout.n samples);
# one optimizer update covers all prompts of a step.
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1024}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-1024}
PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-1}
# Sequences per forward pass on the training side (actor update and both log-prob passes).
MICRO_BATCH=${MICRO_BATCH:-1}
# true = compute log-probs with chunked fused kernels instead of materialising full-vocab FP32 logits.
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-false}
# ENTROPY_CHUNKING=true computes entropy in token chunks (fewer full-vocab copies live at once);
# EMPTY_CACHE_PER_MICRO_BATCH=1 releases cached GPU segments before each micro-batch.
ENTROPY_CHUNKING=${ENTROPY_CHUNKING:-false}
EMPTY_CACHE_PER_MICRO_BATCH=${EMPTY_CACHE_PER_MICRO_BATCH:-0}
# LOGPROB_ENTROPY=0 skips the entropy metric of the log-prob pass (one fewer full-vocab logits copy).
LOGPROB_ENTROPY=${LOGPROB_ENTROPY:-1}
# CHUNKED_LOGPROBS=1 computes per-token log probs token-chunk by token-chunk instead of keeping softmax and
# target mask of the whole micro-batch alive until backward (same values, less peak memory on the last stage).
CHUNKED_LOGPROBS=${CHUNKED_LOGPROBS:-0}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_K=${TOP_K:--1}
LOGP_PROBS_MODE=${LOGP_PROBS_MODE:-processed_logprobs}
CALCULATE_LOG_PROBS=${CALCULATE_LOG_PROBS:-true}
SHUFFLE=${SHUFFLE:-true}
VERL_TRAIN_PARITY_DUMP_DIR=${VERL_TRAIN_PARITY_DUMP_DIR:-}
VERL_TRAIN_PARITY_FIXED_RESPONSES=${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}
VERL_BASE_CONTENT_AUDIT=${VERL_BASE_CONTENT_AUDIT:-0}
VERL_MOE_FP8_INPLACE=${VERL_MOE_FP8_INPLACE:-0}
VERL_MOE_FP8_SCALES_PATH=${VERL_MOE_FP8_SCALES_PATH:-}
VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-}
VERL_PRECISION_CLOSURE_FIXTURE=${VERL_PRECISION_CLOSURE_FIXTURE:-}
VERL_PRECISION_CLOSURE_OUTPUT=${VERL_PRECISION_CLOSURE_OUTPUT:-}
VERL_PRECISION_CLOSURE_DUMP_DIR=${VERL_PRECISION_CLOSURE_DUMP_DIR:-}
VERL_TEST_NATIVE_NORM_ADD_FP32=${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}
# 122B standalone rollout: stop the server actors gracefully before the job exits, so a non-head
# vLLM worker monitor cannot log a false "died unexpectedly" during Ray's actor teardown.
VERL_ROLLOUT_GRACEFUL_SHUTDOWN=${VERL_ROLLOUT_GRACEFUL_SHUTDOWN:-1}
FULL_DETERMINISM=${FULL_DETERMINISM:-false}
ROLLOUT_DATA_DIR=${ROLLOUT_DATA_DIR:-}
ROLLOUT_PP=${ROLLOUT_PP:-3}
VLLM_PP_NCCL_CUMEM_ENABLE=${VLLM_PP_NCCL_CUMEM_ENABLE:-0}
NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-1}
NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-1}
AGENT_WORKERS=${AGENT_WORKERS:-1}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-3}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-false}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FILTER_GROUPS=${FILTER_GROUPS:-false}
IGNORE_EOS=${IGNORE_EOS:-false}
KV_CACHE_BYTES=${KV_CACHE_BYTES:-536870912}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.20}
ENFORCE_EAGER=${ENFORCE_EAGER:-true}
VLLM_CUDAGRAPH_MODE=${VLLM_CUDAGRAPH_MODE:-}
SHARE_MEGATRON_BASE=${SHARE_MEGATRON_BASE:-true}
ROLLOUT_LOAD_FORMAT=${ROLLOUT_LOAD_FORMAT:-auto}
INIT_ROLLOUT_BEFORE_ACTOR=${INIT_ROLLOUT_BEFORE_ACTOR:-false}
QKV_STORAGE_LAYOUT=${QKV_STORAGE_LAYOUT:-gqa_interleaved}
CONTIGUOUS_MOE_EXPERTS=${VERL_CONTIGUOUS_MOE_EXPERTS:-1}
MOE_BACKEND=${MOE_BACKEND:-triton}
VLLM_GDN_DECODE_KERNEL=${VLLM_GDN_DECODE_KERNEL:-}
ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}
if [[ $SHARE_MEGATRON_BASE == true ]]; then
  [[ $PARAM_OFFLOAD == false ]] || { echo 'Shared base requires PARAM_OFFLOAD=false' >&2; exit 2; }
  [[ $CONTIGUOUS_MOE_EXPERTS == 1 ]] || { echo 'Shared base requires VERL_CONTIGUOUS_MOE_EXPERTS=1 (zero-copy MoE storage)' >&2; exit 2; }
  [[ $MOE_BACKEND == triton ]] || { echo 'Shared base requires MOE_BACKEND=triton (no FlashInfer swap_w13_to_w31 copy)' >&2; exit 2; }
  case ${VERL_TEST_NATIVE_NORM_ADD_FP32,,} in
    0|false) ;;
    *) echo 'Shared base is incompatible with VERL_TEST_NATIVE_NORM_ADD_FP32=1' >&2; exit 2 ;;
  esac
  if [[ $ALLOC_CONF == *expandable_segments:True* || $ALLOC_CONF == *expandable_segments:true* ]]; then
    echo 'Shared base is incompatible with expandable_segments' >&2
    exit 2
  fi
  ROLLOUT_LOAD_FORMAT=megatron_ipc
  INIT_ROLLOUT_BEFORE_ACTOR=false
  QKV_STORAGE_LAYOUT=projection_contiguous
  if [[ $ENFORCE_EAGER == false && -z $VLLM_CUDAGRAPH_MODE ]]; then VLLM_CUDAGRAPH_MODE=PIECEWISE; fi
fi
RESUME_MODE=${RESUME_MODE:-disable}
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
RUN_NAME=${RUN_NAME:-q35-122b-a10b-bf16-ipc-bringup-$(date +%Y%m%d-%H%M%S)}
OUTPUT=${OUTPUT:-$EXPERIMENT_ROOT/output/$RUN_NAME}
HEAD=192.168.0.1
mkdir -p "$OUTPUT"
if [[ $RESUME_MODE == resume_path ]]; then
  [[ -n $RESUME_FROM_PATH && -d $RESUME_FROM_PATH ]] || {
    echo 'RESUME_FROM_PATH must name an existing global_step_N directory' >&2
    exit 2
  }
fi
RESUME_ARGS=(trainer.resume_mode=$RESUME_MODE)
if [[ -n $RESUME_FROM_PATH ]]; then
  RESUME_ARGS+=(trainer.resume_from_path=$RESUME_FROM_PATH)
fi
# Provider preflight verified Et*16|t*16|t*16L for 48 layers (each decoder
# expands into hybrid GDN/attention positions) with MTP disabled.
LAYOUT='Et*16|t*16|t*16L'
# Attention + GDN projections only: omit linear_fc1/linear_fc2 so routed-expert
# LoRA is never created (shared base remains zero-copy on the vLLM MoE path).
TARGETS='["*language_model*linear_qkv", "*language_model*linear_proj", "*language_model*in_proj", "*language_model*out_proj"]'
GDN_ENV_JSON=''
if [[ -n $VLLM_GDN_DECODE_KERNEL ]]; then
  GDN_ENV_JSON=",\"VLLM_GDN_DECODE_KERNEL\":\"$VLLM_GDN_DECODE_KERNEL\""
fi
RUNTIME_ENV='{"env_vars":{"RAY_AUTH_MODE":"disabled","RAY_DEDUP_LOGS":"0","RAY_OVERRIDE_JOB_RUNTIME_ENV":"1","PYTHONPATH":"/workspace/learning/pp3-single-opt/verl:/workspace/learning/RSI-agent","VLLM_ALLOW_RUNTIME_LORA_UPDATING":"true","VLLM_LOGGING_LEVEL":"INFO","VERL_LOGGING_LEVEL":"INFO","VERL_MEMORY_TRACE":"'${VERL_MEMORY_TRACE:-0}'","VERL_MEMORY_PHASE_MARKERS":"'${VERL_MEMORY_PHASE_MARKERS:-0}'","NCCL_MIN_NCHANNELS":"'$NCCL_MIN_NCHANNELS'","NCCL_MAX_NCHANNELS":"'$NCCL_MAX_NCHANNELS'","CUDA_DEVICE_MAX_CONNECTIONS":"1","TOKENIZERS_PARALLELISM":"false","VERL_QKV_STORAGE_LAYOUT":"'$QKV_STORAGE_LAYOUT'","VERL_CONTIGUOUS_MOE_EXPERTS":"'$CONTIGUOUS_MOE_EXPERTS'","PYTORCH_CUDA_ALLOC_CONF":"'$ALLOC_CONF'"'$GDN_ENV_JSON',"VERL_TRAIN_PARITY_DUMP_DIR":"'$VERL_TRAIN_PARITY_DUMP_DIR'","VERL_TRAIN_PARITY_FIXED_RESPONSES":"'$VERL_TRAIN_PARITY_FIXED_RESPONSES'","VERL_BASE_CONTENT_AUDIT":"'$VERL_BASE_CONTENT_AUDIT'","VERL_MOE_FP8_INPLACE":"'$VERL_MOE_FP8_INPLACE'","VERL_MOE_FP8_SCALES_PATH":"'$VERL_MOE_FP8_SCALES_PATH'","VLLM_PP_LAYER_PARTITION":"'$VLLM_PP_LAYER_PARTITION'","VERL_PRECISION_CLOSURE_FIXTURE":"'$VERL_PRECISION_CLOSURE_FIXTURE'","VERL_PRECISION_CLOSURE_OUTPUT":"'$VERL_PRECISION_CLOSURE_OUTPUT'","VERL_PRECISION_CLOSURE_DUMP_DIR":"'$VERL_PRECISION_CLOSURE_DUMP_DIR'","VERL_TEST_NATIVE_NORM_ADD_FP32":"'$VERL_TEST_NATIVE_NORM_ADD_FP32'"}}'
ADAPTER_ARGS=(actor_rollout_ref.model.lora.adapter_path=null)
if [[ -n $ADAPTER ]]; then
  ADAPTER_ARGS=(actor_rollout_ref.model.lora.adapter_path=$ADAPTER)
fi
ARGS=(
  --config-path=$EXPERIMENT_ROOT/verl/verl/trainer/config --config-name=ppo_trainer model_engine=megatron
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.norm_adv_by_std_in_grpo=true
  algorithm.grpo_adv_epsilon=1e-4
  algorithm.filter_groups.enable=$FILTER_GROUPS algorithm.filter_groups.metric=reward
  algorithm.filter_groups.max_inflight_gen_batches=1 algorithm.filter_groups.max_num_gen_batches=3
  critic.enable=false critic.megatron.seed=$SEED
  data.train_files=$DATA data.val_files=$DATA data.prompt_key=prompt data.reward_fn_key=data_source
  data.train_batch_size=$PROMPTS_PER_STEP data.gen_batch_size=$PROMPTS_PER_STEP data.shuffle=$SHUFFLE data.seed=$SEED
  data.max_prompt_length=$MAX_PROMPT_LENGTH data.max_response_length=$MAX_RESPONSE_LENGTH
  data.return_raw_chat=true data.return_multi_modal_inputs=true
  +data.apply_chat_template_kwargs.enable_thinking=false
  data.truncation=error data.filter_overlong_prompts=true
  actor_rollout_ref.model.path=$MODEL actor_rollout_ref.model.tokenizer_path=$MODEL
  actor_rollout_ref.model.trust_remote_code=false actor_rollout_ref.model.use_remove_padding=true
  actor_rollout_ref.model.enable_gradient_checkpointing=true actor_rollout_ref.model.enable_activation_offload=false
  actor_rollout_ref.model.use_fused_kernels=$USE_FUSED_KERNELS actor_rollout_ref.model.use_liger=false
  actor_rollout_ref.model.mtp.enable=false actor_rollout_ref.model.mtp.enable_train=false
  actor_rollout_ref.model.mtp.enable_rollout=false
  actor_rollout_ref.model.lora.rank=8 actor_rollout_ref.model.lora.alpha=32
  actor_rollout_ref.model.lora.dropout=0.0 actor_rollout_ref.model.lora.merge=false
  actor_rollout_ref.model.lora.resync_base=false
  actor_rollout_ref.model.lora.decoupled_gdn_lora=true
  "actor_rollout_ref.model.lora.target_modules=$TARGETS"
  actor_rollout_ref.model.lora.freeze_language_model=true
  actor_rollout_ref.model.lora.freeze_vision_model=true
  actor_rollout_ref.model.lora.freeze_vision_projection=true
  actor_rollout_ref.model.lora.enable_tower_connector_lora=false
  "${ADAPTER_ARGS[@]}"
  actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.optim.lr_decay_style=constant
  actor_rollout_ref.actor.optim.lr_warmup_steps=0 actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
  actor_rollout_ref.actor.optim.weight_decay=0.0 actor_rollout_ref.actor.optim.clip_grad=1.0
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta1=0.9
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta2=0.95
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_eps=1e-8
  actor_rollout_ref.actor.ppo_mini_batch_size=$PROMPTS_PER_STEP actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean actor_rollout_ref.actor.clip_ratio_c=null
  actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.use_torch_compile=false
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=$ENTROPY_CHUNKING
  actor_rollout_ref.actor.entropy_from_logits_chunk_size=256
  actor_rollout_ref.actor.data_loader_seed=$SEED
  actor_rollout_ref.actor.megatron.seed=$SEED actor_rollout_ref.actor.megatron.dtype=bfloat16
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=3
  actor_rollout_ref.actor.megatron.context_parallel_size=1
  actor_rollout_ref.actor.megatron.virtual_pipeline_model_parallel_size=null
  actor_rollout_ref.actor.megatron.sequence_parallel=false
  actor_rollout_ref.actor.megatron.param_offload=$PARAM_OFFLOAD
  actor_rollout_ref.actor.megatron.optimizer_offload=$OPTIMIZER_OFFLOAD
  actor_rollout_ref.actor.megatron.use_distributed_optimizer=true
  actor_rollout_ref.actor.megatron.use_mbridge=true
  "++actor_rollout_ref.actor.megatron.override_transformer_config.pipeline_model_parallel_layout=$LAYOUT"
  ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=unfused
  +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
  +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
  +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
  actor_rollout_ref.actor.checkpoint.async_save=false
  actor_rollout_ref.actor.checkpoint.save_contents='["model", "optimizer", "extra", "hf_model"]'
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$MICRO_BATCH
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false
  actor_rollout_ref.ref.megatron.dtype=bfloat16
  actor_rollout_ref.ref.megatron.tensor_model_parallel_size=1
  actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=3
  actor_rollout_ref.ref.megatron.context_parallel_size=1
  actor_rollout_ref.ref.megatron.virtual_pipeline_model_parallel_size=null
  actor_rollout_ref.ref.megatron.sequence_parallel=false
  actor_rollout_ref.ref.megatron.param_offload=false
  actor_rollout_ref.ref.megatron.use_mbridge=true
  "++actor_rollout_ref.ref.megatron.override_transformer_config.pipeline_model_parallel_layout=$LAYOUT"
  ++actor_rollout_ref.ref.megatron.override_transformer_config.attention_backend=unfused
  +actor_rollout_ref.ref.megatron.override_transformer_config.recompute_granularity=full
  +actor_rollout_ref.ref.megatron.override_transformer_config.recompute_method=uniform
  +actor_rollout_ref.ref.megatron.override_transformer_config.recompute_num_layers=1
  trainer.v1.trainer_mode=sync trainer.v1.init_rollout_before_actor=$INIT_ROLLOUT_BEFORE_ACTOR actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.dtype=bfloat16
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.data_parallel_size=1
  actor_rollout_ref.rollout.pipeline_model_parallel_size=$ROLLOUT_PP
  actor_rollout_ref.rollout.load_format=$ROLLOUT_LOAD_FORMAT actor_rollout_ref.rollout.free_cache_engine=false
  actor_rollout_ref.rollout.share_megatron_base=$SHARE_MEGATRON_BASE
  +actor_rollout_ref.rollout.enable_sleep_mode=false actor_rollout_ref.rollout.n=3
  actor_rollout_ref.rollout.ignore_eos=$IGNORE_EOS
  actor_rollout_ref.rollout.agent.num_workers=$AGENT_WORKERS
  actor_rollout_ref.rollout.temperature=$TEMPERATURE actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=$TOP_K actor_rollout_ref.rollout.seed=$SEED
  actor_rollout_ref.rollout.full_determinism=$FULL_DETERMINISM
  actor_rollout_ref.rollout.logprobs_mode=$LOGP_PROBS_MODE
  actor_rollout_ref.rollout.calculate_log_probs=$CALCULATE_LOG_PROBS
  actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION
  actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS
  actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER
  actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching=false
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO_BATCH
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false
  actor_rollout_ref.rollout.quantization.linear=null actor_rollout_ref.rollout.quantization.moe=null
  actor_rollout_ref.rollout.quantization.config_file=null
  actor_rollout_ref.rollout.checkpoint_engine.backend=naive
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
  reward.custom_reward_function.path=$ROOT/RSI-agent/rl/verl/rewards/q38_reward.py
  reward.custom_reward_function.name=compute_score reward.num_workers=1 reward.reward_model.enable=false
  reward.reward_model.rollout.seed=$SEED
  transfer_queue.backend.SimpleStorage.num_data_storage_units=3
  trainer.device=cuda trainer.nnodes=3 trainer.n_gpus_per_node=1 trainer.balance_batch=true
  trainer.logger='["console"]' trainer.project_name=verl_grpo trainer.experiment_name=$RUN_NAME
  trainer.total_epochs=1 trainer.total_training_steps=$TOTAL_STEPS
  trainer.save_freq=$SAVE_FREQ trainer.test_freq=-1 trainer.val_before_train=false
  trainer.default_local_dir=$OUTPUT trainer.default_hdfs_dir=null "${RESUME_ARGS[@]}"
  trainer.v1.sampler.sync_refill_failed_groups=true
  ray_kwargs.ray_init.runtime_env.py_executable=$PYTHON
  +ray_kwargs.ray_init.runtime_env.env_vars.RAY_AUTH_MODE=disabled
  "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEDUP_LOGS='0'"
  +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$EXPERIMENT_ROOT/verl:$ROOT/RSI-agent
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ALLOW_RUNTIME_LORA_UPDATING='true'"
  +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_VLLM_PP_NCCL_CUMEM_ENABLE='$VLLM_PP_NCCL_CUMEM_ENABLE'"
  +ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL=INFO
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_MEMORY_TRACE='${VERL_MEMORY_TRACE:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_MEMORY_PHASE_MARKERS='${VERL_MEMORY_PHASE_MARKERS:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_MIN_NCHANNELS='$NCCL_MIN_NCHANNELS'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_MAX_NCHANNELS='$NCCL_MAX_NCHANNELS'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_MAX_CONNECTIONS='1'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM='false'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_QKV_STORAGE_LAYOUT='$QKV_STORAGE_LAYOUT'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_CONTIGUOUS_MOE_EXPERTS='$CONTIGUOUS_MOE_EXPERTS'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF='$ALLOC_CONF'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRAIN_PARITY_DUMP_DIR='${VERL_TRAIN_PARITY_DUMP_DIR:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRAIN_PARITY_FIXED_RESPONSES='${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_BASE_CONTENT_AUDIT='${VERL_BASE_CONTENT_AUDIT:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_FP8_INPLACE='${VERL_MOE_FP8_INPLACE:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_MOE_FP8_SCALES_PATH='${VERL_MOE_FP8_SCALES_PATH:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PP_LAYER_PARTITION='${VLLM_PP_LAYER_PARTITION:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_FIXTURE='${VERL_PRECISION_CLOSURE_FIXTURE:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_OUTPUT='${VERL_PRECISION_CLOSURE_OUTPUT:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_DUMP_DIR='${VERL_PRECISION_CLOSURE_DUMP_DIR:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TEST_NATIVE_NORM_ADD_FP32='${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_ROLLOUT_GRACEFUL_SHUTDOWN='${VERL_ROLLOUT_GRACEFUL_SHUTDOWN:-1}'"
)
if [[ -n $VLLM_GDN_DECODE_KERNEL ]]; then
  ARGS+=(+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_GDN_DECODE_KERNEL="$VLLM_GDN_DECODE_KERNEL")
fi
if [[ -n $KV_CACHE_BYTES && $KV_CACHE_BYTES != auto ]]; then
  ARGS+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory=$KV_CACHE_BYTES)
fi
if [[ -n $ROLLOUT_DATA_DIR ]]; then
  ARGS+=(trainer.rollout_data_dir=$ROLLOUT_DATA_DIR)
fi
if [[ -n $VLLM_CUDAGRAPH_MODE ]]; then
  ARGS+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=$VLLM_CUDAGRAPH_MODE)
fi
if [[ -n $EXTRA_TRAINER_ARGS ]]; then
  # profiling-only overrides (e.g. global_profiler.*); word-split on purpose, empty by default
  read -r -a _extra <<<"$EXTRA_TRAINER_ARGS"
  ARGS+=("${_extra[@]}")
fi
if [[ $LOGPROB_ENTROPY == 0 ]]; then
  ARGS+=('+ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGPROB_ENTROPY="0"')
fi
if [[ $CHUNKED_LOGPROBS == 1 ]]; then
  ARGS+=('+ray_kwargs.ray_init.runtime_env.env_vars.VERL_CHUNKED_LOGPROBS="1"')
fi
if [[ $EMPTY_CACHE_PER_MICRO_BATCH == 1 ]]; then
  ARGS+=('+ray_kwargs.ray_init.runtime_env.env_vars.VERL_EMPTY_CACHE_PER_MICRO_BATCH="1"')
fi
if [[ -n ${VERL_MEM_SNAPSHOT_DIR:-} ]]; then
  # Opt-in: training workers dump CUDA allocation history here (attribution runs only).
  ARGS+=(+ray_kwargs.ray_init.runtime_env.env_vars.VERL_MEM_SNAPSHOT_DIR="$VERL_MEM_SNAPSHOT_DIR")
fi
if [[ -n $MOE_BACKEND ]]; then
  ARGS+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.moe_backend=$MOE_BACKEND)
fi
if [[ ${PRINT_ONLY:-0} == 1 ]]; then
  exec "$PYTHON" -m verl.trainer.main_ppo --cfg job "${ARGS[@]}"
fi
exec "$RAY" job submit --address="http://$HEAD:8265" --runtime-env-json="$RUNTIME_ENV" -- \
  "$PYTHON" -m verl.trainer.main_ppo "${ARGS[@]}"
