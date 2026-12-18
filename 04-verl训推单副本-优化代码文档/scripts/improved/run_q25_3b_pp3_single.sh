#!/usr/bin/env bash
# Isolated Qwen2.5-3B experiment: Megatron PP3/TP1 + one PP3 vLLM replica, no model/optimizer offload.
# PRINT_ONLY=1 renders Hydra without submitting a Ray job.
set -euo pipefail
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ROOT=/workspace/learning
EXPERIMENT_ROOT=$ROOT/pp3-single-opt
VENV=$EXPERIMENT_ROOT/.venv/bin
PYTHON=$VENV/python
RAY=$VENV/ray
MODEL=${MODEL:-$ROOT/models/Qwen2.5-3B-Instruct}
ADAPTER=$ROOT/output/q38-mg-q25-sft-init-20261205-072637/v0-20261205-152647/checkpoint-1
DATA=${DATA:-$ROOT/rsi-q38/verl/datasets/train-pool-v2.parquet}
TOTAL_STEPS=${TOTAL_STEPS:-2}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}
SAVE_FREQ=${SAVE_FREQ:-2}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-768}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_K=${TOP_K:--1}
LOGP_PROBS_MODE=${LOGP_PROBS_MODE:-processed_logprobs}
CALCULATE_LOG_PROBS=${CALCULATE_LOG_PROBS:-true}
SHUFFLE=${SHUFFLE:-true}
VERL_TRAIN_PARITY_DUMP_DIR=${VERL_TRAIN_PARITY_DUMP_DIR:-}
VERL_TRAIN_PARITY_FIXED_RESPONSES=${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}
VERL_BASE_CONTENT_AUDIT=${VERL_BASE_CONTENT_AUDIT:-0}
VERL_PRECISION_CLOSURE_FIXTURE=${VERL_PRECISION_CLOSURE_FIXTURE:-}
VERL_PRECISION_CLOSURE_OUTPUT=${VERL_PRECISION_CLOSURE_OUTPUT:-}
VERL_PRECISION_CLOSURE_DUMP_DIR=${VERL_PRECISION_CLOSURE_DUMP_DIR:-}
VERL_TEST_NATIVE_NORM_ADD_FP32=${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}
VERL_PRECISION_CLOSURE_DISTINCT_SEEDS=${VERL_PRECISION_CLOSURE_DISTINCT_SEEDS:-0}
FULL_DETERMINISM=${FULL_DETERMINISM:-false}
ROLLOUT_DATA_DIR=${ROLLOUT_DATA_DIR:-}
ROLLOUT_PP=${ROLLOUT_PP:-3}
VLLM_PP_NCCL_CUMEM_ENABLE=${VLLM_PP_NCCL_CUMEM_ENABLE:-0}
NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-1}
NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-1}
AGENT_WORKERS=${AGENT_WORKERS:-1}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-false}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
FILTER_GROUPS=${FILTER_GROUPS:-true}
IGNORE_EOS=${IGNORE_EOS:-false}
# Independent bounded KV allocation: 64 MiB/PP rank gives 5,456 global tokens for this model,
# above this launcher's max_num_seqs(3) * max_model_len(1024) requirement without wasting memory.
KV_CACHE_BYTES=${KV_CACHE_BYTES:-67108864}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-3}
ENFORCE_EAGER=${ENFORCE_EAGER:-false}
VLLM_CUDAGRAPH_MODE=${VLLM_CUDAGRAPH_MODE:-}
SHARE_MEGATRON_BASE=${SHARE_MEGATRON_BASE:-false}
ROLLOUT_LOAD_FORMAT=auto
INIT_ROLLOUT_BEFORE_ACTOR=${INIT_ROLLOUT_BEFORE_ACTOR:-true}
QKV_STORAGE_LAYOUT=${QKV_STORAGE_LAYOUT:-gqa_interleaved}
ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}
if [[ $SHARE_MEGATRON_BASE == true ]]; then
  [[ $PARAM_OFFLOAD == false ]] || { echo 'Shared base requires PARAM_OFFLOAD=false' >&2; exit 2; }
  ROLLOUT_LOAD_FORMAT=megatron_ipc
  INIT_ROLLOUT_BEFORE_ACTOR=false
  QKV_STORAGE_LAYOUT=projection_contiguous
  if [[ $ALLOC_CONF == *expandable_segments:True* || $ALLOC_CONF == *expandable_segments:true* ]]; then
    echo 'Shared base is incompatible with expandable_segments' >&2
    exit 2
  fi
  ALLOC_CONF=expandable_segments:False
  if [[ $ENFORCE_EAGER == false && -z $VLLM_CUDAGRAPH_MODE ]]; then VLLM_CUDAGRAPH_MODE=PIECEWISE; fi
fi
RESUME_MODE=${RESUME_MODE:-disable}
if [[ $SHARE_MEGATRON_BASE == true && $RESUME_MODE != disable ]]; then
  echo 'Shared-base resume is not enabled until IPC rebind is validated' >&2
  exit 2
fi
RESUME_FROM_PATH=${RESUME_FROM_PATH:-}
RUN_NAME=${RUN_NAME:-q25-3b-c1-pp3-single-offload-off-$(date +%Y%m%d-%H%M%S)}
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
LAYOUT='Et*12|t*12|t*12L'
TARGETS='["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]'
RUNTIME_ENV='{"env_vars":{"RAY_AUTH_MODE":"disabled","RAY_DEDUP_LOGS":"0","RAY_OVERRIDE_JOB_RUNTIME_ENV":"1","PYTHONPATH":"/workspace/learning/pp3-single-opt/verl:/workspace/learning/RSI-agent","VLLM_ALLOW_RUNTIME_LORA_UPDATING":"true","VLLM_LOGGING_LEVEL":"INFO","VERL_LOGGING_LEVEL":"INFO","VERL_MEMORY_TRACE":"'${VERL_MEMORY_TRACE:-0}'","VERL_MEMORY_PHASE_MARKERS":"'${VERL_MEMORY_PHASE_MARKERS:-0}'","NCCL_MIN_NCHANNELS":"'$NCCL_MIN_NCHANNELS'","NCCL_MAX_NCHANNELS":"'$NCCL_MAX_NCHANNELS'","CUDA_DEVICE_MAX_CONNECTIONS":"1","TOKENIZERS_PARALLELISM":"false","VERL_QKV_STORAGE_LAYOUT":"'$QKV_STORAGE_LAYOUT'","PYTORCH_CUDA_ALLOC_CONF":"'$ALLOC_CONF'","VERL_TRAIN_PARITY_DUMP_DIR":"'$VERL_TRAIN_PARITY_DUMP_DIR'","VERL_TRAIN_PARITY_FIXED_RESPONSES":"'$VERL_TRAIN_PARITY_FIXED_RESPONSES'","VERL_BASE_CONTENT_AUDIT":"'$VERL_BASE_CONTENT_AUDIT'","VERL_PRECISION_CLOSURE_FIXTURE":"'$VERL_PRECISION_CLOSURE_FIXTURE'","VERL_PRECISION_CLOSURE_OUTPUT":"'$VERL_PRECISION_CLOSURE_OUTPUT'","VERL_PRECISION_CLOSURE_DUMP_DIR":"'$VERL_PRECISION_CLOSURE_DUMP_DIR'","VERL_TEST_NATIVE_NORM_ADD_FP32":"'$VERL_TEST_NATIVE_NORM_ADD_FP32'","VERL_PRECISION_CLOSURE_DISTINCT_SEEDS":"'$VERL_PRECISION_CLOSURE_DISTINCT_SEEDS'"}}'
ARGS=(
  --config-path=$EXPERIMENT_ROOT/verl/verl/trainer/config --config-name=ppo_trainer model_engine=megatron
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.norm_adv_by_std_in_grpo=true
  algorithm.grpo_adv_epsilon=1e-4
  algorithm.filter_groups.enable=$FILTER_GROUPS algorithm.filter_groups.metric=reward
  algorithm.filter_groups.max_inflight_gen_batches=1 algorithm.filter_groups.max_num_gen_batches=3
  critic.enable=false
  data.train_files=$DATA data.val_files=$DATA data.prompt_key=prompt data.reward_fn_key=data_source
  data.train_batch_size=$TRAIN_BATCH_SIZE data.gen_batch_size=$GEN_BATCH_SIZE data.shuffle=$SHUFFLE data.seed=42
  data.max_prompt_length=256 data.max_response_length=$MAX_RESPONSE_LENGTH
  data.return_raw_chat=true data.return_multi_modal_inputs=true
  data.truncation=left data.filter_overlong_prompts=false
  actor_rollout_ref.model.path=$MODEL actor_rollout_ref.model.tokenizer_path=$MODEL
  actor_rollout_ref.model.trust_remote_code=false actor_rollout_ref.model.use_remove_padding=true
  actor_rollout_ref.model.enable_gradient_checkpointing=true actor_rollout_ref.model.enable_activation_offload=false
  actor_rollout_ref.model.use_fused_kernels=false actor_rollout_ref.model.use_liger=false
  actor_rollout_ref.model.mtp.enable=false actor_rollout_ref.model.mtp.enable_train=false
  actor_rollout_ref.model.mtp.enable_rollout=false
  actor_rollout_ref.model.lora.rank=8 actor_rollout_ref.model.lora.alpha=32
  actor_rollout_ref.model.lora.dropout=0.0 actor_rollout_ref.model.lora.merge=false
  actor_rollout_ref.model.lora.resync_base=false
  actor_rollout_ref.model.lora.decoupled_gdn_lora=false
  "actor_rollout_ref.model.lora.target_modules=$TARGETS"
  actor_rollout_ref.model.lora.freeze_language_model=true
  actor_rollout_ref.model.lora.freeze_vision_model=true
  actor_rollout_ref.model.lora.freeze_vision_projection=true
  actor_rollout_ref.model.lora.enable_tower_connector_lora=false
  actor_rollout_ref.model.lora.adapter_path=$ADAPTER
  actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.optim.lr_decay_style=constant
  actor_rollout_ref.actor.optim.lr_warmup_steps=0 actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
  actor_rollout_ref.actor.optim.weight_decay=0.1 actor_rollout_ref.actor.optim.clip_grad=1.0
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta1=0.9
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_beta2=0.95
  ++actor_rollout_ref.actor.optim.override_optimizer_config.adam_eps=1e-8
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean actor_rollout_ref.actor.clip_ratio_c=null
  actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.use_torch_compile=false
  actor_rollout_ref.actor.data_loader_seed=42
  actor_rollout_ref.actor.megatron.seed=42 actor_rollout_ref.actor.megatron.dtype=bfloat16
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
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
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
  actor_rollout_ref.rollout.top_k=$TOP_K actor_rollout_ref.rollout.seed=42
  actor_rollout_ref.rollout.full_determinism=$FULL_DETERMINISM
  actor_rollout_ref.rollout.logprobs_mode=$LOGP_PROBS_MODE
  actor_rollout_ref.rollout.calculate_log_probs=$CALCULATE_LOG_PROBS
  actor_rollout_ref.rollout.gpu_memory_utilization=0.30
  actor_rollout_ref.rollout.max_model_len=1024 actor_rollout_ref.rollout.max_num_batched_tokens=1024
  actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER
  actor_rollout_ref.rollout.enable_chunked_prefill=true actor_rollout_ref.rollout.enable_prefix_caching=true
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false
  actor_rollout_ref.rollout.quantization.linear=null actor_rollout_ref.rollout.quantization.moe=null
  actor_rollout_ref.rollout.quantization.config_file=null
  actor_rollout_ref.rollout.checkpoint_engine.backend=naive
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
  reward.custom_reward_function.path=$ROOT/RSI-agent/rl/verl/rewards/q38_reward.py
  reward.custom_reward_function.name=compute_score reward.num_workers=1 reward.reward_model.enable=false
  transfer_queue.backend.SimpleStorage.num_data_storage_units=3
  trainer.device=cuda trainer.nnodes=3 trainer.n_gpus_per_node=1 trainer.balance_batch=true
  trainer.logger='["console"]' trainer.project_name=verl_grpo trainer.experiment_name=$RUN_NAME
  trainer.total_epochs=$TOTAL_EPOCHS trainer.total_training_steps=$TOTAL_STEPS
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
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF='$ALLOC_CONF'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRAIN_PARITY_DUMP_DIR='${VERL_TRAIN_PARITY_DUMP_DIR:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TRAIN_PARITY_FIXED_RESPONSES='${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_BASE_CONTENT_AUDIT='${VERL_BASE_CONTENT_AUDIT:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_FIXTURE='${VERL_PRECISION_CLOSURE_FIXTURE:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_OUTPUT='${VERL_PRECISION_CLOSURE_OUTPUT:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_DUMP_DIR='${VERL_PRECISION_CLOSURE_DUMP_DIR:-}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_TEST_NATIVE_NORM_ADD_FP32='${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}'"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_PRECISION_CLOSURE_DISTINCT_SEEDS='${VERL_PRECISION_CLOSURE_DISTINCT_SEEDS:-0}'"
)
if [[ -n $KV_CACHE_BYTES && $KV_CACHE_BYTES != auto ]]; then
  ARGS+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory=$KV_CACHE_BYTES)
fi
if [[ -n $ROLLOUT_DATA_DIR ]]; then
  ARGS+=(trainer.rollout_data_dir=$ROLLOUT_DATA_DIR)
fi
if [[ -n $VLLM_CUDAGRAPH_MODE ]]; then
  ARGS+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=$VLLM_CUDAGRAPH_MODE)
fi
if [[ ${PRINT_ONLY:-0} == 1 ]]; then
  exec "$PYTHON" -m verl.trainer.main_ppo --cfg job "${ARGS[@]}"
fi
exec "$RAY" job submit --address="http://$HEAD:8265" --runtime-env-json="$RUNTIME_ENV" -- \
  "$PYTHON" -m verl.trainer.main_ppo "${ARGS[@]}"
