# Megatron → meta-vLLM IPC validation (2026-12-16)

## Scope and status

The Qwen2.5-3B BF16, PP3/TP1, unmerged-LoRA path is validated with eager or **PIECEWISE** CUDA Graph execution. This is not a 35B/200B FP8/MoE result. FULL CUDA Graph and shared-base automatic resume remain disabled.

The earlier C1 500→700-step conclusion is unchanged. No performance or memory superiority over three replicas is claimed here.

## Required numerical evidence

- `q25-3b-baseline-content-v26` versus `q25-3b-meta-raw-base-v29`: SHA-256 comparison of every PP-local base parameter and buffer, including RoPE caches and attention scales, reported **0 differences** on all three ranks (85/84/87 parameters + 49 buffers each). All 504 initial adapter tensors also matched the HF adapter exactly.
- `q25-3b-ab-baseline-greedy`, `q25-3b-clean-eager-v31`, and `q25-3b-piecewise-v33`: the three greedy 64-token response sequences were identical between the original loader, shared-base eager, and shared-base PIECEWISE paths; the joined-output SHA-256 was `fc553ef13ad7a9c0ee7fe8c87d84709051e631764a7124dc9bba4b62bafc5689` (also matched by `q25-3b-nccl-ch1-kv64m-greedy-v44`). Response JSONL files are under `output/`, outside source control. These historical runs differ in CUDA Graph/KV/NCCL settings, so output identity alone is weak evidence; the tensor-level audit above is the stronger 3B parity evidence. No same-config 3B dual-base A/B run like the 27B BF16 one has been performed yet.
- `q25-3b-meta-piecewise-4step-v34`: four complete 768-token training steps passed. Steps 2 and 3 had reward 2/3 and nonzero gradient norms 0.3618599 and 0.3791553. Rollout/train logprob metrics were finite; step-4 mean absolute logprob difference was 0.00255225 and PPL ratio was 0.99961346.
- `q25-3b-meta-save-v35`: actual step-2 checkpoint save passed. `global_step_2/actor/ckpt_contents.json` records `qkv_storage_layout=projection_contiguous`; its 504 saved HF adapter tensors matched the initial adapter exactly for that zero-reward run.

## Startup and lifecycle audit

For `q25-3b-meta-piecewise-4step-v34`:

- Megatron started first and exposed three one-shot same-node CUDA IPC servers.
- vLLM constructed all PP workers on `meta`; no dummy weights or vLLM base `load_weights()` call was used.
- PP0/PP1/PP2 bound 85/84/86 source tensors, respectively, before profiling. Logged base bytes were 2,472,177,664 / 1,849,847,808 / 2,472,181,760, with `copied_base_bytes=0` on every rank.
- Coverage checks, raw-Parameter checks, layout/stride/pointer checks, finite-value checks, and no-remaining-meta checks passed.
- Native memory profiling and KV allocation ran (`KV_CACHE_BYTES=auto`), followed by PIECEWISE graph capture.
- Each of the initial sync and four post-step syncs installed 504 adapter tensors on all three PP servers: 15 `loaded_params: 504` events and 15 passing post-sync storage audits.
- The source process retains the frozen Megatron tensors and the vLLM model retains their imported IPC storage. No merged, dummy, QKV-copy, or second vLLM base allocation is used.

Raw five-second unified-memory samples are in `logs/q25-3b-meta-piecewise-4step-v34.system.jsonl`. They include startup, profiling, graph capture, training, and teardown. Available-memory extrema (not a three-replica comparison) were:

| Node / PP stage | Initial available (GiB) | Minimum available (GiB) | Maximum drop (GiB) |
|---|---:|---:|---:|
| node1 / PP0 | 103.733 | 37.577 | 66.156 |
| node2 / PP1 | 115.533 | 52.104 | 63.429 |
| node3 / PP2 | 116.076 | 49.208 | 66.868 |

## Two defects found and fixed

1. Megatron-Bridge `LoRALinear.weight` returns an **effective merged weight**, not the raw frozen Parameter. Accessing it created a base-sized temporary for every projection and made vLLM apply the adapter twice. The exporter now unwraps `base_layer`/`to_wrap` and accepts only raw `torch.nn.Parameter` objects. A regression test proves the merged property is never read.
2. FULL CUDA Graph execution produced repeated invalid tokens and NaN logprobs despite exact static weights. Eager and PIECEWISE were correct. Shared-base launches now default to PIECEWISE and reject other non-eager graph modes until FULL is root-caused.

A producer-side `torch.cuda.synchronize()` also makes the CUDA IPC export ordering explicit. CUDA IPC handle reconstruction now uses the existing `rebuild_ipc()` wrapper with the receiver-local device index.

## Checkpoint and resume

Checkpoint manifests record the fused-QKV storage layout. Loading rejects cross-layout resumes before changing state. A projection-contiguous run also rejects legacy checkpoints without layout metadata. CPU tests cover matching, mismatching, and missing metadata. Shared-base automatic resume itself remains disabled because IPC rebinding after creating a new vLLM process has not been implemented and validated.

## Tests

Eleven focused CPU tests passed:

```bash
python -m pytest -q \
  tests/workers/config/test_megatron_base_rollout_config_on_cpu.py \
  tests/workers/engine/megatron/test_qkv_contiguous_on_cpu.py \
  tests/workers/engine/megatron/test_base_share_on_cpu.py \
  tests/workers/engine/megatron/test_qkv_checkpoint_layout_on_cpu.py
```

## Remaining gates

- Do not enable FULL CUDA Graph for shared-base runs until its numerical corruption is fixed and the same A/B tests pass.
- Implement and validate IPC rebinding before enabling shared-base resume.
- Implement the complete 35B FP8/MoE exporter/binder and validate the full Megatron → meta-vLLM → training path. A standalone kernel probe is insufficient.
- Do not attempt 200B before the complete 35B path passes the same lifecycle, numerical, memory, checkpoint, and resume gates.
