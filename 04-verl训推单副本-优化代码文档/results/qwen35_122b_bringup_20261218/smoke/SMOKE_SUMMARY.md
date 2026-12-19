# Qwen3.5-122B-A10B bounded 3-node smoke summary (2026-12-18)

Raw logs remain under `smoke/<run>/` and `logs/<run>.*` in the experiment root; failed run directories are preserved and never reused.

## Attempt 1 — failed (consolidation old+new memory double)

- Run: `q35-122b-a10b-bf16-ipc-smoke1-20261218-212014`
- `render.exit-code=0`, `exit-code=1`.
- Failure: pre-wrap MoE consolidation copied every scattered per-expert parameter into a new contiguous backing. On a 122B stage (~77 GB experts per node) this touched old + new allocations and pushed each node to the 128 GB unified-memory limit.
- Evidence: Ray OOM kill (`Memory usage 129748803584B exceeded threshold of 129354596352B (99.0% of 130661203968B limit)`); workers died before `MOE_CONTIGUOUS_EXPERT_STORAGE` completed.
- Fix: when called from the pre-load pre-wrap hook, drop the uninitialized scattered allocations first, `gc.collect()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, then allocate contiguous backings only (`preserve_values=False`). The hook runs before `bridge.load_hf_weights()`, so the HF loader later fills the backing views.

## Attempt 2 — failed (vLLM initial free-memory check)

- Run: `q35-122b-a10b-bf16-ipc-smoke2-20261218-212417`
- `render.exit-code=0`, `exit-code=1`.
- Consolidation and HF load now completed: `MOE_CONTIGUOUS_EXPERT_STORAGE modules=32 experts=8192 bytes=77309411328` per stage; base IPC ready with 12866 / 12532 / 12534 tensors; post-init device memory used 95.6–101.6 GB (of 121.69 GiB).
- Failure at vLLM initialization: `ValueError: Free memory on device cuda:0 (28.03–34.10/121.69 GiB) on startup is less than desired GPU memory utilization (0.3, 36.51 GiB)`.
- Root cause: shared-base actor already holds ~80–83 GB; `kv_cache_memory` (512 MiB) skips vLLM memory profiling, but vLLM still enforces `gpu_memory_utilization` against initial free memory. `0.30 × 121.69 = 36.51 GiB` exceeded free memory on all nodes.
- Fix: isolated 122B launcher default `GPU_MEMORY_UTILIZATION=0.20` (24.34 GiB check threshold) while retaining explicit `KV_CACHE_BYTES=536870912`. No verified 3B/27B launcher was modified.

## Attempt 3 — PASS

- Run: `q35-122b-a10b-bf16-ipc-smoke3-20261218-213127`
- Ray job: `raysubmit_gdADYkrL7PKLkSw3`; start `2026-12-19T05:31:27Z` (local 21:31:27), end/done `2026-12-19T05:43:04Z` (local 21:43:04).
- Acceptance audit: `render.exit-code=0`, `exit-code=0`; `Worker proc ... died unexpectedly` count 0; `Traceback` count 0; `ERROR` line count 0.
- Config (empty `ADAPTER` → `adapter_path=null`): `SHARE_MEGATRON_BASE=true`, `QKV_STORAGE_LAYOUT=projection_contiguous`, `MOE_BACKEND=triton`, `VERL_CONTIGUOUS_MOE_EXPERTS=1`, `ENFORCE_EAGER=true`, `GPU_MEMORY_UTILIZATION=0.20`, `KV_CACHE_BYTES=536870912`, `TOTAL_STEPS=1`, `SAVE_FREQ=-1`, `MAX_RESPONSE_LENGTH=128`, `FILTER_GROUPS=false`, `IGNORE_EOS=false`, `MAX_NUM_SEQS=3`, `PARALLEL`: `TP1/PP3/CP1`, seed 42, launcher `scripts/run_q35_122b_a10b_bf16_ipc.sh`.

### Stage/load facts

| PP rank (node) | Megatron params | `collect_pp_base` tensors | `MOE_CONTIGUOUS` | vLLM bound tensors | vLLM bound bytes | `copied_base_bytes` |
|---|---:|---:|---|---:|---:|---:|
| 0 (node1) | 41,414,077,168 | 12,866 | 32 modules / 8192 experts / 77,309,411,328 B | 562 | 82,818,825,184 | 0 |
| 1 (node2) | 40,199,947,264 | 12,532 | 32 modules / 8192 experts / 77,309,411,328 B | 228 | 80,390,565,376 | 0 |
| 2 (node3) | 40,962,789,376 | 12,534 | 32 modules / 8192 experts / 77,309,411,328 B | 230 | 81,916,249,600 | 0 |

- `Using TRITON Unquantized MoE LoRA backend` and `Using TritonExperts MoE backend` on all 3 ranks; no `swap_w13_to_w31` copy.
- vLLM model loading took 0.71 GiB and ~6.0–6.3 s per rank; vLLM initial free memory 27.68 / 33.97 / 32.86 GiB; explicit 0.5 GiB KV reserve used.
- `MEGATRON_BASE_AUDIT_OK` passed at `before_remove_lora` and `after_adapter_sync` on all ranks: params/versions 642 (rank0), 308 (rank1), 310 (rank2). Adapter sync loaded 456 params per rank; no base storage replacement.
- LoRA manager modules on rank0 included `FusedMoE3DWithLoRA` and `MergedColumnParallelLinearWithLoRA` / `RowParallelLinearWithLoRA`; `LORA changed_base []`, `LORA copied 0`.

### Execution and metrics

- Model init / actor ready: ~05:36:24Z; reward loop ready ~05:36:45Z; vLLM all ready ~05:38:02Z; train dataloader ready ~05:38:06Z.
- `MEMORY_PHASE rollout`: 05:38:06.828 → 05:38:53.038 (46.21 s).
- `compute_log_prob` completed ~05:40:56Z; `MEMORY_PHASE update_actor`: 05:40:57.104 → 05:42:39.183 (102.08 s).
- Training loop `1/1` took 273.64 s; full job wall ~11m37s including load.
- Step 1 metrics highlights: `global_seqlen=630` (mean per seq? output fields min/max/mean all 630), `actor/entropy=0.22438`, `training/rollout_probs_diff_valid=1.0`, `training/rollout_actor_probs_pearson_corr=0.99622`, `rollout_corr/training_log_ppl=0.20943`, `rollout_corr/rollout_log_ppl=0.21323`, `rollout_corr/kl=-0.00380`, `response_length/mean=128.0` (clip ratio 1.0), `prompt_length/mean=82.0`.
- **Boundary of this smoke**: the single sampled training prompt produced `critic/score/mean=0.0`, `critic/advantages/mean=0.0`, `actor/pg_loss=0.0`, `actor/grad_norm=0.0`; forward/backward/update_actor kernels and adapter-sync path executed, but this run does not prove a non-zero-gradient LoRA update magnitude. Use a reward-variance fixture (e.g. precision-closure style) for that follow-up.

### Whole-node memory (2 s monitoring, `memory-detail.jsonl`)

| Node | Window | Max used GiB | Approx time |
|---|---|---:|---|
| node1 | overall | 108.95 | 21:37:33 |
| node2 | overall | 101.31 | 21:37:34 |
| node3 | overall | 102.66 | 21:37:34 |
| all 3 | 2 s aligned sum peak | 312.92 | 21:37:34 |
| node1 | rollout window | 99.82 | 21:38:24 |
| node2 | rollout window | 92.75 | 21:38:30 |
| node3 | rollout window | 95.34 | 21:38:18 |
| node1 | update_actor window | 103.31 | 21:42:35 |
| node2 | update_actor window | 96.21 | 21:42:03 |
| node3 | update_actor window | 99.13 | 21:41:31 |

Peak is during initial stage load/consolidation/weight load (actor init) on node1 (108.95 GiB used, 12.73 GiB available); idle after completion ~5–8 GiB used per node. Actor perf summary: `max_memory_allocated_gb=77.10`, `max_memory_reserved_gb=79.06`, `cpu_memory_used_gb=98.50`.
