# PP3 shared-base memory reduction: NCCL, bounded KV, and host cleanup

Date: 2026-12-16

## Scope

This report covers the Qwen2.5-3B BF16 PP3/TP1, unmerged-LoRA, one-Megatron-base plus one-PP3-vLLM-replica path. It preserves the earlier C1 500→700-step conclusion and does not claim that PP3 outperforms three replicas. It is not a 35B FP8/MoE or 200B validation.

The earlier `REPORT.md` and `MEMORY_COMPARISON_V37.md` remain historical records. The memory projections based on the old approximately 125 GiB shared-base envelope are superseded by the measurements below; their historical conclusions are not rewritten.

## Root cause and fixes

1. The large non-weight overhead was dominated by NCCL runtime allocations during `mpu.initialize_model_parallel()`, not LoRA trainable states or a second model copy. Default NCCL channels added approximately 7.1–7.9 GiB per node at that stage while PyTorch allocation remained zero. Process maps also showed large private `/dev/zero (deleted)` mappings.
2. Setting `NCCL_MIN_NCHANNELS=1` and `NCCL_MAX_NCHANNELS=1` reduced initialization growth to approximately 0.04–0.10 GiB per node in the full-path v41 trace. Actor `NCCL_CUMEM_ENABLE=0` remains unchanged. The minimal actor probe did not justify enabling actor NCCL cuMem.
3. The old fixed KV budget was 1 GiB on each of three PP ranks. The 3B launcher needs at most `max_num_seqs(3) * max_model_len(1024) = 3072` tokens. A 64 MiB/rank allocation provides 5,456 tokens, so the launcher now defaults to `KV_CACHE_BYTES=67108864` (0.1875 GiB total). This is a model/workload-specific bound, not a 35B/200B default.
4. Historical pytest/Ray residue on node1 was cleaned only after explicit user confirmation. No operating-system cache dropping or unrelated running training job was used to improve the result.

## Four-step measurements

All values are sampled whole-node `MemTotal - MemAvailable` envelopes, not model-weight measurements. Samples are not time-aligned across runs. The main optimized run is `q25-3b-nccl-ch1-kv64m-4step-v43`.

| Run | NCCL channels | KV per rank | Initial three-node used | Sum of per-node sampled peaks | Peak increment over initial |
|---|---:|---:|---:|---:|---:|
| v40 detailed baseline | default | 1 GiB | 30.051 GiB | 123.802 GiB | 93.751 GiB |
| v42 | 1 | 1 GiB | 30.069 GiB | 75.006 GiB | 44.937 GiB |
| v43 | 1 | 64 MiB | 30.056 GiB | **71.989 GiB** | **41.933 GiB** |

At equal 1 GiB KV, one-channel NCCL reduced the sampled whole-node peak sum by 48.796 GiB relative to v40. Reducing KV to 64 MiB then reduced it by another 3.017 GiB. The v43 steady last-20-sample median sum was 69.062 GiB.

Per-node v43 sampled peaks were 33.722 / 17.767 / 20.499 GiB. These include the pre-existing host environment. For historical context, the earlier shared-base v37 equal-KV sampled envelope was 125.008 GiB and the original three-replica envelope was 132.534 GiB; v43 is respectively 53.019 and 60.545 GiB lower. These remain sampled envelopes rather than synchronized benchmark maxima.

At the v43 peak samples, the three actor and three vLLM GPU-process readings summed to **13.742 GiB**. The single frozen BF16 base is 6.328 GiB, so the observed GPU-process sum is approximately **2.17× base weights**, including training activations, CUDA contexts, runtime buffers, and the 0.1875 GiB KV allocation. It is not a claim that every transient is strictly bounded by 2× weights. vLLM reported no second base allocation and `copied_base_bytes=0` on every rank.

The remaining task increment is mostly CPU framework/runtime memory: approximately 28 GiB of process PSS across actors, vLLM Worker/Server/EngineCore, Ray controllers, storage, and data processes, plus the GPU/runtime allocations above. These categories are disjoint from the 6.328 GiB base-weight figure and must not be compared as though RL training had no activations or orchestration processes.

## The original approximately 30 GiB host baseline

The v43 pre-start three-node baseline was 30.056 GiB:

| Component | Approximate memory |
|---|---:|
| node2 and node3 host OS/kernel/driver environment | 11.77 GiB |
| node1 outside-container OS, desktop, OpenCode, and services | 7.43 GiB |
| Two suspended pytest trees and their temporary Ray clusters | 7.31 GiB |
| Three old main-Ray TransferQueue/SimpleStorage actors | 1.35 GiB |
| Remaining node1 container and persistent Ray dashboard/GCS processes | 2.20 GiB |
| **Total** | **30.06 GiB** |

The explicitly identified stale groups accounted for 8.659 GiB PSS. After cleanup, measured node1 usage fell from 18.288 to 9.809 GiB, an actual reduction of 8.479 GiB. The new three-node baseline was approximately **21.55 GiB**. Thirty-seven remaining entries were verified zombies without RSS; they do not retain the reclaimed process memory.

File/page cache was not counted as non-reclaimable usage because `MemAvailable` already accounts for reclaimable cache. No cache-dropping operation was performed.

`q25-3b-nccl-ch1-kv64m-greedy-v44`, a shorter one-step greedy run after cleanup, measured a 61.620 GiB sampled peak sum from a 21.518 GiB initial baseline. This is supporting post-cleanup evidence, not a replacement for the four-step v43 measurement.

## Correctness and lifecycle checks

- v43 completed all four 768-token training steps with finite metrics and no error lines. Maximum reported actor reserved memory was 4.402 GiB; per-step rollout/train `log_ppl_diff_max` magnitudes were below 0.0063. Zero gradient norms on identical-reward groups are expected under GRPO and were not treated as failures.
- All three ranks repeatedly passed `MEGATRON_BASE_AUDIT_OK` before adapter removal and after adapter synchronization. No nonzero `copied_base_bytes` event was found.
- The 64 MiB KV allocation was accepted on all ranks and reported 5,456 tokens, exceeding the required 3,072.
- v44 greedy generation exactly matched the original loader, shared eager, and earlier shared PIECEWISE outputs for all three 64-token responses. The joined output SHA-256 for each run was `fc553ef13ad7a9c0ee7fe8c87d84709051e631764a7124dc9bba4b62bafc5689`. Consolidated 3B/27B precision data: `results/PRECISION_PARITY_3B_27B.md`.
- Hydra rendering confirmed 64 MiB KV, both NCCL channel limits set to 1, PIECEWISE, `megatron_ipc`, shared base enabled, and resume disabled. The launcher passed `bash -n` and has the same SHA-256 in the three node containers.
- Eleven focused CPU tests passed; output is in `results/focused-cpu-tests-after-v44.log`.

Raw and derived evidence:

- `logs/q25-3b-nccl-ch1-4step-v42.log`
- `logs/q25-3b-nccl-ch1-kv64m-4step-v43.log`
- `logs/q25-3b-nccl-ch1-kv64m-4step-v43.memory-detail.jsonl`
- `logs/q25-3b-nccl-ch1-kv64m-greedy-v44.log`
- `results/memory-reduction-v44-derived.json`
- `results/host-baseline-process-pss-after-v43.json`
- `results/host-baseline-cleanup-v44.json`
- `logs/host-baseline-after-cleanup.memory-detail.jsonl`

## Remaining gates

- FULL CUDA Graph numerical corruption remains unresolved; PIECEWISE or eager remains required.
- Shared-base automatic resume remains disabled until IPC rebinding into newly created vLLM processes is implemented and validated.
- One-channel NCCL performance and memory behavior on 35B/MoE are unknown. The 3B result is not a 200B capacity proof.
- The complete 35B FP8/MoE exporter, binder, training, checkpoint, and resume path must pass before attempting 200B. Future capacity calculations must use this reduced runtime baseline and separately account for larger activations and KV, rather than reusing the stale 125 GiB projection.
