# Qwen3.5-122B-A10B bring-up preflight (2026-12-18)

- HF repo: `Qwen/Qwen3.5-122B-A10B` (BF16) sha `dc4d348443bc740c68e2d77492492c11606384d5`
- FP8 repo downloaded first: `Qwen/Qwen3.5-122B-A10B-FP8` sha `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`, ~127.2GB
- Architecture: `Qwen3_5MoeForConditionalGeneration` (VLM wrapper), model_type `qwen3_5_moe`
- Language: 122B total / 10B active, 48 layers = 12 x (3 GDN + 1 gated attention), 256 experts top-8 + 1 shared, hidden 3072, 32 Q/2 KV heads, head_dim 256, vocab 248320, MTP 1 layer
- Vision: 27-layer encoder, hidden 1152
- Context: 262144 native, extensible ~1M
- License: Apache-2.0
- Existing verified 27B: `Qwen3_5ForConditionalGeneration` (VLM wrapper), GDN + zero-centered norm, shared-base IPC, frozen unmerged LoRA, MTP off.
- Key unknowns: MoE exporter/binder in shared-base IPC, MoE LoRA adapter sync to vLLM, PP3 16/16/16 + EP1, attention geometry, MTP off with MoE.
