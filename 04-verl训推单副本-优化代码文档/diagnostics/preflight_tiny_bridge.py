#!/usr/bin/env python3
"""Tiny Qwen3.5 MoE bring-up preflight: Bridge model -> consolidation -> IPC bind.

Runs in a single container process (1 GPU visible) with a synthetic tiny
Qwen3.5-MoE HF directory. It never touches the real 122B checkpoint.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import traceback

import torch

os.environ.setdefault("VERL_QKV_STORAGE_LAYOUT", "projection_contiguous")

TINY_DIR = pathlib.Path(os.environ.get("TINY_HF_DIR", "/tmp/qwen35_tiny_vllm"))
OFFICIAL_DIR = pathlib.Path("/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT")


def prepare_tiny_hf():
    TINY_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((TINY_DIR / "config.json").read_text()) if (TINY_DIR / "config.json").exists() else None
    if config is None:
        config = json.loads((OFFICIAL_DIR / "config.json").read_text())
        text = config["text_config"]
        text.update(
            num_hidden_layers=8,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
            hidden_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            mtp_num_hidden_layers=0,
            max_position_embeddings=2048,
            vocab_size=1024,
            rope_parameters={**text["rope_parameters"], "mrope_section": [1, 1, 2]},
        )
        vision = config["vision_config"]
        vision.update(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=256)
        config["tie_word_embeddings"] = False
        (TINY_DIR / "config.json").write_text(json.dumps(config, indent=2))
    for src in OFFICIAL_DIR.iterdir():
        if src.suffix == ".safetensors" or src.name in {"config.json", "README.md", "LICENSE"}:
            continue
        if src.is_file() and not (TINY_DIR / src.name).exists():
            shutil.copy2(src, TINY_DIR / src.name)
    from safetensors.torch import save_file

    if not (TINY_DIR / "model.safetensors").exists():
        save_file({"placeholder": torch.zeros(1, dtype=torch.bfloat16)}, str(TINY_DIR / "model.safetensors"))


def main():
    torch.cuda.set_device(0)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29631")
    prepare_tiny_hf()

    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state

    print("TINY_DIR", TINY_DIR)
    bridge = AutoBridge.from_hf_pretrained(str(TINY_DIR), trust_remote_code=False)
    provider = bridge.to_megatron_provider(load_weights=False)
    print("provider", type(provider).__name__, "num_layers", provider.num_layers, "mtp", getattr(provider, "mtp_num_layers", None))
    overrides = dict(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        sequence_parallel=False,
        variable_seq_lengths=True,
        attention_backend="unfused",
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none",
        pipeline_model_parallel_layout="Et*8L",
        freeze_language_model=True,
        freeze_vision_model=True,
        freeze_vision_projection=True,
        mtp_num_layers=None,
    )
    provider.apply_overrides_and_finalize(dtype=torch.bfloat16, overrides=overrides)
    print("finalized", type(provider).__name__, "layout", provider.pipeline_model_parallel_layout)

    from verl.workers.engine.megatron.utils.moe_storage import consolidate_moe_expert_storage

    def pre_wrap(models):
        # Freeze all params like PEFT freeze_language_model would, before DDP.
        for chunk in models:
            for p in chunk.parameters():
                p.requires_grad_(False)
        consolidate_moe_expert_storage(models)
        return models

    provider.register_pre_wrap_hook(pre_wrap)
    models = provider.provide_distributed_model(
        wrap_with_ddp=False,
        ddp_config=None,
        fp16=False,
        bf16=True,
        use_megatron_fsdp=False,
    )
    print("models", len(models), type(models[0]))
    named = list(models[0].named_parameters(remove_duplicate=False))
    interesting = [
        (n, tuple(p.shape), str(p.dtype), p.requires_grad, p.data_ptr(), p.untyped_storage().data_ptr(), p.storage_offset())
        for n, p in named
        if any(k in n for k in ["mlp.experts", "mlp.router", "shared_experts", "layers.0.self_attention", "layers.3.self_attention"])
    ]
    for row in interesting[:80]:
        print("PARAM", row)

    # Verify grouped expert storage.
    for module_name, module in models[0].named_modules():
        if not any(module_name.endswith(s) for s in (".mlp.experts.linear_fc1", ".mlp.experts.linear_fc2")):
            continue
        ps = [(n, p) for n, p in module.named_parameters(recurse=False)]
        weights = sorted([(int(n[6:]), p) for n, p in ps if n.startswith("weight")])
        if len(weights) > 1:
            ptrs = {p.untyped_storage().data_ptr() for _, p in weights}
            print("GROUPED", module_name, "experts", len(weights), "storages", len(ptrs), "shape", tuple(weights[0][1].shape), "offset0", weights[0][1].storage_offset(), "offset1", weights[1][1].storage_offset())

    # collect_pp_base from the Megatron model.
    from verl.workers.engine.megatron.utils.base_share import collect_pp_base

    weights = collect_pp_base(bridge, models)
    print("COLLECT count", len(weights))
    names = [w[0] for w in weights]
    print("COLLECT experts", sum(".mlp.experts." in n for n in names))
    for pat in [
        "language_model.layers.0.mlp.experts.0.gate_proj",
        "language_model.layers.0.mlp.experts.0.up_proj",
        "language_model.layers.0.mlp.experts.0.down_proj",
        "language_model.layers.0.mlp.router.weight",
        "language_model.layers.0.mlp.shared_experts.weight",
        "language_model.layers.0.linear_attention",
        "language_model.layers.0.mlp.gate",
        "vision_model",
    ]:
        hits = [n for n in names if pat in n]
        print("PAT", pat, "hits", len(hits), "sample", hits[:3])
    # Show canonical expert names from collected weights.
    expert_names = [n for n in names if ".mlp.experts.0." in n]
    print("EXPERT0 NAMES", expert_names[:20])
    print("ALL first 30", names[:30])

    # Build vLLM tiny meta model and bind via in-process payload round trip.
    from vllm.config import LoadConfig, ModelConfig, VllmConfig
    from vllm.config.vllm import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    # Clean up megatron distributed before vLLM init? Both in same proc; destroy first.
    torch.distributed.destroy_process_group()
    if parallel_state.is_initialized():
        parallel_state.destroy_model_parallel()
    torch.cuda.empty_cache()
    os.environ["MASTER_PORT"] = "29632"

    mc = ModelConfig(model=str(TINY_DIR), dtype="bfloat16", trust_remote_code=False, skip_tokenizer_init=True, max_model_len=2048)
    from vllm.config.kernel import KernelConfig
    from vllm.config.lora import LoRAConfig
    lora_cfg = LoRAConfig(max_lora_rank=8, max_loras=1, lora_dtype="auto")
    vc = VllmConfig(
        model_config=mc,
        load_config=LoadConfig(load_format="dummy"),
        kernel_config=KernelConfig(moe_backend="triton"),
        lora_config=lora_cfg,
    )
    with set_current_vllm_config(vc):
        init_distributed_environment(world_size=1, rank=0, distributed_init_method="tcp://127.0.0.1:29632", local_rank=0, backend="nccl")
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        from vllm.model_executor.layers.fusion import mm_input_norm
        from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
        from verl.workers.rollout.vllm.utils.zero_centered_norm import patch_zero_centered_rms_norm_gated
        from vllm.utils.torch_utils import set_default_torch_dtype

        patch_zero_centered_rms_norm_gated()
        # tiny vision input norm creation needs processor; uses fixed config from model_config
        with set_default_torch_dtype(mc.dtype):
            with torch.device("meta"):
                vmodel = Qwen3_5MoeForConditionalGeneration(vllm_config=vc, prefix="model")
        print("VLLM params", len(list(vmodel.named_parameters(remove_duplicate=False))), "meta buffers", sum(b.is_meta for b in vmodel.buffers()))
        # Bind
        from verl.workers.rollout.vllm.utils.megatron_ipc_common import (
            bind_meta_base,
            build_ipc_payload,
            copied_base_bytes,
            restore_ipc_payload,
        )
        payload = build_ipc_payload(weights, lambda t: t)
        restored, retained = restore_ipc_payload(payload, lambda h, i: h, torch.cuda.current_device())
        stats = bind_meta_base(vmodel, restored)
        print("BIND stats", {k: v for k, v in stats.items() if k not in ("names", "retained")})
        vmodel._megatron_base_ipc_refs = retained + stats.pop("retained")
        # Materialize runtime buffers like loader.
        from verl.workers.rollout.vllm.utils.megatron_ipc_loader import _materialize_runtime_buffers

        _materialize_runtime_buffers(vmodel, torch.device("cuda"), mc)
        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        before = {
            n: (p.data_ptr(), p.untyped_storage().data_ptr(), tuple(p.shape), p.stride(), p.storage_offset(), p._version)
            for n, p in vmodel.named_parameters(remove_duplicate=False)
        }
        process_weights_after_loading(vmodel, mc, torch.device("cuda"))
        replaced = {}
        for n, p in vmodel.named_parameters(remove_duplicate=False):
            now = (p.data_ptr(), p.untyped_storage().data_ptr(), tuple(p.shape), p.stride(), p.storage_offset(), p._version)
            if now != before[n]:
                diffs = [i for i, (a, b) in enumerate(zip(before[n], now)) if a != b]
                replaced[n] = (diffs, before[n], now)
        print("POST_LOAD replaced", list(replaced)[:4], "count", len(replaced), "detail", next(iter(replaced.items()), None))
        print("NONFINITE", [n for n, p in vmodel.named_parameters(remove_duplicate=False) if not torch.isfinite(p).all().item()][:10])
        print("COPIED", copied_base_bytes(vmodel, vmodel._megatron_base_ipc_refs))
        audit_before_lora = {
            n: (p.data_ptr(), p.untyped_storage().data_ptr(), tuple(p.shape), p.stride(), p.storage_offset(), p._version)
            for n, p in vmodel.named_parameters(remove_duplicate=False)
        }
        # LoRA wrapping: mimic vLLM LoRA manager creation after loading.
        from vllm.lora.model_manager import LoRAModelManager
        lora_manager = LoRAModelManager(
            vmodel,
            max_num_seqs=1,
            max_num_batched_tokens=1024,
            vocab_size=mc.hf_text_config.vocab_size,
            lora_config=lora_cfg,
            device=torch.device("cuda"),
            vllm_config=vc,
        )
        lora_types = {}
        for n, m in vmodel.named_modules():
            lora_types[type(m).__name__] = lora_types.get(type(m).__name__, 0) + 1
        print("LORA manager modules", len(lora_manager.modules), "types", {k: v for k, v in lora_types.items() if "LoRA" in k})
        audit_after_lora = {
            n.replace(".base_layer", ""): (p.data_ptr(), p.untyped_storage().data_ptr(), tuple(p.shape), p.stride(), p.storage_offset(), p._version)
            for n, p in vmodel.named_parameters(remove_duplicate=False)
        }
        changed_after_lora = [n for n, v in audit_after_lora.items() if audit_before_lora.get(n) != v]
        print("LORA changed_base", changed_after_lora[:10], "count", len(changed_after_lora))
        print("LORA copied", copied_base_bytes(vmodel, vmodel._megatron_base_ipc_refs))
        lora_tensor_bytes = 0
        lora_param_counts = 0
        for module in lora_manager.modules.values():
            for key in ("w13_lora_a_stacked", "w13_lora_b_stacked", "w2_lora_a_stacked", "w2_lora_b_stacked"):
                for t in getattr(module, key, ()):
                    lora_tensor_bytes += t.numel() * t.element_size()
        print("LORA moe_buffer_bytes", lora_tensor_bytes, "torch_allocated", torch.cuda.memory_allocated() // (1024 * 1024))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
