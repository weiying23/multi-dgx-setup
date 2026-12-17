#!/usr/bin/env python3
"""Deterministically dequantize the FP8 checkpoint to one BF16 HF directory.

The checkpoint stores 407 float8_e4m3 weights with ``weight_scale_inv``
companions (128x128 blocks). This script reuses Megatron-Bridge's own
``dequantize_fp8_scale_inv`` so the resulting BF16 values are bit-identical
to what the Bridge actor path produces when it loads the FP8 checkpoint.
Both the native vLLM arm and the Megatron/IPC shared-base arm load the SAME
output directory, so weight numerics are identical by construction.
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/workspace/learning/Megatron-Bridge/src")
from megatron.bridge.models.conversion.quantization_utils import (  # noqa: E402
    dequantize_fp8_scale_inv,
    is_fp8_tensor,
)

SRC = Path("/opt/models/Qwen3.8-27B-FP8")
DST = Path("/opt/models/Qwen3.8-27B-BF16-DEQUANT")


def block_size_from_config() -> tuple[int, int]:
    cfg = json.loads((SRC / "config.json").read_text())
    rows, cols = cfg["quantization_config"]["weight_block_size"]
    return int(rows), int(cols)


def main() -> None:
    block_size = block_size_from_config()
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    for item in SRC.iterdir():
        if item.suffix == ".safetensors":
            continue
        if item.is_dir():
            shutil.copytree(item, DST / item.name)
        else:
            shutil.copy2(item, DST / item.name)

    dtype_hist: Counter[str] = Counter()
    for shard in sorted(SRC.glob("*.safetensors")):
        state = load_file(str(shard))
        out_state = {}
        for name, tensor in state.items():
            if name.endswith("weight_scale_inv"):
                continue  # unquantized output must carry no scale keys
            if is_fp8_tensor(tensor):
                scale = state.get(name + "_scale_inv")
                if scale is None:
                    raise ValueError(f"{shard.name}:{name} is FP8 but has no scale companion")
                out_state[name] = dequantize_fp8_scale_inv(
                    tensor, scale, block_size=block_size, name=name
                ).to(torch.bfloat16)
            elif tensor.dtype in (torch.float32, torch.bfloat16, torch.float16):
                out_state[name] = tensor.to(torch.bfloat16)
            else:
                out_state[name] = tensor
        for tensor in out_state.values():
            dtype_hist[str(tensor.dtype)] += 1
        save_file(out_state, str(DST / shard.name))

    if any("float8" in dtype or "uint8" in dtype for dtype in dtype_hist):
        raise ValueError(f"FP8 leftovers in output: {dict(dtype_hist)}")

    cfg = json.loads((DST / "config.json").read_text())
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "bfloat16"
    cfg["torch_dtype"] = "bfloat16"
    (DST / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {DST}: dtype histogram {dict(dtype_hist)}", flush=True)


if __name__ == "__main__":
    main()
