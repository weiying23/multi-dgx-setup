#!/usr/bin/env python3
"""Isolated FP8 -> BF16 dequantizer for Qwen3.5-122B-A10B-FP8.

This is the 122B-specific bring-up script. It deliberately does NOT modify the
existing 27B dequantizer or output directories.

Source:  /opt/models/Qwen3.5-122B-A10B-FP8
Output:  /opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT (must not already exist)

The source checkpoint has 39 shards, 38,717 non-scale tensors (of which 37,939
are FP8 weights with BF16 ``weight_scale_inv`` 128x128 block scales) and 37,939
scale companions. Megatron-Bridge's own dequantize_fp8_scale_inv is reused so
numerics match the Bridge FP8 actor path. A new BF16 index is generated that
contains only dequantized tensors (no *weight_scale_inv entries).
"""
import argparse
import collections
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/workspace/learning/Megatron-Bridge/src")
from megatron.bridge.models.conversion.quantization_utils import (  # noqa: E402
    dequantize_fp8_scale_inv,
    is_fp8_tensor,
)

SRC_DEFAULT = "/opt/models/Qwen3.5-122B-A10B-FP8"
DST_DEFAULT = "/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT"
RESULT_DIR_DEFAULT = "/workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218"
REF_BF16_CONFIG_DEFAULT = "/workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/bf16_config.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}", flush=True)


def deep_diff(a, b, path=""):
    """Return list of differences between two JSON-like objects."""
    diffs = []
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                diffs.append(f"{path}/{k}: only in reference ({b[k]!r})")
            elif k not in b:
                diffs.append(f"{path}/{k}: only in candidate ({a[k]!r})")
            else:
                diffs.extend(deep_diff(a[k], b[k], f"{path}/{k}"))
    elif isinstance(a, list):
        if a != b:
            diffs.append(f"{path}: list mismatch ({a!r} != {b!r})")
    elif a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--dst", default=DST_DEFAULT)
    ap.add_argument("--result-dir", default=RESULT_DIR_DEFAULT)
    ap.add_argument("--reference-bf16-config", default=REF_BF16_CONFIG_DEFAULT)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / "dequant_qwen35_122b.log"

    def flog(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    # Never overwrite an existing model directory.
    if dst.exists():
        flog(f"ERROR destination already exists: {dst}; refusing to overwrite")
        return 2

    torch.set_num_threads(args.threads)
    cfg = json.loads((src / "config.json").read_text())
    quant = cfg.get("quantization_config")
    if not quant or quant.get("quant_method") != "fp8":
        flog(f"ERROR unexpected quantization_config: {quant}")
        return 3
    block_size = tuple(int(x) for x in quant["weight_block_size"])
    flog(f"START src={src} dst={dst} block_size={block_size} threads={args.threads}")

    # Compare source config (minus quantization) to official BF16 config if available.
    ref_cfg_path = Path(args.reference_bf16_config)
    if ref_cfg_path.exists():
        ref_cfg = json.loads(ref_cfg_path.read_text())
        cfg_noq = dict(cfg)
        cfg_noq.pop("quantization_config", None)
        diffs = deep_diff(cfg_noq, ref_cfg)
        if diffs:
            flog(f"ERROR config mismatch vs official BF16 config: {diffs[:10]}")
            return 4
        flog("config check: FP8 config minus quantization_config is identical to official BF16 config")

    staging = dst.parent / f".{dst.name}.staging-{int(time.time())}"
    if staging.exists():
        flog(f"ERROR staging exists: {staging}")
        return 2
    staging.mkdir(parents=True)
    flog(f"staging={staging}")

    t_all = time.time()
    try:
        # Copy non-weight metadata (skip cache/logs and safetensors).
        copied_small = []
        for item in sorted(src.iterdir()):
            if item.is_dir():
                continue
            if item.suffix == ".safetensors":
                continue
            if item.name in {"download.log", "config.json", "model.safetensors.index.json"}:
                continue
            if item.name.startswith(".corrupt") or item.name.endswith(".part"):
                continue
            shutil.copy2(item, staging / item.name)
            copied_small.append(item.name)
        flog(f"copied metadata files: {copied_small}")

        # Write cleaned BF16 config. Fields mirror the existing validated 27B
        # dequant convention plus the official BF16 config content.
        out_cfg = json.loads((src / "config.json").read_text())
        out_cfg.pop("quantization_config", None)
        out_cfg["dtype"] = "bfloat16"
        out_cfg["torch_dtype"] = "bfloat16"
        (staging / "config.json").write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n")
        flog("wrote config.json (quantization_config removed; dtype/torch_dtype=bfloat16)")

        shards = sorted(src.glob("*.safetensors"))
        if len(shards) != 39:
            raise RuntimeError(f"expected 39 safetensors shards, found {len(shards)}")
        source_index = json.loads((src / "model.safetensors.index.json").read_text())
        source_wm = source_index["weight_map"]

        out_weight_map = {}
        input_dtype_hist = collections.Counter()
        output_dtype_hist = collections.Counter()
        fp8_count = 0
        scale_count_dropped = 0
        non_fp8_float_count = 0
        non_fp8_other_count = 0
        total_tensor_bytes = 0
        shard_stats = []

        for si, shard in enumerate(shards, 1):
            t0 = time.time()
            state = load_file(str(shard))
            t1 = time.time()
            out_state = {}
            local_fp8 = 0
            local_dropped_scales = 0
            for name, tensor in state.items():
                input_dtype_hist[str(tensor.dtype)] += 1
                if name.endswith("weight_scale_inv"):
                    scale_count_dropped += 1
                    local_dropped_scales += 1
                    continue
                if is_fp8_tensor(tensor):
                    scale = state.get(name + "_scale_inv")
                    if scale is None:
                        raise ValueError(f"{shard.name}:{name} is FP8 but has no scale companion")
                    out = dequantize_fp8_scale_inv(
                        tensor, scale, block_size=block_size, name=name
                    ).to(torch.bfloat16)
                    out_state[name] = out
                    fp8_count += 1
                    local_fp8 += 1
                elif tensor.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    out_state[name] = tensor.to(torch.bfloat16)
                    non_fp8_float_count += 1
                else:
                    out_state[name] = tensor
                    non_fp8_other_count += 1
            # Ensure no scale companion for a non-FP8 tensor is silently orphaned.
            for name in state:
                if name.endswith("weight_scale_inv"):
                    base = name[: -len("_scale_inv")]
                    if base not in state:
                        raise ValueError(f"{shard.name}: orphaned scale key {name}")
            t2 = time.time()
            out_path = staging / shard.name
            save_file(out_state, str(out_path))
            t3 = time.time()
            for name, tensor in out_state.items():
                if name in out_weight_map:
                    raise ValueError(f"duplicate tensor key across shards: {name}")
                out_weight_map[name] = shard.name
                output_dtype_hist[str(tensor.dtype)] += 1
                total_tensor_bytes += tensor.numel() * tensor.element_size()
            shard_stats.append(
                {
                    "shard": shard.name,
                    "keys_in": len(state),
                    "keys_out": len(out_state),
                    "fp8_dequant": local_fp8,
                    "scales_dropped": local_dropped_scales,
                    "load_s": round(t1 - t0, 3),
                    "dequant_s": round(t2 - t1, 3),
                    "save_s": round(t3 - t2, 3),
                    "out_bytes": out_path.stat().st_size,
                }
            )
            flog(
                f"shard {si:02d}/39 {shard.name}: in={len(state)} out={len(out_state)} "
                f"fp8={local_fp8} scales_dropped={local_dropped_scales} "
                f"load={t1-t0:.2f}s dequant={t2-t1:.2f}s save={t3-t2:.2f}s "
                f"out_bytes={out_path.stat().st_size}"
            )
            del state
            del out_state
            gc.collect()

        if any("float8" in d or "uint8" in d for d in output_dtype_hist):
            raise RuntimeError(f"FP8 leftovers in output: {dict(output_dtype_hist)}")
        if scale_count_dropped != sum(1 for k in source_wm if k.endswith("weight_scale_inv")):
            raise RuntimeError("dropped scale count does not match source index scale count")
        src_non_scale = {k for k in source_wm if not k.endswith("weight_scale_inv")}
        if set(out_weight_map) != src_non_scale:
            missing = sorted(src_non_scale - set(out_weight_map))[:5]
            extra = sorted(set(out_weight_map) - src_non_scale)[:5]
            raise RuntimeError(f"weight map mismatch missing={missing} extra={extra}")
        for k, shard in source_wm.items():
            if k.endswith("weight_scale_inv"):
                continue
            if out_weight_map.get(k) != shard:
                raise RuntimeError(f"shard mapping changed for {k}: {out_weight_map.get(k)} != {shard}")
        if any(k.endswith("weight_scale_inv") for k in out_weight_map):
            raise RuntimeError("scale key leaked into output weight map")

        ordered_wm = {k: out_weight_map[k] for k in sorted(out_weight_map)}
        out_index = {
            "metadata": {"total_size": total_tensor_bytes},
            "weight_map": ordered_wm,
        }
        (staging / "model.safetensors.index.json").write_text(
            json.dumps(out_index, ensure_ascii=False, separators=(",", ":")) + "\n"
        )

        # Basic structural validation of staged directory.
        small_files = sorted(p.name for p in staging.iterdir() if p.is_file() and p.suffix != ".safetensors")
        out_shards = sorted(staging.glob("*.safetensors"))
        out_bytes = sum(p.stat().st_size for p in out_shards)
        if len(out_shards) != 39:
            raise RuntimeError(f"expected 39 output shards, found {len(out_shards)}")
        if "config.json" not in small_files or "model.safetensors.index.json" not in small_files:
            raise RuntimeError("missing config/index in staging")
        cfg_check = json.loads((staging / "config.json").read_text())
        if "quantization_config" in cfg_check:
            raise RuntimeError("quantization_config still present in output config")

        # Atomic publish of fully written staging directory.
        os.rename(staging, dst)
        elapsed = time.time() - t_all
        report = {
            "src": str(src),
            "dst": str(dst),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_s": round(elapsed, 2),
            "shards": len(out_shards),
            "small_files": small_files,
            "input_dtype_hist": dict(input_dtype_hist),
            "output_dtype_hist": dict(output_dtype_hist),
            "fp8_weights_dequantized": fp8_count,
            "scale_keys_dropped": scale_count_dropped,
            "non_fp8_float_to_bf16": non_fp8_float_count,
            "non_fp8_other_preserved": non_fp8_other_count,
            "weight_map_keys": len(ordered_wm),
            "total_tensor_bytes": total_tensor_bytes,
            "output_safetensors_bytes": out_bytes,
            "block_size": list(block_size),
            "reference_bf16_config_checked": ref_cfg_path.exists(),
            "shard_stats": shard_stats,
        }
        (result_dir / "dequant_report.json").write_text(json.dumps(report, indent=2) + "\n")
        flog(
            f"DONE dst={dst} elapsed={elapsed:.1f}s shards={len(out_shards)} "
            f"keys={len(ordered_wm)} fp8_dequant={fp8_count} scales_dropped={scale_count_dropped} "
            f"out_dtype={dict(output_dtype_hist)} total_tensor_bytes={total_tensor_bytes} "
            f"output_safetensors_bytes={out_bytes}"
        )
        (result_dir / "dequant.exit-code").write_text("0\n")
        return 0
    except Exception as e:
        flog(f"FAILED: {type(e).__name__}: {e}")
        # leave staging dir in place for diagnosis, never publish partial dst
        (result_dir / "dequant.exit-code").write_text("1\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
