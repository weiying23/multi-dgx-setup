"""In-place lossless FP8 compression of frozen MoE expert weights.

The official Qwen3.5 FP8 checkpoint stores every 128x128 block as
float8_e4m3fn * bf16 block scale.  BF16-DEQUANT is bitwise equal to the
dequantized product.  These kernels convert BF16 weight rows to the exact
same FP8 byte + scale representation inside the first half of the same BF16
row storage, and convert back losslessly.  No extra weight memory is used.
"""

import logging
import re
import time
from collections import defaultdict

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_EXPERT_RE = re.compile(
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_DENSE_TAIL_RE = re.compile(r"(layers\.\d+\..+\.weight)$")


@triton.jit
def _compress_rows_kernel(
    w_bf_ptr,
    w_fp8_ptr,
    s_ptr,
    R: tl.constexpr,
    NKB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per row over the packed [MATS*R, K] view.
    row = tl.program_id(0)
    mat = row // R
    local_row = row - mat * R
    offs = tl.arange(0, BLOCK)
    bf_base = w_bf_ptr + row.to(tl.int64) * NKB * BLOCK
    fp_base = w_fp8_ptr + row.to(tl.int64) * (2 * NKB * BLOCK)
    s_base = s_ptr + (mat * (R // BLOCK) + (local_row // BLOCK)).to(tl.int64) * NKB
    for bi in range(0, NKB):
        x = tl.load(bf_base + bi * BLOCK + offs).to(tl.float32)
        sc = tl.load(s_base + bi).to(tl.float32)
        q = (x / sc).to(tl.float8e4nv)
        tl.store(fp_base + bi * BLOCK + offs, q)
        tl.debug_barrier()


@triton.jit
def _decompress_rows_kernel(
    w_bf_ptr,
    w_fp8_ptr,
    s_ptr,
    R: tl.constexpr,
    NKB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    mat = row // R
    local_row = row - mat * R
    offs = tl.arange(0, BLOCK)
    # Underlying BF16 row is 2*K bytes; FP8 bytes occupy the first K bytes.
    bf_base = w_bf_ptr + row.to(tl.int64) * NKB * BLOCK
    fp_base = w_fp8_ptr + row.to(tl.int64) * (2 * NKB * BLOCK)
    s_base = s_ptr + (mat * (R // BLOCK) + (local_row // BLOCK)).to(tl.int64) * NKB
    for i in range(0, NKB):
        bi = NKB - 1 - i
        q = tl.load(fp_base + bi * BLOCK + offs).to(tl.float32)
        sc = tl.load(s_base + bi).to(tl.float32)
        x = (q * sc).to(tl.bfloat16)
        tl.store(bf_base + bi * BLOCK + offs, x)
        tl.debug_barrier()


def _parse(name):
    m = _EXPERT_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def _fp8_view_of_bf16(t: torch.Tensor) -> torch.Tensor:
    # [R, K] bf16 -> [R, 2K] fp8 over the exact same storage.
    return t.view(torch.uint8).view(torch.float8_e4m3fn)


class MoEWeightCompressor:
    """Toggle MoE expert weights between BF16 and exact in-place FP8 form."""

    def __init__(self, weights, scales_path: str = "/tmp/fp8_moe_scales.pt", enabled: bool = True):
        self.enabled = enabled
        self.compressed = False
        self.mats = []  # (label, bf16_view, fp8_view, scale_gpu, R, NKB, num_mats)
        self.dense_mats = []
        if not enabled:
            return
        t0 = time.time()
        raw_scales = torch.load(scales_path, map_location="cpu", weights_only=True)
        scale_by_key = {}
        dense_by_tail = {}
        for k, v in raw_scales.items():
            key = _parse(k)
            if key is not None:
                scale_by_key[key] = v
            elif ".mlp.experts." not in k:
                dm = _DENSE_TAIL_RE.search(k)
                if dm is not None:
                    dense_by_tail[dm.group(1)] = v
        del raw_scales

        # Collect per-layer expert views.
        entries = defaultdict(dict)  # layer -> {(expert, proj): (name, tensor)}
        for entry in weights:
            name, tensor = entry[0], entry[1]
            key = _parse(name)
            if key is None:
                dm = _DENSE_TAIL_RE.search(name)
                if dm is not None and dm.group(1) in dense_by_tail:
                    tail = dm.group(1)
                    dt = tensor.detach()
                    if dt.dtype != torch.bfloat16 or not dt.is_cuda:
                        raise RuntimeError(f"Unexpected dense base tensor: {name} dtype={dt.dtype} cuda={dt.is_cuda}")
                    if not dt.is_contiguous() or dt.ndim != 2:
                        raise RuntimeError(f"Unexpected dense base layout: {name} shape={tuple(dt.shape)}")
                    R, K = dt.shape
                    if R % 128 or K % 128:
                        raise RuntimeError(f"Unexpected dense shape {dt.shape} for {name}")
                    sc0 = dense_by_tail[tail]
                    if tuple(sc0.shape) != (R // 128, K // 128):
                        raise RuntimeError(f"Dense scale shape mismatch {name}: {tuple(sc0.shape)} vs {(R//128,K//128)}")
                    fp8_2d = _fp8_view_of_bf16(dt)
                    sc = sc0.to(device="cuda", dtype=torch.bfloat16).contiguous()
                    self.dense_mats.append((name, dt, dt, fp8_2d, sc, R, K // 128, 1))
                continue
            layer, expert, proj = key
            tensor = tensor.detach()
            if tensor.dtype != torch.bfloat16 or not tensor.is_cuda:
                raise RuntimeError(f"Unexpected MoE base tensor: {name} dtype={tensor.dtype} cuda={tensor.is_cuda}")
            if not tensor.is_contiguous():
                raise RuntimeError(f"MoE base tensor is not contiguous: {name}")
            entries[layer][(expert, proj)] = tensor

        if not entries:
            raise RuntimeError("No MoE expert weights matched for FP8 compression")

        layers = sorted(entries)
        # Build packed views: w13 = (gate,up) per expert contiguous in storage;
        # w2 = all down_proj per expert contiguous in storage.
        cuda_scales_flat = []
        cuda_scale_offsets = []
        pending = []
        n_total = 0
        for layer in layers:
            ed = entries[layer]
            experts = sorted({e for (e, _p) in ed})
            if experts != list(range(len(experts))):
                raise RuntimeError(f"Non-contiguous expert ids in layer {layer}: {experts[:4]}..")
            E = len(experts)
            for kind in ("w13", "w2"):
                if kind == "w13":
                    views = []
                    scales = []
                    for e in experts:
                        for proj in ("gate_proj", "up_proj"):
                            if (e, proj) not in ed:
                                raise RuntimeError(f"Missing {proj} expert {e} layer {layer}")
                            views.append(ed[(e, proj)])
                            skey = (layer, e, proj)
                            if skey not in scale_by_key:
                                raise RuntimeError(f"Missing official scale for {skey}")
                            scales.append(scale_by_key[skey])
                    first = views[0]
                    R, K = first.shape
                    if K % 128 or R % 128:
                        raise RuntimeError(f"Unexpected shape {first.shape} for {layer} {kind}")
                    stride_el = R * K
                    storage = first.untyped_storage()
                    base = first.storage_offset()
                    for i, v in enumerate(views):
                        if v.untyped_storage().data_ptr() != storage.data_ptr():
                            raise RuntimeError(f"Mixed storage in layer {layer} {kind}")
                        if v.shape != (R, K):
                            raise RuntimeError(f"Shape mismatch in layer {layer} {kind}: {v.shape}")
                        if v.storage_offset() != base + i * stride_el:
                            raise RuntimeError(
                                f"Non-contiguous packed storage layer {layer} {kind} idx {i}: "
                                f"{v.storage_offset()} vs {base + i * stride_el}"
                            )
                    packed = first.as_strided(
                        (len(views), R, K), (stride_el, K, 1), storage_offset=base
                    )
                    pack_scale = torch.stack(scales, dim=0).contiguous()  # [E*2, R/128, K/128]
                    num_mats = len(views)
                    if tuple(pack_scale.shape) != (num_mats, R // 128, K // 128):
                        raise RuntimeError(
                            f"Scale shape mismatch layer={layer} kind={kind}: "
                            f"{tuple(pack_scale.shape)} vs {(num_mats, R // 128, K // 128)}"
                        )
                else:
                    views = []
                    scales = []
                    for e in experts:
                        if (e, "down_proj") not in ed:
                            raise RuntimeError(f"Missing down_proj expert {e} layer {layer}")
                        views.append(ed[(e, "down_proj")])
                        skey = (layer, e, "down_proj")
                        if skey not in scale_by_key:
                            raise RuntimeError(f"Missing official scale for {skey}")
                        scales.append(scale_by_key[skey])
                    first = views[0]
                    R, K = first.shape
                    if K % 128 or R % 128:
                        raise RuntimeError(f"Unexpected shape {first.shape} for {layer} {kind}")
                    stride_el = R * K
                    storage = first.untyped_storage()
                    base = first.storage_offset()
                    for i, v in enumerate(views):
                        if v.untyped_storage().data_ptr() != storage.data_ptr():
                            raise RuntimeError(f"Mixed storage in layer {layer} {kind}")
                        if v.shape != (R, K):
                            raise RuntimeError(f"Shape mismatch in layer {layer} {kind}: {v.shape}")
                        if v.storage_offset() != base + i * stride_el:
                            raise RuntimeError(
                                f"Non-contiguous packed storage layer {layer} {kind} idx {i}: "
                                f"{v.storage_offset()} vs {base + i * stride_el}"
                            )
                    packed = first.as_strided(
                        (len(views), R, K), (stride_el, K, 1), storage_offset=base
                    )
                    pack_scale = torch.stack(scales, dim=0).contiguous()  # [E, R/128, K/128]
                    num_mats = len(views)
                    if tuple(pack_scale.shape) != (num_mats, R // 128, K // 128):
                        raise RuntimeError(
                            f"Scale shape mismatch layer={layer} kind={kind}: "
                            f"{tuple(pack_scale.shape)} vs {(num_mats, R // 128, K // 128)}"
                        )
                # Flatten matrix dims into rows, but keep R/NKB metadata.
                packed_2d = packed.view(num_mats * R, K)
                fp8_2d = _fp8_view_of_bf16(packed_2d)
                cuda_scale_offsets.append(n_total)
                cuda_scales_flat.append(pack_scale.reshape(-1))
                n_total += pack_scale.numel()
                pending.append((f"L{layer}.{kind}", packed, packed_2d, fp8_2d, R, K // 128, num_mats))

        if pending:
            flat = torch.cat(cuda_scales_flat).to(device="cuda", dtype=torch.bfloat16)
            for idx, (label, packed, packed_2d, fp8_2d, R, nkb, num_mats) in enumerate(pending):
                off = cuda_scale_offsets[idx]
                n = num_mats * (R // 128) * nkb
                sc = flat[off : off + n].view(num_mats, R // 128, nkb)
                self.mats.append((label, packed, packed_2d, fp8_2d, sc, R, nkb, num_mats))
        torch.cuda.synchronize()
        self.total_bytes = sum(m[1].numel() * 2 for m in self.mats) + sum(m[1].numel() * 2 for m in self.dense_mats)
        self.num_weights = sum(len(entries[l]) for l in layers)
        self.num_dense_weights = len(self.dense_mats)
        logger.info(
            "MoE+dense FP8 inplace compressor ready: moe_weights=%d layers=%d moe_mats=%d dense_weights=%d bf16_GiB=%.2f init=%.2fs",
            self.num_weights,
            len(layers),
            len(self.mats),
            self.num_dense_weights,
            self.total_bytes / (1024**3),
            time.time() - t0,
        )

    def compress(self):
        if not self.enabled or self.compressed:
            return 0.0
        t0 = time.time()
        for _label, _packed, packed_2d, fp8_2d, sc, R, nkb, num_mats in (self.mats + self.dense_mats):
            rows = num_mats * R
            _compress_rows_kernel[(rows,)](
                packed_2d,
                fp8_2d,
                sc,
                R=R,
                NKB=nkb,
                BLOCK=128,
                num_warps=4,
            )
        torch.cuda.synchronize()
        self.compressed = True
        dt = time.time() - t0
        logger.info("MoE+dense FP8 compressed inplace: moe=%d dense=%d bf16_GiB=%.2f time=%.3fs", len(self.mats), len(self.dense_mats), self.total_bytes / (1024**3), dt)
        return dt

    def decompress(self):
        if not self.enabled or not self.compressed:
            return 0.0
        t0 = time.time()
        for _label, _packed, packed_2d, fp8_2d, sc, R, nkb, num_mats in (self.mats + self.dense_mats):
            rows = num_mats * R
            _decompress_rows_kernel[(rows,)](
                packed_2d,
                fp8_2d,
                sc,
                R=R,
                NKB=nkb,
                BLOCK=128,
                num_warps=4,
            )
        torch.cuda.synchronize()
        self.compressed = False
        dt = time.time() - t0
        logger.info("MoE+dense FP8 decompressed inplace: moe=%d dense=%d bf16_GiB=%.2f time=%.3fs", len(self.mats), len(self.dense_mats), self.total_bytes / (1024**3), dt)
        return dt
