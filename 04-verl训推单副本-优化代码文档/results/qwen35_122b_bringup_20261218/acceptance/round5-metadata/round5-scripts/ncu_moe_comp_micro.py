import json, sys
import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel,
)
route_file = sys.argv[1]
E, I, H, topk, M = 256, 1024, 3072, 8, 9
torch.manual_seed(0)
dev = "cuda"
def make_compressed(E, N, K):
    raw = torch.empty((E, N, 2 * K), dtype=torch.uint8, device=dev)
    raw[..., :K].random_(1, 120)
    raw[..., K:].zero_()
    scale = torch.ones((E, N // 128, K // 128), dtype=torch.bfloat16, device=dev)
    return raw.view(torch.bfloat16), scale
w1_c, s1 = make_compressed(E, 2 * I, H)
w2_c, s2 = make_compressed(E, H, I)
recs = [json.loads(l) for l in open(route_file) if l.strip()][:2]
assert M == 9 and topk == 8
base_cfg = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_warps": 4, "num_stages": 4}
routes = []
with torch.inference_mode():
    for r in recs:
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
        g = torch.rand((M, E), dtype=torch.float32, device=dev)
        tw = torch.topk(g, topk, dim=-1).values
        tw = (tw / tw.sum(dim=-1, keepdim=True)).contiguous()
        ids = torch.tensor(r["topk"], dtype=torch.int32, device=dev)
        sids, eids, npost = _prepare_expert_assignment(
            ids, base_cfg, M, topk, E, None,
            use_int8_w8a16=False, use_int4_w4a16=False,
            block_shape=None, ignore_invalid_experts=True,
        )
        routes.append((x, tw, sids, eids, npost))
torch.cuda.synchronize()
def run_one(idx):
    x, tw, sids, eids, npost = routes[idx]
    c1 = torch.empty((M, topk, 2 * I), dtype=torch.bfloat16, device=dev)
    c2 = torch.randn((M * topk, I), dtype=torch.bfloat16, device=dev)
    c3 = torch.empty((M, topk, H), dtype=torch.bfloat16, device=dev)
    invoke_fused_moe_triton_kernel(
        x, w1_c, c1, None, None, None, sids, eids, npost, False, topk, base_cfg,
        compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
        block_shape=None, B_bias=None, B_comp_scale=s1,
    )
    invoke_fused_moe_triton_kernel(
        c2, w2_c, c3, None, None, tw, sids, eids, npost, True, 1, base_cfg,
        compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
        block_shape=None, B_bias=None, B_comp_scale=s2,
    )
with torch.inference_mode():
    for idx in range(len(routes)):
        # active experts count
        act = len(set(int(v) for row in recs[idx]["topk"] for v in row))
        print("WARMUP route", idx, "active_experts", act, flush=True)
        run_one(idx)
    torch.cuda.synchronize()
    for idx in range(len(routes)):
        print("TARGET route", idx, "w1_then_w2", flush=True)
        run_one(idx)
    torch.cuda.synchronize()
