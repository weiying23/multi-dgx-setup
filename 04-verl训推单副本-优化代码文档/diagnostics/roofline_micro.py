"""Hardware roofline microbenchmark (bf16). Run inside the container of one node while the node is idle:
  python roofline_micro.py <label> <out.json>
Measures, on the default accelerator:
  1. read bandwidth: time of x.sum() over 1/2/4 GiB tensors (pure read, negligible write)
  2. dense GEMM peak: square bf16 matmul 4096^3 and 8192^3
  3. weight-stationary GEMV/GEMM: one [4096, 4096] weight read against M = 1, 4, 16, 32, 64, 128 rows
     (M = 1 is the decode shape; larger M amortise the same weight bytes over more tokens)
  4. training shape: [1536, 4096] x [4096, 4096] forward only
Each result reports the achieved GB/s and TFLOP/s so it can be placed on the roofline.
"""

import json
import sys
import time

import torch

dev = "cuda"
label, out = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
res = {"label": label, "device": torch.cuda.get_device_name(0), "bf16": True}


def timed(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


# 1. read bandwidth
rb = []
for gib in (1, 2, 4):
    n = gib * (1 << 30) // 2
    x = torch.empty(n, dtype=torch.bfloat16, device=dev).normal_()
    t = timed(lambda: x.sum(dim=0), 10)
    rb.append({"gib": gib, "seconds": t, "gb_per_s": gib / t})
    del x
    torch.cuda.empty_cache()
res["read_bandwidth"] = rb
peak_bw = max(r["gb_per_s"] for r in rb)

# 2. dense GEMM peak
gm = []
for n in (4096, 8192):
    a = torch.randn(n, n, dtype=torch.bfloat16, device=dev)
    b = torch.randn(n, n, dtype=torch.bfloat16, device=dev)
    t = timed(lambda: a @ b, 10)
    gm.append({"n": n, "seconds": t, "tflops": 2 * n**3 / t / 1e12})
    del a, b
    torch.cuda.empty_cache()
res["dense_gemm"] = gm
peak_flops = max(g["tflops"] for g in gm) * 1e12

# 3. one weight read against M rows
N = K = 4096
w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
wbytes = N * K * 2
ws = []
for m in (1, 4, 16, 32, 64, 128, 256):
    x = torch.randn(m, K, dtype=torch.bfloat16, device=dev)
    t = timed(lambda: x @ w.t(), 30)
    ws.append({"m": m, "seconds": t, "gb_per_s": wbytes / t / 1e9, "tflops": 2 * m * N * K / t / 1e12,
               "tokens_per_s_per_weight": m / t})
    del x
res["weight_stationary_4096"] = ws
del w
torch.cuda.empty_cache()

# 4. training shape, forward only
a = torch.randn(1536, 4096, dtype=torch.bfloat16, device=dev)
b = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
t = timed(lambda: a @ b, 20)
res["train_fwd_1536x4096x4096"] = {"seconds": t, "tflops": 2 * 1536 * 4096 * 4096 / t / 1e12,
                                   "gb_per_s": (4096 * 4096 * 2 + (1536 * 4096 + 1536 * 4096) * 2) / t / 1e9}

# ridge point of the roofline
res["ridge_flop_per_byte"] = peak_flops / (peak_bw * 1e9)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
