import torch, triton
import triton.language as tl

@triton.jit
def _compressed_dense_mm_kernel(x_ptr, q_ptr, s_ptr, y_ptr, bias_ptr, M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                                HAS_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    q_base = q_ptr + offs_n.to(tl.int64)[:, None] * (2 * K)
    x_base = x_ptr + offs_m.to(tl.int64)[:, None] * K
    s_base = s_ptr + (pid_n * BN // 128) * (K // 128)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_base + (k + offs_k)[None, :], mask=(offs_m[:, None] < M), other=0.0)
        b8 = tl.load(q_base + (k + offs_k)[None, :])
        sc = tl.load(s_base + k // 128).to(tl.float32)
        b = (b8.to(tl.float32) * sc).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(b), acc)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n).to(tl.float32)
        acc = acc + bias[None, :]
    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=(offs_m[:, None] < M))

SHAPES = [
    ("decode_full_qkv", 9, 8192, 3072),
    ("decode_full_qkv_gate", 9, 16384, 3072),
    ("decode_gdn_shared", 9, 2048, 3072),
    ("decode_down", 9, 3072, 1024),
    ("decode_attn_out", 9, 3072, 3072),
]

def run(M, N, K):
    dev = "cuda"
    x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    raw = torch.empty((N, 2 * K), dtype=torch.uint8, device=dev)
    raw[:, :K].random_(1, 120)
    raw[:, K:].zero_()
    w = raw.view(torch.bfloat16)
    sc = torch.ones((N // 128, K // 128), dtype=torch.bfloat16, device=dev)
    q = w.view(torch.uint8).view(torch.float8_e4m3fn)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    grid = (triton.cdiv(M, 16), N // 64)
    _compressed_dense_mm_kernel[grid](x, q, sc, y, y, M, N, K,
        BM=16, BN=64, BK=128, HAS_BIAS=False, num_warps=4, num_stages=4)
    return x, w, sc, y

with torch.inference_mode():
    bufs = []
    for name, M, N, K in SHAPES:
        bufs.append(run(M, N, K))
    torch.cuda.synchronize()
    print("WARMUP_DONE", flush=True)
    for name, M, N, K in SHAPES:
        print("TARGET", name, M, N, K, flush=True)
        run(M, N, K)
    torch.cuda.synchronize()
