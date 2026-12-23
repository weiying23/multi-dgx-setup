import time, torch, triton, triton.language as tl

@triton.jit
def _w8a16_mm(x_ptr, q_ptr, s_ptr, y_ptr,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    # q is raw fp8 [N, 2K] uint8-like storage; row stride = 2K bytes
    q_base = q_ptr + offs_n.to(tl.int64)[:, None] * (2 * K)
    s_base = s_ptr + (pid_n * BN // 128) * (K // 128)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_base = x_ptr + offs_m.to(tl.int64)[:, None] * K
    for k in range(0, K, BK):
        a = tl.load(x_base + (k + offs_k)[None, :], mask=(offs_m[:, None] < M), other=0.0)
        b8 = tl.load(q_base + (k + offs_k)[None, :])  # [BN, BK] fp8 view
        sc = tl.load(s_base + k // 128).to(tl.float32)
        b = (b8.to(tl.float32) * sc).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(b))
    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=(offs_m[:, None] < M))

@triton.jit
def _w8a16_mm_fp8ptr(x_ptr, q_ptr, s_ptr, y_ptr,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    q_base = q_ptr + offs_n.to(tl.int64)[:, None] * K
    s_base = s_ptr + (pid_n * BN // 128) * (K // 128)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_base = x_ptr + offs_m.to(tl.int64)[:, None] * K
    for k in range(0, K, BK):
        a = tl.load(x_base + (k + offs_k)[None, :], mask=(offs_m[:, None] < M), other=0.0)
        b8 = tl.load(q_base + (k + offs_k)[None, :])
        sc = tl.load(s_base + k // 128).to(tl.float32)
        b = (b8.to(tl.float32) * sc).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(b))
    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=(offs_m[:, None] < M))

def make_w(N,K,dev='cuda'):
    torch.manual_seed(1)
    q = torch.randn((N,K), device=dev, dtype=torch.float32).clamp(-3,3).to(torch.float8_e4m3fn)
    s = (torch.rand((N//128,K//128), device=dev, dtype=torch.float32)*0.05+0.01).to(torch.bfloat16)
    sf = s.repeat_interleave(128,0).repeat_interleave(128,1)
    w = (q.float()*sf.float()).to(torch.bfloat16)
    # raw bytes buffer: [N, 2K] fp8 view? allocate uint8 [N,2K], first K bytes fp8
    # q is [N,K] fp8; view as uint8 and put in first K bytes of each row
    raw = torch.zeros((N, 2*K), dtype=torch.uint8, device=dev)
    raw[:, :K].copy_(q.view(torch.uint8))
    return w, raw, s

def run(M,N,K):
    dev='cuda'
    x=torch.randn((M,K), device=dev, dtype=torch.bfloat16)
    w,raw,s=make_w(N,K)
    # reference
    ref = torch.mm(x, w.t())
    y = torch.empty((M,N), dtype=torch.bfloat16, device=dev)
    # treat raw as fp8 pointer view [N,2K]
    qff = raw.view(torch.float8_e4m3fn)
    # test time
    for _ in range(3):
        _w8a16_mm[(triton.cdiv(M,16), N//64)](x, qff, s, y, M=M,N=N,K=K,BM=16,BN=64,BK=128,num_warps=4,num_stages=4)
    torch.cuda.synchronize()
    st=torch.cuda.Event(True); en=torch.cuda.Event(True)
    st.record()
    for _ in range(20):
        _w8a16_mm[(triton.cdiv(M,16), N//64)](x, qff, s, y, M=M,N=N,K=K,BM=16,BN=64,BK=128,num_warps=4,num_stages=4)
    en.record(); torch.cuda.synchronize()
    tr_ms=st.elapsed_time(en)/20
    diff=(y.float()-ref.float()).abs()
    eq=(y.view(torch.uint16)==ref.view(torch.uint16)).float().mean().item()
    print(f'M={M} N={N} K={K}: triton={tr_ms:.3f}ms maxdiff={diff.max().item():.6g} meandiff={diff.mean().item():.6g} bit_equal_frac={eq:.4f}')
    # compare cublas time
    torch.cuda.synchronize(); st.record()
    for _ in range(20):
        r2=torch.mm(x,w.t())
    en.record(); torch.cuda.synchronize()
    print('  ref mm ms', st.elapsed_time(en)/20)

for M,N,K in [(9,12288,3072),(9,3072,3072),(9,3072,1024),(9,1024,3072),(9,248320,3072),(512,3072,3072)]:
    try: run(M,N,K)
    except Exception as e: print('ERR',M,N,K,repr(e))
