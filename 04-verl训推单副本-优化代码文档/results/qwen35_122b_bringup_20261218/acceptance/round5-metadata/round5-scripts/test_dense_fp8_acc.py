import torch, triton, triton.language as tl

@triton.jit
def _mm(x_ptr,q_ptr,s_ptr,y_ptr,M: tl.constexpr,N: tl.constexpr,K: tl.constexpr,BM: tl.constexpr,BN: tl.constexpr,BK: tl.constexpr,ACC_MODE: tl.constexpr):
    pid_m=tl.program_id(0); pid_n=tl.program_id(1)
    offs_m=pid_m*BM+tl.arange(0,BM); offs_n=pid_n*BN+tl.arange(0,BN); offs_k=tl.arange(0,BK)
    q_base=q_ptr+offs_n.to(tl.int64)[:,None]*(2*K)
    s_base=s_ptr+(pid_n*BN//128)*(K//128)
    x_base=x_ptr+offs_m.to(tl.int64)[:,None]*K
    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for k in range(0,K,BK):
        a=tl.load(x_base+(k+offs_k)[None,:],mask=(offs_m[:,None]<M),other=0.0)
        b8=tl.load(q_base+(k+offs_k)[None,:])
        sc=tl.load(s_base+k//128).to(tl.float32)
        b=(b8.to(tl.float32)*sc).to(tl.bfloat16)
        if ACC_MODE:
            acc=tl.dot(a,tl.trans(b),acc)
        else:
            acc+=tl.dot(a,tl.trans(b))
    y=acc.to(tl.bfloat16)
    tl.store(y_ptr+offs_m.to(tl.int64)[:,None]*N+offs_n[None,:],y,mask=(offs_m[:,None]<M))

def make_w(N,K,dev='cuda'):
    torch.manual_seed(1)
    q=torch.randn((N,K),device=dev,dtype=torch.float32).clamp(-3,3).to(torch.float8_e4m3fn)
    s=(torch.rand((N//128,K//128),device=dev,dtype=torch.float32)*0.05+0.01).to(torch.bfloat16)
    sf=s.repeat_interleave(128,0).repeat_interleave(128,1)
    w=(q.float()*sf.float()).to(torch.bfloat16)
    raw=torch.zeros((N,2*K),dtype=torch.uint8,device=dev); raw[:,:K].copy_(q.view(torch.uint8))
    return w,raw.view(torch.float8_e4m3fn),s

def test(M,N,K,configs):
    dev='cuda'; torch.manual_seed(2)
    x=torch.randn((M,K),device=dev,dtype=torch.bfloat16); w,q,s=make_w(N,K)
    ref=torch.mm(x,w.t())
    for BM,BN,BK,warps,stages,accmode in configs:
        if N % BN: continue
        y=torch.empty((M,N),dtype=torch.bfloat16,device=dev)
        try:
            for _ in range(2): _mm[(triton.cdiv(M,BM),N//BN)](x,q,s,y,M=M,N=N,K=K,BM=BM,BN=BN,BK=BK,ACC_MODE=accmode,num_warps=warps,num_stages=stages)
            torch.cuda.synchronize()
            st=torch.cuda.Event(True); en=torch.cuda.Event(True); st.record()
            for _ in range(20): _mm[(triton.cdiv(M,BM),N//BN)](x,q,s,y,M=M,N=N,K=K,BM=BM,BN=BN,BK=BK,ACC_MODE=accmode,num_warps=warps,num_stages=stages)
            en.record(); torch.cuda.synchronize(); ms=st.elapsed_time(en)/20
            eq=(y.view(torch.uint16)==ref.view(torch.uint16)).float().mean().item()
            maxd=(y.float()-ref.float()).abs().max().item()
            print(f'M{M} N{N} K{K} BM{BM} BN{BN} BK{BK} w{warps} s{stages} acc{accmode}: {ms:.3f}ms eq={eq:.6f} maxd={maxd:.6g}')
        except Exception as e: print('ERR',configs,repr(e)[:120])

cfgs=[]
for BK in [32,64,128,256]:
    for BN in [32,64,128]:
        for acc in [0,1]:
            cfgs.append((16,BN,BK,4,4,acc))
for M,N,K in [(9,12288,3072),(9,3072,1024),(9,3072,3072),(9,1024,3072)]:
    test(M,N,K,cfgs)
