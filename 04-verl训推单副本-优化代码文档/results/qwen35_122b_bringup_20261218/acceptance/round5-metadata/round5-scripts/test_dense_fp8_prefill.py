import torch, triton, triton.language as tl
from test_dense_fp8_acc import _mm, make_w

def test(M,N,K,cfgs):
    dev='cuda'; torch.manual_seed(2)
    x=torch.randn((M,K),device=dev,dtype=torch.bfloat16); w,q,s=make_w(N,K)
    # warm ref
    for _ in range(3): ref=torch.mm(x,w.t())
    st=torch.cuda.Event(True); en=torch.cuda.Event(True); torch.cuda.synchronize(); st.record()
    for _ in range(20): r=torch.mm(x,w.t())
    en.record(); torch.cuda.synchronize(); refms=st.elapsed_time(en)/20
    print(f'M{M} N{N} K{K} ref={refms:.3f}ms')
    for BM,BN,BK,warps,stages in cfgs:
        if N%BN or K%BK: continue
        y=torch.empty((M,N),dtype=torch.bfloat16,device=dev)
        try:
            for _ in range(2): _mm[(triton.cdiv(M,BM),N//BN)](x,q,s,y,M=M,N=N,K=K,BM=BM,BN=BN,BK=BK,ACC_MODE=1,num_warps=warps,num_stages=stages)
            torch.cuda.synchronize(); st.record()
            for _ in range(20): _mm[(triton.cdiv(M,BM),N//BN)](x,q,s,y,M=M,N=N,K=K,BM=BM,BN=BN,BK=BK,ACC_MODE=1,num_warps=warps,num_stages=stages)
            en.record(); torch.cuda.synchronize(); ms=st.elapsed_time(en)/20
            eq=(y.view(torch.uint16)==ref.view(torch.uint16)).float().mean().item()
            print(f'  BM{BM} BN{BN} BK{BK} w{warps} s{stages}: {ms:.3f}ms eq={eq:.5f}')
        except Exception as e: print('ERR',BM,BN,BK,warps,stages,repr(e)[:100])

if __name__=='__main__':
    import sys; sys.path.insert(0,'/workspace/learning/pp3-single-opt/output')
    cfgs=[(64,64,128,4,4),(64,128,128,4,4),(64,64,64,4,4),(128,64,128,4,4),(128,64,128,8,3),(128,128,128,8,3),(64,64,128,8,3),(32,64,128,4,4),(16,64,128,4,4)]
    for M in [64,128,256,512]: test(M,3072,3072,cfgs)
