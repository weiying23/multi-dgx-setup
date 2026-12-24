import gzip,json,glob,sys,collections,statistics,os

art=sys.argv[1]; outprefix=sys.argv[2] if len(sys.argv)>2 else None
def cat(n):
    nl=n.lower()
    if 'nccl' in nl or 'sendrecv' in nl or 'broadcast' in nl or 'allreduce' in nl or 'allreduce' in nl or 'allgather' in nl:
        return 'comm'
    if '_compressed_dense_mm_kernel' in nl:
        return 'dense_fp8'
    if 'fused_moe' in nl or 'moe_forward' in nl or 'moe_' in nl:
        return 'moe'
    if 'nvjet' in nl or 'cutlass' in nl or 'wmma' in nl or 'gemm' in nl or 'cublas' in nl or 'kernel2' in nl or 'aten::mm' in nl:
        return 'gemm_bf16'
    if 'gated_delta' in nl or 'causal_conv' in nl or 'flashattn' in nl or 'flash_fwd' in nl or 'fmha' in nl or 'attention' in nl or 'rotary' in nl or 'rope' in nl:
        return 'attn_gdn'
    if 'lora' in nl:
        return 'lora'
    if 'elementwise' in nl or 'vectorized' in nl or 'reduce' in nl or 'pow_tensor' in nl or 'rsqrt' in nl or 'sigmoid' in nl or 'silu' in nl or 'copy_kernel' in nl or 'binaryfunctor' in nl or 'fillfunctor' in nl or 'copyb' in nl or 'cast' in nl or 'to_copy' in nl:
        return 'elementwise_reduce'
    if 'layernorm' in nl or 'rmsnorm' in nl or 'norm' in nl:
        return 'norm'
    if 'memcpy' in nl or 'memset' in nl or 'gpu_mem' in nl:
        return 'mem'
    return 'other'
def union_ms(intervals):
    if not intervals: return 0.0
    iv=sorted(intervals); tot=0.0; cs,ce=iv[0]
    for s,e in iv[1:]:
        if s<=ce: ce=max(ce,e)
        else: tot+=ce-cs; cs,ce=s,e
    tot+=ce-cs
    return tot/1000.0
def overlap_ms(a,b):
    a=sorted(a); b=sorted(b); i=j=0; tot=0.0
    while i<len(a) and j<len(b):
        s=max(a[i][0],b[j][0]); e=min(a[i][1],b[j][1])
        if e>s: tot+=e-s
        if a[i][1]<b[j][1]: i+=1
        else: j+=1
    return tot/1000.0

D={}; all_ev={}
for n in [1,2,3]:
    p=glob.glob(f'{art}/traces/node{n}/*.trace.json.gz')
    if not p: print('NO TRACE node',n,art); sys.exit(2)
    with gzip.open(p[0],'rt') as f: ev=json.load(f)['traceEvents']
    all_ev[n]=ev
    D[n]=[e for e in ev if e.get('cat')=='kernel']
result={}
for n in [1,2,3]:
    ks=D[n]
    tot=sum(e['dur'] for e in ks)
    cats=collections.defaultdict(lambda:[0,0.0])
    for e in ks:
        c=cat(e['name']); cats[c][0]+=1; cats[c][1]+=e['dur']
    comp_iv=[(e['ts'],e['ts']+e['dur']) for e in ks if cat(e['name'])!='comm']
    comm_iv=[(e['ts'],e['ts']+e['dur']) for e in ks if cat(e['name'])=='comm']
    busy_union=union_ms([(e['ts'],e['ts']+e['dur']) for e in ks])
    comp_union=union_ms(comp_iv); comm_union=union_ms(comm_iv); ov=overlap_ms(comp_iv,comm_iv)
    # top kernels by category
    top=[]
    ct=collections.Counter(); cn=collections.Counter()
    for e in ks: ct[e['name']]+=e['dur']; cn[e['name']]+=1
    for name,d in ct.most_common(15): top.append((name,cn[name],d/1000.0))
    result[n]={'kernels':len(ks),'sum_ms':tot/1000.0,'span_ms':(max(e['ts']+e['dur'] for e in ks)-min(e['ts'] for e in ks))/1000.0,
               'busy_union_ms':busy_union,'comp_union_ms':comp_union,'comm_union_ms':comm_union,'comm_comp_overlap_ms':ov,
               'cats':{c:{'n':v[0],'ms':v[1]/1000.0,'pct':100*v[1]/tot} for c,v in sorted(cats.items(),key=lambda kv:-kv[1][1])},
               'top':top}
# alignment via Broadcast end
bc={n:sorted([e for e in D[n] if 'Broadcast' in e['name']],key=lambda e:e['ts']) for n in [1,2,3]}
# root = node with tiny broadcasts; choose node3 if present like before, else smallest median duration
root=min([1,2,3], key=lambda n: statistics.median([e['dur'] for e in bc[n]]) if bc[n] else 1e99)
if root!=3: print('WARNING root broadcast node=',root)
Nbc=min(len(bc[n]) for n in [1,2,3])
raw_diff={root:0.0}
for n in [1,2,3]:
    if n==root: continue
    diffs=[(bc[n][i]['ts']+bc[n][i]['dur'])-(bc[root][i]['ts']+bc[root][i]['dur']) for i in range(Nbc)]
    raw_diff[n]=statistics.median(diffs)
# raw_diff[n] = c_n - c_root; align all to node1 frame by subtracting (c_n - c_1)
off={n:raw_diff[1]-raw_diff[n] for n in [1,2,3]}
for n in [1,2,3]:
    # recompute intervals shifted
    pass
# timeline per node using shifted timestamps
def comp_segs(n,thr_ms=1.0):
    ks=[e for e in D[n] if cat(e['name'])!='comm']
    iv=sorted((e['ts']+off[n],e['ts']+e['dur']+off[n]) for e in ks)
    out=[]
    for s,e in iv:
        if out and s<=out[-1][1]+thr_ms*1000: out[-1][1]=max(out[-1][1],e)
        else: out.append([s,e])
    return out
# token step = every two root broadcast completions (phase A+B pair)
root_ends=[e['ts']+e['dur']+off[root] for e in bc[root]]
pairs=[(root_ends[2*k],root_ends[2*k+2]) for k in range(len(root_ends)//2 - 1)]
# drop first/last pair, choose median-length pair
pairs_use=pairs[1:-1] if len(pairs)>=4 else pairs
pair_lens=[round((b-a)/1e3,2) for a,b in pairs_use]
med=statistics.median(pair_lens) if pair_lens else 0
T0,T1=min(pairs_use,key=lambda ab: abs((ab[1]-ab[0])/1e3-med)) if pairs_use else (0,0)
timeline={'root':root,'offsets_ms':{str(n):off[n]/1e3 for n in [1,2,3]},'pairs_n':len(pairs),
          'cycle_ms':[round((b-a)/1e3,2) for a,b in pairs],
          'steady_pair_ms':pair_lens,'median_cycle_ms':med,'T0':T0,'T1':T1,'nodes':{},
          'per_microbatch_ms':{str(n):result[n]['comp_union_ms']/max(1,Nbc) for n in [1,2,3]},
          'per_token_pair_ms':{str(n):result[n]['comp_union_ms']/(Nbc/2) for n in [1,2,3]}}
for n in [1,2,3]:
    ks=D[n]
    ss=[(round((a-T0)/1e3,2),round((b-T0)/1e3,2)) for a,b in comp_segs(n,1.0) if b>T0-150e3 and a<T1+150e3]
    sr=[(round((e['ts']+off[n]-T0)/1e3,2),round((e['ts']+off[n]+e['dur']-T0)/1e3,2),round(e['dur']/1e3,2)) for e in ks if 'SendRecv' in e['name'] and e['dur']>1000 and e['ts']+off[n]+e['dur']>T0-10e3 and e['ts']+off[n]<T1+10e3]
    bcs=[(round((e['ts']+off[n]-T0)/1e3,2),round((e['ts']+off[n]+e['dur']-T0)/1e3,2),round(e['dur']/1e3,2)) for e in ks if 'Broadcast' in e['name'] and e['ts']+off[n]+e['dur']>T0-5e3 and e['ts']+off[n]<T1+5e3]
    sr_all=[e['dur']/1e3 for e in ks if 'SendRecv' in e['name']]
    sr_long=[d for d in sr_all if d>1.0]
    bc_d=[e['dur']/1e3 for e in ks if 'Broadcast' in e['name']]
    timeline['nodes'][str(n)]={'compute_segs':ss,'sendrecv_gt1ms':sr,'bcast':bcs,
        'sendrecv_long_n':len(sr_long),'sendrecv_long_sum_ms':sum(sr_long),'sendrecv_long_mean_ms':statistics.mean(sr_long) if sr_long else 0,
        'bcast_sum_ms':sum(bc_d),'bcast_long_sum_ms':sum(d for d in bc_d if d>1)}
result['timeline']=timeline
print(json.dumps(result,indent=2))
if outprefix:
    os.makedirs(os.path.dirname(outprefix),exist_ok=True)
    json.dump(result,open(outprefix,'w'),indent=2)
