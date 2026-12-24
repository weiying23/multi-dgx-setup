import torch,collections,re
d=torch.load('/workspace/learning/pp3-single-opt/output/fp8_all_scales.pt',map_location='cpu',weights_only=True)
print('total_keys',len(d))
sh=collections.Counter()
for k,v in d.items():
 m=re.search(r'layers\.(\d+)\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$',k)
 if m: sh[('moe',m.group(2),tuple(v.shape))]+=1
 else:
  m2=re.search(r'layers\.(\d+)\.(.+)\.weight$',k)
  sh[('dense',m2.group(2),tuple(v.shape))]+=1
for key,n in sorted(sh.items(), key=lambda kv:(-kv[1],str(kv[0]))): print(n,key)
moe_bf=0; moe_fp8=0; dense_q=collections.defaultdict(int); dense_fp8=0
for k,v in d.items():
 N=v.shape[0]*128; K=v.shape[1]*128
 m=re.search(r'layers\.(\d+)\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$',k)
 if m:
  moe_bf += N*K*2; moe_fp8 += N*K
 else:
  tail=re.search(r'layers\.\d+\.(.+)\.weight$',k).group(1)
  dense_q[tail]+=N*K*2; dense_fp8 += N*K
print('moe_bf16_GiB',moe_bf/2**30,'moe_fp8_GiB',moe_fp8/2**30)
for t,b in sorted(dense_q.items()): print('dense',t,'BF16_GiB',round(b/2**30,4))
print('dense_total_bf16_GiB',sum(dense_q.values())/2**30,'dense_fp8_GiB',dense_fp8/2**30)
