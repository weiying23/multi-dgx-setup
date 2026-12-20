import collections, gzip, json, statistics, sys
with gzip.open(sys.argv[1], "rt") as f: ev = json.load(f)["traceEvents"]
k = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
t0 = k[0]["ts"]; t1 = max(e["ts"] + e["dur"] for e in k)
names = collections.Counter()
for e in k:
    n = e["name"]
    if any(s in n.lower() for s in ("softmax", "argmax", "multinomial", "sampling", "topk", "top_k", "embedding", "index", "logits", "lm_head", "penalt")): names[n[:90]] += 1
print("window s", round((t1 - t0) / 1e6, 2)); print("marker kernels:", names.most_common(10))
c = collections.Counter(); t = collections.Counter()
for e in k:
    n = e["name"]
    key = "moe" if "fused_moe_kernel" in n else "cutlass16x16" if "16x16_" in n else "gdn_dec" if "recurrent" in n else "flash_attn" if ("flash" in n.lower() or "fmha" in n.lower() or "paged" in n.lower()) else "nvjet" if "nvjet" in n else None
    if key: c[key] += 1; t[key] += e["dur"]
print({x: (c[x], round(t[x] / 1e6, 2)) for x in c})
big = collections.Counter(e["name"][:70] for e in k if e["dur"] > 2000 and "nccl" not in e["name"])
print("kernels > 2 ms:", [(n, v) for n, v in big.most_common(6)])
