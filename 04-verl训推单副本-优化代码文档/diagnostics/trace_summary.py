"""Summarise a PyTorch chrome trace (gzipped json): GPU busy vs idle, top kernels, kernel categories.
usage: trace_summary.py <trace.json.gz> [top_n]
"""
import collections
import gzip
import json
import re
import sys

path = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 15
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data["traceEvents"] if isinstance(data, dict) else data
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
if not k:
    k = [e for e in ev if e.get("ph") == "X" and e.get("args", {}).get("device") is not None and e.get("cat") not in ("cpu_op", "python_function", "user_annotation")]
print("events", len(ev), "gpu events", len(k))
if not k:
    cats = collections.Counter(e.get("cat") for e in ev if e.get("ph") == "X")
    print("categories:", cats.most_common(12))
    sys.exit(0)
k.sort(key=lambda e: e["ts"])
t0, t1 = k[0]["ts"], max(e["ts"] + e["dur"] for e in k)
busy, cur_s, cur_e = 0.0, k[0]["ts"], k[0]["ts"] + k[0]["dur"]
gaps = []
for e in k[1:]:
    s, en = e["ts"], e["ts"] + e["dur"]
    if s > cur_e:
        gaps.append((s - cur_e, cur_e))
        busy += cur_e - cur_s
        cur_s, cur_e = s, en
    else:
        cur_e = max(cur_e, en)
busy += cur_e - cur_s
wall = t1 - t0
print(f"window {wall / 1e6:.3f} s | gpu busy {busy / 1e6:.3f} s ({100 * busy / wall:.1f}%) | idle {(wall - busy) / 1e6:.3f} s ({100 * (wall - busy) / wall:.1f}%)")
print(f"kernel launches {len(k)} | mean kernel {sum(e['dur'] for e in k) / len(k):.1f} us | median {sorted(e['dur'] for e in k)[len(k) // 2]:.1f} us")


def cat(n):
    n = n.lower()
    if "nccl" in n or "allreduce" in n or "all_reduce" in n or "sendrecv" in n or "broadcast" in n:
        return "communication"
    if "moe" in n or "expert" in n or "grouped" in n:
        return "moe"
    if "lora" in n:
        return "lora"
    if "gemm" in n or "cutlass" in n or "matmul" in n or "wgrad" in n or "cublas" in n or "nvjet" in n or "s16816" in n or "wgmma" in n:
        return "gemm"
    if "flash" in n or "attn" in n or "attention" in n or "fmha" in n or "paged" in n:
        return "attention"
    if "chunk" in n or "conv" in n and "gdn" in n or "gated_delta" in n or "gdn" in n or "fused_recurrent" in n or "causal_conv" in n or "mamba" in n or "recurrent" in n:
        return "linear attention (gdn)"
    if "norm" in n:
        return "norm"
    if "elementwise" in n or "vectorized" in n or "copy" in n or "cat" in n or "fill" in n or "index" in n or "scatter" in n or "gather" in n or "reduce" in n or "triu" in n or "arange" in n or "slice" in n:
        return "elementwise/copy/index"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    if "triton" in n:
        return "triton other"
    return "other"


byk = collections.Counter()
byc = collections.Counter()
cntc = collections.Counter()
for e in k:
    byk[e["name"]] += e["dur"]
    c = cat(e["name"])
    byc[c] += e["dur"]
    cntc[c] += 1
tot = sum(byk.values())
print("--- by category (sum of kernel durations, overlaps not merged)")
for c, v in byc.most_common():
    print(f"  {c:24s} {v / 1e6:8.3f} s  {100 * v / tot:5.1f}%  n={cntc[c]}  mean {v / cntc[c]:.1f} us")
print(f"--- top {top} kernels")
for n, v in byk.most_common(top):
    print(f"  {v / 1e6:7.3f} s {100 * v / tot:5.1f}%  {n[:150]}")
gaps.sort(reverse=True)
print("--- largest idle gaps (us):", [round(g[0]) for g in gaps[:10]])
small = sum(1 for g in gaps if g[0] < 1000)
print(f"gaps: {len(gaps)} total, {small} shorter than 1 ms; time in gaps < 1 ms: {sum(g[0] for g in gaps if g[0] < 1000) / 1e6:.3f} s; >= 1 ms: {sum(g[0] for g in gaps if g[0] >= 1000) / 1e6:.3f} s")
# user annotations (stage markers) on the cpu timeline
ann = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("user_annotation", "gpu_user_annotation")]
if ann:
    a = collections.Counter()
    for e in ann:
        if e.get("cat") == "user_annotation":
            a[e["name"]] = max(a[e["name"]], e["dur"])
    print("--- cpu annotations (max duration s):")
    for n, v in sorted(a.items(), key=lambda x: -x[1])[:14]:
        print(f"  {v / 1e6:8.3f} s  {n[:120]}")
