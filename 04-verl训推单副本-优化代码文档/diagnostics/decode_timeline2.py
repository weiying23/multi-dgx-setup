"""Decode timeline of one pipeline stage, with NCCL kernels treated separately from compute kernels.
usage: decode_timeline2.py <trace.json.gz> [gap_ms=5]
"""
import collections, gzip, json, statistics, sys
path = sys.argv[1]; gap_us = float(sys.argv[2]) * 1000 if len(sys.argv) > 2 else 5000.0
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data["traceEvents"] if isinstance(data, dict) else data
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
comp = sorted([e for e in k if "nccl" not in e["name"].lower()], key=lambda e: e["ts"])
comm = [e for e in k if "nccl" in e["name"].lower()]
t0 = min(e["ts"] for e in k); t1 = max(e["ts"] + e["dur"] for e in k)
busy = []
for e in comp:
    s, en = e["ts"], e["ts"] + e["dur"]
    if busy and s <= busy[-1][1]: busy[-1][1] = max(busy[-1][1], en)
    else: busy.append([s, en])
# drop the warm-up / prefill region: start at the first interval after which bursts are periodic
bursts = [[busy[0][0], busy[0][1], busy[0][1] - busy[0][0], 1]]
for s, en in busy[1:]:
    if s - bursts[-1][1] > gap_us: bursts.append([s, en, en - s, 1])
    else:
        bursts[-1][1] = en; bursts[-1][2] += en - s; bursts[-1][3] += 1
print(f"window {(t1 - t0) / 1e6:.2f} s | compute-kernel busy {sum(b[2] for b in bursts) / 1e6:.2f} s | nccl kernels {len(comm)} sum {sum(e['dur'] for e in comm) / 1e6:.2f} s")
print("nccl kernels:", collections.Counter((e['name'][:34], round(e['dur'] / 1e3)) for e in comm).most_common(8))
durs = [b[2] for b in bursts]
main = [b for b in bursts if 20000 <= b[2] <= 200000]
print(f"bursts {len(bursts)}; bursts of 20-200 ms (one decode step of this stage): {len(main)}")
if len(main) > 3:
    d = [b[2] for b in main]
    gaps = [main[i + 1][0] - main[i][1] for i in range(len(main) - 1)]
    gaps = [g for g in gaps if g > 0]
    ms = statistics.median(d) / 1e3; mg = statistics.median(gaps) / 1e3
    print(f"per decode step on this stage: compute busy median {ms:.1f} ms (min {min(d) / 1e3:.1f}, max {max(d) / 1e3:.1f}); gap to the next step median {mg:.1f} ms (min {min(gaps) / 1e3:.1f}, max {max(gaps) / 1e3:.1f}); step period {ms + mg:.1f} ms; this stage computes {100 * ms / (ms + mg):.1f}% of the time")
    lo_all = min(b[0] for b in main); hi_all = max(b[1] for b in main)
    print(f"span of these {len(main)} steps: {(hi_all - lo_all) / 1e6:.2f} s -> {(hi_all - lo_all) / 1e3 / (len(main) - 1):.1f} ms per step")
    names = collections.Counter(); cnt = collections.Counter(); idx = 0
    for lo, hi, _, _ in main:
        while idx < len(comp) and comp[idx]["ts"] < lo: idx += 1
        j = idx
        while j < len(comp) and comp[j]["ts"] < hi:
            names[comp[j]["name"]] += comp[j]["dur"]; cnt[comp[j]["name"]] += 1; j += 1
    tot = sum(names.values())
    print(f"--- compute kernels per decode step: {sum(cnt.values()) / len(main):.0f} launches, sum {tot / len(main) / 1e3:.1f} ms per step (of {ms:.1f} ms busy)")
    def cat(n):
        n = n.lower()
        if "moe" in n or "expert" in n or "topk" in n or "softmax" in n and "moe" in n: return "moe (fused_moe_kernel etc.)"
        if "lora" in n: return "lora"
        if "nvjet" in n or "cutlass" in n or "gemm" in n: return "dense gemm"
        if "delta_rule" in n or "conv" in n or "gdn" in n: return "linear attention (gdn)"
        if "flash" in n or "attn" in n or "paged" in n: return "attention"
        if "norm" in n: return "norm"
        return "elementwise / copy / index / other"
    byc = collections.Counter(); cc = collections.Counter()
    for n, v in names.items(): byc[cat(n)] += v; cc[cat(n)] += cnt[n]
    for c, v in byc.most_common(): print(f"   {100 * v / tot:5.1f}%  {v / len(main) / 1e3:6.2f} ms/step  x{cc[c] // len(main):4d}/step  {c}")
    print("--- top kernels per step:")
    for n, v in names.most_common(14): print(f"   {100 * v / tot:5.1f}%  {v / cnt[n]:7.1f} us each  x{cnt[n] // len(main):3d}/step  {n[:105]}")
    # gaps inside a burst (launch gaps between compute kernels)
    inner = []
    for lo, hi, bt, _ in main[:20]:
        prev = None
        for e in comp:
            if e["ts"] < lo or e["ts"] >= hi: continue
            if prev is not None and e["ts"] > prev: inner.append(e["ts"] - prev)
            prev = max(prev or 0, e["ts"] + e["dur"])
    print(f"--- inside a step: {len(inner) / 20:.0f} launch gaps per step, median {statistics.median(inner):.0f} us, total {sum(inner) / 20 / 1e3:.1f} ms per step")
