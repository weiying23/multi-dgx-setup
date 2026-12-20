"""Decode timeline of one pipeline stage from a vLLM torch trace (gzipped chrome json).
Splits the GPU timeline into bursts of work separated by gaps > gap_ms, then reports per-burst busy time and
the gaps between bursts (the pipeline wait), plus the kernel categories inside the bursts.
usage: decode_timeline.py <trace.json.gz> [gap_ms=20]
"""
import collections
import gzip
import json
import statistics
import sys

path = sys.argv[1]
gap_us = float(sys.argv[2]) * 1000 if len(sys.argv) > 2 else 20000.0
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data["traceEvents"] if isinstance(data, dict) else data
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
k.sort(key=lambda e: e["ts"])
print("gpu events", len(k), "| other event categories:", collections.Counter(e.get("cat") for e in ev if e.get("ph") == "X" and e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset")).most_common(6))
t0, t1 = k[0]["ts"], max(e["ts"] + e["dur"] for e in k)
# merge into busy intervals, then group into bursts
busy = []
for e in k:
    s, en = e["ts"], e["ts"] + e["dur"]
    if busy and s <= busy[-1][1]:
        busy[-1][1] = max(busy[-1][1], en)
    else:
        busy.append([s, en])
bursts = [[busy[0][0], busy[0][1], busy[0][1] - busy[0][0], 1]]
for s, en in busy[1:]:
    if s - bursts[-1][1] > gap_us:
        bursts.append([s, en, en - s, 1])
    else:
        bursts[-1][1] = en
        bursts[-1][2] += en - s
        bursts[-1][3] += 1
print(f"window {(t1 - t0) / 1e6:.2f} s, busy {sum(b[2] for b in bursts) / 1e6:.2f} s, bursts {len(bursts)}")
long_b = [b for b in bursts if b[2] > 5000]
print(f"bursts longer than 5 ms: {len(long_b)}; busy time in them {sum(b[2] for b in long_b) / 1e6:.2f} s; in the others {sum(b[2] for b in bursts if b[2] <= 5000) / 1e6:.2f} s")
# the periodic decode bursts: take the most common duration band among long bursts
durs = sorted(b[2] for b in long_b)
if durs:
    med = statistics.median(durs)
    band = [b for b in long_b if 0.7 * med <= b[2] <= 1.3 * med]
    print(f"long-burst duration: median {med / 1e3:.1f} ms, min {durs[0] / 1e3:.1f}, max {durs[-1] / 1e3:.1f}; bursts within +-30% of the median: {len(band)}")
    gaps = [band[i + 1][0] - band[i][1] for i in range(len(band) - 1)]
    gaps = [g for g in gaps if g > 0]
    if gaps:
        print(f"gaps between those bursts: median {statistics.median(gaps) / 1e3:.1f} ms, mean {statistics.mean(gaps) / 1e3:.1f} ms, total {sum(gaps) / 1e6:.2f} s")
        print(f"one decode step seen from this stage: busy {med / 1e3:.1f} ms + waiting {statistics.median(gaps) / 1e3:.1f} ms = {(med + statistics.median(gaps)) / 1e3:.1f} ms; busy share {100 * med / (med + statistics.median(gaps)):.1f}%")
# kernel composition inside the median-band bursts
names = collections.Counter()
cnt = collections.Counter()
if durs:
    idx = 0
    for lo, hi, _, _ in band:
        while idx < len(k) and k[idx]["ts"] < lo:
            idx += 1
        j = idx
        while j < len(k) and k[j]["ts"] < hi:
            names[k[j]["name"]] += k[j]["dur"]
            cnt[k[j]["name"]] += 1
            j += 1
    tot = sum(names.values())
    print(f"--- kernels inside those bursts: {sum(cnt.values())} launches, sum {tot / 1e6:.2f} s (overlap not merged)")
    for n, v in names.most_common(22):
        print(f"  {100 * v / tot:5.1f}%  mean {v / cnt[n]:7.1f} us  x{cnt[n] // max(len(band), 1):4d}/burst  {n[:120]}")
