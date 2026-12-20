import collections, gzip, json, sys
with gzip.open(sys.argv[1], "rt") as f: ev = json.load(f)["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
t0 = min(e["ts"] for e in k); t1 = max(e["ts"] + e["dur"] for e in k)
comp = sorted([e for e in k if "nccl" not in e["name"].lower()], key=lambda e: e["ts"])
busy = 0.0; cs = ce = comp[0]["ts"]
for e in comp[1:]:
    if e["ts"] > ce: busy += ce - cs; cs = e["ts"]
    ce = max(ce, e["ts"] + e["dur"])
busy += ce - cs
cat = collections.Counter()
for e in comp:
    n = e["name"]; cat["moe" if "fused_moe_kernel" in n else "dense gemm" if ("cutlass" in n or "nvjet" in n) else "other"] += e["dur"]
w = t1 - t0
print(f"window {w / 1e6:.1f} s | node1 compute busy {busy / 1e6:.2f} s = {100 * busy / w:.1f}% | per token (128): busy {busy / 128e3:.0f} ms, step {w / 128e3:.0f} ms")
for c, v in cat.most_common(): print(f"  {c:10s} {v / 1e6:6.2f} s  per token {v / 128e3:5.0f} ms")
