import collections, gzip, json, statistics, sys
with gzip.open(sys.argv[1], "rt") as f: ev = json.load(f)["traceEvents"]
k = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
t0 = k[0]["ts"]
comp = [e for e in k if "nccl" not in e["name"].lower()]; comm = [e for e in k if "nccl" in e["name"].lower()]
busy = []
for e in comp:
    s, en = e["ts"], e["ts"] + e["dur"]
    if busy and s <= busy[-1][1]: busy[-1][1] = max(busy[-1][1], en)
    else: busy.append([s, en, 1])
b = []
for s, en, _ in busy:
    if b and s - b[-1][1] <= 3000: b[-1][1] = en
    else: b.append([s, en])
b = [x for x in b if x[1] - x[0] >= 20000]
d = [x[1] - x[0] for x in b]; g = [b[i + 1][0] - b[i][1] for i in range(len(b) - 1)]
print(f"window {(k[-1]['ts'] - t0) / 1e6:.1f} s | bursts>=20ms {len(b)} | dur ms median {statistics.median(d) / 1e3:.0f} (min {min(d) / 1e3:.0f}, max {max(d) / 1e3:.0f}) | gap ms median {statistics.median(g) / 1e3:.0f} (min {min(g) / 1e3:.0f}, max {max(g) / 1e3:.0f})")
print("dur histogram (20 ms buckets):", sorted(collections.Counter(int(x / 2e4) * 20 for x in d).items()))
print("gap histogram (20 ms buckets):", sorted(collections.Counter(int(max(x, 0) / 2e4) * 20 for x in g).items()))
idx = 0; rows = []
step=max(1,len(b)//int(sys.argv[2]))
for lo, hi in b[::step]:
    while idx < len(comp) and comp[idx]["ts"] < lo: idx += 1
    j = idx; c = collections.Counter(); tsum = 0
    while j < len(comp) and comp[j]["ts"] < hi:
        n = comp[j]["name"]; c["moe" if "fused_moe_kernel" in n else "cutlass" if "16x16_" in n else "gdn" if "recurrent" in n else "attn" if "flash" in n.lower() else "nccl" if "nccl" in n.lower() else "other"] += 1; tsum += comp[j]["dur"]; j += 1
    rows.append(f"  start {(lo - t0) / 1e6:7.2f} dur {(hi - lo) / 1e3:6.0f} ms kernels {sum(c.values()):5d} moe {c['moe']:3d} cutlass {c['cutlass']:3d} gdn {c['gdn']:3d} attn {c['attn']:3d} kernel-sum {tsum / 1e3:6.0f} ms")
print("\n".join(rows))
# long nccl kernels: duration histogram
cd = collections.Counter(int(e["dur"] / 2e4) * 20 for e in comm if e["dur"] >= 20000)
print("nccl kernels >= 20 ms: count by 20 ms bucket:", sorted(cd.items()), "| nccl total", len(comm), f"sum {sum(e['dur'] for e in comm) / 1e6:.1f} s")
