"""Aligned per-stage GPU compute occupancy at 5 ms resolution. usage: stage_fine.py label=path ... START_S COUNT_S"""
import collections, gzip, json, sys
B = 5000
args = sys.argv[1:]; start_s = float(args[-2]); dur = float(args[-1]); args = args[:-2]
res = {}
for a in args:
    label, path = a.split("=", 1)
    with gzip.open(path, "rt") as f: ev = json.load(f)["traceEvents"]
    comp = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "nccl" not in e["name"].lower()], key=lambda e: e["ts"])
    nccl = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel" and "nccl" in e["name"].lower()]
    b = collections.Counter(); n = collections.Counter()
    for e in comp:
        s = e["ts"]; i0 = int(s // B); i1 = int((s + e["dur"]) // B)
        if i0 == i1: b[i0] += e["dur"]
        else:
            b[i0] += (i0 + 1) * B - s; b[i1] += s + e["dur"] - i1 * B
            for i in range(i0 + 1, i1): b[i] += B
    for e in nccl:
        for i in range(int(e["ts"] // B), int((e["ts"] + e["dur"]) // B) + 1): n[i] += 1
    res[label] = (b, n, comp[0]["ts"])
tref = min(v[2] for v in res.values())
labels = list(res)
print("columns: " + " ".join(labels) + "   (digit = share of the 5 ms slot with compute kernels running, nccl waits excluded; w = nccl wait kernel running)")
for i in range(int((start_s * 1e6 + tref) // B), int(((start_s + dur) * 1e6 + tref) // B)):
    row = []
    for l in labels:
        b, n, _ = res[l]; f = b[i] / B
        row.append(("w" if n[i] else ".") if f == 0 else str(min(9, int(f * 10))))
    print(f"{(i * B - tref) / 1e6:7.3f}  " + "    ".join(row))
