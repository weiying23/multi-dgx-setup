"""Per-stage compute activity over time, binned; aligns stages on the trace clock base when present."""
import collections, gzip, json, sys
BINS = 20000  # us
out = {}
for label, path in zip(sys.argv[1::2], sys.argv[2::2]):
    with gzip.open(path, "rt") as f: data = json.load(f)
    ev = data["traceEvents"] if isinstance(data, dict) else data
    base = data.get("baseTimeNanoseconds") if isinstance(data, dict) else None
    k = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "nccl" not in e["name"].lower()], key=lambda e: e["ts"])
    t0 = k[0]["ts"]; b = collections.Counter()
    for e in k:
        s = e["ts"] - t0; i0 = int(s // BINS); i1 = int((s + e["dur"]) // BINS)
        if i0 == i1: b[i0] += e["dur"]
        else:
            b[i0] += (i0 + 1) * BINS - s; b[i1] += s + e["dur"] - i1 * BINS
            for i in range(i0 + 1, i1): b[i] += BINS
    out[label] = (base, t0, b)
    print(label, "base", base, "first kernel ts", t0, "bins", max(b))
n = min(max(b) for _, _, b in out.values())
labels = list(out)
print("each character = 20 ms; column = stage; '#' >=70% busy, '+' 30-70%, '.' <30%, ' ' none")
for start in range(int(sys.argv[len(sys.argv) + 1 - 1 + 1 - 1 + 0]) if False else 0, 1):
    pass
lo = int(sys.argv[len(sys.argv) + 0 - 0 - 0]) if False else None
import os
begin = int(os.environ.get("BEGIN_BIN", "0")); count = int(os.environ.get("COUNT", "150"))
for i in range(begin, min(n, begin + count)):
    row = ""
    for l in labels:
        f = out[l][2][i] / BINS
        row += "#" if f >= 0.7 else "+" if f >= 0.3 else "." if f > 0 else " "
    print(f"{i * BINS / 1e6:7.2f}s  " + "  ".join(row))
