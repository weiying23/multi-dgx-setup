"""Aligned per-stage compute intervals for one decode step, taken straight from the three traces.
usage: stage_step_diagram.py pp0=path pp1=path pp2=path
Picks one steady-state step: the period between two consecutive starts of node1 (pp0) compute.
"""
import gzip
import json
import sys

MERGE_GAP_US = 2000.0   # kernel gaps shorter than this are inside one forward pass
MIN_BURST_US = 15000.0  # ignore tiny fragments


def busy_intervals(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    ev = data["traceEvents"] if isinstance(data, dict) else data
    k = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                and "nccl" not in e["name"].lower()], key=lambda e: e["ts"])
    iv = []
    for e in k:
        s, en = e["ts"], e["ts"] + e["dur"]
        if iv and s <= iv[-1][1] + MERGE_GAP_US:
            iv[-1][1] = max(iv[-1][1], en)
        else:
            iv.append([s, en])
    return [x for x in iv if x[1] - x[0] >= MIN_BURST_US], k[0]["ts"]


res = {}; tfirst = {}
for a in sys.argv[1:]:
    label, path = a.split("=", 1)
    res[label], tfirst[label] = busy_intervals(path)
labels = list(res)
tref = min(tfirst.values())
res = {l: [[s - tref, e - tref] for s, e in res[l]] for l in labels}
# node1 bursts in steady state: use a burst in the middle of the trace
b0 = res[labels[0]]
starts = [x[0] for x in b0 if 40e6 < x[0] < 80e6]  # middle of the run
t0 = starts[0]
period = starts[1] - starts[0]
print(f"step start t0 (node1 burst start), period = {period / 1e3:.1f} ms")
# print all busy intervals of each stage that overlap [t0, t0 + period)
rel = {}
for l in labels:
    segs = []
    for s, en in res[l]:
        if en <= t0 or s >= t0 + period:
            continue
        segs.append((max(s, t0) - t0, min(en, t0 + period) - t0))
    rel[l] = segs
    total = sum(e - s for s, e in segs) / 1e3
    print(f"{l}: busy {total:5.1f} ms in this step, intervals (ms): " + ", ".join(f"[{s / 1e3:.0f}, {e / 1e3:.0f}]" for s, e in segs))
# ASCII grid: 5 ms per char
cells = int(round(period / 5e3))
print()
print("每格 5 毫秒，# = 执行计算，. = 没有计算；| 是每 25 毫秒的分格刻度")
print("时间(毫秒) " + "".join(f"{i * 5:<5d}" for i in range(0, cells, 5)))
for l in labels:
    row = []
    for i in range(cells):
        a, b = i * 5e3, (i + 1) * 5e3
        cover = sum(max(0.0, min(b, e) - max(a, s)) for s, e in rel[l])
        row.append("#" if cover >= 2.5e3 else ".")
    s = "".join(row)
    print(f"{l:7s}    " + s)
print()
# all-idle intervals
allidle = []
cur = None
for i in range(cells):
    a, b = i * 5e3, (i + 1) * 5e3
    any_busy = any(min(b, e) > max(a, s) for l in labels for s, e in rel[l])
    if not any_busy:
        if cur is None:
            cur = [a, b]
        else:
            cur[1] = b
    elif cur is not None:
        allidle.append(cur)
        cur = None
if cur is not None:
    allidle.append(cur)
print("all three nodes idle (5 ms grid): " + ", ".join(f"[{s / 1e3:.0f}, {e / 1e3:.0f}] ms" for s, e in allidle))
