"""Per-stage kernel counts and times for one run. usage: stage_table.py <label>=<trace.gz> ... [steps]"""
import collections, gzip, json, sys
steps = None
for a in sys.argv[1:]:
    if "=" not in a: steps = int(a); continue
    label, path = a.split("=", 1)
    with gzip.open(path, "rt") as f: ev = json.load(f)["traceEvents"]
    k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    t0 = min(e["ts"] for e in k); t1 = max(e["ts"] + e["dur"] for e in k)
    comp = [e for e in k if "nccl" not in e["name"].lower()]
    busy = 0.0; cs = ce = comp[0]["ts"]
    for e in sorted(comp, key=lambda e: e["ts"])[1:]:
        if e["ts"] > ce: busy += ce - cs; cs = e["ts"]
        ce = max(ce, e["ts"] + e["dur"])
    busy += ce - cs
    c = collections.Counter(); t = collections.Counter()
    for e in comp:
        n = e["name"]; L = n.lower()
        key = ("topk_gating" if "topkgating" in L else "fused_moe" if "fused_moe_kernel" in n else "moe_lora_other" if ("moe" in L and "lora" not in L) else "lora" if "lora" in L else "dense_gemm" if ("cutlass" in n or "nvjet" in n or "gemm" in L or "cublas" in L) else "gdn" if ("recurrent" in L or "delta_rule" in L or "conv" in L) else "attention" if ("flash" in L or "fmha" in L or "paged" in L or "attention" in L) else "sampling" if ("softmax" in L or "argmax" in L or "topk" in L and "gating" not in L or "multinomial" in L) else "other")
        c[key] += 1; t[key] += e["dur"]
    print(f"== {label}: window {(t1 - t0) / 1e6:.1f} s, compute busy {busy / 1e6:.1f} s ({100 * busy / (t1 - t0):.0f}%)")
    for key in sorted(t, key=lambda x: -t[x]):
        per = f" | per step {t[key] / 1e3 / steps:6.1f} ms x{c[key] / steps:5.1f}" if steps else ""
        print(f"   {key:15s} {t[key] / 1e6:6.2f} s  n={c[key]:6d}{per}")
