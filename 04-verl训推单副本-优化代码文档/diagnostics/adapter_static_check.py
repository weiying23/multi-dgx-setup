"""Static check of a PEFT LoRA adapter: shapes, non-zero deltas, NaN/Inf. Runs on CPU."""

import json
import sys

import torch
from safetensors import safe_open

path = sys.argv[1]
cfg = json.load(open(path.replace("adapter_model.safetensors", "adapter_config.json")))
rows = []
with safe_open(path, framework="pt", device="cpu") as f:
    for k in f.keys():
        t = f.get_tensor(k)
        rows.append((k, tuple(t.shape), str(t.dtype).replace("torch.", ""), int((t != 0).sum()), t.numel(), t.abs().max().item(), bool(torch.isnan(t).any() or torch.isinf(t).any())))
print("tensors:", len(rows), "| lora r:", cfg.get("r"), "alpha:", cfg.get("lora_alpha"), "| target modules:", cfg.get("target_modules"))
kinds = {}
for k, sh, dt, nz, n, mx, bad in rows:
    kind = "lora_A" if "lora_A" in k else "lora_B" if "lora_B" in k else "other"
    s = kinds.setdefault(kind, [0, 0, 0, 0.0, 0])
    s[0] += 1; s[1] += nz; s[2] += n; s[3] = max(s[3], mx); s[4] += int(bad)
for kind, (c, nz, n, mx, bad) in sorted(kinds.items()):
    print(f"{kind}: {c} tensors, non-zero {nz}/{n} ({100.0 * nz / max(n, 1):.2f}%), max|w|={mx:.3e}, tensors with NaN/Inf={bad}")
dtypes = sorted({r[2] for r in rows})
print("dtypes:", dtypes)
shapes = sorted({r[1] for r in rows})
print("distinct shapes:", shapes[:8], "..." if len(shapes) > 8 else "")
for r in rows[:3]:
    print("  e.g.", r[0], r[1], r[2])
nonzero = sum(s[1] for s in kinds.values())
bad = sum(s[4] for s in kinds.values())
print("ADAPTER_STATIC", "PASS" if nonzero > 0 and bad == 0 else "FAIL", f"(non-zero parameters: {nonzero}, tensors with NaN/Inf: {bad})")
