#!/usr/bin/env python3
"""Compress and index raw MemTotal/MemAvailable time series for recomputation."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    *[f"perfmem-3b-native-t1-20261217-{s}" for s in "abcde"],
    *[f"perfmem-3b-native-piecewise-20261217-{s}" for s in "abcde"],
    *[f"perfmem-3b-shared-t1-20261217-{s}" for s in "abcde"],
    *[f"perfmem-3b-native-aligned-20261217-{s}" for s in "abcde"],
    *[f"perfmem-27b-native-20261217-{s}" for s in "abcde"],
    *[f"perfmem-27b-native-gdn-triton-20261217-{s}" for s in "abcde"],
    *[f"perfmem-27b-shared-20261217-{s}" for s in "abcde"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/memory_series")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = {
        "note": "Compact raw 2-second monitor series: each gzip JSONL record contains node, time, MemTotal, MemAvailable (bytes). Derived used = MemTotal - MemAvailable in GiB. Source full samples (including processes/gpu fields) remain in logs/<run>.memory-detail.jsonl; compact archive preserves exact MemTotal/MemAvailable for recomputation.",
        "runs": {},
    }
    for run in RUNS:
        src = args.root / "logs" / f"{run}.memory-detail.jsonl"
        if not src.exists():
            continue
        dst = args.out_dir / f"{run}.memory-detail.jsonl.gz"
        rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
        with gzip.open(dst, "wt", compresslevel=9) as fo:
            for r in rows:
                m = r["meminfo_bytes"]
                fo.write(json.dumps({"node": r["node"], "time": r["time"], "MemTotal": m["MemTotal"], "MemAvailable": m["MemAvailable"]}, separators=(",", ":")) + "\n")
        by_node = {}
        for r in rows:
            by_node.setdefault(r["node"], []).append(r["time"])
        index["runs"][run] = {
            "archive": str(dst.relative_to(args.root)),
            "source": str(src.relative_to(args.root)),
            "samples": len(rows),
            "nodes": sorted(by_node),
            "per_node_samples": {k: len(v) for k, v in sorted(by_node.items())},
            "first_time": min(r["time"] for r in rows),
            "last_time": max(r["time"] for r in rows),
            "has_meminfo_bytes": all("meminfo_bytes" in r and "MemTotal" in r["meminfo_bytes"] and "MemAvailable" in r["meminfo_bytes"] for r in rows),
            "fields": ["node", "time", "MemTotal", "MemAvailable"],
        }
        print(run, len(rows), dst)
    (args.out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
