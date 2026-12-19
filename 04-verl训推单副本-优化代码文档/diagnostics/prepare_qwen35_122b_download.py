#!/usr/bin/env python3
"""Prepare deterministic, per-node file partitions for the Qwen3.5-122B FP8 download.

The ModelScope manifest (modelscope_manifest.json) is fetched from the official
Qwen/Qwen3.5-122B-A10B-FP8 repository. Every file is pinned by its blob commit
and sha256. Shards are partitioned by projected download time using measured
per-node throughput; small files are fetched on every node for convenience.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST = HERE / "modelscope_manifest.json"

# Measured single-stream ModelScope throughput (bytes/s) on 2026-12-18.
SPEEDS = {
    "node2": 13.5e6,  # primary high-throughput downloader
    "node3": 3.5e6,
    "node1": 3.0e6,
}


def main() -> int:
    raw = json.loads(MANIFEST.read_text())
    files = raw["Data"]["Files"]
    if len(files) != 53:
        raise SystemExit(f"unexpected file count {len(files)}")
    shards = [f for f in files if f["Name"].endswith(".safetensors")]
    small = [f for f in files if not f["Name"].endswith(".safetensors")]
    if len(shards) != 39:
        raise SystemExit(f"unexpected shard count {len(shards)}")
    for f in files:
        if not f.get("Sha256") or not f.get("Size"):
            raise SystemExit(f"manifest entry missing sha/size: {f}")

    assigned = {node: [] for node in SPEEDS}
    assigned_bytes = {node: 0 for node in SPEEDS}
    # Longest-processing-time greedy balance using projected time.
    for f in sorted(shards, key=lambda x: x["Size"], reverse=True):
        node = min(SPEEDS, key=lambda n: (assigned_bytes[n] + f["Size"]) / SPEEDS[n])
        assigned[node].append(f)
        assigned_bytes[node] += f["Size"]

    total = sum(f["Size"] for f in files)
    for node in ("node2", "node3", "node1"):
        part_files = sorted(assigned[node], key=lambda x: x["Name"])
        # Prepend small files so they are available early (and verify manifest).
        files_for_node = sorted(small, key=lambda x: x["Name"]) + part_files
        payload = {
            "node": node,
            "model": "Qwen/Qwen3.5-122B-A10B-FP8",
            "platform": "ModelScope",
            "manifest": MANIFEST.name,
            "files": [
                {
                    "name": f["Name"],
                    "size": f["Size"],
                    "sha256": f["Sha256"],
                    "revision": f["Revision"],
                }
                for f in files_for_node
            ],
        }
        out = HERE / f"partition_{node}.json"
        out.write_text(json.dumps(payload, indent=2))
        shard_bytes = assigned_bytes[node]
        nshards = len(assigned[node])
        eta_min = shard_bytes / SPEEDS[node] / 60
        print(
            f"{node}: shards={nshards:2d} shard_bytes={shard_bytes/1e9:7.3f} GB "
            f"projected={eta_min:5.1f} min at {SPEEDS[node]/1e6:4.1f} MB/s "
            f"(plus {len(small)} small files)"
        )
    print(f"total bytes={total} ({total/1e9:.3f} GB)")

    checksums = "".join(f"{f['Sha256']}  {f['Name']}\n" for f in sorted(files, key=lambda x: x["Name"]))
    (HERE / "checksums.sha256").write_text(checksums)
    print("wrote checksums.sha256", len(checksums))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
