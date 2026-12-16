#!/usr/bin/env bash
# Detailed read-only unified-memory attribution across the three experiment nodes.
set -uo pipefail
OUTPUT=${1:?usage: monitor_memory_detail.sh OUTPUT_JSONL [INTERVAL_SECONDS]}
INTERVAL=${2:-2}
mkdir -p "$(dirname "$OUTPUT")"
read -r -d '' CODE <<'PY' || true
import glob
import json
import os
import subprocess
import time

MEMINFO_KEYS = {
    "MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SwapCached",
    "Active", "Inactive", "AnonPages", "Mapped", "Shmem", "KReclaimable",
    "Slab", "SReclaimable", "SUnreclaim", "PageTables", "KernelStack",
    "SwapTotal", "SwapFree", "HugePages_Total", "Hugepagesize",
}
fields = {}
with open("/proc/meminfo") as stream:
    for line in stream:
        key, value = line.split(":", 1)
        if key in MEMINFO_KEYS:
            fields[key] = int(value.strip().split()[0]) * 1024

processes = []
for path in glob.glob("/proc/[0-9]*"):
    pid = int(path.rsplit("/", 1)[1])
    try:
        with open(path + "/cmdline", "rb") as stream:
            cmd = stream.read().replace(b"\0", b" ").decode(errors="replace")[:500]
        if not cmd:
            continue
        status = {}
        with open(path + "/status") as stream:
            for line in stream:
                if line.startswith(("Name:", "PPid:", "VmRSS:", "RssAnon:", "RssFile:", "RssShmem:")):
                    key, value = line.split(":", 1)
                    status[key] = value.strip()
        smaps = {}
        try:
            with open(path + "/smaps_rollup") as stream:
                for line in stream:
                    if line.startswith(("Rss:", "Pss:", "Pss_Anon:", "Pss_File:", "Pss_Shmem:", "Private_Clean:", "Private_Dirty:")):
                        key, value = line.split(":", 1)
                        smaps[key] = int(value.strip().split()[0]) * 1024
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
        processes.append({
            "pid": pid,
            "ppid": int(status.get("PPid", "0")),
            "name": status.get("Name", ""),
            "rss_bytes": int(status.get("VmRSS", "0 kB").split()[0]) * 1024,
            "rss_anon_bytes": int(status.get("RssAnon", "0 kB").split()[0]) * 1024,
            "rss_file_bytes": int(status.get("RssFile", "0 kB").split()[0]) * 1024,
            "rss_shmem_bytes": int(status.get("RssShmem", "0 kB").split()[0]) * 1024,
            "pss_bytes": smaps.get("Pss"),
            "pss_anon_bytes": smaps.get("Pss_Anon"),
            "pss_file_bytes": smaps.get("Pss_File"),
            "pss_shmem_bytes": smaps.get("Pss_Shmem"),
            "private_dirty_bytes": smaps.get("Private_Dirty"),
            "cmd": cmd,
        })
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
        continue
processes.sort(key=lambda row: row["rss_bytes"], reverse=True)

def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except Exception as exc:
        return "ERROR: " + repr(exc)

shm = os.statvfs("/dev/shm")
print(json.dumps({
    "time": time.time(),
    "meminfo_bytes": fields,
    "gpu": command_output(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]),
    "gpu_processes": command_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]),
    "dev_shm_bytes": {"total": shm.f_blocks * shm.f_frsize, "free": shm.f_bfree * shm.f_frsize, "available": shm.f_bavail * shm.f_frsize},
    "processes": processes[:30],
}, separators=(",", ":")), flush=True)
PY
printf -v QUOTED_CODE '%q' "$CODE"
while true; do
  for target in node1 node2 node3; do
    if [[ $target == node1 ]]; then
      sample=$(docker exec q38-mg python3 -c "$CODE" 2>/dev/null) || continue
    else
      sample=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$target" "docker exec q38-mg python3 -c $QUOTED_CODE" 2>/dev/null) || continue
    fi
    python3 -c 'import json,sys; r=json.loads(sys.argv[1]); r["node"]=sys.argv[2]; print(json.dumps(r,separators=(",",":")),flush=True)' "$sample" "$target" >> "$OUTPUT"
  done
  sleep "$INTERVAL"
done
