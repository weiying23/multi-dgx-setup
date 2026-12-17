#!/usr/bin/env bash
# Sample host-visible unified memory and GPU utilization without touching model files.
set -uo pipefail
OUTPUT=${1:?usage: monitor_nodes.sh OUTPUT_JSONL [INTERVAL_SECONDS]}
INTERVAL=${2:-10}
mkdir -p "$(dirname "$OUTPUT")"
read -r -d '' CODE <<'PY' || true
import json, subprocess, time
fields = {}
with open("/proc/meminfo") as stream:
    for line in stream:
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SwapTotal", "SwapFree"}:
            fields[key] = int(value.strip().split()[0]) * 1024
try:
    utilization = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True
    ).strip()
except Exception:
    utilization = None
print(json.dumps({"time": time.time(), "meminfo_bytes": fields, "gpu_utilization_percent": utilization}))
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
