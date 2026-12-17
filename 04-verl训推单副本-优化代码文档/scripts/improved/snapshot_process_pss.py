#!/usr/bin/env python3
"""Capture PSS/RSS for active verl/vLLM processes on the current node."""

import json
import os
import re
import time
from pathlib import Path

PATTERNS = ("TaskRunner", "WorkerDict", "vLLMHttpServer", "EngineCore", "VLLM::Worker", "VllmWorker", "AgentLoopWorker")
current_pid = os.getpid()
rows = []
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit() or int(entry.name) == current_pid:
        continue
    try:
        command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        comm = (entry / "comm").read_text().strip()
        if not any(pattern in command or pattern in comm for pattern in PATTERNS):
            continue
        fields = {}
        for line in (entry / "smaps_rollup").read_text().splitlines():
            if line.startswith(("Rss:", "Pss:", "Private_Clean:", "Private_Dirty:")):
                key, value = line.split(":", 1)
                fields[key] = int(value.strip().split()[0]) * 1024
        row = {
            "pid": int(entry.name),
            "comm": comm,
            "command": command[:500],
            **fields,
        }
        if comm.startswith("VLLM::Worker"):
            mappings = []
            current = None
            for line in (entry / "smaps").read_text().splitlines():
                if re.match(r"^[0-9a-f]+-[0-9a-f]+\s", line):
                    if current:
                        mappings.append(current)
                    current = {"mapping": line, "Pss": 0}
                elif current and line.startswith(("Size:", "Rss:", "Pss:", "Private_Clean:", "Private_Dirty:")):
                    key, value = line.split(":", 1)
                    current[key] = int(value.strip().split()[0]) * 1024
            if current:
                mappings.append(current)
            row["largest_mappings"] = sorted(mappings, key=lambda item: item["Pss"], reverse=True)[:12]
        rows.append(row)
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
print(json.dumps({"time": time.time(), "processes": rows}, indent=2))
