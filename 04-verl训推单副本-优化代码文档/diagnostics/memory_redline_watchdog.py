#!/usr/bin/env python3
"""Stop a running 122B acceptance run when any node's used memory exceeds a red line.

Reads only the tail of the per-node memory-detail JSONL written by monitor_memory_detail.sh
(`MemTotal - MemAvailable`, same accounting as the archived peaks). On a breach it stops the Ray
job from inside the q38-mg container and records the offending sample.

Usage: memory_redline_watchdog.py RUN_NAME RED_LINE_GIB LOG_PATH
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/shanhaizhibian/yw/learning/pp3-single-opt")
RAY = "/workspace/learning/verl/.venv-gb10/bin/ray"
GIB = 2**30


def latest_used_per_node(path: Path, tail_bytes: int = 3_000_000) -> dict:
    used = {}
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - tail_bytes))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return used
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
            mi = d["meminfo_bytes"]
        except Exception:
            continue
        used[d.get("node", "?")] = (mi["MemTotal"] - mi["MemAvailable"]) / GIB
    return used


def stop_job(run: str, log: Path, stop_log: Path) -> str:
    job = ""
    try:
        text = log.read_text(errors="replace")[-400_000:]
        import re

        m = re.findall(r"raysubmit_[A-Za-z0-9]+", text)
        job = m[-1] if m else ""
    except OSError:
        pass
    if not job:
        return job
    # `ray` is not on the container's default PATH and the client needs the cluster's auth mode;
    # both are taken from the launcher.
    cmd = [
        "docker",
        "exec",
        "-e",
        "RAY_AUTH_MODE=disabled",  # the cluster was started with authentication disabled
        "q38-mg",
        RAY,
        "job",
        "stop",
        job,
        "--address=http://192.168.0.1:8265",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        result = {"cmd": cmd, "rc": proc.returncode, "stdout": proc.stdout[-500:], "stderr": proc.stderr[-500:]}
    except Exception as exc:  # keep the failure visible in the record
        result = {"cmd": cmd, "error": repr(exc)}
    stop_log.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return job


def main() -> int:
    run, red_line, log_path = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
    detail = ROOT / "logs" / f"{run}.memory-detail.jsonl"
    peak = {}
    while True:
        status = ROOT / "results/qwen35_122b_bringup_20261218/acceptance/runs" / run / "status.txt"
        used = latest_used_per_node(detail)
        for node, value in used.items():
            peak[node] = max(peak.get(node, 0.0), value)
        over = {n: v for n, v in used.items() if v > red_line}
        if over:
            job = stop_job(
                run,
                ROOT / "results/qwen35_122b_bringup_20261218/acceptance/runs" / run / "run.log",
                log_path.with_name(log_path.stem + ".stop.json"),
            )
            log_path.write_text(
                json.dumps(
                    {
                        "run": run,
                        "action": "ray_job_stop",
                        "job_id": job,
                        "red_line_gib": red_line,
                        "breach": over,
                        "peak_gib": peak,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            return 2
        if status.exists():  # the acceptance runner writes a terminal status for every outcome
            log_path.write_text(json.dumps({"run": run, "action": "none", "red_line_gib": red_line, "peak_gib": peak}, ensure_ascii=False, indent=2) + "\n")
            return 0
        time.sleep(5)


if __name__ == "__main__":
    raise SystemExit(main())
