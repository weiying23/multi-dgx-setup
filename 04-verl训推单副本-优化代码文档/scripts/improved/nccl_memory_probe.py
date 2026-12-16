"""Minimal three-rank NCCL memory probe; does not load a model or checkpoint."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

import ray


@ray.remote(num_gpus=1)
class NCCLProbe:
    def run(self, rank: int, master_addr: str, master_port: int) -> list[dict]:
        import torch
        import torch.distributed as dist

        records = []

        def snapshot(stage: str) -> None:
            free, total = torch.cuda.mem_get_info()
            output = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
            )
            own_mib = None
            for line in output.splitlines():
                match = re.match(r"\s*(\d+),\s*(\d+)\s*$", line)
                if match and int(match.group(1)) == os.getpid():
                    own_mib = int(match.group(2))
            records.append({
                "time": time.time(),
                "stage": stage,
                "rank": rank,
                "pid": os.getpid(),
                "used_gib": (total - free) / 1024**3,
                "own_gpu_gib": None if own_mib is None else own_mib / 1024,
                "torch_allocated_gib": torch.cuda.memory_allocated() / 1024**3,
                "torch_reserved_gib": torch.cuda.memory_reserved() / 1024**3,
                "env": {key: os.getenv(key) for key in (
                    "NCCL_CUMEM_ENABLE", "NCCL_NVLS_ENABLE", "NCCL_MNNVL_ENABLE", "NCCL_RMA_ENABLE",
                    "NCCL_NET", "NCCL_BUFFSIZE", "NCCL_MAX_NCHANNELS", "NCCL_MIN_NCHANNELS",
                )},
            })

        snapshot("cuda_initialized")
        dist.init_process_group(
            "nccl", init_method=f"tcp://{master_addr}:{master_port}", rank=rank, world_size=3
        )
        dist.barrier()
        snapshot("process_group_barrier")
        tensor = torch.ones((1024,), dtype=torch.float32, device="cuda")
        dist.all_reduce(tensor)
        torch.cuda.synchronize()
        snapshot("all_reduce")
        return records


def main() -> None:
    env = {key: os.environ[key] for key in os.environ if key.startswith(("NCCL_", "RAY_"))}
    env.setdefault("RAY_AUTH_MODE", "disabled")
    ray.init(address="192.168.0.1:6379", runtime_env={"env_vars": env})
    probes = [NCCLProbe.remote() for _ in range(3)]
    futures = [probe.run.remote(rank, "192.168.0.1", int(os.getenv("NCCL_PROBE_PORT", "29761"))) for rank, probe in enumerate(probes)]
    results = ray.get(futures, timeout=180)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
