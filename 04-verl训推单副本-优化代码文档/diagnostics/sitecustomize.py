"""Opt-in, read-only vLLM worker memory probes for the isolated PP3 experiment."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
import time

_TARGET = "vllm.v1.worker.gpu_worker"


def _install_probe(module) -> None:
    if not os.getenv("PP3_MEMORY_PROBE") or getattr(module.Worker, "_pp3_memory_probe", False):
        return

    import functools
    import json
    import re
    import socket

    path = os.environ["PP3_MEMORY_PROBE"]
    trim_mode = os.getenv("PP3_MEMORY_PROBE_TRIM", "0")
    current = {"rank": None}

    def snapshot(stage):
        fields = {}
        try:
            with open("/proc/self/smaps_rollup") as f:
                for line in f:
                    match = re.match(r"^([A-Za-z_]+):\s+(\d+) kB", line)
                    if match:
                        fields[match.group(1)] = int(match.group(2)) * 1024
        except (FileNotFoundError, PermissionError, ValueError):
            pass
        record = {
            "time": time.time(),
            "stage": stage,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "host": socket.gethostname(),
            "rank": current["rank"],
            "env": {key: os.getenv(key) for key in ("NCCL_CUMEM_ENABLE", "TORCH_DIST_USE_NCCL2", "PYTORCH_CUDA_ALLOC_CONF")},
            "rollup": fields,
        }
        if stage in {"distributed_after", "model_load_after", "load_model_after", "release_after", "profile_after", "kv_after", "warmup_after", "weight_sync_before", "weight_sync_after", "release_sync_after"}:
            mappings = []
            current_map = None
            try:
                with open("/proc/self/smaps") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 5 and re.match(r"^[0-9a-f]+-[0-9a-f]+$", parts[0]):
                            if current_map:
                                mappings.append(current_map)
                            current_map = {"range": parts[0], "perms": parts[1], "path": " ".join(parts[5:]) or "[anonymous]"}
                        elif current_map:
                            match = re.match(r"^(Size|Rss|Pss|Private_Clean|Private_Dirty|Anonymous):\s+(\d+) kB", line)
                            if match:
                                current_map[match.group(1)] = int(match.group(2)) * 1024
                if current_map:
                    mappings.append(current_map)
            except (FileNotFoundError, PermissionError, ValueError):
                mappings = []
            anonymous = [m for m in mappings if m.get("Private_Dirty", 0) and (m["path"] == "[anonymous]" or m["path"].startswith(("/dev/", "/memfd:", "[heap]", "[stack]")))]
            record["top_private_anonymous"] = sorted(anonymous, key=lambda m: m.get("Private_Dirty", 0), reverse=True)[:15]
            categories = {}
            for item in anonymous:
                name = item["path"]
                if name == "[anonymous]":
                    category = "anonymous"
                elif name.startswith(("/dev/nvidia", "/dev/dri")):
                    category = "gpu_device"
                elif name.startswith("/memfd:"):
                    category = "memfd"
                else:
                    category = name
                categories[category] = categories.get(category, 0) + item.get("Private_Dirty", 0)
            record["private_anonymous_categories"] = dict(sorted(categories.items(), key=lambda kv: kv[1], reverse=True))
        with open(path, "a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def remember(args):
        if args and hasattr(args[0], "rank"):
            current["rank"] = args[0].rank
        elif len(args) >= 4:
            current["rank"] = args[3]

    def wrap(name, before=None, after=None):
        original = getattr(module.Worker, name)
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            remember(args)
            if before:
                snapshot(before)
            result = original(*args, **kwargs)
            if after:
                snapshot(after)
            return result
        setattr(module.Worker, name, wrapped)

    wrap("__init__", after="worker_init_after")
    wrap("init_device", before="init_device_before", after="init_device_after")
    wrap("load_model", before="load_model_before", after="load_model_after")
    wrap("determine_available_memory", before="profile_before", after="profile_after")
    wrap("initialize_from_config", before="kv_before", after="kv_after")
    wrap("compile_or_warm_up_model", before="warmup_before", after="warmup_after")

    original_load = module.Worker.load_model
    # load_model was wrapped above; instrument its bound model runner at entry.
    @functools.wraps(original_load)
    def load_with_inner_probe(self, *args, **kwargs):
        original_runner_load = self.model_runner.load_model
        @functools.wraps(original_runner_load)
        def runner_load(*args, **kwargs):
            result = original_runner_load(*args, **kwargs)
            snapshot("model_load_after")
            return result
        self.model_runner.load_model = runner_load
        try:
            result = original_load(self, *args, **kwargs)
        finally:
            self.model_runner.load_model = original_runner_load
        def release(stage):
            import ctypes
            import gc
            import torch
            gc.collect()
            empty_host_cache = getattr(torch.accelerator, "empty_host_cache", None)
            if empty_host_cache is not None:
                empty_host_cache()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
            snapshot(stage)
        if trim_mode in {"1", "load", "all"}:
            release("release_after")
        if not getattr(self, "_pp3_sync_probe", False) and hasattr(self, "update_weights_from_ipc"):
            original_update = self.update_weights_from_ipc
            @functools.wraps(original_update)
            def update_with_probe(*args, **kwargs):
                snapshot("weight_sync_before")
                result = original_update(*args, **kwargs)
                snapshot("weight_sync_after")
                if trim_mode in {"sync", "all"}:
                    release("release_sync_after")
                return result
            self.update_weights_from_ipc = update_with_probe
            self._pp3_sync_probe = True
        return result
    module.Worker.load_model = load_with_inner_probe

    for global_name, stage in (("init_worker_distributed_environment", "distributed_after"), ("init_workspace_manager", "workspace_after")):
        original = getattr(module, global_name, None)
        if original is None:
            continue
        @functools.wraps(original)
        def wrapped_global(*args, __original=original, __stage=stage, **kwargs):
            result = __original(*args, **kwargs)
            snapshot(__stage)
            return result
        setattr(module, global_name, wrapped_global)
    module.Worker._pp3_memory_probe = True


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        _install_probe(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            sys.meta_path.insert(0, self)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


if os.getenv("PP3_MEMORY_PROBE") and _TARGET not in sys.modules:
    sys.meta_path.insert(0, _Finder())
