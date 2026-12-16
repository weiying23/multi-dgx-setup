# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""One-shot, same-node CUDA IPC export of Megatron-owned frozen base tensors."""

import logging
import os
import threading

import torch
import zmq
from torch.multiprocessing.reductions import reduce_tensor

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def base_ipc_endpoint(job_id: str, pp_rank: int) -> str:
    return f"ipc:///tmp/rl-megatron-base-{job_id}-pp-{pp_rank}.sock"


class MegatronBaseIPCServer:
    """Retain source tensors and serve their direct CUDA IPC handles once."""

    def __init__(self, weights: list[tuple[str, torch.Tensor]], endpoint: str):
        if not weights:
            raise ValueError("Cannot export an empty Megatron base stage")
        self.weights = weights
        self.endpoint = endpoint
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(endpoint)
        # CUDA IPC exports storage handles, not stream-ordered values. Finish all
        # producer-side checkpoint copies before another process can read them.
        torch.cuda.synchronize()
        payload = []
        for name, tensor in weights:
            if not tensor.is_cuda or not tensor.is_contiguous() or tensor.requires_grad:
                raise ValueError(f"Invalid direct base IPC source: {name}")
            payload.append({"name": name, "handle": reduce_tensor(tensor)})
        self._payload = payload
        self._thread = threading.Thread(target=self._serve_once, name="megatron-base-ipc", daemon=True)

    def start(self) -> None:
        self._thread.start()
        logger.info("Megatron base IPC ready at %s with %d tensors", self.endpoint, len(self.weights))

    def _serve_once(self) -> None:
        try:
            request = self.socket.recv_json()
            if request.get("op") != "bind_base":
                raise ValueError(f"Unknown base IPC request: {request}")
            self.socket.send_pyobj({"tensors": self._payload})
            logger.info("Megatron base IPC handles delivered at %s", self.endpoint)
        except Exception:
            logger.exception("Megatron base IPC server failed at %s", self.endpoint)
            raise
        finally:
            self.socket.close(0)


def request_base_ipc(endpoint: str, pp_rank: int, timeout_ms: int = 300_000):
    context = zmq.Context.instance()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
    try:
        socket.connect(endpoint)
        socket.send_json({"op": "bind_base", "pp_rank": pp_rank})
        response = socket.recv_pyobj()
        return response["tensors"]
    finally:
        socket.close(0)
