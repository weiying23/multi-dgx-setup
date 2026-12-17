# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest

from verl.workers.engine.megatron.utils.dist_checkpointing import _replicate_common_metadata


def test_rank_zero_reads_existing_common_metadata(tmp_path, monkeypatch):
    (tmp_path / ".metadata").write_bytes(b"metadata")
    (tmp_path / "metadata.json").write_bytes(b"{}")
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda result, src: None)

    _replicate_common_metadata(str(tmp_path))

    assert (tmp_path / ".metadata").read_bytes() == b"metadata"
    assert (tmp_path / "metadata.json").read_bytes() == b"{}"


def test_nonzero_rank_replicates_only_common_metadata(tmp_path, monkeypatch):
    common = {".metadata": b"metadata", "metadata.json": b"{}"}

    def broadcast(result, src):
        result[0] = ("metadata", common)

    monkeypatch.setattr("torch.distributed.get_rank", lambda: 1)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", broadcast)

    _replicate_common_metadata(str(tmp_path))

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == common


def test_missing_rank_zero_metadata_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda result, src: None)

    with pytest.raises(ValueError, match="Cannot read checkpoint common metadata on rank 0"):
        _replicate_common_metadata(str(tmp_path))
