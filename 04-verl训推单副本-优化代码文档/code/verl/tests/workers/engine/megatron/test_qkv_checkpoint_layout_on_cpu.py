# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import json

import pytest

from verl.workers.engine.megatron.utils.checkpoint_manager import _validate_qkv_checkpoint_layout


def _write_manifest(tmp_path, layout):
    (tmp_path / "ckpt_contents.json").write_text(json.dumps({"qkv_storage_layout": layout}), encoding="utf-8")


def test_legacy_checkpoint_only_loads_in_legacy_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", "gqa_interleaved")
    _validate_qkv_checkpoint_layout(str(tmp_path))
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", "projection_contiguous")
    with pytest.raises(ValueError, match="without layout metadata"):
        _validate_qkv_checkpoint_layout(str(tmp_path))


def test_matching_checkpoint_layouts_load(tmp_path, monkeypatch):
    for layout in ("gqa_interleaved", "projection_contiguous"):
        _write_manifest(tmp_path, layout)
        monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", layout)
        _validate_qkv_checkpoint_layout(str(tmp_path))


def test_actor_manifest_is_found_from_worker_checkpoint_root(tmp_path, monkeypatch):
    actor_path = tmp_path / "actor"
    actor_path.mkdir()
    _write_manifest(actor_path, "projection_contiguous")
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", "projection_contiguous")
    _validate_qkv_checkpoint_layout(str(tmp_path))


@pytest.mark.parametrize(
    ("saved", "current"),
    [("gqa_interleaved", "projection_contiguous"), ("projection_contiguous", "gqa_interleaved")],
)
def test_cross_layout_resume_is_rejected(tmp_path, monkeypatch, saved, current):
    _write_manifest(tmp_path, saved)
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", current)
    with pytest.raises(ValueError, match="QKV checkpoint layout mismatch"):
        _validate_qkv_checkpoint_layout(str(tmp_path))
