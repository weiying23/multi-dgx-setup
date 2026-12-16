from types import SimpleNamespace

import pytest

from verl.workers.rollout.vllm.vllm_async_server import vLLMReplica


def _server_env(monkeypatch, pp, override=None, base="0"):
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", base)
    if override is None:
        monkeypatch.delenv("VERL_VLLM_PP_NCCL_CUMEM_ENABLE", raising=False)
    else:
        monkeypatch.setenv("VERL_VLLM_PP_NCCL_CUMEM_ENABLE", override)
    replica = vLLMReplica.__new__(vLLMReplica)
    replica.config = SimpleNamespace(pipeline_model_parallel_size=pp)
    return replica._get_server_env_vars([])


def test_pp_cumem_override_is_opt_in(monkeypatch):
    assert _server_env(monkeypatch, pp=3)["NCCL_CUMEM_ENABLE"] == "0"
    assert _server_env(monkeypatch, pp=3, override="1")["NCCL_CUMEM_ENABLE"] == "1"


def test_pp_cumem_override_does_not_change_pp1(monkeypatch):
    assert _server_env(monkeypatch, pp=1, override="1")["NCCL_CUMEM_ENABLE"] == "0"


def test_pp_cumem_override_rejects_invalid_value(monkeypatch):
    with pytest.raises(ValueError, match="must be '0' or '1'"):
        _server_env(monkeypatch, pp=3, override="auto")
