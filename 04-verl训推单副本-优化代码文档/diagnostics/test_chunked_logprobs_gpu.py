"""CPU check: chunked_log_probs_from_logits equals Megatron's vocab_parallel_cross_entropy path (TP=1)."""

import os

if os.environ.get("TEST_DEVICE", "cpu") == "cpu":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29711")

import torch

torch.manual_seed(0)
import verl.workers.engine.megatron.utils.tensor_parallel as tp  # noqa: E402

import torch.distributed as dist  # noqa: E402

dist.init_process_group("gloo", rank=0, world_size=1)
tp.mpu.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
tp.mpu.get_tensor_model_parallel_world_size = lambda: 1

import os as _os
dev = _os.environ.get("TEST_DEVICE", "cpu")
T, V, C = 300, 248320, 64
logits = (torch.randn(1, T, V, dtype=torch.float32, device=dev) * 7).requires_grad_(True)
labels = torch.randint(0, V, (1, T), device=dev)

ref = tp.vocab_parallel_log_probs_from_logits(logits.detach().clone(), labels)
out = tp.chunked_log_probs_from_logits(logits.detach().clone(), labels, C)
print("forward max abs diff:", (ref - out).abs().max().item(), "ref range", ref.min().item(), ref.max().item())

g = torch.randn_like(ref)
a = logits.detach().clone().requires_grad_(True)
b = logits.detach().clone().requires_grad_(True)
ref_grad = torch.autograd.grad((tp.vocab_parallel_log_probs_from_logits(a, labels) * g).sum(), a)[0]
new_grad = torch.autograd.grad((tp.chunked_log_probs_from_logits(b, labels, C) * g).sum(), b)[0]
print("backward max abs diff:", (ref_grad - new_grad).abs().max().item(), "grad scale", ref_grad.abs().max().item())
assert torch.allclose(ref, out, atol=1e-5, rtol=1e-6)
# the gradient is returned in bf16, the dtype the linear-layer backward would cast it to anyway
rel = ((ref_grad - new_grad).abs() / ref_grad.abs().clamp_min(1e-3)).max().item()
print("backward max relative diff:", rel)
assert rel < 1e-2

# no-grad path and odd chunk boundary
with torch.no_grad():
    out2 = tp.chunked_log_probs_from_logits(logits.detach(), labels, 1000)
assert torch.allclose(ref, out2, atol=1e-5, rtol=1e-6)
print("CPU_OK")
