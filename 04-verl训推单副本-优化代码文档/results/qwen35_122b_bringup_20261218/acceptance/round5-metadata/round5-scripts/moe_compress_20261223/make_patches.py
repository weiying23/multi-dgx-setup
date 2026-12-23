from pathlib import Path
d=Path('/tmp/opencode/moe_compress_20261223')
# ---- fused_moe.py ----
s=(d/'fused_moe.orig.py').read_text()
old='''    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,'''
new='''    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    b_comp_scale_ptr,
    topk_weights_ptr,'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bbe,  # bias expert stride
    stride_bbn,  # bias N stride'''
new='''    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_cse,  # compressed-BF16 block-scale expert stride
    stride_csn,  # compressed-BF16 block-scale N-block stride
    stride_csk,  # compressed-BF16 block-scale K-block stride
    stride_bbe,  # bias expert stride
    stride_bbn,  # bias N stride'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    # Tensor-descriptor path for the A gather and B load in the K-loop.
    USE_TD: tl.constexpr = False,
):'''
new='''    # Tensor-descriptor path for the A gather and B load in the K-loop.
    USE_TD: tl.constexpr = False,
    # In-place FP8-storage / BF16-exact-weight path (MoE compressor).
    USE_COMP_BF16: tl.constexpr = False,
):'''
assert s.count(old)==1; s=s.replace(old,new)
old='''        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # We accumulate along the K dimension.'''
new='''        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        if USE_COMP_BF16:
            tl.static_assert(not SWAP_AB)
            # b is FP8 [BLOCK_K, BLOCK_N]; each tile lies inside one 128x128
            # block, dequantize with its single block scale to exact BF16.
            n_block = (pid_n * BLOCK_SIZE_N) // 128
            k_block = (k * BLOCK_SIZE_K) // 128
            sc = tl.load(
                b_comp_scale_ptr
                + off_experts * stride_cse
                + n_block * stride_csn
                + k_block * stride_csk
            ).to(tl.float32)
            b = (b.to(tl.float32) * sc).to(tl.bfloat16)
        # We accumulate along the K dimension.'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    per_channel_quant: bool,
    block_shape: list[int] | None = None,
    B_bias: torch.Tensor | None = None,
):
    assert topk_weights is not None or not mul_routed_weight'''
new='''    per_channel_quant: bool,
    block_shape: list[int] | None = None,
    B_bias: torch.Tensor | None = None,
    B_comp_scale: torch.Tensor | None = None,
):
    assert topk_weights is not None or not mul_routed_weight'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)'''
new='''    use_comp_bf16 = B_comp_scale is not None
    K_logical = B.size(2)
    if use_comp_bf16:
        if use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16:
            raise ValueError("compressed BF16 path cannot mix quantization flags")
        B_kernel = B.view(torch.uint8).view(torch.float8_e4m3fn)
    else:
        B_kernel = B

    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    fused_moe_kernel[grid](
        A,
        B,
        C,
        B_bias,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),
        B.size(2),
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
        A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
        B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
        B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_bias.stride(0) if B_bias is not None else 0,
        B_bias.stride(1) if B_bias is not None else 0,'''
new='''    fused_moe_kernel[grid](
        A,
        B_kernel,
        C,
        B_bias,
        A_scale,
        B_scale,
        B_comp_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B_kernel.size(1),
        K_logical,
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B_kernel.stride(0),
        B_kernel.stride(2),
        B_kernel.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
        A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
        B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
        B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_comp_scale.stride(0) if B_comp_scale is not None else 0,
        B_comp_scale.stride(1) if B_comp_scale is not None else 0,
        B_comp_scale.stride(2) if B_comp_scale is not None else 0,
        B_bias.stride(0) if B_bias is not None else 0,
        B_bias.stride(1) if B_bias is not None else 0,'''
assert s.count(old)==1; s=s.replace(old,new)
old='''        SWAP_AB=SWAP_AB,
        USE_TD=use_td,
        **config,'''
new='''        SWAP_AB=SWAP_AB,
        USE_TD=use_td,
        USE_COMP_BF16=use_comp_bf16,
        **config,'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    config = config.copy()
    config["SPLIT_K"] = 1
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")'''
new='''    config = config.copy()
    config["SPLIT_K"] = 1
    if use_comp_bf16:
        if config["BLOCK_SIZE_N"] > 128 or 128 % config["BLOCK_SIZE_N"] != 0:
            config["BLOCK_SIZE_N"] = 64
        if config["BLOCK_SIZE_K"] > 128 or 128 % config["BLOCK_SIZE_K"] != 0:
            config["BLOCK_SIZE_K"] = 128
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")'''
assert s.count(old)==1; s=s.replace(old,new)
(d/'fused_moe.patched.py').write_text(s)

# ---- triton_moe.py ----
s=(d/'triton_moe.orig.py').read_text()
old='''from vllm.utils.multi_stream_utils import maybe_execute_in_parallel


class TritonExperts'''
new='''from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

# Optional compressed BF16-exact MoE path: data_ptr(w13/w2) -> block scales.
_COMPRESSED_MOE_SCALES: dict[int, torch.Tensor] = {}


def register_compressed_moe_scales(mapping: dict[int, torch.Tensor]) -> None:
    _COMPRESSED_MOE_SCALES.update(mapping)


class TritonExperts'''
assert s.count(old)==1; s=s.replace(old,new)
old='''        def _base_w13_fn():
            invoke_fused_moe_triton_kernel('''
new='''        w1_comp_scale = _COMPRESSED_MOE_SCALES.get(w1.data_ptr())
        w2_comp_scale = _COMPRESSED_MOE_SCALES.get(w2.data_ptr())

        def _base_w13_fn():
            invoke_fused_moe_triton_kernel('''
assert s.count(old)==1; s=s.replace(old,new)
old='''                block_shape=self.block_shape,
                B_bias=self.w1_bias,
            )'''
new='''                block_shape=self.block_shape,
                B_bias=self.w1_bias,
                B_comp_scale=w1_comp_scale,
            )'''
assert s.count(old)==1; s=s.replace(old,new)
old='''                block_shape=self.block_shape,
                B_bias=self.w2_bias,
            )'''
new='''                block_shape=self.block_shape,
                B_bias=self.w2_bias,
                B_comp_scale=w2_comp_scale,
            )'''
assert s.count(old)==1; s=s.replace(old,new)
(d/'triton_moe.patched.py').write_text(s)
print("patched ok")
