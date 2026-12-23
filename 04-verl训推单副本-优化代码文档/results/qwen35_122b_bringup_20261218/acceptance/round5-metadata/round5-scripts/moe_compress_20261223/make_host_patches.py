from pathlib import Path
d=Path('/tmp/opencode/moe_compress_20261223')
# vllm_utils
s=(d/'vllm_utils.orig.py').read_text()
old='''                if is_quantized_model(self.model_runner.vllm_config):
                    for model in self._iter_all_models():
                        reset_uncalibrated_kv_cache_scales(model)
                        refresh_rocm_attention_weight_caches(model)

    def _apply_buffer_updates_all_models(self, buffer_updates, main_named_buffers):'''
new='''                if is_quantized_model(self.model_runner.vllm_config):
                    for model in self._iter_all_models():
                        reset_uncalibrated_kv_cache_scales(model)
                        refresh_rocm_attention_weight_caches(model)
        if os.getenv("VERL_MOE_FP8_INPLACE") == "1":
            self._register_moe_fp8_inplace_scales()

    def _register_moe_fp8_inplace_scales(self):
        """Register official 128x128 block scales for in-place FP8 MoE weights."""
        if getattr(self, "_moe_fp8_scales_registered", False):
            return
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            register_compressed_moe_scales,
        )

        scales_path = os.getenv("VERL_MOE_FP8_SCALES_PATH", "/tmp/fp8_moe_scales.pt")
        pat = re.compile(
            r"layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.(gate_proj|up_proj|down_proj)\\.weight$"
        )
        raw = torch.load(scales_path, map_location="cpu", weights_only=True)
        by_key = {}
        for k, v in raw.items():
            m = pat.search(k)
            if m is not None:
                by_key[(int(m.group(1)), int(m.group(2)), m.group(3))] = v
        del raw
        mapping = {}
        for model in self._iter_all_models():
            for name, param in model.named_parameters(remove_duplicate=False):
                if not (name.endswith(".w13_weight") or name.endswith(".w2_weight")):
                    continue
                lm = _LAYER_RE.search(name)
                if lm is None or param.ndim != 3:
                    continue
                layer = int(lm.group(1))
                E, N, K = param.shape
                if E != 256 or N % 128 or K % 128:
                    continue
                if name.endswith(".w13_weight"):
                    mats = []
                    for e in range(E):
                        g = by_key.get((layer, e, "gate_proj"))
                        u = by_key.get((layer, e, "up_proj"))
                        if g is None or u is None:
                            raise RuntimeError(f"Missing official FP8 scale layer={layer} expert={e} gate/up")
                        mats.append(torch.cat((g, u), dim=0))
                    sc = torch.stack(mats, dim=0)
                else:
                    mats = []
                    for e in range(E):
                        d = by_key.get((layer, e, "down_proj"))
                        if d is None:
                            raise RuntimeError(f"Missing official FP8 scale layer={layer} expert={e} down")
                        mats.append(d)
                    sc = torch.stack(mats, dim=0)
                if tuple(sc.shape) != (E, N // 128, K // 128):
                    raise RuntimeError(f"Scale shape mismatch for {name}: {tuple(sc.shape)} vs {(E, N//128, K//128)}")
                sc = sc.to(device=param.device, dtype=torch.bfloat16).contiguous()
                mapping[param.data_ptr()] = sc
        if not mapping:
            raise RuntimeError("No MoE w13/w2 parameters found for compressed-scale registration")
        register_compressed_moe_scales(mapping)
        self._moe_fp8_scales_registered = True
        logger.info("MOE_FP8_COMPRESSED_SCALES_REGISTERED count=%d", len(mapping))

    def _apply_buffer_updates_all_models(self, buffer_updates, main_named_buffers):'''
assert s.count(old)==1
s=s.replace(old,new)
(d/'vllm_utils.patched.py').write_text(s)

# engine_workers
s=(d/'engine_workers.orig.py').read_text()
old='''                self._megatron_base_ipc_server = MegatronBaseIPCServer(
                    weights, base_ipc_endpoint(job_id, pp_rank)
                )
                self._megatron_base_ipc_server.start()'''
new='''                self._megatron_base_ipc_server = MegatronBaseIPCServer(
                    weights, base_ipc_endpoint(job_id, pp_rank)
                )
                self._megatron_base_ipc_server.start()
                self._moe_fp8_compressor = None
                if os.getenv("VERL_MOE_FP8_INPLACE") == "1":
                    from verl.workers.engine.megatron.utils.moe_fp8_inplace import MoEWeightCompressor
                    self._moe_fp8_compressor = MoEWeightCompressor(
                        weights,
                        scales_path=os.getenv("VERL_MOE_FP8_SCALES_PATH", "/tmp/fp8_moe_scales.pt"),
                    )'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    def compute_log_prob(self, data: TensorDict) -> TensorDict:
        output = self.actor.infer_batch(data)

        return output.cpu() if output is not None else None'''
new='''    def compute_log_prob(self, data: TensorDict) -> TensorDict:
        if getattr(self, "_moe_fp8_compressor", None) is not None:
            self._moe_fp8_compressor.decompress()
        output = self.actor.infer_batch(data)

        return output.cpu() if output is not None else None'''
assert s.count(old)==1; s=s.replace(old,new)
old='''    def update_actor(self, data: TensorDict) -> TensorDict:
        output = self.actor.train_mini_batch(data=data)
        return output.cpu() if output is not None else None'''
new='''    def update_actor(self, data: TensorDict) -> TensorDict:
        if getattr(self, "_moe_fp8_compressor", None) is not None:
            self._moe_fp8_compressor.decompress()
        output = self.actor.train_mini_batch(data=data)
        return output.cpu() if output is not None else None'''
assert s.count(old)==1; s=s.replace(old,new)
old='''            self.base_sync_done = True
        finally:
            set_expandable_segments(previous_expandable_segments)'''
new='''            self.base_sync_done = True
            if getattr(self, "_moe_fp8_compressor", None) is not None:
                self._moe_fp8_compressor.compress()
        finally:
            set_expandable_segments(previous_expandable_segments)'''
assert s.count(old)==1; s=s.replace(old,new)
(d/'engine_workers.patched.py').write_text(s)
print("host patched ok")
