# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # reusable read-only placeholder list for speculative decoding.
        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens
        self.pp_size = self.parallel_config.pipeline_parallel_size
        # Only XPU can disable PP decode microbatching via VLLM_XPU_PP_MICROBATCH.
        self.decode_stagger = self.pp_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            self.decode_stagger = 1
        self._pp_log_path = "/tmp/pp_sched.log"
        self._pp_phase_next = 0
        self._pp_phase_assigned: set[str] = set()
        # Reusable experiment config: optional /tmp/pp_phase_quota contains one
        # non-negative integer per decode phase, e.g. "12,12,0" or "24,0,0".
        # Requests are assigned to phases in filled order; requests beyond the
        # quota cycle through the positive-quota phases. If the file is absent
        # or invalid, scheduling behaves like the original scheduler.
        self._pp_phase_quota: list[int] = []
        try:
            with open("/tmp/pp_phase_quota") as f:
                raw = f.read().strip().replace(",", " ").replace("+", " ")
            parts = [int(x) for x in raw.split()]
            if (
                len(parts) == self.decode_stagger
                and all(x >= 0 for x in parts)
                and sum(parts) > 0
            ):
                self._pp_phase_quota = parts
        except Exception:
            self._pp_phase_quota = []

    def _next_target_phase(self) -> int:
        quota = self._pp_phase_quota
        if not quota:
            phase = self._pp_phase_next % self.decode_stagger
            self._pp_phase_next += 1
            return phase
        idx = self._pp_phase_next % sum(quota)
        self._pp_phase_next += 1
        cumulative = 0
        for phase, count in enumerate(quota):
            cumulative += count
            if idx < cumulative:
                return phase
        return next(i for i, count in enumerate(quota) if count > 0)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Use the latest num of scheduled draft tokens in next step as placeholder.
        self._spec_token_placeholders = [
            -1
        ] * scheduler_output.num_spec_tokens_to_schedule
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = self._spec_token_placeholders

            if self.use_v2_model_runner:
                # Optional experiment: assign each new request once to an
                # absolute decode phase (step modulo decode_stagger), then keep
                # its original +decode_stagger cadence on later decode steps.
                if self._pp_phase_quota and req_id not in self._pp_phase_assigned:
                    phase = self._next_target_phase()
                    self._pp_phase_assigned.add(req_id)
                    delta = (
                        phase - (self.current_step % self.decode_stagger)
                    ) % self.decode_stagger
                    request.next_decode_eligible_step = (
                        self.current_step + self.decode_stagger + delta
                    )
                else:
                    request.next_decode_eligible_step = (
                        self.current_step + self.decode_stagger
                    )
        try:
            ngen = sum(
                1
                for r in scheduler_output.num_scheduled_tokens
                if not self.requests[r].is_prefill_chunk
            )
            with open(self._pp_log_path, "a") as f:
                f.write(
                    "\t".join(
                        [
                            f"{time.monotonic():.6f}",
                            str(self.current_step),
                            str(len(scheduler_output.num_scheduled_tokens)),
                            str(scheduler_output.total_num_scheduled_tokens),
                            str(ngen),
                            str(len(self.running)),
                            str(len(self.waiting)),
                            repr(scheduler_output.num_scheduled_tokens),
                        ]
                    )
                    + "\n"
                )
        except Exception:
            pass

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids
        )

        # Placeholders were zeroed at preemption; a stale delivery must not
        # decrement them (it would underflow).
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0

        # Cache the new tokens. Preempted requests should be skipped.
        if (
            status_before_update == RequestStatus.RUNNING
            and not self.use_eagle_prefix_cache_hashing
        ):
            self.kv_cache_manager.cache_blocks(
                request,
                request.num_computed_tokens - request.num_output_placeholders,
            )
        return new_token_ids, stopped
