"""Pure retry, backoff, recycle, and OOM-learning state machine for `velarun.scheduler`."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any, Literal

from velarun.scheduler.manifest import Job, Variant
from velarun.scheduler.process_runner import (
    DETERMINISTIC_CODE_BUG_EXCS,
    FLASH_EVICT_EXIT_CODE,
    RAM_PRESSURE_RECYCLE_EXIT_CODE,
    TAINTED_RECYCLE_EXIT_CODE,
    is_deterministic_nonretryable_log,
    is_model_load_oom_log,
    is_oom_log,
    is_resident_isolated_failure_log,
    normalize_fail_fast_mode,
    parse_oom_gb,
)


def drop_dead_profile(
    profile: dict[str, float],
    failed_pkey: str,
    *,
    failed_bs: int = 0,
    sibling_rungs: list[tuple[int, str]] | None = None,
) -> None:
    """Invalidate a failed profile key without corrupting higher flex/eval rungs."""
    profile.pop(failed_pkey, None)
    if sibling_rungs and failed_bs > 0:
        for bs_other, pkey_other in sibling_rungs:
            if bs_other == failed_bs:
                profile.pop(pkey_other, None)


@dataclass
class RetryDecision:
    """Structured outcome produced by `JobRetryState.evaluate_failure`."""

    action: Literal["requeue", "fail", "abort_all"]
    reason: str = ""
    backoff_s: float = 0.0
    learned_vram_gb: float | None = None
    stat_key: str = ""
    log_msg: str = ""
    log_color: str = ""
    log_stderr: bool = False


@dataclass
class JobRetryState:
    """Per-batch retry/backoff/recycle counters and learned floors."""

    oom_attempts: dict[str, int] = field(default_factory=dict)
    err_attempts: dict[str, int] = field(default_factory=dict)
    evict_attempts: dict[str, int] = field(default_factory=dict)
    taint_recycles: dict[str, int] = field(default_factory=dict)
    ram_zero_progress_recycles: dict[str, int] = field(default_factory=dict)
    ram_last_progress_sig: dict[str, tuple[int, int]] = field(default_factory=dict)
    min_vram_floor: dict[str, float] = field(default_factory=dict)
    banned_rungs: dict[str, set[int]] = field(default_factory=dict)
    ready_after_ts: dict[str, float] = field(default_factory=dict)

    def evaluate_failure(
        self,
        job: Job,
        var: Variant,
        *,
        rc: int,
        cost_gb: float,
        lanes_at_start: int,
        tail: str,
        missing_done: list[str],
        ctrl: Any | None,
        root: str,
        variants_count: int,
        oom_retries: int,
        retry_backoff_s: float,
        max_taint_recycles: int,
        flash_evict_policy: str,
        fail_fast: str | None = "deterministic",
    ) -> RetryDecision:
        """Pure state transition for a failed worker execution (`rc=88/89/86/137`/CUDA OOM/error)."""
        ff_mode = normalize_fail_fast_mode(fail_fast)

        def _terminal_fail(
            reason: str,
            *,
            learned_vram_gb: float | None = None,
            stat_key: str = "",
            log_msg: str = "",
            log_color: str = "",
            log_stderr: bool = False,
            is_code_bug: bool = False,
        ) -> RetryDecision:
            should_abort = (ff_mode == "all") or (ff_mode == "deterministic" and is_code_bug)
            return RetryDecision(
                action="abort_all" if should_abort else "fail",
                reason=reason,
                learned_vram_gb=learned_vram_gb,
                stat_key=stat_key,
                log_msg=log_msg,
                log_color=log_color,
                log_stderr=log_stderr,
            )
        # A0. Zero-Trust worker recycle (rc=88 tainted isolation / rc=89 Host-RAM watchdog)
        if rc in (TAINTED_RECYCLE_EXIT_CODE, RAM_PRESSURE_RECYCLE_EXIT_CODE):
            cur_recycles = self.taint_recycles.get(job.name, 0)
            if rc == RAM_PRESSURE_RECYCLE_EXIT_CODE:
                done_cnt = sum(1 for p in job.done if os.path.exists(os.path.join(root, p)))
                step_cnt = int(getattr(ctrl, "step_count", 0) or 0) if ctrl is not None else 0
                cur_sig = (done_cnt, step_cnt)
                prev_sig = self.ram_last_progress_sig.get(job.name)
                if prev_sig is not None and cur_sig <= prev_sig:
                    self.ram_zero_progress_recycles[job.name] = self.ram_zero_progress_recycles.get(job.name, 0) + 1
                else:
                    self.ram_zero_progress_recycles[job.name] = 0
                self.ram_last_progress_sig[job.name] = cur_sig
                if self.ram_zero_progress_recycles[job.name] >= 2:
                    return _terminal_fail(
                        (
                            f"Host-RAM watchdog aborted after {self.ram_zero_progress_recycles[job.name]} "
                            f"consecutive zero-progress recycles (progress={cur_sig})"
                        ),
                    )
            if cur_recycles < max(0, int(max_taint_recycles)):
                self.taint_recycles[job.name] = cur_recycles + 1
                is_ram = rc == RAM_PRESSURE_RECYCLE_EXIT_CODE
                reason_lbl = "Host-RAM pressure watchdog" if is_ram else "Zero-Trust taint boundary"
                return RetryDecision(
                    action="requeue",
                    backoff_s=min(float(retry_backoff_s), 2.0),
                    stat_key="ram_recycles" if is_ram else "taint_recycles",
                    log_msg=(
                        f"[vr-par] Recycling worker {job.name} ({reason_lbl}, rc={rc}, "
                        f"recycle {cur_recycles + 1}/{int(max_taint_recycles)}) -> respawning clean OS process"
                    ),
                    log_color="yellow",
                )
            return _terminal_fail(f"exceeded max_taint_recycles={max_taint_recycles} (last rc={rc})")

        # A. FlashAttention eviction guard (rc=86)
        if rc == FLASH_EVICT_EXIT_CODE:
            if str(flash_evict_policy).lower() == "abort":
                return RetryDecision(
                    action="abort_all",
                    reason="FlashAttention evicted (rc=86, policy=abort)",
                )
            if self.evict_attempts.get(job.name, 0) < 1:
                self.evict_attempts[job.name] = self.evict_attempts.get(job.name, 0) + 1
                job.exclusive = True
                return RetryDecision(action="requeue", backoff_s=float(retry_backoff_s))

        # B. Host-RAM SIGKILL (rc=137)
        if rc == 137 and self.oom_attempts.get(job.name, 0) < int(oom_retries):
            self.oom_attempts[job.name] = self.oom_attempts.get(job.name, 0) + 1
            if var.micro_bs > 1:
                self.banned_rungs.setdefault(job.name, set()).add(var.micro_bs)
            job.host_ram_gb = max(job.host_ram_gb * 1.5, 16.0)
            return RetryDecision(action="requeue", backoff_s=float(retry_backoff_s), stat_key="oom_events")

        # C. CUDA OOM (model-load OOM vs batch-size OOM)
        if is_oom_log(tail):
            if is_model_load_oom_log(tail):
                is_res_iso = is_resident_isolated_failure_log(tail)
                if (not is_res_iso) and lanes_at_start > 1 and self.oom_attempts.get(job.name, 0) < 1:
                    self.oom_attempts[job.name] = self.oom_attempts.get(job.name, 0) + 1
                    job.exclusive = True
                    return RetryDecision(action="requeue", backoff_s=float(retry_backoff_s), stat_key="oom_events")
                return _terminal_fail(
                    "CUDA OOM during model load (not batch-size OOM)",
                    stat_key="oom_events",
                    log_msg=(
                        f"[vr-par] Skipping batch-size OOM downshift for {job.name}: "
                        "log contains only model-load OOM (`from_pretrained`/`caching_allocator_warmup`)"
                    ),
                    log_stderr=True,
                )

            parsed_gb = parse_oom_gb(tail)
            learned = (
                float(math.ceil(parsed_gb))
                if parsed_gb and parsed_gb > 0
                else round(max(cost_gb * 1.35, float(job.vram_gb) * 1.25), 2)
            )
            self.min_vram_floor[job.name] = max(self.min_vram_floor.get(job.name, 0.0), learned)
            if variants_count > 1 and var.micro_bs > 1:
                self.banned_rungs.setdefault(job.name, set()).add(var.micro_bs)
            if self.oom_attempts.get(job.name, 0) < int(oom_retries):
                self.oom_attempts[job.name] = self.oom_attempts.get(job.name, 0) + 1
                return RetryDecision(
                    action="requeue",
                    backoff_s=float(retry_backoff_s),
                    learned_vram_gb=learned,
                    stat_key="oom_events",
                )
            return _terminal_fail(
                f"CUDA OOM after {self.oom_attempts.get(job.name, 0) + 1} attempts",
                learned_vram_gb=learned,
                stat_key="oom_events",
            )

        # D. Deterministic non-retryable failure (fast fail + optional global abort_all on code bugs)
        det_exc = None if missing_done else is_deterministic_nonretryable_log(tail)
        if det_exc is not None:
            return _terminal_fail(
                f"deterministic {det_exc} (rc={rc})",
                log_msg=f"[vr-par] Skipping retry for {job.name}: deterministic {det_exc} (rc={rc})",
                log_color="orange_red",
                log_stderr=True,
                is_code_bug=(det_exc in DETERMINISTIC_CODE_BUG_EXCS),
            )

        # E. Generic transient failure (1 retry)
        if self.err_attempts.get(job.name, 0) < 1:
            self.err_attempts[job.name] = self.err_attempts.get(job.name, 0) + 1
            return RetryDecision(action="requeue", backoff_s=float(retry_backoff_s))

        reason = f"missing done files {missing_done}" if missing_done else f"exit rc={rc}"
        return _terminal_fail(reason)


__all__ = [
    "JobRetryState",
    "RetryDecision",
    "drop_dead_profile",
]
