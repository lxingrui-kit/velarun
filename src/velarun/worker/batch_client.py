"""Thin worker-side batch actuator & emergency CUDA-OOM catcher (v3 canonical IPC).

Speaks canonical v3 `CtrlCommand` / `WorkerStatus` (`velarun.worker.ipc_schema`) with
`velarun.scheduler.batch_control.EvalBatchController`.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import gc
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable

from velarun.worker.ipc_schema import (
    CtrlCommand,
    EVAL_BS_ACK_ENV,
    EVAL_BS_CTRL_ENV,
    SCHED_HANDSHAKE_ENV,
    SCHED_PID_ENV,
    SCHED_TOKEN_ENV,
    VelarunBypassError,
    WARM_EVAL_BS_ENV,
    WorkerStatus,
    WorkerTelemetry,
    is_active_cuda_process,
    read_ctrl_msg,
    verify_scheduler_handshake,
    write_ack_msg,
)

_WARM_EVAL_BS_CONSUMED: bool = False

# Dependency-inverted progress sink stack (populated by `pipeline.eval_runner` without upward imports)
_PROGRESS_SINK_LOCK = threading.Lock()
_PROGRESS_SINKS: list[tuple[Callable[..., dict[str, Any] | None], Callable[[], bool]]] = []


def register_progress_sink(
    update_fn: Callable[..., dict[str, Any] | None],
    keepalive_fn: Callable[[], bool],
) -> tuple[Callable[..., dict[str, Any] | None], Callable[[], bool]]:
    """Register an outer resumable-eval progress sink so `EvalBatchClient.report_progress` relays sub-progress."""
    entry = (update_fn, keepalive_fn)
    with _PROGRESS_SINK_LOCK:
        _PROGRESS_SINKS.append(entry)
    return entry


def unregister_progress_sink(
    entry: tuple[Callable[..., dict[str, Any] | None], Callable[[], bool]],
) -> None:
    """Remove a previously registered progress sink."""
    with _PROGRESS_SINK_LOCK:
        if entry in _PROGRESS_SINKS:
            _PROGRESS_SINKS.remove(entry)


def is_cuda_oom(exc: BaseException | None) -> bool:
    """Return True if `exc` represents a CUDA/GPU out-of-memory error."""
    if exc is None:
        return False
    msg = str(exc or "").lower()
    return (
        ("out of memory" in msg)
        or ("cuda error: out of memory" in msg)
        or ("cudaerrormemoryallocation" in msg)
        or (type(exc).__name__ == "OutOfMemoryError")
    )


@dataclass(frozen=True)
class OomBackoffConfig:
    """Parameterizes TCP-CUBIC-style proportional & bracket-midpoint OOM rollback."""

    midpoint_overshoot_num: int = 7
    midpoint_overshoot_den: int = 4
    midpoint_min_bs: int = 8
    first_unbracketed_num: int = 3
    first_unbracketed_den: int = 4
    first_unbracketed_min_bs: int = 6
    consecutive_num: int = 1
    consecutive_den: int = 2


class EvalBatchClient:
    """Batch-boundary actuator and CUDA-OOM rollback catcher driven by `EvalBatchController`."""

    def __init__(
        self,
        initial_batch_size: int,
        *,
        min_batch_size: int = 1,
        max_batch_size: int = 0,
        tag: str = "[eval]",
        ctrl_path: str | None = None,
        ack_path: str | None = None,
        backoff: OomBackoffConfig | None = None,
    ) -> None:
        if int(max_batch_size or 0) == 1:
            raise VelarunBypassError(
                "EvalBatchClient(max_batch_size=1) is FORBIDDEN: locking max_batch_size=1 disables "
                "dynamic batch upshifting! Pass `max_batch_size >= 2` or `0` (uncapped)."
            )
        self.initial_batch_size = max(1, int(initial_batch_size or 1))
        self.batch_size = self.initial_batch_size
        self.min_batch_size = max(1, int(min_batch_size or 1))
        self.max_batch_size = max(0, int(max_batch_size or 0))
        self._user_max_batch_size = self.max_batch_size
        self._engine_max_batch_size = 0
        self._pre_engine_batch_size: int | None = None
        self._fixed_pool = False
        self.tag = str(tag or "[eval]")
        self.backoff = backoff or OomBackoffConfig()

        self.ctrl_path = ctrl_path if ctrl_path is not None else os.environ.get(EVAL_BS_CTRL_ENV, "").strip()
        if ack_path is not None:
            self.ack_path = ack_path
        else:
            env_ack = os.environ.get(EVAL_BS_ACK_ENV, "").strip()
            self.ack_path = env_ack or (f"{self.ctrl_path}.ack" if self.ctrl_path else "")

        self._handshake_verified = False
        if is_active_cuda_process():
            verify_scheduler_handshake(require_eval_ctrl=True, ctrl_path=self.ctrl_path, context=f"EvalBatchClient({self.tag})")
            self._handshake_verified = True
            if os.name == "nt":
                try:
                    from velarun.worker.torch_guard import enforce_wddm_vram_guard

                    enforce_wddm_vram_guard()
                except Exception:
                    pass

        global _WARM_EVAL_BS_CONSUMED
        if not _WARM_EVAL_BS_CONSUMED:
            raw_warm = os.environ.get(WARM_EVAL_BS_ENV, "").strip()
            if raw_warm:
                try:
                    warm_bs = int(raw_warm)
                except ValueError:
                    warm_bs = 0
                if warm_bs > self.batch_size:
                    if self.max_batch_size > 0:
                        warm_bs = min(warm_bs, self.max_batch_size)
                    self.batch_size = max(self.min_batch_size, warm_bs)
                _WARM_EVAL_BS_CONSUMED = True

        self._client_id = f"{os.getpid()}:{time.monotonic_ns()}"
        self._startup_marked = False
        self.oom_ceiling: int | None = None
        self.oom_count = 0
        self.last_oom_phase = ""
        self.last_phase = ""
        self.last_seq = 0
        self._ctrl_stat_sig: tuple[int, int, int] | None = None
        self._ctrl_cached: CtrlCommand | None = None
        if self.ctrl_path:
            init_cmd = self._read_ctrl_cached(force=True)
            if init_cmd is not None:
                self.last_seq = max(0, int(init_cmd.seq))

        self._safe_prev_bs: int | None = None
        self._consecutive_ooms = 0
        self._last_oom_step = -1
        self._acked_initial = False
        self._acked_step1 = False
        self._peak_bs_seen = self.batch_size
        self._oom_bs_trail: list[int] = []
        self._spiral_alerted_bs: int | None = None
        self.alerts_emitted: list[str] = []
        self.telemetry = WorkerTelemetry()
        self._last_phase_prompt_len = 0
        self._phase_anchor_bs = self.batch_size
        self._phase_anchor_plen = 0
        self._last_cap = 0
        self._last_oom_was_capped = False
        self._last_ack_mono = 0.0
        self._last_acked_step = -1
        self._ack_throttle_s = 2.0
        self._last_prog_hb_mono = 0.0
        self._last_prog_hb_phase = ""
        self._min_bs_retried_keys: set[tuple[str, int]] = set()

    def _read_ctrl_cached(self, *, force: bool = False) -> CtrlCommand | None:
        if not self.ctrl_path:
            return None
        try:
            st = os.stat(self.ctrl_path)
            sig = (int(st.st_mtime_ns), int(st.st_size), int(getattr(st, "st_ino", 0)))
        except OSError:
            self._ctrl_stat_sig = None
            self._ctrl_cached = None
            return None
        if (not force) and self._ctrl_stat_sig is not None and sig == self._ctrl_stat_sig:
            return self._ctrl_cached
        cmd = read_ctrl_msg(self.ctrl_path)
        if cmd is not None:
            self._ctrl_stat_sig = sig
            self._ctrl_cached = cmd
        return cmd

    @staticmethod
    def _sample_allocator_telemetry() -> tuple[float, float, float]:
        torch_res_gb = torch_alloc_gb = dxgi_nl_gb = 0.0
        torch_mod = sys.modules.get("torch")
        cuda_active = False
        if torch_mod is not None:
            try:
                cuda_mod = getattr(torch_mod, "cuda", None)
                if cuda_mod is not None and cuda_mod.is_available() and cuda_mod.is_initialized():
                    cuda_active = True
                    torch_res_gb = round(float(cuda_mod.memory_reserved()) / float(1024 ** 3), 3)
                    torch_alloc_gb = round(float(cuda_mod.memory_allocated()) / float(1024 ** 3), 3)
            except Exception:
                pass
        if os.name == "nt" and cuda_active:
            try:
                from velarun.scheduler._nvml import dxgi_query_process_vram

                info = dxgi_query_process_vram()
                if info is not None:
                    dxgi_nl_gb = float(info[2])
            except Exception:
                pass
        return torch_res_gb, torch_alloc_gb, dxgi_nl_gb

    def _write_ack(self, step: int, *, phase: str = "") -> None:
        if not self.ack_path:
            return
        tr, ta, dx = self._sample_allocator_telemetry()
        self.telemetry.torch_reserved_gb = tr
        self.telemetry.torch_allocated_gb = ta
        self.telemetry.dxgi_nonlocal_gb = dx
        status = WorkerStatus(
            client_id=self._client_id,
            seq=int(self.last_seq),
            active_bs=int(self.batch_size),
            initial_bs=int(self.initial_batch_size),
            max_bs=int(self.max_batch_size),
            oom_bs=int(self.oom_ceiling) if self.oom_ceiling is not None else None,
            oom_count=int(self.oom_count),
            oom_phase=str(self.last_oom_phase or ""),
            fixed_pool=bool(self._fixed_pool),
            step=int(step),
            phase=str(phase or ""),
            telemetry=self.telemetry,
        )
        try:
            write_ack_msg(self.ack_path, status)
            self._last_ack_mono = time.monotonic()
            self._last_acked_step = int(step)
        except OSError:
            pass

    def set_hard_max_batch(
        self,
        max_bs: int,
        *,
        step: int = 0,
        phase: str = "",
        fixed_pool: bool | None = None,
    ) -> int:
        """Apply or clear an engine-enforced fixed-pool ceiling and immediately sync ack."""
        eng_cap = max(0, int(max_bs or 0))
        prev_eng_cap, prev_fp = self._engine_max_batch_size, self._fixed_pool
        self._engine_max_batch_size = eng_cap
        if fixed_pool is not None:
            self._fixed_pool = bool(fixed_pool)
        elif eng_cap <= 0:
            self._fixed_pool = False
        eff_max = min(self._user_max_batch_size, eng_cap) if (self._user_max_batch_size > 0 and eng_cap > 0) else (self._user_max_batch_size or eng_cap)
        prev_max, prev_bs = self.max_batch_size, self.batch_size
        self.max_batch_size = eff_max

        if eng_cap <= 0:
            if self._pre_engine_batch_size is not None:
                restored = max(self.min_batch_size, int(self._pre_engine_batch_size))
                self.batch_size = min(restored, self.max_batch_size) if self.max_batch_size > 0 else restored
                self._pre_engine_batch_size = None
        elif self._fixed_pool and eff_max > 0:
            if self._pre_engine_batch_size is None:
                self._pre_engine_batch_size = prev_bs
            target = min(eff_max, max(self.min_batch_size, int(self.oom_ceiling) - 1)) if self.oom_ceiling is not None else eff_max
            self.batch_size = max(self.min_batch_size, target)
            if self._safe_prev_bs is not None and self._safe_prev_bs > self.batch_size:
                self._safe_prev_bs = self.batch_size
        elif eff_max > 0 and self.batch_size > eff_max:
            if self._pre_engine_batch_size is None:
                self._pre_engine_batch_size = prev_bs
            self.batch_size = max(self.min_batch_size, eff_max)
            if self._safe_prev_bs is not None and self._safe_prev_bs > self.batch_size:
                self._safe_prev_bs = self.batch_size
        elif prev_eng_cap > 0 and eng_cap > prev_eng_cap:
            self._pre_engine_batch_size = None

        if self.ack_path and (eff_max != prev_max or self.batch_size != prev_bs or self._fixed_pool != prev_fp):
            self._acked_initial = True
            step_i = int(step)
            eff_step = max(step_i, max(0, self._last_acked_step)) if step_i <= 0 else step_i
            self._write_ack(eff_step, phase=str(phase or self.last_phase or ""))
        return int(self.batch_size)

    @contextlib.contextmanager
    def scoped_engine_cap(self, max_bs: int, *, step: int = 0, phase: str = "") -> Any:
        """RAII context manager guaranteeing `set_hard_max_batch(0)` unwind on exit."""
        eff_bs = self.set_hard_max_batch(max_bs, step=step, phase=phase)
        try:
            yield eff_bs
        finally:
            self.set_hard_max_batch(0, step=0, phase=phase)

    def reset_for_model_switch(self) -> None:
        """Reset engine-cap, OOM ceiling, and phase state cleanly across resident model switches."""
        self._engine_max_batch_size = 0
        self._pre_engine_batch_size = None
        self._fixed_pool = False
        self.max_batch_size = int(self._user_max_batch_size)
        self.oom_ceiling = None
        self._last_oom_was_capped = False
        self.last_oom_phase = ""
        self._consecutive_ooms = 0
        self._safe_prev_bs = None
        self._oom_bs_trail.clear()
        self._spiral_alerted_bs = None
        self._min_bs_retried_keys.clear()
        self._last_phase_prompt_len = 0
        self.telemetry = WorkerTelemetry()
        self._last_prog_hb_mono = 0.0
        self._last_prog_hb_phase = ""
        restored = max(self.min_batch_size, int(self.initial_batch_size))
        self.batch_size = min(restored, self.max_batch_size) if self.max_batch_size > 0 else restored
        self._peak_bs_seen = self.batch_size
        self._phase_anchor_bs = self.batch_size
        self._phase_anchor_plen = 0
        self._ctrl_stat_sig = None
        if self.ack_path:
            self._acked_initial = True
            self._write_ack(max(0, self._last_acked_step), phase="")

    def _apply_phase_transition(self, phase_s: str, new_plen: int, prev_plen: int, was_oom_phase: bool) -> bool:
        upper_init = min(self.initial_batch_size, self.max_batch_size) if self.max_batch_size > 0 else self.initial_batch_size
        free_frac: float | None = None
        if is_active_cuda_process():
            try:
                import torch as _t

                if _t.cuda.is_available():
                    fb, tb = _t.cuda.mem_get_info()
                    if tb > 0:
                        free_frac = float(fb) / float(tb)
            except Exception:
                pass

        changed = False
        if (not self._fixed_pool) and new_plen > 0 and prev_plen > 0 and new_plen > prev_plen:
            ample = free_frac is not None and free_frac >= 0.40 and self.oom_ceiling is None and self.oom_count == 0
            if not ample:
                if self._phase_anchor_plen <= 0:
                    self._phase_anchor_bs = max(self._phase_anchor_bs, self.batch_size)
                    self._phase_anchor_plen = prev_plen
                ref_bs = max(self.batch_size, self._phase_anchor_bs)
                ref_plen = self._phase_anchor_plen or prev_plen
                target = max(self.min_batch_size, int(ref_bs * ref_plen / new_plen))
                if self.max_batch_size > 0:
                    target = min(target, self.max_batch_size)
                if self.oom_ceiling is not None:
                    target = min(target, max(self.min_batch_size, int(self.oom_ceiling) - 1))
                if target < self.batch_size:
                    old = self.batch_size
                    self.batch_size = target
                    changed = True
                    print(f"{self.tag} B{old} → B{target}  (phase={phase_s} plen {prev_plen}→{new_plen})", flush=True)
        elif (not self._fixed_pool) and (not was_oom_phase) and new_plen > 0 and prev_plen > 0 and new_plen < prev_plen:
            ref_bs = max(upper_init, int(self._phase_anchor_bs or upper_init))
            ref_plen = int(self._phase_anchor_plen or 0)
            target = max(self.min_batch_size, int(ref_bs * ref_plen / new_plen)) if (ref_plen > 0 and new_plen > ref_plen) else ref_bs
            if self.max_batch_size > 0:
                target = min(target, self.max_batch_size)
            if self.oom_ceiling is not None:
                target = min(target, max(self.min_batch_size, int(self.oom_ceiling) - 1))
            if target > self.batch_size:
                old = self.batch_size
                self.batch_size = target
                changed = True
                print(f"{self.tag} B{old} → B{target}  (phase={phase_s} plen {prev_plen}→{new_plen} restore)", flush=True)
        elif was_oom_phase:
            if (new_plen > 0 and prev_plen > 0 and new_plen <= prev_plen) or self._last_oom_was_capped:
                target = upper_init
            elif self.batch_size <= self.min_batch_size and upper_init > self.min_batch_size:
                target = min(upper_init, max(self.min_batch_size * 2, min(16, upper_init)))
            else:
                target = max(self.min_batch_size, min(self.batch_size, upper_init))
            if target != self.batch_size:
                old = self.batch_size
                self.batch_size = target
                changed = True
                tag_sfx = "reset" if target > old else "clamp"
                print(f"{self.tag} B{old} → B{target}  (phase={phase_s} {tag_sfx})", flush=True)
        if was_oom_phase:
            self._last_oom_was_capped = False
            self._peak_bs_seen = self.batch_size
        return changed

    def poll_batch(
        self,
        step: int,
        *,
        phase: str = "",
        cap: int = 0,
        live_bs: int | None = None,
        remaining_items: int = 0,
        active_tokens: int = 0,
        token_budget_pauses: int = 0,
        watermark_pauses: int = 0,
        prompt_len_hint: int = 0,
        tokens_per_sec: float = 0.0,
        gen_tokens: int = 0,
        decode_steps: int = 0,
        fixed_pool: bool | None = None,
        force: bool = False,
    ) -> int:
        """Read v3 `CtrlCommand` at batch boundary, apply approved batch changes, and emit `WorkerStatus` ack."""
        if int(cap or 0) == 1:
            raise VelarunBypassError(
                f"EvalBatchClient({self.tag}).poll_batch(cap=1) is FORBIDDEN: hard-capping to B=1 "
                "silently defeats dynamic upshifting! Slice your pending items instead of passing `cap=1`."
            )
        if (not self._handshake_verified) and is_active_cuda_process():
            verify_scheduler_handshake(require_eval_ctrl=True, ctrl_path=self.ctrl_path, context=f"EvalBatchClient({self.tag}).poll_batch")
            self._handshake_verified = True

        step_i = max(0, int(step))
        phase_s = str(phase or "")
        self._last_cap = max(0, int(cap or 0))
        live_i = max(0, int(live_bs)) if live_bs is not None else 0
        rem_i = max(0, int(remaining_items or 0))
        tok_i = max(0, int(active_tokens or 0))
        tp_i = max(0, int(token_budget_pauses or 0))
        wp_i = max(0, int(watermark_pauses or 0))
        new_plen = max(0, int(prompt_len_hint or 0))
        tps_f = max(0.0, float(tokens_per_sec or 0.0))
        gen_i = max(0, int(gen_tokens or 0))
        dstep_i = max(0, int(decode_steps or 0))

        tel = self.telemetry
        phase_changed = bool(phase_s and self.last_phase and phase_s != self.last_phase)
        if phase_changed:
            tel = self.telemetry = WorkerTelemetry()
            self._last_acked_step = -1
            self._acked_step1 = False
        elif step_i < self._last_acked_step:
            self._last_acked_step = -1
            self._acked_step1 = False

        prev_tel = (tel.live_bs, tel.remaining_items, tel.active_tokens, tel.token_budget_pauses, tel.watermark_pauses, tel.gen_tokens, tel.decode_steps)
        if live_bs is not None:
            tel.live_bs_reported = True
        if live_i > 0:
            tel.live_bs = max(tel.live_bs, live_i)
        if rem_i > 0:
            tel.remaining_items = rem_i
        if tok_i > 0:
            tel.active_tokens = max(tel.active_tokens, tok_i)
        tel.token_budget_pauses = max(tel.token_budget_pauses, tp_i)
        tel.watermark_pauses = max(tel.watermark_pauses, wp_i)
        if tps_f > 0.0:
            tel.tokens_per_sec = tps_f
        if gen_i > 0:
            tel.gen_tokens = max(tel.gen_tokens, gen_i)
        if dstep_i > 0:
            tel.decode_steps = max(tel.decode_steps, dstep_i)

        fp_changed = False
        if fixed_pool is not None and bool(fixed_pool) != self._fixed_pool:
            self._fixed_pool = bool(fixed_pool)
            fp_changed = True

        high_prio = (
            fp_changed
            or tel.live_bs > prev_tel[0]
            or tel.remaining_items > prev_tel[1]
            or tel.token_budget_pauses > prev_tel[3]
            or tel.watermark_pauses > prev_tel[4]
        )
        low_prio = (
            tel.remaining_items != prev_tel[1]
            or tel.active_tokens != prev_tel[2]
            or tel.gen_tokens > prev_tel[5]
            or tel.decode_steps > prev_tel[6]
            or step_i > self._last_acked_step
        )

        if phase_s:
            self.last_phase = phase_s
        if self._consecutive_ooms > 0 and step_i > self._last_oom_step:
            self._consecutive_ooms = 0

        changed = seq_adv = phase_unlocked = False
        was_oom_phase = bool(phase_s and self.last_oom_phase and phase_s != self.last_oom_phase)
        if was_oom_phase:
            self.oom_ceiling = None
            self.last_oom_phase = ""
            self._consecutive_ooms = 0
            self._safe_prev_bs = None
            self._oom_bs_trail.clear()
            self._spiral_alerted_bs = None
            phase_unlocked = True

        if phase_changed or was_oom_phase:
            changed = self._apply_phase_transition(phase_s, new_plen, self._last_phase_prompt_len, was_oom_phase)

        if new_plen > 0:
            self._last_phase_prompt_len = new_plen
            if self._phase_anchor_plen <= 0:
                self._phase_anchor_bs = max(self._phase_anchor_bs, self.batch_size)
                self._phase_anchor_plen = new_plen
        elif phase_changed:
            self._last_phase_prompt_len = 0

        cmd = self._read_ctrl_cached(force=bool(force or not self._acked_initial))
        if cmd is not None and cmd.seq > self.last_seq:
            seq_adv = True
            target = max(self.min_batch_size, int(cmd.target_bs or self.batch_size))
            if self.max_batch_size > 0:
                target = min(target, self.max_batch_size)
            force_down = cmd.reason.startswith(("phase_reset", "oom_", "pressure_", "wddm_"))
            if self._fixed_pool and not cmd.reason.startswith(("oom_", "wddm_")):
                target = self.batch_size
            if cmd.allow_reprobe and self.oom_ceiling is not None and target >= self.oom_ceiling:
                self.oom_ceiling = None
            if self.oom_ceiling is not None and target >= self.oom_ceiling:
                target = self.batch_size
            if target > self.batch_size:
                old = self.batch_size
                self._safe_prev_bs = old
                self.batch_size = target
                self._peak_bs_seen = max(self._peak_bs_seen, target)
                if target > self._phase_anchor_bs:
                    self._phase_anchor_bs = target
                    if new_plen > 0:
                        self._phase_anchor_plen = new_plen
                changed = True
                print(f"{self.tag} B{old} → B{target}", flush=True)
            elif target < self.batch_size and (cmd.allow_downshift or force_down):
                old = self.batch_size
                new_bs = max(self.min_batch_size, target)
                if new_bs < old:
                    self.batch_size = new_bs
                    self._phase_anchor_bs = new_bs
                    if new_plen > 0:
                        self._phase_anchor_plen = new_plen
                    if self._safe_prev_bs is not None and self._safe_prev_bs > new_bs:
                        self._safe_prev_bs = new_bs
                    changed = True
                    print(f"{self.tag} B{old} → B{new_bs} (downshift)", flush=True)
            self.last_seq = int(cmd.seq)

        need_step1 = step_i >= 1 and not self._acked_step1
        if not self._startup_marked and (step_i >= 1 or live_i > 0):
            self._startup_marked = True
            try:
                from velarun.profiler.autoprof import mark_startup_done

                mark_startup_done("first_batch")
            except Exception:
                pass
        throttled = low_prio and ((time.monotonic() - self._last_ack_mono) >= self._ack_throttle_s)
        if self.ack_path and (changed or seq_adv or phase_unlocked or phase_changed or high_prio or throttled or not self._acked_initial or need_step1):
            self._acked_initial = True
            if step_i >= 1:
                self._acked_step1 = True
            self._write_ack(step_i, phase=phase_s)

        out_bs = min(self.batch_size, int(cap)) if int(cap or 0) > 0 else self.batch_size
        return max(self.min_batch_size, int(out_bs))

    def report_progress(
        self,
        *,
        phase: str = "",
        done: int = 0,
        total: int = 0,
        initial_done: int = 0,
        cur_bs: int = 0,
        elapsed_s: float = 0.0,
        force: bool = False,
        min_interval_s: float = 5.0,
        dynamic_total: bool = False,
        gen_tokens: int = 0,
        decode_steps: int = 0,
        tokens_per_sec: float = 0.0,
        sub_unit: str = "",
    ) -> bool:
        """Single-authority heartbeat handler relaying into registered outer sink or emitting `[step-hb]`."""
        total_i = int(total or 0)
        if total_i <= 0:
            return False
        done_i = max(0, int(done or 0))
        init_i = max(0, int(initial_done or 0))
        tel = self.telemetry
        if int(gen_tokens or 0) > 0:
            tel.gen_tokens = max(tel.gen_tokens, int(gen_tokens))
        if int(decode_steps or 0) > 0:
            tel.decode_steps = max(tel.decode_steps, int(decode_steps))
        if float(tokens_per_sec or 0.0) > 0.0:
            tel.tokens_per_sec = float(tokens_per_sec)

        with _PROGRESS_SINK_LOCK:
            active_sink = _PROGRESS_SINKS[-1] if _PROGRESS_SINKS else None
        if active_sink is not None:
            upd_fn, ka_fn = active_sink
            try:
                sub_snap = upd_fn(
                    inner_phase=str(phase or self.last_phase or ""),
                    inner_done=done_i,
                    inner_total=total_i,
                    inner_initial=init_i,
                    dynamic_total=bool(dynamic_total),
                    sub_unit=str(sub_unit or ""),
                    gen_tokens=tel.gen_tokens,
                    decode_steps=tel.decode_steps,
                    tokens_per_sec=tel.tokens_per_sec,
                )
                if isinstance(sub_snap, dict):
                    prev_sub = (tel.sub_done, tel.sub_total, tel.sub_open, tel.sub_unit)
                    tel.sub_done = int(sub_snap.get("sub_done") or 0)
                    tel.sub_total = int(sub_snap.get("sub_total") or 0)
                    tel.sub_open = bool(sub_snap.get("sub_open", False))
                    tel.sub_unit = str(sub_snap.get("sub_unit") or "")
                    new_sub = (tel.sub_done, tel.sub_total, tel.sub_open, tel.sub_unit)
                    if self.ack_path and (new_sub != prev_sub or (time.monotonic() - self._last_ack_mono) >= self._ack_throttle_s):
                        self._acked_initial = True
                        self._write_ack(max(done_i, max(0, self._last_acked_step)), phase=str(phase or self.last_phase or ""))
            except Exception:
                pass
            try:
                return bool(ka_fn())
            except Exception:
                return False

        phase_s = str(phase or self.last_phase or "eval")
        now_m = time.monotonic()
        if (not force) and (phase_s == self._last_prog_hb_phase) and (now_m - self._last_prog_hb_mono) < float(min_interval_s):
            return False
        self._last_prog_hb_mono = now_m
        self._last_prog_hb_phase = phase_s

        new_done = max(0, done_i - init_i)
        spd = (max(1e-6, float(elapsed_s or 0.0)) / float(new_done)) if new_done > 0 else 0.0
        eta_m = (float(max(0, total_i - done_i)) * spd) / 60.0 if spd > 0.0 else 0.0
        eff_bs = int(cur_bs or 0) or int(self.batch_size or 0)
        extra_bits: list[str] = []
        if tel.tokens_per_sec >= 1.0 and (new_done == 0 or dynamic_total):
            extra_bits.append(f"tps={tel.tokens_per_sec:.0f}")
        if tel.gen_tokens > 0 and new_done == 0:
            extra_bits.append(f"gen={tel.gen_tokens}")
        bs_part = f" bs={eff_bs}" if eff_bs > 0 else ""
        extra_s = (" " + " ".join(extra_bits)) if extra_bits else ""
        line = f"[step-hb] phase={phase_s} done={done_i}/{total_i} spd={spd:.2f}s/item eta={eta_m:.1f}m{bs_part}{extra_s}"
        try:
            from velarun.logging import runlog as _rl

            _rl.atomic_print(line)
        except Exception:
            print(line, flush=True)
        return True

    def handle_batch_oom(
        self,
        step: int,
        *,
        exc: BaseException | None = None,
        torch_mod: Any = None,
        phase: str = "",
        active_batch_size: int | None = None,
        allow_min_bs_retry: bool = False,
    ) -> int | None:
        """Roll back batch size gently on CUDA OOM and report temporary OOM ceiling via v3 ack."""
        if exc is not None:
            if not is_cuda_oom(exc):
                return None
            if getattr(exc, "__traceback__", None) is not None:
                traceback.clear_frames(exc.__traceback__)
        step_i = int(step)
        act_bs = int(active_batch_size or 0)
        failed_bs = min(self.batch_size, act_bs) if act_bs > 0 else self.batch_size

        if failed_bs <= self.min_batch_size:
            if not allow_min_bs_retry:
                return None
            retry_key = (str(phase or self.last_phase or ""), step_i)
            if retry_key in self._min_bs_retried_keys:
                return None
            self._min_bs_retried_keys.add(retry_key)
            self._record_oom_state(step_i, failed_bs, self.min_batch_size, phase)
            from velarun.worker.torch_guard import clear_cuda

            clear_cuda(release_workspaces=True)
            if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
                for fn_name in ("synchronize",):
                    try:
                        getattr(torch_mod.cuda, fn_name)()
                    except Exception:
                        pass
                clear_cublas = getattr(getattr(torch_mod, "_C", None), "_cuda_clearCublasWorkspaces", None)
                if callable(clear_cublas):
                    try:
                        clear_cublas()
                    except Exception:
                        pass
                torch_mod.cuda.empty_cache()
            self._acked_initial = True
            self._write_ack(step_i, phase=phase)
            print(f"{self.tag} B{failed_bs} → B{self.min_batch_size}  OOM (workspace clear retry)", flush=True)
            return self.min_batch_size

        cfg = self.backoff
        is_consec = self._consecutive_ooms > 0
        safe_lo = int(self._safe_prev_bs) if (self._safe_prev_bs is not None and self.min_batch_size <= int(self._safe_prev_bs) < failed_bs) else None
        if safe_lo is not None:
            if (not is_consec) and failed_bs >= cfg.midpoint_min_bs and failed_bs >= (safe_lo * cfg.midpoint_overshoot_num) // max(1, cfg.midpoint_overshoot_den):
                fallback_bs = min(failed_bs - 1, max(self.min_batch_size, (safe_lo + failed_bs) // 2))
                self._safe_prev_bs = safe_lo
            else:
                fallback_bs = max(self.min_batch_size, safe_lo)
                self._safe_prev_bs = None
        else:
            if (not is_consec) and failed_bs >= cfg.first_unbracketed_min_bs:
                fallback_bs = min(failed_bs - 1, max(self.min_batch_size, (failed_bs * cfg.first_unbracketed_num) // max(1, cfg.first_unbracketed_den)))
            else:
                fallback_bs = max(self.min_batch_size, (failed_bs * cfg.consecutive_num) // max(1, cfg.consecutive_den))
            self._safe_prev_bs = None

        self._record_oom_state(step_i, failed_bs, fallback_bs, phase)
        gc.collect()
        if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        self._acked_initial = True
        self._write_ack(step_i, phase=phase)
        print(f"{self.tag} B{failed_bs} → B{fallback_bs}  OOM", flush=True)

        in_spiral = self._consecutive_ooms >= 3 or (self.oom_count >= 2 and fallback_bs <= max(self.min_batch_size, self._peak_bs_seen // 4))
        if in_spiral and (self._spiral_alerted_bs is None or (fallback_bs != self._spiral_alerted_bs and fallback_bs <= max(self.min_batch_size, self._spiral_alerted_bs // 2))):
            self._spiral_alerted_bs = fallback_bs
            trail_s = "->".join(f"b{b}" for b in self._oom_bs_trail[-6:])
            msg = (
                f"[ALERT][BS_DEATH_SPIRAL] {self.tag} phase={phase or self.last_phase or 'eval'} "
                f"trail={trail_s} (peak=b{self._peak_bs_seen} -> cur=b{fallback_bs}, "
                f"oom_count={self.oom_count}, consec_ooms={self._consecutive_ooms})! "
                "Repeated OOM step-downs indicate VRAM leak, missing prompt_len token-budget metadata, or oversized initial bs."
            )
            self.alerts_emitted.append(msg)
            print(msg, flush=True)
        return fallback_bs

    def _record_oom_state(self, step_i: int, failed_bs: int, fallback_bs: int, phase: str) -> None:
        self._consecutive_ooms += 1
        self._last_oom_step = step_i
        self.oom_count += 1
        self.last_oom_phase = str(phase or "")
        self._last_oom_was_capped = bool(self._last_cap > 0 and self._last_cap < self.initial_batch_size)
        self._ctrl_stat_sig = None
        self.oom_ceiling = failed_bs if self.oom_ceiling is None else min(self.oom_ceiling, failed_bs)
        self.batch_size = fallback_bs
        self._peak_bs_seen = max(self._peak_bs_seen, failed_bs)
        if not self._oom_bs_trail or self._oom_bs_trail[-1] != failed_bs:
            self._oom_bs_trail.append(failed_bs)
        self._oom_bs_trail.append(fallback_bs)


__all__ = [
    "EVAL_BS_ACK_ENV",
    "EVAL_BS_CTRL_ENV",
    "EvalBatchClient",
    "OomBackoffConfig",
    "SCHED_HANDSHAKE_ENV",
    "SCHED_PID_ENV",
    "SCHED_TOKEN_ENV",
    "VelarunBypassError",
    "WARM_EVAL_BS_ENV",
    "is_cuda_oom",
    "register_progress_sink",
    "unregister_progress_sink",
    "verify_scheduler_handshake",
]
