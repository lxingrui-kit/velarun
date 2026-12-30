"""Single-Authority Dynamic Evaluation Batch Controller (`batch_control`).

Merges the file-backed v3 IPC coordinator (`EvalBatchController`) and live VRAM/throughput/spill
upshift policy (`BatchPolicyState` / `manage_dyn_eval_bs`) into ONE cohesive module:
  - Canonical v3 IPC (`CtrlCommand` / `WorkerStatus` / `WorkerTelemetry` via `worker/ipc_schema.py`)
  - Shared OLS empirical VRAM slope predictor (`fit_empirical_vram_slope` + `predict_vram_gb`)
    also used by `scheduler/plugin.py`
  - Consistent 3-arg `on_alert(job_name, alert_code, msg)` contract across ALL alerts
    (`WDDM_SHARED_MEM_SPILL`, `VRAM_MONOTONIC_LEAK`, `ADMISSION_STARVED`, `CTRL_IGNORED_DOWNSHIFT`)
  - Clean single-site `fixed_pool=True` yield (telemetry & alerting stay active; zero BS interference)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import re
import secrets
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

from velarun.logging import runlog
from velarun.worker.ipc_schema import (
    CtrlCommand,
    WorkerStatus,
    WorkerTelemetry,
    read_ack_msg,
    write_ctrl_msg,
)

AlertCallback = Callable[[str, str, str], None]


def _emit_alert(on_alert: AlertCallback | None, job_name: str, code: str, msg: str) -> None:
    if on_alert is not None:
        try:
            on_alert(str(job_name), str(code), str(msg))
            return
        except Exception:
            pass
    try:
        print(runlog.paint(msg, "orange_red"), flush=True)
    except Exception:
        print(msg, flush=True)


def fit_empirical_vram_slope(
    samples: Sequence[tuple[int, float]],
    *,
    min_slope: float = 0.02,
) -> tuple[float, float] | None:
    """Fit OLS `vram_gb = intercept + slope * bs` from >=2 distinct batch points."""
    pts: dict[int, float] = {}
    for bs, gb in samples:
        b, g = int(bs), float(gb)
        if b > 0 and g > 0:
            pts[b] = max(pts.get(b, 0.0), g)
    if len(pts) < 2:
        return None
    xs = [float(b) for b in sorted(pts)]
    ys = [pts[int(b)] for b in sorted(pts)]
    n = float(len(xs))
    mx, my = sum(xs) / n, sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-9:
        return None
    cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = max(float(min_slope), cov_xy / var_x)
    intercept = max(0.5, my - slope * mx)
    return round(intercept, 3), round(slope, 4)


def predict_vram_gb(
    target_bs: int,
    *,
    cur_bs: int,
    cur_used_gb: float,
    samples: Sequence[tuple[int, float]] = (),
    base_vram_gb: float = 0.0,
    min_gb: float = 0.0,
    slope_margin: float = 1.10,
    extrapolation_only_margin: bool = False,
) -> float:
    """Single Source of Truth empirical VRAM predictor shared by `batch_control` and `plugin`."""
    t_bs = max(1, int(target_bs))
    fit = fit_empirical_vram_slope(samples) if samples else None
    if fit is not None:
        intercept, slope = fit
        max_seen = max((int(b) for b, _ in samples), default=0)
        eff_margin = float(slope_margin) if (not extrapolation_only_margin or t_bs > max_seen) else 1.0
        pred = intercept + slope * eff_margin * float(t_bs)
        floor_v = float(min_gb) if float(min_gb) > 0.0 else float(cur_used_gb)
        return round(max(floor_v, pred), 2)

    c_bs = max(1, int(cur_bs))
    static_frac = 0.85 if c_bs <= 2 else (0.75 if c_bs <= 4 else 0.60)
    v_static = min(float(cur_used_gb), max(float(cur_used_gb) * static_frac, float(base_vram_gb) * 0.90))
    v_act = max(0.15, float(cur_used_gb) - v_static)
    scale_ratio = float(t_bs) / float(c_bs)
    up_margin = 1.12 if (not extrapolation_only_margin or t_bs > c_bs) else 1.0
    return round(max(float(min_gb), v_static + v_act * scale_ratio * up_margin), 2)


@dataclass
class BatchPolicyState:
    """Per-job live upshift, stabilization, spill, leak, and starvation state."""

    stable_since_ts: float = 0.0
    window_peak_gb: float = 0.0
    peak_samples: deque[tuple[float, float]] = field(default_factory=deque)
    last_upshift_ts: float = 0.0
    upshifts: int = 0
    phase_upshifts: int = 0
    saturated: bool = False
    oom_frozen: bool = False
    last_phase: str = ""
    last_client_gen: int = 0
    last_oom_count: int = 0
    cooldown_reprobes: int = 0
    last_pause_total: int = 0
    last_pause_ts: float = 0.0
    pause_baseline_seen: bool = False
    wddm_nonlocal_base_gb: float = -1.0
    wddm_spill_frozen: bool = False
    wddm_alerted_bs: int = 0
    last_wddm_alert: str = ""
    leak_bs: int = 0
    leak_live_bs: int = 0
    leak_streak: int = 0
    leak_base_gb: float = 0.0
    leak_last_gb: float = 0.0
    leak_last_step: int = 0
    leak_warmup_until_ts: float = 0.0
    leak_warmup_armed: bool = False
    leak_alerted_bs: int = 0
    last_leak_alert: str = ""
    starved_since_ts: float = 0.0
    starved_alerted_phase: str = ""
    last_starved_alert: str = ""


HotEvalState = BatchPolicyState


class EvalBatchController:
    """Single-authority scheduler-side dynamic eval batch coordinator (v3 canonical IPC)."""

    def __init__(
        self,
        job_name: str,
        initial_bs: int,
        *,
        ctrl_dir: str | None = None,
        max_bs: int = 0,
        min_bs: int = 1,
    ) -> None:
        self._lock = threading.RLock()
        self.job_name = str(job_name)
        self.min_bs = max(1, int(min_bs))
        self.initial_bs = max(self.min_bs, int(initial_bs))
        self.cur_bs = self.initial_bs
        self.proven_safe_bs = self.initial_bs
        env_max = os.environ.get("VR_MAX_EVAL_BS", "").strip()
        if int(max_bs or 0) > 0:
            self.max_bs = max(self.initial_bs, int(max_bs))
        elif env_max:
            try:
                self.max_bs = max(self.initial_bs, int(env_max))
            except ValueError:
                self.max_bs = 0
        else:
            self.max_bs = 0
        self._sched_max_bs = self.max_bs

        self.oom_cap_bs: int | None = None
        self.oom_was_contention = False
        self.oom_phase = ""
        self.oom_lanes = 1
        self.oom_free_gb = 0.0
        self.oom_count = 0
        self.solo_ooms = 0
        self.phase_solo_ooms = 0
        self.pending_target: int | None = None
        self.pending_seq = 0
        self._pending_is_downshift = False
        self.last_ctrl_alert = ""
        self.seq = 0
        self.step_count = 0
        self.gpu_steps = 0
        self.client_id = ""
        self.client_gen = 0
        self._last_ack_step = 0
        self._stale_ack_sig: tuple[int, int] | None = None
        self._hb_base_done: dict[str, int] = {}
        self.last_phase = ""
        self.last_spd_s: float | None = None
        self.last_change_ts = time.time()
        self.fixed_pool = False
        self.telemetry = WorkerTelemetry()
        self.peak_live_bs = 0
        self.peak_active_tokens = 0
        self.bs_vram_samples: list[tuple[int, float]] = []
        self.bs_peak_vram: dict[int, float] = {}
        self.bs_spd_samples: dict[int, float] = {}
        self.bs_tps_samples: dict[int, float] = {}
        self.min_vram_gb = 0.0

        self.sched_pid = os.getpid()
        self.sched_token = secrets.token_hex(16)
        base_dir = ctrl_dir or tempfile.gettempdir()
        os.makedirs(base_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", self.job_name)[:64]
        self._nonce = secrets.token_hex(4)
        self.ctrl_path = os.path.join(base_dir, f"vr_eval_bs_{safe}_{os.getpid()}_{self._nonce}.json")
        self.ack_path = self.ctrl_path + ".ack"
        self._write_ctrl(self.cur_bs, reason="init")

    # Clean read/write telemetry properties backed by `self.telemetry: WorkerTelemetry`
    @property
    def last_live_bs(self) -> int:
        return self.telemetry.live_bs

    @last_live_bs.setter
    def last_live_bs(self, val: int) -> None:
        self.telemetry.live_bs = int(val)

    @property
    def live_bs_reported(self) -> bool:
        return self.telemetry.live_bs_reported

    @live_bs_reported.setter
    def live_bs_reported(self, val: bool) -> None:
        self.telemetry.live_bs_reported = bool(val)

    @property
    def last_total_items(self) -> int:
        return self.telemetry.remaining_items

    @last_total_items.setter
    def last_total_items(self, val: int) -> None:
        self.telemetry.remaining_items = int(val)

    @property
    def last_active_tokens(self) -> int:
        return self.telemetry.active_tokens

    @last_active_tokens.setter
    def last_active_tokens(self, val: int) -> None:
        self.telemetry.active_tokens = int(val)

    @property
    def token_budget_pauses(self) -> int:
        return self.telemetry.token_budget_pauses

    @token_budget_pauses.setter
    def token_budget_pauses(self, val: int) -> None:
        self.telemetry.token_budget_pauses = int(val)

    @property
    def watermark_pauses(self) -> int:
        return self.telemetry.watermark_pauses

    @watermark_pauses.setter
    def watermark_pauses(self, val: int) -> None:
        self.telemetry.watermark_pauses = int(val)

    @property
    def last_tokens_per_sec(self) -> float:
        return self.telemetry.tokens_per_sec

    @last_tokens_per_sec.setter
    def last_tokens_per_sec(self, val: float) -> None:
        self.telemetry.tokens_per_sec = float(val)

    @property
    def gen_tokens(self) -> int:
        return self.telemetry.gen_tokens

    @gen_tokens.setter
    def gen_tokens(self, val: int) -> None:
        self.telemetry.gen_tokens = int(val)

    @property
    def decode_steps(self) -> int:
        return self.telemetry.decode_steps

    @decode_steps.setter
    def decode_steps(self, val: int) -> None:
        self.telemetry.decode_steps = int(val)

    @property
    def sub_done(self) -> int:
        return self.telemetry.sub_done

    @sub_done.setter
    def sub_done(self, val: int) -> None:
        self.telemetry.sub_done = int(val)

    @property
    def sub_total(self) -> int:
        return self.telemetry.sub_total

    @sub_total.setter
    def sub_total(self, val: int) -> None:
        self.telemetry.sub_total = int(val)

    @property
    def sub_open(self) -> bool:
        return self.telemetry.sub_open

    @sub_open.setter
    def sub_open(self, val: bool) -> None:
        self.telemetry.sub_open = bool(val)

    @property
    def sub_unit(self) -> str:
        return self.telemetry.sub_unit

    @sub_unit.setter
    def sub_unit(self, val: str) -> None:
        self.telemetry.sub_unit = str(val)

    @property
    def torch_reserved_gb(self) -> float:
        return self.telemetry.torch_reserved_gb

    @torch_reserved_gb.setter
    def torch_reserved_gb(self, val: float) -> None:
        self.telemetry.torch_reserved_gb = float(val)

    @property
    def torch_allocated_gb(self) -> float:
        return self.telemetry.torch_allocated_gb

    @torch_allocated_gb.setter
    def torch_allocated_gb(self, val: float) -> None:
        self.telemetry.torch_allocated_gb = float(val)

    @property
    def dxgi_nonlocal_gb(self) -> float:
        return self.telemetry.dxgi_nonlocal_gb

    @dxgi_nonlocal_gb.setter
    def dxgi_nonlocal_gb(self, val: float) -> None:
        self.telemetry.dxgi_nonlocal_gb = float(val)

    def _write_ctrl(
        self,
        target_bs: int,
        *,
        reason: str = "",
        allow_reprobe: bool = False,
        allow_downshift: bool = True,
    ) -> None:
        with self._lock:
            self.seq += 1
            cmd = CtrlCommand(
                job=self.job_name,
                seq=self.seq,
                target_bs=int(target_bs),
                reason=str(reason),
                allow_reprobe=bool(allow_reprobe),
                allow_downshift=bool(allow_downshift),
                scheduler_pid=self.sched_pid,
                token=self.sched_token,
            )
            try:
                write_ctrl_msg(self.ctrl_path, cmd)
            except OSError:
                pass

    def request_bs(
        self,
        target_bs: int,
        *,
        reason: str = "upshift",
        allow_reprobe: bool = False,
        allow_downshift: bool = True,
    ) -> int:
        with self._lock:
            t = max(self.min_bs, int(target_bs))
            if self.max_bs > 0:
                t = min(self.max_bs, t)
            if self.oom_cap_bs is not None and not allow_reprobe:
                t = min(t, max(self.min_bs, self.oom_cap_bs - 1))
            if t == self.cur_bs and self.pending_target is None:
                return self.cur_bs
            self._pending_is_downshift = t < self.cur_bs
            self.pending_target = t
            self._write_ctrl(t, reason=reason, allow_reprobe=allow_reprobe, allow_downshift=allow_downshift)
            self.pending_seq = self.seq
            self.last_change_ts = time.time()
            return t

    def _reset_phase_metrics(self, *, clear_oom: bool = True, reset_steps: bool = False) -> None:
        with self._lock:
            self.bs_vram_samples.clear()
            self.bs_peak_vram.clear()
            self.bs_spd_samples.clear()
            self.bs_tps_samples.clear()
            self.phase_solo_ooms = 0
            self.peak_live_bs = 0
            self.telemetry = WorkerTelemetry(
                torch_reserved_gb=self.telemetry.torch_reserved_gb,
                torch_allocated_gb=self.telemetry.torch_allocated_gb,
                dxgi_nonlocal_gb=self.telemetry.dxgi_nonlocal_gb,
            )
            self.gpu_steps = 0
            self._last_ack_step = 0
            if reset_steps:
                self.step_count = 0
                self.pending_target = None
                self._pending_is_downshift = False
            if clear_oom and self.oom_cap_bs is not None:
                self.clear_oom_cap()

    def reset_task_telemetry(self) -> None:
        """Reset task-scoped progress/decode telemetry on chain task switch and mask stale ack."""
        with self._lock:
            self._reset_phase_metrics(clear_oom=False, reset_steps=False)
            self.last_phase = ""
            self.last_spd_s = None
            self._hb_base_done.clear()
            try:
                st = os.stat(self.ack_path)
                self._stale_ack_sig = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                self._stale_ack_sig = None

    def observe_heartbeat(self, hb: dict[str, Any]) -> None:
        """Update controller state from parsed `[step-hb]` stdout telemetry."""
        with self._lock:
            phase = str(hb.get("phase") or "")
            has_bs = "bs" in hb and int(hb.get("bs") or 0) > 0
            ack_active = os.path.isfile(self.ack_path)
            if ack_active and not has_bs and self.last_phase and phase and phase != self.last_phase:
                return

            if phase and self.last_phase and phase != self.last_phase:
                clear_oom = bool(self.oom_cap_bs is not None and (self.oom_was_contention or self.oom_phase != phase))
                self._reset_phase_metrics(clear_oom=clear_oom, reset_steps=False)
            if phase:
                self.last_phase = phase
            done = int(hb.get("done") or 0)
            total = int(hb.get("total") or 0)
            spd = float(hb.get("spd_s") or 0.0) if "spd_s" in hb else 0.0
            phase_key = phase or self.last_phase or "_"
            if phase_key not in self._hb_base_done:
                self._hb_base_done[phase_key] = done if (spd <= 0.0 and not has_bs) else 0
            real_done = max(0, done - self._hb_base_done.get(phase_key, 0))
            if total > 0 and (has_bs or not ack_active):
                self.telemetry.remaining_items = max(self.telemetry.remaining_items, total)
            if real_done > 0 and (spd > 0.0 or has_bs):
                self.step_count = max(self.step_count, done)
                self.gpu_steps = max(self.gpu_steps, real_done)
            elif not ack_active and done > self.step_count and spd > 0.0:
                self.step_count = done
                self.gpu_steps = max(self.gpu_steps, real_done)

            if has_bs:
                bs = int(hb["bs"])
                self.peak_live_bs = max(self.peak_live_bs, bs)
                if not ack_active:
                    self.cur_bs = bs
                if self.pending_target is not None and bs == self.pending_target:
                    self.pending_target = None
                    self._pending_is_downshift = False
                if bs > self.proven_safe_bs and real_done >= 1:
                    self.proven_safe_bs = bs
            if spd > 0.0 and (has_bs or not ack_active):
                self.last_spd_s = spd
                is_partial_tail = total > 0 and done == total and self.cur_bs > 1 and total > self.cur_bs and (total % self.cur_bs) != 0
                if not is_partial_tail or self.cur_bs not in self.bs_spd_samples:
                    self.bs_spd_samples[self.cur_bs] = spd

    def poll_ack(
        self,
        *,
        lanes_on_card: int = 1,
        free_gb: float = 0.0,
        on_alert: AlertCallback | None = None,
    ) -> WorkerStatus | None:
        """Read canonical v3 `WorkerStatus` ack JSON and reconcile controller state."""
        if not os.path.isfile(self.ack_path):
            return None
        with self._lock:
            stale_sig = self._stale_ack_sig
        if stale_sig is not None:
            try:
                st = os.stat(self.ack_path)
                if (int(st.st_mtime_ns), int(st.st_size)) == stale_sig:
                    return None
                with self._lock:
                    self._stale_ack_sig = None
            except OSError:
                return None

        status = read_ack_msg(self.ack_path)
        if status is None:
            return None

        with self._lock:
            if status.client_id:
                if self.client_id and status.client_id != self.client_id:
                    self.client_gen += 1
                    self._reset_phase_metrics(clear_oom=True, reset_steps=True)
                    self.max_bs = self._sched_max_bs
                    self.oom_count = self.solo_ooms = 0
                    self.oom_phase = ""
                    self.oom_lanes = 1
                    self.oom_free_gb = 0.0
                    self.peak_active_tokens = 0
                    self.last_spd_s = None
                    self.last_ctrl_alert = ""
                    self.min_vram_gb = 0.0
                    self.fixed_pool = False
                    self.telemetry = WorkerTelemetry()
                    self._hb_base_done.clear()
                    self.last_phase = ""
                    new_init = max(self.min_bs, status.initial_bs or status.active_bs or self.min_bs)
                    self.initial_bs = self.proven_safe_bs = new_init
                self.client_id = status.client_id

            if status.phase and self.last_phase and status.phase != self.last_phase:
                self._reset_phase_metrics(clear_oom=True, reset_steps=False)
                self.pending_target = None
                self._pending_is_downshift = False
            if status.phase:
                self.last_phase = status.phase

            if status.oom_bs and (status.oom_count > self.oom_count or (status.oom_count == 0 and self.oom_cap_bs != status.oom_bs)):
                self.on_oom_stepdown(
                    status.oom_bs,
                    contention=(int(lanes_on_card) > 1),
                    lanes_on_card=int(lanes_on_card),
                    free_gb=float(free_gb),
                    phase=status.oom_phase or status.phase,
                    emit_ctrl=False,
                )
                if status.oom_count > self.oom_count:
                    self.oom_count = status.oom_count

            if status.max_bs > 0:
                self.max_bs = min(self._sched_max_bs, status.max_bs) if self._sched_max_bs > 0 else status.max_bs
            else:
                self.max_bs = self._sched_max_bs

            t_in = status.telemetry
            if t_in.live_bs_reported or t_in.live_bs > 0:
                self.telemetry.live_bs_reported = True
                self.telemetry.live_bs = t_in.live_bs
            if t_in.live_bs > 0:
                self.peak_live_bs = max(self.peak_live_bs, t_in.live_bs)
            if t_in.remaining_items > 0:
                self.telemetry.remaining_items = max(self.telemetry.remaining_items, t_in.remaining_items)
            if t_in.active_tokens > 0:
                self.telemetry.active_tokens = t_in.active_tokens
                self.peak_active_tokens = max(self.peak_active_tokens, t_in.active_tokens)
            self.telemetry.token_budget_pauses = max(self.telemetry.token_budget_pauses, t_in.token_budget_pauses)
            self.telemetry.watermark_pauses = max(self.telemetry.watermark_pauses, t_in.watermark_pauses)
            if t_in.tokens_per_sec > 0.0:
                self.telemetry.tokens_per_sec = t_in.tokens_per_sec
            self.telemetry.gen_tokens = max(self.telemetry.gen_tokens, t_in.gen_tokens)
            self.telemetry.decode_steps = max(self.telemetry.decode_steps, t_in.decode_steps)
            self.telemetry.sub_done = t_in.sub_done
            self.telemetry.sub_total = t_in.sub_total
            self.telemetry.sub_open = t_in.sub_open
            self.telemetry.sub_unit = t_in.sub_unit
            self.telemetry.torch_reserved_gb = t_in.torch_reserved_gb
            self.telemetry.torch_allocated_gb = t_in.torch_allocated_gb
            self.telemetry.dxgi_nonlocal_gb = t_in.dxgi_nonlocal_gb
            self.fixed_pool = bool(status.fixed_pool)

            if status.active_bs > 0:
                if self.pending_target is not None and status.seq >= self.pending_seq and self._pending_is_downshift and status.active_bs > self.pending_target:
                    msg = (
                        f"[ALERT][CTRL_IGNORED_DOWNSHIFT] job={self.job_name} "
                        f"requested=B{self.pending_target} acked=B{status.active_bs} "
                        f"(seq={status.seq} >= pending_seq={self.pending_seq})!"
                    )
                    self.last_ctrl_alert = msg
                    _emit_alert(on_alert, self.job_name, "CTRL_IGNORED_DOWNSHIFT", msg)
                self.cur_bs = status.active_bs
                if t_in.tokens_per_sec > 0.0:
                    self.bs_tps_samples[status.active_bs] = t_in.tokens_per_sec
                if self.pending_target is not None and status.seq >= self.pending_seq:
                    self.pending_target = None
                    self._pending_is_downshift = False
                    self.last_change_ts = time.time()

            if status.step > self._last_ack_step:
                self.gpu_steps += status.step - self._last_ack_step
                self._last_ack_step = status.step
            elif status.step < self._last_ack_step:
                self._last_ack_step = status.step
                if status.step > 0:
                    self.gpu_steps += status.step
            self.step_count = max(self.step_count, status.step)
            if self.cur_bs > self.proven_safe_bs and self.gpu_steps >= 1:
                self.proven_safe_bs = self.cur_bs
            return status

    def record_vram_sample(self, vram_gb: float) -> None:
        with self._lock:
            if vram_gb <= 0 or self.cur_bs <= 0:
                return
            bs, val = int(self.cur_bs), float(vram_gb)
            if (self.gpu_steps >= 1 or self.step_count >= 1) and val >= 0.5:
                if self.min_vram_gb <= 0.0 or val < self.min_vram_gb:
                    self.min_vram_gb = val
            if self.peak_live_bs > 0 and self.peak_live_bs < max(1, int(bs * 0.65)):
                return
            if val > self.bs_peak_vram.get(bs, 0.0):
                self.bs_peak_vram[bs] = val
            self.bs_vram_samples.append((bs, val))
            if len(self.bs_vram_samples) > 32:
                self.bs_vram_samples = self.bs_vram_samples[-32:]

    def peak_vram_samples(self) -> list[tuple[int, float]]:
        with self._lock:
            peaks = dict(self.bs_peak_vram)
            for bs, val in self.bs_vram_samples:
                if float(val) > peaks.get(int(bs), 0.0):
                    peaks[int(bs)] = float(val)
            return sorted(peaks.items())

    def on_oom_stepdown(
        self,
        failed_bs: int,
        *,
        contention: bool = False,
        lanes_on_card: int = 1,
        free_gb: float = 0.0,
        phase: str = "",
        emit_ctrl: bool = True,
    ) -> int:
        with self._lock:
            fb = max(self.min_bs, int(failed_bs))
            self.oom_cap_bs = fb if self.oom_cap_bs is None else min(self.oom_cap_bs, fb)
            self.oom_was_contention = bool(contention or int(lanes_on_card) > 1)
            self.oom_lanes = max(1, int(lanes_on_card))
            self.oom_free_gb = float(free_gb)
            self.oom_phase = str(phase or self.last_phase)
            self.oom_count += 1
            if not self.oom_was_contention:
                self.solo_ooms += 1
                self.phase_solo_ooms += 1
            mid = int(round(self.proven_safe_bs * 1.5))
            target = mid if (self.proven_safe_bs < mid < fb) else max(self.min_bs, min(self.proven_safe_bs, max(self.min_bs, fb // 2)))
            self.cur_bs = target
            self.pending_target = None
            self._pending_is_downshift = False
            if emit_ctrl:
                self._write_ctrl(target, reason=f"oom_rollback_from_{fb}", allow_downshift=True)
            self.last_change_ts = time.time()
            return target

    def clear_oom_cap(self) -> None:
        with self._lock:
            self.oom_cap_bs = None
            self.oom_was_contention = False

    def export_oom_context(self) -> dict[str, Any]:
        with self._lock:
            return {
                "oom_cap_bs": self.oom_cap_bs,
                "oom_phase": self.oom_phase,
                "oom_lanes": self.oom_lanes,
                "oom_free_gb": round(self.oom_free_gb, 2),
                "oom_count": self.oom_count,
                "solo_ooms": self.solo_ooms,
                "oom_was_contention": self.oom_was_contention,
            }

    def restore_oom_context(self, ctx: dict[str, Any] | None) -> None:
        if not isinstance(ctx, dict):
            return
        with self._lock:
            cap = ctx.get("oom_cap_bs")
            if cap is not None and int(cap) > 0:
                self.oom_cap_bs = int(cap)
            self.oom_phase = str(ctx.get("oom_phase") or "")
            self.oom_lanes = max(1, int(ctx.get("oom_lanes") or 1))
            self.oom_free_gb = float(ctx.get("oom_free_gb") or 0.0)
            self.oom_count = max(0, int(ctx.get("oom_count") or 0))
            self.solo_ooms = max(0, int(ctx.get("solo_ooms") or 0))
            self.oom_was_contention = bool(ctx.get("oom_was_contention", False))

    def cleanup(self) -> None:
        with self._lock:
            for p in (self.ctrl_path, self.ack_path):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass


def _reset_window_peak(state: BatchPolicyState, ts: float, used_gb: float) -> None:
    state.peak_samples.clear()
    u = float(used_gb)
    state.peak_samples.append((float(ts), u))
    state.window_peak_gb = u


def _update_sliding_window_peak(state: BatchPolicyState, ts: float, used_gb: float, *, window_s: float = 30.0) -> float:
    t_now, u = float(ts), float(used_gb)
    if not state.peak_samples and state.window_peak_gb > 0.0 and state.stable_since_ts > 0.0:
        state.peak_samples.append((float(state.stable_since_ts), float(state.window_peak_gb)))
    horizon = max(float(window_s), 30.0)
    while state.peak_samples and (t_now - state.peak_samples[0][0]) > horizon:
        state.peak_samples.popleft()
    state.peak_samples.append((t_now, u))
    peak = max(v for _, v in state.peak_samples)
    state.window_peak_gb = peak
    return peak


def stabilization_window_s(
    free_gb: float,
    total_gb: float,
    *,
    min_window_s: float = 18.0,
    max_window_s: float = 45.0,
) -> float:
    """Headroom-scaled stabilization window: 18s when free >= 45% of card, up to 45s when tight."""
    frac = max(0.0, min(1.0, float(free_gb) / max(1.0, float(total_gb))))
    if frac >= 0.45:
        return float(min_window_s)
    if frac <= 0.12:
        return float(max_window_s)
    alpha = (0.45 - frac) / (0.45 - 0.12)
    return round(float(min_window_s) + alpha * (float(max_window_s) - float(min_window_s)), 1)


def _throughput_saturated(
    ctrl: EvalBatchController,
    *,
    regression_ratio: float = 0.95,
    min_gain_ratio: float | None = None,
    gpu_util_pct: float | None = None,
) -> bool:
    if len(ctrl.bs_tps_samples) >= 2:
        (prev_bs, prev_tps), (cur_bs, cur_tps) = sorted(ctrl.bs_tps_samples.items())[-2:]
        if cur_bs > prev_bs and prev_tps > 0 and cur_tps > 0:
            return ((cur_tps - prev_tps) / prev_tps < float(min_gain_ratio)) if min_gain_ratio is not None else (cur_tps < prev_tps * float(regression_ratio))
    if len(ctrl.bs_spd_samples) < 2 or (gpu_util_pct is not None and float(gpu_util_pct) < 85.0):
        return False
    (prev_bs, prev_spd), (cur_bs, cur_spd) = sorted(ctrl.bs_spd_samples.items())[-2:]
    if cur_bs <= prev_bs or prev_spd <= 0 or cur_spd <= 0:
        return False
    if min_gain_ratio is not None:
        return (prev_spd - cur_spd) / prev_spd < float(min_gain_ratio)
    return (1.0 / cur_spd) < (1.0 / prev_spd) * float(regression_ratio)


def _predict_vram_gb(ctrl: EvalBatchController, cur_used_gb: float, target_bs: int) -> float:
    return predict_vram_gb(
        target_bs,
        cur_bs=ctrl.cur_bs,
        cur_used_gb=cur_used_gb,
        samples=ctrl.peak_vram_samples(),
        base_vram_gb=ctrl.min_vram_gb,
    )


def _candidate_batch_sizes(
    cur_bs: int,
    *,
    max_bs: int,
    oom_cap_bs: int | None,
    allow_reprobe: bool,
    free_gb: float,
    total_gb: float,
) -> list[int]:
    explicit_cap = int(max_bs) if int(max_bs or 0) > 0 else None
    raw: list[int] = []
    if oom_cap_bs is not None and not allow_reprobe:
        ceil_bs = int(oom_cap_bs)
        if (ceil_bs - cur_bs) > max(1, cur_bs // 16):
            mid = (cur_bs + ceil_bs) // 2
            if mid > cur_bs:
                raw.append(mid)
                qtr = (cur_bs + mid) // 2
                if qtr > cur_bs:
                    raw.append(qtr)
    else:
        frac = float(free_gb) / max(1.0, float(total_gb))
        max_mult = 8 if (frac >= 0.75 and cur_bs <= 2) else (4 if (frac >= 0.60 and cur_bs <= 4) else (2 if frac >= 0.35 else 1))
        raw.extend(cur_bs * m for m in (8, 4, 2) if m <= max_mult)
        if cur_bs >= 4:
            raw.extend((cur_bs * n) // d for n, d in ((3, 2), (5, 4)) if (cur_bs * n) // d > cur_bs)
        else:
            raw.append(cur_bs + 1)

    seen: set[int] = set()
    out: list[int] = []
    for c in raw:
        cb = min(c, explicit_cap) if explicit_cap is not None else c
        if oom_cap_bs is not None and not allow_reprobe:
            cb = min(cb, int(oom_cap_bs) - 1)
        if cb > cur_bs and cb not in seen:
            seen.add(cb)
            out.append(cb)
    out.sort(reverse=True)
    return out


def _choose_next_bs(cur_bs: int, *, max_bs: int, oom_cap_bs: int | None, free_gb: float, total_gb: float, allow_reprobe: bool = False) -> int | None:
    cands = _candidate_batch_sizes(cur_bs, max_bs=max_bs, oom_cap_bs=oom_cap_bs, allow_reprobe=allow_reprobe, free_gb=free_gb, total_gb=total_gb)
    return cands[0] if cands else None


def manage_dyn_eval_bs(
    ctrl: EvalBatchController,
    state: BatchPolicyState,
    *,
    card_used_gb: float,
    card_total_gb: float,
    reserve_gb: float,
    budget_gb: float | None = None,
    gpu_util_pct: float | None = None,
    is_windows: bool | None = None,
    running_on_card: int = 1,
    unalloc_other_gb: float = 0.0,
    allow_multilane: bool = False,
    pending_peer_min_vram_gb: float | None = None,
    proc_vram_gb: float | None = None,
    now: float | None = None,
    peak_rise_eps_gb: float = 0.4,
    min_window_s: float = 18.0,
    max_window_s: float = 45.0,
    min_gain_ratio: float | None = None,
    regression_ratio: float = 0.95,
    reset_bs_on_phase_change: bool | None = None,
    on_upshift: Any | None = None,
    vram_leak_min_delta_gb: float | None = None,
    vram_leak_min_steps: int = 4,
    vram_leak_warmup_s: float = 25.0,
    on_alert: AlertCallback | None = None,
) -> int | None:
    """Evaluate telemetry/alerts and decide whether to upshift (or spill-downshift) batch size."""
    t = time.time() if now is None else float(now)
    eff_budget_gb = max(0.0, float(budget_gb)) if budget_gb is not None else max(0.0, float(card_total_gb) - float(reserve_gb))
    raw_free_gb = max(0.0, eff_budget_gb - float(card_used_gb))
    ctrl.poll_ack(lanes_on_card=running_on_card, free_gb=raw_free_gb, on_alert=on_alert)

    client_changed = ctrl.client_gen != state.last_client_gen
    if client_changed:
        state.last_client_gen = ctrl.client_gen
    phase_changed = bool(ctrl.last_phase and state.last_phase and ctrl.last_phase != state.last_phase)
    if phase_changed or client_changed:
        state.phase_upshifts = state.cooldown_reprobes = state.last_pause_total = 0
        state.saturated = state.oom_frozen = state.wddm_spill_frozen = state.pause_baseline_seen = False
        state.wddm_alerted_bs = state.leak_streak = state.leak_alerted_bs = 0
        state.last_pause_ts = state.starved_since_ts = 0.0
        state.starved_alerted_phase = ""
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        state.leak_bs = ctrl.cur_bs
        state.leak_live_bs = ctrl.peak_live_bs
        state.leak_base_gb = state.leak_last_gb = float(card_used_gb)
        state.leak_last_step = ctrl.gpu_steps
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True
        if client_changed:
            state.wddm_nonlocal_base_gb = -1.0
            state.last_oom_count = ctrl.oom_count
            state.last_phase = ctrl.last_phase
            return None
        want_reset = bool(reset_bs_on_phase_change) if reset_bs_on_phase_change is not None else (os.environ.get("VR_RESET_BS_ON_PHASE", "").strip().lower() in ("1", "true", "yes"))
        if want_reset and ctrl.cur_bs > ctrl.initial_bs:
            safe_bs = max(ctrl.initial_bs, ctrl.cur_bs // 2)
            if safe_bs < ctrl.cur_bs:
                ctrl.request_bs(safe_bs, reason=f"phase_reset_{ctrl.last_phase}", allow_reprobe=True, allow_downshift=True)
                state.last_phase = ctrl.last_phase
                return safe_bs
    if ctrl.last_phase:
        state.last_phase = ctrl.last_phase

    oom_just = ctrl.oom_count > state.last_oom_count
    if oom_just:
        state.saturated = False
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        state.last_oom_count = ctrl.oom_count
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True

    # 1. Windows WDDM shared-RAM spill guard (alert + downshift)
    if (os.name == "nt") if is_windows is None else bool(is_windows):
        tr_gb, dx_gb = ctrl.torch_reserved_gb, ctrl.dxgi_nonlocal_gb
        if dx_gb > 0.0 and (state.wddm_nonlocal_base_gb < 0.0 or dx_gb < state.wddm_nonlocal_base_gb):
            state.wddm_nonlocal_base_gb = dx_gb
        nl_jump = max(0.0, dx_gb - state.wddm_nonlocal_base_gb) if (dx_gb > 0.0 and state.wddm_nonlocal_base_gb >= 0.0) else 0.0
        if (card_total_gb > 0.0 and tr_gb > float(card_total_gb) * 0.88) or nl_jump > 0.25:
            state.wddm_spill_frozen = True
            if state.wddm_alerted_bs != ctrl.cur_bs:
                state.wddm_alerted_bs = ctrl.cur_bs
                msg = (
                    f"[ALERT][WDDM_SHARED_MEM_SPILL] job={ctrl.job_name} bs={ctrl.cur_bs} "
                    f"torch_reserved={tr_gb:.2f}/{card_total_gb:.1f}GiB dxgi_nonlocal={dx_gb:.2f}GiB (+{nl_jump:.2f}GiB)! "
                    "Freezing upshift and issuing proactive downshift to prevent PCIe shared-RAM thrash."
                )
                state.last_wddm_alert = msg
                _emit_alert(on_alert, ctrl.job_name, "WDDM_SHARED_MEM_SPILL", msg)
            if ctrl.cur_bs > ctrl.min_bs and ctrl.pending_target is None:
                down_bs = max(ctrl.min_bs, ctrl.cur_bs // 2)
                if down_bs < ctrl.cur_bs:
                    applied = ctrl.request_bs(down_bs, reason="wddm_spill_downshift", allow_reprobe=False, allow_downshift=True)
                    state.stable_since_ts = t
                    _reset_window_peak(state, t, float(card_used_gb))
                    return applied
            return None

    # 2. Process-level monotonic VRAM leak detector
    if proc_vram_gb is not None and float(proc_vram_gb) > 0.0:
        leak_used_gb, leak_src = float(proc_vram_gb), "proc_vram"
    elif ctrl.torch_reserved_gb > 0.0:
        leak_used_gb, leak_src = ctrl.torch_reserved_gb, "torch_reserved"
    elif int(running_on_card) <= 1:
        leak_used_gb, leak_src = float(card_used_gb), "card_solo"
    else:
        leak_used_gb, leak_src = None, "unavailable_multilane"

    if not state.leak_warmup_armed and ctrl.gpu_steps >= 1:
        state.leak_warmup_armed = True
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    in_warmup = t < state.leak_warmup_until_ts
    if leak_used_gb is None:
        state.leak_streak = 0
    else:
        if (
            ctrl.step_count < 1 or ctrl.gpu_steps < 2 or in_warmup
            or (ctrl.live_bs_reported and ctrl.peak_live_bs <= 0)
            or state.leak_bs <= 0 or state.leak_base_gb < 1.0
            or ctrl.cur_bs != state.leak_bs
            or (ctrl.peak_live_bs > 0 and ctrl.peak_live_bs != state.leak_live_bs)
            or oom_just or phase_changed
        ):
            state.leak_bs = ctrl.cur_bs if (ctrl.step_count >= 1 and ctrl.gpu_steps >= 2 and not in_warmup) else 0
            state.leak_live_bs = ctrl.peak_live_bs
            state.leak_streak = 0
            state.leak_base_gb = state.leak_last_gb = leak_used_gb
            state.leak_last_step = ctrl.gpu_steps
        elif leak_used_gb > state.leak_last_gb + 0.5 and ctrl.gpu_steps > state.leak_last_step:
            state.leak_streak += 1
            state.leak_last_gb = leak_used_gb
            state.leak_last_step = ctrl.gpu_steps
            leak_thresh = float(vram_leak_min_delta_gb) if vram_leak_min_delta_gb is not None else float(os.environ.get("VR_ALERT_VRAM_LEAK_GB", "8.0") or 8.0)
            delta = leak_used_gb - state.leak_base_gb
            if leak_thresh > 0.0 and state.leak_streak >= max(2, int(vram_leak_min_steps)) and delta >= leak_thresh and state.leak_alerted_bs != ctrl.cur_bs:
                state.leak_alerted_bs = ctrl.cur_bs
                msg = (
                    f"[ALERT][VRAM_MONOTONIC_LEAK] job={ctrl.job_name} bs={ctrl.cur_bs} "
                    f"{leak_src}={state.leak_base_gb:.1f}->{leak_used_gb:.1f}GiB (+{delta:.1f}GiB over "
                    f"{state.leak_streak} consecutive step-advancing rises at steady bs)! Likely tensor/cache leak "
                    "or CUDACachingAllocator fragmentation."
                )
                state.last_leak_alert = msg
                _emit_alert(on_alert, ctrl.job_name, "VRAM_MONOTONIC_LEAK", msg)
        elif leak_used_gb < state.leak_last_gb - 1.0:
            state.leak_streak = 0
            state.leak_base_gb = state.leak_last_gb = leak_used_gb
            state.leak_last_step = ctrl.gpu_steps

    # 3. Admission-starvation detector (consistent 3-arg `on_alert`)
    if ctrl.pending_target is None and ctrl.step_count >= 1 and ctrl.gpu_steps >= 1 and not (ctrl.live_bs_reported and ctrl.peak_live_bs <= 0) and not state.wddm_spill_frozen:
        if ctrl.last_live_bs == 1 and ctrl.cur_bs >= 4 and ctrl.last_total_items >= 4 and ctrl.watermark_pauses > 0:
            if state.starved_since_ts <= 0.0:
                state.starved_since_ts = t
            elif (t - state.starved_since_ts) >= 45.0:
                ph_key = ctrl.last_phase or "_"
                if state.starved_alerted_phase != ph_key:
                    state.starved_alerted_phase = ph_key
                    msg = (
                        f"[ALERT][ADMISSION_STARVED] job={ctrl.job_name} phase={ctrl.last_phase or '?'} "
                        f"live_bs=1/{ctrl.cur_bs} (remaining={ctrl.last_total_items}, watermark_pauses={ctrl.watermark_pauses}) "
                        "for >=45s! Engine admission is throttled to B=1."
                    )
                    state.last_starved_alert = msg
                    _emit_alert(on_alert, ctrl.job_name, "ADMISSION_STARVED", msg)
        else:
            state.starved_since_ts = 0.0

    # 4. Single-Authority Fixed-Pool Yield (ONE clean yield point; zero BS fights with fixed pool)
    if ctrl.fixed_pool:
        return None

    prev_window_peak = float(state.window_peak_gb)
    cur_window_peak = _update_sliding_window_peak(state, t, float(card_used_gb), window_s=max(30.0, float(min_window_s))) if state.stable_since_ts > 0.0 else max(float(card_used_gb), prev_window_peak)
    anchored_free_gb = max(0.0, eff_budget_gb - max(float(card_used_gb), cur_window_peak))

    cur_pauses = ctrl.token_budget_pauses + ctrl.watermark_pauses
    if state.pause_baseline_seen and cur_pauses > state.last_pause_total:
        state.last_pause_total = cur_pauses
        state.last_pause_ts = t

    allow_reprobe = cautious_reprobe = False
    if ctrl.oom_cap_bs is not None:
        if running_on_card <= 1 and ctrl.oom_was_contention:
            ctrl.clear_oom_cap()
            state.oom_frozen = False
            allow_reprobe = True
        elif running_on_card < ctrl.oom_lanes:
            state.oom_frozen = False
            allow_reprobe = True
        elif ctrl.last_phase and ctrl.oom_phase and ctrl.last_phase != ctrl.oom_phase:
            ctrl.clear_oom_cap()
            state.oom_frozen = False
            allow_reprobe = True
        elif ctrl.solo_ooms < 2 and anchored_free_gb >= (ctrl.oom_free_gb + 0.10 * eff_budget_gb):
            allow_reprobe = True
        elif state.cooldown_reprobes < 3 and anchored_free_gb >= 0.35 * eff_budget_gb and anchored_free_gb >= (ctrl.oom_free_gb + 0.15 * eff_budget_gb) and (t - max(ctrl.last_change_ts, state.last_upshift_ts)) >= 60.0:
            state.oom_frozen = False
            allow_reprobe = cautious_reprobe = True

    if ctrl.pending_target is not None or ctrl.step_count < 1 or ctrl.gpu_steps < 1 or (ctrl.live_bs_reported and ctrl.peak_live_bs <= 0) or state.wddm_spill_frozen:
        return None
    if running_on_card > 1 and not allow_multilane:
        return None
    if state.saturated or _throughput_saturated(ctrl, regression_ratio=regression_ratio, min_gain_ratio=min_gain_ratio, gpu_util_pct=gpu_util_pct):
        state.saturated = True
        return None

    free_gb = max(0.0, raw_free_gb - max(0.0, float(unalloc_other_gb)))
    if pending_peer_min_vram_gb is not None and pending_peer_min_vram_gb > 0 and free_gb >= float(pending_peer_min_vram_gb):
        free_gb = max(0.0, free_gb - float(pending_peer_min_vram_gb))
    if free_gb <= 1.0:
        return None

    if state.stable_since_ts <= 0.0:
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        return None

    eff_used_gb = max(float(card_used_gb), cur_window_peak)
    free_gb = min(free_gb, max(0.0, eff_budget_gb - eff_used_gb - max(0.0, float(unalloc_other_gb))))
    if free_gb <= 1.0:
        return None

    if not allow_reprobe and ctrl.oom_cap_bs is not None:
        if state.oom_frozen:
            return None
        if eff_budget_gb > 0.0:
            used_frac = eff_used_gb / eff_budget_gb
            if (ctrl.phase_solo_ooms >= 2 and used_frac >= 0.78) or (ctrl.phase_solo_ooms >= 1 and used_frac >= 0.88):
                state.oom_frozen = True
                return None

    if float(card_used_gb) > prev_window_peak + max(float(peak_rise_eps_gb), free_gb * 0.055):
        state.stable_since_ts = t
        return None

    free_frac = free_gb / max(1.0, float(card_total_gb))
    eff_min_win = (6.0 if free_frac >= 0.60 else 8.0) if ((state.upshifts == 0 or state.phase_upshifts == 0) and ctrl.phase_solo_ooms == 0 and free_frac >= 0.45 and abs(float(min_window_s) - 18.0) < 1e-6) else float(min_window_s)
    win_s = stabilization_window_s(free_gb, card_total_gb, min_window_s=eff_min_win, max_window_s=max_window_s)
    if (t - state.stable_since_ts) < win_s:
        return None

    if cur_pauses > 0:
        if not state.pause_baseline_seen:
            state.pause_baseline_seen = True
            state.last_pause_total = cur_pauses
            state.last_pause_ts = t
            return None
        if cur_pauses > state.last_pause_total:
            state.last_pause_total = cur_pauses
            state.last_pause_ts = t
            return None
        if (t - state.last_pause_ts) < max(float(win_s), 30.0):
            return None

    if ctrl.last_total_items > 0 and ctrl.cur_bs >= ctrl.last_total_items:
        return None
    if ctrl.peak_live_bs > 0 and ctrl.peak_live_bs < max(1, int(ctrl.cur_bs * 0.70)):
        return None

    eff_max_bs = min(ctrl.max_bs, ctrl.last_total_items) if (ctrl.last_total_items > 0 and ctrl.max_bs > 0) else (ctrl.last_total_items or ctrl.max_bs)
    cands = _candidate_batch_sizes(ctrl.cur_bs, max_bs=eff_max_bs, oom_cap_bs=ctrl.oom_cap_bs, allow_reprobe=allow_reprobe, free_gb=free_gb, total_gb=card_total_gb)
    if cautious_reprobe and cands:
        gentle_cap = max(ctrl.cur_bs + 1, ctrl.cur_bs * 2)
        if ctrl.oom_cap_bs is not None:
            gap = ctrl.oom_cap_bs - ctrl.cur_bs
            gentle_cap = min(gentle_cap, max(ctrl.cur_bs + 1, (ctrl.cur_bs + ctrl.oom_cap_bs) // 2) if gap > max(1, ctrl.cur_bs // 8) else ctrl.oom_cap_bs)
        cands = [c for c in cands if c <= gentle_cap] or ([gentle_cap] if gentle_cap > ctrl.cur_bs else [])
    if not cands:
        return None

    eff_bgt = eff_used_gb + free_gb
    chosen = next(((c, _predict_vram_gb(ctrl, eff_used_gb, c)) for c in cands if _predict_vram_gb(ctrl, eff_used_gb, c) <= eff_bgt), None)
    if chosen is None:
        return None

    cand_bs, pred_gb = chosen
    applied = ctrl.request_bs(cand_bs, reason=f"hot_upshift_pred_{pred_gb:.1f}G", allow_reprobe=allow_reprobe)
    if applied <= ctrl.cur_bs:
        return None
    state.upshifts += 1
    state.phase_upshifts += 1
    if cautious_reprobe:
        state.cooldown_reprobes += 1
    state.last_upshift_ts = state.stable_since_ts = t
    _reset_window_peak(state, t, float(card_used_gb))
    state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    state.leak_warmup_armed = True
    if on_upshift is not None:
        try:
            on_upshift(ctrl.job_name, ctrl.cur_bs, applied, pred_gb)
        except Exception:
            pass
    return applied


__all__ = [
    "AlertCallback",
    "BatchPolicyState",
    "EvalBatchController",
    "HotEvalState",
    "WorkerTelemetry",
    "_candidate_batch_sizes",
    "_choose_next_bs",
    "_predict_vram_gb",
    "_throughput_saturated",
    "fit_empirical_vram_slope",
    "manage_dyn_eval_bs",
    "predict_vram_gb",
    "stabilization_window_s",
]
