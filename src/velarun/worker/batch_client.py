"""Worker-side dynamic eval batch client and TCP-CUBIC OOM backoff controller.

Speaks the unified JSON control/ack protocol with `velarun.scheduler.gpu.EvalBatchController`
via `VR_EVAL_BS_*` env vars (supporting both `target_bs` and `batch_size` JSON fields).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import gc
import hmac
import json
import os
import re
import sys
import time
import traceback
from typing import Any

from velarun.worker import ipc_schema
from velarun.worker.io import atomic_write_json

EVAL_BS_CTRL_ENV = "VR_EVAL_BS_CTRL"
EVAL_BS_ACK_ENV = "VR_EVAL_BS_ACK"
SCHED_PID_ENV = "VR_SCHED_PID"
SCHED_TOKEN_ENV = "VR_SCHED_TOKEN"
SCHED_HANDSHAKE_ENV = "VR_SCHED_HANDSHAKE"
WARM_EVAL_BS_ENV = "VR_WARM_EVAL_BS"
LEGACY_EVAL_BS_CTRL_ENVS = ("VR_EVAL_BS_CTRL_FILE",)
LEGACY_EVAL_BS_ACK_ENVS = ("VR_EVAL_BS_ACK_FILE",)

_WARM_EVAL_BS_CONSUMED: bool = False


class VelarunBypassError(RuntimeError):
    """Raised immediately when code attempts to bypass VelaRun Scheduler / EvalBatchClient enforcement."""


def _is_active_cuda_process(device: Any = None) -> bool:
    """Return True when executing on an active CUDA device (explicit CUDA device or live GPU allocations)."""
    if device is not None and str(getattr(device, "type", device)).lower().startswith("cuda"):
        return True
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            if int(torch.cuda.memory_allocated()) > 0:
                return True
    except Exception:
        pass
    return False


def _pid_is_alive(pid: int) -> bool:
    """Return True if OS process `pid` currently exists."""
    p = int(pid or 0)
    if p <= 0:
        return False
    if os.name == "posix":
        try:
            os.kill(p, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    try:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, p)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == 259  # STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return False


def _validate_handshake_file(path: str, env_pid: int, env_token: str) -> tuple[bool, str]:
    doc = _read_json_safe(path)
    if not isinstance(doc, dict):
        return False, f"handshake file missing or unreadable ({path!r})"
    try:
        file_pid = int(doc.get("scheduler_pid") or 0)
    except (TypeError, ValueError):
        file_pid = 0
    file_tok = str(doc.get("token") or "")
    if file_pid <= 0 or not file_tok:
        return False, f"handshake file missing scheduler_pid/token ({path!r})"
    if file_pid != env_pid:
        return False, f"VR_SCHED_PID={env_pid} does not match handshake scheduler_pid={file_pid}"
    if file_pid == os.getpid():
        return False, "self-spoofed scheduler_pid == current process PID is FORBIDDEN"
    if not _pid_is_alive(file_pid):
        return False, f"parent velarun.Scheduler PID={file_pid} is not alive"
    if not hmac.compare_digest(file_tok, env_token):
        return False, "VR_SCHED_TOKEN mismatch against Scheduler handshake file"
    return True, "ok"


def verify_scheduler_handshake(
    *,
    require_eval_ctrl: bool = True,
    ctrl_path: str | None = None,
    device: Any = None,
    context: str = "EvalBatchClient",
) -> None:
    """Enforce live parent `velarun.Scheduler` IPC handshake on active CUDA processes.

    Prevents running GPU workloads directly via bare `python -m ...` / `subprocess.Popen` or
    spoofing `VR_EVAL_BS_CTRL` without a live parent `velarun.Scheduler` + `EvalBatchPlugin`.
    """
    if not _is_active_cuda_process(device):
        return

    raw_pid = os.environ.get(SCHED_PID_ENV, "").strip()
    env_tok = os.environ.get(SCHED_TOKEN_ENV, "").strip()
    try:
        env_pid = int(raw_pid) if raw_pid else 0
    except ValueError:
        env_pid = 0

    eff_ctrl = (
        ctrl_path
        if ctrl_path is not None and str(ctrl_path).strip()
        else _env_first(EVAL_BS_CTRL_ENV, LEGACY_EVAL_BS_CTRL_ENVS)
    )
    if env_pid <= 0 or not env_tok:
        raise VelarunBypassError(
            f"[{context}] Active CUDA execution WITHOUT a live `velarun.Scheduler` parent is FORBIDDEN! "
            f"(Missing {SCHED_PID_ENV}/{SCHED_TOKEN_ENV}; {EVAL_BS_CTRL_ENV}={eff_ctrl!r}). "
            "Launch this job through `velarun.Scheduler(plugin=EvalBatchPlugin(hot_upshift=True))` or `vr-par`."
        )

    if require_eval_ctrl:
        if not eff_ctrl:
            raise VelarunBypassError(
                f"[{context}] Active CUDA execution missing {EVAL_BS_CTRL_ENV}! "
                "Your job bypassed `EvalBatchPlugin(hot_upshift=True)` so dynamic batch upshifting is inactive. "
                "Ensure your command passes `--batch-size` / `--eval-bs` and Scheduler uses `EvalBatchPlugin`."
            )
        ok, why = _validate_handshake_file(eff_ctrl, env_pid, env_tok)
        if not ok:
            raise VelarunBypassError(
                f"[{context}] Invalid `velarun.Scheduler` eval control handshake: {why}. "
                "Launch through `velarun.Scheduler(plugin=EvalBatchPlugin(hot_upshift=True))`."
            )
        return

    # Non-eval or fixed_batch Scheduler-managed GPU jobs accept EITHER VR_EVAL_BS_CTRL OR VR_SCHED_HANDSHAKE
    hs_path = os.environ.get(SCHED_HANDSHAKE_ENV, "").strip()
    candidates = [p for p in (eff_ctrl, hs_path) if p]
    if not candidates:
        raise VelarunBypassError(
            f"[{context}] Active CUDA execution missing both {EVAL_BS_CTRL_ENV} and {SCHED_HANDSHAKE_ENV}! "
            "Launch through `velarun.Scheduler` / `vr-par`."
        )
    last_why = "no valid handshake file"
    for cand in candidates:
        ok, why = _validate_handshake_file(cand, env_pid, env_tok)
        if ok:
            return
        last_why = why
    raise VelarunBypassError(
        f"[{context}] Invalid `velarun.Scheduler` handshake: {last_why}. "
        "Launch through `velarun.Scheduler` / `vr-par`."
    )


def eval_bs_ctrl_paths(log_dir: str, name: str) -> tuple[str, str]:
    """Return `(ctrl_path, ack_path)` for single-writer hot eval batch-size control."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "job"))
    base = os.path.abspath(str(log_dir or "."))
    return (
        os.path.join(base, f".eval_bs_ctrl_{safe}.json"),
        os.path.join(base, f".eval_bs_ack_{safe}.json"),
    )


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


from velarun._primitives import env_any as _env_any, read_json_safe as _read_json_safe


def _env_first(primary: str, fallbacks: tuple[str, ...]) -> str:
    return _env_any(primary, *fallbacks)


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
    """Batch-boundary batch-size receiver and CUDA-OOM reporter driven by the scheduler.

    - Polls the scheduler control file at batch boundaries (`poll_batch`).
    - Emits unified ack JSON containing both canonical (`active_bs`, `oom_bs`, `ack_seq`)
      and legacy (`batch_size`, `oom_ceiling`, `seq`) keys so any controller version works.
    - On CUDA OOM (`handle_batch_oom`), applies TCP-CUBIC-style gentle backoff (midpoint on
      large upshift overshoot, `0.75x` on first unbracketed OOM, `0.5x` on consecutive OOMs),
      clears traceback frames, runs `gc.collect()` + `torch.cuda.empty_cache()`, and records
      a temporary `oom_ceiling` that unlocks on phase transitions or scheduler reprobe.
    """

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
                "EvalBatchClient(max_batch_size=1) is FORBIDDEN: locking max_batch_size=1 is a hollow "
                "wrapper that disables dynamic batch upshifting! Pass `max_batch_size >= 2` or `0` (uncapped)."
            )
        self.initial_batch_size = max(1, int(initial_batch_size or 1))
        self.batch_size = self.initial_batch_size
        self.min_batch_size = max(1, int(min_batch_size or 1))
        self.max_batch_size = max(0, int(max_batch_size or 0))
        self._user_max_batch_size = self.max_batch_size
        self._engine_max_batch_size = 0
        self._pre_engine_batch_size: int | None = None
        self._fixed_pool: bool = False
        self.tag = str(tag or "[eval]")
        self.backoff = backoff or OomBackoffConfig()
        self.ctrl_path = (
            ctrl_path
            if ctrl_path is not None
            else _env_first(EVAL_BS_CTRL_ENV, LEGACY_EVAL_BS_CTRL_ENVS)
        )
        if ack_path is not None:
            self.ack_path = ack_path
        else:
            env_ack = _env_first(EVAL_BS_ACK_ENV, LEGACY_EVAL_BS_ACK_ENVS)
            self.ack_path = env_ack or (f"{self.ctrl_path}.ack" if self.ctrl_path else "")

        self._handshake_verified = False
        if _is_active_cuda_process():
            verify_scheduler_handshake(
                require_eval_ctrl=True,
                ctrl_path=self.ctrl_path,
                context=f"EvalBatchClient({self.tag})",
            )
            self._handshake_verified = True
            if os.name == "nt":
                try:
                    from velarun.worker.torch_guard import enforce_wddm_vram_guard

                    enforce_wddm_vram_guard()
                except Exception:
                    pass

        # Honor warm-start BS handoff from Scheduler on the FIRST client in this process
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
                    warm_bs = max(self.min_batch_size, warm_bs)
                    self.batch_size = warm_bs
                _WARM_EVAL_BS_CONSUMED = True

        self._client_id = f"{os.getpid()}:{time.monotonic_ns()}"
        self._startup_marked = False
        self.oom_ceiling: int | None = None
        self.oom_count = 0
        self.last_oom_phase = ""
        self.last_phase = ""
        self.last_seq = 0
        self._last_legacy_bs: int | None = None
        self._ctrl_stat_sig: tuple[int, int, int] | None = None
        self._ctrl_cached_doc: dict[str, Any] | None = None
        # Baseline `last_seq` to any pre-existing command already in `ctrl_path` (e.g. scheduler `init`
        # or a prior task's upshift inside a persistent `ResidentChainRunner`) so a fresh client always
        # starts at its own `initial_batch_size` and only adopts commands issued AFTER it was created.
        if self.ctrl_path:
            init_doc = self._read_ctrl_cached(force=True)
            if isinstance(init_doc, dict):
                raw_init_seq = init_doc.get("seq")
                if raw_init_seq is not None:
                    try:
                        self.last_seq = max(0, int(raw_init_seq))
                    except (TypeError, ValueError):
                        pass
                raw_init_val = (
                    init_doc.get("batch_size")
                    if init_doc.get("batch_size") is not None
                    else init_doc.get("target_bs")
                )
                if raw_init_val is not None:
                    try:
                        self._last_legacy_bs = int(raw_init_val)
                    except (TypeError, ValueError):
                        pass
        self._safe_prev_bs: int | None = None
        self._consecutive_ooms = 0
        self._last_oom_step = -1
        self._acked_initial = False
        self._acked_step1 = False
        self._peak_bs_seen: int = self.batch_size
        self._oom_bs_trail: list[int] = []
        self._spiral_alerted_bs: int | None = None
        self.alerts_emitted: list[str] = []
        self._last_live_bs: int = 0
        self._live_bs_reported: bool = False
        self._last_remaining_items: int = 0
        self._last_active_tokens: int = 0
        self._last_token_budget_pauses: int = 0
        self._last_watermark_pauses: int = 0
        self._last_tokens_per_sec: float = 0.0
        self._last_gen_tokens: int = 0
        self._last_decode_steps: int = 0
        self._sub_done: int = 0
        self._sub_total: int = 0
        self._sub_open: bool = False
        self._sub_unit: str = ""
        self._last_phase_prompt_len: int = 0
        self._phase_anchor_bs: int = self.batch_size
        self._phase_anchor_plen: int = 0
        self._last_cap: int = 0
        self._last_oom_was_capped: bool = False
        self._last_ack_mono: float = 0.0
        self._last_acked_step: int = -1
        self._ack_throttle_s: float = 2.0
        self._last_prog_hb_mono: float = 0.0
        self._last_prog_hb_phase: str = ""
        self._min_bs_retried_keys: set[tuple[str, int]] = set()

    def _read_ctrl_cached(self, *, force: bool = False) -> dict[str, Any] | None:
        """Read `ctrl_path` JSON only when `(st_mtime_ns, st_size, st_ino)` changed (zero open/parse when idle)."""
        if not self.ctrl_path:
            return None
        try:
            st = os.stat(self.ctrl_path)
            sig = (int(st.st_mtime_ns), int(st.st_size), int(getattr(st, "st_ino", 0)))
        except OSError:
            self._ctrl_stat_sig = None
            self._ctrl_cached_doc = None
            return None
        if (not force) and self._ctrl_stat_sig is not None and sig == self._ctrl_stat_sig:
            return self._ctrl_cached_doc
        doc = _read_json_safe(self.ctrl_path)
        if isinstance(doc, dict):
            self._ctrl_stat_sig = sig
            self._ctrl_cached_doc = doc
            return doc
        return None

    @staticmethod
    def _sample_allocator_telemetry() -> tuple[float, float, float]:
        """O(1), zero-CUDA-sync allocator and Windows DXGI non-local VRAM telemetry."""
        torch_res_gb = 0.0
        torch_alloc_gb = 0.0
        dxgi_nl_gb = 0.0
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
        oom_val = int(self.oom_ceiling) if self.oom_ceiling is not None else None
        torch_res_gb, torch_alloc_gb, dxgi_nl_gb = self._sample_allocator_telemetry()
        payload = ipc_schema.build_ack_msg(
            client_id=self._client_id,
            active_bs=int(self.batch_size),
            initial_batch_size=int(self.initial_batch_size),
            max_batch_size=int(self.max_batch_size),
            oom_bs=oom_val,
            oom_count=int(self.oom_count),
            oom_phase=str(self.last_oom_phase or ""),
            ack_seq=int(self.last_seq),
            step=int(step),
            phase=str(phase or ""),
            live_bs=int(getattr(self, "_last_live_bs", 0)),
            live_bs_reported=bool(getattr(self, "_live_bs_reported", False)),
            remaining_items=int(getattr(self, "_last_remaining_items", 0)),
            active_tokens=int(getattr(self, "_last_active_tokens", 0)),
            token_budget_pauses=int(getattr(self, "_last_token_budget_pauses", 0)),
            watermark_pauses=int(getattr(self, "_last_watermark_pauses", 0)),
            tokens_per_sec=float(getattr(self, "_last_tokens_per_sec", 0.0)),
            gen_tokens=int(getattr(self, "_last_gen_tokens", 0)),
            decode_steps=int(getattr(self, "_last_decode_steps", 0)),
            sub_done=int(getattr(self, "_sub_done", 0)),
            sub_total=int(getattr(self, "_sub_total", 0)),
            sub_open=bool(getattr(self, "_sub_open", False)),
            sub_unit=str(getattr(self, "_sub_unit", "")),
            torch_reserved_gb=torch_res_gb,
            torch_allocated_gb=torch_alloc_gb,
            dxgi_nonlocal_gb=dxgi_nl_gb,
            fixed_pool=bool(self._fixed_pool),
        )
        try:
            atomic_write_json(self.ack_path, payload, indent=2)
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
        """Apply or update an engine-enforced fixed-pool ceiling (e.g. `max_rec_slots`) and sync ack.

        Pass `max_bs=0` to clear the engine ceiling (restoring user `max_batch_size` AND restoring
        pre-clamp `batch_size`, clamped to restored `max_batch_size` if `> 0`). Never overrides
        a stricter user-supplied `max_batch_size`. Immediately emits an ack so `EvalBatchController`
        never issues phantom upshifts above the physical pool capacity, preserving `_last_acked_step`
        when `step <= 0` so mid-run calls never stomp `ack.json` with `step=0`.
        """
        eng_cap = max(0, int(max_bs or 0))
        prev_eng_cap = int(self._engine_max_batch_size)
        prev_fp = bool(self._fixed_pool)
        self._engine_max_batch_size = eng_cap
        if fixed_pool is not None:
            self._fixed_pool = bool(fixed_pool)
        elif eng_cap <= 0:
            self._fixed_pool = False
        if self._user_max_batch_size > 0 and eng_cap > 0:
            eff_max = min(self._user_max_batch_size, eng_cap)
        else:
            eff_max = self._user_max_batch_size or eng_cap
        prev_max = int(self.max_batch_size)
        prev_bs = int(self.batch_size)
        self.max_batch_size = eff_max
        if eng_cap <= 0:
            if self._pre_engine_batch_size is not None:
                restored = max(self.min_batch_size, int(self._pre_engine_batch_size))
                if self.max_batch_size > 0:
                    restored = min(restored, self.max_batch_size)
                self.batch_size = restored
                self._pre_engine_batch_size = None
        elif self._fixed_pool and eff_max > 0:
            # Single-Authority Fixed Pool: snap immediately to the physical pool slot capacity at t=0
            # (respecting any stricter user max_batch_size or active oom_ceiling) with zero slow ramp-up.
            if self._pre_engine_batch_size is None:
                self._pre_engine_batch_size = prev_bs
            target_fp = eff_max
            if self.oom_ceiling is not None:
                target_fp = min(target_fp, max(self.min_batch_size, int(self.oom_ceiling) - 1))
            self.batch_size = max(self.min_batch_size, target_fp)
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
            eff_step = (
                max(step_i, max(0, int(getattr(self, "_last_acked_step", 0))))
                if step_i <= 0
                else step_i
            )
            self._write_ack(eff_step, phase=str(phase or self.last_phase or ""))
        return int(self.batch_size)

    @contextlib.contextmanager
    def scoped_engine_cap(self, max_bs: int, *, step: int = 0, phase: str = "") -> Any:
        """RAII context manager guaranteeing `set_hard_max_batch(0)` unwind on normal exit or exception."""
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
        self._last_gen_tokens = 0
        self._last_decode_steps = 0
        self._sub_done = 0
        self._sub_total = 0
        self._sub_open = False
        self._sub_unit = ""
        self._last_prog_hb_mono = 0.0
        self._last_prog_hb_phase = ""
        restored_bs = max(self.min_batch_size, int(self.initial_batch_size))
        if self.max_batch_size > 0:
            restored_bs = min(restored_bs, self.max_batch_size)
        self.batch_size = restored_bs
        self._peak_bs_seen = self.batch_size
        self._phase_anchor_bs = self.batch_size
        self._phase_anchor_plen = 0
        self._ctrl_stat_sig = None
        if self.ack_path:
            self._acked_initial = True
            eff_step = max(0, int(getattr(self, "_last_acked_step", 0)))
            self._write_ack(eff_step, phase="")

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
        """Read scheduler batch-size command at batch boundary and emit ack when state advances."""
        if int(cap or 0) == 1:
            raise VelarunBypassError(
                f"EvalBatchClient({self.tag}).poll_batch(cap=1) is FORBIDDEN: hard-capping to B=1 "
                "silently defeats dynamic upshifting! Slice your pending items instead of passing `cap=1`."
            )
        if (not self._handshake_verified) and _is_active_cuda_process():
            verify_scheduler_handshake(
                require_eval_ctrl=True,
                ctrl_path=self.ctrl_path,
                context=f"EvalBatchClient({self.tag}).poll_batch",
            )
            self._handshake_verified = True
        step_i = max(0, int(step))
        phase_s = str(phase or "")
        cap_i = max(0, int(cap or 0))
        self._last_cap = cap_i
        live_i = max(0, int(live_bs)) if live_bs is not None else 0
        rem_i = max(0, int(remaining_items or 0))
        tok_i = max(0, int(active_tokens or 0))
        tp_i = max(0, int(token_budget_pauses or 0))
        wp_i = max(0, int(watermark_pauses or 0))
        new_plen = max(0, int(prompt_len_hint or 0))
        tps_f = max(0.0, float(tokens_per_sec or 0.0))
        gen_i = max(0, int(gen_tokens or 0))
        dstep_i = max(0, int(decode_steps or 0))
        prev_live = int(getattr(self, "_last_live_bs", 0))
        prev_rem = int(getattr(self, "_last_remaining_items", 0))
        prev_tok = int(getattr(self, "_last_active_tokens", 0))
        prev_tp = int(getattr(self, "_last_token_budget_pauses", 0))
        prev_wp = int(getattr(self, "_last_watermark_pauses", 0))
        prev_plen = int(getattr(self, "_last_phase_prompt_len", 0))
        prev_gen = int(getattr(self, "_last_gen_tokens", 0))
        prev_dstep = int(getattr(self, "_last_decode_steps", 0))
        changed = False
        seq_adv = False
        phase_unlocked = False
        phase_changed = bool(phase_s and self.last_phase and phase_s != self.last_phase)
        if phase_changed:
            prev_live = 0
            prev_rem = 0
            prev_tok = 0
            prev_tp = 0
            prev_wp = 0
            prev_gen = 0
            prev_dstep = 0
            self._live_bs_reported = False
            self._last_acked_step = -1
            self._acked_step1 = False
            self._last_tokens_per_sec = 0.0
            self._last_gen_tokens = 0
            self._last_decode_steps = 0
            self._sub_done = 0
            self._sub_total = 0
            self._sub_open = False
            self._sub_unit = ""
        elif step_i < int(getattr(self, "_last_acked_step", -1)):
            # Same-phase wave restart (step counter reset back to 0..k)
            self._last_acked_step = -1
            self._acked_step1 = False
        if live_bs is not None:
            self._live_bs_reported = True
        self._last_live_bs = max(prev_live, live_i) if live_i > 0 else prev_live
        self._last_remaining_items = rem_i if rem_i > 0 else prev_rem
        self._last_active_tokens = max(prev_tok, tok_i) if tok_i > 0 else prev_tok
        self._last_token_budget_pauses = max(prev_tp, tp_i)
        self._last_watermark_pauses = max(prev_wp, wp_i)
        if tps_f > 0.0:
            self._last_tokens_per_sec = tps_f
        if gen_i > 0:
            self._last_gen_tokens = max(prev_gen, gen_i)
        if dstep_i > 0:
            self._last_decode_steps = max(prev_dstep, dstep_i)
        fp_changed = False
        if fixed_pool is not None:
            new_fp = bool(fixed_pool)
            if new_fp != self._fixed_pool:
                self._fixed_pool = new_fp
                fp_changed = True
        high_prio_demand = (
            fp_changed
            or (self._last_live_bs > prev_live)
            or (self._last_remaining_items > prev_rem)
            or (self._last_token_budget_pauses > prev_tp)
            or (self._last_watermark_pauses > prev_wp)
        )
        low_prio_demand = (
            (self._last_remaining_items != prev_rem)
            or (self._last_active_tokens != prev_tok)
            or (self._last_gen_tokens > prev_gen)
            or (self._last_decode_steps > prev_dstep)
            or (step_i > int(getattr(self, "_last_acked_step", -1)))
        )
        if phase_s:
            self.last_phase = phase_s
        if self._consecutive_ooms > 0 and step_i > self._last_oom_step:
            self._consecutive_ooms = 0

        # Phase-transition OOM unlock & prompt-length-aware batch scaling (fixes B3 OOM cascade)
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
            upper_init = self.initial_batch_size
            if self.max_batch_size > 0:
                upper_init = min(upper_init, self.max_batch_size)
            # Query live CUDA free VRAM fraction (fast ~0.1ms driver query) so ample-headroom cards
            # (e.g. A100 80G with 55+ GiB free and 0 OOMs) never self-throttle BS on phase transitions.
            free_vram_frac: float | None = None
            if _is_active_cuda_process():
                try:
                    import torch as _t

                    if _t.cuda.is_available():
                        _fb, _tb = _t.cuda.mem_get_info()
                        if _tb > 0:
                            free_vram_frac = float(_fb) / float(_tb)
                except Exception:
                    free_vram_frac = None

            if (not self._fixed_pool) and new_plen > 0 and prev_plen > 0 and new_plen > prev_plen:
                # Longer prompts in a new dynamic-KV phase:
                # 1) If 0 OOMs and >=40% of the GPU is free, skip blind down-scaling completely.
                # 2) Otherwise anchor scaling to `(_phase_anchor_bs, _phase_anchor_plen)` so alternating
                #    short/long phases NEVER compound `<1` ratios into a B64 -> B1 death spiral.
                ample_vram = (
                    free_vram_frac is not None
                    and free_vram_frac >= 0.40
                    and self.oom_ceiling is None
                    and self.oom_count == 0
                )
                if not ample_vram:
                    if self._phase_anchor_plen <= 0:
                        self._phase_anchor_bs = max(self._phase_anchor_bs, self.batch_size)
                        self._phase_anchor_plen = prev_plen
                    ref_bs = max(self.batch_size, self._phase_anchor_bs)
                    ref_plen = self._phase_anchor_plen if self._phase_anchor_plen > 0 else prev_plen
                    scaled = int(ref_bs * ref_plen / new_plen)
                    target_bs_p = max(self.min_batch_size, scaled)
                    if self.max_batch_size > 0:
                        target_bs_p = min(target_bs_p, self.max_batch_size)
                    if self.oom_ceiling is not None:
                        target_bs_p = min(target_bs_p, max(self.min_batch_size, int(self.oom_ceiling) - 1))
                    if target_bs_p < self.batch_size:
                        old_bs = self.batch_size
                        self.batch_size = target_bs_p
                        changed = True
                        print(
                            f"{self.tag} B{old_bs} → B{target_bs_p}  "
                            f"(phase={phase_s} plen {prev_plen}→{new_plen})",
                            flush=True,
                        )
            elif (not self._fixed_pool) and (not was_oom_phase) and new_plen > 0 and prev_plen > 0 and new_plen < prev_plen:
                # Symmetrically restore BS when returning from a long-prompt phase to a shorter phase
                # (fixes one-way B64 -> B1 -> B4 -> B1 lock-in across alternating ruler/gsm8k or ocr/yn phases).
                ref_bs = max(upper_init, int(self._phase_anchor_bs or upper_init))
                ref_plen = int(self._phase_anchor_plen or 0)
                if ref_plen > 0 and new_plen > ref_plen:
                    restore_target = max(self.min_batch_size, int(ref_bs * ref_plen / new_plen))
                else:
                    restore_target = ref_bs
                if self.max_batch_size > 0:
                    restore_target = min(restore_target, self.max_batch_size)
                if self.oom_ceiling is not None:
                    restore_target = min(restore_target, max(self.min_batch_size, int(self.oom_ceiling) - 1))
                if restore_target > self.batch_size:
                    old_bs = self.batch_size
                    self.batch_size = restore_target
                    changed = True
                    print(
                        f"{self.tag} B{old_bs} → B{restore_target}  "
                        f"(phase={phase_s} plen {prev_plen}→{new_plen} restore)",
                        flush=True,
                    )
            elif was_oom_phase:
                if new_plen > 0 and prev_plen > 0 and new_plen <= prev_plen:
                    # Shorter or equal prompts -> safe to restore up to initial_batch_size
                    if self.batch_size < upper_init:
                        old_bs = self.batch_size
                        self.batch_size = upper_init
                        changed = True
                        print(f"{self.tag} B{old_bs} → B{upper_init}  (phase={phase_s} reset)", flush=True)
                elif self._last_oom_was_capped:
                    # Escaping an explicitly capped heavy phase (e.g. white-box cap=2 -> B1) back to normal eval
                    if self.batch_size < upper_init:
                        old_bs = self.batch_size
                        self.batch_size = upper_init
                        changed = True
                        print(f"{self.tag} B{old_bs} → B{upper_init}  (phase={phase_s} reset)", flush=True)
                elif self.batch_size <= self.min_batch_size and upper_init > self.min_batch_size:
                    # Escaping an uncapped B=1 OOM phase with unknown new prompt length: recover gently
                    # (<=16) instead of jumping straight to B64 into a potentially long phase (e.g. mc_judge)!
                    safe_recover = min(upper_init, max(self.min_batch_size * 2, min(16, upper_init)))
                    if self.batch_size < safe_recover:
                        old_bs = self.batch_size
                        self.batch_size = safe_recover
                        changed = True
                        print(f"{self.tag} B{old_bs} → B{safe_recover}  (phase={phase_s} reset)", flush=True)
                else:
                    # Unknown new prompt length after uncapped OOM: keep min(cur_bs, initial_bs) so we
                    # never blindly jump ABOVE an OOM-clamped BS into a potentially longer phase!
                    kept_bs = max(self.min_batch_size, min(self.batch_size, upper_init))
                    if kept_bs != self.batch_size:
                        old_bs = self.batch_size
                        self.batch_size = kept_bs
                        changed = True
                        print(f"{self.tag} B{old_bs} → B{kept_bs}  (phase={phase_s} clamp)", flush=True)
            if was_oom_phase:
                self._last_oom_was_capped = False
                self._peak_bs_seen = self.batch_size

        if new_plen > 0:
            self._last_phase_prompt_len = new_plen
            if self._phase_anchor_plen <= 0:
                self._phase_anchor_bs = max(self._phase_anchor_bs, self.batch_size)
                self._phase_anchor_plen = new_plen
        elif phase_changed:
            self._last_phase_prompt_len = 0

        if self.ctrl_path:
            doc = self._read_ctrl_cached(force=bool(force or not self._acked_initial))
            parsed_ctrl = ipc_schema.parse_ctrl_msg(doc) if isinstance(doc, dict) else None
            if parsed_ctrl is not None:
                raw_seq = parsed_ctrl.get("seq")
                seq = int(raw_seq or 0) if raw_seq is not None else None
                raw_bs = max(self.min_batch_size, int(parsed_ctrl.get("batch_size") or self.batch_size))
                is_new_cmd = (seq > self.last_seq) if seq is not None else (raw_bs != self._last_legacy_bs)
                if is_new_cmd:
                    seq_adv = True
                    target_bs = raw_bs
                    if self.max_batch_size > 0:
                        target_bs = min(target_bs, self.max_batch_size)
                    allow_reprobe = bool(parsed_ctrl.get("allow_reprobe", False))
                    allow_downshift = bool(parsed_ctrl.get("allow_downshift", True))
                    reason_s = str(parsed_ctrl.get("reason") or "")
                    force_downshift = reason_s.startswith(("phase_reset", "oom_", "pressure_", "wddm_"))
                    # In Single-Authority Fixed-Pool mode, only honor emergency OOM/WDDM downshifts;
                    # ignore generic scheduler upshift/downshift commands so the fixed pool stays sole authority.
                    if self._fixed_pool and not reason_s.startswith(("oom_", "wddm_")):
                        if seq is not None:
                            self.last_seq = seq
                        else:
                            self._last_legacy_bs = raw_bs
                        target_bs = self.batch_size
                    if allow_reprobe and self.oom_ceiling is not None and target_bs >= self.oom_ceiling:
                        self.oom_ceiling = None
                    if self.oom_ceiling is not None and target_bs >= self.oom_ceiling:
                        target_bs = self.batch_size
                    if target_bs > self.batch_size:
                        old_bs = self.batch_size
                        self._safe_prev_bs = old_bs
                        self.batch_size = target_bs
                        self._peak_bs_seen = max(self._peak_bs_seen, self.batch_size)
                        if self.batch_size > self._phase_anchor_bs:
                            self._phase_anchor_bs = self.batch_size
                            if new_plen > 0:
                                self._phase_anchor_plen = new_plen
                        changed = True
                        print(f"{self.tag} B{old_bs} → B{target_bs}", flush=True)
                    elif target_bs < self.batch_size and (allow_downshift or force_downshift):
                        old_bs = self.batch_size
                        new_bs = max(self.min_batch_size, target_bs)
                        if new_bs < old_bs:
                            self.batch_size = new_bs
                            self._phase_anchor_bs = new_bs
                            if new_plen > 0:
                                self._phase_anchor_plen = new_plen
                            if self._safe_prev_bs is not None and self._safe_prev_bs > new_bs:
                                self._safe_prev_bs = new_bs
                            changed = True
                            print(f"{self.tag} B{old_bs} → B{new_bs} (downshift)", flush=True)
                    if seq is not None:
                        self.last_seq = seq
                    else:
                        self._last_legacy_bs = raw_bs

        need_step1_ack = step_i >= 1 and not self._acked_step1
        if not self._startup_marked and (step_i >= 1 or live_i > 0):
            self._startup_marked = True
            try:
                from velarun.profiler.autoprof import mark_startup_done

                mark_startup_done("first_batch")
            except Exception:
                pass
        throttled_low_prio = low_prio_demand and (
            (time.monotonic() - float(self._last_ack_mono)) >= float(self._ack_throttle_s)
        )
        if self.ack_path and (
            changed
            or seq_adv
            or phase_unlocked
            or phase_changed
            or high_prio_demand
            or throttled_low_prio
            or not self._acked_initial
            or need_step1_ack
        ):
            self._acked_initial = True
            if step_i >= 1:
                self._acked_step1 = True
            self._write_ack(step_i, phase=phase_s)

        out_bs = int(self.batch_size)
        if int(cap or 0) > 0:
            out_bs = min(out_bs, int(cap))
        return max(self.min_batch_size, out_bs)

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
        """Single-authority VelaRun heartbeat handler invoked by inference engines (e.g. Celeris).

        - When an outer `run_resumable_eval` session is active, that outer session owns `[step-hb]`
          exclusively (with global resumed+pending totals); inner sub-progress (multi-round
          `on_finish_next` waves, deferred-emit sub-batches, and live decode `gen_tokens`/`tps`)
          is relayed into BOTH `run_resumable_eval` AND `ack.json` so `[vr-par]` never looks
          frozen at `(0/N)`, while outer-total keepalive `[step-hb]` fires after >= 20s silence.
        - Otherwise (non-resumable VelaRun + Celeris worker), emits the standardized `[step-hb]`
          directly with current `bs=` (and `gen=`/`tps=` when `new_done == 0`), throttled to
          `min_interval_s` unless `force=True`.
        """
        total_i = int(total or 0)
        if total_i <= 0:
            return False
        done_i = max(0, int(done or 0))
        init_i = max(0, int(initial_done or 0))
        gen_i = max(0, int(gen_tokens or 0))
        dstep_i = max(0, int(decode_steps or 0))
        tps_f = max(0.0, float(tokens_per_sec or 0.0))
        if gen_i > 0:
            self._last_gen_tokens = max(self._last_gen_tokens, gen_i)
        if dstep_i > 0:
            self._last_decode_steps = max(self._last_decode_steps, dstep_i)
        if tps_f > 0.0:
            self._last_tokens_per_sec = tps_f

        eval_mod = sys.modules.get("velarun.pipeline.eval_runner")
        if eval_mod is not None:
            is_act_fn = getattr(eval_mod, "is_resumable_eval_active", None)
            if callable(is_act_fn) and bool(is_act_fn()):
                upd_fn = getattr(eval_mod, "update_resumable_sub_progress", None)
                if callable(upd_fn):
                    try:
                        sub_snap = upd_fn(
                            inner_phase=str(phase or self.last_phase or ""),
                            inner_done=done_i,
                            inner_total=total_i,
                            inner_initial=init_i,
                            dynamic_total=bool(dynamic_total),
                            sub_unit=str(sub_unit or ""),
                            gen_tokens=self._last_gen_tokens,
                            decode_steps=self._last_decode_steps,
                            tokens_per_sec=self._last_tokens_per_sec,
                        )
                        if isinstance(sub_snap, dict):
                            prev_sub = (self._sub_done, self._sub_total, self._sub_open, self._sub_unit)
                            self._sub_done = int(sub_snap.get("sub_done") or 0)
                            self._sub_total = int(sub_snap.get("sub_total") or 0)
                            self._sub_open = bool(sub_snap.get("sub_open", False))
                            self._sub_unit = str(sub_snap.get("sub_unit") or "")
                            new_sub = (self._sub_done, self._sub_total, self._sub_open, self._sub_unit)
                            if self.ack_path and (
                                new_sub != prev_sub
                                or (time.monotonic() - float(self._last_ack_mono)) >= float(self._ack_throttle_s)
                            ):
                                self._acked_initial = True
                                eff_step = max(done_i, max(0, int(getattr(self, "_last_acked_step", 0))))
                                self._write_ack(eff_step, phase=str(phase or self.last_phase or ""))
                    except Exception:
                        pass
                ka_fn = getattr(eval_mod, "maybe_emit_resumable_keepalive", None)
                if callable(ka_fn):
                    try:
                        return bool(ka_fn())
                    except Exception:
                        return False
                return False

        phase_s = str(phase or self.last_phase or "eval")
        now_m = time.monotonic()
        phase_sw = bool(phase_s != self._last_prog_hb_phase)
        if (not force) and (not phase_sw) and (now_m - self._last_prog_hb_mono) < float(min_interval_s):
            return False
        self._last_prog_hb_mono = now_m
        self._last_prog_hb_phase = phase_s

        new_done = max(0, done_i - init_i)
        el = max(1e-6, float(elapsed_s or 0.0))
        spd = (el / float(new_done)) if new_done > 0 else 0.0
        rem = max(0, total_i - done_i)
        eta_m = (float(rem) * spd) / 60.0 if spd > 0.0 else 0.0
        eff_bs = int(cur_bs or 0) if int(cur_bs or 0) > 0 else int(self.batch_size or 0)
        bs_part = f" bs={eff_bs}" if eff_bs > 0 else ""
        extra_bits: list[str] = []
        if self._last_tokens_per_sec >= 1.0 and (new_done == 0 or dynamic_total):
            extra_bits.append(f"tps={self._last_tokens_per_sec:.0f}")
        if self._last_gen_tokens > 0 and new_done == 0:
            extra_bits.append(f"gen={self._last_gen_tokens}")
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
        """Roll back batch size gently on CUDA OOM and report temporary OOM ceiling via ack.

        Returns the new fallback batch size, or `None` if `exc` is not CUDA OOM or `failed_bs`
        is already at `min_batch_size` (unless `allow_min_bs_retry=True`, which clears CUDA
        workspaces and allows at most one retry per `(phase, step)` at `min_batch_size`).
        """
        if exc is not None:
            if not is_cuda_oom(exc):
                return None
            if getattr(exc, "__traceback__", None) is not None:
                traceback.clear_frames(exc.__traceback__)
        step_i = int(step)
        act_bs = int(active_batch_size or 0)
        failed_bs = min(int(self.batch_size), act_bs) if act_bs > 0 else int(self.batch_size)
        if failed_bs <= self.min_batch_size:
            if not allow_min_bs_retry:
                return None
            retry_key = (str(phase or self.last_phase or ""), step_i)
            if retry_key in self._min_bs_retried_keys:
                return None
            self._min_bs_retried_keys.add(retry_key)
            self._consecutive_ooms += 1
            self._last_oom_step = step_i
            self.oom_count += 1
            self.last_oom_phase = str(phase or "")
            self._last_oom_was_capped = bool(self._last_cap > 0 and self._last_cap < self.initial_batch_size)
            self._ctrl_stat_sig = None
            oom_bs_eff = failed_bs
            self.oom_ceiling = oom_bs_eff if self.oom_ceiling is None else min(self.oom_ceiling, oom_bs_eff)
            self.batch_size = self.min_batch_size
            from velarun.worker.torch_guard import clear_cuda

            clear_cuda(release_workspaces=True)
            if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
                try:
                    torch_mod.cuda.synchronize()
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
            print(
                f"{self.tag} B{failed_bs} → B{self.min_batch_size}  OOM (workspace clear retry)",
                flush=True,
            )
            return self.min_batch_size

        cfg = self.backoff
        is_consecutive = self._consecutive_ooms > 0
        safe_lo = (
            int(self._safe_prev_bs)
            if (self._safe_prev_bs is not None and self.min_batch_size <= int(self._safe_prev_bs) < failed_bs)
            else None
        )
        if safe_lo is not None:
            if (
                (not is_consecutive)
                and failed_bs >= cfg.midpoint_min_bs
                and failed_bs >= (safe_lo * cfg.midpoint_overshoot_num) // max(1, cfg.midpoint_overshoot_den)
            ):
                fallback_bs = max(self.min_batch_size, (safe_lo + failed_bs) // 2)
                fallback_bs = min(fallback_bs, failed_bs - 1)
                self._safe_prev_bs = safe_lo
            else:
                fallback_bs = max(self.min_batch_size, safe_lo)
                self._safe_prev_bs = None
        else:
            if (not is_consecutive) and failed_bs >= cfg.first_unbracketed_min_bs:
                fallback_bs = max(
                    self.min_batch_size,
                    (failed_bs * cfg.first_unbracketed_num) // max(1, cfg.first_unbracketed_den),
                )
                fallback_bs = min(fallback_bs, failed_bs - 1)
            else:
                fallback_bs = max(
                    self.min_batch_size,
                    (failed_bs * cfg.consecutive_num) // max(1, cfg.consecutive_den),
                )
            self._safe_prev_bs = None

        self._consecutive_ooms += 1
        self._last_oom_step = step_i
        self.oom_count += 1
        self.last_oom_phase = str(phase or "")
        # Only treat an OOM as externally capped when the caller passed an explicit `cap=` override
        # (e.g. white-box `cap=2`), NOT when VRAM watermark/token-budget throttled `act_bs < batch_size`!
        self._last_oom_was_capped = bool(self._last_cap > 0 and self._last_cap < self.initial_batch_size)
        self._ctrl_stat_sig = None
        self.oom_ceiling = failed_bs if self.oom_ceiling is None else min(self.oom_ceiling, failed_bs)
        self.batch_size = fallback_bs
        self._peak_bs_seen = max(self._peak_bs_seen, failed_bs)
        if not self._oom_bs_trail:
            self._oom_bs_trail.append(failed_bs)
        elif self._oom_bs_trail[-1] != failed_bs:
            self._oom_bs_trail.append(failed_bs)
        self._oom_bs_trail.append(fallback_bs)
        gc.collect()
        if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        self._acked_initial = True
        self._write_ack(step_i, phase=phase)
        print(f"{self.tag} B{failed_bs} → B{fallback_bs}  OOM", flush=True)
        in_spiral = (self._consecutive_ooms >= 3) or (
            self.oom_count >= 2 and fallback_bs <= max(self.min_batch_size, self._peak_bs_seen // 4)
        )
        should_emit_spiral = in_spiral and (
            self._spiral_alerted_bs is None
            or (
                fallback_bs != self._spiral_alerted_bs
                and fallback_bs <= max(self.min_batch_size, self._spiral_alerted_bs // 2)
            )
        )
        if should_emit_spiral:
            self._spiral_alerted_bs = fallback_bs
            trail_s = "->".join(f"b{b}" for b in self._oom_bs_trail[-6:])
            msg = (
                f"[ALERT][BS_DEATH_SPIRAL] {self.tag} phase={phase or self.last_phase or 'eval'} "
                f"trail={trail_s} (peak=b{self._peak_bs_seen} -> cur=b{fallback_bs}, "
                f"oom_count={self.oom_count}, consec_ooms={self._consecutive_ooms})! "
                f"Repeated OOM step-downs indicate VRAM leak, missing prompt_len token-budget metadata, or oversized initial bs."
            )
            self.alerts_emitted.append(msg)
            print(msg, flush=True)
        return fallback_bs


# Convenience alias matching scheduler terminology
EvalBatchWorker = EvalBatchClient
